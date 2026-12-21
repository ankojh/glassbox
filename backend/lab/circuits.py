"""Isolated hypothesis-testing experiments: patching, ablation and attribution (ticket 28).

All numbers are computed in Python from the authoritative ``Model`` and tokenizer
under the session lock when a job is prepared.  A job runs local, isolated
forward/backward passes over explicit prompts on the captured model snapshot:

* hooks are local closures passed to ``Model.forward(hook=...)``; nothing is
  registered on the model or live session, and every hook scope is tracked and
  released in a ``finally`` block;
* gradients are enabled only inside a bounded scope, all leaf/model gradients
  are cleared on every exit path, and active scopes are tracked so cancellation
  can be verified to leak neither hooks nor gradients;
* the live paused control context, KV cache, interventions, weights, knobs and
  cursor are never mutated or advanced.  Results are bound to the paused-control
  revision/cursor + session/model revisions and are rejected as stale otherwise;
* sweep cost is bounded before work starts (cells, tokens, examples, IG steps,
  forwards) and long work is a resumable job split into units: completed units
  are kept on cancel and skipped on resume.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import uuid
from typing import Any, Mapping, Sequence

import torch

from . import history as H
from . import slices as Sl

CIRCUITS_SCHEMA = "glassbox.v2.circuits"
CIRCUITS_VERSION = 1

KINDS = (
    "patch_grid",
    "ablation",
    "patch_path",
    "gradient_x_input",
    "integrated_gradients",
    "direct_attribution",
)
MEASURED_KINDS = ("patch_grid", "ablation", "patch_path")
GRADIENT_KINDS = ("gradient_x_input", "integrated_gradients")
EVIDENCE_MEASURED = "measured_intervention"
EVIDENCE_GRADIENT = "local_gradient"
EVIDENCE_DIRECT = "direct_attribution"
KIND_EVIDENCE = {
    "patch_grid": EVIDENCE_MEASURED,
    "ablation": EVIDENCE_MEASURED,
    "patch_path": EVIDENCE_MEASURED,
    "gradient_x_input": EVIDENCE_GRADIENT,
    "integrated_gradients": EVIDENCE_GRADIENT,
    "direct_attribution": EVIDENCE_DIRECT,
}

COMPONENTS = ("embed", "resid_pre", "resid_mid", "attn_out", "mlp_out", "resid_post", "z", "act")
GRID_AXES = ("slot_position", "slot_head", "slot_channel")
ABLATION_MODES = ("zero", "mean", "scale")
BASELINES = ("zero_embedding", "mean_embedding", "eos_token")
DIRECT_AXES = ("components", "head", "channel")

MAX_TOKENS = 64
MAX_CHARS = 20000
MAX_EXAMPLES = 4
MAX_CELLS = 96
MAX_PATH_STEPS = 32
MAX_IG_STEPS = 64
MAX_RUNS = 640
MAX_CHECK_DIMS = 8
DENOM_EPS = 1e-9

_DIRECT_CAPTURE = ("embed", "z", "attn_out", "mlp_out", "resid_post")

# --------------------------------------------------------------- runtime tracking
_RUNTIME_LOCK = threading.Lock()
_RUNTIME = {"active_hooks": 0, "active_grad_scopes": 0}
_RUNTIME_EVENTS = []


def _runtime_inc(key: str, delta: int) -> None:
    with _RUNTIME_LOCK:
        _RUNTIME[key] = max(0, int(_RUNTIME.get(key, 0)) + int(delta))


def runtime_state(model: Any = None) -> dict[str, Any]:
    with _RUNTIME_LOCK:
        out = {
            "active_hooks": int(_RUNTIME.get("active_hooks", 0)),
            "active_grad_scopes": int(_RUNTIME.get("active_grad_scopes", 0)),
            "torch_hook_registry_mutations": 0,
            "events_recorded": len(_RUNTIME_EVENTS),
        }
    if model is not None:
        out["model_grad_tensors"] = _model_grad_count(model)
        out["torch_grad_enabled"] = bool(torch.is_grad_enabled())
    return out


def _model_grad_count(model: Any) -> int:
    try:
        return sum(1 for t in getattr(model, "W", {}).values() if getattr(t, "grad", None) is not None)
    except Exception:
        return 0


def _clear_model_grads(model: Any) -> None:
    try:
        for t in getattr(model, "W", {}).values():
            if getattr(t, "grad", None) is not None:
                t.grad = None
    except Exception:
        pass


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = str(reason)
    return Sl.SliceError(code, message, status=status, details=d)


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _f(v: Any, default: float = 0.0) -> float:
    f = _finite(v)
    return default if f is None else float(f)


def _canon(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _plan_fingerprint(plan: Mapping[str, Any]) -> str:
    payload = {
        "spec": plan.get("spec"),
        "examples": [
            {"clean_ids": ex["clean_ids"], "corrupt_ids": ex["corrupt_ids"], "alignment": ex["alignment"], "label": ex["label"]}
            for ex in plan.get("examples", [])
        ],
    }
    return _canon(payload)


def _tok_text(tok: Any, tid: int) -> str:
    try:
        return str(tok.text(int(tid)))
    except Exception:
        try:
            return str(tok.piece(int(tid)))
        except Exception:
            return str(int(tid))


def _tok_info(tok: Any, tid: int) -> dict[str, Any]:
    special = False
    try:
        special = _tok_text(tok, tid) in getattr(tok, "special", {})
    except Exception:
        special = False
    return {"id": int(tid), "text": _tok_text(tok, tid), "special": bool(special)}


class _Cancelled(Exception):
    pass


class _BudgetExceeded(Exception):
    def __init__(self, used: int, max_runs: int):
        super().__init__(f"experiment evaluation budget exceeded ({used}/{max_runs} forwards)")
        self.used = int(used)
        self.max_runs = int(max_runs)


class _HookScope:
    """Tracks one local hook closure; release is idempotent and always in finally."""

    def __init__(self, cancel_event: threading.Event | None = None):
        self.cancel_event = cancel_event
        self.calls = 0
        self._closed = False
        _runtime_inc("active_hooks", 1)

    def check(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise _Cancelled()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            _runtime_inc("active_hooks", -1)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class _GradScope:
    """Tracks a bounded torch.enable_grad scope; clears model grads on exit."""

    def __init__(self, model: Any):
        self.model = model
        self._closed = False
        _runtime_inc("active_grad_scopes", 1)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            self._closed = True
            try:
                _clear_model_grads(self.model)
            finally:
                _runtime_inc("active_grad_scopes", -1)
        return False


# ------------------------------------------------------------------ tensor hooks
def _capture_hook(scope: _HookScope, capture: dict[tuple[str, int], torch.Tensor], capture_names: set[str]):
    def hook(name, li, x, slot):
        scope.check()
        scope.calls += 1
        if name in capture_names:
            skey = -1 if name == "embed" else int(slot)
            key = (name, skey)
            if key not in capture:
                capture[key] = x[0].detach().clone()
        scope.check()
        return x

    return hook


def _plain_hook(scope: _HookScope):
    def hook(name, li, x, slot):
        scope.check()
        scope.calls += 1
        scope.check()
        return x

    return hook


def _custom_hook(scope: _HookScope, fn):
    def hook(name, li, x, slot):
        scope.check()
        scope.calls += 1
        out = fn(name, li, x, slot)
        scope.check()
        return out

    return hook


def _apply_patch_op(x: torch.Tensor, op: Mapping[str, Any], hook: str) -> torch.Tensor:
    """Return x with clean source activations written at mapped target positions."""
    tgt_positions = [int(t) for t, _ in op["pos_map"]]
    src_positions = [int(s) for _, s in op["pos_map"]]
    clean = op["clean"]
    T = int(x.shape[1])
    if any(p < 0 or p >= T for p in tgt_positions):
        raise _err("failed", f"patch position out of range for {hook}", status=500, reason="patch_position_out_of_range")
    if any(p < 0 or p >= int(clean.shape[0]) for p in src_positions):
        raise _err("failed", f"source patch position out of range for {hook}", status=500, reason="patch_source_out_of_range")
    if hook == "z":
        y = x.clone()
        H, dh = int(x.shape[2]), int(x.shape[3])
        heads = list(range(H)) if op.get("heads") is None else [int(h) for h in op["heads"]]
        chans = list(range(dh)) if op.get("channels") is None else [int(c) for c in op["channels"]]
        hi = torch.tensor(heads, dtype=torch.long)
        ci = torch.tensor(chans, dtype=torch.long)
        for tp, sp in zip(tgt_positions, src_positions):
            # clean is [T, H, dh]
            y[0, tp, hi[:, None], ci[None, :]] = clean[sp][hi[:, None], ci[None, :]]
        return y
    D = int(x.shape[-1])
    chans = list(range(D)) if op.get("channels") is None else [int(c) for c in op["channels"]]
    flat_x = x.reshape(x.shape[0], T, D).clone()
    flat_clean = clean.reshape(clean.shape[0], D)
    if op.get("channels") is None:
        for tp, sp in zip(tgt_positions, src_positions):
            flat_x[0, tp] = flat_clean[sp]
    else:
        ci = torch.tensor(chans, dtype=torch.long)
        for tp, sp in zip(tgt_positions, src_positions):
            flat_x[0, tp, ci] = flat_clean[sp, ci]
    return flat_x.reshape_as(x)


def _patch_hook(scope: _HookScope, ops: Sequence[Mapping[str, Any]], capture: dict | None = None, capture_names: set[str] | None = None):
    def hook(name, li, x, slot):
        scope.check()
        scope.calls += 1
        if capture is not None and capture_names and name in capture_names and capture is not None:
            skey = -1 if name == "embed" else int(slot)
            key = (name, skey)
            if key not in capture:
                capture[key] = x[0].detach().clone()
        for op in ops:
            if op["hook"] != name:
                continue
            if name == "embed":
                slot_ok = True
            else:
                slot_ok = (int(op["slot"]) == int(slot)) if op.get("slot") is not None else True
            if not slot_ok:
                continue
            if any(
                (tgt, src) for tgt, src in op["pos_map"]
            ):
                x = _apply_patch_op(x, op, name)
        scope.check()
        return x

    return hook


def _ablation_hook(scope: _HookScope, op: Mapping[str, Any]):
    def hook(name, li, x, slot):
        scope.check()
        scope.calls += 1
        slot_ok = True if name == "embed" else (op.get("slot") is None or int(op["slot"]) == int(slot))
        if op["hook"] == name and slot_ok:
            x = _apply_ablation_op(x, op)
        scope.check()
        return x

    return hook


def _apply_ablation_op(x: torch.Tensor, op: Mapping[str, Any]) -> torch.Tensor:
    hook = op["hook"]
    positions = [int(p) for p in op["positions"]]
    if not positions:
        return x
    T = int(x.shape[1])
    if any(p < 0 or p >= T for p in positions):
        raise _err("failed", f"ablation position out of range for {hook}", status=500, reason="ablation_position_out_of_range")
    mode = str(op.get("mode") or "zero")
    factor = float(op.get("factor", 0.0))
    if hook == "z":
        H, dh = int(x.shape[2]), int(x.shape[3])
        heads = list(range(H)) if op.get("heads") is None else [int(h) for h in op["heads"]]
        chans = list(range(dh)) if op.get("channels") is None else [int(c) for c in op["channels"]]
        flat_idx = [h * dh + c for h in heads for c in chans]
        y = x.reshape(x.shape[0], T, H * dh).clone()
        D = H * dh
    else:
        D = int(x.shape[-1])
        chans = list(range(D)) if op.get("channels") is None else [int(c) for c in op["channels"]]
        flat_idx = list(chans)
        y = x.reshape(x.shape[0], T, D).clone()
    if not flat_idx:
        return x
    idx = torch.tensor(sorted(set(int(i) for i in flat_idx)), dtype=torch.long)
    pos = torch.tensor(positions, dtype=torch.long)
    sub = y[0][:, idx]  # [T, len(idx)]
    if mode == "zero":
        vals = torch.zeros((len(positions), int(idx.numel())), dtype=y.dtype, device=y.device)
    elif mode == "scale":
        vals = sub[pos] * factor
    elif mode == "mean":
        mu = sub.mean(dim=0, keepdim=True)
        vals = mu.expand(len(positions), int(idx.numel()))
    else:
        raise _err("invalid_request", f"unknown ablation mode {mode!r}", reason="invalid_ablation_mode")
    y[0, pos[:, None], idx[None, :]] = vals
    return y.reshape_as(x)


# ------------------------------------------------------------------ parse helpers
def _parse_int_list(raw: Any, name: str, *, min_v: int = 0, max_v: int | None = None, max_len: int = 256) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() == "all":
            return None
        parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
        try:
            vals = [int(p) for p in parts]
        except Exception:
            raise _err("invalid_request", f"{name} must be an integer list or 'all'", reason="invalid_integer_list", field=name)
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if isinstance(raw, float) and not raw.is_integer():
            raise _err("invalid_request", f"{name} must contain integers", reason="invalid_integer_list", field=name)
        vals = [int(raw)]
    elif isinstance(raw, (list, tuple)):
        vals = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or (isinstance(item, float) and not item.is_integer()):
                raise _err("invalid_request", f"{name} must contain integers", reason="invalid_integer_list", field=name)
            vals.append(int(item))
    else:
        raise _err("invalid_request", f"{name} must be an integer list or 'all'", reason="invalid_integer_list", field=name)
    if len(vals) > max_len:
        raise _err("oversized", f"{name} has too many entries ({len(vals)} > {max_len})", status=413, reason="selection_budget_exceeded", field=name)
    out = sorted(set(vals))
    for v in out:
        if v < min_v or (max_v is not None and v > max_v):
            raise _err("invalid_request", f"{name} value {v} outside [{min_v}, {max_v}]", reason="index_out_of_range", field=name, value=v)
    return out


def _parse_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    raise _err("invalid_request", "boolean field has invalid value", reason="invalid_boolean")


def _parse_int(raw: Any, name: str, default: int, *, min_v: int, max_v: int) -> int:
    if raw is None:
        return int(default)
    if isinstance(raw, bool) or isinstance(raw, float) and not raw.is_integer():
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    try:
        v = int(raw)
    except Exception:
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    if v < min_v or v > max_v:
        raise _err("invalid_request", f"{name}={v} outside [{min_v}, {max_v}]", reason="value_out_of_range", field=name, value=v)
    return v


def _encode_text(model: Any, tok: Any, text: Any, label: str) -> tuple[str, list[int], list[dict[str, Any]]]:
    if not isinstance(text, str) or not text.strip():
        raise _err("invalid_request", f"{label} prompt must be a non-empty string", reason="empty_prompt", field=label)
    if len(text) > MAX_CHARS:
        raise _err("oversized", f"{label} prompt is too long ({len(text)} > {MAX_CHARS} chars)", status=413, reason="prompt_too_long", field=label)
    try:
        ids = [int(i) for i in tok.encode(text)]
    except Exception as exc:
        raise _err("invalid_request", f"{label} prompt could not be tokenized: {type(exc).__name__}: {exc}", reason="tokenizer_failed", field=label)
    if not ids:
        raise _err("invalid_request", f"{label} prompt tokenized to zero tokens", reason="empty_tokenization", field=label)
    if len(ids) > MAX_TOKENS:
        raise _err(
            "oversized",
            f"{label} prompt tokenizes to {len(ids)} tokens; the isolated experiment limit is {MAX_TOKENS} tokens",
            status=413, reason="token_budget_exceeded", field=label, token_count=len(ids), max_tokens=MAX_TOKENS,
        )
    for tid in ids:
        if tid < 0 or tid >= int(model.V):
            raise _err("invalid_request", f"{label} token id {tid} is outside model vocabulary [0, {int(model.V)})", reason="token_id_out_of_vocab", field=label, token_id=tid)
    tokens = [{"index": i, "id": tid, "text": _tok_text(tok, tid), "special": _tok_info(tok, tid)["special"]} for i, tid in enumerate(ids)]
    return text, ids, tokens


def _parse_alignment(clean_ids: Sequence[int], corrupt_ids: Sequence[int], raw: Any, *, label: str) -> list[dict[str, Any]]:
    Tc, Tx = len(clean_ids), len(corrupt_ids)
    if raw is None:
        if Tc != Tx:
            raise _err(
                "invalid_request",
                f"{label}: clean and corrupted prompts tokenize to different lengths ({Tc} vs {Tx}); align tokens explicitly or choose prompts with matching tokenization",
                reason="token_mismatch", clean_len=Tc, corrupt_len=Tx,
                clean_tokens=[int(x) for x in clean_ids], corrupt_tokens=[int(x) for x in corrupt_ids],
                hint="Provide alignment as [source_position, target_position] pairs or change the prompts.",
            )
        pairs = [(i, i) for i in range(Tc)]
    else:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise _err("invalid_request", f"{label}: alignment must be a non-empty list of [source, target] pairs", reason="invalid_alignment")
        pairs = []
        for idx, item in enumerate(raw):
            if isinstance(item, Mapping):
                s, t = item.get("source"), item.get("target")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                s, t = item[0], item[1]
            else:
                raise _err("invalid_request", f"{label}: alignment entry {idx} must be [source, target]", reason="invalid_alignment")
            if isinstance(s, bool) or isinstance(t, bool) or not isinstance(s, (int, float)) or not isinstance(t, (int, float)) or not float(s).is_integer() or not float(t).is_integer():
                raise _err("invalid_request", f"{label}: alignment entry {idx} indices must be integers", reason="invalid_alignment")
            s, t = int(s), int(t)
            if s < 0 or s >= Tc or t < 0 or t >= Tx:
                raise _err("invalid_request", f"{label}: alignment pair ({s}, {t}) outside token ranges ({Tc}, {Tx})", reason="alignment_out_of_range", clean_len=Tc, corrupt_len=Tx)
            pairs.append((s, t))
        if len({t for _, t in pairs}) != len(pairs):
            raise _err("invalid_request", f"{label}: alignment maps more than one source onto the same target position", reason="duplicate_alignment_target")
        if len({s for s, _ in pairs}) != len(pairs):
            raise _err("invalid_request", f"{label}: alignment uses the same source position twice", reason="duplicate_alignment_source")
        pairs = sorted(pairs, key=lambda x: x[1])
    return [{"source": int(s), "target": int(t)} for s, t in pairs]


def _resolve_single_token(model: Any, tok: Any, raw: Any, field: str, *, allow_none: bool = True) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if allow_none:
            return None
        raise _err("invalid_request", f"{field} is required", reason="missing_target", field=field)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be a token string or id", reason="invalid_token", field=field)
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not raw.is_integer():
            raise _err("invalid_request", f"{field} token id must be an integer", reason="invalid_token", field=field)
        tid = int(raw)
        if tid < 0 or tid >= int(model.V):
            raise _err("invalid_request", f"{field} token id {tid} outside vocabulary [0, {int(model.V)})", reason="token_out_of_vocab", field=field)
        return tid
    if isinstance(raw, Mapping):
        if raw.get("id") is not None:
            return _resolve_single_token(model, tok, int(raw["id"]), field, allow_none=False)
        raw = raw.get("text")
        if raw is None:
            if allow_none:
                return None
            raise _err("invalid_request", f"{field} object must have id or text", reason="invalid_token", field=field)
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{field} must be a token string or id", reason="invalid_token", field=field)
    text = raw.strip()
    if not text:
        if allow_none:
            return None
        raise _err("invalid_request", f"{field} is required", reason="missing_target", field=field)
    candidates = []
    # Prefer the leading-space single-token form used by byte-level BPE chat tokenizers.
    if not text.startswith(" "):
        candidates.append(" " + text)
    candidates.append(text)
    encoded_attempts = []
    for cand in candidates:
        try:
            ids = [int(i) for i in tok.encode(cand)]
        except Exception:
            ids = []
        encoded_attempts.append({"text": cand, "ids": ids, "pieces": [_tok_text(tok, i) for i in ids]})
        if len(ids) == 1:
            tid = int(ids[0])
            if tid < 0 or tid >= int(model.V):
                raise _err("invalid_request", f"{field} token id {tid} outside vocabulary [0, {int(model.V)})", reason="token_out_of_vocab", field=field)
            return tid
    # Numeric strings are accepted as explicit token ids when no single-text form matches.
    if text.lstrip("-").isdigit():
        tid = int(text)
        if 0 <= tid < int(model.V):
            return tid
    raise _err(
        "invalid_request",
        f"{field} {raw!r} does not tokenize to a single token; provide a single-token string or an explicit token id",
        reason="target_not_single_token", field=field, attempts=encoded_attempts,
    )


def _component_dim(model: Any, component: str) -> int:
    if component == "act":
        return int(model.ff)
    if component == "z":
        return int(model.dh)
    return int(model.d)


def _normalize_kind(raw: Any) -> str:
    kind = str(raw or "").strip().lower()
    aliases = {
        "patch": "patch_grid",
        "patching": "patch_grid",
        "ablation_grid": "ablation",
        "path": "patch_path",
        "path_patch": "patch_path",
        "patch_path": "patch_path",
        "grad": "gradient_x_input",
        "gradient": "gradient_x_input",
        "grad_x_input": "gradient_x_input",
        "ig": "integrated_gradients",
        "integrated_gradient": "integrated_gradients",
        "direct": "direct_attribution",
        "dla": "direct_attribution",
    }
    kind = aliases.get(kind, kind)
    if kind not in KINDS:
        raise _err("invalid_request", f"unknown experiment kind {raw!r}", reason="invalid_experiment_kind", allowed=list(KINDS))
    return kind


def _component(raw: Any, kind: str) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if kind == "patch_grid":
            return "resid_pre"
        return "resid_post"
    comp = str(raw).strip().lower()
    if comp not in COMPONENTS:
        raise _err("invalid_request", f"unknown component {comp!r}", reason="invalid_component", allowed=list(COMPONENTS))
    return comp


def _json_target(model: Any, tok: Any, tid: int | None) -> dict[str, Any] | None:
    if tid is None:
        return None
    return _tok_info(tok, int(tid))


# --------------------------------------------------------------- plan preparation
def prepare_experiment(model: Any, tok: Any, raw: Mapping[str, Any], *, max_runs: int | None = None) -> dict[str, Any]:
    """Validate an explicit experiment spec and build bounded work units (no forwards)."""
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "experiment must be an object", reason="invalid_experiment")
    spec = dict(raw)
    kind = _normalize_kind(spec.get("kind"))
    evidence = KIND_EVIDENCE[kind]
    eff_max_runs = int(MAX_RUNS if max_runs is None else max_runs)
    if eff_max_runs < 1 or eff_max_runs > MAX_RUNS:
        raise _err("invalid_request", f"max_runs must be in 1..{MAX_RUNS}", reason="value_out_of_range", field="max_runs")
    if spec.get("max_runs") is not None:
        req_max = _parse_int(spec.get("max_runs"), "max_runs", eff_max_runs, min_v=1, max_v=MAX_RUNS)
        eff_max_runs = min(eff_max_runs, req_max)

    # ---- prompts & explicit source/target alignment
    clean_raw = spec.get("clean")
    corrupt_raw = spec.get("corrupt")
    clean_text, clean_ids, clean_tokens = _encode_text(model, tok, clean_raw, "clean")
    corrupt_text, corrupt_ids, corrupt_tokens = _encode_text(model, tok, corrupt_raw, "corrupt")
    primary_align = _parse_alignment(clean_ids, corrupt_ids, spec.get("alignment"), label="primary example")
    extras_raw = spec.get("examples") or []
    if not isinstance(extras_raw, (list, tuple)):
        raise _err("invalid_request", "examples must be a list of {clean, corrupt, alignment?} objects", reason="invalid_examples")
    if len(extras_raw) > MAX_EXAMPLES - 1:
        raise _err("invalid_request", f"at most {MAX_EXAMPLES} examples are allowed", reason="examples_budget_exceeded", max_examples=MAX_EXAMPLES)
    examples_internal: list[dict[str, Any]] = []

    def _make_example(idx: int, label: str, ct: str, cids: list[int], ctoks: list[dict], xt: str, xids: list[int], xtoks: list[dict], align: list[dict]) -> dict[str, Any]:
        src_of_tgt = {int(a["target"]): int(a["source"]) for a in align}
        return {
            "index": idx, "label": label,
            "clean_text": ct, "corrupt_text": xt,
            "clean_ids": [int(i) for i in cids], "corrupt_ids": [int(i) for i in xids],
            "clean_tokens": ctoks, "corrupt_tokens": xtoks,
            "alignment": align, "src_of_tgt": src_of_tgt,
            "clean_len": len(cids), "corrupt_len": len(xids),
        }

    examples_internal.append(_make_example(0, "primary", clean_text, clean_ids, clean_tokens, corrupt_text, corrupt_ids, corrupt_tokens, primary_align))
    for ex_i, raw_ex in enumerate(extras_raw, start=1):
        if not isinstance(raw_ex, Mapping):
            raise _err("invalid_request", f"examples[{ex_i}] must be an object", reason="invalid_examples")
        if raw_ex.get("clean") is None or raw_ex.get("corrupt") is None:
            raise _err("invalid_request", f"examples[{ex_i}] requires clean and corrupt strings", reason="invalid_examples")
        _, e_clean_ids, e_clean_tokens = _encode_text(model, tok, raw_ex.get("clean"), f"examples[{ex_i}].clean")
        _, e_corrupt_ids, e_corrupt_tokens = _encode_text(model, tok, raw_ex.get("corrupt"), f"examples[{ex_i}].corrupt")
        e_align = _parse_alignment(e_clean_ids, e_corrupt_ids, raw_ex.get("alignment"), label=f"examples[{ex_i}]")
        examples_internal.append(_make_example(
            ex_i, str(raw_ex.get("label") or f"example {ex_i}"),
            str(raw_ex.get("clean")), e_clean_ids, e_clean_tokens,
            str(raw_ex.get("corrupt")), e_corrupt_ids, e_corrupt_tokens, e_align,
        ))

    # ---- target / alternative token (logit or margin)
    target_raw = spec.get("target")
    if spec.get("target_id") is not None:
        target_raw = spec.get("target_id")
    alt_raw = spec.get("alt")
    if spec.get("alt_id") is not None:
        alt_raw = spec.get("alt_id")
    target_id = _resolve_single_token(model, tok, target_raw, "target", allow_none=True)
    alt_id = _resolve_single_token(model, tok, alt_raw, "alt", allow_none=True)
    if alt_id is not None and alt_id == target_id:
        raise _err("invalid_request", "target and alt resolve to the same token id; a margin requires two distinct tokens", reason="identical_margin_tokens", target_id=target_id)
    target_spec = {
        "mode": "explicit" if target_id is not None else "auto_clean_argmax",
        "target_id": target_id, "alt_id": alt_id,
        "score_kind": "margin" if alt_id is not None else "logit",
    }

    # ---- graph plan slots (authoritative, session-independent snapshot)
    plan_slots_all = []
    for idx, p in enumerate(model.graph_plan(dict(model.knobs))):
        plan_slots_all.append({
            "slot": int(p.get("slot", idx)),
            "slot_id": str(p.get("slot_id") or f"slot-{idx}"),
            "source": int(p["source"]),
            "occurrence": int(p.get("occurrence", 0)),
        })
    if not plan_slots_all:
        raise _err("failed", "model graph plan is empty", status=500, reason="empty_graph_plan")
    n_slots = len(plan_slots_all)

    def _slots(raw_slots: Any, *, default_all: bool = True) -> list[int]:
        vals = _parse_int_list(raw_slots, "slots", min_v=0, max_v=n_slots - 1, max_len=MAX_PATH_STEPS if kind == "patch_path" else MAX_CELLS)
        if vals is None:
            if not default_all:
                return [0]
            if n_slots > MAX_PATH_STEPS and kind == "patch_path":
                raise _err("oversized", f"path patch selects all {n_slots} slots; choose at most {MAX_PATH_STEPS} slots", status=413, reason="selection_budget_exceeded")
            if n_slots > MAX_CELLS:
                raise _err("oversized", "select a bounded set of layer slots", status=413, reason="selection_budget_exceeded")
            return list(range(n_slots))
        if not vals:
            raise _err("invalid_request", "slots selection is empty", reason="empty_selection", field="slots")
        return vals

    def _heads(raw_heads: Any, default_all: bool = False) -> list[int] | None:
        vals = _parse_int_list(raw_heads, "heads", min_v=0, max_v=int(model.H) - 1, max_len=int(model.H))
        if vals is None and default_all:
            return list(range(int(model.H)))
        if vals is not None and not vals:
            raise _err("invalid_request", "heads selection is empty", reason="empty_selection", field="heads")
        return vals

    def _positions(raw_positions: Any, ex: dict[str, Any], *, target_side: bool) -> list[int] | None:
        vals = _parse_int_list(raw_positions, "positions", min_v=0, max_v=MAX_TOKENS - 1, max_len=MAX_TOKENS)
        if vals is None:
            return None
        if not vals:
            raise _err("invalid_request", "positions selection is empty", reason="empty_selection", field="positions")
        if target_side:
            bad = [p for p in vals if p not in ex["src_of_tgt"]]
            if bad:
                raise _err("invalid_request", f"positions {bad} are not aligned between clean and corrupted prompts", reason="unaligned_position", positions=bad, aligned=sorted(ex["src_of_tgt"].keys()))
        else:
            bad = [p for p in vals if p < 0 or p >= ex["clean_len"]]
            if bad:
                raise _err("invalid_request", f"positions {bad} are outside clean token range [0, {ex['clean_len']})", reason="position_out_of_range", positions=bad)
        return vals

    def _channels(raw_channels: Any, component: str, *, default_first: int | None = None) -> list[int] | None:
        dim = _component_dim(model, component)
        vals = _parse_int_list(raw_channels, "channels", min_v=0, max_v=dim - 1, max_len=min(dim, MAX_CELLS))
        if vals is None and default_first is not None:
            return list(range(min(int(default_first), dim)))
        if vals is not None and not vals:
            raise _err("invalid_request", "channels selection is empty", reason="empty_selection", field="channels")
        return vals

    def _validate_example_positions(examples: list[dict[str, Any]], sides: set[int]) -> None:
        raw_pos = spec.get("positions")
        for ex in examples:
            patch_positions = _positions(raw_pos, ex, target_side=True) if 1 in sides else None
            clean_positions = _positions(raw_pos, ex, target_side=False) if 0 in sides else None
            if patch_positions is None:
                patch_positions = sorted(ex["src_of_tgt"].keys())
            if clean_positions is None:
                clean_positions = list(range(ex["clean_len"]))
            ex["patch_positions"] = sorted(patch_positions)
            ex["ablation_positions"] = sorted(clean_positions)

    component = _component(spec.get("component"), kind)
    axis = str(spec.get("axis") or ("slot_position" if kind in ("patch_grid", "ablation") else "components" if kind == "direct_attribution" else "slot_position")).strip().lower()
    if kind in ("patch_grid", "ablation"):
        if axis not in GRID_AXES:
            raise _err("invalid_request", f"unknown grid axis {axis!r}", reason="invalid_axis", allowed=list(GRID_AXES))
        if axis == "slot_head" and component != "z":
            raise _err("invalid_request", "slot_head grid requires component 'z' (attention heads)", reason="axis_component_mismatch", axis=axis, component=component)
        if axis == "slot_channel" and component == "z":
            raise _err("invalid_request", "slot_channel grid requires a channel-bearing component (not 'z'); use slot_head for heads", reason="axis_component_mismatch", axis=axis, component=component)
    if kind == "direct_attribution" and axis not in DIRECT_AXES:
        raise _err("invalid_request", f"unknown direct attribution axis {axis!r}", reason="invalid_axis", allowed=list(DIRECT_AXES))

    if kind in ("patch_grid", "patch_path"):
        _validate_example_positions(examples_internal, {1})
    elif kind in ("ablation", "gradient_x_input", "integrated_gradients"):
        _validate_example_positions(examples_internal, {0})
    else:
        _validate_example_positions(examples_internal, set())

    # ---- builder state
    cells: list[dict[str, Any]] = []
    capture_hooks: set[str] = set(_DIRECT_CAPTURE)
    grid_spec: dict[str, Any] = {}
    normalized: dict[str, Any] = {
        "kind": kind,
        "evidence": evidence,
        "component": component,
        "target": target_spec,
        "max_runs": eff_max_runs,
        "limits": {
            "max_tokens": MAX_TOKENS, "max_examples": MAX_EXAMPLES, "max_cells": MAX_CELLS,
            "max_path_steps": MAX_PATH_STEPS, "max_ig_steps": MAX_IG_STEPS, "max_runs": MAX_RUNS,
            "effective_max_runs": eff_max_runs, "denominator_epsilon": DENOM_EPS,
        },
        "examples_count": len(examples_internal),
        "example_labels": [ex["label"] for ex in examples_internal],
    }
    assumptions: list[str] = []
    estimated_evals = 0
    E_n = len(examples_internal)
    total_units = 0
    unit_defs: list[dict[str, Any]] = []

    if kind in ("patch_grid", "ablation"):
        normalized["axis"] = axis
        slots = _slots(spec.get("slots", spec.get("layers")))
        heads_sel = _heads(spec.get("heads"))
        # positions differ per example; use primary for validation and grid labels
        primary = examples_internal[0]
        if kind == "patch_grid":
            positions_primary = _positions(spec.get("positions"), primary, target_side=True)
            if positions_primary is None:
                positions_primary = sorted(primary["src_of_tgt"].keys())
            normalized["positions"] = positions_primary
        else:
            positions_primary = _positions(spec.get("positions"), primary, target_side=False)
            if positions_primary is None:
                positions_primary = list(range(primary["clean_len"]))
            normalized["positions"] = positions_primary
        channels_sel = _channels(spec.get("channels"), component, default_first=(8 if axis == "slot_channel" else None))
        normalized["channels"] = channels_sel
        normalized["slots"] = slots
        normalized["heads"] = heads_sel
        if kind == "ablation":
            abl_mode = str(spec.get("mode") or spec.get("ablation_mode") or "zero").strip().lower()
            if abl_mode not in ABLATION_MODES:
                raise _err("invalid_request", f"unknown ablation mode {abl_mode!r}", reason="invalid_ablation_mode", allowed=list(ABLATION_MODES))
            factor = float(spec.get("factor", 0.0 if abl_mode in ("zero", "scale") else 1.0))
            if not math.isfinite(factor):
                raise _err("invalid_request", "ablation factor must be finite", reason="nonfinite_value", field="factor")
            normalized["ablation_mode"] = abl_mode
            normalized["factor"] = factor
        # build rows/cols
        rows = []
        for s in slots:
            ps = plan_slots_all[s]
            rows.append({
                "slot": s, "slot_id": ps["slot_id"], "source_layer": ps["source"],
                "label": f"slot {s}·{ps['slot_id']} → L{ps['source']}",
            })
        cols: list[dict[str, Any]] = []
        if axis == "slot_position":
            for p in positions_primary:
                token = primary["corrupt_tokens"][p] if kind == "patch_grid" and p < len(primary["corrupt_tokens"]) else (primary["clean_tokens"][p] if p < len(primary["clean_tokens"]) else {"text": "?"})
                if kind == "patch_grid":
                    src_p = primary["src_of_tgt"].get(p)
                    st = primary["clean_tokens"][src_p]["text"] if src_p is not None and src_p < len(primary["clean_tokens"]) else "?"
                else:
                    st = None
                cols.append({
                    "label": f"{p}:{token['text']}" + (f" ← {st}" if st is not None and st != token["text"] else ""),
                    "position": int(p), "token": token["text"], "source_token": st,
                })
        elif axis == "slot_head":
            hlist = heads_sel if heads_sel is not None else list(range(int(model.H)))
            for h in hlist:
                cols.append({"label": f"h{h}", "head": int(h)})
            normalized["heads"] = hlist
        else:  # slot_channel
            for c in channels_sel or []:
                cols.append({"label": f"c{c}", "channel": int(c)})
        if len(rows) * len(cols) > MAX_CELLS:
            raise _err(
                "oversized",
                f"grid has {len(rows)}×{len(cols)}={len(rows) * len(cols)} cells, exceeding the bounded limit of {MAX_CELLS}",
                status=413, reason="sweep_budget_exceeded", cells=len(rows) * len(cols), max_cells=MAX_CELLS,
                rows=len(rows), cols=len(cols),
            )
        for ri, row in enumerate(rows):
            for coi, col in enumerate(cols):
                if axis == "slot_position":
                    cell_id = f"grid|{kind}|slot:{row['slot']}|pos:{col['position']}"
                    pos_mode = "col"
                    col_pos = int(col["position"])
                    col_head = None
                    col_channel = None
                elif axis == "slot_head":
                    cell_id = f"grid|{kind}|slot:{row['slot']}|head:{col['head']}"
                    pos_mode = "selected"
                    col_pos = None
                    col_head = int(col["head"])
                    col_channel = None
                else:
                    cell_id = f"grid|{kind}|slot:{row['slot']}|channel:{col['channel']}"
                    pos_mode = "selected"
                    col_pos = None
                    col_head = None
                    col_channel = int(col["channel"])
                cell = {
                    "cell_index": len(cells), "id": cell_id, "kind": "grid_cell",
                    "row_index": ri, "col_index": coi,
                    "row": row, "col": col,
                    "hook": component, "slot": int(row["slot"]),
                    "slot_id": row["slot_id"], "source_layer": int(row["source_layer"]),
                    "position_mode": pos_mode, "col_position": col_pos,
                    "head": col_head, "channel": col_channel,
                    "heads": heads_sel if component == "z" else None,
                    "channels": channels_sel,
                }
                if kind == "ablation":
                    cell["ablation_mode"] = normalized["ablation_mode"]
                    cell["factor"] = normalized["factor"]
                cells.append(cell)
                for ei in range(E_n):
                    unit_defs.append({"index": len(unit_defs), "cell_index": cell["cell_index"], "example_index": ei, "kind": "cell"})
        capture_hooks.add(component)
        grid_spec = {
            "rows": rows, "cols": cols, "rows_axis": "slot",
            "cols_axis": {"slot_position": "position", "slot_head": "head", "slot_channel": "channel"}[axis],
            "axis_labels": (
                ["target token position", "layer slot", "unused"] if axis == "slot_position"
                else [("head" if axis == "slot_head" else "channel"), "layer slot", "unused"]
            ),
        }
        if axis == "slot_position":
            assumptions.append("Grid labels show target token position (and clean source token where aligned); context token nodes use the same column positions.")
        if kind == "ablation":
            assumptions.append(
                "Ablation modifies only the selected component slice in a clean isolated forward pass; 'mean' replaces selected entries with the mean over all token positions of that tensor; 'delta' = ablated score - clean score; 'normalized' divides by the clean-corrupt denominator when it is nonzero."
            )
        else:
            assumptions.append(
                "Patching copies clean activations into the corrupted run at the selected aligned target positions; 'delta' = patched score - corrupt score; recovery = delta / (clean score - corrupt score) and is null when |denominator| <= 1e-9."
            )

    elif kind == "patch_path":
        raw_steps = spec.get("path") if spec.get("path") is not None else spec.get("steps")
        steps_internal: list[dict[str, Any]] = []
        primary = examples_internal[0]
        if raw_steps is not None:
            if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
                raise _err("invalid_request", "path must be a non-empty list of patch steps", reason="invalid_path")
            if len(raw_steps) > MAX_PATH_STEPS:
                raise _err("oversized", f"path has {len(raw_steps)} steps > {MAX_PATH_STEPS}", status=413, reason="sweep_budget_exceeded")
            for i, st in enumerate(raw_steps):
                if not isinstance(st, Mapping):
                    raise _err("invalid_request", f"path[{i}] must be an object", reason="invalid_path")
                comp_i = _component(st.get("component", st.get("hook", component)), kind)
                if comp_i not in COMPONENTS:
                    raise _err("invalid_request", f"path[{i}] has unknown component", reason="invalid_component")
                slots_i = _parse_int_list(st.get("slot", st.get("slots")), f"path[{i}].slot", min_v=0, max_v=n_slots - 1, max_len=1)
                if slots_i is None or len(slots_i) != 1:
                    raise _err("invalid_request", f"path[{i}] requires exactly one slot", reason="invalid_path")
                slot_i = slots_i[0]
                pos_i = _parse_int_list(st.get("positions"), f"path[{i}].positions", min_v=0, max_v=MAX_TOKENS - 1, max_len=MAX_TOKENS)
                heads_i = _parse_int_list(st.get("heads"), f"path[{i}].heads", min_v=0, max_v=int(model.H) - 1, max_len=int(model.H))
                channels_i = None
                ch_raw = st.get("channels")
                if ch_raw is not None:
                    dim_i = _component_dim(model, comp_i)
                    channels_i = _parse_int_list(ch_raw, f"path[{i}].channels", min_v=0, max_v=dim_i - 1, max_len=dim_i)
                ps = plan_slots_all[slot_i]
                step = {
                    "kind": "path_step", "step_index": i, "id": f"path|step:{i}",
                    "hook": comp_i, "slot": int(slot_i), "slot_id": ps["slot_id"], "source_layer": int(ps["source"]),
                    "positions": pos_i, "heads": heads_i, "channels": channels_i,
                }
                steps_internal.append(step)
                capture_hooks.add(comp_i)
        else:
            slots = _slots(spec.get("slots", spec.get("layers")))
            if len(slots) > MAX_PATH_STEPS:
                raise _err("oversized", f"path has {len(slots)} steps > {MAX_PATH_STEPS}", status=413, reason="sweep_budget_exceeded")
            positions_primary = _positions(spec.get("positions"), primary, target_side=True)
            heads_sel = _heads(spec.get("heads"))
            channels_sel = _channels(spec.get("channels"), component)
            for i, s in enumerate(slots):
                ps = plan_slots_all[s]
                steps_internal.append({
                    "kind": "path_step", "step_index": i, "id": f"path|step:{i}",
                    "hook": component, "slot": int(s), "slot_id": ps["slot_id"], "source_layer": int(ps["source"]),
                    "positions": positions_primary, "heads": heads_sel if component == "z" else None,
                    "channels": channels_sel,
                })
            normalized["slots"] = slots
            normalized["heads"] = heads_sel
            normalized["channels"] = channels_sel
            if positions_primary is not None:
                normalized["positions"] = positions_primary
            capture_hooks.add(component)
        for st in steps_internal:
            cells.append(st)
            for ei in range(E_n):
                unit_defs.append({"index": len(unit_defs), "cell_index": len([c for c in cells]) - 1, "example_index": ei, "kind": "path_prefix", "prefix_len": st["step_index"] + 1})
        grid_spec = {
            "rows": [{"label": "cumulative path", "slot": None}],
            "cols": [{"label": f"step {st['step_index']}: {st['hook']}@{st['slot_id']}", "step": st["step_index"], "slot": st["slot"]} for st in steps_internal],
            "rows_axis": "path", "cols_axis": "step",
            "axis_labels": ["path step", "unused", "unused"],
        }
        normalized["steps"] = [{"component": st["hook"], "slot": st["slot"], "slot_id": st["slot_id"], "source_layer": st["source_layer"], "positions": st["positions"], "heads": st["heads"], "channels": st["channels"]} for st in steps_internal]
        assumptions.append(
            "Path-restricted patching evaluates cumulative prefixes of the listed patch steps, one isolated forward pass per prefix; each step copies clean activations into the corrupted run at aligned target positions. Incremental deltas are derived differences of independently measured prefixes."
        )

    elif kind == "gradient_x_input":
        positions_primary = _positions(spec.get("positions"), examples_internal[0], target_side=False)
        if positions_primary is None:
            positions_primary = list(range(examples_internal[0]["clean_len"]))
        normalized["positions"] = positions_primary
        check_grad = _parse_bool(spec.get("check_gradient"), False)
        check_dims = _parse_int(spec.get("check_dims"), "check_dims", 2, min_v=1, max_v=MAX_CHECK_DIMS) if check_grad else 0
        normalized["check_gradient"] = check_grad
        normalized["check_dims"] = check_dims
        for pos in positions_primary:
            if pos >= examples_internal[0]["clean_len"]:
                raise _err("invalid_request", f"positions {pos} outside clean tokens", reason="position_out_of_range")
            tok_p = examples_internal[0]["clean_tokens"][pos]
            cells.append({"cell_index": len(cells), "id": f"grad|token:{pos}", "kind": "token", "position": int(pos), "token": tok_p["text"], "token_id": tok_p["id"], "col_index": positions_primary.index(pos)})
        for ei in range(E_n):
            unit_defs.append({"index": len(unit_defs), "cell_index": None, "example_index": ei, "kind": "attribution_all"})
        grid_spec = {
            "rows": [{"label": "gradient × input"}],
            "cols": [{"label": f"{c['position']}:{c['token']}", "position": c["position"], "token": c["token"]} for c in cells],
            "rows_axis": "attribution", "cols_axis": "token",
            "axis_labels": ["token position", "stage", "unused"],
        }
        assumptions.append(
            "Gradient × input is the local first-order product (d score / d embedding) × embedding at the explicit clean input; it is a local linear estimate, not a measured intervention and does not include a baseline constant."
        )
        if check_grad:
            assumptions.append("Finite-difference check compares autograd embedding gradients against central differences (two extra isolated forwards per checked dimension).")

    elif kind == "integrated_gradients":
        positions_primary = _positions(spec.get("positions"), examples_internal[0], target_side=False)
        if positions_primary is None:
            positions_primary = list(range(examples_internal[0]["clean_len"]))
        steps = _parse_int(spec.get("steps"), "steps", 16, min_v=1, max_v=MAX_IG_STEPS)
        baseline = str(spec.get("baseline") or "zero_embedding").strip().lower()
        baseline_aliases = {"zero": "zero_embedding", "mean": "mean_embedding", "eos": "eos_token"}
        baseline = baseline_aliases.get(baseline, baseline)
        if baseline not in BASELINES:
            raise _err("invalid_request", f"unknown integrated-gradients baseline {baseline!r}", reason="invalid_baseline", allowed=list(BASELINES))
        btid = None
        if baseline == "eos_token":
            raw_b = spec.get("baseline_token_id")
            if raw_b is not None:
                btid = _resolve_single_token(model, tok, raw_b, "baseline_token_id", allow_none=False)
            else:
                btid = int(getattr(tok, "eos_id", 0) or 0)
                if btid < 0 or btid >= int(model.V):
                    btid = 0
        normalized["positions"] = positions_primary
        normalized["steps"] = steps
        normalized["baseline"] = baseline
        normalized["baseline_token_id"] = btid
        for pos in positions_primary:
            if pos >= examples_internal[0]["clean_len"]:
                raise _err("invalid_request", f"positions {pos} outside clean tokens", reason="position_out_of_range")
            tok_p = examples_internal[0]["clean_tokens"][pos]
            cells.append({"cell_index": len(cells), "id": f"ig|token:{pos}", "kind": "token", "position": int(pos), "token": tok_p["text"], "token_id": tok_p["id"], "col_index": positions_primary.index(pos)})
        for ei in range(E_n):
            unit_defs.append({"index": len(unit_defs), "cell_index": None, "example_index": ei, "kind": "attribution_all"})
        grid_spec = {
            "rows": [{"label": "integrated gradients"}],
            "cols": [{"label": f"{c['position']}:{c['token']}", "position": c["position"], "token": c["token"]} for c in cells],
            "rows_axis": "attribution", "cols_axis": "token",
            "axis_labels": ["token position", "stage", "unused"],
        }
        assumptions.append(
            f"Integrated gradients uses {steps} midpoint Riemann samples along the straight path from the chosen {baseline} baseline to the clean input embeddings at the same token positions; completeness error = sum(attributions) - (F(input) - F(baseline)) is reported."
        )

    else:  # direct_attribution
        normalized["axis"] = axis
        slots = _slots(spec.get("slots", spec.get("layers")))
        heads_sel = _heads(spec.get("heads"))
        channels_sel = _channels(spec.get("channels"), "resid_post", default_first=8)
        normalized["slots"] = slots
        normalized["heads"] = heads_sel
        normalized["channels"] = channels_sel
        if axis == "components":
            comp_defs: list[dict[str, Any]] = [{"label": "embed", "slot": None, "part": "embed"}]
            for s in slots:
                ps = plan_slots_all[s]
                comp_defs.append({"label": f"slot {s}·{ps['slot_id']} attn", "slot": s, "slot_id": ps["slot_id"], "source_layer": ps["source"], "part": "attn"})
                comp_defs.append({"label": f"slot {s}·{ps['slot_id']} mlp", "slot": s, "slot_id": ps["slot_id"], "source_layer": ps["source"], "part": "mlp"})
            for ci, cd in enumerate(comp_defs):
                cells.append({
                    "cell_index": len(cells), "id": f"direct|embed" if cd["part"] == "embed" else f"direct|slot:{cd['slot']}|{cd['part']}",
                    "kind": "direct_component", "col_index": ci, "row_index": 0,
                    "slot": cd.get("slot"), "slot_id": cd.get("slot_id"), "source_layer": cd.get("source_layer"),
                    "part": cd["part"], "token": None,
                })
            grid_spec = {"rows": [{"label": "clean input"}], "cols": [{"label": cd["label"], "part": cd["part"], "slot": cd.get("slot")} for cd in comp_defs], "rows_axis": "attribution", "cols_axis": "component", "axis_labels": ["component", "unused", "unused"]}
        elif axis == "head":
            hlist = heads_sel if heads_sel is not None else list(range(int(model.H)))
            normalized["heads"] = hlist
            if len(slots) * len(hlist) > MAX_CELLS:
                raise _err("oversized", f"direct attribution grid has {len(slots)}×{len(hlist)} cells > {MAX_CELLS}", status=413, reason="sweep_budget_exceeded")
            for ri, s in enumerate(slots):
                ps = plan_slots_all[s]
                for coi, h in enumerate(hlist):
                    cells.append({
                        "cell_index": len(cells), "id": f"direct|slot:{s}|head:{h}", "kind": "direct_head",
                        "row_index": ri, "col_index": coi, "slot": int(s), "slot_id": ps["slot_id"], "source_layer": int(ps["source"]),
                        "head": int(h), "col_value": int(h),
                    })
            grid_spec = {"rows": [{"label": f"slot {s}·{plan_slots_all[s]['slot_id']} → L{plan_slots_all[s]['source']}", "slot": s, "slot_id": plan_slots_all[s]["slot_id"], "source_layer": plan_slots_all[s]["source"]} for s in slots], "cols": [{"label": f"h{h}", "head": h} for h in hlist], "rows_axis": "slot", "cols_axis": "head", "axis_labels": ["head", "layer slot", "unused"]}
        else:  # channel
            chans = channels_sel or list(range(min(8, int(model.d))))
            normalized["channels"] = chans
            if len(slots) * len(chans) > MAX_CELLS:
                raise _err("oversized", f"direct attribution grid has {len(slots)}×{len(chans)} cells > {MAX_CELLS}", status=413, reason="sweep_budget_exceeded")
            for ri, s in enumerate(slots):
                ps = plan_slots_all[s]
                for coi, c in enumerate(chans):
                    cells.append({
                        "cell_index": len(cells), "id": f"direct|slot:{s}|channel:{c}", "kind": "direct_channel",
                        "row_index": ri, "col_index": coi, "slot": int(s), "slot_id": ps["slot_id"], "source_layer": int(ps["source"]),
                        "channel": int(c), "col_value": int(c),
                    })
            grid_spec = {"rows": [{"label": f"slot {s}·{plan_slots_all[s]['slot_id']} → L{plan_slots_all[s]['source']}", "slot": s, "slot_id": plan_slots_all[s]["slot_id"], "source_layer": plan_slots_all[s]["source"]} for s in slots], "cols": [{"label": f"c{c}", "channel": c} for c in chans], "rows_axis": "slot", "cols_axis": "channel", "axis_labels": ["channel", "layer slot", "unused"]}
        for ei in range(E_n):
            unit_defs.append({"index": len(unit_defs), "cell_index": None, "example_index": ei, "kind": "attribution_all"})
        assumptions.append(
            "Direct attribution is an additive decomposition of the clean run's target logit/margin into embedding + per-slot attention/MLP writes dot the final-normalization/unembedding direction at the last token; it is not a causal intervention and any remainder is reported as residual error."
        )

    # ---- cost estimate after all units defined
    total_units = len(unit_defs) if not (kind in ("gradient_x_input", "integrated_gradients", "direct_attribution")) else E_n
    base_evals = 2 * E_n  # clean capture + corrupt baseline for every example
    if kind in ("patch_grid", "ablation", "patch_path"):
        work_evals = len(unit_defs)
    elif kind == "gradient_x_input":
        work_evals = E_n + (2 * normalized.get("check_dims", 0) * E_n if normalized.get("check_gradient") else 0)
    elif kind == "integrated_gradients":
        work_evals = E_n * (1 + int(normalized["steps"]))  # baseline forward + steps per example
    else:
        work_evals = 0
    estimated_evals = base_evals + work_evals
    if estimated_evals > eff_max_runs:
        raise _err(
            "oversized",
            f"estimated cost {estimated_evals} forwards exceeds the bound of {eff_max_runs}",
            status=413, reason="sweep_budget_exceeded", estimated_evals=estimated_evals, max_runs=eff_max_runs,
        )
    normalized["estimated_evals"] = estimated_evals
    normalized["limits"]["estimated_evals"] = estimated_evals
    normalized["total_units"] = total_units

    # strip internal per-example texts? keep public example tokens/alignment for response
    examples_public = []
    for ex in examples_internal:
        alignment_public = []
        for i, a in enumerate(ex["alignment"]):
            s = ex["clean_tokens"][a["source"]]
            t = ex["corrupt_tokens"][a["target"]]
            alignment_public.append({
                "index": i, "source": a["source"], "target": a["target"],
                "source_token": s["text"], "source_id": s["id"],
                "target_token": t["text"], "target_id": t["id"],
                "same": bool(s["id"] == t["id"]),
            })
        unaligned_clean = sorted(set(range(ex["clean_len"])) - {a["source"] for a in ex["alignment"]})
        unaligned_corrupt = sorted(set(range(ex["corrupt_len"])) - {a["target"] for a in ex["alignment"]})
        examples_public.append({
            "index": ex["index"], "label": ex["label"],
            "clean_text": ex["clean_text"], "corrupt_text": ex["corrupt_text"],
            "clean_tokens": copy.deepcopy(ex["clean_tokens"]), "corrupt_tokens": copy.deepcopy(ex["corrupt_tokens"]),
            "alignment": alignment_public,
            "aligned_count": len(alignment_public),
            "unaligned_clean": unaligned_clean, "unaligned_corrupt": unaligned_corrupt,
            "patch_positions": ex["patch_positions"], "ablation_positions": ex["ablation_positions"],
            "tokenization_mismatch": len(ex["clean_ids"]) != len(ex["corrupt_ids"]),
        })
    plan = {
        "kind": kind, "evidence": evidence, "spec": normalized,
        "examples": examples_internal, "examples_public": examples_public,
        "target_spec": target_spec, "plan_slots": plan_slots_all,
        "cells": cells, "units": unit_defs, "total_units": total_units,
        "estimated_evals": estimated_evals, "max_runs": eff_max_runs,
        "capture_hooks": sorted(capture_hooks),
        "grid_spec": grid_spec,
        "assumptions": assumptions,
    }
    return plan


# ------------------------------------------------------------------- runner core
class ExperimentRunner:
    def __init__(
        self,
        model: Any,
        tok: Any,
        W: Mapping[str, torch.Tensor],
        knobs: Mapping[str, Any],
        norm_eps: Any,
        *,
        cancel_event: threading.Event | None = None,
        max_runs: int = MAX_RUNS,
        start_evals: int = 0,
        on_eval=None,
    ):
        self.model = model
        self.tok = tok
        self.W = dict(W)
        self.kn = copy.deepcopy(dict(knobs))
        self.norm_eps = copy.deepcopy(norm_eps) if norm_eps is not None else None
        self.cancel_event = cancel_event
        self.max_runs = int(max_runs)
        self.evals = int(start_evals)
        self.on_eval = on_eval

    def check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise _Cancelled()

    def _forward(self, ids: Sequence[int], hook_factory, *, grad: bool = False, grad_embeds: bool = False):
        self.check_cancel()
        if self.evals >= self.max_runs:
            raise _BudgetExceeded(self.evals, self.max_runs)
        self.evals += 1
        if self.on_eval is not None:
            self.on_eval(self.evals)
        ids_t = torch.tensor([[int(i) for i in ids]], dtype=torch.long)
        pos = torch.arange(len(ids), dtype=torch.float32)
        scope = _HookScope(self.cancel_event)
        try:
            with scope:
                hook = hook_factory(scope)
                if grad:
                    with torch.enable_grad():
                        out = self.model.forward(
                            ids_t, pos, weights=self.W, knobs=self.kn,
                            norm_eps_overrides=self.norm_eps, hook=hook,
                            logits="last", grad_embeds=bool(grad_embeds),
                        )
                else:
                    with torch.no_grad():
                        out = self.model.forward(
                            ids_t, pos, weights=self.W, knobs=self.kn,
                            norm_eps_overrides=self.norm_eps, hook=hook,
                            logits="last", grad_embeds=bool(grad_embeds),
                        )
                hook = None
            return out
        finally:
            scope.close()

    def forward_plain(self, ids: Sequence[int]):
        return self._forward(ids, lambda scope: _plain_hook(scope))

    def forward_capture(self, ids: Sequence[int], capture_names: set[str]):
        capture: dict[tuple[str, int], torch.Tensor] = {}
        out = self._forward(ids, lambda scope: _capture_hook(scope, capture, capture_names))
        return out, capture

    def forward_patch(self, ids: Sequence[int], ops: Sequence[Mapping[str, Any]]):
        return self._forward(ids, lambda scope: _patch_hook(scope, ops))

    def forward_ablation(self, ids: Sequence[int], op: Mapping[str, Any]):
        return self._forward(ids, lambda scope: _ablation_hook(scope, op))


def _embed_scale(knobs: Mapping[str, Any]) -> float:
    return float(knobs.get("embed_scale", 1.0))


def _final_logits_local(model: Any, h: torch.Tensor, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any]) -> torch.Tensor:
    bias = W.get("model.norm.bias") if model.norm_kind() == "layernorm" else None
    hf = model.norm_forward(
        h, W["model.norm.weight"], bias, kind=model.norm_kind(),
        eps=float(kn["rms_eps"]), enabled=bool(kn["final_norm"]),
    )
    U = W.get("lm_head.weight", W["model.embed_tokens.weight"])
    y = hf @ U.T
    b = W.get("lm_head.bias")
    if b is not None:
        y = y + b
    return y * float(kn["unembed_scale"])


def _score_from_logits(row: torch.Tensor, target_id: int, alt_id: int | None) -> float:
    if alt_id is None:
        return float(row[int(target_id)].detach().to(torch.float64).item())
    return float((row[int(target_id)] - row[int(alt_id)]).detach().to(torch.float64).item())


def _confidence(values: list[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and _finite(v) is not None]
    n = len(vals)
    out: dict[str, Any] = {"n": n, "values": [None if v is None else _finite(v) for v in values]}
    if n == 0:
        out.update({"mean": None, "std": None, "se": None, "ci95": None, "note": "no valid example values"})
        return out
    mean = sum(vals) / n
    if n < 2:
        out.update({"mean": mean, "std": None, "se": None, "ci95": None, "note": "single example; no cross-example confidence interval"})
        return out
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    std = math.sqrt(max(0.0, var))
    se = std / math.sqrt(n)
    out.update({
        "mean": mean, "std": std, "se": se,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "note": "sample std over examples; 95% CI uses a normal approximation (mean ± 1.96·SE)",
    })
    return out


def _agg_confidence(values: list[float | None]) -> dict[str, Any]:
    return _confidence(values)


def _is_zero_denom(denom: float | None) -> bool:
    return denom is None or not math.isfinite(denom) or abs(float(denom)) <= DENOM_EPS


def _recovery_value(score: float | None, corrupt: float | None, denom: float | None) -> float | None:
    if score is None or corrupt is None or _is_zero_denom(denom):
        return None
    return (float(score) - float(corrupt)) / float(denom)


# ------------------------------------------------------------- direct attribution
def _direct_attribution_for_example(
    model: Any, tok: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
    ex: dict[str, Any], clean_out: Any, capture: Mapping[tuple[str, int], torch.Tensor],
    target_id: int, alt_id: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    h_leaf = clean_out.h[0, -1].detach().clone().to(torch.float32).requires_grad_(True)
    score_h = None
    grad_u = None
    try:
        with _GradScope(model):
            with torch.enable_grad():
                logits_h = _final_logits_local(model, h_leaf.unsqueeze(0), W, kn)
                row = logits_h[0]
                score_h = row[int(target_id)] if alt_id is None else (row[int(target_id)] - row[int(alt_id)])
                grad_u = torch.autograd.grad(score_h, h_leaf, retain_graph=False, create_graph=False)[0]
    finally:
        try:
            h_leaf.grad = None
        except Exception:
            pass
    u = grad_u.detach().to(torch.float64)
    total = float(score_h.detach().to(torch.float64).item()) if score_h is not None else None
    clean_logits_score = _score_from_logits(clean_out.logits[0], target_id, alt_id)
    score_match_error = None if total is None else abs(total - clean_logits_score)
    components: list[dict[str, Any]] = []
    embed_vec = capture[("embed", -1)][-1].detach().to(torch.float64)
    embed_c = float(embed_vec @ u)
    components.append({"name": "embed", "slot": None, "part": "embed", "value": embed_c})
    head_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    for s, ps in enumerate(model.graph_plan(dict(kn))):
        src = int(ps["source"])
        attn_vec = capture[("attn_out", s)][-1].detach().to(torch.float64)
        attn_c = float(attn_vec @ u)
        mlp_vec = capture[("mlp_out", s)][-1].detach().to(torch.float64)
        mlp_c = float(mlp_vec @ u)
        z_s = capture[("z", s)][-1].detach().to(torch.float64)  # [H, dh]
        Wo = W[f"model.layers.{src}.self_attn.o_proj.weight"].detach().to(torch.float64)
        heads_vals: list[float] = []
        dh = int(model.dh)
        for h in range(int(model.H)):
            head_vec = z_s[h] @ Wo[:, h * dh:(h + 1) * dh].T
            hv = float(head_vec @ u)
            heads_vals.append(hv)
            head_rows.append({
                "slot": s, "slot_id": str(ps.get("slot_id") or f"slot-{s}"), "source_layer": src,
                "head": h, "value": hv,
            })
        components.append({"name": f"L{src} slot {s} attn", "slot": s, "part": "attn", "value": attn_c})
        components.append({"name": f"L{src} slot {s} mlp", "slot": s, "part": "mlp", "value": mlp_c})
        slot_rows.append({
            "slot": s, "slot_id": str(ps.get("slot_id") or f"slot-{s}"), "source_layer": src,
            "attn": attn_c, "mlp": mlp_c, "sum": attn_c + mlp_c,
            "heads": heads_vals, "heads_sum": sum(heads_vals),
        })
    accounted = sum(c["value"] for c in components)
    residual = None if total is None else float(total - accounted)
    residual_fraction = None if residual is None or total is None or abs(total) <= DENOM_EPS else abs(residual) / abs(total)
    public = {
        "evidence": EVIDENCE_DIRECT,
        "method": "additive_decomposition_through_final_norm_and_unembedding",
        "total": total,
        "clean_logits_score": clean_logits_score,
        "score_match_error": score_match_error,
        "components": components,
        "slots": slot_rows,
        "heads": head_rows,
        "accounted": accounted,
        "residual": residual,
        "residual_fraction": residual_fraction,
        "formula": "score = embed·u + Σ_slots(attn_out·u + mlp_out·u) + residual, where u = d(score)/d(final residual) at the clean last token",
        "assumptions": [
            "Additive decomposition through the final output direction at the current clean input; not a causal intervention.",
            "Head contributions use each slot's source layer o_proj slice dotted with the same u; remainder captures biases, residual scaling and any unaccounted writes.",
        ],
    }
    internal = {"u": u.detach().cpu(), "resid_post": capture.get(("resid_post", 0)), "u_note": "u shape [d]"}
    return public, internal


# ------------------------------------------------------------------ job class
class _Job:
    def __init__(self, job_id: str, plan: dict[str, Any], *, control_id: str, binding: dict[str, Any], scope: dict[str, Any], W: dict[str, torch.Tensor], knobs: dict[str, Any], norm_eps: Any, command_id: str | None = None, on_unit=None):
        self.id = job_id
        self.plan = plan
        self.control_id = control_id
        self.binding = binding  # includes revision, cursor, session_revision, model_version etc.
        self.scope = scope
        self.W = W
        self.knobs = knobs
        self.norm_eps = norm_eps
        self.command_id = command_id
        self.on_unit = on_unit
        self.cancel_event = threading.Event()
        self._lock = threading.RLock()
        self.status = "queued"
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.started_at = None
        self.finished_at = None
        self.unit_values: dict[int, Any] = {}
        self.result: dict[str, Any] | None = None
        self.error: dict[str, Any] | None = None
        self.eval_count = 0
        self.resume_count = 0
        self.cancel_requested = False
        self.cleanup: dict[str, Any] = {}
        self.thread: threading.Thread | None = None
        self.max_runs = int(plan["max_runs"])
        self.total_units = int(plan["total_units"])

    def progress(self) -> dict[str, Any]:
        completed = len(self.unit_values)
        return {
            "completed_units": completed,
            "total_units": self.total_units,
            "fraction": (completed / self.total_units) if self.total_units else 1.0,
            "eval_count": int(self.eval_count),
            "estimated_evals": int(self.plan["estimated_evals"]),
            "max_runs": int(self.max_runs),
            "partial": completed < self.total_units and self.status in ("cancelled", "failed", "running", "queued"),
        }

    def can_resume(self) -> bool:
        return (
            self.status in ("cancelled", "failed")
            and len(self.unit_values) < self.total_units
            and int(self.eval_count) < int(self.max_runs)
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            prog = self.progress()
            res = copy.deepcopy(self.result) if self.result is not None else None
            return {
                "schema": CIRCUITS_SCHEMA,
                "version": CIRCUITS_VERSION,
                "ok": self.status != "failed" or self.error is None,
                "job_id": self.id,
                "status": self.status,
                "control_id": self.control_id,
                "revision": self.binding.get("revision"),
                "cursor": self.binding.get("cursor"),
                "session_revision": self.binding.get("session_revision"),
                "model_version": self.binding.get("model_version"),
                "run_id": self.binding.get("run_id"),
                "branch": self.binding.get("branch"),
                "job": {
                    "id": self.id,
                    "state": self.status,
                    "command_id": self.command_id,
                    "created_at": self.created_at,
                    "updated_at": self.updated_at,
                    "started_at": self.started_at,
                    "finished_at": self.finished_at,
                    "resume_count": self.resume_count,
                    "cancel_requested": bool(self.cancel_requested),
                    "progress": prog,
                    "can_resume": self.can_resume(),
                    "can_cancel": self.status in ("queued", "running"),
                    "error": copy.deepcopy(self.error),
                    "cleanup": copy.deepcopy(self.cleanup),
                },
                "result": res,
            }


class CircuitJobManager:
    """Owns resumable explicit experiment jobs for one ControlManager/session."""

    def __init__(self, session: Any, model: Any, tok: Any, *, max_jobs: int = 24):
        self.s = session
        self.m = model
        self.tok = tok
        self.max_jobs = int(max_jobs)
        self._lock = threading.RLock()
        self._jobs: "dict[str, _Job]" = {}
        self._start_log: dict[tuple[str, str], tuple[str, str]] = {}
        self._seq = 0

    def start_job(
        self, plan: dict[str, Any], *, control_id: str, binding: dict[str, Any], scope: dict[str, Any],
        W: dict[str, torch.Tensor], knobs: dict[str, Any], norm_eps: Any,
        command_id: str | None = None, on_unit=None,
    ) -> _Job:
        with self._lock:
            # idempotent start by command id within a control
            if command_id:
                key = (control_id, str(command_id))
                fp = _plan_fingerprint(plan)
                if key in self._start_log:
                    old_fp, old_job_id = self._start_log[key]
                    if old_fp != fp:
                        raise _err("invalid_request", "command id was already used with a different experiment", reason="command_id_reused")
                    job = self._jobs.get(old_job_id)
                    if job is not None:
                        return job
            # one active job per control keeps resource use bounded
            for j in self._jobs.values():
                if j.control_id == control_id and j.status in ("queued", "running"):
                    raise _err("busy", "an experiment job is already running for this control; cancel it or wait for completion", status=409, reason="experiment_job_active", job_id=j.id)
            # trim completed old jobs
            if len(self._jobs) >= self.max_jobs:
                for jid in list(self._jobs.keys()):
                    j = self._jobs[jid]
                    if j.status in ("completed", "cancelled", "failed"):
                        self._jobs.pop(jid, None)
                        if len(self._jobs) < self.max_jobs:
                            break
            self._seq += 1
            job_id = f"cj-{self._seq:04d}-{uuid.uuid4().hex[:8]}"
            job = _Job(
                job_id, plan, control_id=control_id, binding=binding, scope=scope,
                W=W, knobs=knobs, norm_eps=norm_eps, command_id=command_id, on_unit=on_unit,
            )
            self._jobs[job_id] = job
            if command_id:
                self._start_log[(control_id, str(command_id))] = (fp, job_id)
            self._launch(job)
            return job

    def _launch(self, job: _Job) -> None:
        job.cancel_event.clear()
        job.cancel_requested = False
        with job._lock:
            job.status = "running"
            job.started_at = job.started_at or time.time()
            job.updated_at = time.time()
            job.finished_at = None
            job.error = None
        t = threading.Thread(target=self._worker, args=(job,), name=f"circuits-{job.id}", daemon=True)
        job.thread = t
        t.start()

    def get(self, job_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str, *, control_id: str | None = None, wait_timeout: float = 5.0) -> _Job:
        job = self.get(job_id)
        if job is None or (control_id is not None and job.control_id != control_id):
            raise _err("not_found", "unknown experiment job id", status=404, reason="unknown_job")
        with job._lock:
            if job.status in ("queued", "running"):
                job.cancel_requested = True
                job.cancel_event.set()
                job.updated_at = time.time()
        t = job.thread
        if t is not None and t.is_alive():
            t.join(timeout=wait_timeout)
        return job

    def resume(self, job_id: str, *, control_id: str | None = None) -> _Job:
        job = self.get(job_id)
        if job is None or (control_id is not None and job.control_id != control_id):
            raise _err("not_found", "unknown experiment job id", status=404, reason="unknown_job")
        with job._lock:
            if job.status in ("queued", "running"):
                raise _err("invalid_transition", "experiment job is already running", status=409, reason="job_running")
            if job.status == "completed":
                raise _err("invalid_transition", "experiment job is already complete", status=409, reason="job_completed")
            if len(job.unit_values) >= job.total_units:
                raise _err("invalid_transition", "experiment job has no remaining units to resume", status=409, reason="job_complete")
            if int(job.eval_count) >= int(job.max_runs):
                raise _err("oversized", "experiment job exhausted its evaluation budget and cannot resume", status=413, reason="budget_exhausted")
            job.resume_count += 1
            job.cancel_requested = False
        self._launch(job)
        return job

    def cancel_control(self, control_id: str) -> None:
        with self._lock:
            ids = [jid for jid, j in self._jobs.items() if j.control_id == control_id]
        for jid in ids:
            try:
                self.cancel(jid, control_id=control_id, wait_timeout=1.0)
            except Exception:
                pass

    # ---- worker -----------------------------------------------------------
    def _worker(self, job: _Job) -> None:
        model = self.m
        plan = job.plan
        kind = plan["kind"]
        E_n = len(plan["examples"])
        runner = ExperimentRunner(
            model, self.tok, job.W, job.knobs, job.norm_eps,
            cancel_event=job.cancel_event, max_runs=job.max_runs,
            start_evals=job.eval_count,
            on_eval=lambda n: self._set_evals(job, n),
        )

        def _make_partial_result(status: str, partial: bool, baseline: dict[str, Any] | None, unit_vals: dict[int, Any], extra_runtime: dict[str, Any] | None = None) -> dict[str, Any]:
            rt = {"evals": int(runner.evals), "cleanup": runtime_state(model), "status": status}
            if extra_runtime:
                rt.update(extra_runtime)
            return build_result(
                plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                unit_values=unit_vals, status=status, partial=partial, runtime=rt,
            )

        baseline: dict[str, Any] | None = None
        try:
            baseline = _compute_baselines(runner, plan, model, self.tok, job.W, job.knobs)
            with job._lock:
                job.result = _make_partial_result("running", True, baseline, job.unit_values)
                job.updated_at = time.time()
            unit_indexes = [u["index"] for u in plan["units"]] if kind in MEASURED_KINDS else list(range(E_n))
            for ui in unit_indexes:
                if ui in job.unit_values:
                    continue
                runner.check_cancel()
                if kind in MEASURED_KINDS:
                    unit = plan["units"][ui]
                    out = _evaluate_cell_unit(runner, plan, baseline, unit, model, self.tok, job.W, job.knobs)
                elif kind == "gradient_x_input":
                    out = _evaluate_gradient_unit(runner, plan, baseline, ui, model, self.tok, job.W, job.knobs)
                elif kind == "integrated_gradients":
                    out = _evaluate_ig_unit(runner, plan, baseline, ui, model, self.tok, job.W, job.knobs)
                else:
                    out = _evaluate_direct_unit(runner, plan, baseline, ui, model, self.tok, job.W, job.knobs)
                with job._lock:
                    job.unit_values[ui] = out
                    job.updated_at = time.time()
                if job.on_unit is not None:
                    job.on_unit(ui, job.unit_values, job)
                if job.cancel_event.is_set() and len(job.unit_values) < (job.total_units if kind in MEASURED_KINDS else E_n):
                    raise _Cancelled()
                with job._lock:
                    job.result = _make_partial_result(
                        "running", len(job.unit_values) < (job.total_units if kind in MEASURED_KINDS else E_n),
                        baseline, dict(job.unit_values),
                    )
                    job.updated_at = time.time()
            # complete
            _clear_model_grads(model)
            cleanup = runtime_state(model)
            with job._lock:
                job.cleanup = cleanup
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.status = "completed"
                job.result = build_result(
                    plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                    unit_values=dict(job.unit_values), status="completed", partial=False,
                    runtime={"evals": int(runner.evals), "cleanup": cleanup, "status": "completed"},
                )
        except _Cancelled:
            _clear_model_grads(model)
            cleanup = runtime_state(model)
            with job._lock:
                job.status = "cancelled"
                job.cancel_requested = True
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup = cleanup
                if baseline is not None:
                    job.result = build_result(
                        plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                        unit_values=dict(job.unit_values), status="cancelled", partial=True,
                        runtime={"evals": int(runner.evals), "cleanup": cleanup, "status": "cancelled", "cancelled": True},
                    )
        except _BudgetExceeded as exc:
            _clear_model_grads(model)
            cleanup = runtime_state(model)
            with job._lock:
                job.status = "failed"
                job.error = {"code": "oversized", "message": str(exc), "details": {"reason": "sweep_budget_exceeded", "used": exc.used, "max_runs": exc.max_runs}}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup = cleanup
                if baseline is not None:
                    job.result = build_result(
                        plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                        unit_values=dict(job.unit_values), status="failed", partial=True,
                        runtime={"evals": int(runner.evals), "cleanup": cleanup, "status": "failed"},
                    )
        except Sl.SliceError as exc:
            _clear_model_grads(model)
            cleanup = runtime_state(model)
            with job._lock:
                job.status = "failed"
                job.error = {"code": exc.code, "message": exc.message, "details": copy.deepcopy(exc.details)}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup = cleanup
                if baseline is not None:
                    job.result = build_result(
                        plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                        unit_values=dict(job.unit_values), status="failed", partial=True,
                        runtime={"evals": int(runner.evals), "cleanup": cleanup, "status": "failed"},
                    )
        except Exception as exc:  # pragma: no cover - defensive
            _clear_model_grads(model)
            cleanup = runtime_state(model)
            with job._lock:
                job.status = "failed"
                job.error = {"code": "failed", "message": f"{type(exc).__name__}: {exc}", "details": {"reason": "circuits_failed"}}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup = cleanup
                if baseline is not None:
                    try:
                        job.result = build_result(
                            plan=plan, binding=job.binding, scope=job.scope, baseline=baseline,
                            unit_values=dict(job.unit_values), status="failed", partial=True,
                            runtime={"evals": int(runner.evals), "cleanup": cleanup, "status": "failed"},
                        )
                    except Exception:
                        job.result = None
        finally:
            _clear_model_grads(model)
            st = runtime_state(model)
            with job._lock:
                job.cleanup = st
                job.updated_at = time.time()

    @staticmethod
    def _set_evals(job: _Job, n: int) -> None:
        with job._lock:
            job.eval_count = int(n)


# ---------------------------------------------------------------- baseline phase
def _compute_baselines(
    runner: ExperimentRunner, plan: dict[str, Any], model: Any, tok: Any,
    W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    kind = plan["kind"]
    target_spec = plan["target_spec"]
    target_id: int | None = target_spec.get("target_id")
    alt_id: int | None = target_spec.get("alt_id")
    capture_names = set(plan["capture_hooks"])
    examples_out: list[dict[str, Any]] = []
    captures: list[dict[tuple[str, int], torch.Tensor]] = []
    direct_public: list[dict[str, Any]] = []
    direct_internal: list[dict[str, Any]] = []
    clean_out0 = None
    clean_cap0 = None
    for ex_i, ex in enumerate(plan["examples"]):
        runner.check_cancel()
        if ex_i == 0 or kind == "direct_attribution":
            # capture needed for every example (direct attribution is computed for comparisons in all kinds)
            pass
        clean_out, clean_cap = runner.forward_capture(ex["clean_ids"], capture_names)
        if ex_i == 0 and target_id is None:
            row0 = clean_out.logits[0].detach().float()
            target_id = int(torch.argmax(row0).item())
            if alt_id is not None and alt_id == target_id:
                raise _err("invalid_request", "auto target equals alt token; choose a different alt or explicit target", reason="identical_margin_tokens", target_id=target_id)
        corrupt_out = runner.forward_plain(ex["corrupt_ids"])
        clean_score = _score_from_logits(clean_out.logits[0], int(target_id), alt_id)
        corrupt_score = _score_from_logits(corrupt_out.logits[0], int(target_id), alt_id)
        denom = float(clean_score - corrupt_score)
        valid_denom = not _is_zero_denom(denom)
        direct_pub, direct_int = _direct_attribution_for_example(
            model, tok, W, kn, ex, clean_out, clean_cap, int(target_id), alt_id,
        )
        direct_public.append(direct_pub)
        direct_internal.append(direct_int)
        captures.append(clean_cap)
        ex_out = copy.deepcopy(plan["examples_public"][ex_i])
        ex_out.update({
            "clean_score": clean_score,
            "corrupt_score": corrupt_score,
            "delta": None,
            "denominator": denom,
            "denominator_valid": valid_denom,
            "score_kind": "margin" if alt_id is not None else "logit",
            "direct_attribution": direct_pub,
        })
        examples_out.append(ex_out)
    if target_id is None:
        raise _err("failed", "could not resolve target token", status=500, reason="target_resolution_failed")
    primary_denom = examples_out[0]["denominator"]
    primary_valid = bool(examples_out[0]["denominator_valid"])
    if kind == "patch_grid":
        default_metric = "recovery" if primary_valid else "delta"
    elif kind == "patch_path":
        default_metric = "recovery" if primary_valid else "delta"
    elif kind == "ablation":
        default_metric = "delta"
    else:
        default_metric = "value"
    target_public = {
        "id": int(target_id), "text": _tok_text(tok, int(target_id)),
        "piece": _tok_text(tok, int(target_id)),
        "mode": target_spec.get("mode"),
        "score_kind": "margin" if alt_id is not None else "logit",
        "position": "last",
        "alt": _json_target(model, tok, alt_id),
    }
    if target_spec.get("mode") == "auto_clean_argmax":
        target_public["source"] = "auto_clean_argmax"
    else:
        target_public["source"] = "explicit"
    return {
        "target_id": int(target_id), "alt_id": alt_id, "target": target_public,
        "capture_names": sorted(capture_names),
        "captures": captures, "direct_internal": direct_internal,
        "examples": examples_out, "direct_public": direct_public,
        "default_metric": default_metric,
        "score": {
            "kind": "margin" if alt_id is not None else "logit",
            "position": "last",
            "clean": examples_out[0]["clean_score"],
            "corrupt": examples_out[0]["corrupt_score"],
            "denominator": primary_denom,
            "denominator_valid": primary_valid,
            "denominator_epsilon": DENOM_EPS,
            "denominator_zero": not primary_valid,
            "examples": [
                {"example_index": e["index"], "clean_score": e["clean_score"], "corrupt_score": e["corrupt_score"], "denominator": e["denominator"], "denominator_valid": e["denominator_valid"]}
                for e in examples_out
            ],
            "policy": "denominator = clean_score - corrupt_score; recovery = (intervened_score - corrupt_score) / denominator; when |denominator| <= 1e-9 recovery is null and no division is performed",
        },
        "warnings": (
            [] if primary_valid else [
                f"zero recovery denominator (|clean {examples_out[0]['clean_score']:.6g} - corrupt {examples_out[0]['corrupt_score']:.6g}| <= {DENOM_EPS}); recovery values are null and raw deltas are shown instead"
            ]
        ),
    }


# ------------------------------------------------------------- per-kind evaluate
def _resolved_cell_patch_positions(plan: dict[str, Any], ex: dict[str, Any], cell: dict[str, Any], kind: str) -> list[int]:
    if cell["kind"] == "path_step":
        raw = cell.get("positions")
        if raw is None:
            return list(ex["patch_positions"])
        return [int(p) for p in raw]
    if cell["position_mode"] == "col":
        return [int(cell["col_position"])]
    if kind == "patch_grid":
        return list(ex["patch_positions"])
    return list(ex["ablation_positions"])


def _resolved_cell_clean_positions(plan: dict[str, Any], ex: dict[str, Any], cell: dict[str, Any]) -> list[int]:
    if cell["kind"] == "path_step":
        raw = cell.get("positions")
        if raw is None:
            return list(ex["ablation_positions"])
        return [int(p) for p in raw]
    if cell["position_mode"] == "col":
        return [int(cell["col_position"])]
    return list(ex["ablation_positions"])


def _cell_public_meta(plan: dict[str, Any], cell: dict[str, Any], primary: dict[str, Any], kind: str) -> dict[str, Any]:
    if cell["kind"] == "grid_cell":
        if plan["kind"] == "patch_grid" or cell["position_mode"] == "col" and kind == "ablation":
            pos_list = [int(cell["col_position"])] if cell["position_mode"] == "col" else list(primary["patch_positions"] if kind == "patch_grid" else primary["ablation_positions"])
        else:
            pos_list = list(primary["patch_positions"] if kind == "patch_grid" else primary["ablation_positions"])
        tokens_info = []
        for p in pos_list:
            toks = primary["corrupt_tokens"] if kind == "patch_grid" else primary["clean_tokens"]
            if 0 <= p < len(toks):
                item = {"position": p, "token": toks[p]["text"]}
                if kind == "patch_grid":
                    sp = primary["src_of_tgt"].get(p)
                    if sp is not None and sp < len(primary["clean_tokens"]):
                        item["source_token"] = primary["clean_tokens"][sp]["text"]
                tokens_info.append(item)
        return {
            "slot": int(cell["slot"]), "slot_id": cell["slot_id"], "source_layer": int(cell["source_layer"]),
            "hook": cell["hook"],
            "position": int(pos_list[0]) if (cell["position_mode"] == "col" and pos_list) else None,
            "positions": [int(p) for p in pos_list],
            "tokens": tokens_info,
            "head": cell.get("head"), "channel": cell.get("channel"),
            "row_index": int(cell["row_index"]), "col_index": int(cell["col_index"]),
            "row": copy.deepcopy(cell["row"]), "col": copy.deepcopy(cell["col"]),
        }
    if cell["kind"] == "path_step":
        return {
            "step": int(cell["step_index"]), "hook": cell["hook"], "slot": int(cell["slot"]),
            "slot_id": cell["slot_id"], "source_layer": int(cell["source_layer"]),
            "position": None, "positions": cell.get("positions"),
            "heads": cell.get("heads"), "channels": cell.get("channels"),
            "row_index": 0, "col_index": int(cell["step_index"]),
        }
    return {}


def _evaluate_cell_unit(
    runner: ExperimentRunner, plan: dict[str, Any], baseline: dict[str, Any], unit: dict[str, Any],
    model: Any, tok: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    kind = plan["kind"]
    ci = int(unit["cell_index"])
    ei = int(unit["example_index"])
    cell = plan["cells"][ci]
    ex = plan["examples"][ei]
    base_ex = baseline["examples"][ei]
    clean_cap = baseline["captures"][ei]
    target_id = int(baseline["target_id"])
    alt_id = baseline["alt_id"]
    denom = base_ex["denominator"]
    clean_score = base_ex["clean_score"]
    corrupt_score = base_ex["corrupt_score"]
    if kind == "patch_grid" or (kind == "patch_path" and cell["kind"] == "path_step"):
        # build patch ops list (for path prefix, include steps 0..prefix_len-1)
        if kind == "patch_grid":
            cells_to_apply = [cell]
        else:
            prefix_len = int(unit.get("prefix_len") or (cell["step_index"] + 1))
            cells_to_apply = plan["cells"][:prefix_len]
        ops = []
        for c in cells_to_apply:
            positions = _resolved_cell_patch_positions(plan, ex, c, kind)
            if not positions:
                raise _err("invalid_request", "selected patch positions are empty", reason="empty_positions")
            ops.append(_build_patch_op(plan, ex, clean_cap, c["hook"], c["slot"], positions, c.get("heads") if c["hook"] == "z" else None, c.get("channels"), kind_label="patch"))
        out = runner.forward_patch(ex["corrupt_ids"], ops)
        score = _score_from_logits(out.logits[0], target_id, alt_id)
        delta = float(score - corrupt_score)
        recovery = _recovery_value(score, corrupt_score, denom)
        return {
            "score": score, "delta": delta, "recovery": recovery,
            "normalized": recovery, "valid_denom": not _is_zero_denom(denom),
            "clean_score": clean_score, "corrupt_score": corrupt_score,
        }
    if kind == "ablation":
        positions = _resolved_cell_clean_positions(plan, ex, cell)
        if not positions:
            raise _err("invalid_request", "selected ablation positions are empty", reason="empty_positions")
        op = {
            "hook": cell["hook"], "slot": int(cell["slot"]), "positions": positions,
            "heads": cell.get("heads") if cell["hook"] == "z" else None,
            "channels": cell.get("channels"),
            "mode": cell.get("ablation_mode", "zero"), "factor": float(cell.get("factor", 0.0)),
        }
        out = runner.forward_ablation(ex["clean_ids"], op)
        score = _score_from_logits(out.logits[0], target_id, alt_id)
        delta = float(score - clean_score)
        normalized = None if _is_zero_denom(denom) else (delta / denom)
        return {
            "score": score, "delta": delta, "recovery": None, "normalized": normalized,
            "valid_denom": not _is_zero_denom(denom),
            "clean_score": clean_score, "corrupt_score": corrupt_score,
        }
    raise _err("failed", f"unsupported cell kind {cell.get('kind')}", status=500, reason="unsupported_cell")


def _build_patch_op(
    plan: dict[str, Any], ex: dict[str, Any], clean_cap: Mapping[tuple[str, int], torch.Tensor],
    hook: str, slot: int | None, positions: Sequence[int], heads: Any, channels: Any, *, kind_label: str = "patch",
) -> dict[str, Any]:
    skey = -1 if hook == "embed" else int(slot)
    ckey = (hook, skey)
    if ckey not in clean_cap:
        raise _err("failed", f"missing clean capture for {hook} slot {slot}", status=500, reason="missing_capture")
    pos_map: list[tuple[int, int]] = []
    for p in positions:
        tp = int(p)
        if tp not in ex["src_of_tgt"]:
            raise _err("invalid_request", f"target position {tp} is not aligned between clean and corrupted prompts", reason="unaligned_position", position=tp, aligned=sorted(ex["src_of_tgt"].keys()))
        pos_map.append((tp, int(ex["src_of_tgt"][tp])))
    if not pos_map:
        raise _err("invalid_request", "patch position selection is empty", reason="empty_positions")
    return {
        "hook": hook, "slot": int(slot) if slot is not None else None,
        "clean": clean_cap[ckey], "pos_map": pos_map,
        "heads": list(heads) if heads is not None else None,
        "channels": list(channels) if channels is not None else None,
    }


def _evaluate_gradient_unit(
    runner: ExperimentRunner, plan: dict[str, Any], baseline: dict[str, Any], ei: int,
    model: Any, tok: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    ex = plan["examples"][ei]
    base_ex = baseline["examples"][ei]
    target_id = int(baseline["target_id"])
    alt_id = baseline["alt_id"]
    checks_enabled = bool(plan["spec"].get("check_gradient"))
    check_dim_count = int(plan["spec"].get("check_dims") or 0)
    grad: torch.Tensor | None = None
    embed_leaf = None
    out = None
    score_t = None
    finite_check: dict[str, Any] | None = None
    try:
        with _GradScope(model):
            out = runner._forward(
                ex["clean_ids"], lambda scope: _plain_hook(scope),
                grad=True, grad_embeds=True,
            )
            logits_row = out.logits[0]
            score_t = logits_row[target_id] if alt_id is None else (logits_row[target_id] - logits_row[alt_id])
            if out.embed_leaf is None or not out.embed_leaf.requires_grad:
                raise _err("failed", "embedding leaf for gradient was not created", status=500, reason="missing_embed_leaf")
            with torch.enable_grad():
                score_t.backward()
            embed_leaf = out.embed_leaf
            grad = embed_leaf.grad
            if grad is None:
                raise _err("failed", "gradient of target score w.r.t. embeddings is None", status=500, reason="missing_gradient")
            grad = grad[0].detach().clone().to(torch.float64)
            emb = embed_leaf.detach()[0].to(torch.float64)
            gx = grad * emb
            token_vals = gx.sum(-1)
            grad_norms = grad.norm(dim=-1)
            score_val = float(score_t.detach().to(torch.float64).item())
        # clear leaf refs/grads
        embed_leaf.grad = None
        del out, score_t, embed_leaf
        if checks_enabled:
            finite_check = _finite_difference_check(
                runner, ex, out=None, base_ex=base_ex, target_id=target_id, alt_id=alt_id,
                autograd_grad=grad, k_dims=check_dim_count, model=model, W=W, kn=kn,
            )
    finally:
        try:
            if embed_leaf is not None:
                embed_leaf.grad = None
        except Exception:
            pass
        _clear_model_grads(model)
    selected = set(int(p) for p in plan["spec"].get("positions") or [])
    node_vals: dict[str, dict[str, Any]] = {}
    for c in plan["cells"]:
        pos = int(c["position"])
        if pos < token_vals.shape[0] and pos in selected:
            node_vals[c["id"]] = {
                "value": float(token_vals[pos]),
                "grad_norm": float(grad_norms[pos]),
                "grad_x_input_vector_norm": float(gx[pos].norm()),
                "position": pos,
                "token": c["token"],
            }
    return {
        "score": score_val,
        "clean_score": base_ex["clean_score"],
        "score_match_error": abs(score_val - float(base_ex["clean_score"])),
        "nodes": node_vals,
        "gradient_check": finite_check,
        "total_tokens": int(token_vals.shape[0]),
        "method": "gradient_x_input",
    }


def _finite_difference_check(
    runner: ExperimentRunner, ex: dict[str, Any], *, out: Any, base_ex: dict[str, Any],
    target_id: int, alt_id: int | None, autograd_grad: torch.Tensor,
    k_dims: int, model: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    eps = 1e-3
    T, d = int(autograd_grad.shape[0]), int(autograd_grad.shape[1])
    flat_abs = autograd_grad.abs().reshape(-1)
    k = min(int(k_dims), int(flat_abs.numel()))
    top_idx = torch.topk(flat_abs, k=k).indices.tolist() if k > 0 else []
    base_embed = W["model.embed_tokens.weight"][torch.tensor(ex["clean_ids"], dtype=torch.long)].detach().clone()
    embed_scale = _embed_scale(kn)
    checks = []
    max_abs = 0.0
    max_rel = 0.0
    for flat_i in top_idx:
        pos = int(flat_i) // d
        dim = int(flat_i) % d
        vals = []
        for sign in (1.0, -1.0):
            pert = base_embed.clone()
            pert[pos, dim] = pert[pos, dim] + sign * eps
            def factory(scope, pert=pert):
                return _custom_hook(scope, lambda name, li, x, slot, pert=pert: pert.unsqueeze(0) * embed_scale if name == "embed" else x)
            o = runner._forward(ex["clean_ids"], factory, grad=False)
            vals.append(_score_from_logits(o.logits[0], target_id, alt_id))
        fin_diff = (vals[0] - vals[1]) / (2.0 * eps)
        auto = float(autograd_grad[pos, dim].item())
        abs_err = abs(fin_diff - auto)
        rel_err = abs_err / max(abs(auto), 1e-6)
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        checks.append({
            "position": pos, "dim": dim,
            "autograd": auto, "finite_difference": fin_diff,
            "abs_error": abs_err, "rel_error": rel_err,
            "tolerance": {"atol": 5e-3, "rtol": 5e-2},
            "passed": bool(abs_err <= 5e-3 + 5e-2 * abs(auto)),
        })
    return {
        "method": "central_difference",
        "eps": eps,
        "checked": checks,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "passed": bool(checks) and all(x["passed"] for x in checks),
        "note": "Finite differences perturb the clean input embedding before embedding scale; two extra forwards per checked dimension.",
    }


def _evaluate_ig_unit(
    runner: ExperimentRunner, plan: dict[str, Any], baseline: dict[str, Any], ei: int,
    model: Any, tok: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    ex = plan["examples"][ei]
    base_ex = baseline["examples"][ei]
    target_id = int(baseline["target_id"])
    alt_id = baseline["alt_id"]
    steps = int(plan["spec"]["steps"])
    baseline_kind = str(plan["spec"]["baseline"])
    T = len(ex["clean_ids"])
    E = W["model.embed_tokens.weight"]
    if baseline_kind == "zero_embedding":
        b = torch.zeros((T, int(model.d)), dtype=torch.float32)
        baseline_label = "zero embedding vector (all hidden dimensions 0 at every token position)"
    elif baseline_kind == "mean_embedding":
        b = E.detach().float().mean(dim=0, keepdim=True).expand(T, int(model.d)).clone()
        baseline_label = "mean of embedding table rows across the vocabulary, repeated at every token position"
    else:
        btid = int(plan["spec"].get("baseline_token_id") if plan["spec"].get("baseline_token_id") is not None else getattr(tok, "eos_id", 0))
        b = E[btid].detach().float().view(1, int(model.d)).expand(T, int(model.d)).clone()
        baseline_label = f"embedding of token id {btid} ({_tok_text(tok, btid)!r}) repeated at every token position"
    embed_scale = _embed_scale(kn)
    accum = torch.zeros((T, int(model.d)), dtype=torch.float64)
    # F(baseline)
    def base_factory(scope):
        return _custom_hook(scope, lambda name, li, x, slot: b.unsqueeze(0) * embed_scale if name == "embed" else x)
    base_out = runner._forward(ex["clean_ids"], base_factory, grad=False)
    baseline_score = _score_from_logits(base_out.logits[0], target_id, alt_id)
    del base_out
    x0 = E[torch.tensor(ex["clean_ids"], dtype=torch.long)].detach().float()
    delta = (x0 - b).to(torch.float64)
    for s in range(steps):
        runner.check_cancel()
        alpha = (s + 0.5) / float(steps)
        z = (b + alpha * (x0 - b)).detach().float().requires_grad_(True)
        out = None
        score_t = None
        try:
            with _GradScope(model):
                def ig_factory(scope, z=z):
                    return _custom_hook(scope, lambda name, li, x, slot: z.unsqueeze(0) * embed_scale if name == "embed" else x)
                out = runner._forward(ex["clean_ids"], ig_factory, grad=True, grad_embeds=False)
                row = out.logits[0]
                score_t = row[target_id] if alt_id is None else (row[target_id] - row[alt_id])
                with torch.enable_grad():
                    score_t.backward()
                if z.grad is None:
                    raise _err("failed", "integrated gradients step produced no gradient", status=500, reason="missing_gradient")
                accum += z.grad.detach().to(torch.float64)
        finally:
            try:
                z.grad = None
            except Exception:
                pass
            try:
                _clear_model_grads(model)
            except Exception:
                pass
    ig_attr = delta * (accum / float(steps))
    token_vals = ig_attr.sum(-1)
    input_score = float(base_ex["clean_score"])
    delta_score = float(input_score - baseline_score)
    total = float(token_vals.sum().item())
    completeness_error = float(total - delta_score)
    completeness_abs = abs(completeness_error)
    rel = None if abs(delta_score) <= DENOM_EPS else completeness_abs / max(abs(delta_score), DENOM_EPS)
    selected = set(int(p) for p in plan["spec"].get("positions") or [])
    node_vals: dict[str, dict[str, Any]] = {}
    for c in plan["cells"]:
        pos = int(c["position"])
        if pos < token_vals.shape[0] and pos in selected:
            node_vals[c["id"]] = {
                "value": float(token_vals[pos]),
                "position": pos, "token": c["token"],
                "completeness_error_share": float(token_vals[pos] - ig_attr[pos].sum().item()),
            }
    return {
        "score": input_score,
        "baseline_score": float(baseline_score),
        "delta_score": delta_score,
        "baseline": baseline_kind,
        "baseline_label": baseline_label,
        "steps": steps,
        "method": "midpoint_riemann",
        "nodes": node_vals,
        "completeness_error": completeness_error,
        "completeness_abs_error": completeness_abs,
        "completeness_rel_error": rel,
        "token_total": total,
        "input_score": input_score,
        "baseline_label_used": baseline_label,
    }


def _evaluate_direct_unit(
    runner: ExperimentRunner, plan: dict[str, Any], baseline: dict[str, Any], ei: int,
    model: Any, tok: Any, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
) -> dict[str, Any]:
    ex = plan["examples"][ei]
    direct = baseline["direct_public"][ei]
    internal = baseline["direct_internal"][ei]
    u = internal["u"]  # float64 [d]
    axis = plan["spec"].get("axis")
    node_vals: dict[str, dict[str, Any]] = {}
    if axis == "components":
        # embedding + slot attn/mlp
        for comp in direct["components"]:
            if comp["part"] == "embed":
                nid = "direct|embed"
            else:
                nid = f"direct|slot:{comp['slot']}|{comp['part']}"
            node_vals[nid] = {"value": float(comp["value"]), "part": comp["part"], "slot": comp.get("slot")}
    elif axis == "head":
        for hr in direct["heads"]:
            nid = f"direct|slot:{hr['slot']}|head:{hr['head']}"
            if any(c["id"] == nid for c in plan["cells"]):
                node_vals[nid] = {"value": float(hr["value"]), "slot": hr["slot"], "head": hr["head"]}
    else:
        cap = baseline["captures"][ei]
        resid_post_by_slot = {}
        for (name, slot), tensor in cap.items():
            if name == "resid_post":
                resid_post_by_slot[int(slot)] = tensor
        for c in plan["cells"]:
            slot = int(c["slot"])
            ch = int(c["channel"])
            if slot in resid_post_by_slot and ch < int(u.shape[0]):
                v = float(resid_post_by_slot[slot][-1, ch].detach().to(torch.float64).item() * u[ch].item())
                node_vals[c["id"]] = {"value": v, "slot": slot, "channel": ch}
            else:
                node_vals[c["id"]] = {"value": None, "slot": slot, "channel": ch}
    return {
        "score": float(direct["total"]) if direct["total"] is not None else None,
        "nodes": node_vals,
        "direct_summary": direct,
    }


# ------------------------------------------------------------------ result build
def _aggregate_metric(values: list[float | None]) -> dict[str, Any]:
    return _confidence(values)


def build_result(
    *, plan: dict[str, Any], binding: dict[str, Any], scope: dict[str, Any],
    baseline: dict[str, Any] | None, unit_values: Mapping[int, Any],
    status: str = "running", partial: bool = False, runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kind = plan["kind"]
    evidence = plan["evidence"]
    spec = plan["spec"]
    E_n = len(plan["examples"])
    examples_public = copy.deepcopy(plan["examples_public"])
    target = copy.deepcopy(baseline["target"]) if baseline else None
    direct_primary = copy.deepcopy(baseline["direct_public"][0]) if baseline else None
    score_block = copy.deepcopy(baseline["score"]) if baseline else None
    if baseline is not None:
        for i, ep in enumerate(plan["examples_public"]):
            be = baseline["examples"][i]
            ep_out = examples_public[i]
            ep_out.update({
                "clean_score": be["clean_score"],
                "corrupt_score": be["corrupt_score"],
                "denominator": be["denominator"],
                "denominator_valid": be["denominator_valid"],
                "direct_attribution": copy.deepcopy(baseline["direct_public"][i]),
            })
    default_metric = baseline["default_metric"] if baseline else ("delta" if kind in MEASURED_KINDS else "value")
    warnings: list[str] = []
    if baseline:
        warnings.extend(baseline.get("warnings") or [])
    if E_n == 1:
        warnings.append("single example: cross-example confidence intervals are unavailable (n=1)")
    if partial:
        warnings.append(f"partial result from a {status} job: completed units only; resume to finish")

    cells_out: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    grid_out: dict[str, Any] | None = None
    residual_error: dict[str, Any] = {}
    confidence_top: dict[str, Any] = {}

    if kind in MEASURED_KINDS and baseline is not None:
        # ---- measured grid/path cells
        cell_defs = plan["cells"]
        cell_results: dict[int, dict[str, Any]] = {}
        for ci, cell in enumerate(cell_defs):
            vals_by_ex: list[dict[str, Any] | None] = []
            complete = True
            for ei in range(E_n):
                u_idx = ci * E_n + ei
                v = unit_values.get(u_idx)
                if v is None:
                    complete = False
                    vals_by_ex.append(None)
                else:
                    vals_by_ex.append(v)
            if not complete:
                continue
            scores = [v.get("score") for v in vals_by_ex]
            deltas = [v.get("delta") for v in vals_by_ex]
            recs = [v.get("recovery") for v in vals_by_ex]
            norms = [v.get("normalized") for v in vals_by_ex]
            agg_score = _confidence(scores)
            agg_delta = _confidence(deltas)
            agg_rec = _confidence(recs)
            agg_norm = _confidence(norms)
            primary_ex = plan["examples"][0]
            meta = _cell_public_meta(plan, cell, primary_ex, kind)
            metric_val = None
            if default_metric == "recovery":
                metric_val = agg_rec.get("mean")
            elif default_metric == "delta":
                metric_val = agg_delta.get("mean")
            elif default_metric == "normalized":
                metric_val = agg_norm.get("mean")
            elif default_metric == "score":
                metric_val = agg_score.get("mean")
            cell_pub = {
                "id": cell["id"],
                "cell_index": ci,
                "kind": cell["kind"],
                "evidence": EVIDENCE_MEASURED,
                **meta,
                "value": metric_val,
                "score": agg_score.get("mean"),
                "delta": agg_delta.get("mean"),
                "recovery": agg_rec.get("mean"),
                "normalized": agg_norm.get("mean"),
                "metric": default_metric,
                "examples": [
                    {"example_index": plan["examples"][ei]["index"], **(vals_by_ex[ei] or {})}
                    for ei in range(E_n)
                ],
                "confidence": {
                    "n": agg_score["n"],
                    "note": agg_score.get("note"),
                    "metrics": {
                        "score": agg_score,
                        "delta": agg_delta,
                        "recovery": agg_rec,
                        "normalized": agg_norm,
                    },
                },
            }
            if kind == "patch_path" and ci > 0:
                prev = cell_results.get(ci - 1)
                if prev is not None:
                    inc_vals = []
                    for ei in range(E_n):
                        cur = vals_by_ex[ei] or {}
                        prv = prev["examples"][ei] if ei < len(prev["examples"]) else {}
                        cur_d = cur.get("delta")
                        prev_d = None
                        if isinstance(prv.get("delta"), (int, float)) and _finite(prv.get("delta")) is not None:
                            prev_d = float(prv["delta"])
                        # prev may be aggregate? we stored per-example dict in examples list; use direct lookups
                        prior_unit = unit_values.get((ci - 1) * E_n + ei)
                        if prior_unit is not None and cur_d is not None and prior_unit.get("delta") is not None:
                            inc_vals.append(float(cur_d) - float(prior_unit["delta"]))
                        else:
                            inc_vals.append(None)
                    cell_pub["incremental_delta"] = _confidence(inc_vals).get("mean")
                    cell_pub["incremental_delta_confidence"] = _confidence(inc_vals)
            cell_results[ci] = cell_pub
            cells_out.append(cell_pub)
        # ---- grid matrix
        grid_spec = plan["grid_spec"]
        n_rows = len(grid_spec.get("rows") or [])
        n_cols = len(grid_spec.get("cols") or [])
        metric_names = ("score", "delta", "recovery", "normalized") if kind != "ablation" else ("score", "delta", "normalized")
        matrices: dict[str, list[list[float | None]]] = {m: [[None for _ in range(n_cols)] for _ in range(n_rows)] for m in metric_names}
        ids_matrix: list[list[str | None]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
        for ci, cell in enumerate(cell_defs):
            res = cell_results.get(ci)
            ri = int(cell.get("row_index", 0))
            coi = int(cell.get("col_index", ci))
            if coi >= n_cols:
                coi = min(max(0, coi), max(0, n_cols - 1))
            if ri >= n_rows:
                ri = min(max(0, ri), max(0, n_rows - 1))
            ids_matrix[ri][coi] = cell["id"]
            if res is not None:
                for mname in metric_names:
                    matrices[mname][ri][coi] = res.get(mname)
        grid_out = {
            **grid_spec,
            "metric": default_metric,
            "metrics": metric_names,
            "values": matrices.get(default_metric) or matrices.get("delta"),
            "matrices": matrices,
            "cell_ids": ids_matrix,
            "complete_cells": len(cells_out),
            "total_cells": len(cell_defs),
            "complete": len(cells_out) == len(cell_defs),
        }
        # ---- 3D nodes for measured cells
        nodes, edges, context_ids = _build_measured_nodes(plan, baseline, cells_out, cell_results, grid_spec)
        # residual error for path
        if kind == "patch_path":
            final_cell = cell_results.get(len(cell_defs) - 1)
            if final_cell is not None:
                path_res = []
                for ei in range(E_n):
                    u_idx = (len(cell_defs) - 1) * E_n + ei
                    v = unit_values.get(u_idx)
                    if v is not None and baseline is not None:
                        clean_s = baseline["examples"][ei]["clean_score"]
                        path_res.append(float(clean_s) - float(v.get("score")))
                    else:
                        path_res.append(None)
                agg_pr = _confidence(path_res)
                residual_error["path_residual_to_clean"] = agg_pr.get("mean")
                residual_error["path_residual_to_clean_confidence"] = agg_pr
                den = baseline["score"]["denominator"] if baseline else None
                residual_error["path_residual_normalized"] = None if _is_zero_denom(den) or agg_pr.get("mean") is None else (agg_pr["mean"] / float(den))
                residual_error["path_definition"] = "residual_to_clean = clean score - final cumulative patched score; 0 means the path reaches full clean recovery (derived from independently measured prefixes)"
        confidence_top = {
            "n_examples": E_n,
            "available": E_n > 1,
            "method": "per-cell metrics aggregate over aligned examples with mean and normal-approx 95% CI (sample std / sqrt(n)); derived, not a claim of universal circuitry",
            "note": "single example: no cross-example confidence interval" if E_n == 1 else "across-example confidence shown per cell",
            "baseline": {
                "clean": _confidence([e["clean_score"] for e in baseline["examples"]]),
                "corrupt": _confidence([e["corrupt_score"] for e in baseline["examples"]]),
                "denominator": _confidence([e["denominator"] for e in baseline["examples"]]),
            },
        }

    elif kind in GRADIENT_KINDS or kind == "direct_attribution":
        # ---- attribution kinds: units are per example
        node_defs = plan["cells"]
        node_values_by_ex: list[dict[str, dict[str, Any]]] = []
        for ei in range(E_n):
            uv = unit_values.get(ei)
            if isinstance(uv, dict) and isinstance(uv.get("nodes"), dict):
                node_values_by_ex.append(uv["nodes"])
        # build nodes for all defs when any example complete (partial allowed)
        for c in node_defs:
            nid = c["id"]
            ex_vals: list[float | None] = []
            extras: dict[str, Any] = {}
            for ei in range(E_n):
                d = node_values_by_ex[ei].get(nid) if ei < len(node_values_by_ex) else None
                ex_vals.append(None if d is None else d.get("value"))
                if d is not None:
                    for kk, vv in d.items():
                        if kk not in ("value",):
                            extras.setdefault(kk, []).append(vv)
            conf = _confidence(ex_vals)
            val = conf.get("mean")
            meta: dict[str, Any] = {"hook": None, "slot": None, "slot_id": None, "source_layer": None, "position": c.get("position"), "positions": [c["position"]] if c.get("position") is not None else None, "head": None, "channel": None}
            if c["kind"] == "token":
                # clean token
                tok0 = plan["examples"][0]["clean_tokens"][c["position"]]
                meta["token"] = tok0["text"]
            elif c["kind"] == "direct_component":
                meta.update({"slot": c.get("slot"), "slot_id": c.get("slot_id"), "source_layer": c.get("source_layer"), "part": c.get("part")})
            elif c["kind"] in ("direct_head", "direct_channel"):
                meta.update({k: c.get(k) for k in ("slot", "slot_id", "source_layer", "head", "channel")})
            node = {
                "id": nid, "kind": "tested_node", "cell_kind": c["kind"],
                "evidence": evidence,
                "label": _node_label(kind, c, meta),
                "value": val,
                "delta": None, "recovery": None, "normalized": None, "score": val,
                "metric": "value",
                "row_index": c.get("row_index"), "col_index": c.get("col_index"),
                **meta,
                "coord": _attribution_coord(kind, c, plan),
                "confidence": conf,
                "complete": bool(conf["n"] > 0),
                "extras": extras if extras else None,
            }
            nodes.append(node)
            nodes[-1]["_cell_index"] = c["cell_index"]
        # grid for attribution
        grid_spec = plan["grid_spec"]
        if grid_spec:
            n_rows = len(grid_spec.get("rows") or [])
            n_cols = len(grid_spec.get("cols") or [])
            vals_matrix: list[list[float | None]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
            ids_matrix: list[list[str | None]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
            for c in node_defs:
                ri = int(c.get("row_index", 0))
                coi = int(c.get("col_index", c.get("cell_index", 0)))
                if 0 <= ri < n_rows and 0 <= coi < n_cols:
                    ids_matrix[ri][coi] = c["id"]
                    node = next((n for n in nodes if n["id"] == c["id"]), None)
                    vals_matrix[ri][coi] = node["value"] if node else None
            grid_out = {
                **grid_spec,
                "metric": "value",
                "metrics": ["value"],
                "values": vals_matrix,
                "matrices": {"value": vals_matrix},
                "cell_ids": ids_matrix,
                "complete_cells": sum(1 for row in vals_matrix for v in row if v is not None),
                "total_cells": len(node_defs),
                "complete": all(v is not None for row in vals_matrix for v in row),
            }
        # edges and context
        nodes, edges = _link_attribution_nodes(plan, nodes)
        # residual / diagnostics
        if kind == "gradient_x_input":
            for ei in range(E_n):
                uv = unit_values.get(ei)
                if isinstance(uv, dict):
                    residual_error.setdefault("score_match_error", [])
                    residual_error["score_match_error"].append(uv.get("score_match_error"))
                    if uv.get("gradient_check"):
                        residual_error["gradient_check"] = uv["gradient_check"]
            if residual_error.get("score_match_error"):
                residual_error["score_match_error_max"] = max(v for v in residual_error["score_match_error"] if v is not None) if any(v is not None for v in residual_error["score_match_error"]) else None
            residual_error["method_note"] = "Gradient × input has no completeness identity; reported errors are score consistency and optional finite-difference gradient check, not an intervention residual."
        elif kind == "integrated_gradients":
            comp_errors = []
            comp_abs = []
            comp_rel = []
            baseline_scores = []
            for ei in range(E_n):
                uv = unit_values.get(ei)
                if isinstance(uv, dict):
                    comp_errors.append(uv.get("completeness_error"))
                    comp_abs.append(uv.get("completeness_abs_error"))
                    comp_rel.append(uv.get("completeness_rel_error"))
                    baseline_scores.append(uv.get("baseline_score"))
            residual_error["integrated_gradients_completeness_error"] = _confidence(comp_errors)
            residual_error["integrated_gradients_completeness_abs_error"] = _confidence(comp_abs)
            residual_error["integrated_gradients_completeness_rel_error"] = _confidence(comp_rel)
            residual_error["integrated_gradients_baseline_score"] = _confidence(baseline_scores)
            residual_error["method_note"] = "Completeness error = sum(IG attributions) - (F(input) - F(baseline)); midpoint Riemann sampling error decreases with steps."
        elif kind == "direct_attribution":
            resids = []
            for ei in range(E_n):
                if baseline is not None:
                    resids.append(baseline["direct_public"][ei].get("residual"))
            residual_error["direct_attribution_residual"] = _confidence(resids)
            if baseline is not None:
                residual_error["direct_attribution_residual_fraction"] = baseline["direct_public"][0].get("residual_fraction")
                residual_error["direct_attribution_score_match_error"] = baseline["direct_public"][0].get("score_match_error")
            residual_error["method_note"] = "Residual = score - sum(additive embedding/attention/MLP components); derived decomposition residual, not an intervention."
        confidence_top = {
            "n_examples": E_n,
            "available": E_n > 1,
            "method": "per-node values aggregate over aligned examples with mean and normal-approx 95% CI; single example has no interval",
            "note": "single example: no cross-example confidence interval" if E_n == 1 else "across-example confidence shown per node",
        }

    # strip private helper keys from nodes
    clean_nodes = []
    for n in nodes:
        nn = {k: v for k, v in n.items() if not str(k).startswith("_")}
        clean_nodes.append(nn)
    nodes = clean_nodes
    if direct_primary is not None:
        residual_error.setdefault("direct_attribution_residual", _confidence([direct_primary.get("residual")]))
        residual_error.setdefault("direct_attribution_residual_fraction", direct_primary.get("residual_fraction"))
        residual_error.setdefault("direct_attribution_score_match_error", direct_primary.get("score_match_error"))
    if baseline is not None and not residual_error.get("direct_attribution_residual"):
        residual_error["direct_attribution_residual"] = _confidence([e.get("residual") for e in baseline["direct_public"]])
        residual_error["direct_attribution_residual_fraction"] = baseline["direct_public"][0].get("residual_fraction")
        residual_error["direct_attribution_score_match_error"] = baseline["direct_public"][0].get("score_match_error")

    # ---- evidence views (kept distinct)
    measured_used = kind in MEASURED_KINDS
    gradient_used = kind in GRADIENT_KINDS
    direct_used = kind == "direct_attribution"
    evidence_views = {
        "measured_intervention": {
            "used_by_result": measured_used,
            "definition": "Measured score change from an isolated forward pass with an explicit activation replacement/ablation; causal only under the patching assumptions shown.",
            "summary": (
                {"kind": kind, "cells_completed": len(cells_out), "metric": default_metric}
                if measured_used else {"reason": "not the primary evidence for this result; see direct attribution/local gradient"}
            ),
        },
        "local_gradient": {
            "used_by_result": gradient_used,
            "definition": "Local first-order gradient product at the current input (gradient × input) or path-integrated gradients from a chosen baseline; not a measured intervention.",
            "summary": (
                {"kind": kind, "method": "integrated_gradients_midpoint" if kind == "integrated_gradients" else "gradient_x_input"}
                if gradient_used else {"reason": "not the primary evidence for this result"}
            ),
        },
        "direct_attribution": {
            "used_by_result": direct_used,
            "definition": "Additive decomposition of the clean run score through the final norm/unembedding direction; not a causal intervention and may have residual error.",
            "summary": direct_primary or None,
        },
    }

    assumptions = list(plan["assumptions"] or [])
    assumptions.extend([
        "All explicit experiments run on isolated local forward passes with the captured model/knob snapshot; the live paused control context, KV cache, interventions, weights, knobs and cursor are not mutated or advanced.",
        "The authoritative model math stays in Python; all heatmap/3D values are the same numbers as the linked table and are bound to the returned control/session/model revisions.",
    ])

    result = {
        "schema": CIRCUITS_SCHEMA,
        "version": CIRCUITS_VERSION,
        "ok": True,
        "kind": kind,
        "evidence": evidence,
        "status": status,
        "partial": bool(partial),
        "binding": copy.deepcopy(binding),
        "scope": copy.deepcopy(scope),
        "request": copy.deepcopy(spec),
        "limits": copy.deepcopy(spec.get("limits") or {}),
        "target": target,
        "score": score_block,
        "examples": examples_public,
        "alignment": {
            "pairs": copy.deepcopy(plan["examples_public"][0]["alignment"]),
            "aligned_count": plan["examples_public"][0]["aligned_count"],
            "unaligned_clean": plan["examples_public"][0]["unaligned_clean"],
            "unaligned_corrupt": plan["examples_public"][0]["unaligned_corrupt"],
            "tokenization_mismatch": plan["examples_public"][0]["tokenization_mismatch"],
            "explicit_source_target": True,
            "rule": "alignment pairs map [source=clean position, target=corrupted position]; patch writes clean activations at source positions into corrupted positions; recovery is evaluated at each run's last token prediction",
        },
        "grid": grid_out,
        "cells": cells_out,
        "nodes": nodes,
        "edges": edges,
        "axis_labels": (grid_out or {}).get("axis_labels") if grid_out else None,
        "metric": default_metric,
        "confidence": confidence_top,
        "residual_error": residual_error,
        "direct_attribution": direct_primary,
        "evidence_views": evidence_views,
        "assumptions": assumptions,
        "warnings": warnings,
        "runtime": runtime or {},
        "labels": {
            "authoritative": "Scores, logits/margins, token ids, graph plan slots and all intervention/delta values are computed in Python by the isolated experiment runner from authoritative model/tokenizer state; results are bound to the returned control revision/cursor + session/model revision.",
            "measured": "patch_grid, ablation and patch_path values are measured intervention outcomes from isolated forward passes.",
            "gradient": "gradient_x_input and integrated_gradients values are local gradient-based attributions, not measured interventions.",
            "direct": "direct_attribution values are an additive decomposition through the final output direction, not a causal intervention; residual error is reported.",
            "derived": "Confidence intervals, normalization/recovery ratios, incremental path deltas, residual diagnostics and 3D coordinates are derived from the authoritative per-example numbers shown in the table.",
            "sampled": "Integrated gradients uses the chosen number of midpoint sample steps; baseline selection and step count are explicit and affect sampled values.",
            "isolation": "Local hooks and gradient scopes are tracked and released on completion/cancel/failure; live paused state is untouched and no autoplay/run-ahead occurs.",
            "binding": "Any control revision/cursor or session/model change invalidates this result; stale results are rejected before display.",
            "resume": "Completed units are kept across cancel/resume; a cancelled in-progress multi-step integrated-gradients example restarts that unit from its first step, and cumulative forwards stay bounded by max_runs.",
        },
        "isolation": {
            "explicit_experiment": True,
            "live_state_untouched": True,
            "mutates_control": False,
            "mutates_session": False,
            "uses_live_interventions": False,
            "uses_live_cache": False,
            "local_hook_objects_only": True,
            "torch_hook_registry_mutations": 0,
            "labels": {
                "context": "experiments do not read or edit the live paused context or its KV cache",
                "snapshot": "weights/knobs/tokenizer are captured at job start and bound to the returned model/session revisions",
            },
        },
    }
    return result


def _node_label(kind: str, c: dict[str, Any], meta: dict[str, Any]) -> str:
    if c["kind"] == "token":
        return f"{kind} token {meta.get('position')} {meta.get('token')!r}"
    if c["kind"] == "direct_component":
        if c.get("part") == "embed":
            return "direct attribution · embed"
        return f"direct attribution · slot {c.get('slot')} {c.get('part')}"
    if c["kind"] == "direct_head":
        return f"direct attribution · slot {c.get('slot')} head {c.get('head')}"
    if c["kind"] == "direct_channel":
        return f"direct attribution · slot {c.get('slot')} channel {c.get('channel')}"
    return str(c.get("id"))


def _attribution_coord(kind: str, c: dict[str, Any], plan: dict[str, Any]) -> list[float]:
    if c["kind"] == "token":
        return [float(c["position"]), 0.0, 0.0]
    if c["kind"] == "direct_component":
        return [float(c.get("col_index", 0)), 0.0, 0.0]
    if c["kind"] in ("direct_head", "direct_channel"):
        return [float(c.get("col_value", c.get("col_index", 0))), float(c.get("row_index", 0)) + 1.0, 0.0]
    return [0.0, 0.0, 0.0]


def _build_measured_nodes(
    plan: dict[str, Any], baseline: dict[str, Any], cells_out: list[dict[str, Any]], cell_results: dict[int, dict[str, Any]],
    grid_spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    kind = plan["kind"]
    evidence = EVIDENCE_MEASURED
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    primary_ex = plan["examples"][0]
    if kind in ("patch_grid", "ablation"):
        rows = grid_spec.get("rows") or []
        cols = grid_spec.get("cols") or []
        n_rows, n_cols = len(rows), len(cols)
        cell_by_rc: dict[tuple[int, int], dict[str, Any]] = {}
        for ci, cell in enumerate(plan["cells"]):
            res = cell_results.get(ci)
            if res is None:
                continue
            ri = int(cell.get("row_index", 0))
            coi = int(cell.get("col_index", 0))
            cell_by_rc[(ri, coi)] = res
            meta = _cell_public_meta(plan, cell, primary_ex, kind)
            tok_label = meta.get("tokens", [{}])[0].get("token") if meta.get("tokens") else None
            coord = [float(coi), float(ri + 1), 0.0]
            label = f"{kind} · slot {meta.get('slot')} {meta.get('slot_id')} → L{meta.get('source_layer')} · {meta.get('hook')}"
            if meta.get("head") is not None:
                label += f" · head {meta.get('head')}"
            if meta.get("channel") is not None:
                label += f" · channel {meta.get('channel')}"
            if meta.get("position") is not None:
                label += f" · pos {meta.get('position')} {tok_label!r}"
            node = {
                "id": res["id"], "kind": "tested_node", "cell_kind": "grid_cell",
                "evidence": evidence, "label": label, "value": res.get("value"),
                "score": res.get("score"), "delta": res.get("delta"), "recovery": res.get("recovery"),
                "normalized": res.get("normalized"), "metric": res.get("metric"),
                **{k: meta.get(k) for k in ("slot", "slot_id", "source_layer", "hook", "position", "positions", "tokens", "head", "channel", "row_index", "col_index")},
                "row": meta.get("row"), "col": meta.get("col"), "token": tok_label,
                "source_token": meta.get("tokens", [{}])[0].get("source_token") if meta.get("tokens") else None,
                "step": None, "coord": coord,
                "confidence": res.get("confidence"), "complete": True,
            }
            nodes.append(node)
        # context/output nodes + edges
        if grid_spec.get("cols_axis") == "position":
            top_slot_idx = n_rows - 1
            ctx_ids: list[str] = []
            for coi, col in enumerate(cols):
                # only add context token if some tested cell exists in this column
                col_cells = [(ri, res) for (ri, c2), res in cell_by_rc.items() if c2 == coi]
                if not col_cells:
                    continue
                cid = f"ctx|target_token:{col.get('position')}"
                ctx_ids.append(cid)
                tok_text = col.get("token", "?")
                source_text = col.get("source_token")
                nodes.append({
                    "id": cid, "kind": "context_token", "cell_kind": None, "evidence": "input_context",
                    "label": f"target token pos {col.get('position')} {tok_text!r}" + (f" ← clean source {source_text!r}" if source_text is not None else ""),
                    "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                    "slot": None, "slot_id": None, "source_layer": None, "hook": None,
                    "position": col.get("position"), "positions": [col.get("position")], "token": tok_text, "source_token": source_text,
                    "head": None, "channel": None, "step": None,
                    "coord": [float(coi), 0.0, 0.0], "confidence": None, "complete": True, "row_index": None, "col_index": coi,
                })
                col_cells.sort(key=lambda x: x[0])
                parents = [cid]
                for ri, res in col_cells:
                    nid = res["id"]
                    for p in parents:
                        edges.append({"id": f"{p}->{nid}", "source": p, "target": nid, "kind": "flow"})
                    parents = [nid]
                # top-most tested node will connect to output later
                if parents and parents[0] != cid:
                    cell_by_rc[(n_rows, coi)] = {"id": parents[0]}
            output_id = "out|target_score"
            nodes.append({
                "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
                "label": f"target {plan['spec'].get('target', {}).get('score_kind', 'logit')} score at last position",
                "value": baseline["examples"][0]["clean_score"] if baseline else None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [(n_cols - 1) / 2.0 if n_cols else 0.0, float(n_rows + 1), 0.0],
                "confidence": None, "complete": True,
            })
            for coi in range(n_cols):
                top = cell_by_rc.get((n_rows, coi))
                if top:
                    edges.append({"id": f"{top['id']}->{output_id}", "source": top["id"], "target": output_id, "kind": "flow"})
        else:
            # head/channel grid: one context node for selected tokens
            positions = primary_ex["patch_positions"] if kind == "patch_grid" else primary_ex["ablation_positions"]
            pos_label = ",".join(str(p) for p in positions[:6]) + ("…" if len(positions) > 6 else "")
            ctx_id = "ctx|selected_positions"
            nodes.append({
                "id": ctx_id, "kind": "context_positions", "cell_kind": None, "evidence": "input_context",
                "label": f"positions [{pos_label}] of {primary_ex['corrupt_text'] if kind == 'patch_grid' else primary_ex['clean_text']!r}",
                "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None,
                "position": None, "positions": positions, "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [(n_cols - 1) / 2.0 if n_cols else 0.0, 0.0, 0.0], "confidence": None, "complete": True,
            })
            # edges by col chain across tested rows
            for coi in range(n_cols):
                chain = []
                for ri in range(n_rows):
                    res = cell_by_rc.get((ri, coi))
                    if res is not None:
                        chain.append(res["id"])
                if chain:
                    edges.append({"id": f"{ctx_id}->{chain[0]}", "source": ctx_id, "target": chain[0], "kind": "flow"})
                    for a, b in zip(chain, chain[1:]):
                        edges.append({"id": f"{a}->{b}", "source": a, "target": b, "kind": "flow"})
                        cell_by_rc.setdefault((n_rows, coi), {"id": b})
                    cell_by_rc[(n_rows, coi)] = {"id": chain[-1]}
            output_id = "out|target_score"
            nodes.append({
                "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
                "label": f"target {'margin' if plan['target_spec'].get('alt_id') is not None else 'logit'} score at last position",
                "value": baseline["examples"][0]["clean_score"] if baseline else None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [(n_cols - 1) / 2.0 if n_cols else 0.0, float(n_rows + 1), 0.0],
                "confidence": None, "complete": True,
            })
            for coi in range(n_cols):
                top = cell_by_rc.get((n_rows, coi))
                if top:
                    edges.append({"id": f"{top['id']}->{output_id}", "source": top["id"], "target": output_id, "kind": "flow"})
    else:  # patch_path
        input_id = "ctx|corrupt_path_input"
        nodes.append({
            "id": input_id, "kind": "path_input", "cell_kind": None, "evidence": "input_context",
            "label": "corrupted run baseline" + (f" {primary_ex['corrupt_text']!r}" if False else ""),
            "value": baseline["examples"][0]["corrupt_score"] if baseline else None,
            "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
            "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
            "token": None, "source_token": None, "head": None, "channel": None, "step": None,
            "coord": [-1.0, 0.0, 0.0], "confidence": None, "complete": True,
        })
        prev = input_id
        for ci, cell in enumerate(plan["cells"]):
            res = cell_results.get(ci)
            if res is None:
                continue
            coord = [float(ci), 0.0, 0.0]
            node = {
                "id": res["id"], "kind": "tested_node", "cell_kind": "path_step", "evidence": evidence,
                "label": f"path step {ci}: patch {res.get('hook')} at slot {res.get('slot')} {res.get('slot_id')} → L{res.get('source_layer')}",
                "value": res.get("value"), "score": res.get("score"), "delta": res.get("delta"),
                "recovery": res.get("recovery"), "normalized": res.get("normalized"), "metric": res.get("metric"),
                "slot": res.get("slot"), "slot_id": res.get("slot_id"), "source_layer": res.get("source_layer"),
                "hook": res.get("hook"), "position": None, "positions": res.get("positions"),
                "token": None, "source_token": None, "head": None, "channel": None,
                "step": ci, "coord": coord, "confidence": res.get("confidence"), "complete": True,
                "incremental_delta": res.get("incremental_delta"),
            }
            nodes.append(node)
            edges.append({"id": f"{prev}->{res['id']}", "source": prev, "target": res["id"], "kind": "flow"})
            prev = res["id"]
        output_id = "out|target_score"
        nodes.append({
            "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
            "label": "target score at last position",
            "value": baseline["examples"][0]["clean_score"] if baseline else None,
            "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
            "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
            "token": None, "source_token": None, "head": None, "channel": None, "step": None,
            "coord": [float(len(plan["cells"])), 0.0, 0.0], "confidence": None, "complete": True,
        })
        if prev != input_id:
            edges.append({"id": f"{prev}->{output_id}", "source": prev, "target": output_id, "kind": "flow"})
    # attach parents to nodes for exact table view
    parents: dict[str, list[str]] = {}
    for e in edges:
        parents.setdefault(e["target"], []).append(e["source"])
    for n in nodes:
        n["parents"] = parents.get(n["id"], [])
    return nodes, edges, []


def _link_attribution_nodes(plan: dict[str, Any], nodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kind = plan["kind"]
    edges: list[dict[str, Any]] = []
    by_id = {n["id"]: n for n in nodes}
    if kind in ("gradient_x_input", "integrated_gradients"):
        output_id = "out|target_score"
        nodes.append({
            "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
            "label": "target score at last position",
            "value": plan["spec"].get("target", {}).get("score_kind", "logit"),
            "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
            "slot": None, "slot_id": None, "source_layer": None, "hook": None,
            "position": None, "positions": None, "token": None, "source_token": None, "head": None, "channel": None, "step": None,
            "coord": [(_max_coord(nodes, 0) / 2.0), 1.0, 0.0], "confidence": None, "complete": True,
        })
        for n in nodes:
            if n["id"] == output_id:
                continue
            if n.get("kind") == "tested_node":
                edges.append({"id": f"{n['id']}->{output_id}", "source": n["id"], "target": output_id, "kind": "flow"})
    else:
        axis = plan["spec"].get("axis")
        if axis == "components":
            input_id = "ctx|clean_input"
            nodes.append({
                "id": input_id, "kind": "input_context", "cell_kind": None, "evidence": "input_context",
                "label": "clean input residual",
                "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [-1.0, 0.0, 0.0], "confidence": None, "complete": True,
            })
            output_id = "out|target_score"
            nodes.append({
                "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
                "label": "target score at last position",
                "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [float(len([x for x in nodes if x.get("kind") == "tested_node"])), 0.0, 0.0],
                "confidence": None, "complete": True,
            })
            for n in nodes:
                if n.get("kind") == "tested_node":
                    edges.append({"id": f"{input_id}->{n['id']}", "source": input_id, "target": n["id"], "kind": "flow"})
                    edges.append({"id": f"{n['id']}->{output_id}", "source": n["id"], "target": output_id, "kind": "flow"})
        else:
            # direct head/channel grid: chain rows per column like measured grid
            grid_spec = plan["grid_spec"]
            n_rows = len(grid_spec.get("rows") or [])
            n_cols = len(grid_spec.get("cols") or [])
            ctx_id = "ctx|clean_last_token"
            nodes.append({
                "id": ctx_id, "kind": "input_context", "cell_kind": None, "evidence": "input_context",
                "label": "clean last token residual (readout position)",
                "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [(n_cols - 1) / 2.0 if n_cols else 0.0, 0.0, 0.0], "confidence": None, "complete": True,
            })
            top_by_col: dict[int, str] = {}
            for coi in range(n_cols):
                chain = []
                for ri in range(n_rows):
                    cand = next((n for n in nodes if n.get("cell_kind") in ("direct_head", "direct_channel") and n.get("col_index") == coi and n.get("row_index") == ri), None)
                    if cand is not None:
                        chain.append(cand["id"])
                if chain:
                    edges.append({"id": f"{ctx_id}->{chain[0]}", "source": ctx_id, "target": chain[0], "kind": "flow"})
                    for a, b in zip(chain, chain[1:]):
                        edges.append({"id": f"{a}->{b}", "source": a, "target": b, "kind": "flow"})
                    top_by_col[coi] = chain[-1]
            output_id = "out|target_score"
            nodes.append({
                "id": output_id, "kind": "output_readout", "cell_kind": None, "evidence": "score_definition",
                "label": "target score at last position",
                "value": None, "score": None, "delta": None, "recovery": None, "normalized": None, "metric": None,
                "slot": None, "slot_id": None, "source_layer": None, "hook": None, "position": None, "positions": None,
                "token": None, "source_token": None, "head": None, "channel": None, "step": None,
                "coord": [(n_cols - 1) / 2.0 if n_cols else 0.0, float(n_rows + 1), 0.0], "confidence": None, "complete": True,
            })
            for coi, tid in top_by_col.items():
                edges.append({"id": f"{tid}->{output_id}", "source": tid, "target": output_id, "kind": "flow"})
    parents: dict[str, list[str]] = {}
    for e in edges:
        parents.setdefault(e["target"], []).append(e["source"])
    for n in nodes:
        n["parents"] = parents.get(n["id"], [])
    return nodes, edges


def _max_coord(nodes: list[dict[str, Any]], idx: int) -> float:
    vals = [float(n.get("coord", [0, 0, 0])[idx]) for n in nodes if n.get("kind") == "tested_node"]
    return max(vals) if vals else 0.0


# ---------------------------------------------------------------- public helpers
def experiment_public_request(plan: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(plan["spec"])


def model_space_snapshot(model: Any, tok: Any) -> dict[str, Any]:
    try:
        return {
            "model_version": int(getattr(model, "version", 0)),
            "model_fingerprint": H.model_fingerprint(model),
            "tokenizer_fingerprint": H.tokenizer_fingerprint(tok),
            "d_model": int(getattr(model, "d", 0)),
        }
    except Exception:
        return {"model_version": int(getattr(model, "version", 0))}
