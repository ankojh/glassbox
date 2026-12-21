"""Ticket 18 · explain logits and predictions across depth.

Authoritative readout math runs in Python over fresh full forward captures of
the real model (reusing :func:`lab.norms.capture_forward` with isolated edits,
all-token logits, residual capture and the real unembedding path).  The browser
only renders backend-derived values, never model arithmetic.

The visible chain for a selected token row is the model's actual readout order:

    raw residual hidden row (embed / resid_pre / resid_mid / resid_post)
      -> final normalization (RMSNorm or supported LayerNorm; weight, optional
         bias, epsilon; final_norm knob)
      -> output matrix U (tied model.embed_tokens.weight or independent
         lm_head.weight; isolated copies never mutate storage)
      -> target dot products (reusing QkvEngine._matmul_block)
      -> optional lm_head bias (added once)
      -> unembed_scale (applied after bias)
      -> stable float64 logsumexp -> full-vocabulary probabilities, ranks,
         entropy, margin, ties, omitted mass and teacher-forced surprise.

Intermediate final-normalized/unembedded rows are explicitly marked as probes;
the final row is the actual captured model output.  Competing token IDs can be
pinned, and depth/sublayer lenses are served as bounded pages with exact omitted
counts.

Isolated workspace rules edit hidden values at their real forward boundary
(final post-hook normalized row, raw final residual, or an intermediate slot
sublayer), output matrix coefficients (effective readout matrix copy) or logit
bias in their actual order.  Every preview/apply recomputes a fresh full
forward; live session state, weights, interventions and cache are never
mutated.  V1 behaviour is unchanged unless the new readout endpoints or
workspaces are used.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import norms as Norm
from . import qkv as Qkv

READOUT_SCHEMA = "glassbox.v2.readout"
READOUT_VERSION = 1

READOUT_CAPTURE_OPS = {
    "embed", "resid_pre", "resid_mid", "resid_post",
    "attn_out", "mlp_out", "final_norm", "final", "logits",
}
DEPTH_SUBLAYERS = ("pre", "mid", "post")
HIDDEN_EDIT_KINDS = ("zero", "set", "add", "rescale", "clamp", "patch")
READOUT_EDIT_KINDS = ("hidden", "output_coeff", "logit_bias")
MAX_PINS = 16
MAX_TOP_K = 24
MAX_LENS_LIMIT = 24
MAX_TOKEN_LIMIT = 24
MAX_GRID_CELLS = 192
MAX_DEPTH_LIMIT = 96
MAX_HIDDEN_LIMIT = 64
MAX_TERM_LIMIT = 48
MAX_VECTOR_LIMIT = 48
MAX_COORDS_PER_RULE = 128
MAX_DIRECT_TARGETS = 16

_LN2 = math.log(2.0)


class ReadoutError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> ReadoutError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return ReadoutError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return None
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f


def _exact(v: Any) -> str | None:
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return repr(f)


def _finite_float(raw: Any, field_name: str, *, default: float | None = None) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    try:
        val = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except Exception:
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field_name} must be finite", reason="nonfinite_value", field=field_name)
    return val


def _int_value(raw: Any, field_name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
    if isinstance(raw, float):
        if not raw.is_integer():
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(raw)
    elif isinstance(raw, int):
        val = int(raw)
    else:
        s = str(raw).strip()
        if not __import__("re").fullmatch(r"[+-]?\d+", s):
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(s)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{field_name} {val} is below minimum {min_v}", reason="out_of_range", field=field_name, min=min_v, value=val)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{field_name} {val} is above maximum {max_v}", reason="out_of_range", field=field_name, max=max_v, value=val)
    return val


def _int_list(raw: Any, field_name: str, *, min_v: int, max_v: int, max_len: int | None = None) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [x.strip() for x in raw.split(",") if x.strip()]
        items: list[Any] = parts
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        items = [raw]
    out: list[int] = []
    for x in items:
        v = _int_value(x, f"{field_name}[]", min_v=min_v, max_v=max_v)
        if v not in out:
            out.append(v)
    if max_len is not None and len(out) > max_len:
        raise _err("invalid_request", f"{field_name} has {len(out)} entries; maximum is {max_len}", reason="too_many_items", field=field_name, max=max_len)
    return out


def _apply_values(vals: torch.Tensor, rule: Mapping[str, Any], dtype: torch.dtype) -> torch.Tensor:
    mode = str(rule.get("mode"))
    if mode == "zero":
        return torch.zeros_like(vals)
    if mode == "set":
        return torch.full_like(vals, float(rule["value"]))
    if mode == "add":
        return vals + float(rule["value"])
    if mode == "rescale":
        return vals * float(rule["factor"])
    if mode == "clamp":
        lo = rule.get("min")
        hi = rule.get("max")
        return torch.clamp(vals, min=float(lo) if lo is not None else None, max=float(hi) if hi is not None else None)
    if mode == "patch":
        vec = torch.tensor(rule["values"], dtype=vals.dtype, device=vals.device).reshape(1, -1)
        return vec.expand_as(vals).clone()
    raise _err("invalid_request", f"unsupported edit mode {mode!r}", reason="unsupported_mode")


def _apply_scalar(old: float, rule: Mapping[str, Any]) -> float:
    mode = str(rule.get("mode"))
    if mode == "zero":
        return 0.0
    if mode == "set":
        return float(rule["value"])
    if mode == "add":
        return float(old) + float(rule["value"])
    if mode == "rescale":
        return float(old) * float(rule["factor"])
    if mode == "clamp":
        lo = rule.get("min")
        hi = rule.get("max")
        out = float(old)
        if lo is not None:
            out = max(out, float(lo))
        if hi is not None:
            out = min(out, float(hi))
        return out
    raise _err("invalid_request", f"unsupported bias edit mode {mode!r}", reason="unsupported_mode")


def _vec_summary(v: torch.Tensor | None) -> dict[str, Any]:
    return Norm.vec_summary(v)


def _row_uid_list(s: Any) -> list[int]:
    return [int(t.get("uid", -1)) for t in list(getattr(s, "ctx", []) or [])]


@dataclass
class ReadoutState:
    rules: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "ReadoutState":
        return ReadoutState(rules=copy.deepcopy(self.rules))

    def is_empty(self) -> bool:
        return not self.rules

    def summary(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for r in self.rules:
            k = str(r.get("kind", ""))
            kinds[k] = kinds.get(k, 0) + 1
        return {
            "rules": copy.deepcopy(self.rules),
            "rule_count": len(self.rules),
            "kind_counts": kinds,
            "hidden_rule_count": sum(1 for r in self.rules if r.get("kind") == "hidden"),
            "output_coeff_rule_count": sum(1 for r in self.rules if r.get("kind") == "output_coeff"),
            "logit_bias_rule_count": sum(1 for r in self.rules if r.get("kind") == "logit_bias"),
            "stages": sorted({str(r.get("stage") or "") for r in self.rules}),
            "rule_order": "applied sequentially in list order; stage execution order is hidden -> output coefficients -> bias -> unembed_scale -> softmax",
        }


class ReadoutEngine:
    """Authoritative readout inspector + isolated readout-stage editor."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self.qkv = Qkv.QkvEngine(session, model, tok)

    # ------------------------------------------------------------- binding
    def slots(self) -> list[dict[str, Any]]:
        return Qkv._slot_table(self.m, dict(getattr(self.m, "knobs", {}) or {}))

    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self.qkv.bind(extra)

    def _token_rows(self) -> list[dict[str, Any]]:
        s = self.s
        out: list[dict[str, Any]] = []
        for i, t in enumerate(list(getattr(s, "ctx", []) or [])):
            uid = int(t.get("uid", -1))
            info = self._tok_info(int(t.get("id", -1)))
            try:
                pos = float(s.eff_pos(i))
            except Exception:
                pos = float(i)
            out.append({
                "index": i, "uid": uid, "id": int(t.get("id", -1)),
                "text": info["text"], "piece": info["piece"], "special": info["special"],
                "hidden": bool(t.get("hidden")),
                "position": _jnum(pos),
            })
        return out

    def _tok_info(self, tid: int) -> dict[str, Any]:
        tid = int(tid)
        info: dict[str, Any] = {}
        try:
            raw = self.tok.info(tid) if hasattr(self.tok, "info") else {}
            if isinstance(raw, Mapping):
                info = dict(raw)
        except Exception:
            info = {}
        text = info.get("text")
        if text is None:
            try:
                text = self.tok.text(tid)
            except Exception:
                text = None
        piece = info.get("piece")
        if piece is None:
            try:
                piece = self.tok.piece(tid)
            except Exception:
                piece = None
        out_id = info.get("id")
        return {
            "id": tid,
            "text": None if text is None else str(text),
            "piece": None if piece is None else str(piece),
            "special": bool(info.get("special", False)),
            "reported_id": out_id,
        }

    def _label_dup_map(self) -> dict[str, Any]:
        tok = self.tok
        cached = getattr(tok, "_readout_label_dup_cache", None)
        if isinstance(cached, dict) and "scope" in cached:
            return cached
        V = int(self.m.V)
        texts: list[str | None] | None = None
        raw_texts = getattr(tok, "_texts", None)
        if isinstance(raw_texts, (list, tuple)) and len(raw_texts) >= V:
            texts = [None if t is None else str(t) for t in list(raw_texts[:V])]
        elif V <= 4096:
            built: list[str | None] = []
            for i in range(V):
                try:
                    built.append(str(self.tok.text(i)))
                except Exception:
                    built.append(None)
            texts = built
        if texts is None:
            res: dict[str, Any] = {
                "scope": "shown_candidates_only",
                "by_id": {},
                "note": "vocabulary is large and the tokenizer does not expose pre-decoded labels; duplicate decoded labels are flagged only for displayed ids",
            }
        else:
            cnt = Counter(t for t in texts if t is not None)
            groups: dict[str, list[int]] = defaultdict(list)
            for i, t in enumerate(texts):
                if t is not None:
                    groups[t].append(i)
            by_id: dict[int, list[Any]] = {}
            for i, t in enumerate(texts):
                if t is not None and cnt[t] > 1:
                    others = [j for j in groups[t] if j != i][:6]
                    by_id[i] = [int(cnt[t]), others]
            res = {
                "scope": "full_vocabulary",
                "by_id": by_id,
                "duplicate_id_count": len(by_id),
                "duplicate_label_group_count": sum(1 for c in cnt.values() if c > 1),
                "note": "decoded labels are display text only; token IDs are the canonical identity even when labels collide",
            }
        try:
            setattr(tok, "_readout_label_dup_cache", res)
        except Exception:
            pass
        return res

    def _tok_row(self, tid: int, label_map: Mapping[str, Any] | None = None) -> dict[str, Any]:
        info = self._tok_info(tid)
        dup_map = label_map if label_map is not None else self._label_dup_map()
        dup = (dup_map.get("by_id") or {}).get(int(tid))
        row = {
            "id": int(tid),
            "text": info["text"],
            "piece": info["piece"],
            "special": info["special"],
            "label": info["text"],
            "label_source": "decoded_tokenizer_text",
            "label_duplicate": bool(dup),
            "label_duplicate_count": int(dup[0]) if dup else 1,
            "label_duplicate_ids_sample": list(dup[1]) if dup else [],
            "label_identity": "token_id",
        }
        return row

    def _context_next_target_id(self, tokens: Sequence[Mapping[str, Any]], row: int) -> int | None:
        if 0 <= row + 1 < len(tokens):
            return int(tokens[row + 1]["id"])
        return None

    # ------------------------------------------------------------- knobs/eps
    def _final_norm_eps(self, cap: Mapping[str, Any]) -> float:
        eps = float((cap.get("knobs") or {}).get("rms_eps", getattr(self.m, "knobs", {}).get("rms_eps", 1e-5)))
        ov = getattr(self.m, "norm_eps_overrides", {}) or {}
        for key in ("final:-1", "final"):
            val = ov.get(key)
            if val is not None:
                return float(val)
        return eps

    def _norm_gain_key(self, W: Mapping[str, Any] | None = None) -> str:
        fn = getattr(self.m, "final_norm_weight_key", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:
                pass
        return "model.norm.weight"

    def _norm_bias_key(self, W: Mapping[str, Any] | None = None) -> str:
        fn = getattr(self.m, "final_norm_bias_key", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:
                pass
        return "model.norm.bias"

    def _final_norm_bias(self, cap: Mapping[str, Any]) -> torch.Tensor | None:
        W = cap.get("weights") or self.m.W
        if Norm._norm_kind(self.m) != "layernorm":
            return None
        fn = getattr(self.m, "norm_bias", None)
        if callable(fn):
            try:
                b = fn(None, "norm", W)
                if b is not None:
                    return b.detach().to("cpu")
            except Exception:
                pass
        b = W.get(self._norm_bias_key(W))
        return b.detach().to("cpu") if b is not None else None

    def _final_norm_rows(self, x: torch.Tensor, cap: Mapping[str, Any]) -> torch.Tensor:
        kn = cap.get("knobs") or {}
        W = cap.get("weights") or self.m.W
        w = W.get(self._norm_gain_key(W))
        if w is None:
            return x.clone()
        w = w.detach().to(device=x.device, dtype=x.dtype)
        bias = self._final_norm_bias(cap)
        if bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)
        eps = self._final_norm_eps(cap)
        enabled = bool(kn.get("final_norm", True))
        return self.m.norm_forward(x, w, bias, kind=Norm._norm_kind(self.m), eps=eps, enabled=enabled)

    def _effective_U_key(self, W: Mapping[str, Any]) -> str:
        fn = getattr(self.m, "unembed_weight_key", None)
        if callable(fn):
            try:
                return str(fn(W))
            except Exception:
                pass
        return "lm_head.weight" if "lm_head.weight" in W else "model.embed_tokens.weight"

    def _effective_U(self, cap: Mapping[str, Any]) -> torch.Tensor:
        W = cap.get("weights") or self.m.W
        key = self._effective_U_key(W)
        return W[key].detach().to("cpu").float()

    def _effective_bias(self, cap: Mapping[str, Any]) -> torch.Tensor | None:
        W = cap.get("weights") or self.m.W
        b = W.get("lm_head.bias")
        return b.detach().to("cpu").float() if b is not None else None

    def _unembed(self, hf: torch.Tensor, cap: Mapping[str, Any]) -> torch.Tensor:
        W = cap.get("weights") or self.m.W
        key = self._effective_U_key(W)
        U = W[key].to(device=hf.device, dtype=torch.float32)
        y = hf.to(torch.float32) @ U.T
        b = W.get("lm_head.bias")
        if b is not None:
            y = y + b.to(device=y.device, dtype=torch.float32)
        scale = float((cap.get("knobs") or {}).get("unembed_scale", 1.0))
        return y * scale

    # ------------------------------------------------------------- rules/capture
    def _weight_info(self) -> dict[str, Any]:
        has_lm = "lm_head.weight" in self.m.W
        ekey = self._effective_U_key(self.m.W)
        if not has_lm:
            fn = getattr(self.m, "embed_weight_key", None)
            ekey = str(fn()) if callable(fn) else "model.embed_tokens.weight"
        return {
            "tied_model": bool(not has_lm),
            "tied_config": bool(getattr(self.m, "tied", not has_lm)),
            "original_weight_key": "lm_head.weight" if has_lm else ekey,
            "original_bias_present": "lm_head.bias" in self.m.W,
            "output_matrix_shape": [int(self.m.V), int(self.m.d)],
            "shared_storage": bool(not has_lm),
            "note": (
                f"output matrix is tied to {ekey} (shared storage with token embeddings)"
                if not has_lm
                else "output matrix is an independent lm_head.weight parameter"
            ),
        }

    def _build_weights_override(self, state: ReadoutState, W: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any]]:
        override: dict[str, torch.Tensor] = {}
        has_lm = "lm_head.weight" in W
        base_key = self._effective_U_key(W)
        if not has_lm:
            fn = getattr(self.m, "embed_weight_key", None)
            base_key = str(fn()) if callable(fn) else "model.embed_tokens.weight"
        info = {
            **self._weight_info(),
            "coeff_rules": 0,
            "bias_rules": 0,
            "effective_weight_key": base_key,
            "effective_bias_key": "lm_head.bias" if "lm_head.bias" in W else None,
            "isolated_readout_copy": False,
            "shares_embedding_storage_in_candidate": bool(not has_lm),
            "bias_synthesized_candidate": False,
            "override_keys": [],
        }
        coeff_rules = [r for r in state.rules if r.get("kind") == "output_coeff"]
        bias_rules = [r for r in state.rules if r.get("kind") == "logit_bias"]
        if coeff_rules:
            base = W[base_key].detach().to("cpu").clone()
            for rule in coeff_rules:
                row = int(rule["vocab_id"])
                coords = torch.tensor([int(c) for c in rule["coords"]], dtype=torch.long)
                row_view = base[row]
                old = row_view.index_select(0, coords)
                new = _apply_values(old, rule, base.dtype)
                row_view.index_copy_(0, coords, new)
                info["coeff_rules"] += 1
            override["lm_head.weight"] = base
            info["effective_weight_key"] = "lm_head.weight"
            info["isolated_readout_copy"] = True
            info["shares_embedding_storage_in_candidate"] = False
            info["tied_isolated_copy"] = bool(not has_lm)
        else:
            info["tied_isolated_copy"] = False
        if bias_rules:
            if "lm_head.bias" in W and W["lm_head.bias"] is not None:
                base_b = W["lm_head.bias"].detach().to("cpu").to(torch.float32).clone()
            else:
                base_b = torch.zeros(int(self.m.V), dtype=torch.float32)
                info["bias_synthesized_candidate"] = True
            for rule in bias_rules:
                vid = int(rule["vocab_id"])
                old_v = float(base_b[vid].item())
                base_b[vid] = _apply_scalar(old_v, rule)
                info["bias_rules"] += 1
            override["lm_head.bias"] = base_b
            info["effective_bias_key"] = "lm_head.bias"
        if override:
            info["override_keys"] = sorted(override.keys())
        return (override if override else None), info

    def _make_edit_hook(self, rules: Sequence[Mapping[str, Any]]):
        hidden_rules = [(i, r) for i, r in enumerate(rules) if r.get("kind") == "hidden"]
        applied: list[dict[str, Any]] = []
        if not hidden_rules:
            return None, applied

        def hook(info: Mapping[str, Any], tensor: torch.Tensor) -> torch.Tensor:
            if str(info.get("timing") or "") != "after":
                return tensor
            op = str(info.get("operation") or "")
            slot = int(info.get("slot", -1))
            out = tensor
            mutated = False
            for idx, rule in hidden_rules:
                if str(rule.get("op")) != op:
                    continue
                if op in ("resid_pre", "resid_mid", "resid_post") and int(rule.get("slot", -1)) != slot:
                    continue
                if op in ("final", "embed") and slot != -1:
                    continue
                row = int(rule["row"])
                coords = torch.tensor([int(c) for c in rule["coords"]], dtype=torch.long)
                if row < 0 or row >= int(tensor.shape[1]):
                    continue
                if not mutated:
                    out = tensor.clone()
                    mutated = True
                coords_dev = coords.to(device=out.device)
                row_view = out[:, row, :]
                old_vals = row_view.index_select(1, coords_dev)
                new_vals = _apply_values(old_vals, rule, out.dtype)
                row_view.index_copy_(1, coords_dev, new_vals)
                applied.append({
                    "rule_index": int(idx), "kind": "hidden", "op": op, "slot": slot,
                    "layer": int(rule.get("layer", -1)), "row": row,
                    "coords": [int(c) for c in rule["coords"]], "mode": str(rule["mode"]),
                    "before": [_jnum(float(x)) for x in old_vals.detach().to("cpu").reshape(-1).tolist()],
                    "after": [_jnum(float(x)) for x in new_vals.detach().to("cpu").reshape(-1).tolist()],
                })
            return out

        return hook, applied

    def _capture(self, state: ReadoutState) -> tuple[dict[str, Any], dict[str, Any]]:
        s, m = self.s, self.m
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting the readout", reason="empty_context")
        supplied = dict(getattr(m, "knobs", {}) or {})
        override, weight_info = self._build_weights_override(state, m.W)
        hook, applied = self._make_edit_hook(state.rules)
        try:
            cap = Norm.capture_forward(
                s, m,
                weights_override=override,
                capture_ops=READOUT_CAPTURE_OPS,
                edit_hook=hook,
                logits_mode="all",
            )
        except Norm.NormError as exc:
            raise ReadoutError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        except ValueError as exc:
            raise _err("invalid_request", str(exc), reason="invalid_readout_configuration") from exc
        tokens = self._token_rows()
        slots = self.slots()
        meta = {
            "tokens": tokens,
            "slots": slots,
            "applied_log": applied,
            "weight_info": weight_info,
            "knobs": dict(cap.get("knobs") or {}),
            "live_ivs": [copy.deepcopy(dict(iv)) for iv in list(getattr(s, "interventions", []) or [])],
        }
        return cap, meta

    # ------------------------------------------------------------- selection
    def _parse_selection(self, params: Mapping[str, Any], T: int, slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        p = dict(params or {})
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting the readout", reason="empty_context")
        V, d = int(self.m.V), int(self.m.d)
        row = _int_value(
            p.get("token", p.get("pos", p.get("position", p.get("row")))),
            "token", default=T - 1, min_v=0, max_v=T - 1,
        )
        if slots:
            slot = _int_value(p.get("slot", p.get("layer_slot")), "slot", default=0, min_v=0, max_v=len(slots) - 1)
            layer = int(slots[slot]["layer"])
            occ = int(slots[slot]["occurrence"])
        else:
            slot = -1
            layer = -1
            occ = 0
        sub_raw = str(p.get("sublayer", "post") or "post").strip().lower()
        if slots:
            sub = {"pre": "pre", "mid": "mid", "post": "post", "resid_pre": "pre", "resid_mid": "mid",
                   "resid_post": "post", "before": "pre", "after_attn": "mid", "after": "post"}.get(sub_raw)
            if sub is None:
                raise _err("invalid_request", f"unknown sublayer {sub_raw!r}", reason="invalid_sublayer", allowed=list(DEPTH_SUBLAYERS))
        else:
            sub = "embed"
        coord = _int_value(p.get("coord", p.get("hidden_coord")), "coord", default=0, min_v=0, max_v=d - 1)
        pins_raw = p.get("pins", p.get("candidates", p.get("pinned", [])))
        if pins_raw is None:
            pins_raw = []
        if isinstance(pins_raw, str) and not pins_raw.strip():
            pins_raw = []
        pins = _int_list(pins_raw, "pins", min_v=0, max_v=V - 1, max_len=MAX_PINS)
        top_k = _int_value(p.get("top_k"), "top_k", default=8, min_v=1, max_v=MAX_TOP_K)
        focus_raw = p.get("focus_token_id", p.get("focus_id", p.get("vocab_id")))
        if focus_raw is None or (isinstance(focus_raw, str) and not focus_raw.strip()):
            focus_explicit = None
        else:
            focus_explicit = _int_value(focus_raw, "focus_token_id", min_v=0, max_v=V - 1)
        default_token_limit = min(10, T)
        default_start = max(0, T - default_token_limit)
        token_start = _int_value(p.get("token_start"), "token_start", default=default_start, min_v=0)
        if token_start >= T:
            token_start = max(0, T - 1)
        token_limit = _int_value(p.get("token_limit"), "token_limit", default=default_token_limit, min_v=1, max_v=MAX_TOKEN_LIMIT)
        token_end = min(T, token_start + token_limit)
        lens_offset = _int_value(p.get("lens_offset"), "lens_offset", default=0, min_v=0)
        lens_limit = _int_value(p.get("lens_limit"), "lens_limit", default=8, min_v=1, max_v=MAX_LENS_LIMIT)
        if lens_limit * (token_end - token_start) > MAX_GRID_CELLS:
            raise _err(
                "invalid_request",
                f"lens page would contain {lens_limit * (token_end - token_start)} cells; maximum is {MAX_GRID_CELLS}",
                reason="view_limit_exceeded", max_cells=MAX_GRID_CELLS,
                lens_limit=lens_limit, token_limit=token_end - token_start,
            )
        depth_offset = _int_value(p.get("depth_offset"), "depth_offset", default=0, min_v=0)
        depth_limit = _int_value(p.get("depth_limit"), "depth_limit", default=48, min_v=1, max_v=MAX_DEPTH_LIMIT)
        hidden_offset = _int_value(p.get("hidden_offset"), "hidden_offset", default=0, min_v=0)
        hidden_limit = _int_value(p.get("hidden_limit"), "hidden_limit", default=16, min_v=1, max_v=MAX_HIDDEN_LIMIT)
        term_offset = _int_value(p.get("term_offset"), "term_offset", default=0, min_v=0)
        term_limit = _int_value(p.get("term_limit"), "term_limit", default=12, min_v=1, max_v=MAX_TERM_LIMIT)
        vector_offset = _int_value(p.get("vector_offset"), "vector_offset", default=0, min_v=0)
        vector_limit = _int_value(p.get("vector_limit"), "vector_limit", default=12, min_v=1, max_v=MAX_VECTOR_LIMIT)
        return {
            "token": row, "slot": slot, "layer": layer, "occurrence": occ, "sublayer": sub,
            "coord": coord, "pins": pins, "focus_explicit": focus_explicit, "top_k": top_k,
            "token_start": token_start, "token_limit": token_limit, "token_end": token_end,
            "lens_offset": lens_offset, "lens_limit": lens_limit,
            "depth_offset": depth_offset, "depth_limit": depth_limit,
            "hidden_offset": hidden_offset, "hidden_limit": hidden_limit,
            "term_offset": term_offset, "term_limit": term_limit,
            "vector_offset": vector_offset, "vector_limit": vector_limit,
            "context_len": T, "vocab_size": V, "hidden_dim": d,
        }

    def _hidden_matrix_for(self, cap: Mapping[str, Any], op: str, slot: int, T: int, d: int, name: str) -> torch.Tensor:
        tensors = cap.get("tensors") or {}
        t = tensors.get((op, int(slot)))
        if t is None:
            raise _err("stale", f"captured hidden tensor {op} slot {slot} is unavailable", status=409, reason="capture_missing")
        t = t.detach().to("cpu").float()
        if t.dim() != 2 or t.shape[0] != T or t.shape[1] != d:
            raise _err("failed", f"{name} shape {list(t.shape)} does not match [{T}, {d}]", status=500, reason="shape_mismatch")
        return t

    def _final_raw_matrix(self, cap: Mapping[str, Any], slots: Sequence[Mapping[str, Any]], T: int, d: int) -> tuple[torch.Tensor, str, int]:
        if slots:
            slot = int(slots[-1]["slot"])
            return self._hidden_matrix_for(cap, "resid_post", slot, T, d, "resid_post (last slot)"), "resid_post", slot
        return self._hidden_matrix_for(cap, "embed", -1, T, d, "embed"), "embed", -1

    def _depth_rows(self, slots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [{
            "depth_index": 0, "kind": "probe", "sublayer": "embed", "layer": -1, "slot": -1,
            "occurrence": 0, "op": "embed", "label": "embed",
            "normalized_by": "final_norm_probe (model final norm applied to the embedding residual)",
            "convention": "final_norm_probe",
        }]
        for sm in slots:
            for sub in DEPTH_SUBLAYERS:
                op = {"pre": "resid_pre", "mid": "resid_mid", "post": "resid_post"}[sub]
                rows.append({
                    "depth_index": len(rows), "kind": "probe", "sublayer": sub,
                    "layer": int(sm["layer"]), "slot": int(sm["slot"]),
                    "occurrence": int(sm["occurrence"]), "op": op,
                    "label": f"L{int(sm['layer'])}.{sub} slot {int(sm['slot'])}",
                    "normalized_by": "final_norm_probe (model final norm applied to this intermediate residual; intermediate projection, not the model's actual readout)",
                    "convention": "final_norm_probe",
                })
        rows.append({
            "depth_index": len(rows), "kind": "final", "sublayer": "final", "layer": -1,
            "slot": -1, "occurrence": 0, "op": "final", "label": "final readout",
            "normalized_by": "actual model final norm + final hook (captured final hidden used by the model unembedding)",
            "convention": "actual_final_readout",
        })
        return rows

    # ------------------------------------------------------------- probabilities
    def _prob_core(self, logits_vec: torch.Tensor) -> dict[str, Any]:
        lf = logits_vec.detach().to("cpu").to(torch.float64)
        if lf.dim() != 1:
            lf = lf.reshape(-1)
        V = int(lf.numel())
        finite = torch.isfinite(lf)
        pos_inf = torch.isposinf(lf)
        neg_inf = torch.isneginf(lf)
        nan_mask = torch.isnan(lf)
        sort_key = torch.where(torch.isnan(lf), torch.full_like(lf, float("-inf")), lf)
        max_finite = None
        if bool(finite.any().item()):
            max_finite = float(lf[finite].max().item())
        pos_inf_count = int(pos_inf.sum().item())
        if pos_inf_count > 0:
            probs = pos_inf.to(torch.float64) / float(pos_inf_count)
            logprobs = torch.where(probs > 0, torch.log(torch.where(probs > 0, probs, torch.ones_like(probs))), torch.full_like(probs, float("-inf")))
            max_logit: Any = "inf"
            shifted_exp_sum: Any = "inf"
            lse: Any = "inf"
            max_val_float = float("inf")
        elif max_finite is None:
            probs = torch.zeros_like(lf)
            logprobs = torch.full_like(lf, float("-inf"))
            max_logit = "-inf"
            shifted_exp_sum = 0.0
            lse = "-inf"
            max_val_float = float("-inf")
        else:
            max_val_float = max_finite
            shifted = torch.where(finite, lf - max_val_float, torch.full_like(lf, float("-inf")))
            ex = torch.exp(shifted)
            sum_ex = float(ex.sum().item())
            if sum_ex > 0.0 and math.isfinite(sum_ex):
                probs = ex / sum_ex
                lse_val = max_val_float + math.log(sum_ex)
                lse = _jnum(lse_val)
                shifted_exp_sum = _jnum(sum_ex)
            else:
                probs = torch.zeros_like(lf)
                lse = "-inf"
                shifted_exp_sum = 0.0
            logprobs = torch.where(probs > 0, torch.log(torch.where(probs > 0, probs, torch.ones_like(probs))), torch.full_like(probs, float("-inf")))
            max_logit = _jnum(max_val_float)
        full_mass = float(probs.sum().item())
        nz = probs[probs > 0]
        entropy_nats = float(-(nz * torch.log(nz)).sum().item()) if int(nz.numel()) else 0.0
        entropy_bits = entropy_nats / _LN2
        order = torch.argsort(sort_key, descending=True, stable=True)
        top1_id = int(order[0].item()) if V > 0 else None
        top2_id = int(order[1].item()) if V > 1 else None
        top1_logit = lf[top1_id] if top1_id is not None else None
        top2_logit = lf[top2_id] if top2_id is not None else None
        margin_logit: Any = None
        margin_prob: Any = None
        if top1_id is not None and top2_id is not None:
            dlog = float(top1_logit.item()) - float(top2_logit.item())
            margin_logit = _jnum(dlog)
            margin_prob = _jnum(float(probs[top1_id].item()) - float(probs[top2_id].item()))
        top_tie_count = int((lf == top1_logit).sum().item()) if top1_id is not None and torch.isfinite(top1_logit) else 0
        if top1_id is not None and not torch.isfinite(top1_logit) and isinstance(max_logit, str):
            top_tie_count = int((lf == top1_logit).sum().item())
        top_tie_ids = [int(x) for x in order[:min(max(1, top_tie_count), 8)].tolist()] if top1_id is not None else []
        stats = {
            "vocab_size": V,
            "stable_logsumexp": lse if isinstance(lse, str) else _jnum(lse),
            "stable_logsumexp_exact": _exact(lse) if not isinstance(lse, str) else lse,
            "max_logit": max_logit,
            "shifted_exp_sum": shifted_exp_sum,
            "logsumexp_method": "max-shifted float64 softmax derived from captured float32 logits: m + log(sum(exp(logits - m)))",
            "full_vocab_mass": _jnum(full_mass),
            "full_vocab_mass_exact": _exact(full_mass),
            "mass_abs_error_from_one": _jnum(abs(full_mass - 1.0)),
            "mass_matches_one": bool(abs(full_mass - 1.0) <= 1e-9),
            "nonfinite_logits": int((~finite).sum().item()),
            "positive_inf_logits": pos_inf_count,
            "negative_inf_logits": int(neg_inf.sum().item()),
            "nan_logits": int(nan_mask.sum().item()),
            "entropy": {"nats": _jnum(entropy_nats), "bits": _jnum(entropy_bits)},
            "margin": {
                "top1_id": top1_id,
                "top2_id": top2_id,
                "top1_logit": _jnum(top1_logit.item()) if top1_id is not None else None,
                "top2_logit": _jnum(top2_logit.item()) if top2_id is not None else None,
                "top1_minus_top2_logit": margin_logit,
                "top1_minus_top2_prob": margin_prob,
                "definition": "margin = top1 logit - top2 logit (and top1 prob - top2 prob) with ties ordered deterministically by ascending token id; 0 when the top is tied",
            },
            "top_tie": {
                "is_tied": bool(top_tie_count > 1),
                "tie_count": int(top_tie_count),
                "ids_sample": top_tie_ids,
                "definition": "ties share rank 1 (competition rank = 1 + count of logits strictly greater); order among equals is ascending token id",
            },
        }
        return {"lf": lf, "probs": probs, "logprobs": logprobs, "order": order, "stats": stats, "V": V}

    def _row_for_id(self, core: Mapping[str, Any], tid: int, label_map: Mapping[str, Any], *, logit_override: Any = None) -> dict[str, Any]:
        tid = int(tid)
        lf = core["lf"]
        probs = core["probs"]
        logprobs = core["logprobs"]
        logit_v = float(lf[tid].item())
        prob_v = float(probs[tid].item())
        greater = int((lf > lf[tid]).sum().item())
        tie_count = int((lf == lf[tid]).sum().item())
        row = self._tok_row(tid, label_map)
        row.update({
            "logit": _jnum(logit_v) if logit_override is None else logit_override,
            "logit_exact": _exact(logit_v),
            "prob": _jnum(prob_v),
            "prob_exact": _exact(prob_v),
            "logprob": _jnum(float(logprobs[tid].item())) if prob_v > 0 else "-inf",
            "rank": 1 + greater,
            "rank_zero_based": greater,
            "tied": bool(tie_count > 1),
            "tie_count": int(tie_count),
        })
        return row

    def _token_ids_window(self, tokens: Sequence[Mapping[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
        out = []
        for j in range(max(0, start), min(len(tokens), end)):
            t = tokens[j]
            info = self._tok_info(int(t["id"]))
            out.append({
                "index": int(t["index"]), "id": int(t["id"]), "text": info["text"], "piece": info["piece"],
                "special": info["special"], "hidden": bool(t.get("hidden", False)),
                "position": t.get("position"),
            })
        return out

    # ------------------------------------------------------------- model outputs
    def _model_logits_matrix(self, cap: Mapping[str, Any], T: int, V: int) -> torch.Tensor:
        out = cap.get("out")
        lt = getattr(out, "logits", None) if out is not None else None
        if lt is not None:
            if lt.dim() == 3 and lt.shape[0] >= 1 and lt.shape[1] == T and lt.shape[2] == V:
                return lt[0].detach().to("cpu").float()
            if lt.dim() == 2 and lt.shape[0] == T and lt.shape[1] == V:
                return lt.detach().to("cpu").float()
        t = (cap.get("tensors") or {}).get(("logits", -1))
        if t is not None and t.dim() == 2 and t.shape[0] == T and t.shape[1] == V:
            return t.detach().to("cpu").float()
        raise _err("failed", "captured all-token logits matrix is unavailable", status=500, reason="logits_missing")

    def _derived_final_logits(self, cap: Mapping[str, Any], T: int, V: int) -> tuple[torch.Tensor, str]:
        tensors = cap.get("tensors") or {}
        hf = tensors.get(("final", -1))
        if hf is None:
            raise _err("stale", "captured final hidden state is unavailable", status=409, reason="capture_missing")
        hf = hf.detach().to("cpu").float()
        if hf.dim() != 2 or hf.shape[0] != T or hf.shape[1] != int(self.m.d):
            raise _err("failed", f"final hidden shape {list(hf.shape)} incompatible with [{T}, {int(self.m.d)}]", status=500, reason="shape_mismatch")
        return self._unembed(hf, cap), "final captured hidden row (post final hook) @ effective output matrix.T (+ bias) * unembed_scale"

    def _unembed_validation(self, cap: Mapping[str, Any], T: int, V: int, slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        d = int(self.m.d)
        model_logits = self._model_logits_matrix(cap, T, V)
        derived, formula = self._derived_final_logits(cap, T, V)
        if derived.shape != model_logits.shape:
            raise _err("failed", "derived logits shape does not match model logits", status=500, reason="shape_mismatch")
        diff = (derived.to(torch.float64) - model_logits.to(torch.float64)).abs()
        both_finite = torch.isfinite(derived) & torch.isfinite(model_logits)
        nonfinite_mismatch = int(((~torch.isfinite(derived)) != (~torch.isfinite(model_logits))).sum().item())
        max_abs = float(diff[both_finite].max().item()) if int(both_finite.sum().item()) else 0.0
        model_max_abs = float(model_logits[torch.isfinite(model_logits)].abs().max().item()) if int(torch.isfinite(model_logits).sum().item()) else 0.0
        eps32 = float(torch.finfo(torch.float32).eps)
        tol = max(1e-4, eps32 * max(1.0, model_max_abs) * 32.0)
        matches_all = bool(nonfinite_mismatch == 0 and max_abs <= tol)
        captured = (cap.get("tensors") or {}).get(("logits", -1))
        cap_max_abs = None
        cap_matches = None
        if isinstance(captured, torch.Tensor):
            ct = captured.detach().to("cpu").float()
            if tuple(ct.shape) == (T, V):
                cdiff = (ct.to(torch.float64) - model_logits.to(torch.float64)).abs()
                cf = torch.isfinite(ct) & torch.isfinite(model_logits)
                cap_max_abs = float(cdiff[cf].max().item()) if int(cf.sum().item()) else 0.0
                cap_matches = bool(cap_max_abs <= tol)
        # final norm probe parity against the captured final_norm op output (before final hook)
        raw_final, raw_op, raw_slot = self._final_raw_matrix(cap, slots, T, d)
        probe_hf = self._final_norm_rows(raw_final, cap)
        final_norm_cap = (cap.get("tensors") or {}).get(("final_norm", -1))
        probe_err = None
        probe_matches = True
        if isinstance(final_norm_cap, torch.Tensor):
            fn = final_norm_cap.detach().to("cpu").float()
            if tuple(fn.shape) == (T, d):
                pdiff = (probe_hf.to(torch.float64) - fn.to(torch.float64)).abs()
                pf = torch.isfinite(probe_hf) & torch.isfinite(fn)
                probe_err = float(pdiff[pf].max().item()) if int(pf.sum().item()) else 0.0
                fn_max = float(fn[torch.isfinite(fn)].abs().max().item()) if int(torch.isfinite(fn).sum().item()) else 0.0
                probe_tol = max(1e-4, eps32 * max(1.0, fn_max) * 32.0)
                probe_matches = bool(probe_err <= probe_tol)
        final_cap = (cap.get("tensors") or {}).get(("final", -1))
        hook_delta = None
        hook_changed = False
        if isinstance(final_norm_cap, torch.Tensor) and isinstance(final_cap, torch.Tensor):
            fn = final_norm_cap.detach().to("cpu").float()
            fc = final_cap.detach().to("cpu").float()
            if fn.shape == fc.shape:
                fdiff = (fc.to(torch.float64) - fn.to(torch.float64)).abs()
                ff = torch.isfinite(fc) & torch.isfinite(fn)
                hook_delta = float(fdiff[ff].max().item()) if int(ff.sum().item()) else 0.0
                hook_changed = bool(hook_delta > max(1e-5, eps32 * max(1.0, float(fc.abs().max().item()) if int(fc.numel()) else 1.0) * 32.0))
        # Cross-position full-vocabulary probability mass check without sorting.
        max_mass_err = 0.0
        lf = model_logits.detach().to("cpu").to(torch.float64)
        for r in range(T):
            row = lf[r]
            finite_row = torch.isfinite(row)
            if bool(torch.isposinf(row).any().item()):
                mass = 1.0
            elif not bool(finite_row.any().item()):
                mass = 0.0
            else:
                m = float(row[finite_row].max().item())
                shifted = torch.where(finite_row, row - m, torch.full_like(row, float("-inf")))
                ex = torch.exp(shifted)
                s_ex = float(ex.sum().item())
                mass = float((ex / s_ex).sum().item()) if s_ex > 0.0 and math.isfinite(s_ex) else 0.0
            max_mass_err = max(max_mass_err, abs(mass - 1.0))
        mass_ok = bool(max_mass_err <= 1e-9)
        return {
            "all_final_logits_match_model": matches_all,
            "all_token_parity": {
                "checked_rows": T, "vocab_size": V, "checked_values": T * V,
                "max_abs_error": _jnum(max_abs),
                "tolerance": _jnum(tol),
                "nonfinite_mismatch_count": nonfinite_mismatch,
                "matches": matches_all,
                "formula": formula,
                "compared_to": "Model forward output logits for every position and full vocabulary entry",
            },
            "captured_logits_vs_model_out": {
                "max_abs_error": _jnum(cap_max_abs) if cap_max_abs is not None else None,
                "matches": cap_matches,
                "note": "captured logits tensor vs out.logits all-token matrix",
            },
            "final_norm_probe_parity": {
                "raw_source": f"{raw_op} slot {raw_slot}",
                "max_abs_error": _jnum(probe_err) if probe_err is not None else None,
                "matches": bool(probe_matches),
                "note": "derived final normalization of the last raw residual row vs captured final_norm operation output before the final hook",
            },
            "final_hook_changed": bool(hook_changed),
            "final_hook_delta_max_abs": _jnum(hook_delta) if hook_delta is not None else None,
            "all_positions_probability_mass": {
                "max_abs_error_from_one": _jnum(max_mass_err),
                "matches_one": mass_ok,
                "tolerance": 1e-9,
                "note": "float64 max-shifted softmax over the full vocabulary computed for every token position",
            },
            "matches": bool(matches_all and probe_matches and mass_ok and (cap_matches is not False)),
        }

    # ------------------------------------------------------------- edge summaries
    def _effect_summary(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        meta: Mapping[str, Any],
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        T, V, d = int(sel["context_len"]), int(sel["vocab_size"]), int(sel["hidden_dim"])
        row = int(sel["token"])
        slots = meta["slots"]
        tokens = meta["tokens"]
        label_map = self._label_dup_map()
        model_logits = self._model_logits_matrix(cap, T, V)
        row_logits = model_logits[row]
        core = self._prob_core(row_logits)
        top1_id = int(core["order"][0].item())
        target_id = self._context_next_target_id(tokens, row)
        pins = list(sel.get("pins") or [])
        cand_ids: list[int] = []
        for tid in [*pins, *( [int(sel["focus_explicit"])] if sel.get("focus_explicit") is not None else [] ),
                    *( [target_id] if target_id is not None else [] ), top1_id,
                    *(int(x) for x in core["order"][:min(3, V)].tolist())]:
            if int(tid) not in cand_ids:
                cand_ids.append(int(tid))
        cand_ids = cand_ids[:MAX_PINS + 8]
        # hidden selected values
        if slots:
            op = {"pre": "resid_pre", "mid": "resid_mid", "post": "resid_post"}[sel["sublayer"]]
            raw_op, raw_slot = op, int(sel["slot"])
        else:
            raw_op, raw_slot = "embed", -1
        raw_matrix = self._hidden_matrix_for(cap, raw_op, raw_slot, T, d, f"{raw_op} hidden")
        raw_row = raw_matrix[row]
        probe_row = self._final_norm_rows(raw_row.unsqueeze(0), cap)[0]
        final_raw_matrix, final_raw_op, final_raw_slot = self._final_raw_matrix(cap, slots, T, d)
        final_raw_row = final_raw_matrix[row]
        final_cap = (cap.get("tensors") or {}).get(("final", -1))
        final_norm_row = final_cap.detach().to("cpu").float()[row] if isinstance(final_cap, torch.Tensor) else probe_row
        coord = int(sel["coord"])
        teacher = None
        if target_id is not None:
            trow = self._row_for_id(core, target_id, label_map)
            prob = float(core["probs"][target_id].item())
            surprise_nats = -math.log(prob) if prob > 0 else "inf"
            teacher = {
                "available": True, "target": trow,
                "surprise_nats": _jnum(surprise_nats) if isinstance(surprise_nats, str) else _jnum(surprise_nats),
                "surprise_bits": _jnum(float(surprise_nats) / _LN2) if not isinstance(surprise_nats, str) else "inf",
                "target_rank": trow["rank"], "target_prob": trow["prob"], "target_logit": trow["logit"],
            }
        else:
            teacher = {
                "available": False, "target": None, "reason": "final_position_without_target",
                "note": "selected token is the final context position; there is no next token target for teacher-forced surprise",
            }
        return {
            "selection": {
                "token": row, "slot": int(sel["slot"]), "layer": int(sel["layer"]),
                "occurrence": int(sel["occurrence"]), "sublayer": sel["sublayer"], "coord": coord,
                "context_len": T, "vocab_size": V,
            },
            "hidden": {
                "raw_op": raw_op, "raw_slot": raw_slot,
                "raw_value": _jnum(float(raw_row[coord].item())),
                "final_normalized_probe_value": _jnum(float(probe_row[coord].item())),
                "final_raw_value": _jnum(float(final_raw_row[coord].item())),
                "final_normalized_value": _jnum(float(final_norm_row[coord].item())),
                "final_raw_op": final_raw_op, "final_raw_slot": final_raw_slot,
                "raw_summary": _vec_summary(raw_row),
                "final_normalized_probe_summary": _vec_summary(probe_row),
                "final_normalized_summary": _vec_summary(final_norm_row),
            },
            "logits": {
                "position": row,
                "predicts_position": row + 1 if row + 1 < T else None,
                "argmax": self._row_for_id(core, top1_id, label_map),
                "top1_logit": _jnum(float(row_logits[top1_id].item())),
                "stable_logsumexp": core["stats"]["stable_logsumexp"],
                "entropy_nats": core["stats"]["entropy"]["nats"],
                "entropy_bits": core["stats"]["entropy"]["bits"],
                "margin_logit": core["stats"]["margin"]["top1_minus_top2_logit"],
                "full_vocab_mass": core["stats"]["full_vocab_mass"],
                "mass_matches_one": core["stats"]["mass_matches_one"],
            },
            "candidates": [self._row_for_id(core, tid, label_map) for tid in cand_ids],
            "teacher_forced": teacher,
        }

    def _compare_logit_rows(self, before_row: torch.Tensor, after_row: torch.Tensor, ids: Sequence[int], label_map: Mapping[str, Any]) -> dict[str, Any]:
        bf = before_row.detach().to("cpu").to(torch.float64)
        af = after_row.detach().to("cpu").to(torch.float64)
        delta = af - bf
        both_finite = torch.isfinite(bf) & torch.isfinite(af)
        max_abs = float(delta.abs()[both_finite].max().item()) if int(both_finite.sum().item()) else 0.0
        mean_abs = float(delta.abs()[both_finite].mean().item()) if int(both_finite.sum().item()) else 0.0
        bc = self._prob_core(before_row)
        ac = self._prob_core(after_row)
        p0 = bc["probs"]
        p1 = ac["probs"]
        lp0 = bc["logprobs"]
        lp1 = ac["logprobs"]
        mask = (p0 > 0) & (p1 > 0) & torch.isfinite(lp0) & torch.isfinite(lp1)
        kl = float((p0[mask] * (lp0[mask] - lp1[mask])).sum().item()) if int(mask.any().item()) else 0.0
        kl = max(0.0, kl)
        arg_b = int(bc["order"][0].item())
        arg_a = int(ac["order"][0].item())
        rows = []
        for tid in ids[:MAX_PINS + 8]:
            rb = self._row_for_id(bc, tid, label_map)
            ra = self._row_for_id(ac, tid, label_map)
            rows.append({
                "id": int(tid), "text": ra["text"], "piece": ra["piece"],
                "before_logit": rb["logit"], "after_logit": ra["logit"],
                "delta_logit": _jnum(float(af[tid].item()) - float(bf[tid].item())),
                "before_prob": rb["prob"], "after_prob": ra["prob"],
                "delta_prob": _jnum(float(p1[tid].item()) - float(p0[tid].item())),
                "before_rank": rb["rank"], "after_rank": ra["rank"],
                "delta_rank": int(ra["rank"]) - int(rb["rank"]),
                "label_duplicate": bool(ra["label_duplicate"]),
            })
        return {
            "available": True,
            "position": _jnum(bc["stats"].get("position")),
            "max_abs_logit_delta": _jnum(max_abs),
            "mean_abs_logit_delta": _jnum(mean_abs),
            "kl_before_to_after": _jnum(kl),
            "argmax_before": {"id": arg_b, **self._tok_info(arg_b)},
            "argmax_after": {"id": arg_a, **self._tok_info(arg_a)},
            "argmax_changed": bool(arg_b != arg_a),
            "candidate_deltas": rows,
            "before_entropy_bits": bc["stats"]["entropy"]["bits"],
            "after_entropy_bits": ac["stats"]["entropy"]["bits"],
            "before_margin_logit": bc["stats"]["margin"]["top1_minus_top2_logit"],
            "after_margin_logit": ac["stats"]["margin"]["top1_minus_top2_logit"],
            "before_mass_matches_one": bc["stats"]["mass_matches_one"],
            "after_mass_matches_one": ac["stats"]["mass_matches_one"],
            "labels": {
                "measured": "before/after full-vocabulary logits captured from authoritative Python forwards; deltas, probabilities and KL derived in float64",
            },
        }

    def _diff_effects(self, before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
        bmap = {int(c["id"]): c for c in before.get("candidates") or []}
        amap = {int(c["id"]): c for c in after.get("candidates") or []}
        cand = []
        for tid in [int(x) for x in (*bmap.keys(), *amap.keys())]:
            if any(int(c["id"]) == tid for c in cand):
                continue
            b = bmap.get(tid) or {}
            a = amap.get(tid) or {}
            if not b or not a:
                continue
            bl, al = b.get("logit"), a.get("logit")
            bp, ap = b.get("prob"), a.get("prob")
            cand.append({
                "id": tid, "text": a.get("text", b.get("text")),
                "before_logit": bl, "after_logit": al,
                "delta_logit": _jnum(float(al) - float(bl)) if isinstance(al, (int, float)) and isinstance(bl, (int, float)) else None,
                "before_prob": bp, "after_prob": ap,
                "delta_prob": _jnum(float(ap) - float(bp)) if isinstance(ap, (int, float)) and isinstance(bp, (int, float)) else None,
                "before_rank": b.get("rank"), "after_rank": a.get("rank"),
                "delta_rank": int(a.get("rank")) - int(b.get("rank")) if isinstance(a.get("rank"), int) and isinstance(b.get("rank"), int) else None,
            })
        bh = before.get("hidden") or {}
        ah = after.get("hidden") or {}
        def hdelta(key: str) -> Any:
            bv, av = bh.get(key), ah.get(key)
            return _jnum(float(av) - float(bv)) if isinstance(av, (int, float)) and isinstance(bv, (int, float)) else None
        bt = before.get("teacher_forced") or {}
        at = after.get("teacher_forced") or {}
        return {
            "candidates": cand[:MAX_PINS + 8],
            "argmax_changed": bool((before.get("logits") or {}).get("argmax", {}).get("id") != (after.get("logits") or {}).get("argmax", {}).get("id")),
            "before_argmax": (before.get("logits") or {}).get("argmax"),
            "after_argmax": (after.get("logits") or {}).get("argmax"),
            "hidden": {
                "raw_value_delta": hdelta("raw_value"),
                "final_normalized_probe_value_delta": hdelta("final_normalized_probe_value"),
                "final_normalized_value_delta": hdelta("final_normalized_value"),
            },
            "teacher_forced": {
                "available_before": bool(bt.get("available")),
                "available_after": bool(at.get("available")),
                "before_surprise_nats": bt.get("surprise_nats"),
                "after_surprise_nats": at.get("surprise_nats"),
                "delta_surprise_nats": (
                    _jnum(float(at["surprise_nats"]) - float(bt["surprise_nats"]))
                    if isinstance(at.get("surprise_nats"), (int, float)) and isinstance(bt.get("surprise_nats"), (int, float)) else None
                ),
            },
        }

    # ------------------------------------------------------------- inspect body
    def _inspect_body(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        state: ReadoutState,
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None,
        control: Mapping[str, Any] | None,
        action: str = "inspect",
        workspace_revision: int | None = None,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        T, V, d = int(sel["context_len"]), int(sel["vocab_size"]), int(sel["hidden_dim"])
        row, coord = int(sel["token"]), int(sel["coord"])
        slots = meta["slots"]
        tokens = meta["tokens"]
        label_map = self._label_dup_map()
        ws_rev = int(workspace_revision if workspace_revision is not None else 0)
        warnings: list[str] = []
        if not slots:
            warnings.append("layer_order is empty; depth lenses show only the embedding and final readout rows.")

        model_logits = self._model_logits_matrix(cap, T, V)
        final_cap = (cap.get("tensors") or {}).get(("final", -1))
        if not isinstance(final_cap, torch.Tensor):
            raise _err("stale", "captured final hidden state is unavailable", status=409, reason="capture_missing")
        final_hidden = final_cap.detach().to("cpu").float()
        final_norm_cap = (cap.get("tensors") or {}).get(("final_norm", -1))
        final_norm_before_hook = final_norm_cap.detach().to("cpu").float() if isinstance(final_norm_cap, torch.Tensor) else None
        raw_final_matrix, raw_final_op, raw_final_slot = self._final_raw_matrix(cap, slots, T, d)
        raw_final_row = raw_final_matrix[row]
        final_norm_row = final_hidden[row]
        probe_final_norm_row = self._final_norm_rows(raw_final_row.unsqueeze(0), cap)[0]
        validation = self._unembed_validation(cap, T, V, slots)
        weight_info = dict(meta.get("weight_info") or self._weight_info())
        knobs = cap.get("knobs") or {}
        norm_kind = Norm._norm_kind(m)
        final_norm_enabled = bool(knobs.get("final_norm", True))
        final_eps = self._final_norm_eps(cap)
        W_eff = cap.get("weights") or m.W
        U_eff = self._effective_U(cap)
        bias_eff = self._effective_bias(cap)
        scale = float(knobs.get("unembed_scale", 1.0))

        row_logits = model_logits[row]
        core = self._prob_core(row_logits)
        stats = dict(core["stats"])
        order = core["order"]
        top_ids = [int(x) for x in order[:int(sel["top_k"])].tolist()]
        top_rows = []
        for pos, tid in enumerate(top_ids):
            r = self._row_for_id(core, tid, label_map)
            r["order"] = pos + 1
            top_rows.append(r)
        pins = list(sel["pins"])
        pin_rows = []
        for pos, tid in enumerate(pins):
            r = self._row_for_id(core, tid, label_map)
            r["pin_index"] = pos
            pin_rows.append(r)
        top1_id = int(order[0].item()) if V > 0 else None
        target_id = self._context_next_target_id(tokens, row)
        focus_id = sel["focus_explicit"]
        if focus_id is None:
            if pins:
                focus_id = int(pins[0])
            elif target_id is not None:
                focus_id = int(target_id)
            else:
                focus_id = int(top1_id)
        top_mass = sum(float(core["probs"][int(x)].item()) for x in top_ids)
        shown_ids = set(top_ids)
        for tid in pins:
            if int(tid) not in shown_ids:
                top_mass += float(core["probs"][int(tid)].item())
                shown_ids.add(int(tid))
        full_mass = float(core["probs"].sum().item())
        predicted_next = {
            "selected_token_index": row,
            "predicts_token_position": row + 1 if row + 1 < T else None,
            "in_context": bool(row + 1 < T),
            "note": "logits at token row t predict the token at row t+1; the final context row has no next target token inside the context",
        }
        teacher_target = None
        if target_id is not None:
            trow = self._row_for_id(core, target_id, label_map)
            prob_t = float(core["probs"][target_id].item())
            if prob_t > 0:
                nats = -math.log(prob_t)
                bits = nats / _LN2
            else:
                nats = "inf"
                bits = "inf"
            teacher_target = {
                "available": True,
                "target_index": row + 1,
                "target_id": target_id,
                "target": trow,
                "target_logit": _jnum(float(row_logits[target_id].item())),
                "target_prob": _jnum(prob_t),
                "target_rank": trow["rank"],
                "surprise_nats": _jnum(nats) if not isinstance(nats, str) else "inf",
                "surprise_bits": _jnum(bits) if not isinstance(bits, str) else "inf",
                "formula": "teacher-forced surprise = -ln p(target token at position token+1) from the full-vocabulary softmax",
            }
        else:
            teacher_target = {
                "available": False,
                "target_index": None,
                "target_id": None,
                "target": None,
                "reason": "final_position_without_target",
                "message": "Selected token is the final context position; there is no next token target, so teacher-forced surprise is not defined here.",
            }
        # candidate rows for competing predictions: pins + focus + target + top predictions (bounded)
        candidate_ids: list[int] = []
        for tid in [*pins, int(focus_id), *( [int(target_id)] if target_id is not None else [] ), *top_ids]:
            if int(tid) not in candidate_ids:
                candidate_ids.append(int(tid))
        candidate_ids = candidate_ids[:MAX_PINS + MAX_TOP_K + 4]
        candidate_rows = []
        for tid in candidate_ids:
            r = self._row_for_id(core, tid, label_map)
            r["is_pinned"] = int(tid) in pins
            r["is_focus"] = int(tid) == int(focus_id)
            r["is_top_prediction"] = int(tid) == int(top1_id)
            r["is_teacher_target"] = bool(target_id is not None and int(tid) == int(target_id))
            candidate_rows.append(r)

        # -------------------------------------------------- hidden rows
        if slots:
            sel_op = {"pre": "resid_pre", "mid": "resid_mid", "post": "resid_post"}[sel["sublayer"]]
            sel_slot = int(sel["slot"])
            sel_layer = int(sel["layer"])
            sel_occ = int(sel["occurrence"])
            hidden_kind = "probe"
        else:
            sel_op, sel_slot, sel_layer, sel_occ = "embed", -1, -1, 0
            hidden_kind = "probe"
        raw_sel_matrix = self._hidden_matrix_for(cap, sel_op, sel_slot, T, d, f"{sel_op} hidden")
        raw_sel_row = raw_sel_matrix[row]
        probe_sel_row = self._final_norm_rows(raw_sel_row.unsqueeze(0), cap)[0]
        is_final_raw = bool(sel_op == raw_final_op and sel_slot == raw_final_slot)
        probe_vs_captured = None
        if is_final_raw and final_norm_before_hook is not None:
            diff_probe = (probe_sel_row.to(torch.float64) - final_norm_before_hook[row].to(torch.float64)).abs()
            probe_vs_captured = float(diff_probe[torch.isfinite(diff_probe)].max().item()) if int(torch.isfinite(diff_probe).sum().item()) else 0.0
        h_off, h_lim = int(sel["hidden_offset"]), int(sel["hidden_limit"])
        c_start = min(max(0, h_off), d)
        c_end = min(d, c_start + h_lim)
        hidden_rows = []
        for c in range(c_start, c_end):
            hidden_rows.append({
                "coord": c,
                "raw_value": _jnum(float(raw_sel_row[c].item())),
                "final_normalized_probe_value": _jnum(float(probe_sel_row[c].item())),
                "final_raw_value": _jnum(float(raw_final_row[c].item())),
                "final_normalized_value": _jnum(float(final_norm_row[c].item())),
            })
        hidden_block = {
            "selected_depth": {
                "kind": hidden_kind,
                "op": sel_op, "slot": sel_slot, "layer": sel_layer, "occurrence": sel_occ,
                "sublayer": sel["sublayer"], "label": (
                    f"L{sel_layer}.{sel['sublayer']} slot {sel_slot}" if slots else "embed"
                ),
                "is_final_raw_row": is_final_raw,
                "raw_source": f"captured {sel_op} boundary (post-hook hidden row at token {row})",
                "final_normalized_source": "derived probe: model final normalization applied to this raw hidden row",
                "final_normalized_is_probe": True,
                "raw_summary": _vec_summary(raw_sel_row),
                "final_normalized_probe_summary": _vec_summary(probe_sel_row),
                "raw_value": _jnum(float(raw_sel_row[coord].item())),
                "final_normalized_probe_value": _jnum(float(probe_sel_row[coord].item())),
                "selected_coord": coord,
                "probe_vs_captured_final_norm_max_abs": _jnum(probe_vs_captured) if probe_vs_captured is not None else None,
                "labels": {
                    "raw": "captured hidden row from the authoritative forward pass at the selected layer/sublayer boundary",
                    "normalized_probe": "PROBE: derived by applying the model final normalization to this intermediate raw hidden row; not the model's actual final output",
                },
            },
            "final": {
                "kind": "final",
                "raw_op": raw_final_op, "raw_slot": raw_final_slot, "layer": int(slots[-1]["layer"]) if slots else -1,
                "raw_summary": _vec_summary(raw_final_row),
                "raw_value": _jnum(float(raw_final_row[coord].item())),
                "normalized_source": "captured final hook output actually used by the model unembedding",
                "normalized_summary": _vec_summary(final_norm_row),
                "normalized_value": _jnum(float(final_norm_row[coord].item())),
                "derived_probe_from_raw_summary": _vec_summary(probe_final_norm_row),
                "derived_probe_from_raw_value": _jnum(float(probe_final_norm_row[coord].item())),
                "final_hook_changed": bool(validation.get("final_hook_changed")),
                "final_hook_delta_max_abs": validation.get("final_hook_delta_max_abs"),
                "selected_coord": coord,
                "labels": {
                    "raw": "captured residual leaving the last layer before final normalization",
                    "normalized": "actual final normalized hidden row captured at the final hook; used as the unembedding input",
                },
            },
            "values": {
                "offset": c_start, "limit": h_lim, "total": d, "count": len(hidden_rows),
                "omitted_count": d - len(hidden_rows), "start_clamped": bool(c_start != h_off),
                "rows": hidden_rows,
                "row_fields": ["coord", "raw_value", "final_normalized_probe_value", "final_raw_value", "final_normalized_value"],
                "lazy": {"materialized_all_coords": len(hidden_rows) >= d, "policy": "browser receives only the requested coordinate page"},
            },
            "normalization": {
                "kind": norm_kind, "enabled": final_norm_enabled, "eps": _jnum(final_eps),
                "gain_key": self._norm_gain_key(cap.get("weights") or self.m.W),
                "bias_key": self._norm_bias_key(cap.get("weights") or self.m.W) if self._final_norm_bias(cap) is not None else None,
                "bias_present": self._final_norm_bias(cap) is not None,
                "formula": (
                    "RMSNorm: hf = x * rsqrt(mean(x^2) + eps) * gain"
                    if norm_kind != "layernorm"
                    else "LayerNorm: hf = (x - mean(x)) * rsqrt(mean((x-mean(x))^2) + eps) * gain + bias"
                ),
                "probe_definition": "intermediate hidden rows are normalized with this same final norm and unembedded with the effective output matrix; those depth values are probes",
            },
        }

        # -------------------------------------------------- unembedding / dot products
        qkv_sel = {
            "projection": "logits", "slot": -1, "layer": -1, "occurrence": 0,
            "token": row, "out_coord": int(focus_id), "in_coord": coord,
            "term_offset": int(sel["term_offset"]), "term_limit": int(sel["term_limit"]),
            "vector_offset": int(sel["vector_offset"]), "vector_limit": int(sel["vector_limit"]),
        }
        matmul_block = self.qkv._matmul_block(cap, qkv_sel)
        dot_target_ids: list[int] = []
        for tid in [int(focus_id), *( [target_id] if target_id is not None else [] ), *( [top1_id] if top1_id is not None else [] ), *pins, *top_ids[:4]]:
            if int(tid) not in dot_target_ids:
                dot_target_ids.append(int(tid))
        dot_target_ids = dot_target_ids[:MAX_PINS + 4]
        hf_double = final_norm_row.detach().to("cpu").to(torch.float64)
        U_double = U_eff.detach().to("cpu").to(torch.float64)
        bias_vec = bias_eff
        dot_rows = []
        eps32 = float(torch.finfo(torch.float32).eps)
        for tid in dot_target_ids:
            dot_terms = hf_double * U_double[tid]
            dot_val = float(dot_terms.sum().item())
            bias_present = bias_vec is not None
            bias_v = float(bias_vec[tid].item()) if bias_present else 0.0
            unscaled = dot_val + bias_v
            derived_logit = unscaled * scale
            captured_logit = float(model_logits[row, tid].item())
            residual = captured_logit - derived_logit
            tol = max(1e-4, eps32 * max(1.0, abs(captured_logit), abs(derived_logit)) * 32.0)
            row_info = self._tok_row(tid, label_map)
            dot_rows.append({
                "id": int(tid), "text": row_info["text"], "piece": row_info["piece"],
                "label_duplicate": row_info["label_duplicate"],
                "hidden_source": f"captured final hidden row token {row} (post final hook)",
                "output_row_source": weight_info.get("effective_weight_key"),
                "dot_product_float64": _jnum(dot_val),
                "dot_product_exact": _exact(dot_val),
                "selected_coord_term": _jnum(float(hf_double[coord].item() * U_double[tid, coord].item())),
                "selected_coord_hidden_value": _jnum(float(hf_double[coord].item())),
                "selected_coord_output_coeff": _jnum(float(U_double[tid, coord].item())),
                "bias_present": bool(bias_present),
                "bias_value": _jnum(bias_v) if bias_present else None,
                "unscaled_sum": _jnum(unscaled),
                "unembed_scale": _jnum(scale),
                "derived_logit": _jnum(derived_logit),
                "derived_logit_exact": _exact(derived_logit),
                "captured_logit": _jnum(captured_logit),
                "residual_rounding": _jnum(residual),
                "tolerance": _jnum(tol),
                "matches": bool(abs(residual) <= tol),
            })
        focus_row_info = self._tok_row(int(focus_id), label_map)
        unembedding_block = {
            "focus_token_id": int(focus_id),
            "focus_token": focus_row_info,
            "output_matrix": {
                "shape": [V, d],
                "tied_model": bool(weight_info.get("tied_model")),
                "tied_config": bool(weight_info.get("tied_config")),
                "original_weight_key": weight_info.get("original_weight_key"),
                "effective_weight_key": weight_info.get("effective_weight_key"),
                "isolated_readout_copy": bool(weight_info.get("isolated_readout_copy")),
                "shares_embedding_storage_in_candidate": bool(weight_info.get("shares_embedding_storage_in_candidate")),
                "tied_isolated_copy": bool(weight_info.get("tied_isolated_copy")),
                "note": weight_info.get("note"),
                "coefficient_edit_count": int(weight_info.get("coeff_rules") or 0),
            },
            "bias": {
                "present": bool(bias_eff is not None),
                "key": "lm_head.bias" if bias_eff is not None else None,
                "value_at_focus": _jnum(float(bias_vec[int(focus_id)].item())) if bias_eff is not None else None,
                "original_present": bool(weight_info.get("original_bias_present")),
                "synthesized_candidate": bool(weight_info.get("bias_synthesized_candidate")),
                "edit_count": int(weight_info.get("bias_rules") or 0),
                "order_note": "optional lm_head.bias is added once after the unembedding dot product and before unembed_scale",
            },
            "scale": {
                "unembed_scale": _jnum(scale),
                "order_note": "model order: logits = (final_hidden @ U.T + lm_head.bias) * unembed_scale",
            },
            "target_dot_product": matmul_block,
            "target_dot_products": dot_rows,
            "labels": {
                "authoritative": "dot products, coefficients, bias and captured logits come from Python model execution; matmul term page reuses QkvEngine._matmul_block",
                "tied": "tied rows share model.embed_tokens.weight storage unless an isolated output-coefficient edit supplies a separate candidate lm_head.weight copy; candidate copies never mutate storage",
            },
        }

        # -------------------------------------------------- lens pages
        depth_rows = self._depth_rows(slots)
        focus_depth_index = 0
        if slots:
            for dr in depth_rows:
                if dr["kind"] == "probe" and int(dr["slot"]) == int(sel["slot"]) and dr["sublayer"] == sel["sublayer"]:
                    focus_depth_index = int(dr["depth_index"])
                    break
        lens_offset = int(sel["lens_offset"])
        lens_limit = int(sel["lens_limit"])
        lens_page = depth_rows[lens_offset:lens_offset + lens_limit]
        token_start, token_end = int(sel["token_start"]), int(sel["token_end"])
        col_indices = list(range(token_start, token_end))
        ncols = len(col_indices)
        col_tensor = torch.tensor(col_indices, dtype=torch.long)
        probe_rows = [dr for dr in lens_page if dr["kind"] == "probe"]
        probe_logits_map: dict[int, torch.Tensor] = {}
        if probe_rows and ncols:
            mats = []
            for dr in probe_rows:
                raw_m = self._hidden_matrix_for(cap, dr["op"], dr["slot"], T, d, f"{dr['op']} lens")
                mats.append(raw_m.index_select(0, col_tensor))
            stacked = torch.stack(mats, dim=0).reshape(-1, d)
            hf_stack = self._final_norm_rows(stacked, cap)
            logits_stack = self._unembed(hf_stack, cap)
            logits_stack = logits_stack.reshape(len(probe_rows), ncols, V)
            for i, dr in enumerate(probe_rows):
                probe_logits_map[int(dr["depth_index"])] = logits_stack[i]
        lens_rows_out = []
        for dr in lens_page:
            cells = []
            for ci, tok_idx in enumerate(col_indices):
                if dr["kind"] == "final":
                    cell_logits = model_logits[tok_idx]
                else:
                    cell_logits = probe_logits_map[int(dr["depth_index"])][ci]
                ccore = self._prob_core(cell_logits)
                ctop = int(ccore["order"][0].item())
                ctop_row = self._row_for_id(ccore, ctop, label_map)
                cpins = [
                    {
                        "id": int(tid),
                        "prob": _jnum(float(ccore["probs"][tid].item())),
                        "logit": _jnum(float(ccore["lf"][tid].item())),
                        "rank": int(1 + int((ccore["lf"] > ccore["lf"][tid]).sum().item())),
                        "label_duplicate": bool(self._label_dup_map().get("by_id", {}).get(int(tid))),
                    }
                    for tid in pins
                ]
                ctarget = None
                t_id = self._context_next_target_id(tokens, tok_idx)
                if t_id is not None:
                    ctarget = {
                        "id": int(t_id),
                        "prob": _jnum(float(ccore["probs"][t_id].item())),
                        "logit": _jnum(float(ccore["lf"][t_id].item())),
                        "rank": int(1 + int((ccore["lf"] > ccore["lf"][t_id]).sum().item())),
                    }
                cells.append({
                    "token_index": tok_idx,
                    "top": {
                        "id": ctop, "text": ctop_row["text"], "piece": ctop_row["piece"],
                        "prob": ctop_row["prob"], "logit": ctop_row["logit"],
                        "label_duplicate": ctop_row["label_duplicate"],
                    },
                    "pinned": cpins,
                    "pinned_focus": next((p for p in cpins if int(p["id"]) == int(focus_id)), None),
                    "teacher_target": ctarget,
                    "entropy_bits": ccore["stats"]["entropy"]["bits"],
                    "margin_logit": ccore["stats"]["margin"]["top1_minus_top2_logit"],
                    "omitted_mass_after_top1": _jnum(max(0.0, float(ccore["stats"]["full_vocab_mass"]) - float(ctop_row["prob"]))) if isinstance(ctop_row["prob"], (int, float)) else None,
                    "teacher_forced_surprise_nats": (
                        _jnum(-math.log(float(ccore["probs"][t_id].item()))) if t_id is not None and float(ccore["probs"][t_id].item()) > 0
                        else ("inf" if t_id is not None else None)
                    ),
                })
            lens_rows_out.append({
                "depth_index": int(dr["depth_index"]),
                "kind": dr["kind"], "is_probe": bool(dr["kind"] == "probe"),
                "sublayer": dr["sublayer"], "layer": int(dr["layer"]), "slot": int(dr["slot"]),
                "occurrence": int(dr["occurrence"]), "op": dr["op"], "label": dr["label"],
                "normalized_by": dr["normalized_by"], "convention": dr["convention"],
                "cells": cells,
            })
        lens_block = {
            "depth_rows_total": len(depth_rows),
            "offset": lens_offset, "limit": lens_limit, "rows_shown": len(lens_page),
            "omitted_rows": max(0, len(depth_rows) - len(lens_page)),
            "eager_rows_truncated": bool(lens_offset > 0 or lens_offset + lens_limit < len(depth_rows)),
            "focus_depth_index": int(focus_depth_index),
            "token_start": token_start, "token_limit": len(col_indices),
            "token_end_exclusive": token_end, "tokens": self._token_ids_window(tokens, token_start, token_end),
            "rows": lens_rows_out,
            "kind_legend": {
                "probe": "PROBE: intermediate residual normalized with the model final norm and projected with the effective output matrix; not the model's actual readout",
                "final": "FINAL: actual captured model final normalized hidden and output logits",
            },
            "labels": {
                "probe": "intermediate depth logits are derived probes under the final_norm_probe convention",
                "final": "the final row uses the actual captured final hidden row and model output logits",
                "bounds": "depth rows and token columns are bounded pages; cells include exact omitted mass after top-1 and row/token omitted counts",
            },
        }

        depth_offset, depth_limit = int(sel["depth_offset"]), int(sel["depth_limit"])
        depth_page = depth_rows[depth_offset:depth_offset + depth_limit]
        d_probe_rows = [dr for dr in depth_page if dr["kind"] == "probe"]
        d_probe_logits: dict[int, torch.Tensor] = {}
        if d_probe_rows:
            mats = []
            for dr in d_probe_rows:
                raw_m = self._hidden_matrix_for(cap, dr["op"], dr["slot"], T, d, f"{dr['op']} depth profile")
                mats.append(raw_m[row].reshape(1, d))
            stacked = torch.cat(mats, dim=0) if len(mats) > 1 else mats[0]
            hf_stack = self._final_norm_rows(stacked, cap)
            logits_stack = self._unembed(hf_stack, cap)
            for i, dr in enumerate(d_probe_rows):
                d_probe_logits[int(dr["depth_index"])] = logits_stack[i]
        depth_profile_rows = []
        for dr in depth_page:
            if dr["kind"] == "final":
                dlogits = model_logits[row]
            else:
                dlogits = d_probe_logits[int(dr["depth_index"])]
            dcore = self._prob_core(dlogits)
            dtop = int(dcore["order"][0].item())
            dtop_row = self._row_for_id(dcore, dtop, label_map)
            dpins_rows = []
            for tid in pins:
                pr = self._row_for_id(dcore, tid, label_map)
                dpins_rows.append({
                    "id": int(tid), "text": pr["text"], "piece": pr["piece"],
                    "logit": pr["logit"], "prob": pr["prob"], "rank": pr["rank"],
                    "tied": pr["tied"], "label_duplicate": pr["label_duplicate"],
                })
            dtarget = None
            if target_id is not None:
                tr = self._row_for_id(dcore, target_id, label_map)
                tprob = float(dcore["probs"][target_id].item())
                dtarget = {
                    "id": int(target_id), "text": tr["text"], "piece": tr["piece"],
                    "logit": tr["logit"], "prob": tr["prob"], "rank": tr["rank"],
                    "tied": tr["tied"],
                    "surprise_nats": _jnum(-math.log(tprob)) if tprob > 0 else "inf",
                    "surprise_bits": _jnum(-math.log(tprob) / _LN2) if tprob > 0 else "inf",
                }
            depth_profile_rows.append({
                "depth_index": int(dr["depth_index"]),
                "kind": dr["kind"], "is_probe": bool(dr["kind"] == "probe"),
                "sublayer": dr["sublayer"], "layer": int(dr["layer"]), "slot": int(dr["slot"]),
                "occurrence": int(dr["occurrence"]), "label": dr["label"],
                "normalized_by": dr["normalized_by"], "convention": dr["convention"],
                "top": {
                    "id": dtop, "text": dtop_row["text"], "piece": dtop_row["piece"],
                    "logit": dtop_row["logit"], "prob": dtop_row["prob"], "rank": dtop_row["rank"],
                },
                "pinned": dpins_rows,
                "teacher_target": dtarget,
                "entropy": dcore["stats"]["entropy"],
                "margin": dcore["stats"]["margin"],
                "stable_logsumexp": dcore["stats"]["stable_logsumexp"],
                "full_vocab_mass": dcore["stats"]["full_vocab_mass"],
                "omitted_mass_after_top1": _jnum(max(0.0, float(dcore["stats"]["full_vocab_mass"]) - float(dtop_row["prob"]))) if isinstance(dtop_row["prob"], (int, float)) else None,
            })
        depth_profile = {
            "token_index": row,
            "token": self._tok_row(int(tokens[row]["id"]), label_map),
            "offset": depth_offset, "limit": depth_limit, "total": len(depth_rows),
            "rows_shown": len(depth_page), "omitted_rows": max(0, len(depth_rows) - len(depth_page)),
            "rows": depth_profile_rows,
            "labels": {
                "probe": "intermediate depth predictions are probes under the final_norm_probe convention",
                "final": "final row is the actual captured model output distribution at the selected token",
            },
        }

        # -------------------------------------------------- direct contributions
        direct_block = self._direct_contributions(
            cap, sel, slots, meta, model_logits, final_hidden, final_norm_row,
            final_norm_before_hook, raw_final_row, raw_final_op, raw_final_slot,
            focus_id=int(focus_id), target_id=target_id, top1_id=top1_id, pins=pins,
            label_map=label_map, weight_info=weight_info,
        )

        # -------------------------------------------------- assemble body
        bind = self.bind({"workspace_revision": ws_rev, "workspace_isolated": True})
        pipeline = {
            "stage_order": ["hidden_raw", "final_norm", "unembed_matmul", "bias_add", "unembed_scale", "softmax"],
            "stages": [
                {"id": "hidden_raw", "label": "raw residual hidden row", "detail": f"captured final raw residual from {raw_final_op} slot {raw_final_slot}, and any selected intermediate raw hidden row"},
                {"id": "final_norm", "label": "final normalization", "detail": hidden_block["normalization"]["formula"], "enabled": final_norm_enabled, "eps": _jnum(final_eps), "kind": norm_kind},
                {"id": "unembed_matmul", "label": "output matrix dot product", "detail": f"hf @ {weight_info.get('effective_weight_key')}.T; tied_model={bool(weight_info.get('tied_model'))}; shares_embedding_storage={bool(weight_info.get('shares_embedding_storage_in_candidate'))}"},
                {"id": "bias_add", "label": "optional logit bias", "detail": "add lm_head.bias once when present (or candidate-synthesized)" if bias_eff is not None else "no lm_head.bias parameter present; bias absent (0 not synthesized)"},
                {"id": "unembed_scale", "label": "unembed scale", "detail": f"multiply by unembed_scale = {scale}"},
                {"id": "softmax", "label": "stable full-vocabulary softmax", "detail": "float64 max-shifted logsumexp over all vocabulary entries; probabilities sum to one"},
            ],
            "model_readout": {
                "output_matrix": unembedding_block["output_matrix"],
                "bias": unembedding_block["bias"],
                "scale": unembedding_block["scale"],
                "final_norm": hidden_block["normalization"],
                "norm_kind": norm_kind,
                "unembed_scale": _jnum(scale),
                "tied_model": bool(weight_info.get("tied_model")),
                "isolated_readout_copy": bool(weight_info.get("isolated_readout_copy")),
            },
            "labels": {
                "order": "edits are applied at their actual stage in model order: hidden values at their forward boundary, output coefficients in the effective output matrix, logit bias after the matmul and before unembed_scale, then softmax",
            },
        }

        logits_block = {
            "source": "Model forward output logits at the selected token row over the full vocabulary; probabilities derived with stable float64 max-shifted softmax",
            "position": row,
            "next_position": predicted_next,
            "full_vocabulary": {
                "vocab_size": V, "full_vocab_mass": stats["full_vocab_mass"],
                "mass_abs_error_from_one": stats["mass_abs_error_from_one"],
                "mass_matches_one": stats["mass_matches_one"],
                "stable_logsumexp": stats["stable_logsumexp"],
                "max_logit": stats["max_logit"],
                "shifted_exp_sum": stats["shifted_exp_sum"],
                "entropy": stats["entropy"],
                "margin": stats["margin"],
                "top_tie": stats["top_tie"],
                "nonfinite_logits": stats["nonfinite_logits"],
                "derivation": stats["logsumexp_method"],
            },
            "top": {
                "top_k": int(sel["top_k"]), "items": top_rows,
                "offset": 0, "total": V, "count": len(top_rows), "omitted_count": V - len(top_rows),
                "shown_mass": _jnum(top_mass), "omitted_mass": _jnum(max(0.0, full_mass - top_mass)),
                "full_vocab_mass": _jnum(full_mass),
                "mass_identity": "shown_mass + omitted_mass = full_vocab_mass (bounded page; full vocabulary computed server-side before slicing)",
                "lazy": {"materialized_top_k": len(top_rows), "materialized_all_vocab": len(top_rows) >= V, "policy": "full-vocabulary probabilities are always computed; browser receives only top_k rows plus pinned/competing candidates"},
            },
            "pins": pin_rows,
            "focus_token_id": int(focus_id),
            "candidates": candidate_rows,
            "teacher_forced": teacher_target,
            "labels": {
                "authoritative": "final logits captured from Model forward; all probabilities, ranks, entropy, margin, ties, omitted mass and teacher-forced surprise derived in Python from the full vocabulary",
                "surprise": "teacher-forced surprise is computed only when a next context token exists; the final context position has no target",
                "identity": "token IDs are canonical identity; duplicate decoded labels are flagged with label_duplicate/label_duplicate_count",
                "derived": "stable logsumexp and softmax probabilities are derived in float64 from captured float32 logits",
            },
        }

        selection_out = {
            "token": row, "context_len": T,
            "token_info": self._tok_row(int(tokens[row]["id"]), label_map),
            "next_token_info": (
                {"index": row + 1, **self._tok_row(int(tokens[row + 1]["id"]), label_map)} if row + 1 < T else None
            ),
            "slot": int(sel["slot"]), "layer": int(sel["layer"]), "occurrence": int(sel["occurrence"]),
            "sublayer": sel["sublayer"], "coord": coord,
            "pins": pins, "focus_token_id": int(focus_id), "focus_explicit": sel["focus_explicit"] is not None,
            "top_k": int(sel["top_k"]),
            "token_start": token_start, "token_limit": len(col_indices), "token_end_exclusive": token_end,
            "lens_offset": lens_offset, "lens_limit": lens_limit, "lens_row_total": len(depth_rows), "focus_depth_index": focus_depth_index,
            "depth_offset": depth_offset, "depth_limit": depth_limit, "depth_row_total": len(depth_rows),
            "hidden_offset": c_start, "hidden_limit": h_lim, "hidden_total": d,
            "term_offset": int(sel["term_offset"]), "term_limit": int(sel["term_limit"]),
            "vector_offset": int(sel["vector_offset"]), "vector_limit": int(sel["vector_limit"]),
            "context_token_count": T, "vocab_size": V, "hidden_dim": d,
            "bounds": {
                "max_pins": MAX_PINS, "max_top_k": MAX_TOP_K, "max_lens_limit": MAX_LENS_LIMIT,
                "max_token_limit": MAX_TOKEN_LIMIT, "max_grid_cells": MAX_GRID_CELLS,
                "max_depth_limit": MAX_DEPTH_LIMIT, "max_hidden_limit": MAX_HIDDEN_LIMIT,
                "max_term_limit": MAX_TERM_LIMIT, "max_vector_limit": MAX_VECTOR_LIMIT,
                "max_coords_per_rule": MAX_COORDS_PER_RULE, "max_direct_targets": MAX_DIRECT_TARGETS,
            },
        }

        first_selected = next((r for r in hidden_rows if int(r["coord"]) == coord), None)
        body: dict[str, Any] = {
            "schema": READOUT_SCHEMA,
            "version": READOUT_VERSION,
            "ok": True,
            "action": action,
            "bind": bind,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "selection": selection_out,
            "tokens": self._token_ids_window(tokens, token_start, token_end),
            "pipeline": pipeline,
            "validation": validation,
            "logits": logits_block,
            "hidden": hidden_block,
            "hidden_selected_coord": first_selected,
            "unembedding": unembedding_block,
            "lens": lens_block,
            "depth_profile": depth_profile,
            "direct_contributions": direct_block,
            "warnings": warnings,
            "labels": {
                "authoritative": "hidden rows, final normalized hidden row, logits, weights and model outputs are captured from Model._forward_sequence via Norm.capture_forward",
                "probe_vs_final": "intermediate logit-lens projections are labelled probe (final_norm_probe convention); the final readout row and selected-token logits are labelled final and come from captured model output",
                "derived": "stable logsumexp, probabilities, ranks, entropy, margin, ties, omitted mass, teacher-forced surprise and direct contributions are derived in Python float64 from captured values; browser never performs model arithmetic",
                "edits": "workspace rules are isolated candidate changes; live session, model weights, cache and interventions are never mutated",
                "identity": "token IDs are canonical; duplicate decoded labels are flagged",
            },
        }
        return body

    # ------------------------------------------------------------- direct contributions
    def _direct_contributions(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        slots: Sequence[Mapping[str, Any]],
        meta: Mapping[str, Any],
        model_logits: torch.Tensor,
        final_hidden: torch.Tensor,
        final_norm_row: torch.Tensor,
        final_norm_before_hook: torch.Tensor | None,
        raw_final_row: torch.Tensor,
        raw_final_op: str,
        raw_final_slot: int,
        *,
        focus_id: int,
        target_id: int | None,
        top1_id: int | None,
        pins: Sequence[int],
        label_map: Mapping[str, Any],
        weight_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        T, V, d = int(sel["context_len"]), int(sel["vocab_size"]), int(sel["hidden_dim"])
        row = int(sel["token"])
        knobs = cap.get("knobs") or {}
        W = cap.get("weights") or self.m.W
        norm_kind = Norm._norm_kind(self.m)
        norm_enabled = bool(knobs.get("final_norm", True))
        eps = self._final_norm_eps(cap)
        scale = float(knobs.get("unembed_scale", 1.0))
        U = self._effective_U(cap).detach().to("cpu").to(torch.float64)
        bias = self._effective_bias(cap)
        bias64 = bias.detach().to("cpu").to(torch.float64) if bias is not None else None
        norm_bias = self._final_norm_bias(cap)
        norm_bias64 = norm_bias.detach().to("cpu").to(torch.float64) if norm_bias is not None else None
        norm_gain_key = self._norm_gain_key(W)
        norm_bias_key = self._norm_bias_key(W)
        w64 = W[norm_gain_key].detach().to("cpu").to(torch.float64) if norm_gain_key in W else torch.ones(d, dtype=torch.float64)
        h_raw = raw_final_row.detach().to("cpu").to(torch.float64)
        if not norm_enabled:
            inv_scale = 1.0
            mean_h = 0.0
            centered = False
        elif norm_kind == "layernorm":
            mean_h = float(h_raw.mean().item())
            var = float(((h_raw - mean_h) ** 2).mean().item())
            inv_scale = 1.0 / math.sqrt(var + eps)
            centered = True
        else:
            mean_h = 0.0
            inv_scale = 1.0 / math.sqrt(float((h_raw * h_raw).mean().item()) + eps)
            centered = False

        def linear_norm(x: torch.Tensor) -> torch.Tensor:
            if not norm_enabled:
                return x
            if centered:
                return (x - x.mean()) * inv_scale * w64
            return x * inv_scale * w64

        hf_linear = linear_norm(h_raw)
        lin_err = None
        if final_norm_before_hook is not None:
            fn = final_norm_before_hook[row].detach().to("cpu").to(torch.float64)
            ldiff = (hf_linear - fn).abs()
            finite = torch.isfinite(ldiff)
            lin_err = float(ldiff[finite].max().item()) if int(finite.sum().item()) else 0.0
        eps32 = float(torch.finfo(torch.float32).eps)
        lin_tol = max(1e-4, eps32 * max(1.0, float(hf_linear.abs().max().item()) if int(hf_linear.numel()) else 1.0) * 64.0)
        lin_matches = bool(lin_err is not None and lin_err <= lin_tol)

        # gather residual components (embedding + attention write + MLP write per slot)
        tensors = cap.get("tensors") or {}
        components_raw: list[dict[str, Any]] = []
        embed_t = tensors.get(("embed", -1))
        if isinstance(embed_t, torch.Tensor):
            components_raw.append({
                "kind": "embedding", "label": "embed", "layer": -1, "slot": -1, "occurrence": 0,
                "op": "embed", "phrase": "+", "vector": embed_t.detach().to("cpu").double()[row],
            })
        for sm in slots:
            slot = int(sm["slot"])
            layer = int(sm["layer"])
            occ = int(sm["occurrence"])
            att = tensors.get(("attn_out", slot))
            if isinstance(att, torch.Tensor):
                components_raw.append({
                    "kind": "attention", "label": f"L{layer} attention slot {slot}", "layer": layer,
                    "slot": slot, "occurrence": occ, "op": "attn_out",
                    "phrase": "attention write", "vector": att.detach().to("cpu").double()[row],
                })
            mlp = tensors.get(("mlp_out", slot))
            if isinstance(mlp, torch.Tensor):
                components_raw.append({
                    "kind": "mlp", "label": f"L{layer} MLP slot {slot}", "layer": layer,
                    "slot": slot, "occurrence": occ, "op": "mlp_out",
                    "phrase": "MLP write", "vector": mlp.detach().to("cpu").double()[row],
                })
        if not components_raw:
            # fallback: raw final residual as single embedding-like component if capture lacked components
            components_raw.append({
                "kind": "residual", "label": f"{raw_final_op} slot {raw_final_slot}", "layer": -1,
                "slot": raw_final_slot, "occurrence": 0, "op": raw_final_op,
                "phrase": "raw residual", "vector": h_raw.clone(),
            })

        def linear_component_dot(comp_vec: torch.Tensor, u_full: torch.Tensor) -> float:
            if not norm_enabled:
                return float((comp_vec * u_full).sum().item())
            if centered:
                return float((((comp_vec - comp_vec.mean()) * inv_scale * w64) * u_full).sum().item())
            return float(((comp_vec * inv_scale * w64) * u_full).sum().item())

        target_order: list[int] = []
        for tid in [int(focus_id), *( [int(target_id)] if target_id is not None else [] ), *( [int(top1_id)] if top1_id is not None else [] ), *pins]:
            if int(tid) not in target_order:
                target_order.append(int(tid))
        total_targets = len(target_order)
        targets = target_order[:MAX_DIRECT_TARGETS]
        target_blocks = []
        for tid in targets:
            u_full = U[tid] * scale
            norm_bias_const = float((norm_bias64 * u_full).sum().item()) if (norm_bias64 is not None and norm_enabled and centered) else 0.0
            # for RMSNorm no norm bias; for LayerNorm norm bias included once; if centered False no norm bias
            if norm_bias64 is not None and norm_enabled and norm_kind == "layernorm":
                norm_bias_const = float((norm_bias64 * u_full).sum().item())
            else:
                norm_bias_const = 0.0
            bias_const = float(bias64[tid].item()) * scale if bias64 is not None else 0.0
            const_total = norm_bias_const + bias_const
            comp_rows = []
            for cr in components_raw:
                val = linear_component_dot(cr["vector"], u_full)
                comp_rows.append({
                    "kind": cr["kind"], "label": cr["label"], "layer": cr["layer"], "slot": cr["slot"],
                    "occurrence": cr["occurrence"], "op": cr["op"], "phrase": cr["phrase"],
                    "value": _jnum(val), "abs_value": _jnum(abs(val)),
                    "value_exact": _exact(val),
                    "sign": 1 if val > 0 else (-1 if val < 0 else 0),
                })
            comp_sum = float(sum(float(cr["value"]) for cr in comp_rows if isinstance(cr["value"], (int, float))))
            embed_sum = sum(float(cr["value"]) for cr in comp_rows if isinstance(cr["value"], (int, float)) and cr["kind"] in ("embedding", "residual"))
            attn_sum = sum(float(cr["value"]) for cr in comp_rows if isinstance(cr["value"], (int, float)) and cr["kind"] == "attention")
            mlp_sum = sum(float(cr["value"]) for cr in comp_rows if isinstance(cr["value"], (int, float)) and cr["kind"] == "mlp")
            logit_final = float(model_logits[row, tid].item())
            remainder = logit_final - (comp_sum + const_total)
            linear_hidden_dot = float((hf_linear * u_full).sum().item())
            logit_from_hidden = linear_hidden_dot + const_total
            hidden_logit_err = logit_final - logit_from_hidden
            tol = max(1e-4, eps32 * max(1.0, abs(logit_final), abs(comp_sum) + abs(const_total)) * 64.0)
            reconstructed = comp_sum + const_total + remainder
            sorted_pos = sorted(comp_rows, key=lambda x: (-(float(x["value"]) if isinstance(x["value"], (int, float)) else 0.0)))
            sorted_neg = sorted(comp_rows, key=lambda x: (float(x["value"]) if isinstance(x["value"], (int, float)) else 0.0))
            top_pos = [c for c in sorted_pos if isinstance(c["value"], (int, float)) and float(c["value"]) > 0][:6]
            top_neg = [c for c in sorted_neg if isinstance(c["value"], (int, float)) and float(c["value"]) < 0][:6]
            block: dict[str, Any] = {
                "token_id": int(tid),
                "token": self._tok_row(int(tid), label_map),
                "logit_final": _jnum(logit_final),
                "component_sum": _jnum(comp_sum),
                "norm_bias_constant": _jnum(norm_bias_const),
                "lm_head_bias_constant": _jnum(bias_const),
                "constants_total": _jnum(const_total),
                "sum_components_plus_constants": _jnum(comp_sum + const_total),
                "remainder": _jnum(remainder),
                "reconstructed": _jnum(reconstructed),
                "reconciliation_abs_error": _jnum(abs(reconstructed - logit_final)),
                "reconciles": bool(abs(reconstructed - logit_final) <= max(1e-6, tol)),
                "no_remainder_within_tol": bool(abs(remainder) <= tol),
                "hidden_linearization": {
                    "linearized_hidden_dot": _jnum(linear_hidden_dot),
                    "logit_from_hidden": _jnum(logit_from_hidden),
                    "captured_logit_minus_hidden_logit": _jnum(hidden_logit_err),
                    "matches_within_tol": bool(abs(hidden_logit_err) <= tol),
                },
                "tolerance": _jnum(tol),
                "grouped": {
                    "embedding": _jnum(embed_sum),
                    "attention_total": _jnum(attn_sum),
                    "mlp_total": _jnum(mlp_sum),
                    "constants_total": _jnum(const_total),
                    "component_sum": _jnum(comp_sum),
                    "remainder": _jnum(remainder),
                },
                "component_count": len(comp_rows),
                "components_included": bool(int(tid) == int(focus_id)),
                "top_positive": top_pos,
                "top_negative": top_neg,
                "labels": {
                    "direct": "direct linear readout contribution under the named normalization convention; not an intervention effect",
                    "remainder": "remainder = captured logit - (component sum + constants); zero within tolerance without residual edits/interventions, collects residual-stream edits and rounding otherwise",
                },
            }
            if int(tid) == int(focus_id):
                block["components"] = comp_rows
            target_blocks.append(block)

        convention = {
            "name": "final_norm_linearized_direct_readout",
            "norm_kind": norm_kind,
            "norm_enabled": norm_enabled,
            "centered_components": bool(centered),
            "eps": _jnum(eps),
            "final_residual_source": f"{raw_final_op} slot {raw_final_slot} token {row}",
            "inv_scale": _jnum(inv_scale),
            "mean_hidden": _jnum(mean_h) if centered else None,
            "norm_weight_key": norm_gain_key,
            "norm_bias_key": norm_bias_key if norm_bias64 is not None else None,
            "unembed_scale": _jnum(scale),
            "unembed_bias_present": bool(bias64 is not None),
            "effective_output_key": weight_info.get("effective_weight_key"),
            "formula": (
                "Let h be the raw final residual row and c each additive residual component (embedding, attn_out per slot, mlp_out per slot). "
                "Under the fixed final-norm linearization at h: RMSNorm linear map L(c) = c * inv_scale * gain, or LayerNorm L(c) = (c - mean(c)) * inv_scale * gain. "
                "Direct contribution = L(c) dot (U[target] * unembed_scale). Final-norm bias (LayerNorm only) and lm_head bias are reported as constants; "
                "sum(components) + constants + remainder reconciles to the captured final logit."
            ),
            "linearization_matches_captured_final_norm": {
                "max_abs_error": _jnum(lin_err) if lin_err is not None else None,
                "tolerance": _jnum(lin_tol),
                "matches": lin_matches,
                "note": "L(raw_final_row) compared with the captured final_norm operation output (before the final hook)",
            },
            "labels": {
                "convention": "named convention: final_norm_linearized_direct_readout; the same final-norm scale/mean is fixed from the full final residual row and applied linearly to every component",
                "not_effect": "direct contributions decompose the final logit; they are not measured intervention effects",
                "provenance": "component vectors are captured tensors (embed, attn_out, mlp_out); dot products derived in Python float64",
            },
        }
        return {
            "convention": convention,
            "focus_token_id": int(focus_id),
            "targets": target_blocks,
            "targets_total": total_targets,
            "targets_omitted": max(0, total_targets - len(targets)),
            "component_kinds": ["embedding", "attention", "mlp", "residual"],
            "normalization_convention_name": convention["name"],
            "labels": {
                "direct_contributions": "each component value is the direct readout contribution of one residual write (embedding, each layer's attention write, each layer's MLP write) to a target token's final logit under a single named normalization convention",
                "reconciliation": "sum(components) + final-norm bias constant + lm_head bias constant + remainder = captured final logit",
            },
        }

    # ------------------------------------------------------------- inspect entry
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: ReadoutState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        action: str = "inspect",
    ) -> dict[str, Any]:
        p = dict(params or {})
        st = state or ReadoutState()
        ctx = list(getattr(self.s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting the readout", reason="empty_context")
        slots = self.slots()
        sel = self._parse_selection(p, len(ctx), slots)
        cap, meta = self._capture(st)
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        out = self._inspect_body(
            cap, sel, st, meta, p,
            workspace_summary=workspace_summary, control=control,
            action=action, workspace_revision=ws_rev,
        )
        if st.rules:
            base_cap, base_meta = self._capture(ReadoutState())
            before_eff = self._effect_summary(base_cap, sel, base_meta, p)
            after_eff = self._effect_summary(cap, sel, meta, p)
            row_before = self._model_logits_matrix(base_cap, int(sel["context_len"]), int(sel["vocab_size"]))[int(sel["token"])]
            row_after = self._model_logits_matrix(cap, int(sel["context_len"]), int(sel["vocab_size"]))[int(sel["token"])]
            ids: list[int] = []
            for tid in [int(out["selection"]["focus_token_id"]), *sel["pins"], *([int(sel["focus_explicit"])] if sel.get("focus_explicit") is not None else []), *(int(c["id"]) for c in (out["logits"]["candidates"] or [])[:8])]:
                if int(tid) not in ids:
                    ids.append(int(tid))
            logits_cmp = self._compare_logit_rows(row_before, row_after, ids, self._label_dup_map())
            out["measured_effect"] = {
                "active": True,
                "basis": "live parent capture (no isolated workspace rules) vs candidate workspace capture; both authoritative Python forwards",
                "before": before_eff,
                "after": after_eff,
                "diff": self._diff_effects(before_eff, after_eff),
                "logits": logits_cmp,
                "labels": {
                    "measured": "after minus before captured from two authoritative forward passes with recomputed full-vocabulary logits and KL",
                },
            }
            out["baseline_effect_summary"] = before_eff
        else:
            eff = self._effect_summary(cap, sel, meta, p)
            out["measured_effect"] = {
                "active": False,
                "basis": "no isolated workspace rules; displayed values are the live-parent candidate capture",
                "before": eff,
                "after": eff,
                "diff": self._diff_effects(eff, eff),
                "logits": {
                    "available": True, "no_change": True, "position": int(sel["token"]),
                    "max_abs_logit_delta": 0.0, "mean_abs_logit_delta": 0.0,
                    "kl_before_to_after": 0.0,
                    "argmax_before": eff["logits"]["argmax"], "argmax_after": eff["logits"]["argmax"],
                    "argmax_changed": False,
                    "candidate_deltas": [
                        {
                            "id": int(c["id"]), "text": c["text"], "piece": c["piece"],
                            "before_logit": c["logit"], "after_logit": c["logit"], "delta_logit": 0.0,
                            "before_prob": c["prob"], "after_prob": c["prob"], "delta_prob": 0.0,
                            "before_rank": c["rank"], "after_rank": c["rank"], "delta_rank": 0,
                        }
                        for c in eff["candidates"]
                    ],
                    "before_entropy_bits": eff["logits"]["entropy_bits"], "after_entropy_bits": eff["logits"]["entropy_bits"],
                    "before_margin_logit": eff["logits"]["margin_logit"], "after_margin_logit": eff["logits"]["margin_logit"],
                    "before_mass_matches_one": eff["logits"]["mass_matches_one"], "after_mass_matches_one": eff["logits"]["mass_matches_one"],
                    "labels": {"measured": "zero until an isolated workspace rule is active"},
                },
                "labels": {"measured": "no isolated workspace rules active; measured effect is zero"},
            }
        return out

    # ------------------------------------------------------------- rules parsing
    def _split_edit_selection(self, params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        if isinstance(p.get("edit"), Mapping):
            edit_in = dict(p["edit"])
            insp_in = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {
                k: v for k, v in p.items() if k not in ("edit", "inspect")
            }
        else:
            edit_in = {k: v for k, v in p.items() if k not in ("inspect",)}
            insp_in = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {}
        return edit_in, insp_in

    def _normalize_mode(self, raw: Any, *, allow_patch: bool) -> str:
        mode = str(raw or "").strip().lower()
        aliases = {
            "delta": "add", "shift": "add", "add": "add",
            "scale": "rescale", "multiply": "rescale", "rescale": "rescale",
            "zero": "zero", "set": "set", "clamp": "clamp", "patch": "patch",
        }
        m = aliases.get(mode)
        if m is None:
            raise _err("invalid_request", f"unknown edit mode {mode!r}", reason="unsupported_mode", allowed=list(HIDDEN_EDIT_KINDS))
        if m == "patch" and not allow_patch:
            raise _err("invalid_request", "patch mode is not supported for logit_bias edits", reason="unsupported_mode")
        return m

    def _parse_edit_rule(
        self,
        edit_in: Mapping[str, Any],
        tokens: Sequence[Mapping[str, Any]],
        slots: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        T, V, d = len(tokens), int(self.m.V), int(self.m.d)
        raw_kind = str(edit_in.get("kind") or "hidden").strip().lower()
        aliases = {
            "hidden": "hidden", "hidden_value": "hidden", "hidden_values": "hidden", "hidden_edit": "hidden",
            "output_coeff": "output_coeff", "output_coefficient": "output_coeff",
            "output_coefficients": "output_coeff", "unembed_coeff": "output_coeff",
            "unembed_coefficient": "output_coeff", "weight_coeff": "output_coeff",
            "logit_bias": "logit_bias", "bias": "logit_bias",
        }
        kind = aliases.get(raw_kind)
        if kind is None:
            raise _err("invalid_request", f"unknown readout edit kind {raw_kind!r}", reason="unsupported_kind", allowed=list(READOUT_EDIT_KINDS))
        if kind == "hidden":
            anchor_raw = str(edit_in.get("anchor", "final") or "final").strip().lower()
            anchor_aliases = {
                "final": "final", "normalized": "final", "normalized_final": "final",
                "final_normalized": "final", "normalized_hidden": "final",
                "raw": "raw_final", "raw_final": "raw_final", "pre_final_norm": "raw_final",
                "resid_pre": "resid_pre", "pre": "resid_pre",
                "resid_mid": "resid_mid", "mid": "resid_mid",
                "resid_post": "resid_post", "post": "resid_post",
                "embed": "embed",
            }
            anchor = anchor_aliases.get(anchor_raw)
            if anchor is None:
                raise _err("invalid_request", f"unknown hidden anchor {anchor_raw!r}", reason="invalid_anchor")
            row = _int_value(edit_in.get("row", edit_in.get("token")), "row", min_v=0, max_v=T - 1)
            if anchor == "final":
                op, slot, layer = "final", -1, -1
                stage = "hidden_final_normalized_after_final_hook_before_unembed"
            elif anchor == "embed":
                op, slot, layer = "embed", -1, -1
                stage = "hidden_embed_after_embed_hook_before_layers"
            elif anchor == "raw_final":
                if slots:
                    slot = len(slots) - 1
                    layer = int(slots[slot]["layer"])
                    op = "resid_post"
                else:
                    op, slot, layer = "embed", -1, -1
                stage = "hidden_raw_final_residual_before_final_norm"
            else:
                slot = _int_value(edit_in.get("slot"), "slot", default=0, min_v=0, max_v=max(0, len(slots) - 1)) if slots else -1
                if not slots:
                    raise _err("invalid_request", "model has no layer slots for an intermediate hidden edit", reason="no_layer_slots")
                layer = int(slots[slot]["layer"])
                op = anchor
                stage = f"hidden_{anchor}_after_hook"
            coords_raw = edit_in.get("coords")
            if coords_raw is None or (isinstance(coords_raw, (list, tuple)) and len(coords_raw) == 0):
                coords = [_int_value(edit_in.get("coord"), "coord", default=0, min_v=0, max_v=d - 1)]
            else:
                coords = _int_list(coords_raw, "coords", min_v=0, max_v=d - 1, max_len=MAX_COORDS_PER_RULE)
                if not coords:
                    coords = [_int_value(edit_in.get("coord"), "coord", default=0, min_v=0, max_v=d - 1)]
                if len(coords) > MAX_COORDS_PER_RULE:
                    raise _err("invalid_request", f"too many coordinates ({len(coords)})", reason="too_many_coords", max=MAX_COORDS_PER_RULE)
            mode = self._normalize_mode(edit_in.get("mode", edit_in.get("op")), allow_patch=True)
            rule: dict[str, Any] = {
                "kind": "hidden", "anchor": anchor, "op": op, "slot": int(slot), "layer": int(layer),
                "row": int(row), "token": int(tokens[row]["id"]), "coords": coords, "mode": mode,
                "stage": stage,
                "field": f"hidden.{op}[token row {row}, coords {coords[:8]}{'…' if len(coords) > 8 else ''}]",
                "target_axes": ["batch", "token", "hidden"],
                "source_axes": ["saved_hidden_row", "coords"],
            }
            label_anchor = {
                "final": "final-normalized hidden after final hook (before unembedding)",
                "raw_final": "raw final residual before final norm",
                "resid_pre": "resid_pre hidden", "resid_mid": "resid_mid hidden",
                "resid_post": "resid_post hidden", "embed": "embedding hidden",
            }[anchor]
            rule["description"] = f"edit hidden values at {label_anchor}: token row {row}, coords {coords[:8]}{'…' if len(coords) > 8 else ''}, mode {mode}"
            self._fill_value_fields(rule, edit_in, mode, allow_patch=True)
            return self._finalize_rule(rule, label=self._rule_label(rule), stage=stage)

        # output_coeff / logit_bias
        vid = _int_value(edit_in.get("vocab_id", edit_in.get("token_id", edit_in.get("token"))), "vocab_id", min_v=0, max_v=V - 1)
        mode = self._normalize_mode(edit_in.get("mode", edit_in.get("op")), allow_patch=(kind == "output_coeff"))
        if kind == "output_coeff":
            coords_raw = edit_in.get("coords")
            if coords_raw is None or (isinstance(coords_raw, (list, tuple)) and len(coords_raw) == 0):
                coords = [_int_value(edit_in.get("coord"), "coord", default=0, min_v=0, max_v=d - 1)]
            else:
                coords = _int_list(coords_raw, "coords", min_v=0, max_v=d - 1, max_len=MAX_COORDS_PER_RULE)
                if not coords:
                    coords = [_int_value(edit_in.get("coord"), "coord", default=0, min_v=0, max_v=d - 1)]
            rule = {
                "kind": "output_coeff", "vocab_id": int(vid), "token_id": int(vid),
                "coords": coords, "mode": mode, "stage": "output_matrix_coefficients_before_matmul",
                "field": f"output_coeff.U[{vid}, coords {coords[:8]}{'…' if len(coords) > 8 else ''}]",
                "target_axes": ["vocab_row", "hidden_coord"],
                "source_axes": ["effective_output_matrix", "coords"],
            }
            self._fill_value_fields(rule, edit_in, mode, allow_patch=True)
            rule["description"] = f"edit output matrix coefficients for vocabulary id {vid} at coords {coords[:8]}{'…' if len(coords) > 8 else ''}, mode {mode}"
        else:
            rule = {
                "kind": "logit_bias", "vocab_id": int(vid), "token_id": int(vid), "coords": [],
                "mode": mode, "stage": "logit_bias_after_matmul_before_unembed_scale",
                "field": f"logit_bias.lm_head.bias[{vid}]",
                "target_axes": ["vocab_entry"],
                "source_axes": ["bias_vector"],
            }
            self._fill_value_fields(rule, edit_in, mode, allow_patch=False)
            rule["description"] = f"edit logit bias for vocabulary id {vid}, mode {mode}"
        return self._finalize_rule(rule, label=self._rule_label(rule), stage=str(rule["stage"]))

    def _fill_value_fields(self, rule: dict[str, Any], edit_in: Mapping[str, Any], mode: str, *, allow_patch: bool) -> None:
        if mode in ("set", "add"):
            rule["value"] = _finite_float(edit_in.get("value", edit_in.get("delta")), "value")
        elif mode == "rescale":
            rule["factor"] = _finite_float(edit_in.get("factor", edit_in.get("value")), "factor")
        elif mode == "clamp":
            lo = edit_in.get("min")
            hi = edit_in.get("max")
            if lo is None and hi is None:
                raise _err("invalid_request", "clamp requires min and/or max", reason="missing_parameter", field="min")
            if lo is not None:
                rule["min"] = _finite_float(lo, "min")
            if hi is not None:
                rule["max"] = _finite_float(hi, "max")
            if "min" in rule and "max" in rule and float(rule["min"]) > float(rule["max"]):
                raise _err("invalid_request", "clamp min must be <= max", reason="invalid_range", field="min")
        elif mode == "patch":
            raw_vals = edit_in.get("values")
            if raw_vals is None:
                raw_vals = edit_in.get("patch", edit_in.get("vector"))
            if not isinstance(raw_vals, (list, tuple)):
                raise _err("invalid_request", "patch mode requires a values list", reason="missing_parameter", field="values")
            vals = [_finite_float(x, "values[]") for x in raw_vals]
            coords = rule.get("coords") or []
            if len(vals) != len(coords):
                raise _err(
                    "invalid_request",
                    f"patch values length {len(vals)} must equal coords length {len(coords)}",
                    reason="length_mismatch", values=len(vals), coords=len(coords),
                )
            rule["values"] = vals

    def _rule_label(self, rule: Mapping[str, Any]) -> str:
        kind = str(rule.get("kind"))
        mode = str(rule.get("mode"))
        if kind == "hidden":
            return f"hidden {rule.get('anchor')} row {rule.get('row')} {mode}"
        if kind == "output_coeff":
            return f"output_coeff vocab {rule.get('vocab_id')} {mode}"
        return f"logit_bias vocab {rule.get('vocab_id')} {mode}"

    def _finalize_rule(self, rule: dict[str, Any], *, label: str, stage: str) -> dict[str, Any]:
        out = copy.deepcopy(rule)
        out["label"] = label
        out["stage"] = stage
        out["virtual_override"] = True
        out["isolated"] = True
        return out

    def _plan_edit(self, state: ReadoutState, params: Mapping[str, Any] | None) -> dict[str, Any]:
        s = self.s
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before editing the readout", reason="empty_context")
        edit_in, insp_in = self._split_edit_selection(params)
        slots = self.slots()
        tokens = self._token_rows()
        rule = self._parse_edit_rule(edit_in, tokens, slots)
        base = state.clone()
        after = state.clone()
        after.rules.append(copy.deepcopy(rule))
        insp = dict(insp_in)
        if rule["kind"] == "hidden":
            if insp.get("token") is None and insp.get("pos") is None and insp.get("row") is None:
                insp["token"] = int(rule["row"])
            if slots and insp.get("slot") is None:
                insp["slot"] = int(rule["slot"]) if rule["op"] in ("resid_pre", "resid_mid", "resid_post") else 0
            if insp.get("coord") is None and insp.get("hidden_coord") is None and rule.get("coords"):
                insp["coord"] = int(rule["coords"][0])
        return {"edit": rule, "insp": insp, "before_state": base, "after_state": after}

    # ------------------------------------------------------------- prediction
    def _predict_effect(
        self,
        before_cap: Mapping[str, Any],
        after_cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        rule: Mapping[str, Any],
        before_meta: Mapping[str, Any],
        after_meta: Mapping[str, Any],
        focus_id: int,
    ) -> dict[str, Any]:
        T, V, d = int(sel["context_len"]), int(sel["vocab_size"]), int(sel["hidden_dim"])
        row = int(sel["token"])
        kind = str(rule["kind"])
        label_map = self._label_dup_map()
        before_logits = self._model_logits_matrix(before_cap, T, V)
        after_logits = self._model_logits_matrix(after_cap, T, V)
        before_row = before_logits[row]
        after_row = after_logits[row]
        scale = float((before_cap.get("knobs") or {}).get("unembed_scale", 1.0))
        if kind == "hidden" and rule.get("op") != "final":
            return {
                "available": False,
                "reason": "earlier_hidden_edit_propagates_through_model",
                "kind": kind, "anchor": rule.get("anchor"), "op": rule.get("op"),
                "note": "this hidden edit is applied at an earlier forward boundary and propagates through later normalization/layers; the after-state is recomputed by an authoritative fresh full forward and reported in measured_effect",
                "stage": rule.get("stage"),
            }
        if kind == "hidden":
            hf_before_t = ((before_cap.get("tensors") or {}).get(("final", -1)))
            if not isinstance(hf_before_t, torch.Tensor):
                return {"available": False, "reason": "before_final_hidden_unavailable", "kind": kind}
            old_vals = hf_before_t.detach().to("cpu")[row].index_select(0, torch.tensor(rule["coords"], dtype=torch.long)).to(torch.float32)
            new_vals = _apply_values(old_vals.reshape(1, -1), rule, torch.float32).reshape(-1)
            delta_h = torch.zeros(d, dtype=torch.float32)
            delta_h[torch.tensor(rule["coords"], dtype=torch.long)] = (new_vals - old_vals).to(torch.float32)
            U_before = self._effective_U(before_cap).detach().to("cpu").to(torch.float32)
            delta_logits = (delta_h.reshape(1, d) @ U_before.T).reshape(-1) * scale
            predicted_row = before_row.detach().to("cpu").to(torch.float64) + delta_logits.to(torch.float64)
            formula = "hidden edit at final post-hook (normalized hidden before unembedding): delta_logits = delta_hidden @ U.T * unembed_scale; bias unchanged"
            order_note = "hidden edit applied after final norm / final hook and before output matrix matmul; unembed_scale applies to the resulting dot product"
        elif kind == "output_coeff":
            U_before = self._effective_U(before_cap).detach().to("cpu").to(torch.float32)
            hf_before_t = (before_cap.get("tensors") or {}).get(("final", -1))
            if not isinstance(hf_before_t, torch.Tensor):
                return {"available": False, "reason": "before_final_hidden_unavailable", "kind": kind}
            hb = hf_before_t.detach().to("cpu").float()[row]
            coords_t = torch.tensor(rule["coords"], dtype=torch.long)
            old_vals = U_before[int(rule["vocab_id"])].index_select(0, coords_t)
            new_vals = _apply_values(old_vals.reshape(1, -1), rule, torch.float32).reshape(-1)
            delta_coeff = new_vals - old_vals
            delta_logit = float((delta_coeff * hb.index_select(0, coords_t)).sum().item()) * scale
            predicted_row = before_row.detach().to("cpu").to(torch.float64).clone()
            predicted_row[int(rule["vocab_id"])] = predicted_row[int(rule["vocab_id"])] + delta_logit
            formula = "output matrix coefficient edit: delta_logit[v] = delta_coeff[v, coords] dot final_hidden[row, coords] * unembed_scale; only edited output row changes"
            order_note = "output coefficient edit changes the unembedding matmul term before bias add and before unembed_scale"
        else:  # logit_bias
            before_bias = self._effective_bias(before_cap)
            old_b = float(before_bias[int(rule["vocab_id"])].item()) if before_bias is not None else 0.0
            new_b = _apply_scalar(old_b, rule)
            delta_b = new_b - old_b
            delta_logit = delta_b * scale
            predicted_row = before_row.detach().to("cpu").to(torch.float64).clone()
            predicted_row[int(rule["vocab_id"])] = predicted_row[int(rule["vocab_id"])] + delta_logit
            formula = "logit bias edit: delta_logit[v] = (new_bias[v] - old_bias[v]) * unembed_scale; bias added after matmul and before unembed_scale"
            order_note = "logit bias is added once after the unembedding matmul and before unembed_scale, so its effective logit change is delta_bias * unembed_scale"
        after_row64 = after_row.detach().to("cpu").to(torch.float64)
        diff = (predicted_row - after_row64).abs()
        both_finite = torch.isfinite(predicted_row) & torch.isfinite(after_row64)
        max_err = float(diff[both_finite].max().item()) if int(both_finite.sum().item()) else 0.0
        max_abs_after = float(after_row64[torch.isfinite(after_row64)].abs().max().item()) if int(torch.isfinite(after_row64).sum().item()) else 0.0
        eps32 = float(torch.finfo(torch.float32).eps)
        tol = max(5e-4, eps32 * max(1.0, max_abs_after) * 64.0)
        pred_core = self._prob_core(predicted_row.to(torch.float32))
        meas_core = self._prob_core(after_row)
        fid = int(focus_id)
        pred_row = self._row_for_id(pred_core, fid, label_map)
        meas_row = self._row_for_id(meas_core, fid, label_map)
        # also report the edited vocabulary row when distinct from focus
        edited_vocab_stats = None
        ed_vid = rule.get("vocab_id") if kind in ("output_coeff", "logit_bias") else None
        if ed_vid is not None and int(ed_vid) != fid:
            pr = self._row_for_id(pred_core, int(ed_vid), label_map)
            mr = self._row_for_id(meas_core, int(ed_vid), label_map)
            edited_vocab_stats = {
                "vocab_id": int(ed_vid),
                "predicted_logit": pr["logit"], "measured_logit": mr["logit"],
                "predicted_prob": pr["prob"], "measured_prob": mr["prob"],
                "predicted_rank": pr["rank"], "measured_rank": mr["rank"],
            }
        return {
            "available": True,
            "kind": kind,
            "stage": rule.get("stage"),
            "target_row": row,
            "focus_vocab_id": fid,
            "formula": formula,
            "order_note": order_note,
            "predicted_delta_logit_focus": _jnum(float(predicted_row[fid].item()) - float(before_row[fid].to(torch.float64).item())),
            "measured_delta_logit_focus": _jnum(float(after_row64[fid].item()) - float(before_row[fid].to(torch.float64).item())),
            "predicted_logit_focus": pred_row["logit"],
            "measured_logit_focus": meas_row["logit"],
            "predicted_prob_focus": pred_row["prob"],
            "measured_prob_focus": meas_row["prob"],
            "predicted_rank_focus": pred_row["rank"],
            "measured_rank_focus": meas_row["rank"],
            "edited_vocab_stats": edited_vocab_stats,
            "full_row_max_abs_prediction_error": _jnum(max_err),
            "tolerance": _jnum(tol),
            "matches_measured": bool(max_err <= tol),
            "labels": {
                "predicted": "closed-form edit effect derived from the before-capture tensors, weights and the model edit order; compared with the measured authoritative after-capture logits",
                "measured": "after minus before captured logits from authoritative full forwards",
            },
        }

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: ReadoutState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        base = state or ReadoutState()
        plan = self._plan_edit(base, p)
        rule = plan["edit"]
        after_state = plan["after_state"]
        ctx = list(getattr(self.s, "ctx", []) or [])
        slots = self.slots()
        from copy import deepcopy as _deepcopy
        sel = self._parse_selection(plan["insp"], len(ctx), slots)
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        before_cap, before_meta = self._capture(base)
        after_cap, after_meta = self._capture(after_state)
        after_meta = {**after_meta, "rules": after_state.rules}
        after_body = self._inspect_body(
            after_cap, sel, after_state, after_meta, p,
            workspace_summary=workspace_summary, control=control,
            action="preview_edit", workspace_revision=ws_rev,
        )
        before_eff = self._effect_summary(before_cap, sel, before_meta, p)
        after_eff = self._effect_summary(after_cap, sel, after_meta, p)
        row_before = self._model_logits_matrix(before_cap, int(sel["context_len"]), int(sel["vocab_size"]))[int(sel["token"])]
        row_after = self._model_logits_matrix(after_cap, int(sel["context_len"]), int(sel["vocab_size"]))[int(sel["token"])]
        focus_id = int(after_body["selection"]["focus_token_id"])
        ids: list[int] = []
        for tid in [focus_id, *sel["pins"], *([int(sel["focus_explicit"])] if sel.get("focus_explicit") is not None else []), *([rule.get("vocab_id")] if rule.get("vocab_id") is not None else []), *(int(c["id"]) for c in after_eff.get("candidates") or [])]:
            if tid is not None and int(tid) not in ids:
                ids.append(int(tid))
        logits_cmp = self._compare_logit_rows(row_before, row_after, ids, self._label_dup_map())
        prediction = self._predict_effect(before_cap, after_cap, sel, rule, before_meta, after_meta, focus_id)
        diff = self._diff_effects(before_eff, after_eff)
        measured = {
            "active": True,
            "basis": "before workspace capture vs after candidate capture with the previewed isolated rule; both authoritative Python full forwards",
            "before": before_eff,
            "after": after_eff,
            "diff": diff,
            "logits": logits_cmp,
            "prediction": prediction,
            "labels": {
                "measured_effect": "after minus before changes captured from two authoritative forwards (full-vocabulary logits, KL, probabilities, ranks, teacher-forced surprise and hidden values), not inferred from weights alone",
                "prediction": "closed-form stage-order prediction derived from before-capture tensors and weights, compared with measured after capture",
            },
        }
        body = dict(after_body)
        body.update({
            "action": "apply_edit" if mode_label in ("control_apply_isolated", "v1_apply_isolated") else "preview_edit",
            "edit": _deepcopy(rule),
            "change": {
                "kind": rule["kind"], "anchor": rule.get("anchor"), "field": rule.get("field"),
                "label": rule.get("label"), "description": rule.get("description"),
                "stage": rule.get("stage"), "target_axes": _deepcopy(rule.get("target_axes")),
                "source_axes": _deepcopy(rule.get("source_axes")),
                "before": None, "after": _deepcopy(rule),
            },
            "before": _deepcopy(before_eff),
            "after": _deepcopy(after_eff),
            "diff": diff,
            "measured_effect": measured,
            "prediction": prediction,
            "pipeline_stages": pipeline_stage_summary(after_body, rule, before_eff, after_eff, prediction),
            "workspace": _deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "read_only_preview": True,
            "explicit_commit_required": True,
            "parent_untouched": True,
            "isolated": True,
            "control": _deepcopy(dict(control)) if control is not None else None,
        })
        body["workspace_revision"] = ws_rev
        if "bind" in body:
            body["bind"]["workspace_revision"] = ws_rev
        plan["selection"] = _deepcopy(after_eff["selection"])
        return body, plan


def pipeline_stage_summary(
    after_body: Mapping[str, Any],
    rule: Mapping[str, Any],
    before_eff: Mapping[str, Any],
    after_eff: Mapping[str, Any],
    prediction: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Concise ordered view of the actual readout stages with edit provenance."""
    kind = str(rule.get("kind"))
    out = [
        {"stage": "hidden_raw", "edited": bool(kind == "hidden" and rule.get("op") != "final"),
         "detail": f"raw hidden op={rule.get('op')} slot={rule.get('slot')}" if kind == "hidden" else "raw residual entries"},
        {"stage": "final_norm", "edited": False, "detail": after_body.get("hidden", {}).get("normalization", {}).get("kind")},
        {"stage": "unembed_matmul", "edited": bool(kind == "output_coeff" or (kind == "hidden" and rule.get("op") == "final")),
         "detail": "output coefficient edit changes the dot product" if kind == "output_coeff" else ("hidden edit changes its input row" if kind == "hidden" else "unchanged dot product")},
        {"stage": "bias_add", "edited": bool(kind == "logit_bias"),
         "detail": "bias added after matmul and before unembed_scale" if kind == "logit_bias" else "optional stored/candidate bias unchanged"},
        {"stage": "unembed_scale", "edited": False, "detail": f"unembed_scale = {after_body.get('pipeline', {}).get('model_readout', {}).get('unembed_scale')}"},
        {"stage": "softmax", "edited": False, "detail": "full-vocabulary stable softmax after all edits"},
    ]
    out.append({
        "stage": "prediction_check",
        "predicted": prediction.get("available"),
        "matches_measured": prediction.get("matches_measured"),
        "note": prediction.get("formula") if prediction.get("available") else prediction.get("note"),
    })
    return out


# --------------------------------------------------------------- workspaces
class ReadoutWorkspaceIsolated:
    """Isolated virtual readout workspace (never mutates the live parent)."""

    def __init__(
        self,
        *,
        workspace_id: str | None = None,
        control_id: str,
        session: Any,
        model: Any,
        tok: Any,
        branch_key: str,
    ):
        self.control_id = str(control_id)
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = str(branch_key)
        self.workspace_id = workspace_id or f"readoutws-{self.control_id}"
        self.state = ReadoutState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> ReadoutEngine:
        return ReadoutEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": READOUT_SCHEMA,
            "version": READOUT_VERSION,
            "workspace_id": self.workspace_id,
            "mode": "control_isolated_virtual" if self.is_control else "v1_isolated_virtual",
            "branch_key": self.branch_key,
            "revision": int(self.revision),
            "seq": int(self.seq),
            "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries),
            "undo_count": len(self.undo_stack),
            "virtual_edits": self.state.summary(),
            "parent": {
                "kind": "control" if self.is_control else "v1_session",
                "control_id": self.control_id if self.is_control else None,
                "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual readout workspace: hidden/output-coefficient/logit-bias rules affect only authoritative candidate captures; live control/session/model/cache/interventions are never mutated",
                "stale": "candidate captures recompute the full forward fresh with no cache mixing",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
                "order": "rules apply at their actual stages: hidden values at their forward boundary, output coefficients in the effective output matrix, logit bias after matmul before unembed_scale, then full-vocab softmax",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = self.engine.inspect(
            params or {}, state=self.state, workspace_summary=self.summary(), control=control, action="inspect",
        )
        out["workspace_revision"] = int(self.revision)
        if "bind" in out:
            out["bind"]["workspace_revision"] = int(self.revision)
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        opn = str(op or "").strip().lower()
        if opn == "inspect":
            out = self.inspect(params, control=control)
            if control is not None:
                out["control"] = copy.deepcopy(dict(control))
            return out
        if opn in ("preview", "preview_edit", "edit"):
            body, _plan = self.engine.preview_edit(
                params, state=self.state, workspace_summary=self.summary(), control=control,
                mode_label="control_preview" if control is not None else "v1_preview",
            )
            body["workspace"] = self.summary()
            body["workspace_revision"] = int(self.revision)
            body["read_only_preview"] = True
            body["explicit_commit_required"] = True
            body["parent_untouched"] = True
            return body
        if opn in ("undo", "reset"):
            raise _err("invalid_request", f"op {op!r} is a workspace command, not a read-only preview", reason="unsupported_op")
        raise _err("invalid_request", f"unsupported readout preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(), control=control,
            mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["before_state"].clone()
        self.seq += 1
        entry_id = f"readout-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = plan["after_state"].clone()
        if self.state.rules:
            self.state.rules[-1]["id"] = entry_id
        entry = {
            "id": entry_id, "kind": edit["kind"], "label": edit.get("label"),
            "stage": edit.get("stage"), "anchor": edit.get("anchor"),
            "target_axes": copy.deepcopy(edit.get("target_axes")),
            "source_axes": copy.deepcopy(edit.get("source_axes")),
            "edit": copy.deepcopy(edit), "virtual_override": True,
            "field": edit.get("field") or f"{edit['kind']}.{edit.get('mode')}",
        }
        self.entries.append(entry)
        self.undo_stack.append({
            "entry_id": entry_id, "kind": edit["kind"], "field": entry["field"],
            "prev_state": prev_state, "edit": copy.deepcopy(edit),
        })
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        out = copy.deepcopy(preview)
        out.update({
            "action": "apply_edit", "accepted": True,
            "committed": {
                "scope": "isolated_virtual", "field": entry["field"], "edit_id": entry_id,
                "edit": copy.deepcopy(edit), "parent_untouched": True, "virtual_override": True,
                "live_branch_mutated": False, "live_cache_mutated": False,
            },
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "parent_untouched": True, "isolated": True, "command": {"id": command_id},
        })
        return out

    def undo(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated readout workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": READOUT_SCHEMA, "version": READOUT_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": {"kind": rec.get("kind"), "field": rec.get("field"), "edit_id": eid, "restored": True},
            "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = ReadoutState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": READOUT_SCHEMA, "version": READOUT_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": changed, "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class ReadoutManager:
    """v1 branch-scoped isolated readout workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, ReadoutWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> ReadoutWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown readout workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = ReadoutWorkspaceIsolated(
                workspace_id=f"readoutws-v1-{key}", control_id=f"v1:{key}",
                session=self.s, model=self.m, tok=self.tok, branch_key=key,
            )
            self._workspaces[key] = ws
            self._commands[ws.workspace_id] = OrderedDict()
            while len(self._workspaces) > 32:
                old_key, old = self._workspaces.popitem(last=False)
                self._commands.pop(old.workspace_id, None)
        return ws

    def state(self, workspace_id: str | None = None) -> dict[str, Any]:
        with self.s.lock:
            ws = self.workspace(workspace_id)
            eng = ReadoutEngine(self.s, self.m, self.tok)
            return {
                "schema": READOUT_SCHEMA, "version": READOUT_VERSION, "ok": True,
                "workspace": ws.summary(), "bind": eng.bind({"workspace_revision": int(ws.revision)}),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "labels": {"state": "read-only v1 branch readout workspace state bound to returned session/cache revisions; edits are isolated and never mutate live v1 state"},
            }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        with self.s.lock:
            out = ws.inspect(params)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            return out

    def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        op = str(body.get("op") or "preview")
        ws = self.workspace(body.get("workspace_id"))
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("op", "params", "workspace_id", "expected_revision", "expected_session_revision", "command_id")
        }
        with self.s.lock:
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err("stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}", status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected)
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s)
            out = ws.preview(op, params)
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["explicit_commit_required"] = True
            return out

    def command(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        command_id = str(body.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for readout workspace commands", reason="missing_command_id")
        op = str(body.get("op") or "").strip().lower()
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
        }
        with self.s.lock:
            ws = self.workspace(body.get("workspace_id"))
            fp_payload = {
                "op": op, "params": copy.deepcopy(dict(params)), "workspace_id": ws.workspace_id,
                "expected_revision": body.get("expected_revision"),
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            log = self._commands.setdefault(ws.workspace_id, OrderedDict())
            if command_id in log:
                old_fp, stored = log[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different readout workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err("stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}", status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected)
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s)
            if op in ("edit", "apply_edit"):
                out = ws.apply_edit(params, command_id=command_id)
            elif op == "undo":
                out = ws.undo(command_id=command_id)
            elif op == "reset":
                out = ws.reset(command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown readout workspace command op {op!r}", reason="unknown_op")
            out["schema"] = READOUT_SCHEMA
            out["version"] = READOUT_VERSION
            out["ok"] = True
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["command"] = {"id": command_id, "replayed": False}
            log[command_id] = (fp, copy.deepcopy(out))
            while len(log) > 256:
                log.popitem(last=False)
            return out
