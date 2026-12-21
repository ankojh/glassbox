"""Ticket 19 · stop inside every sampling decision and reproduce it exactly.

Authoritative sampler arithmetic lives in :mod:`lab.sampler`; this module adds
the isolated sampling workspace, read-only previews on cloned RNG state,
bounded trial charts, outcome trace (bytes -> decode -> append -> stop) and the
v1/control workspace lifecycle.  Preview and inspection never consume live
randomness, never mutate the live session, weights or cache, and bind every
response to the control revision/cursor, session/cache revisions and workspace
revision that produced it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import norms as Norm
from . import qkv as Qkv
from . import readout as Readout
from . import runner as Runner
from . import text as Text
from .sampler import (
    DEFAULT_SAMPLER,
    NEG,
    REGISTERED_STAGES,
    STAGE_LABELS,
    STAGES,
    Sampler,
    SamplerContinuation,
    rng_digest,
    rng_state_digest,
    safe_probs,
    select_from_cdf,
)

SAMPLING_SCHEMA = "glassbox.v2.sampling"
SAMPLING_VERSION = 1

MAX_TRIALS = 4000
DEFAULT_TRIALS = 200
MAX_TOP_N = 32
MAX_EDIT_ENTRIES = 64
MAX_STOP_STRINGS = 32
MAX_TRIAL_TOP_IDS = 16

_MISSING = object()


class SamplingError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> SamplingError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return SamplingError(code, message, status=status, details=d)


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


def _finite(v: Any, field_name: str, *, default: float | None = None) -> float:
    if v is None or (isinstance(v, str) and not v.strip()):
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(v, bool):
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    try:
        val = float(str(v).strip()) if isinstance(v, str) else float(v)
    except Exception:
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field_name} must be finite", reason="nonfinite_value", field=field_name)
    return val


def _int_value(v: Any, field_name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if v is None or (isinstance(v, str) and not v.strip()):
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(v, bool):
        raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
    if isinstance(v, float):
        if not v.is_integer():
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(v)
    elif isinstance(v, int):
        val = int(v)
    else:
        s = str(v).strip()
        if not __import__("re").fullmatch(r"[+-]?\d+", s):
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(s)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{field_name} {val} is below minimum {min_v}", reason="out_of_range", field=field_name, min=min_v, value=val)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{field_name} {val} is above maximum {max_v}", reason="out_of_range", field=field_name, max=max_v, value=val)
    return val


def _token_row(tok: Any, tid: int) -> dict[str, Any]:
    tid = int(tid)
    info: dict[str, Any] = {}
    try:
        raw = tok.info(tid) if hasattr(tok, "info") else {}
        if isinstance(raw, Mapping):
            info = dict(raw)
    except Exception:
        info = {}
    text = info.get("text")
    if text is None:
        try:
            text = tok.text(tid) if hasattr(tok, "text") else None
        except Exception:
            text = None
    piece = info.get("piece")
    if piece is None:
        try:
            piece = tok.piece(tid) if hasattr(tok, "piece") else None
        except Exception:
            piece = None
    if piece is None:
        piece = text
    special = bool(info.get("special", False))
    if not special and hasattr(tok, "special") and isinstance(getattr(tok, "special"), Mapping):
        try:
            special = str(piece) in tok.special
        except Exception:
            pass
    return {
        "id": tid,
        "text": None if text is None else str(text),
        "piece": None if piece is None else str(piece),
        "special": special,
        "label": None if text is None else str(text),
    }


def _cfg_from_live(session: Any) -> dict[str, Any]:
    base = copy.deepcopy(DEFAULT_SAMPLER)
    try:
        live = copy.deepcopy(dict(session.sampler.cfg or {}))
    except Exception:
        live = {}
    for k, v in live.items():
        base[k] = copy.deepcopy(v)
    order = base.get("order")
    if not isinstance(order, list) or not order:
        base["order"] = list(STAGES)
    else:
        base["order"] = [str(x) for x in order]
    if "stop_strings" not in base or not isinstance(base.get("stop_strings"), list):
        base["stop_strings"] = []
    return base


def _validate_order(raw: Any, field_name: str = "order") -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise _err("invalid_request", f"{field_name} must be a list of sampler stage names", reason="invalid_order", field=field_name)
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise _err("invalid_request", f"{field_name} entries must be strings", reason="invalid_order", field=field_name)
        name = item.strip()
        if name not in STAGES:
            raise _err(
                "invalid_request",
                f"unknown sampler stage {item!r} in {field_name}",
                reason="invalid_order_stage", field=field_name, stage=item,
                allowed=list(STAGES),
            )
        if name in out:
            raise _err("invalid_request", f"duplicate sampler stage {name!r} in {field_name}", reason="duplicate_order_stage", field=field_name, stage=name)
        out.append(name)
    if not out:
        raise _err("invalid_request", f"{field_name} must contain at least one sampler stage", reason="empty_order", field=field_name)
    return out


def _validate_cfg_patch(patch: Mapping[str, Any], base_cfg: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(patch, Mapping):
        raise _err("invalid_request", "patch must be an object of sampler fields", reason="invalid_patch")
    allowed = set(DEFAULT_SAMPLER.keys()) | {"next_id", "next_token_id"}
    unknown = sorted(k for k in patch.keys() if k not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown sampler field(s): {', '.join(unknown)}", reason="unknown_sampler_field", fields=unknown)
    cfg = copy.deepcopy(dict(base_cfg))
    cfg.setdefault("order", list(STAGES))
    for key, raw in patch.items():
        if key in ("next_id", "next_token_id"):
            continue
        if key == "mode":
            if raw not in ("sample", "greedy", "mirostat"):
                raise _err("invalid_request", "mode must be sample, greedy or mirostat", reason="invalid_mode", field="mode")
            cfg["mode"] = str(raw)
        elif key == "order":
            cfg["order"] = _validate_order(raw)
        elif key == "seed":
            if raw is None:
                cfg["seed"] = None
            else:
                cfg["seed"] = _int_value(raw, "seed", min_v=-(2**63), max_v=2**63 - 1)
        elif key == "ignore_eos":
            if not isinstance(raw, bool):
                raise _err("invalid_request", "ignore_eos must be a boolean", reason="invalid_boolean", field="ignore_eos")
            cfg["ignore_eos"] = bool(raw)
        elif key == "stop_strings":
            if raw is None:
                cfg["stop_strings"] = []
            elif isinstance(raw, str):
                cfg["stop_strings"] = [x for x in (raw.split("|") if "|" in raw else [raw]) if x]
            elif isinstance(raw, (list, tuple)):
                if len(raw) > MAX_STOP_STRINGS:
                    raise _err("invalid_request", f"stop_strings has {len(raw)} entries; maximum is {MAX_STOP_STRINGS}", reason="too_many_items", field="stop_strings", max=MAX_STOP_STRINGS)
                vals = []
                for idx, item in enumerate(raw):
                    if not isinstance(item, str):
                        raise _err("invalid_request", f"stop_strings[{idx}] must be a string", reason="invalid_string", field="stop_strings")
                    if len(item) > 512:
                        raise _err("invalid_request", f"stop_strings[{idx}] is longer than 512 characters", reason="string_too_long", field="stop_strings")
                    if item:
                        vals.append(item)
                cfg["stop_strings"] = vals
            else:
                raise _err("invalid_request", "stop_strings must be a list of strings", reason="invalid_stop_strings", field="stop_strings")
        elif key == "temperature":
            val = _finite(raw, "temperature")
            if val < 0:
                raise _err("invalid_request", "temperature must be >= 0", reason="out_of_range", field="temperature", min=0)
            cfg["temperature"] = val
        elif key == "top_k":
            cfg["top_k"] = _int_value(raw, "top_k", min_v=0, max_v=10_000_000)
        elif key == "top_p":
            val = _finite(raw, "top_p")
            if val < 0 or val > 1:
                raise _err("invalid_request", "top_p must be in [0, 1]", reason="out_of_range", field="top_p", min=0, max=1)
            cfg["top_p"] = val
        elif key == "min_p":
            val = _finite(raw, "min_p")
            if val < 0:
                raise _err("invalid_request", "min_p must be >= 0", reason="out_of_range", field="min_p", min=0)
            cfg["min_p"] = val
        elif key == "typical_p":
            val = _finite(raw, "typical_p")
            if val <= 0 or val > 1:
                raise _err("invalid_request", "typical_p must be in (0, 1]", reason="out_of_range", field="typical_p", min_exclusive=0, max=1)
            cfg["typical_p"] = val
        elif key == "repetition_penalty":
            val = _finite(raw, "repetition_penalty")
            if val <= 0:
                raise _err("invalid_request", "repetition_penalty must be > 0", reason="out_of_range", field="repetition_penalty", min_exclusive=0)
            cfg["repetition_penalty"] = val
        elif key in ("frequency_penalty", "presence_penalty"):
            cfg[key] = _finite(raw, key)
        elif key == "penalty_window":
            cfg["penalty_window"] = _int_value(raw, "penalty_window", min_v=0, max_v=10_000_000)
        elif key == "no_repeat_ngram":
            cfg["no_repeat_ngram"] = _int_value(raw, "no_repeat_ngram", min_v=0, max_v=1024)
        elif key == "xtc_threshold":
            val = _finite(raw, "xtc_threshold")
            if val < 0 or val > 1:
                raise _err("invalid_request", "xtc_threshold must be in [0, 1]", reason="out_of_range", field="xtc_threshold", min=0, max=1)
            cfg["xtc_threshold"] = val
        elif key == "xtc_probability":
            val = _finite(raw, "xtc_probability")
            if val < 0 or val > 1:
                raise _err("invalid_request", "xtc_probability must be in [0, 1]", reason="out_of_range", field="xtc_probability", min=0, max=1)
            cfg["xtc_probability"] = val
        elif key == "mirostat_tau":
            val = _finite(raw, "mirostat_tau")
            if val <= 0:
                raise _err("invalid_request", "mirostat_tau must be > 0", reason="out_of_range", field="mirostat_tau", min_exclusive=0)
            cfg["mirostat_tau"] = val
        elif key == "mirostat_eta":
            val = _finite(raw, "mirostat_eta")
            if val < 0:
                raise _err("invalid_request", "mirostat_eta must be >= 0", reason="out_of_range", field="mirostat_eta", min=0)
            cfg["mirostat_eta"] = val
    cfg["order"] = _validate_order(cfg.get("order", STAGES))
    return cfg


@dataclass
class SamplingState:
    cfg: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SAMPLER))
    next_id: int | None = None
    rng_basis: str = "live"  # live: clone live generator/mu; seed: fresh seed state + mu=2*tau

    def clone(self) -> "SamplingState":
        return SamplingState(
            cfg=copy.deepcopy(self.cfg),
            next_id=self.next_id,
            rng_basis=str(self.rng_basis),
        )

    @classmethod
    def from_live(cls, session: Any) -> "SamplingState":
        return cls(cfg=_cfg_from_live(session), next_id=None, rng_basis="live")

    def summary(self) -> dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg),
            "order": list(self.cfg.get("order", STAGES)),
            "seed": self.cfg.get("seed"),
            "next_id": self.next_id,
            "rng_basis": self.rng_basis,
            "editable": {
                "fields": sorted(k for k in DEFAULT_SAMPLER.keys() if k != "order"),
                "order_stages": list(STAGES),
                "order": list(self.cfg.get("order", STAGES)),
                "seed": self.cfg.get("seed"),
                "next_id": self.next_id,
                "next_id_domain": "integer token id in [0, vocabulary_size - 1] or null to sample",
            },
        }


def _state_key(state: SamplingState) -> str:
    return _canonical({"cfg": state.cfg, "next_id": state.next_id, "rng_basis": state.rng_basis})


def _overrides_from_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    p = dict(params or {})
    out: dict[str, Any] = {}
    if "edit" in p and isinstance(p.get("edit"), Mapping):
        ed = dict(p["edit"])
        if "field" in ed and "value" in ed:
            key = str(ed["field"])
            if key in ("next_id", "next_token_id", "next_token"):
                out["next_id"] = ed["value"]
            elif key in ("seed", "order"):
                out[key] = ed["value"]
            else:
                out.setdefault("patch", {})[key] = ed["value"]
        else:
            for k, v in ed.items():
                if k in ("patch",) and isinstance(v, Mapping):
                    out.setdefault("patch", {}).update(dict(v))
                elif k in ("order", "seed", "next_id", "next_token_id", "next_token", "reset_seed_state"):
                    out[k] = v
                elif k in DEFAULT_SAMPLER:
                    out.setdefault("patch", {})[k] = v
                elif k not in ("field", "value", "kind", "label"):
                    raise _err("invalid_request", f"unknown sampler edit field {k!r}", reason="unknown_sampler_field", fields=[k])
        return out
    if isinstance(p.get("patch"), Mapping):
        out["patch"] = dict(p["patch"])
    for key in ("order", "seed", "next_id", "next_token_id", "next_token"):
        if key in p:
            out[key] = p[key]
    for key in ("reset_seed_state",):
        if key in p and p[key]:
            out[key] = True
    # Convenience: direct config keys at the top level of params.
    direct = {k: v for k, v in p.items() if k in DEFAULT_SAMPLER or k in ("next_token", "next_token_id")}
    if direct:
        patch = dict(out.get("patch") or {})
        for k, v in direct.items():
            if k in ("next_token", "next_token_id"):
                out["next_id"] = v
            elif k == "order":
                out["order"] = v
            elif k == "seed":
                out["seed"] = v
            elif k != "next_id":
                patch[k] = v
        if patch:
            out["patch"] = patch
    return out


def _apply_overrides_to_state(state: SamplingState, overrides: Mapping[str, Any], vocab: int) -> tuple[SamplingState, dict[str, Any]]:
    before = state.clone()
    cfg_base = before.cfg
    patch = dict(overrides.get("patch") or {})
    if "next_id" in patch and "next_id" not in overrides:
        overrides = {**dict(overrides), "next_id": patch.get("next_id")}
    if "next_token_id" in patch and "next_id" not in overrides:
        overrides = {**dict(overrides), "next_id": patch.get("next_token_id")}
    # Order/seed shortcuts merge into the same validation path.
    if "order" in overrides:
        patch["order"] = overrides["order"]
    if "seed" in overrides:
        patch["seed"] = overrides["seed"]
    cfg_after = _validate_cfg_patch(patch, cfg_base) if patch else copy.deepcopy(cfg_base)
    next_id = before.next_id
    next_present = False
    if "next_token" in overrides:
        next_id = overrides["next_token"]
        next_present = True
    if "next_token_id" in overrides:
        next_id = overrides["next_token_id"]
        next_present = True
    if "next_id" in overrides:
        next_id = overrides["next_id"]
        next_present = True
    if next_present:
        if next_id is None or (isinstance(next_id, str) and not next_id.strip()):
            next_id = None
        else:
            if isinstance(next_id, bool):
                raise _err("invalid_request", "next_id must be an integer token id or null", reason="invalid_manual_token", field="next_id")
            next_id = _int_value(next_id, "next_id", min_v=0, max_v=max(vocab - 1, 0))
    rng_basis = before.rng_basis
    explicit_reset = bool(overrides.get("reset_seed_state"))
    seed_touched = "seed" in patch
    tau_touched = "mirostat_tau" in patch and float(cfg_after.get("mirostat_tau", 0.0)) != float(cfg_base.get("mirostat_tau", 0.0))
    if explicit_reset or seed_touched or tau_touched:
        rng_basis = "seed"
    after = SamplingState(cfg=cfg_after, next_id=next_id, rng_basis=rng_basis)
    changes: list[dict[str, Any]] = []
    all_keys = sorted(set(cfg_base.keys()) | set(cfg_after.keys()))
    for key in all_keys:
        if key in ("order",):
            continue
        old = cfg_base.get(key, _MISSING)
        new = cfg_after.get(key, _MISSING)
        if old != new:
            changes.append({
                "field": key, "old": copy.deepcopy(None if old is _MISSING else old),
                "new": copy.deepcopy(None if new is _MISSING else new),
            })
    if cfg_base.get("order") != cfg_after.get("order"):
        changes.append({
            "field": "order",
            "old": list(cfg_base.get("order", STAGES)),
            "new": list(cfg_after.get("order", STAGES)),
        })
    if before.next_id != after.next_id:
        changes.append({"field": "next_id", "old": before.next_id, "new": after.next_id})
    if before.rng_basis != after.rng_basis:
        changes.append({"field": "rng_basis", "old": before.rng_basis, "new": after.rng_basis})
    edit = {
        "kind": "chain",
        "field": ", ".join(c["field"] for c in changes[:6]) if changes else "unchanged",
        "label": "sampler chain edit",
        "changes": changes,
        "change_count": len(changes),
        "mutates_live": False,
    }
    return after, edit


class SamplingEngine:
    """Authoritative inspection, preview and bounded-trial engine."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._readout = Readout.ReadoutEngine(session, model, tok)

    # ---------------------------------------------------------------- binding
    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = Qkv.QkvEngine(self.s, self.m, self.tok).bind(extra)
        try:
            out["sequence"] = str(self.s.sequence_fingerprint())
        except Exception:
            pass
        try:
            out["context_length"] = len(self.s.ctx)
        except Exception:
            out["context_length"] = 0
        out["vocab_size"] = int(getattr(self.m, "V", 0) or 0)
        return out

    def _empty_context(self) -> bool:
        return not list(getattr(self.s, "ctx", []) or [])

    def _fresh_logits(self) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._empty_context():
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting sampling", reason="empty_context")
        try:
            cap = Norm.capture_forward(self.s, self.m, logits_mode="last")
        except Norm.NormError as exc:
            raise SamplingError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        except ValueError as exc:
            raise _err("invalid_request", str(exc), reason="invalid_sampling_context") from exc
        logits = cap.get("logits")
        if not isinstance(logits, torch.Tensor):
            raise _err("failed", "fresh forward capture did not return next-token logits", status=500, reason="logits_missing")
        return logits.detach().to("cpu").float().clone(), {
            "source": "fresh_full_forward_capture",
            "basis": "Norm.capture_forward over the complete current context (all tokens, live interventions/weights/knobs; no cache mutation)",
            "model_version": int(getattr(self.m, "version", 0)),
        }

    def _logits_context(self, control: Mapping[str, Any] | None, runtime: Mapping[str, Any] | None) -> dict[str, Any]:
        s = self.s
        runtime = dict(runtime or {})
        runner = runtime.get("runner")
        logits = None
        logits_info: dict[str, Any]
        if control is not None and runner is not None:
            retained = getattr(runner, "_last_logits", None)
            if isinstance(retained, torch.Tensor):
                logits = retained.detach().to("cpu").float().clone()
                logits_info = {
                    "source": "control_runner_retained_logits",
                    "basis": "actual logits retained by the paused GenerationRunner between its committed forward pass and its draw; not recomputed",
                    "pass_index": getattr(runner, "_pass_index", None),
                    "predicting_position": getattr(runner, "_pass_predicting_position", None),
                    "sample_pass_active": bool(getattr(runner, "_sampler_pass", None) is not None),
                }
        if logits is None:
            logits, logits_info = self._fresh_logits()
        else:
            logits_info = {**logits_info, "model_version": int(getattr(self.m, "version", 0))}

        context_ids = [int(t["id"]) for t in list(getattr(s, "ctx", []) or [])]
        context_positions = []
        for i in range(len(context_ids)):
            try:
                context_positions.append(float(s.eff_pos(i)))
            except Exception:
                context_positions.append(float(i))
        history = list(context_ids)
        bias = dict(s.logit_bias())
        context_digest = hashlib.sha256(
            json.dumps({"ids": context_ids, "pos": context_positions, "bias": {str(k): v for k, v in sorted(bias.items())}}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        logits_digest = hashlib.sha256(logits.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
        logits_info.update({
            "shape": [int(n) for n in logits.shape],
            "dtype": str(logits.dtype).replace("torch.", ""),
            "digest": logits_digest,
            "context_digest": context_digest,
            "context_length": len(context_ids),
            "vocab_size": int(logits.numel()),
        })
        max_positions = None
        cfg = getattr(self.m, "cfg", {}) or {}
        if cfg.get("max_position_embeddings") is not None:
            try:
                max_positions = int(cfg["max_position_embeddings"])
            except Exception:
                max_positions = None
        out_state: dict[str, Any]
        if control is not None and runner is not None and not getattr(runner, "_legacy", False):
            out_state = {
                "kind": "control_runner_output",
                "available": True,
                "output_ids": [int(x) for x in list(getattr(runner, "_output_ids", []) or [])],
                "output_text": str(getattr(runner, "_output_text", "")),
                "output_tokens": copy.deepcopy(list(getattr(runner, "_output_tokens", []) or [])),
                "generated_count": int(getattr(runner, "_generated_count", 0) or 0),
                "max_tokens": int(getattr(runner, "max_tokens", 1) or 1),
                "loop": bool(getattr(runner, "loop", False)),
                "manual_tokens_remaining": max(0, len(getattr(runner, "_manual_tokens", []) or []) - int(getattr(runner, "_manual_idx", 0) or 0)),
                "max_positions": max_positions,
                "next_append_position": float(len(context_ids) + int(getattr(s, "pos_offset", 0) or 0)),
                "next_token_index": len(context_ids),
                "label": "committed control output state; outcome tracing appends the candidate token to this buffer",
            }
        else:
            out_state = {
                "kind": "v1_isolated_token_preview",
                "available": False,
                "output_ids": [],
                "output_text": "",
                "output_tokens": [],
                "generated_count": 0,
                "max_tokens": None,
                "loop": False,
                "manual_tokens_remaining": 0,
                "max_positions": max_positions,
                "next_append_position": float(len(context_ids) + int(getattr(s, "pos_offset", 0) or 0)),
                "next_token_index": len(context_ids),
                "reason": "v1 has no control-owned output buffer; token decode is isolated, length stop check unavailable",
                "label": "v1 isolated token decode preview",
            }
        live_control = None
        if control is not None and runner is not None:
            sampler_pass = getattr(runner, "_sampler_pass", None)
            live_control = {
                "control_id": control.get("control_id"),
                "state": control.get("state"),
                "next_stage": str(getattr(runner, "next_stage", "") or ""),
                "run_stage": str(getattr(runner, "next_stage", "") or ""),
                "phase": str(getattr(runner, "_phase", getattr(runner, "phase", "")) or ""),
                "sample_pass_active": bool(sampler_pass is not None),
                "sample_plan": list(getattr(sampler_pass, "plan", []) or []),
                "sample_completed_stages": int(getattr(sampler_pass, "stages_done", 0)) if sampler_pass is not None else int(getattr(runner, "_sample_index", 0) or 0),
                "live_sampler_gen_digest": rng_digest(s.sampler.gen),
                "live_sampler_mu": float(s.sampler.mu),
                "paused_sampler_pass_gen_digest": rng_digest(getattr(sampler_pass, "gen", None)) if sampler_pass is not None else None,
                "pending_manual_token_id": (
                    int(runner._manual_tokens[runner._manual_idx])
                    if getattr(runner, "_manual_idx", 0) < len(getattr(runner, "_manual_tokens", []) or [])
                    else None
                ),
            }
        return {
            "logits": logits,
            "history": history,
            "bias": bias,
            "context_ids": context_ids,
            "context_positions": context_positions,
            "logits_info": logits_info,
            "output_state": out_state,
            "live_control": live_control,
            "max_positions": max_positions,
        }

    # --------------------------------------------------------------- chain runs
    def _basis_sampler(
        self,
        state: SamplingState,
        *,
        cfg_override: Mapping[str, Any] | None = None,
        mu_override: float | None = None,
    ) -> tuple[Sampler, dict[str, Any]]:
        cfg = _validate_cfg_patch(dict(cfg_override or {}), state.cfg) if cfg_override else copy.deepcopy(state.cfg)
        work = Sampler(self.tok)
        work.cfg = copy.deepcopy(cfg)
        if state.rng_basis == "seed":
            seed = cfg.get("seed")
            if seed is None:
                raise _err(
                    "invalid_request",
                    "seed is null; set an integer seed before previewing a fresh seeded/reset chain",
                    reason="seed_required", field="seed",
                )
            work.gen.manual_seed(int(seed))
            work.mu = 2.0 * float(cfg.get("mirostat_tau", 5.0))
            basis = {
                "kind": "fresh_seed_state",
                "seed": int(seed),
                "state_digest": rng_digest(work.gen),
                "mu": float(work.mu),
                "description": "fresh torch.Generator seeded from the edited/configured seed; mu reset to 2 * mirostat_tau",
            }
        else:
            live_state = self.s.sampler.gen.get_state()
            work.gen.set_state(live_state.detach().clone())
            work.mu = float(self.s.sampler.mu)
            basis = {
                "kind": "cloned_live_rng_state",
                "seed": cfg.get("seed"),
                "state_digest": rng_digest(work.gen),
                "mu": float(work.mu),
                "description": "clone of the live session sampler generator state and adaptive mu; live generator is never advanced",
            }
        if mu_override is not None:
            work.mu = float(mu_override)
            basis["mu_frozen"] = float(mu_override)
        return work, basis

    def _probability_checks(self, raw_logits: torch.Tensor, final_logits: torch.Tensor, final_probs: torch.Tensor, chosen_id: int | None) -> dict[str, Any]:
        """Independent float64 probability sanity checks using ReadoutEngine._prob_core."""
        raw_core = self._readout._prob_core(raw_logits)
        final_core = self._readout._prob_core(final_logits)
        final_stats = final_core["stats"]
        ref_probs = final_core["probs"]
        # Compare float32 sampler probabilities with float64 _prob_core on the sampler's listed top ids if provided.
        max_abs = 0.0
        ids_checked = 0
        try:
            if int(ref_probs.numel()) == int(final_probs.numel()):
                diff = (ref_probs.to(torch.float64) - final_probs.to(torch.float64)).abs()
                max_abs = float(diff.max().item()) if int(diff.numel()) else 0.0
                ids_checked = int(diff.numel() > 0)
        except Exception:
            max_abs = 0.0
        raw_stats = raw_core["stats"]
        return {
            "method": "ReadoutEngine._prob_core: max-shifted float64 softmax over the full vocabulary",
            "raw": {
                "full_vocab_mass": raw_stats.get("full_vocab_mass"),
                "mass_matches_one": bool(raw_stats.get("mass_matches_one", False)),
                "mass_abs_error_from_one": raw_stats.get("mass_abs_error_from_one"),
                "entropy_bits": (raw_stats.get("entropy") or {}).get("bits"),
                "nonfinite_logits": raw_stats.get("nonfinite_logits"),
            },
            "final": {
                "full_vocab_mass": final_stats.get("full_vocab_mass"),
                "mass_matches_one": bool(final_stats.get("mass_matches_one", False)),
                "mass_abs_error_from_one": final_stats.get("mass_abs_error_from_one"),
                "entropy_bits": (final_stats.get("entropy") or {}).get("bits"),
                "nonfinite_logits": final_stats.get("nonfinite_logits"),
                "top1_id": (final_stats.get("margin") or {}).get("top1_id"),
                "top1_matches_chosen": None if chosen_id is None else bool((final_stats.get("margin") or {}).get("top1_id") == int(chosen_id)),
            },
            "sampler_vs_float64_max_abs_probability_error": max_abs,
            "sampler_float32_probabilities": bool(ids_checked),
            "note": "sampler math stays float32 for v1 parity; _prob_core independently verifies full-vocabulary mass and entropy in float64",
        }

    def _trace_outcome(self, chosen_id: int, cfg: Mapping[str, Any], logits_ctx: Mapping[str, Any]) -> dict[str, Any]:
        tok = self.tok
        out_state = dict(logits_ctx.get("output_state") or {})
        control_output = bool(out_state.get("available")) and out_state.get("kind") == "control_runner_output"
        output_ids = list(out_state.get("output_ids") or [])
        output_text = str(out_state.get("output_text") or "")
        output_tokens = copy.deepcopy(list(out_state.get("output_tokens") or []))
        decoded = Runner.decode_appended_token(tok, int(chosen_id), output_ids, output_text)
        info = decoded["info"]
        piece = str(decoded["piece"])
        try:
            raw_bytes, byte_fallback = Text.piece_bytes(tok, piece, special=bool(info.get("special", False)))
        except Exception:
            raw_bytes, byte_fallback = piece.encode("utf-8"), True
        row = _token_row(tok, chosen_id)
        count_before = int(out_state.get("generated_count") or 0)
        count_after = count_before + (1 if control_output else 0)
        max_tokens = out_state.get("max_tokens")
        max_positions = out_state.get("max_positions")
        position = float(out_state.get("next_append_position", len(logits_ctx["context_ids"])))
        candidate_tokens = output_tokens + [{"id": int(chosen_id), "text": piece}]
        if control_output:
            reason, checks = Runner.evaluate_stop_decision(
                tok, int(chosen_id), dict(cfg),
                output_tokens=candidate_tokens,
                output_text=str(decoded["decoded_text"]),
                generated_count=int(count_after),
                max_tokens=int(max_tokens if max_tokens is not None else 1),
                position=position,
                max_positions=max_positions,
            )
            token_index = int(out_state.get("next_token_index", len(logits_ctx["context_ids"])))
            checks = {
                **checks,
                "token_index": token_index,
                "context_length": int(len(logits_ctx["context_ids"])) + 1,
            }
            length_available = True
        else:
            stop_strings = [x for x in (cfg.get("stop_strings") or []) if x]
            ignore_eos = bool(cfg.get("ignore_eos"))
            eos_ids = set() if ignore_eos else {getattr(tok, "eos_id", None), 0}
            eos_ids.discard(None)
            matched_stop = next((x for x in stop_strings if x in decoded["decoded_text"] or x in str(decoded["new_text"]) or x in piece), None)
            if int(chosen_id) in eos_ids:
                reason = "eos"
            elif matched_stop is not None:
                reason = "stop_string"
            else:
                reason = None
            checks = {
                "eos": bool(int(chosen_id) in eos_ids),
                "eos_ids": sorted(int(x) for x in eos_ids),
                "ignore_eos": ignore_eos,
                "stop_string": matched_stop,
                "stop_strings": stop_strings,
                "length": None,
                "length_checked": False,
                "length_unavailable_reason": "v1 preview has no fixed max_tokens output budget",
                "max_tokens": None,
                "context_limit": None,
                "context_limit_checked": False,
                "max_positions": max_positions,
                "token_id": int(chosen_id),
                "output_count": 1,
                "output_text": str(decoded["decoded_text"]),
                "value_kind": "metadata",
            }
            token_index = int(len(logits_ctx["context_ids"]))
            length_available = False
        return {
            "chosen_id": int(chosen_id),
            "token": row,
            "bytes": {
                "hex": raw_bytes.hex(),
                "len": len(raw_bytes),
                "piece": piece,
                "byte_fallback": bool(byte_fallback),
                "utf8_preview": raw_bytes.decode("utf-8", errors="replace"),
            },
            "decode": {
                "piece": piece,
                "decoded_token": decoded["decoded_token"],
                "previous_text": decoded["previous_text"],
                "decoded_text": decoded["decoded_text"],
                "new_text": decoded["new_text"],
                "decoded_token_bytes_hex": str(decoded["decoded_token"]).encode("utf-8").hex(),
                "byte_fallback": decoded["byte_fallback"],
                "ambiguous_bytes": decoded["ambiguous_bytes"],
                "decode_boundary_shift": decoded["decode_boundary_shift"],
            },
            "append": {
                "simulated": True,
                "target": "control output buffer" if control_output else "isolated token preview buffer",
                "state_kind": out_state.get("kind"),
                "previous_count": count_before,
                "output_count_after": count_after if control_output else count_before + 1,
                "token_index": token_index,
                "position": position,
                "previous_text": decoded["previous_text"],
                "appended_text": decoded["new_text"],
                "cumulative_text": decoded["decoded_text"],
                "committed": False,
                "note": "derived preview only; the live control output/context is not appended by preview",
            },
            "stop": {
                "reason": reason if reason is not None else "continue",
                "will_stop": bool(reason is not None),
                "checks": checks,
                "length_check_available": length_available,
                "policy_source": "workspace candidate sampler cfg (ignore_eos/stop_strings) + current control output state/max_tokens",
            },
            "value_kind": "derived",
            "label": "derived outcome trace from authoritative decode/stop helpers; no append committed",
        }

    def _execute_chain(
        self,
        state: SamplingState,
        logits_ctx: Mapping[str, Any],
        *,
        top_n: int = 12,
        with_fast_parity: bool = True,
    ) -> dict[str, Any]:
        logits = logits_ctx["logits"]
        history = logits_ctx["history"]
        bias = logits_ctx["bias"]
        live_before = rng_digest(self.s.sampler.gen)
        live_mu_before = float(self.s.sampler.mu)
        live_rev_before = int(self.s.revision)
        live_cache_before = int(self.s.cache.version)
        work, basis = self._basis_sampler(state)
        cont = SamplerContinuation(work, logits, history, bias)
        steps: list[dict[str, Any]] = []
        while not cont.done:
            res = cont.step_stage()
            steps.append({
                "index": int(res["index"]),
                "stage": res["stage"],
                "label": res.get("label", res["stage"]),
                "applied": bool(res["applied"]),
                "changed": bool(res["changed"]),
                "skip_reason": res.get("skip_reason"),
                "snapshot_present": bool(res["snapshot"] is not None),
            })
        draw_res = cont.draw(manual_token=state.next_id)
        record = copy.deepcopy(draw_res["record"])
        chosen_id = int(draw_res["chosen_id"])
        if top_n and top_n != 12:
            # Trim/expand display rows is unnecessary for authoritative intervals; keep full top lists bounded.
            pass
        final_probs = cont._final_probs if cont._final_probs is not None else safe_probs(cont.l)
        final_logits = cont.l.detach().float().clone()
        next_rng_digest = rng_digest(cont.gen)
        validation = self._probability_checks(cont.raw_logits, final_logits, final_probs, chosen_id)
        parity = None
        if with_fast_parity:
            fast_work, fast_basis = self._basis_sampler(state)
            fast_chosen, fast_record = fast_work.process(logits, history, bias, draw=True, manual_token=state.next_id)
            fast_after = rng_digest(fast_work.gen)
            parity = {
                "fast_path": "Sampler.process (drains the same continuation and commits state)",
                "stepped_chosen_id": chosen_id,
                "fast_chosen_id": None if fast_chosen is None else int(fast_chosen),
                "matches_chosen_id": bool(fast_chosen is not None and int(fast_chosen) == chosen_id),
                "stepped_next_rng_digest": next_rng_digest,
                "fast_next_rng_digest": fast_after,
                "matches_next_rng_state": bool(fast_after == next_rng_digest),
                "matches_step_stage_count": bool(len(fast_record.get("plan", [])) == len(cont.plan)),
                "matches_final_mass": bool(abs(float(fast_record.get("final_mass", -1.0)) - float(record.get("final_mass", 0.0))) <= 1e-6),
                "basis_digest_before": basis.get("state_digest"),
                "matches_basis_before": bool(fast_basis.get("state_digest") == basis.get("state_digest")),
                "fast_after_digest_matches_preview_seed_after": bool(fast_after == next_rng_digest),
            }
            validation["fast_stepped_parity"] = parity
            validation["matches"] = bool(
                validation["final"]["mass_matches_one"]
                and parity["matches_chosen_id"]
                and parity["matches_next_rng_state"]
            )
        else:
            validation["matches"] = bool(validation["final"]["mass_matches_one"])
        outcome = self._trace_outcome(chosen_id, state.cfg, logits_ctx)
        live_after = rng_digest(self.s.sampler.gen)
        live_mu_after = float(self.s.sampler.mu)
        live_rev_after = int(self.s.revision)
        live_cache_after = int(self.s.cache.version)
        return {
            "editable": state.summary(),
            "chain": record,
            "chosen_id": chosen_id,
            "chosen": record.get("chosen"),
            "draw": record.get("draw"),
            "record": record,
            "steps": steps,
            "fallback": record.get("fallback"),
            "uniform_draws": record.get("uniform_draws"),
            "adaptive": record.get("adaptive"),
            "seed": record.get("seed"),
            "outcome": outcome,
            "basis": basis,
            "rng_next": {
                "state_digest_before": basis.get("state_digest"),
                "state_digest_after": next_rng_digest,
                "uniform_draws_consumed": int(len(record.get("uniform_draws") or [])),
                "final_draw_consumed": bool((record.get("seed") or {}).get("final_draw_consumed")),
                "manual_no_final_draw": bool(state.next_id is not None),
                "greedy_no_final_draw": bool(record.get("mode") == "greedy" and state.next_id is None),
                "engine": "cloned torch.Generator",
            },
            "live_rng": {
                "state_digest_before": live_before,
                "state_digest_after": live_after,
                "live_rng_unchanged": bool(live_before == live_after),
                "mu_before": live_mu_before,
                "mu_after": live_mu_after,
                "live_mu_unchanged": bool(live_mu_before == live_mu_after),
                "session_revision_before": live_rev_before,
                "session_revision_after": live_rev_after,
                "session_revision_unchanged": bool(live_rev_before == live_rev_after),
                "cache_version_before": live_cache_before,
                "cache_version_after": live_cache_after,
                "cache_unchanged": bool(live_cache_before == live_cache_after),
                "label": "preview run on a cloned RNG generator; live sampler/session/cache state is unchanged",
            },
            "validation": validation,
            "value_kind": "derived",
            "labels": {
                "chain": "authoritative sampler chain output on cloned RNG state; stages follow the real configured order",
                "draw": "sampled value from the authoritative final CDF; greedy/manual decisions consume no final uniform draw",
                "probabilities": "sampler probabilities are float32 for v1 parity; validation independently checks full mass via ReadoutEngine._prob_core float64",
                "outcome": "derived decode/append/stop trace; no live append is committed by inspection or preview",
            },
        }

    def _base_body(self, logits_ctx: Mapping[str, Any], control: Mapping[str, Any] | None, workspace_summary: Mapping[str, Any] | None, runtime: Mapping[str, Any] | None) -> dict[str, Any]:
        return {
            "schema": SAMPLING_SCHEMA,
            "version": SAMPLING_VERSION,
            "ok": True,
            "logits": copy.deepcopy(logits_ctx["logits_info"]),
            "output_state": copy.deepcopy(logits_ctx["output_state"]),
            "live_control": copy.deepcopy(logits_ctx.get("live_control")),
            "context_ids": list(logits_ctx["context_ids"]),
            "context_positions": list(logits_ctx["context_positions"]),
            "registered_stages": [
                {"name": n, "label": STAGE_LABELS.get(n, n), "kind": "mode_stage" if n == "mirostat" else "chain_stage"}
                for n in REGISTERED_STAGES
            ],
            "stage_order_note": "raw logits/probability snapshots first, then the configured order of chain stages, then mirostat when mode=mirostat, then the draw; the all-filtered fallback decision is recorded at draw time",
            "bind": self.bind({
                "workspace_revision": int((workspace_summary or {}).get("revision", 0)),
                "logits_source": logits_ctx["logits_info"].get("source"),
                "logits_digest": logits_ctx["logits_info"].get("digest"),
                "context_digest": logits_ctx["logits_info"].get("context_digest"),
            }),
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int((workspace_summary or {}).get("revision", 0)),
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        }

    # ---------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        state: SamplingState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        top_n = _int_value(p.get("top_n"), "top_n", default=12, min_v=1, max_v=MAX_TOP_N)
        active_state = (state or SamplingState.from_live(self.s)).clone()
        logits_ctx = self._logits_context(control, runtime)
        chain = self._execute_chain(active_state, logits_ctx, top_n=top_n)
        body = self._base_body(logits_ctx, control, workspace_summary, runtime)
        body.update({
            "action": "inspect",
            "chain": chain,
            "result": chain,
            "outcome": chain["outcome"],
            "read_only_preview": True,
            "explicit_commit_required": True,
            "isolated": True,
            "parent_untouched": True,
            "live_rng_unchanged": bool(chain["live_rng"]["live_rng_unchanged"]),
        })
        if "bind" in body and isinstance(body["bind"], dict):
            body["bind"]["workspace_revision"] = int((workspace_summary or {}).get("revision", 0))
        return body

    # ------------------------------------------------------------ edit preview
    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: SamplingState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        before_state = (state or SamplingState.from_live(self.s)).clone()
        top_n = _int_value(p.get("top_n"), "top_n", default=12, min_v=1, max_v=MAX_TOP_N)
        overrides = _overrides_from_params(p)
        if not overrides:
            raise _err("invalid_request", "a sampler edit requires at least one change (patch/order/seed/next_id)", reason="empty_edit")
        vocab = int(getattr(self.m, "V", 0) or 0)
        after_state, edit = _apply_overrides_to_state(before_state, overrides, vocab)
        logits_ctx = self._logits_context(control, runtime)
        before = self._execute_chain(before_state, logits_ctx, top_n=top_n)
        after = self._execute_chain(after_state, logits_ctx, top_n=top_n)
        diff = {
            "chosen_changed": bool(before["chosen_id"] != after["chosen_id"]),
            "before_chosen_id": before["chosen_id"],
            "after_chosen_id": after["chosen_id"],
            "before_next_rng_digest": (before.get("rng_next") or {}).get("state_digest_after"),
            "after_next_rng_digest": (after.get("rng_next") or {}).get("state_digest_after"),
            "next_rng_changed": bool((before.get("rng_next") or {}).get("state_digest_after") != (after.get("rng_next") or {}).get("state_digest_after")),
            "before_uniform_draws": int(len(before.get("uniform_draws") or [])),
            "after_uniform_draws": int(len(after.get("uniform_draws") or [])),
            "before_fallback": bool((before.get("fallback") or {}).get("applied")),
            "after_fallback": bool((after.get("fallback") or {}).get("applied")),
            "before_mode": (before.get("record") or {}).get("mode"),
            "after_mode": (after.get("record") or {}).get("mode"),
            "before_manual": bool(before_state.next_id is not None),
            "after_manual": bool(after_state.next_id is not None),
            "before_final_mass": (before.get("record") or {}).get("final_mass"),
            "after_final_mass": (after.get("record") or {}).get("final_mass"),
        }
        body = self._base_body(logits_ctx, control, workspace_summary, runtime)
        body.update({
            "action": "preview_edit",
            "edit": copy.deepcopy(edit),
            "change": copy.deepcopy(edit),
            "before": before,
            "after": after,
            "chain": after,
            "result": after,
            "outcome": after["outcome"],
            "diff": diff,
            "workspace_before": before_state.summary(),
            "workspace_after": after_state.summary(),
            "read_only_preview": True,
            "explicit_commit_required": True,
            "isolated": True,
            "parent_untouched": True,
            "previous_chain_preserved": True,
            "live_rng_unchanged": bool(before["live_rng"]["live_rng_unchanged"] and after["live_rng"]["live_rng_unchanged"]),
            "labels": {
                "before_after": "before recomputes the current workspace chain on cloned RNG state; after recomputes the candidate edit on a separate clone; neither mutates the live sampler or workspace revision",
                "preview": "candidate edit is not committed until Apply; the previous chain remains intact and can also be restored via Undo/Reset",
            },
        })
        plan = {"state_before": before_state, "state_after": after_state, "edit": copy.deepcopy(edit), "before": before, "after": after}
        return body, plan

    # ------------------------------------------------------ live candidate resolve
    def resolve_live_candidate(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        state: SamplingState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate a candidate live edit and compute its isolated cloned-RNG preview.

        Used by the guarded paused-control action. The candidate state is
        derived from the isolated workspace state + request overrides; neither
        the workspace revision nor the live sampler is mutated here.
        """
        p = dict(params or {})
        ws_state = (state or SamplingState.from_live(self.s)).clone()
        overrides = _overrides_from_params(p)
        vocab = int(getattr(self.m, "V", 0) or 0)
        if overrides:
            candidate, edit = _apply_overrides_to_state(ws_state, overrides, vocab)
        else:
            candidate = ws_state.clone()
            edit = {
                "kind": "workspace_chain",
                "field": "workspace chain",
                "label": "committed isolated workspace sampling chain",
                "changes": [],
                "change_count": 0,
                "mutates_live": False,
            }
        # Validate the complete candidate config even when the request carries no overrides
        # (for example applying an already committed isolated workspace chain).
        candidate.cfg = _validate_cfg_patch(copy.deepcopy(candidate.cfg), copy.deepcopy(DEFAULT_SAMPLER))
        if candidate.rng_basis == "seed" and candidate.cfg.get("seed") is None:
            raise _err(
                "invalid_request",
                "seed is null; set an integer seed before applying a fresh seeded/reset chain",
                reason="seed_required", field="seed",
            )
        preview: dict[str, Any] | None = None
        preview_unavailable: dict[str, Any] | None = None
        try:
            if overrides:
                body, plan = self.preview_edit(
                    p, state=ws_state, workspace_summary=workspace_summary,
                    control=control, runtime=runtime,
                )
                preview = body
                candidate = plan["state_after"].clone()
                edit = copy.deepcopy(plan["edit"])
            else:
                preview = self.inspect(
                    {}, state=candidate, workspace_summary=workspace_summary,
                    control=control, runtime=runtime,
                )
        except SamplingError as exc:
            reason = str(exc.details.get("reason") or "")
            if exc.code == "invalid_request" and reason in ("empty_context", "logits_missing", "invalid_sampling_context"):
                preview = None
                preview_unavailable = {
                    "code": exc.code,
                    "reason": reason,
                    "message": exc.message,
                    "note": "the candidate chain itself is valid and can be applied at this pre-sampling boundary; an isolated numeric preview needs a non-empty context/available logits",
                }
            else:
                raise
        if preview is not None:
            after_result = preview.get("after") if preview.get("action") == "preview_edit" else preview.get("chain")
            if after_result and after_result.get("basis") and "state_digest" in after_result["basis"]:
                candidate_basis_digest = after_result["basis"].get("state_digest")
                preview["live_target"] = {
                    "candidate_rng_basis": candidate.rng_basis,
                    "candidate_basis_state_digest": candidate_basis_digest,
                    "candidate_next_rng_digest": (after_result.get("rng_next") or {}).get("state_digest_after"),
                    "candidate_chosen_id": after_result.get("chosen_id"),
                    "note": "preview ran on cloned RNG state; live target basis will be compared against this digest before mutation",
                }
        return {
            "state": candidate,
            "edit": copy.deepcopy(edit),
            "preview": preview,
            "preview_unavailable": preview_unavailable,
            "overrides": copy.deepcopy(overrides),
            "workspace_revision_unchanged": int((workspace_summary or {}).get("revision", 0)),
        }

    # ------------------------------------------------------------------ trials
    def trials(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        state: SamplingState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        n_raw = p.get("trials", p.get("n", DEFAULT_TRIALS))
        trials_n = _int_value(n_raw, "trials", default=DEFAULT_TRIALS, min_v=1, max_v=MAX_TRIALS)
        top_n = _int_value(p.get("top_n"), "top_n", default=8, min_v=1, max_v=MAX_TRIAL_TOP_IDS)
        active_state = (state or SamplingState.from_live(self.s)).clone()
        logits_ctx = self._logits_context(control, runtime)
        logits = logits_ctx["logits"]
        history = logits_ctx["history"]
        bias = logits_ctx["bias"]
        cfg = copy.deepcopy(active_state.cfg)
        live_before = rng_digest(self.s.sampler.gen)
        live_mu_before = float(self.s.sampler.mu)
        work, basis = self._basis_sampler(active_state)
        mode = work.cfg["mode"]
        temp = float(work.cfg["temperature"])
        effective_mode = "greedy" if mode == "sample" and temp <= 0 else mode
        order = list(work.cfg.get("order", STAGES))
        xtc_scheduled = bool(effective_mode == "sample" and "xtc" in order and float(work.cfg.get("xtc_probability", 0.0)) > 0.0)
        manual_id = active_state.next_id
        base_mu = float(work.mu)

        def drain_distribution(cfg_variant: Mapping[str, Any] | None = None) -> torch.Tensor:
            w2, _b2 = self._basis_sampler(active_state, cfg_override=cfg_variant)
            # For mirostat the frozen base mu is the workspace basis mu.
            w2.mu = base_mu
            cont = SamplerContinuation(w2, logits, history, bias)
            while not cont.done:
                cont.step_stage()
            final = cont.final_distribution()
            return final.detach().cpu().float().clone()

        theory_source = "filtered_distribution"
        xtc_mix = False
        xtc_p0: torch.Tensor | None = None
        xtc_p1: torch.Tensor | None = None
        if manual_id is not None:
            vocab = int(logits.numel())
            theory = torch.zeros(vocab, dtype=torch.float32)
            theory[int(manual_id)] = 1.0
            theory_source = "manual_next_id_one_hot"
            greedy_chosen = None
        elif effective_mode == "greedy":
            p_final = drain_distribution()
            greedy_chosen = int(torch.argmax(p_final))
            theory = torch.zeros_like(p_final)
            theory[greedy_chosen] = 1.0
            theory_source = "greedy_argmax_one_hot"
        elif xtc_scheduled:
            xtc_mix = True
            prob = float(work.cfg.get("xtc_probability", 0.0))
            xtc_p0 = drain_distribution({"xtc_probability": 0.0})
            xtc_p1 = drain_distribution({"xtc_probability": 1.0})
            theory = ((1.0 - prob) * xtc_p0.double() + prob * xtc_p1.double()).float()
            theory_source = (
                f"exact XTC mixture: (1 - p) * P(no xtc exclusion) + p * P(xtc exclusion), p={prob}; "
                "each branch recomputes the remaining chain with the frozen adaptive basis"
            )
            greedy_chosen = None
        else:
            theory = drain_distribution()
            theory_source = "deterministic final filtered distribution after the candidate chain (frozen adaptive basis)"
            greedy_chosen = None

        # Empirical trials. Keep one sequential generator stream from the basis state.
        # The only uniform draws in a chain are the optional XTC branch draw and the final CDF draw,
        # so sampling from the exact branch distributions with the same draw sequence matches the
        # full chain decision per trial while staying bounded and fast.
        live_gen = torch.Generator()
        live_gen.set_state(work.gen.get_state().clone())
        trial_seed_digest_before = rng_digest(live_gen)
        counts: dict[int, int] = {}
        trial_draws = 0
        adapt_frozen = bool(effective_mode == "mirostat")
        xtc_prob = float(work.cfg.get("xtc_probability", 0.0))
        if manual_id is not None:
            chosen_id = int(manual_id)
            counts[chosen_id] = trials_n
            if xtc_scheduled:
                for _ in range(trials_n):
                    torch.rand(1, generator=live_gen)
                trial_draws = trials_n
            else:
                trial_draws = 0
        elif effective_mode == "greedy":
            counts[int(greedy_chosen)] = trials_n
            trial_draws = 0
        elif xtc_mix and xtc_p0 is not None and xtc_p1 is not None:
            for _ in range(trials_n):
                u_xtc = float(torch.rand(1, generator=live_gen))
                branch = xtc_p1 if u_xtc < xtc_prob else xtc_p0
                u_final = float(torch.rand(1, generator=live_gen))
                chosen, _info = select_from_cdf(branch, u_final)
                counts[int(chosen)] = counts.get(int(chosen), 0) + 1
                trial_draws += 2
        else:
            # Deterministic final CDF; each trial consumes exactly one sequential uniform draw.
            for _ in range(trials_n):
                u = float(torch.rand(1, generator=live_gen))
                chosen, _info = select_from_cdf(theory, u)
                counts[int(chosen)] = counts.get(int(chosen), 0) + 1
                trial_draws += 1
        trial_seed_digest_after = rng_digest(live_gen)

        # Bounded display rows: union of theoretical top ids and observed top ids.
        sorted_ids = torch.argsort(theory, descending=True).tolist()
        theory_top = [int(i) for i in sorted_ids[:top_n]]
        observed_sorted = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        observed_top = [int(i) for i, _c in observed_sorted[:top_n]]
        row_ids: list[int] = []
        for tid in theory_top + observed_top:
            if tid not in row_ids:
                row_ids.append(int(tid))
        row_ids = row_ids[:MAX_TRIAL_TOP_IDS]
        rows = []
        selected_observed = 0
        selected_theory = 0.0
        for tid in row_ids:
            p = float(theory[tid].item())
            obs = int(counts.get(tid, 0))
            selected_observed += obs
            selected_theory += p
            row = _token_row(self.tok, tid)
            row.update({
                "id": int(tid),
                "text": row["text"] if row.get("text") is not None else f"#{tid}",
                "theoretical_prob": p,
                "theory_frequency": p,
                "expected_count": p * trials_n,
                "observed_count": obs,
                "empirical_prob": obs / float(trials_n),
                "empirical_frequency": obs / float(trials_n),
                "diff": obs / float(trials_n) - p,
                "abs_diff": abs(obs / float(trials_n) - p),
                "value_kind": "sampled empirical vs authoritative theoretical distribution",
            })
            rows.append(row)
        other_observed = int(trials_n - selected_observed)
        other_theory = max(0.0, 1.0 - selected_theory)
        other = {
            "id": None,
            "text": "(other tokens)",
            "label": "(other tokens)",
            "theoretical_prob": other_theory,
            "theory_frequency": other_theory,
            "expected_count": other_theory * trials_n,
            "observed_count": other_observed,
            "empirical_prob": other_observed / float(trials_n),
            "empirical_frequency": other_observed / float(trials_n),
            "diff": other_observed / float(trials_n) - other_theory,
            "abs_diff": abs(other_observed / float(trials_n) - other_theory),
            "value_kind": "aggregated remainder bucket",
        }
        max_abs_err = max([float(r["abs_diff"]) for r in rows] + [float(other["abs_diff"])])
        tv = 0.5 * sum(abs(float(r["empirical_prob"]) - float(r["theoretical_prob"])) for r in rows) + 0.5 * abs(other_observed / float(trials_n) - other_theory)
        live_after = rng_digest(self.s.sampler.gen)
        live_mu_after = float(self.s.sampler.mu)
        body = self._base_body(logits_ctx, control, workspace_summary, runtime)
        body.update({
            "action": "trials",
            "trials": {
                "requested": trials_n,
                "run": trials_n,
                "limit": MAX_TRIALS,
                "manual": bool(manual_id is not None),
                "manual_id": manual_id,
                "greedy": bool(effective_mode == "greedy" and manual_id is None),
                "greedy_chosen_id": greedy_chosen,
                "mode": effective_mode,
                "xtc_mixture": bool(xtc_mix),
                "adaptive_state_frozen": adapt_frozen,
                "adaptive_mu_frozen": base_mu if adapt_frozen else None,
                "theory_basis": theory_source,
                "theory_method": "exact deterministic chain distribution, exact XTC two-branch probability mixture, or one-hot for manual/greedy",
                "rows": rows,
                "other": other,
                "observed_total": int(sum(counts.values())),
                "empirical_kind": "sampled",
                "theoretical_kind": "derived",
                "max_abs_frequency_error": max_abs_err,
                "total_variation_distance": tv,
                "uniform_draws_consumed": int(trial_draws),
                "basis": basis,
                "seed": {
                    "configured": cfg.get("seed"),
                    "state_digest_before": trial_seed_digest_before,
                    "state_digest_after": trial_seed_digest_after,
                    "uniform_draws_total": int(trial_draws),
                },
                "live_rng": {
                    "state_digest_before": live_before,
                    "state_digest_after": live_after,
                    "live_rng_unchanged": bool(live_before == live_after),
                    "mu_before": live_mu_before,
                    "mu_after": live_mu_after,
                    "live_mu_unchanged": bool(live_mu_before == live_mu_after),
                },
                "labels": {
                    "empirical": "counts from bounded samples on a sequential cloned RNG stream using the same uniform-draw sequence (optional XTC branch draw then final CDF draw); no live randomness consumed",
                    "theoretical": theory_source,
                    "trial_budget": f"trials are bounded to 1..{MAX_TRIALS}; rows show top theoretical/observed ids plus an exact other bucket",
                },
            },
            "outcome": self._trace_outcome(int(rows[0]["id"]) if rows and rows[0].get("id") is not None else int(manual_id if manual_id is not None else greedy_chosen if greedy_chosen is not None else 0), cfg, logits_ctx),
            "read_only_preview": True,
            "isolated": True,
            "parent_untouched": True,
            "live_rng_unchanged": bool(live_before == live_after),
        })
        return body


# ------------------------------------------------------------------ workspaces
class SamplingWorkspaceIsolated:
    """Isolated virtual sampling chain workspace (never mutates the live parent)."""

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
        self.workspace_id = workspace_id or f"samplingws-{self.control_id}"
        self.state = SamplingState.from_live(session)
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> SamplingEngine:
        return SamplingEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": SAMPLING_SCHEMA,
            "version": SAMPLING_VERSION,
            "workspace_id": self.workspace_id,
            "mode": "control_isolated_virtual" if self.is_control else "v1_isolated_virtual",
            "branch_key": self.branch_key,
            "revision": int(self.revision),
            "seq": int(self.seq),
            "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries),
            "undo_count": len(self.undo_stack),
            "virtual_chain": self.state.summary(),
            "parent": {
                "kind": "control" if self.is_control else "v1_session",
                "control_id": self.control_id if self.is_control else None,
                "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
                "live_rng_digest": rng_digest(getattr(getattr(s, "sampler", None), "gen", None)),
                "live_mu": float(getattr(getattr(s, "sampler", None), "mu", 0.0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual sampling chain workspace: parameter/order/seed/next-id edits and previews affect only authoritative sampler previews on cloned RNG state; live control/session/sampler/RNG/weights/cache/output are never mutated",
                "rng": "preview and trials clone the live generator state (or a fresh seeded generator after a seed/mirostat_tau edit) and never consume live randomness",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
                "restore": "preview preserves the previous chain; Apply commits the candidate chain to this isolated workspace; Undo and Reset restore the previous/live chain",
            },
        }

    def resolve_live_candidate(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.engine.resolve_live_candidate(
            params, state=self.state, workspace_summary=self.summary(),
            control=control, runtime=runtime,
        )

    def inspect(self, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None, runtime: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = self.engine.inspect(params or {}, state=self.state, workspace_summary=self.summary(), control=control, runtime=runtime)
        out["workspace_revision"] = int(self.revision)
        if isinstance(out.get("bind"), dict):
            out["bind"]["workspace_revision"] = int(self.revision)
        return out

    def preview(
        self,
        op: str,
        params: Mapping[str, Any] | None,
        *,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        opn = str(op or "").strip().lower()
        if opn in ("inspect", "state"):
            out = self.inspect(params, control=control, runtime=runtime)
            if control is not None:
                out["control"] = copy.deepcopy(dict(control))
            return out
        if opn == "trials":
            body = self.engine.trials(params or {}, state=self.state, workspace_summary=self.summary(), control=control, runtime=runtime)
            body["workspace"] = self.summary()
            body["workspace_revision"] = int(self.revision)
            body["read_only_preview"] = True
            body["explicit_commit_required"] = True
            body["parent_untouched"] = True
            if isinstance(body.get("bind"), dict):
                body["bind"]["workspace_revision"] = int(self.revision)
            return body
        if opn in ("preview", "preview_edit", "edit"):
            body, _plan = self.engine.preview_edit(
                params, state=self.state, workspace_summary=self.summary(),
                control=control, runtime=runtime,
            )
            body["workspace"] = self.summary()
            body["workspace_revision"] = int(self.revision)
            body["read_only_preview"] = True
            body["explicit_commit_required"] = True
            body["parent_untouched"] = True
            if isinstance(body.get("bind"), dict):
                body["bind"]["workspace_revision"] = int(self.revision)
            return body
        if opn in ("undo", "reset"):
            raise _err("invalid_request", f"op {opn!r} is a workspace command, not a read-only preview", reason="unsupported_op")
        raise _err("invalid_request", f"unsupported sampling preview op {op!r}", reason="unsupported_op")

    def apply_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        command_id: str,
        control: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(),
            control=control, runtime=runtime,
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["state_before"].clone()
        new_state = plan["state_after"].clone()
        self.seq += 1
        entry_id = f"sampling-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = new_state
        entry = {
            "id": entry_id,
            "kind": edit.get("kind", "chain"),
            "label": edit.get("label"),
            "field": edit.get("field") or "chain",
            "changes": copy.deepcopy(edit.get("changes") or []),
            "change_count": int(edit.get("change_count", len(edit.get("changes") or []))),
            "edit": copy.deepcopy(edit),
            "virtual_override": True,
            "after_summary": self.state.summary(),
        }
        self.entries.append(entry)
        if len(self.entries) > MAX_EDIT_ENTRIES:
            self.entries = self.entries[-MAX_EDIT_ENTRIES:]
        self.undo_stack.append({
            "entry_id": entry_id,
            "kind": entry["kind"],
            "field": entry["field"],
            "changes": copy.deepcopy(entry["changes"]),
            "prev_state": prev_state,
            "edit": copy.deepcopy(edit),
        })
        if len(self.undo_stack) > MAX_EDIT_ENTRIES:
            self.undo_stack = self.undo_stack[-MAX_EDIT_ENTRIES:]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        out = copy.deepcopy(preview)
        out.update({
            "action": "apply_edit",
            "accepted": True,
            "committed": {
                "scope": "isolated_virtual",
                "field": entry["field"],
                "edit_id": entry_id,
                "changes": copy.deepcopy(edit.get("changes") or []),
                "edit": copy.deepcopy(edit),
                "parent_untouched": True,
                "virtual_override": True,
                "live_branch_mutated": False,
                "live_cache_mutated": False,
                "live_rng_mutated": False,
                "live_output_mutated": False,
                "previous_chain_restorable": True,
            },
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({
                "workspace_isolated": True,
                "workspace_revision": int(self.revision),
                "logits_source": (preview.get("logits") or {}).get("source"),
                "logits_digest": (preview.get("logits") or {}).get("digest"),
                "context_digest": (preview.get("logits") or {}).get("context_digest"),
            }),
            "parent_untouched": True,
            "isolated": True,
            "command": {"id": command_id},
        })
        return out

    def undo(self, *, command_id: str, control: Mapping[str, Any] | None = None, runtime: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated sampling workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": SAMPLING_SCHEMA, "version": SAMPLING_VERSION, "ok": True,
            "action": "undo", "accepted": True,
            "reverted": {
                "kind": rec.get("kind"), "field": rec.get("field"),
                "edit_id": eid, "restored": True,
                "restored_chain": self.state.summary(),
                "previous_chain_restored": True,
            },
            "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None, runtime: Mapping[str, Any] | None = None) -> dict[str, Any]:
        live_state = SamplingState.from_live(self.s)
        changed = bool(self.entries or self.undo_stack or _state_key(self.state) != _state_key(live_state))
        self.state = live_state
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": SAMPLING_SCHEMA, "version": SAMPLING_VERSION, "ok": True,
            "action": "reset", "accepted": True,
            "changed": bool(changed),
            "restored_chain": self.state.summary(),
            "previous_chain_restored": True,
            "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# -------------------------------------------------------------------- v1 manager
class SamplingManager:
    """v1 branch-scoped isolated sampling workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, SamplingWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> SamplingWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown sampling workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = SamplingWorkspaceIsolated(
                workspace_id=f"samplingws-v1-{key}", control_id=f"v1:{key}",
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
            eng = SamplingEngine(self.s, self.m, self.tok)
            return {
                "schema": SAMPLING_SCHEMA, "version": SAMPLING_VERSION, "ok": True,
                "workspace": ws.summary(),
                "bind": eng.bind({
                    "workspace_revision": int(ws.revision),
                    "live_rng_digest": rng_digest(self.s.sampler.gen),
                    "live_mu": float(self.s.sampler.mu),
                }),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "live_rng_digest": rng_digest(self.s.sampler.gen),
                "editable": ws.state.summary(),
                "labels": {"state": "read-only v1 branch sampling workspace state bound to returned session/cache/RNG revisions; edits are isolated and never mutate live v1 state"},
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
        op = str(body.get("op") or "inspect")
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for sampling workspace commands", reason="missing_command_id")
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
                    raise _err("command_conflict", "command_id was already used with a different sampling workspace request", status=409, reason="command_id_reused", command_id=command_id)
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
                raise _err("invalid_request", f"unknown sampling workspace command op {op!r}", reason="unknown_op")
            out["schema"] = SAMPLING_SCHEMA
            out["version"] = SAMPLING_VERSION
            out["ok"] = True
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["session_revision_after"] = int(self.s.revision)
            out["cache_version_after"] = int(self.s.cache.version)
            out["live_rng_digest_after"] = rng_digest(self.s.sampler.gen)
            out["command"] = {"id": command_id, "replayed": False}
            log[command_id] = (fp, copy.deepcopy(out))
            while len(log) > 256:
                log.popitem(last=False)
            return out
