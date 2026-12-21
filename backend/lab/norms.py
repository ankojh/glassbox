"""Ticket 12 · open every normalization and residual sum.

Everything authoritative happens in Python under the session lock:

* ``NormEngine.capture`` replays the current context through the real
  ``Model._forward_sequence`` (same forward path, hooks, session interventions,
  optional candidate weights/knobs/epsilon overrides and branch interventions)
  and captures the exact intermediate tensors at real operation boundaries.
* Arithmetic derivations, dtype/float64/sequential reductions, tolerance
  checks, angles, norm changes and next-projection links are derived from those
  captured tensors and labelled as derivations.
* Pre/mid/post/final paths are keyed by slot (and layer occurrence), so repeated
  layer slots stay distinct.  LayerNorm mean subtraction and bias are only
  exposed when the model declares LayerNorm support.
* Edits (gain, epsilon, branch multiplier, bypass) are planned on an isolated
  copy of the candidate state.  Control workspaces store virtual overrides and
  never mutate the live control/session/model; v1 workspaces apply reversible
  mutations with undo/reset.
"""
from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from .events import json_safe

NORM_SCHEMA = "glassbox.v2.norm"
NORM_VERSION = 1
PATHS = ("pre", "mid", "post", "final")
BRANCHES = ("attn", "mlp")
MAX_PER_COORD = 4096
MAX_TOP_ROWS = 5

_PATH_ALIASES = {
    "pre": "pre", "input": "pre", "input_norm": "pre", "resid_pre": "pre",
    "mid": "mid", "post_attention": "mid", "post_attention_norm": "mid", "resid_mid": "mid",
    "post": "post", "resid_post": "post",
    "final": "final", "final_norm": "final", "norm": "final",
}


class NormError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> NormError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return NormError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    import hashlib
    import json
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------ JSON helpers
def _jnum(v: Any) -> Any:
    """JSON-safe numeric value (finite float, or 'nan'/'inf'/'-inf' string)."""
    if isinstance(v, bool) or v is None:
        return v
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f


def _num_or_none(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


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


def _safe_list(v: torch.Tensor) -> list[Any]:
    return [_jnum(x) for x in v.detach().to("cpu").reshape(-1).tolist()]


def _tensor_dtype_name(t: torch.Tensor) -> str:
    s = str(t.dtype).replace("torch.", "")
    return s


def _field(raw: Any, name: str) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name)
    return getattr(raw, name, None)


def _finite_float(raw: Any, field_name: str, *, default: float | None = None, min_v: float | None = None, max_v: float | None = None) -> float:
    if raw is None:
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
        try:
            val = float(s)
        except Exception:
            raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field_name} must be finite (NaN/Infinity rejected)", reason="nonfinite_value", field=field_name)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{field_name}={val} must be >= {min_v}", reason="value_out_of_range", field=field_name, min=min_v, value=val)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{field_name}={val} must be <= {max_v}", reason="value_out_of_range", field=field_name, max=max_v, value=val)
    return float(val)


def _int_field(raw: Any, field_name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if raw is None:
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or not (s.lstrip("+-").isdigit()):
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(s)
    elif isinstance(raw, int):
        val = int(raw)
    elif isinstance(raw, float) and math.isfinite(raw) and float(raw).is_integer():
        val = int(raw)
    else:
        raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{field_name}={val} must be >= {min_v}", reason="value_out_of_range", field=field_name, min=min_v, value=val)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{field_name}={val} must be <= {max_v}", reason="value_out_of_range", field=field_name, max=max_v, value=val)
    return val


def _validate_epsilon(raw: Any, field_name: str = "epsilon", *, default: float | None = None, dtype: torch.dtype | None = None) -> float:
    eps = _finite_float(raw, field_name, default=default)
    if eps <= 0.0:
        raise _err("invalid_request", f"{field_name} must be > 0 (epsilon must be strictly positive)", reason="invalid_epsilon", field=field_name, epsilon=eps)
    if dtype is not None and dtype.is_floating_point:
        finfo = torch.finfo(dtype)
        if eps > float(finfo.max):
            raise _err("invalid_request", f"{field_name}={eps} overflows {dtype}", reason="invalid_epsilon", field=field_name, epsilon=eps)
        if float(torch.tensor(eps, dtype=dtype).item()) <= 0.0:
            raise _err("invalid_request", f"{field_name}={eps} underflows to 0 in {dtype}", reason="invalid_epsilon", field=field_name, epsilon=eps)
    return float(eps)


def _norm_path(raw: Any, *, default: str = "pre") -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if not isinstance(raw, str):
        raise _err("invalid_request", "path must be a string", reason="invalid_path")
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    path = _PATH_ALIASES.get(key)
    if path is None:
        raise _err("invalid_request", f"unknown path {raw!r}; expected one of {', '.join(PATHS)}", reason="invalid_path", path=raw)
    return path


def _norm_branch(raw: Any) -> str:
    if not isinstance(raw, str):
        raise _err("invalid_request", "branch must be 'attn' or 'mlp'", reason="invalid_branch")
    key = raw.strip().lower()
    if key in ("attn", "attention", "attn_out", "attention_branch"):
        return "attn"
    if key in ("mlp", "mlp_out", "ffn", "mlp_branch"):
        return "mlp"
    raise _err("invalid_request", f"unknown branch {raw!r}; expected attn or mlp", reason="invalid_branch", branch=raw)


# --------------------------------------------------------------- model helpers
def _norm_kind(model: Any) -> str:
    fn = getattr(model, "norm_kind", None)
    if callable(fn):
        try:
            return "layernorm" if str(fn()).lower() in ("layernorm", "layer_norm", "ln") else "rmsnorm"
        except Exception:
            pass
    cfg = getattr(model, "cfg", {}) or {}
    for key in ("norm_type", "normalization", "layernorm_type", "layer_norm_type"):
        v = cfg.get(key)
        if isinstance(v, str) and v.strip().lower().replace("-", "_") in ("layernorm", "layer_norm", "ln"):
            return "layernorm"
    if bool(cfg.get("layer_norm", False)) or bool(cfg.get("use_layernorm", False)):
        return "layernorm"
    W = getattr(model, "W", {}) or {}
    if any(str(k) == "model.norm.bias" or str(k).endswith("layernorm.bias") for k in W):
        return "layernorm"
    return "rmsnorm"


def _layer_norm_bias(model: Any, weights: Mapping[str, torch.Tensor], layer: int | None, part: str) -> torch.Tensor | None:
    if _norm_kind(model) != "layernorm":
        return None
    fn = getattr(model, "norm_bias", None)
    if callable(fn):
        try:
            b = fn(layer, part, weights)
            if b is not None:
                return b.detach().float()
        except Exception:
            pass
    key = f"model.{part}.bias" if layer is None else f"model.layers.{int(layer)}.{part}.bias"
    b = weights.get(key)
    return b.detach().float() if b is not None else None


def _gain_key(model: Any, layer: int | None, part: str) -> str:
    fn = getattr(model, "norm_gain_key", None)
    if callable(fn):
        try:
            return str(fn(layer, part))
        except Exception:
            pass
    if layer is None:
        return "model.norm.weight"
    if part == "input_layernorm":
        return f"model.layers.{int(layer)}.input_layernorm.weight"
    if part == "post_attention_layernorm":
        return f"model.layers.{int(layer)}.post_attention_layernorm.weight"
    return f"model.layers.{int(layer)}.{part}.weight"


def _proj_key(model: Any, layer: int, op: str) -> str | None:
    fn = getattr(model, "projection_weight_key", None)
    if callable(fn):
        try:
            return fn(layer, op)
        except Exception:
            pass
    return {
        "q_proj": f"model.layers.{int(layer)}.self_attn.q_proj.weight",
        "k_proj": f"model.layers.{int(layer)}.self_attn.k_proj.weight",
        "v_proj": f"model.layers.{int(layer)}.self_attn.v_proj.weight",
        "gate_proj": f"model.layers.{int(layer)}.mlp.gate_proj.weight",
        "up_proj": f"model.layers.{int(layer)}.mlp.up_proj.weight",
        "down_proj": f"model.layers.{int(layer)}.mlp.down_proj.weight",
    }.get(op)


def _order_for(model: Any, knobs: Mapping[str, Any]) -> list[int]:
    plan_fn = getattr(model, "graph_plan", None)
    if callable(plan_fn):
        try:
            plan = list(plan_fn(knobs))
            active_fn = getattr(model, "graph_active", None)
            if plan or (callable(active_fn) and active_fn(knobs)):
                return [int(p["source"]) for p in plan]
        except Exception:
            pass
    raw = knobs.get("layer_order")
    if raw is None:
        return list(range(int(model.L)))
    return [int(i) for i in raw]


def _slot_table(model: Any, knobs: Mapping[str, Any]) -> list[dict[str, Any]]:
    order = _order_for(model, knobs)
    seen: dict[int, int] = {}
    out: list[dict[str, Any]] = []
    for slot, li in enumerate(order):
        occ = seen.get(int(li), 0)
        seen[int(li)] = occ + 1
        out.append({"slot": int(slot), "layer": int(li), "occurrence": int(occ), "order_len": int(len(order))})
    return out


def _validate_slot(slots: Sequence[Mapping[str, Any]], raw: Any, *, default: int | None = None, required: bool = True) -> int:
    if raw is None:
        if not required:
            return -1
        raw = default
    if raw is None:
        raise _err("invalid_request", "slot is required", reason="missing_parameter", field="slot")
    slot = _int_field(raw, "slot", min_v=0)
    if not slots:
        raise _err("invalid_request", "model has no layer slots (layer_order is empty)", reason="no_layer_slots")
    if slot >= len(slots):
        raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
    return slot


def _path_geom(model: Any, knobs: Mapping[str, Any], slots: Sequence[Mapping[str, Any]], path: str, slot: int) -> dict[str, Any]:
    """Resolve a residual/norm path for one slot, including consumer norm for post."""
    order = [int(s["layer"]) for s in slots]
    n = len(slots)
    gate_supported = bool(getattr(model, "supports_gate", True))
    if path == "final":
        return {
            "path": "final", "slot": -1, "layer": -1, "occurrence": 0,
            "op": "final_norm", "norm_owner": "final",
            "gain_key": _gain_key(model, None, "norm"),
            "bias_part": ("norm", None),
            "enabled": bool(knobs.get("final_norm", True)),
            "eps_key": "final",
            "next_projections": [{"op": "logits", "weight_key": None, "kind": "unembedding"}],
            "consumer": None,
        }
    if not slots:
        raise _err("invalid_request", "model has no layer slots", reason="no_layer_slots")
    if slot < 0 or slot >= n:
        raise _err("invalid_request", f"slot {slot} is outside [0, {n})", reason="slot_out_of_range", slot=slot, slots=n)
    li = int(order[slot])
    occ = int(slots[slot]["occurrence"])
    if path == "pre":
        return {
            "path": "pre", "slot": slot, "layer": li, "occurrence": occ,
            "op": "input_norm", "norm_owner": "pre",
            "gain_key": _gain_key(model, li, "input_layernorm"),
            "bias_part": ("input_layernorm", li),
            "enabled": bool(knobs.get("layer_norms", True)),
            "eps_key": f"pre:{slot}",
            "next_projections": [
                {"op": "q_proj", "weight_key": _proj_key(model, li, "q_proj"), "kind": "linear"},
                {"op": "k_proj", "weight_key": _proj_key(model, li, "k_proj"), "kind": "linear"},
                {"op": "v_proj", "weight_key": _proj_key(model, li, "v_proj"), "kind": "linear"},
            ],
            "consumer": None,
        }
    if path == "mid":
        nxt = []
        if gate_supported:
            nxt.append({"op": "gate_proj", "weight_key": _proj_key(model, li, "gate_proj"), "kind": "linear"})
        nxt.append({"op": "up_proj", "weight_key": _proj_key(model, li, "up_proj"), "kind": "linear"})
        return {
            "path": "mid", "slot": slot, "layer": li, "occurrence": occ,
            "op": "post_attention_norm", "norm_owner": "mid",
            "gain_key": _gain_key(model, li, "post_attention_layernorm"),
            "bias_part": ("post_attention_layernorm", li),
            "enabled": bool(knobs.get("layer_norms", True)),
            "eps_key": f"mid:{slot}",
            "next_projections": nxt,
            "consumer": None,
        }
    # post residual path: the norm that reads resid_post is the next slot's pre norm,
    # or the final norm for the last slot.
    if slot + 1 < n:
        nli = int(order[slot + 1])
        nocc = int(slots[slot + 1]["occurrence"])
        return {
            "path": "post", "slot": slot, "layer": li, "occurrence": occ,
            "op": "input_norm", "norm_owner": "next_pre",
            "gain_key": _gain_key(model, nli, "input_layernorm"),
            "bias_part": ("input_layernorm", nli),
            "enabled": bool(knobs.get("layer_norms", True)),
            "eps_key": f"pre:{slot + 1}",
            "next_projections": [
                {"op": "q_proj", "weight_key": _proj_key(model, nli, "q_proj"), "kind": "linear"},
                {"op": "k_proj", "weight_key": _proj_key(model, nli, "k_proj"), "kind": "linear"},
                {"op": "v_proj", "weight_key": _proj_key(model, nli, "v_proj"), "kind": "linear"},
            ],
            "consumer": {"path": "pre", "slot": slot + 1, "layer": nli, "occurrence": nocc, "op": "input_norm"},
        }
    return {
        "path": "post", "slot": slot, "layer": li, "occurrence": occ,
        "op": "final_norm", "norm_owner": "final_after_post",
        "gain_key": _gain_key(model, None, "norm"),
        "bias_part": ("norm", None),
        "enabled": bool(knobs.get("final_norm", True)),
        "eps_key": "final",
        "next_projections": [{"op": "logits", "weight_key": None, "kind": "unembedding"}],
        "consumer": {"path": "final", "slot": -1, "layer": -1, "occurrence": 0, "op": "final_norm"},
    }


def _eps_for_capture(model: Any, knobs: Mapping[str, Any], capture_overrides: Mapping[str, Any] | None, phase: str, slot: int, layer: int) -> tuple[float, str]:
    eps_ov: dict[str, Any] = dict(getattr(model, "norm_eps_overrides", {}) or {})
    if capture_overrides:
        eps_ov.update({str(k): v for k, v in dict(capture_overrides).items()})
    for key in (f"{phase}:{slot}", f"{phase}:{layer}", phase):
        if key in eps_ov and eps_ov[key] is not None:
            return float(eps_ov[key]), f"override:{key}"
    return float(knobs.get("rms_eps", 1e-5)), "knob:rms_eps"


# ------------------------------------------------------------- vector helpers
def vec_summary(v: torch.Tensor | None) -> dict[str, Any]:
    if v is None:
        return {"numel": 0, "l2_norm": None, "rms": None, "max_abs": None, "all_finite": False, "zero_norm": False, "finite": False, "source": "unavailable"}
    x = v.detach().to("cpu")
    if x.ndim != 1:
        x = x.reshape(-1)
    n = int(x.numel())
    if n == 0:
        return {"numel": 0, "l2_norm": 0.0, "rms": 0.0, "max_abs": 0.0, "all_finite": True, "zero_norm": True, "finite": True}
    xf = x.to(torch.float64)
    finite = torch.isfinite(xf)
    nf = int((~finite).sum().item())
    if nf:
        safe = torch.where(finite, xf, torch.zeros_like(xf))
        l2 = float(torch.sqrt((safe * safe).sum()).item())
        rms = float(torch.sqrt((safe * safe).mean()).item())
        max_abs = float(safe.abs().max().item())
        return {
            "numel": n, "l2_norm": l2, "rms": rms, "max_abs": max_abs,
            "all_finite": False, "finite": False, "nonfinite_count": nf, "zero_norm": bool(l2 == 0.0 and nf == 0),
        }
    l2 = float(torch.sqrt((xf * xf).sum()).item())
    rms = float(torch.sqrt((xf * xf).mean()).item())
    max_abs = float(xf.abs().max().item())
    return {
        "numel": n, "l2_norm": l2, "rms": rms, "max_abs": max_abs,
        "all_finite": True, "finite": True, "zero_norm": bool(l2 == 0.0),
    }


def coordinate_ribbon(v: torch.Tensor, blocks: int = 48) -> dict[str, Any]:
    x = v.detach().to("cpu").to(torch.float64).reshape(-1)
    n = int(x.numel())
    if n == 0:
        return {"blocks": 0, "numel": 0, "values": []}
    b = max(1, min(int(blocks), n))
    edges = [int(round(i * n / b)) for i in range(b + 1)]
    vals = []
    for i in range(b):
        a, c = edges[i], max(edges[i + 1], edges[i] + 1)
        seg = x[a:c]
        if seg.numel() == 0:
            continue
        finite = torch.isfinite(seg)
        safe = torch.where(finite, seg, torch.zeros_like(seg))
        vals.append({
            "block": len(vals), "start": int(a), "end": int(c),
            "mean": float(safe.mean().item()), "abs_max": float(safe.abs().max().item()),
            "nonfinite": int((~finite).sum().item()),
        })
    return {"blocks": len(vals), "numel": n, "values": vals}


def angle_between(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Float64 cosine/angle; undefined/zero norms and nonfinite vectors are guarded."""
    x = a.detach().to("cpu").to(torch.float64).reshape(-1)
    y = b.detach().to("cpu").to(torch.float64).reshape(-1)
    if x.numel() != y.numel() or x.numel() == 0:
        return {"defined": False, "reason": "shape_mismatch", "cosine": None, "angle_rad": None, "angle_deg": None, "dot": None, "note": "angle undefined: vectors have different or empty shape"}
    fx = bool(torch.isfinite(x).all().item())
    fy = bool(torch.isfinite(y).all().item())
    if not fx or not fy:
        both_zero = (fx and float(torch.linalg.vector_norm(x).item()) == 0.0) or (fy and float(torch.linalg.vector_norm(y).item()) == 0.0)
        reason = "zero_norm" if both_zero else "nonfinite_vector"
        return {"defined": False, "reason": reason, "cosine": None, "angle_rad": None, "angle_deg": None, "dot": None,
                "note": "angle undefined: zero-norm or nonfinite residual/branch vector"}
    nx = float(torch.linalg.vector_norm(x).item())
    ny = float(torch.linalg.vector_norm(y).item())
    dot = float(torch.dot(x, y).item())
    if nx == 0.0 or ny == 0.0:
        zero_parts = []
        if nx == 0.0:
            zero_parts.append("residual")
        if ny == 0.0:
            zero_parts.append("branch")
        return {
            "defined": False, "reason": "zero_norm", "cosine": None, "angle_rad": None, "angle_deg": None,
            "dot": dot, "norm_a": nx, "norm_b": ny, "zero_norm": {"a": nx == 0.0, "b": ny == 0.0},
            "note": f"angle undefined: zero-norm {' and '.join(zero_parts)} vector",
        }
    cos = max(-1.0, min(1.0, dot / (nx * ny)))
    ang = math.acos(cos)
    return {
        "defined": True, "reason": None, "cosine": cos, "angle_rad": ang, "angle_deg": math.degrees(ang),
        "dot": dot, "norm_a": nx, "norm_b": ny, "zero_norm": {"a": False, "b": False},
        "note": "derived float64 cosine/angle from captured residual and branch vectors",
    }


def _delta_summary(after: torch.Tensor, before: torch.Tensor) -> dict[str, Any]:
    a = after.detach().to("cpu").to(torch.float64)
    b = before.detach().to("cpu").to(torch.float64)
    if tuple(a.shape) != tuple(b.shape):
        return {"comparable": False, "reason": "shape_mismatch"}
    d = a - b
    finite = torch.isfinite(d)
    safe = torch.where(finite, d, torch.zeros_like(d))
    return {
        "comparable": True, "changed": bool((~(a == b)).any().item()),
        "changed_count": int((~(a == b)).sum().item()),
        "numel": int(a.numel()),
        "l2_delta": float(torch.sqrt((safe * safe).sum()).item()),
        "max_abs_delta": float(safe.abs().max().item()) if safe.numel() else 0.0,
        "mean_delta": float(safe.mean().item()) if safe.numel() else 0.0,
        "finite_delta_count": int(finite.sum().item()),
        "labels": {"delta": "after - before in float64; nonfinite pairs are not subtracted"},
    }


# ------------------------------------------------------------------- state model
@dataclass
class NormState:
    gain_weights: dict[str, torch.Tensor] = field(default_factory=dict)
    knobs: dict[str, Any] = field(default_factory=dict)
    eps_overrides: dict[str, float] = field(default_factory=dict)
    branches: dict[str, dict[str, Any]] = field(default_factory=dict)

    def clone(self) -> "NormState":
        return NormState(
            gain_weights={str(k): v.detach().to("cpu").float().clone() for k, v in self.gain_weights.items()},
            knobs=copy.deepcopy(self.knobs),
            eps_overrides=copy.deepcopy(self.eps_overrides),
            branches=copy.deepcopy(self.branches),
        )

    def extra_ivs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for raw_key, st in sorted(self.branches.items()):
            try:
                slot_s, branch = str(raw_key).split(":", 1)
                slot = int(slot_s)
            except Exception:
                continue
            scale = float(st.get("mult", 1.0))
            bypass = bool(st.get("bypass", False))
            out.append({
                "type": "branch", "branch": branch, "slot": int(slot),
                "scale": scale, "factor": scale, "bypass": bypass,
                "source": "isolated_norm_workspace",
            })
        return out

    def is_empty(self) -> bool:
        return not self.gain_weights and not self.knobs and not self.eps_overrides and not self.branches

    def summary(self) -> dict[str, Any]:
        return {
            "gain_weights": {str(k): _safe_list(v) for k, v in sorted(self.gain_weights.items())},
            "knobs": copy.deepcopy(self.knobs),
            "eps_overrides": copy.deepcopy(self.eps_overrides),
            "branches": copy.deepcopy(self.branches),
        }


# ------------------------------------------------------------------- capture
_CAPTURE_OPS = {
    "embed", "input_norm", "post_attention_norm", "final_norm",
    "resid_pre", "attn_out", "attn_add", "resid_mid",
    "mlp_out", "mlp_add", "resid_post", "final",
    "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
}


def _context_tensors(session: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    ctx = list(getattr(session, "ctx", []) or [])
    if not ctx:
        return None
    ids = torch.tensor([[int(t["id"]) for t in ctx]], dtype=torch.long)
    pos = torch.tensor([float(session.eff_pos(i)) for i in range(len(ctx))], dtype=torch.float32)
    kvis = torch.tensor([not bool(t.get("hidden")) for t in ctx], dtype=torch.bool)
    return ids, pos, kvis


def capture_forward(
    session: Any,
    model: Any,
    *,
    weights_override: Mapping[str, torch.Tensor] | None = None,
    knobs_override: Mapping[str, Any] | None = None,
    norm_eps_overrides: Mapping[str, float] | None = None,
    extra_ivs: Sequence[Mapping[str, Any]] | None = None,
    capture_ops: Any = None,
    input_edit: Any = None,
    edit_hook: Any = None,
    positions_override: Any = None,
    logits_mode: str = "last",
    key_visible_override: Any = None,
    capture_slots: Any = None,
    edit_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one authoritative forward capture over the session context.

    Optional ``capture_ops`` extends the captured operation set (reused by the
    matrix-product/QKV and position inspectors), ``input_edit`` and
    ``edit_hook`` are isolated counterfactual hooks evaluated inside the real
    forward pass, ``positions_override`` replaces the effective position tensor
    for an isolated candidate without mutating the session, and
    ``logits_mode='all'`` captures every token's logits for unembedding reuse.
    Defaults preserve the norm inspector's original behaviour exactly.
    """
    tensors = _context_tensors(session)
    if tensors is None:
        raise _err("invalid_request", "context is empty; apply a prompt before inspecting norms", reason="empty_context")
    ids, pos, kvis = tensors
    if positions_override is not None:
        if isinstance(positions_override, torch.Tensor):
            po = positions_override.detach().to("cpu").float().reshape(-1)
        else:
            try:
                po = torch.tensor([float(v) for v in positions_override], dtype=torch.float32)
            except Exception:
                raise _err("invalid_request", "positions_override must be a sequence of finite numbers", reason="invalid_positions_override")
        if int(po.numel()) != int(pos.numel()):
            raise _err(
                "invalid_request",
                f"positions_override length {int(po.numel())} does not match context length {int(pos.numel())}",
                reason="positions_override_length",
            )
        if not bool(torch.isfinite(po).all().item()):
            raise _err("invalid_request", "positions_override contains a nonfinite position", reason="nonfinite_position")
        pos = po
    if key_visible_override is not None:
        if isinstance(key_visible_override, torch.Tensor):
            kv_override = key_visible_override.detach().to("cpu").to(torch.bool).reshape(-1)
        else:
            try:
                kv_override = torch.tensor([bool(v) for v in key_visible_override], dtype=torch.bool)
            except Exception:
                raise _err("invalid_request", "key_visible_override must be a sequence of booleans", reason="invalid_key_visible_override")
        if int(kv_override.numel()) != int(kvis.numel()):
            raise _err(
                "invalid_request",
                f"key_visible_override length {int(kv_override.numel())} does not match context length {int(kvis.numel())}",
                reason="key_visible_override_length",
            )
        kvis = kv_override
    Tn = len(session.ctx)
    W = {**model.W, **{str(k): v for k, v in (weights_override or {}).items()}} if weights_override else model.W
    kn = dict(model.knobs)
    if knobs_override:
        kn.update(knobs_override)
    ivs = [dict(iv) for iv in getattr(session, "interventions", [])] + [copy.deepcopy(dict(iv)) for iv in (extra_ivs or [])]
    hook = session.make_hook(range(Tn), list(range(Tn)), ivs=ivs)
    captured: dict[tuple[str, int], torch.Tensor] = {}
    layouts: dict[tuple[str, int], dict[str, Any]] = {}
    ops = set(_CAPTURE_OPS) if capture_ops is None else set(str(o) for o in capture_ops)
    cap_slots = None if capture_slots is None else {int(x) for x in capture_slots}
    if edit_context is not None:
        edit_context["tensors"] = captured
        edit_context["layouts"] = layouts

    def observer(info: Mapping[str, Any], tensor: torch.Tensor):
        if edit_hook is not None:
            result = edit_hook(info, tensor)
            if isinstance(result, tuple) and len(result) == 2:
                tensor, _meta = result
            elif result is not None:
                tensor = result
        if str(info.get("timing") or "") != "after":
            return tensor
        op = str(info.get("operation") or "")
        if op not in ops:
            return tensor
        slot = int(info.get("slot", -1))
        if cap_slots is not None and slot not in cap_slots:
            return tensor
        try:
            t = tensor.detach().to("cpu")
            layouts[(op, slot)] = {
                "shape": [int(n) for n in t.shape],
                "strides": [int(s) for s in t.stride()],
                "storage_offset": int(t.storage_offset()),
                "is_contiguous": bool(t.is_contiguous()),
                "dtype": _tensor_dtype_name(tensor),
                "axes": list(info.get("axes") or []),
            }
            t = t.clone()
            if t.dim() >= 2 and int(t.shape[0]) == 1:
                t = t[0]
            captured[(op, slot)] = t
        except Exception:
            pass
        return tensor

    with torch.no_grad():
        out = model.forward(
            ids, pos, key_visible=kvis, hook=hook, logits=logits_mode,
            weights=W if weights_override else None,
            knobs=kn,
            norm_eps_overrides=dict(norm_eps_overrides) if norm_eps_overrides is not None else None,
            value_edit=observer,
            input_edit=input_edit,
        )
    logits = None
    if out.logits is not None:
        if out.logits.dim() >= 3:
            logits = out.logits[0, -1].detach().float().clone()
        else:
            logits = out.logits.reshape(-1, out.logits.shape[-1])[-1].detach().float().clone()
    return {
        "tensors": captured,
        "layouts": layouts,
        "out": out,
        "logits": logits,
        "weights": W,
        "knobs": kn,
        "norm_eps_overrides": norm_eps_overrides,
        "norm_kind": _norm_kind(model),
        "slots": _slot_table(model, kn),
        "context_len": Tn,
        "context_uids": [int(t.get("uid", -1)) for t in session.ctx],
        "dtype": torch.float32,
        "capture_ops": sorted(ops),
    }


# --------------------------------------------------------------- path building
def _tensor(cap: Mapping[str, Any], op: str, slot: int) -> torch.Tensor | None:
    return (cap.get("tensors") or {}).get((op, int(slot)))


def _resolve_path_inputs(cap: Mapping[str, Any], model: Any, slots: Sequence[Mapping[str, Any]], path: str, slot: int) -> dict[str, Any]:
    knobs = cap["knobs"]
    geom = _path_geom(model, knobs, slots, path, slot)
    T = int(cap["context_len"])
    d = int(model.d)
    weights = cap["weights"]
    kind = str(cap.get("norm_kind") or _norm_kind(model))
    branch = None
    if path == "pre":
        residual = _tensor(cap, "resid_pre", slot)
        inp = residual
        out = _tensor(cap, "input_norm", slot) if geom["enabled"] else inp
        actual_add = None
    elif path == "mid":
        residual = _tensor(cap, "resid_pre", slot)
        branch = _tensor(cap, "attn_out", slot)
        inp = _tensor(cap, "resid_mid", slot)
        actual_add = inp
        out = _tensor(cap, "post_attention_norm", slot) if geom["enabled"] else inp
    elif path == "post":
        residual = _tensor(cap, "resid_mid", slot)
        branch = _tensor(cap, "mlp_out", slot)
        inp = _tensor(cap, "resid_post", slot)
        actual_add = inp
        out = None  # consumer resolved below
    else:  # final
        residual = _tensor(cap, "resid_post", len(slots) - 1) if slots else _tensor(cap, "embed", -1)
        branch = None
        inp = residual
        actual_add = None
        out = _tensor(cap, "final_norm", -1) if geom["enabled"] else inp
    if inp is None:
        raise _err("failed", f"capture missing input tensor for path {path} slot {slot}", status=500, reason="capture_missing_input")
    # post path consumer normalization: next slot pre norm or final norm.
    consumer_geom = geom.get("consumer")
    consumer_input_matches = True
    if path == "post":
        if geom["norm_owner"] == "final_after_post":
            consumer_in = _tensor(cap, "resid_post", slot)
            out = _tensor(cap, "final_norm", -1) if geom["enabled"] else consumer_in
            inp = consumer_in
        else:
            nslot = int(consumer_geom["slot"])
            next_pre = _tensor(cap, "resid_pre", nslot)
            actual_post = _tensor(cap, "resid_post", slot)
            consumer_input_matches = bool(next_pre is not None and actual_post is not None and torch.equal(next_pre, actual_post))
            inp = next_pre if next_pre is not None else actual_post
            out = _tensor(cap, "input_norm", nslot) if geom["enabled"] else inp
        if out is None and inp is not None and not geom["enabled"]:
            out = inp
    if out is None:
        out = inp
    gain = weights.get(geom["gain_key"])
    if gain is not None:
        gain = gain.detach().float().reshape(-1)
    bias = None
    bias_key = None
    if kind == "layernorm":
        part, blayer = geom["bias_part"]
        bias = _layer_norm_bias(model, weights, blayer, part)
        kb = getattr(model, "norm_bias_key", None)
        if callable(kb):
            try:
                bias_key = str(kb(blayer, part))
            except Exception:
                bias_key = None
        if bias_key is None:
            bias_key = f"model.{part}.bias" if blayer is None else f"model.layers.{int(blayer)}.{part}.bias"
    return {
        "geom": geom,
        "input": inp,
        "residual": residual,
        "branch": branch,
        "actual_add": actual_add,
        "normalized_actual": out,
        "gain": gain,
        "bias": bias,
        "bias_key": bias_key,
        "gain_key": geom["gain_key"],
        "kind": kind,
        "consumer_input_matches": consumer_input_matches,
    }


def _norm_formula(x: torch.Tensor, gain: torch.Tensor | None, bias: torch.Tensor | None, eps: float, kind: str) -> dict[str, Any]:
    """Vector arithmetic in the captured dtype; mirrors Model.norm_forward exactly."""
    dtype = x.dtype
    eps_t = torch.tensor(float(eps), dtype=dtype)
    if kind == "layernorm":
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        squares = centered.pow(2)
        mean_square = squares.mean(-1, keepdim=True)
        inv = torch.rsqrt(mean_square + eps_t)
        y = centered * inv
        if gain is not None:
            y = y * gain.to(dtype=dtype)
        if bias is not None:
            y = y + bias.to(dtype=dtype)
        return {
            "mean": mean, "centered": centered, "squares": squares,
            "sum_squares": squares.sum(-1, keepdim=True), "mean_square": mean_square,
            "inv_root": inv, "normalized": y,
        }
    squares = x.pow(2)
    mean_square = squares.mean(-1, keepdim=True)
    inv = torch.rsqrt(mean_square + eps_t)
    y = x * inv
    if gain is not None:
        y = y * gain.to(dtype=dtype)
    return {
        "squares": squares, "sum_squares": squares.sum(-1, keepdim=True),
        "mean_square": mean_square, "inv_root": inv, "normalized": y,
    }


def _sequential_sum(values: torch.Tensor, dtype: torch.dtype) -> float:
    flat = values.detach().to("cpu").to(dtype).reshape(-1)
    if flat.numel() == 0:
        return 0.0
    if dtype == torch.float32:
        try:
            import numpy as np
            acc = np.float32(0.0)
            for v in flat.tolist():
                acc = np.float32(acc + np.float32(v))
            return float(acc)
        except Exception:
            pass
    acc = torch.zeros((), dtype=dtype)
    for v in flat:
        acc = acc + v
    return float(acc.item())


def _sequential_sum_f64(values: torch.Tensor) -> float:
    flat = values.detach().to("cpu").to(torch.float64).reshape(-1)
    acc = 0.0
    for v in flat.tolist():
        acc = float(acc + float(v))
    return acc


def _precision_tolerance(dtype: torch.dtype, count: int) -> dict[str, Any]:
    try:
        finfo = torch.finfo(dtype)
        eps = float(finfo.eps)
        tiny = float(finfo.tiny)
    except Exception:
        eps = float(torch.finfo(torch.float32).eps)
        tiny = float(torch.finfo(torch.float32).tiny)
    rtol = 8.0 * eps * max(1.0, math.sqrt(float(max(1, count))))
    atol = 8.0 * tiny * max(1.0, float(max(1, count)))
    return {
        "dtype": _tensor_dtype_name(torch.empty((), dtype=dtype)),
        "reduction_count": int(count),
        "dtype_eps": eps,
        "rtol": rtol, "atol": atol,
        "formula": "atol + rtol * |actual| with rtol = 8*dtype_eps*sqrt(reduction_count)",
        "note": "tolerance reflects dtype rounding across the reduction; large overflow values are labelled explicitly",
    }


def _accumulation_block(x: torch.Tensor, squares: torch.Tensor, sum_dtype: torch.Tensor, mean_sq_dtype: torch.Tensor, eps: float, dtype: torch.dtype) -> dict[str, Any]:
    n = int(x.numel())
    sum64 = float(squares.detach().to(torch.float64).sum().item())
    mean64 = sum64 / max(1, n)
    seq_dtype = _sequential_sum(squares, dtype)
    seq_f64 = _sequential_sum_f64(squares)
    sum_d = _jnum(sum_dtype.reshape(-1)[0].item())
    mean_d = _jnum(mean_sq_dtype.reshape(-1)[0].item())
    inv_d = _jnum(torch.rsqrt(mean_sq_dtype.reshape(-1)[0] + torch.tensor(float(eps), dtype=dtype)).item())
    inv64 = float(1.0 / math.sqrt(mean64 + float(eps))) if (mean64 + float(eps)) > 0 else None
    chunk_size = max(1, int(math.ceil(n / 36.0)))
    chunks = []
    for start in range(0, min(n, MAX_PER_COORD), chunk_size):
        stop = min(n, start + chunk_size)
        seg = squares.reshape(-1)[start:stop]
        seg_d = seg.detach().to(dtype)
        s_d = float(seg_d.sum().item())
        s64 = float(seg.detach().to(torch.float64).sum().item())
        chunks.append({
            "start": int(start), "stop": int(stop), "count": int(stop - start),
            "partial_sum_dtype": _jnum(s_d), "partial_sum_float64": _jnum(s64),
            "nonfinite": bool(not math.isfinite(s_d)),
        })
    def diff(a: float, b: float) -> dict[str, Any]:
        if not (math.isfinite(a) and math.isfinite(b)):
            return {"available": False, "reason": "nonfinite", "value": None}
        return {"available": True, "value": float(a - b), "abs": float(abs(a - b))}
    return {
        "sequential_dtype": {"value": _jnum(seq_dtype), "dtype": _tensor_dtype_name(torch.empty((), dtype=dtype)), "nonfinite": bool(not math.isfinite(seq_dtype))},
        "dtype_reduction": {"value": sum_d, "mean_square": mean_d, "nonfinite": bool(isinstance(sum_d, str)), "source": "torch sum/mean in captured dtype (model reduction path)"},
        "float64_reference": {"value": _jnum(sum64), "mean_square": _jnum(mean64), "inverse_root": _jnum(inv64), "nonfinite": bool(not math.isfinite(sum64))},
        "sequential_float64": {"value": _jnum(seq_f64), "nonfinite": bool(not math.isfinite(seq_f64))},
        "differences": {
            "sequential_minus_float64": diff(seq_dtype, seq_f64),
            "dtype_reduction_minus_float64": diff(float(sum_dtype.reshape(-1)[0].item()), sum64),
            "sequential_minus_dtype_reduction": diff(seq_dtype, float(sum_dtype.reshape(-1)[0].item())),
            "mean_square_dtype_minus_float64": diff(float(mean_sq_dtype.reshape(-1)[0].item()), mean64),
            "inverse_root_dtype_minus_float64": diff(float(torch.rsqrt(mean_sq_dtype.reshape(-1)[0] + torch.tensor(float(eps), dtype=dtype)).item()), inv64) if inv64 is not None else {"available": False, "reason": "nonfinite"},
        },
        "chunks": chunks,
        "chunk_size": int(chunk_size),
        "labels": {
            "sequential_dtype": "derived left-to-right accumulation in captured dtype (different summation order from torch reduction)",
            "dtype_reduction": "captured-dtype sum/mean used by the authoritative forward",
            "float64_reference": "derived float64 reference over the same captured squares",
            "chunks": "derived partial sums per contiguous coordinate chunk",
        },
    }


def _path_residual_terms(cap: Mapping[str, Any], rp: Mapping[str, Any], token: int, path: str) -> dict[str, Any]:
    residual = rp["residual"]
    branch = rp["branch"]
    actual = rp["actual_add"]
    if residual is None:
        return {"additive": False, "available": False, "reason": "missing_residual"}
    res_t = residual[token]
    if path in ("mid", "post"):
        br_t = branch[token] if branch is not None else None
        derived = res_t + br_t if br_t is not None else None
        act_t = actual[token] if actual is not None else derived
        angle = angle_between(res_t, br_t) if br_t is not None else {"defined": False, "reason": "no_branch", "cosine": None, "angle_rad": None, "angle_deg": None, "note": "no additive branch on this path"}
        derived_summary = vec_summary(derived)
        actual_summary = vec_summary(act_t)
        rounding = _delta_summary(act_t, derived) if derived is not None else None
        before_norm = vec_summary(res_t)["l2_norm"]
        sum_norm = actual_summary["l2_norm"]
        delta_norm = (float(sum_norm - before_norm) if (before_norm is not None and sum_norm is not None) else None)
        ratio = (float(sum_norm / before_norm) if (before_norm not in (None, 0.0) and sum_norm is not None) else None)
        return {
            "additive": True,
            "residual": {"name": "resid_pre" if path == "mid" else "resid_mid", "summary": vec_summary(res_t), "ribbon": coordinate_ribbon(res_t)},
            "branch": {"name": "attn_out" if path == "mid" else "mlp_out", "summary": vec_summary(br_t), "ribbon": coordinate_ribbon(br_t)},
            "signed_sum": {
                "definition": "residual + branch (signed elementwise sum)",
                "derived_summary": derived_summary,
                "actual_summary": actual_summary,
                "actual_name": "attn_add/resid_mid" if path == "mid" else "mlp_add/resid_post",
                "derived_minus_actual": rounding,
            },
            "angle": angle,
            "norm_change": {
                "before_norm": before_norm, "after_norm": sum_norm,
                "delta": delta_norm, "ratio": ratio,
                "ratio_defined": ratio is not None,
                "note": "derived ||residual+branch|| - ||residual|| and ratio; zero residual leaves ratio undefined",
            },
            "labels": {
                "captured": "residual, branch and actual addition tensors captured at real Model._forward_sequence boundaries",
                "derived": "signed sum, angle and norm change derived from captured float32 vectors in float64",
            },
        }
    # pre/final: no additive branch at this point; show residual norm and final path delta.
    res_summary = vec_summary(res_t)
    out_t = rp["normalized_actual"][token] if rp["normalized_actual"] is not None else None
    out_summary = vec_summary(out_t)
    before_norm = res_summary["l2_norm"]
    after_norm = out_summary["l2_norm"]
    delta_norm = (float(after_norm - before_norm) if (before_norm is not None and after_norm is not None) else None)
    ratio = (float(after_norm / before_norm) if (before_norm not in (None, 0.0) and after_norm is not None) else None)
    if path == "pre":
        note = "pre path carries the residual entering the layer; no additive branch is created until attn_add"
    else:
        note = "final path applies the final normalization to the last residual; no additive branch"
    return {
        "additive": False,
        "residual": {"name": "resid_pre" if path == "pre" else "resid_post/h_final", "summary": res_summary, "ribbon": coordinate_ribbon(res_t)},
        "branch": None,
        "signed_sum": None,
        "angle": {"defined": False, "reason": "no_branch", "cosine": None, "angle_rad": None, "angle_deg": None, "note": "angle undefined: this path has no branch term"},
        "norm_change": {
            "before_norm": before_norm, "after_norm": after_norm, "delta": delta_norm, "ratio": ratio,
            "ratio_defined": ratio is not None, "note": note,
        },
        "labels": {"captured": "residual/output tensors captured at real Model._forward_sequence boundaries", "derived": "norm change derived in float64"},
    }


def _path_context_values(cap: Mapping[str, Any], model: Any, slots: Sequence[Mapping[str, Any]], path: str, slot: int, token: int, coord: int, eps_requested: float | None) -> dict[str, Any]:
    rp = _resolve_path_inputs(cap, model, slots, path, slot)
    geom = rp["geom"]
    inp = rp["input"]
    out_actual = rp["normalized_actual"]
    if inp is None or out_actual is None:
        raise _err("failed", f"capture missing tensors for {path}", status=500, reason="capture_missing")
    if token < 0 or token >= inp.shape[0]:
        raise _err("invalid_request", f"token index {token} is outside [0, {inp.shape[0]})", reason="token_out_of_range", token=token, context_length=int(inp.shape[0]))
    if coord < 0 or coord >= inp.shape[1]:
        raise _err("invalid_request", f"coord {coord} is outside [0, {inp.shape[1]})", reason="coord_out_of_range", coord=coord, hidden_size=int(inp.shape[1]))
    dtype = inp.dtype
    if eps_requested is not None:
        eps_eff = _validate_epsilon(eps_requested, "epsilon", dtype=dtype)
        eps_source = "request_explicit"
    else:
        if path == "final":
            eps_eff, eps_source = _eps_for_capture(model, cap["knobs"], cap.get("norm_eps_overrides"), "final", -1, -1)
        elif path == "post":
            if geom["norm_owner"] == "final_after_post":
                eps_eff, eps_source = _eps_for_capture(model, cap["knobs"], cap.get("norm_eps_overrides"), "final", -1, -1)
            else:
                cs = int(geom["consumer"]["slot"])
                cl = int(geom["consumer"]["layer"])
                eps_eff, eps_source = _eps_for_capture(model, cap["knobs"], cap.get("norm_eps_overrides"), "pre", cs, cl)
        else:
            eps_eff, eps_source = _eps_for_capture(model, cap["knobs"], cap.get("norm_eps_overrides"), path, geom["slot"], geom["layer"])
    kind = rp["kind"]
    gain = rp["gain"]
    bias = rp["bias"]
    x_vec = inp[token].detach().to("cpu").to(dtype)
    gain_vec = gain.to(dtype=dtype) if gain is not None else None
    bias_vec = bias.to(dtype=dtype) if bias is not None else None
    pred = _norm_formula(x_vec, gain_vec, bias_vec, eps_eff, kind)
    applied = bool(geom.get("enabled", True))
    if not applied:
        # Disabled normalization bypasses the formula: normalized output equals input.
        pred["normalized"] = x_vec.clone()
    recon_vec = pred["normalized"]
    actual_vec = out_actual[token].detach().to("cpu").to(dtype)
    n = int(x_vec.numel())
    xv = x_vec[coord]
    gains = gain_vec[coord] if gain_vec is not None else torch.ones((), dtype=dtype)
    biases = bias_vec[coord] if bias_vec is not None else None
    squares = pred["squares"]
    mean_sq_vec = pred["mean_square"].reshape(1)
    inv_vec = pred["inv_root"].reshape(1)
    recon_scalar = recon_vec[coord]
    actual_scalar = actual_vec[coord]
    recon_val = float(recon_scalar.detach().to(torch.float64).item())
    actual_val = float(actual_scalar.detach().to(torch.float64).item())
    tol = _precision_tolerance(dtype, n)
    delta_val = None
    match = False
    if math.isfinite(recon_val) and math.isfinite(actual_val):
        delta_val = float(recon_val - actual_val)
        match = abs(delta_val) <= float(tol["atol"]) + float(tol["rtol"]) * abs(actual_val)
    sum_dtype_scalar = squares.sum()
    mean_sq_dtype_scalar = pred["mean_square"].reshape(-1)[0]
    inv_dtype_scalar = pred["inv_root"].reshape(-1)[0]
    sum64 = float(squares.detach().to(torch.float64).sum().item())
    mean64 = sum64 / max(1, n)
    inv64 = 1.0 / math.sqrt(mean64 + float(eps_eff)) if (mean64 + float(eps_eff)) > 0 else None
    x_val = float(xv.detach().to(torch.float64).item())
    if kind == "layernorm":
        mean_scalar = float(pred["mean"].reshape(-1)[0].detach().to(torch.float64).item())
        centered_val = float(pred["centered"][coord].detach().to(torch.float64).item())
    else:
        mean_scalar = None
        centered_val = None
    square_val = float(squares[coord].detach().to(torch.float64).item())
    gain_val = float(gains.detach().to(torch.float64).item())
    bias_val = float(biases.detach().to(torch.float64).item()) if biases is not None else None
    inv_val = _jnum(inv_dtype_scalar.item())
    mean_sq_val = _jnum(mean_sq_dtype_scalar.item())
    sum_val = _jnum(sum_dtype_scalar.item())
    # Explicit dtype envelope for arithmetic values.
    arithmetic = {
        "coordinate": [int(token), int(coord)], "axes": ["token", "hidden"],
        "coordinate_notation": f"[{int(token)},{int(coord)}]",
        "dtype": _tensor_dtype_name(torch.empty((), dtype=dtype)),
        "applied": bool(applied),
        "norm_disabled": (not applied),
        "x": _jnum(x_val),
        "square": _jnum(square_val),
        "reduction_count": n,
        "sum_squares": sum_val,
        "sum_squares_exact": _exact(sum_dtype_scalar.item()),
        "sum_squares_float64": _jnum(sum64),
        "mean_square": mean_sq_val,
        "mean_square_float64": _jnum(mean64),
        "epsilon": _jnum(eps_eff),
        "epsilon_source": eps_source,
        "added_epsilon": _jnum(float(mean_sq_dtype_scalar.item()) + eps_eff),
        "inverse_root": inv_val,
        "inverse_root_float64": _jnum(inv64),
        "gain": _jnum(gain_val),
        "normalized": _jnum(recon_val),
        "normalized_exact": _exact(recon_scalar.item()),
        "actual_normalized": _jnum(actual_val),
        "actual_exact": _exact(actual_scalar.item()),
        "delta_reconstruction_actual": _jnum(delta_val) if delta_val is not None else None,
        "tolerance": tol, "match_actual": bool(match),
        "labels": {
            "derived": "selected scalar arithmetic derived from captured input vector, gain, bias and epsilon",
            "actual": "normalized output captured from the real Python forward pass",
            "tolerance": tol["formula"],
            **({"disabled": "normalization disabled on this path: normalized output is the identity input; reduction fields show the derived arithmetic that was bypassed"} if not applied else {}),
        },
    }
    if kind == "layernorm":
        arithmetic.update({
            "layer_norm_supported": True,
            "mean": _jnum(mean_scalar),
            "centered_x": _jnum(centered_val),
            "bias": _jnum(bias_val) if bias_val is not None else None,
            "bias_available": bias_val is not None,
        })
    else:
        arithmetic.update({
            "layer_norm_supported": False,
            "layer_norm_extension": {
                "available": False, "reason": "rmsnorm_model",
                "note": "mean subtraction and bias are LayerNorm-only; this RMSNorm model omits them",
            },
        })
    # per-coordinate table (bounded)
    per_coord: list[dict[str, Any]] = []
    count = min(n, MAX_PER_COORD)
    squares_flat = squares.detach().to("cpu")
    recon_flat = recon_vec.detach().to("cpu")
    actual_flat = actual_vec.detach().to("cpu")
    x_flat = x_vec.detach().to("cpu")
    inv_scalar = float(pred["inv_root"].reshape(-1)[0].item())
    for j in range(count):
        row: dict[str, Any] = {
            "hidden": j,
            "input": _jnum(x_flat[j].item()),
            "square": _jnum(squares_flat[j].item()),
            "gain": _jnum(gain_vec[j].item()) if gain_vec is not None else 1.0,
            "inverse_root": _jnum(inv_scalar),
            "normalized": _jnum(recon_flat[j].item()),
            "actual": _jnum(actual_flat[j].item()),
            "delta": _jnum(float(recon_flat[j].item()) - float(actual_flat[j].item())),
        }
        if kind == "layernorm":
            row["centered"] = _jnum(pred["centered"][j].item())
            row["mean"] = _jnum(mean_scalar)
            row["bias"] = _jnum(bias_vec[j].item()) if bias_vec is not None else None
        per_coord.append(row)
    arch = {
        "kind": kind,
        "layer_norm_supported": bool(kind == "layernorm"),
        "mean_subtraction": bool(kind == "layernorm"),
        "bias": bool(kind == "layernorm" and bias_vector_present(rp)),
        "labels": {
            "kind": f"architecture norm kind {kind!r} inferred from model config/weights",
            "layer_norm": "mean subtraction and bias are exposed only for LayerNorm-supported models; RMSNorm models omit them",
        },
    }
    # derivation steps
    steps: list[dict[str, Any]] = []
    def add_step(label: str, expression: str, value: Any, *, float64: Any = None, source: str = "derivation", note: str | None = None, exact: str | None = None):
        steps.append({
            "index": len(steps), "label": label, "expression": expression,
            "value": _jnum(value) if not isinstance(value, str) else value,
            "float64": _jnum(float64) if float64 is not None and not isinstance(float64, str) else float64,
            "source": source, "kind": "derivation" if source == "derivation" else "comparison",
            "precision": _tensor_dtype_name(torch.empty((), dtype=dtype)),
            **({"exact": exact} if exact is not None else {}),
            **({"note": note} if note else {}),
        })
    add_step("input coordinate x", f"x[{token},{coord}]", x_val, float64=x_val, exact=_exact(xv.item()))
    if kind == "layernorm":
        add_step("reduction sum", "Σ_j x_j", float(pred["sum"].item()) if "sum" in pred else float(x_vec.sum().item()), float64=float(x_vec.double().sum().item()), note="LayerNorm mean subtraction prerequisite")
        add_step("reduction count", "N", float(n))
        add_step("mean", "μ = (Σ_j x_j) / N", mean_scalar, float64=float(x_vec.double().mean().item()))
        add_step("mean subtraction", f"x[{token},{coord}] - μ", centered_val, float64=centered_val, exact=_exact(pred["centered"][coord].item()))
    add_step("square", ("(x - μ)²" if kind == "layernorm" else "x²"), square_val, float64=square_val, exact=_exact(squares[coord].item()))
    add_step("sum of squares", ("Σ_j (x_j - μ)²" if kind == "layernorm" else "Σ_j x_j²"), sum_dtype_scalar.item(), float64=sum64, exact=_exact(sum_dtype_scalar.item()), note="captured-dtype torch reduction")
    add_step("reduction count", "N", float(n), note="hidden size / reduction length")
    add_step("mean square", ("Σ (x_j - μ)² / N" if kind == "layernorm" else "Σ x_j² / N"), mean_sq_dtype_scalar.item(), float64=mean64, exact=_exact(mean_sq_dtype_scalar.item()))
    add_step("add epsilon", f"mean_square + ε (ε={eps_eff:g})", float(mean_sq_dtype_scalar.item()) + eps_eff, float64=mean64 + eps_eff, note=f"epsilon source {eps_source}")
    add_step("inverse root", ("1 / sqrt(mean_square + ε)" + (" (bypassed: norm disabled)" if not applied else "")), inv_dtype_scalar.item(), float64=inv64, exact=_exact(inv_dtype_scalar.item()), note=(None if applied else "norm disabled: this inverse root is not applied"))
    if not applied:
        add_step("disabled normalization bypass", "normalized output = input (norm disabled)", x_val, float64=x_val, exact=_exact(xv.item()), note="kernel bypassed on this path")
    elif kind == "layernorm":
        pre_bias_scalar = (pred["centered"][coord] * pred["inv_root"].reshape(-1)[0] * gains)
        add_step("apply inverse root and gain", "(x - μ) · inv_root · gain", float(pre_bias_scalar.item()), float64=float(pre_bias_scalar.item()), exact=_exact(pre_bias_scalar.item()))
        if bias_val is not None:
            add_step("add LayerNorm bias", "(centered · inv_root · gain) + bias", recon_val, float64=recon_val, exact=_exact(recon_scalar.item()), note="LayerNorm-supported model only")
    else:
        add_step("apply inverse root and gain", "x · inv_root · gain", recon_val, float64=recon_val, exact=_exact(recon_scalar.item()))
    steps.append({
        "index": len(steps), "label": "actual captured normalized output", "expression": "model output at selected coordinate",
        "value": _jnum(actual_val), "float64": _jnum(actual_val), "exact": _exact(actual_scalar.item()),
        "source": "captured_model_forward", "kind": "comparison", "precision": arithmetic["dtype"],
    })
    steps.append({
        "index": len(steps), "label": "reconstruction delta", "expression": "reconstructed - actual",
        "value": _jnum(delta_val) if delta_val is not None else None, "float64": _jnum(delta_val) if delta_val is not None else None,
        "source": "derivation_comparison", "kind": "comparison", "precision": arithmetic["dtype"],
        "match": bool(match), "tolerance": tol,
        "note": "comparison against tolerance " + tol["formula"],
    })
    accumulation = _accumulation_block(x_vec, squares, sum_dtype_scalar, mean_sq_dtype_scalar, eps_eff, dtype)
    derivation = {
        "kind": "derivation", "operation": geom["op"], "path": path, "slot": geom["slot"],
        "layer": geom["layer"], "occurrence": geom["occurrence"], "applied": bool(applied),
        "selected_coordinate": [int(token), int(coord)],
        "epsilon": _jnum(eps_eff), "epsilon_source": eps_source,
        "steps": steps, "step_count": len(steps),
        "accumulation": accumulation,
        "precision": {
            "dtype": arithmetic["dtype"], "tolerance": tol,
            "differences": accumulation["differences"],
            "labels": {
                "derivation": "all steps are derived arithmetic from captured input/gain/epsilon; actual output is captured from Model._forward_sequence",
                "accumulation": "compare sequential dtype accumulation, torch dtype reduction and float64 reference",
            },
        },
        "labels": {"labelled": "derivation", "actual": "recorded_model_forward"},
    }
    return {
        "geom": geom, "rp": rp, "arithmetic": arithmetic, "arch": arch,
        "derivation": derivation, "per_coordinate": per_coord,
        "per_coordinate_total": n, "per_coordinate_truncated": bool(n > count),
        "actual_normalized_vec": actual_vec, "reconstructed_vec": recon_vec,
        "input_vec": x_vec, "gain_vec": gain_vec, "bias_vec": bias_vec,
        "eps_eff": eps_eff, "eps_source": eps_source, "kind": kind,
    }


def bias_vector_present(rp: Mapping[str, Any]) -> bool:
    return rp.get("bias") is not None


# ------------------------------------------------------------- next projections
def _find_event(history: Any, operation: str, *, slot: int | None = None, source_layer: int | None = None, occurrence: int | None = None) -> dict[str, Any] | None:
    if history is None:
        return None
    try:
        events = list(getattr(history, "events", []) or [])
    except Exception:
        return None
    found = None
    for ev in reversed(events):
        if str(ev.get("operation")) != operation:
            continue
        if slot is not None and int(ev.get("slot", -1)) != int(slot):
            continue
        if source_layer is not None and int(ev.get("source_layer", -1)) != int(source_layer):
            continue
        if occurrence is not None and int(ev.get("occurrence", 0)) != int(occurrence):
            continue
        found = {
            "event_index": int(ev.get("index", -1)),
            "operation": str(ev.get("operation")),
            "phase": ev.get("phase"), "stage": ev.get("stage"),
            "slot": int(ev.get("slot", -1)), "source_layer": int(ev.get("source_layer", -1)),
            "occurrence": int(ev.get("occurrence", 0)),
            "address": ev.get("address"), "fingerprint": ev.get("fingerprint"),
            "dtype": ev.get("dtype"), "axes": ev.get("axes"), "shape": ev.get("shape"),
        }
        break
    return found


def _next_projection_link(cap: Mapping[str, Any], model: Any, slots: Sequence[Mapping[str, Any]], path: str, slot: int, token: int, coord: int, norm_vec: torch.Tensor, proj_row: int | None, history: Any) -> dict[str, Any] | None:
    knobs = cap["knobs"]
    geom = _path_geom(model, knobs, slots, path, slot)
    weights = cap["weights"]
    y = norm_vec.detach().to("cpu").float()
    n_tok = int(y.shape[0])
    if token < 0 or token >= n_tok:
        return None
    y_t = y[token]
    d = int(y_t.numel())
    links: list[dict[str, Any]] = []
    for spec in geom["next_projections"]:
        op = spec["op"]
        if spec["kind"] == "unembedding":
            uk_fn = getattr(model, "unembed_weight_key", None)
            Ukey = str(uk_fn(weights)) if callable(uk_fn) else ("lm_head.weight" if "lm_head.weight" in weights else "model.embed_tokens.weight")
            W = weights.get(Ukey)
            if W is None:
                continue
            W = W.detach().float()
            u_scale = float(knobs.get("unembed_scale", 1.0))
            out_dim = int(W.shape[0])
            # contribution of selected normalized coordinate to each logit row
            contrib_all = W[:, coord] * y_t[coord] * u_scale
            row = proj_row if proj_row is not None else int(torch.argmax(contrib_all.abs()).item())
            if row < 0 or row >= out_dim:
                continue
            w_row = W[row]
            contrib = float(contrib_all[row].item())
            out_val = float(torch.dot(y_t, w_row).item() * u_scale)
            topk = min(MAX_TOP_ROWS, out_dim)
            if out_dim > 0:
                tv, ti = torch.topk(contrib_all.abs(), topk)
                top_rows = []
                for tvv, tii in zip(tv.tolist(), ti.tolist()):
                    r = int(tii)
                    cval = contrib_all[r]
                    oval = float(torch.dot(y_t, W[r]).item() * u_scale)
                    top_rows.append({
                        "row": r, "weight": _jnum(W[r, coord].item()),
                        "contribution": _jnum(cval.item()), "output": _jnum(oval),
                        "share_of_output": _jnum(float(cval.item()) / oval) if oval not in (0.0,) and math.isfinite(oval) else None,
                    })
            else:
                top_rows = []
            actual_val = None
            actual_comparison = None
            if cap.get("logits") is not None and token == int(cap["context_len"]) - 1 and row < int(cap["logits"].numel()):
                actual_val = float(cap["logits"][row].item())
                actual_comparison = {"source": "captured logits event", "actual": _jnum(actual_val), "derived_minus_actual": _jnum(out_val - actual_val)}
            links.append({
                "operation": op, "weight_name": Ukey, "kind": "unembedding",
                "slot": -1, "source_layer": -1, "occurrence": 0,
                "input_norm_path": path, "input_slot": geom["slot"], "input_layer": geom["layer"],
                "selected_coordinate": [int(token), int(coord)], "selected_projection_row": int(row),
                "selected_input_value": _jnum(y_t[coord].item()),
                "weight_at": _jnum(W[row, coord].item()),
                "contribution": _jnum(contrib), "output_value": _jnum(out_val),
                "share_of_output": _jnum(contrib / out_val) if out_val != 0.0 and math.isfinite(out_val) else None,
                "share_defined": bool(out_val != 0.0 and math.isfinite(out_val) and math.isfinite(contrib)),
                "unembed_scale": u_scale,
                "formula": "unembed_scale · y_i · U[j,i]",
                "top_rows": top_rows, "out_dim": out_dim, "in_dim": d,
                "actual_comparison": actual_comparison,
                "recorded_event": _find_event(history, "logits", source_layer=-1, occurrence=0),
                "recorded_norm_event": _find_event(history, geom["op"], slot=geom["slot"] if path != "final" else -1, source_layer=geom["layer"], occurrence=geom["occurrence"]),
                "labels": {
                    "derived": "derived projection contribution y_i·W[j,i]·scale from captured normalized vector and bound model weights",
                    "next_projection": "link to the next real projection operation consuming this normalized vector",
                },
            })
            continue
        Wkey = spec["weight_key"]
        W = weights.get(Wkey)
        if W is None:
            continue
        bias_vec = None
        bias_key_used = None
        spec_fn = getattr(model, "projection_spec", None)
        if callable(spec_fn):
            try:
                pspec = spec_fn(int(geom["layer"]), op, weights)
            except Exception:
                pspec = None
            if pspec is not None:
                W = pspec.get("weight_view")
                if W is None:
                    continue
                bias_vec = pspec.get("bias_view")
                bias_key_used = pspec.get("bias_key")
                Wkey = pspec.get("weight_key") or Wkey
        if W is None:
            continue
        W = W.detach().float()
        out_dim = int(W.shape[0])
        contrib_all = W[:, coord] * y_t[coord]
        row = proj_row if proj_row is not None else int(torch.argmax(contrib_all.abs()).item())
        if row < 0 or row >= out_dim:
            row = max(0, min(out_dim - 1, row)) if out_dim else 0
        if out_dim > 0:
            w_row = W[row]
            contrib = float(contrib_all[row].item())
            b_val = float(bias_vec[row].detach().float().item()) if bias_vec is not None and row < bias_vec.numel() else 0.0
            out_val = float(torch.dot(y_t, w_row).item()) + b_val
            topk = min(MAX_TOP_ROWS, out_dim)
            tv, ti = torch.topk(contrib_all.abs(), topk)
            top_rows = []
            for tvv, tii in zip(tv.tolist(), ti.tolist()):
                r = int(tii)
                cval = contrib_all[r]
                bv = float(bias_vec[r].detach().float().item()) if bias_vec is not None and r < bias_vec.numel() else 0.0
                oval = float(torch.dot(y_t, W[r]).item()) + bv
                top_rows.append({
                    "row": r, "weight": _jnum(W[r, coord].item()),
                    "contribution": _jnum(cval.item()), "output": _jnum(oval),
                    "share_of_output": _jnum(float(cval.item()) / oval) if oval != 0.0 and math.isfinite(oval) else None,
                })
            # actual captured projection output if available
            act_tensor = _tensor(cap, op, slot if path != "post" else (int(geom["consumer"]["slot"]) if geom["norm_owner"] == "next_pre" else slot))
            actual_val = None
            actual_comparison = None
            if act_tensor is not None and token < act_tensor.shape[0] and row < act_tensor.shape[1]:
                actual_val = float(act_tensor[token, row].detach().float().item())
                actual_comparison = {"source": f"captured {op} tensor", "actual": _jnum(actual_val), "derived_minus_actual": _jnum(out_val - actual_val)}
            event_slot = slot
            event_layer = geom["layer"]
            event_occ = geom["occurrence"]
            if path == "post":
                if geom["norm_owner"] == "next_pre":
                    cs = int(geom["consumer"]["slot"])
                    event_slot = cs
                    event_layer = int(geom["consumer"]["layer"])
                    event_occ = int(geom["consumer"]["occurrence"])
                else:
                    event_slot = -1
                    event_layer = -1
                    event_occ = 0
            links.append({
                "operation": op, "weight_name": Wkey, "kind": "linear",
                "slot": event_slot, "source_layer": event_layer, "occurrence": event_occ,
                "input_norm_path": path, "input_slot": geom["slot"], "input_layer": geom["layer"],
                "selected_coordinate": [int(token), int(coord)], "selected_projection_row": int(row),
                "selected_input_value": _jnum(y_t[coord].item()),
                "weight_at": _jnum(W[row, coord].item()),
                "contribution": _jnum(contrib), "output_value": _jnum(out_val),
                "share_of_output": _jnum(contrib / out_val) if out_val != 0.0 and math.isfinite(out_val) else None,
                "share_defined": bool(out_val != 0.0 and math.isfinite(out_val) and math.isfinite(contrib)),
                "formula": "y_i · W[j,i] (+ stored bias once)" if bias_vec is not None else "y_i · W[j,i]",
                "bias_key": bias_key_used,
                "bias_value": _jnum(b_val) if bias_vec is not None else None,
                "top_rows": top_rows, "out_dim": out_dim, "in_dim": d,
                "actual_comparison": actual_comparison,
                "recorded_event": _find_event(history, op, slot=event_slot, source_layer=event_layer, occurrence=event_occ),
                "recorded_norm_event": _find_event(history, geom["op"], slot=event_slot if geom["op"] != "final_norm" else -1, source_layer=event_layer if geom["op"] != "final_norm" else -1, occurrence=event_occ if geom["op"] != "final_norm" else 0),
                "labels": {
                    "derived": "derived projection contribution y_i·W[j,i] from captured normalized vector and bound weights",
                    "next_projection": "link to the real next projection operation consuming this normalized vector",
                },
            })
    if not links:
        return None
    return {"primary": links[0], "projections": links, "labels": {"link": "selected normalized coordinate contribution to the next projection operation", "actual": "actual captured projection output comparison when available"}}


# ------------------------------------------------------------- slot ratio chart
def _slot_ratios(cap: Mapping[str, Any], model: Any, slots: Sequence[Mapping[str, Any]], token: int, path_focus: str, slot_focus: int, coord: int) -> list[dict[str, Any]]:
    T = int(cap["context_len"])
    if token < 0 or token >= T:
        raise _err("invalid_request", f"token index {token} is outside [0, {T})", reason="token_out_of_range", token=token, context_length=T)
    kind = str(cap.get("norm_kind") or _norm_kind(model))
    rows: list[dict[str, Any]] = []
    for meta in slots:
        s = int(meta["slot"])
        li = int(meta["layer"])
        res_pre = _tensor(cap, "resid_pre", s)
        attn = _tensor(cap, "attn_out", s)
        res_mid = _tensor(cap, "resid_mid", s)
        mlp = _tensor(cap, "mlp_out", s)
        res_post = _tensor(cap, "resid_post", s)
        if res_pre is None:
            continue
        rp = res_pre[token]
        am = attn[token] if attn is not None else None
        rm = res_mid[token] if res_mid is not None else None
        mp = mlp[token] if mlp is not None else None
        rpo = res_post[token] if res_post is not None else None
        np_pre = vec_summary(rp)["l2_norm"]
        na = vec_summary(am)["l2_norm"] if am is not None else None
        nm = vec_summary(rm)["l2_norm"]
        nm_out = vec_summary(mp)["l2_norm"] if mp is not None else None
        np_post = vec_summary(rpo)["l2_norm"]
        ang_attn = angle_between(rp, am) if am is not None else {"defined": False, "angle_deg": None, "reason": "missing_branch"}
        ang_mlp = angle_between(rm, mp) if (rm is not None and mp is not None) else {"defined": False, "angle_deg": None, "reason": "missing_branch"}
        def ratio(a, b):
            return float(a / b) if (a is not None and b is not None and b != 0.0) else None
        pre_norm_t = _tensor(cap, "input_norm", s)
        mid_norm_t = _tensor(cap, "post_attention_norm", s)
        pre_out_norm = vec_summary(pre_norm_t[token])["l2_norm"] if pre_norm_t is not None else np_pre
        mid_out_norm = vec_summary(mid_norm_t[token])["l2_norm"] if mid_norm_t is not None else nm
        rows.append({
            "slot": s, "layer": li, "occurrence": int(meta["occurrence"]),
            "selected_token": int(token), "selected_path": path_focus, "selected_slot": int(slot_focus), "selected_coord": int(coord),
            "norms": {
                "resid_pre": _jnum(np_pre), "attn_out": _jnum(na), "resid_mid": _jnum(nm),
                "mlp_out": _jnum(nm_out), "resid_post": _jnum(np_post),
                "input_norm_out": _jnum(pre_out_norm), "post_attention_norm_out": _jnum(mid_out_norm),
            },
            "ratios": {
                "attn_branch_vs_resid_pre": _jnum(ratio(na, np_pre)),
                "mlp_branch_vs_resid_mid": _jnum(ratio(nm_out, nm)),
                "resid_mid_vs_resid_pre": _jnum(ratio(nm, np_pre)),
                "resid_post_vs_resid_mid": _jnum(ratio(np_post, nm)),
                "resid_post_vs_resid_pre": _jnum(ratio(np_post, np_pre)),
                "input_norm_out_vs_in": _jnum(ratio(pre_out_norm, np_pre)),
                "post_attention_norm_out_vs_in": _jnum(ratio(mid_out_norm, nm)),
            },
            "angles": {
                "attn": {"defined": bool(ang_attn.get("defined")), "angle_deg": _jnum(ang_attn.get("angle_deg")), "cosine": _jnum(ang_attn.get("cosine")), "reason": ang_attn.get("reason")},
                "mlp": {"defined": bool(ang_mlp.get("defined")), "angle_deg": _jnum(ang_mlp.get("angle_deg")), "cosine": _jnum(ang_mlp.get("cosine")), "reason": ang_mlp.get("reason")},
            },
            "norm_changes": {
                "attn_norm_change": _jnum(float(nm - np_pre) if (nm is not None and np_pre is not None) else None),
                "mlp_norm_change": _jnum(float(np_post - nm) if (np_post is not None and nm is not None) else None),
            },
            "labels": {
                "derived": "per-slot ratios/angles/norm changes derived in float64 from captured residual/branch/norm tensors at the selected token",
                "slot": "slot index preserves repeated layers and occurrence order",
            },
        })
    return rows


def _chart_from_ratios(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def series(key: str):
        out = []
        for r in rows:
            v = None
            if key.startswith("ratio:"):
                v = (r.get("ratios") or {}).get(key.split(":", 1)[1])
            elif key.startswith("angle:"):
                branch = key.split(":", 1)[1]
                a = (r.get("angles") or {}).get(branch) or {}
                v = a.get("angle_deg") if a.get("defined") else None
            elif key.startswith("norm:"):
                v = (r.get("norms") or {}).get(key.split(":", 1)[1])
            out.append(v if isinstance(v, (int, float)) else None)
        return out
    keys = ["ratio:attn_branch_vs_resid_pre", "ratio:mlp_branch_vs_resid_mid", "ratio:resid_post_vs_resid_pre", "angle:attn", "angle:mlp"]
    return {
        "x": [f"s{int(r['slot'])}·L{int(r['layer'])}" for r in rows],
        "series": {k: series(k) for k in keys},
        "labels": {"note": "ratios per slot at selected token; null angle = undefined (zero-norm or missing branch)"},
    }


def _rank_info(logits: torch.Tensor | None, target_id: int | None) -> dict[str, Any]:
    if logits is None:
        return {"available": False, "reason": "no_logits"}
    lf = logits.detach().float().reshape(-1)
    if target_id is None:
        target_id = int(torch.argmax(lf).item())
        source = "default_before_argmax"
    else:
        source = "explicit"
    if target_id < 0 or target_id >= int(lf.numel()):
        return {"available": False, "reason": "target_out_of_range", "target_id": int(target_id), "vocab_size": int(lf.numel())}
    val = float(lf[target_id].item())
    rank = int((lf > lf[target_id]).sum().item())
    probs = torch.softmax(lf.double(), -1)
    return {
        "available": True, "target_token_id": int(target_id), "target_source": source,
        "rank": rank, "logit": _jnum(val), "probability": _jnum(float(probs[target_id].item())),
        "vocab_size": int(lf.numel()),
        "semantics": "0-based competition rank (number of logits strictly greater); ties share rank",
        "labels": {"derived": "rank/logit/prob from captured last-position logits of Model._forward_sequence"},
    }


# ------------------------------------------------------------------- engine

def _split_edit_selection(params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split {edit, inspect} or flat params into edit spec and inspect selection."""
    p = dict(params or {})
    if isinstance(p.get("edit"), Mapping):
        edit = copy.deepcopy(dict(p["edit"]))
        insp = copy.deepcopy(dict(p.get("inspect") or {}))
        for k in ("token", "token_index", "coord", "epsilon", "projection_row", "target_token_id"):
            if k in p and k not in insp:
                insp[k] = p[k]
        # path/slot are shared: if edit carries them and inspect doesn't, keep inspect none so defaults apply
        return edit, insp
    insp = {k: p[k] for k in ("path", "slot", "token", "token_index", "coord", "epsilon", "projection_row", "target_token_id") if k in p}
    return copy.deepcopy(p), insp

class NormEngine:
    """Authoritative read-only norm/residual inspection shared by v1 and control."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok

    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        s, m = self.s, self.m
        seq = ""
        try:
            seq = str(s.sequence_fingerprint())
        except Exception:
            pass
        out = {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "sequence": seq,
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "run_id": getattr(s, "run_id", None),
            "model_version": int(getattr(m, "version", 0)),
            "norm_kind": _norm_kind(m),
        }
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def _capture_for_state(self, state: NormState | None, *, extra_ivs: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
        st = state or NormState()
        weights_override = st.gain_weights if st.gain_weights else None
        knobs_override = st.knobs if st.knobs else None
        eps_over = dict(st.eps_overrides) if st.eps_overrides else None
        ivs = list(st.extra_ivs()) + [dict(iv) for iv in extra_ivs]
        return capture_forward(
            self.s, self.m,
            weights_override=weights_override, knobs_override=knobs_override,
            norm_eps_overrides=eps_over, extra_ivs=ivs,
        )

    def _parse_inspect(self, params: Mapping[str, Any], slots: Sequence[Mapping[str, Any]], *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        d = dict(defaults or {})
        path = _norm_path(p.get("path", d.get("path", "pre")))
        if path == "final":
            slot = -1
        else:
            slot_raw = p.get("slot", d.get("slot", 0))
            slot = _validate_slot(slots, slot_raw, default=0, required=True)
        token_raw = p.get("token", p.get("token_index", p.get("index", d.get("token"))))
        if token_raw is None:
            token = len(self.s.ctx) - 1
        else:
            token = _int_field(token_raw, "token", min_v=0)
        coord = _int_field(p.get("coord", p.get("hidden", d.get("coord"))), "coord", default=0, min_v=0)
        # bounds checked in _path_context_values with clear errors
        eps = p.get("epsilon", p.get("eps"))
        eps_req = _validate_epsilon(eps, "epsilon") if eps is not None and str(eps).strip() != "" else None
        proj_row = p.get("projection_row", p.get("proj_row"))
        proj_row_i = _int_field(proj_row, "projection_row", min_v=0) if proj_row is not None and str(proj_row).strip() != "" else None
        target = p.get("target_token_id")
        target_i = _int_field(target, "target_token_id", min_v=0) if target is not None and str(target).strip() != "" else None
        return {
            "path": path, "slot": slot, "token": token, "coord": coord,
            "epsilon_requested": eps_req, "projection_row": proj_row_i,
            "target_token_id": target_i,
        }

    def _inspect_from_capture(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
        extra: Mapping[str, Any] | None = None,
        pass_token_uids: Sequence[int] | None = None,
        recorded_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        model = self.m
        slots = cap["slots"]
        path = str(sel["path"])
        slot = int(sel["slot"])
        token = int(sel["token"])
        coord = int(sel["coord"])
        T = int(cap["context_len"])
        if token < 0 or token >= T:
            raise _err("invalid_request", f"token index {token} is outside [0, {T})", reason="token_out_of_range", token=token, context_length=T)
        if path == "final":
            selected_slot = -1
            selected_layer = -1
            selected_occ = 0
        else:
            if not slots:
                raise _err("invalid_request", "model has no layer slots", reason="no_layer_slots")
            if slot < 0 or slot >= len(slots):
                raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
            selected_slot = slot
            selected_layer = int(slots[slot]["layer"])
            selected_occ = int(slots[slot]["occurrence"])
        # Selected path context + arithmetic + derivation.
        ctx = _path_context_values(cap, model, slots, path, slot, token, coord, sel.get("epsilon_requested"))
        d = int(model.d)
        if coord >= d:
            raise _err("invalid_request", f"coord {coord} is outside [0, {d})", reason="coord_out_of_range", coord=coord, hidden_size=d)
        rp = ctx["rp"]
        geom = ctx["geom"]
        arithmetic = ctx["arithmetic"]
        norm_vec = rp["normalized_actual"]
        norm_links = _next_projection_link(cap, model, slots, path, slot, token, coord, norm_vec, sel.get("projection_row"), history)
        residual_terms = _path_residual_terms(cap, rp, token, path)
        ratios = _slot_ratios(cap, model, slots, token, path, slot if path != "final" else -1, coord)
        # All four path summaries for the selected slot (or final only if no slots) at selected token.
        path_summaries: dict[str, Any] = {}
        for pth in PATHS:
            try:
                if pth == "final":
                    p_sel_slot = -1
                else:
                    p_sel_slot = slot if slot >= 0 else (0 if slots else -1)
                if pth != "final" and not slots:
                    continue
                pctx = _path_context_values(cap, model, slots, pth, p_sel_slot, token, coord, sel.get("epsilon_requested"))
                prp = pctx["rp"]
                parith = pctx["arithmetic"]
                pgeom = pctx["geom"]
                path_summaries[pth] = {
                    "path": pth, "available": True,
                    "slot": pgeom["slot"], "layer": pgeom["layer"], "occurrence": pgeom["occurrence"],
                    "norm_op": pgeom["op"], "norm_enabled": bool(pgeom["enabled"]),
                    "gain_key": pgeom["gain_key"], "eps_key": pgeom["eps_key"],
                    "consumer": copy.deepcopy(pgeom.get("consumer")),
                    "residual_terms": _path_residual_terms(cap, prp, token, pth),
                    "arithmetic": parith,
                }
            except NormError as exc:
                path_summaries[pth] = {"path": pth, "available": False, "reason": exc.message, "details": exc.details}
        warnings: list[str] = []
        acc = ctx["derivation"].get("accumulation") or {}
        if isinstance(acc.get("dtype_reduction"), dict) and acc["dtype_reduction"].get("nonfinite"):
            warnings.append("captured-dtype reduction overflowed to a nonfinite sum/mean square (e.g. large magnitude input); inverse root/output follow actual dtype behavior")
        if not arithmetic.get("match_actual") and arithmetic.get("epsilon_source") == "request_explicit":
            warnings.append("explicit epsilon differs from the model epsilon; reconstruction is compared against the actual captured output")
        if arithmetic.get("delta_reconstruction_actual") is None:
            warnings.append("nonfinite arithmetic/output in captured dtype; see exact/nonfinite labels")
        if not geom["enabled"]:
            warnings.append(f"normalization disabled on this path ({'layer_norms=False' if path in ('pre','mid') else 'final_norm=False'}); normalized output equals the input path")
        if path == "post" and rp.get("consumer_input_matches") is False:
            warnings.append("next slot resid_pre hook differs from this resid_post; consumer normalization reads the next resid_pre (labelled)")
        angle = residual_terms.get("angle") or {}
        if not angle.get("defined") and angle.get("reason") in ("zero_norm", "nonfinite_vector"):
            warnings.append(f"angle undefined: {angle.get('note') or angle.get('reason')}")
        if sel.get("epsilon_requested") is None:
            eps_for_warn = arithmetic.get("epsilon")
        else:
            eps_for_warn = arithmetic.get("epsilon")
        # architecture info
        kind = ctx["kind"]
        arch = {
            "kind": kind, "layer_norm_supported": bool(kind == "layernorm"),
            "mean_subtraction": bool(kind == "layernorm"),
            "bias": bool(kind == "layernorm" and rp.get("bias") is not None),
            "order": [int(s["layer"]) for s in slots],
            "slot_count": len(slots), "hidden_size": d, "context_length": T,
            "model_epsilon": _jnum(float(cap["knobs"].get("rms_eps", 1e-5))),
            "layer_norms_enabled": bool(cap["knobs"].get("layer_norms", True)),
            "final_norm_enabled": bool(cap["knobs"].get("final_norm", True)),
            "labels": {
                "kind": f"norm architecture {kind!r} inferred from config/declaration",
                "layer_norm": "mean subtraction and bias are exposed only for LayerNorm-supported models; RMSNorm models omit them",
                "disabled": "disabled norms bypass arithmetic (normalized output = input); fields remain labelled",
            },
        }
        # selected token metadata (recorded pass tokens may differ from live session.ctx)
        tok_meta = {}
        ctx_tokens = list(self.s.ctx)
        if pass_token_uids is not None:
            by_uid = {int(t.get("uid", -1)): (i, t) for i, t in enumerate(ctx_tokens)}
            tokens_view = []
            for i, uid in enumerate(list(pass_token_uids)):
                hit = by_uid.get(int(uid))
                if hit is not None:
                    gi, c = hit
                    info = self.tok.info(int(c["id"])) if hasattr(self.tok, "info") else {"id": int(c["id"])}
                    tokens_view.append({
                        "index": i, "uid": int(uid), "token_id": int(c["id"]),
                        "text": info.get("text") if isinstance(info, dict) else None,
                        "piece": info.get("piece") if isinstance(info, dict) else None,
                        "position": float(self.s.eff_pos(gi)) if hasattr(self.s, "eff_pos") else float(gi),
                        "hidden": bool(c.get("hidden")), "live_context_index": int(gi),
                    })
                else:
                    tokens_view.append({
                        "index": i, "uid": int(uid), "token_id": None, "text": None, "piece": None,
                        "position": None, "hidden": False, "live_context_index": None,
                        "note": "pass token UID is not in the current live context; labelled by recorded UID only",
                    })
            tokens_field = tokens_view
            if 0 <= token < len(tokens_view):
                tok_meta = dict(tokens_view[token])
                tok_meta["index"] = token
            else:
                tok_meta = {"index": token, "note": "recorded pass token index"}
        else:
            try:
                c = ctx_tokens[token]
                info = self.tok.info(int(c["id"])) if hasattr(self.tok, "info") else {"id": int(c["id"])}
                tok_meta = {
                    "index": token, "uid": int(c.get("uid", -1)), "token_id": int(c["id"]),
                    "text": info.get("text"), "piece": info.get("piece"),
                    "position": float(self.s.eff_pos(token)) if hasattr(self.s, "eff_pos") else float(token),
                    "hidden": bool(c.get("hidden")),
                }
            except Exception:
                tok_meta = {"index": token}
            tokens_field = [
                {"index": i, "uid": int(t.get("uid", -1)), "token_id": int(t["id"]),
                 "text": (self.tok.text(int(t["id"])) if hasattr(self.tok, "text") else str(t["id"])),
                 "position": float(self.s.eff_pos(i)) if hasattr(self.s, "eff_pos") else float(i),
                 "hidden": bool(t.get("hidden"))}
                for i, t in enumerate(ctx_tokens)
            ]
        body: dict[str, Any] = {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "inspect",
            "bind": self.bind({"workspace_isolated": bool(control is not None)}),
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "architecture": arch,
            "selection": {
                "slot": int(selected_slot), "layer": int(selected_layer), "occurrence": int(selected_occ),
                "path": path, "token": token, "coord": coord,
                "coordinate": [token, coord], "axes": ["token", "hidden"],
                "epsilon_requested": _jnum(sel["epsilon_requested"]) if sel.get("epsilon_requested") is not None else None,
                "token_meta": tok_meta,
            },
            "tokens": tokens_field,
            "paths": path_summaries,
            "selected_path": {
                "path": path, "slot": geom["slot"], "layer": geom["layer"], "occurrence": geom["occurrence"],
                "norm_op": geom["op"], "norm_owner": geom["norm_owner"],
                "norm_enabled": bool(geom["enabled"]),
                "gain_key": geom["gain_key"], "eps_key": geom["eps_key"],
                "norm_parameters": {
                    "gain_key": rp.get("gain_key") or geom["gain_key"],
                    "bias_key": rp.get("bias_key"),
                    "bias_present": rp.get("bias") is not None,
                    "bias_summary": (vec_summary(rp.get("bias")) if rp.get("bias") is not None else None),
                    "bias_values": ([_jnum(x) for x in rp["bias"].detach().to("cpu").reshape(-1)[:64].tolist()] if rp.get("bias") is not None else None),
                    "bias_values_total": (int(rp["bias"].numel()) if rp.get("bias") is not None else 0),
                    "labels": {"bias": "stored LayerNorm bias vector read from model weights; absent for RMSNorm models"},
                },
                "consumer": copy.deepcopy(geom.get("consumer")),
                "consumer_input_matches": bool(rp.get("consumer_input_matches", True)),
                "residual_terms": residual_terms,
                "input": {"summary": vec_summary(rp["input"][token]), "ribbon": coordinate_ribbon(rp["input"][token])},
                "normalized_output": {"summary": vec_summary(norm_vec[token]), "ribbon": coordinate_ribbon(norm_vec[token])},
                "final_output": ({"summary": vec_summary(_tensor(cap, "final", -1)[token]), "ribbon": coordinate_ribbon(_tensor(cap, "final", -1)[token])} if path == "final" and _tensor(cap, "final", -1) is not None else None),
                "kind": ctx["kind"],
                "epsilon": {"effective": _jnum(ctx["eps_eff"]), "source": ctx["eps_source"], "model_knob": _jnum(float(cap["knobs"].get("rms_eps", 1e-5)))},
                "arithmetic": arithmetic,
                "derivation": ctx["derivation"],
                "per_coordinate": ctx["per_coordinate"],
                "per_coordinate_total": ctx["per_coordinate_total"],
                "per_coordinate_truncated": ctx["per_coordinate_truncated"],
                "per_coordinate_note": "per-coordinate input, squares, gain and normalized output for the selected token on this path",
                "next_projection": norm_links,
                "labels": {
                    "captured": "input/normalized/residual/branch tensors captured from Model._forward_sequence at real operation boundaries",
                    "derived": "arithmetic, reconstruction, angle and projection links are labelled derivations; actual outputs are captured model values",
                    "revision_binding": "all displayed values are bound to bind.session_revision/compute_revision/sequence and model_version; refresh after any change",
                },
            },
            "slot_ratios": ratios,
            "ratios_by_slot": copy.deepcopy(ratios),
            "chart": _chart_from_ratios(ratios),
            "warnings": warnings,
            "recorded_events": {
                "norm": _find_event(history, geom["op"], slot=(geom["slot"] if path != "final" else -1), source_layer=(geom["layer"] if path != "final" else -1), occurrence=(geom["occurrence"] if path != "final" else 0)),
                "next_projections": [
                    link.get("recorded_event") for link in ((norm_links or {}).get("projections") or [])
                ],
                "residual_add": _find_event(history, "attn_add" if path == "mid" else ("mlp_add" if path == "post" else ""), slot=(geom["slot"] if path != "final" else -1), source_layer=(geom["layer"] if path != "final" else -1), occurrence=(geom["occurrence"] if path != "final" else 0)) if path in ("mid", "post") else None,
            },
            "labels": {
                "authoritative": "model math ran in Python (Model._forward_sequence); no model math runs in the browser",
                "derivation": "arithmetic steps, precision comparisons, angles and projection contributions are derived and labelled",
                "layer_norm": "LayerNorm mean subtraction and bias are included only for models declaring LayerNorm support",
                "disabled_norm": "disabled norms expose bypassed arithmetic with normalized output = input",
                "epsilon": "epsilon is explicit in arithmetic; invalid/nonpositive/nonfinite epsilon is rejected",
            },
        }
        if recorded_meta is not None:
            body["recorded"] = copy.deepcopy(dict(recorded_meta))
            body["labels"]["recorded_event"] = "values recaptured on an isolated replay clone at this recorded event; parent control/session untouched"
        if extra:
            body.update(copy.deepcopy(dict(extra)))
        return body

    # ----------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: NormState | None = None,
        extra_ivs: Sequence[Mapping[str, Any]] = (),
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        cap = self._capture_for_state(state, extra_ivs=extra_ivs)
        slots = cap["slots"]
        sel = self._parse_inspect(p, slots)
        return self._inspect_from_capture(
            cap, sel, workspace_summary=workspace_summary, control=control,
            history=history, extra={"workspace_revision": (workspace_summary or {}).get("revision") if workspace_summary else None},
        )

    def inspect_recorded(
        self,
        params: Mapping[str, Any] | None,
        *,
        history: Any,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        budgets: Any = None,
    ) -> dict[str, Any]:
        """Recapture one recorded norm/residual event on an isolated replay clone (history/slices reuse)."""
        if history is None:
            raise _err("not_found", "no recorded control history for recorded-event inspection", status=409, reason="no_history")
        from . import edits as E
        from . import history as H
        from . import slices as Sl
        p = dict(params or {})
        idx = _int_field(p.get("event_index"), "event_index", min_v=0)
        event = history.event_at(idx)
        if event is None:
            raise _err("evicted", f"event {idx} is not in the recorded history index", status=409, reason="event_not_recorded")
        if not Sl.event_is_tensor(event):
            raise _err("invalid_request", f"event {idx} ({event.get('operation')}) is execution metadata, not a tensor event", reason="not_a_tensor")
        op = str(event.get("operation") or "")
        ev_slot = int(event.get("slot", -1))
        ev_layer = int(event.get("source_layer", -1))
        ev_occ = int(event.get("occurrence", 0))
        slots = _slot_table(self.m, dict(self.m.knobs))
        nslots = len(slots)
        order = [int(s["layer"]) for s in slots]
        explicit_path = p.get("path") is not None and str(p.get("path")).strip() != ""
        exp_path = _norm_path(p.get("path")) if explicit_path else None
        exp_slot = _int_field(p.get("slot"), "slot", min_v=0) if (p.get("slot") is not None and str(p.get("slot")).strip() != "") else None
        norm_ops = {"input_norm", "post_attention_norm", "final_norm"}
        # Resolve requested path/slot and the norm event consumed/produced.
        if op in norm_ops:
            if op == "input_norm":
                if exp_path == "post":
                    slot = exp_slot if exp_slot is not None else ev_slot - 1
                    if slot < 0 or slot + 1 != ev_slot:
                        raise _err("stale", "input_norm event does not normalize the requested post residual slot", status=409, reason="recorded_event_mismatch")
                    path = "post"
                else:
                    path = exp_path or "pre"
                    slot = ev_slot
                    if path != "pre":
                        raise _err("stale", f"input_norm event belongs to pre path, not {path}", status=409, reason="recorded_event_mismatch")
                if exp_slot is not None and path == "pre" and exp_slot != slot:
                    raise _err("stale", f"event slot {slot} does not match requested slot {exp_slot}", status=409, reason="recorded_event_mismatch")
            elif op == "post_attention_norm":
                path = exp_path or "mid"
                slot = ev_slot
                if path != "mid":
                    raise _err("stale", f"post_attention_norm event belongs to mid path, not {path}", status=409, reason="recorded_event_mismatch")
                if exp_slot is not None and exp_slot != slot:
                    raise _err("stale", f"event slot {slot} does not match requested slot {exp_slot}", status=409, reason="recorded_event_mismatch")
            else:
                if exp_path == "post":
                    path = "post"
                    slot = exp_slot if exp_slot is not None else (nslots - 1)
                    if nslots == 0 or slot != nslots - 1:
                        raise _err("stale", "final_norm event normalizes the last post residual slot", status=409, reason="recorded_event_mismatch")
                else:
                    path = exp_path or "final"
                    slot = -1
                    if path != "final":
                        raise _err("stale", f"final_norm event belongs to final path, not {path}", status=409, reason="recorded_event_mismatch")
            norm_index = idx
        elif op in ("resid_pre", "resid_mid", "attn_add", "resid_post", "mlp_add", "final"):
            inferred = {
                "resid_pre": ("pre", ev_slot), "resid_mid": ("mid", ev_slot),
                "attn_add": ("mid", ev_slot), "resid_post": ("post", ev_slot),
                "mlp_add": ("post", ev_slot), "final": ("final", -1),
            }[op]
            path, slot = inferred
            if exp_path is not None and exp_path != path:
                raise _err("stale", f"event {op} belongs to {path} path, not {exp_path}", status=409, reason="recorded_event_mismatch")
            if exp_slot is not None and path != "final" and exp_slot != slot:
                raise _err("stale", f"event slot {slot} does not match requested slot {exp_slot}", status=409, reason="recorded_event_mismatch")
            norm_index = None
        else:
            raise _err(
                "invalid_request",
                f"recorded event {idx} operation {op!r} is not a norm or residual boundary",
                reason="unsupported_recorded_operation", operation=op, event_index=idx,
            )
        if path != "final":
            if not slots or slot < 0 or slot >= nslots:
                raise _err("invalid_request", f"slot {slot} is outside [0, {nslots})", reason="slot_out_of_range", slot=slot, slots=nslots)
        geom = _path_geom(self.m, dict(self.m.knobs), slots, path, slot)
        # Locate the contiguous forward-pass block containing this recorded event.
        try:
            events = sorted(list(history.events), key=lambda e: int(e.get("index", 0)))
        except Exception:
            events = []
        pos_i = next((i for i, ev in enumerate(events) if int(ev.get("index", -1)) == idx), None)
        if pos_i is None:
            raise _err("not_found", f"event {idx} not found in history index", status=409, reason="event_not_recorded")

        def in_forward_block(ev: Mapping[str, Any]) -> bool:
            return str(ev.get("operation") or "") in E._FORWARD_OPS

        lo = pos_i
        while lo > 0 and in_forward_block(events[lo - 1]):
            lo -= 1
        hi = pos_i
        while hi + 1 < len(events) and in_forward_block(events[hi + 1]):
            hi += 1
        block = events[lo:hi + 1]

        def matching_op(op_name: str, *, slot_i: int | None = None, layer_i: int | None = None, occ_i: int | None = None, before: int | None = None, after: int | None = None):
            out = []
            for ev in block:
                if str(ev.get("operation")) != op_name:
                    continue
                if slot_i is not None and int(ev.get("slot", -1)) != int(slot_i):
                    continue
                if layer_i is not None and int(ev.get("source_layer", -1)) != int(layer_i):
                    continue
                if occ_i is not None and int(ev.get("occurrence", 0)) != int(occ_i):
                    continue
                ei = int(ev.get("index", -1))
                if before is not None and ei >= before:
                    continue
                if after is not None and ei <= after:
                    continue
                out.append(ev)
            out.sort(key=lambda e: int(e.get("index", 0)))
            return out

        # Determine the norm event for residual/anchor events.
        if norm_index is None:
            if path == "final":
                cand = matching_op("final_norm", slot_i=-1, layer_i=-1, occ_i=0)
                cand = [e for e in cand if int(e["index"]) < idx] or cand
            elif path == "pre":
                cand = matching_op("input_norm", slot_i=slot, layer_i=geom["layer"], occ_i=geom["occurrence"])
            elif path == "mid":
                cand = matching_op("post_attention_norm", slot_i=slot, layer_i=geom["layer"], occ_i=geom["occurrence"])
            else:  # post
                if geom["norm_owner"] == "next_pre":
                    cs = int(geom["consumer"]["slot"])
                    cand = matching_op("input_norm", slot_i=cs, layer_i=int(geom["consumer"]["layer"]), occ_i=int(geom["consumer"]["occurrence"]), after=idx)
                else:
                    cand = matching_op("final_norm", slot_i=-1, layer_i=-1, occ_i=0, after=idx)
            if not cand:
                raise _err(
                    "not_found",
                    f"the normalization consuming this recorded {op} boundary has not been recorded yet (or was skipped because norms are disabled)",
                    status=409, reason="norm_event_not_recorded",
                    event_index=idx, operation=op, path=path, slot=slot,
                )
            norm_index = int(cand[-1]["index"]) if path == "post" else int(cand[0]["index"])
        norm_ev = history.event_at(norm_index)
        if norm_ev is None:
            raise _err("evicted", f"norm event {norm_index} is not available", status=409, reason="event_not_recorded")
        # Capture all relevant forward-block events for target/consumer slots at their real boundaries.
        want_slots = {slot}
        if path == "post" and geom["norm_owner"] == "next_pre":
            want_slots.add(int(geom["consumer"]["slot"]))
        capture_ops = {
            "resid_pre", "attn_out", "resid_mid", "input_norm", "mlp_out", "post_attention_norm",
            "resid_post", "final_norm", "attn_add", "mlp_add", "final", "embed",
        }
        wanted_events: list[dict[str, Any]] = []
        for ev in block:
            eop = str(ev.get("operation") or "")
            if eop not in capture_ops:
                continue
            es = int(ev.get("slot", -1))
            if eop in ("final_norm", "final", "embed"):
                if eop == "embed" and slots:
                    continue
                wanted_events.append(ev)
            elif es in want_slots:
                wanted_events.append(ev)
        # Ensure the target event and norm event themselves are included.
        by_idx = {int(e["index"]): e for e in wanted_events}
        by_idx[idx] = event
        by_idx[int(norm_ev["index"])] = norm_ev
        wanted_events = [by_idx[k] for k in sorted(by_idx)]
        target_indices = [int(e["index"]) for e in wanted_events]
        max_idx = max(target_indices)
        cp = history.find_checkpoint(max_idx)
        if cp is None:
            raise _err("evicted", f"no checkpoint at or before event {max_idx}", status=409, reason="checkpoint_evicted")
        try:
            H.validate_checkpoint_compat(cp, self.m, self.tok)
        except Exception as exc:
            raise _err("stale", f"recorded event cannot be recaptured against current model/tokenizer: {exc}", status=409, reason="checkpoint_incompatible")
        try:
            Sl.validate_event_budget(event, budgets or Sl.SliceBudgets())
            captured, _events_meta = E.capture_events(
                cp=cp, model=self.m, tok=self.tok, recorded=history.event_at,
                target_indices=target_indices, up_to_event_index=max_idx,
                budgets=budgets or Sl.SliceBudgets(),
            )
        except NormError:
            raise
        except Exception as exc:
            raise _err("failed", f"recorded norm event recapture failed: {type(exc).__name__}: {exc}", status=500, reason="record_failed")
        tensors: dict[tuple[str, int], torch.Tensor] = {}
        for ev in wanted_events:
            ei = int(ev["index"])
            t = captured.get(ei)
            if t is None:
                continue
            tt = t.detach().to("cpu").clone()
            if tt.dim() >= 2 and int(tt.shape[0]) == 1:
                tt = tt[0]
            tensors[(str(ev.get("operation")), int(ev.get("slot", -1)))] = tt
        if not tensors:
            raise _err("failed", "recorded event recapture returned no tensors", status=500, reason="record_capture_empty")
        Tpass = int(next(iter(tensors.values())).shape[0])
        selected_token = _int_field(p.get("token", p.get("token_index")), "token", default=Tpass - 1, min_v=0)
        if selected_token >= Tpass:
            raise _err("invalid_request", f"token index {selected_token} is outside recorded pass length {Tpass}", reason="token_out_of_range", token=selected_token, pass_length=Tpass)
        coord = _int_field(p.get("coord", p.get("hidden")), "coord", default=0, min_v=0)
        eps = p.get("epsilon", p.get("eps"))
        eps_req = _validate_epsilon(eps, "epsilon") if eps is not None and str(eps).strip() != "" else None
        proj_row = p.get("projection_row", p.get("proj_row"))
        proj_row_i = _int_field(proj_row, "projection_row", min_v=0) if proj_row is not None and str(proj_row).strip() != "" else None
        target = p.get("target_token_id")
        target_i = _int_field(target, "target_token_id", min_v=0) if target is not None and str(target).strip() != "" else None
        sel = {
            "path": path, "slot": slot, "token": selected_token, "coord": coord,
            "epsilon_requested": eps_req, "projection_row": proj_row_i, "target_token_id": target_i,
        }
        cap = {
            "tensors": tensors, "out": None, "logits": None,
            "weights": self.m.W, "knobs": dict(self.m.knobs),
            "norm_eps_overrides": dict(getattr(self.m, "norm_eps_overrides", {}) or {}) or None,
            "norm_kind": _norm_kind(self.m), "slots": slots, "context_len": Tpass,
            "dtype": torch.float32, "recorded_event_index": idx,
        }
        recorded_meta = {
            "event_index": idx, "operation": op, "norm_event_index": int(norm_ev["index"]),
            "norm_operation": str(norm_ev.get("operation")),
            "phase": event.get("phase"), "stage": event.get("stage"),
            "slot": ev_slot, "source_layer": ev_layer, "occurrence": ev_occ,
            "address": event.get("address"), "fingerprint": event.get("fingerprint"),
            "token_uids": list(event.get("token_uids") or []),
            "pass_length": Tpass, "captured_event_indices": sorted(target_indices),
            "checkpoint_id": getattr(cp, "id", None),
            "source_checkpoint_event": int(getattr(cp, "event_index", -1)),
            "workspace_overrides_ignored": bool(workspace_summary and (workspace_summary.get("active") or (workspace_summary.get("virtual_edits") or {}).get("branches") or (workspace_summary.get("virtual_edits") or {}).get("eps_overrides") or (workspace_summary.get("virtual_edits") or {}).get("gain_weights"))),
            "labels": {
                "recorded": "values recaptured from this recorded event on an isolated replay clone from the nearest checkpoint",
                "derivation": "arithmetic steps are derived from the recorded input/gain/epsilon and compared to the recorded normalized output",
                "parent": "recapture is read-only; parent control/session/weights/cache/history untouched",
            },
        }
        body = self._inspect_from_capture(
            cap, sel, workspace_summary=workspace_summary, control=control, history=history,
            pass_token_uids=list(event.get("token_uids") or []), recorded_meta=recorded_meta,
        )
        body["action"] = "inspect_recorded"
        body["recorded"] = recorded_meta
        body["selection"]["source"] = "recorded_event"
        body["warnings"] = list(body.get("warnings") or [])
        if recorded_meta["workspace_overrides_ignored"]:
            body["warnings"].append("recorded event values are the parent run values; isolated workspace virtual edits are not applied to recorded replay")
        if not (self.s.ctx and len(self.s.ctx) == Tpass):
            body["warnings"].append(f"recorded event recapture is a {Tpass}-token forward pass; token index is the pass-local token axis")
        return body

    # ------------------------------------------------------------- edit planning
    def _split_edit_and_inspect(self, params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
        return _split_edit_selection(params)

    def plan_edit(
        self,
        state: NormState | None,
        params: Mapping[str, Any] | None,
        *,
        inspect_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        model = self.m
        sess = self.s
        base = state or NormState()
        after = base.clone()
        edit_in, insp = self._split_edit_and_inspect(params)
        sel_defaults = dict(inspect_params or {})
        # inspect_params may carry path/slot as defaults for edit
        if "edit" in dict(params or {}) and isinstance((params or {}).get("edit"), Mapping):
            edit_in = copy.deepcopy(dict((params or {})["edit"]))
        kind_raw = edit_in.get("kind", edit_in.get("action", edit_in.get("type")))
        if not isinstance(kind_raw, str) or not kind_raw.strip():
            raise _err("invalid_request", "edit requires kind (gain, epsilon, branch_multiplier, bypass)", reason="missing_edit_kind")
        kind_key = kind_raw.strip().lower().replace("-", "_").replace(" ", "_")
        kind = {
            "gain": "gain", "weight_gain": "gain", "gain_weight": "gain",
            "epsilon": "epsilon", "eps": "epsilon",
            "branch_multiplier": "branch_multiplier", "multiplier": "branch_multiplier", "branch_mult": "branch_multiplier",
            "bypass": "bypass", "branch_bypass": "bypass",
        }.get(kind_key)
        if kind is None:
            raise _err("invalid_request", f"unknown norm edit kind {kind_raw!r}", reason="unknown_edit_kind", kind=kind_raw,
                       allowed=["gain", "epsilon", "branch_multiplier", "bypass"])
        slots = _slot_table(model, dict(model.knobs))
        base_summary: dict[str, Any] = {"kind": kind}
        undo: dict[str, Any] = {"kind": kind}
        if kind == "gain":
            path = _norm_path(edit_in.get("path", sel_defaults.get("path", "pre")))
            if path == "final":
                slot = -1
            else:
                slot_raw = edit_in.get("slot", sel_defaults.get("slot", 0))
                slot = _validate_slot(slots, slot_raw, default=0, required=True)
            geom = _path_geom(model, dict(model.knobs), slots, path, slot)
            gain_key = geom["gain_key"]
            if gain_key not in model.W:
                raise _err("not_found", f"gain weight {gain_key} not present in model", status=404, reason="gain_weight_missing", weight=gain_key)
            hidden_raw = edit_in.get("hidden", edit_in.get("coord", None))
            all_coords = hidden_raw is None or (isinstance(hidden_raw, str) and hidden_raw.strip().lower() in ("", "all", "*"))
            hidden = None if all_coords else _int_field(hidden_raw, "hidden", min_v=0, max_v=int(model.d) - 1)
            has_value = "value" in edit_in and edit_in.get("value") is not None
            has_factor = "factor" in edit_in and edit_in.get("factor") is not None
            if has_value and has_factor:
                raise _err("invalid_request", "gain edit accepts either value or factor, not both", reason="conflicting_parameters")
            if not has_value and not has_factor:
                raise _err("invalid_request", "gain edit requires value or factor", reason="missing_parameter", parameters=["value", "factor"])
            cur_vec = (after.gain_weights.get(gain_key) if gain_key in after.gain_weights else model.W[gain_key]).detach().to("cpu").float().clone()
            old_vec = cur_vec.clone()
            if has_value:
                val = _finite_float(edit_in.get("value"), "value")
                if hidden is None:
                    new_vec = torch.full_like(cur_vec, float(val))
                else:
                    new_vec = cur_vec.clone()
                    new_vec[hidden] = float(val)
                op_desc = f"set gain{' all' if hidden is None else f'[{hidden}]'} = {val:g}"
            else:
                fac = _finite_float(edit_in.get("factor"), "factor")
                if hidden is None:
                    new_vec = cur_vec * float(fac)
                else:
                    new_vec = cur_vec.clone()
                    new_vec[hidden] = new_vec[hidden] * float(fac)
                op_desc = f"multiply gain{' all' if hidden is None else f'[{hidden}]'} by {fac:g}"
            if not bool(torch.isfinite(new_vec.double()).all().item()):
                raise _err("invalid_request", "gain edit produced a nonfinite weight value", reason="nonfinite_result")
            prev_override = after.gain_weights[gain_key].clone() if gain_key in after.gain_weights else None
            after.gain_weights[gain_key] = new_vec.detach().to("cpu").float().clone()
            undo.update({"gain_key": gain_key, "prev_override": prev_override})
            before_val = _jnum(float(old_vec[hidden].item())) if hidden is not None else None
            after_val = _jnum(float(new_vec[hidden].item())) if hidden is not None else None
            changed = _delta_summary(new_vec, old_vec)
            base_summary = {
                "kind": "gain", "path": path, "slot": geom["slot"], "layer": geom["layer"], "occurrence": geom["occurrence"],
                "gain_key": gain_key, "hidden": hidden, "all_coordinates": hidden is None,
                "mode": "set" if has_value else "multiply",
                "value": _jnum(float(edit_in.get("value"))) if has_value else None,
                "factor": _jnum(float(edit_in.get("factor"))) if has_factor else None,
                "before": before_val, "after": after_val,
                "before_vector_summary": vec_summary(old_vec), "after_vector_summary": vec_summary(new_vec),
                "vector_delta": changed, "changed_count": changed["changed_count"],
                "label": f"gain · {op_desc}",
                "description": f"changes {gain_key} ({'all hidden coordinates' if hidden is None else f'hidden coord {hidden}'})",
            }
        elif kind == "epsilon":
            raw_val = edit_in.get("value", edit_in.get("epsilon", edit_in.get("eps")))
            eps_val = _validate_epsilon(raw_val, "value", dtype=torch.float32)
            path_raw = edit_in.get("path", None)
            global_flag = bool(edit_in.get("global", False))
            if path_raw is not None and str(path_raw).strip() != "" and not global_flag:
                path = _norm_path(path_raw)
                if path == "final":
                    slot = -1
                else:
                    slot_raw = edit_in.get("slot", sel_defaults.get("slot", 0))
                    slot = _validate_slot(slots, slot_raw, default=0, required=True)
                geom = _path_geom(model, dict(model.knobs), slots, path, slot)
                key = geom["eps_key"]
                prev = after.eps_overrides.get(key)
                after.eps_overrides[key] = float(eps_val)
                undo.update({"scope": "path", "eps_key": key, "prev_present": key in base.eps_overrides, "prev_value": prev})
                base_summary = {
                    "kind": "epsilon", "scope": "path", "path": path, "slot": geom["slot"], "layer": geom["layer"],
                    "occurrence": geom["occurrence"], "eps_key": key,
                    "value": _jnum(eps_val), "previous": _jnum(prev if prev is not None else float(model.knobs.get("rms_eps", 1e-5))),
                    "label": f"epsilon · set {path} norm ε = {eps_val:g}",
                    "description": f"sets epsilon for {path} normalization (slot {geom['slot']}, layer {geom['layer']})",
                }
            else:
                prev_knob = after.knobs.get("rms_eps")
                prev_live = float(model.knobs.get("rms_eps", 1e-5))
                after.knobs["rms_eps"] = float(eps_val)
                undo.update({"scope": "global", "prev_present": "rms_eps" in base.knobs, "prev_value": prev_knob})
                base_summary = {
                    "kind": "epsilon", "scope": "global", "path": None, "slot": None,
                    "value": _jnum(eps_val), "previous": _jnum(prev_knob if prev_knob is not None else prev_live),
                    "label": f"epsilon · set model rms_eps = {eps_val:g}",
                    "description": "sets the model-wide rms_eps knob for every normalization",
                }
        elif kind in ("branch_multiplier", "bypass"):
            branch = _norm_branch(edit_in.get("branch", sel_defaults.get("branch", "attn")))
            slot_raw = edit_in.get("slot", sel_defaults.get("slot", 0))
            slot = _validate_slot(slots, slot_raw, default=0, required=True)
            geom = _path_geom(model, dict(model.knobs), slots, "pre", slot)
            key = f"{slot}:{branch}"
            cur = copy.deepcopy(after.branches.get(key, {"mult": 1.0, "bypass": False}))
            prev_entry = copy.deepcopy(after.branches.get(key))
            if kind == "branch_multiplier":
                raw = edit_in.get("factor", edit_in.get("value", 1.0))
                fac = _finite_float(raw, "factor")
                before_mult = float(cur.get("mult", 1.0))
                cur["mult"] = float(fac)
                after.branches[key] = cur
                val = _jnum(fac)
                label = f"branch multiplier · {branch} slot {slot} × {fac:g}"
                desc = f"multiplies the {branch} residual branch at slot {slot} (layer {geom['layer']}, occurrence {geom['occurrence']}) by {fac:g}"
                before_eff = 0.0 if cur.get("bypass") else before_mult
                after_eff = 0.0 if cur.get("bypass") else float(fac)
                extra_meta = {"branch": branch, "slot": slot, "layer": geom["layer"], "occurrence": geom["occurrence"],
                              "factor": val, "before_mult": _jnum(before_mult), "after_mult": val,
                              "bypass": bool(cur.get("bypass", False)),
                              "effective_before": _jnum(before_eff), "effective_after": _jnum(after_eff)}
            else:
                raw_bypass = edit_in.get("bypass", edit_in.get("value", True))
                if isinstance(raw_bypass, bool):
                    bval = raw_bypass
                elif isinstance(raw_bypass, int) and raw_bypass in (0, 1):
                    bval = bool(raw_bypass)
                elif isinstance(raw_bypass, str) and raw_bypass.strip().lower() in ("true", "false", "1", "0"):
                    bval = raw_bypass.strip().lower() in ("true", "1")
                else:
                    raise _err("invalid_request", "bypass must be a boolean", reason="invalid_boolean", field="bypass")
                cur["bypass"] = bool(bval)
                if not cur["bypass"] and float(cur.get("mult", 1.0)) == 1.0:
                    after.branches.pop(key, None)
                else:
                    after.branches[key] = cur
                val = bool(cur.get("bypass"))
                label = f"bypass · {branch} branch slot {slot} {'bypassed' if val else 'restored'}"
                desc = f"{'bypasses' if val else 'restores'} the {branch} residual branch at slot {slot} (layer {geom['layer']}, occurrence {geom['occurrence']})"
                extra_meta = {"branch": branch, "slot": slot, "layer": geom["layer"], "occurrence": geom["occurrence"],
                              "bypass": bool(cur.get("bypass", False)), "before_bypass": bool((prev_entry or {}).get("bypass", False)),
                              "effective_before": _jnum(0.0 if (prev_entry or {}).get("bypass", False) else float((prev_entry or {}).get("mult", 1.0))),
                              "effective_after": _jnum(0.0 if cur.get("bypass") else float(cur.get("mult", 1.0)))}
            undo.update({"branch_key": key, "prev_entry": prev_entry})
            base_summary = {
                "kind": kind, "branch_key": key, **extra_meta,
                "value": val, "label": label, "description": desc,
                "warning": "bypass removes the branch contribution before the residual add; residual terms and angles reflect the candidate",
            }
        else:  # pragma: no cover
            raise _err("invalid_request", f"unsupported edit kind {kind!r}", reason="unknown_edit_kind")
        return {
            "edit": base_summary,
            "after_state": after,
            "undo": undo,
            "changed": not (after.summary() == base.summary()),
            "explain": {
                "kind": "derivation", "edit_kind": kind,
                "target": copy.deepcopy({k: v for k, v in base_summary.items() if k not in ("before_vector_summary", "after_vector_summary", "vector_delta")}),
                "would_mutate": {
                    "weights": bool(kind == "gain"),
                    "knobs": bool(kind == "epsilon" and base_summary.get("scope") == "global"),
                    "epsilon_path_override": bool(kind == "epsilon" and base_summary.get("scope") == "path"),
                    "branch_override": bool(kind in ("branch_multiplier", "bypass")),
                },
            },
        }

    def preview_from_plan(
        self,
        plan: Mapping[str, Any],
        base_state: NormState | None,
        inspect_params: Mapping[str, Any] | None,
        *,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
        mode_label: str = "preview",
    ) -> dict[str, Any]:
        edit_spec = plan["edit"]
        insp_in = dict(inspect_params or {})
        # defaults from edit spec
        defaults: dict[str, Any] = {}
        if edit_spec.get("path"):
            defaults["path"] = edit_spec["path"]
        if edit_spec.get("slot") is not None and int(edit_spec.get("slot", -1)) >= 0:
            defaults["slot"] = edit_spec["slot"]
        merged = {**defaults, **{k: v for k, v in insp_in.items() if v is not None and k in ("path", "slot", "token", "token_index", "coord", "epsilon", "projection_row", "target_token_id")}}
        base_cap = self._capture_for_state(base_state)
        slots = base_cap["slots"]
        sel = self._parse_inspect(merged, slots, defaults=defaults)
        after_cap = self._capture_for_state(plan["after_state"])
        base_body = self._inspect_from_capture(base_cap, sel, workspace_summary=None, control=control, history=history)
        after_body = self._inspect_from_capture(after_cap, sel, workspace_summary=None, control=control, history=history)
        # Target rank comparison (last-position logits) if context nonempty.
        target_id = sel.get("target_token_id")
        if target_id is None and base_cap.get("logits") is not None:
            target_id = int(torch.argmax(base_cap["logits"]).item())
        rb = _rank_info(base_cap.get("logits"), target_id)
        ra = _rank_info(after_cap.get("logits"), target_id)
        delta_rank = (int(ra["rank"]) - int(rb["rank"])) if (rb.get("available") and ra.get("available")) else None
        target_block = {
            "target": ({"token_id": int(target_id)} if target_id is not None else None),
            "before": rb, "after": ra, "delta_rank": delta_rank,
            "labels": {"rank": "derived exact 0-based rank from captured last-position logits before/after candidate edit"},
        }
        b_sel = base_body["selected_path"]
        a_sel = after_body["selected_path"]
        b_arith = b_sel["arithmetic"]
        a_arith = a_sel["arithmetic"]
        delta_scalar = None
        if isinstance(b_arith.get("normalized"), (int, float)) and isinstance(a_arith.get("normalized"), (int, float)):
            delta_scalar = float(a_arith["normalized"]) - float(b_arith["normalized"])
        focus = {
            "kind": "norm_path",
            "path": sel["path"], "slot": sel["slot"], "token": sel["token"], "coord": sel["coord"],
            "selected_coordinate": [int(sel["token"]), int(sel["coord"])],
            "before": {
                "arithmetic": b_arith,
                "normalized": b_arith.get("normalized"),
                "actual_normalized": b_arith.get("actual_normalized"),
                "input": b_sel["input"]["summary"],
                "normalized_summary": b_sel["normalized_output"]["summary"],
                "residual_terms": b_sel["residual_terms"],
                "next_projection": b_sel.get("next_projection"),
                "label": b_sel.get("kind"),
                "norm_enabled": b_sel.get("norm_enabled"),
            },
            "after": {
                "arithmetic": a_arith,
                "normalized": a_arith.get("normalized"),
                "actual_normalized": a_arith.get("actual_normalized"),
                "input": a_sel["input"]["summary"],
                "normalized_summary": a_sel["normalized_output"]["summary"],
                "residual_terms": a_sel["residual_terms"],
                "next_projection": a_sel.get("next_projection"),
                "label": a_sel.get("kind"),
                "norm_enabled": a_sel.get("norm_enabled"),
            },
            "delta": {
                "normalized_scalar": _jnum(delta_scalar) if delta_scalar is not None else None,
                "input_vector": None,
                "normalized_vector": None,
                "angle_change_deg": (
                    _jnum((a_sel["residual_terms"].get("angle") or {}).get("angle_deg") - (b_sel["residual_terms"].get("angle") or {}).get("angle_deg"))
                    if (a_sel["residual_terms"].get("angle") or {}).get("defined") and (b_sel["residual_terms"].get("angle") or {}).get("defined")
                    else None
                ),
            },
            "labels": {"before": "derived exact state before candidate edit", "after": "derived exact state after candidate edit (isolated forward; parent not mutated)"},
        }
        # normalize delta uses vectors in body? we don't keep tensors in body; compute from capture context?
        # recompute selected path contexts directly for vector deltas to stay exact.
        try:
            b_ctx = _path_context_values(base_cap, self.m, slots, sel["path"], sel["slot"], sel["token"], sel["coord"], sel.get("epsilon_requested"))
            a_ctx = _path_context_values(after_cap, self.m, slots, sel["path"], sel["slot"], sel["token"], sel["coord"], sel.get("epsilon_requested"))
            focus["delta"]["input_vector"] = _delta_summary(a_ctx["input_vec"], b_ctx["input_vec"])
            focus["delta"]["normalized_vector"] = _delta_summary(a_ctx["actual_normalized_vec"], b_ctx["actual_normalized_vec"])
        except Exception:
            pass
        # projection deltas
        proj_before = b_sel.get("next_projection")
        proj_after = a_sel.get("next_projection")
        proj_delta = None
        try:
            pb = (proj_before or {}).get("primary")
            pa = (proj_after or {}).get("primary")
            if pb and pa:
                proj_delta = {
                    "operation": pa.get("operation"),
                    "selected_projection_row": pa.get("selected_projection_row"),
                    "selected_input_value": _jnum(float(pa["selected_input_value"]) - float(pb["selected_input_value"])) if isinstance(pa.get("selected_input_value"), (int, float)) and isinstance(pb.get("selected_input_value"), (int, float)) else None,
                    "contribution": _jnum(float(pa["contribution"]) - float(pb["contribution"])) if isinstance(pa.get("contribution"), (int, float)) and isinstance(pb.get("contribution"), (int, float)) else None,
                    "output_value": _jnum(float(pa["output_value"]) - float(pb["output_value"])) if isinstance(pa.get("output_value"), (int, float)) and isinstance(pb.get("output_value"), (int, float)) else None,
                    "before": pb, "after": pa,
                    "labels": {"delta": "after - before derived projection contribution using captured normalized vectors"},
                }
        except Exception:
            proj_delta = None
        # slot ratio changes
        ratio_changes = []
        for rb_row, ra_row in zip(base_body.get("slot_ratios") or [], after_body.get("slot_ratios") or []):
            if rb_row.get("ratios") != ra_row.get("ratios") or rb_row.get("angles") != ra_row.get("angles") or rb_row.get("norms") != ra_row.get("norms"):
                ratio_changes.append({"slot": rb_row.get("slot"), "layer": rb_row.get("layer"), "occurrence": rb_row.get("occurrence"),
                                      "before": {"ratios": rb_row.get("ratios"), "angles": rb_row.get("angles"), "norms": rb_row.get("norms")},
                                      "after": {"ratios": ra_row.get("ratios"), "angles": ra_row.get("angles"), "norms": ra_row.get("norms")}})
        labels = {
            "preview": "derived exact calculation using isolated Model._forward_sequence candidate overrides; live parent session/control/model untouched",
            "parent": "candidate state is applied only in an isolated forward pass and restored; explicit commit required",
            "sampled": "noise: none in norm/branch edits (deterministic derived values)",
            "isolated_workspace": bool(control is not None),
        }
        warnings: list[str] = []
        if not edit_spec.get("label"):
            pass
        if edit_spec.get("kind") == "bypass" and edit_spec.get("bypass"):
            warnings.append("bypass sets branch contribution to zero; branch angle is undefined for zero-norm branch")
        if edit_spec.get("kind") == "epsilon" and edit_spec.get("scope") == "global":
            warnings.append("global epsilon edit changes every normalization path")
        body = {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "preview_edit",
            "mode_label": str(mode_label),
            "edit": copy.deepcopy(edit_spec),
            "focus": focus,
            "residual_terms": {"before": b_sel["residual_terms"], "after": a_sel["residual_terms"]},
            "next_projection": {"before": proj_before, "after": proj_after, "delta": proj_delta},
            "target_rank": target_block,
            "slot_ratios": {"before": base_body.get("slot_ratios"), "after": after_body.get("slot_ratios"), "changed_slots": ratio_changes},
            "paths": {"before": base_body.get("paths"), "after": after_body.get("paths")},
            "warnings": warnings,
            "parent_untouched": True, "read_only_preview": True, "requires_explicit_commit": True,
            "would_mutate": copy.deepcopy(plan["explain"]["would_mutate"]),
            "explain": copy.deepcopy(plan["explain"]),
            "bind": self.bind({"workspace_isolated": bool(control is not None)}),
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "inspect_selection": {
                "path": sel["path"], "slot": sel["slot"], "token": sel["token"], "coord": sel["coord"],
                "epsilon_requested": _jnum(sel["epsilon_requested"]) if sel.get("epsilon_requested") is not None else None,
            },
            "labels": labels,
        }
        return body

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        base_state: NormState | None = None,
        inspect_params: Mapping[str, Any] | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        edit_spec, insp_from_p = _split_edit_selection(params)
        insp = dict(insp_from_p)
        if inspect_params is not None:
            insp.update({k: v for k, v in dict(inspect_params).items() if v is not None})
        plan_params: dict[str, Any] = {"edit": edit_spec, "inspect": insp}
        plan = self.plan_edit(base_state, plan_params, inspect_params=insp)
        preview = self.preview_from_plan(plan, base_state, insp, workspace_summary=workspace_summary, control=control, history=history, mode_label=mode_label)
        return preview, plan

# --------------------------------------------------------------- workspaces
class NormWorkspaceLive:
    """Branch-scoped v1 workspace: reversible live gain/epsilon/branch edits."""

    def __init__(self, *, workspace_id: str, session: Any, model: Any, tok: Any, branch_key: str):
        self.workspace_id = workspace_id
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = branch_key
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> NormEngine:
        return NormEngine(self.s, self.m, self.tok)

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION,
            "workspace_id": self.workspace_id, "mode": "v1_branch_live", "branch_key": self.branch_key,
            "revision": int(self.revision), "seq": int(self.seq), "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries), "undo_count": len(self.undo_stack),
            "parent": {
                "kind": "v1_session", "branch": getattr(s, "branch", None), "run_id": getattr(s, "run_id", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "norm_kind": _norm_kind(m),
            },
            "updated_at": self.updated_at, "last_action": self.last_action,
            "labels": {
                "scope": "v1 branch workspace; committed gain/epsilon edits mutate live model state reversibly and branch edits add reversible branch interventions with undo/reset",
                "branch": "occurrence-slot branch edits bind to slot + layer occurrence; gain/epsilon weight/knob edits are model-global and visible to all branches until undone/reset",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None) -> dict[str, Any]:
        out = self.engine.inspect(params, workspace_summary=self.summary())
        out["session_revision"] = int(self.s.revision)
        out["session_sequence"] = self.s.sequence_fingerprint()
        out["cache_version"] = int(self.s.cache.version)
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None, *, history: Any = None) -> dict[str, Any]:
        op = str(op or "").strip().lower()
        if op == "inspect":
            return self.inspect(params)
        preview, _plan = self.engine.preview_edit(
            params or {}, base_state=None, workspace_summary=self.summary(), mode_label="v1_preview",
        )
        preview["workspace"] = self.summary()
        preview["parent_untouched"] = True
        preview["read_only_preview"] = True
        return preview

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, history: Any = None) -> dict[str, Any]:
        s, m, tok = self.s, self.m, self.tok
        eng = self.engine
        preview, plan = eng.preview_edit(params or {}, base_state=None, workspace_summary=self.summary(), mode_label="v1_commit")
        edit = plan["edit"]
        undo = plan["undo"]
        kind = edit["kind"]
        self.seq += 1
        entry_id = f"norm-edit-{self.seq}"
        if kind == "gain":
            key = edit["gain_key"]
            old_vec = m.W[key].detach().to("cpu").float().clone()
            new_vec = plan["after_state"].gain_weights[key].detach().to("cpu").float().clone()
            old_mod = key in m.modified
            was_original = False
            try:
                orig = m.original[key].float()
                was_original = bool(torch.equal(old_vec, orig))
            except Exception:
                was_original = False
            with torch.no_grad():
                m.W[key].copy_(new_vec.to(dtype=m.W[key].dtype, device=m.W[key].device))
            # sync modified flag
            try:
                orig = m.original[key].float()
                if bool(torch.equal(m.W[key].detach().float().cpu(), orig.cpu())):
                    m.modified.discard(key)
                else:
                    m.modified.add(key)
            except Exception:
                m.modified.add(key)
            s.weights_changed()
            undo_rec = {"kind": "gain", "entry_id": entry_id, "gain_key": key, "old_vec": old_vec, "old_modified": old_mod, "was_original": was_original}
            committed = {"scope": "gain", "gain_key": key, "hidden": edit.get("hidden"), "all_coordinates": bool(edit.get("all_coordinates")),
                         "live_branch_mutated": True, "parent_untouched": False, "model_modified": True}
            entry = {"id": entry_id, "kind": "gain", "label": edit["label"], "edit": copy.deepcopy(edit),
                     "gain_key": key, "hidden": edit.get("hidden")}
        elif kind == "epsilon":
            if edit.get("scope") == "path":
                key = edit["eps_key"]
                had = key in getattr(m, "norm_eps_overrides", {})
                prev = m.norm_eps_overrides.get(key) if had else None
                if not hasattr(m, "norm_eps_overrides"):
                    m.norm_eps_overrides = {}
                m.norm_eps_overrides[key] = float(edit["value"])
                s.weights_changed()
                undo_rec = {"kind": "epsilon_path", "entry_id": entry_id, "eps_key": key, "had": had, "prev": prev}
                committed = {"scope": "epsilon_path", "eps_key": key, "value": edit["value"], "live_branch_mutated": True, "parent_untouched": False}
                entry = {"id": entry_id, "kind": "epsilon", "scope": "path", "label": edit["label"], "edit": copy.deepcopy(edit), "eps_key": key}
            else:
                old_val = float(m.knobs.get("rms_eps", 1e-5))
                m.knobs["rms_eps"] = float(edit["value"])
                s.weights_changed()
                undo_rec = {"kind": "epsilon_global", "entry_id": entry_id, "old_value": old_val}
                committed = {"scope": "epsilon_global", "value": edit["value"], "previous": old_val, "live_branch_mutated": True, "parent_untouched": False}
                entry = {"id": entry_id, "kind": "epsilon", "scope": "global", "label": edit["label"], "edit": copy.deepcopy(edit)}
        else:  # branch_multiplier / bypass
            st = plan["after_state"].branches.get(edit["branch_key"], {"mult": 1.0, "bypass": False})
            iv = {
                "type": "branch", "branch": edit["branch"], "slot": int(edit["slot"]),
                "scale": float(st.get("mult", 1.0)), "factor": float(st.get("mult", 1.0)),
                "bypass": bool(st.get("bypass", False)),
                "layer": "all", "positions": "all", "source": "v1_norm_workspace",
            }
            created = s.add_intervention(iv)
            undo_rec = {"kind": "branch", "entry_id": entry_id, "intervention_id": int(created["id"])}
            committed = {"scope": "branch", "intervention_id": int(created["id"]), "branch": edit["branch"], "slot": int(edit["slot"]),
                         "mult": float(st.get("mult", 1.0)), "bypass": bool(st.get("bypass", False)),
                         "live_branch_mutated": True, "parent_untouched": False}
            entry = {"id": entry_id, "kind": edit["kind"], "label": edit["label"], "edit": copy.deepcopy(edit),
                     "intervention_id": int(created["id"]), "branch": edit["branch"], "slot": int(edit["slot"])}
        self.entries.append(entry)
        self.undo_stack.append(undo_rec)
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        return {
            **preview, "action": "apply_edit", "accepted": True, "committed": committed,
            "parent_untouched": False, "live_branch_mutated": True, "isolated": False,
            "workspace": self.summary(), "bind": eng.bind(), "command": {"id": command_id},
        }

    def undo(self, *, command_id: str) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in norm workspace", status=409, reason="undo_empty")
        s, m = self.s, self.m
        rec = self.undo_stack.pop()
        entry_id = rec.get("entry_id")
        reverted: dict[str, Any] = {"kind": rec["kind"], "entry_id": entry_id}
        if rec["kind"] == "gain":
            key = rec["gain_key"]
            with torch.no_grad():
                m.W[key].copy_(rec["old_vec"].to(dtype=m.W[key].dtype, device=m.W[key].device))
            if rec.get("old_modified"):
                m.modified.add(key)
            else:
                try:
                    orig = m.original[key].float()
                    if bool(torch.equal(m.W[key].detach().float().cpu(), orig.cpu())):
                        m.modified.discard(key)
                    else:
                        m.modified.add(key)
                except Exception:
                    m.modified.discard(key)
            s.weights_changed()
            reverted.update({"gain_key": key, "restored": True})
        elif rec["kind"] == "epsilon_global":
            m.knobs["rms_eps"] = float(rec["old_value"])
            s.weights_changed()
            reverted.update({"scope": "global", "restored_value": rec["old_value"]})
        elif rec["kind"] == "epsilon_path":
            key = rec["eps_key"]
            if rec.get("had"):
                m.norm_eps_overrides[key] = rec["prev"]
            else:
                m.norm_eps_overrides.pop(key, None)
            s.weights_changed()
            reverted.update({"scope": "path", "eps_key": key, "restored": True})
        elif rec["kind"] == "branch":
            iid = int(rec["intervention_id"])
            existed = any(int(iv.get("id", -1)) == iid for iv in s.interventions)
            if existed:
                s.remove_intervention(iid)
            reverted.update({"intervention_id": iid, "intervention_removed": existed})
        self.entries = [e for e in self.entries if e.get("id") != entry_id]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": reverted, "workspace": self.summary(), "bind": self.engine.bind(),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str) -> dict[str, Any]:
        s, m = self.s, self.m
        if not self.entries and not self.undo_stack:
            self.updated_at = time.time()
            self.last_action = "reset_noop"
            return {
                "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "reset", "accepted": True,
                "changed": False, "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id},
            }
        restored_weights: list[str] = []
        restored_knobs: list[str] = []
        removed_ivs: list[int] = []
        for rec in reversed(self.undo_stack):
            if rec["kind"] == "gain":
                key = rec["gain_key"]
                with torch.no_grad():
                    m.W[key].copy_(rec["old_vec"].to(dtype=m.W[key].dtype, device=m.W[key].device))
                restored_weights.append(key)
            elif rec["kind"] == "epsilon_global":
                m.knobs["rms_eps"] = float(rec["old_value"])
                restored_knobs.append("rms_eps")
            elif rec["kind"] == "epsilon_path":
                key = rec["eps_key"]
                if rec.get("had"):
                    m.norm_eps_overrides[key] = rec["prev"]
                else:
                    m.norm_eps_overrides.pop(key, None)
                restored_knobs.append(key)
            elif rec["kind"] == "branch":
                iid = int(rec["intervention_id"])
                if any(int(iv.get("id", -1)) == iid for iv in s.interventions):
                    s.interventions = [iv for iv in s.interventions if int(iv.get("id", -1)) != iid]
                    removed_ivs.append(iid)
        # sync modified flags for restored gain weights; recompute all from pristine copies.
        for key in set(restored_weights):
            try:
                orig = m.original[key].float()
                if bool(torch.equal(m.W[key].detach().float().cpu(), orig.cpu())):
                    m.modified.discard(key)
                else:
                    m.modified.add(key)
            except Exception:
                pass
        if restored_weights or restored_knobs:
            s.weights_changed()
        elif removed_ivs:
            s._iv_changed()
        self.entries.clear()
        self.undo_stack.clear()
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": True, "restored_weights": sorted(set(restored_weights)),
            "restored_knobs": sorted(set(restored_knobs)), "removed_interventions": sorted(set(removed_ivs)),
            "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id},
        }


class NormWorkspaceIsolated:
    """Control-scoped isolated candidate workspace (never mutates control/session/model)."""

    def __init__(self, *, control_id: str, session: Any, model: Any, tok: Any, branch_key: str):
        self.control_id = control_id
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = branch_key
        self.workspace_id = f"normws-{control_id}"
        self.state = NormState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> NormEngine:
        return NormEngine(self.s, self.m, self.tok)

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        gains = {}
        for key, vec in sorted(self.state.gain_weights.items()):
            live = m.W.get(key)
            gains[key] = {
                "override": True,
                "differs_from_live": bool(live is not None and not torch.equal(live.detach().float().cpu(), vec.detach().float().cpu())),
                "summary": vec_summary(vec),
                "live_summary": vec_summary(live) if live is not None else None,
                "delta": _delta_summary(vec, live) if live is not None else None,
            }
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION,
            "workspace_id": self.workspace_id, "mode": "control_isolated_virtual", "branch_key": self.branch_key,
            "revision": int(self.revision), "seq": int(self.seq), "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries), "undo_count": len(self.undo_stack),
            "virtual_edits": {
                "gain_weights": gains,
                "eps_overrides": copy.deepcopy(self.state.eps_overrides),
                "knobs": copy.deepcopy(self.state.knobs),
                "branches": copy.deepcopy(self.state.branches),
            },
            "parent": {
                "kind": "control", "control_id": self.control_id, "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at, "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual norm workspace: candidate gain weights, epsilon overrides and branch overrides affect only derived inspection/preview; live control, session, model weights, knobs and interventions are never mutated",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor on every request",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None, *, history: Any = None, control: Mapping[str, Any] | None = None, budgets: Any = None) -> dict[str, Any]:
        p = dict(params or {})
        if p.get("event_index") is not None and str(p.get("event_index")).strip() != "":
            return self.engine.inspect_recorded(
                p, history=history, workspace_summary=self.summary(), control=control, budgets=budgets,
            )
        return self.engine.inspect(
            params, state=self.state, workspace_summary=self.summary(), history=history,
        )

    def preview(self, op: str, params: Mapping[str, Any] | None, *, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        op = str(op or "").strip().lower()
        if op == "inspect":
            out = self.inspect(params, history=history, control=control)
            if control is not None:
                out["control"] = copy.deepcopy(dict(control))
            return out
        if op in ("preview", "preview_edit", "edit"):
            edit_spec, insp = _split_edit_selection(params)
            plan = self.engine.plan_edit(self.state, {"edit": edit_spec, "inspect": insp}, inspect_params=insp)
            preview = self.engine.preview_from_plan(
                plan, self.state, insp,
                workspace_summary=self.summary(), control=control, history=history, mode_label="control_preview",
            )
            return preview
        if op in ("undo", "reset"):
            raise _err("invalid_request", f"op {op!r} is a workspace command, not a read-only preview", reason="unsupported_op")
        raise _err("invalid_request", f"unsupported control norm preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        edit_spec, insp = _split_edit_selection(params)
        plan = self.engine.plan_edit(self.state, {"edit": edit_spec, "inspect": insp}, inspect_params=insp)
        preview = self.engine.preview_from_plan(
            plan, self.state, insp,
            workspace_summary=self.summary(), control=control, history=history, mode_label="control_apply_isolated",
        )
        self.seq += 1
        entry_id = f"norm-v-{self.seq}"
        undo_rec = copy.deepcopy(plan["undo"])
        undo_rec["entry_id"] = entry_id
        self.state = plan["after_state"].clone()
        self.undo_stack.append(undo_rec)
        edit = plan["edit"]
        entry = {
            "id": entry_id, "kind": edit["kind"], "label": edit["label"],
            "edit": copy.deepcopy(edit), "virtual_override": True,
            "scope": edit.get("scope") or ("branch" if edit["kind"] in ("branch_multiplier", "bypass") else edit["kind"]),
        }
        if edit["kind"] == "gain":
            entry["gain_key"] = edit["gain_key"]; entry["hidden"] = edit.get("hidden")
        if edit.get("eps_key"):
            entry["eps_key"] = edit["eps_key"]
        if edit.get("branch_key"):
            entry["branch_key"] = edit["branch_key"]
        self.entries.append(entry)
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        preview = {
            **preview, "action": "apply_edit", "accepted": True,
            "committed": {"scope": entry["scope"], "virtual_override": True, "parent_untouched": True, "workspace_only": True},
            "parent_untouched": True, "isolated": True, "live_branch_mutated": False,
            "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
            "command": {"id": command_id},
        }
        return preview

    def undo(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated norm workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        entry_id = rec.get("entry_id")
        st = self.state.clone()
        reverted: dict[str, Any] = {"kind": rec["kind"], "entry_id": entry_id}
        if rec["kind"] == "gain":
            key = rec["gain_key"]
            if rec.get("prev_override") is None:
                st.gain_weights.pop(key, None)
                reverted["restored"] = "live_model_value"
            else:
                st.gain_weights[key] = rec["prev_override"].detach().to("cpu").float().clone()
                reverted["restored"] = "previous_override"
            reverted["gain_key"] = key
        elif rec["kind"] == "epsilon":
            if rec.get("scope") == "path":
                key = rec["eps_key"]
                if rec.get("prev_present"):
                    st.eps_overrides[key] = float(rec["prev_value"])
                else:
                    st.eps_overrides.pop(key, None)
                reverted.update({"scope": "path", "eps_key": key, "restored": True})
            else:
                if rec.get("prev_present"):
                    st.knobs["rms_eps"] = rec["prev_value"]
                else:
                    st.knobs.pop("rms_eps", None)
                reverted.update({"scope": "global", "restored": True})
        else:
            key = rec["branch_key"]
            if rec.get("prev_entry") is None:
                st.branches.pop(key, None)
            else:
                st.branches[key] = copy.deepcopy(rec["prev_entry"])
            reverted.update({"branch_key": key, "restored": True})
        self.state = st
        self.entries = [e for e in self.entries if e.get("id") != entry_id]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": reverted, "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = NormState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": changed, "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class NormManager:
    """Branch-scoped v1 norm workspaces + idempotent command handling."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, NormWorkspaceLive]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> NormWorkspaceLive:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown norm workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = NormWorkspaceLive(
                workspace_id=f"normws-v1-{key}", session=self.s, model=self.m, tok=self.tok, branch_key=key,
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
            return {
                "schema": NORM_SCHEMA, "version": NORM_VERSION, "ok": True,
                "workspace": ws.summary(), "bind": ws.engine.bind(),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "architecture": {
                    "kind": _norm_kind(self.m),
                    "layer_norm_supported": bool(_norm_kind(self.m) == "layernorm"),
                    "mean_subtraction": bool(_norm_kind(self.m) == "layernorm"),
                    "bias": bool(_norm_kind(self.m) == "layernorm"),
                    "order": _order_for(self.m, self.m.knobs),
                    "hidden_size": int(self.m.d),
                    "model_epsilon": _jnum(float(self.m.knobs.get("rms_eps", 1e-5))),
                    "norm_eps_overrides": copy.deepcopy(getattr(self.m, "norm_eps_overrides", {}) or {}),
                },
                "labels": {"state": "read-only v1 branch workspace state bound to returned session revision"},
            }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        return ws.inspect(params)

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
                raise _err("stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                           status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected)
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                           status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s)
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for norm workspace commands", reason="missing_command_id")
        op = str(body.get("op") or "").strip().lower()
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
        }
        with self.s.lock:
            ws = self.workspace(body.get("workspace_id"))
            fp_payload = {
                "op": op, "params": copy.deepcopy(dict(params)),
                "workspace_id": ws.workspace_id,
                "expected_revision": body.get("expected_revision"),
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            log = self._commands.setdefault(ws.workspace_id, OrderedDict())
            if command_id in log:
                old_fp, stored = log[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different norm workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err("stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                           status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected)
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                           status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s)
            if op in ("edit", "apply_edit"):
                out = ws.apply_edit(params, command_id=command_id)
            elif op == "undo":
                out = ws.undo(command_id=command_id)
            elif op == "reset":
                out = ws.reset(command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown norm workspace command op {op!r}", reason="unknown_op")
            out["schema"] = NORM_SCHEMA
            out["version"] = NORM_VERSION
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
