"""Ticket 14 · exact rotary-pair (RoPE) workbench.

Authoritative position / rotary-pair math runs in Python over the real
``Model._forward_sequence`` via :func:`lab.norms.capture_forward` with an
isolated ``positions_override`` and candidate knobs (base, scaling, enabled).
The browser only renders backend-derived pages; it never computes model math.

Reused pieces from earlier tickets:

* ``Norm.capture_forward`` with ``capture_ops`` / layout capture, plus an
  isolated positions override (never mutates the live session positions);
* ``QkvEngine`` head mapping (query head -> shared KV group), pre/post
  positional values and live cache source metadata;
* isolated virtual workspace edit patterns (preview / apply / undo / reset)
  for both the control-scoped and v1 branch-scoped workspaces.

Every candidate capture recomputes a full fresh forward pass (never reads the
live KV cache), so stale cached keys can never mix into displayed values by
default.  Cache regeneration requirements are reported explicitly.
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

POSITION_SCHEMA = "glassbox.v2.position"
POSITION_VERSION = 1
POSITION_PROJECTIONS = ("q_proj", "k_proj")
POSITION_CAPTURE_OPS = set(Qkv.CAPTURE_OPS) | {"position_setup"}
_ROPE_KNOBS = ("rope_theta", "rope_scale", "use_rope")


def _is_learned_position_model(model: Any) -> bool:
    if bool(getattr(model, "supports_rope", True)) is False:
        return True
    return str(getattr(model, "position_scheme", "rope") or "rope") == "learned_absolute_table"


def _learned_position_meta(model: Any) -> dict[str, Any]:
    table_key = None
    fn = getattr(model, "position_weight_key", None)
    if callable(fn):
        try:
            table_key = str(fn())
        except Exception:
            table_key = None
    table_rows = int(getattr(model, "P", 0) or (model.cfg.get("max_position_embeddings") if isinstance(getattr(model, "cfg", None), Mapping) else 0) or 0)
    embed_key = None
    efn = getattr(model, "embed_weight_key", None)
    if callable(efn):
        try:
            embed_key = str(efn())
        except Exception:
            embed_key = None
    reason = str(getattr(model, "rope_disabled_reason", None) or getattr(model, "cfg", {}).get("rope_disabled_reason") or
                 "GPT-2 uses learned absolute position embeddings (wpe[position]); RoPE controls are disabled.")
    return {"position_scheme": "learned_absolute_table", "table_key": table_key, "table_rows": table_rows,
            "embed_key": embed_key, "rope_disabled_reason": reason}

# Float32 comparison tolerances (captured values come from float32 forward math).
_TOL = 2e-5
_NORM_TOL = 2e-5
_INVARIANCE_ATOL = 2e-4
_INVARIANCE_RTOL = 1e-4


class PositionError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> PositionError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return PositionError(code, message, status=status, details=d)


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
        return "nan"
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


def _close(a: float, b: float, *, atol: float = _TOL, rtol: float = _TOL) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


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


def _bool_value(raw: Any, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes", "on", "enabled"):
            return True
        if s in ("false", "0", "no", "off", "disabled"):
            return False
    raise _err("invalid_request", f"{field_name} must be a boolean", reason="invalid_boolean", field=field_name)


def _state_digest(state: "PositionState") -> str:
    return _canonical(state.summary())


# --------------------------------------------------------------- rope policy
_PROBE_CACHE: dict[int, tuple[str, dict[str, Any]]] = {}


def _probe_key(model: Any) -> str:
    cfg = getattr(model, "cfg", {}) or {}
    try:
        cfg_s = repr(sorted((str(k), repr(v)) for k, v in cfg.items()))
    except Exception:
        cfg_s = repr(cfg)
    fn = getattr(type(model), "apply_rope", None)
    return f"{getattr(model, 'path', '')}|{getattr(model, 'dh', None)}|{cfg_s}|{id(fn)}"


def probe_rope_policy(model: Any) -> dict[str, Any]:
    """Probe the actual ``model.apply_rope`` pairing layout and config policies.

    The probe applies the model's real rotation to basis vectors, verifies the
    discovered 2-D pair rotation against random vectors, and reports any
    configured-but-unsupported policies.  Pair layout is never assumed.
    """
    key = _probe_key(model)
    cached = _PROBE_CACHE.get(id(model))
    if cached is not None and cached[0] == key:
        return copy.deepcopy(cached[1])
    if _is_learned_position_model(model):
        meta = _learned_position_meta(model)
        dh = int(getattr(model, "dh", 0) or 0)
        policy = {
            "supported": False,
            "pairing_verified": False,
            "convention": "learned_absolute_table",
            "convention_label": "learned absolute position table wpe[position] (no rotation)",
            "non_interleaved": False,
            "orientation": "none",
            "orientation_label": "not applicable (learned position lookup)",
            "d_head": dh,
            "pairs": [],
            "pair_count": 0,
            "frequency_count": 0,
            "rotary_dims": [],
            "rotary_dim": 0,
            "pass_through_dims": list(range(dh)),
            "partial_rotary": False,
            "partial_rotary_supported": False,
            "unknown_dims": [],
            "position_scheme": meta["position_scheme"],
            "position_table_key": meta["table_key"],
            "position_table_rows": meta["table_rows"],
            "requested_policy": {"model_type": (getattr(model, "cfg", {}) or {}).get("model_type")},
            "supported_knobs": [],
            "missing_knobs": [k for k in _ROPE_KNOBS if k not in (getattr(model, "knobs", {}) or {})],
            "unsupported_policies": [
                {"code": "rope_unsupported_learned_positions", "reason": "learned_absolute_positions",
                 "detail": meta["rope_disabled_reason"]},
            ],
            "rope_disabled_reason": meta["rope_disabled_reason"],
            "labels": {
                "pairing": "not applicable: GPT-2 adds a learned position vector wpe[position] before block 0 instead of rotating q/k",
                "policies": "RoPE controls are disabled with an explicit reason for learned-position models",
            },
        }
        _PROBE_CACHE[id(model)] = (key, copy.deepcopy(policy))
        return policy
    dh = int(getattr(model, "dh", 0) or 0)
    cfg = dict(getattr(model, "cfg", {}) or {})
    knobs = dict(getattr(model, "knobs", {}) or {})
    half = dh // 2
    pairs: list[dict[str, Any]] = []
    rotated_dims: list[int] = []
    pass_through_dims: list[int] = []
    unknown_dims: list[int] = []
    verified = dh > 0 and dh % 2 == 0
    probe_error: str | None = None
    with torch.no_grad():
        if verified:
            try:
                x = torch.zeros(1, dh, 1, dh)
                for j in range(dh):
                    x[0, j, 0, j] = 1.0
                cos0 = torch.zeros(1, dh)
                sin1 = torch.ones(1, dh)
                y = model.apply_rope(x, cos0, sin1)[0, :, 0, :].double()  # row j = response to e_j
                partner: dict[int, tuple[int, int] | None | str] = {}
                for j in range(dh):
                    row = y[j]
                    nz = [(int(k), float(row[k].item())) for k in range(dh) if abs(float(row[k].item())) > 1e-6]
                    if len(nz) == 1 and nz[0][0] == j and abs(nz[0][1] - 1.0) < 1e-5:
                        partner[j] = None  # identity under sin=1 probe => pass-through
                    elif len(nz) == 1 and nz[0][0] != j and abs(abs(nz[0][1]) - 1.0) < 1e-5:
                        partner[j] = (nz[0][0], 1 if nz[0][1] > 0 else -1)
                    else:
                        partner[j] = "unknown"
                used: set[int] = set()
                for j in range(dh):
                    pj = partner.get(j)
                    if pj is None:
                        pass_through_dims.append(j)
                        continue
                    if pj == "unknown" or not isinstance(pj, tuple):
                        unknown_dims.append(j)
                        continue
                    k, _sign = pj
                    if k in used:
                        # Already paired from the other member (or a duplicate pairing).
                        continue
                    if k == j:
                        unknown_dims.append(j)
                        continue
                    pk = partner.get(k)
                    if not isinstance(pk, tuple) or pk[0] != j or pk[1] != -_sign:
                        unknown_dims.append(j)
                        continue
                    d0, d1 = (j, k) if j < k else (k, j)
                    p0 = partner[d0]
                    p1 = partner[d1]
                    if not isinstance(p0, tuple) or not isinstance(p1, tuple):
                        unknown_dims.append(j)
                        continue
                    # frequency index from the model's duplicated cos/sin layout: dim d -> k = d % half
                    f0 = d0 % half if half > 0 else 0
                    f1 = d1 % half if half > 0 else 0
                    freq_idx = f0 if f0 == f1 else None
                    pairs.append({
                        "pair_index": len(pairs),
                        "frequency_index": freq_idx,
                        "dims": [int(d0), int(d1)],
                        "x0_to_d1": int(p0[1]),
                        "x1_to_d0": int(p1[1]),
                    })
                    rotated_dims.extend([int(d0), int(d1)])
                    used.add(j)
                    used.add(k)
                pairs.sort(key=lambda p: (p["frequency_index"] if p["frequency_index"] is not None else 10**9, p["dims"][0]))
                for i, p in enumerate(pairs):
                    p["pair_index"] = i
                rotated_dims = sorted(rotated_dims)
                # Reconcile pass-through dims: verify they stay identity under a nontrivial cos/sin probe.
                for j in list(pass_through_dims):
                    if j in rotated_dims:
                        pass_through_dims.remove(j)
                if pass_through_dims:
                    xj = torch.zeros(1, 1, 1, dh)
                    xj[0, 0, 0, j] = 1.0
                    yy = model.apply_rope(xj, torch.full((1, dh), 0.7), torch.full((1, dh), 0.3))[0, 0, 0].double()
                    if not (abs(float(yy[j].item()) - 1.0) <= 2e-5 and float(yy.clone().index_fill_(0, torch.tensor([j]), 0.0).abs().max().item()) <= 2e-5):
                        # not a simple pass-through; mark unknown for policy purposes
                        unknown_dims.append(j)
                # Verify discovered pair rotation against actual apply_rope on random vectors.
                if pairs:
                    g = torch.Generator().manual_seed(1414)
                    for trial in range(3):
                        xr = torch.randn(1, 1, 1, dh, generator=g)
                        cp = torch.rand(1, len(pairs), generator=g) * 2.0 - 1.0
                        sp = torch.rand(1, len(pairs), generator=g) * 2.0 - 1.0
                        c = torch.zeros(1, dh)
                        s = torch.zeros(1, dh)
                        for p in pairs:
                            d0, d1 = p["dims"]
                            col = p["pair_index"]
                            c[0, d0] = c[0, d1] = cp[0, col]
                            s[0, d0] = s[0, d1] = sp[0, col]
                        c = c.repeat(1, 1)
                        s = s.repeat(1, 1)
                        y_actual = model.apply_rope(xr, c, s)[0, 0, 0].double()
                        x_row = xr[0, 0, 0].double()
                        y_derived = torch.empty(dh, dtype=torch.float64)
                        for p in pairs:
                            d0, d1 = p["dims"]
                            cv = float(c[0, d0].item())
                            sv = float(s[0, d0].item())
                            if abs(float(c[0, d1].item()) - cv) > 1e-5 or abs(float(s[0, d1].item()) - sv) > 1e-5:
                                verified = False
                            x0, x1 = float(x_row[d0].item()), float(x_row[d1].item())
                            y_derived[d0] = cv * x0 + (p["x1_to_d0"] * sv) * x1
                            y_derived[d1] = (p["x0_to_d1"] * sv) * x0 + cv * x1
                        for j in pass_through_dims:
                            y_derived[j] = x_row[j]
                        if float((y_derived - y_actual).abs().max().item()) > 2e-5:
                            verified = False
                else:
                    verified = False
            except Exception as exc:  # pragma: no cover - defensive probe
                verified = False
                probe_error = f"{type(exc).__name__}: {exc}"
        else:
            verified = False
            probe_error = "d_head must be a positive even integer"
    if unknown_dims or any(p.get("frequency_index") is None for p in pairs):
        verified = False
    if not pass_through_dims and not rotated_dims:
        verified = False

    def _is_interleaved(plist: Sequence[Mapping[str, Any]]) -> bool:
        return bool(plist) and all(p["dims"][1] - p["dims"][0] == 1 and p["dims"][0] % 2 == 0 for p in plist)

    def _is_split_half(plist: Sequence[Mapping[str, Any]]) -> bool:
        return bool(plist) and all(p["dims"][1] - p["dims"][0] == half and p["dims"][0] < half for p in plist)

    partial = len(rotated_dims) < dh
    if _is_split_half(pairs):
        convention = "partial_rotate_half_split_halves" if partial else "rotate_half_split_halves"
        convention_label = (
            "rotate_half (split halves, non-interleaved): pair i = (i, i + d_head/2)"
            if not partial
            else "partial rotate_half (split halves, non-interleaved)"
        )
    elif _is_interleaved(pairs):
        convention = "partial_interleaved_adjacent_pairs" if partial else "interleaved_adjacent_pairs"
        convention_label = "interleaved adjacent pairs: pair i = (2i, 2i+1)"
    else:
        convention = "partial_custom_pairs" if partial else "custom_2d_pairs"
        convention_label = "custom 2-D rotation pairs probed from Model.apply_rope"
    if all(p["x0_to_d1"] == 1 and p["x1_to_d0"] == -1 for p in pairs):
        orientation = "standard_ccw"
        orientation_label = "y0 = cos*x0 - sin*x1; y1 = sin*x0 + cos*x1 (columns [x0, x1])"
    elif all(p["x0_to_d1"] == -1 and p["x1_to_d0"] == 1 for p in pairs):
        orientation = "reverse_cw"
        orientation_label = "y0 = cos*x0 + sin*x1; y1 = -sin*x0 + cos*x1 (columns [x0, x1])"
    else:
        orientation = "mixed_sign_pairs"
        orientation_label = "per-pair sign orientation probed from Model.apply_rope"

    unsupported: list[dict[str, Any]] = []
    requested: dict[str, Any] = {
        "rope_interleaved": cfg.get("rope_interleaved"),
        "rope_scaling": cfg.get("rope_scaling"),
        "partial_rotary_factor": cfg.get("partial_rotary_factor"),
        "partial_rotary_dim": cfg.get("partial_rotary_dim", cfg.get("rotary_dim")),
        "rope_type": cfg.get("rope_type"),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
    }
    applied_scaling = getattr(model, "rope_scaling", None)
    linear_scaling_applied = (
        isinstance(applied_scaling, Mapping)
        and str(applied_scaling.get("type") or applied_scaling.get("rope_type") or "").lower() == "linear"
        and float(applied_scaling.get("factor", 1.0) or 1.0) > 0
    )
    if cfg.get("rope_scaling") not in (None, {}, False) and not linear_scaling_applied:
        unsupported.append({
            "code": "unsupported_rope_scaling",
            "requested": copy.deepcopy(cfg.get("rope_scaling")),
            "detail": "Model.forward applies plain RoPE (inv_freq = base^(-2i/d_head)); configured rope_scaling (linear/ntk/yarn/llama3 variants) is not implemented and is not applied.",
        })
    if bool(cfg.get("rope_interleaved", False)) and not _is_interleaved(pairs):
        unsupported.append({
            "code": "rope_interleaved_config_mismatch",
            "requested": True,
            "actual_convention": convention,
            "detail": "config requests interleaved pairs, but Model.apply_rope actually rotates split halves (probed and verified); the workbench follows the actual implementation.",
        })
    if cfg.get("rope_interleaved") is False and _is_interleaved(pairs):
        unsupported.append({
            "code": "rope_interleaved_config_mismatch",
            "requested": False,
            "actual_convention": convention,
            "detail": "config says non-interleaved, but Model.apply_rope actually rotates adjacent pairs; the workbench follows the actual implementation.",
        })
    req_partial = None
    if cfg.get("partial_rotary_factor") is not None:
        try:
            req_partial = int(round(dh * float(cfg.get("partial_rotary_factor"))))
            if req_partial % 2:
                req_partial += 1
        except Exception:
            req_partial = None
    if cfg.get("partial_rotary_dim", cfg.get("rotary_dim")) is not None:
        try:
            req_partial = int(cfg.get("partial_rotary_dim", cfg.get("rotary_dim")))
        except Exception:
            pass
    if req_partial is not None and req_partial != len(rotated_dims):
        unsupported.append({
            "code": "partial_rotary_policy_mismatch",
            "requested_rotary_dims": req_partial,
            "actual_rotary_dims": len(rotated_dims),
            "detail": f"config declares {req_partial} rotary dims, but Model.apply_rope actually rotates {len(rotated_dims)} of {dh} dims; the workbench reports the actual probed layout.",
        })
    if not verified:
        unsupported.append({
            "code": "unverified_rope_layout",
            "detail": probe_error or "the probed pairing layout did not match a verified 2-D rotation over Model.apply_rope.",
        })
    missing_knobs = [k for k in _ROPE_KNOBS if k not in knobs]
    if missing_knobs:
        unsupported.append({
            "code": "unsupported_rope_knobs",
            "missing_knobs": missing_knobs,
            "detail": f"model exposes no {missing_knobs} knob; related edits are rejected as unsupported_model_policy.",
        })
    policy = {
        "supported": bool(verified and not unknown_dims),
        "pairing_verified": bool(verified),
        "probe_error": probe_error,
        "convention": convention,
        "convention_label": convention_label,
        "non_interleaved": not _is_interleaved(pairs),
        "orientation": orientation,
        "orientation_label": orientation_label,
        "d_head": dh,
        "pairs": pairs,
        "pair_count": len(pairs),
        "frequency_count": len(pairs),
        "rotary_dims": rotated_dims,
        "rotary_dim": len(rotated_dims),
        "pass_through_dims": pass_through_dims,
        "partial_rotary": bool(partial),
        "partial_rotary_supported": bool(partial and verified),
        "unknown_dims": unknown_dims,
        "requested_policy": requested,
        "supported_knobs": [k for k in _ROPE_KNOBS if k in knobs],
        "missing_knobs": missing_knobs,
        "unsupported_policies": unsupported,
        "labels": {
            "pairing": "pairing layout, orientation and pass-through dims are probed from the real Model.apply_rope on basis and random vectors; never assumed from config",
            "policies": "configured but unimplemented scaling/partial/interleaved policies are listed as unsupported and not silently applied",
            "partial": "rotary_dim counts dimensions actually rotated; pass-through dims are left untouched by the probed transform",
        },
    }
    _PROBE_CACHE[id(model)] = (key, copy.deepcopy(policy))
    if len(_PROBE_CACHE) > 64:
        for old in list(_PROBE_CACHE.keys())[:32]:
            _PROBE_CACHE.pop(old, None)
    return policy


# ------------------------------------------------------------------ state
@dataclass
class PositionState:
    """Isolated virtual position/RoPE overrides (never mutate live state)."""

    pos_offset: int | None = None
    positions: dict[int, float] = field(default_factory=dict)  # token uid -> absolute position override
    rope_scale: float | None = None
    rope_theta: float | None = None
    use_rope: bool | None = None

    def clone(self) -> "PositionState":
        return PositionState(
            pos_offset=None if self.pos_offset is None else int(self.pos_offset),
            positions={int(k): float(v) for k, v in self.positions.items()},
            rope_scale=None if self.rope_scale is None else float(self.rope_scale),
            rope_theta=None if self.rope_theta is None else float(self.rope_theta),
            use_rope=None if self.use_rope is None else bool(self.use_rope),
        )

    def is_empty(self) -> bool:
        return self.pos_offset is None and not self.positions and self.rope_scale is None and self.rope_theta is None and self.use_rope is None

    def summary(self) -> dict[str, Any]:
        return {
            "pos_offset": self.pos_offset,
            "positions": {str(k): float(v) for k, v in sorted(self.positions.items())},
            "rope_scale": self.rope_scale,
            "rope_theta": self.rope_theta,
            "use_rope": self.use_rope,
            "override_count": sum([
                1 if self.pos_offset is not None else 0,
                len(self.positions),
                1 if self.rope_scale is not None else 0,
                1 if self.rope_theta is not None else 0,
                1 if self.use_rope is not None else 0,
            ]),
        }


def _effective_knobs(model: Any, state: PositionState) -> dict[str, Any]:
    kn = dict(model.knobs)
    if state.rope_scale is not None:
        kn["rope_scale"] = float(state.rope_scale)
    if state.rope_theta is not None:
        kn["rope_theta"] = float(state.rope_theta)
    if state.use_rope is not None:
        kn["use_rope"] = bool(state.use_rope)
    return kn


def _effective_positions(session: Any, state: PositionState) -> tuple[list[float], list[dict[str, Any]], int, int]:
    live_offset = int(getattr(session, "pos_offset", 0) or 0)
    eff_offset = int(state.pos_offset) if state.pos_offset is not None else live_offset
    positions: list[float] = []
    metas: list[dict[str, Any]] = []
    for i, t in enumerate(list(getattr(session, "ctx", []) or [])):
        uid = int(t.get("uid", -1))
        live_custom = t.get("pos")
        live_pos = float(session.eff_pos(i))
        default_pos = float(i + eff_offset)
        if uid in state.positions:
            val = float(state.positions[uid])
            source = "workspace_position_override"
            override_present = True
            override_value = val
        elif live_custom is not None:
            val = float(live_custom)
            source = "live_custom_position"
            override_present = False
            override_value = None
        else:
            val = default_pos
            source = "index_plus_offset"
            override_present = False
            override_value = None
        positions.append(val)
        metas.append({
            "token_index": i,
            "uid": uid,
            "live_position": live_pos,
            "live_custom_position": None if live_custom is None else float(live_custom),
            "default_position": default_pos,
            "position": val,
            "position_source": source,
            "override_present": override_present,
            "override_value": override_value,
        })
    return positions, metas, live_offset, eff_offset


def _split_edit_selection(params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    p = dict(params or {})
    edit_raw = p.get("edit")
    if isinstance(edit_raw, Mapping):
        edit = dict(edit_raw)
    else:
        edit = {k: v for k, v in p.items() if k not in ("inspect",)}
    inspect = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {}
    if not inspect:
        zero_keys = (
            "projection", "slot", "token", "head", "dim", "pair_index", "pair", "freq",
            "frequency_index", "dot_token", "partner_token", "component", "heat_rows", "heat_start",
        )
        inspect = {k: v for k, v in p.items() if k in zero_keys}
    return edit, inspect


# ------------------------------------------------------------------ engine
class PositionEngine:
    """Authoritative rotary-pair inspection + isolated candidate edit planner."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self.qkv = Qkv.QkvEngine(session, model, tok)

    # ------------------------------------------------------------- binding
    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = self.qkv.bind()
        out["pos_offset"] = int(getattr(self.s, "pos_offset", 0) or 0)
        if _is_learned_position_model(self.m):
            meta = _learned_position_meta(self.m)
            out.update({
                "rope_theta": None,
                "rope_scale": None,
                "use_rope": False,
                "position_scheme": meta["position_scheme"],
                "position_table_key": meta["table_key"],
                "position_table_rows": meta["table_rows"],
                "rope_disabled_reason": meta["rope_disabled_reason"],
                "supported_knobs": [],
            })
        else:
            out["rope_theta"] = _jnum(float(self.m.knobs.get("rope_theta")))
            out["rope_scale"] = _jnum(float(self.m.knobs.get("rope_scale", 1.0)))
            out["use_rope"] = bool(self.m.knobs.get("use_rope", True))
            out["position_scheme"] = "rope"
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def policy(self) -> dict[str, Any]:
        return probe_rope_policy(self.m)

    # ------------------------------------------------------------- capture
    def _capture(
        self,
        state: PositionState,
        *,
        positions: Sequence[float] | None = None,
        knobs: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
        s, m = self.s, self.m
        if not list(getattr(s, "ctx", []) or []):
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting positions/RoPE", reason="empty_context")
        eff_positions, _metas, _live_off, _eff_off = _effective_positions(s, state)
        pos_list = [float(x) for x in (positions if positions is not None else eff_positions)]
        if len(pos_list) != len(s.ctx):
            raise _err("invalid_request", "positions_override length does not match context", reason="positions_override_length")
        if any(not math.isfinite(x) for x in pos_list):
            raise _err("invalid_request", "positions must be finite numbers", reason="nonfinite_position")
        kn = dict(knobs) if knobs is not None else _effective_knobs(m, state)
        if not math.isfinite(float(kn.get("rope_scale", 1.0))) or float(kn.get("rope_scale", 1.0)) <= 0:
            raise _err("invalid_request", "rope_scale must be a finite number > 0", reason="invalid_ropescale")
        if not math.isfinite(float(kn.get("rope_theta", 10000.0))) or float(kn.get("rope_theta", 10000.0)) <= 0:
            raise _err("invalid_request", "rope_theta must be a finite number > 0", reason="invalid_ropetheta")
        try:
            cap = Norm.capture_forward(
                s, m,
                knobs_override=kn,
                positions_override=pos_list,
                capture_ops=POSITION_CAPTURE_OPS,
            )
        except Norm.NormError as exc:
            raise PositionError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        return cap, pos_list, dict(cap.get("knobs") or kn)

    # ----------------------------------------------------------- selection
    def _parse_selection(self, params: Mapping[str, Any], cap: Mapping[str, Any]) -> dict[str, Any]:
        p = dict(params or {})
        slots = cap["slots"]
        T = int(cap["context_len"])
        raw_proj = p.get("projection", p.get("op", "q_proj"))
        projection = Qkv._norm_projection(raw_proj, "q_proj")
        if projection not in POSITION_PROJECTIONS:
            raise _err(
                "invalid_request",
                f"projection {projection!r} has no rotary rotation; choose q_proj (query) or k_proj (key)",
                reason="unsupported_projection", allowed=list(POSITION_PROJECTIONS),
            )
        # Build base parsed fields via QkvEngine (reuses slot/head/kv mapping validation).
        base = self.qkv._parse_selection(p, cap, defaults={"projection": projection})
        base["projection"] = projection
        base["value_source"] = "computed"
        policy = self.policy()
        pairs = policy.get("pairs") or []
        if not pairs:
            raise _err(
                "invalid_request",
                "model rotary layout could not be verified; unsupported model policy",
                reason="unsupported_model_policy",
            )
        # Resolve pair / frequency / dim.
        dim_raw = p.get("dim")
        has_dim = dim_raw is not None and str(dim_raw).strip() != ""
        dim_req = _int_value(dim_raw, "dim", min_v=0, max_v=int(self.m.dh) - 1) if has_dim else None
        pair_raw = p.get("pair_index", p.get("pair"))
        has_pair = pair_raw is not None and str(pair_raw).strip() != ""
        pair_req = _int_value(pair_raw, "pair_index", min_v=0, max_v=len(pairs) - 1) if has_pair else None
        freq_raw = p.get("freq", p.get("frequency_index"))
        has_freq = freq_raw is not None and str(freq_raw).strip() != ""
        freq_req = _int_value(freq_raw, "frequency_index", min_v=0) if has_freq else None
        if pair_req is not None and has_freq:
            pf = pairs[pair_req].get("frequency_index")
            if pf != freq_req:
                raise _err("invalid_request", f"pair_index {pair_req} does not have frequency_index {freq_req}", reason="pair_frequency_mismatch")
            fi = pair_req
        elif pair_req is not None:
            fi = pair_req
        elif has_freq:
            match = next((i for i, pr in enumerate(pairs) if pr.get("frequency_index") == freq_req), None)
            if match is None:
                raise _err(
                    "invalid_request",
                    f"frequency index {freq_req} is outside the model's rotary pairs [0, {len(pairs)})",
                    reason="frequency_out_of_range", frequency_index=freq_req, frequency_count=len(pairs),
                )
            fi = int(match)
        elif dim_req is not None:
            match = next((i for i, pr in enumerate(pairs) if dim_req in pr["dims"]), None)
            if match is None:
                is_pass = dim_req in (policy.get("pass_through_dims") or [])
                raise _err(
                    "invalid_request",
                    f"dim {dim_req} is {'pass-through (not rotated)' if is_pass else 'not part of a verified rotary pair'}",
                    reason="pass_through_dim" if is_pass else "unpaired_dim", dim=dim_req,
                )
            fi = int(match)
        else:
            fi = 0
        pair = pairs[fi]
        dims = [int(pair["dims"][0]), int(pair["dims"][1])]
        if dim_req is not None:
            if dim_req not in dims:
                raise _err(
                    "invalid_request",
                    f"dim {dim_req} is not in selected pair dims {dims} (pair {fi})",
                    reason="dim_not_in_pair", dim=dim_req, pair_dims=dims, pair_index=fi,
                )
            comp = 0 if dim_req == dims[0] else 1
            dim_sel = dim_req
        else:
            comp_raw = p.get("component")
            comp = _int_value(comp_raw, "component", default=0, min_v=0, max_v=1)
            dim_sel = dims[comp]
        dot_raw = p.get("dot_token", p.get("partner_token", p.get("key_token")))
        # Default to the previous token (a causal attention pair) so relative
        # displacement can differ from the query token's position; token 0 maps to itself.
        default_dot = max(0, int(base["token"]) - 1)
        dot_token = _int_value(dot_raw, "dot_token", default=default_dot, min_v=0, max_v=T - 1)
        # Base defaults `dim` was parsed by QkvEngine; keep consistent selection fields.
        base["dim"] = int(dim_sel)
        base["pair_index"] = int(fi)
        base["pair"] = copy.deepcopy(pair)
        base["pair_dims"] = dims
        base["component"] = int(comp)
        base["frequency_index"] = pair.get("frequency_index")
        base["freq"] = pair.get("frequency_index")
        base["dot_token"] = int(dot_token)
        base["projection_label"] = "query" if projection == "q_proj" else "key"
        return base

    # -------------------------------------------------------- tensor helpers
    def _vec(self, cap: Mapping[str, Any], names: Sequence[str], slot: int, token: int, head: int) -> tuple[torch.Tensor | None, str | None]:
        for name in names:
            t = (cap.get("tensors") or {}).get((name, int(slot)))
            if t is None:
                continue
            tt = t.detach().to("cpu").float()
            if tt.dim() == 3 and token < tt.shape[0] and head < tt.shape[1] and tt.shape[2] == int(self.m.dh):
                return tt[token, head, :].double().clone(), name
        return None, None

    def _token_rows(self, state: PositionState, positions: Sequence[float], live_offset: int, eff_offset: int) -> list[dict[str, Any]]:
        s = self.s
        _pos, metas, _lo, _eo = _effective_positions(s, state)
        rows: list[dict[str, Any]] = []
        for i, t in enumerate(s.ctx):
            meta = metas[i]
            try:
                info = self.tok.info(int(t["id"])) if hasattr(self.tok, "info") else {}
            except Exception:
                info = {}
            rows.append({
                "index": i,
                "uid": meta["uid"],
                "token_id": int(t["id"]),
                "text": info.get("text") if isinstance(info, dict) else None,
                "piece": info.get("piece") if isinstance(info, dict) else None,
                "hidden": bool(t.get("hidden")),
                "position": meta["position"],
                "live_position": meta["live_position"],
                "default_position": meta["default_position"],
                "live_custom_position": meta["live_custom_position"],
                "position_source": meta["position_source"],
                "override_present": meta["override_present"],
                "override_value": meta["override_value"],
            })
        return rows

    def _rotation_for(self, state: PositionState, knobs: Mapping[str, Any], positions: Sequence[float], token: int, frequency_index: int) -> dict[str, Any]:
        dh = int(self.m.dh)
        theta = float(knobs.get("rope_theta", self.m.knobs.get("rope_theta", 10000.0)))
        scaling = float(knobs.get("rope_scale", 1.0))
        enabled = bool(knobs.get("use_rope", True))
        inv_freq = 1.0 / (theta ** ((2.0 * float(frequency_index)) / float(dh))) if theta > 0 else float("nan")
        inv_freq_eff = inv_freq / scaling if scaling != 0 else float("nan")
        pos_value = float(positions[token]) if token < len(positions) else 0.0
        configured_angle = pos_value * inv_freq_eff
        angle = configured_angle if enabled else 0.0
        wrapped = ((angle + math.pi) % (2.0 * math.pi)) - math.pi
        return {
            "theta": theta,
            "scaling": scaling,
            "enabled": enabled,
            "inv_freq": inv_freq,
            "inv_freq_effective": inv_freq_eff,
            "position": pos_value,
            "configured_angle": configured_angle,
            "angle": angle,
            "angle_wrapped": wrapped,
            "cos": math.cos(angle),
            "sin": math.sin(angle),
            "wavelength": (2.0 * math.pi / inv_freq_eff) if inv_freq_eff != 0 else None,
        }

    # --------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: PositionState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        force_compare: bool = False,
        include_heatmap: bool = True,
    ) -> dict[str, Any]:
        p = dict(params or {})
        st = state or PositionState()
        if _is_learned_position_model(self.m):
            return self.inspect_learned(
                p, state=st, workspace_summary=workspace_summary, control=control,
            )
        cap, positions, knobs = self._capture(st)
        sel = self._parse_selection(p, cap)
        return self._inspect_body(
            cap, sel, st, positions, knobs,
            workspace_summary=workspace_summary, control=control,
            include_heatmap=include_heatmap,
            force_compare=force_compare,
            params=p,
        )

    # ---------------------------------------------------- learned position table
    def _learned_position_checked(self, raw: Any, *, field: str = "position") -> int:
        if isinstance(raw, bool):
            raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
        try:
            val = float(raw)
        except Exception:
            raise _err("invalid_request", f"{field} must be a finite integer", reason="invalid_integer", field=field)
        if not math.isfinite(val):
            raise _err("invalid_request", f"{field} must be finite", reason="nonfinite_position", field=field)
        if abs(val - round(val)) > 1e-6:
            raise _err("invalid_request", f"learned position table requires integer positions; got {val}",
                       reason="position_not_integer", field=field, value=val)
        iv = int(round(val))
        P = int(_learned_position_meta(self.m)["table_rows"] or 0)
        if iv < 0:
            raise _err("invalid_request", f"position {iv} is outside the learned position table [0, {P})",
                       reason="position_table_underflow", position=iv, table_size=P)
        if P and iv >= P:
            raise _err("invalid_request",
                       f"position {iv} exceeds the learned position table context limit {P} (valid positions 0..{P - 1})",
                       reason="position_table_overflow", position=iv, table_size=P, max_position_embeddings=P)
        return iv

    def _learned_effective_positions(self, state: PositionState) -> tuple[list[int], list[dict[str, Any]], int, int]:
        positions, metas, live_offset, eff_offset = _effective_positions(self.s, state)
        out_pos: list[int] = []
        out_meta: list[dict[str, Any]] = []
        for i, (pos, meta) in enumerate(zip(positions, metas)):
            checked = self._learned_position_checked(pos, field=f"position[{i}]")
            m2 = dict(meta)
            m2["position"] = float(checked)
            m2["position_integer"] = int(checked)
            out_pos.append(checked)
            out_meta.append(m2)
        return out_pos, out_meta, live_offset, eff_offset

    def position_table(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        state: PositionState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Authoritative learned position-table lookup (wpe rows + token embedding sum)."""
        if not _is_learned_position_model(self.m):
            raise _err("unsupported_model_policy", "position table lookup is only available for learned-position models",
                       reason="unsupported_model_policy")
        p = dict(params or {})
        st = state or PositionState()
        meta = _learned_position_meta(self.m)
        P = int(meta["table_rows"] or 0)
        d = int(self.m.d)
        W = self.m.W
        table_key = meta["table_key"]
        embed_key = meta["embed_key"]
        table = W.get(table_key) if table_key else None
        embed = W.get(embed_key) if embed_key else None
        if table is None or embed is None:
            raise _err("failed", "learned position table weights are missing from the model", status=500, reason="missing_position_table")
        ctx = list(getattr(self.s, "ctx", []) or [])
        if ctx:
            eff_pos, metas, live_offset, eff_offset = self._learned_effective_positions(st)
        else:
            eff_pos, metas, live_offset, eff_offset = [], [], int(getattr(self.s, "pos_offset", 0) or 0), int(st.pos_offset if st.pos_offset is not None else getattr(self.s, "pos_offset", 0) or 0)
        token = None
        if ctx:
            raw_tok = p.get("token", p.get("token_index"))
            token = _int_value(raw_tok, "token", default=len(ctx) - 1, min_v=0, max_v=len(ctx) - 1)
        raw_positions = p.get("positions")
        if raw_positions is None and p.get("position") is not None:
            raw_positions = [p.get("position")]
        if raw_positions is None:
            requested = [int(eff_pos[token])] if token is not None else list(eff_pos)
        else:
            if not isinstance(raw_positions, (list, tuple)):
                raw_positions = [raw_positions]
            requested = [self._learned_position_checked(x, field=f"positions[{i}]") for i, x in enumerate(raw_positions)]
            if len(requested) > 256:
                raise _err("invalid_request", "at most 256 position lookup rows may be requested at once", reason="too_many_positions")
        rows = []
        for pos in requested:
            vec = table[int(pos)].detach().to("cpu").float()
            rows.append({
                "position": int(pos),
                "in_range": 0 <= int(pos) < P,
                "table_row_index": int(pos),
                "summary": Norm.vec_summary(vec),
                "values_offset": 0,
                "values_limit": min(16, d),
                "values_total": d,
                "values": [{"index": j, "value": _jnum(float(vec[j].item()))} for j in range(min(16, d))],
            })
        tokens = []
        for i, t in enumerate(ctx):
            try:
                info = self.tok.info(int(t["id"])) if hasattr(self.tok, "info") else {}
            except Exception:
                info = {}
            md = metas[i]
            tokens.append({
                "index": i, "uid": int(t.get("uid", -1)), "token_id": int(t["id"]),
                "text": info.get("text") if isinstance(info, dict) else None,
                "piece": info.get("piece") if isinstance(info, dict) else None,
                "hidden": bool(t.get("hidden")),
                "position": int(md["position_integer"]),
                "position_float": md["position"],
                "live_position": md["live_position"],
                "default_position": md["default_position"],
                "live_custom_position": md["live_custom_position"],
                "position_source": md["position_source"],
                "override_present": md["override_present"],
                "override_value": md["override_value"],
                "table_row": int(md["position_integer"]),
                "table_row_in_range": 0 <= int(md["position_integer"]) < P,
            })
        embeddings = None
        if token is not None:
            tid = int(ctx[token]["id"])
            pos = int(eff_pos[token])
            tvec = embed[tid].detach().to("cpu").float()
            pvec = table[pos].detach().to("cpu").float()
            combined = tvec + pvec
            embeddings = {
                "token_index": int(token), "token_id": tid, "position": pos,
                "token_key": embed_key, "position_key": table_key,
                "formula": "wte[token_id] + wpe[position]",
                "token_row_summary": Norm.vec_summary(tvec),
                "position_row_summary": Norm.vec_summary(pvec),
                "combined_summary": Norm.vec_summary(combined),
                "token_values": [{"index": j, "value": _jnum(float(tvec[j].item()))} for j in range(min(16, d))],
                "position_values": [{"index": j, "value": _jnum(float(pvec[j].item()))} for j in range(min(16, d))],
                "combined_values": [{"index": j, "value": _jnum(float(combined[j].item()))} for j in range(min(16, d))],
                "values_total": d,
                "labels": {
                    "token": "stored wte.weight row for the selected token id (authoritative model weight)",
                    "position": "stored wpe.weight row at the token's effective integer position (authoritative model weight)",
                    "combined": "derived elementwise sum wte[token] + wpe[position] before block 0 (matches embed_add)",
                },
            }
        policy = probe_rope_policy(self.m)
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        body = {
            "schema": POSITION_SCHEMA, "version": POSITION_VERSION, "ok": True, "action": "inspect",
            "mode": "learned_position_table",
            "position_scheme": "learned_absolute_table",
            "bind": self.bind({"workspace_isolated": bool(control is not None), "workspace_revision": ws_rev}),
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "model_policy": policy,
            "selection": {
                "projection": "position_table", "slot": 0, "layer": 0, "occurrence": 0,
                "token": token, "position": int(eff_pos[token]) if token is not None else None,
                "table_row": int(eff_pos[token]) if token is not None else None,
            },
            "position": {
                "position_id": int(eff_pos[token]) if token is not None else None,
                "position_exact": repr(int(eff_pos[token])) if token is not None else None,
                "position_scheme": "learned_absolute_table",
                "table_key": table_key,
                "table_rows": P,
                "table_shape": [int(x) for x in table.shape],
                "in_range": bool(0 <= int(eff_pos[token]) < P) if token is not None else None,
                "live_position": float(self.s.eff_pos(token)) if token is not None else None,
                "default_position": float(token + eff_offset) if token is not None else None,
                "live_custom_position": None if token is None or ctx[token].get("pos") is None else float(ctx[token]["pos"]),
                "position_source": (metas[token]["position_source"] if token is not None else None),
                "offset": {"live": int(live_offset), "effective": int(eff_offset)},
            },
            "tokens": tokens,
            "table_lookup": {
                "key": table_key, "shape": [int(x) for x in table.shape],
                "rows_total": int(table.shape[0]), "embedding_dim": int(table.shape[1]),
                "requested_positions": [int(x) for x in requested],
                "rows": rows,
                "labels": {"values": "stored wpe.weight rows read directly from authoritative model weights"},
            },
            "embeddings": embeddings,
            "rope": {
                "supported": False, "enabled": False, "reason": "learned_absolute_positions",
                "detail": meta["rope_disabled_reason"],
                "disabled_controls": ["rope_theta", "rope_scale", "use_rope", "rope_policy"],
            },
            "warnings": [
                "RoPE is disabled: this model adds learned position vectors wpe[position] instead of rotating q/k.",
                f"Learned position table has {P} rows (finite context: integer positions 0..{P - 1}); out-of-range positions are rejected.",
            ],
            "labels": {
                "authoritative": "position lookup rows come from stored wpe.weight and wte.weight tensors in Python; positions are bound to session/model revisions",
                "derived": "combined token+position vector and summaries are labelled derivations; no browser math",
                "model_policy": "RoPE controls are explicitly disabled for learned-position models",
            },
        }
        return body

    def inspect_learned(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: PositionState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.position_table(params, state=state, workspace_summary=workspace_summary, control=control)

    def _inspect_body(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        state: PositionState,
        positions: Sequence[float],
        knobs: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None,
        control: Mapping[str, Any] | None,
        include_heatmap: bool = True,
        force_compare: bool = False,
        compare_cfg: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        action: str = "inspect",
        workspace_revision: int | None = None,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        p = dict(params or {})
        policy = self.policy()
        pairs = policy["pairs"]
        fi = int(sel["pair_index"])
        pair = pairs[fi]
        d0, d1 = [int(x) for x in pair["dims"]]
        k = pair.get("frequency_index")
        if k is None:
            raise _err("invalid_request", "selected rotary pair has no consistent frequency index", reason="unsupported_model_policy")
        k = int(k)
        slot, layer, occ = int(sel["slot"]), int(sel["layer"]), int(sel["occurrence"])
        token = int(sel["token"])
        qh = int(sel["head"])
        kh = int(sel["kv_head"])
        projection = str(sel["projection"])
        dot_token = int(sel["dot_token"])
        T = int(cap["context_len"])
        dh = int(m.dh)
        H = int(m.H)
        rep = int(self.qkv._rep())

        live_knobs = dict(m.knobs)
        live_offset = int(getattr(s, "pos_offset", 0) or 0)
        eff_positions, metas, live_offset_chk, eff_offset = _effective_positions(s, state)
        tokens = self._token_rows(state, positions, live_offset_chk, eff_offset)
        tok_meta = tokens[token]
        dot_meta = tokens[dot_token]
        rot = self._rotation_for(state, knobs, positions, token, k)
        use_rope = bool(rot["enabled"])
        configured_angle = float(rot["configured_angle"])
        angle = float(rot["angle"])
        angle_wrapped = float(rot["angle_wrapped"])
        cos_v = float(rot["cos"])
        sin_v = float(rot["sin"])
        inv_freq = float(rot["inv_freq"])
        inv_freq_eff = float(rot["inv_freq_effective"])
        theta = float(rot["theta"])
        scaling = float(rot["scaling"])

        # Captured position_setup cos (checks the derived angle against the real model pass).
        setup_cos_t = (cap.get("tensors") or {}).get(("position_setup", -1))
        captured_cos = None
        cos_matches = None
        if setup_cos_t is not None:
            try:
                sc = setup_cos_t.detach().to("cpu").float()
                if token < sc.shape[0] and d0 < sc.shape[-1]:
                    captured_cos = float(sc[token, d0].item())
                    cos_matches = bool(_close(captured_cos, cos_v, atol=2e-5, rtol=2e-5))
                    if sc.shape[-1] > d1:
                        captured_cos_1 = float(sc[token, d1].item())
                        cos_matches = bool(cos_matches and _close(captured_cos_1, cos_v, atol=2e-5, rtol=2e-5))
            except Exception:
                pass

        # QKV head mapping / cache source reuse.
        qkv_sel = {
            "projection": projection, "slot": slot, "layer": layer, "occurrence": occ,
            "token": token, "head": qh, "kv_head": kh, "dim": d0,
            "out_coord": 0, "in_coord": 0, "term_offset": 0, "term_limit": 1,
            "vector_offset": 0, "vector_limit": 32, "value_source": "computed", "event_index": None,
        }
        hm = self.qkv._head_mapping_block(cap, qkv_sel)

        # Selected token pre/post vectors for the selected projection (query or key pair).
        if projection == "q_proj":
            sel_pre, pre_name = self._vec(cap, ("q_reshape", "q_proj"), slot, token, qh)
            sel_rope_post, rope_name = self._vec(cap, ("rope_q", "q_reshape"), slot, token, qh)
            sel_actual, actual_name = self._vec(cap, ("q", "rope_q", "q_reshape"), slot, token, qh)
            sel_role = "query"
            sel_head_eff = qh
        else:
            sel_pre, pre_name = self._vec(cap, ("k_reshape", "k_proj"), slot, token, kh)
            sel_rope_post, rope_name = self._vec(cap, ("rope_k", "k_reshape"), slot, token, kh)
            sel_actual, actual_name = self._vec(cap, ("k", "rope_k", "k_reshape"), slot, token, kh)
            sel_role = "key"
            sel_head_eff = kh
        if sel_pre is None or sel_rope_post is None:
            raise _err("failed", f"capture missing pre/post vectors for {projection} slot {slot}", status=500, reason="capture_missing_tensors")
        if sel_actual is None:
            sel_actual = sel_rope_post

        x0 = float(sel_pre[d0].item())
        x1 = float(sel_pre[d1].item())
        p0 = float(sel_rope_post[d0].item())
        p1 = float(sel_rope_post[d1].item())
        act0 = float(sel_actual[d0].item())
        act1 = float(sel_actual[d1].item())
        y0_derived = cos_v * x0 + (int(pair["x1_to_d0"]) * sin_v) * x1
        y1_derived = (int(pair["x0_to_d1"]) * sin_v) * x0 + cos_v * x1
        max_abs_err = max(abs(y0_derived - p0), abs(y1_derived - p1))
        matches_actual = bool(max_abs_err <= _TOL + _TOL * max(abs(y0_derived), abs(y1_derived), abs(p0), abs(p1)))
        pair_pre_norm = math.hypot(x0, x1)
        pair_post_norm = math.hypot(p0, p1)
        pre_full_norm = float(torch.linalg.vector_norm(sel_pre).item())
        post_full_norm = float(torch.linalg.vector_norm(sel_rope_post).item())
        pair_norm_delta = pair_post_norm - pair_pre_norm
        full_norm_delta = post_full_norm - pre_full_norm
        norm_preserved = bool(
            _close(pair_post_norm, pair_pre_norm, atol=_NORM_TOL, rtol=_NORM_TOL)
            and _close(post_full_norm, pre_full_norm, atol=_NORM_TOL, rtol=_NORM_TOL)
        )
        is_identity = bool(_close(p0, x0, atol=_TOL, rtol=_TOL) and _close(p1, x1, atol=_TOL, rtol=_TOL))
        zero_angle = bool(abs(configured_angle) <= 1e-15 and use_rope)
        rope_applied = bool(("rope_q", slot) in (cap.get("tensors") or {}) or ("rope_k", slot) in (cap.get("tensors") or {}))
        matrix = [
            [cos_v, int(pair["x1_to_d0"]) * sin_v],
            [int(pair["x0_to_d1"]) * sin_v, cos_v],
        ]

        # Dot contribution (query token's Q pair against key token's K pair).
        if projection == "q_proj":
            q_token, k_token = token, dot_token
        else:
            q_token, k_token = dot_token, token
        q_pre, q_pre_name = self._vec(cap, ("q_reshape", "q_proj"), slot, q_token, qh)
        q_rope, q_rope_name = self._vec(cap, ("rope_q", "q_reshape"), slot, q_token, qh)
        q_act, q_act_name = self._vec(cap, ("q", "rope_q", "q_reshape"), slot, q_token, qh)
        k_pre, k_pre_name = self._vec(cap, ("k_reshape", "k_proj"), slot, k_token, kh)
        k_rope, k_rope_name = self._vec(cap, ("rope_k", "k_reshape"), slot, k_token, kh)
        k_act, k_act_name = self._vec(cap, ("k", "rope_k", "k_reshape"), slot, k_token, kh)
        if q_act is None:
            q_act = q_rope if q_rope is not None else q_pre
        if k_act is None:
            k_act = k_rope if k_rope is not None else k_pre
        dot_available = q_act is not None and k_act is not None and q_pre is not None and k_pre is not None
        pair_dot = pair_dot_pre = total_dot = 0.0
        q_pair_post = k_pair_post = q_pair_pre = k_pair_pre = [0.0, 0.0]
        if dot_available:
            q_pair_post = [float(q_act[d0].item()), float(q_act[d1].item())]
            k_pair_post = [float(k_act[d0].item()), float(k_act[d1].item())]
            q_pair_pre = [float(q_pre[d0].item()), float(q_pre[d1].item())]
            k_pair_pre = [float(k_pre[d0].item()), float(k_pre[d1].item())]
            pair_dot = q_pair_post[0] * k_pair_post[0] + q_pair_post[1] * k_pair_post[1]
            pair_dot_pre = q_pair_pre[0] * k_pair_pre[0] + q_pair_pre[1] * k_pair_pre[1]
            total_dot = float(torch.dot(q_act, k_act).item())
        pair_share = (pair_dot / total_dot) if (dot_available and abs(total_dot) > 1e-12) else None
        attn_scale = float(knobs.get("attn_scale", 1.0))
        denom = math.sqrt(float(dh))
        score_scale = attn_scale / denom
        q_pos = float(positions[q_token]) if q_token < len(positions) else 0.0
        k_pos = float(positions[k_token]) if k_token < len(positions) else 0.0
        rel_pos = q_pos - k_pos
        rel_angle = rel_pos * inv_freq_eff if use_rope else 0.0
        rel_angle_wrapped = ((rel_angle + math.pi) % (2.0 * math.pi)) - math.pi

        # Live cache source for partner key and selected token key (Qkv reuse).
        cache_table = self.qkv._cache_table(slot)
        k_src = None
        if k_act is not None and k_token < T and kh < int(m.Hkv):
            k_dim_val = float(k_act[d0].item())
            k_src = self.qkv._cache_source_for_token(cache_table, slot, k_token, kh, d0, "k", k_dim_val, k_act)
            if k_src.get("cache_vector") is not None and len(k_src["cache_vector"]) > d1:
                cv = k_src["cache_vector"]
                k_src["cache_pair_values"] = [cv[d0], cv[d1]]
            else:
                k_src["cache_pair_values"] = None
        sel_k_src = hm.get("selected", {}).get("k", {}).get("cache_source") if projection == "q_proj" else hm.get("selected", {}).get("k", {}).get("cache_source")

        # Cache regeneration plan.
        cache_regen = self._cache_regeneration(
            state, positions, knobs, sel, q_token, k_token, kh, k_act, k_src, slot,
        )

        # Group / mapping compact block.
        group_info = next((g for g in hm.get("groups", []) if int(g.get("kv_head", -1)) == kh), None)
        head_mapping = {
            "mapping_kind": hm.get("mapping_kind"),
            "architecture": hm.get("architecture"),
            "selection": hm.get("selection"),
            "selected": hm.get("selected"),
            "selected_group": copy.deepcopy(group_info),
            "shared_weight_scope": hm.get("shared_weight_scope"),
            "lazy_expansion": hm.get("lazy_expansion"),
            "labels": hm.get("labels"),
        }

        body: dict[str, Any] = {
            "schema": POSITION_SCHEMA,
            "version": POSITION_VERSION,
            "ok": True,
            "action": action,
            "bind": self.bind({
                "workspace_revision": int(workspace_revision) if workspace_revision is not None else int((workspace_summary or {}).get("revision", 0)),
                "candidate_digest": _canonical({
                    "knobs": {kk: knobs.get(kk) for kk in _ROPE_KNOBS},
                    "positions": [float(x) for x in positions],
                    "state": state.summary(),
                }),
            }),
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else (int(workspace_summary.get("revision", 0)) if workspace_summary else None),
            "selection": {
                "projection": projection,
                "projection_label": sel_role,
                "slot": slot, "layer": layer, "occurrence": occ,
                "token": token, "head": qh, "kv_head": kh,
                "group_query_heads": list(range(kh * rep, min(H, (kh + 1) * rep))),
                "head_effective": sel_head_eff,
                "pair_index": fi,
                "frequency_index": k,
                "frequency_exponent": (2.0 * float(k)) / float(dh),
                "dim": d0, "component": 0, "dims": [d0, d1],
                "dot_token": dot_token,
                "pre_vector_operation": pre_name,
                "post_vector_operation": rope_name,
                "actual_vector_operation": actual_name,
                "token_meta": copy.deepcopy(tok_meta),
                "dot_token_meta": copy.deepcopy(dot_meta),
                "source": "isolated_candidate_full_recompute" if (workspace_summary and (workspace_summary.get("active") or workspace_summary.get("virtual_edits", {}).get("override_count"))) else "authoritative_full_capture",
            },
            "tokens": tokens,
            "architecture": {
                "n_heads": H, "n_kv_heads": int(m.Hkv), "d_head": dh,
                "hidden_size": int(m.d), "ff_size": int(m.ff), "vocab_size": int(m.V),
                "context_length": T,
                "slot_count": len(cap.get("slots") or []),
                "layer_order": [int(sl["layer"]) for sl in cap.get("slots") or []],
                "mapping_kind": hm.get("mapping_kind"),
                "pair_count": len(pairs),
                "rotary_dim": policy.get("rotary_dim"),
            },
            "position": {
                "token_index": token,
                "uid": tok_meta.get("uid"),
                "token_id": tok_meta.get("token_id"),
                "text": tok_meta.get("text"),
                "position_id": tok_meta["position"],
                "position_exact": _exact(tok_meta["position"]),
                "live_position": tok_meta["live_position"],
                "default_position": tok_meta["default_position"],
                "live_custom_position": tok_meta["live_custom_position"],
                "position_source": tok_meta["position_source"],
                "override_present": bool(tok_meta["override_present"]),
                "override_value": tok_meta["override_value"],
                "offset": {
                    "live": int(live_offset),
                    "effective": int(eff_offset),
                    "overridden": state.pos_offset is not None,
                    "source": "workspace_override" if state.pos_offset is not None else "live_session",
                },
                "labels": {
                    "actual": "effective position passed to the authoritative model capture",
                    "source": "override / live_custom / index_plus_offset; default_position ignores custom overrides",
                },
            },
            "frequency": {
                "index": k,
                "pair_index": fi,
                "exponent": (2.0 * float(k)) / float(dh),
                "base": {
                    "live": _jnum(live_knobs.get("rope_theta")),
                    "effective": theta,
                    "overridden": state.rope_theta is not None,
                    "source": "workspace_override" if state.rope_theta is not None else "live_model_knob",
                },
                "scaling": {
                    "live": _jnum(live_knobs.get("rope_scale", 1.0)),
                    "effective": scaling,
                    "overridden": state.rope_scale is not None,
                    "source": "workspace_override" if state.rope_scale is not None else "live_model_knob",
                    "formula": "angle = (position / rope_scale) * inv_freq = position * inv_freq_effective",
                    "inv_freq_effective": inv_freq_eff,
                },
                "enabled": {
                    "live": bool(live_knobs.get("use_rope", True)),
                    "effective": use_rope,
                    "overridden": state.use_rope is not None,
                    "source": "workspace_override" if state.use_rope is not None else "live_model_knob",
                },
                "inv_freq": inv_freq,
                "inv_freq_effective": inv_freq_eff,
                "position": float(rot["position"]),
                "angle_rad": angle,
                "angle_deg": math.degrees(angle),
                "angle_wrapped_rad": angle_wrapped,
                "angle_wrapped_deg": math.degrees(angle_wrapped),
                "turns": angle / (2.0 * math.pi),
                "configured_angle_rad": configured_angle,
                "configured_angle_deg": math.degrees(configured_angle),
                "sin": sin_v,
                "cos": cos_v,
                "wavelength_tokens": rot["wavelength"],
                "loop_period_tokens": rot["wavelength"],
                "applied": bool(rope_applied and use_rope),
                "rope_applied_capture": rope_applied,
                "zero_angle": zero_angle,
                "identity_angle": bool(abs(angle_wrapped) <= 1e-15),
                "captured": {
                    "operation": "position_setup",
                    "cos_value": captured_cos,
                    "matches_derived_cos": cos_matches,
                },
                "labels": {
                    "derived": "angle, sin, cos, inv_freq and wavelength are derived in Python from the effective position and candidate knobs; cos checked against captured position_setup",
                },
            },
            "pairing": {
                "convention": policy["convention"],
                "label": policy["convention_label"],
                "non_interleaved": policy["non_interleaved"],
                "orientation": policy["orientation"],
                "orientation_label": policy["orientation_label"],
                "pair_index": fi,
                "frequency_index": k,
                "pair_dims": [d0, d1],
                "pairs": copy.deepcopy(pairs),
                "matrix": matrix,
                "matrix_equation": "post_pair = matrix @ pre_pair; rows/cols ordered [d0, d1]",
                "verified": policy["pairing_verified"],
                "probe_labels": policy["labels"],
            },
            "partial_rotary": {
                "d_head": dh,
                "rotary_dim": policy["rotary_dim"],
                "rotated_dims": list(policy["rotary_dims"]),
                "pass_through_dims": list(policy["pass_through_dims"]),
                "partial": bool(policy["partial_rotary"]),
                "supported": bool(policy["partial_rotary_supported"] if policy["partial_rotary"] else policy["pairing_verified"]),
                "pair_is_rotated": True,
                "config_requested": policy["requested_policy"],
                "note": (
                    f"all {dh} dimensions are rotated ({len(pairs)} pairs)"
                    if not policy["partial_rotary"]
                    else f"{policy['rotary_dim']} of {dh} dimensions are rotated; pass-through dims {policy['pass_through_dims']} are left untouched"
                ),
            },
            "model_policy": policy,
            "rotation": {
                "enabled": use_rope,
                "rope_applied": bool(rope_applied and use_rope),
                "angle_rad": angle,
                "angle_deg": math.degrees(angle),
                "angle_wrapped_rad": angle_wrapped,
                "sin": sin_v,
                "cos": cos_v,
                "pair_dims": [d0, d1],
                "matrix": matrix,
                "pre_pair": [x0, x1],
                "derived_post_pair": [y0_derived, y1_derived],
                "actual_post_pair": [p0, p1],
                "actual_hook_pair": [act0, act1],
                "rotated_components": [
                    {"dim": d0, "pre": x0, "post": p0, "derived": y0_derived, "delta": p0 - x0, "actual_hook": act0},
                    {"dim": d1, "pre": x1, "post": p1, "derived": y1_derived, "delta": p1 - x1, "actual_hook": act1},
                ],
                "before_vector": [float(v) for v in sel_pre.tolist()],
                "after_vector": [float(v) for v in sel_rope_post.tolist()],
                "actual_hook_vector": [float(v) for v in sel_actual.tolist()],
                "pre_norm": pre_full_norm,
                "post_norm": post_full_norm,
                "full_norm_delta": full_norm_delta,
                "pair_pre_norm": pair_pre_norm,
                "pair_post_norm": pair_post_norm,
                "pair_norm_delta": pair_norm_delta,
                "norm_preserved": norm_preserved,
                "max_abs_error": max_abs_err,
                "matches_actual": matches_actual,
                "is_identity": is_identity,
                "zero_angle": zero_angle,
                "tolerance": {"atol": _TOL, "rtol": _TOL, "norm_atol": _NORM_TOL, "norm_rtol": _NORM_TOL},
                "vector_operations": {"pre": pre_name, "rope_post": rope_name, "actual_hook": actual_name},
                "labels": {
                    "actual": "pre/post vectors are captured at the real q_reshape/rope_q (or k_reshape/rope_k) boundaries of the authoritative forward pass",
                    "derived": "derived_post_pair and max_abs_error come from Python rotation arithmetic compared against the captured post pair",
                    "norm": "norm_delta compares captured pre/post L2 norms; rotation should preserve both pair and full-vector norms",
                },
            },
            "dot_contribution": {
                "available": dot_available,
                "query_token": q_token,
                "key_token": k_token,
                "query_head": qh,
                "kv_head": kh,
                "pair_dims": [d0, d1],
                "query_pair_pre": q_pair_pre,
                "key_pair_pre": k_pair_pre,
                "query_pair_post": q_pair_post,
                "key_pair_post": k_pair_post,
                "pair_dot": pair_dot,
                "pair_dot_pre_rotation": pair_dot_pre,
                "total_dot": total_dot,
                "pair_share_of_total_dot": pair_share,
                "relative_position": rel_pos,
                "relative_angle_rad": rel_angle,
                "relative_angle_wrapped_rad": rel_angle_wrapped,
                "relative_angle_deg": math.degrees(rel_angle),
                "scaled": {
                    "attn_scale": attn_scale,
                    "denominator": denom,
                    "pair_score": pair_dot * score_scale,
                    "total_score": total_dot * score_scale,
                    "formula": "score = dot(Q_post, K_post) * attn_scale / sqrt(d_head)",
                },
                "key_cache_source": k_src,
                "selected_token_k_cache_source": sel_k_src,
                "uses_live_cache": False,
                "labels": {
                    "actual": "Q/K vectors are captured from the authoritative candidate forward; pair_dot and total_dot are dot products derived from those captured vectors",
                    "cache": "cache source metadata is read from the live session cache for comparison only; candidate dot uses freshly recomputed K and never mixes stale keys",
                },
            },
            "head_mapping": head_mapping,
            "cache_regeneration": cache_regen,
            "stale_key_prevention": {
                "mode": "isolated_full_recompute",
                "default": "prevent_stale_key_mixing",
                "live_cache_used_for_candidate_values": False,
                "live_cache_mutated": False,
                "stale_mixing_prevented_by_default": True,
                "would_invalidate_on_live_apply": bool(cache_regen.get("requires_regeneration")),
                "policy": cache_regen.get("policy"),
                "labels": {
                    "prevention": "candidate captures always run a full fresh forward with past_k=None; live stale/ghost/disabled cache entries are never read into displayed candidate values",
                },
            },
            "labels": {
                "authoritative": "all rotary arithmetic, candidate expectations and cache plans run in Python; displayed values are bound to bind.session_revision/compute_revision/sequence/cache_version/model_version and workspace revision",
                "derived": "angles, sin/cos, rotation matrices, wavelength, dot shares, scaled scores and cache plans are labelled derivations; pre/post/actual vectors and cache tensors are captured actuals",
                "sampled": "position-vs-frequency heatmap is derived on a sampled integer position grid and labelled by its grid parameters",
                "revision_binding": "response is bound to the returned bind/control/workspace revisions; refresh after any step, context or workspace change",
            },
            "warnings": [],
        }

        # Warnings.
        warnings: list[str] = []
        if not use_rope:
            warnings.append("RoPE is disabled in the candidate workspace: rotation is the identity (cos=1, sin=0), positions and base/scale have no rotational effect.")
        for up in policy.get("unsupported_policies") or []:
            warnings.append(f"Unsupported model policy ({up.get('code')}): {up.get('detail')}")
        if not use_rope and _close(configured_angle, 0.0, atol=1e-15, rtol=0.0):
            pass
        if cache_regen.get("stale_entries_live"):
            warnings.append(
                f"Live cache contains {cache_regen.get('stale_entries_live')} stale/ghost/disabled entry(ies); candidate capture recomputes from scratch and ignores them."
            )
        if k_src is not None and k_src.get("kind") in ("cache_stale", "cache_ghost", "cache_disabled"):
            warnings.append(f"Selected partner key cache entry is {k_src.get('kind')}; candidate value is recomputed fresh and does not read that stale cache entry.")
        if cache_regen.get("requires_regeneration"):
            if int(cache_regen.get("regenerate_count", 0)) > 0:
                warnings.append(
                    f"{cache_regen.get('regenerate_count', 0)} cached key entry(ies) require regeneration under this candidate state; the isolated capture already recomputed them fresh."
                )
            else:
                warnings.append(
                    "Candidate knob/position changes would invalidate cached keys if applied to the live session; the live cache currently has no affected entries and candidate captures recompute fresh."
                )
        body["warnings"] = warnings

        # Heatmap (derived on a sampled integer position grid).
        if include_heatmap:
            body["heatmap"] = self._heatmap(params or {}, state, knobs, positions, fi, token, pairs)

        # Common shift vs relative displacement comparison (extra authoritative captures).
        wants_compare = force_compare
        cfg_compare: dict[str, Any] = dict(compare_cfg or {})
        raw_compare = p.get("compare")
        if isinstance(raw_compare, Mapping):
            wants_compare = True
            cfg_compare.update(dict(raw_compare))
        elif str(raw_compare).strip().lower() in ("1", "true", "yes", "on"):
            wants_compare = True
        if wants_compare:
            common_shift = _finite_float(cfg_compare.get("common_shift", p.get("common_shift")), "common_shift", default=7.0)
            relative_shift = _finite_float(cfg_compare.get("relative_shift", p.get("relative_shift")), "relative_shift", default=1.0)
            body["shift_comparison"] = self._shift_comparison(
                state, sel, knobs, positions, {
                    "query_token": q_token, "key_token": k_token, "query_head": qh, "kv_head": kh,
                    "pair_dims": [d0, d1], "slot": slot, "frequency_index": k,
                    "use_rope": use_rope, "inv_freq_effective": inv_freq_eff,
                },
                common_shift=common_shift, relative_shift=relative_shift,
            )
        return body

    # --------------------------------------------------- cache regeneration
    def _cache_regeneration(
        self,
        state: PositionState,
        positions: Sequence[float],
        knobs: Mapping[str, Any],
        sel: Mapping[str, Any],
        q_token: int,
        k_token: int,
        kh: int,
        k_act: torch.Tensor | None,
        k_src: Mapping[str, Any] | None,
        slot: int,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        live_knobs = dict(m.knobs)
        live_offset = int(getattr(s, "pos_offset", 0) or 0)
        kn_changes: dict[str, dict[str, Any]] = {}
        for key in _ROPE_KNOBS:
            lv = live_knobs.get(key)
            nv = knobs.get(key)
            if key == "use_rope" or isinstance(lv, bool) or isinstance(nv, bool):
                changed = bool(lv) != bool(nv)
            else:
                try:
                    changed = not _close(float(lv), float(nv), atol=1e-12, rtol=1e-12)
                except Exception:
                    changed = lv != nv
            if changed:
                kn_changes[key] = {"live": _jnum(lv) if not isinstance(lv, bool) else bool(lv), "workspace": _jnum(nv) if not isinstance(nv, bool) else bool(nv)}
        ctx = list(getattr(s, "ctx", []) or [])
        live_positions = [float(s.eff_pos(i)) for i in range(len(ctx))]
        pos_changes: list[dict[str, Any]] = []
        for i in range(min(len(ctx), len(positions))):
            if abs(live_positions[i] - float(positions[i])) > 1e-9:
                pos_changes.append({
                    "token_index": i,
                    "uid": int(ctx[i].get("uid", -1)),
                    "live_position": live_positions[i],
                    "candidate_position": float(positions[i]),
                    "position": float(positions[i]),
                })
        cache = getattr(s, "cache", None)
        meta = list(getattr(cache, "meta", []) or [])
        uid_to_index = {int(t.get("uid", -1)): i for i, t in enumerate(ctx)}
        knob_reason = {"rope_theta": "rope_theta_changed", "rope_scale": "rope_scale_changed", "use_rope": "use_rope_changed"}
        entries: list[dict[str, Any]] = []
        valid_indices: set[int] = set()
        stale_live = 0
        for ci, mt in enumerate(meta):
            uid = int(mt.get("uid", -1))
            ti = uid_to_index.get(uid)
            ghost = bool(mt.get("ghost"))
            disabled = bool(mt.get("disabled"))
            stale = bool(mt.get("stale"))
            if ghost or disabled or stale:
                stale_live += 1
            cached_pos = mt.get("pos")
            cand_pos = float(positions[ti]) if ti is not None and ti < len(positions) else None
            reasons: list[str] = []
            evict = ghost
            if ghost:
                reasons.append("ghost_token_removed")
            if disabled:
                reasons.append("disabled_cache_entry")
            if stale:
                reasons.append("already_flagged_stale")
            if ti is None and not ghost:
                reasons.append("token_not_in_context")
            if ti is not None and cached_pos is not None and cand_pos is not None and abs(float(cached_pos) - cand_pos) > 1e-9:
                reasons.append("position_changed")
            if ti is not None and "id" in mt and int(mt.get("id", -1)) != int(ctx[ti].get("id", -2)):
                reasons.append("token_id_changed")
            for kk in kn_changes:
                reasons.append(knob_reason[kk])
            if not evict:
                valid_indices.add(ci)
            requires_regen = bool((not evict) and reasons)
            entries.append({
                "cache_index": ci,
                "uid": uid,
                "token_id": mt.get("id"),
                "token_index": ti,
                "cached_position": _jnum(float(cached_pos)) if cached_pos is not None else None,
                "candidate_position": _jnum(cand_pos) if cand_pos is not None else None,
                "current_position": _jnum(cand_pos) if cand_pos is not None else None,
                "evict": bool(evict),
                "requires_regeneration": requires_regen,
                "reasons": reasons,
                "stale": stale, "ghost": ghost, "disabled": disabled,
                "cache_kind": "cache_ghost" if ghost else ("cache_disabled" if disabled else ("cache_stale" if stale else "cache")),
                "all_layer_slots": True,
            })
        # Tokens in context not yet represented in cache (fresh pending computation).
        cached_uids = {int(mt.get("uid", -1)) for mt in meta if not bool(mt.get("ghost"))}
        uncached = []
        for i, t in enumerate(ctx):
            if int(t.get("uid", -1)) not in cached_uids:
                uncached.append({
                    "token_index": i,
                    "uid": int(t.get("uid", -1)),
                    "position": _jnum(float(positions[i])) if i < len(positions) else None,
                    "reason": "not_cached_fresh_compute",
                })
        affected = [e for e in entries if e["requires_regeneration"]]
        evict_entries = [e for e in entries if e["evict"]]
        valid_entries = [e for e in entries if not e["evict"]]
        all_valid_affected = bool(valid_entries) and all(e["requires_regeneration"] for e in valid_entries)
        requires_regen = bool(affected or kn_changes or pos_changes)
        # Selected key detail.
        selected_key = None
        if k_src is not None:
            key_entry = next((e for e in entries if e.get("token_index") == k_token), None)
            matches = k_src.get("matches_recomputed")
            requires = bool(
                (k_src.get("cached") and matches is False)
                or k_src.get("stale") or k_src.get("ghost") or k_src.get("disabled")
                or (key_entry and key_entry.get("requires_regeneration"))
                or kn_changes
            )
            selected_key = {
                "token_index": k_token,
                "kv_head": kh,
                "kind": k_src.get("kind"),
                "cached": bool(k_src.get("cached")),
                "stale": bool(k_src.get("stale")),
                "ghost": bool(k_src.get("ghost")),
                "disabled": bool(k_src.get("disabled")),
                "pending": bool(k_src.get("pending")),
                "cache_value_at_dim": k_src.get("cache_value"),
                "cache_pair_values": k_src.get("cache_pair_values"),
                "live_cache_matches_candidate": matches,
                "requires_regeneration": requires,
                "candidate_uses_live_cache": False,
                "note": (
                    "selected key is in the live cache and matches the candidate recomputation"
                    if k_src.get("cached") and matches is True
                    else ("selected key is not cached; candidate computes it fresh" if not k_src.get("cached") else "selected cached key differs from candidate recomputation and requires regeneration")
                ),
            }
        policy_text = (
            "truncate: applying candidate positions/RoPE to the live session would reset the cache and recompute every token"
            if str(getattr(s, "policy", "truncate")) == "truncate"
            else "keep: applying candidate positions/RoPE to the live session would mark affected cached keys stale so they are never mixed with fresh keys"
        )
        return {
            "mode": "isolated_full_recompute",
            "live_session_mutated": False,
            "live_cache_used_for_capture": False,
            "requires_regeneration": requires_regen,
            "regenerate_count": len(affected),
            "evict_count": len(evict_entries),
            "valid_cache_entries": len(valid_entries),
            "unchanged_valid_entries": sum(1 for e in valid_entries if not e["requires_regeneration"]),
            "all_valid_cached_keys_affected": all_valid_affected,
            "uncached_token_count": len(uncached),
            "uncached_tokens": uncached,
            "config_changed": bool(kn_changes),
            "knob_changes": kn_changes,
            "position_changes": pos_changes,
            "position_change_count": len(pos_changes),
            "position_overrides": {str(k): float(v) for k, v in sorted(state.positions.items())},
            "pos_offset": {"live": live_offset, "effective": int(state.pos_offset) if state.pos_offset is not None else live_offset},
            "stale_entries_live": stale_live,
            "to_regenerate": affected,
            "entries": entries,
            "selected_key": selected_key,
            "live_cache_mutated": False,
            "live_cache_policy": str(getattr(s, "policy", "truncate")),
            "policy": policy_text,
            "default_stale_prevention": "full_recompute_never_mix_stale_keys",
            "would_invalidate_cache_if_applied": requires_regen,
            "labels": {
                "cache_source": "entries are derived from live session.cache.meta; cached K values are read from live cache tensors only for comparison, never used as candidate output",
                "default": "by default an edit is isolated and captured by a full fresh forward; applying to a live session would reset/truncate or mark affected keys stale before decoding",
            },
        }

    # ------------------------------------------------------------- heatmap
    def _heatmap(
        self,
        params: Mapping[str, Any],
        state: PositionState,
        knobs: Mapping[str, Any],
        positions: Sequence[float],
        selected_pair: int,
        selected_token: int,
        pairs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        rows = _int_value(params.get("heat_rows"), "heat_rows", default=40, min_v=1, max_v=128)
        start_raw = params.get("heat_start")
        start = _int_value(start_raw, "heat_start", default=0) if start_raw is not None and str(start_raw).strip() != "" else 0
        axis = [start + r for r in range(rows)]
        scaling = float(knobs.get("rope_scale", 1.0))
        theta = float(knobs.get("rope_theta", self.m.knobs.get("rope_theta", 10000.0)))
        enabled = bool(knobs.get("use_rope", True))
        dh = int(self.m.dh)
        freq_indices = [int(pr["frequency_index"]) if pr.get("frequency_index") is not None else i for i, pr in enumerate(pairs)]
        inv_freqs = [1.0 / (theta ** ((2.0 * float(kidx)) / float(dh))) for kidx in freq_indices]
        freqs_eff = [f / scaling for f in inv_freqs]
        wavelengths = [(2.0 * math.pi / f) if f != 0 else None for f in freqs_eff]
        cos_grid: list[list[float]] = []
        sin_grid: list[list[float]] = []
        angle_grid: list[list[float]] = []
        for pos in axis:
            crow: list[float] = []
            srow: list[float] = []
            arow: list[float] = []
            for f in freqs_eff:
                ang = float(pos) * f if enabled else 0.0
                crow.append(math.cos(ang))
                srow.append(math.sin(ang))
                arow.append(math.degrees(ang))
            cos_grid.append(crow)
            sin_grid.append(srow)
            angle_grid.append(arow)
        sel_pos = float(positions[selected_token]) if selected_token < len(positions) else 0.0
        sel_row = None
        if float(sel_pos).is_integer() and start <= int(sel_pos) < start + rows:
            sel_row = int(sel_pos) - start
        return {
            "derived": True,
            "sampled": True,
            "enabled": enabled,
            "rows": rows,
            "cols": len(pairs),
            "position_start": start,
            "positions": axis,
            "frequency_indices": freq_indices,
            "pair_indices": list(range(len(pairs))),
            "inv_freq": inv_freqs,
            "inv_freq_effective": freqs_eff,
            "wavelengths": wavelengths,
            "cos": cos_grid,
            "sin": sin_grid,
            "angles_deg": angle_grid,
            "selected_position": sel_pos,
            "selected_row": sel_row,
            "selected_column": int(selected_pair),
            "selected_frequency_index": int(pairs[selected_pair].get("frequency_index", selected_pair)),
            "value_range": [-1.0, 1.0],
            "labels": {
                "grid": f"derived from effective RoPE knobs on sampled integer positions {start}..{start + rows - 1} x {len(pairs)} frequency pairs",
                "angle": "cell angle = position * inv_freq / rope_scale (0 when RoPE disabled)",
            },
        }

    # ------------------------------------------------------ shift comparison
    def _pair_vectors_for_compare(
        self,
        cap: Mapping[str, Any],
        *,
        slot: int,
        q_token: int, k_token: int, qh: int, kh: int, d0: int, d1: int,
    ) -> dict[str, Any]:
        q_act, _ = self._vec(cap, ("q", "rope_q", "q_reshape"), slot, q_token, qh)
        k_act, _ = self._vec(cap, ("k", "rope_k", "k_reshape"), slot, k_token, kh)
        if q_act is None or k_act is None:
            return {"available": False}
        qp = [float(q_act[d0].item()), float(q_act[d1].item())]
        kp = [float(k_act[d0].item()), float(k_act[d1].item())]
        dot = qp[0] * kp[0] + qp[1] * kp[1]
        return {
            "available": True,
            "q_pair": qp,
            "k_pair": kp,
            "pair_dot": dot,
            "q_pair_norm": math.hypot(qp[0], qp[1]),
            "k_pair_norm": math.hypot(kp[0], kp[1]),
        }

    def _shift_comparison(
        self,
        state: PositionState,
        sel: Mapping[str, Any],
        knobs: Mapping[str, Any],
        positions: Sequence[float],
        info: Mapping[str, Any],
        *,
        common_shift: float,
        relative_shift: float,
    ) -> dict[str, Any]:
        slot = int(info["slot"])
        q_token = int(info["query_token"])
        k_token = int(info["key_token"])
        qh = int(info["query_head"])
        kh = int(info["kv_head"])
        d0, d1 = [int(x) for x in info["pair_dims"]]
        k = int(info["frequency_index"])
        use_rope = bool(info["use_rope"])
        inv_freq_eff = float(info["inv_freq_effective"])
        dh = int(self.m.dh)
        # Baseline capture.
        base_cap, base_positions, base_knobs = self._capture(state, positions=positions, knobs=knobs)
        base = self._pair_vectors_for_compare(base_cap, slot=slot, q_token=q_token, k_token=k_token, qh=qh, kh=kh, d0=d0, d1=d1)
        # Common shift: add shift to every token position.
        common_positions = [float(p) + common_shift for p in base_positions]
        common_cap, _cp, _ck = self._capture(state, positions=common_positions, knobs=base_knobs)
        common = self._pair_vectors_for_compare(common_cap, slot=slot, q_token=q_token, k_token=k_token, qh=qh, kh=kh, d0=d0, d1=d1)
        # Relative displacement: shift only the selected query token position (or key when projection k).
        rel_positions = list(base_positions)
        rel_positions[q_token] = float(rel_positions[q_token]) + relative_shift
        rel_cap, _rp, _rk = self._capture(state, positions=rel_positions, knobs=base_knobs)
        rel = self._pair_vectors_for_compare(rel_cap, slot=slot, q_token=q_token, k_token=k_token, qh=qh, kh=kh, d0=d0, d1=d1)

        def _angles(positions_list: Sequence[float]) -> dict[str, Any]:
            q_pos = float(positions_list[q_token])
            k_pos = float(positions_list[k_token])
            rel_p = q_pos - k_pos
            q_ang = (q_pos * inv_freq_eff) if use_rope else 0.0
            k_ang = (k_pos * inv_freq_eff) if use_rope else 0.0
            rel_ang = (rel_p * inv_freq_eff) if use_rope else 0.0
            wrap = lambda a: ((a + math.pi) % (2.0 * math.pi)) - math.pi
            return {
                "query_position": q_pos,
                "key_position": k_pos,
                "relative_position": rel_p,
                "query_angle_rad": q_ang,
                "key_angle_rad": k_ang,
                "relative_angle_rad": rel_ang,
                "query_angle_wrapped_rad": wrap(q_ang),
                "key_angle_wrapped_rad": wrap(k_ang),
                "relative_angle_wrapped_rad": wrap(rel_ang),
            }

        base_angles = _angles(base_positions)
        common_angles = _angles(common_positions)
        rel_angles = _angles(rel_positions)
        dot0 = float(base.get("pair_dot", 0.0))
        dot_common = float(common.get("pair_dot", 0.0))
        dot_rel = float(rel.get("pair_dot", 0.0))
        tol = lambda a, b: _INVARIANCE_ATOL + _INVARIANCE_RTOL * max(abs(a), abs(b))
        common_delta = dot_common - dot0
        rel_delta = dot_rel - dot0
        common_invariant = bool(base.get("available") and common.get("available") and abs(common_delta) <= tol(dot0, dot_common))
        rel_changed = bool(base.get("available") and rel.get("available") and abs(rel_delta) > tol(dot0, dot_rel)) if use_rope else False
        common_angle_changed = bool(abs(common_angles["query_angle_rad"] - base_angles["query_angle_rad"]) > 1e-9)
        rel_angle_changed = bool(abs(rel_angles["relative_angle_rad"] - base_angles["relative_angle_rad"]) > 1e-9)
        norms_ok = bool(
            base.get("available") and common.get("available") and rel.get("available")
            and _close(base["q_pair_norm"], common["q_pair_norm"], atol=_NORM_TOL, rtol=_NORM_TOL)
            and _close(base["k_pair_norm"], common["k_pair_norm"], atol=_NORM_TOL, rtol=_NORM_TOL)
            and _close(base["q_pair_norm"], rel["q_pair_norm"], atol=_NORM_TOL, rtol=_NORM_TOL)
            and _close(base["k_pair_norm"], rel["k_pair_norm"], atol=_NORM_TOL, rtol=_NORM_TOL)
        )
        out = {
            "available": bool(base.get("available") and common.get("available") and rel.get("available")),
            "derived_from_captures": True,
            "rope_enabled": use_rope,
            "common_shift_tokens": common_shift,
            "relative_displacement_tokens": relative_shift,
            "q_token": q_token,
            "k_token": k_token,
            "baseline": {**base, **base_angles},
            "common_shift": {
                **common,
                **common_angles,
                "delta_pair_dot": common_delta,
                "abs_delta_pair_dot": abs(common_delta),
                "invariant": common_invariant,
                "norms_preserved": norms_ok,
                "angles_changed": common_angle_changed,
                "relative_position_preserved": bool(abs(common_angles["relative_position"] - base_angles["relative_position"]) <= 1e-12),
                "relative_angle_preserved": bool(abs(common_angles["relative_angle_wrapped_rad"] - base_angles["relative_angle_wrapped_rad"]) <= 1e-9),
                "explanation": (
                    "shifting every token by the same offset adds the same angle to Q and K pair vectors, leaving their relative displacement and pair dot invariant"
                    if use_rope else "RoPE is disabled, so a position shift changes neither the angles nor the dot product"
                ),
            },
            "relative_displacement": {
                **rel,
                **rel_angles,
                "delta_pair_dot": rel_delta,
                "abs_delta_pair_dot": abs(rel_delta),
                "changed": rel_changed,
                "norms_preserved": norms_ok,
                "relative_angle_changed": rel_angle_changed,
                "relative_angle_delta_rad": rel_angles["relative_angle_rad"] - base_angles["relative_angle_rad"],
                "explanation": (
                    "changing only the query token's position changes the relative displacement and relative angle, so the pair dot changes"
                    if use_rope else "RoPE is disabled; moving one token has no rotational effect"
                ),
            },
            "tolerance": {"atol": _INVARIANCE_ATOL, "rtol": _INVARIANCE_RTOL, "zero_shift_identity": True},
            "checks": {
                "shared_offset_invariant": common_invariant,
                "relative_displacement_changes_dot": rel_changed if use_rope else None,
                "norms_preserved": norms_ok,
                "angles_change_under_common_shift": common_angle_changed if use_rope else False,
                "relative_angle_preserved_under_common_shift": bool(abs(common_angles["relative_angle_wrapped_rad"] - base_angles["relative_angle_wrapped_rad"]) <= 1e-9),
            },
            "warnings": [] if use_rope else ["RoPE is disabled: displacement comparisons are identity transforms."],
            "labels": {
                "source": "baseline, common shift and relative displacement are separate authoritative full forward captures on isolated candidate positions (no live cache reads)",
                "invariance": "pair_dot is derived from captured Q/K vectors; invariance tolerance is reported",
            },
        }
        return out

    # --------------------------------------------------------------- edits
    def _plan_edit(
        self,
        state: PositionState,
        params: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before editing positions/RoPE", reason="empty_context")
        edit_in, insp_in = _split_edit_selection(params)
        kind_raw = edit_in.get("kind", edit_in.get("action", edit_in.get("type", "")))
        if not isinstance(kind_raw, str) or not kind_raw.strip():
            raise _err("invalid_request", "edit requires kind (pos_offset, position, rope_scale, rope_theta, use_rope)", reason="missing_edit_kind")
        kind_key = kind_raw.strip().lower().replace("-", "_").replace(" ", "_")
        kind = {
            "pos_offset": "pos_offset", "offset": "pos_offset", "absolute_offset": "pos_offset",
            "position": "position", "position_override": "position", "token_position": "position",
            "set_pos": "position", "pos_override": "position",
            "rope_scale": "rope_scale", "frequency_scaling": "rope_scale", "freq_scale": "rope_scale",
            "rope_theta": "rope_theta", "base": "rope_theta", "theta": "rope_theta", "rope_base": "rope_theta",
            "use_rope": "use_rope", "enabled": "use_rope", "enable_rope": "use_rope", "rope_enabled": "use_rope",
        }.get(kind_key)
        if kind is None:
            raise _err(
                "invalid_request", f"unknown position edit kind {kind_raw!r}", reason="unknown_edit_kind",
                allowed=["pos_offset", "position", "rope_scale", "rope_theta", "use_rope"],
            )
        policy = self.policy()
        base = state.clone()
        after = state.clone()
        live_knobs = dict(m.knobs)
        live_offset = int(getattr(s, "pos_offset", 0) or 0)
        edit_meta: dict[str, Any] = {"kind": kind}
        if kind in ("rope_scale", "rope_theta", "use_rope"):
            knob_key = kind
            if _is_learned_position_model(m) or knob_key not in live_knobs:
                reason = "unsupported_model_policy"
                detail = _learned_position_meta(m)["rope_disabled_reason"] if _is_learned_position_model(m) else (
                    f"model does not expose the {knob_key!r} knob; this edit is unsupported for the model policy"
                )
                raise _err(
                    "unsupported_model_policy",
                    f"RoPE control {knob_key!r} is disabled: {detail}" if _is_learned_position_model(m) else detail,
                    reason=reason, knob=knob_key, supported_knobs=policy.get("supported_knobs"),
                    model_policy=policy.get("position_scheme") or "rope", detail=detail,
                )
        if kind == "pos_offset":
            raw = edit_in.get("offset", edit_in.get("value", edit_in.get("pos_offset")))
            val = _int_value(raw, "offset", min_v=-1_000_000, max_v=1_000_000)
            after.pos_offset = int(val)
            edit_meta.update({
                "field": "pos_offset", "before": base.pos_offset, "after": int(val),
                "live_value": live_offset, "value": int(val),
                "label": f"absolute position offset = {int(val):+d} (live {live_offset:+d})",
                "description": f"sets live pos_offset {live_offset} -> {int(val)} for tokens without a custom/override position",
            })
        elif kind == "position":
            token_raw = edit_in.get("token", edit_in.get("token_index", edit_in.get("index")))
            token = _int_value(token_raw, "token", min_v=0, max_v=len(ctx) - 1)
            uid = int(ctx[token].get("uid", -1))
            raw_val = edit_in.get("position", edit_in.get("pos", edit_in.get("value")))
            mode_raw = str(edit_in.get("mode", "") or "").strip().lower()
            clear = bool(edit_in.get("clear") is True or mode_raw in ("reset", "clear", "default", "remove"))
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()) or raw_val == "":
                if clear or raw_val is None:
                    clear = True
            prev_present = uid in base.positions
            prev_val = base.positions.get(uid)
            if clear:
                after.positions.pop(uid, None)
                edit_meta.update({
                    "field": "position", "token": token, "uid": uid, "clear": True,
                    "before": prev_val if prev_present else None, "after": None,
                    "before_override_present": prev_present, "after_override_present": False,
                    "label": f"clear position override for token #{token} (uid {uid})",
                    "description": f"removes isolated position override for token #{token}; falls back to custom position or index + offset",
                })
            else:
                val = _finite_float(raw_val, "position")
                after.positions[uid] = float(val)
                edit_meta.update({
                    "field": "position", "token": token, "uid": uid, "clear": False,
                    "before": _jnum(prev_val) if prev_present else None, "after": float(val),
                    "before_override_present": prev_present, "after_override_present": True,
                    "value": float(val),
                    "label": f"position override token #{token} uid {uid} = {val:g} (was {prev_val if prev_present else 'default'})",
                    "description": f"sets absolute position override for token #{token} (uid {uid}) to {val:g}",
                })
        elif kind == "rope_scale":
            raw = edit_in.get("value", edit_in.get("factor", edit_in.get("scale", edit_in.get("rope_scale"))))
            if isinstance(raw, Mapping):
                raw = raw.get("value")
            val = _finite_float(raw, "value")
            if val <= 0:
                raise _err("invalid_request", "rope_scale (frequency scaling) must be > 0", reason="invalid_ropecale", value=val)
            after.rope_scale = float(val)
            edit_meta.update({
                "field": "rope_scale", "before": base.rope_scale, "after": float(val),
                "live_value": _jnum(live_knobs.get("rope_scale", 1.0)), "value": float(val),
                "label": f"frequency scaling rope_scale = {val:g} (live {live_knobs.get('rope_scale', 1.0)})",
                "description": f"sets position/frequency scaling rope_scale -> {val:g}; angle = position / rope_scale * inv_freq",
            })
        elif kind == "rope_theta":
            raw = edit_in.get("value", edit_in.get("base", edit_in.get("theta", edit_in.get("rope_theta"))))
            if isinstance(raw, Mapping):
                raw = raw.get("value")
            val = _finite_float(raw, "value")
            if val <= 0:
                raise _err("invalid_request", "rope_theta (base) must be > 0", reason="invalid_ropetheta", value=val)
            after.rope_theta = float(val)
            edit_meta.update({
                "field": "rope_theta", "before": base.rope_theta, "after": float(val),
                "live_value": _jnum(live_knobs.get("rope_theta")), "value": float(val),
                "label": f"RoPE base theta = {val:g} (live {live_knobs.get('rope_theta')})",
                "description": f"sets RoPE base theta -> {val:g}; inv_freq_i = theta^(-2i/d_head)",
            })
        elif kind == "use_rope":
            raw = edit_in.get("value", edit_in.get("enabled", edit_in.get("use_rope")))
            if isinstance(raw, Mapping):
                raw = raw.get("value")
            if raw is None:
                raise _err("invalid_request", "use_rope edit requires enabled/value boolean", reason="missing_parameter", field="value")
            val = _bool_value(raw, "use_rope")
            after.use_rope = val
            edit_meta.update({
                "field": "use_rope", "before": base.use_rope, "after": val,
                "live_value": bool(live_knobs.get("use_rope", True)), "value": val,
                "label": f"RoPE enabled = {str(val).lower()} (live {str(bool(live_knobs.get('use_rope', True))).lower()})",
                "description": f"{'enables' if val else 'disables'} RoPE rotation for the isolated candidate state",
            })
        edit_meta["id"] = None
        edit_meta["undo"] = {"field": edit_meta.get("field"), "kind": kind}
        if _is_learned_position_model(m):
            # Validate every resulting context position against the finite learned table.
            self._learned_effective_positions(after)
        return {
            "edit": edit_meta,
            "insp": insp_in,
            "before_state": base,
            "after_state": after,
            "snapshot_before": base,
        }

    def _preview_edit_learned(
        self,
        plan: Mapping[str, Any],
        params: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        base = plan["before_state"]
        after = plan["after_state"]
        edit = plan["edit"]
        insp_in = dict(plan.get("insp") or {})
        if edit["kind"] == "position" and insp_in.get("token") is None:
            insp_in["token"] = int(edit["token"])
        if edit["kind"] == "pos_offset" and insp_in.get("token") is None and getattr(self.s, "ctx", None):
            insp_in["token"] = len(self.s.ctx) - 1
        before_body = self.position_table(insp_in, state=base, workspace_summary=workspace_summary, control=control)
        if after == base:
            after_body = copy.deepcopy(before_body)
        else:
            after_body = self.position_table(insp_in, state=after, workspace_summary=workspace_summary, control=control)

        def _summary(b: Mapping[str, Any]) -> dict[str, Any]:
            pos = b.get("position") or {}
            emb = b.get("embeddings") or {}
            rows = (b.get("table_lookup") or {}).get("rows") or []
            return {
                "selection": {k: (b.get("selection") or {}).get(k) for k in ("projection", "slot", "layer", "occurrence", "token", "position")},
                "position": {
                    "position_id": pos.get("position_id"), "position_exact": pos.get("position_exact"),
                    "position_scheme": pos.get("position_scheme"), "table_key": pos.get("table_key"),
                    "table_rows": pos.get("table_rows"), "in_range": pos.get("in_range"),
                    "live_position": pos.get("live_position"), "default_position": pos.get("default_position"),
                    "position_source": pos.get("position_source"), "offset": pos.get("offset"),
                },
                "table_lookup": {
                    "key": (b.get("table_lookup") or {}).get("key"),
                    "requested_positions": (b.get("table_lookup") or {}).get("requested_positions"),
                    "rows": [{"position": r.get("position"), "summary": r.get("summary"), "values": r.get("values")} for r in rows],
                },
                "embeddings": (None if not emb else {
                    "token_index": emb.get("token_index"), "token_id": emb.get("token_id"), "position": emb.get("position"),
                    "token_row_summary": emb.get("token_row_summary"),
                    "position_row_summary": emb.get("position_row_summary"),
                    "combined_summary": emb.get("combined_summary"),
                    "combined_values": emb.get("combined_values"),
                }),
                "rope": copy.deepcopy(b.get("rope")),
            }

        before_summary = _summary(before_body)
        after_summary = _summary(after_body)
        pb, pa = before_summary["position"], after_summary["position"]
        eb, ea = before_summary["embeddings"], after_summary["embeddings"]
        diff = {
            "position": {
                "before": pb.get("position_id"), "after": pa.get("position_id"),
                "delta": (pa.get("position_id") - pb.get("position_id")) if isinstance(pa.get("position_id"), (int, float)) and isinstance(pb.get("position_id"), (int, float)) else None,
            },
            "table_row": {
                "before": (before_summary["table_lookup"]["rows"][0]["summary"] if before_summary["table_lookup"]["rows"] else None),
                "after": (after_summary["table_lookup"]["rows"][0]["summary"] if after_summary["table_lookup"]["rows"] else None),
            },
            "combined_embedding": {
                "before": (eb or {}).get("combined_summary"), "after": (ea or {}).get("combined_summary"),
            },
            "rope": {"enabled_before": False, "enabled_after": False, "reason": "learned_absolute_positions"},
        }
        out = dict(after_body)
        out.update({
            "action": action_for_mode(mode_label),
            "edit": copy.deepcopy(edit),
            "change": {
                "kind": edit["kind"], "field": edit.get("field"),
                "before": edit.get("before"), "after": edit.get("after"),
                "live_value": edit.get("live_value"),
                "label": edit.get("label"), "description": edit.get("description"),
            },
            "before": before_summary,
            "after": after_summary,
            "diff": diff,
            "focus": {"edit": copy.deepcopy(edit), "selection": (after_body.get("selection") or {})},
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int((workspace_summary or {}).get("revision", 0)),
            "read_only_preview": True,
            "explicit_commit_required": True,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        })
        plan["selection"] = (after_body.get("selection") or {})
        return out, dict(plan)

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: PositionState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        base = state or PositionState()
        plan = self._plan_edit(base, p)
        if _is_learned_position_model(self.m):
            return self._preview_edit_learned(
                plan, p, workspace_summary=workspace_summary, control=control, mode_label=mode_label,
            )
        after = plan["after_state"]
        edit = plan["edit"]
        # Selection defaults: follow edit token when relevant; parse once against base capture.
        insp_in = dict(plan.get("insp") or {})
        if edit["kind"] == "position" and insp_in.get("token") is None:
            insp_in["token"] = int(edit["token"])
        if insp_in.get("projection") is None and edit["kind"] == "position" and p.get("projection") is None:
            # keep default projection; caller can explicitly choose.
            pass
        base_cap, base_positions, base_knobs = self._capture(base)
        sel = self._parse_selection(insp_in, base_cap)
        if after == base:
            after_cap, after_positions, after_knobs = base_cap, base_positions, base_knobs
        else:
            after_cap, after_positions, after_knobs = self._capture(after)
        sel = self._parse_selection(insp_in, after_cap)
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        before_body = self._inspect_body(
            base_cap, sel, base, base_positions, base_knobs,
            workspace_summary=workspace_summary, control=control,
            include_heatmap=False, action="before_preview", workspace_revision=ws_rev,
        )
        after_body = self._inspect_body(
            after_cap, sel, after, after_positions, after_knobs,
            workspace_summary=workspace_summary, control=control,
            include_heatmap=True, action="preview_edit", workspace_revision=ws_rev,
        )
        # Structured comparison / diff.
        def _summary(b: Mapping[str, Any]) -> dict[str, Any]:
            pos = b.get("position") or {}
            freq = b.get("frequency") or {}
            rot = b.get("rotation") or {}
            dot = b.get("dot_contribution") or {}
            cregen = b.get("cache_regeneration") or {}
            selb = b.get("selection") or {}
            return {
                "selection": {k: selb.get(k) for k in ("projection", "slot", "layer", "occurrence", "token", "head", "kv_head", "pair_index", "frequency_index", "dims", "dot_token")},
                "position": {
                    "position_id": pos.get("position_id"),
                    "position_exact": pos.get("position_exact"),
                    "live_position": pos.get("live_position"),
                    "default_position": pos.get("default_position"),
                    "override_present": pos.get("override_present"),
                    "position_source": pos.get("position_source"),
                    "offset": pos.get("offset"),
                },
                "frequency": {
                    "base": freq.get("base"),
                    "scaling": freq.get("scaling"),
                    "enabled": freq.get("enabled"),
                    "index": freq.get("index"),
                    "inv_freq": freq.get("inv_freq"),
                    "inv_freq_effective": freq.get("inv_freq_effective"),
                    "angle_rad": freq.get("angle_rad"),
                    "angle_deg": freq.get("angle_deg"),
                    "angle_wrapped_rad": freq.get("angle_wrapped_rad"),
                    "configured_angle_rad": freq.get("configured_angle_rad"),
                    "sin": freq.get("sin"),
                    "cos": freq.get("cos"),
                    "wavelength_tokens": freq.get("wavelength_tokens"),
                    "applied": freq.get("applied"),
                    "zero_angle": freq.get("zero_angle"),
                },
                "rotation": {
                    "pair_dims": rot.get("pair_dims"),
                    "pre_pair": rot.get("pre_pair"),
                    "derived_post_pair": rot.get("derived_post_pair"),
                    "actual_post_pair": rot.get("actual_post_pair"),
                    "matrix": rot.get("matrix"),
                    "norm_preserved": rot.get("norm_preserved"),
                    "pair_pre_norm": rot.get("pair_pre_norm"),
                    "pair_post_norm": rot.get("pair_post_norm"),
                    "full_norm_delta": rot.get("full_norm_delta"),
                    "max_abs_error": rot.get("max_abs_error"),
                    "matches_actual": rot.get("matches_actual"),
                    "is_identity": rot.get("is_identity"),
                    "zero_angle": rot.get("zero_angle"),
                },
                "dot_contribution": {
                    "pair_dot": dot.get("pair_dot"),
                    "total_dot": dot.get("total_dot"),
                    "pair_share_of_total_dot": dot.get("pair_share_of_total_dot"),
                    "relative_position": dot.get("relative_position"),
                    "relative_angle_rad": dot.get("relative_angle_rad"),
                    "scaled_pair_score": (dot.get("scaled") or {}).get("pair_score"),
                    "scaled_total_score": (dot.get("scaled") or {}).get("total_score"),
                },
                "cache_regeneration": {
                    "requires_regeneration": cregen.get("requires_regeneration"),
                    "regenerate_count": cregen.get("regenerate_count"),
                    "evict_count": cregen.get("evict_count"),
                    "config_changed": cregen.get("config_changed"),
                    "position_change_count": cregen.get("position_change_count"),
                    "stale_entries_live": cregen.get("stale_entries_live"),
                    "policy": cregen.get("policy"),
                    "selected_key": cregen.get("selected_key"),
                    "to_regenerate": cregen.get("to_regenerate"),
                    "knob_changes": cregen.get("knob_changes"),
                    "position_changes": cregen.get("position_changes"),
                },
            }

        before_summary = _summary(before_body)
        after_summary = _summary(after_body)
        fb = before_summary["frequency"]
        fa = after_summary["frequency"]
        rb = before_summary["rotation"]
        ra = after_summary["rotation"]
        db = before_summary["dot_contribution"]
        da = after_summary["dot_contribution"]
        pos_b = before_summary["position"]
        pos_a = after_summary["position"]
        diff = {
            "position": {"before": pos_b.get("position_id"), "after": pos_a.get("position_id"), "delta": (pos_a.get("position_id") - pos_b.get("position_id")) if isinstance(pos_a.get("position_id"), (int, float)) and isinstance(pos_b.get("position_id"), (int, float)) else None},
            "angle_rad": {"before": fb.get("angle_rad"), "after": fa.get("angle_rad"), "delta": (fa.get("angle_rad") - fb.get("angle_rad")) if all(isinstance(x, (int, float)) for x in (fb.get("angle_rad"), fa.get("angle_rad"))) else None},
            "cos": {"before": fb.get("cos"), "after": fa.get("cos")},
            "sin": {"before": fb.get("sin"), "after": fa.get("sin")},
            "base": {"before": (fb.get("base") or {}).get("effective"), "after": (fa.get("base") or {}).get("effective")},
            "scaling": {"before": (fb.get("scaling") or {}).get("effective"), "after": (fa.get("scaling") or {}).get("effective")},
            "enabled": {"before": (fb.get("enabled") or {}).get("effective"), "after": (fa.get("enabled") or {}).get("effective")},
            "rotated_pair": {"before": rb.get("actual_post_pair"), "after": ra.get("actual_post_pair")},
            "pair_dot": {"before": db.get("pair_dot"), "after": da.get("pair_dot"), "delta": (da.get("pair_dot") - db.get("pair_dot")) if isinstance(da.get("pair_dot"), (int, float)) and isinstance(db.get("pair_dot"), (int, float)) else None},
            "total_dot": {"before": db.get("total_dot"), "after": da.get("total_dot")},
            "norm_preserved_before": rb.get("norm_preserved"),
            "norm_preserved_after": ra.get("norm_preserved"),
            "matches_actual_after": ra.get("matches_actual"),
            "is_identity_before": rb.get("is_identity"),
            "is_identity_after": ra.get("is_identity"),
            "cache_regeneration_before": before_summary["cache_regeneration"],
            "cache_regeneration_after": after_summary["cache_regeneration"],
        }
        out = dict(after_body)
        out.update({
            "action": action_for_mode(mode_label),
            "edit": copy.deepcopy(edit),
            "change": {
                "kind": edit["kind"], "field": edit.get("field"),
                "before": edit.get("before"), "after": edit.get("after"),
                "live_value": edit.get("live_value"),
                "label": edit.get("label"),
                "description": edit.get("description"),
            },
            "before": before_summary,
            "after": after_summary,
            "diff": diff,
            "focus": {
                "edit": copy.deepcopy(edit),
                "selection": {k: (after_body.get("selection") or {}).get(k) for k in ("projection", "slot", "layer", "occurrence", "token", "head", "kv_head", "pair_index", "frequency_index", "dims", "dot_token")},
            },
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "read_only_preview": True,
            "explicit_commit_required": True,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        })
        plan["selection"] = {k: (after_body.get("selection") or {}).get(k) for k in ("projection", "slot", "layer", "occurrence", "token", "head", "kv_head", "pair_index", "frequency_index", "dims", "dot_token")}
        return out, plan


def action_for_mode(mode_label: str) -> str:
    if mode_label in ("control_apply_isolated", "v1_apply_isolated"):
        return "apply_edit"
    return "preview_edit"


# --------------------------------------------------------------- workspaces
class PositionWorkspaceIsolated:
    """Isolated virtual position/RoPE workspace (never mutates the live parent)."""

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
        self.workspace_id = workspace_id or f"posws-{self.control_id}"
        self.state = PositionState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> PositionEngine:
        return PositionEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": POSITION_SCHEMA,
            "version": POSITION_VERSION,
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
                "isolation": "isolated virtual position/RoPE workspace: pos_offset, per-token position overrides, base theta, frequency scaling rope_scale and use_rope affect only authoritative candidate captures; live control/session/model/cache state is never mutated",
                "stale": "candidate captures recompute the full forward fresh; cached key regeneration requirements are reported and stale keys are never mixed into candidate values",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None, force_compare: bool = False) -> dict[str, Any]:
        out = self.engine.inspect(
            params or {}, state=self.state, workspace_summary=self.summary(), control=control, force_compare=force_compare,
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
        if opn == "compare":
            out = self.inspect(params, control=control, force_compare=True)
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
        raise _err("invalid_request", f"unsupported position preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(), control=control,
            mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["before_state"].clone()
        self.seq += 1
        entry_id = f"pos-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = plan["after_state"].clone()
        entry = {
            "id": entry_id,
            "kind": edit["kind"],
            "label": edit["label"],
            "edit": copy.deepcopy(edit),
            "virtual_override": True,
            "field": edit.get("field"),
        }
        self.entries.append(entry)
        self.undo_stack.append({
            "entry_id": entry_id, "kind": edit["kind"], "field": edit.get("field"),
            "prev_state": prev_state, "edit": copy.deepcopy(edit),
        })
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        out = copy.deepcopy(preview)
        out.update({
            "action": "apply_edit",
            "accepted": True,
            "committed": {
                "scope": "isolated_virtual",
                "field": edit.get("field"),
                "edit_id": entry_id,
                "edit": copy.deepcopy(edit),
                "parent_untouched": True,
                "virtual_override": True,
                "live_branch_mutated": False,
                "live_cache_mutated": False,
            },
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "parent_untouched": True,
            "isolated": True,
            "command": {"id": command_id},
        })
        return out

    def undo(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated position workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": POSITION_SCHEMA,
            "version": POSITION_VERSION,
            "ok": True,
            "action": "undo",
            "accepted": True,
            "reverted": {
                "kind": rec.get("kind"),
                "field": rec.get("field"),
                "edit_id": eid,
                "restored": True,
            },
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = PositionState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": POSITION_SCHEMA,
            "version": POSITION_VERSION,
            "ok": True,
            "action": "reset",
            "accepted": True,
            "changed": changed,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class PositionManager:
    """v1 branch-scoped isolated position workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, PositionWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> PositionWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown position workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = PositionWorkspaceIsolated(
                workspace_id=f"posws-v1-{key}", control_id=f"v1:{key}",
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
            eng = PositionEngine(self.s, self.m, self.tok)
            return {
                "schema": POSITION_SCHEMA,
                "version": POSITION_VERSION,
                "ok": True,
                "workspace": ws.summary(),
                "bind": eng.bind({"workspace_revision": int(ws.revision)}),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "model_policy": eng.policy(),
                "labels": {
                    "state": "read-only v1 branch position workspace state bound to returned session/cache revisions; edits are isolated and never mutate live v1 state",
                },
            }

    def position_table(self, params: Mapping[str, Any]) -> dict[str, Any]:
        with self.s.lock:
            eng = PositionEngine(self.s, self.m, self.tok)
            out = eng.position_table(params)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            return out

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
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for position workspace commands", reason="missing_command_id")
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
                    raise _err("command_conflict", "command_id was already used with a different position workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
            if op in ("edit", "apply_edit"):
                out = ws.apply_edit(params, command_id=command_id)
            elif op == "undo":
                out = ws.undo(command_id=command_id)
            elif op == "reset":
                out = ws.reset(command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown position workspace command op {op!r}", reason="unknown_op")
            out["schema"] = POSITION_SCHEMA
            out["version"] = POSITION_VERSION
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
