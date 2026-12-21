"""Ticket 17 · trace a neuron through the feed-forward block.

Authoritative MLP math runs in Python over a fresh full forward capture of the
real model (reusing :func:`lab.norms.capture_forward` with isolated edits,
selected-slot capture, full logits and an edit context).  The browser only
renders backend-derived values, never model arithmetic.

Visible chain for one selected layer slot / token / neuron / residual output
coordinate:

    normalized MLP input (post_attention_norm or resid_mid)
      -> gate_proj matmul (gated formula) & up_proj matmul (reuses QkvEngine._matmul_block)
      -> activation curve, argument, derivative, saturation & captured gate_activation
      -> product act(gate) * up (or plain act(up)) -> post-hook act
      -> down_proj column & signed neuron write to the residual coordinate
      -> resid_mid + mlp_out = mlp_add -> resid_post, plus recomputed target logits.

The module also exposes neuron distribution across tokens, saturation and
sparsity definitions, magnitude vs signed-contribution rankings with explicit
omitted mass, tiled reductions, a whole-block reconstruction from neuron writes
and a gated vs plain formula comparison by capability.

Isolated workspace rules edit channel values (`act`, `gate`, `up`, or the
activation input `pre_act`), clamp/scale/set/mean/patch vectors, or switch the
supported nonlinearity / MLP formula.  Candidate captures always recompute a
fresh full forward; live session state, weights, interventions and cache are
never mutated.  V1 behaviour is unchanged unless the new MLP endpoints or
workspaces are used.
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

from . import mix as Mix
from . import norms as Norm
from . import qkv as Qkv
from .model import ACTIVATIONS

MLP_SCHEMA = "glassbox.v2.mlp"
MLP_VERSION = 1
MLP_CAPTURE_OPS = set(Qkv.CAPTURE_OPS) | {
    "resid_pre", "resid_mid", "post_attention_norm", "input_norm",
    "gate_proj", "up_proj", "gate_activation", "mlp_product", "act",
    "down_proj", "mlp_out", "mlp_add", "resid_post", "attn_add", "attn_out",
    "final_norm", "final", "logits",
}
MLP_ANCHORS = ("act", "pre_act", "gate", "up")
MLP_CHANNEL_KINDS = ("zero", "rescale", "clamp", "set", "patch", "mean")
MLP_KNOB_KINDS = ("nonlinearity", "formula")
MLP_KINDS = MLP_CHANNEL_KINDS + MLP_KNOB_KINDS

_TOL = 5e-4
_RTOL = 2e-4
_PRED_ATOL = 2e-5
_PRED_RTOL = 1e-4


class MlpError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> MlpError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return MlpError(code, message, status=status, details=d)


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


def _close(a: float, b: float, *, atol: float = _TOL, rtol: float = _RTOL) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def _pred_close(a: float, b: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= _PRED_ATOL + _PRED_RTOL * max(abs(a), abs(b))


def _float_tol(sum_abs: float) -> float:
    eps = float(torch.finfo(torch.float32).eps)
    return max(1e-6, eps * max(1.0, float(sum_abs)) * 8.0)


def _elem_tol(vals: torch.Tensor) -> float:
    eps = float(torch.finfo(torch.float32).eps)
    if vals.numel() == 0:
        return 1e-6
    mx = float(vals.abs().max().item())
    return max(1e-5, eps * max(1.0, mx) * 8.0)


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


def _int_list(raw: Any, field_name: str, *, min_v: int, max_v: int) -> list[int]:
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    elif isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        items = [raw]
    out: list[int] = []
    for x in items:
        v = _int_value(x, field_name, min_v=min_v, max_v=max_v)
        if v not in out:
            out.append(v)
    if not out:
        raise _err("invalid_request", f"{field_name} must contain at least one channel", reason="empty_list", field=field_name)
    return out


def _tensor2d(t: torch.Tensor | None, name: str, shape: Sequence[int]) -> torch.Tensor:
    if t is None:
        raise _err("failed", f"capture missing tensor {name}", status=500, reason="capture_missing_tensor", tensor=name)
    out = t.detach().to("cpu")
    if out.dim() == len(shape) + 1 and int(out.shape[0]) == 1:
        out = out[0]
    if tuple(int(x) for x in out.shape) != tuple(int(x) for x in shape):
        raise _err(
            "failed", f"captured {name} has unexpected shape {list(out.shape)} expected {list(shape)}",
            status=500, reason="capture_shape_mismatch", tensor=name, shape=list(out.shape),
        )
    return out


def _tensor_at(cap: Mapping[str, Any], op: str, slot: int) -> torch.Tensor | None:
    t = (cap.get("tensors") or {}).get((op, int(slot)))
    return t.detach().to("cpu") if isinstance(t, torch.Tensor) else None


def _delta_field(b: Any, a: Any) -> dict[str, Any]:
    nb = None
    na = None
    try:
        if b is not None and not isinstance(b, str):
            nb = float(b)
        if a is not None and not isinstance(a, str):
            na = float(a)
    except Exception:
        nb = na = None
    delta = None
    if nb is not None and na is not None and math.isfinite(nb) and math.isfinite(na):
        delta = na - nb
    return {"before": b, "after": a, "delta": delta}


def _split_edit_selection(params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    p = dict(params or {})
    edit_raw = p.get("edit")
    if isinstance(edit_raw, Mapping):
        edit_in = dict(edit_raw)
    else:
        edit_in = {k: v for k, v in p.items() if k not in ("inspect",)}
    inspect = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {}
    if not inspect:
        inspect = {k: v for k, v in p.items() if k in (
            "slot", "slot_index", "layer", "token", "row", "neuron", "channel", "neurons",
            "channels", "out_coord", "coord", "in_coord", "vocab_id", "target_vocab",
            "top_n", "term_offset", "term_limit", "vector_offset", "vector_limit",
            "coord_offset", "coord_limit", "token_row_limit", "token_row_start",
            "sparsity_threshold", "saturation_slope", "curve_min", "curve_max", "curve_points",
            "tile_size", "tile_limit", "input_offset", "input_limit",
        )}
    return edit_in, inspect


def _join_channels(channels: Sequence[int], ff: int) -> str:
    if list(channels) == list(range(ff)):
        return f"all ff[0..{ff - 1}]"
    return "channel" + json.dumps(list(channels))


def _act_fn(name: str):
    return ACTIVATIONS.get(str(name), ACTIVATIONS["silu"])


def _act_tensor(name: str, x: torch.Tensor) -> torch.Tensor:
    fn = _act_fn(name)
    return fn(x.detach().to("cpu").double())


def _act_derivative(name: str, x: torch.Tensor) -> torch.Tensor:
    n = str(name or "silu").strip().lower()
    x = x.detach().to("cpu").double()
    if n == "silu":
        s = torch.sigmoid(x)
        return s * (1.0 + x * (1.0 - s))
    if n == "gelu":
        cdf = 0.5 * (1.0 + torch.special.erf(x / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        return cdf + x * pdf
    if n == "relu":
        return (x > 0).to(x.dtype)
    if n == "sigmoid":
        s = torch.sigmoid(x)
        return s * (1.0 - s)
    if n == "tanh":
        t = torch.tanh(x)
        return 1.0 - t * t
    if n == "identity":
        return torch.ones_like(x)
    return _act_derivative("silu", x)


def _iv_heads(iv: Mapping[str, Any], H: int) -> list[int]:
    h = iv.get("heads")
    if h is None or h == "all":
        return list(range(int(H)))
    if isinstance(h, (list, tuple, set)):
        return [int(x) for x in h]
    if isinstance(h, int):
        return [int(h)]
    if isinstance(h, str) and h.strip().lstrip("-").isdigit():
        return [int(h)]
    return []


def _iv_matches_slot_layer(iv: Mapping[str, Any], slot: int, layer: int) -> bool:
    if "slot" in iv and iv.get("slot") is not None:
        try:
            if int(iv.get("slot")) != int(slot):
                return False
        except Exception:
            return False
    elif iv.get("slots") is not None:
        try:
            if int(slot) not in {int(s) for s in (iv.get("slots") or [])}:
                return False
        except Exception:
            return False
    L = iv.get("layer", "all")
    if L in (None, "all"):
        return True
    if isinstance(L, (list, tuple, set)):
        try:
            return int(layer) in {int(x) for x in L}
        except Exception:
            return False
    try:
        return int(L) == int(layer)
    except Exception:
        return False


def _iv_summary(iv: Mapping[str, Any], source: str) -> dict[str, Any]:
    t = str(iv.get("type", ""))
    out = {
        "type": t, "source": source, "enabled": bool(iv.get("enabled", True)), "id": iv.get("id"),
        "layer": iv.get("layer"), "slot": iv.get("slot"), "neurons": iv.get("neurons"),
        "positions": iv.get("positions"), "mode": iv.get("mode"), "factor": iv.get("factor"),
        "value": iv.get("value"), "component": iv.get("component"), "branch": iv.get("branch"),
        "scale": iv.get("scale"), "bypass": iv.get("bypass"),
    }
    return {k: v for k, v in out.items() if v is not None}


# ------------------------------------------------------------------ state
@dataclass
class MlpState:
    rules: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "MlpState":
        return MlpState(rules=copy.deepcopy(self.rules))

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
            "channel_rule_count": sum(1 for r in self.rules if str(r.get("kind")) in MLP_CHANNEL_KINDS),
            "knob_rule_count": sum(1 for r in self.rules if str(r.get("kind")) in MLP_KNOB_KINDS),
            "kind_counts": kinds,
            "anchors": sorted({str(r.get("anchor", "act")) for r in self.rules}),
        }


# ------------------------------------------------------------------ engine
class MlpEngine:
    """Authoritative MLP neuron inspector + isolated channel/knob editor."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self.mix = Mix.MixEngine(session, model, tok)
        self.qkv = self.mix.qkv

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
            try:
                info = self.tok.info(int(t["id"])) if hasattr(self.tok, "info") else {}
            except Exception:
                info = {}
            if not isinstance(info, dict):
                info = {}
            try:
                pos = float(s.eff_pos(i))
            except Exception:
                pos = float(i)
            out.append({
                "index": i, "uid": uid, "token_id": int(t.get("id", -1)),
                "text": info.get("text") if info.get("text") is not None else info.get("piece"),
                "piece": info.get("piece"), "hidden": bool(t.get("hidden")),
                "position": _jnum(pos),
            })
        return out

    def _tokens_text(self, tokens: Sequence[Mapping[str, Any]], idx: int) -> Any:
        if 0 <= idx < len(tokens):
            t = tokens[idx]
            return t.get("text") if t.get("text") is not None else t.get("piece")
        return None

    def _layer_weights(self, layer: int, W: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any]:
        W = self.m.W if W is None else W
        spec_fn = getattr(self.m, "projection_spec", None)
        if callable(spec_fn):
            specs = {k: spec_fn(int(layer), k, W) for k in ("gate_proj", "up_proj", "down_proj")}
            keys = {k: (specs[k].get("weight_key") if specs[k] is not None else None) for k in specs}
            bias_keys = {k: (specs[k].get("bias_key") if specs[k] is not None else None) for k in specs}
            weights = {k: (specs[k].get("weight_view") if specs[k] is not None else None) for k in specs}
            biases = {k: (specs[k].get("bias_view") if specs[k] is not None else None) for k in specs}
            return {
                "weights": weights, "keys": keys, "bias_keys": bias_keys, "biases": biases,
                "has_gate": bool(weights["gate_proj"] is not None and keys["gate_proj"] in W),
                "has_up": bool(weights["up_proj"] is not None and keys["up_proj"] in W),
                "has_down": bool(weights["down_proj"] is not None and keys["down_proj"] in W),
            }
        p = f"model.layers.{int(layer)}.mlp."
        keys = {
            "gate_proj": p + "gate_proj.weight",
            "up_proj": p + "up_proj.weight",
            "down_proj": p + "down_proj.weight",
        }
        biases = {
            "gate_proj": p + "gate_proj.bias",
            "up_proj": p + "up_proj.bias",
            "down_proj": p + "down_proj.bias",
        }
        return {
            "weights": {k: (W[v] if v in W else None) for k, v in keys.items()},
            "keys": keys,
            "bias_keys": biases,
            "biases": {k: (W[v] if v in W else None) for k, v in biases.items()},
            "has_gate": keys["gate_proj"] in W,
            "has_up": keys["up_proj"] in W,
            "has_down": keys["down_proj"] in W,
        }

    def _layer_formula(self, layer: int, eff_knobs: Mapping[str, Any], W: Mapping[str, torch.Tensor] | None = None) -> str:
        lw = self._layer_weights(layer, W)
        req = str(eff_knobs.get("mlp_formula", "auto") or "auto").strip().lower()
        if req in ("gated", "plain"):
            return req
        return "gated" if (lw["has_gate"] and lw["has_up"] and lw["has_down"]) else "plain"

    def _effective_knobs(self, state: MlpState) -> dict[str, Any]:
        act_name = str(self.m.knobs.get("act_fn", "silu") or "silu").strip().lower()
        if act_name not in ACTIVATIONS:
            act_name = "silu"
        formula = str(self.m.knobs.get("mlp_formula", "auto") or "auto").strip().lower()
        for r in state.rules:
            kind = str(r.get("kind", ""))
            if kind == "nonlinearity":
                fn = str(r.get("act_fn", "silu")).strip().lower()
                if fn in ACTIVATIONS:
                    act_name = fn
            elif kind == "formula":
                fm = str(r.get("formula", "auto")).strip().lower()
                if fm in ("gated", "plain", "auto"):
                    formula = fm
        return {"act_fn": act_name, "mlp_formula": formula}

    def _validate_knobs(self, eff_knobs: Mapping[str, Any]) -> None:
        formula = str(eff_knobs.get("mlp_formula", "auto") or "auto").lower()
        if formula not in ("auto", "gated", "plain"):
            raise _err("invalid_request", f"unsupported MLP formula {formula!r}", reason="unsupported_formula", formula=formula)
        order = self.m.order() if hasattr(self.m, "order") else list(range(int(self.m.L)))
        if formula in ("gated", "plain"):
            missing = []
            for layer in order:
                lw = self._layer_weights(int(layer))
                if formula == "gated" and not (lw["has_gate"] and lw["has_up"] and lw["has_down"]):
                    missing.append({"layer": int(layer), "missing": [k for k in ("gate_proj", "up_proj", "down_proj") if lw["weights"][k] is None]})
                if formula == "plain" and not (lw["has_up"] and lw["has_down"]):
                    missing.append({"layer": int(layer), "missing": [k for k in ("up_proj", "down_proj") if lw["weights"][k] is None]})
            if missing:
                raise _err(
                    "invalid_request", f"MLP formula {formula!r} is not supported by this model capability",
                    reason="formula_unsupported", formula=formula, missing=missing,
                )

    def _capabilities(self, layer: int, eff_knobs: Mapping[str, Any]) -> dict[str, Any]:
        lw = self._layer_weights(layer)
        act_name = str(eff_knobs.get("act_fn", "silu")).strip().lower()
        if act_name not in ACTIVATIONS:
            act_name = "silu"
        formula = self._layer_formula(layer, eff_knobs)
        gated_supported = bool(lw["has_gate"] and lw["has_up"] and lw["has_down"])
        plain_supported = bool(lw["has_up"] and lw["has_down"])
        missing_gated = [k for k in ("gate_proj", "up_proj", "down_proj") if lw["weights"][k] is None]
        missing_plain = [k for k in ("up_proj", "down_proj") if lw["weights"][k] is None]
        gate_supported_model = bool(getattr(self.m, "supports_gate", True))
        gated_reason = None if gated_supported else ("gate_unavailable" if not gate_supported_model else "missing_weights")
        gate_reason_text = (
            str(getattr(self.m, "gate_disabled_reason", "") or "GPT-2 plain MLP has no gate projection")
            if not gate_supported_model else None
        )
        return {
            "layer": int(layer),
            "formulas": {
                "gated": {
                    "supported": gated_supported,
                    "formula": "mlp_out = (down_proj(activation(gate_proj(x)) * up_proj(x)))",
                    "required_weights": ["gate_proj", "up_proj", "down_proj"],
                    "missing": missing_gated,
                    "reason": gated_reason,
                    "detail": gate_reason_text,
                },
                "plain": {
                    "supported": plain_supported,
                    "formula": "mlp_out = (down_proj(activation(up_proj(x))))",
                    "required_weights": ["up_proj", "down_proj"],
                    "missing": missing_plain,
                    "reason": None if plain_supported else "missing_weights",
                },
            },
            "current_formula": formula,
            "gate_present": bool(lw["has_gate"]),
            "up_present": bool(lw["has_up"]),
            "down_present": bool(lw["has_down"]),
            "weights": {
                k: {
                    "key": lw["keys"][k],
                    "present": lw["weights"][k] is not None,
                    "shape": [int(x) for x in lw["weights"][k].shape] if lw["weights"][k] is not None else None,
                }
                for k in ("gate_proj", "up_proj", "down_proj")
            },
            "bias": {
                k: {
                    "key": lw["bias_keys"][k],
                    "present": lw["biases"][k] is not None,
                    "shape": [int(x) for x in lw["biases"][k].shape] if lw["biases"][k] is not None else None,
                    "note": "stored bias present and added once" if lw["biases"][k] is not None else "no stored bias parameter (absent; 0 not synthesised)",
                }
                for k in ("gate_proj", "up_proj", "down_proj")
            },
            "activation": {
                "current": act_name,
                "supported": sorted(ACTIVATIONS.keys()),
                "note": "nonlinearity is selected by the model knob act_fn; workspace nonlinearity rules override it in isolated candidate captures",
            },
            "labels": {
                "capability": "gated vs plain MLP support is derived from the stored weights present for this layer; absent gate_proj selects the plain formula automatically under mlp_formula='auto'",
                "bias": "projection biases are read from stored .bias weights; absent bias is reported absent and never synthesised",
            },
        }

    # ----------------------------------------------------------- selection
    def _parse_selection(self, params: Mapping[str, Any], T: int, slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        p = dict(params or {})
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting an MLP neuron", reason="empty_context")
        raw_slot = p.get("slot", p.get("slot_index"))
        if raw_slot is None or (isinstance(raw_slot, str) and not raw_slot.strip()):
            raw_layer = p.get("layer")
            if raw_layer is not None and str(raw_layer).strip() != "":
                layer_req = _int_value(raw_layer, "layer", min_v=0)
                match = next((i for i, sl in enumerate(slots) if int(sl["layer"]) == int(layer_req)), None)
                if match is None:
                    raise _err("invalid_request", f"layer {layer_req} is outside the current layer order", reason="layer_out_of_range", layer=layer_req)
                slot = int(match)
            else:
                slot = 0
        else:
            slot = _int_value(raw_slot, "slot", min_v=0)
        if slot >= len(slots):
            raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
        sl = slots[slot]
        d = int(self.m.d)
        ff = int(self.m.ff)
        neuron = _int_value(
            p.get("neuron", p.get("channel", p.get("unit"))), "neuron", default=0, min_v=0, max_v=ff - 1,
        )
        token = _int_value(p.get("token", p.get("row")), "token", default=T - 1, min_v=0, max_v=T - 1)
        out_coord = _int_value(p.get("out_coord", p.get("coord")), "out_coord", default=0, min_v=0, max_v=d - 1)
        in_coord = _int_value(p.get("in_coord"), "in_coord", default=out_coord, min_v=0, max_v=d - 1)
        top_n = _int_value(p.get("top_n"), "top_n", default=6, min_v=1, max_v=64)
        term_offset = _int_value(p.get("term_offset"), "term_offset", default=0, min_v=0)
        term_limit = _int_value(p.get("term_limit"), "term_limit", default=16, min_v=1, max_v=128)
        vector_offset = _int_value(p.get("vector_offset"), "vector_offset", default=0, min_v=0)
        vector_limit = _int_value(p.get("vector_limit"), "vector_limit", default=16, min_v=1, max_v=128)
        input_offset = _int_value(p.get("input_offset"), "input_offset", default=0, min_v=0)
        input_limit = _int_value(p.get("input_limit"), "input_limit", default=16, min_v=1, max_v=64)
        coord_offset = _int_value(p.get("coord_offset"), "coord_offset", default=0, min_v=0)
        coord_limit = _int_value(p.get("coord_limit"), "coord_limit", default=16, min_v=1, max_v=64)
        token_row_limit = _int_value(p.get("token_row_limit"), "token_row_limit", default=64, min_v=1, max_v=256)
        raw_start = p.get("token_row_start")
        if raw_start is None or (isinstance(raw_start, str) and not raw_start.strip()):
            center_start = max(0, token - token_row_limit // 2)
            token_row_start = max(0, min(center_start, max(0, T - token_row_limit)))
        else:
            token_row_start = _int_value(raw_start, "token_row_start", default=0, min_v=0, max_v=max(0, T - 1))
        tile_size = _int_value(p.get("tile_size"), "tile_size", default=128, min_v=8, max_v=1024)
        tile_limit = _int_value(p.get("tile_limit"), "tile_limit", default=16, min_v=1, max_v=64)
        sparsity_threshold = _finite_float(p.get("sparsity_threshold"), "sparsity_threshold", default=0.01)
        if sparsity_threshold < 0:
            raise _err("invalid_request", "sparsity_threshold must be >= 0", reason="out_of_range", field="sparsity_threshold")
        saturation_slope = _finite_float(p.get("saturation_slope"), "saturation_slope", default=0.05)
        if saturation_slope < 0:
            raise _err("invalid_request", "saturation_slope must be >= 0", reason="out_of_range", field="saturation_slope")
        curve_points = _int_value(p.get("curve_points"), "curve_points", default=81, min_v=11, max_v=201)
        cmin_raw = p.get("curve_min")
        cmax_raw = p.get("curve_max")
        curve_min = _finite_float(cmin_raw, "curve_min") if cmin_raw is not None and str(cmin_raw).strip() != "" else None
        curve_max = _finite_float(cmax_raw, "curve_max") if cmax_raw is not None and str(cmax_raw).strip() != "" else None
        if curve_min is not None and curve_max is not None and curve_min >= curve_max:
            raise _err("invalid_request", "curve_min must be smaller than curve_max", reason="invalid_curve_range")
        vocab_raw = p.get("vocab_id", p.get("target_vocab", p.get("logit_id")))
        vocab_id = None
        if vocab_raw is not None and str(vocab_raw).strip() != "":
            vocab_id = _int_value(vocab_raw, "vocab_id", min_v=0, max_v=int(self.m.V) - 1)
        return {
            "slot": slot, "layer": int(sl["layer"]), "occurrence": int(sl.get("occurrence", 0)),
            "token": token, "neuron": neuron, "out_coord": out_coord, "in_coord": in_coord,
            "top_n": top_n, "term_offset": term_offset, "term_limit": term_limit,
            "vector_offset": vector_offset, "vector_limit": vector_limit,
            "input_offset": input_offset, "input_limit": input_limit,
            "coord_offset": coord_offset, "coord_limit": coord_limit,
            "token_row_limit": token_row_limit, "token_row_start": token_row_start,
            "tile_size": tile_size, "tile_limit": tile_limit,
            "sparsity_threshold": sparsity_threshold, "saturation_slope": saturation_slope,
            "curve_points": curve_points, "curve_min": curve_min, "curve_max": curve_max,
            "vocab_id": vocab_id, "context_len": T, "hidden_size": d, "ff": ff,
        }

    # -------------------------------------------------------------- rules
    def _param(self, edit_in: Mapping[str, Any], names: Sequence[str]) -> Any:
        for n in names:
            if n in edit_in and edit_in.get(n) is not None and not (isinstance(edit_in.get(n), str) and not edit_in.get(n).strip()):
                return edit_in.get(n)
        return None

    def _resolve_slot(self, edit_in: Mapping[str, Any], slots: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
        raw_slot = edit_in.get("slot")
        if raw_slot is None or (isinstance(raw_slot, str) and not raw_slot.strip()):
            raw_layer = edit_in.get("layer")
            if raw_layer is not None and str(raw_layer).strip() != "":
                layer_req = _int_value(raw_layer, "layer", min_v=0)
                match = next((i for i, sl in enumerate(slots) if int(sl["layer"]) == int(layer_req)), None)
                if match is None:
                    raise _err("invalid_request", f"layer {layer_req} is outside the current layer order", reason="layer_out_of_range", layer=layer_req)
                slot = int(match)
            else:
                slot = 0
        else:
            slot = _int_value(raw_slot, "slot", min_v=0)
        if slot >= len(slots):
            raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
        sl = slots[slot]
        return slot, int(sl["layer"])

    def _parse_rule(
        self,
        edit_in: Mapping[str, Any],
        slots: Sequence[Mapping[str, Any]],
        tokens: Sequence[Mapping[str, Any]],
        eff_knobs: Mapping[str, Any],
    ) -> dict[str, Any]:
        T = len(tokens)
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before editing the MLP", reason="empty_context")
        raw_kind = self._param(edit_in, ["kind", "action", "type", "operation"])
        if raw_kind is None:
            raise _err("invalid_request", "edit requires kind (zero, rescale, clamp, set, patch, mean, nonlinearity, formula)", reason="missing_edit_kind")
        kind_key = str(raw_kind).strip().lower().replace("-", "_").replace(" ", "_")
        alias = {
            "zero": "zero", "zero_ablation": "zero", "zero_channel": "zero", "zero_neuron": "zero", "ablate": "zero", "ablation": "zero",
            "rescale": "rescale", "scale": "rescale", "multiply": "rescale", "mul": "rescale",
            "clamp": "clamp", "clip": "clamp",
            "set": "set", "drag": "set", "set_input": "set", "set_value": "set", "set_argument": "set",
            "patch": "patch", "copy": "patch", "replace": "patch", "swap": "patch", "patch_vector": "patch",
            "mean": "mean", "mean_replacement": "mean", "mean_replace": "mean", "replace_mean": "mean",
            "nonlinearity": "nonlinearity", "activation": "nonlinearity", "act_fn": "nonlinearity",
            "change_nonlinearity": "nonlinearity", "change_activation": "nonlinearity", "activation_function": "nonlinearity",
            "formula": "formula", "formula_switch": "formula", "switch_formula": "formula", "mlp_formula": "formula",
            "plain": "formula", "gated": "formula",
        }
        kind = alias.get(kind_key)
        if kind is None:
            raise _err("invalid_request", f"unknown MLP edit kind {raw_kind!r}", reason="unknown_edit_kind", allowed=list(MLP_KINDS))

        if kind in MLP_KNOB_KINDS:
            if kind == "nonlinearity":
                raw_fn = self._param(edit_in, ["act_fn", "activation", "nonlinearity", "function", "fn", "value", "act"])
                if raw_fn is None:
                    raise _err("invalid_request", "nonlinearity edit requires act_fn", reason="missing_parameter", field="act_fn")
                fn = str(raw_fn).strip().lower()
                if fn not in ACTIVATIONS:
                    raise _err(
                        "invalid_request", f"unsupported nonlinearity {raw_fn!r}",
                        reason="unsupported_activation", allowed=sorted(ACTIVATIONS.keys()),
                    )
                label = f"change MLP nonlinearity to {fn} (all slots)"
                desc = f"overrides the MLP activation function knob act_fn to {fn} for isolated candidate captures across all layer slots"
                return {
                    "kind": "nonlinearity", "anchor": "knob", "act_fn": fn,
                    "target_axes": {
                        "scope": "all_layers", "knob": "act_fn", "act_fn": fn,
                        "supported": sorted(ACTIVATIONS.keys()), "model_default": str(self.m.knobs.get("act_fn", "silu")),
                    },
                    "source_axes": None,
                    "stage": "MLP activation function knob for isolated candidate captures (all slots)",
                    "label": label, "description": desc, "field": "knob.nonlinearity",
                }
            raw_formula = self._param(edit_in, ["formula", "value", "mode", "mlp_formula"])
            if raw_formula is None and kind_key in ("plain", "gated"):
                raw_formula = kind_key
            if raw_formula is None:
                raise _err("invalid_request", "formula edit requires formula ('gated' or 'plain')", reason="missing_parameter", field="formula")
            fm = str(raw_formula).strip().lower()
            if fm not in ("gated", "plain"):
                raise _err("invalid_request", f"unsupported MLP formula {raw_formula!r}", reason="unsupported_formula", allowed=["gated", "plain"])
            order = self.m.order() if hasattr(self.m, "order") else list(range(int(self.m.L)))
            missing = []
            for layer in order:
                lw = self._layer_weights(int(layer))
                need = ("gate_proj", "up_proj", "down_proj") if fm == "gated" else ("up_proj", "down_proj")
                miss = [k for k in need if lw["weights"][k] is None]
                if miss:
                    missing.append({"layer": int(layer), "missing": miss})
            if missing:
                reason = "gate_unavailable" if (fm == "gated" and not bool(getattr(self.m, "supports_gate", True))) else "formula_unsupported"
                raise _err(
                    "invalid_request", f"MLP formula {fm!r} is not supported by this model capability",
                    reason=reason, formula=fm, missing=missing,
                    detail=(str(getattr(self.m, "gate_disabled_reason", "") or "plain MLP has no gate projection") if reason == "gate_unavailable" else None),
                )
            label = f"switch MLP formula to {fm} (all slots)"
            desc = f"evaluates the {'gated activation(gate)*up' if fm == 'gated' else 'plain activation(up) without gate product'} formula in isolated candidate captures"
            return {
                "kind": "formula", "anchor": "knob", "formula": fm,
                "target_axes": {
                    "scope": "all_layers", "knob": "mlp_formula", "formula": fm,
                    "weight_keys": [f"model.layers.{int(ly)}.mlp.{k}.weight" for ly in order[:1] for k in (("gate_proj", "up_proj", "down_proj") if fm == "gated" else ("up_proj", "down_proj"))],
                    "supported": True,
                },
                "source_axes": None,
                "stage": "MLP formula knob for isolated candidate captures (all slots)",
                "label": label, "description": desc, "field": "knob.formula",
            }

        raw_anchor = self._param(edit_in, ["anchor", "target_anchor", "space", "component", "site"]) or "act"
        anchor_key = str(raw_anchor).strip().lower().replace("-", "_").replace(" ", "_")
        anchor_alias = {
            "act": "act", "activation": "act", "product": "act", "mlp_product": "act",
            "post_hook_act": "act", "post_act": "act", "act_post_hook": "act", "channel": "act",
            "gate": "gate", "gate_proj": "gate", "gate_pre": "gate",
            "up": "up", "up_proj": "up",
            "pre_act": "pre_act", "pre_activation": "pre_act", "activation_input": "pre_act",
            "argument": "pre_act", "act_input": "pre_act", "input": "pre_act",
        }
        anchor = anchor_alias.get(anchor_key)
        if anchor is None:
            raise _err("invalid_request", f"unknown MLP edit anchor {raw_anchor!r}", reason="unknown_anchor", allowed=list(MLP_ANCHORS))
        slot, layer = self._resolve_slot(edit_in, slots)
        lw = self._layer_weights(layer)
        layer_formula = self._layer_formula(layer, eff_knobs)
        if anchor == "gate" and not bool(getattr(self.m, "supports_gate", True)):
            raise _err(
                "unsupported_model_policy",
                "gate controls are disabled: " + str(getattr(self.m, "gate_disabled_reason", "") or "this model has no gate projection"),
                reason="gate_unavailable", layer=layer, formula=layer_formula, gate_present=bool(lw["has_gate"]),
                detail=str(getattr(self.m, "gate_disabled_reason", "") or "plain MLP has no gate projection"),
            )
        if anchor == "gate" and not (layer_formula == "gated" and lw["has_gate"]):
            raise _err(
                "invalid_request", "gate anchor is unavailable: gate_proj is absent or the active MLP formula is plain",
                reason="gate_proj_missing", layer=layer, formula=layer_formula, gate_present=bool(lw["has_gate"]),
            )
        if anchor == "up" and not lw["has_up"]:
            raise _err("invalid_request", "up anchor is unavailable: up_proj weight is missing", reason="up_proj_missing", layer=layer)
        token = _int_value(self._param(edit_in, ["token", "token_index", "row"]), "token", default=T - 1, min_v=0, max_v=T - 1)
        raw_neurons = self._param(edit_in, ["neurons", "channels", "dims"])
        if raw_neurons is not None:
            neurons = _int_list(raw_neurons, "neurons", min_v=0, max_v=int(self.m.ff) - 1)
            neurons_policy = "explicit"
        else:
            raw_n = self._param(edit_in, ["neuron", "channel", "unit"])
            if raw_n is None:
                neurons = [0]
                neurons_policy = "default"
            else:
                neurons = [_int_value(raw_n, "neuron", min_v=0, max_v=int(self.m.ff) - 1)]
                neurons_policy = "explicit"
        if len(neurons) > 256:
            raise _err("invalid_request", f"at most 256 channels may be edited in one rule (got {len(neurons)})", reason="too_many_channels")

        factor = None
        value = None
        clamp_min = None
        clamp_max = None
        source_positions = None
        source_uids = None
        source_token = None
        source_token_uid = None
        source_neurons = None
        patch_vector = None

        if kind == "rescale":
            factor = _finite_float(self._param(edit_in, ["factor", "value", "scale", "multiplier"]), "factor")
        elif kind == "set":
            value = _finite_float(self._param(edit_in, ["value", "target", "input", "activation_input", "set_to"]), "value")
        elif kind == "clamp":
            raw_min = self._param(edit_in, ["min", "low", "lo", "clamp_min", "min_value"])
            raw_max = self._param(edit_in, ["max", "high", "hi", "clamp_max", "max_value"])
            if raw_min is None and raw_max is None:
                raise _err("invalid_request", "clamp requires min and/or max", reason="clamp_bounds_required")
            clamp_min = _finite_float(raw_min, "min") if raw_min is not None else None
            clamp_max = _finite_float(raw_max, "max") if raw_max is not None else None
            if clamp_min is not None and clamp_max is not None and clamp_min > clamp_max:
                raise _err("invalid_request", "clamp min must be <= max", reason="invalid_clamp_bounds", min=clamp_min, max=clamp_max)
        elif kind == "mean":
            raw_pos = self._param(edit_in, ["source_positions", "source_tokens", "source_rows", "positions"])
            if raw_pos is None or (isinstance(raw_pos, str) and raw_pos.strip().lower() in ("", "all")):
                source_positions = list(range(T))
                source_uids = [int(tokens[i]["uid"]) for i in source_positions]
                src_policy = "all_context_tokens"
            else:
                source_positions = _int_list(raw_pos, "source_positions", min_v=0, max_v=T - 1)
                source_uids = [int(tokens[i]["uid"]) for i in source_positions]
                src_policy = "explicit_source_tokens"
        elif kind == "patch":
            raw_vec = edit_in.get("vector")
            if raw_vec is not None:
                if not isinstance(raw_vec, (list, tuple)):
                    raise _err("invalid_request", "patch vector must be a list of finite numbers", reason="invalid_vector", field="vector")
                if len(raw_vec) != len(neurons):
                    raise _err(
                        "invalid_request", f"patch vector length {len(raw_vec)} must equal channels length {len(neurons)}",
                        reason="vector_length_mismatch", vector_length=len(raw_vec), channels=neurons,
                    )
                patch_vector = []
                for i, v in enumerate(raw_vec):
                    patch_vector.append(_finite_float(v, f"vector[{i}]"))
                src_policy = "explicit_patch_vector"
            else:
                raw_st = self._param(edit_in, ["source_token", "source_row", "source_index", "from_token"])
                if raw_st is None:
                    raise _err("invalid_request", "patch requires source_token or an explicit vector", reason="missing_parameter", field="source_token")
                source_token = _int_value(raw_st, "source_token", min_v=0, max_v=T - 1)
                source_token_uid = int(tokens[source_token]["uid"])
                raw_sn = self._param(edit_in, ["source_neurons", "source_channels", "source_dims", "source_neuron", "source_channel"])
                if raw_sn is None:
                    source_neurons = list(neurons)
                elif isinstance(raw_sn, (list, tuple)):
                    source_neurons = _int_list(raw_sn, "source_neurons", min_v=0, max_v=int(self.m.ff) - 1)
                else:
                    source_neurons = [_int_value(raw_sn, "source_neuron", min_v=0, max_v=int(self.m.ff) - 1)]
                if len(source_neurons) != len(neurons):
                    raise _err(
                        "invalid_request", f"source_neurons length {len(source_neurons)} must equal target channels length {len(neurons)}",
                        reason="source_channels_length_mismatch", source_neurons=source_neurons, channels=neurons,
                    )
                src_policy = "explicit_source_token_and_channels"

        effective_anchor = anchor
        if anchor == "pre_act":
            effective_anchor = "gate" if (layer_formula == "gated" and lw["has_gate"]) else "up"
        if anchor == "gate":
            target_axes = {
                "anchor": "gate", "slot": slot, "layer": layer, "token": token,
                "token_uid": int(tokens[token]["uid"]),
                "neurons": list(neurons), "channels_policy": neurons_policy,
                "shape_kind": "[token, ff] gate_proj output (activation argument; before gate_activation)",
            }
            resolved_note = "gate_proj output before activation"
        elif anchor == "up":
            target_axes = {
                "anchor": "up", "slot": slot, "layer": layer, "token": token,
                "token_uid": int(tokens[token]["uid"]),
                "neurons": list(neurons), "channels_policy": neurons_policy,
                "shape_kind": "[token, ff] up_proj output (before product / plain activation input)",
            }
            resolved_note = "up_proj output"
        elif anchor == "pre_act":
            target_axes = {
                "anchor": "pre_act", "resolved_anchor": effective_anchor,
                "slot": slot, "layer": layer, "token": token,
                "token_uid": int(tokens[token]["uid"]),
                "neurons": list(neurons), "channels_policy": neurons_policy,
                "shape_kind": f"[token, ff] activation input ({effective_anchor}_proj output before nonlinearity)",
                "formula": layer_formula,
            }
            resolved_note = f"activation input ({effective_anchor}_proj output before nonlinearity)"
        else:
            target_axes = {
                "anchor": "act", "slot": slot, "layer": layer, "token": token,
                "token_uid": int(tokens[token]["uid"]),
                "neurons": list(neurons), "channels_policy": neurons_policy,
                "shape_kind": "[token, ff] post-hook act (after live interventions and product; before down_proj)",
            }
            resolved_note = "post-hook act (down_proj input)"

        source_axes: dict[str, Any] | None = None
        if kind == "mean":
            source_axes = {
                "kind": "mean_replacement",
                "source_token_positions": list(source_positions),
                "source_token_uids": list(source_uids),
                "positions_policy": src_policy,
                "same_channels": True,
                "channels": list(neurons),
                "formula": "target_channels = mean over source token rows of the same pre-edit channel values",
            }
        elif kind == "patch":
            if patch_vector is not None:
                source_axes = {
                    "kind": "patch_vector", "explicit_values": list(patch_vector),
                    "channels": list(neurons), "values_count": len(patch_vector),
                    "mapping": "target[token, channels[i]] = vector[i]",
                }
            else:
                source_axes = {
                    "kind": "patch_copy",
                    "source_token": source_token, "source_token_uid": source_token_uid,
                    "source_neurons": list(source_neurons), "target_neurons": list(neurons),
                    "mapping": "target[token, channels[i]] = source[source_token, source_neurons[i]]",
                }
        elif anchor == "pre_act":
            source_axes = {"kind": "activation_input_formula_resolution", "effective_anchor": effective_anchor, "note": resolved_note}

        n_txt = _join_channels(neurons, int(self.m.ff))
        if anchor == "act":
            tgt = f"act[L{layer}/slot{slot}, token#{token}, {n_txt}]"
            stage = "post-hook act (after live neuron/component interventions and workspace rules; before down_proj)"
        elif anchor == "gate" or (anchor == "pre_act" and effective_anchor == "gate"):
            tgt = f"gate[L{layer}/slot{slot}, token#{token}, {n_txt}]"
            stage = "gate_proj output (activation input; after gate_proj matmul and workspace gate rules; before gate_activation)"
        else:
            tgt = f"up[L{layer}/slot{slot}, token#{token}, {n_txt}]"
            stage = "up_proj output (before product in gated formula, or activation input in plain formula)"
        if kind == "zero":
            label = f"zero {tgt}"
            desc = f"sets the selected channel(s) of {tgt} to 0 at the {stage}"
        elif kind == "rescale":
            label = f"rescale {tgt} × {factor:g}"
            desc = f"multiplies selected channel(s) of {tgt} by factor {factor:g} at the {stage}"
        elif kind == "set":
            label = f"set {tgt} = {value:g}"
            desc = f"sets selected channel(s) of {tgt} to {value:g} at the {stage}"
        elif kind == "clamp":
            lo = "-∞" if clamp_min is None else f"{clamp_min:g}"
            hi = "+∞" if clamp_max is None else f"{clamp_max:g}"
            label = f"clamp {tgt} to [{lo}, {hi}]"
            desc = f"clamps selected channel(s) of {tgt} to [{lo}, {hi}] at the {stage}"
        elif kind == "mean":
            shown_pos = source_positions if len(source_positions) <= 8 else str(source_positions[:8]) + "…"
            label = f"mean-replace {tgt} from tokens {shown_pos}"
            desc = f"replaces selected channel(s) of {tgt} with the mean over source token positions {source_positions} at the {stage}"
        elif kind == "patch":
            if patch_vector is not None:
                label = f"patch {tgt} ← explicit vector ({len(patch_vector)} values)"
                desc = f"sets selected channel(s) of {tgt} to the explicit finite vector at the {stage}"
            else:
                label = f"patch {tgt} ← token#{source_token} channels {source_neurons}"
                desc = f"copies source axes token #{source_token} channels {source_neurons} into {tgt} at the {stage}"
        else:
            label = f"edit {tgt}"
            desc = f"edits {tgt} at the {stage}"
        return {
            "kind": kind, "anchor": anchor, "effective_anchor": effective_anchor, "slot": slot, "layer": layer,
            "token": token, "token_uid": int(tokens[token]["uid"]),
            "neurons": list(neurons), "neurons_policy": neurons_policy,
            "factor": factor, "value": value, "min": clamp_min, "max": clamp_max,
            "vector": list(patch_vector) if patch_vector is not None else None,
            "source_positions": list(source_positions) if source_positions is not None else None,
            "source_uids": list(source_uids) if source_uids is not None else None,
            "source_token": source_token, "source_token_uid": source_token_uid,
            "source_neurons": list(source_neurons) if source_neurons is not None else None,
            "target_axes": target_axes, "source_axes": source_axes,
            "stage": stage, "label": label, "description": desc, "field": f"{anchor}.{kind}",
        }

    def _resolve_rules(
        self,
        rules: Sequence[Mapping[str, Any]],
        tokens: Sequence[Mapping[str, Any]],
        slots: Sequence[Mapping[str, Any]],
        eff_knobs: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        T = len(tokens)
        ff = int(self.m.ff)
        uid_to_idx = {int(t["uid"]): int(t["index"]) for t in tokens}
        resolved: list[dict[str, Any]] = []
        warnings: list[str] = []
        for idx, raw in enumerate(rules):
            rule = copy.deepcopy(dict(raw))
            active = True
            reason: str | None = None
            kind = str(rule.get("kind", ""))
            lw = self._layer_weights(int(rule.get("layer", 0)) if rule.get("layer") is not None else 0)
            if kind in ("nonlinearity", "formula"):
                if kind == "nonlinearity" and str(rule.get("act_fn", "")).lower() not in ACTIVATIONS:
                    active, reason = False, "unsupported_activation"
                if kind == "formula":
                    fm = str(rule.get("formula", "")).lower()
                    order = self.m.order() if hasattr(self.m, "order") else list(range(int(self.m.L)))
                    if fm not in ("gated", "plain"):
                        active, reason = False, "unsupported_formula"
                    else:
                        for layer in order:
                            lwv = self._layer_weights(int(layer))
                            need = ("gate_proj", "up_proj", "down_proj") if fm == "gated" else ("up_proj", "down_proj")
                            if any(lwv["weights"][k] is None for k in need):
                                active, reason = False, "formula_unsupported"
                                break
                if not active:
                    warnings.append(f"Workspace rule #{idx} ({rule.get('label') or kind}) is inactive: {reason}.")
                resolved.append({
                    "index": idx, "rule": rule, "active": active, "reason": reason,
                    "is_knob": True, "kind": kind,
                })
                continue
            target_token: int | None = None
            if rule.get("token_uid") is not None:
                target_token = uid_to_idx.get(int(rule["token_uid"]))
                if target_token is None:
                    active, reason = False, "target_token_uid_missing"
            else:
                ti = int(rule.get("token", -1))
                target_token = ti if 0 <= ti < T else None
                if target_token is None:
                    active, reason = False, "target_token_out_of_range"
            slot = int(rule.get("slot", 0))
            if active and (slot < 0 or slot >= len(slots)):
                active, reason = False, "slot_out_of_range"
            if active:
                layer = int(rule.get("layer", (slots[slot]["layer"] if slot < len(slots) else 0)))
                lw = self._layer_weights(layer)
                formula = self._layer_formula(layer, eff_knobs)
                anchor = str(rule.get("anchor", "act"))
                eff_anchor = str(rule.get("effective_anchor", anchor))
                if anchor == "pre_act":
                    eff_anchor = "gate" if (formula == "gated" and lw["has_gate"]) else "up"
                if eff_anchor == "gate" and not (formula == "gated" and lw["has_gate"]):
                    active, reason = False, "gate_proj_absent_or_plain_formula"
                if eff_anchor == "up" and not lw["has_up"]:
                    active, reason = False, "up_proj_missing"
            else:
                formula = self._layer_formula(int(rule.get("layer", 0)), eff_knobs)
                eff_anchor = str(rule.get("effective_anchor", rule.get("anchor", "act")))
            neurons_raw = rule.get("neurons")
            if neurons_raw is None and rule.get("neuron") is not None:
                neurons_raw = [rule.get("neuron")]
            if neurons_raw is None:
                neurons = [0]
            elif isinstance(neurons_raw, (list, tuple)):
                neurons = [int(x) for x in neurons_raw]
            else:
                neurons = [int(neurons_raw)]
            if active and (not neurons or any(n < 0 or n >= ff for n in neurons)):
                active, reason = False, "channels_out_of_range"
            source_positions: list[int] | None = None
            source_positions_idx = None
            source_token_idx: int | None = None
            source_neurons: list[int] | None = None
            source_neurons_idx = None
            patch_vector_t: torch.Tensor | None = None
            if kind == "mean":
                src_uids = rule.get("source_uids")
                if src_uids is not None:
                    source_positions = []
                    for u in src_uids:
                        pos = uid_to_idx.get(int(u))
                        if pos is None:
                            active, reason = False, "source_token_uid_missing"
                            break
                        source_positions.append(int(pos))
                else:
                    src_pos = rule.get("source_positions") or list(range(T))
                    if not src_pos or any((not isinstance(x, int)) or x < 0 or x >= T for x in src_pos):
                        active, reason = False, "source_positions_out_of_range"
                    else:
                        source_positions = [int(x) for x in src_pos]
                if active and source_positions:
                    source_positions_idx = torch.tensor(source_positions, dtype=torch.long)
            elif kind == "patch":
                if rule.get("vector") is not None:
                    vec = rule.get("vector") or []
                    if len(vec) != len(neurons) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in vec):
                        active, reason = False, "invalid_patch_vector"
                    else:
                        patch_vector_t = torch.tensor([float(x) for x in vec], dtype=torch.float64)
                else:
                    if rule.get("source_token_uid") is not None:
                        source_token_idx = uid_to_idx.get(int(rule["source_token_uid"]))
                        if source_token_idx is None:
                            active, reason = False, "source_token_uid_missing"
                    else:
                        st = int(rule.get("source_token", -1))
                        source_token_idx = st if 0 <= st < T else None
                        if source_token_idx is None:
                            active, reason = False, "source_token_out_of_range"
                    sn_raw = rule.get("source_neurons")
                    if sn_raw is None:
                        sn_raw = neurons
                    if isinstance(sn_raw, (list, tuple)):
                        source_neurons = [int(x) for x in sn_raw]
                    else:
                        source_neurons = [int(sn_raw)]
                    if active and (len(source_neurons) != len(neurons) or any(x < 0 or x >= ff for x in source_neurons)):
                        active, reason = False, "source_channels_out_of_range"
                    if active and source_neurons is not None:
                        source_neurons_idx = torch.tensor(source_neurons, dtype=torch.long)
            if active and kind == "rescale" and rule.get("factor") is None:
                active, reason = False, "missing_factor"
            if active and kind == "set" and rule.get("value") is None:
                active, reason = False, "missing_value"
            if active and kind == "clamp" and rule.get("min") is None and rule.get("max") is None:
                active, reason = False, "missing_clamp_bounds"
            if active and kind not in MLP_CHANNEL_KINDS:
                active, reason = False, "unknown_edit_kind"
            if not active:
                warnings.append(f"Workspace rule #{idx} ({rule.get('label') or kind}) is inactive: {reason}.")
            resolved.append({
                "index": idx, "rule": rule, "active": active, "reason": reason,
                "is_knob": False, "kind": kind, "effective_anchor": eff_anchor,
                "target_token": target_token, "neurons": neurons,
                "neurons_idx": torch.tensor(neurons, dtype=torch.long) if active else None,
                "source_positions": source_positions,
                "source_positions_idx": source_positions_idx if active else None,
                "source_token_idx": source_token_idx,
                "source_neurons": source_neurons,
                "source_neurons_idx": source_neurons_idx if active else None,
                "patch_vector_t": patch_vector_t if active else None,
                "formula": formula,
            })
        return resolved, warnings

    def _make_edit_hook(self, resolved: Sequence[Mapping[str, Any]], edit_ctx: dict[str, Any]):
        applied: list[dict[str, Any]] = []
        anchor_ops = {"act": "act", "gate": "gate_proj", "up": "up_proj"}
        pre_store = edit_ctx.setdefault("pre_edit", {})
        post_store = edit_ctx.setdefault("post_edit", {})

        def hook(info: Mapping[str, Any], tensor: torch.Tensor) -> torch.Tensor:
            if str(info.get("timing") or "") != "after":
                return tensor
            op = str(info.get("operation") or "")
            if op not in ("act", "gate_proj", "up_proj"):
                return tensor
            slot = int(info.get("slot", -1))
            out = tensor
            mutated = False
            for rr in resolved:
                if not rr.get("active") or rr.get("is_knob"):
                    continue
                rr_anchor = str(rr.get("effective_anchor", ""))
                if anchor_ops.get(rr_anchor) != op:
                    continue
                if int(rr["rule"].get("slot", -1)) != slot:
                    continue
                rule = rr["rule"]
                kind = str(rule.get("kind"))
                token = int(rr["target_token"])
                idx = rr["neurons_idx"]
                if not mutated:
                    orig_cpu = tensor.detach().to("cpu").clone()
                    if orig_cpu.dim() >= 2 and int(orig_cpu.shape[0]) == 1:
                        orig_cpu = orig_cpu[0].clone()
                    pre_store.setdefault((op, slot), orig_cpu)
                    out = tensor.clone()
                    mutated = True
                idx_dev = idx.to(device=out.device)
                if kind == "zero":
                    out[:, token, idx_dev] = 0.0
                elif kind == "rescale":
                    vals = out[:, token, idx_dev] * float(rule["factor"])
                    out[:, token, idx_dev] = vals
                elif kind == "set":
                    out[:, token, idx_dev] = float(rule["value"])
                elif kind == "clamp":
                    vals = out[:, token, idx_dev]
                    lo = rule.get("min")
                    hi = rule.get("max")
                    out[:, token, idx_dev] = torch.clamp(
                        vals,
                        min=float(lo) if lo is not None else None,
                        max=float(hi) if hi is not None else None,
                    )
                elif kind == "mean":
                    src_idx = rr["source_positions_idx"].to(device=out.device)
                    vals = out.index_select(1, src_idx).index_select(2, idx_dev).mean(dim=1)
                    out[:, token, idx_dev] = vals
                elif kind == "patch":
                    if rr.get("patch_vector_t") is not None:
                        vals = rr["patch_vector_t"].to(device=out.device, dtype=out.dtype).unsqueeze(0).expand(out.shape[0], -1)
                        out[:, token, idx_dev] = vals
                    else:
                        src_t = int(rr["source_token_idx"])
                        src_idx = rr["source_neurons_idx"].to(device=out.device)
                        vals = out.index_select(1, torch.tensor([src_t], device=out.device, dtype=torch.long)).index_select(2, src_idx)
                        vals = vals[:, 0, :].clone()
                        out[:, token, idx_dev] = vals
                else:
                    continue
                applied.append({
                    "rule_index": int(rr["index"]), "kind": kind, "anchor": op,
                    "slot": slot, "layer": int(rule.get("layer", -1)), "token": token,
                    "neurons": list(rr["neurons"]), "channel_count": len(rr["neurons"]),
                })
                post_cpu = out.detach().to("cpu").clone()
                if post_cpu.dim() >= 2 and int(post_cpu.shape[0]) == 1:
                    post_cpu = post_cpu[0].clone()
                post_store[(op, slot)] = post_cpu
            return out

        return hook, applied

    def _rule_meta(self, resolved: Sequence[Mapping[str, Any]], applied: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        counts: dict[int, int] = {}
        for a in applied:
            counts[int(a["rule_index"])] = counts.get(int(a["rule_index"]), 0) + 1
        out: list[dict[str, Any]] = []
        for rr in resolved:
            rule = copy.deepcopy(dict(rr["rule"]))
            is_knob = bool(rr.get("is_knob"))
            rule.update({
                "workspace_rule_index": int(rr["index"]),
                "source": "workspace_rule",
                "active": bool(rr["active"]),
                "inactive_reason": rr["reason"],
                "applied_count": int(counts.get(int(rr["index"]), 0)),
                "applied_to_tensor": bool((not is_knob) and counts.get(int(rr["index"]), 0) > 0),
                "applied_as_knob": bool(is_knob and rr.get("active")),
            })
            out.append(rule)
        return out

    def _capture(
        self,
        state: MlpState,
        *,
        slot: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        s, m = self.s, self.m
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting an MLP neuron", reason="empty_context")
        tokens = self._token_rows()
        slots = self.slots()
        if slot < 0 or slot >= len(slots):
            raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot)
        eff_knobs = self._effective_knobs(state)
        self._validate_knobs(eff_knobs)
        resolved, warnings = self._resolve_rules(state.rules, tokens, slots, eff_knobs)
        capture_slots = {int(slot), -1}
        edit_ctx: dict[str, Any] = {"tensors": {}}
        hook, applied = self._make_edit_hook(resolved, edit_ctx)
        try:
            cap = Norm.capture_forward(
                s, m,
                knobs_override=eff_knobs,
                capture_ops=MLP_CAPTURE_OPS,
                capture_slots=capture_slots,
                edit_hook=hook,
                logits_mode="all",
                edit_context=edit_ctx,
            )
        except Norm.NormError as exc:
            raise MlpError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        except ValueError as exc:
            raise _err("invalid_request", str(exc), reason="invalid_mlp_configuration") from exc
        # Preserve pre-edit gate/up projections for matmul validation (they are linear
        # maps of the normalized input); expose the post-edit activation arguments
        # separately for the chain display. act edits stay in the captured post-hook act.
        pre_edit = edit_ctx.get("pre_edit") or {}
        post_edit = edit_ctx.get("post_edit") or {}
        for (op, sl), orig in list(pre_edit.items()):
            if op not in ("gate_proj", "up_proj"):
                continue
            cap["tensors"][(op, int(sl))] = orig
            arg_key = "gate_argument" if op == "gate_proj" else "up_argument"
            cap["tensors"][(arg_key, int(sl))] = post_edit.get((op, int(sl)), orig)
        layer = int(slots[slot]["layer"])
        knobs = dict(cap.get("knobs") or eff_knobs)
        act_raw = str(knobs.get("act_fn", eff_knobs.get("act_fn", "silu"))).strip().lower()
        act_fn = act_raw if act_raw in ACTIVATIONS else "silu"
        formula = self._layer_formula(layer, eff_knobs, cap.get("weights") or m.W)
        meta = {
            "tokens": tokens,
            "slots": slots,
            "resolved_rules": resolved,
            "rule_meta": self._rule_meta(resolved, applied),
            "applied_log": list(applied),
            "warnings": warnings,
            "live_ivs": [copy.deepcopy(dict(iv)) for iv in list(getattr(s, "interventions", []) or [])],
            "eff_knobs": dict(eff_knobs),
            "knobs": dict(knobs),
            "formula": formula,
            "act_fn": act_fn,
            "act_fn_raw": act_raw,
            "pre_edit": {k: v for k, v in pre_edit.items()},
            "post_edit": {k: v for k, v in post_edit.items()},
        }
        return cap, meta

    # ---------------------------------------------------------- extraction
    def _extract(self, cap: Mapping[str, Any], sel: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
        slot = int(sel["slot"])
        T = int(sel["context_len"])
        ff = int(self.m.ff)
        d = int(self.m.d)
        tensors = cap.get("tensors") or {}
        x_raw = tensors.get(("post_attention_norm", slot))
        x_source = "post_attention_norm"
        if not isinstance(x_raw, torch.Tensor):
            x_raw = tensors.get(("resid_mid", slot))
            x_source = "resid_mid"
        x = _tensor2d(x_raw, x_source, (T, d)).double()
        formula = str(meta.get("formula", "gated"))
        gate_pre = None
        gate_arg = None
        gate_activation = _tensor2d(tensors.get(("gate_activation", slot)), "gate_activation", (T, ff)).double()
        if formula == "gated":
            gate_raw = tensors.get(("gate_proj", slot))
            gate_pre = _tensor2d(gate_raw, "gate_proj", (T, ff)).double()
            gate_arg_raw = tensors.get(("gate_argument", slot))
            gate_arg = _tensor2d(gate_arg_raw, "gate_argument", (T, ff)).double() if isinstance(gate_arg_raw, torch.Tensor) else gate_pre
        up_raw = tensors.get(("up_proj", slot))
        up_pre = _tensor2d(up_raw, "up_proj", (T, ff)).double()
        up_arg_raw = tensors.get(("up_argument", slot))
        up_arg = _tensor2d(up_arg_raw, "up_argument", (T, ff)).double() if isinstance(up_arg_raw, torch.Tensor) else up_pre
        product = _tensor2d(tensors.get(("mlp_product", slot)), "mlp_product", (T, ff)).double()
        act = _tensor2d(tensors.get(("act", slot)), "act", (T, ff)).double()
        down = _tensor2d(tensors.get(("down_proj", slot)), "down_proj", (T, d)).double()
        mlp_out = _tensor2d(tensors.get(("mlp_out", slot)), "mlp_out", (T, d)).double()
        resid_mid = _tensor2d(tensors.get(("resid_mid", slot)), "resid_mid", (T, d)).double()
        mlp_add = _tensor2d(tensors.get(("mlp_add", slot)), "mlp_add", (T, d)).double()
        resid_post = _tensor2d(tensors.get(("resid_post", slot)), "resid_post", (T, d)).double()
        return {
            "x": x, "x_source": x_source, "gate_pre": gate_pre, "gate_arg": gate_arg,
            "up_pre": up_pre, "up_arg": up_arg, "gate_activation": gate_activation,
            "product": product, "act": act, "down_proj": down,
            "mlp_out": mlp_out, "resid_mid": resid_mid, "mlp_add": mlp_add, "resid_post": resid_post,
            "argument": (up_arg if formula == "plain" else gate_arg),
        }

    # ---------------------------------------------------------- matmul reuse
    def _matmul_block(
        self,
        cap: Mapping[str, Any],
        projection: str,
        *,
        slot: int,
        layer: int,
        occurrence: int,
        token: int,
        out_coord: int,
        in_coord: int,
        sel: Mapping[str, Any],
    ) -> dict[str, Any]:
        qkv_sel = {
            "projection": projection, "slot": slot, "layer": layer, "occurrence": occurrence,
            "token": token, "out_coord": out_coord, "in_coord": in_coord,
            "term_offset": int(sel["term_offset"]), "term_limit": int(sel["term_limit"]),
            "vector_offset": int(sel["vector_offset"]), "vector_limit": int(sel["vector_limit"]),
        }
        return self.qkv._matmul_block(cap, qkv_sel)

    def _vec_page(self, vec: torch.Tensor, offset: int, limit: int, label_key: str = "index") -> dict[str, Any]:
        n = int(vec.numel())
        start = min(max(0, int(offset)), max(0, n))
        end = min(n, start + int(limit))
        return {
            "offset": start, "limit": int(limit), "total": n, "count": max(0, end - start),
            "omitted_count": n - max(0, end - start),
            "values": [
                {label_key: i, "value": _jnum(float(vec[i].item()))}
                for i in range(start, end)
            ],
        }

    # ----------------------------------------------------------- inspect body
    def _inspect_body(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        state: MlpState,
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None,
        control: Mapping[str, Any] | None,
        action: str = "inspect",
        workspace_revision: int | None = None,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        slot, layer, occ = int(sel["slot"]), int(sel["layer"]), int(sel["occurrence"])
        row, neuron, out_coord = int(sel["token"]), int(sel["neuron"]), int(sel["out_coord"])
        in_coord = int(sel["in_coord"])
        ff, d, T = int(m.ff), int(m.d), int(sel["context_len"])
        top_n = int(sel["top_n"])
        tokens = meta["tokens"]
        warnings = list(meta.get("warnings") or [])
        formula = str(meta.get("formula", "gated"))
        act_fn = str(meta.get("act_fn", "silu"))
        act_fn_raw = str(meta.get("act_fn_raw", act_fn))
        if act_fn_raw != act_fn:
            warnings.append(f"Unsupported activation knob {act_fn_raw!r}; model forward falls back to silu.")
        eff_knobs = dict(meta.get("eff_knobs") or self._effective_knobs(state))
        caps = self._capabilities(layer, eff_knobs)
        tens = self._extract(cap, sel, meta)
        x, x_source = tens["x"], tens["x_source"]
        gate_pre, gate_arg = tens["gate_pre"], tens["gate_arg"]
        up_pre, up_arg = tens["up_pre"], tens["up_arg"]
        gate_activation = tens["gate_activation"]
        product, act = tens["product"], tens["act"]
        down, mlp_out = tens["down_proj"], tens["mlp_out"]
        resid_mid, mlp_add, resid_post = tens["resid_mid"], tens["mlp_add"], tens["resid_post"]
        argument = tens["argument"]  # [T, ff] effective activation input (gate in gated, up in plain)
        if gate_arg is None:
            gate_arg = up_arg  # alias for display only when plain

        # Weights and biases (stored shapes: gate/up [ff, d], down [d, ff]).
        W = cap.get("weights") or m.W
        lw = self._layer_weights(layer, W)
        W_gate = lw["weights"]["gate_proj"].detach().to("cpu").double() if lw["weights"]["gate_proj"] is not None else None
        W_up = lw["weights"]["up_proj"].detach().to("cpu").double() if lw["weights"]["up_proj"] is not None else None
        W_down = lw["weights"]["down_proj"].detach().to("cpu").double()
        b_gate = lw["biases"]["gate_proj"].detach().to("cpu").double() if lw["biases"]["gate_proj"] is not None else None
        b_up = lw["biases"]["up_proj"].detach().to("cpu").double() if lw["biases"]["up_proj"] is not None else None
        b_down = lw["biases"]["down_proj"].detach().to("cpu").double() if lw["biases"]["down_proj"] is not None else None
        down_col = W_down[:, neuron]  # [d]

        # ---- normalized input -------------------------------------------------
        x_row = x[row]
        norm_key_fn = getattr(m, "norm_gain_key", None)
        norm_key = (str(norm_key_fn(layer, "post_attention_layernorm")) if callable(norm_key_fn)
                    else f"model.layers.{layer}.post_attention_layernorm.weight")
        input_vals = self._vec_page(x_row, int(sel["input_offset"]), int(sel["input_limit"]), "coord")
        normalized_input = {
            "operation": x_source,
            "source": "captured_from_forward" if x_source == "post_attention_norm" else "captured_resid_mid_norms_disabled",
            "layer": layer, "slot": slot, "selected_token": row,
            "shape": [T, d],
            "gain_key": norm_key if x_source == "post_attention_norm" else None,
            "norm_kind": Norm._norm_kind(m),
            "layer_norms_enabled": bool(cap.get("knobs", {}).get("layer_norms", True)),
            "eps": _jnum(float(cap.get("knobs", {}).get("rms_eps", getattr(m, "knobs", {}).get("rms_eps", 0.0)))),
            "summary": Norm.vec_summary(x_row.detach().to("cpu").float()),
            "selected_in_coord": in_coord,
            "selected_input_value": _jnum(float(x_row[in_coord].item())),
            "values": input_vals,
            "labels": {
                "authoritative": "normalized MLP input captured at the post_attention_norm boundary of the authoritative isolated forward pass (or resid_mid when layer_norms are disabled)",
                "link": "this tensor is the input X to both gate_proj and up_proj matmuls",
            },
        }

        # ---- gate & up matmuls (QkvEngine._matmul_block reuse) ----------------
        gate_block: dict[str, Any]
        if formula == "gated" and gate_pre is not None and W_gate is not None:
            gate_mm = self._matmul_block(
                cap, "gate_proj", slot=slot, layer=layer, occurrence=occ, token=row,
                out_coord=neuron, in_coord=in_coord, sel=sel,
            )
            gate_pre_val = float(gate_pre[row, neuron].item())
            gate_arg_val = float(gate_arg[row, neuron].item())
            gate_block = {
                "available": True,
                "projection": "gate_proj",
                "weight_key": lw["keys"]["gate_proj"],
                "bias": gate_mm.get("weight", {}).get("bias"),
                "selected": {
                    "token": row, "neuron": neuron,
                    "pre_edit_projection_value": _jnum(gate_pre_val),
                    "argument_value_after_workspace_gate_rules": _jnum(gate_arg_val),
                    "workspace_gate_edit_effect": _jnum(gate_arg_val - gate_pre_val),
                    "weight_cell": _jnum(float(W_gate[neuron, in_coord].item())),
                },
                "matmul": gate_mm,
                "formula_role": "gate_proj row neuron is the activation input; activation(gate_proj) then multiplies up_proj elementwise",
                "labels": {
                    "authoritative": "gate_proj matmul, weight/bias and actual output come from the isolated forward capture via reused QkvEngine._matmul_block",
                    "workspace_edit": "pre_edit_projection_value is the linear matmul output; workspace gate/activation-input rules may change the activation argument shown separately",
                },
            }
        else:
            reason = "gate_proj_weight_missing" if not lw["has_gate"] else "plain_formula_active"
            gate_block = {
                "available": False,
                "projection": "gate_proj",
                "reason": reason,
                "weight_key": lw["keys"]["gate_proj"],
                "weight_present": bool(lw["has_gate"]),
                "formula_role": "absent from the active plain MLP formula down(activation(up_proj(x))); no gate multiplication",
                "selected": {
                    "token": row, "neuron": neuron,
                    "pre_edit_projection_value": None,
                    "argument_value_after_workspace_gate_rules": None,
                    "workspace_gate_edit_effect": None,
                },
                "labels": {
                    "absent": "gate_proj is not present in the active plain formula or weight file; no gate value is fabricated",
                },
            }
        up_mm = self._matmul_block(
            cap, "up_proj", slot=slot, layer=layer, occurrence=occ, token=row,
            out_coord=neuron, in_coord=in_coord, sel=sel,
        )
        up_pre_val = float(up_pre[row, neuron].item())
        up_arg_val = float(up_arg[row, neuron].item())
        up_block = {
            "available": True,
            "projection": "up_proj",
            "weight_key": lw["keys"]["up_proj"],
            "bias": up_mm.get("weight", {}).get("bias"),
            "selected": {
                "token": row, "neuron": neuron,
                "pre_edit_projection_value": _jnum(up_pre_val),
                "argument_value_after_workspace_up_rules": _jnum(up_arg_val),
                "workspace_up_edit_effect": _jnum(up_arg_val - up_pre_val),
                "weight_cell": _jnum(float(W_up[neuron, in_coord].item())),
            },
            "matmul": up_mm,
            "formula_role": "plain formula pre-activation input" if formula == "plain" else "linear multiplier gated elementwise by activation(gate_proj)",
            "labels": {
                "authoritative": "up_proj matmul, weight/bias and actual output come from the isolated forward capture via reused QkvEngine._matmul_block",
                "workspace_edit": "pre_edit_projection_value is the linear matmul output; workspace up rules may change the activation input or product multiplier shown separately",
            },
        }

        # ---- activation curve, argument, derivative, saturation ----------------
        argument_row = argument[row].detach().to("cpu").double()
        argument_tokens = argument[:, neuron].detach().to("cpu").double()
        argument_val = float(argument_row[neuron].item())
        derived_act_row = _act_tensor(act_fn, argument_row)
        captured_act_row = gate_activation[row].detach().to("cpu").double()
        act_err_vec = (derived_act_row - captured_act_row).abs()
        act_max_err = float(act_err_vec.max().item()) if act_err_vec.numel() else 0.0
        act_val_err = float(act_err_vec[neuron].item())
        act_tol = _elem_tol(captured_act_row)
        derivation_matches_activation = bool(act_max_err <= act_tol)
        deriv_tokens = _act_derivative(act_fn, argument_tokens)
        slope_threshold = float(sel["saturation_slope"])
        saturated_mask = deriv_tokens.abs() <= slope_threshold
        saturated_count = int(saturated_mask.sum().item())
        selected_deriv = float(deriv_tokens[row].item())
        selected_saturated = bool(saturated_mask[row].item())
        # Curve grid (server-sampled, bounded points).
        if sel["curve_min"] is not None and sel["curve_max"] is not None:
            cmin, cmax = float(sel["curve_min"]), float(sel["curve_max"])
        else:
            lo = float(argument_tokens.min().item()) if argument_tokens.numel() else 0.0
            hi = float(argument_tokens.max().item()) if argument_tokens.numel() else 0.0
            span = max(4.0, abs(lo), abs(hi)) * 1.25
            span = min(24.0, max(1.0, span))
            cmin, cmax = -span, span
            if sel["curve_min"] is not None:
                cmin = float(sel["curve_min"])
            if sel["curve_max"] is not None:
                cmax = float(sel["curve_max"])
        curve_x = torch.linspace(cmin, cmax, int(sel["curve_points"]), dtype=torch.float64)
        curve_y = _act_tensor(act_fn, curve_x)
        curve_slope = _act_derivative(act_fn, curve_x)
        pre_edit_arg_val = None
        pre_edit_source = gate_pre if formula == "gated" else up_pre
        if pre_edit_source is not None:
            pre_edit_arg_val = _jnum(float(pre_edit_source[row, neuron].item()))
        activation_block = {
            "fn": act_fn,
            "requested_fn": act_fn_raw,
            "supported_fns": sorted(ACTIVATIONS.keys()),
            "argument_kind": "gate_proj output" if formula == "gated" else "up_proj output (plain formula)",
            "selected": {
                "token": row, "neuron": neuron,
                "argument": _jnum(argument_val),
                "argument_before_workspace_rules": pre_edit_arg_val,
                "workspace_argument_edit_effect": _jnum(argument_val - pre_edit_arg_val) if isinstance(pre_edit_arg_val, (int, float)) else None,
                "output_derived": _jnum(float(derived_act_row[neuron].item())),
                "output_captured_gate_activation": _jnum(float(captured_act_row[neuron].item())),
                "derivative": _jnum(selected_deriv),
                "saturated": selected_saturated,
                "max_abs_error_derived_vs_captured": _jnum(act_max_err),
                "tolerance": _jnum(act_tol),
                "derivation_matches_captured": derivation_matches_activation,
            },
            "curve": {
                "formula": f"y = {act_fn}(x); derivative labelled exact for supported activation",
                "x_min": _jnum(cmin), "x_max": _jnum(cmax), "points": int(sel["curve_points"]),
                "x": [_jnum(float(v)) for v in curve_x.tolist()],
                "y": [_jnum(float(v)) for v in curve_y.tolist()],
                "slope": [_jnum(float(v)) for v in curve_slope.tolist()],
                "token_argument_range": [_jnum(float(argument_tokens.min().item())), _jnum(float(argument_tokens.max().item()))] if argument_tokens.numel() else None,
                "selected_argument": _jnum(argument_val),
                "selected_output": _jnum(float(derived_act_row[neuron].item())),
                "labels": {
                    "sampled": "activation curve sampled server-side in Python on a bounded grid; drag controls preview an authoritative isolated candidate that recomputes the downstream forward",
                    "derived": "curve values are derived from the selected activation knob; captured output is validated against captured gate_activation",
                },
            },
            "saturation": {
                "definition": "saturated when |d act_fn(x)/dx| <= slope_threshold at the activation input x (flat-slope definition; identity has constant slope 1 and is never saturated)",
                "slope_threshold": slope_threshold,
                "derivative_definition": "derivative of the selected supported nonlinearity with respect to its activation input x",
                "selected_token": row,
                "selected_argument": _jnum(argument_val),
                "selected_derivative": _jnum(selected_deriv),
                "selected_saturated": selected_saturated,
                "tokens_total": T,
                "saturated_count": saturated_count,
                "saturated_fraction": _jnum(saturated_count / max(1, T)),
                "derivative_min": _jnum(float(deriv_tokens.min().item())) if deriv_tokens.numel() else None,
                "derivative_max": _jnum(float(deriv_tokens.max().item())) if deriv_tokens.numel() else None,
                "derivative_mean": _jnum(float(deriv_tokens.mean().item())) if deriv_tokens.numel() else None,
                "labels": {"definition": "per-token saturation for the selected neuron only, evaluated on captured activation inputs across all context tokens"},
            },
            "labels": {
                "authoritative": "activation argument comes from captured forward tensors; captured gate_activation is the model's real activation output",
                "derived": "curve, derivative, saturation classification and derived activation output are computed in Python from the selected nonlinearity and captured arguments",
            },
        }

        # ---- product & post-hook act ------------------------------------------
        gate_act_row = gate_activation[row].detach().to("cpu").double()
        up_row = up_arg[row].detach().to("cpu").double()
        product_row = product[row].detach().to("cpu").double()
        act_row = act[row].detach().to("cpu").double()
        derived_product_row = (gate_act_row * up_row) if formula == "gated" else gate_act_row
        product_err_vec = (derived_product_row - product_row).abs()
        product_max_err = float(product_err_vec.max().item()) if product_err_vec.numel() else 0.0
        product_tol = _elem_tol(torch.maximum(derived_product_row.abs(), product_row.abs()))
        derivation_matches_product = bool(product_max_err <= product_tol)
        act_hook_effect_vec = act_row - product_row
        product_block = {
            "formula": "act(gate) * up" if formula == "gated" else "act(up) (plain formula; no gate product)",
            "selected": {
                "token": row, "neuron": neuron,
                "gate_activation": _jnum(float(gate_act_row[neuron].item())) if formula == "gated" else None,
                "up": _jnum(float(up_row[neuron].item())),
                "product_pre_hook": _jnum(float(product_row[neuron].item())),
                "derived_product": _jnum(float(derived_product_row[neuron].item())),
                "post_hook_act": _jnum(float(act_row[neuron].item())),
                "act_hook_effect": _jnum(float(act_hook_effect_vec[neuron].item())),
                "matches_captured_product": bool(float(product_err_vec[neuron].item()) <= product_tol),
            },
            "max_abs_error_derived_vs_captured": _jnum(product_max_err),
            "tolerance": _jnum(product_tol),
            "derivation_matches_captured": derivation_matches_product,
            "act_hook_effect": {
                "definition": "post-hook act minus pre-hook product at selected neuron and across the captured row",
                "selected_coord": _jnum(float(act_hook_effect_vec[neuron].item())),
                "max_abs_delta": _jnum(float(act_hook_effect_vec.abs().max().item())) if act_hook_effect_vec.numel() else None,
                "changed_count": int((act_hook_effect_vec != 0).sum().item()),
                "note": "nonzero only when a live session neuron/component/workspace rule changes act after before down_proj",
            },
            "labels": {
                "authoritative": "gate_activation, up_proj, pre-hook mlp_product and post-hook act are captured from the authoritative forward pass",
                "derived": "derived product and hook-effect deltas are computed in float64 from captured tensors",
            },
        }

        # ---- down projection, down column, bias --------------------------------
        down_mm = self._matmul_block(
            cap, "down_proj", slot=slot, layer=layer, occurrence=occ, token=row,
            out_coord=out_coord, in_coord=neuron, sel=sel,
        )
        down_out_val = float(down[row, out_coord].item())
        down_bias_present = bool(b_down is not None and out_coord < b_down.numel())
        down_bias_val = float(b_down[out_coord].item()) if down_bias_present else 0.0
        weight_selected = float(W_down[out_coord, neuron].item())
        neuron_contrib = float(act_row[neuron].item()) * weight_selected
        contrib_all = act_row * W_down[out_coord, :]
        derived_down_no_bias = float(contrib_all.sum().item())
        derived_down_with_bias = derived_down_no_bias + (down_bias_val if down_bias_present else 0.0)
        sum_abs_down = float((act_row.abs() * W_down[out_coord, :].abs()).sum().item()) + (abs(down_bias_val) if down_bias_present else 0.0)
        down_tol = _float_tol(sum_abs_down)
        down_residual = down_out_val - derived_down_with_bias
        down_match = bool(abs(down_residual) <= down_tol)
        down_col_page = self._vec_page(down_col, int(sel["coord_offset"]), int(sel["coord_limit"]), "out_coord")
        down_projection = {
            "operation": "down_proj",
            "formula": "down_proj[token, out_coord] = Σ_channel act[token, channel] * W_down[out_coord, channel] + bias (once)",
            "weight_key": lw["keys"]["down_proj"],
            "weight_stored_shape": [int(W_down.shape[0]), int(W_down.shape[1])],
            "selected_token": row, "selected_neuron": neuron, "selected_out_coord": out_coord,
            "selected_neuron_contribution": {
                "activation_post_hook": _jnum(float(act_row[neuron].item())),
                "down_column_weight_at_out_coord": _jnum(weight_selected),
                "signed_write_to_out_coord": _jnum(neuron_contrib),
                "formula": "act[token, neuron] * W_down[out_coord, neuron]",
                "share_of_derived_signed_sum": _jnum(neuron_contrib / derived_down_no_bias) if abs(derived_down_no_bias) > 1e-12 else None,
                "abs_share_of_down_abs_mass": _jnum(abs(neuron_contrib) / sum_abs_down) if sum_abs_down > 1e-12 else None,
            },
            "down_column": {
                "neuron": neuron, "length": d,
                "weight_key": lw["keys"]["down_proj"],
                "summary": Norm.vec_summary(down_col.detach().to("cpu").float()),
                "values": down_col_page,
                "selected_out_coord": out_coord,
                "selected_weight": _jnum(weight_selected),
                "labels": {
                    "column": "W_down stored as [hidden, ff]; column neuron is the output direction of this neuron (displayed page is bounded by coord_offset/coord_limit)",
                },
            },
            "bias": {
                "present": down_bias_present,
                "key": lw["bias_keys"]["down_proj"],
                "value_at_out_coord": _jnum(down_bias_val) if down_bias_present else 0.0,
                "included_once": True,
                "label": f"stored {lw['bias_keys']['down_proj']} bias added once to down_proj" if down_bias_present else "no stored down_proj bias (absent; 0 not synthesised)",
            },
            "derived_sum_no_bias": _jnum(derived_down_no_bias),
            "derived_total_with_bias": _jnum(derived_down_with_bias),
            "actual_down_proj": _jnum(down_out_val),
            "residual_rounding": _jnum(down_residual),
            "tolerance": _jnum(down_tol),
            "match_actual": down_match,
            "matmul": down_mm,
            "reuses_qkv_matmul": True,
            "labels": {
                "authoritative": "down_proj tensor, act input, stored W_down/bias and matmul terms come from the isolated forward capture via reused QkvEngine._matmul_block",
                "derived": "per-neuron contributions, down column summary and reconstructed sum with bias once are derived in float64 and validated against captured down_proj",
            },
        }

        # ---- signed residual write --------------------------------------------
        rmid_v = float(resid_mid[row, out_coord].item())
        down_v = down_out_val
        mout_v = float(mlp_out[row, out_coord].item())
        madd_v = float(mlp_add[row, out_coord].item())
        rpost_v = float(resid_post[row, out_coord].item())
        derived_add = rmid_v + mout_v
        add_tol = _float_tol(abs(rmid_v) + abs(mout_v) + 1e-6)
        add_err = madd_v - derived_add
        add_match = bool(abs(add_err) <= add_tol)
        mout_hook = mout_v - down_v
        rpost_hook = rpost_v - madd_v
        mlp_out_diff_vec = mlp_out[row] - down[row]
        mlp_out_matches_down = bool(float(mlp_out_diff_vec.abs().max().item() if mlp_out_diff_vec.numel() else 0.0) <= _elem_tol(down[row]))
        add_vec = resid_mid[row] + mlp_out[row]
        add_vec_err = float((add_vec - mlp_add[row]).abs().max().item()) if add_vec.numel() else 0.0
        add_tol_vec = _elem_tol(mlp_add[row])
        add_vec_match = bool(add_vec_err <= add_tol_vec)
        resid_post_hook_vec = resid_post[row] - mlp_add[row]
        signed_write = {
            "operation": "resid_post = resid_mid + mlp_out (mlp_out = hook(down_proj(act)))",
            "equation": "resid_mid + mlp_out = mlp_add -> hook -> resid_post",
            "selected_token": row, "selected_out_coord": out_coord, "selected_neuron": neuron,
            "selected_values": {
                "resid_mid": _jnum(rmid_v),
                "down_proj": _jnum(down_v),
                "mlp_out": _jnum(mout_v),
                "mlp_out_hook_effect": _jnum(mout_hook),
                "mlp_add": _jnum(madd_v),
                "resid_post": _jnum(rpost_v),
                "resid_post_hook_effect": _jnum(rpost_hook),
                "derived_resid_mid_plus_mlp_out": _jnum(derived_add),
                "add_rounding": _jnum(add_err),
                "selected_neuron_signed_write_to_down_proj": _jnum(neuron_contrib),
                "selected_neuron_signed_write_note": "neuron contribution to down_proj at this residual coordinate before mlp_out hook; residual write equals down_proj unless mlp_out is hooked",
            },
            "match_mlp_add": add_match,
            "tolerance": _jnum(add_tol),
            "mlp_out_matches_down_proj": mlp_out_matches_down,
            "mlp_out_hook_effect_max_abs": _jnum(float(mlp_out_diff_vec.abs().max().item())) if mlp_out_diff_vec.numel() else None,
            "mlp_add_matches_resid_mid_plus_mlp_out_all_coords": add_vec_match,
            "mlp_add_max_abs_error": _jnum(add_vec_err),
            "resid_post_matches_mlp_add": bool(torch.equal(resid_post, mlp_add)),
            "resid_post_hook_effect_max_abs": _jnum(float(resid_post_hook_vec.abs().max().item())) if resid_post_hook_vec.numel() else None,
            "angle_resid_mid_mlp_out": Norm.angle_between(resid_mid[row], mlp_out[row]),
            "vectors": {
                "resid_mid": Norm.vec_summary(resid_mid[row].detach().to("cpu").float()),
                "mlp_out": Norm.vec_summary(mlp_out[row].detach().to("cpu").float()),
                "resid_post": Norm.vec_summary(resid_post[row].detach().to("cpu").float()),
            },
            "labels": {
                "captured": "resid_mid, down_proj, mlp_out, mlp_add and resid_post come from real isolated forward boundaries",
                "derived": "signed sums, rounding, hook effects and vector summaries are derived in float64 from captured tensors",
            },
        }

        # ---- neuron distribution across tokens --------------------------------
        token_count = T
        tr_start = int(sel["token_row_start"])
        tr_limit = int(sel["token_row_limit"])
        tr_end = min(T, tr_start + tr_limit)
        # Ensure selected token is visible in the bounded page.
        if tr_start <= row < tr_start + tr_limit or T <= tr_limit:
            page_start, page_end = tr_start, tr_end
        else:
            page_start = max(0, min(row - tr_limit // 2, max(0, T - tr_limit)))
            page_end = min(T, page_start + tr_limit)
        dist_rows: list[dict[str, Any]] = []
        contribution_tokens = act[:, neuron] * W_down[out_coord, neuron]  # [T]
        hook_effect_tokens = act[:, neuron] - product[:, neuron]
        deriv_all = _act_derivative(act_fn, argument_tokens)
        sat_all = deriv_all.abs() <= slope_threshold
        for ti in range(page_start, page_end):
            tok_i = tokens[ti] if ti < len(tokens) else {"index": ti}
            row_d = {
                "token": ti, "token_uid": tok_i.get("uid"), "token_id": tok_i.get("token_id"),
                "token_text": tok_i.get("text"), "hidden": bool(tok_i.get("hidden")),
                "gate": _jnum(float(gate_arg[ti, neuron].item())) if formula == "gated" else None,
                "up": _jnum(float(up_arg[ti, neuron].item())),
                "argument": _jnum(float(argument_tokens[ti].item())),
                "gate_activation": _jnum(float(gate_activation[ti, neuron].item())),
                "product": _jnum(float(product[ti, neuron].item())),
                "act": _jnum(float(act[ti, neuron].item())),
                "act_hook_effect": _jnum(float(hook_effect_tokens[ti].item())),
                "derivative": _jnum(float(deriv_all[ti].item())),
                "saturated": bool(sat_all[ti].item()),
                "signed_contribution_to_out_coord": _jnum(float(contribution_tokens[ti].item())),
                "selected": bool(ti == row),
            }
            dist_rows.append(row_d)
        act_tokens = act[:, neuron]
        accepted_mask = torch.ones(T, dtype=torch.bool)
        if page_end > page_start:
            accepted_mask[page_start:page_end] = False
        omitted_act_abs = float(act_tokens[accepted_mask].abs().sum().item()) if accepted_mask.any() else 0.0
        omitted_contrib_abs = float(contribution_tokens[accepted_mask].abs().sum().item()) if accepted_mask.any() else 0.0
        max_abs_idx = int(torch.argmax(act_tokens.abs()).item()) if T else 0
        max_contrib_idx = int(torch.argmax(contribution_tokens.abs()).item()) if T else 0
        gate_signs = {"positive": None, "negative": None, "zero": None}
        if formula == "gated":
            gvals = gate_arg[:, neuron]
            gate_signs = {
                "positive": int((gvals > 0).sum().item()),
                "negative": int((gvals < 0).sum().item()),
                "zero": int((gvals == 0).sum().item()),
                "selected_token_gate": _jnum(float(gvals[row].item())),
                "selected_token_negative": bool(float(gvals[row].item()) < 0),
            }
        neuron_distribution = {
            "neuron": neuron, "layer": layer, "slot": slot, "tokens_total": token_count,
            "page": {"start": page_start, "end": page_end, "limit": tr_limit, "shown": len(dist_rows)},
            "rows": dist_rows,
            "omitted": {
                "token_count": max(0, token_count - len(dist_rows)),
                "abs_act_mass": _jnum(omitted_act_abs),
                "abs_signed_contribution_mass": _jnum(omitted_contrib_abs),
                "note": "bounded display page; summary below is computed across all tokens server-side",
            },
            "summary": {
                "gate_signs": gate_signs if formula == "gated" else None,
                "act_mean": _jnum(float(act_tokens.mean().item())) if T else None,
                "act_min": _jnum(float(act_tokens.min().item())) if T else None,
                "act_max": _jnum(float(act_tokens.max().item())) if T else None,
                "act_abs_sum": _jnum(float(act_tokens.abs().sum().item())) if T else None,
                "signed_contribution_sum_to_out_coord": _jnum(float(contribution_tokens.sum().item())) if T else None,
                "abs_contribution_mass": _jnum(float(contribution_tokens.abs().sum().item())) if T else None,
                "saturated_count": saturated_count,
                "saturated_fraction": _jnum(saturated_count / max(1, T)),
                "token_with_max_abs_act": max_abs_idx,
                "max_abs_act": _jnum(float(act_tokens[max_abs_idx].abs().item())) if T else None,
                "token_with_max_abs_contribution": max_contrib_idx,
                "max_abs_contribution": _jnum(float(contribution_tokens[max_contrib_idx].abs().item())) if T else None,
            },
            "labels": {
                "authoritative": "per-token values come from the isolated authoritative forward capture at the selected layer slot and neuron",
                "bounded": "rows are a bounded page (token_row_start/token_row_limit); omitted counts and abs mass are reported and summary aggregates all tokens",
            },
        }

        # ---- sparsity definition (selected token, all ff channels) ------------
        sp_thr = float(sel["sparsity_threshold"])
        abs_act_row = act_row.abs()
        active_mask = abs_act_row > sp_thr
        active_count = int(active_mask.sum().item())
        exact_zero_count = int((act_row == 0).sum().item())
        sparsity = {
            "definition": "sparse channel when |post-hook act[token, channel]| <= threshold; active when |act| > threshold",
            "threshold": sp_thr,
            "scope": f"all {ff} MLP channels at selected token #{row}, slot {slot} (layer {layer}); post-hook act consumed by down_proj",
            "total_channels": ff,
            "active_count": active_count,
            "sparse_count": ff - active_count,
            "sparse_fraction": _jnum((ff - active_count) / max(1, ff)),
            "active_fraction": _jnum(active_count / max(1, ff)),
            "exact_zero_count": exact_zero_count,
            "exact_zero_fraction": _jnum(exact_zero_count / max(1, ff)),
            "max_abs_act": _jnum(float(abs_act_row.max().item())) if abs_act_row.numel() else None,
            "act_l1": _jnum(float(abs_act_row.sum().item())) if abs_act_row.numel() else None,
            "labels": {"definition": "explicit absolute threshold definition; exact zero count is reported separately and is not substituted for the thresholded sparsity fraction"},
        }

        # ---- magnitude vs signed contribution rankings ------------------------
        signed_contribs = act_row * W_down[out_coord, :]
        mag_vals = act_row.abs()
        order_mag = torch.argsort(mag_vals, descending=True, stable=True)
        order_signed = torch.argsort(signed_contribs.abs(), descending=True, stable=True)
        rank_mag = {int(n): i + 1 for i, n in enumerate(order_mag.tolist())}
        rank_signed = {int(n): i + 1 for i, n in enumerate(order_signed.tolist())}

        def build_ranking(order: torch.Tensor, basis: str, measure_name: str) -> dict[str, Any]:
            total_signed = float(signed_contribs.sum().item())
            total_abs_mass = float(signed_contribs.abs().sum().item())
            total_mag = float(mag_vals.sum().item())
            show_idx = order[: max(1, top_n)].tolist()
            if neuron not in show_idx:
                show_idx = show_idx[:-1] + [neuron] if show_idx else [neuron]
            show_set = set(show_idx)
            omitted = [int(n) for n in order.tolist() if int(n) not in show_set]
            items = []
            shown_signed = 0.0
            shown_abs_mass = 0.0
            shown_mag = 0.0
            for n in show_idx:
                c = float(signed_contribs[n].item())
                mval = float(mag_vals[n].item())
                shown_signed += c
                shown_abs_mass += abs(c)
                shown_mag += mval
                items.append({
                    "rank": int(rank_mag[n] if basis == "magnitude" else rank_signed[n]),
                    "neuron": int(n),
                    "selected": bool(int(n) == neuron),
                    "post_hook_act": _jnum(float(act_row[n].item())),
                    "magnitude_abs_act": _jnum(mval),
                    "down_column_weight_at_out_coord": _jnum(float(W_down[out_coord, n].item())),
                    "signed_contribution": _jnum(c),
                    "abs_contribution": _jnum(abs(c)),
                    "rank_magnitude": int(rank_mag[n]),
                    "rank_signed_contribution": int(rank_signed[n]),
                })
            omitted_signed = sum(float(signed_contribs[n].item()) for n in omitted)
            omitted_abs_mass = sum(abs(float(signed_contribs[n].item())) for n in omitted)
            omitted_mag = sum(float(mag_vals[n].item()) for n in omitted)
            return {
                "basis": basis,
                "measure": measure_name,
                "sorted_by": "descending |post-hook act|" if basis == "magnitude" else "descending |act * W_down[out_coord, n]| (stable ties by channel index)",
                "items": items,
                "selected_always_shown": True,
                "shown_count": len(items),
                "total_count": ff,
                "selected_rank": int(rank_mag[neuron] if basis == "magnitude" else rank_signed[neuron]),
                "selected_value_magnitude": _jnum(float(mag_vals[neuron].item())),
                "selected_value_signed": _jnum(float(signed_contribs[neuron].item())),
                "shown_abs_mass": _jnum(shown_mag if basis == "magnitude" else shown_abs_mass),
                "omitted_count": len(omitted),
                "omitted_channels": omitted[:32],
                "omitted_channels_truncated": max(0, len(omitted) - 32),
                "omitted_abs_mass": _jnum(omitted_mag if basis == "magnitude" else omitted_abs_mass),
                "omitted_signed_contribution_sum": _jnum(omitted_signed),
                "total_signed_contribution_sum": _jnum(total_signed),
                "total_abs_contribution_mass": _jnum(total_abs_mass),
                "total_abs_act_mass": _jnum(total_mag),
                "remainder_bucket": {
                    "kind": "remainder", "count": len(omitted),
                    "signed_contribution": _jnum(omitted_signed),
                    "abs_contribution_mass": _jnum(omitted_abs_mass),
                    "abs_act_mass": _jnum(omitted_mag),
                },
                "labels": {
                    "shown": f"top {top_n} channels by {measure_name}; selected neuron is always included",
                    "omitted": "all omitted channels are aggregated into an explicit remainder bucket with counts and signed/abs mass",
                },
            }

        rankings = {
            "selected_token": row, "selected_neuron": neuron, "selected_out_coord": out_coord,
            "magnitude": build_ranking(order_mag, "magnitude", "|post-hook act|"),
            "signed_contribution": build_ranking(order_signed, "signed_contribution", "signed contribution act * W_down[out_coord, n]"),
            "comparison": {
                "top1_magnitude_neuron": int(order_mag[0].item()) if ff else None,
                "top1_signed_contribution_neuron": int(order_signed[0].item()) if ff else None,
                "top1_same": bool(int(order_mag[0].item()) == int(order_signed[0].item())) if ff else None,
                "selected_rank_magnitude": int(rank_mag[neuron]),
                "selected_rank_signed_contribution": int(rank_signed[neuron]),
                "selected_rank_gap_signed_minus_magnitude": int(rank_signed[neuron] - rank_mag[neuron]),
                "note": "magnitude ranks |activation|; signed contribution multiplies by the selected down-column weight at out_coord, so signs and weights can reorder channels",
            },
            "labels": {
                "authoritative": "activations and down column weights come from captured tensors/weights; rankings and omitted masses are derived in float64 across all channels",
            },
        }

        # ---- tiled reduction across channels ----------------------------------
        tile_size = int(sel["tile_size"])
        tile_limit = int(sel["tile_limit"])
        total_tiles = int(math.ceil(ff / tile_size)) if ff else 0
        tiles = []
        tile_sum_all = 0.0
        tile_abs_all = 0.0
        shown_tiles = min(total_tiles, tile_limit)
        for ti in range(shown_tiles):
            a0 = ti * tile_size
            a1 = min(ff, a0 + tile_size)
            part = act_row[a0:a1] * W_down[out_coord, a0:a1]
            s_part = float(part.sum().item())
            abs_part = float(part.abs().sum().item())
            tile_sum_all += s_part
            tile_abs_all += abs_part
            tiles.append({
                "tile": ti, "start": a0, "end": a1, "channels": a1 - a0,
                "partial_signed_contribution": _jnum(s_part),
                "partial_abs_contribution_mass": _jnum(abs_part),
                "partial_abs_act_mass": _jnum(float(act_row[a0:a1].abs().sum().item())),
                "cumulative_signed_contribution": _jnum(tile_sum_all),
            })
        omitted_tiles = total_tiles - shown_tiles
        full_tile_sum = float(contrib_all.sum().item())
        full_tile_abs = float(contrib_all.abs().sum().item())
        omitted_tile_sum = full_tile_sum - tile_sum_all if omitted_tiles > 0 else 0.0
        omitted_tile_abs = full_tile_abs - tile_abs_all if omitted_tiles > 0 else 0.0
        tile_reduction = {
            "scope": f"down_proj[token {row}, out_coord {out_coord}] = Σ_channel act * W_down column over all {ff} channels",
            "tile_size": tile_size,
            "total_tiles": total_tiles,
            "tiles_shown": shown_tiles,
            "tiles": tiles,
            "omitted_tile_count": omitted_tiles,
            "omitted_tile_signed_contribution": _jnum(omitted_tile_sum),
            "omitted_tile_abs_contribution_mass": _jnum(omitted_tile_abs),
            "tile_sum": _jnum(float(sum(float(t["partial_signed_contribution"]) for t in tiles) + omitted_tile_sum)),
            "full_sum": _jnum(full_tile_sum),
            "residual_rounding": _jnum(full_tile_sum - float(sum(float(t["partial_signed_contribution"]) for t in tiles) + omitted_tile_sum)),
            "matches_full": bool(_pred_close(full_tile_sum, float(sum(float(t["partial_signed_contribution"]) for t in tiles) + omitted_tile_sum))),
            "reduction_order": "sequential channel tiles, each tile reduced in float64 and accumulated in tile order; omitted tiles are aggregated into one remainder bucket",
            "labels": {"tiled": "server-side tiled reduction over channels; browser receives a bounded tile page and explicit omitted-tile mass"},
        }

        # ---- whole-block reconstruction from neuron writes --------------------
        # Reconstruct the full down_proj vector (all hidden coordinates) by tiled
        # sums over channels, plus residual add across the displayed coordinate slice.
        recon = torch.zeros(d, dtype=torch.float64)
        for a0 in range(0, ff, tile_size):
            a1 = min(ff, a0 + tile_size)
            recon += W_down[:, a0:a1] @ act_row[a0:a1]
        if b_down is not None:
            recon = recon + b_down[:d].to("cpu").double()
        actual_down_vec = down[row].detach().to("cpu").double()
        recon_err_vec = recon - actual_down_vec
        max_abs_err = float(recon_err_vec.abs().max().item()) if d else 0.0
        recon_sum_abs = act_row.abs() @ W_down.abs().T  # [d]
        recon_tol = _float_tol(float(recon_sum_abs.max().item()) if recon_sum_abs.numel() else 0.0)
        recon_match = bool(max_abs_err <= recon_tol)
        coord_start = min(int(sel["coord_offset"]), max(0, d - 1))
        coord_end = min(d, coord_start + int(sel["coord_limit"]))
        block_coords = []
        for k in range(coord_start, coord_end):
            madd_k = float(mlp_add[row, k].item())
            mout_k = float(mlp_out[row, k].item())
            rmid_k = float(resid_mid[row, k].item())
            rpost_k = float(resid_post[row, k].item())
            down_k = float(down[row, k].item())
            block_coords.append({
                "out_coord": k,
                "reconstructed_from_neurons": _jnum(float(recon[k].item())),
                "actual_down_proj": _jnum(down_k),
                "reconstruction_residual": _jnum(float(recon_err_vec[k].item())),
                "neuron_write": _jnum(mout_k),
                "mlp_out_hook_effect": _jnum(mout_k - down_k),
                "resid_mid": _jnum(rmid_k),
                "derived_resid_post": _jnum(rmid_k + mout_k),
                "mlp_add": _jnum(madd_k),
                "resid_post": _jnum(rpost_k),
                "resid_post_hook_effect": _jnum(rpost_k - madd_k),
                "selected": bool(k == out_coord),
            })
        block_reconstruction = {
            "scope": f"whole MLP block output vector at layer {layer} / slot {slot}, token {row} (all {d} hidden coordinates reconstructed server-side from all {ff} neuron writes)",
            "formula": "down_proj[token, :] = Σ_neuron act[token, neuron] * W_down[:, neuron] + bias (once); resid_post = resid_mid + mlp_out",
            "hidden_size": d,
            "channels_summed": ff,
            "bias_included_once": bool(b_down is not None),
            "bias_key": lw["bias_keys"]["down_proj"] if b_down is not None else None,
            "bias_present": bool(b_down is not None),
            "max_abs_reconstruction_error": _jnum(max_abs_err),
            "tolerance": _jnum(recon_tol),
            "matches_captured_down_proj": recon_match,
            "mlp_out_matches_down_proj": mlp_out_matches_down,
            "residual_add_matches_all_coords": add_vec_match,
            "residual_add_max_abs_error": _jnum(add_vec_err),
            "resid_post_matches_mlp_add": bool(torch.equal(resid_post, mlp_add)),
            "displayed_coords": {"offset": coord_start, "limit": int(sel["coord_limit"]), "shown": len(block_coords), "omitted_from_display": max(0, d - len(block_coords))},
            "coords": block_coords,
            "tiled_accumulation": {
                "tile_size": tile_size, "tiles": total_tiles,
                "note": "reconstruction accumulates each channel tile in float64 before adding the bias once; full-vector error is checked across all hidden coordinates server-side",
            },
            "labels": {
                "authoritative": "actual down_proj, mlp_out, mlp_add, resid_mid and resid_post are captured boundaries from the isolated forward pass",
                "derived": "reconstructed vectors and residuals are derived from captured post-hook act and stored W_down/bias; displayed coordinate slice is bounded and omitted count is reported",
            },
        }

        # ---- formula comparison by capability ---------------------------------
        def formula_selected_row(which: str) -> dict[str, Any]:
            # Derived activation rows in float64 from captured tensors; gate derivation
            # from x and stored W_gate is used when the active forward formula is plain.
            bias_vec = b_down if b_down is not None else None
            bias_c = float(bias_vec[out_coord].item()) if bias_vec is not None and out_coord < bias_vec.numel() else 0.0
            if which == "plain":
                row_plain = _act_tensor(act_fn, up_arg[row].detach().to("cpu").double()) if formula == "gated" else gate_activation[row].detach().to("cpu").double()
                act_sel = float(row_plain[neuron].item())
                out_c = float((row_plain * W_down[out_coord, :]).sum().item() + bias_c)
                return {
                    "supported": bool(caps["formulas"]["plain"]["supported"]),
                    "available": True,
                    "source": "derived from captured up_proj tensor and selected activation" if formula == "gated" else "captured gate_activation (= activation(up) because plain formula is active)",
                    "activation_at_selected_neuron": _jnum(act_sel),
                    "out_coord_contribution": _jnum(out_c - bias_c),
                    "out_coord_output_with_bias": _jnum(out_c),
                    "activation_row_selected_neuron": _jnum(act_sel),
                    "formula": "down_proj(activation(up_proj(x)))",
                    "captured_forward_formula": formula == "plain",
                }
            # gated
            if not caps["formulas"]["gated"]["supported"] or W_gate is None:
                return {
                    "supported": False, "available": False,
                    "reason": "gate_proj_weight_missing_or_unsupported_capability",
                    "missing": caps["formulas"]["gated"]["missing"],
                    "formula": "down_proj(activation(gate_proj(x)) * up_proj(x))",
                }
            if formula == "gated":
                row_gated = product[row].detach().to("cpu").double()
                src = "captured pre-hook mlp_product = activation(gate_proj) * up_proj (before act hook/workspace act rules)"
            else:
                # derive gate_proj row from captured normalized input and stored gate weights/bias
                g_bias = b_gate[:ff] if b_gate is not None else None
                gate_row = x[row].detach().to("cpu").double() @ W_gate.T
                if g_bias is not None:
                    gate_row = gate_row + g_bias
                gate_act_row = _act_tensor(act_fn, gate_row)
                row_gated = gate_act_row * up_arg[row].detach().to("cpu").double()
                src = "derived in float64 from captured normalized input x @ W_gate.T + gate bias and activation, times captured up_proj (inactive gated formula capability)"
            act_sel = float(row_gated[neuron].item())
            out_c = float((row_gated * W_down[out_coord, :]).sum().item() + bias_c)
            return {
                "supported": True, "available": True, "source": src,
                "activation_at_selected_neuron": _jnum(act_sel),
                "out_coord_contribution": _jnum(out_c - bias_c),
                "out_coord_output_with_bias": _jnum(out_c),
                "formula": "down_proj(activation(gate_proj(x)) * up_proj(x))",
                "captured_forward_formula": formula == "gated",
            }

        f_plain = formula_selected_row("plain")
        f_gated = formula_selected_row("gated")
        diff_formula = None
        if f_plain.get("available") and f_gated.get("available"):
            diff_formula = {
                "activation_plain_minus_gated": _delta_field(f_gated["activation_at_selected_neuron"], f_plain["activation_at_selected_neuron"]),
                "out_coord_contribution_plain_minus_gated": _delta_field(f_gated["out_coord_contribution"], f_plain["out_coord_contribution"]),
                "out_coord_output_plain_minus_gated": _delta_field(f_gated["out_coord_output_with_bias"], f_plain["out_coord_output_with_bias"]),
            }
        formula_comparison = {
            "selected": {"layer": layer, "slot": slot, "token": row, "neuron": neuron, "out_coord": out_coord},
            "current_formula": formula,
            "capabilities": {
                "gated": caps["formulas"]["gated"],
                "plain": caps["formulas"]["plain"],
                "gate_present": caps["gate_present"],
                "up_present": caps["up_present"],
                "down_present": caps["down_present"],
            },
            "gated": f_gated,
            "plain": f_plain,
            "difference_plain_minus_gated": diff_formula,
            "down_bias_included_once": bool(b_down is not None),
            "labels": {
                "by_capability": "gated formula requires gate_proj + up_proj + down_proj; plain formula requires up_proj + down_proj and is selected automatically when gate_proj is absent",
                "derived": "formula comparison values are derived in float64 from captured projection outputs/input and stored weights with down bias once; use an isolated formula workspace rule to recompute a complete alternate forward",
            },
        }

        # ---- target logits -----------------------------------------------------
        target_logits = self.mix._target_logits(cap, row, params)
        effect_summary = self._effect_summary(cap, sel, meta, params)

        # ---- interventions / live hooks ---------------------------------------
        live_matching: list[dict[str, Any]] = []
        for iv in meta.get("live_ivs") or []:
            if not iv.get("enabled", True):
                continue
            if not _iv_matches_slot_layer(iv, slot, layer):
                continue
            t = str(iv.get("type", ""))
            if t == "neuron":
                ns = [int(n) for n in (iv.get("neurons") or [])]
                if neuron not in ns:
                    continue
            elif t in ("component", "branch"):  # affects all MLP channels via mlp_out
                pass
            elif t == "steer" and str(iv.get("hook", "resid_pre")) not in ("act", "mlp_out", "resid_mid", "resid_post"):
                continue
            live_matching.append(_iv_summary(iv, "live_session"))
        workspace_rules = copy.deepcopy(list(meta.get("rule_meta") or []))
        applied_log = copy.deepcopy(list(meta.get("applied_log") or []))
        interventions = {
            "live_matching": live_matching,
            "workspace_rules": workspace_rules,
            "applied": applied_log,
            "workspace_rule_count": len(workspace_rules),
            "stage": "live session interventions apply first inside the real forward; isolated workspace channel rules apply at their declared sites before consuming math; knob rules override activation/formula for the candidate capture",
            "labels": {
                "live": "live session interventions matching this slot/layer/neuron are applied inside the authoritative fresh forward",
                "workspace": "isolated virtual workspace rules applied chronologically inside the fresh forward; live parent untouched",
            },
        }

        # ---- validation --------------------------------------------------------
        gate_mm_match = bool(gate_block.get("matmul", {}).get("output", {}).get("match_actual")) if gate_block.get("available") else True
        up_mm_match = bool(up_block["matmul"].get("output", {}).get("match_actual"))
        down_mm_match = bool(down_mm.get("output", {}).get("match_actual"))
        validation_block = {
            "gate_matmul_matches_capture": gate_mm_match,
            "up_matmul_matches_capture": up_mm_match,
            "down_matmul_matches_capture": down_mm_match,
            "activation_matches_captured_gate_activation": derivation_matches_activation,
            "product_matches_captured_mlp_product": derivation_matches_product,
            "down_projection_matches_signed_sum_with_bias": down_match,
            "down_reconstruction_matches_all_coords": recon_match,
            "residual_add_matches_mlp_add": add_match and add_vec_match,
            "resid_post_matches_mlp_add": bool(torch.equal(resid_post, mlp_add)),
            "tiled_reduction_matches_full_sum": bool(tile_reduction["matches_full"]),
            "formula_comparison_current_consistent": bool(
                (formula == "gated" and abs(float(f_gated["activation_at_selected_neuron"]) - float(product_row[neuron].item())) <= max(1e-4, _elem_tol(product_row)))
                or (formula == "plain" and abs(float(f_plain["activation_at_selected_neuron"]) - float(gate_activation[row, neuron].item())) <= max(1e-4, _elem_tol(gate_activation[row])))
            ),
            "matches": False,
            "tolerances": {
                "matmul": "max(1e-6, float32_eps * max(1, sum_abs) * 4) from reused QkvEngine._matmul_block",
                "elementwise": "max(1e-5, float32_eps * max(1, max_abs) * 8)",
                "reconstruction": "max(1e-6, float32_eps * max(1, max_row_sum_abs) * 8)",
                "prediction": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
            },
            "labels": {
                "derived": "elementwise reconstructions, sums, tiled reductions, rankings and block reconstructions are derived in float64 from captured float32 tensors and validated against captured boundary tensors",
                "actual": "normalized input, gate/up projections, gate_activation, mlp_product, post-hook act, down_proj, mlp_out, mlp_add, resid_post and logits are captured from the isolated authoritative Python forward pass",
            },
        }
        validation_block["matches"] = bool(
            gate_mm_match and up_mm_match and down_mm_match and derivation_matches_activation
            and derivation_matches_product and down_match and recon_match and add_match and add_vec_match
            and validation_block["resid_post_matches_mlp_add"] and validation_block["tiled_reduction_matches_full_sum"]
            and validation_block["formula_comparison_current_consistent"]
        )
        if not validation_block["matches"]:
            warnings.append("One or more derived MLP checks did not match captured tensors; inspect validation details before trusting edited predictions.")
        if not derivation_matches_activation:
            warnings.append(f"Derived activation output max abs error {act_max_err:.3g} exceeds tolerance {act_tol:.3g}.")
        if not derivation_matches_product:
            warnings.append(f"Derived product max abs error {product_max_err:.3g} exceeds tolerance {product_tol:.3g}.")

        bind = self.bind({
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else 0,
            "candidate_digest": _canonical({
                "state": state.summary(),
                "eff_knobs": eff_knobs,
                "formula": formula,
                "act_fn": act_fn,
            }),
        })
        selection_out = {
            "slot": slot, "layer": layer, "occurrence": occ,
            "token": row, "neuron": neuron, "out_coord": out_coord, "in_coord": in_coord,
            "token_meta": copy.deepcopy(tokens[row]) if row < len(tokens) else None,
            "token_text": self._tokens_text(tokens, row),
            "formula": formula, "activation_fn": act_fn,
            "source": "isolated_candidate_full_recompute",
            "selection_policy": "full fresh forward capture with logits for all positions; live session/cache are never mutated",
        }
        out: dict[str, Any] = {
            "schema": MLP_SCHEMA,
            "version": MLP_VERSION,
            "ok": True,
            "action": action,
            "bind": bind,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else None,
            "selection": selection_out,
            "architecture": {
                "hidden_size": d, "ff_size": ff, "n_layers": int(m.L),
                "slot_count": len(self.slots()),
                "layer_order": [int(sl["layer"]) for sl in (cap.get("slots") or [])],
                "formula": formula, "activation_fn": act_fn,
                "trigger_formula": "auto: gated when gate_proj & up_proj & down_proj exist, otherwise plain",
            },
            "capabilities": caps,
            "tokens": copy.deepcopy(tokens),
            "normalized_input": normalized_input,
            "gate": gate_block,
            "up": up_block,
            "activation": activation_block,
            "product": product_block,
            "down_projection": down_projection,
            "signed_write": signed_write,
            "neuron_distribution": neuron_distribution,
            "sparsity": sparsity,
            "rankings": rankings,
            "tiled_reduction": tile_reduction,
            "block_reconstruction": block_reconstruction,
            "formula_comparison": formula_comparison,
            "target_logits": target_logits,
            "interventions": interventions,
            "effect_summary": effect_summary,
            "validation": validation_block,
            "warnings": warnings,
            "labels": {
                "authoritative": "all model math, candidate re-execution, forward captures and target logits happen in Python; the browser only renders returned values",
                "derived": "curves, derivatives, saturation, sparsity, rankings, tiled reductions, reconstructions, formula comparisons and logit probabilities are labelled derived values checked against captured tensors",
                "revision_binding": "response binds session/compute/model/cache revisions, sequence digest, control revision/cursor and workspace revision; refresh after any state change",
                "omitted_mass": "matmul term pages, rankings, tiled reductions and token distribution pages report omitted counts and omitted signed/abs mass explicitly",
                "weight_contribution_effect": {
                    "weight": "stored projection weights and down-column weight W_down[out_coord, neuron] are weights",
                    "contribution": "act * down-column weight is the signed neuron contribution to down_proj at a residual coordinate",
                    "measured_effect": "after minus before values captured from two authoritative isolated forwards, never inferred from weights alone",
                },
            },
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "session_revision": int(getattr(s, "revision", 0)),
            "session_sequence": self.s.sequence_fingerprint(),
        }
        return out

    # --------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: MlpState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        action: str = "inspect",
    ) -> dict[str, Any]:
        p = dict(params or {})
        st = state or MlpState()
        ctx = list(getattr(self.s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting an MLP neuron", reason="empty_context")
        slots = self.slots()
        sel = self._parse_selection(p, len(ctx), slots)
        cap, meta = self._capture(st, slot=int(sel["slot"]))
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        out = self._inspect_body(
            cap, sel, st, meta, p,
            workspace_summary=workspace_summary, control=control,
            action=action, workspace_revision=ws_rev,
        )
        out["workspace_revision"] = ws_rev
        if "bind" in out:
            out["bind"]["workspace_revision"] = ws_rev
        if st.rules:
            base_cap, base_meta = self._capture(MlpState(), slot=int(sel["slot"]))
            before_eff = self._effect_summary(base_cap, sel, base_meta, p)
            after_eff = out.get("effect_summary") or self._effect_summary(cap, sel, meta, p)
            logits_cmp = self.mix._logits_compare(base_cap, cap, int(sel["token"]), sel.get("vocab_id"))
            out["measured_effect"] = {
                "active": True,
                "basis": "live parent capture (no isolated workspace rules) vs candidate workspace capture",
                "before": before_eff,
                "after": after_eff,
                "diff": self._diff_effects(before_eff, after_eff),
                "logits": logits_cmp,
                "labels": {
                    "weight_vs_contribution_vs_effect": "weights are model parameters; contributions are act * down-column terms; measured effect is after-before captured from authoritative forwards including recomputed target logits and KL",
                },
            }
            out["baseline_effect_summary"] = before_eff
        else:
            eff = out.get("effect_summary") or self._effect_summary(cap, sel, meta, p)
            out["measured_effect"] = {
                "active": False,
                "basis": "no isolated workspace rules; displayed values are the live-parent candidate capture",
                "before": eff,
                "after": eff,
                "diff": self._diff_effects(eff, eff),
                "logits": {"available": True, "no_change": True, "position": int(sel["token"]), "max_abs_logit_delta": 0.0, "delta_logit": 0.0, "delta_prob": 0.0},
                "labels": {"weight_vs_contribution_vs_effect": "measured intervention effect is zero until an isolated workspace rule is active (live hooks are shown as captured hook effects)"},
            }
        return out

    # --------------------------------------------------------- effect summary
    def _effect_summary(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        row, neuron, out_coord = int(sel["token"]), int(sel["neuron"]), int(sel["out_coord"])
        formula = str(meta.get("formula", "gated"))
        tens = self._extract(cap, sel, meta)
        gate_arg, up_arg = tens["gate_arg"], tens["up_arg"]
        product, act, down, mlp_out = tens["product"], tens["act"], tens["down_proj"], tens["mlp_out"]
        resid_mid, mlp_add, resid_post = tens["resid_mid"], tens["mlp_add"], tens["resid_post"]
        gate_val = float(gate_arg[row, neuron].item()) if formula == "gated" and gate_arg is not None else None
        up_val = float(up_arg[row, neuron].item())
        product_val = float(product[row, neuron].item())
        act_val = float(act[row, neuron].item())
        down_val = float(down[row, out_coord].item())
        mout_val = float(mlp_out[row, out_coord].item())
        rmid_val = float(resid_mid[row, out_coord].item())
        madd_val = float(mlp_add[row, out_coord].item())
        rpost_val = float(resid_post[row, out_coord].item())
        logits = self.mix._target_logits(cap, row, params)
        return {
            "selection": {
                "slot": int(sel["slot"]), "layer": int(sel["layer"]),
                "token": row, "neuron": neuron, "out_coord": out_coord,
                "formula": formula, "activation_fn": meta.get("act_fn", "silu"),
            },
            "gate_argument": _jnum(gate_val),
            "up": _jnum(up_val),
            "activation_output": _jnum(float(tens["gate_activation"][row, neuron].item())),
            "product": _jnum(product_val),
            "post_hook_act": _jnum(act_val),
            "act_hook_effect": _jnum(act_val - product_val),
            "down_proj_coord": _jnum(down_val),
            "mlp_out_coord": _jnum(mout_val),
            "mlp_out_hook_effect": _jnum(mout_val - down_val),
            "resid_mid_coord": _jnum(rmid_val),
            "mlp_add_coord": _jnum(madd_val),
            "resid_post_coord": _jnum(rpost_val),
            "resid_post_hook_effect": _jnum(rpost_val - madd_val),
            "target_logits": logits,
        }

    def _diff_effects(self, before_eff: Mapping[str, Any], after_eff: Mapping[str, Any]) -> dict[str, Any]:
        def get(e: Mapping[str, Any], path: Sequence[str]) -> Any:
            cur: Any = e
            for p in path:
                cur = (cur or {}).get(p) if isinstance(cur, Mapping) else None
            return cur
        return {
            "slot": _delta_field(get(before_eff, ("selection", "slot")), get(after_eff, ("selection", "slot"))),
            "gate_argument": _delta_field(get(before_eff, ("gate_argument",)), get(after_eff, ("gate_argument",))),
            "up": _delta_field(get(before_eff, ("up",)), get(after_eff, ("up",))),
            "activation_output": _delta_field(get(before_eff, ("activation_output",)), get(after_eff, ("activation_output",))),
            "product": _delta_field(get(before_eff, ("product",)), get(after_eff, ("product",))),
            "post_hook_act": _delta_field(get(before_eff, ("post_hook_act",)), get(after_eff, ("post_hook_act",))),
            "act_hook_effect": _delta_field(get(before_eff, ("act_hook_effect",)), get(after_eff, ("act_hook_effect",))),
            "down_proj_coord": _delta_field(get(before_eff, ("down_proj_coord",)), get(after_eff, ("down_proj_coord",))),
            "mlp_out_coord": _delta_field(get(before_eff, ("mlp_out_coord",)), get(after_eff, ("mlp_out_coord",))),
            "resid_mid_coord": _delta_field(get(before_eff, ("resid_mid_coord",)), get(after_eff, ("resid_mid_coord",))),
            "mlp_add_coord": _delta_field(get(before_eff, ("mlp_add_coord",)), get(after_eff, ("mlp_add_coord",))),
            "resid_post_coord": _delta_field(get(before_eff, ("resid_post_coord",)), get(after_eff, ("resid_post_coord",))),
            "target_logit_selected": _delta_field(get(before_eff, ("target_logits", "selected", "logit")), get(after_eff, ("target_logits", "selected", "logit"))),
            "target_prob_selected": _delta_field(get(before_eff, ("target_logits", "selected", "prob")), get(after_eff, ("target_logits", "selected", "prob"))),
            "target_argmax_changed": {
                "before": get(before_eff, ("target_logits", "argmax", "id")),
                "after": get(after_eff, ("target_logits", "argmax", "id")),
                "changed": get(before_eff, ("target_logits", "argmax", "id")) != get(after_eff, ("target_logits", "argmax", "id")),
            },
        }

    # --------------------------------------------------------- plan / preview
    def _plan_edit(self, state: MlpState, params: Mapping[str, Any] | None) -> dict[str, Any]:
        s = self.s
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before editing the MLP", reason="empty_context")
        edit_in, insp_in = _split_edit_selection(params)
        slots = self.slots()
        tokens = self._token_rows()
        eff_knobs = self._effective_knobs(state)
        rule = self._parse_rule(edit_in, slots, tokens, eff_knobs)
        base = state.clone()
        after = state.clone()
        after.rules.append(copy.deepcopy(rule))
        insp = dict(insp_in)
        if str(rule.get("kind")) in MLP_CHANNEL_KINDS:
            if insp.get("slot") is None and insp.get("layer") is None and insp.get("slot_index") is None:
                insp["slot"] = int(rule["slot"])
            if insp.get("layer") is None:
                insp["layer"] = int(rule["layer"])
            if insp.get("token") is None and insp.get("row") is None:
                insp["token"] = int(rule["token"])
            if insp.get("neuron") is None and insp.get("channel") is None and insp.get("unit") is None:
                insp["neuron"] = int(rule["neurons"][0])
        return {
            "edit": rule, "insp": insp, "before_state": base, "after_state": after,
        }

    def _predict_effect(
        self,
        before_cap: Mapping[str, Any],
        after_cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        rule: Mapping[str, Any],
        before_meta: Mapping[str, Any],
        after_meta: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        kind = str(rule.get("kind"))
        if kind in MLP_KNOB_KINDS or rule.get("anchor") == "knob":
            return {
                "available": False,
                "reason": "knob_change_recomputes_full_forward",
                "note": f"{kind} edit changes the model knob for the candidate capture; after-values are recomputed by an authoritative fresh forward and reported in the measured effect",
                "edit": {"kind": kind, "anchor": rule.get("anchor"), "act_fn": rule.get("act_fn"), "formula": rule.get("formula")},
            }
        rule_slot = int(rule.get("slot", -1))
        slot = int(sel["slot"])
        if rule_slot != slot:
            return {"available": False, "reason": "edit_targets_other_slot", "note": f"rule targets slot {rule_slot} while inspection captures slot {slot}; measured effect is still reported"}
        try:
            tens = self._extract(before_cap, sel, before_meta)
        except MlpError as exc:
            return {"available": False, "reason": exc.details.get("reason") or exc.code}
        tokens = before_meta["tokens"]
        slots = before_meta["slots"]
        eff_knobs = before_meta.get("eff_knobs") or self._effective_knobs(MlpState())
        resolved, _warn = self._resolve_rules([rule], tokens, slots, eff_knobs)
        rr = resolved[0]
        if not rr.get("active"):
            return {"available": False, "reason": rr.get("reason") or "inactive_rule"}
        formula = str(before_meta.get("formula", "gated"))
        act_fn = str(before_meta.get("act_fn", "silu"))
        layer = int(sel["layer"])
        W = before_cap.get("weights") or self.m.W
        lw = self._layer_weights(layer, W)
        W_down = lw["weights"]["down_proj"].detach().to("cpu").double()
        target_token = int(rr["target_token"])
        target_neurons = [int(n) for n in rr["neurons"]]
        out_coord = int(sel["out_coord"])
        sel_token = int(sel["token"])
        sel_neuron = int(sel["neuron"])
        anchor = str(rr.get("effective_anchor", rule.get("anchor", "act")))
        if anchor == "gate":
            before_tensor = tens["gate_arg"]
            before_pre_edit = tens["gate_pre"]
        elif anchor == "up":
            before_tensor = tens["up_arg"]
            before_pre_edit = tens["up_pre"]
        else:
            before_tensor = tens["act"]
            before_pre_edit = tens["product"]
        if before_tensor is None:
            return {"available": False, "reason": "anchor_tensor_unavailable"}
        idx = torch.tensor(target_neurons, dtype=torch.long)
        old_vals = before_tensor[target_token].index_select(0, idx).detach().to("cpu").double().clone()
        if kind == "zero":
            new_vals = torch.zeros_like(old_vals)
        elif kind == "rescale":
            new_vals = old_vals * float(rule["factor"])
        elif kind == "set":
            new_vals = torch.full_like(old_vals, float(rule["value"]))
        elif kind == "clamp":
            lo = rule.get("min")
            hi = rule.get("max")
            new_vals = torch.clamp(old_vals, min=float(lo) if lo is not None else None, max=float(hi) if hi is not None else None)
        elif kind == "mean":
            src_idx = rr["source_positions_idx"]
            if src_idx is None or src_idx.numel() == 0:
                new_vals = old_vals.clone()
            else:
                new_vals = before_tensor.index_select(0, src_idx).index_select(1, idx).mean(dim=0).to(torch.float64)
        elif kind == "patch":
            if rr.get("patch_vector_t") is not None:
                new_vals = rr["patch_vector_t"].to(torch.float64).clone()
            else:
                src_t = int(rr["source_token_idx"])
                src_idx = rr["source_neurons_idx"]
                new_vals = before_tensor[src_t].index_select(0, src_idx).detach().to("cpu").double().clone()
        else:
            return {"available": False, "reason": "unsupported_kind"}
        delta_vals = new_vals - old_vals
        # Map change in edited tensor to change in post-hook act (pre-down_proj).
        if anchor == "act":
            delta_act_vals = delta_vals.clone()
            new_act_vals = new_vals.clone()
            old_act_vals = old_vals.clone()
        elif anchor == "gate":
            old_gate_act = tens["gate_activation"][target_token].index_select(0, idx).detach().to("cpu").double()
            new_gate_act = _act_tensor(act_fn, new_vals)
            up_vals = tens["up_arg"][target_token].index_select(0, idx).detach().to("cpu").double()
            old_product = tens["product"][target_token].index_select(0, idx).detach().to("cpu").double()
            new_product = new_gate_act * up_vals
            delta_act_vals = new_product - old_product
            new_act_vals = tens["act"][target_token].index_select(0, idx).detach().to("cpu").double() + delta_act_vals
            old_act_vals = tens["act"][target_token].index_select(0, idx).detach().to("cpu").double()
        else:  # up
            up_vals_new = new_vals
            if formula == "gated":
                gate_act_vals = tens["gate_activation"][target_token].index_select(0, idx).detach().to("cpu").double()
                old_product = tens["product"][target_token].index_select(0, idx).detach().to("cpu").double()
                new_product = gate_act_vals * up_vals_new
                delta_act_vals = new_product - old_product
            else:
                old_up_vals = old_vals
                old_plain = _act_tensor(act_fn, old_up_vals)
                new_plain = _act_tensor(act_fn, new_vals)
                delta_act_vals = new_plain - old_plain
            new_act_vals = tens["act"][target_token].index_select(0, idx).detach().to("cpu").double() + delta_act_vals
            old_act_vals = tens["act"][target_token].index_select(0, idx).detach().to("cpu").double()
        # Down projection delta at out_coord from linear relation.
        weights_out = W_down[out_coord, idx]
        predicted_down_delta = float((delta_act_vals * weights_out).sum().item())
        before_down_coord = float(tens["down_proj"][target_token, out_coord].item())
        after_down_coord = float(_tensor2d(_tensor_at(after_cap, "down_proj", slot), "down_proj", (int(sel["context_len"]), int(self.m.d))).double()[target_token, out_coord].item())
        measured_down_delta = after_down_coord - before_down_coord
        before_act_sel = float(tens["act"][target_token, sel_neuron].item())
        after_act_tensor = _tensor2d(_tensor_at(after_cap, "act", slot), "act", (int(sel["context_len"]), int(self.m.ff))).double()
        after_act_sel = float(after_act_tensor[target_token, sel_neuron].item())
        # Predicted post-edit selected act coordinate (if selected neuron is targeted).
        if sel_neuron in target_neurons:
            pos = target_neurons.index(sel_neuron)
            predicted_act_selected = float(new_act_vals[pos].item())
        else:
            predicted_act_selected = before_act_sel
        pred_act_matches = _pred_close(predicted_act_selected, after_act_sel)
        pred_down_matches = _pred_close(measured_down_delta, predicted_down_delta)
        # Down column contribution detail (acceptance: zero one channel immediate delta).
        per_channel = []
        for pos, n in enumerate(target_neurons):
            per_channel.append({
                "neuron": n,
                "old_value": _jnum(float(old_vals[pos].item())),
                "new_value": _jnum(float(new_vals[pos].item())),
                "delta_edited_tensor": _jnum(float(delta_vals[pos].item())),
                "delta_post_hook_act": _jnum(float(delta_act_vals[pos].item())),
                "down_column_weight_at_out_coord": _jnum(float(W_down[out_coord, n].item())),
                "predicted_down_delta_at_out_coord": _jnum(float(delta_act_vals[pos].item() * W_down[out_coord, n].item())),
            })
        # Full vector predicted delta check (linear down map) — catches target other token too.
        predicted_down_delta_vec = torch.zeros(int(self.m.d), dtype=torch.float64)
        for pos, n in enumerate(target_neurons):
            predicted_down_delta_vec += delta_act_vals[pos] * W_down[:, n]
        after_down_full = _tensor2d(_tensor_at(after_cap, "down_proj", slot), "down_proj", (int(sel["context_len"]), int(self.m.d))).double()
        measured_down_delta_vec = after_down_full[target_token] - tens["down_proj"][target_token]
        vec_err = float((predicted_down_delta_vec - measured_down_delta_vec).abs().max().item()) if int(self.m.d) else 0.0
        vec_tol = max(1e-5, _float_tol(abs(predicted_down_delta) + float(predicted_down_delta_vec.abs().max().item() if predicted_down_delta_vec.numel() else 0.0)))
        vec_matches = bool(vec_err <= vec_tol)
        # Selected coordinate primary report (if target token != sel token, selected coordinate is expected unchanged).
        target_formula_note = "predicted post-hook act change * down-column weight W_down[out_coord, neuron]"
        if anchor == "gate":
            target_formula_note = "predicted activation(gate_new)*up - activation(gate_old)*up times down-column weight"
        elif anchor == "up":
            target_formula_note = "predicted change in product/plain activation from up_new vs up_old times down-column weight"
        return {
            "available": True,
            "coordinate": f"act[token {target_token}, neuron {sel_neuron}] and down_proj[token {target_token}, out_coord {out_coord}]",
            "anchor": anchor, "kind": kind,
            "target_token": target_token,
            "target_neurons": target_neurons,
            "before": _jnum(before_act_sel),
            "predicted_after": _jnum(predicted_act_selected),
            "measured_after": _jnum(after_act_sel),
            "delta_predicted": _jnum(predicted_act_selected - before_act_sel),
            "delta_measured": _jnum(after_act_sel - before_act_sel),
            "matches_measured": bool(pred_act_matches and pred_down_matches and vec_matches),
            "act_coordinate_matches": bool(pred_act_matches),
            "down_coordinate_matches": bool(pred_down_matches),
            "down_vector_matches": bool(vec_matches),
            "down_projection": {
                "coordinate": f"down_proj[token {target_token}, out_coord {out_coord}]",
                "before": _jnum(before_down_coord),
                "predicted_after": _jnum(before_down_coord + predicted_down_delta),
                "measured_after": _jnum(after_down_coord),
                "delta_predicted": _jnum(predicted_down_delta),
                "delta_measured": _jnum(measured_down_delta),
                "matches_measured": bool(pred_down_matches),
                "formula": target_formula_note,
                "down_column_weight": _jnum(float(W_down[out_coord, target_neurons[0]].item())) if len(target_neurons) == 1 else None,
                "down_column_weights": [_jnum(float(W_down[out_coord, n].item())) for n in target_neurons],
                "before_activation": _jnum(before_act_sel),
                "delta_activation_predicted": _jnum(float(delta_act_vals[0].item()) if len(target_neurons) == 1 else None),
                "per_channel": per_channel,
                "full_vector_max_abs_error": _jnum(vec_err),
                "full_vector_tolerance": _jnum(vec_tol),
                "full_vector_matches": bool(vec_matches),
                "zero_channel_relation": (
                    "delta down_proj[:] = -act_before[token, neuron] * W_down[:, neuron] when zeroing one post-hook act channel"
                    if kind == "zero" and anchor == "act" and len(target_neurons) == 1 else None
                ),
            },
            "tolerance": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
            "formula": "predicted from before-capture tensors and stored down column; compared with after-capture tensors from an authoritative fresh forward",
            "source_axes": copy.deepcopy(rule.get("source_axes")),
            "target_axes": copy.deepcopy(rule.get("target_axes")),
        }

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: MlpState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        base = state or MlpState()
        plan = self._plan_edit(base, p)
        rule = plan["edit"]
        after_state = plan["after_state"]
        ctx = list(getattr(self.s, "ctx", []) or [])
        slots = self.slots()
        T = len(ctx)
        sel = self._parse_selection(plan["insp"], T, slots)
        eff_params = dict(p)
        if sel.get("vocab_id") is not None:
            eff_params["vocab_id"] = sel["vocab_id"]
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        before_cap, before_meta = self._capture(base, slot=int(sel["slot"]))
        after_cap, after_meta = self._capture(after_state, slot=int(sel["slot"]))
        before_body = self._inspect_body(
            before_cap, sel, base, before_meta, eff_params,
            workspace_summary=workspace_summary, control=control,
            action="before_preview", workspace_revision=ws_rev,
        )
        after_body = self._inspect_body(
            after_cap, sel, after_state, after_meta, eff_params,
            workspace_summary=workspace_summary, control=control,
            action="preview_edit", workspace_revision=ws_rev,
        )
        before_eff = self._effect_summary(before_cap, sel, before_meta, eff_params)
        after_eff = self._effect_summary(after_cap, sel, after_meta, eff_params)
        vocab_id = sel.get("vocab_id")
        if vocab_id is None:
            outb = before_cap.get("out")
            lt = getattr(outb, "logits", None) if outb is not None else None
            if lt is not None:
                rowb = lt[0, int(sel["token"])] if lt.dim() == 3 else (lt[0] if lt.dim() == 2 else lt.reshape(-1, int(self.m.V))[int(sel["token"])])
                vocab_id = int(torch.argmax(rowb).item())
        diff = self._diff_effects(before_eff, after_eff)
        logits_cmp = self.mix._logits_compare(before_cap, after_cap, int(sel["token"]), vocab_id)
        prediction = self._predict_effect(before_cap, after_cap, sel, rule, before_meta, after_meta, eff_params)
        measured = {
            "active": True,
            "basis": "before candidate capture vs after candidate capture with the previewed isolated rule; both authoritative Python forwards",
            "before": before_eff,
            "after": after_eff,
            "diff": diff,
            "logits": logits_cmp,
            "prediction": prediction,
            "labels": {
                "measured_effect": "after minus before changes captured from two authoritative forwards (activation, product, post-hook act, down_proj, residual write and recomputed target logits with KL), not inferred from weights alone",
                "prediction": "predicted rule effect derived from before-capture tensors and stored down column, compared with measured after capture",
            },
        }
        use_eff = after_eff if str(rule.get("kind")) not in MLP_KNOB_KINDS else before_eff
        body = dict(after_body)
        body.update({
            "action": "apply_edit" if mode_label in ("control_apply_isolated", "v1_apply_isolated") else "preview_edit",
            "edit": copy.deepcopy(rule),
            "change": {
                "kind": rule["kind"], "anchor": rule["anchor"], "field": rule.get("field"),
                "label": rule.get("label"), "description": rule.get("description"),
                "stage": rule.get("stage"), "target_axes": copy.deepcopy(rule.get("target_axes")),
                "source_axes": copy.deepcopy(rule.get("source_axes")), "clear": False,
                "before": None, "after": copy.deepcopy(rule),
            },
            "before": copy.deepcopy(before_eff),
            "after": copy.deepcopy(after_eff),
            "diff": diff,
            "measured_effect": measured,
            "prediction": prediction,
            "focus": {
                "edit": copy.deepcopy(rule),
                "selection": copy.deepcopy(after_eff["selection"]),
                "target_value_before": before_eff.get("post_hook_act"),
                "target_value_after": after_eff.get("post_hook_act"),
                "target_delta": _jnum(float(after_eff["post_hook_act"]) - float(before_eff["post_hook_act"])) if before_eff.get("post_hook_act") is not None and after_eff.get("post_hook_act") is not None else None,
                "down_proj_coord_before": before_eff.get("down_proj_coord"),
                "down_proj_coord_after": after_eff.get("down_proj_coord"),
                "down_proj_coord_delta": _jnum(float(after_eff["down_proj_coord"]) - float(before_eff["down_proj_coord"])) if before_eff.get("down_proj_coord") is not None and after_eff.get("down_proj_coord") is not None else None,
                "resid_post_coord_before": before_eff.get("resid_post_coord"),
                "resid_post_coord_after": after_eff.get("resid_post_coord"),
            },
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "read_only_preview": True,
            "explicit_commit_required": True,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        })
        body["workspace_revision"] = ws_rev
        if "bind" in body:
            body["bind"]["workspace_revision"] = ws_rev
        plan["selection"] = copy.deepcopy(after_eff["selection"])
        return body, plan


# --------------------------------------------------------------- workspaces
class MlpWorkspaceIsolated:
    """Isolated virtual MLP workspace (never mutates the live parent)."""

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
        self.workspace_id = workspace_id or f"mlpws-{self.control_id}"
        self.state = MlpState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> MlpEngine:
        return MlpEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": MLP_SCHEMA,
            "version": MLP_VERSION,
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
                "isolation": "isolated virtual MLP workspace: channel rules (zero/rescale/clamp/set/mean/patch), nonlinearity and formula overrides affect only authoritative candidate captures; live control/session/model/cache/interventions are never mutated",
                "stale": "candidate captures recompute the full forward fresh with no cache mixing",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
                "stages": "channel rules apply at post-hook act, gate_proj or up_proj output; nonlinearity/formula knob rules override the candidate capture knobs",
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
        raise _err("invalid_request", f"unsupported mlp preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(), control=control,
            mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["before_state"].clone()
        self.seq += 1
        entry_id = f"mlp-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = plan["after_state"].clone()
        if self.state.rules:
            self.state.rules[-1]["id"] = entry_id
        entry = {
            "id": entry_id, "kind": edit["kind"], "anchor": edit.get("anchor"),
            "label": edit["label"], "stage": edit.get("stage"),
            "target_axes": copy.deepcopy(edit.get("target_axes")),
            "source_axes": copy.deepcopy(edit.get("source_axes")),
            "edit": copy.deepcopy(edit), "virtual_override": True,
            "field": edit.get("field") or f"{edit.get('anchor')}.{edit['kind']}",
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
            raise _err("invalid_transition", "nothing to undo in isolated MLP workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": MLP_SCHEMA, "version": MLP_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": {"kind": rec.get("kind"), "field": rec.get("field"), "edit_id": eid, "restored": True},
            "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = MlpState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": MLP_SCHEMA, "version": MLP_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": changed, "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class MlpManager:
    """v1 branch-scoped isolated MLP workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, MlpWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> MlpWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown MLP workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = MlpWorkspaceIsolated(
                workspace_id=f"mlpws-v1-{key}", control_id=f"v1:{key}",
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
            eng = MlpEngine(self.s, self.m, self.tok)
            return {
                "schema": MLP_SCHEMA, "version": MLP_VERSION, "ok": True,
                "workspace": ws.summary(), "bind": eng.bind({"workspace_revision": int(ws.revision)}),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "labels": {"state": "read-only v1 branch MLP workspace state bound to returned session/cache revisions; edits are isolated and never mutate live v1 state"},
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for MLP workspace commands", reason="missing_command_id")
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
                    raise _err("command_conflict", "command_id was already used with a different MLP workspace request", status=409, reason="command_id_reused", command_id=command_id)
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
                raise _err("invalid_request", f"unknown MLP workspace command op {op!r}", reason="unknown_op")
            out["schema"] = MLP_SCHEMA
            out["version"] = MLP_VERSION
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
