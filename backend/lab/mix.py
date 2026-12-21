"""Ticket 16 · trace attention values through heads, output projection and residual.

Authoritative value-transport math runs in Python over a fresh full forward
capture of the real model (reusing :func:`lab.norms.capture_forward` with
isolated edits, selected-slot capture and full logits).  The browser only
renders backend-derived pages, never model arithmetic.

Visible chain for one selected query token / head / key / dimension and one
residual output coordinate:

    post-hook pattern mass × post-hook V (per key and d_head)
      → signed sum z (pre-hook value_mix before z-hook interventions)
      → per-head z concat slices (offsets h*d_head : (h+1)*d_head)
      → output projection o_proj (W_o @ z + optional bias counted once)
      → attn_out hook → residual update (resid_pre + attn_out = attn_add → resid_mid)
      → recomputed target-position logits.

Isolated workspace rules implement zero, mean replacement, rescale, isolate
(source key contribution) and patch at explicit target/source axes on post-hook
z or V.  Every candidate capture recomputes the full forward fresh; live
session state, weights, interventions and cache are never mutated.  V1
behaviour is unchanged unless the new mix endpoints/workspaces are used.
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
from . import scores as Scores

MIX_SCHEMA = "glassbox.v2.mix"
MIX_VERSION = 1
MIX_CAPTURE_OPS = set(Qkv.CAPTURE_OPS) | set(Scores.SCORES_CAPTURE_OPS) | {
    "value_mix", "attn_add", "resid_mid", "kv_expand_v", "v_permute",
}
MIX_ANCHORS = ("z", "v")
MIX_KINDS = ("zero", "mean", "rescale", "isolate", "patch")

_TOL = 5e-4
_RTOL = 2e-4
_PRED_ATOL = 2e-5
_PRED_RTOL = 1e-4


class MixError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> MixError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return MixError(code, message, status=status, details=d)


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
    return max(1e-6, eps * max(1.0, float(sum_abs)) * 4.0)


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
        raise _err("invalid_request", f"{field_name} must contain at least one coordinate", reason="empty_list", field=field_name)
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


def _join_dims(dims: Sequence[int], dh: int) -> str:
    if list(dims) == list(range(dh)):
        return "all d_head[0..%d]" % (dh - 1)
    return "d_head" + json.dumps(list(dims))


# ------------------------------------------------------------------ state
@dataclass
class MixState:
    """Isolated virtual value-transport edits (never mutate live state)."""

    rules: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "MixState":
        return MixState(rules=[copy.deepcopy(dict(r)) for r in self.rules])

    def is_empty(self) -> bool:
        return not self.rules

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for r in self.rules:
            k = str(r.get("kind", ""))
            counts[k] = counts.get(k, 0) + 1
        return {
            "rules": copy.deepcopy(self.rules),
            "rule_count": len(self.rules),
            "kind_counts": counts,
            "anchors": sorted({str(r.get("anchor", "z")) for r in self.rules}),
        }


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
            "slot", "slot_index", "layer", "head", "query_head", "token", "query", "row",
            "key", "key_index", "column", "col", "dim", "d_head", "out_coord", "coord",
            "vocab_id", "target_vocab", "top_n", "value_source",
        )}
    return edit_in, inspect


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
        "layer": iv.get("layer"), "slot": iv.get("slot"), "heads": iv.get("heads"),
        "positions": iv.get("positions"), "keys": iv.get("keys"), "key": iv.get("key"),
        "mode": iv.get("mode"), "factor": iv.get("factor"), "temp": iv.get("temp"),
        "value": iv.get("value"),
    }
    return {k: v for k, v in out.items() if v is not None}


# ------------------------------------------------------------------ engine
class MixEngine:
    """Authoritative value-transport inspector + isolated head/value editor."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self.qkv = Qkv.QkvEngine(session, model, tok)

    # ------------------------------------------------------------- binding
    def slots(self) -> list[dict[str, Any]]:
        return Qkv._slot_table(self.m, dict(getattr(self.m, "knobs", {}) or {}))

    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return Scores.ScoresEngine(self.s, self.m, self.tok).bind(extra)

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
                "index": i,
                "uid": uid,
                "token_id": int(t.get("id", -1)),
                "text": info.get("text") if info.get("text") is not None else info.get("piece"),
                "piece": info.get("piece"),
                "hidden": bool(t.get("hidden")),
                "position": _jnum(pos),
            })
        return out

    def _tokens_text(self, tokens: Sequence[Mapping[str, Any]], idx: int) -> Any:
        if 0 <= idx < len(tokens):
            t = tokens[idx]
            return t.get("text") if t.get("text") is not None else t.get("piece")
        return None

    # ----------------------------------------------------------- selection
    def _parse_selection(self, params: Mapping[str, Any], T: int, slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        p = dict(params or {})
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting value transport", reason="empty_context")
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
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        rep = H // Hkv
        head = _int_value(p.get("head", p.get("query_head")), "head", default=0, min_v=0, max_v=H - 1)
        kv_head = head // rep
        token = _int_value(p.get("token", p.get("query", p.get("row"))), "token", default=T - 1, min_v=0, max_v=T - 1)
        key = _int_value(p.get("key", p.get("key_index", p.get("column", p.get("col")))), "key", default=token, min_v=0, max_v=T - 1)
        dim = _int_value(p.get("dim", p.get("d_head")), "dim", default=0, min_v=0, max_v=dh - 1)
        out_coord = _int_value(p.get("out_coord", p.get("coord")), "out_coord", default=0, min_v=0, max_v=int(self.m.d) - 1)
        top_n = _int_value(p.get("top_n"), "top_n", default=6, min_v=1, max_v=64)
        value_source = str(p.get("value_source", "auto") or "auto").strip().lower()
        if value_source not in ("auto", "computed", "cache"):
            raise _err("invalid_request", f"unknown value_source {value_source!r}", reason="invalid_value_source")
        vocab_raw = p.get("vocab_id", p.get("target_vocab", p.get("logit_id")))
        vocab_id = None
        if vocab_raw is not None and str(vocab_raw).strip() != "":
            vocab_id = _int_value(vocab_raw, "vocab_id", min_v=0, max_v=int(self.m.V) - 1)
        return {
            "slot": slot, "layer": int(sl["layer"]), "occurrence": int(sl.get("occurrence", 0)),
            "head": head, "kv_head": kv_head,
            "group_query_heads": list(range(kv_head * rep, min(H, (kv_head + 1) * rep))),
            "group_size": rep, "token": token, "key": key, "dim": dim, "out_coord": out_coord,
            "top_n": top_n, "value_source": value_source, "vocab_id": vocab_id,
            "context_len": T,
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
        return slot, int(slots[slot]["layer"])

    def _parse_rule(
        self,
        edit_in: Mapping[str, Any],
        slots: Sequence[Mapping[str, Any]],
        tokens: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        T = len(tokens)
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before editing value transport", reason="empty_context")
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        rep = H // Hkv
        raw_kind = self._param(edit_in, ["kind", "action", "type", "operation"])
        if raw_kind is None:
            raise _err("invalid_request", "edit requires kind (zero, mean, rescale, isolate, patch)", reason="missing_edit_kind")
        kind_key = str(raw_kind).strip().lower().replace("-", "_").replace(" ", "_")
        kind = {
            "zero": "zero", "zero_ablation": "zero", "zero_out": "zero", "ablate": "zero",
            "mean": "mean", "mean_replacement": "mean", "mean_replace": "mean", "replace_mean": "mean",
            "rescale": "rescale", "scale": "rescale", "multiply": "rescale", "mul": "rescale",
            "isolate": "isolate", "isolate_key": "isolate", "isolate_contribution": "isolate",
            "patch": "patch", "copy": "patch", "replace": "patch", "swap": "patch",
        }.get(kind_key)
        if kind is None:
            raise _err("invalid_request", f"unknown mix edit kind {raw_kind!r}", reason="unknown_edit_kind", allowed=list(MIX_KINDS))
        raw_anchor = self._param(edit_in, ["anchor", "target_anchor", "space", "component"]) or "z"
        anchor_key = str(raw_anchor).strip().lower().replace("-", "_").replace(" ", "_")
        anchor = {
            "z": "z", "z_head": "z", "head": "z", "head_z": "z", "attn_z": "z", "output_head": "z",
            "v": "v", "value": "v", "values": "v", "kv": "v", "v_head": "v", "value_vector": "v",
        }.get(anchor_key)
        if anchor is None:
            raise _err("invalid_request", f"unknown mix edit anchor {raw_anchor!r}", reason="unknown_anchor", allowed=list(MIX_ANCHORS))
        if anchor == "v" and kind == "isolate":
            raise _err("invalid_request", "isolate selects one source key's contribution to z; use anchor 'z'", reason="isolate_requires_z_anchor", anchor=anchor, kind=kind)
        slot, layer = self._resolve_slot(edit_in, slots)
        token = _int_value(self._param(edit_in, ["token", "token_index", "row", "query"]), "token", min_v=0, max_v=T - 1)
        head = _int_value(self._param(edit_in, ["head", "query_head", "head_index"]), "head", default=0, min_v=0, max_v=H - 1)
        kv_head = head // rep
        dims_raw = edit_in.get("dims")
        dim_raw = edit_in.get("dim")
        if dim_raw is None:
            dim_raw = edit_in.get("d_head")
        explicit_dims = None
        if isinstance(dims_raw, str) and dims_raw.strip().lower() in ("", "all", "*"):
            dims_raw = None
        if isinstance(dims_raw, (list, tuple)) and len(dims_raw) == 0:
            dims_raw = None
        if dims_raw is not None:
            explicit_dims = _int_list(dims_raw, "dims", min_v=0, max_v=dh - 1)
            if dim_raw is not None:
                raise _err("invalid_request", "specify either dim or dims, not both", reason="conflicting_dim_fields")
        elif dim_raw is not None:
            explicit_dims = [_int_value(dim_raw, "dim", min_v=0, max_v=dh - 1)]
        dims = list(explicit_dims) if explicit_dims is not None else list(range(dh))
        dims_policy = "explicit" if explicit_dims is not None else "all"

        factor = None
        source_positions = None
        source_uids = None
        source_token = None
        source_token_uid = None
        source_head = None
        source_kv_head = None
        source_dims = None
        key = None
        key_uid = None

        target_axes: dict[str, Any] = {
            "anchor": anchor, "slot": slot, "layer": layer,
            "token": token, "token_uid": int(tokens[token]["uid"]),
            "query_head": head, "kv_head": kv_head,
            "d_head": list(dims), "dims_policy": dims_policy,
            "shape_kind": "[token, query_head, d_head] post-hook z" if anchor == "z" else "[token, kv_head, d_head] shared post-hook V",
        }
        source_axes: dict[str, Any] | None = None
        if kind == "rescale":
            factor = _finite_float(self._param(edit_in, ["factor", "value", "scale", "multiplier"]), "factor")
            target_axes["factor"] = factor
            source_axes = None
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
            source_axes = {
                "kind": "mean_replacement",
                "source_token_positions": list(source_positions),
                "source_token_uids": list(source_uids),
                "positions_policy": src_policy,
                "same_head_as_target": True,
                "query_head": head, "kv_head": kv_head, "d_head": list(dims),
                "formula": "target_vector = mean over source token rows of the same head vector; no probability reweighting",
            }
        elif kind == "patch":
            raw_st = self._param(edit_in, ["source_token", "source_row", "source_index", "from_token"])
            if raw_st is None:
                raise _err("invalid_request", "patch requires source_token", reason="missing_parameter", field="source_token")
            source_token = _int_value(raw_st, "source_token", min_v=0, max_v=T - 1)
            source_token_uid = int(tokens[source_token]["uid"])
            raw_sh = self._param(edit_in, ["source_head", "source_query_head", "from_head"])
            source_head = _int_value(raw_sh, "source_head", default=head, min_v=0, max_v=H - 1)
            source_kv_head = source_head // rep
            raw_sdims = self._param(edit_in, ["source_dims"])
            raw_sdim = self._param(edit_in, ["source_dim"])
            if raw_sdims is not None and raw_sdim is not None:
                raise _err("invalid_request", "specify either source_dim or source_dims, not both", reason="conflicting_dim_fields")
            if raw_sdims is not None:
                source_dims = _int_list(raw_sdims, "source_dims", min_v=0, max_v=dh - 1)
                if len(source_dims) != len(dims):
                    raise _err(
                        "invalid_request", f"source_dims length {len(source_dims)} must equal target dims length {len(dims)}",
                        reason="source_dim_length_mismatch", source_dims=source_dims, target_dims=dims,
                    )
            elif raw_sdim is not None:
                if len(dims) != 1:
                    raise _err("invalid_request", "source_dim requires exactly one target dim", reason="source_dim_requires_single_target_dim", target_dims=dims)
                source_dims = [_int_value(raw_sdim, "source_dim", min_v=0, max_v=dh - 1)]
            else:
                source_dims = list(dims)
            source_axes = {
                "kind": "patch_copy",
                "source_token": source_token, "source_token_uid": source_token_uid,
                "source_query_head": source_head, "source_kv_head": source_kv_head,
                "source_d_head": list(source_dims), "target_d_head": list(dims),
                "mapping": "target[token, head, dims[i]] = source[source_token, source_head, source_dims[i]]",
            }
        elif kind == "isolate":
            raw_key = self._param(edit_in, ["key", "source_key", "key_token", "source_token", "from_token"])
            if raw_key is None:
                raise _err("invalid_request", "isolate requires a source key token (key)", reason="missing_parameter", field="key")
            key = _int_value(raw_key, "key", min_v=0, max_v=T - 1)
            key_uid = int(tokens[key]["uid"])
            source_axes = {
                "kind": "isolate_key_contribution",
                "source_key_token": key, "source_key_uid": key_uid,
                "source_kv_head": kv_head, "d_head": list(dims),
                "formula": "z_iso[target,head,d] = pattern_post_hook[head,target,key] * V_post_hook[key,kv_head,d]",
                "drops": "all other key contributions in the selected target token/head vector",
            }
        elif kind == "zero":
            source_axes = None
        else:  # pragma: no cover
            raise _err("invalid_request", f"unsupported mix edit kind {kind!r}", reason="unknown_edit_kind")

        dim_txt = _join_dims(dims, dh)
        if anchor == "z":
            tgt = f"z[L{layer}/slot{slot}, token#{token}, head {head}, {dim_txt}]"
            stage = "post-hook z (after session head interventions, before z.reshape / o_proj)"
        else:
            tgt = f"V[L{layer}/slot{slot}, token#{token}, kv_head {kv_head}, {dim_txt}]"
            stage = "post-hook V (shared by query group " + str(list(range(kv_head * rep, min(H, (kv_head + 1) * rep)))) + "; affects attention value_mix and cache write)"
        if kind == "zero":
            label = f"zero {tgt}"
            desc = f"sets the target vector coordinates of {tgt} to 0 at the {stage}"
        elif kind == "rescale":
            label = f"rescale {tgt} × {factor:g}"
            desc = f"multiplies the target vector coordinates of {tgt} by factor {factor:g} at the {stage}"
        elif kind == "mean":
            label = f"mean-replace {tgt} from tokens {source_positions if len(source_positions) <= 8 else str(source_positions[:8]) + '…'}"
            desc = f"replaces {tgt} with the mean over source token positions {source_positions} of the same {anchor} head vector at the {stage}"
        elif kind == "patch":
            label = f"patch {tgt} ← token#{source_token} head {source_head} {_join_dims(source_dims, dh)}"
            desc = f"copies source axes token #{source_token}, query head {source_head} (kv_head {source_kv_head}), dims {source_dims} into {tgt} at the {stage}"
        else:
            label = f"isolate {tgt} to source key #{key}"
            desc = f"replaces {tgt} with only the source key #{key} contribution pattern*V at the {stage}"
        return {
            "kind": kind, "anchor": anchor, "slot": slot, "layer": layer,
            "token": token, "token_uid": int(tokens[token]["uid"]),
            "head": head, "kv_head": kv_head,
            "dims": list(dims), "dims_policy": dims_policy,
            "factor": factor,
            "source_positions": list(source_positions) if source_positions is not None else None,
            "source_uids": list(source_uids) if source_uids is not None else None,
            "source_token": source_token, "source_token_uid": source_token_uid,
            "source_head": source_head, "source_kv_head": source_kv_head,
            "source_dims": list(source_dims) if source_dims is not None else None,
            "key": key, "key_uid": key_uid,
            "target_axes": target_axes, "source_axes": source_axes,
            "stage": stage, "label": label, "description": desc,
        }

    def _resolve_rules(
        self,
        rules: Sequence[Mapping[str, Any]],
        tokens: Sequence[Mapping[str, Any]],
        slots: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        T = len(tokens)
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        rep = H // Hkv
        uid_to_idx = {int(t["uid"]): int(t["index"]) for t in tokens}
        resolved: list[dict[str, Any]] = []
        warnings: list[str] = []
        for idx, raw in enumerate(rules):
            rule = copy.deepcopy(dict(raw))
            active = True
            reason: str | None = None
            target_token: int | None = None
            source_positions: list[int] | None = None
            source_token_idx: int | None = None
            source_head_eff: int | None = None
            key_idx: int | None = None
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
            head = int(rule.get("head", 0))
            anchor = str(rule.get("anchor", "z"))
            if active and not (0 <= head < H):
                active, reason = False, "head_out_of_range"
            kv_head = int(rule.get("kv_head", head // rep)) if Hkv else 0
            if active and anchor == "v" and not (0 <= kv_head < Hkv):
                active, reason = False, "kv_head_out_of_range"
            dims_raw = rule.get("dims")
            if dims_raw is None and rule.get("dim") is not None:
                dims_raw = [rule.get("dim")]
            if dims_raw is None:
                dims = list(range(dh))
            elif isinstance(dims_raw, (list, tuple)):
                dims = [int(x) for x in dims_raw]
            else:
                dims = [int(dims_raw)]
            if active and (not dims or any(d < 0 or d >= dh for d in dims)):
                active, reason = False, "dims_out_of_range"
            kind = str(rule.get("kind", ""))
            if active and kind == "mean":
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
            elif active and kind == "patch":
                if rule.get("source_token_uid") is not None:
                    source_token_idx = uid_to_idx.get(int(rule["source_token_uid"]))
                    if source_token_idx is None:
                        active, reason = False, "source_token_uid_missing"
                else:
                    st = int(rule.get("source_token", -1))
                    source_token_idx = st if 0 <= st < T else None
                    if source_token_idx is None:
                        active, reason = False, "source_token_out_of_range"
                sh = int(rule.get("source_head", head))
                if active and not (0 <= sh < H):
                    active, reason = False, "source_head_out_of_range"
                source_head_eff = (sh // rep) if anchor == "v" else sh
                if active and anchor == "v" and not (0 <= int(source_head_eff) < Hkv):
                    active, reason = False, "source_head_out_of_range"
                sd = rule.get("source_dims") or dims
                if active and (not isinstance(sd, (list, tuple)) or len(sd) != len(dims) or any(int(x) < 0 or int(x) >= dh for x in sd)):
                    active, reason = False, "source_dims_out_of_range"
            elif active and kind == "isolate":
                if rule.get("key_uid") is not None:
                    key_idx = uid_to_idx.get(int(rule["key_uid"]))
                    if key_idx is None:
                        active, reason = False, "source_key_uid_missing"
                else:
                    ki = int(rule.get("key", -1))
                    key_idx = ki if 0 <= ki < T else None
                    if key_idx is None:
                        active, reason = False, "source_key_out_of_range"
            if active and kind == "rescale" and rule.get("factor") is None:
                active, reason = False, "missing_factor"
            if active and kind not in MIX_KINDS:
                active, reason = False, "unknown_edit_kind"
            if not active:
                warnings.append(f"Workspace rule #{idx} ({rule.get('label') or rule.get('kind')}) is inactive: {reason}.")
            head_eff = kv_head if anchor == "v" else head
            resolved.append({
                "index": idx, "rule": rule, "active": active, "reason": reason,
                "target_token": target_token, "head_eff": head_eff, "kv_head_eff": kv_head,
                "dims": dims, "dims_idx": torch.tensor(dims, dtype=torch.long) if active else None,
                "source_positions": source_positions, "source_positions_idx": torch.tensor(source_positions, dtype=torch.long) if active and source_positions is not None else None,
                "source_token_idx": source_token_idx, "source_head_eff": source_head_eff,
                "source_dims": [int(x) for x in (rule.get("source_dims") or dims)] if kind == "patch" else None,
                "source_dims_idx": torch.tensor([int(x) for x in (rule.get("source_dims") or dims)], dtype=torch.long) if active and kind == "patch" else None,
                "key_idx": key_idx,
            })
        return resolved, warnings

    def _make_edit_hook(self, resolved: Sequence[Mapping[str, Any]], edit_ctx: dict[str, Any]):
        applied: list[dict[str, Any]] = []

        def hook(info: Mapping[str, Any], tensor: torch.Tensor) -> torch.Tensor:
            if str(info.get("timing") or "") != "after":
                return tensor
            op = str(info.get("operation") or "")
            if op not in ("z", "v"):
                return tensor
            slot = int(info.get("slot", -1))
            out = tensor
            mutated = False
            for rr in resolved:
                if not rr.get("active") or int(rr["rule"].get("slot", -1)) != slot or str(rr["rule"].get("anchor", "z")) != op:
                    continue
                rule = rr["rule"]
                kind = str(rule.get("kind"))
                token = int(rr["target_token"])
                head_eff = int(rr["head_eff"])
                dims_idx = rr["dims_idx"]
                dims = list(rr["dims"])
                if not mutated:
                    out = tensor.clone()
                    mutated = True
                # out shape [B, T, H_or_Hkv, dh]
                if kind == "zero":
                    blk = out[:, token, head_eff, :]
                    blk[:, dims_idx] = 0.0
                elif kind == "rescale":
                    blk = out[:, token, head_eff, :]
                    blk[:, dims_idx] = blk.index_select(1, dims_idx) * float(rule["factor"])
                elif kind == "mean":
                    src_idx = rr["source_positions_idx"]
                    vals = out[:, :, head_eff, :].index_select(1, src_idx).index_select(2, dims_idx).mean(dim=1)
                    blk = out[:, token, head_eff, :]
                    blk[:, dims_idx] = vals
                elif kind == "patch":
                    src_t = int(rr["source_token_idx"])
                    src_h = int(rr["source_head_eff"])
                    src_dims_idx = rr["source_dims_idx"]
                    vals = out[:, src_t, src_h, :].index_select(1, src_dims_idx).clone()
                    blk = out[:, token, head_eff, :]
                    blk[:, dims_idx] = vals
                elif kind == "isolate":
                    if op != "z":
                        continue
                    tens = edit_ctx.get("tensors") or {}
                    pat = tens.get(("pattern", slot))
                    vv = tens.get(("v", slot))
                    if not isinstance(pat, torch.Tensor) or not isinstance(vv, torch.Tensor):
                        continue
                    key_idx = int(rr["key_idx"])
                    p = pat[int(head_eff), token, key_idx].detach().to(device=out.device, dtype=out.dtype)
                    v_vec = vv[key_idx, int(rr["kv_head_eff"]), :].detach().to(device=out.device, dtype=out.dtype).index_select(0, dims_idx.to(vv.device)).to(out.device)
                    val = (p * v_vec).unsqueeze(0).expand(out.shape[0], -1)
                    blk = out[:, token, head_eff, :]
                    blk[:, dims_idx] = val
                else:
                    continue
                applied.append({
                    "rule_index": int(rr["index"]), "kind": kind, "anchor": op,
                    "slot": slot, "layer": int(rule.get("layer", -1)), "token": token,
                    "head": int(head_eff), "query_head": int(rule.get("head", head_eff)),
                    "kv_head": int(rr["kv_head_eff"]), "dims": dims,
                })
            return out

        return hook, applied

    def _rule_meta(self, resolved: Sequence[Mapping[str, Any]], applied: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        counts: dict[int, int] = {}
        for a in applied:
            counts[int(a["rule_index"])] = counts.get(int(a["rule_index"]), 0) + 1
        out: list[dict[str, Any]] = []
        for rr in resolved:
            rule = copy.deepcopy(dict(rr["rule"]))
            rule.update({
                "workspace_rule_index": int(rr["index"]),
                "source": "workspace_rule",
                "active": bool(rr["active"]),
                "inactive_reason": rr["reason"],
                "applied_count": int(counts.get(int(rr["index"]), 0)),
                "applied_to_tensor": bool(str(rule.get("anchor", "z")) == "z" and counts.get(int(rr["index"]), 0) > 0),
            })
            out.append(rule)
        return out

    def _capture(
        self,
        state: MixState,
        *,
        slot: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        s, m = self.s, self.m
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting value transport", reason="empty_context")
        tokens = self._token_rows()
        slots = self.slots()
        resolved, warnings = self._resolve_rules(state.rules, tokens, slots)
        isolate_slots = {
            int(rr["rule"].get("slot", -1)) for rr in resolved
            if rr.get("active") and str(rr["rule"].get("kind")) == "isolate"
        }
        capture_slots = {int(slot), -1} | isolate_slots
        edit_ctx: dict[str, Any] = {"tensors": {}}
        hook, applied = self._make_edit_hook(resolved, edit_ctx)
        try:
            cap = Norm.capture_forward(
                s, m,
                capture_ops=MIX_CAPTURE_OPS,
                capture_slots=capture_slots,
                edit_hook=hook,
                logits_mode="all",
                edit_context=edit_ctx,
            )
        except Norm.NormError as exc:
            raise MixError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        meta = {
            "tokens": tokens,
            "slots": slots,
            "resolved_rules": resolved,
            "rule_meta": self._rule_meta(resolved, applied),
            "applied_log": list(applied),
            "warnings": warnings,
            "live_ivs": [copy.deepcopy(dict(iv)) for iv in list(getattr(s, "interventions", []) or [])],
        }
        return cap, meta

    # ---------------------------------------------------------- extraction
    def _extract(self, cap: Mapping[str, Any], sel: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        slot = int(sel["slot"])
        T = int(sel["context_len"])
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        d = int(self.m.d)
        tensors = cap.get("tensors") or {}
        pattern = _tensor2d(tensors.get(("pattern", slot)), "pattern", (H, T, T)).double()
        softmax_raw = tensors.get(("softmax", slot))
        softmax = _tensor2d(softmax_raw, "softmax", (H, T, T)).double() if softmax_raw is not None else None
        v = _tensor2d(tensors.get(("v", slot)), "v", (T, Hkv, dh)).double()
        value_mix = _tensor2d(tensors.get(("value_mix", slot)), "value_mix", (T, H, dh)).double()
        z = _tensor2d(tensors.get(("z", slot)), "z", (T, H, dh)).double()
        o_proj = _tensor2d(tensors.get(("o_proj", slot)), "o_proj", (T, d)).double()
        attn_out = _tensor2d(tensors.get(("attn_out", slot)), "attn_out", (T, d)).double()
        resid_pre = _tensor2d(tensors.get(("resid_pre", slot)), "resid_pre", (T, d)).double()
        attn_add = _tensor2d(tensors.get(("attn_add", slot)), "attn_add", (T, d)).double()
        resid_mid = _tensor2d(tensors.get(("resid_mid", slot)), "resid_mid", (T, d)).double()
        out = {
            "pattern": pattern, "v": v, "value_mix": value_mix, "z": z,
            "o_proj": o_proj, "attn_out": attn_out, "resid_pre": resid_pre,
            "attn_add": attn_add, "resid_mid": resid_mid,
        }
        if softmax is not None:
            out["softmax"] = softmax
        return out

    def _cache_source_meta(
        self,
        cache_table: Mapping[str, Any],
        slot: int,
        key_idx: int,
        kv_head: int,
        dim: int,
        which: str,
        v_vec: torch.Tensor,
    ) -> dict[str, Any]:
        src = self.qkv._cache_source_for_token(
            cache_table, slot, int(key_idx), int(kv_head), int(dim), which,
            float(v_vec[dim].item()), v_vec,
        )
        # Keep per-key rows compact; full vector remains available in selected key/head mapping.
        compact = {k: v for k, v in src.items() if k != "cache_vector"}
        return compact

    def _waterfall_keys(
        self,
        keys: Sequence[Mapping[str, Any]],
        contributions: Sequence[float],
        selected_key: int,
        total_pre: float,
        total_post: float,
        top_n: int,
    ) -> dict[str, Any]:
        items = []
        for k, c in zip(keys, contributions):
            items.append({
                "kind": "key", "key": int(k["key"]), "token_index": int(k["key"]),
                "token_text": k.get("token_text"),
                "mass": k.get("post_hook_mass"),
                "softmax": k.get("softmax_probability"),
                "contribution": _jnum(float(c)),
                "abs_contribution": _jnum(abs(float(c))),
            })
        order = sorted(range(len(items)), key=lambda i: (-abs(float(contributions[i])), int(items[i]["key"])))
        shown_idx = order[: max(1, int(top_n))]
        if int(selected_key) not in shown_idx:
            cand = next((i for i in order if int(items[i]["key"]) == int(selected_key)), None)
            if cand is not None:
                shown_idx = shown_idx[:-1] + [cand] if shown_idx else [cand]
        shown_set = set(shown_idx)
        shown = [items[i] for i in shown_idx]
        omitted = [items[i] for i in order if i not in shown_set]
        omitted_sum = float(sum(float(x["contribution"]) for x in omitted))
        remainder = {
            "kind": "remainder", "label": "other keys (remainder bucket)", "count": len(omitted),
            "keys": [int(x["key"]) for x in omitted[:16]],
            "keys_truncated": max(0, len(omitted) - 16),
            "contribution": _jnum(omitted_sum), "abs_contribution": _jnum(abs(omitted_sum)),
        }
        shown_sum = float(sum(float(x["contribution"]) for x in shown))
        derived = shown_sum + omitted_sum
        return {
            "basis": "z_post_value_mix[token, head, dim] = Σ_key pattern_post_hook[head, token, key] * V_post_hook[key, kv_head, dim]",
            "items": shown,
            "remainder": remainder,
            "shown_count": len(shown),
            "total_count": len(items),
            "shown_contribution_sum": _jnum(shown_sum),
            "remainder_contribution_sum": _jnum(omitted_sum),
            "derived_total": _jnum(derived),
            "actual_pre_hook": _jnum(total_pre),
            "actual_post_hook": _jnum(total_post),
            "residual_rounding_pre_hook": _jnum(float(total_pre) - derived),
            "z_hook_intervention_effect": _jnum(float(total_post) - float(total_pre)),
            "sum_with_remainder_matches_pre_hook": bool(_pred_close(float(total_pre), derived)),
            "labels": {
                "shown": "top keys by |signed contribution| at the selected dimension; selected key is always shown",
                "remainder": "all omitted key contributions aggregated into one explicit remainder bucket",
                "hook": "actual_post_hook minus actual_pre_hook is the measured post-hook z intervention effect",
            },
        }

    def _target_logits(self, cap: Mapping[str, Any], token: int, params: Mapping[str, Any]) -> dict[str, Any]:
        out = cap.get("out")
        logits_t = getattr(out, "logits", None) if out is not None else None
        if logits_t is None:
            return {"available": False, "reason": "logits_not_captured", "position": int(token), "labels": {"logits": "target logits unavailable"}}
        if logits_t.dim() == 3:
            row = logits_t[0, int(token)].detach().to("cpu").double()
        elif logits_t.dim() == 2:
            row = logits_t[0].detach().to("cpu").double()
        else:
            row = logits_t.reshape(-1, int(self.m.V))[int(token)].detach().to("cpu").double()
        probs = torch.softmax(row, -1)
        k = min(5, int(row.numel()))
        tv, ti = torch.topk(row, k)
        pv = probs[ti]
        def item(idx: int) -> dict[str, Any]:
            return {
                "id": int(idx),
                "text": self.tok.text(int(idx)) if hasattr(self.tok, "text") else None,
                "logit": _jnum(float(row[int(idx)].item())),
                "prob": _jnum(float(probs[int(idx)].item())),
            }
        arg_idx = int(ti[0].item())
        top = [
            {"rank": i + 1, "id": int(i), "text": self.tok.text(int(i)) if hasattr(self.tok, "text") else None, "logit": _jnum(float(v.item())), "prob": _jnum(float(p.item()))}
            for i, (v, p) in enumerate(zip(tv, pv))
        ]
        selected_id = None
        try:
            if params.get("vocab_id") is not None:
                selected_id = int(params["vocab_id"])
            elif params.get("target_vocab") is not None:
                selected_id = int(params["target_vocab"])
            elif params.get("logit_id") is not None:
                selected_id = int(params["logit_id"])
        except Exception:
            selected_id = None
        if selected_id is not None and not (0 <= selected_id < int(self.m.V)):
            selected_id = None
        selected = None
        if selected_id is not None:
            lv = float(row[selected_id].item())
            pv_s = float(probs[selected_id].item())
            rank = int((row > row[selected_id]).sum().item()) + 1
            selected = {
                "id": selected_id,
                "text": self.tok.text(selected_id) if hasattr(self.tok, "text") else None,
                "logit": _jnum(lv), "prob": _jnum(pv_s), "rank": rank,
            }
        return {
            "available": True,
            "position": int(token),
            "position_policy": "logits at the selected query token position after the full authoritative forward pass; derived top-k/probs from captured logits",
            "source": "authoritative_python_forward",
            "argmax": {"id": arg_idx, "text": self.tok.text(arg_idx) if hasattr(self.tok, "text") else None, "logit": _jnum(float(row[arg_idx].item())), "prob": _jnum(float(probs[arg_idx].item()))},
            "top": top,
            "selected": selected,
            "labels": {"authoritative": "captured model logits at the target position recomputed with live interventions and isolated workspace rules", "derived": "top-k ordering and probabilities derived from captured logits"},
        }

    def _logits_compare(self, before_cap: Mapping[str, Any], after_cap: Mapping[str, Any], token: int, vocab_id: int | None) -> dict[str, Any]:
        def row_of(cap: Mapping[str, Any]) -> torch.Tensor | None:
            out = cap.get("out")
            lt = getattr(out, "logits", None) if out is not None else None
            if lt is None:
                return None
            if lt.dim() == 3:
                return lt[0, int(token)].detach().to("cpu").double()
            if lt.dim() == 2:
                return lt[0].detach().to("cpu").double()
            return lt.reshape(-1, int(self.m.V))[int(token)].detach().to("cpu").double()
        r0 = row_of(before_cap)
        r1 = row_of(after_cap)
        if r0 is None or r1 is None or r0.numel() != r1.numel():
            return {"available": False, "reason": "logits_unavailable"}
        delta = r1 - r0
        p0 = torch.softmax(r0, -1)
        p1 = torch.softmax(r1, -1)
        arg0 = int(torch.argmax(r0).item())
        arg1 = int(torch.argmax(r1).item())
        vid = int(vocab_id) if vocab_id is not None else arg0
        if not (0 <= vid < int(r0.numel())):
            vid = arg0
        logp0 = torch.log_softmax(r0, -1)
        logp1 = torch.log_softmax(r1, -1)
        kl = float((p0 * (logp0 - logp1)).sum().item())
        sel0 = float(r0[vid].item())
        sel1 = float(r1[vid].item())
        return {
            "available": True,
            "position": int(token),
            "vocab_id": vid,
            "vocab_text": self.tok.text(vid) if hasattr(self.tok, "text") else None,
            "before_logit": _jnum(sel0), "after_logit": _jnum(sel1), "delta_logit": _jnum(sel1 - sel0),
            "before_prob": _jnum(float(p0[vid].item())), "after_prob": _jnum(float(p1[vid].item())), "delta_prob": _jnum(float(p1[vid].item()) - float(p0[vid].item())),
            "argmax_before": {"id": arg0, "text": self.tok.text(arg0) if hasattr(self.tok, "text") else None, "logit": _jnum(float(r0[arg0].item())), "prob": _jnum(float(p0[arg0].item()))},
            "argmax_after": {"id": arg1, "text": self.tok.text(arg1) if hasattr(self.tok, "text") else None, "logit": _jnum(float(r1[arg1].item())), "prob": _jnum(float(p1[arg1].item()))},
            "argmax_changed": bool(arg0 != arg1),
            "max_abs_logit_delta": _jnum(float(delta.abs().max().item())),
            "mean_abs_logit_delta": _jnum(float(delta.abs().mean().item())),
            "kl_before_to_after": _jnum(kl),
            "labels": {"measured": "before/after logits captured from authoritative Python forwards at the token position; deltas and KL are derived in float64"},
        }

    # --------------------------------------------------------- effect summary
    def _effect_summary(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        slot = int(sel["slot"])
        T = int(sel["context_len"])
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        row, head, kv_head = int(sel["token"]), int(sel["head"]), int(sel["kv_head"])
        key, dim, out_coord = int(sel["key"]), int(sel["dim"]), int(sel["out_coord"])
        tensors = cap.get("tensors") or {}
        pattern = _tensor2d(tensors.get(("pattern", slot)), "pattern", (H, T, T)).double()
        softmax_raw = tensors.get(("softmax", slot))
        softmax = _tensor2d(softmax_raw, "softmax", (H, T, T)).double() if softmax_raw is not None else None
        v = _tensor2d(tensors.get(("v", slot)), "v", (T, Hkv, dh)).double()
        value_mix = _tensor2d(tensors.get(("value_mix", slot)), "value_mix", (T, H, dh)).double()
        z = _tensor2d(tensors.get(("z", slot)), "z", (T, H, dh)).double()
        o_proj = _tensor2d(tensors.get(("o_proj", slot)), "o_proj", (T, int(self.m.d))).double()
        attn_out = _tensor2d(tensors.get(("attn_out", slot)), "attn_out", (T, int(self.m.d))).double()
        resid_pre = _tensor2d(tensors.get(("resid_pre", slot)), "resid_pre", (T, int(self.m.d))).double()
        attn_add = _tensor2d(tensors.get(("attn_add", slot)), "attn_add", (T, int(self.m.d))).double()
        resid_mid = _tensor2d(tensors.get(("resid_mid", slot)), "resid_mid", (T, int(self.m.d))).double()
        pattern_row = pattern[head, row, :]
        contrib = pattern_row * v[:, kv_head, dim]
        derived_sum = float(contrib.sum().item())
        mass_total = float(pattern_row.sum().item())
        softmax_total = float(softmax[head, row, :].sum().item()) if softmax is not None else None
        z_pre = float(value_mix[row, head, dim].item())
        z_post = float(z[row, head, dim].item())
        selected_contrib = float(contrib[key].item())
        mass_key = float(pattern_row[key].item())
        v_key_dim = float(v[key, kv_head, dim].item())
        sum_abs = float((pattern_row.abs() * v[:, kv_head, dim].abs()).sum().item())
        tol = _float_tol(sum_abs)
        logits = self._target_logits(cap, row, params)
        return {
            "selection": {
                "slot": slot, "layer": int(sel["layer"]), "head": head, "kv_head": kv_head,
                "token": row, "key": key, "dim": dim, "out_coord": out_coord,
            },
            "z": {
                "pre_hook": _jnum(z_pre),
                "post_hook": _jnum(z_post),
                "derived_from_pattern_v": _jnum(derived_sum),
                "hook_effect": _jnum(z_post - z_pre),
                "residual_rounding": _jnum(z_pre - derived_sum),
                "tolerance": tol,
                "matches_pre_hook": bool(abs(z_pre - derived_sum) <= tol),
                "pre_hook_exact": _exact(z_pre),
                "post_hook_exact": _exact(z_post),
            },
            "selected_contribution": {
                "key": key,
                "token": copy.deepcopy(meta["tokens"][key]) if key < len(meta["tokens"]) else None,
                "post_hook_mass": _jnum(mass_key),
                "v_at_dim": _jnum(v_key_dim),
                "signed_contribution": _jnum(selected_contrib),
                "formula": "post_hook_mass * V[key, kv_head, dim]",
            },
            "mass_totals": {
                "post_hook_total_mass": _jnum(mass_total),
                "softmax_total": _jnum(softmax_total) if softmax_total is not None else None,
                "post_hook_mass_is_normalized": bool(abs(mass_total - 1.0) <= 1e-6),
                "mass_differs_from_probability_total": bool(softmax_total is not None and abs(mass_total - softmax_total) > 1e-6),
                "note": "post-hook pattern mass feeds z directly and may differ from probability totals after force/pattern edits",
            },
            "output_projection": {
                "o_proj_coord": _jnum(float(o_proj[row, out_coord].item())),
                "attn_out_coord": _jnum(float(attn_out[row, out_coord].item())),
                "attn_out_hook_effect": _jnum(float(attn_out[row, out_coord].item()) - float(o_proj[row, out_coord].item())),
            },
            "residual_update": {
                "resid_pre_coord": _jnum(float(resid_pre[row, out_coord].item())),
                "attn_add_coord": _jnum(float(attn_add[row, out_coord].item())),
                "resid_mid_coord": _jnum(float(resid_mid[row, out_coord].item())),
                "derived_pre_plus_attn_out": _jnum(float(resid_pre[row, out_coord].item()) + float(attn_out[row, out_coord].item())),
                "resid_mid_hook_effect": _jnum(float(resid_mid[row, out_coord].item()) - float(attn_add[row, out_coord].item())),
            },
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
            "z_pre_hook": _delta_field(get(before_eff, ("z", "pre_hook")), get(after_eff, ("z", "pre_hook"))),
            "z_post_hook": _delta_field(get(before_eff, ("z", "post_hook")), get(after_eff, ("z", "post_hook"))),
            "z_hook_effect": _delta_field(get(before_eff, ("z", "hook_effect")), get(after_eff, ("z", "hook_effect"))),
            "selected_key_contribution": _delta_field(get(before_eff, ("selected_contribution", "signed_contribution")), get(after_eff, ("selected_contribution", "signed_contribution"))),
            "selected_key_mass": _delta_field(get(before_eff, ("selected_contribution", "post_hook_mass")), get(after_eff, ("selected_contribution", "post_hook_mass"))),
            "post_hook_total_mass": _delta_field(get(before_eff, ("mass_totals", "post_hook_total_mass")), get(after_eff, ("mass_totals", "post_hook_total_mass"))),
            "o_proj_coord": _delta_field(get(before_eff, ("output_projection", "o_proj_coord")), get(after_eff, ("output_projection", "o_proj_coord"))),
            "attn_out_coord": _delta_field(get(before_eff, ("output_projection", "attn_out_coord")), get(after_eff, ("output_projection", "attn_out_coord"))),
            "attn_out_hook_effect": _delta_field(get(before_eff, ("output_projection", "attn_out_hook_effect")), get(after_eff, ("output_projection", "attn_out_hook_effect"))),
            "resid_mid_coord": _delta_field(get(before_eff, ("residual_update", "resid_mid_coord")), get(after_eff, ("residual_update", "resid_mid_coord"))),
            "resid_mid_hook_effect": _delta_field(get(before_eff, ("residual_update", "resid_mid_hook_effect")), get(after_eff, ("residual_update", "resid_mid_hook_effect"))),
            "target_logit_selected": _delta_field(get(before_eff, ("target_logits", "selected", "logit")), get(after_eff, ("target_logits", "selected", "logit"))),
            "target_prob_selected": _delta_field(get(before_eff, ("target_logits", "selected", "prob")), get(after_eff, ("target_logits", "selected", "prob"))),
            "target_argmax_changed": {
                "before": get(before_eff, ("target_logits", "argmax", "id")),
                "after": get(after_eff, ("target_logits", "argmax", "id")),
                "changed": get(before_eff, ("target_logits", "argmax", "id")) != get(after_eff, ("target_logits", "argmax", "id")),
            },
        }

    # --------------------------------------------------------- inspect body
    def _inspect_body(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        state: MixState,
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
        head, kv_head, rep = int(sel["head"]), int(sel["kv_head"]), int(sel["group_size"])
        row, key, dim, out_coord = int(sel["token"]), int(sel["key"]), int(sel["dim"]), int(sel["out_coord"])
        H, Hkv, dh, d = int(m.H), int(m.Hkv), int(m.dh), int(m.d)
        T = int(sel["context_len"])
        top_n = int(sel["top_n"])
        tokens = meta["tokens"]
        warnings = list(meta.get("warnings") or [])
        tens = self._extract(cap, sel)
        pattern, v, z, value_mix = tens["pattern"], tens["v"], tens["z"], tens["value_mix"]
        softmax = tens.get("softmax")
        o_proj, attn_out = tens["o_proj"], tens["attn_out"]
        resid_pre, attn_add, resid_mid = tens["resid_pre"], tens["attn_add"], tens["resid_mid"]

        pattern_row = pattern[head, row, :]
        if softmax is not None:
            softmax_row = softmax[head, row, :]
        else:
            softmax_row = None
        v_group = v[:, kv_head, :]  # [T, dh]
        contrib_matrix = pattern_row[:, None] * v_group  # [T, dh]
        contrib_dim = contrib_matrix[:, dim]
        mass_total = float(pattern_row.sum().item())
        softmax_total = float(softmax_row.sum().item()) if softmax_row is not None else None
        derived_z = float(contrib_dim.sum().item())
        z_pre = float(value_mix[row, head, dim].item())
        z_post = float(z[row, head, dim].item())
        sum_abs = float((pattern_row.abs() * v_group[:, dim].abs()).sum().item())
        z_tol = _float_tol(sum_abs)
        z_vec_derived = contrib_matrix.sum(dim=0)  # [dh]
        z_vec_actual = value_mix[row, head, :]
        z_vec_err = float((z_vec_derived - z_vec_actual).abs().max().item())
        z_vec_tol = _float_tol(float((pattern_row.abs()[:, None] * v_group.abs()).sum().item()))

        # Qkv head mapping (reused) and cache table for key sources.
        qkv_sel = {
            "projection": "o_proj",
            "slot": slot, "layer": layer, "occurrence": occ, "token": row, "head": head,
            "kv_head": kv_head, "dim": dim, "value_source": str(sel["value_source"]),
            "out_coord": out_coord, "in_coord": 0, "term_offset": 0, "term_limit": 24,
            "vector_offset": 0, "vector_limit": 16,
        }
        head_map = self.qkv._head_mapping_block(cap, qkv_sel)
        cache_table = head_map.get("cache") or {}
        cache_version = int(cache_table.get("cache_version", 0))
        selected_cache_full = self.qkv._cache_source_for_token(
            cache_table, slot, key, kv_head, dim, "v",
            float(v_group[key, dim].item()), v_group[key],
        )
        key_rows: list[dict[str, Any]] = []
        for k in range(T):
            tok_k = tokens[k] if k < len(tokens) else {"index": k}
            csrc = self._cache_source_meta(
                cache_table, slot, k, kv_head, dim, "v", v_group[k],
            )
            contribution_vec = contrib_matrix[k]
            key_rows.append({
                "key": k,
                "token_index": k,
                "token_uid": tok_k.get("uid"),
                "token_id": tok_k.get("token_id"),
                "token_text": tok_k.get("text"),
                "position": tok_k.get("position"),
                "hidden": bool(tok_k.get("hidden")),
                "post_hook_mass": _jnum(float(pattern_row[k].item())),
                "softmax_probability": _jnum(float(softmax_row[k].item())) if softmax_row is not None else None,
                "probability_kind": "post-hook pattern mass (used directly by z; may differ from softmax probability totals)",
                "v_selected_dim": _jnum(float(v_group[k, dim].item())),
                "v_vector": [_jnum(float(x)) for x in v_group[k].tolist()],
                "signed_contribution": _jnum(float(contrib_dim[k].item())),
                "contribution_vector": [_jnum(float(x)) for x in contribution_vec.tolist()],
                "cache_source": csrc,
            })
        selected_key_row = copy.deepcopy(key_rows[key]) if 0 <= key < len(key_rows) else None
        if selected_key_row is not None:
            selected_key_row["cache_source_full"] = copy.deepcopy(selected_cache_full)
            selected_key_row["cache_source_full"]["cache_vector"] = [_jnum(float(x)) for x in v_group[key].tolist()]
        selected_contrib = float(contrib_dim[key].item())
        mass_key = float(pattern_row[key].item())

        # Selected key ordered signed contributions across dimensions.
        selected_key_detail = {
            "key": key,
            "token": copy.deepcopy(tokens[key]) if key < len(tokens) else None,
            "probability": {
                "post_hook_mass": _jnum(mass_key),
                "softmax_probability": _jnum(float(softmax_row[key].item())) if softmax_row is not None else None,
                "forced_or_edited_mass_note": "z multiplies the post-hook pattern mass; it can differ from pre-hook softmax probability and need not sum to 1",
            },
            "signed_result": {
                "at_dim": dim,
                "v": _jnum(float(v_group[key, dim].item())),
                "v_times_mass": _jnum(selected_contrib),
                "contribution_vector": [_jnum(float(x)) for x in contrib_matrix[key].tolist()],
            },
            "cache_source": copy.deepcopy(selected_key_row.get("cache_source_full")) if selected_key_row else None,
            "dimension_terms": [
                {"dim": dd, "v": _jnum(float(v_group[key, dd].item())), "mass": _jnum(mass_key), "contribution": _jnum(float(contrib_matrix[key, dd].item()))}
                for dd in range(dh)
            ],
        }

        # Z signed sum + waterfall.
        key_waterfall = self._waterfall_keys(key_rows, [float(x) for x in contrib_dim.tolist()], key, z_pre, z_post, top_n)
        live_matching: list[dict[str, Any]] = []
        live_heads_matching: list[dict[str, Any]] = []
        for iv in meta.get("live_ivs") or []:
            if not iv.get("enabled", True):
                continue
            if not _iv_matches_slot_layer(iv, slot, layer):
                continue
            t = str(iv.get("type", ""))
            if t == "head":
                hs = _iv_heads(iv, H)
                if head in hs:
                    desc = _iv_summary(iv, "live_session")
                    desc["heads_matching"] = hs
                    desc["hook"] = "z"
                    live_heads_matching.append(desc)
            desc_iv = _iv_summary(iv, "live_session")
            if t == "head" and head not in _iv_heads(iv, H):
                continue
            live_matching.append(desc_iv)
        workspace_rules = copy.deepcopy(list(meta.get("rule_meta") or []))
        applied_log = copy.deepcopy(list(meta.get("applied_log") or []))
        z_hook_effect = z_post - z_pre
        head_interventions = {
            "live_matching": live_heads_matching,
            "workspace_rules": workspace_rules,
            "applied": applied_log,
            "z_hook_effect_at_selected_coord": _jnum(z_hook_effect),
            "z_hook_effect_is_zero": bool(abs(z_hook_effect) <= 1e-12),
            "selection_axes": {"slot": slot, "layer": layer, "token": row, "head": head, "dim": dim},
            "stage": "post-hook z (after live session head interventions; before z.reshape / concat and o_proj)",
            "labels": {
                "live": "live session interventions matching this slot/layer/head are applied before isolated workspace rules in the authoritative forward",
                "workspace": "isolated virtual rules passed into the fresh forward capture; live parent untouched",
                "hook_effect": "post-hook z minus pre-hook value_mix at the selected coordinate; measured effect of z-hook interventions (live + workspace), distinct from pattern*V contribution",
            },
        }

        # Concatenation offsets.
        z_layout = (cap.get("layouts") or {}).get(("z", slot)) or {}
        z_row_flat = z[row].reshape(-1)
        concat_offsets = []
        for h in range(H):
            start, end = h * dh, (h + 1) * dh
            concat_offsets.append({
                "head": h, "kv_head": h // rep, "start": start, "end": end, "width": dh,
                "selected": bool(h == head),
                "slice_summary": {"l2_norm": _jnum(float(torch.linalg.vector_norm(z[row, h, :]).item())), "max_abs": _jnum(float(z[row, h, :].abs().max().item()))},
            })
        concat_selected = z[row, head, :]
        concat_flat_slice = z_row_flat[head * dh:(head + 1) * dh]
        concat_match = bool(torch.equal(concat_selected, concat_flat_slice))
        z_flat_check = bool(float(z_row_flat[head * dh + dim].item()) == float(z[row, head, dim].item()))
        concatenation = {
            "operation": "z.reshape(token, H*d_head) -> concatenated head slices consumed by o_proj",
            "source_shape": [T, H, dh],
            "flat_shape": [T, H * dh],
            "axes": ["token", "head*d_head"],
            "head_order": list(range(H)),
            "head_stride_flat": dh,
            "slice_offsets": concat_offsets,
            "selected_head": {"slot": slot, "layer": layer, "head": head, "kv_head": kv_head, "start": head * dh, "end": (head + 1) * dh, "width": dh},
            "selected_flat_coordinate": [row, head * dh + dim],
            "selected_flat_value": _jnum(float(z_row_flat[head * dh + dim].item())),
            "selected_head_value": _jnum(float(z[row, head, dim].item())),
            "reshape_matches_selected_head": concat_match,
            "selected_coordinate_matches_flat": z_flat_check,
            "captured_z_layout": {
                "shape": z_layout.get("shape"), "strides": z_layout.get("strides"),
                "contiguous": z_layout.get("is_contiguous"), "axes": z_layout.get("axes"),
            },
            "labels": {"offsets": "head h occupies flat columns [h*d_head, (h+1)*d_head) in z.reshape(token, H*d_head); shallow slices preserve head order"},
        }

        # Output projection slices + Qkv matmul reuse.
        W = cap["weights"]
        o_w_key = self.qkv._weight_key("o_proj", layer, W)
        o_bias_key = self.qkv._bias_key("o_proj", layer, W)
        W_o = W[o_w_key].detach().to("cpu").double()
        bias_vec = W[o_bias_key].detach().to("cpu").double() if o_bias_key is not None else None
        bias_val = float(bias_vec[out_coord].item()) if bias_vec is not None and out_coord < bias_vec.numel() else 0.0
        bias_present = bool(o_bias_key is not None and bias_vec is not None and out_coord < bias_vec.numel())
        z_row64 = z[row].double()
        head_slices: list[dict[str, Any]] = []
        head_contribs: list[float] = []
        selected_head_dim_terms: list[dict[str, Any]] = []
        slice_sum_abs = 0.0
        for h in range(H):
            start, end = h * dh, (h + 1) * dh
            w_slice = W_o[out_coord, start:end]
            z_slice = z_row64[h]
            dterms = z_slice * w_slice
            contrib = float(dterms.sum().item())
            head_contribs.append(contrib)
            slice_sum_abs += float((z_slice.abs() * w_slice.abs()).sum().item())
            if h == head:
                selected_head_dim_terms = [
                    {
                        "dim": dd, "slice_coord": start + dd,
                        "z": _jnum(float(z_slice[dd].item())),
                        "weight": _jnum(float(w_slice[dd].item())),
                        "contribution": _jnum(float(dterms[dd].item())),
                    }
                    for dd in range(dh)
                ]
            head_slices.append({
                "head": h, "kv_head": h // rep,
                "concat_offset": [start, end],
                "z_slice_summary": {"l2_norm": _jnum(float(torch.linalg.vector_norm(z_slice).item())), "max_abs": _jnum(float(z_slice.abs().max().item()))},
                "weight_slice_summary": {"l2_norm": _jnum(float(torch.linalg.vector_norm(w_slice).item())), "max_abs": _jnum(float(w_slice.abs().max().item()))},
                "contribution": _jnum(contrib),
                "abs_contribution": _jnum(abs(contrib)),
                "selected": bool(h == head),
            })
        slices_sum = float(sum(head_contribs))
        derived_with_bias = slices_sum + (bias_val if bias_present else 0.0)
        sum_abs_o = slice_sum_abs + (abs(bias_val) if bias_present else 0.0)
        o_tol = _float_tol(sum_abs_o)
        actual_o = float(o_proj[row, out_coord].item())
        residual_o = actual_o - derived_with_bias
        match_o = bool(abs(residual_o) <= o_tol)
        qkv_matmul = self.qkv._matmul_block(cap, qkv_sel)
        qkv_full_sum = qkv_matmul.get("terms", {}).get("full_sum_float64")
        qkv_derived_matches = bool(
            qkv_full_sum is not None and abs(float(qkv_full_sum) - derived_with_bias) <= max(1e-5, _float_tol(abs(float(qkv_full_sum)) + abs(derived_with_bias)))
        )
        bias_bucket = {
            "kind": "bias", "present": bool(bias_present), "key": o_bias_key,
            "value": _jnum(bias_val) if bias_present else 0.0,
            "included_once": True, "count": 1 if bias_present else 0,
            "label": f"stored {o_bias_key} bias added once after z @ W_o.T" if bias_present else "no stored o_proj bias for this projection",
        }
        # Head waterfall with remainder bucket and bias bucket.
        head_order = sorted(range(H), key=lambda h: (-abs(head_contribs[h]), h))
        shown_idx = head_order[: max(1, top_n)]
        if head not in shown_idx:
            cand = next((i for i in head_order if i == head), None)
            if cand is not None:
                shown_idx = shown_idx[:-1] + [cand] if shown_idx else [cand]
        shown_set = set(shown_idx)
        shown_heads = [head_slices[h] for h in shown_idx]
        omitted_heads = [head_slices[h] for h in head_order if h not in shown_set]
        omitted_sum = float(sum(float(x["contribution"]) for x in omitted_heads))
        shown_sum = float(sum(float(x["contribution"]) for x in shown_heads))
        o_derived_from_buckets = shown_sum + omitted_sum + (bias_val if bias_present else 0.0)
        o_waterfall = {
            "basis": "o_proj[token, out_coord] = Σ_head Σ_d z[token, h, d]*W_o[out_coord, h*dh+d] + bias (once)",
            "items": shown_heads,
            "remainder": {
                "kind": "remainder", "label": "other heads (remainder bucket)",
                "count": len(omitted_heads), "heads": [int(x["head"]) for x in omitted_heads],
                "contribution": _jnum(omitted_sum), "abs_contribution": _jnum(abs(omitted_sum)),
            },
            "bias_bucket": bias_bucket,
            "shown_contribution_sum": _jnum(shown_sum),
            "remainder_contribution_sum": _jnum(omitted_sum),
            "derived_with_bias": _jnum(o_derived_from_buckets),
            "actual": _jnum(actual_o),
            "residual_rounding": _jnum(actual_o - o_derived_from_buckets),
            "sum_shown_plus_remainder_plus_bias_matches_actual": bool(_pred_close(actual_o, o_derived_from_buckets)),
            "bias_counted_once": True,
            "labels": {
                "shown": "top heads by |contribution| to the selected residual coordinate; selected head is always shown",
                "remainder": "all omitted head slices aggregated into one explicit remainder bucket",
                "bias": "optional stored o_proj bias is added exactly once after all head slices; absent bias is shown as absent, never synthesised",
            },
        }
        output_projection = {
            "operation": "o_proj",
            "formula": "attn_out = z.reshape(token, H*d_head) @ W_o.T (+ stored bias once); z head h slice is [h*d_head, (h+1)*d_head)",
            "weight_key": o_w_key,
            "stored_weight_shape": [int(W_o.shape[0]), int(W_o.shape[1])],
            "selected_token": row,
            "selected_out_coord": out_coord,
            "head_slice_width": dh,
            "bias": {
                **bias_bucket,
                "included_in_derived": bool(bias_present),
                "derived_total_with_bias": _jnum(derived_with_bias),
                "derived_total_slices_only": _jnum(slices_sum),
                "note": "bias is added once after the product; head slice sums above exclude bias and are summed with bias once in derived_total_with_bias",
            },
            "slices": head_slices,
            "selected_head_slice": {
                "head": head, "kv_head": kv_head, "concat_offset": [head * dh, (head + 1) * dh],
                "z_slice": [_jnum(float(x)) for x in z_row64[head].tolist()],
                "weight_slice": [_jnum(float(x)) for x in W_o[out_coord, head * dh:(head + 1) * dh].tolist()],
                "dim_terms": selected_head_dim_terms,
                "contribution": _jnum(head_contribs[head]),
            },
            "slices_sum_float64": _jnum(slices_sum),
            "derived_total_with_bias": _jnum(derived_with_bias),
            "derived_total_with_bias_exact": _exact(derived_with_bias),
            "actual": _jnum(actual_o),
            "actual_exact": _exact(actual_o),
            "residual_rounding": _jnum(residual_o),
            "tolerance": o_tol,
            "match_actual": match_o,
            "sum_abs_contributions_including_bias": _jnum(sum_abs_o),
            "bias_counted_once": True,
            "waterfall": o_waterfall,
            "matmul": qkv_matmul,
            "reuses_qkv_matmul": True,
            "qkv_matmul_full_sum": _jnum(qkv_full_sum),
            "qkv_matmul_matches_slices": qkv_derived_matches,
            "labels": {
                "authoritative": "o_proj actual, z post-hook, weights and bias come from the isolated Python forward capture; QkvEngine matmul is reused for the full product terms",
                "derived": "head slices, per-dimension terms, derived total with bias once and residual rounding are derived in float64 from captured z and stored W_o",
                "bias": "optional stored bias is added exactly once after all head slices and exposed as its own bucket",
            },
        }

        # Residual update.
        rp, ao, aa, rm, op_ = resid_pre[row], attn_out[row], attn_add[row], resid_mid[row], o_proj[row]
        derived_add = rp + ao
        add_tol = _float_tol(float(rp[out_coord].abs().item() + ao[out_coord].abs().item()) + 1e-6)
        add_err = float(attn_add[row, out_coord].item() - derived_add[out_coord].item())
        attn_match = bool(abs(add_err) <= add_tol)
        o_attn_delta = ao - op_
        resid_mid_hook = rm - aa
        pre_summary = Norm.vec_summary(rp)
        out_summary = Norm.vec_summary(ao)
        mid_summary = Norm.vec_summary(rm)
        angle = Norm.angle_between(rp, ao)
        residual_update = {
            "operation": "resid_mid = resid_pre + attn_out (attn_out = hook(o_proj))",
            "selected_token": row,
            "selected_out_coord": out_coord,
            "selected_values": {
                "resid_pre": _jnum(float(rp[out_coord].item())),
                "o_proj": _jnum(float(op_[out_coord].item())),
                "attn_out": _jnum(float(ao[out_coord].item())),
                "attn_add": _jnum(float(aa[out_coord].item())),
                "resid_mid": _jnum(float(rm[out_coord].item())),
                "derived_pre_plus_attn_out": _jnum(float(derived_add[out_coord].item())),
                "derived_pre_plus_o_proj": _jnum(float((rp[out_coord] + op_[out_coord]).item())),
                "attn_out_hook_effect": _jnum(float(o_attn_delta[out_coord].item())),
                "resid_mid_hook_effect": _jnum(float(resid_mid_hook[out_coord].item())),
                "attn_add_match_rounding": _jnum(add_err),
            },
            "match_attn_add": attn_match,
            "tolerance": add_tol,
            "attn_out_matches_o_proj": bool(torch.equal(ao, op_)),
            "attn_out_hook_effect_summary": Norm._delta_summary(ao, op_),
            "resid_mid_matches_attn_add": bool(torch.equal(rm, aa)),
            "resid_mid_hook_effect_summary": Norm._delta_summary(rm, aa),
            "vectors": {
                "resid_pre": pre_summary, "attn_out": out_summary, "resid_mid": mid_summary,
                "attn_out_minus_o_proj_changed_count": int((~(ao == op_)).sum().item()),
                "resid_mid_minus_attn_add_changed_count": int((~(rm == aa)).sum().item()),
            },
            "angle_resid_pre_attn_out": angle,
            "equation": "resid_mid = hook_resid_mid(attn_add) where attn_add = resid_pre + attn_out and attn_out = hook(o_proj(z))",
            "labels": {
                "captured": "resid_pre, o_proj, attn_out, attn_add and resid_mid come from the real isolated forward capture boundaries",
                "derived": "signed sums, rounding, hook deltas, vector summaries and angle are derived from captured tensors in float64",
            },
        }

        # Head atlas metrics + actual examples (same formulas as Analysis.head_stats).
        P = pattern  # [H, T, T]
        eps = 1e-12
        ent_h = -(P * (P + eps).log()).sum(-1).mean(-1) / math.log(2)
        first_h = P[..., :, 0].mean(-1)
        diag_h = torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)
        prev_h = torch.diagonal(P, offset=-1, dim1=-2, dim2=-1).mean(-1) if T > 1 else torch.zeros(H, dtype=torch.float64)
        ids = [int(t.get("token_id", -1)) for t in tokens]
        pairs: list[tuple[int, int]] = []
        last_seen: dict[int, int] = {}
        for i, tid in enumerate(ids):
            if tid in last_seen and last_seen[tid] + 1 < i:
                pairs.append((i, last_seen[tid] + 1))
            last_seen[tid] = i
        if pairs:
            qi = torch.tensor([a for a, _ in pairs], dtype=torch.long)
            kj = torch.tensor([b for _, b in pairs], dtype=torch.long)
            ind_h = P[..., qi, kj].mean(-1)
            ind_examples = [
                {
                    "query_token": int(a), "key_token": int(b),
                    "query_text": tokens[a].get("text"), "key_text": tokens[b].get("text"),
                    "value": _jnum(float(P[head, int(a), int(b)].item())),
                    "query_uid": tokens[a].get("uid"), "key_uid": tokens[b].get("uid"),
                }
                for a, b in sorted(pairs, key=lambda ab: (-float(P[head, ab[0], ab[1]].item()), ab))
            ]
            ind_mean = _jnum(float(ind_h[head].item()))
        else:
            ind_h = torch.zeros(H, dtype=torch.float64)
            ind_examples = []
            ind_mean = 0.0

        def top_rows(values: torch.Tensor, key_for: Any, limit: int = 4) -> list[dict[str, Any]]:
            n = int(values.numel())
            order = sorted(range(n), key=lambda r: (-float(values[r].item()), r))[:limit]
            out = []
            for r in order:
                k = key_for(r)
                if k is None or k < 0 or k >= T or r < 0 or r >= T:
                    continue
                out.append({
                    "query_token": int(r), "key_token": int(k),
                    "query_text": tokens[r].get("text"), "key_text": tokens[k].get("text"),
                    "query_uid": tokens[r].get("uid"), "key_uid": tokens[k].get("uid"),
                    "value": _jnum(float(values[r].item())),
                })
            return out

        row_ent = -(P * (P + eps).log()).sum(-1) / math.log(2)  # [H, T]
        sel_row_metrics = {
            "prev": _jnum(float(P[head, row, row - 1].item())) if row > 0 else None,
            "first": _jnum(float(P[head, row, 0].item())),
            "self": _jnum(float(P[head, row, row].item())),
            "entropy_bits": _jnum(float(row_ent[head, row].item())),
            "induction_pairs_for_row": [ex for ex in ind_examples if int(ex["query_token"]) == row],
        }
        head_atlas = {
            "slot": slot, "layer": layer, "head": head, "kv_head": kv_head,
            "selection_examples_basis": "post-hook pattern mass for this captured layer/head; selected row values correspond to actual example cells [query_token, key_token]",
            "metrics": {
                "prev": {
                    "label": "previous token", "mean": _jnum(float(prev_h[head].item())),
                    "mean_all_heads": [_jnum(float(x)) for x in prev_h.tolist()],
                    "definition": "mean over query rows q of pattern[head, q, q-1] (T>1 else 0)",
                    "examples": top_rows(torch.diagonal(P[head], offset=-1) if T > 1 else torch.zeros(0), lambda r: r - 1),
                    "selected_row_value": sel_row_metrics["prev"],
                },
                "first": {
                    "label": "first token / attention sink", "mean": _jnum(float(first_h[head].item())),
                    "mean_all_heads": [_jnum(float(x)) for x in first_h.tolist()],
                    "definition": "mean over query rows q of pattern[head, q, 0]",
                    "examples": top_rows(P[head, :, 0], lambda r: 0),
                    "selected_row_value": sel_row_metrics["first"],
                },
                "self": {
                    "label": "self attention", "mean": _jnum(float(diag_h[head].item())),
                    "mean_all_heads": [_jnum(float(x)) for x in diag_h.tolist()],
                    "definition": "mean over query rows q of pattern[head, q, q]",
                    "examples": top_rows(torch.diagonal(P[head]), lambda r: r),
                    "selected_row_value": sel_row_metrics["self"],
                },
                "entropy": {
                    "label": "attention entropy (bits)", "mean": _jnum(float(ent_h[head].item())),
                    "mean_all_heads": [_jnum(float(x)) for x in ent_h.tolist()],
                    "definition": "row entropy -Σ p log2 p averaged over query rows; p = post-hook pattern mass",
                    "examples": top_rows(row_ent[head], lambda r: int(torch.argmax(P[head, r]).item())),
                    "selected_row_value": sel_row_metrics["entropy_bits"],
                },
                "induction": {
                    "label": "induction", "mean": ind_mean,
                    "mean_all_heads": [_jnum(float(x)) for x in ind_h.tolist()],
                    "definition": "mean pattern from query i to token after a previous copy j of the same token (j < i)",
                    "pair_count": len(pairs),
                    "examples": ind_examples[:6],
                    "selected_row_value": sel_row_metrics["induction_pairs_for_row"],
                },
            },
            "selected_row_metrics": sel_row_metrics,
            "links": {"atlas_metric_keys": ["prev", "first", "self", "entropy", "induction"], "atlas_endpoint": "/api/heads", "examples_are_actual_cells": True},
            "labels": {
                "metrics": "same formulas as Analysis.head_stats over the captured post-hook pattern of this layer; linked to actual query/key token cells",
                "examples": "actual query/key token indices and texts with their pattern values; select them to inspect that value-transport cell",
                "scope": "computed for the selected captured layer/head on the current context; existing head atlas remains the global per-head summary",
            },
        }

        # Target logits and validation.
        target_logits = self._target_logits(cap, row, params)
        validation_block = {
            "pattern_v_matches_value_mix": bool(abs(z_pre - derived_z) <= z_tol),
            "pattern_v_vec_max_abs_error": _jnum(z_vec_err),
            "pattern_v_vec_tolerance": z_vec_tol,
            "pattern_v_matches_value_mix_all_dims": bool(z_vec_err <= z_vec_tol),
            "z_post_hook_equals_value_mix": bool(abs(z_post - z_pre) <= 1e-12),
            "z_hook_intervention_effect": _jnum(z_post - z_pre),
            "output_projection_matches_actual": match_o,
            "output_projection_residual_rounding": _jnum(residual_o),
            "output_projection_tolerance": o_tol,
            "bias_counted_once": True,
            "qkv_matmul_matches_slices": qkv_derived_matches,
            "residual_add_matches_attn_add": attn_match,
            "concatenation_matches_selected_head": concat_match,
            "concatenation_selected_coordinate_matches": z_flat_check,
            "matches": bool(
                abs(z_pre - derived_z) <= z_tol
                and z_vec_err <= z_vec_tol
                and match_o
                and qkv_derived_matches
                and attn_match
                and concat_match
                and z_flat_check
            ),
            "tolerances": {"z_sum": z_tol, "output_projection": o_tol, "residual_add": add_tol, "formula": "max(1e-6, float32_eps * max(1, sum_abs) * 4) for derived float64 reductions validated against captured float32 tensors"},
            "labels": {
                "derived": "pattern×V sums, head slices, bias-once total, residual sum and bounding-box offsets are derived in float64 from captured float32 tensors and validated against captured boundary tensors",
                "actual": "value_mix, z, o_proj, attn_out, resid_pre, attn_add and resid_mid are captured from the isolated authoritative Python forward pass",
            },
        }

        group_summary = {
            "mapping_kind": head_map.get("mapping_kind"),
            "query_head": head, "kv_head": kv_head,
            "group_query_heads": list(sel["group_query_heads"]),
            "group_size": rep, "stored_kv_heads": Hkv, "query_heads": H,
            "shared_value": "all query heads in group_query_heads consume the same post-hook V[key, kv_head, :] and share the same KV cache source",
            "groups": copy.deepcopy(head_map.get("groups") or []),
            "selected_v_weight_rows": head_map.get("head_weight_rows", {}).get("v_proj"),
            "selected_group": next((g for g in (head_map.get("groups") or []) if int(g.get("kv_head", -1)) == kv_head), None),
            "lazy_expansion": copy.deepcopy(head_map.get("lazy_expansion") or {}),
            "labels": {"mapping": "reused QkvEngine._head_mapping_block group mapping for query head -> shared KV head", "sharing": "grouped sharing verified by mapping and identical V weight slice/cache source for query heads in the group"},
        }
        if abs(mass_total - 1.0) > 1e-6:
            warnings.append(
                f"Explicit non-normalized post-hook pattern mass: selected row/head total is {mass_total:.6g} (expected 1). z uses this mass directly without renormalization; it can differ from probability totals."
            )
        if softmax_total is not None and abs(mass_total - softmax_total) > 1e-6:
            warnings.append(
                f"Post-hook pattern mass total {mass_total:.6g} differs from pre-hook softmax total {softmax_total:.6g}; displayed z contributions use post-hook mass."
            )
        if not validation_block["matches"]:
            warnings.append("One or more derived value-transport checks did not match captured tensors; inspect validation details before trusting edited predictions.")

        bind = self.bind({
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else 0,
            "candidate_digest": _canonical({
                "state": state.summary(),
                "knobs": {k: cap.get("knobs", {}).get(k) for k in ("attn_scale", "causal", "rms_eps", "rope_scale", "rope_theta", "use_rope")},
            }),
        })
        selection_out = {
            "slot": slot, "layer": layer, "occurrence": occ,
            "head": head, "kv_head": kv_head, "group_query_heads": list(sel["group_query_heads"]),
            "token": row, "key": key, "dim": dim, "out_coord": out_coord,
            "token_meta": copy.deepcopy(tokens[row]) if row < len(tokens) else None,
            "key_meta": copy.deepcopy(tokens[key]) if key < len(tokens) else None,
            "token_text": self._tokens_text(tokens, row),
            "key_text": self._tokens_text(tokens, key),
            "source": "isolated_candidate_full_recompute",
            "selection_policy": "full fresh forward capture with logits for all positions; live cache values are exposed as sources but candidate math always recomputes freshly",
        }
        effect_summary = self._effect_summary(cap, sel, meta, params)
        out: dict[str, Any] = {
            "schema": MIX_SCHEMA,
            "version": MIX_VERSION,
            "ok": True,
            "action": action,
            "bind": bind,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else None,
            "selection": selection_out,
            "architecture": {
                "n_heads": H, "n_kv_heads": Hkv, "d_head": dh, "hidden_size": d,
                "context_length": T, "slot_count": len(self.slots()),
                "layer_order": [int(sl["layer"]) for sl in (cap.get("slots") or [])],
                "mapping_kind": group_summary["mapping_kind"],
            },
            "tokens": copy.deepcopy(tokens),
            "pattern_v": {
                "selected_head": head, "kv_head": kv_head, "query_token": row, "selected_key": key,
                "head_slice": "post-hook pattern masses [query keys] × post-hook V[key, kv_head, d_head]",
                "matrix_axes": ["key", "d_head"],
                "matrix_formula": "contribution[key, d] = pattern_post_hook[head, query, key] * V_post_hook[key, kv_head, d]",
                "matrix_shape": [T, dh],
                "matrix": [[_jnum(float(x)) for x in contrib_matrix[k].tolist()] for k in range(T)],
                "masses": [_jnum(float(x)) for x in pattern_row.tolist()],
                "softmax_probabilities": [_jnum(float(x)) for x in softmax_row.tolist()] if softmax_row is not None else None,
                "v_vectors": [[_jnum(float(x)) for x in v_group[k].tolist()] for k in range(T)],
                "keys": key_rows,
                "selected_key_detail": selected_key_detail,
                "mass_totals": {
                    "post_hook_total_mass": _jnum(mass_total),
                    "softmax_total": _jnum(softmax_total) if softmax_total is not None else None,
                    "mass_is_normalized": bool(abs(mass_total - 1.0) <= 1e-6),
                    "mass_differs_from_probability_total": bool(softmax_total is not None and abs(mass_total - softmax_total) > 1e-6),
                    "note": "z uses post-hook pattern mass directly; force/pattern edits can make total mass differ from 1 and from pre-hook probability totals",
                },
                "selected_dimension": {
                    "dim": dim,
                    "contributions_by_key": [_jnum(float(x)) for x in contrib_dim.tolist()],
                    "signed_sum": _jnum(derived_z),
                    "actual_value_mix_pre_hook": _jnum(z_pre),
                    "actual_z_post_hook": _jnum(z_post),
                    "rounding": _jnum(z_pre - derived_z),
                    "tolerance": z_tol,
                    "matches_captured": bool(abs(z_pre - derived_z) <= z_tol),
                },
                "labels": {
                    "authoritative": "pattern_post_hook and V_post_hook come from the authoritative isolated forward capture; value_mix and z boundaries are captured too",
                    "derived": "matrix entries, per-key signed contributions and signed sum are derived in float64 from captured tensors and validated against value_mix",
                    "probability": "post-hook pattern mass is shown next to softmax probability; z consumes the post-hook mass without renormalization",
                },
            },
            "z": {
                "selected": {"token": row, "head": head, "kv_head": kv_head, "dim": dim},
                "pre_hook_value_mix": _jnum(z_pre),
                "post_hook_z": _jnum(z_post),
                "derived_signed_sum": _jnum(derived_z),
                "rounding": _jnum(z_pre - derived_z),
                "tolerance": z_tol,
                "match_pre_hook": bool(abs(z_pre - derived_z) <= z_tol),
                "head_hook_effect": _jnum(z_hook_effect),
                "signed_sum": {
                    "formula": "z_pre_hook[token, head, dim] = Σ_key pattern_post_hook[head, token, key] * V_post_hook[key, kv_head, dim]",
                    "contributions": [_jnum(float(x)) for x in contrib_dim.tolist()],
                    "derived_sum_float64": _jnum(derived_z),
                    "actual_pre_hook": _jnum(z_pre),
                    "actual_post_hook": _jnum(z_post),
                    "rounding": _jnum(z_pre - derived_z),
                    "match": bool(abs(z_pre - derived_z) <= z_tol),
                },
                "waterfall": key_waterfall,
                "labels": {
                    "authoritative": "value_mix (pre z-hook) and z (post z-hook) are captured from the real forward; pattern and V are captured post-hook tensors",
                    "hook": "post-hook z minus pre-hook value_mix is the measured z-hook intervention effect; it is not a pattern×V contribution",
                },
            },
            "head_interventions": head_interventions,
            "concatenation": concatenation,
            "output_projection": output_projection,
            "residual_update": residual_update,
            "grouped_sharing": group_summary,
            "head_mapping": head_map,
            "cache": {
                "version": cache_version,
                "table": cache_table,
                "selected_key_source": selected_key_detail["cache_source"],
                "requested_value_source": str(sel["value_source"]),
                "authoritative_capture_policy": "candidate captures always recompute the full forward fresh; cache entries are exposed with cached values and matches_recomputed flags, never mixed silently into displayed math",
                "labels": {"cache": "cache source metadata derived from live session cache/pending plan via QkvEngine; cached V values are actual live cache tensors; displayed math uses the freshly recomputed authoritative forward values"},
            },
            "target_logits": target_logits,
            "head_atlas": head_atlas,
            "interventions": {
                "live_matching": live_matching,
                "live_head_matching": live_heads_matching,
                "workspace_rules": workspace_rules,
                "applied": applied_log,
                "workspace_rule_count": len(workspace_rules),
                "labels": {
                    "live": "live session interventions matching this slot/layer/head in the fresh capture",
                    "workspace": "isolated virtual workspace rules applied chronologically inside the fresh capture; live parent untouched",
                },
            },
            "effect_summary": effect_summary,
            "validation": validation_block,
            "warnings": warnings,
            "labels": {
                "authoritative": "all model math, candidate re-execution, gradients-free forward captures and target logits happen in Python; the browser only renders returned values",
                "derived": "pattern×V matrix, signed sums, head slice sums, bias-once totals, residual sums, waterfall remainder buckets, head atlas metrics and logit probabilities are labelled derived values checked against captured tensors",
                "revision_binding": "response binds session/compute/model/cache revisions, sequence digest, control revision/cursor and workspace revision; refresh after any state change",
                "post_hook_mass": "z uses post-hook pattern mass directly (ScoresEngine semantics); mass can differ from probability totals and need not equal 1 after explicit edits",
                "weight_contribution_effect": {
                    "weight": "pattern post-hook mass is the attention weight/mass shown per key and multiplied by V; softmax probability is shown separately",
                    "contribution": "mass * V[key, kv_head, d] signed per key and dimension; head slices sum z*W_o; bias once; residual sums",
                    "measured_effect": "after minus before values captured from two authoritative isolated forwards (z, o_proj, attn_out, residual, target logits), never inferred from weights alone",
                },
                "grouped_sharing": "QkvEngine mapping reused: query heads in a group share one KV head's V weight rows and cache source",
                "cache": "cached V values are exposed as labelled live cache sources; candidate captures always recompute fresh and never silently mix cache values into math",
            },
            "cache_version": cache_version,
            "session_revision": int(getattr(s, "revision", 0)),
            "session_sequence": self.s.sequence_fingerprint(),
        }
        return out

    # --------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: MixState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        action: str = "inspect",
    ) -> dict[str, Any]:
        p = dict(params or {})
        st = state or MixState()
        ctx = list(getattr(self.s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting value transport", reason="empty_context")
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
        # Measured workspace effect relative to the live-parent capture (empty isolated rules).
        if st.rules:
            base_cap, base_meta = self._capture(MixState(), slot=int(sel["slot"]))
            before_eff = self._effect_summary(base_cap, sel, base_meta, p)
            after_eff = out.get("effect_summary") or self._effect_summary(cap, sel, meta, p)
            logits_cmp = self._logits_compare(base_cap, cap, int(sel["token"]), sel.get("vocab_id"))
            measured = {
                "active": True,
                "basis": "live parent capture (no isolated workspace rules) vs candidate workspace capture",
                "before": before_eff,
                "after": after_eff,
                "diff": self._diff_effects(before_eff, after_eff),
                "logits": logits_cmp,
                "labels": {
                    "weight_vs_contribution_vs_effect": "weight is post-hook pattern mass; contribution is mass*V and head slice z*W_o; measured effect is after-before captured from authoritative forwards, including target logits and KL",
                    "hook_effect": "post-hook z minus pre-hook value_mix measures z-hook interventions separately from pattern×V transport",
                },
            }
            out["measured_effect"] = measured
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
                "labels": {"weight_vs_contribution_vs_effect": "weight is post-hook pattern mass; contribution is mass*V and head slice z*W_o; measured intervention effect is zero until an isolated rule is active (or a live hook changes z/residual, shown by hook effects)"},
            }
        return out

    # --------------------------------------------------------- plan / preview
    def _plan_edit(self, state: MixState, params: Mapping[str, Any] | None) -> dict[str, Any]:
        s = self.s
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before editing value transport", reason="empty_context")
        edit_in, insp_in = _split_edit_selection(params)
        slots = self.slots()
        tokens = self._token_rows()
        rule = self._parse_rule(edit_in, slots, tokens)
        base = state.clone()
        after = state.clone()
        after.rules.append(copy.deepcopy(rule))
        # Default inspect selection to the edit target when omitted.
        insp = dict(insp_in)
        if insp.get("slot") is None and insp.get("layer") is None and insp.get("slot_index") is None:
            insp["slot"] = int(rule["slot"])
        if insp.get("layer") is None:
            insp["layer"] = int(rule["layer"])
        if insp.get("token") is None and insp.get("query") is None and insp.get("row") is None:
            insp["token"] = int(rule["token"])
        if insp.get("head") is None and insp.get("query_head") is None:
            insp["head"] = int(rule["head"])
        if insp.get("key") is None and insp.get("key_index") is None and insp.get("column") is None and insp.get("col") is None:
            if rule.get("kind") == "isolate" and rule.get("key") is not None:
                insp["key"] = int(rule["key"])
            elif rule.get("anchor") == "v":
                insp["key"] = int(rule["token"])
        if insp.get("dim") is None and insp.get("d_head") is None:
            insp["dim"] = int(rule["dims"][0])
        return {
            "edit": rule,
            "insp": insp,
            "before_state": base,
            "after_state": after,
        }

    def _predict_effect(
        self,
        before_cap: Mapping[str, Any],
        after_cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        rule: Mapping[str, Any],
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        slot = int(sel["slot"])
        rule_slot = int(rule.get("slot", -1))
        if rule_slot != slot:
            return {"available": False, "reason": "edit_targets_other_slot", "note": f"rule targets slot {rule_slot} while inspection captures slot {slot}; measured effect is still reported"}
        try:
            tens = self._extract(before_cap, sel)
            pattern = tens["pattern"]
            v = tens["v"]
            z = tens["z"]
            value_mix = tens["value_mix"]
        except MixError as exc:
            return {"available": False, "reason": exc.details.get("reason") or exc.code}
        T = int(sel["context_len"])
        H, Hkv, dh = int(self.m.H), int(self.m.Hkv), int(self.m.dh)
        rep = H // Hkv
        resolved, _warn = self._resolve_rules([rule], meta["tokens"], meta["slots"])
        rr = resolved[0]
        if not rr.get("active"):
            return {"available": False, "reason": rr.get("reason") or "inactive_rule"}
        anchor = str(rule.get("anchor", "z"))
        kind = str(rule.get("kind"))
        token = int(sel["token"])
        head = int(sel["head"])
        kv_head = int(sel["kv_head"])
        key = int(sel["key"])
        dim = int(sel["dim"])
        rule_token = int(rr["target_token"])
        rule_dims = [int(x) for x in rr["dims"]]
        rule_head_eff = int(rr["head_eff"])
        rule_kv_head = int(rr["kv_head_eff"])
        before_z_post = float(z[token, head, dim].item())
        after_z_post = float(tensors_after_value(after_cap, sel, "z", token, head, dim))
        before_z_pre = float(value_mix[token, head, dim].item())
        after_z_pre = float(tensors_after_value(after_cap, sel, "value_mix", token, head, dim))

        if anchor == "z":
            targets_selected = bool(rule_token == token and int(rule["head"]) == head and dim in rule_dims)
            if targets_selected:
                idx_in_dims = rule_dims.index(dim)
                if kind == "zero":
                    pred_after = 0.0
                elif kind == "rescale":
                    pred_after = float(z[rule_token, rule_head_eff, dim].item()) * float(rule["factor"])
                elif kind == "mean":
                    src = rr["source_positions"]
                    pred_after = float(z[rule_token, rule_head_eff, dim].item()) if not src else float(z[src, rule_head_eff, dim].mean().item())
                elif kind == "patch":
                    sdim = int(rr["source_dims"][idx_in_dims])
                    pred_after = float(z[int(rr["source_token_idx"]), int(rr["source_head_eff"]), sdim].item())
                elif kind == "isolate":
                    p_mass = float(pattern[rule_head_eff, rule_token, int(rr["key_idx"])].item())
                    pred_after = p_mass * float(v[int(rr["key_idx"]), rule_kv_head, dim].item())
                else:
                    return {"available": False, "reason": "unsupported_kind"}
                measured_before = before_z_post
                measured_after = after_z_post
                predicted_delta = pred_after - before_z_post
                measured_delta = after_z_post - before_z_post
                ok = _pred_close(after_z_post, pred_after)
                return {
                    "available": True,
                    "coordinate": "z_post_hook[token, head, dim]",
                    "anchor": "z", "kind": kind,
                    "before": _jnum(measured_before),
                    "predicted_after": _jnum(pred_after),
                    "measured_after": _jnum(measured_after),
                    "delta_predicted": _jnum(predicted_delta),
                    "delta_measured": _jnum(measured_delta),
                    "matches_measured": bool(ok),
                    "tolerance": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
                    "formula": "predicted post-hook z from before capture tensors; compared with captured after z",
                    "source_axes": copy.deepcopy(rule.get("source_axes")),
                    "target_axes": copy.deepcopy(rule.get("target_axes")),
                }
            else:
                predicted_delta = 0.0
                measured_delta = after_z_post - before_z_post
                return {
                    "available": True,
                    "coordinate": "z_post_hook[token, head, dim]",
                    "anchor": "z", "kind": kind,
                    "before": _jnum(before_z_post), "predicted_after": _jnum(before_z_post),
                    "measured_after": _jnum(after_z_post),
                    "delta_predicted": 0.0, "delta_measured": _jnum(measured_delta),
                    "matches_measured": bool(abs(measured_delta) <= _PRED_ATOL + _PRED_RTOL * max(1.0, abs(before_z_post), abs(after_z_post))),
                    "note": "rule targets a different token/head/dim; predicted effect at the inspected coordinate is zero",
                    "tolerance": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
                    "source_axes": copy.deepcopy(rule.get("source_axes")),
                    "target_axes": copy.deepcopy(rule.get("target_axes")),
                }
        # anchor v: predict selected z_pre contribution effect and V target value.
        idx_in_dims = rule_dims.index(dim) if dim in rule_dims else None
        src_idx = rr["source_positions"]
        if kind == "zero":
            pred_v = 0.0
        elif kind == "rescale":
            pred_v = float(v[rule_token, rule_head_eff, dim].item()) * float(rule["factor"])
        elif kind == "mean":
            pred_v = float(v[rule_token, rule_head_eff, dim].item()) if not src_idx else float(v[src_idx, rule_head_eff, dim].mean().item())
        elif kind == "patch":
            sdim = int(rr["source_dims"][idx_in_dims]) if idx_in_dims is not None else dim
            pred_v = float(v[int(rr["source_token_idx"]), int(rr["source_head_eff"]), sdim].item())
        else:
            return {"available": False, "reason": "unsupported_kind"}
        affects_selected = bool(rule_kv_head == kv_head and rule_token == key and dim in rule_dims)
        if affects_selected:
            before_v = float(v[rule_token, rule_kv_head, dim].item())
            delta_v = pred_v - before_v
            mass = float(pattern[head, token, key].item())
            predicted_z_pre_delta = mass * delta_v
            measured_z_pre_delta = after_z_pre - before_z_pre
            ok = _pred_close(after_z_pre, before_z_pre + predicted_z_pre_delta)
            # Also verify the V tensor itself moved as predicted.
            v_after = tensors_after_value(after_cap, sel, "v", rule_token, rule_kv_head, dim)
            v_matches = _pred_close(float(v_after), pred_v)
            return {
                "available": True,
                "coordinate": "z_pre_hook[token, head, dim] via V[key, kv_head, dim]",
                "anchor": "v", "kind": kind,
                "before": _jnum(before_z_pre),
                "predicted_after": _jnum(before_z_pre + predicted_z_pre_delta),
                "measured_after": _jnum(after_z_pre),
                "delta_predicted": _jnum(predicted_z_pre_delta),
                "delta_measured": _jnum(measured_z_pre_delta),
                "matches_measured": bool(ok and v_matches),
                "v_target": {
                    "before": _jnum(before_v), "predicted_after": _jnum(pred_v),
                    "measured_after": _jnum(float(v_after)),
                    "delta_predicted": _jnum(delta_v),
                    "delta_measured": _jnum(float(v_after) - before_v),
                    "v_matches_predicted": bool(v_matches),
                },
                "formula": "V edit at key token changes contribution pattern[token,head,key] * (V_after - V_before) to z_pre_hook",
                "tolerance": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
                "source_axes": copy.deepcopy(rule.get("source_axes")),
                "target_axes": copy.deepcopy(rule.get("target_axes")),
            }
        measured_z_pre_delta = after_z_pre - before_z_pre
        return {
            "available": True,
            "coordinate": "z_pre_hook[token, head, dim]",
            "anchor": "v", "kind": kind,
            "before": _jnum(before_z_pre), "predicted_after": _jnum(before_z_pre),
            "measured_after": _jnum(after_z_pre),
            "delta_predicted": 0.0, "delta_measured": _jnum(measured_z_pre_delta),
            "matches_measured": bool(abs(measured_z_pre_delta) <= _PRED_ATOL + _PRED_RTOL * max(1.0, abs(before_z_pre), abs(after_z_pre))),
            "v_target": {"predicted_after_at_target_coord": _jnum(pred_v)},
            "note": "V rule does not change the inspected key/head/dim contribution; predicted selected-coordinate effect is zero",
            "tolerance": {"atol": _PRED_ATOL, "rtol": _PRED_RTOL},
            "source_axes": copy.deepcopy(rule.get("source_axes")),
            "target_axes": copy.deepcopy(rule.get("target_axes")),
        }

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: MixState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        base = state or MixState()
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
        # Ensure target logit selected comparison uses a stable vocab id.
        vocab_id = sel.get("vocab_id")
        if vocab_id is None:
            # derive argmax before id from before_cap logits
            outb = before_cap.get("out")
            lt = getattr(outb, "logits", None) if outb is not None else None
            if lt is not None:
                rowb = lt[0, int(sel["token"])] if lt.dim() == 3 else lt[0] if lt.dim() == 2 else lt.reshape(-1, int(self.m.V))[int(sel["token"])]
                vocab_id = int(torch.argmax(rowb).item())
        diff = self._diff_effects(before_eff, after_eff)
        logits_cmp = self._logits_compare(before_cap, after_cap, int(sel["token"]), vocab_id)
        prediction = self._predict_effect(before_cap, after_cap, sel, rule, after_meta, eff_params)
        measured = {
            "active": True,
            "basis": "before candidate capture vs after candidate capture with the previewed isolated rule; both authoritative Python forwards",
            "before": before_eff,
            "after": after_eff,
            "diff": diff,
            "logits": logits_cmp,
            "prediction": prediction,
            "labels": {
                "weight": "post-hook pattern mass per key is the attention weight/mass; softmax probability is exposed separately",
                "contribution": "signed mass * V per key/dim; head slices z*W_o; bias once; residual sum",
                "measured_effect": "after minus before changes captured from two authoritative forwards (z, output projection, attn_out, residual, target logits and KL), not inferred from weights",
                "prediction": "predicted rule effect derived from before-capture tensors and compared with measured after capture",
            },
        }
        anchor = str(rule.get("anchor"))
        if anchor == "z":
            target_before = before_eff["z"]["post_hook"]
            target_after = after_eff["z"]["post_hook"]
        else:
            target_before = before_eff["z"]["pre_hook"]
            target_after = after_eff["z"]["pre_hook"]
        body = dict(after_body)
        body.update({
            "action": "apply_edit" if mode_label in ("control_apply_isolated", "v1_apply_isolated") else "preview_edit",
            "edit": copy.deepcopy(rule),
            "change": {
                "kind": rule["kind"], "anchor": rule["anchor"], "field": f"{rule['anchor']}.{rule['kind']}",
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
                "target_value_before": _jnum(target_before),
                "target_value_after": _jnum(target_after),
                "target_delta": _jnum(float(target_after) - float(target_before)) if isinstance(target_before, (int, float)) and isinstance(target_after, (int, float)) else None,
                "z_pre_hook_before": before_eff["z"]["pre_hook"],
                "z_pre_hook_after": after_eff["z"]["pre_hook"],
                "z_post_hook_before": before_eff["z"]["post_hook"],
                "z_post_hook_after": after_eff["z"]["post_hook"],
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

    def _summary_body(self, body: Mapping[str, Any]) -> dict[str, Any]:
        sel = body.get("selection") or {}
        eff = body.get("effect_summary") or {}
        if not eff:
            pv = body.get("pattern_v") or {}
            z = body.get("z") or {}
            pd = pv.get("selected_dimension") or {}
            eff = {
                "selection": sel,
                "z": {"pre_hook": z.get("pre_hook_value_mix"), "post_hook": z.get("post_hook_z"), "hook_effect": z.get("head_hook_effect")},
                "selected_contribution": {"key": sel.get("key"), "post_hook_mass": pd.get("contributions_by_key", [None])[sel.get("key", 0)] if isinstance(pd.get("contributions_by_key"), list) and sel.get("key") is not None and int(sel.get("key", 0)) < len(pd.get("contributions_by_key") or []) else None, "signed_contribution": None},
                "mass_totals": pv.get("mass_totals"),
                "output_projection": (body.get("output_projection") or {}).get("selected_values") or {},
                "residual_update": (body.get("residual_update") or {}).get("selected_values") or {},
                "target_logits": body.get("target_logits"),
            }
        return copy.deepcopy(eff)


def tensors_after_value(cap: Mapping[str, Any], sel: Mapping[str, Any], op: str, token: int, head: int, dim: int) -> float:
    """Read one captured tensor coordinate (helper for preview prediction checks)."""
    slot = int(sel["slot"])
    t = _tensor_at(cap, op, slot)
    if t is None:
        raise MixError("failed", f"capture missing tensor {op}", status=500, details={"reason": "capture_missing_tensor"})
    if t.dim() == 4 and int(t.shape[0]) == 1:
        t = t[0]
    return float(t[token, head, dim].item())


# --------------------------------------------------------------- workspaces
class MixWorkspaceIsolated:
    """Isolated virtual value-transport workspace (never mutates the live parent)."""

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
        self.workspace_id = workspace_id or f"mixws-{self.control_id}"
        self.state = MixState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> MixEngine:
        return MixEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": MIX_SCHEMA,
            "version": MIX_VERSION,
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
                "isolation": "isolated virtual value-transport workspace: zero/mean/rescale/isolate/patch rules on post-hook z or V affect only authoritative candidate captures; live control/session/model/cache/interventions are never mutated",
                "stale": "candidate captures recompute the full forward fresh with no cache mixing; cached V sources are reported with matches_recomputed checks",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
                "stages": "z rules apply after live z-hook session interventions and before z.reshape/o_proj; V rules apply at post-hook V before cache write/value_mix; source/target axes are explicit on each rule",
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
        raise _err("invalid_request", f"unsupported mix preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(), control=control,
            mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["before_state"].clone()
        self.seq += 1
        entry_id = f"mix-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = plan["after_state"].clone()
        if self.state.rules:
            self.state.rules[-1]["id"] = entry_id
        entry = {
            "id": entry_id, "kind": edit["kind"], "anchor": edit["anchor"],
            "label": edit["label"], "stage": edit.get("stage"),
            "target_axes": copy.deepcopy(edit.get("target_axes")),
            "source_axes": copy.deepcopy(edit.get("source_axes")),
            "edit": copy.deepcopy(edit), "virtual_override": True, "field": f"{edit['anchor']}.{edit['kind']}",
        }
        self.entries.append(entry)
        self.undo_stack.append({"entry_id": entry_id, "kind": edit["kind"], "field": entry["field"], "prev_state": prev_state, "edit": copy.deepcopy(edit)})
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
            raise _err("invalid_transition", "nothing to undo in isolated mix workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": MIX_SCHEMA, "version": MIX_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": {"kind": rec.get("kind"), "field": rec.get("field"), "edit_id": eid, "restored": True},
            "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = MixState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": MIX_SCHEMA, "version": MIX_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": changed, "parent_untouched": True, "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class MixManager:
    """v1 branch-scoped isolated value-transport workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, MixWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> MixWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown mix workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = MixWorkspaceIsolated(
                workspace_id=f"mixws-v1-{key}", control_id=f"v1:{key}",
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
            eng = MixEngine(self.s, self.m, self.tok)
            return {
                "schema": MIX_SCHEMA, "version": MIX_VERSION, "ok": True,
                "workspace": ws.summary(), "bind": eng.bind({"workspace_revision": int(ws.revision)}),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "labels": {"state": "read-only v1 branch mix workspace state bound to returned session/cache revisions; edits are isolated and never mutate live v1 state"},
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for mix workspace commands", reason="missing_command_id")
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
                    raise _err("command_conflict", "command_id was already used with a different mix workspace request", status=409, reason="command_id_reused", command_id=command_id)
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
                raise _err("invalid_request", f"unknown mix workspace command op {op!r}", reason="unknown_op")
            out["schema"] = MIX_SCHEMA
            out["version"] = MIX_VERSION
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
