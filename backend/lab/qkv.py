"""Ticket 13 · reusable matrix-product inspector and grouped-head mapping.

Authoritative linear-map math and all candidate edits run in Python through the
real ``Model._forward_sequence`` (reusing :func:`lab.norms.capture_forward` with
candidate knobs / weight overrides / isolated hooks).  The browser only renders
server-derived pages, never model arithmetic.

Two reusable pieces live here:

* a gather-free matmul inspector for ``X @ W.T (+ optional bias) * optional
  scale`` with stored W/transpose layout, product terms, sorted signed
  contributions, cumulative sums, residual rounding, the actual captured
  output, and reshape/permute/stride/concatenation traces; and
* a query-head to shared KV-group mapper (ordinary MHA, multi-query and grouped
  query) with pre/post positional values, live cache source and lazy expansion
  of wide reductions.

Everything happens in isolated candidate state; live sessions, weights and
control runs are never mutated.  v1 behaviour is untouched unless the new
workspace endpoints are used.
"""
from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import norms as Norm
from .events import dtype_name, json_safe

QKV_SCHEMA = "glassbox.v2.qkv"
QKV_VERSION = 1

LINEAR_OPS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "logits")
QKV_LINEAR = ("q_proj", "k_proj", "v_proj")
STAGES = ("input", "projection", "pre_pos", "post_pos")

_OP_INFO: dict[str, dict[str, Any]] = {
    "q_proj": {"part": "self_attn.q_proj", "family": "attention", "label": "Query projection", "input": "norm_pre", "heads": "H", "head_axis": "query_head"},
    "k_proj": {"part": "self_attn.k_proj", "family": "attention", "label": "Key projection", "input": "norm_pre", "heads": "Hkv", "head_axis": "kv_head"},
    "v_proj": {"part": "self_attn.v_proj", "family": "attention", "label": "Value projection", "input": "norm_pre", "heads": "Hkv", "head_axis": "kv_head"},
    "o_proj": {"part": "self_attn.o_proj", "family": "attention", "label": "Output projection", "input": "z_flat", "heads": None, "head_axis": None},
    "gate_proj": {"part": "mlp.gate_proj", "family": "mlp", "label": "MLP gate projection", "input": "norm_post", "heads": None, "head_axis": None},
    "up_proj": {"part": "mlp.up_proj", "family": "mlp", "label": "MLP up projection", "input": "norm_post", "heads": None, "head_axis": None},
    "down_proj": {"part": "mlp.down_proj", "family": "mlp", "label": "MLP down projection", "input": "act", "heads": None, "head_axis": None},
    "logits": {"part": None, "family": "unembedding", "label": "Unembedding / logits", "input": "final", "heads": None, "head_axis": None},
}

_ALIASES = {
    "q": "q_proj", "query": "q_proj", "q_proj": "q_proj", "wq": "q_proj",
    "k": "k_proj", "key": "k_proj", "k_proj": "k_proj", "wk": "k_proj",
    "v": "v_proj", "value": "v_proj", "v_proj": "v_proj", "wv": "v_proj",
    "o": "o_proj", "out": "o_proj", "output": "o_proj", "o_proj": "o_proj",
    "gate": "gate_proj", "gate_proj": "gate_proj",
    "up": "up_proj", "up_proj": "up_proj",
    "down": "down_proj", "down_proj": "down_proj",
    "logits": "logits", "unembed": "logits", "unembedding": "logits", "lm_head": "logits",
}

_PROJ_ALIASES = {
    "q": "q_proj", "q_proj": "q_proj",
    "k": "k_proj", "k_proj": "k_proj",
    "v": "v_proj", "v_proj": "v_proj",
}

# Operations captured for the QKV inspector (the norm capture default stays unchanged).
CAPTURE_OPS = {
    "embed", "position_embed", "embed_add", "resid_pre", "input_norm",
    "qkv_proj", "q_proj", "q_reshape", "rope_q", "q",
    "k_proj", "k_reshape", "rope_k", "k",
    "v_proj", "v_reshape", "v",
    "cache_write_k", "cache_write_v", "k_permute", "v_permute",
    "cache_read_k", "cache_read_v", "kv_expand_k", "kv_expand_v",
    "scores", "z", "o_proj", "attn_out",
    "post_attention_norm", "gate_proj", "up_proj", "gate_activation",
    "mlp_product", "act", "down_proj", "mlp_out",
    "final_norm", "final", "logits",
}


class QkvError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> QkvError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return QkvError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    import hashlib
    import json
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


def _safe_list(v: torch.Tensor) -> list[Any]:
    return [_jnum(x) for x in v.detach().to("cpu").reshape(-1).tolist()]


def _finite_number(raw: Any, field: str, *, default: float | None = None) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field} is required", reason="missing_parameter", field=field)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    try:
        val = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except Exception:
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field} must be finite", reason="nonfinite_value", field=field)
    return val


def _int_value(raw: Any, field: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field} is required", reason="missing_parameter", field=field)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
    if isinstance(raw, str):
        s = raw.strip()
        if not s.lstrip("+-").isdigit():
            raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
        val = int(s)
    elif isinstance(raw, int):
        val = int(raw)
    elif isinstance(raw, float) and raw.is_integer():
        val = int(raw)
    else:
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{field}={val} must be >= {min_v}", reason="value_out_of_range", field=field, value=val)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{field}={val} must be <= {max_v}", reason="value_out_of_range", field=field, value=val)
    return val


def _norm_projection(raw: Any, default: str = "q_proj") -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    proj = _ALIASES.get(key)
    if proj is None:
        raise _err(
            "invalid_request", f"unknown linear map {raw!r}",
            reason="unknown_projection", field="projection", allowed=list(LINEAR_OPS),
        )
    return proj


def _slot_table(model: Any, knobs: Mapping[str, Any]) -> list[dict[str, Any]]:
    plan_fn = getattr(model, "graph_plan", None)
    if callable(plan_fn):
        try:
            plan = list(plan_fn(knobs))
            active_fn = getattr(model, "graph_active", None)
            if plan or (callable(active_fn) and active_fn(knobs)):
                return [
                    {"slot": int(p["slot"]), "layer": int(p["source"]), "occurrence": int(p["occurrence"])}
                    for p in plan
                ]
        except Exception:
            pass
    order = knobs.get("layer_order")
    if not isinstance(order, Sequence) or isinstance(order, (str, bytes)) or not list(order):
        order = list(range(int(model.L)))
    out: list[dict[str, Any]] = []
    seen: dict[int, int] = {}
    for s, li in enumerate(list(order)):
        li = int(li)
        occ = seen.get(li, 0)
        seen[li] = occ + 1
        out.append({"slot": s, "layer": li, "occurrence": occ})
    return out


def _resolve_slot(slots: Sequence[Mapping[str, Any]], raw: Any, *, default: int = 0) -> dict[str, Any]:
    slot = _int_value(raw, "slot", default=default, min_v=0)
    if not slots or slot >= len(slots):
        raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
    return dict(slots[slot])


def _layer_for_slot(slots: Sequence[Mapping[str, Any]], slot: int) -> tuple[int, int]:
    if slot < 0 or slot >= len(slots):
        return -1, 0
    return int(slots[slot]["layer"]), int(slots[slot]["occurrence"])


def _vec_summary(v: torch.Tensor | None) -> dict[str, Any] | None:
    if v is None:
        return None
    x = v.detach().to("cpu").float()
    if x.numel() == 0:
        return {"numel": 0, "all_finite": True, "note": "empty vector"}
    xd = x.double()
    l2 = float(torch.linalg.vector_norm(xd).item())
    finite = bool(torch.isfinite(xd).all().item())
    out = {
        "numel": int(x.numel()),
        "l2_norm": _jnum(l2),
        "rms": _jnum(float(torch.sqrt((xd * xd).mean()).item())),
        "max_abs": _jnum(float(xd.abs().max().item())) if finite else ("inf" if bool(torch.isinf(xd).any()) else None),
        "min": _jnum(float(xd.min().item())) if finite else None,
        "max": _jnum(float(xd.max().item())) if finite else None,
        "mean": _jnum(float(xd.mean().item())) if finite else None,
        "sum": _jnum(float(xd.sum().item())) if finite else None,
        "all_finite": finite,
        "zero_norm": bool(l2 == 0.0),
        "nonfinite_count": int((~torch.isfinite(xd)).sum().item()),
    }
    return out


def _tensor_key_slot_for_projection(op: str, slot: int) -> tuple[str, int]:
    return (str(op), -1 if op == "logits" else int(slot))


def _split_edit_selection(params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    p = dict(params or {})
    edit_raw = p.get("edit")
    if isinstance(edit_raw, Mapping):
        edit = dict(edit_raw)
    else:
        edit = {k: v for k, v in p.items() if k not in ("inspect",)}
    inspect = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {}
    if not inspect:
        inspect = {k: v for k, v in p.items() if k in ("projection", "slot", "token", "head", "dim", "out_coord", "coord", "term_offset", "term_limit", "vector_offset", "vector_limit")}
    return edit, inspect


@dataclass
class QkvState:
    """Isolated virtual activation edits (never mutate live model/session)."""

    edits: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "QkvState":
        return QkvState(edits=copy.deepcopy(self.edits))

    def summary(self) -> dict[str, Any]:
        return {
            "edits": copy.deepcopy(self.edits),
            "edit_count": len(self.edits),
        }


def _apply_scalar(old: float, mode: str, value: float) -> float:
    if mode == "set":
        new = float(value)
    elif mode == "delta":
        new = float(old) + float(value)
    elif mode == "multiply":
        new = float(old) * float(value)
    else:
        raise _err("invalid_request", f"unknown edit mode {mode!r}", reason="unknown_edit_mode")
    if not math.isfinite(new):
        raise _err("invalid_request", "edit produced a nonfinite value", reason="nonfinite_result")
    return new


def _apply_tensor_coord(tensor: torch.Tensor, index: tuple[int, ...], mode: str, value: float) -> torch.Tensor:
    old = float(tensor[index].item())
    new = _apply_scalar(old, mode, value)
    out = tensor.clone()
    out[index] = torch.tensor(new, dtype=out.dtype, device=out.device)
    return out


def _edit_label(ed: Mapping[str, Any]) -> str:
    proj = ed.get("projection")
    if ed["kind"] == "product_input":
        return f"product input · {proj} X[{ed['token']}, {ed['coord']}] {ed['mode']} {ed['value']:g}"
    stage = ed.get("stage")
    if ed.get("axes_kind") == "head_dim":
        head = ed.get("head")
        dim = ed.get("dim")
        return f"projected coordinate · {proj} {stage} [{ed['token']}, head {head}, dim {dim}] {ed['mode']} {ed['value']:g}"
    return f"projected coordinate · {proj} {stage} [{ed['token']}, {ed['coord']}] {ed['mode']} {ed['value']:g}"


def _ops_for_logits_capture(projection: str, state: QkvState | None) -> str:
    if projection == "logits":
        return "all"
    for ed in (state.edits if state else []):
        if ed.get("operation") == "logits" or ed.get("projection") == "logits":
            return "all"
    return "last"


class QkvEngine:
    """Authoritative matmul + grouped-head inspection over the real model."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok

    # ------------------------------------------------------------------ binding
    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        s, m = self.s, self.m
        try:
            seq = str(s.sequence_fingerprint())
        except Exception:
            seq = ""
        head = int(getattr(m, "H", 0) or 0)
        hkv = int(getattr(m, "Hkv", 0) or 0)
        out = {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "sequence": seq,
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "run_id": getattr(s, "run_id", None),
            "model_version": int(getattr(m, "version", 0)),
            "norm_kind": Norm._norm_kind(m),
            "heads": head,
            "kv_heads": hkv,
            "d_head": int(getattr(m, "dh", 0) or 0),
            "head_mapping_kind": self._mapping_kind(),
        }
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def _mapping_kind(self) -> str:
        H, Hkv = int(self.m.H), int(self.m.Hkv)
        if Hkv == H:
            return "ordinary_multi_head"
        if Hkv == 1:
            return "multi_query"
        return "grouped_query"

    def _rep(self) -> int:
        H, Hkv = int(self.m.H), int(self.m.Hkv)
        if Hkv <= 0 or H <= 0 or H % Hkv != 0:
            raise _err("invalid_request", f"unsupported head layout H={H}, Hkv={Hkv}", reason="invalid_head_layout", H=H, Hkv=Hkv)
        return H // Hkv

    # ------------------------------------------------------------------ capture
    def _capture_for_state(self, state: QkvState | None, *, projection: str = "q_proj") -> dict[str, Any]:
        st = state or QkvState()
        log: dict[str, Any] = {"inputs": [], "projected": [], "edited_inputs": {}}

        def _match_base(info: Mapping[str, Any], ed: Mapping[str, Any]) -> bool:
            if int(info.get("slot", -1)) != int(ed["slot"]):
                return False
            if int(info.get("source_layer", -1)) != int(ed["layer"]):
                return False
            if int(info.get("occurrence", 0)) != int(ed["occurrence"]):
                return False
            return True

        def input_edit(info: Mapping[str, Any], x: torch.Tensor) -> torch.Tensor:
            op = str(info.get("operation") or "")
            out = x
            row_tokens = info.get("row_tokens")
            for ed in st.edits:
                if ed.get("kind") != "product_input":
                    continue
                target_op = str(ed.get("operation") or "")
                fused_ok = (
                    op == "qkv_proj" and bool(getattr(self.m, "fused_qkv", False))
                    and target_op in ("q_proj", "k_proj", "v_proj")
                )
                if op != target_op and not fused_ok:
                    continue
                if not _match_base(info, ed):
                    continue
                if x.dim() == 3:
                    local_tok = int(ed["token"])
                    if row_tokens is not None:
                        rt = list(row_tokens)
                        if int(ed["token"]) not in rt:
                            continue
                        local_tok = rt.index(int(ed["token"]))
                    if local_tok < 0 or local_tok >= x.shape[1]:
                        continue
                    coord = int(ed["coord"])
                    if coord < 0 or coord >= x.shape[2]:
                        continue
                    idx = (0, local_tok, coord)
                elif x.dim() == 2:
                    if op != "logits":
                        # Generic 2-D token-stripped edge: row 0 only.
                        if int(ed["token"]) != 0:
                            continue
                        idx = (0, int(ed["coord"]))
                    else:
                        rt = list(row_tokens or [])
                        if rt and int(ed["token"]) not in rt:
                            continue
                        idx = (0, int(ed["coord"]))
                else:
                    continue
                out = _apply_tensor_coord(out, idx, str(ed["mode"]), float(ed["value"]))
                log["inputs"].append({
                    "edit_id": ed.get("id"), "operation": op, "slot": int(info.get("slot", -1)),
                    "layer": int(info.get("source_layer", -1)), "occurrence": int(info.get("occurrence", 0)),
                    "token": int(ed["token"]), "coord": int(ed["coord"]), "mode": ed["mode"], "value": ed["value"],
                })
            if out is not x:
                t = out.detach().to("cpu").clone()
                if t.dim() >= 2 and int(t.shape[0]) == 1:
                    t = t[0]
                log["edited_inputs"][(op, int(info.get("slot", -1)))] = t
            return out

        def edit_hook(info: Mapping[str, Any], tensor: torch.Tensor) -> torch.Tensor:
            if str(info.get("timing") or "") != "after":
                return tensor
            op = str(info.get("operation") or "")
            out = tensor
            for ed in st.edits:
                if ed.get("kind") != "projected" or ed.get("operation") != op:
                    continue
                if not _match_base(info, ed):
                    continue
                token = int(ed["token"])
                if out.dim() == 4:
                    # [B, T, head, d_head]
                    if token < 0 or token >= out.shape[1]:
                        continue
                    h_eff = int(ed.get("head_eff", ed.get("head", 0)))
                    dim = int(ed.get("dim", 0))
                    if h_eff < 0 or h_eff >= out.shape[2] or dim < 0 or dim >= out.shape[3]:
                        continue
                    idx = (0, token, h_eff, dim)
                elif out.dim() == 3:
                    if op == "logits":
                        if token < 0 or token >= out.shape[1]:
                            continue
                        coord = int(ed["coord"])
                        if coord < 0 or coord >= out.shape[2]:
                            continue
                        idx = (0, token, coord)
                    else:
                        if token < 0 or token >= out.shape[1]:
                            continue
                        coord = int(ed["coord"])
                        if coord < 0 or coord >= out.shape[2]:
                            continue
                        idx = (0, token, coord)
                elif out.dim() == 2:
                    if op == "logits":
                        coord = int(ed["coord"])
                        if coord < 0 or coord >= out.shape[1]:
                            continue
                        idx = (0, coord)
                    else:
                        continue
                else:
                    continue
                out = _apply_tensor_coord(out, idx, str(ed["mode"]), float(ed["value"]))
                log["projected"].append({
                    "edit_id": ed.get("id"), "operation": op, "slot": int(info.get("slot", -1)),
                    "layer": int(info.get("source_layer", -1)), "occurrence": int(info.get("occurrence", 0)),
                    "index": list(idx), "mode": ed["mode"], "value": ed["value"],
                })
            return out

        cap = Norm.capture_forward(
            self.s, self.m,
            capture_ops=CAPTURE_OPS,
            input_edit=input_edit,
            edit_hook=edit_hook,
            logits_mode=_ops_for_logits_capture(projection, st),
        )
        cap["edited_inputs"] = log["edited_inputs"]
        cap["edit_log"] = log
        return cap

    # ------------------------------------------------------------------ parsing
    def _parse_selection(
        self,
        params: Mapping[str, Any] | None,
        cap: Mapping[str, Any],
        *,
        defaults: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        d = dict(defaults or {})
        model = self.m
        slots = cap["slots"]
        T = int(cap["context_len"])
        projection = _norm_projection(p.get("projection", p.get("op", d.get("projection", "q_proj"))), "q_proj")
        self._check_projection_supported(projection)
        token = _int_value(p.get("token", p.get("token_index", d.get("token"))), "token", default=T - 1, min_v=0)
        if token >= T:
            raise _err("invalid_request", f"token {token} is outside context length {T}", reason="token_out_of_range", token=token, context_length=T)
        if slots:
            slot_raw = p.get("slot", d.get("slot", 0))
            slot_geom = _resolve_slot(slots, slot_raw, default=0)
            slot = int(slot_geom["slot"])
            layer = int(slot_geom["layer"])
            occ = int(slot_geom["occurrence"])
        else:
            slot, layer, occ = -1, -1, 0
        H, Hkv, dh = int(model.H), int(model.Hkv), int(model.dh)
        rep = self._rep()
        head = _int_value(p.get("head", d.get("head")), "head", default=0, min_v=0, max_v=H - 1)
        kv_head = head // rep
        dim = _int_value(p.get("dim", p.get("d_head", d.get("dim"))), "dim", default=0, min_v=0, max_v=dh - 1)
        out_dim = self._out_dim(projection)
        if p.get("out_coord") is not None or p.get("coord") is not None:
            out_coord = _int_value(p.get("out_coord", p.get("coord")), "out_coord", min_v=0, max_v=out_dim - 1)
        else:
            out_coord = _int_value(d.get("out_coord"), "out_coord", default=None, min_v=0, max_v=out_dim - 1) if d.get("out_coord") is not None else None
            if out_coord is None:
                if projection == "q_proj":
                    out_coord = head * dh + dim
                elif projection in ("k_proj", "v_proj"):
                    out_coord = kv_head * dh + dim
                else:
                    out_coord = 0
        out_coord = int(out_coord)
        if out_coord >= out_dim:
            raise _err("invalid_request", f"out_coord {out_coord} outside [0, {out_dim})", reason="coord_out_of_range", coord=out_coord, out_dim=out_dim)
        in_dim = self._in_dim(projection, model)
        in_coord = _int_value(p.get("in_coord", p.get("input_coord", d.get("in_coord"))), "in_coord", default=0, min_v=0, max_v=in_dim - 1)
        term_offset = _int_value(p.get("term_offset"), "term_offset", default=0, min_v=0)
        term_limit = _int_value(p.get("term_limit", p.get("limit")), "term_limit", default=16, min_v=1, max_v=200)
        vector_offset = _int_value(p.get("vector_offset", p.get("offset")), "vector_offset", default=0, min_v=0)
        vector_limit = _int_value(p.get("vector_limit"), "vector_limit", default=32, min_v=1, max_v=256)
        value_source = str(p.get("value_source", d.get("value_source", "auto")) or "auto").strip().lower()
        if value_source not in ("auto", "computed", "cache"):
            raise _err("invalid_request", f"unknown value_source {value_source!r}", reason="invalid_value_source")
        event_index = None
        ev_raw = p.get("event_index")
        if ev_raw is not None and str(ev_raw).strip() != "":
            event_index = _int_value(ev_raw, "event_index", min_v=0)
        return {
            "projection": projection, "slot": slot, "layer": layer, "occurrence": occ,
            "token": token, "head": head, "kv_head": kv_head, "dim": dim,
            "out_coord": out_coord, "in_coord": in_coord,
            "term_offset": term_offset, "term_limit": term_limit,
            "vector_offset": vector_offset, "vector_limit": vector_limit,
            "value_source": value_source, "event_index": event_index,
            "context_len": T,
        }

    def _out_dim(self, projection: str) -> int:
        m = self.m
        if projection == "q_proj":
            return int(m.H * m.dh)
        if projection in ("k_proj", "v_proj"):
            return int(m.Hkv * m.dh)
        if projection in ("o_proj", "down_proj"):
            return int(m.d)
        if projection in ("gate_proj", "up_proj"):
            return int(m.ff)
        return int(m.V)

    def _in_dim(self, projection: str, model: Any) -> int:
        if projection == "o_proj":
            return int(model.H * model.dh)
        if projection in ("gate_proj", "up_proj"):
            return int(model.d)
        if projection == "down_proj":
            return int(model.ff)
        if projection == "logits":
            return int(model.d)
        return int(model.d)

    # ---------------------------------------------------------------- weight/input
    def _check_projection_supported(self, projection: str) -> None:
        if projection == "gate_proj" and not bool(getattr(self.m, "supports_gate", True)):
            raise _err(
                "unsupported_model_policy",
                "gate_proj is unavailable: GPT-2 has a plain MLP (c_fc -> GELU -> c_proj) with no gate projection or gated formula",
                reason="gate_unavailable", projection="gate_proj",
                model_policy=getattr(self.m, "family", "unknown"),
                detail=str(getattr(self.m, "gate_disabled_reason", "") or "plain MLP has no gate"),
            )

    def _projection_spec(self, projection: str, layer: int, W: Mapping[str, torch.Tensor]) -> dict[str, Any] | None:
        fn = getattr(self.m, "projection_spec", None)
        if not callable(fn):
            return None
        try:
            return fn(int(layer), projection, W)
        except Exception:
            return None

    def _weight_key(self, projection: str, layer: int, W: Mapping[str, torch.Tensor]) -> str:
        spec = self._projection_spec(projection, layer, W)
        if spec is not None:
            return str(spec["weight_key"])
        if projection == "logits":
            if "lm_head.weight" in W:
                return "lm_head.weight"
            return "model.embed_tokens.weight"
        part = _OP_INFO[projection]["part"]
        return f"model.layers.{int(layer)}.{part}.weight"

    def _bias_key(self, projection: str, layer: int, W: Mapping[str, torch.Tensor]) -> str | None:
        spec = self._projection_spec(projection, layer, W)
        if spec is not None:
            return spec.get("bias_key")
        if projection == "logits":
            return "lm_head.bias" if "lm_head.bias" in W else None
        part = _OP_INFO[projection]["part"]
        key = f"model.layers.{int(layer)}.{part}.bias"
        return key if key in W else None

    def _input_tensor(
        self, cap: Mapping[str, Any], projection: str, slot: int
    ) -> tuple[torch.Tensor | None, str, str]:
        tensors = cap["tensors"]
        if projection in ("q_proj", "k_proj", "v_proj"):
            key = ("input_norm", slot)
            if key in tensors:
                return tensors[key], "input_norm", "pre-attention normalization output (X)"
            key = ("resid_pre", slot)
            if key in tensors:
                return tensors[key], "resid_pre", "residual pre (norms disabled; X = resid_pre)"
            return None, "input_norm", "input tensor unavailable"
        if projection == "o_proj":
            z = tensors.get(("z", slot))
            if z is None:
                return None, "z", "z unavailable"
            if z.dim() == 3:
                return z.reshape(z.shape[0], -1), "z.reshape", "z flattened from [token, head, d_head] to [token, H*d_head] (reshape view)"
            return z, "z", "z output (X)"
        if projection in ("gate_proj", "up_proj"):
            key = ("post_attention_norm", slot)
            if key in tensors:
                return tensors[key], "post_attention_norm", "post-attention normalization output (X)"
            key = ("resid_mid", slot)
            if key in tensors:
                return tensors[key], "resid_mid", "residual mid (norms disabled; X = resid_mid)"
            return None, "post_attention_norm", "input tensor unavailable"
        if projection == "down_proj":
            act = tensors.get(("act", slot))
            if act is None:
                return None, "act", "act unavailable"
            return act, "act", "MLP activation product act(gate)*up (X)"
        if projection == "logits":
            hf = tensors.get(("final", -1))
            if hf is None:
                return None, "final", "final norm hidden state unavailable"
            return hf, "final", "final norm/hook output hf (X)"
        return None, "", "unsupported projection"

    # --------------------------------------------------------------- matmul block
    def _matmul_block(self, cap: Mapping[str, Any], sel: Mapping[str, Any], state: QkvState | None = None) -> dict[str, Any]:
        model = self.m
        projection = str(sel["projection"])
        slot = int(sel["slot"])
        layer = int(sel["layer"])
        occ = int(sel["occurrence"])
        token = int(sel["token"])
        out_coord = int(sel["out_coord"])
        in_coord = int(sel["in_coord"])
        T = int(cap["context_len"])
        tensors = cap["tensors"]
        W = cap["weights"]
        w_key = self._weight_key(projection, layer, W)
        if w_key not in W:
            raise _err("not_found", f"weight {w_key} missing from model", status=404, reason="weight_missing", weight=w_key)
        spec = self._projection_spec(projection, layer, W)
        if spec is not None:
            Wt = spec["weight_view"].detach().to("cpu").float()
            stored_tensor = W[w_key]
            bias_key = spec.get("bias_key")
            bias_view = spec.get("bias_view")
            if bias_view is not None:
                bias_view = bias_view.detach().to("cpu").float()
        else:
            Wt = W[w_key].detach().to("cpu").float()
            stored_tensor = W[w_key]
            bias_key = self._bias_key(projection, layer, W)
            bias_view = W[bias_key].detach().to("cpu").float() if bias_key is not None else None
        out_dim, in_dim = int(Wt.shape[0]), int(Wt.shape[1])
        if out_coord < 0 or out_coord >= out_dim:
            raise _err("invalid_request", f"out_coord {out_coord} outside [0, {out_dim})", reason="coord_out_of_range", coord=out_coord, out_dim=out_dim)
        if in_coord < 0 or in_coord >= in_dim:
            raise _err("invalid_request", f"in_coord {in_coord} outside [0, {in_dim})", reason="coord_out_of_range", coord=in_coord, in_dim=in_dim)
        # Input X: prefer an edited input tensor captured by an isolated product-input edit.
        edit_key = ("logits", -1) if projection == "logits" else (projection, slot)
        edited = (cap.get("edited_inputs") or {}).get(edit_key)
        if edited is not None:
            x_tensor, x_source_op, x_note = edited, "isolated_edited_input", "X after isolated product-input edit (derived candidate input used by the projection)"
        else:
            x_tensor, x_source_op, x_note = self._input_tensor(cap, projection, slot)
        if x_tensor is None:
            raise _err("stale", f"input tensor for {projection} at slot {slot} was not captured", status=409, reason="capture_missing")
        x_tensor = x_tensor.detach().to("cpu").float()
        if x_tensor.dim() != 2 or x_tensor.shape[1] != in_dim:
            raise _err("failed", f"input shape {list(x_tensor.shape)} incompatible with weight {w_key} {list(Wt.shape)}", status=500, reason="shape_mismatch")
        if token < 0 or token >= x_tensor.shape[0]:
            raise _err("invalid_request", f"token {token} outside input rows {x_tensor.shape[0]}", reason="token_out_of_range", token=token, rows=int(x_tensor.shape[0]))
        x_vec = x_tensor[token]
        w_row = Wt[out_coord]
        bias_val = None
        if bias_key is not None and bias_view is not None:
            if out_coord < bias_view.numel():
                bias_val = float(bias_view[out_coord].item())
        scale = float(cap["knobs"].get("unembed_scale", 1.0)) if projection == "logits" else 1.0
        # Full product terms in derived float64; actual output from captured model tensor.
        x64 = x_vec.double()
        w64 = w_row.double()
        prods64 = x64 * w64
        # Sorted signed contributions: descending |contribution|, optional bias included.
        contribs: list[torch.Tensor] = [prods64]
        term_kinds = ["product"] * in_dim
        if bias_val is not None:
            bias_term = torch.tensor([float(bias_val)], dtype=torch.float64)
            contribs.append(bias_term)
            term_kinds.append("bias")
        all_contrib = torch.cat(contribs, 0) if len(contribs) > 1 else prods64
        order = torch.argsort(all_contrib.abs(), descending=True, stable=True)
        sorted_contrib = all_contrib[order]
        cumsum = torch.cumsum(sorted_contrib, 0)
        total_terms = int(all_contrib.numel())
        full_sum = float(all_contrib.sum().item())
        offset = int(sel["term_offset"])
        limit = int(sel["term_limit"])
        items: list[dict[str, Any]] = []
        for pos in range(offset, min(offset + limit, total_terms)):
            orig = int(order[pos].item())
            kind = "bias" if orig >= in_dim else "product"
            if kind == "product":
                xv = float(x_vec[orig].item())
                wv = float(w_row[orig].item())
                contribution = float(sorted_contrib[pos].item())
                items.append({
                    "rank": pos + 1, "kind": "product", "input_index": orig,
                    "x": _jnum(xv), "weight": _jnum(wv),
                    "weight_index": [out_coord, orig],
                    "contribution": _jnum(contribution), "abs_contribution": _jnum(abs(contribution)),
                    "sign": 1 if contribution > 0 else (-1 if contribution < 0 else 0),
                    "cumulative_sum": _jnum(float(cumsum[pos].item())),
                    "cumulative_sum_exact": _exact(float(cumsum[pos].item())),
                })
            else:
                contribution = float(sorted_contrib[pos].item())
                items.append({
                    "rank": pos + 1, "kind": "bias", "input_index": None,
                    "x": None, "weight": None, "weight_index": None,
                    "contribution": _jnum(contribution), "abs_contribution": _jnum(abs(contribution)),
                    "sign": 1 if contribution > 0 else (-1 if contribution < 0 else 0),
                    "cumulative_sum": _jnum(float(cumsum[pos].item())),
                    "cumulative_sum_exact": _exact(float(cumsum[pos].item())),
                })
        page_sum = float(sum(float(i["contribution"]) for i in items if isinstance(i["contribution"], (int, float))))
        omitted_count = max(0, total_terms - len(items))
        omitted_sum = full_sum - page_sum if omitted_count > 0 else 0.0
        full_float32 = float(prods64.to(torch.float32).sum().item()) + (float(bias_val) if bias_val is not None else 0.0)
        derived_scaled = full_sum * scale
        # actual captured output
        actual = None
        actual_tensor = None
        if projection == "logits":
            actual_tensor = tensors.get(("logits", -1))
            if actual_tensor is not None:
                if actual_tensor.dim() == 2:
                    if token == T - 1 or actual_tensor.shape[0] > token:
                        actual = float(actual_tensor[token, out_coord].item()) if token < actual_tensor.shape[0] else None
                elif actual_tensor.dim() == 1 and token == T - 1:
                    actual = float(actual_tensor[out_coord].item())
        else:
            actual_tensor = tensors.get((projection, slot))
            if actual_tensor is not None and actual_tensor.dim() >= 2 and token < actual_tensor.shape[0] and out_coord < actual_tensor.shape[-1]:
                actual = float(actual_tensor[token, out_coord].item())
        residual = None
        if actual is not None and math.isfinite(actual) and math.isfinite(derived_scaled):
            residual = float(actual) - float(derived_scaled)
        eps32 = float(torch.finfo(torch.float32).eps)
        sum_abs = float(all_contrib.abs().sum().item()) * abs(scale)
        tol = max(1e-6, eps32 * max(1.0, sum_abs) * 4.0)
        within = bool(residual is not None and abs(residual) <= tol)
        # x values page
        v_off, v_lim = int(sel["vector_offset"]), int(sel["vector_limit"])
        x_page = [{"index": i, "value": _jnum(float(x_vec[i].item()))} for i in range(v_off, min(v_off + v_lim, in_dim))]
        w_page = [{"index": i, "value": _jnum(float(w_row[i].item()))} for i in range(v_off, min(v_off + v_lim, in_dim))]
        if spec is not None:
            stored_shape = [int(x) for x in spec.get("stored_shape") or list(stored_tensor.shape)]
            stored_axes = list(spec.get("stored_axes") or ["in", "out"])
            stored_strides = [int(s) for s in stored_tensor.stride()]
            w_strides = stored_strides
            w_t_strides = [int(s) for s in stored_tensor.transpose(0, 1).stride()]
            transpose_shape = [in_dim, out_dim]
            transpose_axes = ["in", "out"]
            weight_note = (
                f"stored {w_key} has Conv1D [in, out] shape {stored_shape}; canonical view is [out, in] "
                f"(transposed and/or sliced) so each term is X[token, i] * W_view[out_coord, i]"
                if spec.get("orientation") == "conv1d_in_out" else
                f"stored {w_key} has row-out shape {stored_shape}; each term is X[token, i] * W[out_coord, i]"
            )
            if spec.get("fused") and spec.get("slice"):
                weight_note += f"; {projection} is the fused {spec['slice']['name']} slice {spec['slice']['range']} of {w_key}"
        else:
            stored_shape = [out_dim, in_dim]
            stored_axes = ["out", "in"]
            stored_strides = [int(s) for s in stored_tensor.stride()]
            w_strides = stored_strides
            w_t_strides = [int(s) for s in stored_tensor.transpose(0, 1).stride()]
            transpose_shape = [in_dim, out_dim]
            transpose_axes = ["in", "out"]
            weight_note = "stored W is [out, in]; the product uses its transpose view W.T so each term is X[token, i] * W[out_coord, i]"
        bias_block = {
            "present": bias_key is not None,
            "key": bias_key,
            "value": _jnum(bias_val) if bias_val is not None else None,
            "included_as_term": bias_val is not None,
            "fused_slice": (spec.get("slice") if spec is not None else None),
            "note": ("optional stored bias is added once after the dot product and appears as a signed bias term" +
                     (" (sliced from fused bias)" if spec is not None and spec.get("slice") else "")) if bias_key else "no stored bias parameter for this linear map",
        }
        if spec is not None and spec.get("orientation") == "conv1d_in_out":
            formula = {
                "q_proj": "q = (X @ c_attn.weight + c_attn.bias)[..., 0:d] -> reshape [token, head, d_head]",
                "k_proj": "k = (X @ c_attn.weight + c_attn.bias)[..., d:2d] -> reshape [token, head, d_head]",
                "v_proj": "v = (X @ c_attn.weight + c_attn.bias)[..., 2d:3d] -> reshape [token, head, d_head]",
                "o_proj": "attn_out = z.reshape(token, H*d_head) @ c_proj.weight + c_proj.bias",
                "up_proj": "up = X @ c_fc.weight + c_fc.bias (plain MLP; no gate projection)",
                "down_proj": "mlp_out = act @ c_proj.weight + c_proj.bias",
                "logits": "logits = (hf @ wte.weight.T) * unembed_scale (tied LM head, no bias)",
            }.get(projection, "Y = X @ stored_W (+ optional bias)")
        elif projection == "logits":
            formula = "logits = (X @ lm_head.T (+ optional bias)) * unembed_scale"
        elif projection in QKV_LINEAR:
            formula = "projected = X @ stored_W.T (+ optional bias) -> reshape [token, head, d_head]"
        elif projection == "o_proj":
            formula = "attn_out = z.reshape(token, H*d_head) @ stored_W.T"
        elif projection in ("gate_proj", "up_proj"):
            formula = f"{projection} = X @ stored_W.T"
        elif projection == "down_proj":
            formula = "mlp_out = act @ stored_W.T"
        else:
            formula = "Y = X @ stored_W.T (+ optional bias)"
        if projection == "logits":
            input_axes = ["token", "hidden"]
            output_axes = ["token", "vocab"]
            emb_key = model.embed_weight_key() if callable(getattr(model, "embed_weight_key", None)) else "model.embed_tokens.weight"
            weight_scope_text = "unembedding weight rows are vocabulary logits; tied to embedding storage" if w_key == emb_key else "independent lm_head weight rows for each vocabulary logit"
        elif projection in QKV_LINEAR:
            hcount = int(model.H) if projection == "q_proj" else int(model.Hkv)
            head_n = int(model.dh)
            input_axes = ["token", "hidden"]
            output_axes = ["token", "head*d_head"]
            if spec is not None and spec.get("fused"):
                weight_scope_text = (
                    f"{projection} is the {spec['slice']['name']} output slice {spec['slice']['range']} of fused {w_key}; "
                    f"its {out_dim} output rows map to {hcount} {'query' if projection == 'q_proj' else 'KV'} head(s); "
                    "the fused projection is computed once per token from the same normalized input X"
                )
            else:
                weight_scope_text = (
                    f"{projection} weight rows [{head_n} per {'query' if projection == 'q_proj' else 'KV'} head] "
                    f"produce {hcount} {'query' if projection == 'q_proj' else 'shared KV'} head(s); rows are mapped by head row-slice and never shared across independent query heads"
                )
        elif projection == "o_proj":
            input_axes = ["token", "head*d_head"]
            output_axes = ["token", "hidden"]
            weight_scope_text = "o_proj weight columns consume concatenated per-head z slices; each query head owns a d_head column slice"
        elif projection in ("gate_proj", "up_proj"):
            input_axes = ["token", "hidden"]
            output_axes = ["token", "ff"]
            weight_scope_text = ("plain GPT-2 MLP: c_fc produces the activation input; there is no gate projection" if spec is not None and not bool(getattr(model, "supports_gate", True)) else "MLP channel rows are independent; each output row is one feed-forward channel")
        elif projection == "down_proj":
            input_axes = ["token", "ff"]
            output_axes = ["token", "hidden"]
            weight_scope_text = "down_proj columns consume activation channels; rows write hidden coordinates"
        else:
            input_axes = ["token", "hidden"]
            output_axes = ["token", "out"]
            weight_scope_text = ""
        matmul = {
            "operation": projection,
            "label": _OP_INFO[projection]["label"],
            "family": _OP_INFO[projection]["family"],
            "formula": formula,
            "selected_token": token,
            "selected_output_coord": out_coord,
            "selected_output_index": [token, out_coord],
            "selected_output_axes": ["token", output_axes[-1]],
            "input": {
                "source_operation": x_source_op,
                "edited_candidate": bool(edited is not None),
                "shape": [int(x_tensor.shape[0]), int(x_tensor.shape[1])],
                "axes": input_axes,
                "token": token,
                "x_summary": _vec_summary(x_vec),
                "selected_input_coord": in_coord,
                "selected_input_value": _jnum(float(x_vec[in_coord].item())),
                "values_offset": v_off,
                "values_limit": v_lim,
                "values_total": in_dim,
                "values": x_page,
                "note": x_note,
                "edit_candidate_values": _jnum(float(x_vec[in_coord].item())) if edited is not None else None,
            },
            "weight": {
                "key": w_key,
                "stored_shape": stored_shape,
                "stored_axes": stored_axes,
                "stored_strides": stored_strides,
                "transpose_operation": "W.T" if spec is None or spec.get("orientation") != "conv1d_in_out" else "stored [in, out] Conv1D viewed as [out, in] (transpose/slice)",
                "transpose_shape": transpose_shape,
                "transpose_axes": transpose_axes,
                "transpose_strides": w_t_strides,
                "transpose_is_logical_view": True,
                "canonical_view_shape": [out_dim, in_dim],
                "orientation": (spec.get("orientation") if spec is not None else "linear_out_in"),
                "fused": bool(spec.get("fused")) if spec is not None else False,
                "fused_slice": (spec.get("slice") if spec is not None else None),
                "stored_dtype": str(stored_tensor.dtype).replace("torch.", ""),
                "selected_output_row": out_coord,
                "selected_input_col": in_coord,
                "selected_cell_value": _jnum(float(Wt[out_coord, in_coord].item())),
                "row_summary": _vec_summary(w_row),
                "row_values_offset": v_off,
                "row_values_limit": v_lim,
                "row_values_total": in_dim,
                "row_values": w_page,
                "tied": bool(projection == "logits" and w_key == (model.embed_weight_key() if callable(getattr(model, "embed_weight_key", None)) else "model.embed_tokens.weight")),
                "bias": bias_block,
                "weight_scope": weight_scope_text,
                "note": weight_note,
            },
            "terms": {
                "sorted_by": "abs_contribution_desc (stable ties by stored index; optional bias included)",
                "offset": offset,
                "limit": limit,
                "total": total_terms,
                "reduction_length": in_dim,
                "bias_included": bias_val is not None,
                "items": items,
                "page_contribution_sum": _jnum(page_sum),
                "omitted_count": omitted_count,
                "omitted_contribution_sum": _jnum(omitted_sum),
                "full_sum_float64": _jnum(full_sum),
                "full_sum_float64_exact": _exact(full_sum),
                "derived_float32_reduction": _jnum(full_float32),
                "sum_abs_contributions": _jnum(sum_abs),
                "cumulative_sum_definition": "prefix sum in displayed sorted contribution order (rank 1..); bias included as a signed contribution",
                "lazy": {
                    "reduction_length": in_dim,
                    "total_terms": total_terms,
                    "materialized_page_terms": len(items),
                    "materialized_all_terms": len(items) >= total_terms,
                    "policy": "server-side full reduction; browser receives only the requested sorted page; widen limit/offset to expand lazy wide reductions",
                },
            },
            "output": {
                "scale": _jnum(scale),
                "scale_source": "knob unembed_scale" if projection == "logits" else "1.0",
                "derived_sum_unscaled": _jnum(full_sum),
                "derived_sum_float64_exact": _exact(full_sum),
                "derived_scaled_float64": _jnum(derived_scaled),
                "derived_scaled_float64_exact": _exact(derived_scaled),
                "derived_float32_reduction_scaled": _jnum(full_float32 * scale),
                "actual": _jnum(actual) if actual is not None else None,
                "actual_exact": _exact(actual) if actual is not None else None,
                "actual_captured": actual is not None,
                "residual_rounding": _jnum(residual) if residual is not None else None,
                "residual_rounding_exact": _exact(residual) if residual is not None else None,
                "residual_definition": "actual captured output minus derived float64 dot sum (+bias) * scale; nonzero residual is float32 accumulation/rounding difference",
                "tolerance": {"dtype": "float32", "dtype_eps": eps32, "formula": "max(1e-6, eps32 * max(1, sum_abs_scaled) * 4)", "value": tol},
                "match_actual": within,
                "delta_derived_minus_actual": _jnum(derived_scaled - actual) if actual is not None else None,
            },
            "labels": {
                "authoritative": "product terms, contributions, cumulative sums, derived sums and actual captured output derive from Python model execution; actual output is from Model._forward_sequence",
                "derived": "derived float64 sum, sorted order, cumulative sums, residual rounding and tolerance comparison are labelled derivations",
                "bias": "optional bias is read from a stored .bias weight and added once after the product; absent bias is shown as absent, never synthesised",
                "transpose": "stored W is displayed with its [out,in] layout and the logical transpose view used by X @ W.T",
            },
        }
        matmul["trace"] = self._build_trace(cap, sel, x_tensor, W)
        # recorded event pointers if history was supplied by caller
        return matmul

    # --------------------------------------------------------------- trace chain
    def _layout_of(self, cap: Mapping[str, Any], op: str, slot: int) -> dict[str, Any] | None:
        key = (op, int(slot))
        lay = (cap.get("layouts") or {}).get(key)
        t = (cap.get("tensors") or {}).get(key)
        if t is None and lay is None:
            return None
        if lay is not None:
            shape = [int(n) for n in lay["shape"]]
            strides = [int(s) for s in lay["strides"]]
            contig = bool(lay.get("is_contiguous", True))
            if t is not None and len(shape) == len(t.shape) + 1 and shape[0] == 1:
                shape = shape[1:]
                strides = strides[1:]
            elif len(shape) >= 2 and shape[0] == 1 and t is None:
                shape = shape[1:]
                strides = strides[1:]
            return {"shape": shape, "strides": strides, "contiguous": contig, "layout_captured": True}
        if t is not None:
            return {
                "shape": [int(n) for n in t.shape],
                "strides": [int(s) for s in t.stride()],
                "contiguous": bool(t.is_contiguous()),
                "layout_captured": False,
            }
        return None

    def _trace_entry(
        self,
        cap: Mapping[str, Any],
        *,
        operation: str,
        slot: int,
        kind: str,
        input_op: str | None = None,
        input_shape: Sequence[int] | None = None,
        axes: Sequence[str] | None = None,
        mapping: str | None = None,
        note: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        lay = self._layout_of(cap, operation, slot)
        shape = lay["shape"] if lay is not None else list(input_shape or [])
        strides = lay["strides"] if lay is not None else []
        out: dict[str, Any] = {
            "operation": operation,
            "kind": kind,
            "available": lay is not None,
            "shape": shape,
            "strides": strides,
            "axes": list(axes or (cap.get("layouts", {}).get((operation, int(slot)), {}) or {}).get("axes") or []),
            "contiguous": bool(lay["contiguous"]) if lay is not None else None,
            "layout_captured": bool(lay and lay.get("layout_captured")),
        }
        if input_op is not None:
            out["input_operation"] = input_op
        if input_shape is not None:
            out["input_shape"] = [int(n) for n in input_shape]
        if mapping is not None:
            out["mapping"] = mapping
        if note is not None:
            out["note"] = note
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def _build_trace(self, cap: Mapping[str, Any], sel: Mapping[str, Any], x_tensor: torch.Tensor, W: Mapping[str, torch.Tensor]) -> list[dict[str, Any]]:
        model = self.m
        projection = str(sel["projection"])
        slot = int(sel["slot"])
        layer = int(sel["layer"])
        token = int(sel["token"])
        token_uids = list(cap.get("context_uids") or [])
        T = int(cap["context_len"])
        x_source = "input_norm" if ("input_norm", slot) in cap["tensors"] else "resid_pre"
        chain: list[dict[str, Any]] = []
        if projection in ("q_proj", "k_proj", "v_proj"):
            chain.append({
                "operation": x_source, "kind": "input", "available": ("input_norm", slot) in cap["tensors"] or ("resid_pre", slot) in cap["tensors"],
                "shape": [int(x_tensor.shape[0]), int(x_tensor.shape[1])], "strides": [int(x_tensor.stride(0)), int(x_tensor.stride(1))],
                "axes": ["token", "hidden"], "contiguous": bool(x_tensor.is_contiguous()),
                "note": f"X captured at {x_source} boundary for layer {layer} (slot {slot})",
            })
            out_dim = self._out_dim(projection)
            fused = bool(getattr(model, "fused_qkv", False))
            if fused:
                spec = self._projection_spec(projection, layer, W) or {}
                rng = (spec.get("slice") or {}).get("range") or [0, out_dim]
                chain.append(self._trace_entry(
                    cap, operation="qkv_proj", slot=slot, kind="linear", input_op=x_source,
                    input_shape=list(x_tensor.shape), axes=["token", "3*d_head"],
                    mapping="qkv = X @ c_attn.weight + c_attn.bias (GPT-2 Conv1D [in, out], output concat q|k|v)",
                    note="single fused QKV projection; q/k/v are output slices of this tensor",
                ))
                chain.append(self._trace_entry(
                    cap, operation=projection, slot=slot, kind="slice", input_op="qkv_proj",
                    input_shape=[T, 3 * int(model.d)], axes=["token", "head*d_head"],
                    mapping=f"{projection} = qkv_proj[..., {rng[0]}:{rng[1]}] (fused slice)",
                    note="slice of the fused QKV output; stored c_attn.weight uses [in, out] orientation",
                ))
            else:
                chain.append(self._trace_entry(
                    cap, operation=projection, slot=slot, kind="linear", input_op=x_source, input_shape=list(x_tensor.shape),
                    axes=["token", "head*d_head"], mapping="Y[token, head*d_head] = X[token, :] @ W_stored[head*d_head, :].T (+ optional bias)",
                    note="gather-free linear map; stored W [out,in] transposed logically to W.T",
                ))
            prefix = "q" if projection == "q_proj" else ("k" if projection == "k_proj" else "v")
            hcount = int(model.H) if projection == "q_proj" else int(model.Hkv)
            reshape_op = f"{prefix}_reshape"
            chain.append(self._trace_entry(
                cap, operation=reshape_op, slot=slot, kind="reshape", input_op=projection,
                input_shape=[T, out_dim], axes=["token", "head", "d_head"],
                mapping=f"{projection} [token, {hcount}*d_head] -> reshape -> [token, {hcount}, d_head] (stride view split)",
                note="reshape splits the flat projection row into head slices without data reordering",
            ))
            rope_op = f"rope_{prefix}"
            if bool(getattr(model, "supports_rope", True)):
                if (rope_op, slot) in cap["tensors"]:
                    chain.append(self._trace_entry(
                        cap, operation=rope_op, slot=slot, kind="positional", input_op=reshape_op,
                        input_shape=[T, hcount, int(model.dh)], axes=["token", "head", "d_head"],
                        mapping="pre-positional -> rotary pair rotation -> post-positional (for Q/K; V has no rotation)",
                        note=f"RoPE applied with theta={cap['knobs'].get('rope_theta')} scale={cap['knobs'].get('rope_scale')}",
                    ))
                else:
                    chain.append({
                        "operation": rope_op, "kind": "positional", "available": False, "shape": [T, hcount, int(model.dh)], "strides": [],
                        "axes": ["token", "head", "d_head"], "note": "positional rotation disabled (use_rope=False): pre and post positional values coincide",
                    })
                hook_input = rope_op if (rope_op, slot) in cap["tensors"] else reshape_op
                hook_note = "post-hook value consumed by cache write / attention; post-positional by default"
            else:
                chain.append({
                    "operation": "position_embed", "kind": "positional", "available": False, "shape": [T, hcount, int(model.dh)], "strides": [],
                    "axes": ["token", "head", "d_head"],
                    "note": "learned absolute position vector wpe[position] is added at embed_add before block 0; no RoPE rotation is applied to q/k",
                })
                hook_input = reshape_op
                hook_note = "post-hook value consumed by cache write / attention; no positional rotation on q/k (learned positions added at input)"
            chain.append(self._trace_entry(
                cap, operation=prefix, slot=slot, kind="hook", input_op=hook_input,
                input_shape=[T, hcount, int(model.dh)], axes=["token", "head", "d_head"],
                note=hook_note,
            ))
            if prefix in ("k", "v"):
                chain.append(self._trace_entry(
                    cap, operation=f"cache_write_{prefix}", slot=slot, kind="cache_write", input_op=prefix,
                    input_shape=[T, hcount, int(model.dh)], axes=["token", "kv_head", "d_head"],
                    note="staged value committed to the cache boundary",
                ))
                chain.append(self._trace_entry(
                    cap, operation=f"{prefix}_permute", slot=slot, kind="permute", input_op=f"cache_write_{prefix}",
                    input_shape=[T, hcount, int(model.dh)], axes=["kv_head", "token", "d_head"],
                    mapping="permute(1,0,2): [token, kv_head, d_head] -> [kv_head, token, d_head] (non-contiguous view strides swapped)",
                    note="head-major cache layout; strides swap token/kv_head axes without copying",
                ))
                concat_info = self._concat_trace_info(prefix, slot, cap)
                chain.append(concat_info)
                chain.append(self._trace_entry(
                    cap, operation=f"kv_expand_{prefix}", slot=slot, kind="expand", input_op=f"cache_read_{prefix}",
                    input_shape=[int(model.Hkv), T, int(model.dh)], axes=["head", "key", "d_head"],
                    mapping=f"repeat_interleave(group_size={self._rep()}): kv_head = query_head // {self._rep()}",
                    note="query heads in a shared KV group read the same K/V head; inspector maps heads lazily instead of duplicating stored tensors",
                ))
            else:
                chain.append(self._trace_entry(
                    cap, operation="scores", slot=slot, kind="consumer", input_op="q",
                    axes=["head", "query", "key"], note="query head q consumed with K (shared across the mapped KV group) at the score boundary",
                ))
            return chain
        if projection == "o_proj":
            return [
                self._trace_entry(cap, operation="z", slot=slot, kind="input", axes=["token", "head", "d_head"], note="post-attention per-head z captured after hook"),
                self._trace_entry(cap, operation="o_proj", slot=slot, kind="linear", input_op="z", input_shape=[T, int(model.H * model.dh)], axes=["token", "hidden"], mapping="z.reshape(token, H*d_head) -> X @ o_proj_W.T", note="reshape concatenates head slices before the output projection"),
                self._trace_entry(cap, operation="attn_out", slot=slot, kind="hook", input_op="o_proj", axes=["token", "hidden"], note="attention branch output written to residual"),
            ]
        if projection in ("gate_proj", "up_proj"):
            x_src = "post_attention_norm" if ("post_attention_norm", slot) in cap["tensors"] else "resid_mid"
            return [
                {"operation": x_src, "kind": "input", "available": True, "shape": [T, int(model.d)], "strides": [], "axes": ["token", "hidden"], "note": "normalized MLP input X"},
                self._trace_entry(cap, operation=projection, slot=slot, kind="linear", input_op=x_src, input_shape=[T, int(model.d)], axes=["token", "ff"], mapping="Y = X @ W.T", note="gather-free MLP projection"),
                self._trace_entry(cap, operation="gate_activation", slot=slot, kind="activation", input_op=projection if projection == "gate_proj" else "gate_proj", axes=["token", "ff"], note="activation applied to gate path"),
            ]
        if projection == "down_proj":
            return [
                self._trace_entry(cap, operation="act", slot=slot, kind="input", axes=["token", "ff"], note="MLP activation product act(gate)*up"),
                self._trace_entry(cap, operation="down_proj", slot=slot, kind="linear", input_op="act", input_shape=[T, int(model.ff)], axes=["token", "hidden"], mapping="mlp_out = act @ down_W.T", note="gather-free down projection"),
                self._trace_entry(cap, operation="mlp_out", slot=slot, kind="hook", input_op="down_proj", axes=["token", "hidden"], note="MLP branch output written to residual"),
            ]
        if projection == "logits":
            w_key = self._weight_key("logits", -1, W)
            return [
                self._trace_entry(cap, operation="final", slot=-1, kind="input", axes=["token", "hidden"], note="final norm/hook hidden state hf"),
                self._trace_entry(cap, operation="logits", slot=-1, kind="linear", input_op="final", input_shape=[T, int(model.d)], axes=["token", "vocab"], mapping=f"logits = (hf @ {w_key}.T" + (" + bias" if self._bias_key("logits", -1, W) else "") + f") * {cap['knobs'].get('unembed_scale', 1.0)}", note="reusable unembedding linear map; tied storage shares embedding matrix rows"),
            ]
        return chain

    def _concat_trace_info(self, prefix: str, slot: int, cap: Mapping[str, Any]) -> dict[str, Any]:
        s = self.s
        cache = getattr(s, "cache", None)
        effective = 0
        pending: list[int] = []
        try:
            plan = s.pending_plan()
            effective = int(plan.get("effective_cache_len", 0))
            pending = [int(i) for i in plan.get("pending", [])]
        except Exception:
            try:
                effective = len(getattr(cache, "meta", []) or [])
                pending = list(range(int(cap["context_len"])))
            except Exception:
                effective = 0
        T = int(cap["context_len"])
        base = {
            "operation": f"cache_read_{prefix}", "kind": "concatenation", "input_operation": f"{prefix}_permute",
            "axes": ["kv_head", "key", "d_head"], "available": False,
            "prefix_len": effective, "new_pass_len": len(pending), "full_replay_len": T,
            "result_shape": [int(self.m.Hkv), effective + len(pending), int(self.m.dh)], "strides": [],
            "mapping": "torch.cat([cached_prefix, new_pass_tokens], dim=key_axis): cache slots then newly processed tokens",
            "note": "no cached prefix in live session: cache_read concatenation is inactive; replay capture computes the full context without a cache prefix",
        }
        if effective > 0 and cache is not None:
            try:
                tens = cap["tensors"].get((f"{prefix}_permute", int(slot)))
                K_or_V = cache.K if prefix == "k" else cache.V
                live = K_or_V[int(slot)]
                if tens is not None and live is not None and pending:
                    past = live[:, :min(effective, live.shape[1]), :]
                    pidx = [i for i in pending if i < tens.shape[1]]
                    new_part = tens[:, pidx, :] if pidx else tens[:, :0, :]
                    cat = torch.cat([past, new_part], dim=1)
                    base.update({
                        "available": True,
                        "prefix_len": int(past.shape[1]),
                        "new_pass_len": int(new_part.shape[1]),
                        "result_shape": [int(n) for n in cat.shape],
                        "strides": [int(st) for st in cat.stride()],
                        "contiguous": bool(cat.is_contiguous()),
                        "note": "derived cache-read concatenation layout from the live cache prefix and replay-derived new-pass tokens; prefix values are actual live cache entries",
                    })
                else:
                    base["note"] = "live cache prefix exists but pending tokens or permutation tensor unavailable for concatenation layout"
            except Exception as exc:
                base["note"] = f"live cache concatenation layout unavailable: {type(exc).__name__}"
        return base

    # -------------------------------------------------------------- cache source
    def _cache_table(self, slot: int) -> dict[str, Any]:
        s = self.s
        cache = getattr(s, "cache", None)
        ctx = list(getattr(s, "ctx", []) or [])
        meta = list(getattr(cache, "meta", []) or []) if cache is not None else []
        try:
            plan = s.pending_plan()
        except Exception:
            plan = {"pending": [], "effective_cache_len": 0}
        pending = set(int(i) for i in plan.get("pending", []))
        by_uid: dict[int, list[int]] = {}
        for ci, mt in enumerate(meta):
            try:
                by_uid.setdefault(int(mt.get("uid")), []).append(ci)
            except Exception:
                continue
        rows: list[dict[str, Any]] = []
        for ti, t in enumerate(ctx):
            uid = int(t.get("uid", -1))
            pos = float(s.eff_pos(ti)) if hasattr(s, "eff_pos") else float(ti)
            cand = by_uid.get(uid, [])
            ci = None
            for c in cand:
                if not bool(meta[c].get("ghost")):
                    ci = c
                    break
            if ci is None and cand:
                ci = cand[0]
            if ci is None:
                kind = "computed"
                if ti in pending:
                    kind = "computed_pending"
                rows.append({
                    "token_index": ti, "uid": uid, "token_id": int(t.get("id")), "pos": _jnum(pos),
                    "pending": ti in pending, "cached": False, "cache_index": None, "cache_kind": kind,
                    "stale": False, "ghost": False, "disabled": False,
                })
            else:
                mt = meta[ci]
                stale = bool(mt.get("stale"))
                ghost = bool(mt.get("ghost"))
                disabled = bool(mt.get("disabled"))
                kind = "cache_ghost" if ghost else ("cache_disabled" if disabled else ("cache_stale" if stale else "cache"))
                rows.append({
                    "token_index": ti, "uid": uid, "token_id": int(t.get("id")), "pos": _jnum(pos),
                    "pending": ti in pending, "cached": not ghost, "cache_index": int(ci),
                    "cache_kind": kind, "stale": stale, "ghost": ghost, "disabled": disabled,
                    "cache_meta": json_safe(copy.deepcopy(mt)),
                })
        return {
            "slot": int(slot),
            "cache_version": int(getattr(cache, "version", 0)),
            "policy": getattr(s, "policy", "truncate"),
            "meta_len": len(meta),
            "effective_cache_len": int(plan.get("effective_cache_len", 0)),
            "pending_indices": [int(i) for i in plan.get("pending", [])],
            "hits": int(getattr(cache, "hits", 0)),
            "misses": int(getattr(cache, "misses", 0)),
            "tokens": rows,
            "labels": {
                "source": "cache source derived from live session.cache metadata and pending plan; cached K/V values are actual stored cache tensors, computed values are replay-derived from the real forward capture",
                "kinds": "cache = fresh live cache entry; cache_stale/cache_disabled/cache_ghost = flagged live entry; computed_pending = not yet cached, processed by next pending pass; computed = not present in cache",
            },
        }

    def _cache_source_for_token(self, table: Mapping[str, Any], slot: int, token: int, kv_head: int, dim: int, which: str, recomputed_actual: float | None, recomputed_vector: torch.Tensor | None) -> dict[str, Any]:
        row = None
        for r in table.get("tokens") or []:
            if int(r["token_index"]) == int(token):
                row = r
                break
        out: dict[str, Any] = {
            "which": which,
            "token": int(token),
            "kv_head": int(kv_head),
            "dim": int(dim),
            "kind": row["cache_kind"] if row else "computed",
            "cached": bool(row and row.get("cached")),
            "stale": bool(row and row.get("stale")),
            "ghost": bool(row and row.get("ghost")),
            "disabled": bool(row and row.get("disabled")),
            "pending": bool(row and row.get("pending")),
            "cache_index": row.get("cache_index") if row else None,
            "cache_value": None,
            "cache_vector": None,
            "matches_recomputed": None,
            "source_label": "replay-derived computed value (not served from cache)" if not (row and row.get("cached")) else "live cache entry",
        }
        cache = getattr(self.s, "cache", None)
        if row and row.get("cache_index") is not None and cache is not None:
            ci = int(row["cache_index"])
            try:
                arr = (cache.K if which == "k" else cache.V)[int(slot)]
                if arr is not None and ci < arr.shape[1]:
                    vec = arr[int(kv_head), ci, :].detach().to("cpu").float().clone()
                    out["cache_value"] = _jnum(float(vec[dim].item()))
                    out["cache_vector"] = [_jnum(float(x)) for x in vec.tolist()]
                    if recomputed_vector is not None and recomputed_vector.numel() == vec.numel():
                        match = bool(torch.allclose(vec, recomputed_vector.to(vec.dtype), rtol=1e-6, atol=1e-6))
                        out["matches_recomputed"] = match
                    else:
                        out["matches_recomputed"] = None
                else:
                    out["source_label"] = "cache metadata entry has no aligned K/V tensor column"
            except Exception as exc:
                out["cache_error"] = f"{type(exc).__name__}: {exc}"
        if out["kind"] == "cache" and out["cached"]:
            out["source_label"] = "fresh live cache entry (cached value)"
        elif out["kind"] == "cache_stale":
            out["source_label"] = "stale live cache entry (cached tensor retained but flagged stale)"
        elif out["kind"] == "cache_disabled":
            out["source_label"] = "disabled live cache entry"
        elif out["kind"] == "cache_ghost":
            out["source_label"] = "ghost live cache entry (source token removed)"
        elif out["kind"] == "computed_pending":
            out["source_label"] = "computed replay value; token pending in next pass (not yet cached)"
        return out

    # ---------------------------------------------------------- head mapping block
    def _head_mapping_block(self, cap: Mapping[str, Any], sel: Mapping[str, Any]) -> dict[str, Any]:
        model = self.m
        H, Hkv, dh = int(model.H), int(model.Hkv), int(model.dh)
        rep = self._rep()
        slot = int(sel["slot"])
        layer = int(sel["layer"])
        occ = int(sel["occurrence"])
        token = int(sel["token"])
        qh = int(sel["head"])
        kh = qh // rep
        dim = int(sel["dim"])
        value_source = str(sel["value_source"])
        tensors = cap["tensors"]
        W = cap["weights"]
        T = int(cap["context_len"])

        def get(name: str) -> torch.Tensor | None:
            t = tensors.get((name, slot))
            return t.detach().to("cpu").float() if isinstance(t, torch.Tensor) else None

        q_pre = get("q_reshape")
        q_post = get("rope_q") if ("rope_q", slot) in tensors else q_pre
        q_act = get("q")
        k_pre = get("k_reshape")
        k_post = get("rope_k") if ("rope_k", slot) in tensors else k_pre
        k_act = get("k")
        v_pre = get("v_reshape")
        v_post = v_pre
        v_act = get("v")
        rope_enabled = ("rope_q", slot) in tensors or ("rope_k", slot) in tensors
        learned_positions = not bool(getattr(model, "supports_rope", True))
        available = all(t is not None for t in (q_pre, q_post, q_act, k_pre, k_post, k_act, v_pre, v_post, v_act))
        head = {}
        for label, t, which, h in (
            ("q_pre", q_pre, "q", qh), ("q_post", q_post, "q", qh), ("q_actual", q_act, "q", qh),
            ("k_pre", k_pre, "k", kh), ("k_post", k_post, "k", kh), ("k_actual", k_act, "k", kh),
            ("v_pre", v_pre, "v", kh), ("v_post", v_post, "v", kh), ("v_actual", v_act, "v", kh),
        ):
            if t is not None and t.dim() == 3 and token < t.shape[0] and h < t.shape[1] and dim < t.shape[2]:
                vec = t[token, h, :]
                head[label] = {
                    "head": h, "dim": dim, "value": _jnum(float(vec[dim].item())),
                    "vector": [_jnum(float(x)) for x in vec.tolist()],
                    "summary": _vec_summary(vec),
                }
            else:
                head[label] = {"head": h, "dim": dim, "value": None, "vector": None, "summary": None, "available": False}

        cache_table = self._cache_table(slot)
        def cache_block(which: str, act_tensor: torch.Tensor | None):
            vec = None
            val = None
            if act_tensor is not None and act_tensor.dim() == 3 and token < act_tensor.shape[0] and kh < act_tensor.shape[1]:
                vec = act_tensor[token, kh, :]
                val = float(vec[dim].item())
            src = self._cache_source_for_token(cache_table, slot, token, kh, dim, which, val, vec)
            cached_fresh = bool(src.get("cached") and src.get("cache_value") is not None)
            display_source = "computed_replay"
            display_value = head.get(f"{which}_actual", {}).get("value")
            if cached_fresh and value_source in ("auto", "cache"):
                display_source = src["kind"]
                display_value = src["cache_value"]
            elif value_source == "cache" and not cached_fresh:
                display_source = "computed_replay_fallback"
            return {
                "cache_source": src,
                "display_source": display_source,
                "display_value": display_value,
                "computed_actual": _jnum(val) if val is not None else None,
                "cache_value": src.get("cache_value"),
                "cache_vector": src.get("cache_vector"),
                "matches_recomputed": src.get("matches_recomputed"),
            }

        k_blk = cache_block("k", k_act)
        v_blk = cache_block("v", v_act)
        # Per-query-head scalar table at selected token/dim.
        rows: list[dict[str, Any]] = []
        cache = getattr(self.s, "cache", None)
        ci_k = k_blk["cache_source"].get("cache_index")
        ci_v = v_blk["cache_source"].get("cache_index")
        fresh_k = bool(k_blk["cache_source"].get("cached") and k_blk["cache_source"].get("cache_value") is not None and ci_k is not None)
        fresh_v = bool(v_blk["cache_source"].get("cached") and v_blk["cache_source"].get("cache_value") is not None and ci_v is not None)
        for h in range(H):
            g = h // rep
            row = {"query_head": h, "kv_head": g, "group_query_heads": list(range(g * rep, min(H, (g + 1) * rep))), "dim": dim}
            for label, t, hh in (
                ("q_pre", q_pre, h), ("q_post", q_post, h), ("q_actual", q_act, h),
                ("k_pre", k_pre, g), ("k_post", k_post, g), ("k_actual", k_act, g),
                ("v_pre", v_pre, g), ("v_post", v_post, g), ("v_actual", v_act, g),
            ):
                if t is not None and t.dim() == 3 and token < t.shape[0] and hh < t.shape[1] and dim < t.shape[2]:
                    row[label] = _jnum(float(t[token, hh, dim].item()))
                else:
                    row[label] = None
            eff_k = row.get("k_actual")
            eff_v = row.get("v_actual")
            row["k_source"] = "computed_replay"
            row["v_source"] = "computed_replay"
            if fresh_k:
                cval = None
                try:
                    cval = float(cache.K[slot][g, int(ci_k), dim].item()) if cache is not None and ci_k < cache.K[slot].shape[1] else None
                except Exception:
                    cval = None
                if value_source in ("auto", "cache") and cval is not None:
                    eff_k = _jnum(cval)
                    row["k_source"] = k_blk["cache_source"]["kind"]
                elif value_source == "cache":
                    row["k_source"] = "computed_replay_fallback"
            if fresh_v:
                cval = None
                try:
                    cval = float(cache.V[slot][g, int(ci_v), dim].item()) if cache is not None and ci_v < cache.V[slot].shape[1] else None
                except Exception:
                    cval = None
                if value_source in ("auto", "cache") and cval is not None:
                    eff_v = _jnum(cval)
                    row["v_source"] = v_blk["cache_source"]["kind"]
                elif value_source == "cache":
                    row["v_source"] = "computed_replay_fallback"
            row["effective_k"] = eff_k
            row["effective_v"] = eff_v
            rows.append(row)

        def g_proj_name(s: str) -> str:
            return "k_proj" if s == "k" else "v_proj"

        groups: list[dict[str, Any]] = []
        for g in range(Hkv):
            qheads = [h for h in range(H) if h // rep == g]
            k_rows = [g * dh, min((g + 1) * dh, int(model.Hkv * dh))]
            v_rows = [g * dh, min((g + 1) * dh, int(model.Hkv * dh))]
            q_rows_by_head = {str(h): [h * dh, min((h + 1) * dh, int(model.H * dh))] for h in qheads}
            # cached value per shared group
            cached_k = None
            cached_v = None
            try:
                src_k = k_blk["cache_source"]
                src_v = v_blk["cache_source"]
                if src_k.get("cache_index") is not None:
                    vec = getattr(self.s.cache, "K", [None] * (slot + 1))[slot][g, int(src_k["cache_index"]), :]
                    cached_k = _jnum(float(vec[dim].item()))
                if src_v.get("cache_index") is not None:
                    vec = getattr(self.s.cache, "V", [None] * (slot + 1))[slot][g, int(src_v["cache_index"]), :]
                    cached_v = _jnum(float(vec[dim].item()))
            except Exception:
                pass
            groups.append({
                "kv_head": g,
                "query_heads": qheads,
                "group_size": len(qheads),
                "k_proj_weight_rows": k_rows,
                "v_proj_weight_rows": v_rows,
                "q_proj_weight_rows_by_query_head": q_rows_by_head,
                "shared_weight_scope": f"K/V rows [{k_rows[0]}:{k_rows[1]}] for {g_proj_name('k')} and [{v_rows[0]}:{v_rows[1]}] for {g_proj_name('v')} produce one shared KV head consumed by query heads {qheads}",
                "cached_dim_value": {"k": cached_k, "v": cached_v},
                "source": {
                    "k": k_blk["display_source"] if g == kh else ("computed_replay" if not (k_blk["cache_source"].get("cached") and value_source != "computed") else k_blk["cache_source"]["kind"]),
                    "v": v_blk["display_source"] if g == kh else ("computed_replay" if not (v_blk["cache_source"].get("cached") and value_source != "computed") else v_blk["cache_source"]["kind"]),
                },
                "lazy_policy": "stored once per KV head; query heads in this group map to the same K/V rows",
            })

        kinds = self._mapping_kind()
        return {
            "available": available,
            "mapping_kind": kinds,
            "architecture": {"n_heads": H, "n_kv_heads": Hkv, "d_head": dh, "group_size": rep, "mapping_kind": kinds, "head_mapping": [h // rep for h in range(H)]},
            "selection": {
                "token": token, "head": qh, "kv_head": kh, "dim": dim, "dim_axis": "d_head",
                "slot": slot, "layer": layer, "occurrence": occ,
                "coordinate": [token, qh, dim], "kv_coordinate": [token, kh, dim],
            },
            "positional": {
                "enabled": bool(rope_enabled),
                "pre": ("projection reshaped to [token, head, d_head] before positional rotation" if not learned_positions
                        else "projection sliced from fused qkv_proj then reshaped to [token, head, d_head]; no rotation"),
                "post": ("after positional rotation (RoPE) for Q/K; V has no positional transform" if not learned_positions
                         else "no positional transform on q/k/v; learned position embedding wpe[position] was added before block 0"),
                "actual": "post-hook value emitted at real boundary (cache write / attention consumer)",
                "rope_theta": cap["knobs"].get("rope_theta"),
                "rope_scale": cap["knobs"].get("rope_scale"),
                "value": bool(rope_enabled),
                "position_scheme": ("learned_absolute_table" if learned_positions else "rope"),
                "rope_supported": not learned_positions,
                "rope_disabled_reason": (str(getattr(model, "rope_disabled_reason", "") or "learned absolute position embeddings") if learned_positions else None),
            },
            "selected": {
                "query_head": qh, "kv_head": kh, "group_query_heads": list(range(kh * rep, min(H, (kh + 1) * rep))),
                "dim": dim, "token": token,
                "q": {
                    "pre_pos": head.get("q_pre"), "post_pos": head.get("q_post"), "actual_hook": head.get("q_actual"),
                    "pre_value": head.get("q_pre", {}).get("value"), "post_value": head.get("q_post", {}).get("value"),
                    "actual_value": head.get("q_actual", {}).get("value"),
                    "cache": {"kind": "not_cached", "cached": False, "source_label": "queries are never cached"},
                },
                "k": {
                    "pre_pos": head.get("k_pre"), "post_pos": head.get("k_post"), "actual_hook": head.get("k_actual"),
                    "pre_value": head.get("k_pre", {}).get("value"), "post_value": head.get("k_post", {}).get("value"),
                    "actual_value": head.get("k_actual", {}).get("value"),
                    **k_blk,
                },
                "v": {
                    "pre_pos": head.get("v_pre"), "post_pos": head.get("v_post"), "actual_hook": head.get("v_actual"),
                    "pre_value": head.get("v_pre", {}).get("value"), "post_value": head.get("v_post", {}).get("value"),
                    "actual_value": head.get("v_actual", {}).get("value"),
                    **v_blk,
                },
            },
            "heads": rows,
            "groups": groups,
            "cache": cache_table,
            "mapping_kind": kinds,
            "shared_weight_scope": {
                "text": (
                    "Query projections have independent rows per query head. Key/value projections store rows per KV head "
                    f"({Hkv}); each KV head is shared by query heads that map to it (head -> head // {rep}). "
                    "The same K/V weight row slice and weight scope produce the cached and computed K/V values for every query head in that group."
                ),
                "q_proj_rows_per_query_head": dh,
                "k_proj_rows_per_kv_head": dh,
                "v_proj_rows_per_kv_head": dh,
                "query_heads_per_group": rep,
                "stored_kv_heads": Hkv,
                "query_heads": H,
                "weight_status": "shared KV groups consume one K/V head slice; no per-query-head KV weights exist",
            },
            "lazy_expansion": {
                "mode": "repeat_interleave",
                "stored_kv_heads": Hkv,
                "expanded_query_heads": H,
                "group_size": rep,
                "query_head_to_kv_head": "query_head // group_size",
                "policy": "lazy_shared_group",
                "materialized_stored": Hkv,
                "expanded_rows_serialized": False,
                "description": (
                    f"Model expansion uses repeat_interleave to expose {H} query heads from {Hkv} stored KV head(s). "
                    "The inspector never serializes the expanded [query_head, key, d_head] array for wide reductions: it keeps the "
                    "shared KV groups once, maps the selected query head to its KV group, and lazily pages matmul terms/values on demand."
                ),
            },
            "head_weight_rows": {
                "q_proj": {"weight_key": self._weight_key("q_proj", layer, W), "rows": [qh * dh, (qh + 1) * dh],
                           **({"fused_slice": (self._projection_spec("q_proj", layer, W) or {}).get("slice")} if self._projection_spec("q_proj", layer, W) else {})},
                "k_proj": {"weight_key": self._weight_key("k_proj", layer, W), "rows": [kh * dh, (kh + 1) * dh],
                           **({"fused_slice": (self._projection_spec("k_proj", layer, W) or {}).get("slice")} if self._projection_spec("k_proj", layer, W) else {})},
                "v_proj": {"weight_key": self._weight_key("v_proj", layer, W), "rows": [kh * dh, (kh + 1) * dh],
                           **({"fused_slice": (self._projection_spec("v_proj", layer, W) or {}).get("slice")} if self._projection_spec("v_proj", layer, W) else {})},
            },
            "labels": {
                "head_mapping": "query head -> shared KV group mapping derived from model architecture H/Hkv and the model repeat_interleave convention",
                "pre_post": "pre/post positional values and actual hook values come from the authoritative Python capture; cache values come from live session.cache",
                "cache_source": "cache source fields are derived metadata; cached tensors are actual live cache arrays",
                "lazy": "wide reductions and expanded KV heads are paged/lazy; only selected head vectors and scalar tables are serialized",
                "revision_binding": "bound to bind.session_revision/compute_revision/sequence/cache_version/model_version",
            },
        }

    # ----------------------------------------------------------------- history
    def _find_event(self, history: Any, operation: str, *, slot: int, layer: int, occurrence: int) -> dict[str, Any] | None:
        if history is None:
            return None
        try:
            events = list(history.events)
        except Exception:
            return None
        for ev in reversed(events):
            if str(ev.get("operation")) != operation:
                continue
            if int(ev.get("slot", -99)) != int(slot):
                continue
            if int(ev.get("source_layer", -99)) != int(layer):
                continue
            if int(ev.get("occurrence", 0)) != int(occurrence):
                continue
            return json_safe(copy.deepcopy(ev))
        return None

    # ----------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: QkvState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        if p.get("event_index") is not None and str(p.get("event_index")).strip() != "":
            return self.inspect_recorded(p, history=history, workspace_summary=workspace_summary, control=control)
        projection = _norm_projection(p.get("projection", p.get("op")), "q_proj")
        cap = self._capture_for_state(state, projection=projection)
        sel = self._parse_selection(p, cap)
        return self._inspect_from_capture(
            cap, sel, state=state, workspace_summary=workspace_summary, control=control, history=history,
        )

    def _inspect_from_capture(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        *,
        state: QkvState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
        recorded_meta: Mapping[str, Any] | None = None,
        pass_token_uids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        slot = int(sel["slot"])
        layer = int(sel["layer"])
        occ = int(sel["occurrence"])
        projection = str(sel["projection"])
        matmul = self._matmul_block(cap, sel, state)
        head_map = self._head_mapping_block(cap, sel)
        T = int(cap["context_len"])
        bind = self.bind({"workspace_isolated": bool(control is not None)})
        tokens = []
        ctx = list(self.s.ctx)
        for i in range(T):
            if pass_token_uids is not None and i < len(pass_token_uids):
                uid = int(pass_token_uids[i])
                hit = next(((j, c) for j, c in enumerate(ctx) if int(c.get("uid", -1)) == uid), None)
                if hit is not None:
                    j, c = hit
                    info = self.tok.info(int(c["id"])) if hasattr(self.tok, "info") else {"id": int(c["id"])}
                    tokens.append({"index": i, "uid": uid, "token_id": int(c["id"]), "text": info.get("text"), "piece": info.get("piece"), "position": _jnum(float(self.s.eff_pos(j))), "hidden": bool(c.get("hidden"))})
                else:
                    tokens.append({"index": i, "uid": uid, "token_id": None, "text": None, "piece": None, "position": None, "hidden": False, "note": "recorded pass token UID not in live context"})
            elif i < len(ctx):
                c = ctx[i]
                info = self.tok.info(int(c["id"])) if hasattr(self.tok, "info") else {"id": int(c["id"])}
                tokens.append({"index": i, "uid": int(c.get("uid", -1)), "token_id": int(c["id"]), "text": info.get("text"), "piece": info.get("piece"), "position": _jnum(float(self.s.eff_pos(i))), "hidden": bool(c.get("hidden"))})
            else:
                tokens.append({"index": i})
        tok_meta = tokens[sel["token"]] if 0 <= int(sel["token"]) < len(tokens) else {"index": sel["token"]}
        mat_slot = -1 if projection == "logits" else slot
        recorded_events = {
            "projection": self._find_event(history, projection, slot=mat_slot, layer=layer if projection != "logits" else -1, occurrence=occ if projection != "logits" else 0),
            "q": self._find_event(history, "q", slot=slot, layer=layer, occurrence=occ),
            "k": self._find_event(history, "k", slot=slot, layer=layer, occurrence=occ),
            "v": self._find_event(history, "v", slot=slot, layer=layer, occurrence=occ),
            "scores": self._find_event(history, "scores", slot=slot, layer=layer, occurrence=occ),
        }
        body: dict[str, Any] = {
            "schema": QKV_SCHEMA, "version": QKV_VERSION, "ok": True, "action": "inspect",
            "bind": bind,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": (workspace_summary or {}).get("revision") if workspace_summary else None,
            "selection": {
                "projection": projection, "slot": slot, "layer": layer, "occurrence": occ,
                "token": int(sel["token"]), "head": int(sel["head"]), "kv_head": int(sel["kv_head"]),
                "dim": int(sel["dim"]), "out_coord": int(sel["out_coord"]), "in_coord": int(sel["in_coord"]),
                "term_offset": int(sel["term_offset"]), "term_limit": int(sel["term_limit"]),
                "vector_offset": int(sel["vector_offset"]), "vector_limit": int(sel["vector_limit"]),
                "value_source": str(sel["value_source"]),
                "source": "recorded_event" if recorded_meta is not None else "live_capture",
                "token_meta": tok_meta,
            },
            "tokens": tokens,
            "architecture": {
                "n_heads": int(self.m.H), "n_kv_heads": int(self.m.Hkv), "d_head": int(self.m.dh),
                "hidden_size": int(self.m.d), "ff_size": int(self.m.ff), "vocab_size": int(self.m.V),
                "layer_order": [int(s["layer"]) for s in cap["slots"]],
                "slot_count": len(cap["slots"]),
                "mapping_kind": self._mapping_kind(),
                "context_length": T,
                "mlp_activation": cap["knobs"].get("act_fn"),
                "use_rope": ("rope_q", slot) in cap["tensors"] or ("rope_k", slot) in cap["tensors"],
                "position_scheme": ("learned_absolute_table" if not bool(getattr(self.m, "supports_rope", True)) else "rope"),
                "supports_rope": bool(getattr(self.m, "supports_rope", True)),
                "supports_gate": bool(getattr(self.m, "supports_gate", True)),
                "fused_qkv": bool(getattr(self.m, "fused_qkv", False)),
                "rope_disabled_reason": (str(getattr(self.m, "rope_disabled_reason", "") or "learned absolute position embeddings") if not bool(getattr(self.m, "supports_rope", True)) else None),
                "gate_disabled_reason": (str(getattr(self.m, "gate_disabled_reason", "") or "plain MLP has no gate") if not bool(getattr(self.m, "supports_gate", True)) else None),
            },
            "matmul": matmul,
            "head_mapping": head_map,
            "recorded_events": recorded_events,
            "capture": {
                "operations": sorted((cap.get("tensors") or {}).keys(), key=lambda k: (str(k[0]), int(k[1]))),
            },
            "warnings": [],
            "labels": {
                "authoritative": "all model math and candidate re-execution happen in Python; no arithmetic in the browser",
                "derived": "terms, sorted contributions, cumulative sums, derived residual rounding, head mapping, lazy expansion and cache-source metadata are labelled derivations",
                "actual": "actual outputs/pre/post hook/cache values are captured from the real model forward or live cache",
                "revision_binding": "everything is bound to bind.session_revision/compute_revision/sequence/cache_version/model_version; refresh after any change",
            },
        }
        if edited_inputs := (cap.get("edited_inputs") or {}):
            body["matmul"]["labels"]["edited_input"] = "candidate X shown after isolated product-input edit; actual output captured from candidate forward"
        if recorded_meta is not None:
            body["recorded"] = copy.deepcopy(dict(recorded_meta))
            body["labels"]["recorded_event"] = "recorded projection event recaptured on an isolated replay clone from the nearest checkpoint; parent control/session untouched"
            if recorded_meta.get("workspace_overrides_ignored"):
                body["warnings"].append("recorded event values are the recorded parent run; isolated workspace edits are not applied to recorded replay")
        return body

    # ------------------------------------------------------------------ recorded
    def inspect_recorded(
        self,
        params: Mapping[str, Any] | None,
        *,
        history: Any = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if history is None:
            raise _err("not_found", "no recorded control history for recorded QKV inspection", status=409, reason="no_history")
        from . import edits as E
        from . import history as H
        p = dict(params or {})
        idx = _int_value(p.get("event_index"), "event_index", min_v=0)
        event = history.event_at(idx)
        if event is None:
            raise _err("evicted", f"event {idx} is not in the recorded history index", status=409, reason="event_not_recorded")
        op = str(event.get("operation") or "")
        supported = set(LINEAR_OPS) | {"qkv_proj", "q_reshape", "k_reshape", "v_reshape", "rope_q", "rope_k", "q", "k", "v", "cache_write_k", "cache_write_v", "k_permute", "v_permute"}
        if op not in supported:
            raise _err("invalid_request", f"recorded event {idx} operation {op!r} is not a linear projection / QKV event", reason="unsupported_recorded_operation", operation=op, event_index=idx)
        ev_slot = int(event.get("slot", -1))
        ev_layer = int(event.get("source_layer", -1))
        ev_occ = int(event.get("occurrence", 0))
        slots = _slot_table(self.m, dict(self.m.knobs))
        slots_by_tuple = {(int(s["slot"])): s for s in slots}
        # Locate contiguous forward-pass block containing the recorded event.
        try:
            events = sorted(list(history.events), key=lambda e: int(e.get("index", 0)))
        except Exception:
            events = []
        pos_i = next((i for i, ev in enumerate(events) if int(ev.get("index", -1)) == idx), None)
        if pos_i is None:
            raise _err("not_found", f"event {idx} not found in history index", status=409, reason="event_not_recorded")
        def in_block(ev: Mapping[str, Any]) -> bool:
            return str(ev.get("operation") or "") in E._FORWARD_OPS
        lo = pos_i
        while lo > 0 and in_block(events[lo - 1]):
            lo -= 1
        hi = pos_i
        while hi + 1 < len(events) and in_block(events[hi + 1]):
            hi += 1
        block = events[lo:hi + 1]
        max_idx = max(int(ev.get("index", 0)) for ev in block)
        cp = history.find_checkpoint(max_idx)
        if cp is None:
            raise _err("evicted", f"no checkpoint at or before event {max_idx}", status=409, reason="checkpoint_evicted")
        try:
            H.validate_checkpoint_compat(cp, self.m, self.tok)
        except Exception as exc:
            raise _err("stale", f"recorded event cannot be recaptured against current model/tokenizer: {exc}", status=409, reason="checkpoint_incompatible")
        # Isolated replay capturing real tensors at each replayed step.
        captured_by_idx: dict[int, torch.Tensor] = {}
        events_by_idx: dict[int, dict[str, Any]] = {}
        run = None
        try:
            with torch.no_grad():
                run = H.ReplayRun(cp, self.m, self.tok, history.event_at, max_idx)
                pending_cap: list[tuple[str, torch.Tensor, dict[str, Any]]] = []
                def probe(operation: str, tensor: torch.Tensor, info: Mapping[str, Any] | None = None):
                    try:
                        pending_cap.append((str(operation), tensor.detach().to("cpu").clone(), dict(info or {})))
                    except Exception:
                        pass
                    return None
                run.runner._step_probe = probe
                steps = 0
                while not run.done() and steps < 200000:
                    pending_cap.clear()
                    before = int(run.events_done)
                    ev = run.step_once()
                    steps += 1
                    if ev is None:
                        break
                    eidx = int(ev.get("index", before))
                    events_by_idx[eidx] = copy.deepcopy(ev) if isinstance(ev, dict) else {"index": eidx, "operation": str(getattr(ev, "operation", ""))}
                    if pending_cap:
                        opn, tens, inf = pending_cap[-1]
                        if opn in CAPTURE_OPS or opn in supported:
                            captured_by_idx[eidx] = tens
                    if int(run.events_done) > max_idx:
                        break
        except H.ReplayError as exc:
            raise _err("replay_mismatch", exc.message, status=409, reason=str(exc.details.get("reason") or "replay_mismatch"))
        except QkvError:
            raise
        except Exception as exc:
            raise _err("failed", f"recorded QKV recapture failed: {type(exc).__name__}: {exc}", status=500, reason="record_failed")
        finally:
            if run is not None:
                try:
                    run.runner.abort()
                except Exception:
                    pass
                try:
                    run.runner._step_probe = None
                    run.runner._pending = None
                    run.runner._last_logits = None
                    run.runner.current = None
                except Exception:
                    pass
                try:
                    run.session.trace = None
                except Exception:
                    pass
        # Convert captured event tensors into capture-style dict for target slot family.
        tensors: dict[tuple[str, int], torch.Tensor] = {}
        for ev in block:
            ei = int(ev.get("index", -1))
            t = captured_by_idx.get(ei)
            if t is None:
                continue
            ev_op = str(ev.get("operation") or "")
            if ev_op not in CAPTURE_OPS:
                continue
            eslot = int(ev.get("slot", -1))
            try:
                tt = t.detach().to("cpu")
                if tt.dim() >= 2 and int(tt.shape[0]) == 1:
                    tt = tt[0]
                tensors[(ev_op, eslot)] = tt.clone()
            except Exception:
                continue
        if not tensors:
            raise _err("failed", "recorded QKV recapture returned no tensors", status=500, reason="record_capture_empty")
        # Determine pass length and target slot from available tensors.
        Tpass = None
        for (opn, sl), tt in sorted(tensors.items()):
            if tt.dim() >= 2 and tt.shape[0] > 0 and opn not in ("logits",):
                Tpass = int(tt.shape[0])
                break
        token_uids = list(event.get("token_uids") or [])
        if Tpass is None:
            Tpass = len(token_uids) or len(self.s.ctx)
        if Tpass <= 0:
            Tpass = 1
        target_slot = ev_slot
        if target_slot < 0 and op in ("logits",):
            target_slot = 0
        # Infer projection selection: explicit projection param, else derive from event operation.
        if p.get("projection") is not None or p.get("op") is not None:
            projection = _norm_projection(p.get("projection", p.get("op")), "q_proj")
        else:
            projection = op if op in LINEAR_OPS else ("k_proj" if op.startswith("k") or op in ("cache_write_k", "k_permute") else ("v_proj" if op.startswith("v") or op in ("cache_write_v", "v_permute") else ("q_proj" if op.startswith("q") or op == "rope_q" else "o_proj")))
        cap = {
            "tensors": tensors,
            "layouts": {},
            "edited_inputs": {},
            "out": None, "logits": None,
            "weights": self.m.W, "knobs": dict(self.m.knobs),
            "norm_eps_overrides": copy.deepcopy(getattr(self.m, "norm_eps_overrides", {}) or {}) or None,
            "norm_kind": Norm._norm_kind(self.m),
            "slots": slots, "context_len": int(Tpass),
            "context_uids": token_uids[:Tpass] if token_uids else [],
            "dtype": torch.float32,
            "capture_ops": sorted(CAPTURE_OPS),
        }
        defaults: dict[str, Any] = {"projection": projection}
        if ev_slot >= 0 and ev_slot < len(slots):
            defaults["slot"] = ev_slot
        if op in ("logits",):
            defaults["slot"] = int(p.get("slot", 0)) if p.get("slot") is not None else (0 if slots else -1)
        if p.get("token") is None:
            p["token"] = Tpass - 1
        if p.get("out_coord") is None and p.get("coord") is None and op in LINEAR_OPS:
            # default output coord 0 unless head/dim given
            pass
        sel = self._parse_selection(p, cap, defaults=defaults)
        active_ws = bool(workspace_summary and (workspace_summary.get("active") or (workspace_summary.get("edits") or [])))
        recorded_meta = {
            "event_index": idx, "operation": op, "phase": event.get("phase"), "stage": event.get("stage"),
            "slot": ev_slot, "source_layer": ev_layer, "occurrence": ev_occ,
            "address": event.get("address"), "fingerprint": event.get("fingerprint"),
            "token_uids": token_uids, "pass_length": int(Tpass),
            "checkpoint_id": getattr(cp, "id", None),
            "source_checkpoint_event": int(getattr(cp, "event_index", -1)),
            "captured_event_indices": sorted(int(ev.get("index", -1)) for ev in block if int(ev.get("index", -1)) in captured_by_idx),
            "workspace_overrides_ignored": active_ws,
            "labels": {
                "recorded": "values recaptured from the recorded forward block on an isolated replay clone from the nearest checkpoint",
                "parent": "recapture is read-only; parent control/session/weights/cache/history untouched",
            },
        }
        body = self._inspect_from_capture(
            cap, sel, state=None, workspace_summary=workspace_summary, control=control, history=history,
            recorded_meta=recorded_meta, pass_token_uids=token_uids,
        )
        body["action"] = "inspect_recorded"
        if len(captured_by_idx) and any(
            ("rope_q" not in {k[0] for k in tensors}) for _ in [0]
        ):
            body["warnings"].append("recorded replay block captures only the recorded events up to this pause; unavailable downstream trace/head rows are labelled unavailable")
        return body

    # ------------------------------------------------------------------ edit plan
    def _parse_edit(self, edit_in: Mapping[str, Any], sel: Mapping[str, Any], cap: Mapping[str, Any]) -> dict[str, Any]:
        model = self.m
        slots = cap["slots"]
        T = int(cap["context_len"])
        H, Hkv, dh = int(model.H), int(model.Hkv), int(model.dh)
        rep = self._rep()
        e = dict(edit_in or {})
        kind_raw = str(e.get("kind", e.get("action", e.get("type", "projected"))) or "projected").strip().lower().replace("-", "_").replace(" ", "_")
        if kind_raw in ("product_input", "input", "input_coordinate", "product", "input_value"):
            kind = "product_input"
        elif kind_raw in ("projected", "projected_coordinate", "output", "coordinate", "output_coordinate", "pre_pos", "post_pos", "projection"):
            kind = "projected"
        else:
            raise _err("invalid_request", f"unknown QKV edit kind {kind_raw!r}", reason="unknown_edit_kind", allowed=["product_input", "projected"])
        projection = _norm_projection(e.get("projection", e.get("op", sel.get("projection"))), str(sel.get("projection", "q_proj")))
        self._check_projection_supported(projection)
        token = _int_value(e.get("token", sel.get("token")), "token", default=T - 1, min_v=0)
        if token >= T:
            raise _err("invalid_request", f"token {token} outside [0, {T})", reason="token_out_of_range", token=token, context_length=T)
        if slots:
            slot_geom = _resolve_slot(slots, e.get("slot", sel.get("slot", 0)), default=int(sel.get("slot", 0)))
            slot, layer, occ = int(slot_geom["slot"]), int(slot_geom["layer"]), int(slot_geom["occurrence"])
        else:
            slot, layer, occ = -1, -1, 0
        if projection == "logits":
            # logits linear op is emitted with slot=-1/layer=-1 in the model forward.
            slot, layer, occ = -1, -1, 0
        mode_raw = str(e.get("mode", "set") or "set").strip().lower()
        if mode_raw in ("value", "set", "assign"):
            mode = "set"
        elif mode_raw in ("delta", "add", "shift"):
            mode = "delta"
        elif mode_raw in ("multiply", "mul", "factor", "scale"):
            mode = "multiply"
        else:
            raise _err("invalid_request", f"unknown edit mode {mode_raw!r}", reason="unknown_edit_mode")
        if "value" in e and e.get("value") is not None:
            value = _finite_number(e.get("value"), "value")
        elif "delta" in e and e.get("delta") is not None:
            if mode == "set":
                mode = "delta"
            value = _finite_number(e.get("delta"), "delta")
        elif "factor" in e and e.get("factor") is not None:
            if mode == "set":
                mode = "multiply"
            value = _finite_number(e.get("factor"), "factor")
        else:
            raise _err("invalid_request", "edit requires value, delta or factor", reason="missing_parameter", field="value")
        out_dim = self._out_dim(projection)
        in_dim = self._in_dim(projection, model)
        base: dict[str, Any] = {
            "kind": kind, "projection": projection, "slot": slot, "layer": layer, "occurrence": occ,
            "token": token, "mode": mode, "value": _jnum(value),
        }
        if kind == "product_input":
            coord = _int_value(e.get("coord", e.get("in_coord", e.get("hidden", 0))), "coord", default=0, min_v=0, max_v=in_dim - 1)
            operation = projection
            if projection == "logits" and token != T - 1 and _ops_for_logits_capture(projection, QkvState()) == "last":
                # engine captures logits all whenever this edit exists, but guard local row bounds anyway
                pass
            base.update({
                "stage": "input", "operation": operation, "coord": coord, "input_coord": coord,
                "axes_kind": "flat", "axes": ["token", "hidden"] if projection not in ("o_proj", "down_proj") else ["token", "input"],
                "shape": [T, in_dim], "index": [token, coord],
            })
            base["label"] = _edit_label(base)
            base["description"] = f"sets/updates one product input coordinate X[{token},{coord}] entering {projection} at slot {slot} (layer {layer})"
            return base
        # projected coordinate
        stage_raw = str(e.get("stage", "projection") or "projection").strip().lower().replace("-", "_")
        if stage_raw in ("pre", "pre_pos", "pre_positional", "before_pos", "before_rope"):
            stage = "pre_pos"
        elif stage_raw in ("post", "post_pos", "post_positional", "after_pos", "after_rope", "hook"):
            stage = "post_pos"
        elif stage_raw in ("projection", "projected", "raw", "linear", "out", "output"):
            stage = "projection"
        else:
            raise _err("invalid_request", f"unknown projected stage {stage_raw!r}", reason="unknown_stage", allowed=["projection", "pre_pos", "post_pos"])
        if stage in ("pre_pos", "post_pos") and projection not in QKV_LINEAR:
            raise _err("invalid_request", f"stage {stage} is only supported for q_proj/k_proj/v_proj coordinates", reason="unsupported_stage", stage=stage, projection=projection)
        if stage in ("pre_pos", "post_pos") and not bool(getattr(model, "supports_rope", True)):
            raise _err(
                "unsupported_model_policy",
                "pre-positional/post-positional edit stages are disabled: GPT-2 has no RoPE rotation on q/k",
                reason="rope_controls_disabled", stage=stage, projection=projection,
                detail=str(getattr(model, "rope_disabled_reason", "") or "learned absolute position embeddings"),
            )
        if stage == "projection":
            operation = projection
            if projection in QKV_LINEAR and e.get("coord") is None and e.get("out_coord") is None:
                head = _int_value(e.get("head", sel.get("head", 0)), "head", default=0, min_v=0, max_v=H - 1)
                kh = head // rep
                dim = _int_value(e.get("dim", sel.get("dim", 0)), "dim", default=0, min_v=0, max_v=dh - 1)
                h_eff = head if projection == "q_proj" else kh
                coord = h_eff * dh + dim
                axes_kind = "head_dim"
                head_out = h_eff
                kv_head_out = kh
                dim_out = dim
            else:
                coord = _int_value(e.get("coord", e.get("out_coord", 0)), "coord", default=0, min_v=0, max_v=out_dim - 1)
                axes_kind = "flat"
                if projection in QKV_LINEAR:
                    if projection == "q_proj":
                        head_out = coord // dh
                        kh = head_out // rep
                        dim_out = coord % dh
                    else:
                        kh = coord // dh
                        head_out = kh
                        dim_out = coord % dh
                    kv_head_out = kh
                else:
                    head_out = None
                    kv_head_out = None
                    dim_out = None
            if projection == "logits":
                slot, layer, occ = -1, -1, 0
            base.update({
                "stage": "projection", "operation": operation, "coord": coord,
                "head": head_out, "kv_head": kv_head_out, "dim": dim_out,
                "head_eff": head_out, "axes_kind": axes_kind,
                "axes": ["token", "out"], "shape": [T, out_dim], "index": [token, coord],
            })
        else:
            prefix = "q" if projection == "q_proj" else ("k" if projection == "k_proj" else "v")
            head = _int_value(e.get("head", sel.get("head", 0)), "head", default=0, min_v=0, max_v=H - 1)
            kh = head // rep
            dim = _int_value(e.get("dim", sel.get("dim", 0)), "dim", default=0, min_v=0, max_v=dh - 1)
            h_eff = head if prefix == "q" else kh
            coord = h_eff * dh + dim
            operation = f"{prefix}_reshape" if stage == "pre_pos" else prefix
            if projection == "logits":
                slot, layer, occ = -1, -1, 0
            base.update({
                "stage": stage, "operation": operation, "coord": coord,
                "head": head if prefix == "q" else kh, "query_head": head, "kv_head": kh, "dim": dim, "head_eff": h_eff,
                "axes_kind": "head_dim",
                "axes": ["token", "head", "d_head"],
                "shape": [T, H if prefix == "q" else Hkv, dh],
                "index": [token, h_eff, dim],
            })
        base["label"] = _edit_label(base)
        base["description"] = (
            f"{'sets/updates' if mode == 'set' else ('adds delta to' if mode == 'delta' else 'multiplies')} projected coordinate "
            f"{projection} stage={stage} at token {token}, head {base.get('head')}, dim {base.get('dim')} (layer {layer})"
        )
        return base

    def _planned_capture(self, state: QkvState, edit: Mapping[str, Any], selection: Mapping[str, Any], cap: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        base_state: QkvState | None = None,
        inspect_params: Mapping[str, Any] | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        history: Any = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        edit_in, insp_in = _split_edit_selection(params)
        if inspect_params:
            insp_in.update({k: v for k, v in dict(inspect_params).items() if v is not None})
        base = base_state or QkvState()
        projection_guess = _norm_projection(edit_in.get("projection", edit_in.get("op", insp_in.get("projection"))), "q_proj")
        base_cap = self._capture_for_state(base, projection=projection_guess)
        # Parse edit first to derive selection defaults.
        sel_pre = self._parse_selection(insp_in, base_cap)
        edit = self._parse_edit(edit_in, sel_pre, base_cap)
        # Determine inspection selection; default projection/token/slot follow the edit.
        insp_merged = dict(insp_in)
        insp_merged.setdefault("projection", edit["projection"])
        if int(edit["slot"]) >= 0:
            insp_merged.setdefault("slot", edit["slot"])
        insp_merged.setdefault("token", edit["token"])
        if edit["kind"] == "projected" and edit.get("axes_kind") == "head_dim":
            insp_merged.setdefault("head", edit.get("query_head", edit.get("head", 0)))
            insp_merged.setdefault("dim", edit["dim"])
            if edit.get("stage") != "projection":
                insp_merged.setdefault("projection", edit["projection"])
        if edit["kind"] == "projected" and edit.get("stage") == "projection":
            insp_merged.setdefault("out_coord", edit["coord"])
        # Re-parse selection with merged projection (slot/token/head/dim validated).
        sel = self._parse_selection(insp_merged, base_cap)
        # Re-capture base with actual selected projection (logits mode may change)
        if sel["projection"] != projection_guess:
            base_cap = self._capture_for_state(base, projection=sel["projection"])
            sel = self._parse_selection(insp_merged, base_cap)
        after_state = base.clone()
        edit = dict(edit)
        edit["id"] = f"qkv-edit-{len(after_state.edits) + 1}"
        after_state.edits.append(edit)
        after_cap = self._capture_for_state(after_state, projection=sel["projection"])
        base_body = self._inspect_from_capture(base_cap, sel, state=base, workspace_summary=None, control=control, history=history)
        after_body = self._inspect_from_capture(after_cap, sel, state=after_state, workspace_summary=None, control=control, history=history)
        # Target coordinate value before/after.
        def target_value(cap: Mapping[str, Any], ed: Mapping[str, Any]) -> dict[str, Any]:
            op = str(ed["operation"])
            slot_key = -1 if op == "logits" else int(ed["slot"])
            tok = int(ed["token"])
            if ed["kind"] == "product_input":
                x_t, x_src, _ = self._input_tensor(cap, ed["projection"], int(ed["slot"]))
                if x_t is None:
                    return {"available": False}
                try:
                    xv = x_t.detach().to("cpu").float()
                    old = float(xv[tok, int(ed["coord"])].item())
                    return {
                        "available": True, "source_operation": x_src, "value": _jnum(old),
                        "exact": _exact(old), "coordinate": [tok, int(ed["coord"])],
                        "after_derived": _jnum(_apply_scalar(old, str(ed["mode"]), float(ed["value"]))),
                        "after_derived_exact": _exact(_apply_scalar(old, str(ed["mode"]), float(ed["value"]))),
                    }
                except Exception as exc:
                    return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
            t = cap["tensors"].get((op, slot_key))
            if t is None:
                return {"available": False, "operation": op, "coordinate": list(ed.get("index") or [])}
            try:
                tt = t.detach().to("cpu").float()
                if tt.dim() == 4:
                    idx = (tok, int(ed.get("head_eff", ed.get("head", 0))), int(ed.get("dim", 0)))
                elif tt.dim() == 3:
                    if op == "logits":
                        idx = (tok, int(ed["coord"]))
                    elif ed.get("axes_kind") == "head_dim":
                        idx = (tok, int(ed.get("head_eff", ed.get("head", 0))), int(ed.get("dim", 0)))
                    else:
                        idx = (tok, int(ed["coord"]))
                elif tt.dim() == 2:
                    idx = (tok, int(ed["coord"])) if not op == "logits" else (int(ed["coord"]),)
                    if op == "logits":
                        idx = (tok, int(ed["coord"]))
                else:
                    return {"available": False}
                val = float(tt[idx].item())
                return {"available": True, "value": _jnum(val), "exact": _exact(val), "coordinate": [int(i) for i in idx]}
            except Exception as exc:
                return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

        tb = target_value(base_cap, edit)
        ta = target_value(after_cap, edit)
        if edit["kind"] == "product_input" and tb.get("available"):
            tb_after_val = tb.get("after_derived")
            tv_before, tv_after = tb.get("value"), tb_after_val
        else:
            tv_before, tv_after = tb.get("value"), ta.get("value")
        delta_val = None
        if isinstance(tv_before, (int, float)) and isinstance(tv_after, (int, float)):
            delta_val = float(tv_after) - float(tv_before)
        score_boundary = self._score_boundary_diff(base_cap, after_cap, edit, sel)
        # Compact matmul before/after focus.
        def compact(m: Mapping[str, Any], body: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "selection": copy.deepcopy(body["selection"]),
                "operation": m["operation"],
                "output": copy.deepcopy(m["output"]),
                "input": {
                    "source_operation": m["input"]["source_operation"],
                    "edited_candidate": m["input"]["edited_candidate"],
                    "x_summary": copy.deepcopy(m["input"]["x_summary"]),
                    "values": copy.deepcopy(m["input"]["values"]),
                },
                "terms": copy.deepcopy(m["terms"]),
                "trace": copy.deepcopy(m["trace"]),
            }
        body: dict[str, Any] = {
            "schema": QKV_SCHEMA, "version": QKV_VERSION, "ok": True, "action": "preview_edit",
            "mode_label": str(mode_label),
            "edit": copy.deepcopy(edit),
            "focus": {
                "edit": copy.deepcopy(edit),
                "target_before": copy.deepcopy(tb), "target_after": copy.deepcopy(ta),
                "target_value_before": _jnum(tv_before) if isinstance(tv_before, (int, float)) else None,
                "target_value_after": _jnum(tv_after) if isinstance(tv_after, (int, float)) else None,
                "target_delta": _jnum(delta_val) if delta_val is not None else None,
                "matmul_before": compact(base_body["matmul"], base_body),
                "matmul_after": compact(after_body["matmul"], after_body),
                "selected_head_after": {
                    "q_pre": after_body["head_mapping"]["selected"]["q"].get("pre_value"),
                    "q_post": after_body["head_mapping"]["selected"]["q"].get("post_value"),
                    "k_pre": after_body["head_mapping"]["selected"]["k"].get("pre_value"),
                    "k_post": after_body["head_mapping"]["selected"]["k"].get("post_value"),
                    "k_effective": after_body["head_mapping"]["selected"]["k"].get("display_value"),
                    "v_pre": after_body["head_mapping"]["selected"]["v"].get("pre_value"),
                    "k_source": after_body["head_mapping"]["selected"]["k"].get("display_source"),
                    "v_source": after_body["head_mapping"]["selected"]["v"].get("display_source"),
                },
                "labels": {
                    "before": "derived exact isolated candidate state before edit",
                    "after": "derived exact isolated candidate state after edit; captured from real forward pass; parent untouched",
                },
            },
            "matmul": {"before": compact(base_body["matmul"], base_body), "after": compact(after_body["matmul"], after_body)},
            "head_mapping": {"before": base_body["head_mapping"], "after": after_body["head_mapping"]},
            "score_boundary": score_boundary,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "bind": self.bind({"workspace_isolated": bool(control is not None)}),
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "parent_untouched": True, "read_only_preview": True, "requires_explicit_commit": True,
            "would_mutate": {"live_session": False, "live_model": False, "control": False, "isolated_workspace_edits": True},
            "warnings": [],
            "labels": {
                "preview": "derived exact isolated candidate forward pass; live parent session/control/model/weights untouched",
                "edit": "edits target one product input coordinate or one projected coordinate; apply commits only inside the isolated workspace",
                "score_boundary": "scores compared at the captured pre-mask score boundary; changed query heads should match the mapped KV group for a K edit",
                "sampled": "deterministic; no sampled values",
            },
        }
        if edit["kind"] == "projected":
            body["warnings"].append("projected coordinate edits change the captured output at that coordinate; product-term derived sum remains the unedited linear derivation and residual rounding reflects the intervention")
        if score_boundary.get("available") and not score_boundary.get("matches_prediction", True):
            body["warnings"].append("observed score-boundary changes do not exactly equal predicted query heads; inspect zero weight/query components")
        plan = {"edit": edit, "after_state": after_state, "base_state": base, "inspect_selection": sel}
        return body, plan

    def _predicted_score_heads(self, edit: Mapping[str, Any]) -> list[int]:
        model = self.m
        H, dh = int(model.H), int(model.dh)
        rep = self._rep()
        proj = str(edit.get("projection"))
        if edit["kind"] == "product_input":
            if edit["operation"] in ("k_proj", "q_proj"):
                return list(range(H))
            return []
        if proj == "q_proj":
            if edit.get("axes_kind") == "head_dim":
                h = int(edit.get("query_head", edit["head"]))
                return [h] if 0 <= h < H else []
            c = int(edit["coord"])
            h = c // dh
            return [h] if 0 <= h < H else []
        if proj == "k_proj":
            if edit.get("axes_kind") == "head_dim":
                kh = int(edit.get("kv_head", edit["head"]))
            else:
                kh = int(edit["coord"]) // dh
            return list(range(kh * rep, min(H, (kh + 1) * rep)))
        # v_proj or downstream ops do not alter pre-mask scores
        return []

    def _score_boundary_diff(self, base_cap: Mapping[str, Any], after_cap: Mapping[str, Any], edit: Mapping[str, Any], sel: Mapping[str, Any]) -> dict[str, Any]:
        model = self.m
        H = int(model.H)
        slot = int(edit["slot"]) if int(edit.get("slot", -1)) >= 0 else int(sel["slot"])
        before = (base_cap.get("tensors") or {}).get(("scores", slot))
        after = (after_cap.get("tensors") or {}).get(("scores", slot))
        predicted = self._predicted_score_heads(edit)
        if before is None or after is None:
            return {
                "available": False, "slot": slot,
                "predicted_query_heads": predicted,
                "reason": "scores tensor not captured for selected slot",
                "matches_prediction": False,
                "labels": {"score_boundary": "derived pre-mask score comparison; unavailable when scores capture is absent"},
            }
        try:
            a = before.detach().to("cpu").double()
            b = after.detach().to("cpu").double()
            if a.shape != b.shape:
                return {"available": False, "predicted_query_heads": predicted, "reason": "score shapes differ before/after", "matches_prediction": False}
            close = torch.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)
            changed = ~close
            per_head: list[dict[str, Any]] = []
            changed_heads: list[int] = []
            for h in range(min(H, int(changed.shape[0]) if changed.dim() >= 1 else H)):
                hc = changed[h]
                count = int(hc.sum().item())
                if count > 0:
                    changed_heads.append(h)
                finite_both = torch.isfinite(a[h]) & torch.isfinite(b[h])
                diffs = (a[h] - b[h]).abs()
                max_delta = float(diffs[finite_both].max().item()) if bool(finite_both.any()) else None
                j = a[h].shape[-1]
                # group coord of head
                per_head.append({
                    "head": h, "kv_head": h // self._rep(), "changed": count > 0,
                    "changed_count": count, "total_entries": int(hc.numel()),
                    "max_abs_delta": _jnum(max_delta) if max_delta is not None else None,
                    "nonfinite_changed": bool((~finite_both & hc).any().item()),
                })
            unchanged = [h for h in range(H) if h not in changed_heads]
            matches = set(changed_heads) == set(predicted)
            return {
                "available": True, "slot": slot, "layer": int(sel["layer"]), "occurrence": int(sel["occurrence"]),
                "axes": ["head", "query", "key"], "shape": [int(n) for n in a.shape],
                "tolerance": {"rtol": 1e-5, "atol": 1e-6, "definition": "derived compare of pre-mask scores base vs isolated candidate forward"},
                "predicted_query_heads": predicted,
                "changed_query_heads": changed_heads,
                "unchanged_query_heads": unchanged,
                "unexpected_changed_heads": [h for h in changed_heads if h not in set(predicted)],
                "predicted_unchanged_heads": [h for h in predicted if h not in set(changed_heads)],
                "matches_prediction": matches,
                "per_head": per_head,
                "labels": {
                    "score_boundary": "derived pre-mask score tensor comparison from captured scores before vs after isolated candidate edit",
                    "prediction": "predicted query heads derived from model head mapping: K edits affect only query heads sharing the edited KV head; Q edits affect their query head; V edits leave scores unchanged",
                },
            }
        except Exception as exc:
            return {"available": False, "predicted_query_heads": predicted, "reason": f"{type(exc).__name__}: {exc}", "matches_prediction": False}

    # ------------------------------------------------------------------ workspaces helpers
    def inspect_or_edit_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return dict(params or {})


# ====================================================================== workspaces
class QkvWorkspaceIsolated:
    """Control/v1 scoped isolated candidate workspace (never mutates live parent)."""

    def __init__(self, *, workspace_id: str, control_id: str, session: Any, model: Any, tok: Any, branch_key: str):
        self.workspace_id = workspace_id
        self.control_id = control_id
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = branch_key
        self.state = QkvState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> QkvEngine:
        return QkvEngine(self.s, self.m, self.tok)

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": QKV_SCHEMA, "version": QKV_VERSION,
            "workspace_id": self.workspace_id, "mode": "control_isolated_virtual" if self.control_id and not str(self.control_id).startswith("v1") else "v1_isolated_virtual",
            "branch_key": self.branch_key,
            "revision": int(self.revision), "seq": int(self.seq), "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries), "undo_count": len(self.undo_stack),
            "virtual_edits": self.state.summary(),
            "parent": {
                "kind": "control" if self.control_id and not str(self.control_id).startswith("v1") else "v1_session",
                "control_id": self.control_id if self.control_id and not str(self.control_id).startswith("v1") else None,
                "run_id": getattr(s, "run_id", None), "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at, "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual QKV workspace: product-input and projected-coordinate edits affect only derived inspection/preview captures; live control/session/model weights/knobs/interventions are never mutated",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None, *, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = self.engine.inspect(params or {}, state=self.state, workspace_summary=self.summary(), control=control, history=history)
        out["workspace_revision"] = int(self.revision)
        if "bind" in out:
            out["bind"]["workspace_revision"] = int(self.revision)
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None, *, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        op = str(op or "").strip().lower()
        if op == "inspect":
            return self.inspect(params, history=history, control=control)
        if op in ("preview", "preview_edit", "edit"):
            preview, _plan = self.engine.preview_edit(
                params, base_state=self.state, workspace_summary=self.summary(),
                control=control, history=history, mode_label="control_preview" if control is not None else "v1_preview",
            )
            preview["workspace"] = self.summary()
            preview["workspace_revision"] = int(self.revision)
            preview["parent_untouched"] = True
            preview["read_only_preview"] = True
            preview["explicit_commit_required"] = True
            return preview
        if op in ("undo", "reset"):
            raise _err("invalid_request", f"op {op!r} is a workspace command, not a read-only preview", reason="unsupported_op")
        raise _err("invalid_request", f"unsupported QKV preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, base_state=self.state, workspace_summary=self.summary(),
            control=control, history=history, mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        self.seq += 1
        entry_id = f"qkv-edit-{self.seq}"
        edit["id"] = entry_id
        self.state.edits.append(edit)
        self.entries.append({"id": entry_id, "kind": edit["kind"], "label": edit["label"], "edit": copy.deepcopy(edit)})
        self.undo_stack.append({"edit_id": entry_id, "edit": copy.deepcopy(edit)})
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        out = copy.deepcopy(preview)
        out.update({
            "action": "apply_edit", "accepted": True, "committed": {
                "scope": "isolated_virtual", "edit_id": entry_id, "edit": copy.deepcopy(edit),
                "parent_untouched": True, "virtual_override": True, "live_branch_mutated": False,
            },
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": bool(control is not None)}),
            "command": {"id": command_id},
        })
        return out

    def undo(self, *, command_id: str, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in QKV workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec["edit_id"]
        self.state.edits = [e for e in self.state.edits if e.get("id") != eid]
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": QKV_SCHEMA, "version": QKV_VERSION, "ok": True, "action": "undo", "accepted": True,
            "reverted": {"kind": rec["edit"]["kind"], "edit_id": eid, "restored": True},
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind(), "parent_untouched": True, "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, history: Any = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.state.edits or self.entries or self.undo_stack)
        self.state = QkvState()
        self.entries.clear()
        self.undo_stack.clear()
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": QKV_SCHEMA, "version": QKV_VERSION, "ok": True, "action": "reset", "accepted": True,
            "changed": changed, "workspace": self.summary(), "workspace_revision": int(self.revision),
            "bind": self.engine.bind(), "parent_untouched": True, "command": {"id": command_id},
        }


class QkvManager:
    """v1 branch-scoped isolated QKV workspace + idempotent command handling."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, QkvWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> QkvWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown qkv workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = QkvWorkspaceIsolated(
                workspace_id=f"qkvws-v1-{key}", control_id=f"v1:{key}", session=self.s, model=self.m, tok=self.tok, branch_key=key,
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
                "schema": QKV_SCHEMA, "version": QKV_VERSION, "ok": True,
                "workspace": ws.summary(), "bind": QkvEngine(self.s, self.m, self.tok).bind(),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id, "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "labels": {"state": "read-only v1 isolated QKV workspace state bound to returned session/cache revisions; edits never mutate live v1 state"},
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
            raise _err("invalid_request", "command_id is required (1..128 chars) for qkv workspace commands", reason="missing_command_id")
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
                    raise _err("command_conflict", "command_id was already used with a different QKV workspace request", status=409, reason="command_id_reused", command_id=command_id)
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
                raise _err("invalid_request", f"unknown QKV workspace command op {op!r}", reason="unknown_op")
            out["schema"] = QKV_SCHEMA
            out["version"] = QKV_VERSION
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
