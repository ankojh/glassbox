"""Ticket 22 · Reversible structural surgery for the running transformer.

Authoritative Python model of the ordered execution graph:

* ordered graph slots with stable ids and source-layer weights,
* bypass, repeat, reorder, residual scales, mask/activation/normalization and
  supported positional (RoPE) policies,
* transactional apply/undo/redo on isolated branch state with rollback,
* scope remapping/orphaning for interventions, counterfactual edits and
  breakpoints plus cache rebuilds with explicit invalidation events,
* named graph presets stamped with the model fingerprint.

The legacy v1 path (``knobs.layer_order``) is untouched when no active graph is
stored on the model.  Applying/undoing a graph is evaluated by the real
``Model._forward_sequence``; previews are read-only and clearly labelled.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from typing import Any, Mapping, Sequence

import torch

from . import history as H
from . import weights as WtMod
from .model import ACTIVATIONS

SURGERY_SCHEMA = "glassbox.v2.surgery"
SURGERY_VERSION = 1
GRAPH_SCHEMA = "glassbox.v2.graph"
GRAPH_VERSION = 1
BUILDER_TICKET = "35-builder"
MAX_UNDO = 16
MAX_LOG = 64
BUILTIN_NAMES = ("identity", "v1_baseline")
_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._\-]{0,63}$")

SLOT_KEYS = (
    "id", "source", "bypass", "attn_scale", "mlp_scale", "mask", "activation",
    "input_norm", "post_norm", "rope", "rope_theta", "rope_scale",
)
SLOT_DEFAULTS = {
    "bypass": False,
    "attn_scale": 1.0,
    "mlp_scale": 1.0,
    "mask": "inherit",
    "activation": "inherit",
    "input_norm": "inherit",
    "post_norm": "inherit",
    "rope": "inherit",
    "rope_theta": None,
    "rope_scale": None,
}
MASK_POLICIES = ("inherit", "causal", "noncausal")
ROPE_POLICIES = ("inherit", "on", "off")
EMPTY_POLICIES = ("reject", "allow")
BUILDER_REQUEST_KEYS = {
    "fresh_weights", "requires_fresh_weights", "needs_fresh_weights", "resize",
    "new_weights", "new_layers", "num_hidden_layers", "hidden_size", "d_model",
    "intermediate_size", "d_ff", "vocab_size", "num_attention_heads", "n_heads",
    "num_key_value_heads", "n_kv_heads", "architecture", "builder", "fresh",
}
BUILDER_OPS = {"resize", "fresh_weights", "new_weights", "builder", "add_layers", "resize_weights", "expand_weights"}
EDIT_OPS = {
    "set", "bypass", "skip", "unskip", "enable", "disable", "remove", "delete_slot",
    "repeat", "reorder", "scale", "mask", "activation", "act_fn", "norm", "rope",
    "position", "options", "update_slot", "configure", "empty_policy",
}


class SurgeryError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> SurgeryError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return SurgeryError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _finite_number(raw: Any, field: str, *, default: float | None = None, positive: bool = False) -> float:
    if raw is None and default is not None:
        return float(default)
    if raw is None:
        raise _err("invalid_request", f"{field} is required", reason=f"missing_{field}")
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    if isinstance(raw, str):
        try:
            val = float(raw.strip())
        except Exception:
            raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field} must be finite", reason="nonfinite_number", field=field)
    if positive and val <= 0.0:
        raise _err("invalid_request", f"{field} must be > 0", reason="value_out_of_range", field=field, value=val)
    return float(val)


def _strict_int(raw: Any, field: str, *, default: int | None = None) -> int:
    if raw is None and default is not None:
        return int(default)
    if raw is None:
        raise _err("invalid_request", f"{field} is required", reason=f"missing_{field}")
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
    if isinstance(raw, int):
        val = int(raw)
    elif isinstance(raw, float) and math.isfinite(raw) and float(raw).is_integer():
        val = int(raw)
    elif isinstance(raw, str) and re.fullmatch(r"[+-]?\d+", raw.strip()):
        val = int(raw.strip())
    else:
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
    return val


def _parse_bool(raw: Any, field: str) -> bool:
    if isinstance(raw, bool):
        return bool(raw)
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "on", "yes"):
            return True
        if s in ("false", "0", "off", "no"):
            return False
    raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_boolean", field=field)


def _parse_switch(raw: Any, field: str) -> Any:
    """Normalize a per-slot norm switch to 'inherit' | bool."""
    if raw is None:
        return "inherit"
    if isinstance(raw, str) and raw.strip().lower() in ("inherit", "default", "global"):
        return "inherit"
    if isinstance(raw, str) and raw.strip().lower() in ("on", "true", "enabled", "yes"):
        return True
    if isinstance(raw, str) and raw.strip().lower() in ("off", "false", "disabled", "no"):
        return False
    if isinstance(raw, bool):
        return raw
    raise _err("invalid_request", f"{field} must be inherit/true/false", reason="invalid_norm_switch", field=field)


# ------------------------------------------------------------------ validation
def _builder_route(m, op: str | None, raw: Any) -> dict[str, Any] | None:
    keys: list[str] = []
    if op and str(op).strip().lower() in BUILDER_OPS:
        keys.append(str(op).strip().lower())
    if isinstance(raw, Mapping):
        for k in sorted(BUILDER_REQUEST_KEYS):
            if k in raw and raw.get(k) is not None and raw.get(k) is not False:
                keys.append(k)
        for sub in ("graph", "params"):
            nested = raw.get(sub)
            if isinstance(nested, Mapping):
                for k in sorted(BUILDER_REQUEST_KEYS):
                    if k in nested and nested.get(k) is not None and nested.get(k) is not False:
                        keys.append(f"{sub}.{k}")
    if not keys:
        return None
    return {
        "route": "builder",
        "ticket": BUILDER_TICKET,
        "requires_fresh_weights": True,
        "requested_fields": sorted(set(keys))[:16],
        "message": (
            "This structural change requires fresh/resized weight tensors, so it is routed to the later "
            f"model builder (ticket {BUILDER_TICKET}). Pretrained matrices are never resized silently; "
            "the live graph, cache and history were left untouched."
        ),
    }


def normalize_graph(m, raw: Any, *, prefix: str = "slot") -> dict[str, Any]:
    route = _builder_route(m, None, raw)
    if route is not None:
        raise SurgeryError("requires_builder", route["message"], status=409, details=route)
    if isinstance(raw, (list, tuple)):
        raw = {"slots": raw}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "graph must be an object with an ordered slots list", reason="invalid_graph")
    raw_slots = raw.get("slots")
    if not isinstance(raw_slots, (list, tuple)):
        raise _err("invalid_request", "graph.slots must be an ordered list", reason="missing_slots")
    slots: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    L = int(m.L)
    for idx, item in enumerate(raw_slots):
        if isinstance(item, bool):
            raise _err("invalid_request", f"slot {idx} must be an object", reason="invalid_slot", slot=idx)
        if isinstance(item, int):
            item = {"source": int(item)}
        if not isinstance(item, Mapping):
            raise _err("invalid_request", f"slot {idx} must be an object", reason="invalid_slot", slot=idx)
        unknown = [str(k) for k in item.keys() if k not in SLOT_KEYS]
        builder_unknown = [k for k in unknown if k in BUILDER_REQUEST_KEYS]
        if builder_unknown:
            route = _builder_route(m, None, {k: item.get(k) for k in builder_unknown})
            raise SurgeryError("requires_builder", str(route["message"]), status=409, details=route)
        if unknown:
            raise _err("invalid_request", f"unknown slot field {unknown[0]!r}", reason="unknown_slot_field", field=unknown[0], slot=idx)
        if "source" not in item or item.get("source") is None:
            raise _err("invalid_request", f"slot {idx} is missing source layer index", reason="missing_source", slot=idx)
        source_raw = item.get("source")
        try:
            source = _strict_int(source_raw, "source")
        except SurgeryError:
            raise _err("invalid_request", f"slot {idx} source must be an integer layer index", reason="invalid_source", slot=idx, source=source_raw)
        if source < 0 or source >= L:
            raise _err("invalid_request", f"source layer {source} is outside [0, {L})", reason="source_out_of_range", slot=idx, source=source, layer_count=L)
        sid = item.get("id")
        if sid is None:
            sid = f"{prefix}-{idx}"
        if not isinstance(sid, str) or not sid.strip():
            raise _err("invalid_request", f"slot {idx} id must be a non-empty string", reason="invalid_slot_id", slot=idx)
        sid = sid.strip()
        if len(sid) > 80:
            raise _err("invalid_request", "slot id is too long (max 80)", reason="invalid_slot_id", slot=idx)
        if sid in seen_ids:
            raise _err("invalid_request", f"duplicate slot id {sid!r}", reason="duplicate_slot_id", slot=idx, id=sid)
        seen_ids.add(sid)
        bypass = _parse_bool(item.get("bypass", False), "bypass")
        attn_scale = _finite_number(item.get("attn_scale", 1.0), "attn_scale", default=1.0)
        mlp_scale = _finite_number(item.get("mlp_scale", 1.0), "mlp_scale", default=1.0)
        mask_raw = str(item.get("mask", "inherit") or "inherit").strip().lower()
        mask_aliases = {"default": "inherit", "global": "inherit", "bidirectional": "noncausal", "full": "noncausal", "causal_mask": "causal"}
        mask = mask_aliases.get(mask_raw, mask_raw)
        if mask not in MASK_POLICIES:
            raise _err("invalid_request", f"unknown mask policy {item.get('mask')!r}; allowed: {', '.join(MASK_POLICIES)}", reason="invalid_mask_policy", policy=item.get("mask"), allowed=list(MASK_POLICIES))
        act_raw = item.get("activation", "inherit")
        if act_raw is None:
            act_raw = "inherit"
        if not isinstance(act_raw, str):
            raise _err("invalid_request", "activation must be 'inherit' or an activation name", reason="invalid_activation", value=act_raw)
        act = act_raw.strip().lower()
        if act in ("default", "global", "inherit"):
            act = "inherit"
        if act == "none":
            act = "identity"
        if act != "inherit" and act not in ACTIVATIONS:
            raise _err("invalid_request", f"unknown activation {act_raw!r}; allowed: inherit or {', '.join(ACTIVATIONS)}", reason="invalid_activation", value=act_raw, allowed=["inherit", *list(ACTIVATIONS)])
        input_norm = _parse_switch(item.get("input_norm", "inherit"), "input_norm")
        post_norm = _parse_switch(item.get("post_norm", "inherit"), "post_norm")
        rope_raw = item.get("rope", "inherit")
        if rope_raw is None:
            rope_raw = "inherit"
        if isinstance(rope_raw, bool):
            rope = "on" if rope_raw else "off"
        elif isinstance(rope_raw, str):
            r = rope_raw.strip().lower()
            if r in ("inherit", "default", "global"):
                rope = "inherit"
            elif r in ("on", "true", "rope", "enabled", "yes"):
                rope = "on"
            elif r in ("off", "false", "none", "disabled", "no"):
                rope = "off"
            else:
                raise _err("invalid_request", f"unknown rope policy {rope_raw!r}; allowed: inherit, on, off", reason="invalid_rope_policy", value=rope_raw, allowed=list(ROPE_POLICIES))
        else:
            raise _err("invalid_request", "rope policy must be inherit/on/off", reason="invalid_rope_policy", value=rope_raw)
        rope_theta = item.get("rope_theta")
        if rope_theta is not None and not (isinstance(rope_theta, str) and rope_theta.strip() == ""):
            rope_theta = _finite_number(rope_theta, "rope_theta", positive=True)
        else:
            rope_theta = None
        rope_scale = item.get("rope_scale")
        if rope_scale is not None and not (isinstance(rope_scale, str) and rope_scale.strip() == ""):
            rope_scale = _finite_number(rope_scale, "rope_scale", positive=True)
        else:
            rope_scale = None
        if not bool(getattr(m, "supports_rope", True)) and (rope != "inherit" or rope_theta is not None or rope_scale is not None):
            raise SurgeryError(
                "unsupported_model_policy",
                "RoPE controls are disabled: " + str(getattr(m, "rope_disabled_reason", "") or "this model uses learned absolute position embeddings"),
                status=400,
                details={"reason": "rope_controls_disabled", "slot": idx,
                         "field": "rope", "rope": rope, "rope_theta": rope_theta, "rope_scale": rope_scale,
                         "detail": str(getattr(m, "rope_disabled_reason", "") or "learned absolute position embeddings")},
            )
        slots.append({
            "id": sid,
            "source": int(source),
            "bypass": bool(bypass),
            "attn_scale": float(attn_scale),
            "mlp_scale": float(mlp_scale),
            "mask": mask,
            "activation": act,
            "input_norm": input_norm,
            "post_norm": post_norm,
            "rope": rope,
            "rope_theta": rope_theta,
            "rope_scale": rope_scale,
        })
    ep_raw = raw.get("empty_policy", "reject")
    ep = str(ep_raw or "reject").strip().lower()
    ep_aliases = {"empty_ok": "allow", "identity": "allow", "fail": "reject", "error": "reject"}
    ep = ep_aliases.get(ep, ep)
    if ep not in EMPTY_POLICIES:
        raise _err("invalid_request", f"unknown empty_policy {ep_raw!r}; allowed: reject, allow", reason="invalid_empty_policy", value=ep_raw, allowed=list(EMPTY_POLICIES))
    active_slots = [s for s in slots if not s["bypass"]]
    if not active_slots and ep == "reject":
        raise _err(
            "invalid_request",
            "compiled layer order is empty; set empty_policy='allow' to execute only embed -> final norm/logits, or keep at least one active slot",
            reason="empty_order", empty_policy=ep, slot_count=len(slots),
        )
    name = raw.get("name")
    if name is not None and not isinstance(name, str):
        name = None
    preset = raw.get("preset")
    if preset is not None and not isinstance(preset, str):
        preset = None
    return {
        "schema": GRAPH_SCHEMA,
        "version": GRAPH_VERSION,
        "active": True,
        "name": (str(name).strip()[:80] if isinstance(name, str) and name.strip() else "surgery"),
        "preset": (str(preset).strip()[:64] if isinstance(preset, str) and preset.strip() else None),
        "empty_policy": ep,
        "slots": slots,
    }


# ------------------------------------------------------------ graph state/plans
def _legacy_order(m) -> list[int]:
    o = m.knobs.get("layer_order")
    return list(range(int(m.L))) if o is None else [int(x) for x in list(o)]


def baseline_editor_config(m) -> dict[str, Any]:
    slots = []
    for idx, src in enumerate(_legacy_order(m)):
        slots.append({"id": f"slot-{idx}", "source": int(src), **copy.deepcopy(SLOT_DEFAULTS)})
    return {
        "schema": GRAPH_SCHEMA,
        "version": GRAPH_VERSION,
        "active": False,
        "name": "v1_baseline",
        "preset": None,
        "empty_policy": "reject",
        "slots": slots,
    }


def current_active_graph(m) -> dict[str, Any] | None:
    g = m.knobs.get("graph") if isinstance(m.knobs, Mapping) else None
    if isinstance(g, Mapping) and g.get("active", True) and isinstance(g.get("slots"), (list, tuple)):
        return normalize_graph(m, g, prefix="slot")
    return None


def effective_graph_config(m) -> dict[str, Any]:
    active = current_active_graph(m)
    if active is not None:
        return active
    return baseline_editor_config(m)


def active_baseline_graph(m) -> dict[str, Any] | None:
    raw = m.knobs.get("graph") if isinstance(m.knobs, Mapping) else None
    if isinstance(raw, Mapping) and raw.get("active", True) and isinstance(raw.get("slots"), (list, tuple)):
        return copy.deepcopy(raw)
    return None


def _knobs_with_graph(m, graph: dict[str, Any] | None) -> dict[str, Any]:
    kn = copy.deepcopy(dict(getattr(m, "knobs", {}) or {}))
    kn["graph"] = copy.deepcopy(graph) if graph is not None else None
    return kn


def _knobs_fingerprint(m, graph: dict[str, Any] | None) -> str:
    kn = _knobs_with_graph(m, graph)
    eps = getattr(m, "norm_eps_overrides", None)
    if eps:
        return H.canonical_hash(H.json_safe({"knobs": kn, "norm_eps_overrides": dict(eps)}))
    return H.canonical_hash(H.json_safe(kn))


def compile_plan_for_graph(m, graph: dict[str, Any] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kn = _knobs_with_graph(m, graph)
    return kn, m.graph_plan(kn)


def plan_public(m, plan: Sequence[Mapping[str, Any]], knobs: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    kn = dict(knobs or {})
    global_causal = bool(kn.get("causal", True))
    global_ln = bool(kn.get("layer_norms", True))
    global_act = str(kn.get("act_fn", "silu"))
    rope_supported = bool(getattr(m, "supports_rope", True))
    global_rope = bool(kn.get("use_rope", True)) if rope_supported else False
    global_theta = float(kn.get("rope_theta", 10000.0)) if rope_supported else None
    global_scale = float(kn.get("rope_scale", 1.0)) if rope_supported else None
    for p in plan:
        mask_policy = str(p.get("mask", "inherit"))
        if mask_policy == "causal":
            causal_eff = True
        elif mask_policy == "noncausal":
            causal_eff = False
        else:
            causal_eff = global_causal
        act_policy = str(p.get("activation", "inherit"))
        act_eff = global_act if act_policy == "inherit" else act_policy
        in_norm_raw = p.get("input_norm", "inherit")
        in_norm_eff = global_ln if in_norm_raw == "inherit" else bool(in_norm_raw)
        post_norm_raw = p.get("post_norm", "inherit")
        post_norm_eff = global_ln if post_norm_raw == "inherit" else bool(post_norm_raw)
        rope_policy = str(p.get("rope", "inherit"))
        if not rope_supported:
            rope_eff = False
            theta = None
            rscale = None
        else:
            if rope_policy == "on":
                rope_eff = True
            elif rope_policy == "off":
                rope_eff = False
            else:
                rope_eff = global_rope
            theta = float(p["rope_theta"]) if p.get("rope_theta") is not None else global_theta
            rscale = float(p["rope_scale"]) if p.get("rope_scale") is not None else global_scale
        out.append({
            "slot": int(p.get("slot", len(out))),
            "slot_id": str(p.get("slot_id") or f"slot-{len(out)}"),
            "source": int(p["source"]),
            "occurrence": int(p.get("occurrence", 0)),
            "attn_scale": float(p.get("attn_scale", 1.0)),
            "mlp_scale": float(p.get("mlp_scale", 1.0)),
            "mask_policy": mask_policy,
            "mask_causal_effective": bool(causal_eff),
            "activation_policy": act_policy,
            "activation_effective": act_eff,
            "input_norm_policy": in_norm_raw,
            "post_norm_policy": post_norm_raw,
            "input_norm_effective": bool(in_norm_eff),
            "post_norm_effective": bool(post_norm_eff),
            "rope_policy": rope_policy,
            "rope_effective": bool(rope_eff),
            "rope_theta_effective": theta,
            "rope_scale_effective": rscale,
            "rope_theta_override": p.get("rope_theta"),
            "rope_scale_override": p.get("rope_scale"),
            "rope_supported": rope_supported,
            "rope_disabled_reason": (None if rope_supported else str(getattr(m, "rope_disabled_reason", "") or "learned absolute position embeddings")),
        })
    return out


_SEMANTIC_FIELDS = (
    "source", "occurrence", "attn_scale", "mlp_scale", "mask_causal_effective",
    "activation_effective", "input_norm_effective", "post_norm_effective",
    "rope_effective", "rope_theta_effective", "rope_scale_effective",
)


def plan_semantic(pub: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{k: e.get(k) for k in _SEMANTIC_FIELDS} for e in pub]


def diff_plans(old_pub: Sequence[Mapping[str, Any]], new_pub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    added, removed, changed = [], [], []
    unchanged = 0
    full_fields = (
        "slot", "slot_id", "source", "occurrence", "attn_scale", "mlp_scale",
        "mask_policy", "mask_causal_effective", "activation_policy", "activation_effective",
        "input_norm_policy", "post_norm_policy", "input_norm_effective", "post_norm_effective",
        "rope_policy", "rope_effective", "rope_theta_effective", "rope_scale_effective",
    )
    for i in range(max(len(old_pub), len(new_pub))):
        o = old_pub[i] if i < len(old_pub) else None
        n = new_pub[i] if i < len(new_pub) else None
        if o is None and n is not None:
            added.append({"slot": i, "after": copy.deepcopy(n)})
        elif o is not None and n is None:
            removed.append({"slot": i, "before": copy.deepcopy(o)})
        elif o is not None and n is not None:
            fields = [k for k in full_fields if o.get(k) != n.get(k)]
            if fields:
                changed.append({"slot": i, "slot_id": n.get("slot_id") or o.get("slot_id"), "fields": fields, "before": copy.deepcopy(o), "after": copy.deepcopy(n)})
            else:
                unchanged += 1
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged_count": unchanged,
        "first_divergent_slot": (
            min([a["slot"] for a in added] + [r["slot"] for r in removed] + [c["slot"] for c in changed])
            if (added or removed or changed) else None
        ),
    }


def _first_semantic_divergence(old_pub: Sequence[Mapping[str, Any]], new_pub: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    for i in range(max(len(old_pub), len(new_pub))):
        o = old_pub[i] if i < len(old_pub) else None
        n = new_pub[i] if i < len(new_pub) else None
        if o is None and n is not None:
            return {"slot": i, "reason": "slot_added", "before": None, "after": copy.deepcopy(n)}
        if o is not None and n is None:
            return {"slot": i, "reason": "slot_removed", "before": copy.deepcopy(o), "after": None}
        if o is not None and n is not None:
            fields = [k for k in _SEMANTIC_FIELDS if o.get(k) != n.get(k)]
            if fields:
                return {"slot": i, "reason": "slot_changed", "fields": fields, "before": copy.deepcopy(o), "after": copy.deepcopy(n)}
    return None


# --------------------------------------------------------------------- presets
def _presets_registry(s) -> dict[str, dict[str, Any]]:
    reg = getattr(s, "_surgery_presets", None)
    if not isinstance(reg, dict):
        reg = {}
        try:
            s._surgery_presets = reg
        except Exception:
            pass
    return reg


def clone_presets(s) -> dict[str, dict[str, Any]]:
    return copy.deepcopy(_presets_registry(s))


def restore_presets(s, snap: Mapping[str, Any]) -> None:
    try:
        s._surgery_presets = copy.deepcopy(dict(snap))
    except Exception:
        pass


def _preset_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise _err("invalid_request", "preset name must be a string", reason="invalid_preset_name")
    name = raw.strip()
    if not name:
        raise _err("invalid_request", "preset name is required", reason="invalid_preset_name")
    if name in BUILTIN_NAMES:
        raise _err("invalid_request", f"preset name {name!r} is reserved for a built-in preset", reason="preset_reserved", name=name)
    if not _PRESET_NAME_RE.match(name):
        raise _err("invalid_request", "preset name must start with a letter/number and contain up to 64 letters, numbers, spaces, dot, underscore or dash", reason="invalid_preset_name", name=name)
    return name


def _identity_preset_graph(m) -> dict[str, Any]:
    slots = []
    for i in range(int(m.L)):
        slots.append({"id": f"identity-{i}", "source": i, **copy.deepcopy(SLOT_DEFAULTS)})
    return normalize_graph(m, {"slots": slots, "empty_policy": "reject", "name": "identity", "preset": "identity"})


def _preset_summary(m, name: str, entry: Mapping[str, Any], *, builtin: bool = False) -> dict[str, Any]:
    fp = str(entry.get("model_fingerprint") or "")
    graph = entry.get("graph")
    return {
        "name": name,
        "builtin": bool(builtin),
        "kind": "v1_baseline" if (graph is None and builtin and name == "v1_baseline") else ("graph" if graph is not None else "v1_baseline"),
        "model_fingerprint": fp,
        "matches_current_model_fingerprint": bool(fp == H.model_fingerprint(m)) if fp else True,
        "model_name": str(getattr(m, "name", "")),
        "slot_count": int(len((graph or {}).get("slots", []))) if isinstance(graph, Mapping) else 0,
        "active_slot_count": int(sum(1 for s in (graph or {}).get("slots", []) if not s.get("bypass", False))) if isinstance(graph, Mapping) else 0,
        "created_at": entry.get("created_at"),
        "updated_at": entry.get("updated_at"),
    }


def list_presets(s, m) -> list[dict[str, Any]]:
    reg = _presets_registry(s)
    fp = H.model_fingerprint(m)
    out: list[dict[str, Any]] = []
    ident_graph = _identity_preset_graph(m)
    out.append(_preset_summary(m, "identity", {"graph": ident_graph, "model_fingerprint": fp}, builtin=True))
    out.append(_preset_summary(m, "v1_baseline", {"graph": None, "model_fingerprint": fp}, builtin=True))
    for name in sorted(reg.keys()):
        out.append(_preset_summary(m, name, reg[name], builtin=False))
    return out


def validate_preset_save(m, params: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    p = copy.deepcopy(dict(params or {}))
    route = _builder_route(m, None, p)
    if route is not None:
        raise SurgeryError("requires_builder", route["message"], status=409, details=route)
    name = _preset_name(p.get("name"))
    if "graph" in p:
        raw = p.get("graph")
        if raw is None or (isinstance(raw, Mapping) and raw.get("active") is False):
            graph = None
        else:
            graph = normalize_graph(m, raw)
    elif "slots" in p:
        raw = {k: v for k, v in p.items() if k in ("slots", "empty_policy", "name", "preset", "active")}
        graph = normalize_graph(m, raw)
    else:
        graph = current_active_graph(m)
    return name, graph


def save_preset(s, m, params: Mapping[str, Any]) -> dict[str, Any]:
    name, graph = validate_preset_save(m, params)
    reg = _presets_registry(s)
    existing = reg.get(name)
    now = time.time()
    entry = {
        "name": name,
        "graph": copy.deepcopy(graph) if graph is not None else None,
        "model_fingerprint": H.model_fingerprint(m),
        "model_version": int(getattr(m, "version", 0)),
        "model_name": str(getattr(m, "name", "")),
        "created_at": float(existing.get("created_at", now)) if existing else now,
        "updated_at": now,
    }
    reg[name] = entry
    return {"preset": _preset_summary(m, name, entry, builtin=False), "replaced": existing is not None}


def delete_preset(s, m, params: Mapping[str, Any]) -> dict[str, Any]:
    name = params.get("name") if isinstance(params, Mapping) else params
    if isinstance(name, str) and name.strip() in BUILTIN_NAMES:
        raise _err("invalid_request", f"built-in preset {name.strip()!r} cannot be deleted", reason="preset_builtin", name=name.strip())
    name = _preset_name(name)
    reg = _presets_registry(s)
    if name not in reg:
        raise SurgeryError("not_found", f"unknown surgery preset {name!r}", status=404, details={"reason": "unknown_preset", "name": name})
    removed = reg.pop(name)
    return {"preset": _preset_summary(m, name, removed, builtin=False), "deleted": True}


def load_preset_candidate(s, m, params: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    name_raw = params.get("name") if isinstance(params, Mapping) else params
    if isinstance(name_raw, str) and name_raw.strip() == "identity":
        return _identity_preset_graph(m), "identity"
    if isinstance(name_raw, str) and name_raw.strip() == "v1_baseline":
        return None, "v1_baseline"
    name = _preset_name(name_raw)
    reg = _presets_registry(s)
    if name not in reg:
        raise SurgeryError("not_found", f"unknown surgery preset {name!r}", status=404, details={"reason": "unknown_preset", "name": name})
    entry = reg[name]
    current_fp = H.model_fingerprint(m)
    stored_fp = str(entry.get("model_fingerprint") or "")
    if stored_fp and stored_fp != current_fp:
        raise SurgeryError(
            "preset_stale",
            "saved graph preset was created for a different model fingerprint; retune and save it again",
            status=409,
            details={
                "reason": "model_fingerprint_changed",
                "preset": name,
                "preset_model_fingerprint": stored_fp,
                "current_model_fingerprint": current_fp,
            },
        )
    raw = entry.get("graph")
    if raw is None:
        return None, name
    return normalize_graph(m, raw), name


# ------------------------------------------------------------- scope remapping
def _slot_index_for(slots: Sequence[Mapping[str, Any]], raw: Any, *, field: str = "slot") -> int:
    if raw is None:
        raise _err("invalid_request", f"{field} is required", reason="missing_slot")
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be an index or slot id", reason="invalid_slot")
    if isinstance(raw, int):
        if raw < 0 or raw >= len(slots):
            raise _err("invalid_request", f"{field} {raw} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=raw, slot_count=len(slots))
        return raw
    if isinstance(raw, str):
        for i, sl in enumerate(slots):
            if str(sl.get("id")) == raw:
                return i
        if re.fullmatch(r"[+-]?\d+", raw.strip()):
            idx = int(raw.strip())
            if 0 <= idx < len(slots):
                return idx
            raise _err("invalid_request", f"{field} {idx} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=idx, slot_count=len(slots))
        raise _err("invalid_request", f"unknown slot id {raw!r}", reason="slot_not_found", slot_id=raw)
    raise _err("invalid_request", f"{field} must be an index or slot id", reason="invalid_slot")


def _map_old_slot_to_new(old_entry: Mapping[str, Any], new_pub: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    by_id = {e["slot_id"]: e for e in new_pub}
    hit = by_id.get(str(old_entry.get("slot_id")))
    if hit is not None:
        return hit
    matches = [e for e in new_pub if int(e["source"]) == int(old_entry["source"]) and int(e["occurrence"]) == int(old_entry["occurrence"])]
    if len(matches) == 1:
        return matches[0]
    return None


def _layer_scope_matches(layer_scope: Any, source: int) -> bool:
    if layer_scope in (None, "all"):
        return True
    if isinstance(layer_scope, list):
        return any(int(x) == int(source) for x in layer_scope if not isinstance(x, bool) and isinstance(x, (int, float, str)))
    if isinstance(layer_scope, bool):
        return True
    try:
        return int(layer_scope) == int(source)
    except Exception:
        return False


def _operation_available_at_slot(op: str | None, entry: Mapping[str, Any]) -> str | None:
    if not op:
        return None
    if op in ("rope_q", "rope_k"):
        return None if bool(entry.get("rope_effective")) else "operation_unavailable_rope_disabled"
    if op == "input_norm":
        return None if bool(entry.get("input_norm_effective")) else "operation_unavailable_norm_disabled"
    if op == "post_attention_norm":
        return None if bool(entry.get("post_norm_effective")) else "operation_unavailable_norm_disabled"
    return None


def _operation_available_globally(op: str | None, new_pub: Sequence[Mapping[str, Any]]) -> str | None:
    if not op:
        return None
    if op in ("rope_q", "rope_k", "position_setup"):
        return None if any(bool(e.get("rope_effective")) for e in new_pub) else "operation_unavailable_rope_disabled"
    if op == "input_norm":
        return None if any(bool(e.get("input_norm_effective")) for e in new_pub) else "operation_unavailable_norm_disabled"
    if op == "post_attention_norm":
        return None if any(bool(e.get("post_norm_effective")) for e in new_pub) else "operation_unavailable_norm_disabled"
    return None


def _has_mask_override(pub: Sequence[Mapping[str, Any]]) -> bool:
    return any(str(e.get("mask_policy", "inherit")) != "inherit" for e in pub)


def _has_rope_override(pub: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        str(e.get("rope_policy", "inherit")) != "inherit"
        or e.get("rope_theta_override") is not None
        or e.get("rope_scale_override") is not None
        for e in pub
    )


def _empty_scope_report() -> dict[str, Any]:
    return {
        "interventions": {"remapped": [], "orphaned": [], "unchanged_count": 0},
        "edits": {"remapped": [], "orphaned": [], "unchanged_count": 0},
        "breakpoints": {"remapped": [], "invalidated": [], "unchanged_count": 0},
        "summary": {"remapped": 0, "orphaned": 0, "invalidated_breakpoints": 0},
    }


def compute_scope_report(
    old_pub: Sequence[Mapping[str, Any]],
    new_pub: Sequence[Mapping[str, Any]],
    *,
    interventions: Sequence[Mapping[str, Any]] | None,
    breakpoints: Sequence[Mapping[str, Any]] | None,
    edits: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute explicit remaps/orphans for scoped edits, plus transformed copies."""
    report = _empty_scope_report()
    new_interventions: list[dict[str, Any]] = []
    new_by_id = {str(e["slot_id"]): e for e in new_pub}
    new_sources = {int(e["source"]) for e in new_pub}
    occ_count: dict[int, int] = {}
    for e in new_pub:
        occ_count[int(e["source"])] = occ_count.get(int(e["source"]), 0) + 1
    old_by_slot = {int(e["slot"]): e for e in old_pub}

    def map_slot(old_idx: int, iv: Mapping[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]:
        old_entry = old_by_slot.get(int(old_idx))
        if old_entry is None:
            return None, None, "slot_out_of_range"
        hit = _map_old_slot_to_new(old_entry, new_pub)
        if hit is None:
            # try unique source/occurrence fallback was already inside helper
            return None, None, "slot_removed_or_bypassed"
        if not _layer_scope_matches(iv.get("layer", "all"), int(hit["source"])):
            return None, None, "source_layer_scope_mismatch"
        return int(hit["slot"]), dict(hit), None

    for iv in list(interventions or []):
        orig = copy.deepcopy(dict(iv))
        cur = copy.deepcopy(dict(iv))
        has_slot = cur.get("slot") is not None
        has_slots = isinstance(cur.get("slots"), list) and len(cur.get("slots")) > 0
        orphan_reason: str | None = None
        old_scope: dict[str, Any] = {}
        new_scope: dict[str, Any] = {}
        if has_slot:
            old_slot = _strict_int(cur.get("slot"), "slot")
            old_scope["slot"] = old_slot
            mapped, _entry, reason = map_slot(old_slot, cur)
            if mapped is None:
                orphan_reason = reason
            else:
                cur["slot"] = mapped
                new_scope["slot"] = mapped
        elif has_slots:
            old_slots = [int(x) for x in cur.get("slots") or []]
            old_scope["slots"] = old_slots
            mapped_list = []
            for old_slot in old_slots:
                mapped, _entry, reason = map_slot(old_slot, cur)
                if mapped is None:
                    orphan_reason = reason
                    break
                mapped_list.append(mapped)
            if orphan_reason is None:
                cur["slots"] = mapped_list
                new_scope["slots"] = mapped_list
        else:
            layer_scope = cur.get("layer", "all")
            if layer_scope not in (None, "all"):
                vals = layer_scope if isinstance(layer_scope, list) else [layer_scope]
                missing = []
                for lv in vals:
                    try:
                        li = int(lv)
                    except Exception:
                        missing.append(lv)
                        continue
                    if li not in new_sources:
                        missing.append(li)
                if missing:
                    orphan_reason = "source_layer_removed"
                    old_scope["layer"] = copy.deepcopy(layer_scope)
        if orphan_reason is not None:
            cur["orphaned"] = True
            cur["orphaned_reason"] = orphan_reason
            cur["orphaned_at"] = time.time()
            cur["orphaned_scope"] = copy.deepcopy(old_scope or {"slot": orig.get("slot", orig.get("slots", orig.get("layer")))})
            if cur.get("enabled", True):
                cur["enabled_before_orphan"] = True
                cur["enabled"] = False
            report["interventions"]["orphaned"].append({
                "kind": "intervention", "id": cur.get("id"), "type": cur.get("type"),
                "action": "orphaned", "reason": orphan_reason,
                "previous_scope": old_scope or {"slot": orig.get("slot", orig.get("slots")), "layer": orig.get("layer")},
                "marked_disabled": not bool(cur.get("enabled", True)),
            })
        else:
            # clear prior orphan markers if the scope maps again
            if cur.get("orphaned"):
                cur.pop("orphaned", None)
                cur.pop("orphaned_reason", None)
                cur.pop("orphaned_at", None)
                cur.pop("orphaned_scope", None)
                if cur.pop("enabled_before_orphan", False):
                    cur["enabled"] = True
            if new_scope and (new_scope.get("slot") != old_scope.get("slot") or new_scope.get("slots") != old_scope.get("slots")):
                cur["scope_remap"] = {"at": time.time(), "from": copy.deepcopy(old_scope), "to": copy.deepcopy(new_scope)}
                report["interventions"]["remapped"].append({
                    "kind": "intervention", "id": cur.get("id"), "type": cur.get("type"),
                    "action": "remapped", "from": old_scope, "to": new_scope,
                })
            else:
                report["interventions"]["unchanged_count"] += 1
        new_interventions.append(cur)

    # counterfactual edits are bound to recorded event fingerprints/indices; a graph
    # change alters the recorded execution stream, so they are explicitly orphaned.
    orphaned_edits: list[dict[str, Any]] = []
    for e in list(edits or []):
        tgt = e.get("target") or {}
        orphaned_edits.append({
            "kind": "edit", "id": e.get("id"), "action": "orphaned",
            "reason": "graph_changed_event_binding_invalid",
            "previous_target": {
                "event_index": tgt.get("event_index"),
                "operation": tgt.get("operation"),
                "slot": tgt.get("slot"),
                "source_layer": tgt.get("source_layer"),
                "occurrence": tgt.get("occurrence"),
                "event_fingerprint": tgt.get("event_fingerprint"),
            },
            "scope": e.get("scope"),
            "timing": e.get("timing"),
            "action_type": e.get("action"),
        })
    report["edits"]["orphaned"] = copy.deepcopy(orphaned_edits)
    report["edits"]["unchanged_count"] = 0

    new_rules: list[dict[str, Any]] = []
    old_pub_by_slot = old_by_slot
    for rule in list(breakpoints or []):
        cur = copy.deepcopy(dict(rule))
        if cur.get("invalidated"):
            report["breakpoints"]["unchanged_count"] += 1
            new_rules.append(cur)
            continue
        pred = cur.get("predicate")
        if not isinstance(pred, Mapping) or not pred:
            report["breakpoints"]["unchanged_count"] += 1
            new_rules.append(cur)
            continue
        p = copy.deepcopy(dict(pred))
        status = "unchanged"
        detail: str | None = None
        remap_info: dict[str, Any] | None = None

        def invalidate(reason: str) -> None:
            nonlocal status, detail
            status = "incompatible"
            detail = reason

        try:
            slot_present = p.get("slot") is not None
            src_present = p.get("source_layer") is not None
            occ_present = p.get("occurrence") is not None
            op = str(p.get("operation")) if p.get("operation") is not None else None
            if slot_present:
                old_slot = _strict_int(p.get("slot"), "slot")
                old_entry = old_pub_by_slot.get(old_slot)
                if old_entry is None:
                    invalidate("slot_out_of_range")
                else:
                    hit = new_by_id.get(str(old_entry["slot_id"])) or _map_old_slot_to_new(old_entry, new_pub)
                    if hit is None:
                        invalidate("slot_removed_or_bypassed")
                    elif int(hit["source"]) != int(old_entry["source"]):
                        invalidate("slot_source_changed")
                    elif src_present and int(p["source_layer"]) != int(hit["source"]):
                        invalidate("source_layer_mismatch")
                    elif occ_present and int(p["occurrence"]) != int(hit["occurrence"]):
                        invalidate("occurrence_mismatch")
                    else:
                        op_reason = _operation_available_at_slot(op, hit)
                        if op_reason:
                            invalidate(op_reason)
                        elif int(hit["slot"]) == old_slot:
                            status = "unchanged"
                        else:
                            p["slot"] = int(hit["slot"])
                            status = "remapped"
                            remap_info = {"slot": {"from": old_slot, "to": int(hit["slot"])}, **{k: hit[k] for k in ("slot_id", "source", "occurrence")}}
            elif src_present:
                src = _strict_int(p.get("source_layer"), "source_layer")
                src_entries = [e for e in new_pub if int(e["source"]) == src]
                if not src_entries:
                    invalidate("source_layer_removed")
                elif occ_present and int(p["occurrence"]) >= len(src_entries):
                    invalidate("occurrence_removed")
                elif op and not any(_operation_available_at_slot(op, e) is None for e in src_entries):
                    invalidate("operation_unavailable")
            elif op:
                op_reason = _operation_available_globally(op, new_pub)
                if op_reason:
                    invalidate(op_reason)
        except SurgeryError as exc:
            invalidate(str(exc.details.get("reason") or "invalid_predicate"))

        if status == "incompatible":
            cur["enabled_before_invalidation"] = bool(cur.get("enabled", True))
            cur["enabled"] = False
            cur["invalidated"] = True
            cur["invalidated_reason"] = "graph_changed"
            cur["invalidated_detail"] = detail
            cur["invalidated_at"] = time.time()
            cur["updated_at"] = time.time()
            report["breakpoints"]["invalidated"].append({
                "id": cur.get("id"), "label": cur.get("label"), "action": "invalidated",
                "reason": detail, "enabled_before": bool(cur.get("enabled_before_invalidation", True)),
                "predicate": copy.deepcopy(cur.get("predicate")),
            })
        elif status == "remapped":
            cur["predicate"] = p
            cur["remapped_from"] = remap_info
            cur["updated_at"] = time.time()
            report["breakpoints"]["remapped"].append({
                "id": cur.get("id"), "label": cur.get("label"), "action": "remapped",
                "remap": copy.deepcopy(remap_info), "predicate_before": copy.deepcopy(pred),
                "predicate_after": copy.deepcopy(p),
            })
        else:
            report["breakpoints"]["unchanged_count"] += 1
        new_rules.append(cur)

    report["summary"] = {
        "remapped": len(report["interventions"]["remapped"]) + len(report["breakpoints"]["remapped"]),
        "orphaned": len(report["interventions"]["orphaned"]) + len(report["edits"]["orphaned"]),
        "invalidated_breakpoints": len(report["breakpoints"]["invalidated"]),
    }
    return report, {
        "interventions": new_interventions,
        "breakpoints": new_rules,
        "orphaned_edits": orphaned_edits,
        "has_edits": bool(edits),
    }


# ------------------------------------------------------------- preview metrics
def _layer_tensor_names(m, source: int) -> list[str]:
    fn = getattr(m, "layer_param_keys", None)
    if callable(fn):
        try:
            return sorted(str(k) for k in fn(int(source)))
        except Exception:
            pass
    prefix = f"model.layers.{int(source)}."
    return sorted(k for k in m.W.keys() if k.startswith(prefix))


def _all_layer_tensor_names(m) -> set[str]:
    out: set[str] = set()
    for src in range(int(getattr(m, "L", 0) or 0)):
        out.update(_layer_tensor_names(m, src))
    return out


def _layer_param_numel(m, source: int) -> int:
    return int(sum(int(m.W[k].numel()) for k in _layer_tensor_names(m, source) if k in m.W))


def _non_layer_numel(m) -> int:
    layer_keys = _all_layer_tensor_names(m)
    return int(sum(int(t.numel()) for k, t in m.W.items() if k not in layer_keys))


def _memory_and_sharing(m, old_pub, new_pub) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    d, H, Hkv, dh, ff, L, V = int(m.d), int(m.H), int(m.Hkv), int(m.dh), int(m.ff), int(m.L), int(m.V)
    layer_keys = _all_layer_tensor_names(m)
    non_layer_bytes = sum(int(m.W[k].numel()) * int(m.W[k].element_size()) for k in m.W.keys() if k not in layer_keys)
    total_compute_bytes = sum(int(t.numel()) * int(t.element_size()) for t in m.W.values())
    total_original_bytes = sum(int(t.numel()) * int(t.element_size()) for t in getattr(m, "original", {}).values())
    source_numel = {i: _layer_param_numel(m, i) for i in range(L)}

    def summarize(pub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        counts: dict[int, int] = {}
        for e in pub:
            src = int(e["source"])
            counts[src] = counts.get(src, 0) + 1
        unique_sources = sorted(counts.keys())
        layer_uses = sum(source_numel.get(int(e["source"]), 0) for e in pub)
        non_layer_params = _non_layer_numel(m)
        unique_active_params = sum(source_numel.get(s, 0) for s in unique_sources) + non_layer_params
        executed_uses = layer_uses + non_layer_params
        shared_count = max(0, int(executed_uses - unique_active_params))
        return {
            "slot_count": len(pub),
            "unique_source_layers": unique_sources,
            "unique_source_count": len(unique_sources),
            "source_reference_counts": [
                {"source": int(src), "slots": [int(e["slot"]) for e in pub if int(e["source"]) == int(src)], "uses": int(counts[src])}
                for src in unique_sources
            ],
            "shared_source_layers": [
                {"source": int(src), "uses": int(counts[src]), "slots": [int(e["slot"]) for e in pub if int(e["source"]) == int(src)]}
                for src in unique_sources if counts[src] > 1
            ],
            "shared_slot_count": int(sum(c - 1 for c in counts.values() if c > 1)),
            "logical_parameter_uses": int(executed_uses),
            "unique_active_parameters": int(unique_active_params),
            "shared_parameter_count": int(shared_count),
            "shared_parameter_bytes_avoided": int(shared_count * 4),
            "unique_active_compute_bytes": int(unique_active_params * 4),
            "kv_cache_slots": len(pub),
            "kv_cache_bytes_per_token": int(2 * len(pub) * Hkv * dh * 4),
            "kv_cache_bytes_per_token_mha_equiv": int(2 * len(pub) * H * dh * 4),
        }

    base = summarize(old_pub)
    cand = summarize(new_pub)
    baseline_unused_layers = sorted(set(range(L)) - set(base["unique_source_layers"]))
    candidate_unused_layers = sorted(set(range(L)) - set(cand["unique_source_layers"]))
    parameter_sharing = {
        "baseline": base,
        "candidate": cand,
        "shared_parameter_count": int(cand["shared_parameter_count"]),
        "saved_bytes_by_sharing": int(cand["shared_parameter_bytes_avoided"]),
        "unique_active_parameters_delta": int(cand["unique_active_parameters"] - base["unique_active_parameters"]),
        "shared_slot_delta": int(cand["shared_slot_count"] - base["shared_slot_count"]),
        "storage_aliases": WtMod._storage_alias_groups(m) if hasattr(WtMod, "_storage_alias_groups") else [],
        "tied_embeddings": "true_tied_storage" if bool(getattr(m, "tied", False)) and "lm_head.weight" not in m.W else "distinct",
        "reused_sources": [
            {"source": int(src), "uses": c, "weight_tensors_shared": True}
            for src, c in sorted(
                {int(e["source"]): 0 for e in new_pub}.items()
            )
        ],
    }
    # Fill reuse counts accurately.
    counts_new: dict[int, int] = {}
    for e in new_pub:
        counts_new[int(e["source"])] = counts_new.get(int(e["source"]), 0) + 1
    parameter_sharing["reused_sources"] = [
        {"source": int(src), "uses": int(c), "weight_tensors_shared": bool(c > 1),
         "slots": [int(e["slot"]) for e in new_pub if int(e["source"]) == int(src)]}
        for src, c in sorted(counts_new.items()) if c > 1
    ]
    parameter_sharing["labels"] = {
        "logical_vs_stored": "repeated slots reference the same source layer tensors; logical uses count each slot, unique_active_parameters counts each source tensor once per model (actual storage is not duplicated)",
        "memory": "bytes are derived from tensor dtypes and active slot count; cache byte estimates are not allocated by preview",
    }

    # shapes / compatibility of source weights
    expected = {
        "input_layernorm.weight": [d],
        "post_attention_layernorm.weight": [d],
        "self_attn.q_proj.weight": [d, d],
        "self_attn.k_proj.weight": [Hkv * dh, d],
        "self_attn.v_proj.weight": [Hkv * dh, d],
        "self_attn.o_proj.weight": [d, d],
        "mlp.up_proj.weight": [ff, d],
        "mlp.down_proj.weight": [d, ff],
    }
    source_shapes: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []
    has_layer_shapes = callable(getattr(m, "layer_tensor_shapes", None))
    for src in sorted({int(e["source"]) for e in new_pub}):
        if has_layer_shapes:
            tensors = m.layer_tensor_shapes(src)
            source_shapes[str(src)] = {
                "source": src,
                "tensors": tensors,
                "parameter_count": int(source_numel.get(src, 0)),
                "layout": "native GPT-2 tensors (Conv1D [in,out], fused c_attn)" if getattr(m, "family", "") == "gpt2" else "canonical layer tensors",
            }
            continue
        tensors: dict[str, Any] = {}
        for rel, exp_shape in expected.items():
            name = f"model.layers.{src}.{rel}"
            t = m.W.get(name)
            actual = list(t.shape) if t is not None else None
            tensors[name] = actual
            if t is None:
                issues.append({"source": src, "tensor": name, "issue": "missing_tensor", "expected_shape": exp_shape})
            elif actual != exp_shape:
                issues.append({"source": src, "tensor": name, "issue": "shape_mismatch", "expected_shape": exp_shape, "actual_shape": actual})
        gate_name = f"model.layers.{src}.mlp.gate_proj.weight"
        if gate_name in m.W:
            tensors[gate_name] = list(m.W[gate_name].shape)
            if list(m.W[gate_name].shape) != [ff, d]:
                issues.append({"source": src, "tensor": gate_name, "issue": "shape_mismatch", "expected_shape": [ff, d], "actual_shape": list(m.W[gate_name].shape)})
        source_shapes[str(src)] = {
            "source": src,
            "tensors": tensors,
            "parameter_count": int(source_numel.get(src, 0)),
        }
    shapes = {
        "hidden_size": d,
        "n_heads": H,
        "n_kv_heads": Hkv,
        "d_head": dh,
        "d_ff": ff,
        "vocab_size": V,
        "slot_io": {
            "residual": [d],
            "q": [H, dh],
            "k": [Hkv, dh],
            "v": [Hkv, dh],
            "mlp": [ff, d],
            "logits": [V],
        },
        "sources": source_shapes,
        "compatible": len(issues) == 0,
        "issues": issues,
        "labels": {
            "authoritative": "shapes are read from the actual Model.W tensors; no pretrained matrix is resized or synthesized",
            "builder_route": f"shape-changing requests are routed to the later builder (ticket {BUILDER_TICKET})",
        },
    }

    context_tokens = 0
    memory = {
        "baseline": {
            "slot_count": int(base["slot_count"]),
            "unique_active_compute_bytes": int(base["unique_active_compute_bytes"]),
            "shared_parameter_count": int(base["shared_parameter_count"]),
            "kv_cache_bytes_per_token": int(base["kv_cache_bytes_per_token"]),
            "unused_source_layers": baseline_unused_layers,
        },
        "candidate": {
            "slot_count": int(cand["slot_count"]),
            "unique_active_compute_bytes": int(cand["unique_active_compute_bytes"]),
            "shared_parameter_count": int(cand["shared_parameter_count"]),
            "kv_cache_bytes_per_token": int(cand["kv_cache_bytes_per_token"]),
            "unused_source_layers": candidate_unused_layers,
        },
        "stored_model_parameters": int(m.param_count()),
        "stored_model_compute_bytes": int(total_compute_bytes),
        "stored_model_original_bytes": int(total_original_bytes),
        "unique_active_compute_bytes_delta": int(cand["unique_active_compute_bytes"] - base["unique_active_compute_bytes"]),
        "kv_cache_bytes_per_token_delta": int(cand["kv_cache_bytes_per_token"] - base["kv_cache_bytes_per_token"]),
        "shared_parameter_count": int(cand["shared_parameter_count"]),
        "shared_parameter_bytes_avoided": int(cand["shared_parameter_bytes_avoided"]),
        "context_tokens": int(context_tokens),
        "cache_bytes_for_context": None,
        "labels": {
            "derived": "memory estimates are derived from known tensor shapes/dtypes and active slot count before any allocation",
            "storage": "weights are referenced in place; repeated slots share source tensors and allocate no duplicate parameters; KV cache uses float32 bytes (2 * slots * Hkv * d_head * 4) per token",
        },
    }
    return parameter_sharing, shapes, memory


def _event_incompatible_with_plan(ev: Mapping[str, Any], new_pub: Sequence[Mapping[str, Any]], new_knobs: Mapping[str, Any]) -> str | None:
    op = str(ev.get("operation") or "")
    slot = int(ev.get("slot", -1))
    source = int(ev.get("source_layer", -1))
    occ = int(ev.get("occurrence", 0))
    has_mask_override = _has_mask_override(new_pub)
    has_rope_override = _has_rope_override(new_pub)
    if slot >= 0 and source >= 0:
        if slot >= len(new_pub):
            return "slot_missing"
        entry = new_pub[slot]
        if int(entry["source"]) != source or int(entry["occurrence"]) != occ:
            return "slot_source_or_occurrence_changed"
        reason = _operation_available_at_slot(op, entry)
        if reason:
            return reason
        det = ev.get("details") if isinstance(ev.get("details"), Mapping) else {}
        if op == "attn_add" and float(det.get("attn_scale", 1.0)) != float(entry["attn_scale"]):
            return "residual_scale_changed"
        if op == "mlp_add" and float(det.get("mlp_scale", 1.0)) != float(entry["mlp_scale"]):
            return "residual_scale_changed"
        if op == "gate_activation" and "activation" in det and str(det.get("activation")) != str(entry["activation_effective"]):
            return "activation_changed"
        if op in ("rope_q", "rope_k", "position_setup") and det:
            if "rope_theta" in det and abs(float(det.get("rope_theta")) - float(entry["rope_theta_effective"])) > 1e-12:
                return "rope_theta_changed"
            if "rope_scale" in det and abs(float(det.get("rope_scale")) - float(entry["rope_scale_effective"])) > 1e-12:
                return "rope_scale_changed"
        if op == "mask_setup" and "causal" in det:
            if bool(det.get("causal")) != bool(entry["mask_causal_effective"]):
                return "mask_policy_changed"
        return None
    # global / non-slot events
    if op == "mask_setup" and slot < 0 and has_mask_override:
        return "mask_setup_relocated"
    if op == "position_setup" and slot < 0 and has_rope_override:
        return "position_setup_relocated"
    if op in ("rope_q", "rope_k", "position_setup"):
        reason = _operation_available_globally(op, new_pub)
        if reason:
            return reason
    if op == "input_norm":
        reason = _operation_available_globally(op, new_pub)
        if reason:
            return reason
    if op == "post_attention_norm":
        reason = _operation_available_globally(op, new_pub)
        if reason:
            return reason
    return None


def _earliest_invalidated_point(
    s,
    m,
    old_pub: Sequence[Mapping[str, Any]],
    new_pub: Sequence[Mapping[str, Any]],
    old_knobs: Mapping[str, Any],
    new_knobs: Mapping[str, Any],
    *,
    old_graph: dict[str, Any] | None,
    new_graph: dict[str, Any] | None,
    history=None,
    control_boundary: Mapping[str, Any] | None = None,
    semantic_changed: bool = True,
    cache_will_rebuild: bool | None = None,
) -> dict[str, Any]:
    divergence = _first_semantic_divergence(old_pub, new_pub)
    first_slot = divergence.get("slot") if divergence else None
    old_knobs_fp = _knobs_fingerprint(m, old_graph)
    new_knobs_fp = _knobs_fingerprint(m, new_graph)
    earliest_event = None
    earliest_event_reason = None
    checked_events = 0
    if history is not None:
        for ev in list(getattr(history, "events", []) or []):
            checked_events += 1
            if not semantic_changed and old_knobs_fp == new_knobs_fp:
                break
            # an event at the divergence slot or later is invalidated; also detect structural incompatibility
            ev_slot = int(ev.get("slot", -1))
            incompat = _event_incompatible_with_plan(ev, new_pub, new_knobs)
            if incompat is None and semantic_changed and first_slot is not None and ev_slot >= first_slot and ev_slot >= 0:
                incompat = "slot_changed"
            if incompat is not None:
                earliest_event = {
                    "event_index": int(ev.get("index", -1)),
                    "operation": ev.get("operation"),
                    "slot": ev_slot,
                    "source_layer": ev.get("source_layer"),
                    "occurrence": ev.get("occurrence"),
                    "reason": incompat,
                }
                earliest_event_reason = incompat
                break
        if earliest_event is None and semantic_changed and history.events:
            first_ev = history.events[0]
            earliest_event = {
                "event_index": int(first_ev.get("index", 0)),
                "operation": first_ev.get("operation"),
                "slot": int(first_ev.get("slot", -1)),
                "source_layer": first_ev.get("source_layer"),
                "occurrence": first_ev.get("occurrence", 0),
                "reason": "computed_under_previous_graph",
            }
            earliest_event_reason = "computed_under_previous_graph"
    earliest_cp = None
    incompatible_cp_count = 0
    if history is not None:
        for cp in list(getattr(history, "checkpoints", []) or []):
            fps = getattr(cp, "fingerprints", {}) or {}
            cp_knobs = fps.get("knobs")
            incompatible = (cp_knobs is not None and cp_knobs != new_knobs_fp) or bool(semantic_changed)
            if incompatible:
                incompatible_cp_count += 1
                if earliest_cp is None or int(cp.event_index) < int(earliest_cp["event_index"]):
                    earliest_cp = {
                        "checkpoint_id": cp.id,
                        "event_index": int(cp.event_index),
                        "reason": "knobs_fingerprint_changed" if cp_knobs != new_knobs_fp else "graph_changed",
                        "checkpoint_knobs_fingerprint": cp_knobs,
                        "candidate_knobs_fingerprint": new_knobs_fp,
                    }
    boundary = copy.deepcopy(dict(control_boundary or {})) if isinstance(control_boundary, Mapping) else None
    return {
        "kind": "forward_execution_point",
        "semantic_change": bool(semantic_changed),
        "first_divergent_slot": first_slot,
        "divergence": divergence,
        "recompute_from_slot": 0 if semantic_changed else None,
        "earliest_invalidated_recorded_event": earliest_event,
        "earliest_invalidated_event_index": earliest_event["event_index"] if earliest_event else None,
        "earliest_invalidated_event_reason": earliest_event_reason,
        "earliest_invalidated_checkpoint": earliest_cp,
        "earliest_invalidated_checkpoint_event_index": earliest_cp["event_index"] if earliest_cp else None,
        "incompatible_checkpoint_count": int(incompatible_cp_count),
        "checked_recorded_events": int(checked_events),
        "live_control_boundary": boundary,
        "session_cache_rebuild_required": bool(semantic_changed if cache_will_rebuild is None else cache_will_rebuild),
        "session_context_tokens": int(len(getattr(s, "ctx", []) or [])),
        "knobs_fingerprint_before": old_knobs_fp,
        "knobs_fingerprint_after": new_knobs_fp,
        "labels": {
            "meaning": "first execution slot whose real forward computation changes, plus the earliest recorded event/checkpoint that becomes incompatible; live control apply also requires the next forward boundary and recomputes logits under the new graph",
            "derived": "preview comparison over the current ordered slots/options and bounded history; no live tensor/cache/history mutation",
        },
    }


def _probe_text_info(tok, text: str | None) -> tuple[str, list[int]]:
    t = str(text or "The capital of France is Paris.")
    try:
        ids = [int(x) for x in tok.encode(t)]
    except Exception:
        ids = [1]
    if not ids:
        ids = [1]
    return t, ids


def _logits_effect(m, tok, candidate, old_graph, probe_text: str | None) -> dict[str, Any]:
    text, ids = _probe_text_info(tok, probe_text)
    V = int(getattr(m, "V", 0) or 0)
    ids = [max(0, min(V - 1, i)) if V > 0 else i for i in ids]
    t_ids = torch.tensor([ids], dtype=torch.long)
    pos = torch.arange(len(ids), dtype=torch.float32)

    def run(graph):
        clone = copy.copy(m)
        clone.W = m.W
        clone.original = m.original
        clone.knobs = _knobs_with_graph(m, graph)
        clone.norm_eps_overrides = dict(getattr(m, "norm_eps_overrides", {}) or {})
        with torch.no_grad():
            out = clone.forward(t_ids, pos, logits="last")
        return out.logits[0, -1].detach().clone()

    before = run(old_graph)
    after = run(candidate)
    restored = run(old_graph)
    diff = (after - before).abs()
    rel = float(diff.norm() / before.norm().clamp_min(1e-12))
    def top(lg):
        probs = torch.softmax(lg, -1)
        val, idx = probs.max(-1)
        tid = int(idx.item())
        txt = ""
        try:
            txt = str(tok.text(tid))
        except Exception:
            pass
        return {"token_id": tid, "text": txt, "prob": float(val.item())}
    return {
        "measured": True,
        "probe": {"text": text, "token_count": len(ids), "text_role": "derived_tokenizer_encoding"},
        "before": top(before),
        "after": top(after),
        "comparison": {
            "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "mean_abs_diff": float(diff.mean().item()) if diff.numel() else 0.0,
            "rel_l2_diff": rel,
            "exact_equal": bool(torch.equal(before, after)),
            "top1_match": bool(int(before.argmax()) == int(after.argmax())),
        },
        "restore": {
            "restored_exact": bool(torch.equal(restored, before)),
            "comparison": {
                "exact_equal": bool(torch.equal(restored, before)),
                "max_abs_diff": float((restored - before).abs().max().item()) if restored.numel() else 0.0,
            },
        },
        "labels": {
            "measurement": "real Python forward passes on the live model weights with candidate knobs on a shallow read-only clone; no cache/session state mutated",
            "probe": "held-out text encoded by the active tokenizer; logits at the last token",
        },
    }


def _build_preview_payload(
    s,
    m,
    tok,
    *,
    old_pub,
    new_pub,
    old_graph_editor,
    new_graph_editor,
    old_knobs,
    new_knobs,
    old_active,
    new_active,
    history=None,
    edit_workspace=None,
    control_boundary=None,
    include_model: bool = False,
    probe_text: str | None = None,
    semantic_changed: bool | None = None,
    cache_will_rebuild: bool | None = None,
) -> dict[str, Any]:
    if semantic_changed is None:
        semantic_changed = plan_semantic(old_pub) != plan_semantic(new_pub)
    if cache_will_rebuild is None:
        cache_will_rebuild = bool(semantic_changed or _canonical(old_active) != _canonical(new_active))
    sharing, shapes, memory = _memory_and_sharing(m, old_pub, new_pub)
    memory["context_tokens"] = int(len(getattr(s, "ctx", []) or []))
    memory["baseline"]["cache_bytes_for_context"] = int(memory["baseline"]["kv_cache_bytes_per_token"] * memory["context_tokens"])
    memory["candidate"]["cache_bytes_for_context"] = int(memory["candidate"]["kv_cache_bytes_per_token"] * memory["context_tokens"])
    memory["cache_bytes_for_context"] = int(memory["candidate"]["cache_bytes_for_context"])
    memory["cache_bytes_for_context_delta"] = int(
        memory["candidate"]["cache_bytes_for_context"] - memory["baseline"]["cache_bytes_for_context"]
    )
    edits = list(getattr(edit_workspace, "edits", []) or []) if edit_workspace is not None else []
    breakpoints = list(getattr(history, "breakpoints", []) or []) if history is not None else []
    remap_preview, _transformed = compute_scope_report(
        old_pub, new_pub,
        interventions=copy.deepcopy(list(getattr(s, "interventions", []) or [])),
        breakpoints=copy.deepcopy(breakpoints),
        edits=copy.deepcopy(edits),
    )
    earliest = _earliest_invalidated_point(
        s, m, old_pub, new_pub, old_knobs, new_knobs,
        old_graph=old_active, new_graph=new_active,
        history=history, control_boundary=control_boundary,
        semantic_changed=semantic_changed,
        cache_will_rebuild=cache_will_rebuild,
    )
    graph_diff = diff_plans(old_pub, new_pub)
    graph_diff["active_before"] = bool(old_graph_editor.get("active", False))
    graph_diff["active_after"] = bool(new_graph_editor.get("active", False))
    graph_diff["empty_policy_before"] = old_graph_editor.get("empty_policy")
    graph_diff["empty_policy_after"] = new_graph_editor.get("empty_policy")
    graph_diff["slots_before"] = copy.deepcopy(old_graph_editor.get("slots") or [])
    graph_diff["slots_after"] = copy.deepcopy(new_graph_editor.get("slots") or [])
    effect = {
        "measured": False,
        "reason": "include_model is false",
        "probe": None, "before": None, "after": None, "comparison": None, "restore": None,
    }
    if include_model:
        effect = _logits_effect(m, tok, new_active, old_active, probe_text)
    return {
        "semantic_changed": bool(semantic_changed),
        "diff": graph_diff,
        "parameter_sharing": sharing,
        "shapes": shapes,
        "memory": memory,
        "earliest_invalidated_execution_point": earliest,
        "remap": remap_preview,
        "effect": effect,
        "knobs_fingerprint_before": _knobs_fingerprint(m, old_active),
        "knobs_fingerprint_after": _knobs_fingerprint(m, new_active),
        "labels": {
            "authoritative": "ordered slots/options are compiled by Python Model.graph_plan and executed by Model._forward_sequence; previews run on isolated clones/read-only metadata",
            "derived": "parameter sharing, shapes, memory estimates, diffs and invalidation points are derived metadata bound to the returned session/model/cache revisions",
            "builder_route": f"changes that would resize/synthesize weight tensors are routed to the later builder (ticket {BUILDER_TICKET})",
        },
    }


# ----------------------------------------------------------- presets/building
def build_candidate(m, s, op: str, params: Mapping[str, Any] | None = None) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    p = copy.deepcopy(dict(params or {}))
    op_l = str(op or "set").strip().lower()
    route = _builder_route(m, op_l, p)
    if route is not None:
        raise SurgeryError("requires_builder", route["message"], status=409, details=route)
    if op_l in ("reset", "v1_baseline", "restore_v1", "baseline"):
        return None, "reset", {"op": "reset"}
    if op_l == "preset_load":
        name = p.get("name", p.get("preset"))
        candidate, preset_name = load_preset_candidate(s, m, {"name": name})
        return candidate, "preset_load", {"op": "preset_load", "preset": preset_name}
    if op_l in ("preset_save", "preset_delete"):
        raise _err("invalid_request", f"operation {op_l!r} does not change the graph", reason="not_a_graph_edit")
    base = effective_graph_config(m)
    if op_l in ("set", "apply", "edit", "workspace", "update"):
        if "graph" in p:
            raw = p.get("graph")
        elif "slots" in p or "empty_policy" in p:
            raw = {k: v for k, v in p.items() if k in ("slots", "empty_policy", "name", "preset", "active")}
        else:
            raise _err("invalid_request", "set requires params.graph or params.slots", reason="missing_graph")
        if raw is None:
            return None, "set", {"op": "set"}
        if isinstance(raw, Mapping) and raw.get("active") is False:
            return None, "set", {"op": "set"}
        cand = normalize_graph(m, raw)
        if "name" in p and isinstance(p.get("name"), str) and p.get("name").strip() and "name" not in (raw if isinstance(raw, Mapping) else {}):
            cand["name"] = p["name"].strip()[:80]
        if "preset" in p and isinstance(p.get("preset"), str):
            cand["preset"] = p["preset"].strip()[:64]
        return cand, "set", {"op": "set"}
    if op_l not in EDIT_OPS:
        raise _err("invalid_request", f"unknown surgery operation {op_l!r}", reason="unknown_op", op=op_l)
    slots = copy.deepcopy(base["slots"])
    empty_policy = p.get("empty_policy", base["empty_policy"]) if op_l != "empty_policy" else base["empty_policy"]
    base_name = base.get("name") if base.get("active") else "surgery"
    base_preset = base.get("preset") if base.get("active") else None
    if op_l == "empty_policy":
        if "empty_policy" not in p and "policy" not in p:
            raise _err("invalid_request", "empty_policy is required", reason="missing_parameter", field="empty_policy")
        empty_policy = p.get("empty_policy", p.get("policy"))
    elif op_l in ("bypass", "skip", "unskip", "enable", "disable"):
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if op_l == "bypass":
            val = _parse_bool(p.get("bypass", True), "bypass")
        elif op_l == "skip":
            val = True
        elif op_l == "unskip":
            val = False
        elif op_l == "enable":
            val = False
        else:
            val = True
        slots[idx]["bypass"] = val
    elif op_l in ("remove", "delete_slot"):
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if len(slots) <= 1:
            empty_policy = p.get("empty_policy", empty_policy)
        slots.pop(idx)
    elif op_l == "repeat":
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        count = _strict_int(p.get("count", 1), "count")
        if count < 1 or count > 64:
            raise _err("invalid_request", "repeat count must be in 1..64", reason="invalid_count", count=count)
        existing_ids = {str(sl.get("id")) for sl in slots}
        reps: list[dict[str, Any]] = []
        for n in range(count):
            clone = copy.deepcopy(slots[idx])
            new_id = f"{slots[idx]['id']}-r{n + 1}"
            base_id = f"{slots[idx]['id']}-r{n + 1}"
            suffix = 2
            while new_id in existing_ids:
                new_id = f"{base_id}-{suffix}"
                suffix += 1
            existing_ids.add(new_id)
            clone["id"] = new_id
            reps.append(clone)
        slots = slots[: idx + 1] + reps + slots[idx + 1 :]
    elif op_l == "reorder":
        if "order" in p:
            order = p.get("order")
            if not isinstance(order, list):
                raise _err("invalid_request", "reorder.order must be a list of slot indices or ids", reason="invalid_order")
            if len(order) != len(slots):
                raise _err("invalid_request", f"reorder.order must be a permutation of all {len(slots)} slots", reason="invalid_order", expected=len(slots), got=len(order))
            new_slots: list[dict[str, Any]] = []
            used: set[int] = set()
            for item in order:
                if isinstance(item, bool) or not isinstance(item, (int, str)):
                    raise _err("invalid_request", "reorder.order entries must be slot indices or ids", reason="invalid_order")
                idx = _slot_index_for(slots, item, field="order entry")
                if idx in used:
                    raise _err("invalid_request", f"duplicate slot {item!r} in reorder.order", reason="duplicate_order", slot=item)
                used.add(idx)
                new_slots.append(slots[idx])
            slots = new_slots
        elif "from" in p and "to" in p:
            src = _slot_index_for(slots, p.get("from"), field="from")
            dst_raw = p.get("to")
            if isinstance(dst_raw, int) and not isinstance(dst_raw, bool):
                if dst_raw < 0 or dst_raw >= len(slots):
                    raise _err("invalid_request", f"to {dst_raw} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=dst_raw, slot_count=len(slots))
                dst = dst_raw
            else:
                dst = _slot_index_for(slots, dst_raw, field="to")
            item = slots.pop(src)
            slots.insert(dst, item)
        else:
            raise _err("invalid_request", "reorder requires order (or from/to)", reason="missing_order")
    elif op_l == "scale":
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if "attn_scale" not in p and "mlp_scale" not in p and "scale" not in p:
            raise _err("invalid_request", "scale requires attn_scale and/or mlp_scale", reason="missing_scale")
        if "scale" in p and "attn_scale" not in p and "mlp_scale" not in p:
            val = _finite_number(p.get("scale"), "scale")
            slots[idx]["attn_scale"] = val
            slots[idx]["mlp_scale"] = val
        for key in ("attn_scale", "mlp_scale"):
            if key in p:
                slots[idx][key] = _finite_number(p.get(key), key)
    elif op_l == "mask":
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if "mask" not in p and "policy" not in p:
            raise _err("invalid_request", "mask policy is required", reason="missing_parameter", field="mask")
        slots[idx]["mask"] = p.get("mask", p.get("policy"))
    elif op_l in ("activation", "act_fn"):
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if "activation" not in p and "act_fn" not in p:
            raise _err("invalid_request", "activation is required", reason="missing_parameter", field="activation")
        slots[idx]["activation"] = p.get("activation", p.get("act_fn"))
    elif op_l == "norm":
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        if "input_norm" not in p and "post_norm" not in p:
            raise _err("invalid_request", "norm requires input_norm and/or post_norm", reason="missing_norm_switch")
        for key in ("input_norm", "post_norm"):
            if key in p:
                slots[idx][key] = p.get(key)
    elif op_l in ("rope", "position"):
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        keys = [k for k in ("rope", "rope_theta", "rope_scale") if k in p]
        if not keys:
            raise _err("invalid_request", "rope requires rope, rope_theta and/or rope_scale", reason="missing_rope_option")
        for key in keys:
            slots[idx][key] = p.get(key)
    elif op_l in ("options", "update_slot", "configure"):
        idx = _slot_index_for(slots, p.get("slot", p.get("slot_id")))
        allowed = {"source", "bypass", "attn_scale", "mlp_scale", "mask", "activation", "input_norm", "post_norm", "rope", "rope_theta", "rope_scale"}
        updates = {k: v for k, v in p.items() if k not in ("slot", "slot_id", "op")}
        if not updates:
            raise _err("invalid_request", "options requires at least one slot field", reason="missing_slot_options")
        unknown = [k for k in updates if k not in allowed]
        if unknown:
            raise _err("invalid_request", f"unknown slot field {unknown[0]!r}", reason="unknown_slot_field", field=unknown[0])
        for k, v in updates.items():
            slots[idx][k] = v
    raw_candidate = {
        "schema": GRAPH_SCHEMA,
        "version": GRAPH_VERSION,
        "active": True,
        "empty_policy": empty_policy,
        "name": base_name if base_name != "v1_baseline" else "surgery",
        "preset": base_preset,
        "slots": slots,
    }
    cand = normalize_graph(m, raw_candidate)
    if "name" in p and isinstance(p.get("name"), str) and p.get("name").strip():
        cand["name"] = p["name"].strip()[:80]
    if "preset" in p and isinstance(p.get("preset"), str):
        cand["preset"] = p["preset"].strip()[:64]
    return cand, op_l, {"op": op_l, "params": p}


def resolve_action(
    m,
    s,
    op: str,
    params: Mapping[str, Any] | None = None,
    *,
    undo_stack: Sequence[Mapping[str, Any]] | None = None,
    redo_stack: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    p = copy.deepcopy(dict(params or {}))
    op_l = str(op or "apply").strip().lower()
    if op_l in ("preview", "apply", "edit", "command", "workspace_preview", "update"):
        nested = p.get("op")
        if isinstance(nested, str) and nested.strip():
            op_l = str(p.pop("op")).strip().lower()
        elif any(k in p for k in ("graph", "slots", "empty_policy", "candidate")):
            if "candidate" in p and "graph" not in p:
                p["graph"] = p.pop("candidate")
            op_l = "set"
        else:
            op_l = "set"
    route = _builder_route(m, op_l, p)
    if route is not None:
        raise SurgeryError("requires_builder", route["message"], status=409, details=route)
    if op_l in ("inspect", "state", "preset_list"):
        return {"kind": "inspect", "action_label": "inspect", "params": p}
    if op_l == "preset_save":
        name, graph = validate_preset_save(m, p)
        return {"kind": "preset_save", "action_label": "preset_save", "params": p, "preset_name": name, "preset_graph": graph}
    if op_l == "preset_delete":
        name = p.get("name", p.get("preset"))
        if isinstance(name, str) and name.strip() in BUILTIN_NAMES:
            raise _err("invalid_request", f"built-in preset {name.strip()!r} cannot be deleted", reason="preset_builtin", name=name.strip())
        name = _preset_name(name)
        if name not in _presets_registry(s):
            raise SurgeryError("not_found", f"unknown surgery preset {name!r}", status=404, details={"reason": "unknown_preset", "name": name})
        return {"kind": "preset_delete", "action_label": "preset_delete", "params": p, "preset_name": name}
    if op_l == "undo":
        stack = list(undo_stack or [])
        if not stack:
            raise SurgeryError("invalid_transition", "nothing to undo in surgery workspace", status=409, details={"reason": "undo_empty"})
        entry = stack[-1]
        return {
            "kind": "graph_apply", "action_label": "undo", "params": p,
            "candidate": copy.deepcopy(entry.get("before")), "undo_entry": copy.deepcopy(dict(entry)),
        }
    if op_l == "redo":
        stack = list(redo_stack or [])
        if not stack:
            raise SurgeryError("invalid_transition", "nothing to redo in surgery workspace", status=409, details={"reason": "redo_empty"})
        entry = stack[-1]
        return {
            "kind": "graph_apply", "action_label": "redo", "params": p,
            "candidate": copy.deepcopy(entry.get("after")), "redo_entry": copy.deepcopy(dict(entry)),
        }
    cand, label, meta = build_candidate(m, s, op_l, p)
    return {"kind": "graph_apply", "action_label": label, "candidate": cand, "params": p, "meta": meta}


# ------------------------------------------------------- transaction/snapshot
def _clone_graph_branch_state(st: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(st, dict):
        return None
    return {
        "active": bool(st.get("active", False)),
        "last_branch": st.get("last_branch"),
        "baseline": copy.deepcopy(st.get("baseline")),
        "branches": {k: copy.deepcopy(v) for k, v in (st.get("branches", {}) or {}).items()},
    }


def _graph_branch_state(s) -> dict[str, Any]:
    st = getattr(s, "_graph_branch_state", None)
    if not isinstance(st, dict):
        st = {"active": False, "last_branch": None, "baseline": None, "branches": {}}
        try:
            s._graph_branch_state = st
        except Exception:
            pass
    st.setdefault("branches", {})
    st.setdefault("baseline", None)
    return st


def _record_branch_graph(s, graph: dict[str, Any] | None, *, old_before: dict[str, Any] | None = None) -> None:
    st = _graph_branch_state(s)
    branch = getattr(s, "branch", None)
    if not st.get("active"):
        st["active"] = True
        st["baseline"] = copy.deepcopy(old_before)
        st["branches"] = {branch: copy.deepcopy(old_before)}
    st["branches"].setdefault(branch, copy.deepcopy(st.get("baseline")))
    st["branches"][branch] = copy.deepcopy(graph) if graph is not None else None
    st["last_branch"] = branch


def copy_branch_graph_on_fork(s, parent_branch, child_branch) -> dict[str, Any] | None:
    st = getattr(s, "_graph_branch_state", None)
    if not isinstance(st, dict) or not st.get("active"):
        return None
    branches = st.setdefault("branches", {})
    if parent_branch in branches:
        inherited = copy.deepcopy(branches[parent_branch])
    else:
        inherited = copy.deepcopy(st.get("baseline"))
    branches[child_branch] = inherited
    st["last_branch"] = child_branch
    return {
        "active": True,
        "parent": parent_branch,
        "child": child_branch,
        "inherited_graph": copy.deepcopy(inherited),
        "graph_unchanged": True,
        "label": "forked branch inherited the parent's effective surgery graph; later graph edits stay isolated",
    }


def switch_branch_graph(s, old_branch, new_branch, *, reason: str = "branch_graph_restore") -> dict[str, Any]:
    st = getattr(s, "_graph_branch_state", None)
    if not isinstance(st, dict) or not st.get("active"):
        return {"active": False, "changed": False, "from_branch": old_branch, "to_branch": new_branch, "reason": "branch_graph_isolation_inactive"}
    branches = st.setdefault("branches", {})
    target = copy.deepcopy(branches[new_branch]) if new_branch in branches else copy.deepcopy(st.get("baseline"))
    branches.setdefault(new_branch, copy.deepcopy(target))
    old_raw = current_active_graph(s.m)
    changed = _canonical(old_raw) != _canonical(target)
    invalidation = None
    if changed:
        old_pub = plan_public(s.m, s.m.graph_plan(_knobs_with_graph(s.m, old_raw)), _knobs_with_graph(s.m, old_raw))
        new_knobs = _knobs_with_graph(s.m, target)
        new_pub = plan_public(s.m, s.m.graph_plan(new_knobs), new_knobs)
        semantic = plan_semantic(old_pub) != plan_semantic(new_pub)
        s.m.knobs["graph"] = copy.deepcopy(target) if target is not None else None
        if semantic:
            invalidation = invalidate_after_graph_change(
                s, old_graph=old_raw, new_graph=target, old_pub=old_pub, new_pub=new_pub,
                command_id=None, reason=reason,
            )
        else:
            s.m.version += 1
            s.revision += 1
            s.compute_revision += 1
            s.trace_dirty = True
    st["last_branch"] = new_branch
    return {
        "active": True,
        "changed": bool(changed),
        "from_branch": old_branch,
        "to_branch": new_branch,
        "graph": copy.deepcopy(target),
        "cache_invalidation": invalidation,
        "labels": {
            "effective": "target branch's stored effective surgery graph was restored in place; parent/other branch graphs stayed isolated",
            "invalidation": "when effective graph semantics differed across branches, KVCache was rebuilt and an invalidate event recorded with exact bytes",
        },
    }


def clear_graph_branch_state(s) -> None:
    if hasattr(s, "_graph_branch_state"):
        try:
            delattr(s, "_graph_branch_state")
        except Exception:
            pass


def invalidate_after_graph_change(
    s,
    *,
    old_graph: dict[str, Any] | None,
    new_graph: dict[str, Any] | None,
    old_pub: Sequence[Mapping[str, Any]],
    new_pub: Sequence[Mapping[str, Any]],
    command_id: str | None = None,
    reason: str = "graph_surgery",
) -> dict[str, Any]:
    m = s.m
    old_cache = s.cache
    old_cache_id = id(old_cache)
    before = {
        "cache_version": int(old_cache.version),
        "slots": len(old_cache.meta),
        "bytes": int(old_cache.nbytes()),
        "hits": int(old_cache.hits),
        "misses": int(old_cache.misses),
        "policy": str(s.policy),
        "model_version": int(getattr(m, "version", 0)),
        "compute_revision": int(s.compute_revision),
        "session_revision": int(s.revision),
        "cache_n_layers": int(getattr(old_cache, "n_layers", 0)),
    }
    m.version += 1
    s.revision += 1
    s.compute_revision += 1
    # Graph changes always rebuild the KV cache: reused source layers/order and
    # per-slot policies may change the meaning of every cached slot.
    s.reset_cache()
    reset = id(s.cache) != old_cache_id
    s.trace_dirty = True
    after = {
        "cache_version": int(s.cache.version),
        "slots": len(s.cache.meta),
        "bytes": int(s.cache.nbytes()),
        "policy": str(s.policy),
        "model_version": int(getattr(m, "version", 0)),
        "compute_revision": int(s.compute_revision),
        "session_revision": int(s.revision),
        "cache_n_layers": int(getattr(s.cache, "n_layers", 0)),
    }
    ev = s.cache.record(
        "invalidate",
        reason=reason,
        trigger="graph_surgery",
        command_id=command_id,
        graph_slots_before=len(old_pub),
        graph_slots_after=len(new_pub),
        graph_before=copy.deepcopy(old_graph),
        graph_after=copy.deepcopy(new_graph),
        model_version_before=int(before["model_version"]),
        model_version_after=int(after["model_version"]),
        compute_revision_before=int(before["compute_revision"]),
        compute_revision_after=int(after["compute_revision"]),
        session_revision_before=int(before["session_revision"]),
        session_revision_after=int(after["session_revision"]),
        cache_version_before=int(before["cache_version"]),
        cache_version_after=int(after["cache_version"]),
        slots_before=int(before["slots"]),
        slots_after=int(after["slots"]),
        bytes_before=int(before["bytes"]),
        bytes_after=int(after["bytes"]),
        policy_before=str(before["policy"]),
        policy_after=str(after["policy"]),
        cache_reset=bool(reset),
        cache_n_layers_before=int(before["cache_n_layers"]),
        cache_n_layers_after=int(after["cache_n_layers"]),
    )
    return {
        "reason": reason,
        "cache_reset": bool(reset),
        "policy": str(s.policy),
        "before": before,
        "after": after,
        "exact_bytes": {"before": int(before["bytes"]), "after": int(after["bytes"]), "delta": int(after["bytes"] - before["bytes"])},
        "event": copy.deepcopy(ev),
        "cache_version_before": int(before["cache_version"]),
        "cache_version_after": int(after["cache_version"]),
    }


def _snapshot_edit_workspace(ws) -> dict[str, Any] | None:
    if ws is None:
        return None
    snap = {}
    for attr in (
        "edits", "undo_stack", "redo_stack", "seq", "child", "comparison", "child_info",
        "baseline_captures", "updated_at", "last_action", "last_error", "orphaned_edits",
    ):
        if hasattr(ws, attr):
            val = getattr(ws, attr)
            if attr == "child":
                snap[attr] = val
            else:
                try:
                    snap[attr] = copy.deepcopy(val)
                except Exception:
                    snap[attr] = val
    return snap


def _restore_edit_workspace(ws, snap: dict[str, Any] | None) -> None:
    if ws is None or snap is None:
        return
    if "orphaned_edits" not in snap and hasattr(ws, "orphaned_edits"):
        try:
            delattr(ws, "orphaned_edits")
        except Exception:
            pass
    for attr, val in snap.items():
        try:
            setattr(ws, attr, val)
        except Exception:
            pass


def snapshot_transaction(s, *, history=None, edit_workspace=None) -> dict[str, Any]:
    snap = {
        "weights": WtMod.edit_snapshot(s, []),
        "knobs": copy.deepcopy(s.m.knobs),
        "graph_branch_state": _clone_graph_branch_state(getattr(s, "_graph_branch_state", None)),
        "interventions": copy.deepcopy(s.interventions),
        "presets": clone_presets(s),
    }
    if history is not None:
        snap["breakpoints"] = copy.deepcopy(getattr(history, "breakpoints", []) or [])
    if edit_workspace is not None:
        snap["edit_workspace"] = _snapshot_edit_workspace(edit_workspace)
    return snap


def restore_transaction(s, snap: Mapping[str, Any], *, history=None, edit_workspace=None) -> None:
    WtMod.edit_restore(s, snap["weights"])
    s.m.knobs = copy.deepcopy(snap["knobs"])
    bstate = _clone_graph_branch_state(snap.get("graph_branch_state"))
    if bstate is None:
        try:
            delattr(s, "_graph_branch_state")
        except Exception:
            pass
    else:
        s._graph_branch_state = bstate
    s.interventions = copy.deepcopy(snap["interventions"])
    restore_presets(s, snap.get("presets") or {})
    if history is not None and "breakpoints" in snap:
        history.breakpoints = copy.deepcopy(snap["breakpoints"])
    if edit_workspace is not None and "edit_workspace" in snap:
        _restore_edit_workspace(edit_workspace, snap["edit_workspace"])


# --------------------------------------------------------------- apply/result
def apply_graph_transaction(
    s,
    m,
    tok,
    action: Mapping[str, Any],
    *,
    command_id: str | None,
    history=None,
    edit_workspace=None,
    control_boundary: Mapping[str, Any] | None = None,
    probe_text: str | None = None,
) -> dict[str, Any]:
    kind = str(action.get("kind") or "")
    if kind == "preset_save":
        res = save_preset(s, m, action.get("params") or {})
        res.update({
            "action": "preset_save", "op": "preset_save", "changed": True, "semantic_changed": False,
            "cache_invalidation": None, "remap": _empty_scope_report(), "previous_graph": None, "graph": current_active_graph(m),
        })
        return res
    if kind == "preset_delete":
        res = delete_preset(s, m, action.get("params") or {})
        res.update({
            "action": "preset_delete", "op": "preset_delete", "changed": True, "semantic_changed": False,
            "cache_invalidation": None, "remap": _empty_scope_report(), "previous_graph": None, "graph": current_active_graph(m),
        })
        return res
    if kind != "graph_apply":
        raise _err("invalid_request", f"unsupported surgery action {kind!r}", reason="unsupported_action")
    action_label = str(action.get("action_label") or "apply")
    candidate = action.get("candidate")
    if candidate is not None:
        candidate = normalize_graph(m, candidate)
    old_active = current_active_graph(m)
    old_knobs = dict(m.knobs)
    old_plan_raw = m.graph_plan(old_knobs)
    old_pub = plan_public(m, old_plan_raw, old_knobs)
    new_knobs = _knobs_with_graph(m, candidate)
    new_plan_raw = m.graph_plan(new_knobs)
    new_pub = plan_public(m, new_plan_raw, new_knobs)
    old_editor = effective_graph_config(m)
    if candidate is None:
        # baseline editor config independent of active graph: legacy layer_order
        base = baseline_editor_config(m)
        new_editor = {**base, "empty_policy": old_editor.get("empty_policy", "reject")}
    else:
        new_editor = copy.deepcopy(candidate)
    semantic_changed = plan_semantic(old_pub) != plan_semantic(new_pub)
    raw_changed = _canonical(old_active) != _canonical(candidate)
    preview_payload = _build_preview_payload(
        s, m, tok,
        old_pub=old_pub, new_pub=new_pub,
        old_graph_editor=old_editor, new_graph_editor=new_editor,
        old_knobs=old_knobs, new_knobs=new_knobs,
        old_active=old_active, new_active=candidate,
        history=history, edit_workspace=edit_workspace,
        control_boundary=control_boundary,
        include_model=bool((action.get("params") or {}).get("include_model", False)) if isinstance(action.get("params"), Mapping) else False,
        probe_text=probe_text,
        semantic_changed=semantic_changed,
        cache_will_rebuild=bool(raw_changed or semantic_changed),
    )

    model_version_before = int(getattr(m, "version", 0))
    session_rev_before = int(s.revision)
    compute_before = int(s.compute_revision)
    cache_version_before = int(s.cache.version)
    cache_bytes_before = int(s.cache.nbytes())
    remap_report = _empty_scope_report()
    transformed: dict[str, Any] | None = None
    invalidation = None
    branches_changed = False
    if semantic_changed:
        remap_report, transformed = compute_scope_report(
            old_pub, new_pub,
            interventions=list(s.interventions),
            breakpoints=list(getattr(history, "breakpoints", []) or []) if history is not None else [],
            edits=list(getattr(edit_workspace, "edits", []) or []) if edit_workspace is not None else [],
        )
    else:
        remap_report, transformed = _empty_scope_report(), None

    # Begin commit: all validation/dry work is complete.  Caller snapshots the
    # session/control state and restores on any exception below.
    m.knobs["graph"] = copy.deepcopy(candidate) if candidate is not None else None
    _record_branch_graph(s, candidate, old_before=old_active)
    branches_changed = True
    if semantic_changed and transformed is not None:
        s.interventions = transformed["interventions"]
        if history is not None:
            history.breakpoints = transformed["breakpoints"]
        if edit_workspace is not None and transformed.get("has_edits"):
            if hasattr(edit_workspace, "close"):
                try:
                    edit_workspace.close()
                except Exception:
                    pass
            orphaned = list(getattr(edit_workspace, "orphaned_edits", []) or [])
            orphaned.extend(copy.deepcopy(transformed.get("orphaned_edits") or []))
            try:
                edit_workspace.orphaned_edits = orphaned[-64:]
                edit_workspace.edits = []
                edit_workspace.undo_stack = []
                edit_workspace.redo_stack = []
                edit_workspace.baseline_captures.clear()
                edit_workspace.comparison = None
                edit_workspace.child_info = None
                edit_workspace.last_action = "orphaned_by_graph_change"
                edit_workspace.updated_at = time.time()
            except Exception:
                pass
    if raw_changed or semantic_changed:
        invalidation = invalidate_after_graph_change(
            s, old_graph=old_active, new_graph=candidate,
            old_pub=old_pub, new_pub=new_pub,
            command_id=command_id, reason="graph_surgery",
        )

    result = {
        "schema": SURGERY_SCHEMA,
        "version": SURGERY_VERSION,
        "ok": True,
        "action": action_label,
        "op": action_label,
        "changed": bool(raw_changed),
        "semantic_changed": bool(semantic_changed),
        "previous_graph": copy.deepcopy(old_active),
        "graph": copy.deepcopy(candidate),
        "previous_preserved": {
            "graph": copy.deepcopy(old_active),
            "plan": copy.deepcopy(old_pub),
            "model_version": model_version_before,
            "session_revision": session_rev_before,
            "cache_version": cache_version_before,
            "compare_target": "previous graph/plan is preserved in this result and in the undo stack for explicit comparison",
        },
        "graph_config": effective_graph_config(m),
        "plan": copy.deepcopy(new_pub),
        "previous_plan": copy.deepcopy(old_pub),
        "diff": preview_payload["diff"],
        "parameter_sharing": preview_payload["parameter_sharing"],
        "shapes": preview_payload["shapes"],
        "memory": preview_payload["memory"],
        "earliest_invalidated_execution_point": preview_payload["earliest_invalidated_execution_point"],
        "remap": remap_report,
        "invalidated_breakpoints": copy.deepcopy(remap_report["breakpoints"]["invalidated"]),
        "remapped_breakpoints": copy.deepcopy(remap_report["breakpoints"]["remapped"]),
        "remapped_interventions": copy.deepcopy(remap_report["interventions"]["remapped"]),
        "orphaned_interventions": copy.deepcopy(remap_report["interventions"]["orphaned"]),
        "orphaned_edits": copy.deepcopy(remap_report["edits"]["orphaned"]),
        "cache_invalidation": invalidation,
        "model_version_before": model_version_before,
        "model_version_after": int(getattr(m, "version", 0)),
        "session_revision_before": session_rev_before,
        "session_revision_after": int(s.revision),
        "compute_revision_before": compute_before,
        "compute_revision_after": int(s.compute_revision),
        "cache_version_before": cache_version_before,
        "cache_version_after": int(s.cache.version),
        "cache_bytes_before": cache_bytes_before,
        "cache_bytes_after": int(s.cache.nbytes()),
        "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
        "control_boundary": copy.deepcopy(control_boundary),
        "v1_layer_order": copy.deepcopy(m.knobs.get("layer_order")),
        "v1_baseline_recoverable": True,
        "labels": {
            "authoritative": "apply stores the validated ordered slot graph on the model; all forward math and cache reconstruction run in Python",
            "reversible": "previous graph/plan is preserved here and on the surgery undo stack; undo/reset/redo are explicit transactions with rollback on failure",
            "transaction": "graph, branch graph state, scoped edit/intervention/breakpoint remaps and cache rebuild commit atomically; failure restores all captured state",
            "v1_baseline": "reset/v1_baseline deactivates the graph without altering legacy knobs.layer_order, restoring original v1 behavior and logits",
        },
    }
    return result


# ---------------------------------------------------------------- state/preview
def graph_state_payload(
    s,
    m,
    tok,
    *,
    workspace: Mapping[str, Any] | None = None,
    history=None,
    edit_workspace=None,
    control_boundary: Mapping[str, Any] | None = None,
    presets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    editor = effective_graph_config(m)
    active = current_active_graph(m)
    plan_pub = plan_public(m, m.graph_plan(), dict(m.knobs))
    baseline = baseline_editor_config(m)
    return {
        "schema": SURGERY_SCHEMA,
        "version": SURGERY_VERSION,
        "ok": True,
        "mode": "control" if control_boundary is not None else "v1",
        "active": active is not None,
        "graph": copy.deepcopy(editor),
        "active_graph": copy.deepcopy(active),
        "plan": plan_pub,
        "v1_layer_order": copy.deepcopy(m.knobs.get("layer_order")),
        "v1_baseline_graph": baseline,
        "v1_baseline_recoverable": True,
        "empty_policy": editor.get("empty_policy"),
        "supported": {
            "slot_fields": list(SLOT_KEYS),
            "mask_policies": list(MASK_POLICIES),
            "activations": ["inherit", *list(ACTIVATIONS)],
            "norm_switches": ["inherit", True, False],
            "rope_policies": (list(ROPE_POLICIES) if bool(getattr(m, "supports_rope", True)) else ["inherit"]),
            "rope_supported": bool(getattr(m, "supports_rope", True)),
            "rope_disabled_reason": (None if bool(getattr(m, "supports_rope", True)) else str(getattr(m, "rope_disabled_reason", "") or "learned absolute position embeddings; RoPE controls are disabled")),
            "gate_supported": bool(getattr(m, "supports_gate", True)),
            "gate_disabled_reason": (None if bool(getattr(m, "supports_gate", True)) else str(getattr(m, "gate_disabled_reason", "") or "plain MLP has no gate projection; gate controls are disabled")),
            "empty_policies": list(EMPTY_POLICIES),
            "builder_route_ticket": BUILDER_TICKET,
            "layer_count": int(m.L),
        },
        "presets": presets if presets is not None else list_presets(s, m),
        "workspace": copy.deepcopy(dict(workspace or {})),
        "history": {
            "breakpoints": copy.deepcopy(list(getattr(history, "breakpoints", []) or [])) if history is not None else [],
            "next_event_index": int(getattr(history, "next_index", 0)) if history is not None else None,
            "checkpoints": [
                {"id": cp.id, "event_index": int(cp.event_index), "reason": cp.reason,
                 "knobs_fingerprint": (cp.fingerprints or {}).get("knobs")}
                for cp in (list(getattr(history, "checkpoints", []) or []) if history is not None else [])
            ],
        },
        "edit_workspace": {
            "active": bool(getattr(edit_workspace, "edits", []) if edit_workspace is not None else False),
            "edit_count": int(len(getattr(edit_workspace, "edits", []) or [])) if edit_workspace is not None else 0,
            "orphaned_edits": copy.deepcopy(list(getattr(edit_workspace, "orphaned_edits", []) or [])) if edit_workspace is not None else [],
        },
        "control_boundary": copy.deepcopy(control_boundary),
        "bind": {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "model_version": int(getattr(m, "version", 0)),
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "model_fingerprint": H.model_fingerprint(m),
            "knobs_fingerprint": H.knobs_fingerprint(m),
        },
        "labels": {
            "authoritative": "graph slots, source weights and policies are stored on the Python model and evaluated by Model._forward_sequence",
            "derived": "plans, parameter sharing, memory and invalidation points are derived metadata bound to this revision",
        },
    }


def preview_graph_change(
    s,
    m,
    tok,
    op: str,
    params: Mapping[str, Any] | None = None,
    *,
    undo_stack: Sequence[Mapping[str, Any]] | None = None,
    redo_stack: Sequence[Mapping[str, Any]] | None = None,
    history=None,
    edit_workspace=None,
    control_boundary: Mapping[str, Any] | None = None,
    include_model: bool | None = None,
) -> dict[str, Any]:
    p = copy.deepcopy(dict(params or {}))
    try:
        action = resolve_action(m, s, op, p, undo_stack=undo_stack, redo_stack=redo_stack)
    except SurgeryError as exc:
        if exc.code == "requires_builder":
            route = copy.deepcopy(exc.details)
            return {
                "schema": SURGERY_SCHEMA, "version": SURGERY_VERSION, "ok": True,
                "action": "route_builder", "op": "route_builder",
                "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
                "routed_to_builder": True, "route": "builder", "builder_route": route,
                "ticket": BUILDER_TICKET,
                "message": route.get("message") or exc.message,
                "bind": {
                    "session_revision": int(getattr(s, "revision", 0)),
                    "compute_revision": int(getattr(s, "compute_revision", 0)),
                    "model_version": int(getattr(m, "version", 0)),
                    "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
                    "branch": getattr(s, "branch", None),
                    "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
                },
                "labels": {
                    "routing": "changes requiring fresh/resized weight tensors are routed to the later model builder instead of mutating or silently resizing pretrained matrices",
                    "preview": "read-only; no graph, weights, cache, edit, intervention, breakpoint or preset was changed",
                },
            }
        raise
    kind = action["kind"]
    bind = {
        "session_revision": int(getattr(s, "revision", 0)),
        "compute_revision": int(getattr(s, "compute_revision", 0)),
        "model_version": int(getattr(m, "version", 0)),
        "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
        "branch": getattr(s, "branch", None),
        "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
    }
    if kind == "preset_save":
        name, graph = action.get("preset_name"), action.get("preset_graph")
        existing = name in _presets_registry(s)
        editor = effective_graph_config(m) if graph is None else copy.deepcopy(graph)
        return {
            "schema": SURGERY_SCHEMA, "version": SURGERY_VERSION, "ok": True,
            "action": "preset_save", "op": "preset_save",
            "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
            "preset_preview": {
                "name": name, "would_replace": existing,
                "graph": copy.deepcopy(graph), "active": graph is not None,
                "model_fingerprint": H.model_fingerprint(m),
                "slots": copy.deepcopy(editor.get("slots") or []),
                "labels": {"preview": "read-only preview; preset is stored only by explicit apply"},
            },
            "bind": bind,
        }
    if kind == "preset_delete":
        return {
            "schema": SURGERY_SCHEMA, "version": SURGERY_VERSION, "ok": True,
            "action": "preset_delete", "op": "preset_delete",
            "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
            "preset_preview": {"name": action.get("preset_name"), "would_delete": True},
            "bind": bind,
        }
    if kind == "inspect":
        return {
            "schema": SURGERY_SCHEMA, "version": SURGERY_VERSION, "ok": True,
            "action": "inspect", "op": "inspect", "read_only_preview": True, "parent_untouched": True,
            "state": graph_state_payload(
                s, m, tok, workspace={}, history=history, edit_workspace=edit_workspace,
                control_boundary=control_boundary, presets=list_presets(s, m),
            ),
            "bind": bind,
        }
    candidate = action.get("candidate")
    if candidate is not None:
        candidate = normalize_graph(m, candidate)
    old_active = current_active_graph(m)
    old_knobs = dict(m.knobs)
    old_plan_raw = m.graph_plan(old_knobs)
    old_pub = plan_public(m, old_plan_raw, old_knobs)
    new_knobs = _knobs_with_graph(m, candidate)
    new_plan_raw = m.graph_plan(new_knobs)
    new_pub = plan_public(m, new_plan_raw, new_knobs)
    old_editor = effective_graph_config(m)
    if candidate is None:
        base = baseline_editor_config(m)
        new_editor = {**base, "empty_policy": old_editor.get("empty_policy", "reject")}
    else:
        new_editor = copy.deepcopy(candidate)
    semantic_changed = plan_semantic(old_pub) != plan_semantic(new_pub)
    measure = bool(p.get("include_model", False)) if include_model is None else bool(include_model)
    preview = _build_preview_payload(
        s, m, tok,
        old_pub=old_pub, new_pub=new_pub,
        old_graph_editor=old_editor, new_graph_editor=new_editor,
        old_knobs=old_knobs, new_knobs=new_knobs,
        old_active=old_active, new_active=candidate,
        history=history, edit_workspace=edit_workspace,
        control_boundary=control_boundary,
        include_model=measure,
        probe_text=p.get("probe_text"),
        semantic_changed=semantic_changed,
    )
    raw_changed = _canonical(old_active) != _canonical(candidate)
    return {
        "schema": SURGERY_SCHEMA, "version": SURGERY_VERSION, "ok": True,
        "action": action.get("action_label") or "set", "op": action.get("action_label") or "set",
        "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
        "isolated_workspace": True,
        "candidate": {
            "graph": copy.deepcopy(candidate),
            "graph_config": copy.deepcopy(new_editor),
            "active": candidate is not None,
            "empty_policy": new_editor.get("empty_policy"),
            "changed": bool(raw_changed),
            "semantic_changed": bool(semantic_changed),
        },
        "previous": {
            "graph": copy.deepcopy(old_active),
            "graph_config": copy.deepcopy(old_editor),
            "plan": copy.deepcopy(old_pub),
        },
        "plan": copy.deepcopy(new_pub),
        "previous_plan": copy.deepcopy(old_pub),
        "graph_diff": preview["diff"],
        "diff": preview["diff"],
        "parameter_sharing": preview["parameter_sharing"],
        "shapes": preview["shapes"],
        "memory": preview["memory"],
        "earliest_invalidated_execution_point": preview["earliest_invalidated_execution_point"],
        "remap": preview["remap"],
        "effect": preview["effect"],
        "changed": bool(raw_changed),
        "semantic_changed": bool(semantic_changed),
        "knobs_fingerprint_before": preview["knobs_fingerprint_before"],
        "knobs_fingerprint_after": preview["knobs_fingerprint_after"],
        "presets": list_presets(s, m),
        "builder_route": None,
        "routed_to_builder": False,
        "bind": bind,
        "labels": {
            "authoritative": "preview compiles candidate slots through Model.graph_plan and reads actual tensor shapes; live model/session/cache/history remain untouched",
            "explicit_commit_required": "preview is read-only; apply must be an explicit command bound to the current revision/cursor and stale-logits guard",
            "memory": "memory values are derived estimates before allocation; repeated slots share the same source weight tensors and allocate no duplicate parameters",
        },
    }


# --------------------------------------------------------------- v1 manager
class SurgeryManager:
    """v1 session workspace: branch-isolated undo/redo stacks and presets."""

    def __init__(self, session):
        self.s = session
        self.m = session.m
        self._workspaces: dict[Any, dict[str, Any]] = {}
        self._commands: "OrderedDict[str, tuple[str, dict[str, Any]]]" = OrderedDict()

    @property
    def tok(self):
        return self.s.tok

    def _branch_key(self) -> Any:
        return getattr(self.s, "branch", None) or 0

    def _ws(self) -> dict[str, Any]:
        key = self._branch_key()
        ws = self._workspaces.get(key)
        if ws is None:
            ws = {
                "undo": [], "redo": [], "log": [], "revision": 0, "seq": 0,
                "last_action": None, "last_result": None,
            }
            self._workspaces[key] = ws
        return ws

    def summary(self, ws: dict[str, Any] | None = None) -> dict[str, Any]:
        ws = self._ws() if ws is None else ws
        return {
            "workspace_id": f"surgery-v1-{self._branch_key()}",
            "mode": "v1_session_workspace",
            "branch_key": str(self._branch_key()),
            "revision": int(ws.get("revision", 0)),
            "seq": int(ws.get("seq", 0)),
            "undo_count": len(ws.get("undo", [])),
            "redo_count": len(ws.get("redo", [])),
            "entries": copy.deepcopy(ws.get("log", [])[-32:]),
            "last_action": ws.get("last_action"),
            "last_result": copy.deepcopy(ws.get("last_result")),
            "active": current_active_graph(self.m) is not None,
            "labels": {
                "isolation": "preview is read-only; apply mutates the live v1 model graph transactionally and rebuilds cache with rollback on failure",
                "undo": "up to 16 reversible graph transactions per session branch; previous graph/plan is preserved for comparison",
            },
        }

    def state(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.s.lock:
            ws = self._ws()
            return graph_state_payload(
                self.s, self.m, self.tok,
                workspace=self.summary(ws), presets=list_presets(self.s, self.m),
            )

    def preview(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        b = copy.deepcopy(dict(body or {}))
        op = b.get("op", "preview")
        params = b.get("params")
        if params is None:
            params = {k: v for k, v in b.items() if k not in ("op", "expected_session_revision")}
        expected = b.get("expected_session_revision")
        with self.s.lock:
            if expected is not None and _strict_int(expected, "expected_session_revision") != int(self.s.revision):
                raise SurgeryError(
                    "stale",
                    f"expected session revision {expected} does not match current session revision {self.s.revision}",
                    status=409,
                    details={"reason": "revision_mismatch", "current_revision": int(self.s.revision), "session_revision": int(self.s.revision)},
                )
            ws = self._ws()
            out = preview_graph_change(
                self.s, self.m, self.tok, str(op), params,
                undo_stack=ws.get("undo"), redo_stack=ws.get("redo"),
            )
            out["workspace"] = self.summary(ws)
            out["session_revision"] = int(self.s.revision)
            return out

    def command(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        b = copy.deepcopy(dict(body or {}))
        op = str(b.get("op", "apply"))
        params = b.get("params")
        if params is None:
            params = {k: v for k, v in b.items() if k not in ("op", "expected_session_revision", "command_id")}
        command_id = b.get("command_id")
        expected = b.get("expected_session_revision")
        fp_payload = {
            "op": op, "params": copy.deepcopy(params),
            "expected_session_revision": None if expected is None else int(expected),
        }
        fp = _canonical(fp_payload)
        with self.s.lock:
            if command_id is not None:
                cid = str(command_id)
                if cid in self._commands:
                    old_fp, stored = self._commands[cid]
                    if old_fp != fp:
                        raise SurgeryError(
                            "command_conflict", "command id was already used for a different surgery command",
                            status=409, details={"reason": "command_id_reused", "command_id": cid},
                        )
                    out = copy.deepcopy(stored)
                    out.setdefault("command", {})["replayed"] = True
                    return out
            if expected is not None and _strict_int(expected, "expected_session_revision") != int(self.s.revision):
                raise SurgeryError(
                    "stale",
                    f"expected session revision {expected} does not match current session revision {self.s.revision}",
                    status=409,
                    details={"reason": "revision_mismatch", "current_revision": int(self.s.revision), "session_revision": int(self.s.revision)},
                )
            ws = self._ws()
            action = resolve_action(
                self.m, self.s, op, params,
                undo_stack=ws.get("undo"), redo_stack=ws.get("redo"),
            )
            ws_snap = {
                "undo": copy.deepcopy(ws.get("undo", [])),
                "redo": copy.deepcopy(ws.get("redo", [])),
                "log": copy.deepcopy(ws.get("log", [])),
                "revision": int(ws.get("revision", 0)),
                "seq": int(ws.get("seq", 0)),
                "last_action": ws.get("last_action"),
                "last_result": copy.deepcopy(ws.get("last_result")),
            }
            tx_snap = snapshot_transaction(self.s)
            try:
                result = apply_graph_transaction(
                    self.s, self.m, self.tok, action, command_id=command_id,
                    control_boundary=None, probe_text=params.get("probe_text") if isinstance(params, Mapping) else None,
                )
                kind = action.get("kind")
                action_label = str(action.get("action_label") or "apply")
                if kind == "graph_apply" and action_label in ("undo", "redo"):
                    stack_name = "undo" if action_label == "undo" else "redo"
                    other_name = "redo" if action_label == "undo" else "undo"
                    entry = copy.deepcopy(action.get("undo_entry" if action_label == "undo" else "redo_entry") or {})
                    if action_label == "undo":
                        if ws["undo"]:
                            ws["undo"].pop()
                        # before was applied; capture previous graph as old result? use entry
                        entry["after"] = result.get("previous_graph")
                        entry["before"] = result.get("graph")
                        ws["redo"].append(entry)
                    else:
                        if ws["redo"]:
                            ws["redo"].pop()
                        entry["before"] = result.get("previous_graph")
                        entry["after"] = result.get("graph")
                        ws["undo"].append(entry)
                elif kind == "graph_apply":
                    ws["undo"].append({
                        "action": action_label,
                        "params": copy.deepcopy(action.get("params") or params),
                        "before": copy.deepcopy(result.get("previous_graph")),
                        "after": copy.deepcopy(result.get("graph")),
                        "at": time.time(),
                    })
                    if len(ws["undo"]) > MAX_UNDO:
                        ws["undo"] = ws["undo"][-MAX_UNDO:]
                    ws["redo"] = []
                # preset save/delete do not change the graph undo stack
                ws["revision"] = int(ws.get("revision", 0)) + 1
                ws["seq"] = int(ws.get("seq", 0)) + 1
                ws["last_action"] = action_label
                log_entry = {
                    "seq": int(ws["seq"]),
                    "action": action_label,
                    "kind": kind,
                    "params": copy.deepcopy(params),
                    "changed": bool(result.get("changed")),
                    "semantic_changed": bool(result.get("semantic_changed")),
                    "previous_graph": copy.deepcopy(result.get("previous_graph")),
                    "graph": copy.deepcopy(result.get("graph")),
                    "remap_summary": copy.deepcopy((result.get("remap") or {}).get("summary")),
                    "invalidated_breakpoints": len(result.get("invalidated_breakpoints") or []),
                    "orphaned_edits": len(result.get("orphaned_edits") or []),
                    "cache_event_seq": ((result.get("cache_invalidation") or {}).get("event") or {}).get("seq"),
                    "model_version_before": result.get("model_version_before"),
                    "model_version_after": result.get("model_version_after"),
                    "session_revision_after": result.get("session_revision_after"),
                    "at": time.time(),
                }
                ws["log"].append(log_entry)
                if len(ws["log"]) > MAX_LOG:
                    ws["log"] = ws["log"][-MAX_LOG:]
                result["workspace"] = self.summary(ws)
                ws["last_result"] = copy.deepcopy(result)
                out = {
                    "schema": SURGERY_SCHEMA,
                    "version": SURGERY_VERSION,
                    "ok": True,
                    "action": action_label,
                    "kind": kind,
                    "command": {"id": command_id, "replayed": False},
                    "graph_result": copy.deepcopy(result),
                    "surgery": copy.deepcopy(result),
                    "workspace": self.summary(ws),
                    "session_revision": int(self.s.revision),
                    "model_version": int(getattr(self.m, "version", 0)),
                    "cache_version": int(self.s.cache.version),
                    "bind": copy.deepcopy(result.get("bind") or {
                        "session_revision": int(self.s.revision),
                        "compute_revision": int(self.s.compute_revision),
                        "model_version": int(getattr(self.m, "version", 0)),
                        "cache_version": int(self.s.cache.version),
                        "branch": getattr(self.s, "branch", None),
                    }),
                }
            except Exception:
                try:
                    restore_transaction(self.s, tx_snap)
                except Exception:
                    pass
                try:
                    ws.clear()
                    ws.update(ws_snap)
                except Exception:
                    pass
                raise
            if command_id is not None:
                cid = str(command_id)
                self._commands[cid] = (fp, copy.deepcopy(out))
                while len(self._commands) > 512:
                    self._commands.popitem(last=False)
            return out


# ------------------------------------------------------------- control helpers
def summary_for_control(
    s,
    m,
    *,
    branch: int,
    revision: int,
    seq: int,
    undo_stack: Sequence[Mapping[str, Any]],
    redo_stack: Sequence[Mapping[str, Any]],
    log: Sequence[Mapping[str, Any]],
    last_action: str | None,
    stale_guard: Mapping[str, Any] | None = None,
    boundary_safe: bool = False,
    boundary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    editor = effective_graph_config(m)
    plan_pub = plan_public(m, m.graph_plan(), dict(m.knobs))
    return {
        "schema": SURGERY_SCHEMA,
        "version": SURGERY_VERSION,
        "ok": True,
        "mode": "control_live_surgery",
        "workspace_id": f"surgery-control-{branch}",
        "branch_key": f"control:branch:{branch}",
        "active": current_active_graph(m) is not None,
        "revision": int(revision),
        "seq": int(seq),
        "undo_count": len(list(undo_stack)),
        "redo_count": len(list(redo_stack)),
        "last_action": last_action,
        "entries": copy.deepcopy(list(log)[-32:]),
        "graph": copy.deepcopy(editor),
        "plan": plan_pub,
        "v1_layer_order": copy.deepcopy(m.knobs.get("layer_order")),
        "v1_baseline_recoverable": True,
        "presets": list_presets(s, m),
        "boundary": copy.deepcopy(boundary),
        "edit_safety": {
            "stage": str((stale_guard or {}).get("stage") or (boundary or {}).get("next_stage") or ""),
            "stale_pre_edit_logits": bool(stale_guard is not None),
            "recompute_required": bool(stale_guard is not None),
            "guidance": (stale_guard or {}).get("guidance"),
            "message": (stale_guard or {}).get("message"),
            "safe_to_apply_graph": bool(stale_guard is None and boundary_safe),
        },
        "bind": {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "model_version": int(getattr(m, "version", 0)),
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "model_fingerprint": H.model_fingerprint(m),
        },
        "labels": {
            "isolation": "graph preview is read-only on isolated metadata/clones; apply is explicit, guarded by owner capability/revision/cursor/idempotent command, and rolls back atomically on failure",
            "undo": "up to 16 reversible graph transactions per control branch with previous graph/plan preserved for comparison",
            "replay": "surgery_edit records an explicit history event and post-edit checkpoint with post-edit knobs fingerprints; older checkpoints become stale-replay-invalidated after a graph change",
            "pre_draw_safety": "live graph edits are rejected at pre-draw/sample stages where retained logits were computed under the previous graph; finish draw or restart so logits are recomputed",
            "builder_route": f"changes requiring fresh/resized weight tensors are routed to the later builder (ticket {BUILDER_TICKET})",
        },
    }
