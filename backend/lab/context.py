"""Ticket 34 · long-context ruler, per-layer window policies and streaming demos.

All authoritative math here runs in Python against the real model forward pass
and the real :class:`lab.session.Session` cache.  Derived plans (receptive
fields, chunk layouts, visibility lists and wavetable/ring-slot labels) are
computed from the same model/session objects and bound to their revisions.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import torch

from .session import Session

CONTEXT_SCHEMA = "glassbox.v2.context-long"
CONTEXT_VERSION = 1
MAX_KEYS_DISPLAY = 2048
MAX_CHUNK_SIZE = 4096


class ContextError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> ContextError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return ContextError(code, message, status=status, details=d)


def _int_value(raw: Any, field: str, *, minimum: int = 0, maximum: int | None = None,
               default: int | None = None) -> int:
    if raw is None:
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field} is required", reason="missing_parameter", field=field)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field, value=raw)
    val = int(raw)
    if val < minimum:
        raise _err("invalid_request", f"{field} must be >= {minimum}", reason="value_out_of_range",
                   field=field, value=val, minimum=minimum)
    if maximum is not None and val > maximum:
        raise _err("invalid_request", f"{field} must be <= {maximum}", reason="value_out_of_range",
                   field=field, value=val, maximum=maximum)
    return val


def _normalize_cache_window(raw: Any, *, field: str = "cache_window") -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise _err("invalid_request", f"{field} must be null or a positive integer",
                   reason="invalid_cache_window", field=field, value=raw)
    if raw > 1_048_576:
        raise _err("invalid_request", f"{field} exceeds the local context limit",
                   reason="value_out_of_range", field=field, value=raw, maximum=1_048_576)
    return int(raw)


def _normalize_layer_windows(model: Any, raw: Any, *, field: str = "layer_windows") -> list[int | None]:
    L = int(model.L)
    if isinstance(raw, dict) and raw.get("window") is not None:
        raw = raw.get("window")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not isinstance(raw, int) or raw != int(raw):
            raise _err("invalid_request", f"{field} must be a list of per-layer entries or an integer",
                       reason="invalid_window_policy", field=field, value=raw)
        raw = int(raw)
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise _err("invalid_request", f"{field} scalar window must be >= 0 (0 means global)",
                       reason="invalid_window_policy", field=field, value=raw)
        if raw > 1_048_576:
            raise _err("invalid_request", f"{field} exceeds the local context limit",
                       reason="invalid_window_policy", field=field, value=raw, maximum=1_048_576)
        return [int(raw) if raw > 0 else None] * L
    if not isinstance(raw, (list, tuple)):
        raise _err("invalid_request", f"{field} must be a list of {L} null/positive-integer entries or an integer",
                   reason="invalid_window_policy", field=field, value=raw, layers=L)
    if len(raw) != L:
        raise _err("invalid_request", f"{field} must contain exactly {L} entries (one per layer)",
                   reason="invalid_window_policy", field=field, length=len(raw), layers=L)
    out: list[int | None] = []
    for i, val in enumerate(raw):
        if val is None or val == 0:
            out.append(None)
            continue
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise _err("invalid_request",
                       f"{field}[{i}] must be null/0 (global) or a positive integer window size",
                       reason="invalid_window_policy", field=f"{field}[{i}]", layer=i, value=val)
        if val > 1_048_576:
            raise _err("invalid_request", f"{field}[{i}] exceeds the local context limit",
                       reason="invalid_window_policy", field=f"{field}[{i}]", layer=i, value=val, maximum=1_048_576)
        out.append(int(val))
    return out


def _normalize_prompt_policy(raw: Any, *, field: str = "prompt_truncation_policy") -> str:
    if not isinstance(raw, str) or raw.strip().lower() not in ("reject", "left", "right"):
        raise _err("invalid_request", f"{field} must be one of reject, left, right",
                   reason="invalid_prompt_truncation_policy", field=field, value=raw,
                   allowed=["reject", "left", "right"])
    return raw.strip().lower()


def _logit_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    a32 = a.detach().float().to("cpu")
    b32 = b.detach().float().to("cpu")
    if a32.shape != b32.shape:
        return {"comparable": False, "reason": "shape_mismatch", "shape_a": list(a32.shape), "shape_b": list(b32.shape)}
    diff = (a32 - b32).abs()
    finite = torch.isfinite(diff) & torch.isfinite(a32) & torch.isfinite(b32)
    all_finite = bool(finite.all().item()) if finite.numel() else True
    max_all = float(diff[finite].max().item()) if bool(finite.any().item()) else None
    mean_all = float(diff[finite].mean().item()) if bool(finite.any().item()) else None
    a_last = a32[-1] if a32.dim() >= 2 else a32
    b_last = b32[-1] if b32.dim() >= 2 else b32
    last_diff = (a_last - b_last).abs()
    finite_last = torch.isfinite(last_diff) & torch.isfinite(a_last) & torch.isfinite(b_last)
    max_last = float(last_diff[finite_last].max().item()) if bool(finite_last.any().item()) else None
    mean_last = float(last_diff[finite_last].mean().item()) if bool(finite_last.any().item()) else None
    same_top1 = bool(int(a_last.argmax().item()) == int(b_last.argmax().item())) if a_last.numel() else None
    return {
        "comparable": True,
        "all_finite": all_finite,
        "max_abs_diff_all": max_all,
        "mean_abs_diff_all": mean_all,
        "max_abs_diff_last": max_last,
        "mean_abs_diff_last": mean_last,
        "same_top1_last": same_top1,
        "close_atol_1e-5_rtol_1e-5": bool(torch.allclose(a32, b32, atol=1e-5, rtol=1e-5)),
        "close_last_atol_1e-5_rtol_1e-5": bool(torch.allclose(a_last, b_last, atol=1e-5, rtol=1e-5)),
        "top1_last_a": int(a_last.argmax().item()) if a_last.numel() else None,
        "top1_last_b": int(b_last.argmax().item()) if b_last.numel() else None,
    }


def _fallback_profile(model: Any) -> dict[str, Any]:
    """Profile summary for models loaded through older paths (read-only derived)."""
    cfg = model.cfg if isinstance(getattr(model, "cfg", None), Mapping) else {}
    W = getattr(model, "W", {}) or {}
    biases: dict[str, bool] = {}
    for proj, part in (
        ("q_proj", "self_attn.q_proj"), ("k_proj", "self_attn.k_proj"), ("v_proj", "self_attn.v_proj"),
        ("o_proj", "self_attn.o_proj"), ("gate_proj", "mlp.gate_proj"), ("up_proj", "mlp.up_proj"),
        ("down_proj", "mlp.down_proj"),
    ):
        key = f"model.layers.0.{part}.bias"
        biases[proj] = key in W
    windows = model.resolve_layer_windows(model.knobs, strict=False) if hasattr(model, "resolve_layer_windows") else [None] * int(model.L)
    local = [i for i, w in enumerate(windows) if w is not None]
    glob = [i for i, w in enumerate(windows) if w is None]
    return {
        "profile": str(getattr(model, "variant_profile", "") or model.family),
        "model_type": cfg.get("model_type"),
        "biases": biases,
        "bias_policy": "derived_from_loaded_weights",
        "tie_word_embeddings": bool(getattr(model, "tied", True)),
        "tie_policy": "tied" if bool(getattr(model, "tied", True)) else "untied",
        "local_mask": {
            "kind": "global" if not local else ("local_all" if not glob else "mixed"),
            "local_layers": local, "global_layers": glob,
            "local_mask_rule": "derived from runtime layer_windows knob/default",
        },
        "layer_windows": windows,
        "position_scaling": {
            "scheme": str(getattr(model, "position_scheme", "rope")),
            "rope_theta": model.knobs.get("rope_theta"),
            "rope_scale": model.knobs.get("rope_scale", 1.0),
            "rope_scaling": copy.deepcopy(getattr(model, "rope_scaling", None)),
        },
        "tokenizer_template": {"selected": None},
        "derived_from_loaded_weights": True,
    }


class LongContextManager:
    """Authoritative Python long-context inspection and streaming demonstrations."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok

    # ------------------------------------------------------------- summaries
    def _profile(self) -> dict[str, Any]:
        base = _fallback_profile(self.m)
        variant = getattr(self.m, "variant_config", None)
        if isinstance(variant, Mapping) and variant:
            merged = copy.deepcopy(base)
            for k, v in copy.deepcopy(dict(variant)).items():
                if k in ("local_mask",) and isinstance(v, Mapping):
                    m2 = dict(merged.get(k) or {})
                    m2.update(copy.deepcopy(dict(v)))
                    merged[k] = m2
                elif k == "position_scaling" and isinstance(v, Mapping):
                    m2 = dict(merged.get(k) or {})
                    m2.update(copy.deepcopy(dict(v)))
                    merged[k] = m2
                else:
                    merged[k] = v
            # Runtime overrides are reflected in effective windows separately.
            merged["configured_layer_windows"] = list(getattr(self.m, "default_window_sizes", []) or [])
            base = merged
        base["tokenizer_template"] = {
            **(base.get("tokenizer_template") if isinstance(base.get("tokenizer_template"), Mapping) else {}),
            "selected": str(getattr(self.tok, "template_kind", "") or (base.get("tokenizer_template") or {}).get("selected") or "plain_continuation"),
            "runtime_template": copy.deepcopy(getattr(self.tok, "template", {})),
        }
        base["profile"] = str(getattr(self.m, "variant_profile", "") or base.get("profile") or getattr(self.m, "family", "unknown"))
        return base

    def _architecture(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        m = self.m
        cfg = m.cfg if isinstance(getattr(m, "cfg", None), Mapping) else {}
        rope_scale = float(m.knobs.get("rope_scale", 1.0))
        rope_scaling = getattr(m, "rope_scaling", None)
        try:
            norm_kind = m.norm_kind() if hasattr(m, "norm_kind") else "rmsnorm"
        except Exception:
            norm_kind = "rmsnorm"
        tied = bool(getattr(m, "tied", True))
        context_limit = getattr(m, "effective_position_limit", None)
        if context_limit is None:
            raw_max = cfg.get("max_position_embeddings")
            if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
                context_limit = int(math.floor(raw_max * (rope_scale if rope_scaling else 1.0)))
        return {
            "family": getattr(m, "family", None),
            "model_type": cfg.get("model_type"),
            "adapter_id": getattr(m, "adapter_id", None),
            "profile": profile.get("profile"),
            "position_scheme": str(getattr(m, "position_scheme", "rope")),
            "supports_rope": bool(getattr(m, "supports_rope", True)),
            "supports_gate": bool(getattr(m, "supports_gate", True)),
            "norm_kind": norm_kind,
            "activation": str(m.knobs.get("act_fn", cfg.get("hidden_act", "silu"))),
            "tied_embeddings": tied,
            "tie_policy": profile.get("tie_policy") or ("tied" if tied else "untied"),
            "projection_biases": copy.deepcopy(profile.get("biases") or {}),
            "rope_theta": float(m.knobs.get("rope_theta", 10000.0)),
            "rope_scale": rope_scale,
            "rope_scaling": copy.deepcopy(rope_scaling),
            "use_rope": bool(m.knobs.get("use_rope", True)),
            "tokenizer_template": profile.get("tokenizer_template"),
            "heads": int(m.H), "kv_heads": int(m.Hkv), "head_dim": int(m.dh),
            "layers": int(m.L), "d_model": int(m.d), "d_ff": int(m.ff), "vocab": int(m.V),
            "gqa": {
                "query_heads": int(m.H), "kv_heads": int(m.Hkv),
                "group_size": int(m.H // m.Hkv) if m.Hkv else None,
                "kind": (
                    "ordinary_multi_head" if int(m.H) == int(m.Hkv) else
                    ("multi_query" if int(m.Hkv) == 1 else "grouped_query")
                ),
            },
            "trained_max_position_embeddings": cfg.get("max_position_embeddings"),
            "effective_context_limit": context_limit,
            "context_limit_rule": (
                "floor(max_position_embeddings * linear rope_scale factor); positions are absolute"
                if rope_scaling else "max_position_embeddings; positions are absolute"
            ),
        }

    def _ruler_tokens(self, query_index: int | None = None) -> list[dict[str, Any]]:
        s = self.s
        cache_meta = list(s.cache.meta)
        cached_by_uid = {int(mt["uid"]): (si, mt) for si, mt in enumerate(cache_meta) if mt.get("uid") is not None}
        evicted = getattr(s, "evicted_tokens", {}) or {}
        cw = getattr(s, "cache_window", None)
        out = []
        for i, t in enumerate(s.ctx):
            pos = float(s.eff_pos(i))
            uid = int(t["uid"])
            mt_info = cached_by_uid.get(uid)
            slot = int(mt_info[0]) if mt_info is not None else None
            out.append({
                "index": i,
                "slot": i,
                "uid": uid,
                "id": int(t["id"]),
                "text": self.tok.text(int(t["id"])),
                "piece": self.tok.piece(int(t["id"])),
                "absolute_position": pos,
                "position": pos,
                "custom_position": t.get("pos") is not None,
                "hidden": bool(t.get("hidden", False)),
                "source": t.get("src"),
                "cached": mt_info is not None,
                "cache_slot": slot,
                "evicted": bool(uid in evicted and mt_info is None),
                "ring_slot": (int(math.floor(pos)) % int(cw)) if cw else None,
                "selected_query": bool(query_index is not None and i == int(query_index)),
            })
        return out

    def _layers(self, windows: Sequence[int | None], context_length: int) -> list[dict[str, Any]]:
        m = self.m
        policies = m.layer_window_policies(m.knobs) if hasattr(m, "layer_window_policies") else []
        out = []
        for i in range(int(m.L)):
            w = windows[i] if i < len(windows) else None
            base = dict(policies[i]) if i < len(policies) else {"configured_window": None, "source": "config"}
            base.update({
                "layer": i,
                "policy": "local" if w is not None else "global",
                "window": w,
                "receptive_field_tokens": int(min(context_length, w)) if w is not None else int(context_length),
                "receptive_field_kind": "local" if w is not None else "global",
                "rule": (
                    f"key_pos in [query_pos - {int(w) - 1}, query_pos] ({int(w)} keys including self)"
                    if w is not None
                    else "all cached key positions <= query_pos"
                ),
            })
            out.append(base)
        return out

    def _receptive_field(self, windows: Sequence[int | None], T: int) -> dict[str, Any]:
        reach = 0 if T <= 0 else 1
        per_layer: list[dict[str, Any]] = []
        for i, w in enumerate(windows):
            if T <= 0:
                new_reach = 0
            elif w is None:
                new_reach = int(T)
            else:
                new_reach = int(min(int(T), int(reach) + (int(w) - 1)))
            per_layer.append({
                "layer": i, "window": w,
                "policy": "local" if w is not None else "global",
                "single_layer_field_tokens": int(min(int(T), int(w))) if w is not None else int(T),
                "cumulative_stack_field_tokens": int(new_reach),
            })
            reach = new_reach
        return {
            "context_length": int(T),
            "stack_effective_receptive_field_tokens": int(reach),
            "layer_fields": per_layer,
            "formula": "start 1 token; each local layer with window W adds W-1 positions (clamped to context); any global layer expands the stack to the full context",
            "labels": {"kind": "derived", "not_measured": "theoretical positional receptive field", "measured": "visibility and logits are computed on real Python forward passes"},
        }

    def _prompt_truncation(self, T: int | None = None) -> dict[str, Any]:
        m = self.m
        limit = getattr(m, "effective_position_limit", None)
        if limit is None:
            raw_max = (m.cfg or {}).get("max_position_embeddings") if isinstance(getattr(m, "cfg", None), Mapping) else None
            limit = int(raw_max) if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0 else None
        n = len(self.s.ctx) if T is None else int(T)
        policy = str(getattr(m, "prompt_truncation_policy", "reject") or "reject")
        within = True if limit is None else n <= int(limit)
        return {
            "policy": policy,
            "allowed_policies": ["reject", "left", "right"],
            "limit": int(limit) if limit is not None else None,
            "limit_basis": "effective absolute position limit = max_position_embeddings * linear rope_scale factor (derived)",
            "current_length": int(n),
            "within_limit": bool(within),
            "action_if_longer": {
                "reject": "reject prompt with field-level prompt_too_long diagnostic and leave live context untouched",
                "left": "drop oldest prompt tokens, keep the most recent limit tokens, then renumber kept positions 0..limit-1",
                "right": "drop newest prompt tokens, keep the first limit tokens at positions 0..limit-1",
            },
            "labels": {"kind": "derived_policy"},
        }

    def _visibility(self, query_index: int | None, keys: list[dict[str, Any]],
                    windows: Sequence[int | None], *, available_flags: Sequence[bool] | None = None,
                    knobs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if query_index is None or not keys or not (0 <= int(query_index) < len(keys)):
            return {"query_index": None, "query_position": None, "layers": [], "note": "context is empty"}
        qi = int(query_index)
        qpos = float(keys[qi]["absolute_position"])
        positions = [float(k["absolute_position"]) for k in keys]
        avail = list(available_flags) if available_flags is not None else [True] * len(keys)
        layer_out = []
        for layer in range(int(self.m.L)):
            allowed = self.m.visible_key_indices([qpos], positions, layer, knobs=knobs, causal=True)[0]
            visible = []
            masked_available = []
            for idx, key in enumerate(keys):
                if idx == qi:
                    # A token can always see itself through the explicit self-eye override.
                    pass
                if idx in allowed and avail[idx] and not key.get("hidden", False):
                    visible.append(idx)
                elif avail[idx] and not key.get("hidden", False):
                    masked_available.append(idx)
            if len(visible) > MAX_KEYS_DISPLAY:
                visible = visible[-MAX_KEYS_DISPLAY:]
            layer_out.append({
                "layer": layer,
                "policy": "local" if (layer < len(windows) and windows[layer] is not None) else "global",
                "window": windows[layer] if layer < len(windows) else None,
                "visible_key_indices": visible,
                "visible_key_positions": [positions[j] for j in visible],
                "visible_keys": [{"index": j, "position": positions[j], "id": keys[j].get("id"),
                                  "uid": keys[j].get("uid"), "available": bool(avail[j]),
                                  "cached": bool(keys[j].get("cached_after", keys[j].get("cached", False))),
                                  "hidden": bool(keys[j].get("hidden", False))} for j in visible],
                "masked_available_key_positions": [positions[j] for j in masked_available],
                "hidden_key_positions": [positions[j] for j, k in enumerate(keys) if k.get("hidden")],
                "unavailable_key_positions": [positions[j] for j, ok in enumerate(avail) if not ok],
            })
        return {
            "query_index": qi,
            "query_position": qpos,
            "query_token_index": qi,
            "layers": layer_out,
            "rule": "local layer allows key_pos in [query_pos-(W-1), query_pos]; global layers allow key_pos <= query_pos; hidden padding keys are masked for other queries",
        }

    def _cache_status(self) -> dict[str, Any]:
        s = self.s
        cw = getattr(s, "cache_window", None)
        slots = []
        for si, mt in enumerate(s.cache.meta):
            pos = float(mt.get("pos", 0.0))
            slots.append({
                "slot": si,
                "uid": mt.get("uid"),
                "id": mt.get("id"),
                "absolute_position": pos,
                "ring_slot": (int(math.floor(pos)) % int(cw)) if cw else None,
                "ghost": bool(mt.get("ghost")),
                "stale": bool(mt.get("stale")),
                "disabled": bool(mt.get("disabled")),
            })
        evicted = []
        for uid, snap in (getattr(s, "evicted_tokens", {}) or {}).items():
            evicted.append({
                "uid": uid, "id": snap.get("id"), "absolute_position": snap.get("pos"),
                "ring_slot": (int(math.floor(float(snap.get("pos", 0.0)))) % int(cw)) if cw else None,
            })
        return {
            "window": cw,
            "slots": slots,
            "slot_count": len(slots),
            "evicted": evicted,
            "evicted_count": len(evicted),
            "absolute_positions_preserved": True,
            "labels": {"ring_slot": "derived slot index = floor(absolute_position) mod cache_window; absolute positions themselves never wrap"},
        }

    def status(self, query_index: Any = None, *, knobs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.s.lock:
            windows = self.m.resolve_layer_windows(knobs if knobs is not None else self.m.knobs, strict=False)
            profile = self._profile()
            arch = self._architecture(profile)
            T = len(self.s.ctx)
            if query_index is None:
                qi: int | None = T - 1 if T else None
            else:
                qi = _int_value(query_index, "query", minimum=0)
                if T and qi >= T:
                    raise _err("invalid_request", f"query index {qi} is outside context [0, {T})",
                               reason="query_out_of_range", field="query", value=qi, context_length=T)
                if T == 0:
                    qi = None
            keys = self._ruler_tokens(qi)
            cached_uids = {int(mt["uid"]) for mt in self.s.cache.meta if mt.get("uid") is not None and not mt.get("disabled")}
            avail = [
                bool((t["cached"] and t["uid"] in cached_uids) or (not t["evicted"] and not t["hidden"]))
                for t in keys
            ]
            visibility = self._visibility(qi, keys, windows, available_flags=avail)
            layers = self._layers(windows, T)
            out = {
                "schema": CONTEXT_SCHEMA,
                "version": CONTEXT_VERSION,
                "ok": True,
                "revision": int(self.s.revision),
                "session_revision": int(self.s.revision),
                "compute_revision": int(self.s.compute_revision),
                "model_revision": int(getattr(self.s, "model_revision", 0) or 0),
                "model_id": getattr(self.s, "model_id", None),
                "run_id": getattr(self.s, "run_id", None),
                "branch": getattr(self.s, "branch", None),
                "cache_version": int(self.s.cache.version),
                "sequence": self.s.sequence_fingerprint(),
                "profile": profile,
                "architecture": arch,
                "window": {
                    "configured": list(getattr(self.m, "default_window_sizes", []) or [None] * int(self.m.L)),
                    "override_active": bool(isinstance(self.m.knobs, Mapping) and self.m.knobs.get("layer_windows") is not None),
                    "effective": list(windows),
                    "local_layers": [i for i, w in enumerate(windows) if w is not None],
                    "global_layers": [i for i, w in enumerate(windows) if w is None],
                    "cache_window": getattr(self.s, "cache_window", None),
                },
                "layers": layers,
                "receptive_field": self._receptive_field(windows, T),
                "prompt_truncation": self._prompt_truncation(T),
                "context": {
                    "length": T,
                    "empty": T == 0,
                    "pos_offset": int(getattr(self.s, "pos_offset", 0) or 0),
                    "tokens": keys,
                    "query_index": qi,
                    "display_key_limit": MAX_KEYS_DISPLAY,
                },
                "visibility": visibility,
                "cache": self._cache_status(),
                "labels": {
                    "source": "authoritative Python model/session state for this workspace",
                    "mutation_scope": "read-only status; use /api/context/long/window to apply policies",
                    "derived": "receptive field, ring slots and window rules are derived metadata; logits/visibility use the real Model mask",
                    "binding": "session_revision, model_revision, cache_version and sequence bind this payload to a revision",
                },
            }
            return out

    # ------------------------------------------------------------- live apply
    def apply(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        allowed = {
            "layer_windows", "window", "cache_window", "prompt_truncation_policy",
            "expected_session_revision", "reset_layer_windows",
        }
        unknown = [k for k in body if k not in allowed]
        if unknown:
            raise _err("invalid_request", f"unknown field {unknown[0]!r} in context window request",
                       reason="unknown_field", field=str(unknown[0]))
        new_windows: Any = ...
        if "reset_layer_windows" in body and body.get("reset_layer_windows"):
            if "layer_windows" in body or "window" in body:
                raise _err("invalid_request", "reset_layer_windows cannot be combined with layer_windows/window",
                           reason="conflicting_fields", field="reset_layer_windows")
            new_windows = None  # remove runtime override
        elif "layer_windows" in body or "window" in body:
            raw = body.get("layer_windows") if "layer_windows" in body else body.get("window")
            if raw is None:
                new_windows = None
            else:
                new_windows = _normalize_layer_windows(self.m, raw)
        cache_changed = ("cache_window" in body)
        new_cache = _normalize_cache_window(body.get("cache_window"), field="cache_window") if cache_changed else ...
        policy_changed = ("prompt_truncation_policy" in body)
        new_policy = _normalize_prompt_policy(body.get("prompt_truncation_policy")) if policy_changed else None
        with self.s.lock:
            expected = body.get("expected_session_revision")
            if expected is not None:
                exp = _int_value(expected, "expected_session_revision", minimum=0)
                if exp != int(self.s.revision):
                    raise _err("stale", f"expected session revision {exp} does not match live revision {int(self.s.revision)}",
                               status=409, reason="session_revision_mismatch",
                               expected_revision=exp, session_revision=int(self.s.revision))
            changed: list[str] = []
            if new_windows is not ...:
                if new_windows is None:
                    self.m.knobs.pop("layer_windows", None)
                    changed.append("layer_windows_reset")
                else:
                    self.m.knobs["layer_windows"] = list(new_windows)
                    changed.append("layer_windows")
                self.s.weights_changed()
            if policy_changed:
                self.m.prompt_truncation_policy = new_policy
                self.s.revision += 1
                self.s.trace_dirty = True
                changed.append("prompt_truncation_policy")
            if cache_changed:
                self.s.set_cache_window(new_cache)
                changed.append("cache_window")
            out = self.status()
            out["ok"] = True
            out["changed"] = changed
            out["state"] = self.s.state()
            return out

    # -------------------------------------------------------------- simulate
    def _prepare_prompt(self, body: Mapping[str, Any]) -> dict[str, Any]:
        s = self.s
        text = body.get("text")
        ids_raw = body.get("ids")
        source = "live_context"
        if text is not None:
            if not isinstance(text, str) or not text:
                raise _err("invalid_request", "text must be a non-empty string", reason="invalid_text", field="text")
            ids = [int(x) for x in self.tok.encode(text)]
            positions = [float(i) for i in range(len(ids))]
            uids = [-int(i + 1) for i in range(len(ids))]
            source = "text"
        elif ids_raw is not None:
            if not isinstance(ids_raw, list) or not ids_raw or not all(
                isinstance(x, int) and not isinstance(x, bool) and 0 <= x < int(self.m.V) for x in ids_raw
            ):
                raise _err("invalid_request", f"ids must be a non-empty list of token ids in [0, {int(self.m.V)})",
                           reason="invalid_ids", field="ids")
            ids = [int(x) for x in ids_raw]
            pos_raw = body.get("positions")
            if pos_raw is not None:
                if not isinstance(pos_raw, list) or len(pos_raw) != len(ids):
                    raise _err("invalid_request", "positions must be a list with one finite number per id",
                               reason="invalid_positions", field="positions")
                positions = []
                for i, v in enumerate(pos_raw):
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        raise _err("invalid_request", f"positions[{i}] must be a finite number",
                                   reason="invalid_positions", field=f"positions[{i}]", value=v)
                    positions.append(float(v))
            else:
                positions = [float(i) for i in range(len(ids))]
            uids = [-int(i + 1) for i in range(len(ids))]
            source = "ids"
        else:
            ids = [int(t["id"]) for t in s.ctx]
            positions = [float(s.eff_pos(i)) for i in range(len(s.ctx))]
            uids = [int(t["uid"]) for t in s.ctx]
            source = "live_context"
        hidden_raw = body.get("hidden_indices")
        hidden: set[int] = set()
        if hidden_raw is not None:
            if not isinstance(hidden_raw, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) and 0 <= x < len(ids) for x in hidden_raw
            ):
                raise _err("invalid_request", "hidden_indices must be a list of token indices inside the prompt",
                           reason="invalid_hidden_indices", field="hidden_indices")
            hidden = {int(x) for x in hidden_raw}
        if not ids:
            raise _err("invalid_request", "prompt is empty; nothing to simulate", reason="empty_context", field="text")
        policy = _normalize_prompt_policy(body.get("prompt_truncation_policy")) if "prompt_truncation_policy" in body else str(getattr(self.m, "prompt_truncation_policy", "reject") or "reject")
        limit = getattr(self.m, "effective_position_limit", None)
        truncation = {
            "policy": policy,
            "limit": int(limit) if limit is not None else None,
            "input_length": len(ids),
            "dropped_prefix": 0, "dropped_suffix": 0, "truncated": False,
            "positions_renumbered": False,
        }
        if limit is not None and len(ids) > int(limit):
            if policy == "reject":
                raise _err("invalid_request",
                           f"prompt has {len(ids)} tokens but {policy!r} truncation policy rejects prompts longer than the context limit {int(limit)}",
                           reason="prompt_truncation_rejected", field="prompt",
                           policy=policy, length=len(ids), limit=int(limit))
            keep = int(limit)
            if policy == "left":
                dropped = len(ids) - keep
                ids = ids[dropped:]
                positions = [float(i) for i in range(len(ids))]
                uids = uids[dropped:]
                hidden = {max(0, i - dropped) for i in hidden if i >= dropped}
                truncation.update({"dropped_prefix": dropped, "truncated": True, "positions_renumbered": True})
            else:
                dropped = len(ids) - keep
                ids = ids[:keep]
                positions = [float(i) for i in range(len(ids))]
                uids = uids[:keep]
                hidden = {i for i in hidden if i < keep}
                truncation.update({"dropped_suffix": dropped, "truncated": True, "positions_renumbered": True})
        # Validate absolute positions against the model's finite/valid policy.
        ctx_probe = [{"pos": positions[i]} for i in range(len(ids))]
        try:
            self.m.validate_positions_for_context(ctx_probe, 0)
        except ValueError as exc:
            raise _err("invalid_request", str(exc), reason="invalid_position_for_context", field="positions") from exc
        return {
            "ids": ids, "positions": positions, "uids": uids,
            "hidden_indices": sorted(hidden), "source": source,
            "truncation": truncation,
        }

    def _run_full(self, model_clone: Any, ids: Sequence[int], positions: Sequence[float],
                  hidden: Sequence[int]) -> torch.Tensor:
        ids_t = torch.tensor([list(ids)], dtype=torch.long)
        pos_t = torch.tensor([float(x) for x in positions], dtype=torch.float32)
        kv = torch.tensor([i not in set(hidden) for i in range(len(ids))], dtype=torch.bool) if hidden else None
        with torch.no_grad():
            out = model_clone.forward(ids_t, pos_t, key_visible=kv, logits="all")
        return out.logits[0]

    def _run_chunked(self, model_clone: Any, tok: Any, ids: Sequence[int], positions: Sequence[float],
                     uids: Sequence[int | None], hidden: Sequence[int], chunk_size: int,
                     cache_window: int | None) -> dict[str, Any]:
        s = Session(model_clone, tok, auto_compose=False)
        ctx: list[dict[str, Any]] = []
        for i, tid in enumerate(ids):
            t = s.new_tok(int(tid), "long_context_demo")
            if i < len(uids) and uids[i] is not None:
                t["uid"] = int(uids[i])
            else:
                # Synthetic negative UIDs keep simulated text/ids prompts
                # distinct from live session token UIDs in cache metadata.
                t["uid"] = -int(i + 1)
            if float(positions[i]) != float(i):
                t["pos"] = float(positions[i])
            if i in hidden:
                t["hidden"] = True
            ctx.append(t)
        s.commit(ctx)
        s.cache_window = cache_window
        hidden_set = set(hidden)
        T = len(ctx)
        chunks: list[dict[str, Any]] = []
        evictions: list[dict[str, Any]] = []
        last_logits: torch.Tensor | None = None
        guard = 0
        with torch.no_grad():
            while True:
                guard += 1
                if guard > T + 2:
                    raise _err("internal_error", "chunked prefill did not converge", status=500, reason="chunk_loop_guard")
                plan = s.pending_plan()
                pending = list(plan["pending"])
                if not pending:
                    break
                cached_uids = {mt.get("uid") for mt in s.cache.meta if not mt.get("ghost")}
                if (pending == [T - 1] and ctx[T - 1]["uid"] in cached_uids):
                    # Session always stages a recompute of the final token to
                    # predict its successor; during prompt prefill it was just
                    # computed and its logits are already captured.
                    break
                chunk = pending[:chunk_size]
                before_log = len(s.cache.log)
                pp = s.start_pending(pending_indices=chunk, step_addresses=False)
                out = pp.run()
                last_logits = out.logits[0].detach().float().clone()
                new_events = [dict(e) for e in s.cache.log[before_log:] if e.get("op") in ("evict", "window")]
                chunk_evictions = []
                for ev in new_events:
                    for rem in ev.get("removed") or []:
                        entry = {
                            "uid": rem.get("uid"), "id": rem.get("id"),
                            "absolute_position": rem.get("pos"),
                            "slot_before": rem.get("slot"),
                            "evicted_after_chunk": len(chunks),
                            "reason": ev.get("reason"),
                        }
                        evictions.append(entry)
                        chunk_evictions.append(entry)
                cache_positions = [float(mt.get("pos", 0.0)) for mt in s.cache.meta]
                chunks.append({
                    "chunk": len(chunks),
                    "context_indices": list(chunk),
                    "start_index": int(chunk[0]),
                    "end_index": int(chunk[-1]),
                    "count": len(chunk),
                    "token_ids": [int(ids[i]) for i in chunk],
                    "absolute_positions": [float(positions[i]) for i in chunk],
                    "padded_slots": 0,
                    "cache_slots_after": len(s.cache.meta),
                    "cache_positions_after": cache_positions,
                    "evicted_after_chunk": chunk_evictions,
                    "cache_window": cache_window,
                })
        cache_after = []
        cw = cache_window
        for si, mt in enumerate(s.cache.meta):
            pos = float(mt.get("pos", 0.0))
            cache_after.append({
                "slot": si, "uid": mt.get("uid"), "id": mt.get("id"),
                "absolute_position": pos,
                "ring_slot": (int(math.floor(pos)) % int(cw)) if cw else None,
            })
        num_chunks = len(chunks)
        return {
            "logits_last": last_logits,
            "logits_all": None,
            "chunks": chunks,
            "evictions": evictions,
            "cache_after": cache_after,
            "cache_window": cache_window,
            "cache_hits": int(s.cache.hits),
            "cache_misses": int(s.cache.misses),
            "chunk_size": int(chunk_size),
            "chunk_count": num_chunks,
            "chunk_padding_slots": int(num_chunks * chunk_size - T),
            "seams": [
                {"after_chunk": c["chunk"], "next_chunk": c["chunk"] + 1,
                 "left_absolute_position": c["absolute_positions"][-1] if c["absolute_positions"] else None,
                 "right_absolute_position": (chunks[c["chunk"] + 1]["absolute_positions"][0]
                                              if c["chunk"] + 1 < len(chunks) else None)}
                for c in chunks[:-1]
            ],
            "hidden_indices": sorted(hidden_set),
        }

    def simulate(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        allowed = {
            "text", "ids", "positions", "hidden_indices", "chunk_size", "cache_window",
            "layer_windows", "window", "prompt_truncation_policy", "query_index",
            "expected_session_revision",
        }
        unknown = [k for k in body if k not in allowed]
        if unknown:
            raise _err("invalid_request", f"unknown field {unknown[0]!r} in simulate request",
                       reason="unknown_field", field=str(unknown[0]))
        with self.s.lock:
            if body.get("expected_session_revision") is not None:
                exp = _int_value(body.get("expected_session_revision"), "expected_session_revision", minimum=0)
                if exp != int(self.s.revision):
                    raise _err("stale", f"expected session revision {exp} does not match live revision {int(self.s.revision)}",
                               status=409, reason="session_revision_mismatch",
                               expected_revision=exp, session_revision=int(self.s.revision))
            chunk_size = _int_value(body.get("chunk_size"), "chunk_size", minimum=1, maximum=MAX_CHUNK_SIZE, default=4)
            if "cache_window" in body:
                cache_window = _normalize_cache_window(body.get("cache_window"))
            else:
                cache_window = getattr(self.s, "cache_window", None)
            if "layer_windows" in body or "window" in body:
                raw = body.get("layer_windows") if "layer_windows" in body else body.get("window")
                windows = _normalize_layer_windows(self.m, raw) if raw is not None else list(getattr(self.m, "default_window_sizes", []) or [None] * int(self.m.L))
            else:
                windows = self.m.resolve_layer_windows(self.m.knobs, strict=False)
            windows = list(windows)
            if len(windows) != int(self.m.L):
                windows = (windows + [None] * int(self.m.L))[: int(self.m.L)]
            prompt = self._prepare_prompt(body)
            ids = prompt["ids"]
            positions = prompt["positions"]
            uids = prompt["uids"]
            hidden = set(prompt["hidden_indices"])
            T = len(ids)
            if T == 0:
                raise _err("invalid_request", "prompt is empty", reason="empty_context")
            knobs = {
                "layer_windows": windows,
                "rope_theta": float(self.m.knobs.get("rope_theta", 10000.0)),
                "rope_scale": float(self.m.knobs.get("rope_scale", 1.0)),
                "use_rope": bool(self.m.knobs.get("use_rope", True)),
                "causal": bool(self.m.knobs.get("causal", True)),
                "rms_eps": float(self.m.knobs.get("rms_eps", 1e-5)),
                "attn_scale": float(self.m.knobs.get("attn_scale", 1.0)),
                "act_fn": str(self.m.knobs.get("act_fn", "silu")),
                "unembed_scale": float(self.m.knobs.get("unembed_scale", 1.0)),
                "embed_scale": float(self.m.knobs.get("embed_scale", 1.0)),
            }
            full_knobs = dict(knobs)
            full_knobs["layer_windows"] = [None] * int(self.m.L)
            full_model = self.m.simulation_copy(knobs=full_knobs)
            window_model = self.m.simulation_copy(knobs=knobs)
            full_logits = self._run_full(full_model, ids, positions, sorted(hidden))
            window_logits = self._run_full(window_model, ids, positions, sorted(hidden))
            chunked_clean = self._run_chunked(window_model, self.tok, ids, positions, uids, sorted(hidden),
                                               chunk_size, None)
            if cache_window is not None:
                chunked_evict = self._run_chunked(window_model, self.tok, ids, positions, uids, sorted(hidden),
                                                  chunk_size, cache_window)
            else:
                chunked_evict = chunked_clean
            clean_last = chunked_clean["logits_last"]
            evict_last = chunked_evict["logits_last"]
            if window_logits.dim() == 2:
                win_last = window_logits[-1]
            else:
                win_last = window_logits.reshape(-1)
            if full_logits.dim() == 2:
                full_last = full_logits[-1]
            else:
                full_last = full_logits.reshape(-1)
            comparisons = {
                "full_vs_windowed": {
                    "matched_weights": True,
                    "full_layer_windows": [None] * int(self.m.L),
                    "windowed_layer_windows": list(windows),
                    "logits": _logit_metrics(full_logits, window_logits),
                    "top1_last_full": int(full_last.argmax().item()) if full_last.numel() else None,
                    "top1_last_windowed": int(win_last.argmax().item()) if win_last.numel() else None,
                    "changed_top1_last": bool(full_last.argmax().item() != win_last.argmax().item()) if full_last.numel() and win_last.numel() else None,
                },
                "windowed_oneshot_vs_chunked_prefill": {
                    "matched_weights": True,
                    "chunk_size": int(chunk_size),
                    "logits": _logit_metrics(win_last, clean_last),
                    "same_prefill_result": _logit_metrics(win_last, clean_last).get("close_atol_1e-5_rtol_1e-5"),
                },
                "chunked_prefill_vs_chunked_eviction": {
                    "matched_weights": True,
                    "cache_window": cache_window,
                    "eviction_active": cache_window is not None,
                    "logits": _logit_metrics(clean_last, evict_last),
                },
            }
            if cache_window is None:
                comparisons["chunked_prefill_vs_chunked_eviction"]["note"] = "eviction disabled (cache_window null); both columns are the same chunked pass"
            primary = chunked_evict if cache_window is not None else chunked_clean
            cache_after = primary["cache_after"]
            available_uids = {int(e["uid"]) for e in cache_after if e.get("uid") is not None}
            evicted_uids = {int(e["uid"]) for e in primary["evictions"] if e.get("uid") is not None}
            # Build a synthetic ruler for this prompt, including post-run cache state.
            query_index = body.get("query_index")
            if query_index is None:
                qi = T - 1
            else:
                qi = _int_value(query_index, "query_index", minimum=0, maximum=T - 1)
            keys = []
            for i in range(T):
                uid = uids[i]
                cached = (uid is not None and int(uid) in available_uids) if cache_window is not None else True
                if cache_window is None:
                    cached = True
                evicted_flag = bool(cache_window is not None and uid is not None and int(uid) in evicted_uids and not cached)
                keys.append({
                    "index": i, "absolute_position": float(positions[i]),
                    "id": int(ids[i]), "uid": uid,
                    "hidden": bool(i in hidden),
                    "cached_after": bool(cached),
                    "evicted_after": evicted_flag,
                    "ring_slot": (cache_window is not None and int(math.floor(positions[i])) % int(cache_window)) or None,
                })
            if cache_window is None:
                avail_flags = [i not in hidden for i in range(T)]
            else:
                avail_flags = [bool(k["cached_after"]) and not k["hidden"] for k in keys]
            visibility = self._visibility(qi, keys, windows, available_flags=avail_flags, knobs=knobs)
            # Annotate visible keys with text/piece.
            for layer in visibility.get("layers") or []:
                for v in layer.get("visible_keys") or []:
                    idx = int(v["index"])
                    if 0 <= idx < T:
                        v["text"] = self.tok.text(int(ids[idx]))
                        v["piece"] = self.tok.piece(int(ids[idx]))
            safe_evict = None
            if cache_window is not None:
                safe_evict = all((w is not None and int(w) <= int(cache_window)) for w in windows)
            cache_status = {
                "window": cache_window,
                "slots_after": cache_after,
                "slot_count_after": len(cache_after),
                "evicted": primary["evictions"],
                "wrapped": bool(cache_window is not None and any(float(p) >= float(cache_window) for p in positions)),
                "max_absolute_position": max(float(p) for p in positions),
                "absolute_positions_preserved": True,
                "ring_slots_derived": cache_window is not None,
                "safe_eviction_for_all_local_windows": safe_evict,
                "labels": {
                    "ring_slot": "derived = floor(absolute_position) mod cache_window",
                    "absolute_positions": "authoritative positions used by RoPE and masks; never reset after eviction",
                },
            }
            out = {
                "schema": CONTEXT_SCHEMA,
                "version": CONTEXT_VERSION,
                "ok": True,
                "revision": int(self.s.revision),
                "session_revision": int(self.s.revision),
                "compute_revision": int(self.s.compute_revision),
                "model_revision": int(getattr(self.s, "model_revision", 0) or 0),
                "model_id": getattr(self.s, "model_id", None),
                "sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "source": prompt["source"],
                "prompt": {
                    "length": T,
                    "token_ids": ids,
                    "absolute_positions": positions,
                    "tokens": [
                        {"index": i, "id": int(ids[i]), "text": self.tok.text(int(ids[i])),
                         "piece": self.tok.piece(int(ids[i])), "absolute_position": float(positions[i]),
                         "uid": uids[i], "hidden": bool(i in hidden)}
                        for i in range(T)
                    ],
                },
                "prompt_truncation": prompt["truncation"],
                "windows": list(windows),
                "layers": self._layers(windows, T),
                "receptive_field": self._receptive_field(windows, T),
                "chunk_plan": {
                    "chunk_size": int(chunk_size),
                    "chunk_count": primary["chunk_count"],
                    "chunk_padding_slots": primary["chunk_padding_slots"],
                    "seams": primary["seams"],
                    "chunks": primary["chunks"],
                    "clean_prefill": {
                        "chunk_count": chunked_clean["chunk_count"],
                        "chunk_padding_slots": chunked_clean["chunk_padding_slots"],
                        "cache_slots_after": chunked_clean["chunks"][-1]["cache_slots_after"] if chunked_clean["chunks"] else 0,
                    },
                    "eviction_active": cache_window is not None,
                    "eviction_note": (
                        "eviction after chunk commit removes oldest absolute positions; cache slots renumber while positions stay absolute"
                        if cache_window is not None else "cache_window null; no eviction"
                    ),
                },
                "cache": cache_status,
                "visibility": visibility,
                "comparisons": comparisons,
                "labels": {
                    "authoritative": "full, windowed and chunked logits are computed by the Python Model/Session on identical weights",
                    "derived": "receptive field, seams, padding slots, ring slots and visibility lists are derived metadata",
                    "revision_binding": "session_revision/model_revision/cache_version/sequence bind this demo to the live workspace revision",
                    "sampling": "no sampling or token selection was performed; only forward logits/paths were measured",
                },
            }
            return out
