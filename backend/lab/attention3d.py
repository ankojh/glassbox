"""Python-authoritative attention 3D graph: query x key surfaces, stacked heads
or execution slots, selectable sparse edges, exact edge math and isolated
score/value edits (ticket 25).

Everything numeric is computed here from an isolated Python forward capture
that is *gated by the recorded control history at the paused cursor*.
Existing ``ScoresEngine`` and ``MixEngine`` semantics are reused for workspace
edits (block/force rules, V/z ablations), while ``volume`` helpers provide the
scope binding and failure shape.  No tensor reference is exposed to the
browser.

Invariants
----------
* Stack axis is query heads (one slot) or execution slots (one head); layout
  comes from the authoritative ``Session.viewport_scope()`` graph plan, so
  stable ``slot_id`` values survive graph surgery.
* A slot is computed only when the current context's recorded event pass has
  recorded q, k, v, scores, mask_apply, softmax and pattern for it.  Future or
  unfinished slots/cells are explicit ``uncomputed`` gaps; the capture result
  for them is never displayed (no run-ahead).
* Masked cells are explicit gaps: ``masked: true``, ``value: null`` and no
  probability/mass/contribution value (masked keys are never represented as
  real zero weights).  Unmasked computed zeros are ``is_zero: true``.
* Token identity uses the real recorded event token UIDs for the current pass;
  repeated token texts keep distinct UIDs.
* Sparse top-N filtering accounts for all mass: kept/filtered mass + explicit
  remainder equals the row total; masked keys have zero mass by construction and
  any anomalous masked mass is reported separately instead of hidden.
* Layer comparison computes both layers in the same isolated capture and
  reports float64 ``B - A`` deltas only for finite non-masked pairs.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Iterable, Mapping, Sequence

import torch

from . import history as H
from . import mix as Mx
from . import norms as Norm
from . import qkv as Qkv
from . import scores as Sc
from . import slices as Sl
from . import volume as Vo

ATTENTION3D_SCHEMA = "glassbox.v2.attention3d"
ATTENTION3D_VERSION = 1

SURFACES = ("score", "mask", "probability", "contribution")
STACK_MODES = ("heads", "slots")
AXIS_MODES = ("position", "uid")

REQUIRED_OPS = ("q", "k", "v", "scores", "mask_apply", "softmax", "pattern")
OPTIONAL_Z_OPS = ("value_mix", "z")
ATT_CAPTURE_OPS = {
    "q", "k", "v", "scores", "mask_apply", "softmax", "pattern", "value_mix", "z",
}

MAX_CELLS = 16384
MAX_TOP_N = 64
MAX_DIM_TERMS = 128

_MASK_REASON_LABELS = {
    "causal_future": "future key excluded by the causal mask",
    "key_hidden": "hidden/padding key excluded by key visibility",
    "user_block": "blocked by an isolated scores-workspace block rule (logit set to -inf before masks)",
    "intervention_block": "blocked by a live attention-block intervention at the scores hook",
    "masked_at_scores_hook": "masked at the scores/mask hook (logits -inf before weights)",
    "model_mask": "masked by the model mask before softmax",
}

_SURFACE_META = {
    "score": {
        "label": "score (pre-mask logit, captured scores hook)",
        "signed": True,
        "units": "attention logit",
        "value_kind": "captured_scores_hook_logit",
        "formula": "score[query, key] = captured scores[head, query, key] after score hooks, before mask_apply; masked cells are gaps",
        "description": "Raw scaled query-key logit entering the mask stage. Masked cells show a gap; the pre-mask value remains available in exact edge math.",
    },
    "mask": {
        "label": "mask (allowed / masked gap)",
        "signed": False,
        "units": "boolean allowed (1) or explicit masked gap",
        "value_kind": "allowed_boolean",
        "formula": "allowed = isfinite(mask_apply[head, query, key]); masked cells are null gaps, never 0 weights",
        "description": "Which query-key pairs survive the model mask and score-hook blocks. Allowed pairs value 1; masked pairs are explicit gaps with reason codes.",
    },
    "probability": {
        "label": "probability (post-hook attention mass used by value mix)",
        "signed": False,
        "units": "attention mass",
        "value_kind": "post_hook_pattern_mass",
        "formula": "post_hook_mass = captured pattern[head, query, key] after softmax + pattern hooks; this mass multiplies V[key, kv_head, :]",
        "description": "Attention mass fed to the value mix. Softmax probability before pattern hooks is reported separately; masked cells are gaps and never 0 weights.",
    },
    "contribution": {
        "label": "signed value contribution at selected head dim",
        "signed": True,
        "units": "z contribution",
        "value_kind": "signed_mass_times_v_dim",
        "formula": "contribution[query, key, dim] = post_hook_mass * V[key, kv_head, dim] (float64 derived from captured tensors)",
        "description": "Signed contribution of one key's shared value vector component to z. Negative values extend below the layer zero plane (blue) and are printed with an explicit minus sign.",
    },
}


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = str(reason)
    return Sl.SliceError(code, message, status=status, details=d)


def _json_num(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _exact(v: Any) -> str | None:
    f = _json_num(v)
    return None if f is None else repr(f)


def _sign(v: Any) -> str | None:
    f = _json_num(v)
    if f is None:
        return None
    if f > 0.0:
        return "positive"
    if f < 0.0:
        return "negative"
    return "zero"


def _parse_int(raw: Any, name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    try:
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError
        val = int(raw)
    except Exception:
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{name}={val} must be >= {min_v}", reason="value_out_of_range", field=name, value=val, min=min_v)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{name}={val} must be <= {max_v}", reason="value_out_of_range", field=name, value=val, max=max_v)
    return val


def _normalize_request(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    p = dict(raw or {})
    stack = str(p.get("stack") or "heads").strip().lower()
    if stack not in STACK_MODES:
        raise _err("invalid_request", f"unknown stack mode {stack!r}", reason="invalid_stack", allowed=list(STACK_MODES))
    surface = str(p.get("surface") or "probability").strip().lower()
    if surface not in SURFACES:
        raise _err("invalid_request", f"unknown surface {surface!r}", reason="invalid_surface", allowed=list(SURFACES))
    axis_mode = str(p.get("axis_mode") or "position").strip().lower()
    if axis_mode not in AXIS_MODES:
        raise _err("invalid_request", f"unknown axis_mode {axis_mode!r}", reason="invalid_axis_mode", allowed=list(AXIS_MODES))
    slot = _parse_int(p.get("slot"), "slot", default=0, min_v=0)
    head = _parse_int(p.get("head"), "head", default=0, min_v=0)
    kv_group = _parse_int(p.get("kv_group"), "kv_group", default=None, min_v=0)
    dim = _parse_int(p.get("dim"), "dim", default=0, min_v=0)
    query = _parse_int(p.get("query"), "query", default=None, min_v=0)
    key = _parse_int(p.get("key"), "key", default=None, min_v=0)
    top_n = _parse_int(p.get("top_n"), "top_n", default=8, min_v=0, max_v=MAX_TOP_N)
    compare_slot = _parse_int(p.get("compare_slot"), "compare_slot", default=None, min_v=0)
    query_start = _parse_int(p.get("query_start"), "query_start", default=None, min_v=0)
    query_count = _parse_int(p.get("query_count"), "query_count", default=None, min_v=1)
    key_start = _parse_int(p.get("key_start"), "key_start", default=None, min_v=0)
    key_count = _parse_int(p.get("key_count"), "key_count", default=None, min_v=1)
    return {
        "slot": int(slot),
        "stack": stack,
        "head": int(head),
        "kv_group": kv_group,
        "surface": surface,
        "dim": int(dim),
        "query": query,
        "key": key,
        "axis_mode": axis_mode,
        "top_n": int(top_n),
        "compare_slot": compare_slot,
        "query_start": query_start,
        "query_count": query_count,
        "key_start": key_start,
        "key_count": key_count,
    }


def _plan_entries(scope: Mapping[str, Any], model: Any) -> list[dict[str, Any]]:
    raw = list(scope.get("graph_plan") or [])
    out: list[dict[str, Any]] = []
    if raw:
        for i, p in enumerate(raw):
            out.append({
                "slot": int(p.get("slot", i)),
                "slot_id": str(p.get("slot_id") or f"slot-{i}"),
                "source": int(p.get("source", i)),
                "occurrence": int(p.get("occurrence", 0)),
                "slot_index": i,
            })
        return out
    for i, sl in enumerate(Qkv._slot_table(model, dict(getattr(model, "knobs", {}) or {}))):
        out.append({
            "slot": int(sl.get("slot", i)),
            "slot_id": f"v1-slot-{i}",
            "source": int(sl.get("layer", i)),
            "occurrence": int(sl.get("occurrence", 0)),
            "slot_index": i,
        })
    return out


def _token_uids(ctx: Sequence[Mapping[str, Any]]) -> list[int]:
    return [int(t.get("uid", -1)) for t in ctx]


def _token_records(session: Any, tok: Any, ctx: Sequence[Mapping[str, Any]], axis_mode: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, t in enumerate(ctx):
        rec = Vo._token_record(tok, session, i, t)
        pos = rec.get("pos")
        if axis_mode == "uid":
            axis_label = f"uid {rec['uid']}"
        else:
            if isinstance(pos, (int, float)) and math.isfinite(float(pos)):
                pv = float(pos)
                axis_label = f"pos {pv:.0f}" if pv.is_integer() else f"pos {pv:g}"
            else:
                axis_label = f"pos ?"
        rec["axis_label"] = axis_label
        rec["label"] = f"#{rec['index']} {rec.get('text') or rec.get('piece') or rec['id']} · uid {rec['uid']} · {axis_label}"
        rec["pos_label"] = axis_label if axis_mode == "position" else "pos ?"
        out.append(rec)
    return out


def _pass_context(session: Any, ctx: Sequence[Mapping[str, Any]], ctx_uids: Sequence[int]) -> dict[str, Any]:
    """Describe the current context and cache-prefix mapping for full vs cached pending passes."""
    T = len(ctx)
    try:
        plan = session.pending_plan()
    except Exception:
        plan = {}
    cache = getattr(session, "cache", None)
    cache_meta = list(getattr(cache, "meta", []) or [])
    recompute_slot = plan.get("recompute_slot")
    try:
        recompute_slot = None if recompute_slot is None else int(recompute_slot)
    except Exception:
        recompute_slot = None
    pending = sorted({int(i) for i in (plan.get("pending") or []) if 0 <= int(i) < T})
    pending_uids = [int(ctx_uids[i]) for i in pending]
    uid_to_ctx = {int(t.get("uid", -1)): i for i, t in enumerate(ctx)}
    cache_ctx_indices: list[int] = []
    cache_meta_indices: list[int] = []
    effective_meta = [mt for s_i, mt in enumerate(cache_meta) if s_i != recompute_slot]
    for mi, mt in enumerate(cache_meta):
        if mi == recompute_slot:
            continue
        ci = uid_to_ctx.get(int(mt.get("uid", -1)))
        if ci is None:
            continue
        cache_ctx_indices.append(int(ci))
        cache_meta_indices.append(int(mi))
    key_indices_cached = cache_ctx_indices + pending
    cached_valid = bool(
        pending
        and len(pending) < T
        and len(cache_ctx_indices) > 0
        and len(cache_ctx_indices) == len(effective_meta)
        and len(key_indices_cached) == T
        and sorted(key_indices_cached) == list(range(T))
        and pending_uids != list(ctx_uids)
    )
    return {
        "context_length": T,
        "cache_len": len(cache_meta),
        "recompute_slot": recompute_slot,
        "pending_indices": pending,
        "pending_uids": pending_uids,
        "cache_ctx_indices": cache_ctx_indices,
        "cache_meta_indices": cache_meta_indices,
        "key_indices_cached": key_indices_cached,
        "cached_valid": cached_valid,
    }


def _slot_event_gate(
    history: Any,
    slot: int,
    ctx_uids: Sequence[int],
    budgets: Sl.SliceBudgets,
    pass_ctx: Mapping[str, Any],
) -> dict[str, Any]:
    """Gate a slot's computed region on recorded events for the current recorded pass."""
    events = list(getattr(history, "events", []) or [])
    any_for_slot = False
    saw_other_uids = False
    by_uids: dict[tuple[int, ...], dict[str, Mapping[str, Any]]] = {}
    opt_by_uids: dict[tuple[int, ...], dict[str, Mapping[str, Any]]] = {}
    for ev in events:
        if not isinstance(ev, Mapping) or not Sl.event_is_tensor(ev):
            continue
        try:
            eslot = int(ev.get("slot", -10**9))
        except Exception:
            continue
        if eslot != int(slot):
            continue
        any_for_slot = True
        op = str(ev.get("operation") or "")
        if op not in REQUIRED_OPS and op not in OPTIONAL_Z_OPS:
            continue
        uids = tuple(int(u) for u in (ev.get("token_uids") or []))
        idx = int(ev.get("index", -1))
        if op in REQUIRED_OPS:
            slot_map = by_uids.setdefault(uids, {})
            if op not in slot_map or idx > int(slot_map[op].get("index", -1)):
                slot_map[op] = ev
        else:
            slot_map = opt_by_uids.setdefault(uids, {})
            if op not in slot_map or idx > int(slot_map[op].get("index", -1)):
                slot_map[op] = ev

    T = len(ctx_uids)
    pass_ctx = dict(pass_ctx or {})
    pending_indices = [int(i) for i in (pass_ctx.get("pending_indices") or [])]
    pending_uids_list = [int(u) for u in (pass_ctx.get("pending_uids") or [])]
    cached_valid = bool(pass_ctx.get("cached_valid"))
    cache_ctx_indices = [int(i) for i in (pass_ctx.get("cache_ctx_indices") or [])]
    cache_meta_indices = [int(i) for i in (pass_ctx.get("cache_meta_indices") or [])]
    key_indices_cached = [int(i) for i in (pass_ctx.get("key_indices_cached") or [])]

    def cached_shape_ok(per_op: Mapping[str, Mapping[str, Any]], Q: int, K: int) -> bool:
        if Q <= 0 or K != T:
            return False
        for op in ("scores", "mask_apply", "softmax", "pattern"):
            shape = [int(n) for n in (per_op[op].get("shape") or [])]
            if len(shape) != 4 or shape[0] != 1 or shape[2] != Q or shape[3] != K:
                return False
        for op in ("q", "k", "v"):
            shape = [int(n) for n in (per_op[op].get("shape") or [])]
            if len(shape) != 4 or shape[0] != 1 or shape[1] != Q:
                return False
        return True

    candidates: list[tuple[int, str, tuple[int, ...], dict[str, Any]]] = []
    full = by_uids.get(tuple(ctx_uids)) or {}
    if all(op in full for op in REQUIRED_OPS):
        max_full = max(int(full[op].get("index", -1)) for op in REQUIRED_OPS)
        candidates.append((max_full, "full", tuple(ctx_uids), {
            "computed": True, "reason": None, "missing_ops": [],
            "events": full, "optional": opt_by_uids.get(tuple(ctx_uids), {}),
            "pass_mode": "full",
            "pass_token_uids": list(ctx_uids),
            "query_row_indices": list(range(T)),
            "query_ctx_indices": list(range(T)),
            "key_ctx_indices": list(range(T)),
            "cache_ctx_indices": [], "cache_meta_indices": [],
            "query_count": T, "key_count": T,
        }))
    # Cached pending pass: event rows cover a pending suffix of the context while key columns
    # include the cached prefix plus pending rows (K == context length T). This works both while
    # paused mid-pass and after the pass commits.
    for uids, c_per in by_uids.items():
        if uids == tuple(ctx_uids):
            continue
        if not all(op in c_per for op in REQUIRED_OPS):
            continue
        Q = len(uids)
        if Q <= 0 or Q >= T:
            continue
        if list(uids) != list(ctx_uids[T - Q:]):
            continue
        if not cached_shape_ok(c_per, Q, T):
            continue
        S = T - Q
        if S <= 0:
            continue
        if cached_valid and list(pending_uids_list) == list(uids) and len(key_indices_cached) == T:
            q_ctx = list(pending_indices)
            key_ctx = list(key_indices_cached)
            cache_ctx = list(cache_ctx_indices)
            cache_meta = list(cache_meta_indices)
        else:
            q_ctx = list(range(S, T))
            key_ctx = list(range(T))
            cache_ctx = list(range(S))
            cache_meta = list(range(S))
        if len(q_ctx) != Q or len(key_ctx) != T or sorted(key_ctx) != list(range(T)):
            continue
        max_cached = max(int(c_per[op].get("index", -1)) for op in REQUIRED_OPS)
        candidates.append((max_cached, "cached", uids, {
            "computed": True, "reason": None, "missing_ops": [],
            "events": c_per, "optional": opt_by_uids.get(uids, {}),
            "pass_mode": "cached",
            "pass_token_uids": list(uids),
            "query_row_indices": list(q_ctx),
            "query_ctx_indices": list(q_ctx),
            "key_ctx_indices": list(key_ctx),
            "cache_ctx_indices": list(cache_ctx),
            "cache_meta_indices": list(cache_meta),
            "query_count": Q, "key_count": len(key_ctx),
        }))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        _max_idx, _mode, _uids, chosen = candidates[0]
        per_op = chosen["events"]
        optional = chosen["optional"]
        for op in REQUIRED_OPS:
            Sl.validate_event_budget(per_op[op], budgets)
        for op, ev in optional.items():
            Sl.validate_event_budget(ev, budgets)
        return {
            "slot": int(slot),
            "computed": True,
            "reason": None,
            "missing_ops": [],
            "pass_mode": chosen["pass_mode"],
            "pass_token_uids": chosen["pass_token_uids"],
            "query_row_indices": chosen["query_row_indices"],
            "query_ctx_indices": chosen["query_ctx_indices"],
            "key_ctx_indices": chosen["key_ctx_indices"],
            "cache_ctx_indices": chosen["cache_ctx_indices"],
            "cache_meta_indices": chosen["cache_meta_indices"],
            "query_count": chosen["query_count"],
            "key_count": chosen["key_count"],
            "events": {
                op: {
                    "event_index": int(ev.get("index", -1)),
                    "fingerprint": ev.get("fingerprint"),
                    "shape": [int(n) for n in (ev.get("shape") or [])],
                    "axes": [str(a) for a in (ev.get("axes") or [])],
                    "token_uids": [int(u) for u in (ev.get("token_uids") or [])],
                }
                for op, ev in per_op.items()
            },
            "optional_events": {
                op: {
                    "event_index": int(ev.get("event_index", ev.get("index", -1))),
                    "fingerprint": ev.get("fingerprint"),
                }
                for op, ev in optional.items()
            },
            "z_recorded": all(op in optional for op in OPTIONAL_Z_OPS),
        }

    # Determine why nothing is computed (keep masked/zero/uncomputed distinctions explicit).
    latest_per_op: dict[str, Mapping[str, Any]] = {}
    for uids_map in by_uids.values():
        for op, ev in uids_map.items():
            if op not in latest_per_op or int(ev.get("index", -1)) > int(latest_per_op[op].get("index", -1)):
                latest_per_op[op] = ev
    missing = [op for op in REQUIRED_OPS if op not in latest_per_op]
    reason = "uncomputed_future_slot_or_operation"
    if any_for_slot and not latest_per_op and saw_other_uids:
        reason = "token_not_in_recorded_pass"
    elif latest_per_op:
        latest_uids = list(next(iter(latest_per_op.values())).get("token_uids") or [])
        if latest_uids != list(ctx_uids):
            reason = "token_not_in_recorded_pass"
    return {
        "slot": int(slot),
        "computed": False,
        "reason": reason,
        "missing_ops": missing,
        "pass_mode": None,
        "pass_token_uids": None,
        "query_row_indices": [],
        "query_ctx_indices": [],
        "key_ctx_indices": [],
        "cache_ctx_indices": [],
        "cache_meta_indices": [],
        "query_count": 0,
        "key_count": 0,
        "events": {},
        "optional_events": {},
        "z_recorded": False,
    }


def _mats_from_captured(
    captured: Mapping[int, torch.Tensor],
    wanted_events: Mapping[int, tuple[str, int]],
    slots_needed: Iterable[int],
    H: int, Hkv: int, T: int, dh: int,
    *,
    gate_by_slot: Mapping[int, Mapping[str, Any]],
    cache_snapshot: Mapping[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    slot_ops: dict[int, dict[str, torch.Tensor]] = {int(s): {} for s in slots_needed}
    for idx, (op, slot) in wanted_events.items():
        if int(slot) in slot_ops and int(idx) in captured:
            slot_ops[int(slot)][str(op)] = captured[int(idx)]
    out: dict[int, dict[str, Any]] = {}
    for slot in sorted(slot_ops):
        tensors = slot_ops[slot]
        gate = gate_by_slot.get(int(slot)) or {}
        pass_mode = str(gate.get("pass_mode") or "full")
        q_ctx = [int(i) for i in (gate.get("query_ctx_indices") or list(range(T)))]
        k_ctx = [int(i) for i in (gate.get("key_ctx_indices") or list(range(T)))]
        cache_ctx = [int(i) for i in (gate.get("cache_ctx_indices") or [])]
        cache_meta_idx = [int(i) for i in (gate.get("cache_meta_indices") or [])]
        Q, K = len(q_ctx), len(k_ctx)
        q_t = torch.tensor(q_ctx, dtype=torch.long)
        k_t = torch.tensor(k_ctx, dtype=torch.long)
        mats: dict[str, Any] = {
            op: None for op in ("q", "k", "v", "scores", "mask_apply", "softmax", "pattern", "value_mix", "z")
        }
        mats["_pass_mode"] = pass_mode
        mats["_query_indices"] = set(q_ctx)
        mats["_key_indices"] = set(k_ctx)
        mats["_query_ctx_indices"] = list(q_ctx)
        mats["_key_ctx_indices"] = list(k_ctx)
        mats["_query_count"] = Q
        mats["_key_count"] = K
        mats["_cache_ctx_indices"] = list(cache_ctx)
        mats["_cache_meta_indices"] = list(cache_meta_idx)
        mats["_has_cached_inputs"] = bool(cache_ctx)

        for op in ("scores", "mask_apply", "softmax", "pattern"):
            raw = tensors.get(op)
            if raw is None:
                continue
            t = raw.detach().to("cpu").double()
            if t.dim() == 4 and int(t.shape[0]) == 1:
                t = t[0]
            if t.dim() != 3 or int(t.shape[0]) != H or tuple(t.shape[1:]) != (Q, K):
                raise _err(
                    "failed", f"captured {op} has unexpected shape {list(t.shape)} for slot {slot} (expected head x {Q} x {K})",
                    status=500, reason="capture_shape_mismatch", operation=op, slot=slot,
                )
            full = torch.zeros((H, T, T), dtype=torch.float64)
            full[:, q_t[:, None], k_t[None, :]] = t
            mats[op] = full

        def expand_heads(raw: torch.Tensor | None, heads_dim: int, label: str) -> torch.Tensor | None:
            if raw is None:
                return None
            t = raw.detach().to("cpu").double()
            if t.dim() == 4 and int(t.shape[0]) == 1:
                t = t[0]
            if t.dim() != 3 or tuple(t.shape) != (Q, heads_dim, dh):
                raise _err(
                    "failed", f"captured {label} has unexpected shape {list(t.shape)} for slot {slot} (expected {Q} x {heads_dim} x {dh})",
                    status=500, reason="capture_shape_mismatch", operation=label, slot=slot,
                )
            full = torch.zeros((T, heads_dim, dh), dtype=torch.float64)
            full[q_t] = t
            return full

        q_full = expand_heads(tensors.get("q"), H, "q")
        k_full = expand_heads(tensors.get("k"), Hkv, "k")
        v_full = expand_heads(tensors.get("v"), Hkv, "v")
        vm_full = expand_heads(tensors.get("value_mix"), H, "value_mix")
        z_full = expand_heads(tensors.get("z"), H, "z")

        if pass_mode == "cached":
            cache_snap = dict(cache_snapshot or {})
            k_list = list(cache_snap.get("K") or [])
            v_list = list(cache_snap.get("V") or [])
            cache_slot_ok = 0 <= int(slot) < len(k_list) and int(slot) < len(v_list)
            if not cache_slot_ok:
                raise _err(
                    "failed", f"cached pass replay is missing checkpoint cache snapshot tensors for slot {slot}",
                    status=500, reason="capture_missing_cache_snapshot", slot=int(slot),
                )
            ck_raw = k_list[int(slot)]
            cv_raw = v_list[int(slot)]
            if not isinstance(ck_raw, torch.Tensor) or not isinstance(cv_raw, torch.Tensor):
                raise _err(
                    "failed", f"cached pass replay checkpoint cache snapshot for slot {slot} has no tensor",
                    status=500, reason="capture_missing_cache_snapshot", slot=int(slot),
                )
            ck = ck_raw.detach().to("cpu").double()
            cv = cv_raw.detach().to("cpu").double()
            if ck.dim() == 4 and int(ck.shape[0]) == 1:
                ck = ck[0]
            if cv.dim() == 4 and int(cv.shape[0]) == 1:
                cv = cv[0]
            if k_full is None or v_full is None:
                k_full = torch.zeros((T, Hkv, dh), dtype=torch.float64)
                v_full = torch.zeros((T, Hkv, dh), dtype=torch.float64)
            for ctx_i, meta_i in zip(cache_ctx, cache_meta_idx):
                if ck.dim() != 3 or cv.dim() != 3 or int(ck.shape[0]) != Hkv or int(cv.shape[0]) != Hkv or int(ck.shape[2]) != dh or int(cv.shape[2]) != dh or not (0 <= meta_i < int(ck.shape[1])) or not (0 <= meta_i < int(cv.shape[1])):
                    raise _err(
                        "failed", f"checkpoint cache snapshot shape {list(ck.shape)}/{list(cv.shape)} cannot map slot {slot} cache column {meta_i}",
                        status=500, reason="capture_cache_shape_mismatch", slot=int(slot), cache_index=int(meta_i),
                    )
                k_full[int(ctx_i)] = ck[:, int(meta_i), :]
                v_full[int(ctx_i)] = cv[:, int(meta_i), :]
        mats["q"] = q_full
        mats["k"] = k_full
        mats["v"] = v_full
        mats["value_mix"] = vm_full
        mats["z"] = z_full
        out[int(slot)] = mats
    return out


def _checkpoint_for_replay(
    history: Any,
    wanted_events: Mapping[int, tuple[str, int]],
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
) -> tuple[Any, int, int]:
    """Validate a bounded replay from the nearest checkpoint up to the latest needed recorded event."""
    if not wanted_events:
        raise _err("invalid_request", "no recorded boundaries are needed for this view", reason="no_capture_events")
    boundary = max(int(i) for i in wanted_events.keys())
    earliest = min(int(i) for i in wanted_events.keys())
    cp = history.find_checkpoint(earliest)
    if cp is None:
        raise _err(
            "evicted", f"no checkpoint at or before event {earliest}; earliest replayable event is {int(history.replay_floor())}",
            status=409, reason="checkpoint_evicted", event_index=earliest,
            replay_floor=int(history.replay_floor()),
        )
    try:
        H.validate_checkpoint_compat(cp, model, tok)
    except H.ReplayError as exc:
        raise Sl.SliceError(exc.code, exc.message, status=409, details=exc.details)
    required = max(0, int(boundary) - int(cp.event_index))
    if required > budgets.max_replay_steps:
        raise _err(
            "oversized",
            f"bounded replay would need {required} steps from checkpoint {cp.id} to event {boundary}, above budget {budgets.max_replay_steps}",
            status=413, reason="replay_steps_budget", required_steps=required,
            max_replay_steps=int(budgets.max_replay_steps), checkpoint_id=cp.id,
            checkpoint_event=int(cp.event_index), boundary_event=int(boundary),
        )
    return cp, boundary, earliest


def _replay_parent_capture(
    *,
    cp: Any,
    model: Any,
    tok: Any,
    history: Any,
    wanted_events: Mapping[int, tuple[str, int]],
    boundary: int,
    budgets: Sl.SliceBudgets,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Replay the actual recorded pass from the checkpoint, stopping at the latest needed boundary."""
    want = {int(k): (str(v[0]), int(v[1])) for k, v in wanted_events.items()}
    captured: dict[int, torch.Tensor] = {}
    run: H.ReplayRun | None = None
    info: dict[str, Any] = {}
    try:
        with torch.no_grad():
            run = H.ReplayRun(cp, model, tok, history.event_at, int(boundary))

            def probe(operation: str, tensor: torch.Tensor, info_arg: Mapping[str, Any] | None = None):
                idx = int(run.events_done)
                exp = want.get(idx)
                if exp is not None and idx not in captured:
                    slot_cur = int(info_arg.get("slot", -1)) if isinstance(info_arg, Mapping) else -1
                    if str(operation) == exp[0] and slot_cur == exp[1]:
                        clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
                        clone.requires_grad_(False)
                        captured[idx] = clone
                return None

            run.runner._step_probe = probe
            while not run.done():
                if int(run.events_done) > int(boundary):
                    break
                ev = run.step_once()
                if ev is None:
                    break
            last_idx = int(run.events_done) - 1
            ev_bound = history.event_at(int(boundary)) or {}
            info = {
                "mode": "recorded_pass_replay",
                "provenance": "recorded_pass_replay",
                "from_checkpoint": cp.id,
                "from_checkpoint_event": int(cp.event_index),
                "boundary_event": int(boundary),
                "last_event_index": int(last_idx),
                "last_operation": str(ev_bound.get("operation") or ""),
                "last_slot": int(ev_bound.get("slot", -1)),
                "replayed_steps": int(run.replayed_steps),
                "matched_events": int(run.matched),
                "stops_at_latest_needed_recorded_boundary": True,
                "later_ops_executed": False,
                "uses_checkpoint_cache_snapshot": True,
                "checkpoint_cache_slots": len((cp.snapshot.get("cache") or {}).get("meta", [])),
                "replayed_session_cache_slots": len(run.session.cache.meta),
                "replayed_session_cache_hits": int(run.session.cache.hits),
                "replayed_session_cache_misses": int(run.session.cache.misses),
                "verified_fingerprints_through_boundary": True,
            }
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
    missing = sorted(set(want.keys()) - set(captured.keys()))
    if missing:
        raise _err(
            "failed", f"bounded recorded replay did not capture event(s) {missing} up to boundary {boundary}",
            status=500, reason="capture_missing_tensors", missing_events=missing, boundary_event=int(boundary),
        )
    return captured, info


def _replay_forecast_capture(
    *,
    cp: Any,
    model: Any,
    tok: Any,
    history: Any,
    wanted_events: Mapping[int, tuple[str, int]],
    boundary: int,
    budgets: Sl.SliceBudgets,
    knobs_override: Mapping[str, Any] | None,
    extra_ivs: Sequence[Mapping[str, Any]],
    key_vis: Sequence[bool] | None,
    value_edit: Any,
    visibility_override_needed: bool,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Explicit isolated intervention forecast: bounded replay with workspace rules, stopped at the same boundary."""
    want = {int(k): (str(v[0]), int(v[1])) for k, v in wanted_events.items()}
    captured: dict[int, torch.Tensor] = {}
    clone_s = None
    runner = None
    events_done = int(cp.event_index)
    try:
        with torch.no_grad():
            model_copy = copy.copy(model)
            model_copy.knobs = copy.deepcopy(dict(getattr(model, "knobs", {}) or {}))
            if knobs_override:
                model_copy.knobs.update(copy.deepcopy(dict(knobs_override)))
            clone_s = H.clone_session_from_snapshot(model_copy, tok, cp.snapshot)
            if key_vis is not None and len(clone_s.ctx) == len(key_vis):
                for i, vis in enumerate(key_vis):
                    clone_s.ctx[i]["hidden"] = not bool(vis)
            elif visibility_override_needed:
                raise _err(
                    "failed", "forecast visibility override could not be mapped onto the checkpoint context snapshot",
                    status=500, reason="forecast_visibility_context_mismatch",
                )
            if extra_ivs:
                clone_s.interventions = [copy.deepcopy(dict(iv)) for iv in clone_s.interventions] + [
                    copy.deepcopy(dict(iv)) for iv in extra_ivs
                ]

            def probe(operation: str, tensor: torch.Tensor, info_arg: Mapping[str, Any] | None = None):
                idx = int(events_done)
                exp = want.get(idx)
                if exp is not None and idx not in captured:
                    slot_cur = int(info_arg.get("slot", -1)) if isinstance(info_arg, Mapping) else -1
                    if str(operation) == exp[0] and slot_cur == exp[1]:
                        clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
                        clone.requires_grad_(False)
                        captured[idx] = clone
                return None

            runner = H.restore_runner_from_checkpoint(clone_s, cp, value_edit=value_edit)
            runner._step_probe = probe
            while events_done <= int(boundary):
                step = runner.step()
                if step is None:
                    raise H.ReplayError(
                        "replay_mismatch",
                        f"intervention forecast replay completed before recorded boundary event {boundary}",
                        {"event_index": events_done, "reason": "complete_before_target"},
                    )
                events_done += 1
            last_step = runner.current
            last_op = str(getattr(last_step, "operation", "") or "")
            last_slot = int(getattr(last_step, "slot", -1))
    finally:
        if runner is not None:
            try:
                runner.abort()
            except Exception:
                pass
            try:
                runner._step_probe = None
                runner._pending = None
                runner._last_logits = None
                runner.current = None
            except Exception:
                pass
        if clone_s is not None:
            try:
                clone_s.trace = None
            except Exception:
                pass
    ev_bound = history.event_at(int(boundary)) or {}
    exp_op = str(ev_bound.get("operation") or "")
    exp_slot = int(ev_bound.get("slot", -1))
    if ev_bound and (last_op != exp_op or last_slot != exp_slot):
        raise H.ReplayError(
            "replay_mismatch",
            f"intervention forecast replay drifted at boundary event {boundary}",
            {"boundary_event": int(boundary), "expected": {"operation": exp_op, "slot": exp_slot}, "actual": {"operation": last_op, "slot": last_slot}},
        )
    missing = sorted(set(want.keys()) - set(captured.keys()))
    if missing:
        raise _err(
            "failed", f"intervention forecast replay did not capture event(s) {missing} up to boundary {boundary}",
            status=500, reason="capture_missing_tensors", missing_events=missing, boundary_event=int(boundary),
        )
    info = {
        "mode": "intervention_forecast",
        "provenance": "intervention_forecast",
        "separate_from_recorded": True,
        "from_checkpoint": cp.id,
        "from_checkpoint_event": int(cp.event_index),
        "boundary_event": int(boundary),
        "last_event_index": int(boundary),
        "last_operation": exp_op,
        "last_slot": exp_slot,
        "replayed_steps": int(boundary - int(cp.event_index)),
        "matched_events": 0,
        "stops_at_latest_needed_recorded_boundary": True,
        "later_ops_executed": False,
        "uses_checkpoint_cache_snapshot": True,
        "checkpoint_cache_slots": len((cp.snapshot.get("cache") or {}).get("meta", [])),
        "workspace_rules_applied": True,
        "labels": {
            "forecast": "explicit isolated intervention forecast with workspace rules on a checkpoint snapshot clone; stops at the same recorded boundary event and is not a recorded pass value",
        },
    }
    return captured, info


def _mass_block_from_hm(
    hm: Mapping[str, Any],
    *,
    spec_sel: Mapping[str, Any],
    query_index: int,
    key_index: int,
    tokens: Sequence[Mapping[str, Any]],
    top_n: int,
    T: int,
    query_uid: int,
) -> dict[str, Any]:
    query_text = tokens[query_index].get("text") if 0 <= query_index < len(tokens) else None
    pattern_row = hm["pattern_t"][query_index]
    softmax_row = hm["softmax_t"][query_index]
    mask_row = hm["mask_apply_t"][query_index]
    allowed_t = torch.isfinite(mask_row)
    masked_t = ~allowed_t
    masked_row = hm["masked"][query_index]
    mass_row = hm["mass"][query_index]
    softmax_l = hm["softmax"][query_index]
    allowed_keys = [k for k in range(T) if not masked_row[k]]
    order = sorted(allowed_keys, key=lambda k: (-float(mass_row[k]), -float(softmax_l[k]), k))
    budget = int(top_n) if int(top_n) > 0 else len(order)
    budget = min(budget, len(order))
    kept_order = order[:budget]
    kept_set = set(kept_order)
    omitted_order = [k for k in order if k not in kept_set]
    kept_idx = torch.tensor(kept_order, dtype=torch.long)
    omitted_idx = torch.tensor(omitted_order, dtype=torch.long)
    allowed_idx = torch.tensor([k for k in range(T) if bool(allowed_t[k].item())], dtype=torch.long)
    masked_idx = torch.tensor([k for k in range(T) if bool(masked_t[k].item())], dtype=torch.long)

    def tsum(vec: torch.Tensor, idx: torch.Tensor) -> float:
        if int(idx.numel()) == 0:
            return 0.0
        return float(vec.index_select(0, idx).sum().item())

    all_mass = float(pattern_row.sum().item())
    allowed_mass = tsum(pattern_row, allowed_idx)
    masked_mass = tsum(pattern_row, masked_idx)
    kept_mass = tsum(pattern_row, kept_idx)
    omitted_mass = tsum(pattern_row, omitted_idx)
    remainder_mass = float(allowed_mass - kept_mass)
    all_softmax = float(softmax_row.sum().item())
    allowed_softmax = tsum(softmax_row, allowed_idx)
    masked_softmax = tsum(softmax_row, masked_idx)
    kept_softmax = tsum(softmax_row, kept_idx)
    omitted_softmax = tsum(softmax_row, omitted_idx)
    remainder_softmax = float(allowed_softmax - kept_softmax)
    scale_abs = max(1.0, abs(all_mass), abs(all_softmax))
    tol = max(1e-6, 1e-5 * scale_abs)
    accounting_ok = bool(
        abs((kept_mass + omitted_mass) - allowed_mass) <= tol
        and abs((allowed_mass + masked_mass) - all_mass) <= tol
        and abs((kept_mass + remainder_mass) - allowed_mass) <= tol
    )
    softmax_ok = bool(
        abs((kept_softmax + omitted_softmax) - allowed_softmax) <= tol
        and abs((allowed_softmax + masked_softmax) - all_softmax) <= tol
        and abs((kept_softmax + remainder_softmax) - allowed_softmax) <= tol
    )
    selected_allowed = not bool(hm["masked"][query_index][key_index])
    selected_in_kept = bool(key_index in kept_set) if selected_allowed else None
    selected_extra_mass = 0.0
    if selected_allowed and key_index not in kept_set:
        selected_extra_mass = float(pattern_row[key_index].item())
    real_zero_kept_count = sum(
        1 for k in kept_order
        if float(pattern_row[k].item()) == 0.0 and float(softmax_row[k].item()) == 0.0
    )
    return {
        "computed": True,
        "slot": int(spec_sel["slot"]), "slot_id": str(spec_sel["slot_id"]),
        "head": int(spec_sel["head"]), "kv_head": int(spec_sel["kv_head"]),
        "query_index": int(query_index), "query_uid": int(query_uid),
        "query_text": query_text,
        "missing_reason": None,
        "top_n_budget": int(top_n),
        "top_n_budget_effective": int(budget),
        "kept_count": len(kept_order),
        "allowed_count": len(order),
        "omitted_count": len(omitted_order),
        "masked_key_count": int(masked_idx.numel()),
        "real_zero_kept_count": int(real_zero_kept_count),
        "total_post_hook_mass": allowed_mass,
        "total_post_hook_mass_exact": repr(allowed_mass),
        "all_post_hook_mass": all_mass,
        "all_post_hook_mass_exact": repr(all_mass),
        "masked_post_hook_mass": masked_mass,
        "masked_post_hook_mass_exact": repr(masked_mass),
        "filtered_post_hook_mass": kept_mass,
        "filtered_post_hook_mass_exact": repr(kept_mass),
        "remainder_post_hook_mass": remainder_mass,
        "remainder_post_hook_mass_exact": repr(remainder_mass),
        "omitted_post_hook_mass": omitted_mass,
        "omitted_post_hook_mass_exact": repr(omitted_mass),
        "total_softmax_mass": allowed_softmax,
        "total_softmax_mass_exact": repr(allowed_softmax),
        "all_softmax_mass": all_softmax,
        "masked_softmax_mass": masked_softmax,
        "filtered_softmax_mass": kept_softmax,
        "filtered_softmax_mass_exact": repr(kept_softmax),
        "remainder_softmax_mass": remainder_softmax,
        "remainder_softmax_mass_exact": repr(remainder_softmax),
        "normalized": bool(abs(allowed_mass - 1.0) <= 1e-6),
        "mass_is_normalized": bool(abs(allowed_mass - 1.0) <= 1e-6),
        "selected_key_in_top_n": selected_in_kept,
        "selected_extra_post_hook_mass": selected_extra_mass,
        "remainder_excluding_selected_extra_mass": float(remainder_mass - selected_extra_mass),
        "tolerance": tol,
        "accounting_ok": accounting_ok,
        "softmax_accounting_ok": softmax_ok,
        "masked_mass_zero": bool(abs(masked_mass) <= tol),
        "labels": {
            "mass_kind": "post_hook_pattern_mass is the attention mass that multiplies V; softmax probability totals are reported separately",
            "filtering": "kept/filtered mass is the sum over top-N allowed keys only; remainder is the sum over all omitted allowed keys; filtered + remainder = total allowed mass over the full query row (all context keys, irrespective of key-window display)",
            "masked": "masked keys are excluded from real weights and never treated as real zero weights; any nonzero masked mass (which should not occur) is reported separately as masked_post_hook_mass",
            "selected_extra": "if the selected drilldown key is outside top-N it is returned as a drilldown_extra edge; its mass remains inside remainder mass and is reported as selected_extra_post_hook_mass",
            "exact": "sums are computed in Python float64 over captured tensors; *_exact strings are Python repr floats",
        },
    }


def _head_matrices(mats: Mapping[str, torch.Tensor | None], slot: int, heads: Sequence[int], H: int, T: int) -> dict[int, dict[str, Any]]:
    required = ("scores", "mask_apply", "softmax", "pattern")
    for op in required:
        if mats.get(op) is None:
            raise _err("failed", f"capture missing tensor {op!r} for slot {slot}", status=500, reason="capture_missing_tensors", operation=op, slot=slot)
    out: dict[int, dict[str, Any]] = {}
    scores_t = mats["scores"]
    mask_t = mats["mask_apply"]
    softmax_t = mats["softmax"]
    pattern_t = mats["pattern"]
    assert scores_t is not None and mask_t is not None and softmax_t is not None and pattern_t is not None
    for h in sorted(set(int(x) for x in heads)):
        if h < 0 or h >= H:
            continue
        out[h] = {
            "scores_t": scores_t[h],
            "mask_apply_t": mask_t[h],
            "softmax_t": softmax_t[h],
            "pattern_t": pattern_t[h],
            "scores": scores_t[h].detach().cpu().tolist(),
            "masked": (~torch.isfinite(mask_t[h])).detach().cpu().tolist(),
            "softmax": softmax_t[h].detach().cpu().tolist(),
            "mass": pattern_t[h].detach().cpu().tolist(),
        }
    return out


def _cell_id(slot_id: str, head: int, query_uid: int, key_uid: int) -> str:
    return f"attn|{slot_id}|h{int(head)}|q{int(query_uid)}|k{int(key_uid)}"


def _values_for_cell(
    hm: Mapping[str, Any] | None,
    v_col: Sequence[float] | None,
    q: int,
    k: int,
    surface: str,
    dim: int,
) -> dict[str, Any]:
    """Compute one cell's status and surface value from pre-extracted head matrices."""
    if hm is None or v_col is None:
        return {
            "computed": False, "missing": True, "masked": False, "masked_bool": False,
            "allowed": None, "status": "uncomputed", "value": None, "exact": None,
            "sign": None, "is_zero": False, "score": None, "score_exact": None,
            "softmax": None, "softmax_exact": None, "post_hook_mass": None,
            "mass_exact": None, "contribution": None, "contribution_exact": None,
            "v_at_dim": None,
        }
    masked = bool(hm["masked"][q][k])
    score_raw = float(hm["scores"][q][k])
    score_val = score_raw if math.isfinite(score_raw) else None
    softmax_raw = float(hm["softmax"][q][k])
    mass_raw = float(hm["mass"][q][k])
    v_dim = float(v_col[k])
    if masked:
        softmax_val = None
        mass_val = None
        contrib_val = None
        softmax_exact = None
        mass_exact = None
        contrib_exact = None
    else:
        softmax_val = softmax_raw if math.isfinite(softmax_raw) else None
        mass_val = mass_raw if math.isfinite(mass_raw) else None
        softmax_exact = _exact(softmax_val)
        mass_exact = _exact(mass_val)
        if mass_val is not None and math.isfinite(v_dim):
            contrib_val = float(mass_val) * float(v_dim)
            contrib_exact = repr(contrib_val)
        else:
            contrib_val = None
            contrib_exact = None
    if masked:
        value = None
        exact = None
    elif surface == "score":
        value = score_val
        exact = _exact(score_val)
    elif surface == "mask":
        value = 1.0
        exact = "1.0"
    elif surface == "probability":
        value = mass_val
        exact = mass_exact
    else:
        value = contrib_val
        exact = contrib_exact
    is_zero = (not masked) and value is not None and float(value) == 0.0
    if not hm:
        status = "uncomputed"
    elif masked:
        status = "masked"
    elif is_zero:
        status = "zero"
    else:
        status = "computed"
    return {
        "computed": True,
        "missing": False,
        "masked": masked,
        "masked_bool": masked,
        "allowed": not masked,
        "status": status,
        "value": value,
        "exact": exact,
        "sign": _sign(value),
        "is_zero": bool(is_zero),
        "score": score_val,
        "score_exact": _exact(score_val),
        "softmax": softmax_val,
        "softmax_exact": softmax_exact,
        "post_hook_mass": mass_val,
        "mass_exact": mass_exact,
        "contribution": contrib_val,
        "contribution_exact": contrib_exact,
        "v_at_dim": v_dim if math.isfinite(v_dim) else None,
    }


def _mask_reasons_for(
    *,
    slot: int,
    layer: int,
    head: int,
    q: int,
    k: int,
    ctx_uids: Sequence[int],
    masks: Sequence[bool],
    block_rules: Sequence[Mapping[str, Any]],
    live_ivs: Sequence[Mapping[str, Any]],
    H: int,
    causal: bool,
    key_visible: Sequence[bool],
) -> dict[str, Any]:
    masked = bool(masks[k])
    reasons: list[str] = []
    self_exception = (k == q and not bool(key_visible[k]))
    if masked or self_exception:
        if causal and k > q:
            reasons.append("causal_future")
        if not bool(key_visible[k]) and k != q:
            reasons.append("key_hidden")
        for r in block_rules:
            try:
                if (
                    int(r.get("slot", -1)) == int(slot)
                    and int(r.get("head", -1)) == int(head)
                    and int(r.get("row_index", -1)) == int(q)
                    and int(r.get("key_index", -1)) == int(k)
                ):
                    reasons.append("user_block")
                    break
            except Exception:
                continue
        for iv in live_ivs:
            if not bool(iv.get("enabled", True)) or str(iv.get("type")) != "attn_block":
                continue
            try:
                if not Sc._iv_matches_slot_layer(iv, slot, layer) or not Sc._iv_matches_head(iv, head, H):
                    continue
                rows = Sc._iv_rows_mask(iv, ctx_uids, len(ctx_uids))
                if not bool(rows[q].item()):
                    continue
                kset = Sc._iv_keys_set(iv)
                if k in kset:
                    reasons.append("intervention_block")
                    break
            except Exception:
                continue
        if masked and not reasons:
            reasons.append("masked_at_scores_hook")
    # Stable unique order.
    seen: set[str] = set()
    uniq = []
    for code in reasons:
        if code not in seen:
            seen.add(code)
            uniq.append(code)
    return {
        "masked": masked,
        "allowed": not masked,
        "reasons": uniq,
        "self_exception": bool(self_exception),
        "causal": bool(causal),
        "key_visible": bool(key_visible[k]),
    }


def _cache_label(row: Mapping[str, Any] | None) -> str:
    if not row:
        return "no cache metadata row"
    kind = str(row.get("cache_kind") or "computed")
    ci = row.get("cache_index")
    if ci is not None:
        return f"cache column {int(ci)} ({kind})"
    return f"not cached ({kind})"


def _compact_cache_slot(
    table: Mapping[str, Any] | None,
    *,
    slot: int,
    slot_id: str,
    key_index: int,
    key_uid: int,
    kv_head: int,
    dim: int,
) -> dict[str, Any]:
    row = None
    if table:
        for r in table.get("tokens") or []:
            try:
                if int(r.get("token_index", -1)) == int(key_index):
                    row = r
                    break
            except Exception:
                continue
    ci = row.get("cache_index") if row else None
    kind = row.get("cache_kind") if row else "computed"
    label = _cache_label(row)
    return {
        "slot": int(slot),
        "slot_id": slot_id,
        "cache_version": int(table.get("cache_version", 0)) if table else 0,
        "policy": table.get("policy") if table else None,
        "key_index": int(key_index),
        "key_uid": int(key_uid),
        "kv_head": int(kv_head),
        "dim": int(dim),
        "cache_index": int(ci) if ci is not None else None,
        "kind": kind,
        "cached": bool(row.get("cached")) if row else False,
        "pending": bool(row.get("pending")) if row else False,
        "stale": bool(row.get("stale")) if row else False,
        "ghost": bool(row.get("ghost")) if row else False,
        "disabled": bool(row.get("disabled")) if row else False,
        "source_cache_slot_label": f"slot {slot} · {label}",
        "label": label,
    }


def _compute_scale(cells: Sequence[Mapping[str, Any]], *, signed: bool, delta: bool = False) -> dict[str, Any]:
    def collect(pred):
        vals: list[float] = []
        for c in cells:
            if not pred(c):
                continue
            v = c.get("delta") if delta else c.get("value")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                vals.append(float(v))
        if not vals:
            return {"min": None, "max": None, "max_abs": 0.0, "count": 0}
        return {
            "min": min(vals), "max": max(vals),
            "max_abs": max(abs(v) for v in vals),
            "count": len(vals),
        }

    active = collect(lambda c: c.get("computed") and not c.get("masked") and c.get("in_top_n"))
    full = collect(lambda c: c.get("computed") and not c.get("masked"))
    return {
        "surface": "delta_B_minus_A" if delta else "surface",
        "active": active,
        "full": full,
        "signed": bool(signed),
        "zero_baseline": 0.0,
        "max_abs": float(active["max_abs"] if active["count"] else full["max_abs"]),
        "negative_encoding": "negative values extend below each layer zero plane in blue and print with an explicit minus sign; positive values extend above in orange" if signed else "nonnegative values extend above the layer plane",
        "labels": {
            "active": "active scale: max |value| over currently visible non-masked in-top-N cells of this surface",
            "full": "full scale: max |value| over every computed non-masked cell (including filtered-out cells)",
            "zero": "zero baseline is 0.0; uncomputed cells are absent and masked cells are explicit gaps, never zero bars",
        },
    }


def _coerce_state(rec: Any) -> tuple[Sc.ScoresState, Mx.MixState]:
    sws = getattr(rec, "scores_workspace", None)
    mws = getattr(rec, "mix_workspace", None)
    scores_state = copy.deepcopy(sws.state) if sws is not None and getattr(sws, "state", None) is not None else Sc.ScoresState()
    mix_state = copy.deepcopy(mws.state) if mws is not None and getattr(mws, "state", None) is not None else Mx.MixState()
    return scores_state, mix_state


def _workspace_compact(rec: Any) -> dict[str, Any]:
    def one(ws: Any) -> dict[str, Any]:
        if ws is None:
            return {"exists": False, "active": False, "revision": 0, "rule_count": 0, "entries": [], "undo_count": 0, "redo_count": 0, "virtual_edits": None}
        try:
            summ = ws.summary()
        except Exception:
            summ = {}
        virtual = summ.get("virtual_edits") or {}
        entries = []
        for e in summ.get("entries") or []:
            entries.append({
                "id": e.get("id"), "kind": e.get("kind"), "label": e.get("label"),
                "stage": e.get("stage"), "field": e.get("field"), "anchor": e.get("anchor"),
            })
        return {
            "exists": True,
            "workspace_id": summ.get("workspace_id"),
            "mode": summ.get("mode"),
            "active": bool(summ.get("active")),
            "revision": int(summ.get("revision", 0)),
            "rule_count": int(virtual.get("rule_count", len(entries))) if isinstance(virtual, Mapping) else len(entries),
            "entries": entries,
            "undo_count": int(summ.get("undo_count", 0)),
            "redo_count": int(summ.get("redo_count", 0)),
            "virtual_edits": copy.deepcopy(virtual) if isinstance(virtual, Mapping) else None,
        }

    scores = one(getattr(rec, "scores_workspace", None))
    mix = one(getattr(rec, "mix_workspace", None))
    child_active = bool(scores["active"] or scores["rule_count"] or mix["active"] or mix["rule_count"])
    return {
        "scores": scores,
        "mix": mix,
        "child_active": child_active,
        "parent_untouched": True,
        "labels": {
            "isolation": "scores block/force rules and mix zero/isolate ablations live in isolated virtual workspaces; the live parent session, cache, interventions, weights, revisions and RNG are never mutated. Displayed values are the edited child candidate when edits are active.",
            "child": "applying an edit updates only the isolated child candidate and re-binds the graph to the new control revision/cursor; parent session revision and cache version stay unchanged",
        },
    }


def build_attention3d(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    raw_req: Mapping[str, Any],
    default_slot: int = 0,
    default_surface: str = "probability",
) -> dict[str, Any]:
    spec = _normalize_request({**dict(raw_req or {}), "slot": (raw_req or {}).get("slot", default_slot), "surface": (raw_req or {}).get("surface", default_surface)})
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope, model)
    if not plan:
        raise _err("failed", "authoritative graph plan is empty", status=500, reason="empty_graph_plan")
    slot_pos = next((i for i, p in enumerate(plan) if int(p["slot"]) == int(spec["slot"])), None)
    if slot_pos is None:
        raise _err(
            "invalid_request", f"slot {spec['slot']} is not in the authoritative graph plan",
            reason="invalid_slot", slot=int(spec["slot"]), available_slots=[int(p["slot"]) for p in plan],
        )
    primary_entry = plan[slot_pos]
    primary_slot = int(primary_entry["slot"])
    primary_slot_id = str(primary_entry["slot_id"])

    ctx = list(getattr(session, "ctx", []) or [])
    if not ctx:
        raise _err("invalid_request", "context is empty; apply a prompt before inspecting the attention graph", reason="empty_context")
    T = len(ctx)
    ctx_uids = _token_uids(ctx)
    H = int(getattr(model, "H", 0))
    Hkv = int(getattr(model, "Hkv", 1))
    dh = int(getattr(model, "dh", 0))
    hidden_d = int(getattr(model, "d", 0))
    if H <= 0 or Hkv <= 0 or dh <= 0 or H % Hkv != 0:
        raise _err("failed", "model attention geometry is invalid", status=500, reason="invalid_model_geometry")
    rep = H // Hkv
    mapping_kind = "ordinary_multi_head" if Hkv == H else ("multi_query" if Hkv == 1 else "grouped_query")

    if int(spec["head"]) >= H:
        raise _err("invalid_request", f"head {spec['head']} is outside [0, {H})", reason="head_out_of_range", head=int(spec["head"]), n_heads=H)
    if int(spec["dim"]) >= dh:
        raise _err("invalid_request", f"dim {spec['dim']} is outside [0, {dh})", reason="dim_out_of_range", dim=int(spec["dim"]), d_head=dh)
    kv_group = spec["kv_group"]
    if kv_group is not None:
        if int(kv_group) >= Hkv:
            raise _err("invalid_request", f"kv_group {kv_group} is outside [0, {Hkv})", reason="kv_group_out_of_range", kv_group=int(kv_group), n_kv_heads=Hkv)
        if int(spec["head"]) // rep != int(kv_group):
            raise _err(
                "invalid_request",
                f"head {spec['head']} belongs to kv group {int(spec['head']) // rep}, not kv_group {kv_group}",
                reason="head_not_in_kv_group", head=int(spec["head"]), head_kv_group=int(spec["head"]) // rep, kv_group=int(kv_group),
            )
    query_index = _parse_int(spec["query"], "query", default=T - 1, min_v=0, max_v=T - 1)
    key_index = _parse_int(spec["key"], "key", default=0, min_v=0, max_v=T - 1)
    assert query_index is not None and key_index is not None
    compare_slot_req = spec["compare_slot"]
    compare_entry: dict[str, Any] | None = None
    if compare_slot_req is not None:
        cpos = next((i for i, p in enumerate(plan) if int(p["slot"]) == int(compare_slot_req)), None)
        if cpos is None:
            raise _err("invalid_request", f"compare_slot {compare_slot_req} is not in the authoritative graph plan", reason="invalid_compare_slot", compare_slot=int(compare_slot_req))
        compare_entry = plan[cpos]
    compare_slot = int(compare_entry["slot"]) if compare_entry is not None else None

    active_head = int(spec["head"])

    # ---- stack axis: heads (one slot) or slots (one head) ----
    stack_specs: list[dict[str, Any]] = []
    if spec["stack"] == "heads":
        heads = [h for h in range(H) if kv_group is None or h // rep == int(kv_group)]
        for idx, h in enumerate(heads):
            stack_specs.append({
                "stack_index": idx,
                "stack_key": f"h{h}",
                "stack_kind": "head",
                "slot": primary_slot,
                "slot_id": primary_slot_id,
                "source_layer": int(primary_entry["source"]),
                "occurrence": int(primary_entry["occurrence"]),
                "head": int(h),
                "query_head": int(h),
                "kv_head": int(h // rep),
                "label": f"head {h} · KV {h // rep} · slot {primary_slot} {primary_slot_id} → L{primary_entry['source']}{' #' + str(primary_entry['occurrence'] + 1) if primary_entry['occurrence'] > 0 else ''}",
                "short_label": f"h{h}",
            })
        active_stack_index = next((i for i, s in enumerate(stack_specs) if int(s["head"]) == active_head), None)
        if active_stack_index is None:
            raise _err("invalid_request", f"head {active_head} is outside the isolated kv group filter", reason="head_not_in_kv_group", head=active_head, kv_group=kv_group)
    else:
        for idx, p in enumerate(plan):
            stack_specs.append({
                "stack_index": idx,
                "stack_key": f"slot-{p['slot']}-{p['slot_id']}",
                "stack_kind": "slot",
                "slot": int(p["slot"]),
                "slot_id": str(p["slot_id"]),
                "source_layer": int(p["source"]),
                "occurrence": int(p["occurrence"]),
                "head": active_head,
                "query_head": active_head,
                "kv_head": int(active_head // rep),
                "label": f"slot {p['slot']} · {p['slot_id']} → L{p['source']}{' #' + str(p['occurrence'] + 1) if p['occurrence'] > 0 else ''} · head {active_head}",
                "short_label": f"s{p['slot']}",
            })
        active_stack_index = next((i for i, s in enumerate(stack_specs) if int(s["slot"]) == primary_slot), None)
        if active_stack_index is None:
            raise _err("invalid_request", f"slot {primary_slot} is not in the authoritative graph plan", reason="invalid_slot", slot=primary_slot)
        active_stack_index = int(active_stack_index)

    # ---- bounded query/key window (auto selected-row window over the hard cell limit) ----
    stack_count = len(stack_specs)
    full_grid_cells = stack_count * T * T
    raw_qs, raw_qc = spec.get("query_start"), spec.get("query_count")
    raw_ks, raw_kc = spec.get("key_start"), spec.get("key_count")
    explicit_window = any(v is not None for v in (raw_qs, raw_qc, raw_ks, raw_kc))
    automatic_window = False
    window_reason: str | None = None
    if explicit_window:
        qs = 0 if raw_qs is None else int(raw_qs)
        if qs < 0 or qs >= T:
            raise _err("invalid_request", f"query_start {qs} is outside query range [0, {T})", reason="invalid_query_window", query_start=qs, query_total=T)
        qc_req = (T - qs) if raw_qc is None else int(raw_qc)
        if qc_req < 1:
            raise _err("invalid_request", "query_count must be >= 1", reason="invalid_query_window", query_count=qc_req)
        qe = min(T, qs + qc_req)
        ks = 0 if raw_ks is None else int(raw_ks)
        if ks < 0 or ks >= T:
            raise _err("invalid_request", f"key_start {ks} is outside key range [0, {T})", reason="invalid_key_window", key_start=ks, key_total=T)
        kc_req = (T - ks) if raw_kc is None else int(raw_kc)
        if kc_req < 1:
            raise _err("invalid_request", "key_count must be >= 1", reason="invalid_key_window", key_count=kc_req)
        ke = min(T, ks + kc_req)
        window_cells = stack_count * (qe - qs) * (ke - ks)
        if window_cells > MAX_CELLS:
            raise _err(
                "oversized",
                f"requested attention graph window would contain {window_cells} cells, above the {MAX_CELLS}-cell hard budget; reduce query_count/key_count or stack layers",
                status=413, reason="attention_cell_budget", cells=window_cells, max_cells=MAX_CELLS,
                context_length=T, stack_count=stack_count, query_count=qe - qs, key_count=ke - ks,
                explicit_window=True,
            )
        window_reason = "explicit_query_key_range"
        automatic_window = False
    else:
        if full_grid_cells <= MAX_CELLS:
            qs, qe, ks, ke = 0, T, 0, T
            window_cells = full_grid_cells
            window_reason = None
        else:
            automatic_window = True
            window_reason = "grid_over_limit_auto_row_window"
            qs = int(query_index)
            qe = qs + 1
            if stack_count * (qe - qs) * T <= MAX_CELLS:
                ks, ke = 0, T
            else:
                per_row = max(1, stack_count * (qe - qs))
                max_keys = max(1, MAX_CELLS // per_row)
                kc = min(T, max_keys)
                ks = max(0, min(T - kc, int(key_index) - kc // 2))
                ke = ks + kc
            window_cells = stack_count * (qe - qs) * (ke - ks)
            if window_cells > MAX_CELLS:
                raise _err(
                    "oversized",
                    f"even a selected-row attention window needs {window_cells} cells, above the {MAX_CELLS}-cell hard budget; reduce stack layers or inspect fewer keys",
                    status=413, reason="attention_cell_budget", cells=window_cells, max_cells=MAX_CELLS,
                    context_length=T, stack_count=stack_count, query_count=qe - qs, key_count=ke - ks,
                    automatic_window=True,
                )
    coverage = {
        "windowed": bool(not (qs == 0 and qe == T and ks == 0 and ke == T)),
        "complete": bool(qs == 0 and qe == T and ks == 0 and ke == T),
        "automatic": bool(automatic_window),
        "explicit": bool(explicit_window),
        "reason": window_reason,
        "query_start": int(qs), "query_end": int(qe),
        "query_count": int(qe - qs), "query_total": int(T),
        "key_start": int(ks), "key_end": int(ke),
        "key_count": int(ke - ks), "key_total": int(T),
        "grid": {
            "stack_layers": int(stack_count),
            "full_cells": int(full_grid_cells),
            "window_cells": int(window_cells),
            "max_cells": int(MAX_CELLS),
            "hard_cell_limit": int(MAX_CELLS),
            "within_limit": bool(window_cells <= MAX_CELLS),
        },
        "selected_query_in_window": bool(qs <= query_index < qe),
        "selected_key_in_window": bool(ks <= key_index < ke),
        "labels": {
            "coverage": "cells cover only the explicit query/key window or the automatic selected-row window when the full grid would exceed the hard cell budget; axes keep full token identity and coverage fields state totals/window bounds",
            "mass": "filtered/remainder mass accounting for the selected query row always uses all context keys (full row), not just keys visible in a narrowed key window",
            "hard_limit": f"the {MAX_CELLS}-cell hard limit is enforced on every request; oversized explicit windows are rejected with a structured 413",
        },
    }

    # ---- recorded-cursor gating per slot ----
    pass_ctx = _pass_context(session, ctx, ctx_uids)
    gate_by_slot: dict[int, dict[str, Any]] = {}

    def gate_for(slot_num: int) -> dict[str, Any]:
        if slot_num not in gate_by_slot:
            gate_by_slot[slot_num] = _slot_event_gate(history, slot_num, ctx_uids, budgets, pass_ctx)
        return gate_by_slot[slot_num]

    for p in plan:
        gate_for(int(p["slot"]))
    if compare_slot is not None:
        gate_for(compare_slot)
    primary_gate = gate_for(primary_slot)
    compare_gate = gate_for(compare_slot) if compare_slot is not None else None

    # ---- states & workspace resolution (reused ScoresEngine / MixEngine) ----
    scores_state, mix_state = _coerce_state(rec)
    scores_eng = Sc.ScoresEngine(session, model, tok)
    mix_eng = Mx.MixEngine(session, model, tok)
    slots_table = scores_eng.slots()
    s_tokens, key_vis, vis_src = scores_eng._token_rows(scores_state)
    score_extra, score_rule_meta, score_warnings = scores_eng._candidate_extra_ivs(scores_state, s_tokens, slots_table)
    knobs = dict(getattr(model, "knobs", {}) or {})
    if scores_state.causal is not None:
        if "causal" not in knobs and "causal" not in getattr(model, "default_knobs", {}):
            raise _err("unsupported_model_policy", "model does not expose a causal mask knob", reason="unsupported_model_policy", knob="causal")
        knobs["causal"] = bool(scores_state.causal)
    mix_tokens = mix_eng._token_rows()
    mix_resolved, mix_warnings = mix_eng._resolve_rules(mix_state.rules, mix_tokens, slots_table)
    isolate_slots = {
        int(rr["rule"].get("slot", -1))
        for rr in mix_resolved
        if rr.get("active") and str(rr["rule"].get("kind")) == "isolate"
    }

    # Deterministic computed flags per stack entry.
    for s in stack_specs:
        g = gate_for(int(s["slot"]))
        s["computed"] = bool(g["computed"])
        s["missing_reason"] = g["reason"]
        s["recorded_events"] = {op: int(ev["event_index"]) for op, ev in g["events"].items()}
        s["z_recorded"] = bool(g["z_recorded"])
        s["missing_ops"] = list(g["missing_ops"])
    selected_spec = stack_specs[active_stack_index]
    selected_spec["_selected"] = True

    workspace_edit_state = _workspace_compact(rec)
    session_edit_active = bool((not scores_state.is_empty()) or (not mix_state.is_empty()))
    edit_active = bool(session_edit_active or workspace_edit_state["child_active"])

    # Slots needed for the displayed stack + compare + isolate hooks; only slots gated computed.
    needed_capture_slots: set[int] = set()
    if primary_gate["computed"]:
        needed_capture_slots.add(primary_slot)
    for s in stack_specs:
        if s["computed"]:
            needed_capture_slots.add(int(s["slot"]))
    if compare_gate is not None and compare_gate["computed"]:
        assert compare_slot is not None
        needed_capture_slots.add(compare_slot)
    for islot in isolate_slots:
        if gate_for(islot)["computed"]:
            needed_capture_slots.add(islot)

    # Latest already-recorded boundary needed by the requested slots (including compare/partial slots).
    wanted_events: dict[int, tuple[str, int]] = {}
    if needed_capture_slots:
        for slot_num in sorted(needed_capture_slots):
            g = gate_for(int(slot_num))
            if not g["computed"]:
                continue
            ops = list(("q", "k", "v", "scores", "mask_apply", "softmax", "pattern"))
            if int(slot_num) == int(selected_spec["slot"]) and bool(g.get("z_recorded")):
                ops += ["value_mix", "z"]
            for op in ops:
                ev_info = g["events"].get(op) if op in REQUIRED_OPS else (g.get("optional_events") or {}).get(op)
                if ev_info is None:
                    if op in OPTIONAL_Z_OPS:
                        continue
                    raise _err("failed", f"recorded gate is missing event metadata for {op} slot {slot_num}", status=500, reason="capture_missing_events")
                ev_idx = int(ev_info["event_index"])
                ev_hist = history.event_at(ev_idx)
                if ev_hist is None:
                    raise _err(
                        "evicted", f"recorded event {ev_idx} ({op} slot {slot_num}) has been evicted from the bounded index",
                        status=409, reason="checkpoint_evicted", event_index=ev_idx,
                        replay_floor=int(history.replay_floor()),
                    )
                if not Sl.event_is_tensor(ev_hist):
                    raise _err("failed", f"recorded event {ev_idx} is not a tensor boundary", status=500, reason="capture_not_tensor", event_index=ev_idx)
                Sl.validate_event_budget(ev_hist, budgets)
                prev = wanted_events.get(ev_idx)
                if prev is not None and prev != (op, int(slot_num)):
                    raise _err("failed", f"recorded event {ev_idx} maps to both {prev} and {(op, int(slot_num))}", status=500, reason="capture_event_collision")
                wanted_events[ev_idx] = (op, int(slot_num))

    parent_mats_by_slot: dict[int, dict[str, torch.Tensor | None]] = {}
    forecast_mats_by_slot: dict[int, dict[str, torch.Tensor | None]] = {}
    recorded_replay_info: dict[str, Any] = {
        "mode": "none", "provenance": "recorded_pass_replay", "reason": "no_computed_slots_at_cursor",
        "events_executed": 0, "later_ops_executed": False, "stops_at_latest_needed_recorded_boundary": True,
    }
    replay_info: dict[str, Any] = dict(recorded_replay_info)
    capture_boundary: int | None = None
    provenance = "recorded_pass_replay"
    forecast_active = False
    mix_applied: list[dict[str, Any]] = []
    checkpoint_id: str | None = None
    if needed_capture_slots and wanted_events:
        cp, capture_boundary, earliest = _checkpoint_for_replay(history, wanted_events, model, tok, budgets)
        checkpoint_id = str(cp.id)
        parent_captured, parent_replay = _replay_parent_capture(
            cp=cp, model=model, tok=tok, history=history,
            wanted_events=wanted_events, boundary=capture_boundary, budgets=budgets,
        )
        parent_mats_by_slot = _mats_from_captured(
            parent_captured, wanted_events, needed_capture_slots, H, Hkv, T, dh,
            gate_by_slot=gate_by_slot, cache_snapshot=cp.snapshot.get("cache"),
        )
        recorded_replay_info = {
            **parent_replay,
            "events_requested": len(wanted_events),
            "events_captured": len(parent_captured),
        }
        if edit_active:
            forecast_active = True
            provenance = "intervention_forecast"
            edit_ctx: dict[str, Any] = {"tensors": {}}
            mix_hook, mix_applied = mix_eng._make_edit_hook(mix_resolved, edit_ctx)

            def forecast_value_edit(info: Mapping[str, Any], tensor: torch.Tensor):
                t = tensor
                if mix_hook is not None:
                    res = mix_hook(info, tensor)
                    if isinstance(res, tuple) and len(res) == 2:
                        res = res[0]
                    elif res is not None:
                        t = res
                if str(info.get("timing") or "") == "after":
                    op = str(info.get("operation") or "")
                    if op in ("pattern", "v"):
                        edit_ctx.setdefault("tensors", {})[(op, int(info.get("slot", -1)))] = t.detach().to("cpu")
                return t

            live_hidden_vis = [not bool(t.get("hidden", False)) for t in ctx]
            visibility_override_needed = len(key_vis) != len(live_hidden_vis) or any(
                bool(key_vis[i]) != bool(live_hidden_vis[i]) for i in range(min(len(key_vis), len(live_hidden_vis)))
            )
            forecast_captured, forecast_replay = _replay_forecast_capture(
                cp=cp, model=model, tok=tok, history=history,
                wanted_events=wanted_events, boundary=capture_boundary, budgets=budgets,
                knobs_override=knobs, extra_ivs=score_extra, key_vis=key_vis,
                value_edit=forecast_value_edit, visibility_override_needed=bool(visibility_override_needed),
            )
            forecast_mats_by_slot = _mats_from_captured(
                forecast_captured, wanted_events, needed_capture_slots, H, Hkv, T, dh,
                gate_by_slot=gate_by_slot, cache_snapshot=cp.snapshot.get("cache"),
            )
            replay_info = {
                **forecast_replay,
                "events_requested": len(wanted_events),
                "events_captured": len(forecast_captured),
            }
        else:
            replay_info = dict(recorded_replay_info)

    mats_by_slot = forecast_mats_by_slot if forecast_active else parent_mats_by_slot
    knobs_eff = dict(knobs)
    causal = bool(knobs_eff.get("causal", True))
    key_visible = [bool(x) for x in key_vis]
    tokens = _token_records(session, tok, ctx, spec["axis_mode"])

    def _heads_for_mats(mats_dict: Mapping[int, Mapping[str, torch.Tensor | None]]) -> dict[int, dict[int, dict[str, Any]]]:
        result: dict[int, dict[int, dict[str, Any]]] = {}
        for s_num in sorted(mats_dict.keys()):
            s_int = int(s_num)
            if spec["stack"] == "heads":
                heads_needed = [int(x["head"]) for x in stack_specs]
            else:
                heads_needed = [active_head]
            if compare_slot is not None and s_int == int(compare_slot):
                if spec["stack"] == "heads":
                    heads_needed.extend([int(x["head"]) for x in stack_specs])
                else:
                    heads_needed.append(active_head)
            result[s_int] = _head_matrices(mats_dict[s_int], s_int, heads_needed, H, T)
        return result

    head_mats_by_slot = _heads_for_mats(mats_by_slot)
    parent_head_mats_by_slot = _heads_for_mats(parent_mats_by_slot) if forecast_active else {}
    pass_modes_by_slot = {
        int(slot_num): (gate_by_slot.get(int(slot_num)) or {}).get("pass_mode")
        for slot_num in sorted(needed_capture_slots)
    }
    cached_pass_slots = [int(sl) for sl, mode in pass_modes_by_slot.items() if mode == "cached"]
    cached_prefix_cols_by_slot = {
        int(sl): len((gate_by_slot.get(int(sl)) or {}).get("cache_ctx_indices") or [])
        for sl, mode in pass_modes_by_slot.items() if mode == "cached"
    }
    cached_replay_meta = {
        "pass_modes_by_slot": pass_modes_by_slot,
        "cached_pass_slots": cached_pass_slots,
        "cached_prefix_columns_by_slot": cached_prefix_cols_by_slot,
        "cached_inputs_used": bool(cached_pass_slots),
        "checkpoint_cache_snapshot_used": True,
    }
    recorded_replay_info.update(copy.deepcopy(cached_replay_meta))
    if forecast_active:
        replay_info.update(copy.deepcopy(cached_replay_meta))

    # Cache metadata tables per relevant slot (used for source cache slot display).
    qkv_eng = Qkv.QkvEngine(session, model, tok)
    cache_tables: dict[int, dict[str, Any] | None] = {}

    def cache_table_for(slot_num: int) -> dict[str, Any] | None:
        if slot_num not in cache_tables:
            try:
                cache_tables[slot_num] = qkv_eng._cache_table(int(slot_num))
            except Exception:
                cache_tables[slot_num] = None
        return cache_tables[slot_num]

    block_rules = [r for r in score_rule_meta if str(r.get("kind")) == "block"]
    live_ivs = [copy.deepcopy(dict(iv)) for iv in list(getattr(session, "interventions", []) or [])]

    # ---- top-N ranking per stack layer and needed query rows (allowed keys only, full row) ----
    rows_needed = sorted(set(range(int(qs), int(qe))) | {int(query_index)})
    top_info: dict[tuple[int, int], dict[str, Any]] = {}
    for s in stack_specs:
        if not s["computed"]:
            continue
        slot_mats_top = mats_by_slot.get(int(s["slot"]))
        if slot_mats_top is None:
            continue
        qset_top = slot_mats_top.get("_query_indices") or set(range(T))
        hm = head_mats_by_slot[int(s["slot"])][int(s["head"])]
        for q in rows_needed:
            if q not in qset_top:
                continue
            masked_row = hm["masked"][q]
            mass_row = hm["mass"][q]
            softmax_row = hm["softmax"][q]
            allowed_keys = [k for k in range(T) if not masked_row[k]]
            order = sorted(allowed_keys, key=lambda k: (-float(mass_row[k]), -float(softmax_row[k]), k))
            budget = int(spec["top_n"]) if int(spec["top_n"]) > 0 else len(order)
            budget = min(budget, len(order))
            kept = set(order[:budget])
            top_info[(int(s["stack_index"]), q)] = {
                "rank": {k: i + 1 for i, k in enumerate(order)},
                "order": order,
                "kept": kept,
                "kept_order": order[:budget],
                "allowed_count": len(order),
                "budget": budget,
            }

    compare_active = compare_entry is not None
    compare_stack_head = active_head if spec["stack"] == "slots" else None

    def compare_hm_for(spec_s: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[float] | None, set[int] | None]:
        if not compare_active or compare_slot is None or compare_gate is None or not compare_gate["computed"]:
            return None, None, None
        cslot = int(compare_slot)
        if cslot not in head_mats_by_slot:
            return None, None, None
        ch = int(compare_stack_head) if spec["stack"] == "slots" else int(spec_s["head"])
        hm = head_mats_by_slot[cslot].get(ch)
        if hm is None:
            return None, None, None
        mats = mats_by_slot.get(cslot)
        if mats is None or mats.get("v") is None:
            return None, None, None
        ckv = ch // rep
        v_t = mats["v"]
        assert v_t is not None
        v_col = v_t[:, ckv, int(spec["dim"])].detach().cpu().tolist()
        return hm, v_col, set(mats.get("_query_indices") or set(range(T)))

    # ---- build cells ----
    cells: list[dict[str, Any]] = []
    cells_by_id: dict[str, dict[str, Any]] = {}
    counts = {"total_cells": 0, "computed_cells": 0, "masked_cells": 0, "zero_cells": 0, "uncomputed_cells": 0, "in_top_n_cells": 0}
    query_uid = int(ctx_uids[query_index])
    key_uid = int(ctx_uids[key_index])

    for s in stack_specs:
        stack_index = int(s["stack_index"])
        hm = head_mats_by_slot[int(s["slot"])][int(s["head"])] if s["computed"] else None
        v_col: list[float] | None = None
        if s["computed"]:
            mats = mats_by_slot[int(s["slot"])]
            v_t = mats.get("v")
            if v_t is not None:
                v_col = v_t[:, int(s["kv_head"]), int(spec["dim"])].detach().cpu().tolist()
        cmp_hm, cmp_v_col, cmp_qset = compare_hm_for(s)
        slot_mats_cells = mats_by_slot.get(int(s["slot"])) if s["computed"] else None
        qset_cells = (slot_mats_cells.get("_query_indices") or set(range(T))) if slot_mats_cells is not None else set()
        p_hm = parent_head_mats_by_slot.get(int(s["slot"]), {}).get(int(s["head"])) if forecast_active else None
        p_qset = None
        if forecast_active:
            p_mats_slot = parent_mats_by_slot.get(int(s["slot"]))
            p_qset = (p_mats_slot.get("_query_indices") or set(range(T))) if p_mats_slot is not None else set()
        p_v_col: list[float] | None = None
        if forecast_active and p_hm is not None:
            pmats = parent_mats_by_slot.get(int(s["slot"]))
            if pmats is not None and pmats.get("v") is not None:
                p_v_col = pmats["v"][:, int(s["kv_head"]), int(spec["dim"])].detach().cpu().tolist()
        for q in range(int(qs), int(qe)):
            ti = top_info.get((stack_index, q))
            q_allowed = bool(s["computed"]) and q in qset_cells
            hm_cell = hm if q_allowed else None
            v_col_cell = v_col if q_allowed else None
            p_allowed_q = bool(forecast_active and p_hm is not None and p_qset is not None and q in p_qset)
            p_hm_cell = p_hm if p_allowed_q else None
            for k in range(int(ks), int(ke)):
                vals = _values_for_cell(hm_cell, v_col_cell, q, k, spec["surface"], int(spec["dim"]))
                cid = _cell_id(str(s["slot_id"]), int(s["head"]), int(ctx_uids[q]), int(ctx_uids[k]))
                cell: dict[str, Any] = {
                    "id": cid,
                    "stack_index": stack_index,
                    "stack_key": s["stack_key"],
                    "stack_kind": s["stack_kind"],
                    "slot": int(s["slot"]),
                    "slot_id": str(s["slot_id"]),
                    "source_layer": int(s["source_layer"]),
                    "occurrence": int(s["occurrence"]),
                    "head": int(s["head"]),
                    "query_head": int(s["query_head"]),
                    "kv_head": int(s["kv_head"]),
                    "query_index": q,
                    "query_uid": int(ctx_uids[q]),
                    "key_index": k,
                    "key_uid": int(ctx_uids[k]),
                    "query_text": tokens[q].get("text"),
                    "key_text": tokens[k].get("text"),
                    "query_axis_label": tokens[q].get("axis_label"),
                    "key_axis_label": tokens[k].get("axis_label"),
                    "surface": spec["surface"],
                    "computed": bool(vals["computed"]),
                    "missing": bool(vals["missing"]),
                    "masked": bool(vals["masked"]),
                    "mask_allowed": vals["allowed"],
                    "missing_reason": (
                        s["missing_reason"] if not s["computed"]
                        else ("token_not_in_recorded_pass" if not q_allowed else ("capture_missing" if not vals["computed"] else None))
                    ),
                    "status": vals["status"],
                    "value": vals["value"],
                    "exact": vals["exact"],
                    "sign": vals["sign"],
                    "is_zero": bool(vals["is_zero"]),
                    "score": vals["score"],
                    "score_exact": vals["score_exact"],
                    "softmax": vals["softmax"],
                    "softmax_exact": vals["softmax_exact"],
                    "post_hook_mass": vals["post_hook_mass"],
                    "mass_exact": vals["mass_exact"],
                    "contribution": vals["contribution"],
                    "contribution_exact": vals["contribution_exact"],
                    "mask_reasons": [],
                    "self_exception": False,
                    "in_top_n": False,
                    "top_n_rank": None,
                    "filtered_out": False,
                    "derived": bool(spec["surface"] in ("contribution",) or (spec["surface"] == "probability")),
                    "provenance": provenance,
                }
                if vals["computed"] and hm is not None and q_allowed:
                    mr = _mask_reasons_for(
                        slot=int(s["slot"]), layer=int(s["source_layer"]), head=int(s["head"]),
                        q=q, k=k, ctx_uids=ctx_uids, masks=hm["masked"][q],
                        block_rules=block_rules, live_ivs=live_ivs, H=H,
                        causal=causal, key_visible=key_visible,
                    )
                    cell["mask_reasons"] = list(mr["reasons"])
                    cell["self_exception"] = bool(mr["self_exception"])
                    if not mr["masked"] and ti is not None:
                        cell["in_top_n"] = k in ti["kept"]
                        cell["top_n_rank"] = ti["rank"].get(k)
                        cell["filtered_out"] = bool(not cell["in_top_n"])
                if compare_active:
                    if compare_gate is not None and not compare_gate["computed"]:
                        cell.update({
                            "compare_computed": False, "compare_masked": False, "compare_status": "uncomputed",
                            "compare_value": None, "compare_exact": None,
                            "delta": None, "delta_exact": None, "changed": None,
                        })
                    else:
                        cmp_q_ok = bool(cmp_hm is not None and cmp_qset is not None and q in cmp_qset)
                        cvals = _values_for_cell(cmp_hm if cmp_q_ok else None, cmp_v_col if cmp_q_ok else None, q, k, spec["surface"], int(spec["dim"]))
                        cell.update({
                            "compare_computed": bool(cvals["computed"]),
                            "compare_masked": bool(cvals["masked"]),
                            "compare_status": cvals["status"] if cvals["computed"] else "uncomputed",
                            "compare_value": cvals["value"],
                            "compare_exact": cvals["exact"],
                        })
                        if (
                            cell["computed"] and not cell["masked"] and cvals["computed"] and not cvals["masked"]
                            and isinstance(cell["value"], (int, float)) and isinstance(cvals["value"], (int, float))
                            and math.isfinite(float(cell["value"])) and math.isfinite(float(cvals["value"]))
                        ):
                            dval = float(cvals["value"]) - float(cell["value"])
                            cell["delta"] = dval
                            cell["delta_exact"] = repr(dval)
                            cell["changed"] = bool(dval != 0.0)
                        else:
                            cell["delta"] = None
                            cell["delta_exact"] = None
                            cell["changed"] = None
                if forecast_active:
                    pvals = _values_for_cell(p_hm_cell, p_v_col if p_allowed_q else None, q, k, spec["surface"], int(spec["dim"]))
                    cell.update({
                        "recorded_value": pvals["value"],
                        "recorded_exact": pvals["exact"],
                        "recorded_sign": pvals["sign"],
                        "recorded_status": pvals["status"],
                        "recorded_masked": bool(pvals["masked"]),
                        "recorded_computed": bool(pvals["computed"]),
                        "recorded_is_zero": bool(pvals["is_zero"]),
                    })
                    if (
                        cell["computed"] and not cell["masked"] and pvals["computed"] and not pvals["masked"]
                        and isinstance(cell["value"], (int, float)) and isinstance(pvals["value"], (int, float))
                        and math.isfinite(float(cell["value"])) and math.isfinite(float(pvals["value"]))
                    ):
                        fd = float(cell["value"]) - float(pvals["value"])
                        cell["delta_from_recorded"] = fd
                        cell["delta_from_recorded_exact"] = repr(fd)
                        cell["changed_from_recorded"] = bool(fd != 0.0)
                    else:
                        cell["delta_from_recorded"] = None
                        cell["delta_from_recorded_exact"] = None
                        cell["changed_from_recorded"] = None
                cells.append(cell)
                cells_by_id[cid] = cell
                counts["total_cells"] += 1
                if not cell["computed"]:
                    counts["uncomputed_cells"] += 1
                else:
                    counts["computed_cells"] += 1
                    if cell["masked"]:
                        counts["masked_cells"] += 1
                    if cell["is_zero"]:
                        counts["zero_cells"] += 1
                    if cell["in_top_n"]:
                        counts["in_top_n_cells"] += 1

    # ---- selected query row mass accounting (full row, sparse top-N + remainder) ----
    spec_sel = selected_spec
    sel_mass_mats = mats_by_slot.get(int(spec_sel["slot"])) if spec_sel["computed"] else None
    sel_mass_query_ok = bool(sel_mass_mats is not None and int(query_index) in (sel_mass_mats.get("_query_indices") or set(range(T))))
    if not spec_sel["computed"] or sel_mass_mats is None or not sel_mass_query_ok:
        mass = {
            "computed": False,
            "slot": int(spec_sel["slot"]), "slot_id": str(spec_sel["slot_id"]),
            "head": int(spec_sel["head"]), "kv_head": int(spec_sel["kv_head"]),
            "query_index": int(query_index), "query_uid": int(query_uid),
            "query_text": tokens[query_index].get("text"),
            "missing_reason": ("token_not_in_recorded_pass" if spec_sel["computed"] and not sel_mass_query_ok else spec_sel["missing_reason"]),
            "top_n_budget": int(spec["top_n"]),
            "total_post_hook_mass": None, "filtered_post_hook_mass": None,
            "remainder_post_hook_mass": None, "masked_post_hook_mass": None,
            "total_softmax_mass": None, "filtered_softmax_mass": None,
            "remainder_softmax_mass": None, "masked_softmax_mass": None,
            "kept_count": 0, "allowed_count": 0, "omitted_count": 0, "masked_key_count": 0,
            "accounting_ok": True, "softmax_accounting_ok": True, "normalized": None,
            "provenance": provenance,
            "labels": {"missing": "selected slot is uncomputed at the paused cursor; no mass is inferred"},
        }
    else:
        sel_hm_mass = head_mats_by_slot[int(spec_sel["slot"])][int(spec_sel["head"])]
        mass = _mass_block_from_hm(
            sel_hm_mass, spec_sel=spec_sel, query_index=int(query_index), key_index=int(key_index),
            tokens=tokens, top_n=int(spec["top_n"]), T=T, query_uid=int(query_uid),
        )
        mass.update({
            "key_window": {"start": int(ks), "end": int(ke), "count": int(ke - ks), "total": int(T)},
            "provenance": provenance,
            "coverage_note": "filtered/remainder mass is accounted over the full query row across all context keys (full row); key-window display does not truncate mass",
        })
        if forecast_active:
            p_mats_sel_mass = parent_mats_by_slot.get(int(spec_sel["slot"]))
            p_query_ok_mass = bool(p_mats_sel_mass is not None and int(query_index) in (p_mats_sel_mass.get("_query_indices") or set(range(T))))
            p_hm_sel = parent_head_mats_by_slot.get(int(spec_sel["slot"]), {}).get(int(spec_sel["head"])) if p_query_ok_mass else None
            if p_hm_sel is not None:
                p_mass = _mass_block_from_hm(
                    p_hm_sel, spec_sel=spec_sel, query_index=int(query_index), key_index=int(key_index),
                    tokens=tokens, top_n=int(spec["top_n"]), T=T, query_uid=int(query_uid),
                )
                mass["recorded_baseline"] = {
                    "provenance": "recorded_pass_replay",
                    "total_post_hook_mass": p_mass["total_post_hook_mass"],
                    "filtered_post_hook_mass": p_mass["filtered_post_hook_mass"],
                    "remainder_post_hook_mass": p_mass["remainder_post_hook_mass"],
                    "masked_post_hook_mass": p_mass["masked_post_hook_mass"],
                    "total_softmax_mass": p_mass["total_softmax_mass"],
                    "kept_count": p_mass["kept_count"],
                    "allowed_count": p_mass["allowed_count"],
                    "accounting_ok": p_mass["accounting_ok"],
                    "softmax_accounting_ok": p_mass["softmax_accounting_ok"],
                }
            else:
                mass["recorded_baseline"] = None

    scale = _compute_scale(cells, signed=bool(_SURFACE_META[spec["surface"]]["signed"]))
    scale["surface"] = spec["surface"]

    # ---- sparse edges for selected query row + active stack layer (full row top-N + drilldown extra) ----
    edges: list[dict[str, Any]] = []
    selected_cell_id = _cell_id(str(spec_sel["slot_id"]), int(spec_sel["head"]), int(query_uid), int(key_uid))
    sel_edge_slot_mats = mats_by_slot.get(int(spec_sel["slot"])) if spec_sel["computed"] else None
    sel_edge_query_ok = bool(sel_edge_slot_mats is not None and int(query_index) in (sel_edge_slot_mats.get("_query_indices") or set(range(T))))
    if spec_sel["computed"] and int(spec_sel["slot"]) in head_mats_by_slot and sel_edge_query_ok:
        ti = top_info[(int(spec_sel["stack_index"]), int(query_index))]
        kept_order = list(ti["kept_order"])
        edge_keys = list(kept_order)
        sel_edge_hm = head_mats_by_slot[int(spec_sel["slot"])][int(spec_sel["head"])]
        sel_edge_mats = mats_by_slot.get(int(spec_sel["slot"]))
        sel_edge_v_col = None
        if sel_edge_mats is not None and sel_edge_mats.get("v") is not None:
            sel_edge_v_col = sel_edge_mats["v"][:, int(spec_sel["kv_head"]), int(spec["dim"])].detach().cpu().tolist()
        if key_index not in ti["kept"] and not bool(sel_edge_hm["masked"][query_index][key_index]):
            edge_keys.append(int(key_index))
        cmp_edge_hm, cmp_edge_v_col, cmp_edge_qset = compare_hm_for(spec_sel)
        p_edge_hm = parent_head_mats_by_slot.get(int(spec_sel["slot"]), {}).get(int(spec_sel["head"])) if forecast_active else None
        p_edge_v_col = None
        if p_edge_hm is not None:
            p_edge_mats = parent_mats_by_slot.get(int(spec_sel["slot"]))
            if p_edge_mats is not None and p_edge_mats.get("v") is not None:
                p_edge_v_col = p_edge_mats["v"][:, int(spec_sel["kv_head"]), int(spec["dim"])].detach().cpu().tolist()
        table = cache_table_for(int(spec_sel["slot"]))
        for k in edge_keys:
            evals = _values_for_cell(sel_edge_hm, sel_edge_v_col, int(query_index), int(k), spec["surface"], int(spec["dim"]))
            if not evals.get("computed") or evals.get("masked"):
                continue
            cache_slot = _compact_cache_slot(
                table, slot=int(spec_sel["slot"]), slot_id=str(spec_sel["slot_id"]),
                key_index=int(k), key_uid=int(ctx_uids[k]), kv_head=int(spec_sel["kv_head"]), dim=int(spec["dim"]),
            )
            edge = {
                "id": selected_cell_id if int(k) == int(key_index) else _cell_id(str(spec_sel["slot_id"]), int(spec_sel["head"]), int(query_uid), int(ctx_uids[k])),
                "cell_id": selected_cell_id if int(k) == int(key_index) else _cell_id(str(spec_sel["slot_id"]), int(spec_sel["head"]), int(query_uid), int(ctx_uids[k])),
                "stack_index": int(spec_sel["stack_index"]),
                "stack_key": spec_sel["stack_key"],
                "slot": int(spec_sel["slot"]), "slot_id": str(spec_sel["slot_id"]),
                "source_layer": int(spec_sel["source_layer"]), "occurrence": int(spec_sel["occurrence"]),
                "head": int(spec_sel["head"]), "query_head": int(spec_sel["head"]), "kv_head": int(spec_sel["kv_head"]),
                "query_index": int(query_index), "query_uid": int(query_uid),
                "query_text": tokens[query_index].get("text"),
                "key_index": int(k), "key_uid": int(ctx_uids[k]), "key_text": tokens[k].get("text"),
                "query_axis_label": tokens[query_index].get("axis_label"),
                "key_axis_label": tokens[k].get("axis_label"),
                "surface": spec["surface"],
                "provenance": provenance,
                "status": evals["status"], "computed": True, "masked": False, "missing": False,
                "is_zero": bool(evals["is_zero"]),
                "value": evals["value"], "exact": evals["exact"], "sign": evals["sign"],
                "score": evals["score"], "score_exact": evals["score_exact"],
                "softmax": evals["softmax"], "softmax_exact": evals["softmax_exact"],
                "post_hook_mass": evals["post_hook_mass"], "mass_exact": evals["mass_exact"],
                "contribution": evals["contribution"], "contribution_exact": evals["contribution_exact"],
                "mask_allowed": True,
                "top_n_rank": ti["rank"].get(k),
                "in_top_n": bool(k in ti["kept"]),
                "drilldown_extra": bool(k not in ti["kept"]),
                "selected": bool(k == key_index),
                "in_key_window": bool(int(ks) <= int(k) < int(ke)),
                "source_cache_slot": cache_slot,
                "source_cache_slot_label": cache_slot["source_cache_slot_label"],
                "compare": None,
            }
            if forecast_active:
                pvals_e = _values_for_cell(p_edge_hm, p_edge_v_col, int(query_index), int(k), spec["surface"], int(spec["dim"]))
                edge.update({
                    "recorded_value": pvals_e["value"], "recorded_exact": pvals_e["exact"],
                    "recorded_status": pvals_e["status"], "recorded_masked": bool(pvals_e["masked"]),
                })
                if (
                    not evals["masked"] and pvals_e["computed"] and not pvals_e["masked"]
                    and isinstance(evals["value"], (int, float)) and isinstance(pvals_e["value"], (int, float))
                    and math.isfinite(float(evals["value"])) and math.isfinite(float(pvals_e["value"]))
                ):
                    fd_e = float(evals["value"]) - float(pvals_e["value"])
                    edge["delta_from_recorded"] = fd_e
                    edge["delta_from_recorded_exact"] = repr(fd_e)
                else:
                    edge["delta_from_recorded"] = None
                    edge["delta_from_recorded_exact"] = None
            if compare_active:
                if compare_gate is not None and not compare_gate["computed"]:
                    edge.update({
                        "compare_computed": False, "compare_masked": False, "compare_status": "uncomputed",
                        "compare_value": None, "compare_exact": None,
                        "delta": None, "delta_exact": None, "changed": None,
                    })
                else:
                    cmp_e_q_ok = bool(cmp_edge_hm is not None and cmp_edge_qset is not None and int(query_index) in cmp_edge_qset)
                    cvals_e = _values_for_cell(cmp_edge_hm if cmp_e_q_ok else None, cmp_edge_v_col if cmp_e_q_ok else None, int(query_index), int(k), spec["surface"], int(spec["dim"]))
                    edge.update({
                        "compare_computed": bool(cvals_e["computed"]), "compare_masked": bool(cvals_e["masked"]),
                        "compare_status": cvals_e["status"], "compare_value": cvals_e["value"], "compare_exact": cvals_e["exact"],
                    })
                    if (
                        cvals_e["computed"] and not cvals_e["masked"]
                        and isinstance(evals["value"], (int, float)) and isinstance(cvals_e["value"], (int, float))
                        and math.isfinite(float(evals["value"])) and math.isfinite(float(cvals_e["value"]))
                    ):
                        dval_e = float(cvals_e["value"]) - float(evals["value"])
                        edge["delta"] = dval_e
                        edge["delta_exact"] = repr(dval_e)
                        edge["changed"] = bool(dval_e != 0.0)
                    else:
                        edge["delta"] = None
                        edge["delta_exact"] = None
                        edge["changed"] = None
            edges.append(edge)

    # ---- layer comparison summary ----
    compare_out: dict[str, Any] | None = None
    if compare_active:
        assert compare_entry is not None and compare_slot is not None
        c_gate = compare_gate or gate_for(compare_slot)
        paired = changed = unavailable = 0
        deltas: list[float] = []
        active_deltas: list[float] = []
        for c in cells:
            if c.get("compare_computed") and c.get("compare_computed") is not None:
                if c.get("delta") is not None:
                    paired += 1
                    if c.get("changed"):
                        changed += 1
                    deltas.append(float(c["delta"]))
                    if c.get("in_top_n"):
                        active_deltas.append(float(c["delta"]))
                else:
                    unavailable += 1
        compare_scale = {
            "active": {
                "min": min(active_deltas) if active_deltas else None,
                "max": max(active_deltas) if active_deltas else None,
                "max_abs": max((abs(x) for x in active_deltas), default=0.0),
                "count": len(active_deltas),
            },
            "full": {
                "min": min(deltas) if deltas else None,
                "max": max(deltas) if deltas else None,
                "max_abs": max((abs(x) for x in deltas), default=0.0),
                "count": len(deltas),
            },
            "signed": True,
            "zero_baseline": 0.0,
            "max_abs": max((abs(x) for x in active_deltas), default=max((abs(x) for x in deltas), default=0.0)),
            "labels": {"delta": "delta = compare layer surface value (B) - current layer surface value (A) in float64; finite non-masked pairs only"},
        }
        compare_out = {
            "active": True,
            "slot": int(compare_slot),
            "slot_id": str(compare_entry["slot_id"]),
            "source_layer": int(compare_entry["source"]),
            "occurrence": int(compare_entry["occurrence"]),
            "label": f"slot {compare_slot} · {compare_entry['slot_id']} → L{compare_entry['source']}{' #' + str(compare_entry['occurrence'] + 1) if compare_entry['occurrence'] > 0 else ''}",
            "available": bool(c_gate["computed"]),
            "computed": bool(c_gate["computed"]),
            "reason": None if c_gate["computed"] else c_gate["reason"],
            "compared_on": "heads" if spec["stack"] == "heads" else "reference_slot_same_head",
            "selected_head": int(active_head),
            "recorded_events": {op: int(ev["event_index"]) for op, ev in c_gate["events"].items()},
            "delta_formula": "delta = compare_surface_value(B) - current_surface_value(A) in float64; null when either side is masked or uncomputed",
            "summary": {
                "paired_cells": paired, "changed_cells": changed, "unavailable_cells": unavailable,
                "computed_pairs": paired, "max_abs_delta": max((abs(x) for x in deltas), default=None),
            },
            "scale": compare_scale,
            "provenance": provenance,
            "forecast_active": bool(forecast_active),
            "labels": {
                "compare": "both layers are captured in the same bounded replay (recorded pass replay or explicit intervention forecast) stopped at the latest needed recorded boundary including the compare slot; deltas are derived in Python float64 and bound to this revision",
                "missing": "uncomputed compare cells remain null with an explicit status; no run-ahead is performed",
                "forecast": "if forecast_active is true the comparison is part of the explicit isolated intervention forecast, not recorded pass values",
            },
        }
        scale["compare"] = compare_scale

    # ---- selected edge exact math ----
    selected_edge: dict[str, Any]
    cache_table_sel = cache_table_for(int(spec_sel["slot"]))
    sel_hm = head_mats_by_slot[int(spec_sel["slot"])][int(spec_sel["head"])] if spec_sel["computed"] and int(spec_sel["slot"]) in head_mats_by_slot else None
    sel_mats = mats_by_slot.get(int(spec_sel["slot"])) if spec_sel["computed"] else None
    sel_query_ok = bool(sel_mats is not None and int(query_index) in (sel_mats.get("_query_indices") or set(range(T))))
    sel_cell = cells_by_id.get(selected_cell_id)
    if sel_hm is not None and sel_mats is not None and sel_query_ok and sel_cell is None:
        # Selected query/key outside the displayed window: compute its exact cell directly from the captured full matrices.
        v_sel_t = sel_mats.get("v")
        v_sel_col = v_sel_t[:, int(spec_sel["kv_head"]), int(spec["dim"])].detach().cpu().tolist() if v_sel_t is not None else None
        svals = _values_for_cell(sel_hm, v_sel_col, int(query_index), int(key_index), spec["surface"], int(spec["dim"]))
        sel_cell = dict(svals)
        if compare_active:
            if compare_gate is not None and not compare_gate["computed"]:
                sel_cell.update({
                    "compare_computed": False, "compare_masked": False, "compare_status": "uncomputed",
                    "compare_value": None, "compare_exact": None, "delta": None, "delta_exact": None, "changed": None,
                })
            else:
                c_hm_sel, c_v_col_sel, c_qset_sel = compare_hm_for(spec_sel)
                c_q_ok_sel = bool(c_hm_sel is not None and c_qset_sel is not None and int(query_index) in c_qset_sel)
                cvals_sel = _values_for_cell(c_hm_sel if c_q_ok_sel else None, c_v_col_sel if c_q_ok_sel else None, int(query_index), int(key_index), spec["surface"], int(spec["dim"]))
                sel_cell.update({
                    "compare_computed": bool(cvals_sel["computed"]), "compare_masked": bool(cvals_sel["masked"]),
                    "compare_status": cvals_sel["status"], "compare_value": cvals_sel["value"], "compare_exact": cvals_sel["exact"],
                })
                if (
                    svals["computed"] and not svals["masked"] and cvals_sel["computed"] and not cvals_sel["masked"]
                    and isinstance(svals["value"], (int, float)) and isinstance(cvals_sel["value"], (int, float))
                    and math.isfinite(float(svals["value"])) and math.isfinite(float(cvals_sel["value"]))
                ):
                    d_v = float(cvals_sel["value"]) - float(svals["value"])
                    sel_cell.update({"delta": d_v, "delta_exact": repr(d_v), "changed": bool(d_v != 0.0)})
                else:
                    sel_cell.update({"delta": None, "delta_exact": None, "changed": None})
    sel_cache_slot = _compact_cache_slot(
        cache_table_sel, slot=int(spec_sel["slot"]), slot_id=str(spec_sel["slot_id"]),
        key_index=int(key_index), key_uid=int(key_uid), kv_head=int(spec_sel["kv_head"]), dim=int(spec["dim"]),
    )
    selected_in_window = bool(qs <= query_index < qe and ks <= key_index < ke)
    if sel_cell is None or not sel_cell.get("computed") or sel_hm is None or sel_mats is None or not sel_query_ok:
        missing_reason = (
            "token_not_in_recorded_pass" if spec_sel["computed"] and not sel_query_ok
            else (spec_sel["missing_reason"] or "uncomputed_future_slot_or_operation")
        )
        selected_edge = {
            "id": selected_cell_id, "present": False, "status": "uncomputed", "computed": False, "masked": False,
            "missing": True, "missing_reason": missing_reason,
            "provenance": provenance, "outside_window": bool(not selected_in_window),
            "stack_index": int(active_stack_index), "stack_key": spec_sel["stack_key"],
            "slot": int(spec_sel["slot"]), "slot_id": str(spec_sel["slot_id"]),
            "source_layer": int(spec_sel["source_layer"]), "occurrence": int(spec_sel["occurrence"]),
            "head": int(spec_sel["head"]), "query_head": int(spec_sel["head"]), "kv_head": int(spec_sel["kv_head"]),
            "query": {
                "index": query_index, "uid": int(query_uid), "text": tokens[query_index].get("text"),
                "piece": tokens[query_index].get("piece"), "pos": tokens[query_index].get("pos"),
                "axis_label": tokens[query_index].get("axis_label"),
            },
            "key": {
                "index": key_index, "uid": int(key_uid), "text": tokens[key_index].get("text"),
                "piece": tokens[key_index].get("piece"), "pos": tokens[key_index].get("pos"),
                "axis_label": tokens[key_index].get("axis_label"),
            },
            "dim": int(spec["dim"]), "surface": spec["surface"],
            "value": None, "exact": None, "sign": None, "is_zero": False,
            "score": {"value": None, "exact": None, "available": False},
            "mask": {"masked": False, "allowed": None, "reasons": [], "reason_labels": {}, "self_exception": False, "available": False},
            "probability": {"softmax": None, "softmax_exact": None, "post_hook_mass": None, "post_hook_mass_exact": None, "available": False},
            "contribution": {"dim": int(spec["dim"]), "post_hook_mass": None, "v_at_dim": None, "signed_contribution": None, "signed_contribution_exact": None, "sign": None, "available": False, "dimension_terms": []},
            "dot_terms": {"available": False, "formula": "dot = sum_d q[d]*k[d]; scaled score = dot * attn_scale / sqrt(d_head)"},
            "z_sum": {"available": False, "reason": missing_reason},
            "source_cache": {
                **sel_cache_slot,
                "source_cache_slot_label": sel_cache_slot["source_cache_slot_label"],
                "detail": None,
            },
            "compare": (
                {
                    "available": False, "slot": int(compare_slot) if compare_slot is not None else None,
                    "reason": (compare_gate or {}).get("reason") if compare_gate is not None else "no_compare_slot",
                    "value": None, "exact": None, "delta": None, "delta_exact": None, "changed": None,
                } if compare_active else None
            ),
            "validation": {"available": False, "reason": missing_reason},
            "labels": {"missing": "this slot/token boundary is uncomputed at the paused cursor; no value is inferred"},
        }
    else:
        masked = bool(sel_hm["masked"][query_index][key_index])
        allowed = not masked
        score_raw = float(sel_hm["scores"][query_index][key_index])
        score_val = score_raw if math.isfinite(score_raw) else None
        softmax_raw = float(sel_hm["softmax"][query_index][key_index])
        mass_raw = float(sel_hm["mass"][query_index][key_index])
        v_t = sel_mats["v"]
        q_t = sel_mats["q"]
        k_t = sel_mats["k"]
        vm_t = sel_mats.get("value_mix")
        z_t = sel_mats.get("z")
        if v_t is None or q_t is None or k_t is None:
            raise _err("failed", "capture missing q/k/v tensors for exact edge math", status=500, reason="capture_missing_tensors", slot=int(spec_sel["slot"]))
        q_vec_t = q_t[query_index, int(spec_sel["head"]), :].detach().to(torch.float64)
        k_vec_t = k_t[key_index, int(spec_sel["kv_head"]), :].detach().to(torch.float64)
        v_vec_t = v_t[key_index, int(spec_sel["kv_head"]), :].detach().to(torch.float64)
        products_t = q_vec_t * k_vec_t
        dot_sum = float(products_t.sum().item())
        attn_scale = float(knobs_eff.get("attn_scale", 1.0))
        sqrt_dh = math.sqrt(float(dh))
        eff_scale = attn_scale / sqrt_dh
        raw_scaled = dot_sum * eff_scale
        n_terms = min(dh, MAX_DIM_TERMS)
        dim_terms = []
        for d_i in range(n_terms):
            vv = float(v_vec_t[d_i].item())
            if masked:
                contrib_d = None
                contrib_exact = None
                sign_d = None
            else:
                contrib_d = float(mass_raw) * vv if math.isfinite(mass_raw) else None
                contrib_exact = repr(contrib_d) if contrib_d is not None else None
                sign_d = _sign(contrib_d)
            dim_terms.append({
                "dim": d_i, "v": vv, "mass": None if masked else (mass_raw if math.isfinite(mass_raw) else None),
                "contribution": contrib_d, "exact": contrib_exact, "sign": sign_d,
            })
        selected_contrib = None if masked or not math.isfinite(mass_raw) else float(mass_raw) * float(v_vec_t[int(spec["dim"])].item())
        pattern_row = sel_hm["pattern_t"][query_index]
        v_dim_t = v_t[:, int(spec_sel["kv_head"]), int(spec["dim"])].detach().to(torch.float64)
        derived_z = float((pattern_row.detach().to(torch.float64) * v_dim_t).sum().item())
        z_gate = gate_by_slot.get(int(spec_sel["slot"])) or {}
        z_recorded = bool(z_gate.get("z_recorded"))
        actual_pre = actual_post = None
        if z_recorded and vm_t is not None and z_t is not None:
            actual_pre = float(vm_t[query_index, int(spec_sel["head"]), int(spec["dim"])].item())
            actual_post = float(z_t[query_index, int(spec_sel["head"]), int(spec["dim"])].item())
        sum_abs = float((pattern_row.abs().detach().to(torch.float64) * v_dim_t.abs()).sum().item())
        z_tol = max(1e-5, 1.1920929e-7 * max(1.0, sum_abs) * 4.0)
        z_matches = bool(actual_pre is not None and abs(actual_pre - derived_z) <= z_tol)
        mr = _mask_reasons_for(
            slot=int(spec_sel["slot"]), layer=int(spec_sel["source_layer"]), head=int(spec_sel["head"]),
            q=int(query_index), k=int(key_index), ctx_uids=ctx_uids, masks=sel_hm["masked"][query_index],
            block_rules=block_rules, live_ivs=live_ivs, H=H, causal=causal, key_visible=key_visible,
        )
        row_softmax_total = float(sel_hm["softmax_t"][query_index].sum().item())
        row_post_total = float(sel_hm["pattern_t"][query_index].sum().item())
        allowed_count_row = int(sum(1 for x in sel_hm["masked"][query_index] if not x))
        zero_row = bool(allowed_count_row == 0)
        # Validation of exact math against captured boundaries.
        pattern_on_masked = 0.0
        for kk in range(T):
            if bool(sel_hm["masked"][query_index][kk]):
                pattern_on_masked += abs(float(pattern_row[kk].item()))
        raw_scaled_matches = bool(score_val is not None and abs(score_val - raw_scaled) <= max(1e-4, 2e-4 * max(1.0, abs(score_val), abs(raw_scaled))))
        val = {
            "available": True,
            "captured_score_finite": score_val is not None,
            "masked_apply_is_neg_inf": bool(masked),
            "pattern_on_masked_keys_abs_sum": pattern_on_masked,
            "pattern_zero_on_masked_keys": bool(pattern_on_masked <= z_tol or masked),
            "derived_z_matches_actual_pre_hook": z_matches if z_recorded else None,
            "z_tolerance": z_tol,
            "raw_scaled_score": raw_scaled,
            "captured_minus_raw_scaled": (float(score_val) - raw_scaled) if score_val is not None else None,
            "raw_scaled_matches_captured": raw_scaled_matches,
            "labels": {
                "dot": "dot terms are derived in Python float64 from captured post-hook q/k tensors; captured score is authoritative and may include score-hook edits/temperature",
                "contrib": "post_hook_mass * V[key, kv_head, dim] derived in float64 from captured pattern and V; compared with captured value_mix when value_mix/z are recorded at the cursor",
            },
        }
        sel_compare = None
        if compare_active:
            sel_compare = {
                "available": bool(sel_cell.get("compare_computed") and not sel_cell.get("compare_masked") and sel_cell.get("delta") is not None),
                "slot": int(compare_slot) if compare_slot is not None else None,
                "slot_id": str(compare_entry["slot_id"]) if compare_entry is not None else None,
                "source_layer": int(compare_entry["source"]) if compare_entry is not None else None,
                "occurrence": int(compare_entry["occurrence"]) if compare_entry is not None else None,
                "compared_slot_computed": bool(compare_gate and compare_gate["computed"]),
                "reason": None if (compare_gate and compare_gate["computed"]) else ((compare_gate or {}).get("reason") or "no_compare_slot"),
                "status": sel_cell.get("compare_status"),
                "masked": sel_cell.get("compare_masked"),
                "value": sel_cell.get("compare_value"),
                "exact": sel_cell.get("compare_exact"),
                "delta": sel_cell.get("delta"),
                "delta_exact": sel_cell.get("delta_exact"),
                "changed": sel_cell.get("changed"),
                "formula": "delta = compare_surface_value(B) - current_surface_value(A) in float64; finite non-masked pairs only",
            }
        selected_edge = {
            "id": selected_cell_id,
            "present": bool(allowed),
            "status": sel_cell["status"],
            "computed": True,
            "masked": masked,
            "missing": False,
            "missing_reason": None,
            "provenance": provenance,
            "outside_window": bool(not selected_in_window),
            "surface": spec["surface"],
            "value": sel_cell["value"],
            "exact": sel_cell["exact"],
            "sign": sel_cell["sign"],
            "is_zero": bool(sel_cell["is_zero"]),
            "stack_index": int(active_stack_index),
            "stack_key": spec_sel["stack_key"],
            "slot": int(spec_sel["slot"]),
            "slot_id": str(spec_sel["slot_id"]),
            "source_layer": int(spec_sel["source_layer"]),
            "occurrence": int(spec_sel["occurrence"]),
            "head": int(spec_sel["head"]),
            "query_head": int(spec_sel["head"]),
            "kv_head": int(spec_sel["kv_head"]),
            "dim": int(spec["dim"]),
            "query": {
                "index": int(query_index), "uid": int(query_uid), "token_id": tokens[query_index].get("id"),
                "text": tokens[query_index].get("text"), "piece": tokens[query_index].get("piece"),
                "pos": tokens[query_index].get("pos"), "axis_label": tokens[query_index].get("axis_label"),
                "label": tokens[query_index].get("label"),
            },
            "key": {
                "index": int(key_index), "uid": int(key_uid), "token_id": tokens[key_index].get("id"),
                "text": tokens[key_index].get("text"), "piece": tokens[key_index].get("piece"),
                "pos": tokens[key_index].get("pos"), "axis_label": tokens[key_index].get("axis_label"),
                "label": tokens[key_index].get("label"),
            },
            "score": {
                "value": score_val, "exact": _exact(score_val),
                "pre_mask": True, "captured_hook": "scores (after score hooks, before mask_apply)",
                "sign": _sign(score_val),
            },
            "mask": {
                "masked": masked, "allowed": allowed,
                "reasons": list(mr["reasons"]),
                "reason_labels": {code: _MASK_REASON_LABELS.get(code, code) for code in mr["reasons"]},
                "self_exception": bool(mr["self_exception"]),
                "causal": bool(causal), "key_visible": bool(key_visible[key_index]),
                "masked_stage_value": "-inf" if masked else None,
                "note": "masked cells are explicit gaps: no probability, post-hook mass or contribution is reported as zero",
            },
            "probability": {
                "softmax": None if masked or not math.isfinite(softmax_raw) else softmax_raw,
                "softmax_exact": None if masked or not math.isfinite(softmax_raw) else repr(softmax_raw),
                "softmax_masked_value": "-inf" if masked else None,
                "post_hook_mass": None if masked or not math.isfinite(mass_raw) else mass_raw,
                "post_hook_mass_exact": None if masked or not math.isfinite(mass_raw) else repr(mass_raw),
                "post_hook_mass_masked_value": None,
                "mass_is_normalized": bool(abs(row_post_total - 1.0) <= 1e-6),
                "row_softmax_total": row_softmax_total,
                "row_post_hook_total_mass": row_post_total,
                "zero_row": zero_row,
                "available": True,
                "formula": "softmax = nan_to_num(exp(masked_score - row_max) / denominator); post_hook_mass = pattern after pattern hooks; z uses post_hook_mass without renormalization",
                "note": "masked keys are -inf at mask_apply and have no real weight; nan_to_num in the model zero-row policy is not shown as a real zero weight",
            },
            "contribution": {
                "dim": int(spec["dim"]),
                "post_hook_mass": None if masked or not math.isfinite(mass_raw) else mass_raw,
                "v_at_dim": float(v_vec_t[int(spec["dim"])].item()),
                "signed_contribution": selected_contrib,
                "signed_contribution_exact": repr(selected_contrib) if selected_contrib is not None else None,
                "sign": _sign(selected_contrib),
                "formula": "post_hook_mass * V[key, kv_head, dim]",
                "dimension_terms": dim_terms,
                "dimension_terms_truncated": bool(dh > MAX_DIM_TERMS),
                "v_vector": [float(x) for x in v_vec_t[: min(dh, MAX_DIM_TERMS)].detach().cpu().tolist()],
                "available": True,
                "note": "masked edge has no contribution value (null), never a real zero contribution",
            },
            "dot_terms": {
                "available": True,
                "q": [float(x) for x in q_vec_t[:n_terms].detach().cpu().tolist()],
                "k": [float(x) for x in k_vec_t[:n_terms].detach().cpu().tolist()],
                "products": [float(x) for x in products_t[:n_terms].detach().cpu().tolist()],
                "sum": dot_sum,
                "sum_exact": repr(dot_sum),
                "attn_scale": attn_scale,
                "sqrt_d_head": sqrt_dh,
                "effective_scale": eff_scale,
                "raw_scaled_score": raw_scaled,
                "raw_scaled_score_exact": repr(raw_scaled),
                "captured_score": score_val,
                "captured_score_exact": _exact(score_val),
                "captured_minus_raw_scaled": (float(score_val) - raw_scaled) if score_val is not None else None,
                "raw_scaled_matches_captured": raw_scaled_matches,
                "truncated": bool(dh > n_terms),
                "formula": "dot = sum_d q[d]*k[d]; raw_scaled = dot * attn_scale / sqrt(d_head); captured score also reflects score-hook edits/temperature",
                "derived": True,
            },
            "z_sum": {
                "available": True,
                "derived_signed_sum": derived_z,
                "derived_signed_sum_exact": repr(derived_z),
                "actual_available": bool(z_recorded),
                "actual_pre_hook_value_mix": actual_pre,
                "actual_post_hook_z": actual_post,
                "rounding": (actual_pre - derived_z) if actual_pre is not None else None,
                "z_hook_effect": (actual_post - actual_pre) if actual_pre is not None and actual_post is not None else None,
                "matches_actual_pre_hook": z_matches if z_recorded else None,
                "formula": "z_pre_hook[query, head, dim] = sum_key post_hook_mass * V[key, kv_head, dim]",
                "note": "derived sum uses captured pattern*V; actual value_mix/z are shown only if those operations are recorded at the paused cursor",
            },
            "source_cache": {
                **sel_cache_slot,
                "source_cache_slot_label": sel_cache_slot["source_cache_slot_label"],
                "detail": None,
            },
            "compare": sel_compare,
            "validation": val,
            "labels": {
                "exact": "all stage values and signed sums are computed in Python from the isolated authoritative capture; exact strings are Python repr floats",
                "masked_vs_zero": "masked: explicit gap with null probability/mass/contribution (mask_apply=-inf). zero: unmasked computed finite 0.0 (is_zero=true). uncomputed: separate missing region.",
                "derived": "dot terms, raw scaled score, per-dimension contribution terms and derived z sum are derived in Python float64 and labelled; captured scores/softmax/pattern/value_mix/z are authoritative boundaries",
            },
        }
        # detailed cache source (reuse QkvEngine helper)
        try:
            v_sel_vec = v_t[key_index, int(spec_sel["kv_head"]), :].detach().float()
            src = qkv_eng._cache_source_for_token(
                cache_table_sel, int(spec_sel["slot"]), int(key_index), int(spec_sel["kv_head"]),
                int(spec["dim"]), "v", float(v_sel_vec[int(spec["dim"])].item()), v_sel_vec,
            )
            src_clean = {k: v for k, v in src.items() if k not in ("cache_vector",)}
            src_clean["cache_vector_length"] = int(v_sel_vec.numel())
            selected_edge["source_cache"]["detail"] = src_clean
            selected_edge["source_cache"]["cache_value"] = src_clean.get("cache_value")
            selected_edge["source_cache"]["matches_recomputed"] = src_clean.get("matches_recomputed")
            selected_edge["source_cache"]["source_label"] = src_clean.get("source_label")
        except Exception:
            selected_edge["source_cache"]["detail"] = None

    if forecast_active:
        p_mats_sel = parent_mats_by_slot.get(int(spec_sel["slot"]))
        p_sel_query_ok = bool(p_mats_sel is not None and int(query_index) in (p_mats_sel.get("_query_indices") or set(range(T))))
        p_hm_sel = parent_head_mats_by_slot.get(int(spec_sel["slot"]), {}).get(int(spec_sel["head"])) if p_sel_query_ok else None
        if p_hm_sel is not None and p_mats_sel is not None and p_mats_sel.get("v") is not None:
            p_v_t = p_mats_sel["v"]
            p_v_col_sel = p_v_t[:, int(spec_sel["kv_head"]), int(spec["dim"])].detach().cpu().tolist()
            pvals_sel = _values_for_cell(p_hm_sel, p_v_col_sel, int(query_index), int(key_index), spec["surface"], int(spec["dim"]))
            selected_edge["recorded_baseline"] = {
                "provenance": "recorded_pass_replay",
                "status": pvals_sel["status"],
                "computed": bool(pvals_sel["computed"]),
                "masked": bool(pvals_sel["masked"]),
                "missing": bool(pvals_sel["missing"]),
                "value": pvals_sel["value"],
                "exact": pvals_sel["exact"],
                "sign": pvals_sel["sign"],
                "is_zero": bool(pvals_sel["is_zero"]),
                "score": pvals_sel["score"],
                "score_exact": pvals_sel["score_exact"],
                "softmax": pvals_sel["softmax"],
                "softmax_exact": pvals_sel["softmax_exact"],
                "post_hook_mass": pvals_sel["post_hook_mass"],
                "mass_exact": pvals_sel["mass_exact"],
                "contribution": pvals_sel["contribution"],
                "contribution_exact": pvals_sel["contribution_exact"],
                "separate_from_forecast": True,
            }
            if (
                selected_edge.get("computed") and not selected_edge.get("masked")
                and pvals_sel["computed"] and not pvals_sel["masked"]
                and isinstance(selected_edge.get("value"), (int, float)) and isinstance(pvals_sel["value"], (int, float))
                and math.isfinite(float(selected_edge["value"])) and math.isfinite(float(pvals_sel["value"]))
            ):
                fd_sel = float(selected_edge["value"]) - float(pvals_sel["value"])
                selected_edge["delta_from_recorded"] = fd_sel
                selected_edge["delta_from_recorded_exact"] = repr(fd_sel)
                selected_edge["changed_from_recorded"] = bool(fd_sel != 0.0)
            else:
                selected_edge["delta_from_recorded"] = None
                selected_edge["delta_from_recorded_exact"] = None
                selected_edge["changed_from_recorded"] = None
        else:
            selected_edge["recorded_baseline"] = {"provenance": "recorded_pass_replay", "computed": False, "value": None, "exact": None, "separate_from_forecast": True}

    # ---- token identity / orientation summary ----
    by_text: dict[str, list[dict[str, int]]] = {}
    for i, t in enumerate(tokens):
        txt = str(t.get("text") if t.get("text") is not None else t.get("piece") if t.get("piece") is not None else t.get("id"))
        by_text.setdefault(txt, []).append({"index": i, "uid": int(t["uid"])})
    repeated_tokens = [
        {"text": txt, "indices": [x["index"] for x in occ], "uids": [x["uid"] for x in occ]}
        for txt, occ in by_text.items()
        if len(occ) > 1
    ]
    any_computed = any(bool(s["computed"]) for s in stack_specs) or (compare_gate is not None and bool(compare_gate["computed"]))
    # The gate only accepts events whose token_uids equal ctx_uids; verify explicitly from event metadata.
    recorded_uids_match = True
    checked_slot_ids: set[int] = set()
    for s in stack_specs:
        if not s["computed"]:
            continue
        slot_i = int(s["slot"])
        g = gate_by_slot.get(slot_i) or {}
        expected_uids = [int(u) for u in (g.get("pass_token_uids") or ctx_uids)]
        for ev in (g.get("events") or {}).values():
            if [int(u) for u in (ev.get("token_uids") or [])] != expected_uids:
                recorded_uids_match = False
                break
        if g.get("pass_mode") == "cached":
            key_ctx = [int(x) for x in (g.get("key_ctx_indices") or [])]
            if sorted(key_ctx) != list(range(T)) or len(g.get("cache_ctx_indices") or []) <= 0:
                recorded_uids_match = False
        checked_slot_ids.add(slot_i)
    recorded_uids_match = bool(recorded_uids_match and any_computed)
    primary_pass_mode = (gate_by_slot.get(primary_slot) or {}).get("pass_mode") or ("full" if any_computed else None)
    primary_pass_uids = (gate_by_slot.get(primary_slot) or {}).get("pass_token_uids")

    # ---- edit state / warnings / binding ----
    edit_state = workspace_edit_state
    edit_state["applied_rules"] = {
        "scores": [copy.deepcopy(r) for r in score_rule_meta],
        "mix": copy.deepcopy(mix_eng._rule_meta(mix_resolved, mix_applied)),
    }
    edit_state["score_workspace_warnings"] = list(score_warnings)
    edit_state["mix_workspace_warnings"] = list(mix_warnings)
    edit_state["forecast_active"] = bool(forecast_active)
    edit_state["forecast_provenance"] = provenance
    edit_state["forecast_separate_from_recorded"] = True
    edit_state["labels"] = {
        **dict(edit_state.get("labels") or {}),
        "forecast": "when workspace rules are active, displayed cells are an explicit isolated intervention forecast computed on a checkpoint snapshot clone with the workspace rules and stopped at the same recorded boundary; recorded parent values are returned separately in recorded_* fields and selected_edge.recorded_baseline / mass.recorded_baseline, never merged into recorded pass provenance",
        "isolation": "scores block/force rules and mix zero/isolate ablations live in isolated virtual workspaces; the live parent session, cache, interventions, weights, revisions and RNG are never mutated",
    }
    view = "child_isolated" if edit_state["child_active"] else "parent"
    binding = Vo._binding(rec, session, history, view)
    binding["parent_untouched"] = True
    binding["isolated_workspace"] = bool(edit_state["child_active"])
    binding["provenance"] = provenance
    binding["bounded_replay"] = True
    binding["capture_boundary_event"] = capture_boundary

    warnings: list[str] = []
    warnings.extend(str(w) for w in score_warnings)
    warnings.extend(str(w) for w in mix_warnings)
    if not primary_gate["computed"]:
        warnings.append(
            f"Slot {primary_slot} ({primary_slot_id}) is uncomputed at the paused cursor ({primary_gate['reason']}); its cells are explicit uncomputed gaps and nothing was run ahead."
        )
    if compare_active and compare_gate is not None and not compare_gate["computed"]:
        warnings.append(
            f"Compare layer slot {compare_slot} is uncomputed at the paused cursor ({compare_gate['reason']}); compare deltas stay null."
        )
    if mass.get("computed") and not mass.get("accounting_ok", True):
        warnings.append("Sparse top-N mass accounting check did not close within tolerance; inspect kept/remainder totals before trusting the filter view.")
    if mass.get("computed") and not mass.get("softmax_accounting_ok", True):
        warnings.append("Softmax probability accounting check did not close within tolerance for the selected query row.")
    if mass.get("computed") and not mass.get("masked_mass_zero", True):
        warnings.append("A masked cell carries nonzero captured post-hook mass; it is reported separately as masked_post_hook_mass and is never shown as a real edge weight.")
    if forecast_active:
        warnings.append(
            "Explicit isolated INTERVENTION FORECAST: displayed cells/surfaces are forecast values from a bounded replay with workspace rules, not recorded pass values. "
            "Recorded parent values are kept separately in recorded_* cell fields, selected_edge.recorded_baseline and mass.recorded_baseline; parent session/cache/interventions/RNG remain untouched."
        )
    elif edit_state["child_active"]:
        warnings.append("Isolated workspace edits are active but no computed boundary is available for a forecast at this cursor; parent session/cache remains untouched.")
    if coverage["windowed"]:
        warnings.append(
            f"Windowed coverage: displaying query rows [{qs}, {qe}) of {T} and key columns [{ks}, {ke}) of {T} "
            f"({window_cells} window cells vs full grid {full_grid_cells}, hard limit {MAX_CELLS}; reason {window_reason}). "
            "Mass accounting for the selected row still covers all context keys; use query/key range or the automatic selected-row window to explore."
        )
    if not coverage["selected_query_in_window"] or not coverage["selected_key_in_window"]:
        warnings.append(
            "Selected query/key lies outside the displayed window; cells/edges list only the window while selected edge exact math is computed from the full captured matrices, and mass still covers the full row."
        )
    if len(stack_specs) > 1 and any(not s["computed"] for s in stack_specs):
        n_un = sum(1 for s in stack_specs if not s["computed"])
        warnings.append(f"{n_un} stack layer(s) are uncomputed at this cursor and shown as explicit missing regions.")

    ontop_n = int(spec["top_n"])
    eff_top_n = (top_info.get((int(spec_sel["stack_index"]), int(query_index))) or {}).get("budget") if spec_sel["computed"] else None
    spec_out = {
        **spec,
        "slot_id": primary_slot_id,
        "source_layer": int(primary_entry["source"]),
        "occurrence": int(primary_entry["occurrence"]),
        "slot_index": int(primary_entry["slot_index"]),
        "query": int(query_index),
        "key": int(key_index),
        "query_index": int(query_index),
        "key_index": int(key_index),
        "active_head": int(active_head),
        "active_kv_head": int(active_head // rep),
        "active_stack_index": int(active_stack_index),
        "active_stack_key": spec_sel["stack_key"],
        "top_n_requested": ontop_n,
        "top_n_effective": eff_top_n,
        "top_n_zero_means_all": True,
        "compare_slot": compare_slot,
        "compare_slot_id": str(compare_entry["slot_id"]) if compare_entry is not None else None,
        "surface_label": _SURFACE_META[spec["surface"]]["label"],
        "dim": int(spec["dim"]),
        "query_start": int(qs), "query_end": int(qe), "query_count": int(qe - qs), "query_total": int(T),
        "key_start": int(ks), "key_end": int(ke), "key_count": int(ke - ks), "key_total": int(T),
        "windowed": bool(coverage["windowed"]),
        "window_automatic": bool(coverage["automatic"]),
        "window_reason": coverage["reason"],
        "provenance": provenance,
        "capture_boundary_event": capture_boundary,
        "checkpoint_id": checkpoint_id,
    }

    axes = {
        "query": copy.deepcopy(tokens),
        "key": copy.deepcopy(tokens),
        "stack": [
            {
                "stack_index": int(s["stack_index"]),
                "stack_key": s["stack_key"],
                "stack_kind": s["stack_kind"],
                "slot": int(s["slot"]),
                "slot_id": str(s["slot_id"]),
                "source_layer": int(s["source_layer"]),
                "occurrence": int(s["occurrence"]),
                "head": int(s["head"]),
                "query_head": int(s["head"]),
                "kv_head": int(s["kv_head"]),
                "label": s["label"],
                "short_label": s["short_label"],
                "computed": bool(s["computed"]),
                "missing_reason": s["missing_reason"],
                "recorded_events": s["recorded_events"],
                "z_recorded": bool(s["z_recorded"]),
                "missing_ops": s["missing_ops"],
                "selected": bool(int(s["stack_index"]) == int(active_stack_index)),
            }
            for s in stack_specs
        ],
        "surface": {
            "id": spec["surface"],
            **copy.deepcopy(_SURFACE_META[spec["surface"]]),
            "dim": int(spec["dim"]),
            "zero_baseline": 0.0,
        },
        "window": copy.deepcopy(coverage),
        "token_label_mode": spec["axis_mode"],
        "token_orientation": {
            "x_axis": "query token rows (context order)",
            "z_axis": "key token columns (context order)",
            "y_axis": "stacked query heads for one slot or execution slots for one head",
            "query_axis": "query positions in context order",
            "key_axis": "key positions in context order",
            "note": "Rows are queries and columns are keys; an asymmetric causal mask therefore masks key > query, not the transpose.",
        },
        "value": {
            "axis": "signed_or_boolean_surface_value",
            "signed": bool(_SURFACE_META[spec["surface"]]["signed"]),
            "zero_baseline": 0.0,
            "negative_encoding": "negative values extend below each layer zero plane in blue with an explicit minus sign; positive values extend above in orange" if _SURFACE_META[spec["surface"]]["signed"] else "nonnegative values extend above the layer zero plane",
        },
    }

    kv_groups = []
    for g in range(Hkv):
        qheads = list(range(g * rep, min(H, (g + 1) * rep)))
        kv_groups.append({
            "kv_head": g,
            "query_heads": qheads,
            "group_size": len(qheads),
            "isolated": bool(kv_group is not None and int(kv_group) == g),
            "active_head_in_group": bool(active_head in qheads),
            "shared_value": "all query heads in this group consume the same post-hook V[key, kv_head, :] and share the same KV cache source",
            "stored_kv_heads": Hkv,
        })

    if forecast_active:
        values_label = (
            "EXPLICIT ISOLATED INTERVENTION FORECAST: displayed surfaces/cells are forecast values from a bounded replay on a checkpoint snapshot clone "
            "with the active isolated scores/mix workspace rules, stopped at the latest already-recorded event needed by the requested slots/compare. "
            "This is separate from recorded pass replay: recorded parent values are kept in recorded_* cell fields, selected_edge.recorded_baseline and mass.recorded_baseline."
        )
    elif needed_capture_slots and wanted_events:
        values_label = (
            "Python-authoritative RECORDED PASS REPLAY: the actual recorded control pass is replayed from the nearest checkpoint snapshot "
            "(including cached KV inputs, runner stage and live interventions) and stopped at the latest already-recorded event needed by the requested slots/compare; "
            "uncomputed slots/cells have null values, later operations are not executed, and no run-ahead is exposed."
        )
    else:
        values_label = (
            "Python-authoritative attention graph: no requested slot has a complete recorded attention boundary at the paused cursor; "
            "cells are explicit uncomputed gaps with null values and nothing is executed ahead."
        )
    labels = {
        "values": values_label,
        "replay": (
            "Recorded replay starts from the nearest compatible checkpoint at/before the earliest captured event, restores the checkpoint session snapshot "
            "(context, KV cache inputs, interventions, runner stage) and runs the recorded pass only through the latest needed recorded event for the displayed stack, "
            "compare layer, partial slots and selected edge (no later operations are executed to hide results). Cached pending passes use the checkpoint cache prefix "
            "as key/value inputs and expose only recorded pending query rows over the cached prefix plus pending keys; other query rows stay explicit uncomputed cells."
        ),
        "provenance": (
            f"provenance={provenance}; response is bound to control revision/cursor, session/compute/cache revisions and Session.viewport_scope()."
        ),
        "forecast": (
            "Intervention forecasts are explicit and separate from recorded pass replay: when an isolated workspace edit is active, forecast values are computed on a "
            "checkpoint snapshot clone with those rules, stopped at the same recorded boundary, and labelled intervention_forecast. Recorded parent values stay in "
            "recorded_* fields / recorded_baseline and are never overwritten."
        ),
        "coverage": (
            "Coverage: cells cover only the displayed query/key window (explicit range or automatic selected-row window when the full grid exceeds the hard cell budget). "
            "Full token identity axes and totals remain; filtered/remainder mass for the selected query row is always accounted over all context keys, never truncated by a key window."
        ),
        "derived": "surface contribution, exact edge dot terms, raw scaled scores, per-dimension contribution terms, z sums, sparse masses and comparison deltas are derived in Python float64 from captured tensors and labelled; captured boundary tensors remain authoritative.",
        "surfaces": {k: v["description"] for k, v in _SURFACE_META.items()},
        "masking": "masked cells are explicit gaps: masked=true, value=null, softmax/post_hook_mass/contribution=null, mask_apply=-inf with reason codes. They are never rendered or tabulated as real zero weights. Real zeros are unmasked computed finite 0.0 cells with is_zero=true. Uncomputed cells are computed=false, missing=true, masked=false, with an explicit missing reason.",
        "probability": "probability surface is the post-hook pattern mass that multiplies V; softmax probability before pattern hooks is reported separately. Force/pattern edits can change mass totals and need not sum to 1.",
        "contribution": "signed contribution = post_hook_mass * V[key, kv_head, dim]; negative signs are encoded explicitly below each layer zero plane in blue and in the printed sign.",
        "scale": "active scale is max |value| over currently visible in-top-N non-masked cells; full scale covers all computed non-masked cells; zero baseline is 0.0.",
        "filtering": "top-N ranks allowed keys per query row over the full context row by post-hook mass, then softmax, then key index. Filtered/kept mass + explicit remainder mass = total allowed mass over the full row (independent of key-window display); masked keys are excluded. An out-of-budget selected drilldown key is returned only as drilldown_extra and its mass remains inside remainder.",
        "cache": "source cache slot metadata comes from live session cache/pending plan via QkvEngine; recorded replay restores checkpoint cache inputs and reported matches_recomputed flags; forecast replay clones the same checkpoint snapshot.",
        "axes": "Query tokens are rows (X), key tokens are columns (Z), heads or execution slots stack on the third axis (Y). slot_ids come from Session.viewport_scope(). Token labels switch between absolute positions and real recorded event token UIDs; repeated token texts keep distinct UIDs.",
        "identity": "Token UIDs are the real event token UIDs for the current recorded pass; repeated texts have distinct UIDs and are never merged.",
        "compare": "Compare layers capture both layers within the same bounded replay (recorded pass replay or explicit intervention forecast) and stop at the latest needed recorded boundary including the compare slot; delta = B - A in float64 for finite non-masked pairs, null for masked/uncomputed cells.",
        "isolation": "Capture is isolated and read-only: live session context, cache, RNG, weights and parent control state are not advanced or mutated; the response is bound to control revision/cursor and Session.viewport_scope().",
        "revision": "Bind displayed results to the returned control revision, cursor, session/compute/cache revisions and graph plan; any state change makes this response stale.",
        "missing": "Uncomputed slots/cells and future operations are explicit missing regions (computed=false, missing=true) instead of fabricated zeros; the display does not run ahead of the paused cursor.",
        "edit_isolation": "Scores block/force rules and Mix V/z ablations are isolated virtual workspaces. Applying one updates only the isolated child candidate; parent session/cache/interventions/RNG are untouched.",
        "out_of_scope": "Edge brightness or thickness encodes displayed values only; it is not a causal claim.",
    }

    replay_block = {
        "provenance": provenance,
        "bounded_to_latest_needed_recorded_boundary": True,
        "latest_needed_event_index": capture_boundary,
        "latest_needed_operation": replay_info.get("last_operation"),
        "latest_needed_slot": replay_info.get("last_slot"),
        "captured_slots": sorted(int(x) for x in needed_capture_slots),
        "requested_events": len(wanted_events),
        "capture_is_intervention_forecast": bool(forecast_active),
        "parent_recorded_replay": recorded_replay_info,
        "forecast_replay": replay_info if forecast_active else None,
        "pass_modes_by_slot": copy.deepcopy(pass_modes_by_slot),
        "cached_pass_slots": list(cached_pass_slots),
        "cached_inputs_used": bool(cached_pass_slots),
        "no_later_ops_executed": True,
        "after_boundary_ops_executed": 0,
        "checkpoint_id": checkpoint_id,
        "labels": {
            "bounded": "replay stops exactly at the latest already-recorded event needed by displayed/compare/partial slots; operations after that boundary are never executed",
            "recorded": "recorded_pass_replay restores the actual checkpoint session snapshot including cached KV inputs and resumes the recorded runner stage; cached pending passes replay the pending query rows against the checkpoint cache prefix",
            "forecast": "intervention_forecast is explicit and separate: checkpoint snapshot clone plus isolated workspace rules, stopped at the same recorded boundary; recorded baseline values stay in recorded_* fields / recorded_baseline",
        },
    }
    intervention_forecast_block: dict[str, Any] | None = None
    recorded_baseline_block: dict[str, Any] | None = None
    if forecast_active:
        recorded_baseline_block = {
            "provenance": "recorded_pass_replay",
            "separate_from_forecast": True,
            "selected_edge": copy.deepcopy(selected_edge.get("recorded_baseline")),
            "mass": copy.deepcopy(mass.get("recorded_baseline")),
            "replay": copy.deepcopy(recorded_replay_info),
            "labels": {
                "baseline": "recorded parent pass replay values kept separate from the displayed intervention forecast; parent session/cache untouched",
            },
        }
        intervention_forecast_block = {
            "active": True,
            "merged_into_recorded": False,
            "separate_from_recorded": True,
            "provenance": "intervention_forecast",
            "basis": "explicit isolated intervention forecast: checkpoint snapshot clone + active scores/mix workspace rules replayed to the same latest needed recorded boundary; not recorded pass values",
            "replay": copy.deepcopy(replay_info),
            "recorded_replay": copy.deepcopy(recorded_replay_info),
            "recorded_baseline": copy.deepcopy(recorded_baseline_block),
            "labels": {
                "forecast": "displayed top-level cells/edges/selected_edge/mass/scale/compare are forecast values with provenance intervention_forecast",
                "separate": "recorded parent values are returned separately in cell recorded_* fields, selected_edge.recorded_baseline, mass.recorded_baseline and recorded_baseline block",
                "not_recorded": "forecast values are never labelled or merged as recorded pass values",
            },
        }
    response: dict[str, Any] = {
        "schema": ATTENTION3D_SCHEMA,
        "version": ATTENTION3D_VERSION,
        "ok": True,
        **binding,
        "provenance": provenance,
        "replay": replay_block,
        "recorded_replay": copy.deepcopy(recorded_replay_info),
        "intervention_forecast": intervention_forecast_block,
        "recorded_baseline": recorded_baseline_block,
        "coverage": copy.deepcopy(coverage),
        "checkpoint_id": checkpoint_id,
        "capture_boundary_event": capture_boundary,
        "spec": spec_out,
        "architecture": {
            "n_heads": H,
            "n_kv_heads": Hkv,
            "d_head": dh,
            "hidden_size": hidden_d,
            "context_length": T,
            "slot_count": len(plan),
            "mapping_kind": mapping_kind,
            "head_mapping": [h // rep for h in range(H)],
            "layer_order": [int(p["source"]) for p in plan],
            "capture_slots": sorted(int(x) for x in needed_capture_slots),
            "capture_boundary_event": capture_boundary,
            "capture_mode": provenance,
            "provenance": provenance,
        },
        "axes": axes,
        "kv_groups": kv_groups,
        "identity": {
            "token_uids": list(ctx_uids),
            "token_uids_source": "recorded_event_token_uids" if recorded_uids_match else ("partially_recorded_event_token_uids" if any_computed else "session_context_uids"),
            "recorded_event_uids_match_current_context": bool(recorded_uids_match),
            "recorded_event_uids_checked_slots": sorted(checked_slot_ids),
            "recorded_pass_token_uids": primary_pass_uids,
            "primary_pass_mode": primary_pass_mode,
            "pass_modes_by_slot": copy.deepcopy(pass_modes_by_slot),
            "cached_inputs_used": bool(cached_pass_slots),
            "repeated_tokens": repeated_tokens,
            "labels": {
                "tokens": "token identity uses the real token UIDs carried by recorded events for the current pass; repeated token texts are distinct rows/columns with distinct UIDs",
                "cached_pass": "for a cached pending pass, event token UIDs identify the pending query rows while key columns include the cached prefix restored from the checkpoint snapshot plus pending rows; query rows outside the recorded pending pass are explicit uncomputed cells",
            },
        },
        "selection": {
            "query_index": int(query_index), "query_uid": int(query_uid),
            "key_index": int(key_index), "key_uid": int(key_uid),
            "stack_index": int(active_stack_index), "stack_key": spec_sel["stack_key"],
            "slot": int(spec_sel["slot"]), "slot_id": str(spec_sel["slot_id"]),
            "head": int(spec_sel["head"]), "kv_head": int(spec_sel["kv_head"]),
            "cell_id": selected_cell_id,
            "edge_id": selected_cell_id,
            "query_label": tokens[query_index].get("axis_label"),
            "key_label": tokens[key_index].get("axis_label"),
            "in_query_window": bool(qs <= query_index < qe),
            "in_key_window": bool(ks <= key_index < ke),
            "outside_window": bool(not (qs <= query_index < qe and ks <= key_index < ke)),
        },
        "mass": mass,
        "scale": scale,
        "compare": compare_out,
        "edit_state": edit_state,
        "stats": {
            **counts,
            "stack_layers": len(stack_specs),
            "computed_stack_layers": sum(1 for s in stack_specs if s["computed"]),
            "uncomputed_stack_layers": sum(1 for s in stack_specs if not s["computed"]),
            "edges": len(edges),
            "top_n_budget": int(spec["top_n"]),
            "top_n_effective": eff_top_n,
            "surface": spec["surface"],
            "compare_active": bool(compare_active),
            "compare_available": bool(compare_gate and compare_gate["computed"]),
            "windowed": bool(coverage["windowed"]),
            "window_cells": int(window_cells),
            "full_grid_cells": int(full_grid_cells),
            "cell_budget": {"cells": int(window_cells), "max_cells": MAX_CELLS, "full_grid_cells": int(full_grid_cells)},
            "provenance": provenance,
            "capture_boundary_event": capture_boundary,
        },
        "events_used": {
            "slots": [
                {
                    "slot": int(s["slot"]), "slot_id": str(s["slot_id"]),
                    "computed": bool(s["computed"]),
                    "recorded_events": s["recorded_events"],
                }
                for s in stack_specs
            ],
            "compare": (
                {
                    "slot": int(compare_slot) if compare_slot is not None else None,
                    "computed": bool(compare_gate and compare_gate["computed"]),
                    "reason": None if (compare_gate and compare_gate["computed"]) else (compare_gate or {}).get("reason"),
                    "recorded_events": {op: int(ev["event_index"]) for op, ev in (compare_gate or {}).get("events", {}).items()},
                } if compare_active else None
            ),
            "capture": {
                "wanted_event_indices": sorted(int(i) for i in wanted_events.keys()),
                "wanted_events": {str(i): {"operation": op, "slot": int(slot)} for i, (op, slot) in sorted(wanted_events.items())},
                "capture_boundary_event": capture_boundary,
                "no_later_ops_executed": True,
            },
        },
        "cells": cells,
        "edges": edges,
        "selected_edge": selected_edge,
        "validation": {
            "selected_edge": selected_edge.get("validation"),
            "mass_accounting_ok": mass.get("accounting_ok"),
            "softmax_accounting_ok": mass.get("softmax_accounting_ok"),
            "masked_edges_not_zero": bool(
                all(c.get("value") is None and c.get("masked") for c in cells if c.get("masked")) if cells else True
            ),
            "uncomputed_cells_missing": bool(
                all((not c.get("computed")) and c.get("missing") and (not c.get("masked")) for c in cells if not c.get("computed")) if cells else True
            ),
            "bounded_replay_stops_at_latest_needed_boundary": True,
            "no_later_ops_executed": True,
            "forecast_separate_from_recorded": True,
            "coverage_window_within_hard_limit": bool(window_cells <= MAX_CELLS),
            "labels": {
                "mass": "filtered/kept mass plus remainder equals total allowed mass within tolerance over the full query row; masked keys are excluded and never zero weights",
                "masked": "every masked cell has value null and masked true; no masked cell is reported as a real zero weight",
                "coverage": "cells cover only the displayed window; mass accounting uses the full row regardless of key window",
            },
        },
        "labels": labels,
        "warnings": warnings,
    }
    return response
