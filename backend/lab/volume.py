"""Python-authoritative activation volume, exploded operation graph, scalar
drilldown and branch-edit comparison (ticket 24).

Everything numeric is computed here from recorded control events, isolated
replay captures and the existing counterfactual edit workspace.  No tensor
reference is ever exposed to the browser: responses contain JSON numbers,
exact repr strings, coordinates, bounds and provenance labels only.

Key invariants:
* A volume grid is tokens x execution slots x feature/statistic; slots come
  from the authoritative ``Session.viewport_scope()`` graph plan so stable
  ``slot_id`` values survive graph surgery.
* Only boundaries recorded through the paused cursor are computed.  Regions
  for operations/slots/tokens not recorded yet carry ``computed: false`` and
  an explicit missing reason instead of fabricated zeros.
* Feature bins are exact half-open integer ranges ``[lo, hi)`` partitioning
  the feature axis; exact mode selects one raw coordinate; statistic mode
  aggregates finite entries and counts excluded nonfinite entries.
* Child/delta views and locked A/B comparisons are derived from isolated
  counterfactual replays (never mutate the parent session).
"""
from __future__ import annotations

import copy
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Iterable, Mapping, Sequence

import torch

from . import edits as E
from . import history as H
from . import slices as Sl

VOLUME_SCHEMA = "glassbox.v2.volume"
VOLUME_VERSION = 1

FEATURE_MODES = ("exact", "statistic", "binned")
STATISTICS = ("mean", "absmax", "min", "max", "rms", "l2")
VIEWS = ("parent", "child", "delta")

GLOBAL_OPS = {
    "embed", "final_norm", "final", "logits", "position_setup", "mask_setup",
}

MAX_CELLS = 4096
MAX_SCALAR_CELLS = 64
MAX_MATRIX_DIM = 24
MAX_TERMS = 64

_CAPTURE_CACHE_BYTES = 64 * 1024 * 1024


class _TensorLRU:
    """Byte-bounded LRU of detached CPU tensors used by volume recapture."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._items: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        self._bytes = 0

    def _size(self, t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    def get(self, key: str) -> torch.Tensor | None:
        with self._lock:
            t = self._items.get(key)
            if t is None:
                return None
            self._items.move_to_end(key)
            return t

    def put(self, key: str, tensor: torch.Tensor) -> None:
        clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
        clone.requires_grad_(False)
        size = self._size(clone)
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes = max(0, self._bytes - self._size(old))
            while self._items and self._bytes + size > self.max_bytes:
                _, victim = self._items.popitem(last=False)
                self._bytes = max(0, self._bytes - self._size(victim))
            self._items[key] = clone
            self._bytes += size


_CACHE = _TensorLRU(_CAPTURE_CACHE_BYTES)


def _json_num(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _exact(v: Any) -> str | None:
    f = _json_num(v)
    return None if f is None else repr(f)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = reason
    return Sl.SliceError(code, message, status=status, details=d)


def _event_scalar_exact(x: torch.Tensor) -> tuple[float | None, str | None, bool, bool]:
    """Return (value, exact, nonfinite, masked) for one scalar tensor value."""
    if bool(x.is_floating_point()):
        fv = float(x.to(torch.float64).item())
        if math.isnan(fv):
            return None, "nan", True, False
        if math.isinf(fv):
            neg = fv < 0
            return None, "-inf" if neg else "inf", True, bool(neg)
        return fv, repr(fv), False, False
    fv = float(x.item())
    return fv, repr(fv), False, False


def _aggregate(vec: torch.Tensor, statistic: str | None) -> dict[str, Any]:
    """Aggregate one selected feature vector (exact or derived statistic)."""
    x = vec.detach().to("cpu").reshape(-1)
    numel = int(x.numel())
    is_float = bool(x.is_floating_point())
    if numel == 0:
        return {
            "value": None, "exact": None, "nonfinite": True, "masked": False,
            "finite_count": 0, "excluded_count": 0, "numel": 0,
            "statistic": statistic, "sum": 0.0, "sum_squares": 0.0,
        }
    if statistic is None:
        if numel != 1:
            raise _err("invalid_request", "exact aggregation requires a single element", reason="exact_requires_scalar")
        v, ex, nonfinite, masked = _event_scalar_exact(x[0])
        return {
            "value": v, "exact": ex, "nonfinite": nonfinite, "masked": masked,
            "finite_count": 0 if nonfinite else 1,
            "excluded_count": 1 if nonfinite else 0,
            "numel": 1, "statistic": None,
            "sum": None if v is None else v,
            "sum_squares": None if v is None else v * v,
        }
    if statistic not in STATISTICS:
        raise _err("invalid_request", f"unknown statistic {statistic!r}", reason="invalid_statistic", allowed=list(STATISTICS))
    if is_float:
        finite_mask = torch.isfinite(x)
        finite_vals = x[finite_mask].to(torch.float64)
        finite_count = int(finite_vals.numel())
        nan_count = int(torch.isnan(x).sum().item())
        posinf_count = int(torch.isposinf(x).sum().item())
        neginf_count = int(torch.isneginf(x).sum().item())
        masked = neginf_count > 0
        excluded = numel - finite_count
    else:
        finite_vals = x.to(torch.float64)
        finite_count = numel
        nan_count = posinf_count = neginf_count = 0
        masked = False
        excluded = 0
    out: dict[str, Any] = {
        "value": None, "exact": None, "nonfinite": finite_count == 0,
        "masked": masked, "finite_count": finite_count,
        "excluded_count": excluded, "numel": numel,
        "nan_count": nan_count, "posinf_count": posinf_count,
        "neginf_count": neginf_count, "statistic": statistic,
        "sum": None, "sum_squares": None, "mean": None, "rms": None,
        "l2": None, "absmax": None, "min": None, "max": None,
    }
    if finite_count == 0:
        return out
    sum_v = float(finite_vals.sum().item())
    sumsq_v = float(finite_vals.pow(2).sum().item())
    mean_v = float(finite_vals.mean().item())
    abs_v = finite_vals.abs()
    absmax_v = float(abs_v.max().item())
    min_v = float(finite_vals.min().item())
    max_v = float(finite_vals.max().item())
    rms_v = math.sqrt(max(0.0, sumsq_v / finite_count))
    l2_v = math.sqrt(max(0.0, sumsq_v))
    if statistic == "mean":
        value = mean_v
    elif statistic == "absmax":
        value = absmax_v
    elif statistic == "min":
        value = min_v
    elif statistic == "max":
        value = max_v
    elif statistic == "rms":
        value = rms_v
    else:
        value = l2_v
    out.update({
        "value": value, "exact": repr(float(value)),
        "nonfinite": False, "sum": sum_v, "sum_squares": sumsq_v,
        "mean": mean_v, "rms": rms_v, "l2": l2_v, "absmax": absmax_v,
        "min": min_v, "max": max_v,
    })
    return out


def _formula(statistic: str | None, lo: int, hi: int, mode: str) -> str:
    rng = f"[{lo}, {hi})"
    if statistic is None:
        return f"exact raw scalar at feature {lo}; no aggregation"
    if statistic == "mean":
        return f"mean = (1 / finite_count) * sum(x_f for finite f in feature {rng}); nonfinite entries excluded and counted (float64)"
    if statistic == "absmax":
        return f"absmax = max(|x_f| for finite f in feature {rng}); nonnegative magnitude (float64)"
    if statistic == "min":
        return f"min = min(x_f for finite f in feature {rng}) (float64)"
    if statistic == "max":
        return f"max = max(x_f for finite f in feature {rng}) (float64)"
    if statistic == "rms":
        return f"rms = sqrt(mean(x_f^2 for finite f in feature {rng})) (float64)"
    return f"l2 = sqrt(sum(x_f^2 for finite f in feature {rng})) (float64)"


def _feature_bins(mode: str, feature_dim: int, bins: int, feature: int) -> tuple[list[dict[str, Any]], int, int]:
    """Return authoritative feature bins and (selected_feature, selected_bin)."""
    if feature_dim <= 0:
        raise _err("invalid_request", "tensor feature axis is empty", reason="empty_feature_axis")
    if mode not in FEATURE_MODES:
        raise _err("invalid_request", f"unknown feature_mode {mode!r}", reason="invalid_feature_mode", allowed=list(FEATURE_MODES))
    if mode == "exact":
        if feature < 0 or feature >= feature_dim:
            raise _err(
                "invalid_request",
                f"feature {feature} is outside feature axis [0, {feature_dim})",
                reason="feature_out_of_range", feature=feature, feature_dim=feature_dim,
            )
        return ([{"index": 0, "lo": feature, "hi": feature + 1, "count": 1}], feature, 0)
    if mode == "statistic":
        return ([{"index": 0, "lo": 0, "hi": feature_dim, "count": feature_dim}], 0, 0)
    want = int(bins)
    if want < 1 or want > 64:
        raise _err("invalid_request", f"bins must be between 1 and 64, got {want}", reason="invalid_bins", bins=want)
    n = max(1, min(want, feature_dim))
    edges = [int((i * feature_dim) // n) for i in range(n + 1)]
    out: list[dict[str, Any]] = []
    for i in range(n):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            raise _err("failed", "feature bin partition produced an empty range", status=500, reason="invalid_bin_partition")
        out.append({"index": i, "lo": lo, "hi": hi, "count": hi - lo})
    return out, 0, 0


def _fallback_spec(model: Any, operation: str) -> dict[str, Any]:
    d = int(getattr(model, "d", 16))
    ff = int(getattr(model, "ff", d))
    vocab = int(getattr(model, "V", d))
    if operation == "logits":
        return {"axes": ["batch", "token", "vocab"], "shape": [1, 1, vocab], "dtype": "float32", "fallback": True}
    if operation in ("q", "k", "v"):
        dh = int(getattr(model, "dh", max(1, d)))
        return {"axes": ["batch", "token", "head", "d_head"], "shape": [1, 1, 1, dh], "dtype": "float32", "fallback": True}
    if operation in ("gate_proj", "up_proj", "gate_activation", "gate_act", "act", "mlp_product"):
        return {"axes": ["batch", "token", "ff"], "shape": [1, 1, ff], "dtype": "float32", "fallback": True}
    if operation in ("scores", "mask_apply", "pattern"):
        return {"axes": ["batch", "head", "query", "key"], "shape": [1, 1, 1, 1], "dtype": "float32", "fallback": True}
    return {"axes": ["batch", "token", "hidden"], "shape": [1, 1, d], "dtype": "float32", "fallback": True}


def _event_spec(event: Mapping[str, Any] | None, model: Any, operation: str) -> dict[str, Any]:
    if event is None:
        return _fallback_spec(model, operation)
    return {
        "axes": [str(a) for a in (event.get("axes") or [])],
        "shape": [int(n) for n in (event.get("shape") or [])],
        "dtype": str(event.get("dtype") or "float32"),
        "fallback": False,
    }


def _token_axis_index(axes: Sequence[str]) -> int | None:
    for name in ("token", "query"):
        if name in axes:
            return list(axes).index(name)
    return None


def _feature_axis_index(axes: Sequence[str]) -> int:
    return max(0, len(axes) - 1)


def _base_index(axes: Sequence[str], row: int) -> list[int]:
    idx = [0 for _ in axes]
    if "batch" in axes:
        idx[list(axes).index("batch")] = 0
    ti = _token_axis_index(axes)
    if ti is not None and 0 <= ti < len(idx):
        idx[ti] = int(row)
    return idx


def _slice_cell_value(
    tensor: torch.Tensor,
    *,
    axes: Sequence[str],
    shape: Sequence[int],
    row: int,
    lo: int,
    hi: int,
    statistic: str | None,
) -> tuple[dict[str, Any], list[int], int] | None:
    """Read one token row/feature range from a captured tensor without mutation."""
    if not axes or not shape:
        return None
    rank = len(shape)
    if rank != len(axes):
        return None
    ti = _token_axis_index(axes)
    if ti is not None and not (0 <= row < int(shape[ti])):
        return None
    if ti is None and row != 0:
        return None
    fi = _feature_axis_index(axes)
    if fi >= rank or lo < 0 or hi > int(shape[fi]) or hi <= lo:
        return None
    coord = _base_index(axes, row if ti is not None else 0)
    coord[fi] = lo
    with torch.no_grad():
        x = tensor.detach().to("cpu")
        idx = _base_index(axes, row if ti is not None else 0)
        if statistic is None:
            idx[fi] = lo
            val = x[tuple(idx)]
            agg = _aggregate(val.reshape(1), None)
        else:
            idx[fi] = slice(lo, hi)
            vec = x[tuple(idx)]
            agg = _aggregate(vec, statistic)
    return agg, coord, int(coord[fi])


def _cache_key(control_id: str, kind: str, cp: H.Checkpoint, model: Any, ev: Mapping[str, Any], edit_sig: str = "") -> str:
    return "|".join([
        str(getattr(model, "workspace_id", "")), str(control_id), str(kind), str(cp.id),
        str(int(getattr(model, "version", 0))),
        str(int(ev.get("index", -1))), str(ev.get("fingerprint") or ""), str(edit_sig),
    ])


def _get_parent_tensors(
    *,
    control_id: str,
    history: Any,
    cp: H.Checkpoint,
    model: Any,
    tok: Any,
    events_by_index: Mapping[int, Mapping[str, Any]],
    up_to: int,
    budgets: Sl.SliceBudgets,
) -> dict[int, torch.Tensor]:
    wanted = sorted(int(i) for i in events_by_index.keys())
    out: dict[int, torch.Tensor] = {}
    missing: list[int] = []
    for idx in wanted:
        ev = events_by_index[idx]
        key = _cache_key(control_id, "parent", cp, model, ev)
        cached = _CACHE.get(key)
        if cached is not None:
            out[idx] = cached
        else:
            missing.append(idx)
    if missing:
        H.validate_checkpoint_compat(cp, model, tok)
        caps, _events = E.capture_events(
            cp=cp,
            model=model,
            tok=tok,
            recorded=history.event_at,
            target_indices=missing,
            up_to_event_index=min(int(up_to), max(missing)),
            budgets=budgets,
        )
        for idx in missing:
            t = caps.get(idx)
            if t is None:
                continue
            out[idx] = t
            _CACHE.put(_cache_key(control_id, "parent", cp, model, events_by_index[idx]), t)
    return out


def _edit_signature(ws: E.EditWorkspace) -> str:
    return H.canonical_hash([
        {
            "id": e.get("id"), "order": e.get("order"), "action": e.get("action"),
            "timing": e.get("timing"), "scope": e.get("scope"), "params": e.get("params"),
            "selection": e.get("selection"), "target": e.get("target"),
        }
        for e in ws.edits
    ])


def _get_child_tensors(
    *,
    control_id: str,
    history: Any,
    ws: E.EditWorkspace,
    cp: H.Checkpoint,
    model: Any,
    tok: Any,
    events_by_index: Mapping[int, Mapping[str, Any]],
    parent_tensors: Mapping[int, torch.Tensor],
    up_to: int,
    budgets: Sl.SliceBudgets,
) -> tuple[dict[int, torch.Tensor], dict[int, Mapping[str, Any]], dict[str, Any]]:
    """Capture isolated counterfactual child tensors for the requested events."""
    wanted = sorted(int(i) for i in events_by_index.keys())
    if not ws.edits:
        raise _err("invalid_request", "no active counterfactual edit child; apply an edit through the branch editor first", status=409, reason="no_active_edit")
    edit_sig = _edit_signature(ws)
    out: dict[int, torch.Tensor] = {}
    events_out: dict[int, Mapping[str, Any]] = {}
    missing: list[int] = []
    for idx in wanted:
        if idx < int(cp.event_index):
            # Earlier than the replay checkpoint: child equals parent (edits apply at/after their target).
            if idx in parent_tensors:
                out[idx] = parent_tensors[idx]
                ev = history.event_at(idx)
                if ev is not None:
                    events_out[idx] = ev
            continue
        ev = events_by_index[idx]
        key = _cache_key(control_id, "child", cp, model, ev, edit_sig)
        cached = _CACHE.get(key)
        if cached is not None:
            out[idx] = cached
        else:
            missing.append(idx)
    info: dict[str, Any] = {
        "active": True,
        "edits": len(ws.edits),
        "edit_signature": edit_sig,
        "checkpoint_id": cp.id,
        "checkpoint_event": int(cp.event_index),
    }
    if missing:
        H.validate_checkpoint_compat(cp, model, tok)
        earliest = min(int(e["target"]["event_index"]) for e in ws.edits)
        max_target = min(int(up_to), max(missing))
        required = max(0, max_target - int(cp.event_index) + 1)
        if required > budgets.max_replay_steps:
            raise _err(
                "oversized",
                f"counterfactual child capture would need {required} replay steps, above budget {budgets.max_replay_steps}",
                status=413, reason="replay_steps_budget", required_steps=required,
                max_replay_steps=int(budgets.max_replay_steps),
            )
        child: E.EditChild | None = None
        try:
            child = E.EditChild(
                cp=cp, model=model, tok=tok, recorded=history.event_at,
                edits=ws.edits, verify_until=max(0, earliest - 1),
                max_event_index=max_target, budgets=budgets,
            )
            child.set_capture_indices(set(missing))
            child.advance_to(max_target, max_steps=max(required + 8, 1))
            for idx in missing:
                t = child.captures.get(idx)
                if t is None:
                    continue
                out[idx] = t
                cev = child.events.get(idx)
                if cev is not None:
                    events_out[idx] = cev
                _CACHE.put(_cache_key(control_id, "child", cp, model, events_by_index[idx], edit_sig), t)
            info.update({
                "computed_through_event": int(child.computed_through_event),
                "status": child.status,
                "captured": sorted(int(i) for i in child.captures.keys()),
                "first_diverged_event": child.run.diverged_at,
            })
        finally:
            if child is not None:
                try:
                    child.close()
                except Exception:
                    pass
    else:
        info["computed_through_event"] = int(up_to)
    return out, events_out, info


def _scope_copy(session: Any) -> dict[str, Any]:
    try:
        scope = session.viewport_scope()
    except Exception:
        scope = {}
    return copy.deepcopy(scope)


def _binding(rec: Any, session: Any, history: Any, view: str) -> dict[str, Any]:
    scope = _scope_copy(session)
    return {
        "control_id": rec.id,
        "revision": int(rec.revision),
        "session_revision": int(session.revision),
        "compute_revision": int(rec.compute_revision),
        "cursor": rec.cursor,
        "run_id": rec.run_id,
        "branch": int(rec.branch if rec.branch is not None else 0),
        "sequence": rec.sequence,
        "state": rec.state,
        "paused": bool(rec.state in ("ready", "paused") and not rec.closed),
        "closed": bool(rec.closed),
        "view": view,
        "recorded_through_event": int(history.next_index) - 1,
        "event_total": int(history.next_index),
        "event_floor": int(history.event_floor),
        "scope": scope,
    }


def _normalize_spec(req: Mapping[str, Any], *, default_operation: str = "resid_post") -> dict[str, Any]:
    operation = str(req.get("operation") or default_operation).strip()
    if not operation or len(operation) > 128:
        raise _err("invalid_request", "operation must be a non-empty name", reason="invalid_operation")
    view = str(req.get("view") or "parent")
    if view not in VIEWS:
        raise _err("invalid_request", f"unknown view {view!r}", reason="invalid_view", allowed=list(VIEWS))
    mode = str(req.get("feature_mode") or "statistic")
    statistic = str(req.get("statistic") or "mean")
    if statistic not in STATISTICS:
        raise _err("invalid_request", f"unknown statistic {statistic!r}", reason="invalid_statistic", allowed=list(STATISTICS))
    try:
        feature = int(req.get("feature") if req.get("feature") is not None else 0)
        bins = int(req.get("bins") if req.get("bins") is not None else 8)
    except Exception:
        raise _err("invalid_request", "feature and bins must be integers", reason="invalid_integer")
    slot = req.get("slot")
    if slot is not None:
        try:
            slot = int(slot)
        except Exception:
            raise _err("invalid_request", "slot must be an integer or null", reason="invalid_slot")
    return {
        "operation": operation,
        "slot": slot,
        "feature_mode": mode,
        "feature": feature,
        "bins": bins,
        "statistic": statistic,
        "view": view,
    }


def _grid_slots(plan: Sequence[Mapping[str, Any]], operation: str, slot_filter: int | None) -> list[dict[str, Any]]:
    if operation in GLOBAL_OPS:
        slots = [{"slot": -1, "slot_id": "global", "source": -1, "occurrence": 0, "slot_index": 0}]
    else:
        slots = [
            {
                "slot": int(p.get("slot", i)),
                "slot_id": str(p.get("slot_id") or f"slot-{i}"),
                "source": int(p.get("source", i)),
                "occurrence": int(p.get("occurrence", 0)),
                "slot_index": i,
            }
            for i, p in enumerate(plan)
        ]
    if slot_filter is not None:
        matches = [s for s in slots if int(s["slot"]) == int(slot_filter)]
        if not matches:
            raise _err(
                "invalid_request",
                f"slot {slot_filter} is not in the current authoritative graph plan",
                reason="invalid_slot", slot=int(slot_filter),
                available_slots=[int(s["slot"]) for s in slots],
            )
        slots = [matches[0]]
    return slots


def _operation_events(history: Any, operation: str) -> dict[int, list[Mapping[str, Any]]]:
    per_slot: dict[int, list[Mapping[str, Any]]] = {}
    for ev in list(history.events):
        if str(ev.get("operation")) != operation or not Sl.event_is_tensor(ev):
            continue
        slot = int(ev.get("slot", -1))
        per_slot.setdefault(slot, []).append(ev)
    return per_slot


def _token_record(tok: Any, session: Any, i: int, t: Mapping[str, Any]) -> dict[str, Any]:
    tid = int(t.get("id", -1))
    text = ""
    piece = ""
    try:
        text = str(tok.text(tid))
    except Exception:
        text = str(tid)
    try:
        piece = str(tok.piece(tid))
    except Exception:
        piece = text
    try:
        pos = float(session.eff_pos(i))
    except Exception:
        pos = None
    return {
        "index": int(i), "uid": int(t.get("uid", 0)), "id": tid,
        "text": text, "piece": piece, "pos": pos,
        "src": t.get("src"), "hidden": bool(t.get("hidden", False)),
        "custom_pos": bool(t.get("custom_pos", False)),
    }


def build_volume(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    raw_req: Mapping[str, Any],
    default_operation: str = "resid_post",
) -> dict[str, Any]:
    spec = _normalize_spec(raw_req, default_operation=default_operation)
    operation = spec["operation"]
    view = spec["view"]
    ws = rec.edit_workspace
    if view in ("child", "delta"):
        if ws is None or not ws.edits:
            raise _err("invalid_request", "no active counterfactual edit child for child/delta volume view", status=409, reason="no_active_edit")
    binding = _binding(rec, session, history, view)
    plan = list(binding["scope"].get("graph_plan") or [])
    slots = _grid_slots(plan, operation, spec["slot"])
    per_slot_events = _operation_events(history, operation)
    # Recorded event spec determines authoritative axes/shape when available.
    first_event = None
    for s in slots:
        evs = per_slot_events.get(int(s["slot"]))
        if evs:
            first_event = evs[-1]
            break
    if first_event is None:
        for evs in per_slot_events.values():
            if evs:
                first_event = evs[-1]
                break
    event_spec = _event_spec(first_event, model, operation)
    axes = event_spec["axes"]
    shape = event_spec["shape"]
    feature_dim = int(shape[-1]) if shape and axes else 0
    if feature_dim <= 0:
        event_spec = _fallback_spec(model, operation)
        axes = event_spec["axes"]
        shape = event_spec["shape"]
        feature_dim = int(shape[-1])
    bins, selected_feature, selected_bin = _feature_bins(spec["feature_mode"], feature_dim, spec["bins"], spec["feature"])
    mode = spec["feature_mode"]
    statistic = None if mode == "exact" else spec["statistic"]
    feature_axis = _feature_axis_index(axes)
    feature_name = str(axes[feature_axis]) if axes else "feature"
    has_recorded_tensor = any(Sl.event_is_tensor(ev) for ev in list(history.events))
    tokens = [_token_record(tok, session, i, t) for i, t in enumerate(session.ctx)] if has_recorded_tensor else []
    # Map latest recorded event containing each token uid for each slot.
    event_for_cell: dict[tuple[int, int], tuple[Mapping[str, Any], int]] = {}
    slot_has_event: dict[int, bool] = {}
    for s in slots:
        slot = int(s["slot"])
        evs = per_slot_events.get(slot, [])
        slot_has_event[slot] = bool(evs)
        for ev in evs:
            uids = [int(u) for u in (ev.get("token_uids") or [])]
            for row, uid in enumerate(uids):
                event_for_cell[(slot, uid)] = (ev, row)
    # Collect cells: everything is determined by recorded events only.
    cell_plans: list[dict[str, Any]] = []
    events_needed: dict[int, Mapping[str, Any]] = {}
    for s in slots:
        slot = int(s["slot"])
        for t in tokens:
            uid = int(t["uid"])
            hit = event_for_cell.get((slot, uid))
            ev = hit[0] if hit else None
            row = hit[1] if hit else None
            for b in bins:
                zkey = (
                    f"f{selected_feature}" if mode == "exact"
                    else (f"stat:{statistic}" if mode == "statistic" else f"bin:{b['index']}:{spec['bins']}")
                )
                cid = f"vol|{operation}|slot:{s['slot_id']}|tok:{uid}|z:{zkey}"
                base_cell: dict[str, Any] = {
                    "id": cid,
                    "operation": operation,
                    "token_index": int(t["index"]),
                    "token_uid": uid,
                    "token_id": int(t["id"]),
                    "token_text": t["text"],
                    "token_piece": t["piece"],
                    "token_pos": t["pos"],
                    "slot_index": int(s["slot_index"]),
                    "slot": slot,
                    "slot_id": str(s["slot_id"]),
                    "source_layer": int(s["source"]),
                    "occurrence": int(s["occurrence"]),
                    "z_index": int(b["index"]),
                    "z_key": zkey,
                    "feature_mode": mode,
                    "feature_axis": feature_name,
                    "feature_index": int(selected_feature) if mode == "exact" else int(b["lo"]),
                    "bin_index": int(b["index"]),
                    "bin_lo": int(b["lo"]),
                    "bin_hi": int(b["hi"]),
                    "bin_count": int(len(bins)),
                    "statistic": statistic,
                    "selected_feature": int(selected_feature) if mode == "exact" else None,
                    "selected_bin": int(selected_bin) if mode == "exact" else None,
                    "event_index": int(ev["index"]) if ev is not None else None,
                    "event_fingerprint": str(ev.get("fingerprint")) if ev is not None else None,
                    "event_token_row": int(row) if row is not None else None,
                    "axes": list(axes),
                    "shape": list(shape),
                    "dtype": str(ev.get("dtype") or event_spec["dtype"]) if ev is not None else str(event_spec["dtype"]),
                    "computed": False,
                    "missing": True,
                    "missing_reason": None,
                    "future": False,
                    "value": None,
                    "exact": None,
                    "nonfinite": False,
                    "masked": False,
                    "derived": statistic is not None,
                    "aggregation": _formula(statistic, int(b["lo"]), int(b["hi"]), mode),
                    "units": Sl.units_for_operation(operation, str(ev.get("dtype") or event_spec["dtype"]) if ev is not None else str(event_spec["dtype"])),
                }
                if ev is None:
                    if not slot_has_event.get(slot, False):
                        base_cell["missing_reason"] = "uncomputed_future_slot_or_operation"
                        base_cell["future"] = True
                    else:
                        base_cell["missing_reason"] = "token_not_in_recorded_pass"
                        base_cell["future"] = True
                else:
                    events_needed[int(ev["index"])] = ev
                cell_plans.append({"base": base_cell, "event": ev, "row": row, "lo": int(b["lo"]), "hi": int(b["hi"]), "b": b})
    if len(cell_plans) > MAX_CELLS:
        raise _err(
            "oversized",
            f"activation volume has {len(cell_plans)} cells, above the {MAX_CELLS}-cell budget; reduce tokens/slots/bins",
            status=413, reason="volume_cell_budget", cells=len(cell_plans), max_cells=MAX_CELLS,
        )
    # Validate replay budgets for all needed events before any replay.
    cp = None
    if events_needed:
        earliest = min(events_needed.keys())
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
        for idx, ev in events_needed.items():
            Sl.validate_event_budget(ev, budgets)
        required = max(0, max(events_needed.keys()) - int(cp.event_index))
        if required > budgets.max_replay_steps:
            raise _err(
                "oversized",
                f"volume recapture would need {required} replay steps, above budget {budgets.max_replay_steps}",
                status=413, reason="replay_steps_budget", required_steps=required,
                max_replay_steps=int(budgets.max_replay_steps),
            )
    parent_tensors: dict[int, torch.Tensor] = {}
    child_tensors: dict[int, torch.Tensor] = {}
    child_events: dict[int, Mapping[str, Any]] = {}
    child_info: dict[str, Any] | None = None
    if events_needed and cp is not None:
        parent_tensors = _get_parent_tensors(
            control_id=control_id, history=history, cp=cp, model=model, tok=tok,
            events_by_index=events_needed, up_to=max(events_needed.keys()), budgets=budgets,
        )
        if view in ("child", "delta"):
            assert ws is not None
            child_tensors, child_events, child_info = _get_child_tensors(
                control_id=control_id, history=history, ws=ws, cp=cp, model=model, tok=tok,
                events_by_index=events_needed, parent_tensors=parent_tensors,
                up_to=max(events_needed.keys()), budgets=budgets,
            )
    cells: list[dict[str, Any]] = []
    domains = {"min": None, "max": None, "absmax": None}
    for item in cell_plans:
        cell = item["base"]
        ev = item["event"]
        row = item["row"]
        if ev is not None and row is not None:
            idx = int(ev["index"])
            pt = parent_tensors.get(idx)
            if pt is not None:
                res = _slice_cell_value(
                    pt, axes=[str(a) for a in (ev.get("axes") or axes)],
                    shape=[int(n) for n in (ev.get("shape") or shape)],
                    row=int(row), lo=item["lo"], hi=item["hi"], statistic=statistic,
                )
                if res is not None:
                    agg, coord, feat = res
                    cell.update({
                        "computed": True, "missing": False, "missing_reason": None, "future": False,
                        "value": agg.get("value"), "exact": agg.get("exact"),
                        "nonfinite": bool(agg.get("nonfinite")), "masked": bool(agg.get("masked")),
                        "coord": coord,
                        "finite_count": int(agg.get("finite_count", 0)),
                        "excluded_count": int(agg.get("excluded_count", 0)),
                        "terms_count": int(agg.get("numel", 0)),
                        "sum": agg.get("sum"), "sum_squares": agg.get("sum_squares"),
                        "mean": agg.get("mean"), "rms": agg.get("rms"),
                        "l2": agg.get("l2"), "absmax": agg.get("absmax"),
                        "min": agg.get("min"), "max": agg.get("max"),
                        "parent_value": agg.get("value"), "parent_exact": agg.get("exact"),
                    })
                    ev_axes = [str(a) for a in (ev.get("axes") or axes)]
                    if view in ("child", "delta"):
                        ct = child_tensors.get(idx)
                        cev = child_events.get(idx, ev)
                        caxes = [str(a) for a in (cev.get("axes") or ev_axes)]
                        cshape = [int(n) for n in (cev.get("shape") or ev.get("shape") or shape)]
                        if ct is None:
                            cell.update({
                                "computed": False, "missing": True,
                                "missing_reason": "child_not_computed",
                                "child_value": None, "child_exact": None,
                                "delta": None, "delta_exact": None, "changed": None,
                            })
                        else:
                            cres = _slice_cell_value(
                                ct, axes=caxes, shape=cshape, row=int(row),
                                lo=item["lo"], hi=item["hi"], statistic=statistic,
                            )
                            if cres is None:
                                cell.update({
                                    "computed": False, "missing": True,
                                    "missing_reason": "child_coordinate_unavailable",
                                    "child_value": None, "child_exact": None,
                                    "delta": None, "delta_exact": None, "changed": None,
                                })
                            else:
                                cagg, ccoord, cfeat = cres
                                pv, cv = agg.get("value"), cagg.get("value")
                                delta = None
                                delta_exact = None
                                changed = None
                                if (view == "delta" or view == "child"):
                                    # delta is always derived in float64 from finite values only
                                    if isinstance(pv, (int, float)) and isinstance(cv, (int, float)) and math.isfinite(float(pv)) and math.isfinite(float(cv)):
                                        d = float(cv) - float(pv)
                                        delta = d
                                        delta_exact = repr(d)
                                        changed = bool(d != 0.0)
                                    elif pv is None and cv is None:
                                        changed = bool(agg.get("exact") != cagg.get("exact"))
                                    else:
                                        changed = True
                                if view == "child":
                                    cell.update({
                                        "value": cagg.get("value"), "exact": cagg.get("exact"),
                                        "nonfinite": bool(cagg.get("nonfinite")), "masked": bool(cagg.get("masked")),
                                        "coord": ccoord,
                                        "finite_count": int(cagg.get("finite_count", 0)),
                                        "excluded_count": int(cagg.get("excluded_count", 0)),
                                        "sum": cagg.get("sum"), "sum_squares": cagg.get("sum_squares"),
                                        "mean": cagg.get("mean"), "rms": cagg.get("rms"),
                                        "l2": cagg.get("l2"), "absmax": cagg.get("absmax"),
                                        "min": cagg.get("min"), "max": cagg.get("max"),
                                    })
                                elif view == "delta":
                                    cell.update({
                                        "value": delta, "exact": delta_exact,
                                        "nonfinite": bool(delta is None and not (pv is None and cv is None)),
                                        "masked": False,
                                        "coord": coord,
                                    })
                                cell.update({
                                    "parent_value": pv, "parent_exact": agg.get("exact"),
                                    "child_value": cv, "child_exact": cagg.get("exact"),
                                    "delta": delta, "delta_exact": delta_exact,
                                    "changed": changed,
                                    "child_event_fingerprint": str(cev.get("fingerprint")) if cev else None,
                                    "child_event_index": int(cev.get("index")) if cev is not None and cev.get("index") is not None else idx,
                                })
                    v = cell.get("value")
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        fv = float(v)
                        if domains["min"] is None or fv < domains["min"]:
                            domains["min"] = fv
                        if domains["max"] is None or fv > domains["max"]:
                            domains["max"] = fv
                        if domains["absmax"] is None or abs(fv) > domains["absmax"]:
                            domains["absmax"] = abs(fv)
        cells.append(cell)
    computed_cells = sum(1 for c in cells if c.get("computed"))
    missing_cells = len(cells) - computed_cells
    reason_counts: dict[str, int] = {}
    for c in cells:
        if not c.get("computed"):
            r = str(c.get("missing_reason") or "missing")
            reason_counts[r] = reason_counts.get(r, 0) + 1
    used_events: dict[int, dict[str, Any]] = {}
    for c in cells:
        if c.get("event_index") is not None:
            idx = int(c["event_index"])
            if idx not in used_events:
                ev = events_needed.get(idx)
                if ev is None:
                    ev = history.event_at(idx)
                if ev is not None:
                    used_events[idx] = {
                        "event_index": idx, "operation": ev.get("operation"),
                        "slot": ev.get("slot"), "slot_id": next((s["slot_id"] for s in slots if int(s["slot"]) == int(ev.get("slot", -1))), None),
                        "source_layer": ev.get("source_layer"), "occurrence": ev.get("occurrence"),
                        "fingerprint": ev.get("fingerprint"), "shape": ev.get("shape"), "axes": ev.get("axes"),
                    }
    response = {
        "schema": VOLUME_SCHEMA,
        "version": VOLUME_VERSION,
        "ok": True,
        **binding,
        "spec": {**spec, "feature_dim": feature_dim},
        "labels": {
            "values": (
                "replay-derived exact tensor values from isolated verified parent replay"
                if view == "parent" else
                "counterfactual isolated child replay values (parent untouched)"
                if view == "child" else
                "signed delta = child - parent in float64 (derived from isolated counterfactual replay; parent untouched)"
            ),
            "aggregation": (
                "exact raw scalar selected feature; no aggregation" if mode == "exact" else
                f"{statistic} over finite feature entries; nonfinite entries excluded and counted; histogram/bin bounds are exact half-open integer [lo, hi) ranges"
            ),
            "missing": "uncomputed regions are explicit missing cells with no fabricated zero value; future slots/operations are not executed until stepped",
            "scope": "bound to authoritative Session.viewport_scope() revision, graph plan slot_ids and recorded control cursor",
            "axis_token": "token axis: context token index (uid is identity; repeated texts keep distinct uids)",
            "axis_slot": "execution slot axis: ordered graph plan slot (slot_id stable across graph surgery; source layer + occurrence shown)",
            "axis_feature": "feature axis: last tensor axis; exact selects one feature index, binned partitions integers into half-open [lo, hi) bins, statistic aggregates finite entries",
        },
        "axes": {
            "token": tokens,
            "slot": [
                {
                    "index": int(s["slot_index"]), "slot": int(s["slot"]), "slot_id": str(s["slot_id"]),
                    "source_layer": int(s["source"]), "occurrence": int(s["occurrence"]),
                    "has_recorded_event": bool(slot_has_event.get(int(s["slot"]), False)),
                }
                for s in slots
            ],
            "feature": {
                "axis": feature_name, "axis_index": int(feature_axis), "dim": int(feature_dim),
                "mode": mode, "statistic": statistic,
                "selected_feature": int(selected_feature) if mode == "exact" else None,
                "bins_requested": int(spec["bins"]), "bin_count": len(bins),
                "bounds_rule": (
                    "exact raw feature coordinate [f, f+1)" if mode == "exact" else
                    "single aggregate range over whole feature axis [0, dim)" if mode == "statistic" else
                    "contiguous half-open integer ranges [lo, hi) partitioning [0, dim)"
                ),
                "bins": bins,
            },
            "value": {
                "axis": "signed_activation", "signed": True, "zero_baseline": 0.0,
                "units": Sl.units_for_operation(operation),
                "height_or_color": "signed value (negative below zero plane)",
            },
        },
        "domains": {
            **domains, "zero": 0.0,
            "signed": bool(domains["min"] is not None and domains["min"] < 0),
        },
        "stats": {
            "total_cells": len(cells), "computed_cells": computed_cells,
            "missing_cells": missing_cells, "missing_reasons": reason_counts,
            "tokens": len(tokens), "slots": len(slots), "feature_bins": len(bins),
        },
        "events_used": [used_events[i] for i in sorted(used_events)],
        "cells": cells,
    }
    if view in ("child", "delta"):
        response["edit_compare"] = {
            "active": True,
            "edits": len(ws.edits) if ws is not None else 0,
            "edit_signature": _edit_signature(ws) if ws is not None else None,
            "child": copy.deepcopy(child_info),
            "parent_untouched": True,
        }
    return response


def build_compare(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    a_request: Mapping[str, Any],
    b_request: Mapping[str, Any],
) -> dict[str, Any]:
    """Locked A/B comparison: both volumes recomputed in Python and delta B - A."""
    a = build_volume(
        control_id=control_id, rec=rec, history=history, session=session,
        model=model, tok=tok, budgets=budgets, raw_req=a_request,
    )
    b = build_volume(
        control_id=control_id, rec=rec, history=history, session=session,
        model=model, tok=tok, budgets=budgets, raw_req=b_request,
    )
    if a["spec"].get("operation") != b["spec"].get("operation"):
        raise _err(
            "invalid_request", "locked A and B must inspect the same operation to compare cells",
            reason="operation_mismatch", a_operation=a["spec"].get("operation"), b_operation=b["spec"].get("operation"),
        )
    b_by_id = {c["id"]: c for c in b["cells"]}
    cells: list[dict[str, Any]] = []
    domains = {"min": None, "max": None, "absmax": None}
    changed_count = 0
    for ac in a["cells"]:
        bc = b_by_id.get(ac["id"])
        a_val = ac.get("value") if ac.get("computed") else None
        b_val = bc.get("value") if bc is not None and bc.get("computed") else None
        delta = None
        delta_exact = None
        changed = None
        if isinstance(a_val, (int, float)) and isinstance(b_val, (int, float)) and math.isfinite(float(a_val)) and math.isfinite(float(b_val)):
            delta = float(b_val) - float(a_val)
            delta_exact = repr(delta)
            changed = bool(delta != 0.0)
        elif ac.get("computed") and bc is not None and bc.get("computed"):
            changed = bool(ac.get("exact") != bc.get("exact"))
        if changed:
            changed_count += 1
        computed = bool(ac.get("computed") and bc is not None and bc.get("computed"))
        missing_reason = None
        if not ac.get("computed"):
            missing_reason = ac.get("missing_reason") or "a_uncomputed"
        elif bc is None:
            missing_reason = "b_missing_cell"
        elif not bc.get("computed"):
            missing_reason = bc.get("missing_reason") or "b_uncomputed"
        elif delta is None and changed is None:
            missing_reason = "nonfinite_or_unavailable_delta"
        cell = {
            **{k: ac.get(k) for k in (
                "id", "operation", "token_index", "token_uid", "token_id", "token_text",
                "slot_index", "slot", "slot_id", "source_layer", "occurrence",
                "z_index", "z_key", "feature_mode", "feature_index", "bin_index",
                "bin_lo", "bin_hi", "bin_count", "statistic", "event_index", "coord",
            )},
            "computed": computed,
            "missing": not computed,
            "missing_reason": missing_reason,
            "a_computed": bool(ac.get("computed")),
            "b_computed": bool(bc is not None and bc.get("computed")),
            "a_value": a_val, "a_exact": ac.get("exact"),
            "b_value": b_val, "b_exact": bc.get("exact") if bc is not None else None,
            "value": delta, "exact": delta_exact,
            "delta": delta, "delta_exact": delta_exact, "changed": changed,
            "nonfinite": bool((not computed) or (delta is None and changed is not False)),
            "derived": True,
            "aggregation": "delta = B - A in float64; finite pairs only; A and B each computed by Python volume response",
            "a_missing_reason": ac.get("missing_reason"),
            "b_missing_reason": bc.get("missing_reason") if bc is not None else "b_missing_cell",
            "edit_compare": {
                "a": a.get("edit_compare"), "b": b.get("edit_compare"),
            },
        }
        if delta is not None:
            if domains["min"] is None or delta < domains["min"]:
                domains["min"] = delta
            if domains["max"] is None or delta > domains["max"]:
                domains["max"] = delta
            if domains["absmax"] is None or abs(delta) > domains["absmax"]:
                domains["absmax"] = abs(delta)
        cells.append(cell)
    # include B-only cells as missing A (for completeness if slot sets differ)
    a_ids = {c["id"] for c in a["cells"]}
    for bc in b["cells"]:
        if bc["id"] in a_ids:
            continue
        cells.append({
            **{k: bc.get(k) for k in (
                "id", "operation", "token_index", "token_uid", "token_id", "token_text",
                "slot_index", "slot", "slot_id", "source_layer", "occurrence",
                "z_index", "z_key", "feature_mode", "feature_index", "bin_index",
                "bin_lo", "bin_hi", "bin_count", "statistic", "event_index",
            )},
            "computed": False, "missing": True, "missing_reason": "a_missing_cell",
            "a_computed": False, "b_computed": bool(bc.get("computed")),
            "a_value": None, "a_exact": None,
            "b_value": bc.get("value") if bc.get("computed") else None,
            "b_exact": bc.get("exact"), "value": None, "exact": None,
            "delta": None, "delta_exact": None, "changed": None, "nonfinite": True,
            "derived": True, "aggregation": "delta = B - A unavailable (A cell missing)",
            "a_missing_reason": "a_missing_cell", "b_missing_reason": bc.get("missing_reason"),
        })
    a_keys = {k: a.get(k) for k in ("spec", "labels", "edit_compare", "recorded_through_event", "cursor", "revision")}
    b_keys = {k: b.get(k) for k in ("spec", "labels", "edit_compare", "recorded_through_event", "cursor", "revision")}
    base = {k: a.get(k) for k in a.keys() if k not in ("cells", "spec", "labels", "domains", "stats", "events_used", "axes", "edit_compare", "view")}
    return {
        **base,
        "hidden_view": "delta",
        "spec": {
            "operation": a["spec"].get("operation"),
            "a": a_keys["spec"], "b": b_keys["spec"],
            "comparison": "locked_A_B_delta_B_minus_A",
        },
        "labels": {
            "values": "delta = B - A in float64 from two Python-authoritative volume computations (locked A/B); nonfinite or uncomputed cells are explicit missing",
            "a": "locked A volume values", "b": "locked B volume values",
        },
        "axes": a["axes"],
        "domains": {**domains, "zero": 0.0, "signed": bool(domains["min"] is not None and domains["min"] < 0)},
        "stats": {
            "total_cells": len(cells),
            "computed_cells": sum(1 for c in cells if c.get("computed")),
            "missing_cells": sum(1 for c in cells if not c.get("computed")),
            "changed_cells": changed_count,
            "tokens": len(a["axes"]["token"]),
            "slots": len(a["axes"]["slot"]),
            "feature_bins": len(a["axes"]["feature"]["bins"]),
        },
        "a": {**a_keys, "domains": a.get("domains"), "stats": a.get("stats"), "axes": a.get("axes")},
        "b": {**b_keys, "domains": b.get("domains"), "stats": b.get("stats"), "axes": b.get("axes")},
        "cells": cells,
    }


def build_graph(
    *,
    rec: Any,
    history: Any,
    session: Any,
    raw_req: Mapping[str, Any],
) -> dict[str, Any]:
    binding = _binding(rec, session, history, "parent")
    plan = list(binding["scope"].get("graph_plan") or [])
    slot_filter = raw_req.get("slot")
    if slot_filter is not None:
        try:
            slot_filter = int(slot_filter)
        except Exception:
            raise _err("invalid_request", "slot must be an integer or null", reason="invalid_slot")
    op_filter = raw_req.get("operation")
    if op_filter is not None:
        op_filter = str(op_filter).strip() or None
    slot_meta = {
        int(p.get("slot", i)): {
            "slot": int(p.get("slot", i)),
            "slot_id": str(p.get("slot_id") or f"slot-{i}"),
            "source": int(p.get("source", i)),
            "occurrence": int(p.get("occurrence", 0)),
            "slot_index": i,
        }
        for i, p in enumerate(plan)
    }
    slot_meta[-1] = {"slot": -1, "slot_id": "global", "source": -1, "occurrence": 0, "slot_index": len(plan)}
    events = [ev for ev in list(history.events) if Sl.event_is_tensor(ev)]
    if slot_filter is not None:
        events = [ev for ev in events if int(ev.get("slot", -1)) == slot_filter]
    if op_filter is not None:
        events = [ev for ev in events if str(ev.get("operation")) == op_filter]
    if len(events) > 1200:
        raise _err(
            "oversized",
            f"operation graph has {len(events)} recorded nodes; choose a slot or operation filter",
            status=413, reason="graph_node_budget", nodes=len(events), max_nodes=1200,
        )
    # Full map for resolving parent addresses even outside a slot filter.
    all_by_addr: dict[str, Mapping[str, Any]] = {}
    all_by_index: dict[int, Mapping[str, Any]] = {}
    for ev in history.events:
        all_by_index[int(ev["index"])] = ev
        if Sl.event_is_tensor(ev) and ev.get("address"):
            all_by_addr[str(ev["address"])] = ev
    nodes: list[dict[str, Any]] = []
    id_by_addr: dict[str, str] = {}
    id_by_index: dict[int, str] = {}
    for ev in events:
        idx = int(ev["index"])
        addr = str(ev.get("address") or f"evt:{idx}")
        nid = f"evt:{idx}:{addr}" if addr in id_by_addr.values() else addr
        if any(n["id"] == nid for n in nodes):
            nid = f"evt:{idx}:{addr}"
        slot = int(ev.get("slot", -1))
        meta = slot_meta.get(slot, {"slot": slot, "slot_id": f"slot-{slot}", "source": int(ev.get("source_layer", slot)), "occurrence": int(ev.get("occurrence", 0)), "slot_index": slot})
        parents_raw = [str(p) for p in (ev.get("input_parents") or []) if p]
        node = {
            "id": nid,
            "event_index": idx,
            "operation": str(ev.get("operation")),
            "phase": ev.get("phase"),
            "stage": ev.get("stage"),
            "slot": slot,
            "slot_index": int(meta["slot_index"]),
            "slot_id": str(meta["slot_id"]),
            "source_layer": int(ev.get("source_layer", slot)),
            "occurrence": int(ev.get("occurrence", 0)),
            "address": ev.get("address"),
            "dtype": ev.get("dtype"),
            "axes": [str(a) for a in (ev.get("axes") or [])],
            "shape": [int(n) for n in (ev.get("shape") or [])],
            "token_uids": [int(u) for u in (ev.get("token_uids") or [])],
            "fingerprint": ev.get("fingerprint"),
            "computed": True,
            "recorded": True,
            "category": _node_category(str(ev.get("operation"))),
            "parents": [],
            "parent_refs": parents_raw,
            "external_parents": [],
            "children": [],
        }
        id_by_addr[str(ev.get("address"))] = nid
        id_by_index[idx] = nid
        nodes.append(node)
    node_by_id = {n["id"]: n for n in nodes}
    edges: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for node in nodes:
        parents: list[str] = []
        for raw in node["parent_refs"]:
            resolved = id_by_addr.get(raw)
            if resolved is not None and resolved in node_by_id:
                parents.append(resolved)
                node["children"] = []  # placeholder touched below
                edges.append({
                    "parent": resolved, "child": node["id"],
                    "parent_event_index": int(node_by_id[resolved]["event_index"]),
                    "child_event_index": int(node["event_index"]),
                    "kind": "input_parent", "external": False,
                })
                continue
            parent_ev = all_by_addr.get(raw)
            if parent_ev is not None:
                pid = id_by_index.get(int(parent_ev["index"]))
                if pid is not None and pid in node_by_id:
                    parents.append(pid)
                    edges.append({
                        "parent": pid, "child": node["id"],
                        "parent_event_index": int(node_by_id[pid]["event_index"]),
                        "child_event_index": int(node["event_index"]),
                        "kind": "input_parent", "external": False,
                    })
                    continue
                # Resolved in recorded history but outside the selected filter.
                ext = {
                    "id": f"ext:{int(parent_ev['index'])}:{raw}",
                    "event_index": int(parent_ev["index"]),
                    "operation": str(parent_ev.get("operation")),
                    "slot": int(parent_ev.get("slot", -1)),
                    "slot_id": slot_meta.get(int(parent_ev.get("slot", -1)), {}).get("slot_id", "external"),
                    "address": raw,
                }
                node["external_parents"].append(ext)
                parents.append(ext["id"])
                edges.append({
                    "parent": ext["id"], "child": node["id"],
                    "parent_event_index": ext["event_index"], "child_event_index": int(node["event_index"]),
                    "kind": "input_parent", "external": True, "parent_operation": ext["operation"],
                })
                continue
            ref = {"address": raw, "event_index": None, "reason": "parent_not_recorded_up_to_cursor"}
            node["external_parents"].append(ref)
            parents.append(raw)
            unresolved.append({"child": node["id"], "child_event_index": int(node["event_index"]), **ref})
        node["parents"] = parents
    # Populate children lists (including external placeholder ids only if node exists).
    children_by_id: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for e in edges:
        if e["parent"] in children_by_id:
            if e["child"] not in children_by_id[e["parent"]]:
                children_by_id[e["parent"]].append(e["child"])
    for n in nodes:
        n["children"] = children_by_id.get(n["id"], [])
    # Per-slot ordered operation index for UI exploded block exploration.
    slots_out = []
    for slot, meta in sorted(slot_meta.items(), key=lambda kv: (kv[0] < 0, kv[1]["slot_index"])):
        slot_nodes = [n for n in nodes if n["slot"] == slot]
        slots_out.append({
            **meta,
            "events": len(slot_nodes),
            "operations": [n["operation"] for n in slot_nodes],
        })
    return {
        "schema": VOLUME_SCHEMA,
        "version": VOLUME_VERSION,
        "ok": True,
        **binding,
        "filters": {"slot": slot_filter, "operation": op_filter},
        "labels": {
            "nodes": "actual recorded Python operation boundaries with stable addresses (not inferred/decorative nodes)",
            "edges": "directed parent -> child links from recorded input_parents; external parents refer to recorded boundaries outside the slot filter",
            "future": "nodes beyond the paused cursor are absent/uncomputed; no future operation is synthesized",
        },
        "slots": slots_out,
        "nodes": nodes,
        "edges": edges,
        "unresolved_parents": unresolved,
        "counts": {
            "nodes": len(nodes), "edges": len(edges),
            "external_edges": sum(1 for e in edges if e.get("external")),
            "unresolved_parents": len(unresolved),
            "recorded_through_event": int(history.next_index) - 1,
        },
    }


def _node_category(op: str) -> str:
    if op in ("embed", "final", "final_norm", "logits"):
        return "io"
    if op in ("q_proj", "q_reshape", "rope_q", "q", "k_proj", "k_reshape", "rope_k", "k",
              "v_proj", "v_reshape", "v", "kv_expand_k", "kv_expand_v", "scores",
              "mask_apply", "softmax", "pattern", "value_mix", "z", "o_proj", "attn_out"):
        return "attention"
    if op in ("gate_proj", "up_proj", "gate_activation", "mlp_product", "act", "down_proj", "mlp_out"):
        return "mlp"
    if op in ("attn_add", "resid_pre", "resid_mid", "resid_post", "mlp_add"):
        return "residual"
    if op in ("input_norm", "post_attention_norm", "position_setup", "mask_setup"):
        return "control"
    return "other"


def _resolve_scalar_event(
    *,
    history: Any,
    raw_req: Mapping[str, Any],
    default_operation: str,
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    operation = str(raw_req.get("operation") or default_operation)
    event_index = raw_req.get("event_index")
    ev: Mapping[str, Any] | None = None
    if event_index is not None:
        try:
            idx = int(event_index)
        except Exception:
            raise _err("invalid_request", "event_index must be an integer", reason="invalid_event_index")
        ev = history.event_at(idx)
        if ev is None:
            if idx >= int(history.next_index):
                raise _err("event_not_recorded", f"event {idx} has not been recorded", status=409, reason="event_not_recorded", event_index=idx, event_total=int(history.next_index))
            raise _err("evicted", f"event {idx} was evicted from the bounded history index", status=409, reason="event_evicted", event_index=idx, event_floor=int(history.event_floor))
    else:
        slot = raw_req.get("slot")
        token_uid = raw_req.get("token_uid")
        token_index = raw_req.get("token_index")
        matches = []
        for cand in list(history.events):
            if str(cand.get("operation")) != operation or not Sl.event_is_tensor(cand):
                continue
            if slot is not None and int(cand.get("slot", -1)) != int(slot):
                continue
            uids = [int(u) for u in (cand.get("token_uids") or [])]
            if token_uid is not None:
                if int(token_uid) not in uids:
                    continue
            elif token_index is not None:
                # Without uid we can only match a single-row tensor or same token row; handled below.
                pass
            matches.append(cand)
        if raw_req.get("token_index") is not None and not matches:
            matches = [c for c in list(history.events) if str(c.get("operation")) == operation and Sl.event_is_tensor(c)]
        if matches:
            ev = matches[-1]
        else:
            raise _err(
                "event_not_recorded",
                f"no recorded tensor boundary for operation {operation!r} up to the paused cursor",
                status=409, reason="event_not_recorded", operation=operation,
                recorded_through_event=int(history.next_index) - 1,
            )
    if not Sl.event_is_tensor(ev):
        raise _err("not_a_tensor", f"event {ev.get('index')} ({ev.get('operation')}) is execution metadata, not a tensor", status=409, reason="not_a_tensor")
    spec = _normalize_spec(raw_req, default_operation=str(ev.get("operation") or operation))
    spec["operation"] = str(ev.get("operation"))
    spec["slot"] = int(ev.get("slot", -1))
    return ev, spec


def build_scalar(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    raw_req: Mapping[str, Any],
    default_operation: str = "resid_post",
) -> dict[str, Any]:
    ev, spec = _resolve_scalar_event(history=history, raw_req=raw_req, default_operation=default_operation)
    ev_idx = int(ev["index"])
    axes = [str(a) for a in (ev.get("axes") or [])]
    shape = [int(n) for n in (ev.get("shape") or [])]
    dtype = str(ev.get("dtype") or "float32")
    if not axes or len(axes) != len(shape):
        raise _err("invalid_request", "tensor boundary has no named axes/shape for scalar drilldown", reason="missing_axes")
    feature_axis = _feature_axis_index(axes)
    feature_dim = int(shape[feature_axis])
    mode = spec["feature_mode"]
    statistic = None if mode == "exact" else spec["statistic"]
    bins, selected_feature, selected_bin = _feature_bins(mode, feature_dim, spec["bins"], spec["feature"])
    if mode == "binned":
        bin_index = raw_req.get("bin_index")
        if bin_index is None:
            bin_index = 0
        try:
            bin_index = int(bin_index)
        except Exception:
            raise _err("invalid_request", "bin_index must be an integer", reason="invalid_bin_index")
        if bin_index < 0 or bin_index >= len(bins):
            raise _err(
                "invalid_request", f"bin_index {bin_index} is outside [0, {len(bins)})",
                reason="bin_index_out_of_range", bin_index=bin_index, bin_count=len(bins),
            )
    else:
        bin_index = 0
    b = bins[bin_index]
    lo, hi = int(b["lo"]), int(b["hi"])
    # Resolve token row and coordinate.
    token_uids = [int(u) for u in (ev.get("token_uids") or [])]
    token_uid = raw_req.get("token_uid")
    token_index = raw_req.get("token_index")
    coord_req = raw_req.get("coord")
    coord: list[int] | None = None
    if coord_req is not None:
        if not isinstance(coord_req, (list, tuple)) or len(coord_req) != len(axes):
            raise _err("invalid_request", f"coord must be a list of {len(axes)} integers", reason="invalid_coord")
        try:
            coord = [int(x) for x in coord_req]
        except Exception:
            raise _err("invalid_request", "coord entries must be integers", reason="invalid_coord")
        for i, v in enumerate(coord):
            if v < 0 or v >= int(shape[i]):
                raise _err(
                    "invalid_request", f"coord {axes[i]}={v} is outside [0, {shape[i]})",
                    reason="coord_out_of_range", axis=axes[i], value=v, dim=int(shape[i]), coord=coord,
                )
    # Determine row for tensor indexing.
    ti = _token_axis_index(axes)
    if coord is not None and ti is not None:
        row = int(coord[ti])
    else:
        row = None
        if token_uid is not None:
            try:
                row = token_uids.index(int(token_uid))
            except ValueError:
                raise _err(
                    "invalid_request", f"token uid {token_uid} is not a row of event {ev_idx}",
                    reason="token_not_in_event", token_uid=int(token_uid), event_index=ev_idx, event_token_uids=token_uids,
                )
        elif token_index is not None:
            try:
                ti_ctx = int(token_index)
            except Exception:
                raise _err("invalid_request", "token_index must be an integer", reason="invalid_token_index")
            if ti_ctx < 0 or ti_ctx >= len(session.ctx):
                raise _err("invalid_request", f"token_index {ti_ctx} is outside context", reason="token_index_out_of_range")
            uid = int(session.ctx[ti_ctx].get("uid", 0))
            if uid in token_uids:
                row = token_uids.index(uid)
            elif len(token_uids) == 1:
                row = 0
            else:
                raise _err("invalid_request", f"token index {ti_ctx} (uid {uid}) is not recorded in event {ev_idx}", reason="token_not_in_event", token_uid=uid, event_index=ev_idx)
        elif len(token_uids) == 1:
            row = 0
        else:
            row = 0
    if row is not None and row < 0:
        raise _err("invalid_request", "token row must be non-negative", reason="invalid_token_row")
    if coord is None:
        base_coord = _base_index(axes, 0 if ti is None else row)
        coord = base_coord
    # Raw coordinate feature: exact = feature; statistic/binned = requested feature if inside range else lo
    raw_feature_req = raw_req.get("feature")
    if mode == "exact":
        raw_feature = selected_feature
    else:
        try:
            rf = int(raw_feature_req) if raw_feature_req is not None else lo
        except Exception:
            rf = lo
        raw_feature = rf if lo <= rf < hi else lo
    raw_coord = list(coord)
    raw_coord[feature_axis] = int(raw_feature)
    # Validate fixed axes + row bounds against shape.
    for i, v in enumerate(coord):
        if v < 0 or v >= int(shape[i]):
            raise _err("invalid_request", f"coord {axes[i]}={v} is outside [0, {shape[i]})", reason="coord_out_of_range", axis=axes[i], value=v, dim=int(shape[i]))
    view = spec["view"]
    ws = rec.edit_workspace
    if view in ("child", "delta"):
        if ws is None or not ws.edits:
            raise _err("invalid_request", "no active counterfactual edit child for child/delta scalar view", status=409, reason="no_active_edit")
    events_needed = {ev_idx: ev}
    cp = history.find_checkpoint(ev_idx)
    if cp is None:
        raise _err("evicted", f"no checkpoint at or before event {ev_idx}", status=409, reason="checkpoint_evicted")
    try:
        H.validate_checkpoint_compat(cp, model, tok)
    except H.ReplayError as exc:
        raise Sl.SliceError(exc.code, exc.message, status=409, details=exc.details)
    Sl.validate_event_budget(ev, budgets)
    parent_tensors = _get_parent_tensors(
        control_id=control_id, history=history, cp=cp, model=model, tok=tok,
        events_by_index=events_needed, up_to=ev_idx, budgets=budgets,
    )
    pt = parent_tensors.get(ev_idx)
    if pt is None:
        raise _err("failed", "parent scalar tensor capture failed", status=500, reason="capture_failed")
    child_tensors: dict[int, torch.Tensor] = {}
    child_events: dict[int, Mapping[str, Any]] = {}
    child_info = None
    if view in ("child", "delta"):
        assert ws is not None
        child_tensors, child_events, child_info = _get_child_tensors(
            control_id=control_id, history=history, ws=ws, cp=cp, model=model, tok=tok,
            events_by_index=events_needed, parent_tensors=parent_tensors,
            up_to=ev_idx, budgets=budgets,
        )
    def _read(t: torch.Tensor, t_axes: Sequence[str], t_shape: Sequence[int]) -> dict[str, Any]:
        x = t.detach().to("cpu")
        with torch.no_grad():
            if mode == "exact":
                idx = list(raw_coord)
                raw_t = x[tuple(idx)]
                rawv, rawe, rawnf, rawm = _event_scalar_exact(raw_t)
                agg = _aggregate(raw_t.reshape(1), None)
            else:
                idx = list(raw_coord)
                raw_t = x[tuple(idx)]
                rawv, rawe, rawnf, rawm = _event_scalar_exact(raw_t)
                agg_idx = _base_index(t_axes, row if ti is not None else 0)
                agg_idx[-1] = slice(lo, hi)
                agg = _aggregate(x[tuple(agg_idx)], statistic)
        # row window around raw_feature across feature axis
        feats = list(range(max(0, raw_feature - MAX_TERMS // 2), min(int(t_shape[-1]), max(0, raw_feature - MAX_TERMS // 2) + MAX_TERMS)))
        row_idx_base = _base_index(t_axes, row if ti is not None else 0)
        row_cells: list[dict[str, Any]] = []
        for f in feats:
            ridx = list(row_idx_base)
            ridx[-1] = f
            rv, rex, rnf, rm = _event_scalar_exact(x[tuple(ridx)])
            row_cells.append({"feature": f, "value": rv, "exact": rex, "nonfinite": rnf, "masked": rm, "selected": f == raw_feature})
        # reduction terms over selected feature range
        term_feats = list(range(lo, min(hi, lo + MAX_TERMS)))
        terms: list[dict[str, Any]] = []
        for f in term_feats:
            tidx = list(row_idx_base)
            tidx[-1] = f
            tv, tex, tnf, tm = _event_scalar_exact(x[tuple(tidx)])
            terms.append({"feature": f, "value": tv, "exact": tex, "nonfinite": tnf, "masked": tm, "selected": f == raw_feature})
        # matrix over last two axes with earlier axes fixed from coord (batch 0)
        rank = len(t_shape)
        if rank >= 2:
            r_axis, c_axis = rank - 2, rank - 1
            fixed = list(raw_coord)
            # force last two axes to 0 for indexing; if token axis is one of them use row already in coord
            center_c = int(raw_coord[c_axis])
            center_r = int(raw_coord[r_axis])
            r_start = max(0, center_r - MAX_MATRIX_DIM // 2)
            r_end = min(int(t_shape[r_axis]), r_start + MAX_MATRIX_DIM)
            c_start = max(0, center_c - MAX_MATRIX_DIM // 2)
            c_end = min(int(t_shape[c_axis]), c_start + MAX_MATRIX_DIM)
            matrix_cells: list[dict[str, Any]] = []
            for r in range(r_start, r_end):
                for c in range(c_start, c_end):
                    midx = list(fixed)
                    midx[r_axis] = r
                    midx[c_axis] = c
                    mv, me, mnf, mm = _event_scalar_exact(x[tuple(midx)])
                    matrix_cells.append({
                        "r": r, "c": c, "value": mv, "exact": me,
                        "nonfinite": mnf, "masked": mm,
                        "selected": bool(r == center_r and c == center_c),
                        "row_coord": r, "col_coord": c,
                    })
            matrix = {
                "row_axis": t_axes[r_axis], "col_axis": t_axes[c_axis],
                "row_dim": int(t_shape[r_axis]), "col_dim": int(t_shape[c_axis]),
                "row_start": r_start, "row_end": r_end, "col_start": c_start, "col_end": c_end,
                "center": [center_r, center_c], "truncated": bool(r_end - r_start < int(t_shape[r_axis]) or c_end - c_start < int(t_shape[c_axis])),
                "cells": matrix_cells,
            }
        else:
            matrix = {"row_axis": None, "col_axis": t_axes[-1] if t_axes else None, "row_dim": 1, "col_dim": int(t_shape[0]) if t_shape else 1, "row_start": 0, "row_end": 1, "col_start": 0, "col_end": int(t_shape[0]) if t_shape else 1, "center": [0, raw_feature], "truncated": False, "cells": []}
        return {
            "raw": {"coord": raw_coord, "value": rawv, "exact": rawe, "nonfinite": rawnf, "masked": rawm, "feature": raw_feature},
            "aggregate": agg,
            "row": {
                "axis": t_axes[-1] if t_axes else "feature", "feature_dim": int(t_shape[-1]) if t_shape else 0,
                "offset": feats[0] if feats else 0, "returned": len(feats),
                "total": int(t_shape[-1]) if t_shape else 0,
                "truncated": bool(len(feats) < (int(t_shape[-1]) if t_shape else 0)),
                "cells": row_cells,
            },
            "reduction": {
                "feature_range": [lo, hi], "terms_total": hi - lo, "terms_returned": len(terms),
                "terms_truncated": bool(len(terms) < hi - lo), "terms": terms,
            },
            "matrix": matrix,
        }
    parent_read = _read(pt, axes, shape)
    child_read = None
    child_ev = child_events.get(ev_idx)
    if view in ("child", "delta"):
        ct = child_tensors.get(ev_idx)
        if ct is not None:
            caxes = [str(a) for a in ((child_ev or ev).get("axes") or axes)]
            cshape = [int(n) for n in ((child_ev or ev).get("shape") or shape)]
            try:
                child_read = _read(ct, caxes, cshape)
            except Exception:
                child_read = None
    # scalar raw values for views
    def _raw_of(read_obj: dict[str, Any] | None) -> dict[str, Any] | None:
        if read_obj is None:
            return None
        r = read_obj["raw"]
        return {"value": r["value"], "exact": r["exact"], "nonfinite": r["nonfinite"], "masked": r["masked"], "coord": r["coord"]}
    pv = parent_read["raw"]["value"]
    cv = child_read["raw"]["value"] if child_read is not None else None
    delta = None
    delta_exact = None
    changed = None
    if view in ("child", "delta") and child_read is not None:
        if isinstance(pv, (int, float)) and isinstance(cv, (int, float)) and math.isfinite(float(pv)) and math.isfinite(float(cv)):
            delta = float(cv) - float(pv)
            delta_exact = repr(delta)
            changed = bool(delta != 0.0)
        else:
            changed = bool(parent_read["raw"]["exact"] != child_read["raw"]["exact"])
    raw_out = parent_read["raw"]
    aggregate_out = parent_read["aggregate"]
    if view == "child" and child_read is not None:
        raw_out = child_read["raw"]
        aggregate_out = child_read["aggregate"]
    elif view == "delta":
        raw_out = {
            **parent_read["raw"], "value": delta, "exact": delta_exact,
            "nonfinite": bool(delta is None and pv is None and cv is None),
            "parent_value": pv, "parent_exact": parent_read["raw"]["exact"],
            "child_value": cv, "child_exact": child_read["raw"]["exact"] if child_read is not None else None,
        }
        if child_read is not None:
            pa, ca = parent_read["aggregate"], child_read["aggregate"]
            pav, cav = pa.get("value"), ca.get("value")
            if isinstance(pav, (int, float)) and isinstance(cav, (int, float)) and math.isfinite(float(pav)) and math.isfinite(float(cav)):
                d = float(cav) - float(pav)
                aggregate_out = {**pa, "value": d, "exact": repr(d), "parent_value": pav, "child_value": cav, "delta": d}
            else:
                aggregate_out = {**pa, "value": None, "exact": None, "parent_value": pav, "child_value": cav, "delta": None}
        else:
            aggregate_out = {**parent_read["aggregate"], "value": None, "exact": None, "child_missing": True}
    # parent/child tensor fingerprints and endpoints
    parent_fp = str(ev.get("fingerprint"))
    child_fp = str(child_ev.get("fingerprint")) if child_ev is not None else None
    governing = []
    for raw in (ev.get("input_parents") or []):
        p_ev = next((e for e in history.events if e.get("address") == raw), None)
        governing.append({
            "address": str(raw),
            "event_index": int(p_ev["index"]) if p_ev is not None else None,
            "operation": p_ev.get("operation") if p_ev is not None else None,
            "slot": p_ev.get("slot") if p_ev is not None else None,
            "recorded": p_ev is not None,
        })
    # selected token metadata
    token = None
    if token_uid is not None:
        for i, t in enumerate(session.ctx):
            if int(t.get("uid", 0)) == int(token_uid):
                token = _token_record(tok, session, i, t)
                break
    elif token_index is not None:
        ti_ctx = int(token_index)
        if 0 <= ti_ctx < len(session.ctx):
            token = _token_record(tok, session, ti_ctx, session.ctx[ti_ctx])
    elif row is not None and 0 <= row < len(token_uids):
        uid = token_uids[row]
        for i, t in enumerate(session.ctx):
            if int(t.get("uid", 0)) == uid:
                token = _token_record(tok, session, i, t)
                break
        if token is None:
            token = {"uid": uid, "index": None, "id": None, "text": f"uid {uid}"}
    axes_explained = []
    for i, ax in enumerate(axes):
        role = "batch_fixed_0" if ax == "batch" else ("token_selected_row" if i == ti else ("feature_axis" if i == feature_axis else "fixed_input_axis"))
        note = (
            "batch axis fixed at 0 for this single-pass view" if ax == "batch" else
            f"selected token row {row} (op index {raw_coord[i]})" if i == ti else
            f"feature axis used for {'exact scalar' if mode == 'exact' else 'aggregation'} over range [{lo}, {hi})" if i == feature_axis else
            f"fixed at {raw_coord[i]} (axis other than token/feature)"
        )
        axes_explained.append({"axis": ax, "axis_index": i, "dim": int(shape[i]), "coord": int(raw_coord[i]), "role": role, "note": note})
    binding = _binding(rec, session, history, view)
    return {
        "schema": VOLUME_SCHEMA,
        "version": VOLUME_VERSION,
        "ok": True,
        **binding,
        "event": {
            "event_index": ev_idx, "index": ev_idx, "operation": ev.get("operation"),
            "phase": ev.get("phase"), "stage": ev.get("stage"),
            "slot": ev.get("slot"), "source_layer": ev.get("source_layer"),
            "occurrence": ev.get("occurrence"), "address": ev.get("address"),
            "dtype": dtype, "axes": axes, "shape": shape,
            "fingerprint": parent_fp, "token_uids": token_uids,
        },
        "spec": spec,
        "labels": {
            "values": (
                "replay-derived exact tensor values from isolated verified parent replay"
                if view == "parent" else
                "counterfactual isolated child replay values (parent untouched)"
                if view == "child" else
                "delta = child - parent in float64 from isolated counterfactual replay (parent untouched)"
            ),
            "raw": "exact raw scalar at coordinate (single tensor entry, no aggregation)",
            "row": "bounded exact values along the feature axis for the selected token row",
            "matrix": "bounded 2D window over the last two tensor axes with earlier axes fixed to the selected coordinate",
            "reduction": "derived float64 aggregation over the selected feature range; nonfinite entries excluded and counted; terms are exact raw values",
            "axes": "every tensor axis is named and explained; token row and feature axis are explicit",
        },
        "token": token,
        "row_index": row,
        "axes": axes,
        "shape": shape,
        "dtype": dtype,
        "mode": mode,
        "statistic": statistic,
        "feature": {
            "axis": axes[feature_axis], "axis_index": int(feature_axis), "dim": int(feature_dim),
            "mode": mode, "statistic": statistic,
            "raw_feature": int(raw_feature), "raw_coord": raw_coord,
            "range": [lo, hi], "bin_index": int(bin_index), "bin_count": len(bins),
            "bins": bins, "bounds_rule": "half-open integer ranges [lo, hi) over feature axis",
        },
        "axes_explained": axes_explained,
        "raw": raw_out,
        "aggregate": aggregate_out,
        "reduction": {
            **parent_read["reduction"],
            "statistic": statistic,
            "range": [lo, hi],
            "formula": _formula(statistic, lo, hi, mode),
            "value": aggregate_out.get("value"),
            "exact": aggregate_out.get("exact"),
            "finite_count": aggregate_out.get("finite_count"),
            "excluded_count": aggregate_out.get("excluded_count"),
            "sum": aggregate_out.get("sum"),
            "sum_squares": aggregate_out.get("sum_squares"),
            "mean": aggregate_out.get("mean"),
            "rms": aggregate_out.get("rms"),
            "l2": aggregate_out.get("l2"),
            "absmax": aggregate_out.get("absmax"),
            "min": aggregate_out.get("min"),
            "max": aggregate_out.get("max"),
            "derived": statistic is not None,
            "labels": {
                "terms": "raw exact entries inside the selected feature range" if statistic is not None else "single exact scalar (no aggregation)",
                "aggregation": "derived in Python float64 from the exact terms above",
            },
        },
        "row": parent_read["row"],
        "matrix": parent_read["matrix"],
        "parent_view": _raw_of(parent_read),
        "child_view": _raw_of(child_read),
        "delta": delta,
        "delta_exact": delta_exact,
        "changed": changed,
        "governing_input": {
            "event_index": ev_idx,
            "operation": ev.get("operation"),
            "input_parents": [str(p) for p in (ev.get("input_parents") or [])],
            "parents": governing,
            "note": "This scalar is computed from the recorded boundary tensor; parent links name the real upstream Python operations. To change it use the branch editor, which applies the edit on an isolated child replay at this boundary before downstream operations consume it.",
        },
        "edit_compare": (
            {
                "active": True, "edits": len(ws.edits), "parent_untouched": True,
                "child": child_info,
                "parent_fingerprint": parent_fp,
                "child_fingerprint": child_fp,
                "changed": changed,
            } if view in ("child", "delta") else None
        ),
    }
