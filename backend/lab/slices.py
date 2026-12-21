"""Bounded, read-only tensor descriptors and paged numerical slices (ticket 07).

Every inspection is read-only: tensors are recaptured on an isolated replay
clone from the nearest stored checkpoint, never from the live session, cursor,
history or RNG.  Execution provenance is verified against the recorded event
fingerprints before bytes are kept.  Retained snapshots are detached CPU copies
with no autograd graph and are held in a byte-bounded LRU cache that is purged
when a control closes.

Authoritative calculations (selection, reductions, statistics, search) run
here in Python/Torch.  The frontend only formats and lays out returned values.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import torch

from . import history as H
from .events import dtype_name

SLICE_SCHEMA = "glassbox.v2.slice"
SLICE_VERSION = 1
DESCRIPTOR_VERSION = 1
CHART_SCHEMA = "glassbox.v2.chart"
CHART_VERSION = 1
QUANTILE_PROBS = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)
SEARCH_MODES = ("auto", "coordinate", "value")
REDUCTION_OPS = ("sum", "mean", "min", "max", "norm", "var", "std")
CHART_KINDS = ("heatmap", "signed_bars", "histogram", "scatter", "line")
CHART_SCALES = ("linear", "log", "symlog")
CHART_ORDERS = ("index", "abs_desc", "value_desc", "value_asc")
CHART_DRILL_GROUPS = ("nonfinite", "masked")
MAX_CHART_BINS = 128
SYMLOG_C = 1.0

_ITEMSIZE = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint64": 8, "uint32": 4, "uint16": 2, "uint8": 1,
    "bool": 1,
}

_DEFINITIONS = {
    "masked": (
        "For mask_setup, masked cells are boolean mask entries equal to 1 (true). "
        "For all other operations, masked cells are entries equal to -inf, which in "
        "mask_apply/softmax/pattern are attention-mask positions."
    ),
    "nonfinite": "Entries that are NaN, +inf or -inf; counts are exact over the whole tensor.",
    "moments": "Central moments over finite entries with population denominator N: m_k = mean((x - mean)^k).",
    "variance": "Population variance m2 (divide by N, not N-1).",
    "skewness": "m3 / m2^1.5; undefined (null) when variance is 0.",
    "kurtosis": "Pearson kurtosis m4 / m2^2; undefined (null) when variance is 0.",
    "excess_kurtosis": "Pearson kurtosis minus 3; undefined when variance is 0.",
    "quantiles": "Linear interpolation over sorted finite entries (torch.quantile interpolation='linear').",
    "norms": "Over finite entries: L1=sum|x|, L2=sqrt(sum x^2), Linf=max|x|, RMS=sqrt(mean x^2).",
    "zeros": "Finite entries exactly equal to 0.",
    "reductions": "Reductions accumulate in float64; var/std use population denominator N; norm is L2 sqrt(sum x^2).",
    "sample_policy": "All statistics use every entry (no sampling). Slice pages are exact serialized copies of selected cells.",
}


class SliceError(Exception):
    """Structured read-only slice failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 400,
        details: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


@dataclass
class SliceBudgets:
    max_slice_elements: int = 4096
    max_response_bytes: int = 2 * 1024 * 1024
    max_tensor_elements: int = 2_000_000
    max_capture_bytes: int = 32 * 1024 * 1024
    max_replay_steps: int = 20000
    max_recapture_ms: float = 15000.0
    cache_bytes: int = 64 * 1024 * 1024
    max_search_matches: int = 100
    cell_byte_estimate: int = 256

    def limits(self) -> dict[str, Any]:
        return {
            "max_slice_elements": int(self.max_slice_elements),
            "max_response_bytes": int(self.max_response_bytes),
            "max_tensor_elements": int(self.max_tensor_elements),
            "max_capture_bytes": int(self.max_capture_bytes),
            "max_replay_steps": int(self.max_replay_steps),
            "max_recapture_ms": float(self.max_recapture_ms),
            "cache_bytes": int(self.cache_bytes),
            "max_search_matches": int(self.max_search_matches),
        }


def dtype_itemsize(dtype: str | None) -> int:
    return int(_ITEMSIZE.get(str(dtype or "float32"), 4))


def units_for_operation(operation: str | None, dtype: str | None = None) -> str:
    dtype = str(dtype or "")
    op = str(operation or "")
    if dtype == "bool" or op == "mask_setup":
        return "mask_boolean"
    if op in ("pattern", "softmax"):
        return "probability"
    if op == "logits":
        return "logit"
    if op in ("scores", "mask_apply"):
        return "attention_score"
    return "activation"


# --------------------------------------------------------------- exact helpers
def json_float(value: Any) -> float | None:
    try:
        f = float(value)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def exact_float(value: Any) -> str | None:
    f = json_float(value)
    return None if f is None else repr(f)


def _safe_float_list(values: Iterable[Any]) -> list[float | None]:
    return [json_float(v) for v in values]


# ---------------------------------------------------------------- selection plan
def _bad_selection(message: str, **details: Any) -> SliceError:
    return SliceError("invalid_request", message, status=400, details={"reason": "invalid_selection", **details})


@dataclass
class SelectionPlan:
    original_axes: list[str]
    original_shape: list[int]
    selectors: list[dict[str, Any]]
    remaining_axes: list[str]
    transpose_axes: list[str]
    transpose_dims: list[int] | None
    reductions: list[dict[str, Any]]
    output_axes: list[str]
    output_shape: list[int]
    output_numel: int
    selection_echo: dict[str, Any]

    @property
    def has_reductions(self) -> bool:
        return bool(self.reductions)


def plan_selection(
    shape: Sequence[int],
    axes: Sequence[str],
    selection: Mapping[str, Any] | None = None,
) -> SelectionPlan:
    """Validate axis-name selectors, transpose and reductions without touching tensors."""
    shape_list = [int(s) for s in shape]
    axis_list = [str(a) for a in axes]
    if len(shape_list) != len(axis_list):
        raise SliceError("invalid_request", f"tensor has {len(axis_list)} axes for {len(shape_list)} dimensions")
    if len(set(axis_list)) != len(axis_list):
        raise SliceError("invalid_request", f"tensor axes are not unique: {axis_list}")
    sel = dict(selection or {})
    raw_axis_specs = sel.get("axes") or []
    if not isinstance(raw_axis_specs, (list, tuple)):
        raise _bad_selection("selection.axes must be a list of axis selectors")
    by_axis: dict[str, dict[str, Any]] = {}
    for raw in raw_axis_specs:
        if not isinstance(raw, Mapping):
            raise _bad_selection("each axis selector must be an object")
        axis = str(raw.get("axis", ""))
        if axis not in axis_list:
            raise _bad_selection(f"unknown axis {axis!r}; available axes are {axis_list}", axis=axis)
        if axis in by_axis:
            raise _bad_selection(f"axis {axis!r} has more than one selector", axis=axis)
        by_axis[axis] = dict(raw)

    selectors: list[dict[str, Any]] = []
    remaining_axes: list[str] = []
    remaining_shape: list[int] = []
    for axis, dim in zip(axis_list, shape_list):
        spec = by_axis.get(axis)
        if spec is None:
            remaining_axes.append(axis)
            remaining_shape.append(dim)
            continue
        index = spec.get("index")
        start = spec.get("start")
        stop = spec.get("stop")
        stride_raw = spec.get("stride", 1)
        stride = 1 if stride_raw is None else int(stride_raw)
        if stride < 1:
            raise _bad_selection(f"axis {axis!r} stride must be >= 1", axis=axis)
        if index is not None:
            if start is not None or stop is not None or stride != 1:
                raise _bad_selection(
                    f"axis {axis!r} index selection cannot be combined with start/stop/stride", axis=axis
                )
            if isinstance(index, bool) or not isinstance(index, int):
                raise _bad_selection(f"axis {axis!r} index must be an integer", axis=axis)
            idx = index + dim if index < 0 else index
            if idx < 0 or idx >= dim:
                raise _bad_selection(
                    f"axis {axis!r} index {index} is out of bounds for size {dim}", axis=axis, size=dim
                )
            selectors.append({"axis": axis, "kind": "index", "index": int(idx), "dim": int(dim)})
            continue
        start_i = 0 if start is None else int(start)
        stop_i = dim if stop is None else int(stop)
        if start_i < 0 or stop_i < 0 or start_i > dim or stop_i > dim:
            raise _bad_selection(
                f"axis {axis!r} range [{start_i}, {stop_i}) is outside 0..{dim}", axis=axis, size=dim
            )
        new_dim = len(range(start_i, stop_i, stride)) if stop_i > start_i else 0
        selectors.append({
            "axis": axis, "kind": "range", "start": int(start_i), "stop": int(stop_i),
            "stride": int(stride), "dim": int(dim), "new_dim": int(new_dim),
        })
        remaining_axes.append(axis)
        remaining_shape.append(int(new_dim))

    transpose_raw = sel.get("transpose")
    transpose_axes = list(remaining_axes)
    transpose_dims: list[int] | None = None
    if transpose_raw is not None:
        if not isinstance(transpose_raw, (list, tuple)):
            raise _bad_selection("selection.transpose must be a list of remaining axis names")
        transpose_axes = [str(a) for a in transpose_raw]
        if len(transpose_axes) != len(remaining_axes) or set(transpose_axes) != set(remaining_axes):
            raise _bad_selection(
                f"transpose must be a permutation of remaining axes {remaining_axes}", axes=transpose_axes
            )
        dims = [remaining_axes.index(a) for a in transpose_axes]
        if dims != list(range(len(dims))):
            transpose_dims = dims
    current_axes = list(transpose_axes)
    shape_by_axis = dict(zip(remaining_axes, remaining_shape))
    current_shape = [shape_by_axis[a] for a in current_axes]

    reductions_raw = sel.get("reductions") or []
    if not isinstance(reductions_raw, (list, tuple)):
        raise _bad_selection("selection.reductions must be a list")
    reductions: list[dict[str, Any]] = []
    for raw in reductions_raw:
        if not isinstance(raw, Mapping):
            raise _bad_selection("each reduction must be an object")
        op = str(raw.get("op", ""))
        if op not in REDUCTION_OPS:
            raise _bad_selection(f"unknown reduction op {op!r}; expected one of {list(REDUCTION_OPS)}", op=op)
        axes_raw = raw.get("axes")
        if axes_raw is None:
            resolved = list(current_axes)
        else:
            if not isinstance(axes_raw, (list, tuple)) or len(axes_raw) == 0:
                raise _bad_selection(f"reduction {op!r} axes must be a non-empty list or null for all axes")
            resolved = [str(a) for a in axes_raw]
            if len(set(resolved)) != len(resolved):
                raise _bad_selection(f"reduction {op!r} lists a duplicate axis", axes=resolved)
            unknown = [a for a in resolved if a not in current_axes]
            if unknown:
                raise _bad_selection(
                    f"reduction {op!r} references unknown or already reduced axes {unknown}; remaining {current_axes}",
                    axes=resolved,
                )
        remove = set(resolved)
        next_axes = [a for a in current_axes if a not in remove]
        next_shape = [d for a, d in zip(current_axes, current_shape) if a not in remove]
        definition = {
            "sum": f"sum over {resolved or ['scalar']} in float64",
            "mean": f"arithmetic mean over {resolved or ['scalar']} in float64",
            "min": f"minimum over {resolved or ['scalar']} (propagates nonfinite values)",
            "max": f"maximum over {resolved or ['scalar']} (propagates nonfinite values)",
            "norm": f"L2 norm sqrt(sum(x^2)) over {resolved or ['scalar']} in float64",
            "var": f"population variance over {resolved or ['scalar']} in float64",
            "std": f"population standard deviation over {resolved or ['scalar']} in float64",
        }[op]
        reductions.append({
            "op": op,
            "requested_axes": None if axes_raw is None else resolved,
            "resolved_axes": resolved,
            "input_axes": list(current_axes),
            "input_shape": list(current_shape),
            "output_axes": next_axes,
            "output_shape": next_shape,
            "definition": definition,
        })
        current_axes, current_shape = next_axes, next_shape

    output_shape = [int(d) for d in current_shape]
    total = 1
    for d in output_shape:
        total *= int(d)
    echo: dict[str, Any] = {}
    if raw_axis_specs:
        echo["axes"] = copy.deepcopy(raw_axis_specs)
    if transpose_raw is not None:
        echo["transpose"] = list(transpose_axes)
    if reductions_raw:
        echo["reductions"] = [
            {"op": r["op"], "axes": (None if r["requested_axes"] is None else list(r["requested_axes"]))}
            for r in reductions
        ]
    return SelectionPlan(
        original_axes=axis_list,
        original_shape=shape_list,
        selectors=selectors,
        remaining_axes=remaining_axes,
        transpose_axes=transpose_axes,
        transpose_dims=transpose_dims,
        reductions=reductions,
        output_axes=list(current_axes),
        output_shape=output_shape,
        output_numel=int(total),
        selection_echo=echo,
    )


def _reduce_tensor(t: torch.Tensor, red: Mapping[str, Any]) -> torch.Tensor:
    input_axes = [str(a) for a in red["input_axes"]]
    resolved = [str(a) for a in red["resolved_axes"]]
    op = str(red["op"])
    remain_shape = [int(d) for d in red["output_shape"]]
    if not resolved:
        # 0-d scalar input reduced over all axes (or no-op scalar transform).
        x = t.reshape(())
        if op in ("sum", "mean", "min", "max"):
            return x.to(torch.float64).clone()
        if op == "norm":
            return x.to(torch.float64).abs().clone()
        if op in ("var", "std"):
            return torch.zeros((), dtype=torch.float64)
    dims = tuple(input_axes.index(a) for a in resolved)
    if t.numel() == 0:
        if op in ("sum", "norm"):
            return torch.zeros(remain_shape, dtype=torch.float64)
        return torch.full(remain_shape, float("nan"), dtype=torch.float64)
    x = t.to(torch.float64)
    if op == "sum":
        return torch.sum(x, dim=dims)
    if op == "mean":
        return torch.mean(x, dim=dims)
    if op == "min":
        return torch.amin(x, dim=dims)
    if op == "max":
        return torch.amax(x, dim=dims)
    if op == "norm":
        return torch.sqrt(torch.sum(x * x, dim=dims))
    if op == "var":
        return torch.var(x, dim=dims, correction=0)
    if op == "std":
        return torch.std(x, dim=dims, correction=0)
    raise _bad_selection(f"unknown reduction op {op!r}", op=op)


def apply_selection(tensor: torch.Tensor, plan: SelectionPlan) -> tuple[torch.Tensor, list[str], bool]:
    """Apply a planned selection. Returns (result, output_axes, is_view)."""
    spec_by_axis = {s["axis"]: s for s in plan.selectors}
    index: list[Any] = []
    for axis, dim in zip(plan.original_axes, plan.original_shape):
        spec = spec_by_axis.get(axis)
        if spec is None:
            index.append(slice(None))
        elif spec["kind"] == "index":
            index.append(int(spec["index"]))
        else:
            index.append(slice(int(spec["start"]), int(spec["stop"]), int(spec["stride"])))
    t = tensor[tuple(index)]
    if plan.transpose_dims is not None:
        t = t.permute(*plan.transpose_dims)
    axes = list(plan.transpose_axes) if plan.transpose_dims is not None else list(plan.remaining_axes)
    if not plan.reductions:
        return t, axes, True
    for red in plan.reductions:
        t = _reduce_tensor(t, red)
        axes = list(red["output_axes"])
    return t, axes, False


# --------------------------------------------------------------- stats/descriptor
def _tensor_layout(x: torch.Tensor) -> dict[str, Any]:
    itemsize = int(x.element_size())
    strides = [int(s) for s in x.stride()]
    contiguous = bool(x.is_contiguous())
    try:
        storage_bytes = int(x.untyped_storage().nbytes())
    except Exception:
        storage_bytes = int(x.numel() * itemsize)
    return {
        "dtype": dtype_name(x),
        "shape": [int(n) for n in x.shape],
        "axes": None,
        "numel": int(x.numel()),
        "bytes": int(x.numel() * itemsize),
        "itemsize": itemsize,
        "strides": strides,
        "byte_strides": [int(s * itemsize) for s in strides],
        "layout": {
            "kind": "strided",
            "is_contiguous": contiguous,
            "memory_format": "contiguous" if contiguous else "strided_view",
            "storage_bytes": storage_bytes,
        },
    }


def tensor_statistics(tensor: torch.Tensor, operation: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact finite statistics and masked/nonfinite flags for a captured tensor."""
    x = tensor.detach().to("cpu")
    numel = int(x.numel())
    is_float = bool(x.is_floating_point())
    with torch.no_grad():
        if is_float and numel:
            nan_count = int(torch.isnan(x).sum().item())
            posinf_count = int(torch.isposinf(x).sum().item())
            neginf_count = int(torch.isneginf(x).sum().item())
            nonfinite = nan_count + posinf_count + neginf_count
            finite_mask = torch.isfinite(x)
            vals = x[finite_mask].to(torch.float64).reshape(-1)
        elif is_float:
            nan_count = posinf_count = neginf_count = nonfinite = 0
            vals = torch.empty(0, dtype=torch.float64)
        else:
            nan_count = posinf_count = neginf_count = nonfinite = 0
            vals = x.to(torch.float64).reshape(-1)
        finite = int(vals.numel())
        if str(operation) == "mask_setup":
            masked_count = int((x.to(torch.bool)).sum().item()) if numel else 0
            masked_semantics = "boolean_mask_true_entries"
        else:
            masked_count = neginf_count
            masked_semantics = "neg_inf_mask_entries"
        flags = {
            "empty": numel == 0,
            "finite": finite,
            "nonfinite": nonfinite,
            "nan": nan_count,
            "posinf": posinf_count,
            "neginf": neginf_count,
            "nonfinite_present": bool(nonfinite),
            "masked": bool(masked_count),
            "masked_count": masked_count,
            "masked_semantics": masked_semantics,
        }
        if finite:
            mean_t = vals.mean()
            centered = vals - mean_t
            m2_t = centered.pow(2).mean()
            m3_t = centered.pow(3).mean()
            m4_t = centered.pow(4).mean()
            var = float(m2_t.item())
            std = math.sqrt(max(0.0, var))
            mean = float(mean_t.item())
            m2 = var
            m3 = float(m3_t.item())
            m4 = float(m4_t.item())
            skew = m3 / (m2 ** 1.5) if m2 > 0 else None
            kurt = m4 / (m2 * m2) if m2 > 0 else None
            excess = (kurt - 3.0) if kurt is not None else None
            mn = float(vals.min().item())
            mx = float(vals.max().item())
            absmax = float(vals.abs().max().item())
            q_vals = torch.quantile(
                vals, torch.tensor(QUANTILE_PROBS, dtype=torch.float64), interpolation="linear"
            ).tolist()
            l1 = float(vals.abs().sum().item())
            l2 = float(torch.sqrt(torch.sum(vals * vals)).item())
            linf = float(vals.abs().max().item())
            rms = float(torch.sqrt(torch.mean(vals * vals)).item())
            zero_count = int((vals == 0).sum().item())
        else:
            mean = mn = mx = absmax = None
            m2 = m3 = m4 = None
            skew = kurt = excess = None
            std = None
            q_vals = [None] * len(QUANTILE_PROBS)
            l1 = 0.0
            l2 = 0.0
            linf = None
            rms = None
            zero_count = 0

    q_json = _safe_float_list(q_vals)
    moments = {
        "count": finite,
        "mean": json_float(mean),
        "variance": json_float(m2),
        "std": json_float(std),
        "m2": json_float(m2),
        "m3": json_float(m3),
        "m4": json_float(m4),
        "skewness": json_float(skew),
        "kurtosis": json_float(kurt),
        "excess_kurtosis": json_float(excess),
    }
    norms = {
        "l1": json_float(l1),
        "l2": json_float(l2),
        "linf": json_float(linf),
        "rms": json_float(rms),
    }
    stats: dict[str, Any] = {
        "numel": numel,
        "finite": finite,
        "min": json_float(mn),
        "max": json_float(mx),
        "absmax": json_float(absmax),
        "mean": json_float(mean),
        "moments": moments,
        "quantiles": {
            "probs": list(QUANTILE_PROBS),
            "values": q_json,
            "method": "linear",
            "source": "finite entries",
        },
        "norms": norms,
        "zeros": {
            "count": int(zero_count),
            "fraction": (float(zero_count) / finite) if finite else None,
            "all_zero": bool(finite > 0 and zero_count == finite) if finite else None,
        },
        "exact": {
            "min": exact_float(mn),
            "max": exact_float(mx),
            "absmax": exact_float(absmax),
            "mean": exact_float(mean),
            "quantiles": [exact_float(v) for v in q_json],
            "norms": {k: exact_float(v) for k, v in norms.items()},
            "moments": {k: exact_float(v) for k, v in moments.items() if k != "count"},
        },
    }
    return flags, stats


def build_snapshot_base(tensor: torch.Tensor, event: Mapping[str, Any]) -> dict[str, Any]:
    x = tensor.detach().to("cpu")
    flags, stats = tensor_statistics(x, event.get("operation"))
    tensor_info = _tensor_layout(x)
    tensor_info["axes"] = [str(a) for a in (event.get("axes") or [])]
    tensor_info["units"] = units_for_operation(event.get("operation"), str(event.get("dtype") or tensor_info["dtype"]))
    sample_policy = {
        "mode": "exact_full",
        "sampled": False,
        "complete": True,
        "scope": "all tensor entries",
        "elements_considered": int(x.numel()),
        "finite_elements": int(flags["finite"]),
        "notes": "No statistical sampling; nonfinite entries are excluded only from finite-value statistics and counted exactly.",
    }
    return {
        "tensor": tensor_info,
        "flags": flags,
        "stats": stats,
        "sample_policy": sample_policy,
        "definitions": copy.deepcopy(_DEFINITIONS),
    }


# ------------------------------------------------------------------- LRU cache
@dataclass
class SnapshotEntry:
    key: str
    control_id: str
    snapshot_id: str
    tensor: torch.Tensor  # detached immutable CPU copy; never handed outside engine
    event_index: int
    event_fingerprint: str
    address: str | None
    base: dict[str, Any]
    bytes: int
    capture: dict[str, Any]
    created_at: float
    hits: int = 0
    last_access: float = 0.0


class SnapshotCache:
    """Byte-bounded LRU cache of detached snapshots, purged on control close."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, SnapshotEntry]" = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.evictions = 0
        self.evicted_bytes = 0
        self.purged_entries = 0
        self.purged_bytes = 0
        self.eviction_log: list[dict[str, Any]] = []

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return int(self._bytes)

    def get(self, key: str) -> SnapshotEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            entry.hits += 1
            entry.last_access = time.monotonic()
            self.hits += 1
            return entry

    def record_miss(self) -> None:
        with self._lock:
            self.misses += 1

    def put(self, entry: SnapshotEntry) -> bool:
        with self._lock:
            if entry.bytes > self.max_bytes:
                return False
            old = self._entries.pop(entry.key, None)
            if old is not None:
                self._bytes = max(0, self._bytes - int(old.bytes))
            while self._entries and self._bytes + int(entry.bytes) > self.max_bytes:
                _, victim = self._entries.popitem(last=False)
                self._bytes = max(0, self._bytes - int(victim.bytes))
                self.evictions += 1
                self.evicted_bytes += int(victim.bytes)
                self.eviction_log.append({
                    "at": time.time(), "snapshot_id": victim.snapshot_id,
                    "control_id": victim.control_id, "bytes": int(victim.bytes), "reason": "bytes",
                })
                if len(self.eviction_log) > 32:
                    self.eviction_log = self.eviction_log[-32:]
            self._entries[entry.key] = entry
            self._bytes += int(entry.bytes)
            self.inserts += 1
            return True

    def purge_control(self, control_id: str) -> tuple[int, int]:
        with self._lock:
            removed = 0
            freed = 0
            for key in list(self._entries.keys()):
                entry = self._entries[key]
                if entry.control_id == control_id:
                    self._entries.pop(key, None)
                    removed += 1
                    freed += int(entry.bytes)
            self._bytes = max(0, self._bytes - freed)
            self.purged_entries += removed
            self.purged_bytes += freed
            return removed, freed

    def summary(self, control_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            entries = [
                {
                    "snapshot_id": e.snapshot_id, "control_id": e.control_id,
                    "event_index": e.event_index, "bytes": int(e.bytes), "hits": int(e.hits),
                    "age_ms": round(max(0.0, (time.monotonic() - e.created_at) * 1000.0), 3),
                }
                for e in self._entries.values()
                if control_id is None or e.control_id == control_id
            ]
            return {
                "entries": len(entries),
                "bytes": int(self._bytes),
                "max_bytes": int(self.max_bytes),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "inserts": int(self.inserts),
                "evictions": int(self.evictions),
                "evicted_bytes": int(self.evicted_bytes),
                "purged_entries": int(self.purged_entries),
                "purged_bytes": int(self.purged_bytes),
                "entry_list": entries[:32],
                "eviction_log": copy.deepcopy(self.eviction_log[-8:]),
            }


# --------------------------------------------------------------------- helpers
def _snapshot_id(control_id: str, cp: H.Checkpoint, event: Mapping[str, Any], fps: Mapping[str, Any]) -> str:
    payload = {
        "v": 1,
        "control_id": control_id,
        "event_index": int(event["index"]),
        "event_fingerprint": str(event.get("fingerprint")),
        "address": event.get("address"),
        "checkpoint_id": cp.id,
        "checkpoint_event": int(cp.event_index),
        "model": fps.get("model"),
        "tokenizer": fps.get("tokenizer"),
        "knobs": fps.get("knobs"),
        "branch": fps.get("branch"),
        "compute_revision": fps.get("compute_revision"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return "snap-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def event_is_tensor(event: Mapping[str, Any] | None) -> bool:
    if not isinstance(event, Mapping):
        return False
    dtype = str(event.get("dtype") or "")
    return bool(dtype) and dtype != "metadata"


def event_summary(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": int(event.get("index", -1)),
        "step": int(event.get("step", 0) or 0),
        "operation": event.get("operation"),
        "phase": event.get("phase"),
        "stage": event.get("stage"),
        "slot": event.get("slot"),
        "source_layer": event.get("source_layer"),
        "occurrence": event.get("occurrence"),
        "address": event.get("address"),
        "dtype": event.get("dtype"),
        "axes": list(event.get("axes") or []),
        "shape": [int(n) for n in (event.get("shape") or [])],
        "token_uids": [int(u) for u in (event.get("token_uids") or [])],
        "fingerprint": event.get("fingerprint"),
    }


def validate_event_budget(event: Mapping[str, Any], budgets: SliceBudgets) -> tuple[int, int]:
    shape = [int(n) for n in (event.get("shape") or [])]
    numel = 1
    for n in shape:
        numel *= int(n)
    itemsize = dtype_itemsize(str(event.get("dtype") or "float32"))
    nbytes = int(numel * itemsize)
    if numel > budgets.max_tensor_elements or nbytes > budgets.max_capture_bytes:
        raise SliceError(
            "oversized",
            f"tensor {shape} ({numel} elements, {nbytes} bytes) exceeds the capture budget",
            status=413,
            details={
                "budget": "tensor_capture",
                "elements": numel,
                "bytes": nbytes,
                "max_tensor_elements": int(budgets.max_tensor_elements),
                "max_capture_bytes": int(budgets.max_capture_bytes),
            },
        )
    return numel, nbytes


def validate_page_budget(
    limit: int,
    offset: int,
    total: int,
    budgets: SliceBudgets,
) -> int:
    limit = int(limit)
    offset = int(offset)
    if limit < 1:
        raise SliceError("invalid_request", "page limit must be >= 1", status=400)
    if offset < 0:
        raise SliceError("invalid_request", "page offset must be >= 0", status=400)
    if limit > budgets.max_slice_elements:
        raise SliceError(
            "oversized",
            f"page limit {limit} exceeds the server element budget {budgets.max_slice_elements}",
            status=413,
            details={
                "budget": "slice_elements", "limit": limit,
                "max_slice_elements": int(budgets.max_slice_elements),
            },
        )
    if offset > total:
        raise SliceError(
            "invalid_request",
            f"page offset {offset} is beyond the view element count {total}",
            status=400,
            details={"reason": "offset_out_of_range", "offset": offset, "total": int(total)},
        )
    count = min(limit, max(0, int(total) - offset))
    estimated = 2048 + int(count) * int(budgets.cell_byte_estimate)
    if estimated > budgets.max_response_bytes:
        max_cells = max(0, (budgets.max_response_bytes - 2048) // max(1, budgets.cell_byte_estimate))
        raise SliceError(
            "oversized",
            f"requested page (~{estimated} bytes estimated) exceeds the response byte budget {budgets.max_response_bytes}",
            status=413,
            details={
                "budget": "response_bytes", "estimated_bytes": estimated,
                "max_response_bytes": int(budgets.max_response_bytes),
                "max_cells": int(max_cells),
            },
        )
    return count


def _coords_for_flat(flat_index: int, shape: Sequence[int]) -> list[int]:
    if not shape:
        return []
    coords = [0] * len(shape)
    rem = int(flat_index)
    for i in range(len(shape) - 1, -1, -1):
        dim = int(shape[i])
        if dim <= 0:
            coords[i] = 0
            continue
        coords[i] = rem % dim
        rem //= dim
    return coords


def _cell_value(value: Any, dtype: str, operation: str | None) -> dict[str, Any]:
    dtype = str(dtype or "")
    if dtype == "bool":
        b = bool(value)
        return {"value": 1 if b else 0, "exact": "1" if b else "0", "masked": b if operation == "mask_setup" else False, "nonfinite": False}
    if dtype.startswith("float"):
        f = float(value)
        if math.isnan(f):
            return {"value": "nan", "exact": "nan", "masked": False, "nonfinite": True}
        if math.isinf(f):
            neg = f < 0
            return {
                "value": "-inf" if neg else "inf",
                "exact": "-inf" if neg else "inf",
                "masked": bool(neg),
                "nonfinite": True,
            }
        return {
            "value": f,
            "exact": repr(f),
            "masked": False,
            "nonfinite": False,
        }
    if dtype.startswith("uint") or dtype.startswith("int"):
        iv = int(value)
        return {"value": iv, "exact": str(iv), "masked": False, "nonfinite": False}
    f = float(value)
    return _cell_value(f, "float64", operation)


def _view_info(tensor: torch.Tensor, axes: Sequence[str], is_view: bool, plan: SelectionPlan) -> dict[str, Any]:
    info = _tensor_layout(tensor.detach().to("cpu"))
    info["axes"] = [str(a) for a in axes]
    info["units"] = units_for_operation(plan_operation_hint(axes))
    info["is_view"] = bool(is_view)
    info["is_reduction"] = not bool(is_view)
    info["kind"] = "view" if is_view else "reduced_copy"
    info["note"] = (
        "Axis selectors/transpose are lazy views over the immutable detached snapshot; this JSON page is a serialized copy."
        if is_view else
        "Reductions are derived float64 copies computed from the immutable detached snapshot; this JSON page is a serialized copy."
    )
    return info


def plan_operation_hint(axes: Sequence[str]) -> str:
    # Output view units inherit the captured tensor units; caller overwrites this.
    return ""


def selection_view_descriptor(
    tensor: torch.Tensor,
    axes: Sequence[str],
    is_view: bool,
    plan: SelectionPlan,
    base_descriptor: Mapping[str, Any],
) -> dict[str, Any]:
    info = _tensor_layout(tensor.detach().to("cpu"))
    info["axes"] = [str(a) for a in axes]
    info["units"] = str((base_descriptor.get("tensor") or {}).get("units") or units_for_operation(None))
    itemsize = info["itemsize"]
    return {
        "kind": "view" if is_view else "reduced_copy",
        "is_view": bool(is_view),
        "is_copy": not bool(is_view),
        "derived_reduction": not bool(is_view),
        "note": (
            "Axis selectors/transpose are lazy views of the immutable detached snapshot; JSON cells are a serialized copy."
            if is_view else
            "Reductions are derived float64 copies computed from the immutable detached snapshot; JSON cells are a serialized copy."
        ),
        "shape": info["shape"],
        "axes": info["axes"],
        "strides": info["strides"],
        "byte_strides": info["byte_strides"],
        "itemsize": itemsize,
        "dtype": info["dtype"],
        "numel": info["numel"],
        "bytes": info["bytes"],
        "is_contiguous": info["layout"]["is_contiguous"],
        "selection": copy.deepcopy(plan.selection_echo),
        "reductions": [
            {
                "op": r["op"], "axes": list(r["resolved_axes"]),
                "input_axes": list(r["input_axes"]), "definition": r["definition"],
            }
            for r in plan.reductions
        ],
    }


def materialize_page(
    view: torch.Tensor,
    shape: Sequence[int],
    axes: Sequence[str],
    dtype: str,
    operation: str | None,
    offset: int,
    limit: int,
    budgets: SliceBudgets,
) -> dict[str, Any]:
    total = int(view.numel())
    count = int(limit)
    if count and offset < total:
        flat = view.reshape(-1)
        chunk = flat[offset: offset + count]
        raw_values = chunk.tolist()
    else:
        raw_values = []
    cells = []
    for j, raw in enumerate(raw_values):
        flat_index = int(offset + j)
        cell = _cell_value(raw, dtype, operation)
        cells.append({
            "flat_index": flat_index,
            "coord": _coords_for_flat(flat_index, shape),
            "value": cell["value"],
            "exact": cell["exact"],
            "masked": bool(cell["masked"]),
            "nonfinite": bool(cell["nonfinite"]),
        })
    returned = len(cells)
    next_offset = int(offset + returned) if offset + returned < total else None
    return {
        "offset": int(offset),
        "limit": int(limit),
        "count": int(count),
        "returned": int(returned),
        "total": int(total),
        "next_offset": next_offset,
        "has_more": bool(next_offset is not None),
        "axes": [str(a) for a in axes],
        "cells": cells,
        "encoding": "serialized_copy_of_selected_cells",
    }


def validate_search_request(search: Mapping[str, Any], budgets: SliceBudgets) -> dict[str, Any]:
    query = str(search.get("query") or "").strip()
    if not query:
        raise SliceError("invalid_request", "search query must not be empty", status=400)
    if len(query) > 256:
        raise SliceError("invalid_request", "search query is longer than 256 characters", status=400)
    mode = str(search.get("mode") or "auto")
    if mode not in SEARCH_MODES:
        raise SliceError("invalid_request", f"unknown search mode {mode!r}", status=400)
    limit = int(search.get("limit", 20))
    if limit < 1 or limit > budgets.max_search_matches:
        raise SliceError(
            "oversized",
            f"search limit {limit} exceeds the server budget {budgets.max_search_matches}",
            status=413,
            details={
                "budget": "search_matches", "limit": limit,
                "max_search_matches": int(budgets.max_search_matches),
            },
        )
    tol_raw = search.get("tolerance")
    tolerance = None if tol_raw is None else float(tol_raw)
    if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
        raise SliceError("invalid_request", "search tolerance must be a finite non-negative number", status=400)
    return {"query": query, "mode": mode, "limit": limit, "tolerance": tolerance}


def search_view(
    view: torch.Tensor,
    shape: Sequence[int],
    dtype: str,
    operation: str | None,
    search: Mapping[str, Any],
    budgets: SliceBudgets,
) -> dict[str, Any]:
    checked = validate_search_request(search, budgets)
    query = checked["query"]
    mode = checked["mode"]
    limit = checked["limit"]
    tolerance = checked["tolerance"]

    ndim = len(shape)
    tokens = [t for t in query.replace(",", " ").split() if t]
    coord_ints: list[int] | None = None
    if (mode == "coordinate" or mode == "auto") and len(tokens) == ndim and ndim >= 1:
        try:
            coord_ints = [int(t) for t in tokens]
        except ValueError:
            coord_ints = None
    if ndim == 0 and (mode == "coordinate" or mode == "auto") and query in ("0", "scalar", ""):
        coord_ints = []
    resolved_mode = "coordinate" if coord_ints is not None else "value"
    if mode == "coordinate" and coord_ints is None:
        raise SliceError(
            "invalid_request",
            f"coordinate search needs {ndim} integer coordinate(s); got {query!r}",
            status=400,
            details={"reason": "invalid_coordinate", "ndim": ndim},
        )

    total = int(view.numel())
    flat = view.reshape(-1)
    matches: list[dict[str, Any]] = []
    total_matches = 0
    search_tolerance = tolerance

    if resolved_mode == "coordinate":
        assert coord_ints is not None
        idx_norm: list[int] = []
        ok = len(coord_ints) == ndim
        if ok:
            for c, dim in zip(coord_ints, shape):
                ci = c + int(dim) if c < 0 else c
                if ci < 0 or ci >= int(dim):
                    ok = False
                    break
                idx_norm.append(ci)
        if ok:
            flat_index = 0
            for dim, ci in zip(shape, idx_norm):
                flat_index = flat_index * int(dim) + ci
            if 0 <= flat_index < total:
                total_matches = 1
                raw = flat[flat_index].item()
                cell = _cell_value(raw, dtype, operation)
                matches.append({
                    "flat_index": int(flat_index),
                    "coord": list(idx_norm),
                    "value": cell["value"],
                    "exact": cell["exact"],
                    "masked": bool(cell["masked"]),
                    "nonfinite": bool(cell["nonfinite"]),
                })
    else:
        q_low = query.lower()
        op_mask = None
        numeric_query: float | None = None
        try:
            numeric_query = float(query)
        except ValueError:
            numeric_query = None
        if dtype.startswith("float"):
            if q_low == "nan":
                op_mask = torch.isnan(flat)
            elif q_low in ("inf", "+inf", "infinity", "+infinity"):
                op_mask = torch.isposinf(flat)
            elif q_low in ("-inf", "-infinity"):
                op_mask = torch.isneginf(flat)
            elif q_low == "masked":
                if operation == "mask_setup":
                    op_mask = flat.to(torch.bool)
                else:
                    op_mask = torch.isneginf(flat)
        elif q_low == "masked" and operation == "mask_setup":
            op_mask = flat.to(torch.bool)
        if op_mask is None:
            if numeric_query is None or not math.isfinite(numeric_query):
                raise SliceError(
                    "invalid_request",
                    "value search expects a finite number, nan, inf, -inf or masked",
                    status=400,
                    details={"reason": "invalid_search_value", "query": query},
                )
            if dtype.startswith("bool"):
                if numeric_query not in (0.0, 1.0):
                    op_mask = torch.zeros(flat.shape, dtype=torch.bool)
                else:
                    op_mask = flat == bool(numeric_query)
            elif dtype.startswith("float") or dtype.startswith("int") or dtype.startswith("uint"):
                f64 = flat.to(torch.float64)
                if search_tolerance is None:
                    search_tolerance = 1e-6
                op_mask = torch.isfinite(f64) & torch.isclose(
                    f64, torch.tensor(float(numeric_query), dtype=torch.float64),
                    rtol=0.0, atol=float(search_tolerance),
                )
        if op_mask is None:
            op_mask = torch.zeros(flat.shape, dtype=torch.bool)
        indices = torch.nonzero(op_mask.reshape(-1), as_tuple=False).reshape(-1)
        total_matches = int(indices.numel())
        for idx_t in indices[:limit].tolist():
            idx_i = int(idx_t)
            cell = _cell_value(flat[idx_i].item(), dtype, operation)
            matches.append({
                "flat_index": idx_i,
                "coord": _coords_for_flat(idx_i, shape),
                "value": cell["value"],
                "exact": cell["exact"],
                "masked": bool(cell["masked"]),
                "nonfinite": bool(cell["nonfinite"]),
            })
        if search_tolerance is None:
            search_tolerance = 0.0
    return {
        "query": query,
        "mode": resolved_mode,
        "requested_mode": mode,
        "limit": int(limit),
        "tolerance": None if resolved_mode == "coordinate" else float(search_tolerance or 0.0),
        "total_matches": int(total_matches),
        "returned": len(matches),
        "truncated": bool(total_matches > len(matches)),
        "matches": matches,
    }


# ---------------------------------------------------------- charts (ticket 08)
def _chart_scale_transform(value: float | int | bool, scale: str) -> float | None:
    try:
        f = float(value)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    if scale == "log":
        if f <= 0:
            return None
        out = math.log(f)
    elif scale == "symlog":
        out = math.copysign(math.log1p(abs(f) / SYMLOG_C), f) if f != 0 else 0.0
    else:
        out = f
    return out if math.isfinite(out) else None


def _chart_transform_tensor(vals: torch.Tensor, scale: str) -> torch.Tensor:
    if scale == "log":
        return torch.log(vals)
    if scale == "symlog":
        return torch.sign(vals) * torch.log1p(vals.abs() / SYMLOG_C)
    return vals


def _chart_scale_meta(
    *,
    raw_min: float | None,
    raw_max: float | None,
    finite_count: int,
    nonpositive_count: int,
    requested: str,
    log_axis_min: float | None = None,
) -> dict[str, Any]:
    if requested not in CHART_SCALES:
        requested = "linear"
    log_valid = bool(finite_count > 0 and raw_min is not None and raw_min > 0)
    if log_axis_min is not None and not (math.isfinite(log_axis_min) and log_axis_min > 0):
        log_valid = False
    symlog_valid = bool(finite_count > 0)
    available = {"linear": True, "log": log_valid, "symlog": symlog_valid}
    effective = requested
    fallback_reason: str | None = None
    valid = True
    if requested == "log" and not log_valid:
        effective = "linear"
        valid = False
        if finite_count == 0:
            fallback_reason = "log scale needs at least one finite value"
        elif log_axis_min is not None and log_axis_min <= 0:
            fallback_reason = "log scale requires a positive axis range"
        else:
            fallback_reason = f"log scale requires positive finite values; {nonpositive_count} value(s) are <= 0"
    elif requested == "symlog" and not symlog_valid:
        effective = "linear"
        valid = False
        fallback_reason = "symlog scale needs at least one finite value"
    constant = bool(finite_count > 0 and raw_min is not None and raw_max is not None and raw_min == raw_max)
    return {
        "requested": requested,
        "effective": effective,
        "valid": bool(valid),
        "fallback": bool(requested != effective),
        "fallback_reason": fallback_reason,
        "available": available,
        "constant": constant,
        "symlog_c": SYMLOG_C,
        "nonpositive_count": int(nonpositive_count),
        "clipped_inputs": int(nonpositive_count if requested == "log" and not log_valid else 0),
        "domain": {
            "min": json_float(raw_min),
            "max": json_float(raw_max),
        },
    }


def _chart_domains(
    *,
    raw_min: float | None,
    raw_max: float | None,
    finite_count: int,
    axis_min: float | None,
    axis_max: float | None,
    scale: str,
) -> dict[str, Any]:
    plot_min = _chart_scale_transform(axis_min, scale) if axis_min is not None else None
    plot_max = _chart_scale_transform(axis_max, scale) if axis_max is not None else None
    data_plot_min = _chart_scale_transform(raw_min, scale) if raw_min is not None else None
    data_plot_max = _chart_scale_transform(raw_max, scale) if raw_max is not None else None
    baseline_plot = _chart_scale_transform(0.0, scale) if scale != "log" else None
    in_axis = bool(
        axis_min is not None and axis_max is not None and axis_min <= 0.0 <= axis_max
    )
    degenerate = bool(axis_min is not None and axis_max is not None and axis_min == axis_max)
    return {
        "data": {"min": json_float(raw_min), "max": json_float(raw_max)},
        "plot_data": {"min": json_float(data_plot_min), "max": json_float(data_plot_max)},
        "axis": {"min": json_float(axis_min), "max": json_float(axis_max)},
        "plot_axis": {"min": json_float(plot_min), "max": json_float(plot_max)},
        "baseline": {
            "value": 0.0,
            "plot": json_float(baseline_plot),
            "plottable": bool(scale != "log"),
            "in_axis": in_axis,
        },
        "constant": bool(finite_count > 0 and raw_min is not None and raw_max is not None and raw_min == raw_max),
        "degenerate": degenerate,
    }


def _chart_cell(
    raw: Any,
    flat_index: int,
    shape: Sequence[int],
    dtype: str,
    operation: str | None,
    effective_scale: str,
) -> dict[str, Any]:
    cell = _cell_value(raw, dtype, operation)
    plot_value = None
    if not cell["nonfinite"]:
        plot_value = _chart_scale_transform(cell["value"], effective_scale)
    return {
        "flat_index": int(flat_index),
        "coord": _coords_for_flat(int(flat_index), shape),
        "value": cell["value"],
        "exact": cell["exact"],
        "plot_value": json_float(plot_value),
        "masked": bool(cell["masked"]),
        "nonfinite": bool(cell["nonfinite"]),
    }


def _chart_layout(shape: Sequence[int]) -> dict[str, Any]:
    sh = [int(d) for d in shape]
    total = 1
    for d in sh:
        total *= d
    if total == 0:
        rows = 0
        cols = 0
    elif len(sh) == 0:
        rows, cols = 1, 1
    elif len(sh) == 1:
        rows, cols = sh[0], 1
    else:
        rows = 1
        for d in sh[:-1]:
            rows *= d
        cols = sh[-1]
    return {
        "shape": sh,
        "rank": len(sh),
        "rows": int(rows),
        "cols": int(cols),
        "total_cells": int(total),
    }


def validate_chart_request(
    chart_req: Mapping[str, Any] | None,
    plan: SelectionPlan,
    budgets: SliceBudgets,
) -> dict[str, Any]:
    req = dict(chart_req or {})
    kind = str(req.get("kind") or "histogram")
    if kind not in CHART_KINDS:
        raise SliceError(
            "invalid_request", f"unknown chart kind {kind!r}; expected one of {list(CHART_KINDS)}",
            status=400, details={"reason": "invalid_chart_kind", "kind": kind},
        )
    scale = str(req.get("scale") or "linear")
    if scale not in CHART_SCALES:
        raise SliceError(
            "invalid_request", f"unknown chart scale {scale!r}; expected one of {list(CHART_SCALES)}",
            status=400, details={"reason": "invalid_chart_scale", "scale": scale},
        )
    order = str(req.get("order") or "index")
    if order not in CHART_ORDERS:
        raise SliceError(
            "invalid_request", f"unknown chart order {order!r}; expected one of {list(CHART_ORDERS)}",
            status=400, details={"reason": "invalid_chart_order", "order": order},
        )
    bins = int(req.get("bins", 32))
    if bins < 1 or bins > MAX_CHART_BINS:
        raise SliceError(
            "invalid_request", f"histogram bins must be between 1 and {MAX_CHART_BINS}",
            status=400, details={"reason": "invalid_bins", "bins": bins, "max_bins": MAX_CHART_BINS},
        )
    bin_range_raw = req.get("bin_range")
    bin_range: list[float] | None = None
    if bin_range_raw is not None:
        if not isinstance(bin_range_raw, (list, tuple)) or len(bin_range_raw) != 2:
            raise SliceError(
                "invalid_request", "bin_range must be a [lo, hi] pair", status=400,
                details={"reason": "invalid_bin_range"},
            )
        try:
            lo, hi = float(bin_range_raw[0]), float(bin_range_raw[1])
        except Exception as exc:
            raise SliceError("invalid_request", "bin_range must contain finite numbers", status=400) from exc
        if not (math.isfinite(lo) and math.isfinite(hi)) or not (lo < hi):
            raise SliceError(
                "invalid_request", "bin_range must satisfy finite lo < hi", status=400,
                details={"reason": "invalid_bin_range", "lo": lo, "hi": hi},
            )
        bin_range = [lo, hi]
    top_n = int(req.get("top_n", 0) or 0)
    if top_n < 0 or top_n > 100_000:
        raise SliceError(
            "invalid_request", "top_n must be between 0 and 100000", status=400,
            details={"reason": "invalid_top_n", "top_n": top_n},
        )
    trace_raw = req.get("trace")
    trace: dict[str, Any] | None = None
    if trace_raw is not None:
        if kind != "line":
            raise SliceError(
                "invalid_request", "named-axis trace requires kind 'line'", status=400,
                details={"reason": "trace_requires_line", "kind": kind},
            )
        if not isinstance(trace_raw, Mapping):
            raise SliceError("invalid_request", "trace must be an object", status=400)
        if str(trace_raw.get("mode") or "axis") != "axis":
            raise SliceError(
                "invalid_request", f"unknown trace mode {trace_raw.get('mode')!r}", status=400,
                details={"reason": "invalid_trace_mode"},
            )
        axis = str(trace_raw.get("axis") or "")
        out_axes = list(plan.output_axes)
        out_shape = list(plan.output_shape)
        if not out_axes:
            raise SliceError(
                "invalid_request", "scalar view has no named axis to trace", status=400,
                details={"reason": "no_named_axes_for_trace"},
            )
        if axis not in out_axes:
            raise SliceError(
                "invalid_request", f"unknown trace axis {axis!r}; view axes are {out_axes}", status=400,
                details={"reason": "unknown_trace_axis", "axis": axis, "axes": out_axes},
            )
        fixed_raw = trace_raw.get("fixed") or {}
        if not isinstance(fixed_raw, Mapping):
            raise SliceError("invalid_request", "trace.fixed must be an object of axis -> coordinate", status=400)
        dims = dict(zip(out_axes, out_shape))
        fixed: dict[str, int] = {}
        for k, v in fixed_raw.items():
            key = str(k)
            if key == axis:
                raise SliceError(
                    "invalid_request", f"trace.fixed cannot fix the traced axis {axis!r}", status=400,
                    details={"reason": "trace_axis_fixed_conflict", "axis": axis},
                )
            if key not in dims:
                raise SliceError(
                    "invalid_request", f"unknown trace fixed axis {key!r}; view axes are {out_axes}", status=400,
                    details={"reason": "unknown_fixed_axis", "axis": key, "axes": out_axes},
                )
            if isinstance(v, bool) or not isinstance(v, int):
                raise SliceError(
                    "invalid_request", f"trace fixed coordinate for {key!r} must be an integer", status=400,
                    details={"reason": "fixed_coordinate_integer", "axis": key},
                )
            idx = int(v)
            dim = int(dims[key])
            if idx < 0 or idx >= dim:
                raise SliceError(
                    "invalid_request",
                    f"trace fixed coordinate {key}={idx} is out of bounds for size {dim}",
                    status=400,
                    details={"reason": "fixed_coordinate_out_of_bounds", "axis": key, "index": idx, "size": dim},
                )
            fixed[key] = idx
        for a in out_axes:
            if a != axis and a not in fixed:
                fixed[a] = 0
        trace = {"mode": "axis", "axis": axis, "fixed": fixed}
    max_cells = max(1, min(int(budgets.max_slice_elements), 4096))
    default_limit = max_cells if (kind == "heatmap" or trace is not None) else max(1, min(max_cells, 512))
    offset = int(req.get("offset", 0) or 0)
    if offset < 0 or offset > 1_000_000_000_000:
        raise SliceError("invalid_request", "chart offset must be >= 0", status=400)
    limit_raw = req.get("limit")
    limit = default_limit if limit_raw is None else int(limit_raw)
    if limit < 1:
        raise SliceError("invalid_request", "chart limit must be >= 1", status=400)
    if limit > max_cells:
        raise SliceError(
            "oversized",
            f"chart limit {limit} exceeds the chart point budget {max_cells}",
            status=413,
            details={"budget": "chart_points", "limit": limit, "max_points": max_cells},
        )
    drill_raw = req.get("drill")
    drill: dict[str, Any] | None = None
    if drill_raw is not None:
        if not isinstance(drill_raw, Mapping):
            raise SliceError("invalid_request", "drill must be an object", status=400)
        if kind != "histogram":
            raise SliceError(
                "invalid_request", "drill is only available for histogram charts", status=400,
                details={"reason": "drill_requires_histogram"},
            )
        group = drill_raw.get("group")
        bin_index = drill_raw.get("bin_index")
        if group is not None and str(group) not in CHART_DRILL_GROUPS:
            raise SliceError(
                "invalid_request", f"unknown drill group {group!r}", status=400,
                details={"reason": "invalid_drill_group"},
            )
        if group is None and bin_index is None:
            raise SliceError("invalid_request", "drill needs bin_index or group", status=400)
        if group is not None and bin_index is not None:
            raise SliceError("invalid_request", "drill accepts either bin_index or group, not both", status=400)
        if bin_index is not None:
            if isinstance(bin_index, bool) or not isinstance(bin_index, int) or bin_index < 0:
                raise SliceError("invalid_request", "drill bin_index must be a non-negative integer", status=400)
        d_offset = int(drill_raw.get("offset", 0) or 0)
        if d_offset < 0:
            raise SliceError("invalid_request", "drill offset must be >= 0", status=400)
        d_limit = int(drill_raw.get("limit", 64) or 64)
        if d_limit < 1:
            raise SliceError("invalid_request", "drill limit must be >= 1", status=400)
        if d_limit > max_cells:
            raise SliceError(
                "oversized",
                f"drill limit {d_limit} exceeds the chart point budget {max_cells}",
                status=413,
                details={"budget": "chart_points", "limit": d_limit, "max_points": max_cells},
            )
        drill = {
            "bin_index": int(bin_index) if bin_index is not None else None,
            "group": str(group) if group is not None else None,
            "offset": int(d_offset),
            "limit": int(d_limit),
        }
    return {
        "kind": kind,
        "bins": int(bins),
        "bin_range": bin_range,
        "scale": scale,
        "order": order,
        "top_n": int(top_n),
        "offset": int(offset),
        "limit": int(limit),
        "drill": drill,
        "max_cells": int(max_cells),
        "plan_numel": int(plan.output_numel),
        "trace": trace,
    }


def _chart_masks(flat: torch.Tensor, vals64: torch.Tensor, operation: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    total = int(vals64.numel())
    is_float = bool(flat.is_floating_point())
    if is_float:
        nan_mask = torch.isnan(vals64)
        posinf_mask = torch.isposinf(vals64)
        neginf_mask = torch.isneginf(vals64)
    else:
        z = torch.zeros(total, dtype=torch.bool, device=vals64.device)
        nan_mask, posinf_mask, neginf_mask = z, z, z
    nonfinite_mask = nan_mask | posinf_mask | neginf_mask
    finite_mask = torch.isfinite(vals64)
    nan_count = int(nan_mask.sum().item())
    posinf_count = int(posinf_mask.sum().item())
    neginf_count = int(neginf_mask.sum().item())
    nonfinite_count = int(nonfinite_mask.sum().item())
    finite_count = int(finite_mask.sum().item())
    if str(operation) == "mask_setup":
        if total:
            masked_mask = flat.to(torch.bool).reshape(-1)
        else:
            masked_mask = torch.zeros(0, dtype=torch.bool, device=vals64.device)
        masked_semantics = "boolean_mask_true_entries"
    else:
        masked_mask = neginf_mask
        masked_semantics = "neg_inf_mask_entries"
    masked_count = int(masked_mask.sum().item())
    totals: dict[str, Any] = {
        "total_entries": total,
        "included_finite": finite_count,
        "excluded": {
            "total": nonfinite_count,
            "nan": nan_count,
            "posinf": posinf_count,
            "neginf": neginf_count,
            "out_of_range": 0,
        },
        "masked": {
            "count": masked_count,
            "semantics": masked_semantics,
            "included_in_finite": bool(operation == "mask_setup"),
            "subset_of_nonfinite": bool(operation != "mask_setup"),
        },
        "empty": bool(total == 0),
    }
    masks = {
        "finite": finite_mask,
        "nonfinite": nonfinite_mask,
        "nan": nan_mask,
        "posinf": posinf_mask,
        "neginf": neginf_mask,
        "masked": masked_mask,
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "nan_count": nan_count,
        "posinf_count": posinf_count,
        "neginf_count": neginf_count,
        "masked_count": masked_count,
    }
    return totals, masks


def _chart_bin_index(vals: torch.Tensor, lo: float, hi: float, bins: int, degenerate: bool) -> torch.Tensor:
    if degenerate:
        return torch.zeros_like(vals, dtype=torch.long)
    width = (hi - lo) / float(bins)
    if width <= 0:
        return torch.zeros_like(vals, dtype=torch.long)
    idx = torch.floor((vals - lo) / width).to(torch.long)
    return idx.clamp_(0, bins - 1)


def _chart_bins_and_drill(
    *,
    flat: torch.Tensor,
    vals64: torch.Tensor,
    masks: Mapping[str, Any],
    totals: dict[str, Any],
    shape: Sequence[int],
    dtype: str,
    operation: str | None,
    effective_scale: str,
    cfg: Mapping[str, Any],
    raw_min: float | None,
    raw_max: float | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    finite_count = int(masks["finite_count"])
    finite_vals = vals64[masks["finite"]]
    requested_bins = int(cfg["bins"])
    explicit = cfg.get("bin_range") is not None
    bin_list: list[dict[str, Any]] = []
    degenerate = False
    lo: float | None = None
    hi: float | None = None
    width: float | None = None
    counts_list: list[int] = []
    out_of_range = 0
    bincount = 0
    if explicit:
        lo, hi = float(cfg["bin_range"][0]), float(cfg["bin_range"][1])
        bincount = requested_bins
        width = (hi - lo) / float(bincount)
        if finite_count:
            in_range = (finite_vals >= lo) & (finite_vals <= hi)
            in_vals = finite_vals[in_range]
            out_of_range = int(finite_count - int(in_vals.numel()))
            if in_vals.numel():
                idx = torch.floor((in_vals - lo) / width).to(torch.long).clamp_(0, bincount - 1)
                counts_list = torch.bincount(idx, minlength=bincount)[:bincount].tolist()
            else:
                counts_list = [0] * bincount
        else:
            counts_list = [0] * bincount
    elif finite_count == 0:
        lo = hi = None
        bincount = 0
        counts_list = []
    elif raw_min is not None and raw_max is not None and raw_min == raw_max:
        degenerate = True
        lo = hi = float(raw_min)
        bincount = 1
        width = 0.0
        counts_list = [finite_count]
    else:
        assert raw_min is not None and raw_max is not None
        lo, hi = float(raw_min), float(raw_max)
        bincount = requested_bins
        width = (hi - lo) / float(bincount)
        idx = torch.floor((finite_vals - lo) / width).to(torch.long).clamp_(0, bincount - 1)
        counts_list = torch.bincount(idx, minlength=bincount)[:bincount].tolist()

    if lo is not None and hi is not None:
        for i in range(bincount):
            if degenerate:
                blo, bhi = lo, hi
            elif explicit:
                blo = lo + i * float(width)
                bhi = hi if i == bincount - 1 else lo + (i + 1) * float(width)
            else:
                blo = lo + i * float(width)
                bhi = hi if i == bincount - 1 else lo + (i + 1) * float(width)
            cell_rule = "[lo, hi)" if (not degenerate and i < bincount - 1) else (
                "degenerate constant value (lo == hi)" if degenerate else "[lo, hi]"
            )
            bin_list.append({
                "index": i,
                "lo": json_float(blo),
                "hi": json_float(bhi),
                "count": int(counts_list[i]),
                "cell_expression": cell_rule,
            })
    max_count = max(counts_list) if counts_list else 0
    bins_sum = int(sum(counts_list))
    totals["excluded"]["out_of_range"] = int(out_of_range)
    totals["excluded"]["binned_outside_range"] = int(out_of_range)
    totals["plotted_finite"] = int(bins_sum)
    accounting = {
        "sum_bin_counts": int(bins_sum),
        "out_of_range": int(out_of_range),
        "included_finite": int(finite_count),
        "excluded_nonfinite": int(masks["nonfinite_count"]),
        "total_entries": int(totals["total_entries"]),
        "balanced": bool(bins_sum + out_of_range + int(masks["nonfinite_count"]) == int(totals["total_entries"])),
        "bins_match_finite": bool(bins_sum + out_of_range == int(finite_count)),
    }
    binning = {
        "requested_bins": int(requested_bins),
        "bin_count": int(len(bin_list)),
        "method": "uniform_linear",
        "range": [json_float(lo), json_float(hi)] if lo is not None and hi is not None else None,
        "width": json_float(width),
        "auto_range": bool(not explicit),
        "explicit_range": bool(explicit),
        "degenerate": bool(degenerate),
        "edge_rule": "half-open [lo, hi) except the final bin includes hi",
        "empty": bool(len(bin_list) == 0),
    }
    drill_meta: dict[str, Any] = {
        "requested": bool(cfg.get("drill") is not None),
        "result": None,
    }
    drill_req = cfg.get("drill")
    if drill_req is not None:
        group = drill_req.get("group")
        bin_index = drill_req.get("bin_index")
        d_offset = int(drill_req["offset"])
        d_limit = int(drill_req["limit"])
        if group == "nonfinite":
            mask = masks["nonfinite"]
            group_label = "nonfinite (excluded from histogram)"
            bin_info = None
            selected_bin = None
        elif group == "masked":
            mask = masks["masked"]
            group_label = "masked"
            bin_info = None
            selected_bin = None
        else:
            assert bin_index is not None
            if bin_index < 0 or bin_index >= len(bin_list):
                raise SliceError(
                    "invalid_request",
                    f"drill bin_index {bin_index} is outside histogram bins 0..{len(bin_list) - 1}",
                    status=400,
                    details={"reason": "bin_out_of_range", "bin_index": int(bin_index), "bin_count": len(bin_list)},
                )
            selected_bin = bin_list[bin_index]
            bin_info = selected_bin
            group_label = f"histogram bin #{bin_index} [{selected_bin['lo']}, {selected_bin['hi']}]"
            if degenerate:
                mask = masks["finite"]
            else:
                assert lo is not None and hi is not None and width is not None and width > 0
                idx_all = _chart_bin_index(vals64, lo, hi, bincount, False)
                in_range = (vals64 >= lo) & (vals64 <= hi) & masks["finite"]
                mask = in_range & (idx_all == int(bin_index))
        member_indices = torch.nonzero(mask.reshape(-1), as_tuple=False).reshape(-1)
        total_members = int(member_indices.numel())
        if d_offset > total_members:
            raise SliceError(
                "invalid_request",
                f"drill offset {d_offset} is beyond the member count {total_members}",
                status=400,
                details={"reason": "offset_out_of_range", "offset": d_offset, "total_members": total_members},
            )
        page_indices = member_indices[d_offset: d_offset + d_limit].tolist()
        flat_view = flat.reshape(-1)
        cells = [
            _chart_cell(flat_view[int(i)].item(), int(i), shape, dtype, operation, effective_scale)
            for i in page_indices
        ]
        next_offset = int(d_offset + len(cells)) if d_offset + len(cells) < total_members else None
        drill_meta["result"] = {
            "group": "bin" if group is None else str(group),
            "group_label": group_label,
            "bin_index": int(bin_index) if bin_index is not None else None,
            "bin": copy.deepcopy(bin_info),
            "offset": int(d_offset),
            "limit": int(d_limit),
            "returned": int(len(cells)),
            "total_members": int(total_members),
            "next_offset": next_offset,
            "has_more": bool(next_offset is not None),
            "members_are_raw": True,
            "cells": cells,
            "source": "raw replay-derived cells selected from the full tensor view (not aggregated)",
        }
    hist_extra = {
        "bins": bin_list,
        "binning": binning,
        "accounting": accounting,
        "drill_meta": drill_meta,
        "bin_lo": lo,
        "bin_hi": hi,
        "max_count": int(max_count),
    }
    return hist_extra, hist_extra["bins"], accounting, drill_meta


def compute_chart_data(
    view: torch.Tensor,
    shape: Sequence[int],
    axes: Sequence[str],
    dtype: str,
    operation: str | None,
    chart_req: Mapping[str, Any],
    budgets: SliceBudgets,
    plan: SelectionPlan | None = None,
    event_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Authoritative full-data chart aggregation and bounded raw point extraction."""
    shape_list = [int(d) for d in shape]
    axes_list = [str(a) for a in axes]
    if plan is None:
        # Validate against a no-op plan when called directly from tests.
        plan = plan_selection(shape_list, axes_list, {})
    cfg = validate_chart_request(chart_req, plan, budgets)
    kind = cfg["kind"]
    flat = view.reshape(-1)
    vals64 = flat.to(torch.float64).reshape(-1)
    totals, masks = _chart_masks(flat, vals64, operation)
    finite_mask = masks["finite"]
    finite_count = int(masks["finite_count"])
    nonfinite_count = int(masks["nonfinite_count"])
    finite_vals = vals64[finite_mask]
    if finite_count:
        raw_min = float(finite_vals.min().item())
        raw_max = float(finite_vals.max().item())
        nonpositive_count = int((finite_vals <= 0).sum().item())
    else:
        raw_min = raw_max = None
        nonpositive_count = 0
    total_entries = int(totals["total_entries"])

    base: dict[str, Any] = {
        "schema": CHART_SCHEMA,
        "version": CHART_VERSION,
        "kind": kind,
        "shape": shape_list,
        "axes": axes_list,
        "dtype": str(dtype),
        "operation": operation,
        "units": units_for_operation(operation, dtype),
        "raw": bool(kind != "histogram"),
        "aggregated": bool(kind == "histogram"),
        "sampled": False,
        "trace": None,
        "labels": {
            "values": "raw replay-derived exact values from the immutable detached snapshot",
            "aggregated": (
                "histogram bins/counts are aggregated derived calculations over every finite entry"
                if kind == "histogram" else "not aggregated: every plotted point is a raw cell"
            ),
            "excluded": "nonfinite entries (nan, +inf, -inf) are excluded from finite plots and counted exactly",
            "scale": "scale transforms are layout-only; exact raw values remain unrounded",
        },
    }

    trace_cfg = cfg.get("trace")
    if trace_cfg is not None:
        axis = str(trace_cfg["axis"])
        ax_idx = axes_list.index(axis)
        axis_size = int(shape_list[ax_idx])
        dims = dict(zip(axes_list, shape_list))
        fixed = {str(k): int(v) for k, v in trace_cfg["fixed"].items()}
        offset = int(cfg["offset"])
        limit = int(cfg["limit"])
        if offset > axis_size:
            raise SliceError(
                "invalid_request", f"trace offset {offset} is beyond axis size {axis_size}",
                status=400,
                details={"reason": "offset_out_of_range", "offset": offset, "axis_size": axis_size},
            )
        token_uids_ctx = [int(u) for u in ((event_context or {}).get("token_uids") or [])]
        token_map = bool(token_uids_ctx) and len(token_uids_ctx) == axis_size and axis in ("token", "query", "key")
        flat_view = flat.reshape(-1)
        is_float_view = bool(flat.is_floating_point())

        def coords_for_trace(i: int) -> list[int]:
            coord = [int(fixed.get(a, 0)) for a in axes_list]
            coord[ax_idx] = int(i)
            return coord

        def flat_for_coord(coord: Sequence[int]) -> int:
            flat_idx = 0
            for c, d in zip(coord, shape_list):
                flat_idx = flat_idx * int(d) + int(c)
            return int(flat_idx)

        window_end = min(axis_size, offset + limit)
        trace_finite = 0
        trace_nonfinite = 0
        trace_nan = 0
        trace_posinf = 0
        trace_neginf = 0
        trace_nonpositive = 0
        trace_min: float | None = None
        trace_max: float | None = None
        window_raw_items: list[tuple[int, int, list[int], Any]] = []
        trace_gaps: list[dict[str, Any]] = []
        trace_gaps_total = 0
        for i in range(axis_size):
            coord = coords_for_trace(i)
            flat_idx = flat_for_coord(coord)
            raw = flat_view[flat_idx].item()
            raw_float = float(raw)
            reason: str | None = None
            if is_float_view and math.isnan(raw_float):
                reason = "nan"
                trace_nan += 1
            elif is_float_view and math.isinf(raw_float):
                if raw_float > 0:
                    reason = "posinf"
                    trace_posinf += 1
                else:
                    reason = "neginf"
                    trace_neginf += 1
            if reason is not None:
                trace_nonfinite += 1
                trace_gaps_total += 1
                if len(trace_gaps) < 64:
                    masked = bool((str(operation) == "mask_setup" and bool(raw)) or reason == "neginf")
                    trace_gaps.append({
                        "flat_index": int(flat_idx),
                        "coord": coord,
                        "trace_index": int(i),
                        "trace_token_uid": int(token_uids_ctx[i]) if token_map else None,
                        "reason": reason,
                        "masked": masked,
                    })
                continue
            trace_finite += 1
            if trace_min is None or raw_float < trace_min:
                trace_min = raw_float
            if trace_max is None or raw_float > trace_max:
                trace_max = raw_float
            if raw_float <= 0:
                trace_nonpositive += 1
            if offset <= i < window_end:
                window_raw_items.append((i, flat_idx, coord, raw))
        trace_scale_meta = _chart_scale_meta(
            raw_min=trace_min,
            raw_max=trace_max,
            finite_count=trace_finite,
            nonpositive_count=trace_nonpositive,
            requested=cfg["scale"],
        )
        trace_effective_scale = trace_scale_meta["effective"]
        points = []
        for i, flat_idx, coord, raw in window_raw_items:
            cell = _chart_cell(raw, flat_idx, shape_list, dtype, operation, trace_effective_scale)
            cell["trace_index"] = int(i)
            cell["trace_token_uid"] = int(token_uids_ctx[i]) if token_map else None
            points.append(cell)
        if trace_effective_scale == "log":
            axis_min, axis_max = trace_min, trace_max
        elif trace_finite:
            assert trace_min is not None and trace_max is not None
            axis_min, axis_max = min(trace_min, 0.0), max(trace_max, 0.0)
        else:
            axis_min = axis_max = None
        domains = _chart_domains(
            raw_min=trace_min,
            raw_max=trace_max,
            finite_count=trace_finite,
            axis_min=axis_min,
            axis_max=axis_max,
            scale=trace_effective_scale,
        )
        next_offset = offset + limit if offset + limit < axis_size else None
        returned = len(points)
        totals["plotted_finite"] = int(trace_finite)
        totals["rendered_points"] = int(returned)
        trace_meta = {
            "mode": "axis",
            "axis": axis,
            "axis_index": int(ax_idx),
            "axis_size": int(axis_size),
            "fixed": {a: int(fixed.get(a, 0)) for a in axes_list if a != axis},
            "fixed_resolved": {a: int(fixed.get(a, 0)) for a in axes_list if a != axis},
            "event_index": (event_context or {}).get("index"),
            "token_uids": token_uids_ctx,
            "token_axis": bool(axis in ("token", "query", "key")),
            "token_uids_matched": bool(token_map),
            "token_mapping_note": (
                "trace coordinate maps to event token_uids by axis index"
                if token_map else
                "event token_uids do not match trace axis length; token UID is not assigned to points"
            ),
            "total_positions": int(axis_size),
            "finite_positions": int(trace_finite),
            "nonfinite_positions": int(trace_nonfinite),
            "nan_positions": int(trace_nan),
            "posinf_positions": int(trace_posinf),
            "neginf_positions": int(trace_neginf),
            "gaps_total": int(trace_gaps_total),
            "gaps_shown": len(trace_gaps),
            "gaps_truncated": bool(trace_gaps_total > len(trace_gaps)),
            "bounded": bool(next_offset is not None),
            "label": f"named-axis trace along {axis!r} at fixed coordinates {', '.join(f'{k}={v}' for k, v in fixed.items() if k != axis) or 'none'}",
        }
        base.update({
            "scale": trace_scale_meta,
            "totals": totals,
            "domains": domains,
            "points": points,
            "window": {
                "offset": int(offset),
                "limit": int(limit),
                "returned": int(returned),
                "selected_total": int(trace_finite),
                "matched_total": int(axis_size),
                "total_points": int(axis_size),
                "total_positions": int(axis_size),
                "finite_positions": int(trace_finite),
                "nonfinite_positions": int(trace_nonfinite),
                "next_offset": next_offset,
                "has_more": bool(next_offset is not None),
                "complete": bool(next_offset is None and offset == 0),
                "truncated": bool(next_offset is not None),
            },
            "ranking": {
                "order": "index",
                "top_n": 0,
                "ranked_over_total_finite": int(trace_finite),
                "selected_total": int(trace_finite),
                "truncated_by_top_n": False,
                "ranked_order": None,
            },
            "gaps": trace_gaps,
            "gaps_total": int(trace_gaps_total),
            "gaps_truncated": bool(trace_gaps_total > len(trace_gaps)),
            "layout": None,
            "aggregation": None,
            "trace": trace_meta,
        })
        return base

    if kind == "histogram":
        hist_extra, _, accounting, drill_meta = _chart_bins_and_drill(
            flat=flat,
            vals64=vals64,
            masks=masks,
            totals=totals,
            shape=shape_list,
            dtype=dtype,
            operation=operation,
            effective_scale="linear",  # provisional; rebind below after scale resolution
            cfg=cfg,
            raw_min=raw_min,
            raw_max=raw_max,
        )
        lo = hist_extra["bin_lo"]
        hi = hist_extra["bin_hi"]
        scale_meta = _chart_scale_meta(
            raw_min=raw_min,
            raw_max=raw_max,
            finite_count=finite_count,
            nonpositive_count=nonpositive_count,
            requested=cfg["scale"],
            log_axis_min=lo if lo is not None else None,
        )
        effective_scale = scale_meta["effective"]
        if effective_scale != "linear":
            hist_extra, _, accounting, drill_meta = _chart_bins_and_drill(
                flat=flat,
                vals64=vals64,
                masks=masks,
                totals=totals,
                shape=shape_list,
                dtype=dtype,
                operation=operation,
                effective_scale=effective_scale,
                cfg=cfg,
                raw_min=raw_min,
                raw_max=raw_max,
            )
            lo = hist_extra["bin_lo"]
            hi = hist_extra["bin_hi"]
        if lo is not None and hi is not None:
            axis_min, axis_max = lo, hi
        else:
            axis_min = axis_max = None
        domains = _chart_domains(
            raw_min=raw_min, raw_max=raw_max, finite_count=finite_count,
            axis_min=axis_min, axis_max=axis_max, scale=effective_scale,
        )
        domains["count"] = {
            "min": 0,
            "max": int(hist_extra["max_count"]),
            "degenerate": bool(hist_extra["max_count"] == 0),
        }
        counts_plot = None
        if hi is not None and lo is not None and effective_scale in ("linear", "symlog"):
            counts_plot = {"min": 0, "max": int(hist_extra["max_count"])}
        base.update({
            "scale": scale_meta,
            "totals": totals,
            "domains": domains,
            "bins": hist_extra["bins"],
            "binning": hist_extra["binning"],
            "accounting": accounting,
            "drill": drill_meta["result"],
            "aggregation": {
                "mode": "uniform_histogram",
                "group": "value bins",
                "bins": len(hist_extra["bins"]),
                "raw_members_link": "drill.bin_index selects exact raw cells in that bin",
            },
        })
        return base

    # Raw point charts: heatmap, signed_bars, scatter, line.
    scale_meta = _chart_scale_meta(
        raw_min=raw_min,
        raw_max=raw_max,
        finite_count=finite_count,
        nonpositive_count=nonpositive_count,
        requested=cfg["scale"],
    )
    effective_scale = scale_meta["effective"]
    offset = int(cfg["offset"])
    limit = int(cfg["limit"])
    order = cfg["order"]
    top_n = int(cfg["top_n"])

    if kind == "heatmap":
        layout = _chart_layout(shape_list)
        total_cells = int(layout["total_cells"])
        if offset > total_cells:
            raise SliceError(
                "invalid_request", f"chart offset {offset} is beyond total cells {total_cells}",
                status=400, details={"reason": "offset_out_of_range", "offset": offset, "total_cells": total_cells},
            )
        end = min(total_cells, offset + limit)
        flat_view = flat.reshape(-1)
        cells = [
            _chart_cell(flat_view[i].item(), i, shape_list, dtype, operation, effective_scale)
            for i in range(offset, end)
        ]
        returned = len(cells)
        next_offset = offset + returned if offset + returned < total_cells else None
        if effective_scale != "linear" and returned:
            # plot_value already computed with effective scale in _chart_cell
            pass
        totals["plotted_finite"] = int(sum(1 for c in cells if not c["nonfinite"]))
        totals["rendered_entries"] = int(returned)
        axis_min, axis_max = (raw_min, raw_max) if finite_count else (None, None)
        domains = _chart_domains(
            raw_min=raw_min, raw_max=raw_max, finite_count=finite_count,
            axis_min=axis_min, axis_max=axis_max, scale=effective_scale,
        )
        layout.update({
            "offset": int(offset),
            "limit": int(limit),
            "returned_cells": int(returned),
            "truncated": bool(next_offset is not None),
            "has_more": bool(next_offset is not None),
            "next_offset": next_offset,
        })
        base.update({
            "scale": scale_meta,
            "totals": totals,
            "domains": domains,
            "layout": layout,
            "cells": cells,
            "window": {
                "offset": int(offset),
                "limit": int(limit),
                "returned": int(returned),
                "total_cells": int(total_cells),
                "next_offset": next_offset,
                "has_more": bool(next_offset is not None),
                "complete": bool(next_offset is None and offset == 0),
                "truncated": bool(next_offset is not None),
            },
            "ranking": None,
            "gaps": [],
            "gaps_total": int(nonfinite_count),
            "aggregation": None,
        })
        return base

    finite_indices = torch.nonzero(finite_mask, as_tuple=False).reshape(-1)
    if order == "index" or finite_count == 0:
        ordered = finite_indices
    else:
        sub = vals64[finite_indices]
        if order == "abs_desc":
            key = sub.abs()
        elif order == "value_desc":
            key = sub
        else:
            key = -sub
        perm = torch.argsort(key, descending=True, stable=True)
        ordered = finite_indices[perm]
    matched_total = int(ordered.numel())
    selected_indices = ordered[:top_n] if top_n > 0 else ordered
    selected_total = int(selected_indices.numel())
    if offset > selected_total:
        raise SliceError(
            "invalid_request", f"chart offset {offset} is beyond matched points {selected_total}",
            status=400,
            details={"reason": "offset_out_of_range", "offset": offset, "matched_points": selected_total},
        )
    window_indices = selected_indices[offset: offset + limit].tolist()
    flat_view = flat.reshape(-1)
    points = [
        _chart_cell(flat_view[int(i)].item(), int(i), shape_list, dtype, operation, effective_scale)
        for i in window_indices
    ]
    returned = len(points)
    next_offset = offset + returned if offset + returned < selected_total else None
    totals["plotted_finite"] = int(selected_total)
    totals["rendered_points"] = int(returned)
    if kind == "signed_bars":
        axis_min = raw_min if effective_scale == "log" else min(raw_min, 0.0)
        axis_max = raw_max if effective_scale == "log" else max(raw_max, 0.0)
    elif kind in ("line", "scatter"):
        axis_min = raw_min if effective_scale == "log" else min(raw_min, 0.0)
        axis_max = raw_max if effective_scale == "log" else max(raw_max, 0.0)
    else:
        axis_min, axis_max = raw_min, raw_max
    domains = _chart_domains(
        raw_min=raw_min, raw_max=raw_max, finite_count=finite_count,
        axis_min=axis_min, axis_max=axis_max, scale=effective_scale,
    )
    nonfinite_indices = torch.nonzero(~finite_mask, as_tuple=False).reshape(-1)
    gaps: list[dict[str, Any]] = []
    for idx in nonfinite_indices[:32].tolist():
        i = int(idx)
        reason = "nonfinite"
        if bool(masks["nan"][i]):
            reason = "nan"
        elif bool(masks["posinf"][i]):
            reason = "posinf"
        elif bool(masks["neginf"][i]):
            reason = "neginf"
        gaps.append({
            "flat_index": i,
            "coord": _coords_for_flat(i, shape_list),
            "reason": reason,
            "masked": bool(masks["masked"][i]),
        })
    base.update({
        "scale": scale_meta,
        "totals": totals,
        "domains": domains,
        "points": points,
        "window": {
            "offset": int(offset),
            "limit": int(limit),
            "returned": int(returned),
            "selected_total": int(selected_total),
            "matched_total": int(matched_total),
            "total_points": int(finite_count),
            "next_offset": next_offset,
            "has_more": bool(next_offset is not None),
            "complete": bool(next_offset is None and offset == 0 and top_n in (0,)),
            "truncated": bool(next_offset is not None),
        },
        "ranking": {
            "order": order,
            "top_n": int(top_n),
            "ranked_over_total_finite": int(finite_count),
            "selected_total": int(selected_total),
            "truncated_by_top_n": bool(top_n > 0 and top_n < finite_count),
            "ranked_order": order if top_n > 0 or order != "index" else None,
        },
        "gaps": gaps,
        "gaps_total": int(nonfinite_count),
        "gaps_truncated": bool(nonfinite_count > len(gaps)),
        "layout": None,
        "aggregation": None,
    })
    return base


# --------------------------------------------------------------------- engine
class SliceEngine:
    """Coordinates read-only recapture, cache and response materialization."""

    def __init__(self, budgets: SliceBudgets | None = None):
        self.budgets = budgets or SliceBudgets()
        self.cache = SnapshotCache(self.budgets.cache_bytes)

    def purge_control(self, control_id: str) -> tuple[int, int]:
        return self.cache.purge_control(control_id)

    def cache_summary(self, control_id: str | None = None) -> dict[str, Any]:
        summary = self.cache.summary(control_id)
        summary["limits"] = self.budgets.limits()
        return summary

    # ------------------------------------------------------------ budget checks
    def validate_page_request(
        self,
        plan: SelectionPlan,
        *,
        offset: int,
        limit: int,
        search: Mapping[str, Any] | None,
    ) -> int:
        count = validate_page_budget(limit, offset, plan.output_numel, self.budgets)
        if search is not None:
            limit_s = int(search.get("limit", 20))
            if limit_s < 1 or limit_s > self.budgets.max_search_matches:
                raise SliceError(
                    "oversized",
                    f"search limit {limit_s} exceeds the server budget {self.budgets.max_search_matches}",
                    status=413,
                    details={
                        "budget": "search_matches", "limit": limit_s,
                        "max_search_matches": int(self.budgets.max_search_matches),
                    },
                )
        return count

    def validate_capture_cost(
        self,
        *,
        event: Mapping[str, Any],
        cp: H.Checkpoint,
    ) -> dict[str, int]:
        numel, nbytes = validate_event_budget(event, self.budgets)
        required_steps = max(0, int(event["index"]) + 1 - int(cp.event_index))
        if required_steps <= 0:
            raise SliceError(
                "evicted",
                f"checkpoint {cp.id} is after event {event['index']}; cannot recapture that event",
                status=409,
                details={"reason": "checkpoint_after_event", "checkpoint_event": int(cp.event_index), "event_index": int(event["index"])},
            )
        if required_steps > self.budgets.max_replay_steps:
            raise SliceError(
                "oversized",
                f"recapture would need {required_steps} replay steps, above budget {self.budgets.max_replay_steps}",
                status=413,
                details={
                    "budget": "replay_steps", "required_steps": required_steps,
                    "max_replay_steps": int(self.budgets.max_replay_steps),
                },
            )
        return {
            "elements": numel,
            "bytes": nbytes,
            "required_steps": required_steps,
        }

    # --------------------------------------------------------------- recapture
    def recapture(
        self,
        *,
        control_id: str,
        cp: H.Checkpoint,
        model: Any,
        tok: Any,
        event: Mapping[str, Any],
        recorded: Mapping[int, Mapping[str, Any]],
        cancel_event: threading.Event | None = None,
        max_recapture_ms: float | None = None,
    ) -> SnapshotEntry:
        """Recompute one event on an isolated clone, verify fingerprints, capture bytes."""
        target = int(event["index"])
        if not event_is_tensor(event):
            raise SliceError("not_a_tensor", "event is execution metadata, not a tensor", status=409)
        fps = cp.fingerprints or {}
        snapshot_id = _snapshot_id(control_id, cp, event, fps)
        key = snapshot_id
        started = time.monotonic()
        budget_ms = float(self.budgets.max_recapture_ms if max_recapture_ms is None else max_recapture_ms)
        deadline = started + max(0.0, budget_ms) / 1000.0

        def check_abort() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise SliceError("cancelled", "tensor inspection was cancelled; live state was not modified", status=409)
            if time.monotonic() > deadline:
                elapsed = (time.monotonic() - started) * 1000.0
                raise SliceError(
                    "timeout",
                    f"tensor recapture exceeded the time budget of {budget_ms:.1f} ms",
                    status=408,
                    details={"budget": "recapture_time_ms", "elapsed_ms": round(elapsed, 3), "max_recapture_ms": budget_ms},
                )

        check_abort()
        run: H.ReplayRun | None = None
        captured: dict[str, Any] = {"tensor": None, "info": None}
        try:
            with torch.no_grad():
                run = H.ReplayRun(cp, model, tok, lambda idx: recorded.get(int(idx)), target)

                def capture_probe(operation: str, tensor: torch.Tensor, info: Mapping[str, Any] | None = None):
                    if run is None or int(run.events_done) != target:
                        return None
                    # Detach + preserve layout on an isolated CPU clone; no autograd graph survives.
                    clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
                    clone.requires_grad_(False)
                    captured["tensor"] = clone
                    captured["info"] = {
                        "operation": str(operation),
                        "slot": int((info or {}).get("slot", -1)),
                        "source_layer": int((info or {}).get("source_layer", -1)),
                        "occurrence": int((info or {}).get("occurrence", 0)),
                        "shape": [int(n) for n in clone.shape],
                    }
                    return None

                run.runner._step_probe = capture_probe
                while not run.done():
                    check_abort()
                    ev = run.step_once()
                    if ev is None:
                        raise SliceError(
                            "replay_mismatch",
                            f"isolated replay ended before reaching event {target}",
                            status=409,
                            details={"reason": "replay_ended_early", "event_index": int(run.events_done)},
                        )
            # Re-validate the environment after stepping so a concurrent weight/knob
            # edit cannot silently poison a cached snapshot.
            H.validate_checkpoint_compat(cp, model, tok)
            check_abort()
            tensor = captured["tensor"]
            if tensor is None:
                raise SliceError(
                    "replay_mismatch",
                    f"isolated replay did not produce a tensor for event {target} ({event.get('operation')})",
                    status=409,
                    details={"reason": "no_tensor_captured", "event_index": target},
                )
            proc = captured["info"] or {}
            if proc.get("operation") != event.get("operation"):
                raise SliceError(
                    "replay_mismatch",
                    f"captured operation {proc.get('operation')!r} does not match recorded {event.get('operation')!r}",
                    status=409,
                    details={"event_index": target, "captured": proc, "recorded": event_summary(event)},
                )
            replayed_steps = int(run.replayed_steps)
            matched_events = int(run.matched)
            elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
            base = build_snapshot_base(tensor, event)
            tensor_bytes = int(tensor.numel() * tensor.element_size())
            capture_meta = {
                "mode": "isolated_checkpoint_replay",
                "origin": "replay_derived",
                "origin_label": "replay-derived exact capture (isolated read-only recapture)",
                "checkpoint_id": cp.id,
                "checkpoint_event": int(cp.event_index),
                "replayed_steps": replayed_steps,
                "matched_events": matched_events,
                "unverified_prefix_steps": max(0, replayed_steps - matched_events),
                "elapsed_ms": elapsed_ms,
                "read_only_isolation": True,
                "fingerprint_verified": True,
                "detached": True,
                "requires_grad": False,
                "no_grad": True,
            }
            entry = SnapshotEntry(
                key=key,
                control_id=control_id,
                snapshot_id=snapshot_id,
                tensor=tensor,
                event_index=target,
                event_fingerprint=str(event.get("fingerprint") or ""),
                address=event.get("address"),
                base=base,
                bytes=tensor_bytes,
                capture=capture_meta,
                created_at=time.monotonic(),
                last_access=time.monotonic(),
            )
            if tensor.requires_grad or tensor.grad_fn is not None:
                raise SliceError("failed", "internal invariant violated: captured snapshot retained an autograd graph", status=500)
            self.cache.put(entry)
            return entry
        except SliceError:
            raise
        except H.ReplayError as exc:
            raise SliceError(exc.code, exc.message, status=409, details=exc.details) from exc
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
                run = None
            captured["tensor"] = None
            captured["info"] = None

    # --------------------------------------------------------- descriptor build
    def metadata_descriptor(
        self,
        *,
        event: Mapping[str, Any],
        binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        ev = event_summary(event)
        tensor_info = {
            "dtype": event.get("dtype") or "metadata",
            "shape": [int(n) for n in (event.get("shape") or [])],
            "axes": [str(a) for a in (event.get("axes") or [])],
            "units": "metadata",
            "numel": 0,
            "bytes": 0,
            "itemsize": 0,
            "strides": [],
            "byte_strides": [],
            "layout": {"kind": "metadata", "is_contiguous": False, "memory_format": "metadata", "storage_bytes": 0},
        }
        return {
            "schema": SLICE_SCHEMA,
            "version": SLICE_VERSION,
            "descriptor_version": DESCRIPTOR_VERSION,
            "kind": "metadata",
            "available": False,
            "reason": "event_is_execution_metadata",
            "message": "This recorded event is execution metadata and carries no tensor values to slice.",
            **copy.deepcopy(dict(binding)),
            "event": ev,
            "tensor": tensor_info,
            "value": {
                "origin": "metadata_only",
                "available": False,
                "snapshot_kind": None,
                "immutable": True,
                "detached": True,
                "requires_grad": False,
            },
            "flags": {},
            "stats": None,
            "sample_policy": None,
            "definitions": copy.deepcopy(_DEFINITIONS),
            "budgets": self.budgets.limits(),
            "cache": self.cache_summary(str(binding.get("control_id") or "")),
        }

    def tensor_descriptor(
        self,
        entry: SnapshotEntry,
        *,
        event: Mapping[str, Any],
        binding: Mapping[str, Any],
        cache_hit: bool,
    ) -> dict[str, Any]:
        cache_hit = bool(cache_hit)
        capture = copy.deepcopy(entry.capture)
        capture["served_from_cache"] = cache_hit
        descriptor = {
            "schema": SLICE_SCHEMA,
            "version": SLICE_VERSION,
            "descriptor_version": DESCRIPTOR_VERSION,
            "kind": "tensor",
            "available": True,
            **copy.deepcopy(dict(binding)),
            "event": event_summary(event),
            "value": {
                "origin": "replay_derived",
                "origin_label": "replay-derived exact capture from an isolated verified replay",
                "snapshot_kind": "detached_cpu_copy",
                "immutable": True,
                "detached": True,
                "requires_grad": False,
                "snapshot_id": entry.snapshot_id,
                "snapshot_bytes": int(entry.bytes),
                "cache_hit": cache_hit,
                "capture": capture,
                "cache": {
                    "hit": cache_hit,
                    "snapshot_id": entry.snapshot_id,
                    "snapshot_hits": int(entry.hits),
                },
                "distinctions": {
                    "captured_snapshot": "detached immutable CPU copy of the replay-recomputed tensor",
                    "replay_derived": "values recomputed from a checkpoint clone and verified against the recorded event fingerprint",
                    "view": "axis selectors/ranges/stride/transpose produce lazy tensor views of the snapshot",
                    "copy": "reductions and JSON/CSV pages are derived copies; return as such with their own labels",
                },
            },
            "tensor": copy.deepcopy(entry.base["tensor"]),
            "flags": copy.deepcopy(entry.base["flags"]),
            "stats": copy.deepcopy(entry.base["stats"]),
            "sample_policy": copy.deepcopy(entry.base["sample_policy"]),
            "definitions": copy.deepcopy(entry.base["definitions"]),
            "budgets": self.budgets.limits(),
            "cache": self.cache_summary(str(binding.get("control_id") or "")),
        }
        return descriptor

    # ----------------------------------------------------------- slice response
    def slice_response(
        self,
        *,
        entry: SnapshotEntry,
        req: Mapping[str, Any],
        plan: SelectionPlan,
        event: Mapping[str, Any],
        binding: Mapping[str, Any],
        cache_hit: bool,
    ) -> dict[str, Any]:
        descriptor = self.tensor_descriptor(entry, event=event, binding=binding, cache_hit=cache_hit)
        operation = str(event.get("operation") or "")
        dtype = str(entry.base["tensor"]["dtype"])
        with torch.no_grad():
            view, out_axes, is_view = apply_selection(entry.tensor, plan)
            view_axes = list(out_axes)
            view_desc = selection_view_descriptor(view, out_axes, is_view, plan, entry.base)
            view_desc["axes"] = view_axes
            view_desc["units"] = entry.base["tensor"]["units"]
            offset = int(req.get("offset", 0))
            limit_raw = req.get("limit", 64)
            limit = int(64 if limit_raw is None else limit_raw)
            page = materialize_page(
                view,
                view_desc["shape"],
                view_axes,
                str(view_desc["dtype"]),
                operation,
                offset,
                limit,
                self.budgets,
            )
            search_req = req.get("search")
            search = None
            if search_req is not None:
                search = search_view(
                    view,
                    view_desc["shape"],
                    str(view_desc["dtype"]),
                    operation,
                    search_req,
                    self.budgets,
                )
        body: dict[str, Any] = {
            "schema": SLICE_SCHEMA,
            "version": SLICE_VERSION,
            "ok": True,
            **copy.deepcopy(dict(binding)),
            "descriptor": descriptor,
            "selection": view_desc,
            "page": page,
            "search": search,
            "budgets": self.budgets.limits(),
            "cache": self.cache_summary(str(binding.get("control_id") or "")),
            "labels": {
                "values": "replay-derived exact tensor values (replay verified against recorded event fingerprint)",
                "page": "serialized derived copy of selected cells from an immutable detached snapshot",
                "view": view_desc["kind"],
                "reductions": "derived float64 calculations",
                "statistics": "derived exact summaries over all entries; no sampling",
            },
        }
        try:
            encoded = json.dumps(body, allow_nan=False, separators=(",", ":"), default=str).encode("utf-8")
        except ValueError as exc:
            raise SliceError("failed", f"slice response contained non-JSON numbers: {exc}", status=500) from exc
        if len(encoded) > self.budgets.max_response_bytes:
            raise SliceError(
                "oversized",
                f"serialized slice response ({len(encoded)} bytes) exceeds budget {self.budgets.max_response_bytes}",
                status=413,
                details={
                    "budget": "response_bytes", "bytes": len(encoded),
                    "max_response_bytes": int(self.budgets.max_response_bytes),
                },
            )
        return body

    # ------------------------------------------------------------ chart response
    def validate_chart(self, chart_req: Mapping[str, Any], plan: SelectionPlan) -> dict[str, Any]:
        return validate_chart_request(chart_req, plan, self.budgets)

    def chart_response(
        self,
        *,
        entry: SnapshotEntry,
        req: Mapping[str, Any],
        plan: SelectionPlan,
        event: Mapping[str, Any],
        binding: Mapping[str, Any],
        cache_hit: bool,
    ) -> dict[str, Any]:
        descriptor = self.tensor_descriptor(entry, event=event, binding=binding, cache_hit=cache_hit)
        operation = str(event.get("operation") or "")
        dtype = str(entry.base["tensor"]["dtype"])
        with torch.no_grad():
            view, out_axes, is_view = apply_selection(entry.tensor, plan)
            view_desc = selection_view_descriptor(view, out_axes, is_view, plan, entry.base)
            view_desc["axes"] = list(out_axes)
            view_desc["units"] = entry.base["tensor"]["units"]
            chart = compute_chart_data(
                view,
                view_desc["shape"],
                out_axes,
                str(view_desc["dtype"]),
                operation,
                req,
                self.budgets,
                plan=plan,
                event_context={
                    "index": int(event.get("index", -1)),
                    "token_uids": [int(u) for u in (event.get("token_uids") or [])],
                },
            )
        body: dict[str, Any] = {
            "schema": SLICE_SCHEMA,
            "version": SLICE_VERSION,
            "ok": True,
            **copy.deepcopy(dict(binding)),
            "descriptor": descriptor,
            "selection": view_desc,
            "chart": chart,
            "budgets": self.budgets.limits(),
            "cache": self.cache_summary(str(binding.get("control_id") or "")),
            "labels": {
                "values": "replay-derived exact tensor values (replay verified against recorded event fingerprint)",
                "chart": "aggregated histogram bins are derived Python calculations; raw chart points are exact replay-derived cells",
                "view": view_desc["kind"],
                "statistics": "derived exact summaries over all entries; no sampling",
            },
        }
        try:
            encoded = json.dumps(body, allow_nan=False, separators=(",", ":"), default=str).encode("utf-8")
        except ValueError as exc:
            raise SliceError("failed", f"chart response contained non-JSON numbers: {exc}", status=500) from exc
        if len(encoded) > self.budgets.max_response_bytes:
            raise SliceError(
                "oversized",
                f"serialized chart response ({len(encoded)} bytes) exceeds budget {self.budgets.max_response_bytes}",
                status=413,
                details={
                    "budget": "response_bytes", "bytes": len(encoded),
                    "max_response_bytes": int(self.budgets.max_response_bytes),
                },
            )
        return body
