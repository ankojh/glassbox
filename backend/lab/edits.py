"""Reversible counterfactual edits at real compute boundaries (ticket 09).

Edits are declarative, typed, finite transformations bound to one recorded
operation boundary (event index + fingerprint + operation identity).  They are
never applied to stored snapshots or to the live parent session: an isolated
child replay applies them on cloned tensors at the real operation boundary
before downstream operations consume the value.  Copy-on-write clones are
created lazily on the first matching edit; the original tensor is kept for
``restore`` and for exact before/after/delta comparison.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import re
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from . import history as H
from . import slices as Sl
from .events import dtype_name, json_safe, tensor_fingerprint
from .runner import ForwardStep, StageStep

EDIT_SCHEMA = "glassbox.v2.edit"
EDIT_VERSION = 1

ACTIONS = ("scalar", "slice", "multiply", "clamp", "zero", "noise", "paste", "restore")
TIMINGS = ("after", "before")
SCOPES = ("one_shot", "persistent")

HOOKABLE_OPS = {
    "embed", "resid_pre", "q", "k", "v", "scores", "pattern", "z",
    "attn_out", "resid_mid", "act", "mlp_out", "resid_post", "final",
}

MAX_PREVIEW_COORDS = 64
MAX_COMPARE_CELLS = 256
MAX_EDIT_UNDO = 32

_DTYPE_RANGES: dict[str, dict[str, Any]] = {
    "float64": {"kind": "float", "dtype": torch.float64, "min": -1.7976931348623157e308, "max": 1.7976931348623157e308},
    "float32": {"kind": "float", "dtype": torch.float32, "min": -3.4028234663852886e38, "max": 3.4028234663852886e38},
    "float16": {"kind": "float", "dtype": torch.float16, "min": -65504.0, "max": 65504.0},
    "bfloat16": {"kind": "float", "dtype": torch.bfloat16, "min": -3.3895313892515355e38, "max": 3.3895313892515355e38},
    "int64": {"kind": "int", "dtype": torch.int64, "min": -(2**63), "max": 2**63 - 1},
    "int32": {"kind": "int", "dtype": torch.int32, "min": -(2**31), "max": 2**31 - 1},
    "int16": {"kind": "int", "dtype": torch.int16, "min": -(2**15), "max": 2**15 - 1},
    "int8": {"kind": "int", "dtype": torch.int8, "min": -128, "max": 127},
    "uint8": {"kind": "int", "dtype": torch.uint8, "min": 0, "max": 255},
    "bool": {"kind": "bool", "dtype": torch.bool, "min": 0, "max": 1},
}

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NONFINITE_WORDS = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


class EditError(Exception):
    """Structured counterfactual-edit failure (atomic; nothing is applied)."""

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


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> EditError:
    d = dict(details)
    if reason is not None:
        d["reason"] = reason
    return EditError(code, message, status=status, details=d)


def dtype_spec(dtype: str | None) -> dict[str, Any]:
    name = str(dtype or "float32")
    info = _DTYPE_RANGES.get(name)
    if info is None:
        return {
            "dtype": name, "supported": False, "kind": "unsupported",
            "finite_only": True, "min": None, "max": None, "values": None,
        }
    return {
        "dtype": name,
        "supported": True,
        "kind": info["kind"],
        "finite_only": True,
        "min": info["min"],
        "max": info["max"],
        "values": [False, True] if info["kind"] == "bool" else None,
    }


def _spec_for(dtype: str) -> dict[str, Any]:
    info = _DTYPE_RANGES.get(str(dtype))
    if info is None:
        raise _err("invalid_request", f"tensor dtype {dtype!r} is not editable", reason="unsupported_dtype", dtype=str(dtype))
    return info


def _coerce_scalar(value: Any, dtype: str, *, field: str = "value") -> Any:
    spec = _spec_for(dtype)
    kind = spec["kind"]
    if isinstance(value, bool):
        if kind == "bool":
            return bool(value)
        if kind == "int":
            return int(value)
        if kind == "float":
            return float(value)
        raise _err("invalid_request", f"{field} must be numeric", reason="invalid_value_type", field=field)
    if kind == "bool":
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise _err("invalid_request", f"{field} must be a boolean or 0/1", reason="invalid_value_type", field=field)
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _NONFINITE_WORDS or not _NUMBER_RE.match(text):
            raise _err("invalid_request", f"{field} must be a finite number", reason="nonfinite_or_malformed", field=field)
        try:
            num = float(text)
        except Exception:
            raise _err("invalid_request", f"{field} could not be parsed as a number", reason="malformed_value", field=field)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
    else:
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_value_type", field=field)
    if not math.isfinite(num):
        raise _err("invalid_request", f"{field} must be finite (NaN and infinity are rejected)", reason="nonfinite_value", field=field, value=str(value))
    if kind == "int":
        if not float(num).is_integer():
            raise _err("invalid_request", f"{field} must be an integer for dtype {dtype}", reason="non_integer_value", field=field, value=value)
        ival = int(num)
        if ival < spec["min"] or ival > spec["max"]:
            raise _err("invalid_request", f"{field}={ival} is outside dtype range [{spec['min']}, {spec['max']}]", reason="value_out_of_range", field=field, min=spec["min"], max=spec["max"], value=ival)
        return ival
    # Float dtype: verify the cast remains finite/range (for example float16 overflow).
    if num < spec["min"] or num > spec["max"]:
        raise _err("invalid_request", f"{field}={num} is outside dtype range [{spec['min']}, {spec['max']}]", reason="value_out_of_range", field=field, min=spec["min"], max=spec["max"], value=num)
    cast = torch.tensor(num, dtype=spec["dtype"])
    cast_f = float(cast.item())
    if not math.isfinite(cast_f):
        raise _err("invalid_request", f"{field}={num} overflows dtype {dtype} to a nonfinite value", reason="nonfinite_cast", field=field, value=num)
    return cast_f


def _flatten_values(obj: Any) -> list[Any]:
    if isinstance(obj, (list, tuple)):
        out: list[Any] = []
        for item in obj:
            out.extend(_flatten_values(item))
        return out
    return [obj]


def _nested_shape(obj: Any) -> list[int] | None:
    if not isinstance(obj, (list, tuple)):
        return []
    if len(obj) == 0:
        return [0]
    shapes = [_nested_shape(x) for x in obj]
    if any(s is None for s in shapes):
        return None
    first = shapes[0]
    if any(s != first for s in shapes[1:]):
        return None
    return [len(obj)] + first


def _values_tensor(values: Any, selection_shape: Sequence[int], dtype: str, *, field: str = "values") -> torch.Tensor:
    spec = _spec_for(dtype)
    target_shape = [int(n) for n in selection_shape]
    count = 1
    for n in target_shape:
        count *= int(n)
    if count == 0:
        raise _err("invalid_request", "selection is empty; nothing to assign", reason="empty_selection")
    if isinstance(values, (int, float, bool, str)) and target_shape == []:
        scalar = _coerce_scalar(values, dtype, field=field)
        return torch.tensor(scalar, dtype=spec["dtype"])
    if not isinstance(values, (list, tuple)):
        raise _err("invalid_request", f"{field} must be a JSON array matching selection shape {target_shape}", reason="shape_mismatch", expected_shape=target_shape)
    nested = _nested_shape(values)
    flat = _flatten_values(values)
    if nested == target_shape:
        flat = flat
    elif len(flat) == count:
        flat = flat
    else:
        raise _err(
            "invalid_request",
            f"{field} has {len(flat)} value(s) or shape {nested}, expected shape {target_shape} ({count} value(s))",
            reason="shape_mismatch", expected_shape=target_shape, actual_shape=nested, expected_values=count, actual_values=len(flat),
        )
    coerced = [_coerce_scalar(v, dtype, field=f"{field}[{i}]") for i, v in enumerate(flat)]
    if all(isinstance(v, bool) for v in coerced) and spec["kind"] == "bool":
        t = torch.tensor(coerced, dtype=torch.bool)
    elif spec["kind"] == "bool" and all(isinstance(v, bool) for v in coerced):
        t = torch.tensor(coerced, dtype=torch.bool)
    else:
        t = torch.tensor(coerced, dtype=spec["dtype"])
    if not bool(torch.isfinite(t.to(torch.float64)).all()):
        raise _err("invalid_request", f"{field} contains a nonfinite value", reason="nonfinite_value")
    return t.reshape(target_shape) if target_shape else t.reshape(())


def parse_paste_text(text: Any, selection_shape: Sequence[int], dtype: str) -> torch.Tensor:
    if not isinstance(text, str):
        raise _err("invalid_request", "paste text must be a string", reason="malformed_paste")
    raw = text.strip()
    if not raw:
        raise _err("invalid_request", "paste text is empty", reason="malformed_paste")
    target_shape = [int(n) for n in selection_shape]
    parsed: Any = None
    if raw[0] in "[{" or raw[0] in "-0123456789." and raw.endswith("]"):
        try:
            def reject_constant(token: str):
                raise ValueError(f"nonfinite token {token}")
            parsed = json.loads(raw, parse_constant=reject_constant)
        except ValueError as exc:
            msg = str(exc)
            # Distinguish explicit NaN/Infinity from other malformed text.
            reason = "nonfinite_value" if any(w in raw.lower() for w in ("nan", "inf")) else "malformed_paste"
            raise _err("invalid_request", f"malformed paste: {msg}", reason=reason)
    if parsed is not None:
        if isinstance(parsed, dict):
            if set(parsed.keys()) == {"values"}:
                parsed = parsed["values"]
            else:
                raise _err("invalid_request", "paste JSON object must contain only a 'values' array", reason="malformed_paste")
        return _values_tensor(parsed, target_shape, dtype, field="paste")
    # CSV / whitespace / semicolon / newline separated numbers.
    for bad in ("nan", "inf"):
        if bad in raw.lower():
            # Only reject if it appears as a token, not part of a word; all tokens must be numbers anyway.
            tokens_probe = [tok for tok in re.split(r"[\s,;]+", raw) if tok]
            if any(tok.strip().lower() in _NONFINITE_WORDS for tok in tokens_probe):
                raise _err("invalid_request", "paste contains NaN or infinity", reason="nonfinite_value")
    tokens = [tok for tok in re.split(r"[\s,;]+", raw) if tok]
    if not tokens:
        raise _err("invalid_request", "paste text has no values", reason="malformed_paste")
    for i, tok in enumerate(tokens):
        if tok.lower() in _NONFINITE_WORDS:
            raise _err("invalid_request", f"paste value {i} is nonfinite ({tok})", reason="nonfinite_value", field=f"paste[{i}]")
        if not _NUMBER_RE.match(tok) and tok.lower() not in ("true", "false"):
            raise _err("invalid_request", f"paste token {i} is not a finite number: {tok!r}", reason="malformed_paste", field=f"paste[{i}]")
    count = 1
    for n in target_shape:
        count *= int(n)
    if len(tokens) != count:
        raise _err(
            "invalid_request",
            f"paste has {len(tokens)} value(s), expected {count} for selection shape {target_shape}",
            reason="shape_mismatch", expected_shape=target_shape, expected_values=count, actual_values=len(tokens),
        )
    vals: list[Any] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in ("true", "false"):
            vals.append(low == "true")
        else:
            vals.append(float(tok))
    return _values_tensor(vals, target_shape, dtype, field="paste")


def compile_selection(shape: Sequence[int], axes: Sequence[str], selection: Mapping[str, Any] | None) -> dict[str, Any]:
    shape_l = [int(n) for n in shape]
    axes_l = [str(a) for a in axes]
    if len(shape_l) != len(axes_l):
        raise _err("failed", f"event has {len(shape_l)} shape dims but {len(axes_l)} named axes", status=500, reason="axis_shape_mismatch")
    sel = dict(selection or {})
    unknown_keys = set(sel.keys()) - {"axes", "transpose", "reductions"}
    if unknown_keys:
        raise _err("invalid_request", f"unknown selection field(s): {', '.join(sorted(unknown_keys))}", reason="unknown_selection_field", fields=sorted(unknown_keys))
    if sel.get("transpose"):
        raise _err("invalid_request", "edit selection cannot transpose axes", reason="transpose_not_allowed")
    if sel.get("reductions"):
        raise _err("invalid_request", "edit selection cannot contain reductions; select concrete coordinates", reason="reduction_not_allowed")
    selectors = list(sel.get("axes") or [])
    by_axis: dict[str, dict[str, Any]] = {}
    for raw in selectors:
        if not isinstance(raw, Mapping):
            raise _err("invalid_request", "selection axis must be an object", reason="invalid_selection")
        axis = str(raw.get("axis") or "")
        if axis not in axes_l:
            raise _err("invalid_request", f"unknown selection axis {axis!r}; tensor axes are {axes_l}", reason="unknown_axis", axis=axis, axes=axes_l)
        if axis in by_axis:
            raise _err("invalid_request", f"duplicate selection axis {axis!r}", reason="duplicate_axis", axis=axis)
        by_axis[axis] = dict(raw)

    index_tuple: list[Any] = []
    selected_shape: list[int] = []
    selected_axes: list[str] = []
    coord_ranges: list[list[int]] = []
    selection_out: list[dict[str, Any]] = []
    for axis, dim in zip(axes_l, shape_l):
        spec = by_axis.get(axis)
        if spec is None:
            index_tuple.append(slice(None))
            if dim > 0:
                selected_shape.append(dim)
                selected_axes.append(axis)
                coord_ranges.append(list(range(dim)))
            else:
                selected_shape.append(0)
                selected_axes.append(axis)
                coord_ranges.append([])
            continue
        if spec.get("index") is not None:
            raw_idx = spec["index"]
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise _err("invalid_request", f"axis {axis} index must be an integer", reason="invalid_index", axis=axis)
            idx = raw_idx
            if idx < 0:
                idx += dim
            if idx < 0 or idx >= dim:
                raise _err("invalid_request", f"coordinate {raw_idx} is out of bounds for axis {axis} (size {dim})", reason="selection_out_of_bounds", axis=axis, index=raw_idx, size=dim)
            index_tuple.append(idx)
            coord_ranges.append([idx])
            selection_out.append({"axis": axis, "index": idx})
            continue
        start_raw = spec.get("start")
        stop_raw = spec.get("stop")
        stride_raw = spec.get("stride", 1)
        start = 0 if start_raw is None else int(start_raw)
        stop = dim if stop_raw is None else int(stop_raw)
        stride = 1 if stride_raw is None else int(stride_raw)
        if stride < 1:
            raise _err("invalid_request", f"axis {axis} stride must be >= 1", reason="invalid_stride", axis=axis, stride=stride)
        if start < 0 or stop < 0 or start > dim or stop > dim:
            raise _err("invalid_request", f"range [{start}, {stop}) is out of bounds for axis {axis} (size {dim})", reason="selection_out_of_bounds", axis=axis, start=start, stop=stop, size=dim)
        if stop <= start:
            raise _err("invalid_request", f"range [{start}, {stop}) on axis {axis} is empty", reason="empty_selection", axis=axis)
        idxs = list(range(start, stop, stride))
        if not idxs:
            raise _err("invalid_request", f"range [{start}, {stop}) stride {stride} on axis {axis} is empty", reason="empty_selection", axis=axis)
        index_tuple.append(slice(start, stop, stride))
        selected_shape.append(len(idxs))
        selected_axes.append(axis)
        coord_ranges.append(idxs)
        selection_out.append({"axis": axis, "start": start, "stop": stop, "stride": stride})
    # If an earlier axis had size 0, product is zero.
    count = 1
    for n in selected_shape:
        count *= int(n)
    if count <= 0:
        raise _err("invalid_request", "selected region is empty", reason="empty_selection", selected_shape=selected_shape)
    sample: list[list[int]] = []
    if all(len(r) > 0 for r in coord_ranges):
        for coord in itertools.islice(itertools.product(*coord_ranges), MAX_PREVIEW_COORDS):
            sample.append([int(c) for c in coord])
    return {
        "index_tuple": tuple(index_tuple),
        "shape": selected_shape,
        "axes": selected_axes,
        "count": int(count),
        "coordinates": sample,
        "truncated": bool(count > len(sample)),
        "selectors": selection_out,
    }


def normalize_action(
    action: str,
    params: Mapping[str, Any] | None,
    *,
    selection_shape: Sequence[int],
    selection_count: int,
    dtype: str,
) -> dict[str, Any]:
    action = str(action)
    if action not in ACTIONS:
        raise _err("invalid_request", f"unknown edit action {action!r}; allowed: {', '.join(ACTIONS)}", reason="unknown_action", action=action, actions=list(ACTIONS))
    p = dict(params or {})
    spec = dtype_spec(dtype)
    if not spec["supported"]:
        raise _err("invalid_request", f"dtype {dtype!r} is not editable", reason="unsupported_dtype", dtype=dtype)
    if action in ("scalar", "slice", "multiply", "clamp", "zero", "noise", "paste", "restore"):
        pass
    allowed_keys: dict[str, set[str]] = {
        "scalar": {"value"},
        "slice": {"values"},
        "multiply": {"factor"},
        "clamp": {"min", "max"},
        "zero": set(),
        "noise": {"seed", "std", "distribution"},
        "paste": {"text"},
        "restore": set(),
    }
    unknown = set(p.keys()) - allowed_keys[action]
    if unknown:
        raise _err("invalid_request", f"unknown parameter(s) for {action}: {', '.join(sorted(unknown))}", reason="unknown_parameter", action=action, parameters=sorted(unknown))
    norm: dict[str, Any] = {"action": action}
    if action == "scalar":
        if selection_count != 1 or list(selection_shape) != []:
            raise _err("invalid_request", "scalar action requires a selection that resolves to exactly one element", reason="scalar_requires_single_cell", selected_shape=list(selection_shape), selected_count=selection_count)
        if "value" not in p:
            raise _err("invalid_request", "scalar action requires 'value'", reason="missing_parameter", parameter="value")
        norm["value"] = _coerce_scalar(p["value"], dtype, field="value")
    elif action == "slice":
        if "values" not in p:
            raise _err("invalid_request", "slice action requires 'values'", reason="missing_parameter", parameter="values")
        t = _values_tensor(p["values"], selection_shape, dtype, field="values")
        norm["values"] = p["values"]
        norm["_tensor"] = t
    elif action == "multiply":
        if spec["kind"] != "float":
            raise _err("invalid_request", f"multiply is only defined for floating tensors, not {dtype}", reason="unsupported_dtype_for_action")
        if "factor" not in p:
            raise _err("invalid_request", "multiply action requires 'factor'", reason="missing_parameter", parameter="factor")
        factor = p["factor"]
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(float(factor)):
            raise _err("invalid_request", "multiply factor must be a finite number", reason="nonfinite_value", parameter="factor")
        f = float(factor)
        if not math.isfinite(f):
            raise _err("invalid_request", "multiply factor must be finite", reason="nonfinite_value", parameter="factor")
        norm["factor"] = f
    elif action == "clamp":
        if spec["kind"] != "float":
            raise _err("invalid_request", f"clamp is only defined for floating tensors, not {dtype}", reason="unsupported_dtype_for_action")
        if "min" not in p and "max" not in p:
            raise _err("invalid_request", "clamp requires at least one of 'min' or 'max'", reason="missing_parameter", parameters=["min", "max"])
        lo = None
        hi = None
        if "min" in p and p["min"] is not None:
            lo = _coerce_scalar(p["min"], dtype, field="min")
        if "max" in p and p["max"] is not None:
            hi = _coerce_scalar(p["max"], dtype, field="max")
        if lo is None and hi is None:
            raise _err("invalid_request", "clamp requires at least one finite of 'min' or 'max'", reason="missing_parameter", parameters=["min", "max"])
        if lo is not None and hi is not None and float(lo) > float(hi):
            raise _err("invalid_request", f"clamp min {lo} must be <= max {hi}", reason="invalid_clamp_range", min=lo, max=hi)
        norm["min"] = lo
        norm["max"] = hi
    elif action == "zero":
        if spec["kind"] not in ("float", "int"):
            raise _err("invalid_request", f"zero is not supported for dtype {dtype}", reason="unsupported_dtype_for_action")
    elif action == "noise":
        if spec["kind"] != "float":
            raise _err("invalid_request", f"noise is only defined for floating tensors, not {dtype}", reason="unsupported_dtype_for_action")
        if "seed" not in p:
            raise _err("invalid_request", "noise action requires an integer 'seed'", reason="missing_parameter", parameter="seed")
        seed = p["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or not (-(2**63) <= seed <= 2**63 - 1):
            raise _err("invalid_request", "noise seed must be a 64-bit integer", reason="invalid_seed")
        if "std" not in p:
            raise _err("invalid_request", "noise action requires a finite 'std'", reason="missing_parameter", parameter="std")
        std = p["std"]
        if isinstance(std, bool) or not isinstance(std, (int, float)) or not math.isfinite(float(std)) or float(std) < 0:
            raise _err("invalid_request", "noise std must be finite and >= 0", reason="invalid_noise_std")
        dist = str(p.get("distribution", "normal"))
        if dist not in ("normal",):
            raise _err("invalid_request", f"unsupported noise distribution {dist!r}", reason="unsupported_distribution", distribution=dist)
        norm["seed"] = int(seed)
        norm["std"] = float(std)
        norm["distribution"] = dist
        norm["_generator_is_local"] = True
    elif action == "paste":
        if "text" not in p:
            raise _err("invalid_request", "paste action requires 'text'", reason="missing_parameter", parameter="text")
        t = parse_paste_text(p["text"], selection_shape, dtype)
        norm["text"] = str(p["text"])
        norm["_tensor"] = t
    elif action == "restore":
        pass
    return norm


def _json_norm_params(norm: Mapping[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in norm.items() if not str(k).startswith("_") and str(k) != "action"}


def event_summary(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "event_index": int(event["index"]),
        "operation": str(event.get("operation") or ""),
        "phase": event.get("phase"),
        "stage": event.get("stage"),
        "slot": int(event.get("slot", -1)),
        "source_layer": int(event.get("source_layer", -1)),
        "occurrence": int(event.get("occurrence", 0)),
        "address": event.get("address"),
        "dtype": event.get("dtype"),
        "axes": [str(a) for a in (event.get("axes") or [])],
        "shape": [int(n) for n in (event.get("shape") or [])],
        "fingerprint": event.get("fingerprint"),
        "token_uids": [int(u) for u in (event.get("token_uids") or [])],
        "input_parents": list(event.get("input_parents") or []),
    }


def validate_event_binding(
    history: Any,
    request: Mapping[str, Any],
) -> dict[str, Any]:
    event_index = int(request.get("event_index", -1))
    if event_index < 0:
        raise _err("invalid_request", "event_index must be >= 0", reason="invalid_event_index")
    event = history.event_at(event_index)
    if event is None:
        if event_index < int(history.event_floor):
            raise _err("evicted", f"event {event_index} was evicted from the bounded history index", status=409, reason="event_evicted", event_index=event_index, event_floor=int(history.event_floor))
        raise _err("not_found", f"event {event_index} has not been recorded", status=409, reason="event_not_recorded", event_index=event_index, event_total=int(history.next_index))
    if not Sl.event_is_tensor(event):
        raise _err("invalid_request", f"event {event_index} ({event.get('operation')}) is execution metadata, not an editable tensor", reason="not_a_tensor", event_index=event_index, operation=event.get("operation"), dtype=event.get("dtype"))
    supplied_fp = request.get("event_fingerprint")
    if not supplied_fp:
        raise _err("invalid_request", "event_fingerprint is required to guard against stale coordinates", reason="missing_event_fingerprint")
    if str(supplied_fp) != str(event.get("fingerprint")):
        raise _err(
            "stale", f"event {event_index} fingerprint changed; stale coordinate binding rejected",
            status=409, reason="event_fingerprint_mismatch",
            event_index=event_index, expected=event.get("fingerprint"), got=supplied_fp,
        )
    supplied_op = request.get("operation")
    if supplied_op is not None and str(supplied_op) != str(event.get("operation")):
        raise _err("stale", f"operation {supplied_op!r} does not match recorded event operation {event.get('operation')!r}", status=409, reason="operation_mismatch", expected=event.get("operation"), got=supplied_op, event_index=event_index)
    for field in ("phase", "stage", "address"):
        if field in request and request.get(field) is not None and str(request.get(field)) != str(event.get(field)):
            raise _err("stale", f"{field} {request.get(field)!r} does not match recorded event {event.get(field)!r}", status=409, reason=f"{field}_mismatch", field=field, expected=event.get(field), got=request.get(field), event_index=event_index)
    for field in ("slot", "source_layer", "occurrence"):
        if field in request and request.get(field) is not None and int(request.get(field)) != int(event.get(field, 0)):
            raise _err("stale", f"{field}={request.get(field)} does not match recorded event {event.get(field)}", status=409, reason="coordinate_mismatch", field=field, expected=event.get(field), got=request.get(field), event_index=event_index)
    if request.get("shape") is not None and [int(n) for n in request.get("shape") or []] != [int(n) for n in (event.get("shape") or [])]:
        raise _err("stale", "event shape no longer matches the requested coordinates", status=409, reason="shape_mismatch", expected=event.get("shape"), got=request.get("shape"), event_index=event_index)
    if request.get("axes") is not None and [str(a) for a in request.get("axes") or []] != [str(a) for a in (event.get("axes") or [])]:
        raise _err("stale", "event axes no longer match the requested coordinates", status=409, reason="axes_mismatch", expected=event.get("axes"), got=request.get("axes"), event_index=event_index)
    return event


def validate_edit_spec(
    event: Mapping[str, Any],
    *,
    action: str,
    params: Mapping[str, Any] | None,
    selection: Mapping[str, Any] | None,
    timing: str = "after",
    scope: str = "one_shot",
) -> dict[str, Any]:
    ev = event_summary(event)
    if ev["operation"] not in _FORWARD_OPS:
        # stage events rejected earlier as not_a_tensor; keep a clear fallback
        raise _err("invalid_request", f"operation {ev['operation']!r} is not an editable forward boundary", reason="not_writable_boundary")
    if timing not in TIMINGS:
        raise _err("invalid_request", f"unknown timing {timing!r}; allowed: after, before", reason="invalid_timing", timing=timing, timings=list(TIMINGS))
    if scope not in SCOPES:
        raise _err("invalid_request", f"unknown scope {scope!r}; allowed: one_shot, persistent", reason="invalid_scope", scope=scope, scopes=list(SCOPES))
    timings_allowed = ["after", "before"] if ev["operation"] in HOOKABLE_OPS else ["after"]
    if timing not in timings_allowed:
        raise _err(
            "invalid_request",
            f"timing {timing!r} is unavailable for operation {ev['operation']!r}; only {timings_allowed} is a real boundary",
            reason="timing_unavailable", operation=ev["operation"], timing=timing, allowed_timings=timings_allowed,
        )
    compiled = compile_selection(ev["shape"], ev["axes"], selection)
    norm = normalize_action(
        action, params,
        selection_shape=compiled["shape"], selection_count=compiled["count"], dtype=str(ev["dtype"]),
    )
    return {
        "event": ev,
        "timing": timing,
        "scope": scope,
        "selection": copy.deepcopy(dict(selection or {})),
        "compiled": compiled,
        "action": action,
        "params": _json_norm_params(norm),
        "_norm": norm,
        "dtype": dtype_spec(str(ev["dtype"])),
        "timings_allowed": timings_allowed,
        "actions_allowed": list(ACTIONS),
        "target": {
            "event_index": ev["event_index"],
            "operation": ev["operation"],
            "phase": ev["phase"],
            "stage": ev["stage"],
            "slot": ev["slot"],
            "source_layer": ev["source_layer"],
            "occurrence": ev["occurrence"],
            "address": ev["address"],
            "dtype": ev["dtype"],
            "axes": ev["axes"],
            "shape": ev["shape"],
            "event_fingerprint": ev["fingerprint"],
        },
    }


# Real forward boundary names (all op/hooked names in Model._forward_sequence).
_FORWARD_OPS = {
    "embed", "resid_pre", "input_norm", "q_proj", "q_reshape", "rope_q", "q",
    "k_proj", "k_reshape", "rope_k", "k", "v_proj", "v_reshape", "v",
    "cache_write_k", "cache_write_v", "k_permute", "v_permute", "cache_read_k",
    "cache_read_v", "kv_expand_k", "kv_expand_v", "scores", "mask_apply", "softmax",
    "pattern", "value_mix", "z", "o_proj", "attn_out", "attn_add", "resid_mid",
    "post_attention_norm", "gate_proj", "up_proj", "gate_activation", "mlp_product",
    "act", "down_proj", "mlp_out", "mlp_add", "resid_post", "final_norm", "final",
    "logits", "mask_setup", "position_setup",
}


def _action_apply(out: torch.Tensor, index: tuple, base: torch.Tensor, norm: Mapping[str, Any], dtype: str) -> None:
    action = str(norm["action"])
    if action == "restore":
        out[index] = base[index]
        return
    spec = _spec_for(dtype)
    if action == "scalar":
        out[index] = torch.tensor(norm["value"], dtype=spec["dtype"])
        return
    if action in ("slice", "paste"):
        val = norm["_tensor"].to(dtype=spec["dtype"])
        out[index] = val
        return
    view = out[index]
    if action == "zero":
        out[index] = torch.zeros_like(view)
        return
    if action == "multiply":
        res = view * float(norm["factor"])
        if not bool(torch.isfinite(res.to(torch.float64)).all()):
            raise _err("invalid_request", "multiply produced a nonfinite value", reason="nonfinite_result", action="multiply", factor=norm["factor"])
        out[index] = res
        return
    if action == "clamp":
        lo = norm.get("min")
        hi = norm.get("max")
        res = view
        if lo is not None:
            res = res.clamp(min=float(lo))
        if hi is not None:
            res = res.clamp(max=float(hi))
        if not bool(torch.isfinite(res.to(torch.float64)).all()):
            raise _err("invalid_request", "clamp produced a nonfinite value", reason="nonfinite_result", action="clamp")
        out[index] = res
        return
    if action == "noise":
        g = torch.Generator(device="cpu")
        g.manual_seed(int(norm["seed"]))
        noise = torch.randn(view.shape, generator=g, dtype=torch.float32).to(dtype=spec["dtype"]) * float(norm["std"])
        res = view + noise
        if not bool(torch.isfinite(res.to(torch.float64)).all()):
            raise _err("invalid_request", "noise produced a nonfinite value", reason="nonfinite_result", action="noise")
        out[index] = res
        return
    raise _err("invalid_request", f"unsupported action {action!r}", reason="unknown_action")


def edit_matches(edit: Mapping[str, Any], info: Mapping[str, Any], event_index: int) -> bool:
    target = edit.get("target") or {}
    if str(edit.get("timing") or "after") != str(info.get("timing") or "after"):
        return False
    if str(target.get("operation")) != str(info.get("operation")):
        return False
    if int(target.get("slot", -1)) != int(info.get("slot", -1)):
        return False
    if int(target.get("source_layer", -1)) != int(info.get("source_layer", -1)):
        return False
    if int(target.get("occurrence", 0)) != int(info.get("occurrence", 0)):
        return False
    if str(edit.get("scope") or "one_shot") == "one_shot":
        return int(event_index) == int(target.get("event_index", -1))
    return int(event_index) >= int(target.get("event_index", -1))


def apply_edits_to_tensor(
    tensor: torch.Tensor,
    axes: Sequence[str],
    info: Mapping[str, Any],
    edits: Sequence[Mapping[str, Any]],
    event_index: int,
    *,
    strict: bool = True,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    matching: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for edit in edits:
        if not edit_matches(edit, info, event_index):
            continue
        try:
            compiled = compile_selection(info["shape"], info["axes"], edit.get("selection"))
        except EditError as exc:
            if strict:
                raise
            matching.append((edit, {"skipped": True, "reason": exc.message}))
            continue
        norm = normalize_action(
            str(edit["action"]), edit.get("params") or {},
            selection_shape=compiled["shape"], selection_count=compiled["count"], dtype=str(info.get("dtype") or dtype_name(tensor)),
        )
        matching.append((edit, {"compiled": compiled, "norm": norm}))
    real = [(e, m) for e, m in matching if not m.get("skipped")]
    if not real:
        return tensor, []
    base = tensor
    out = tensor
    applied: list[dict[str, Any]] = []
    cloned = False
    dtype = str(info.get("dtype") or dtype_name(tensor))
    for edit, match in matching:
        if match.get("skipped"):
            applied.append({
                "id": edit.get("id"), "action": edit.get("action"),
                "order": int(edit.get("order", 0)), "skipped": True, "reason": match.get("reason"),
            })
            continue
        compiled = match["compiled"]
        norm = match["norm"]
        action = str(edit["action"])
        if action != "restore" and not cloned:
            out = tensor.clone()
            cloned = True
        before_vals = out[compiled["index_tuple"]]
        before_clone = before_vals.detach().clone()
        try:
            if action == "restore" and not cloned:
                # Restoring an unmodified tensor is an explicit no-op.
                pass
            else:
                _action_apply(out, compiled["index_tuple"], base, norm, dtype)
        except EditError:
            raise
        except Exception as exc:
            raise _err("invalid_request", f"{action} failed on selected region: {exc}", reason="edit_apply_failed", action=action)
        after_vals = out[compiled["index_tuple"]]
        changed = int((before_clone != after_vals.detach()).sum().item())
        applied.append({
            "id": edit.get("id"),
            "action": action,
            "timing": str(edit.get("timing") or "after"),
            "scope": str(edit.get("scope") or "one_shot"),
            "order": int(edit.get("order", 0)),
            "affected_count": int(compiled["count"]),
            "changed_count": changed,
            "selection": copy.deepcopy(edit.get("selection") or {}),
            "params": _json_norm_params(norm),
            "skipped": False,
        })
    return out, applied


def edit_signature(target: Mapping[str, Any], selection: Mapping[str, Any] | None, action: str, params: Mapping[str, Any], timing: str, scope: str) -> str:
    payload = {
        "target": {k: target.get(k) for k in (
            "event_index", "operation", "phase", "stage", "slot", "source_layer",
            "occurrence", "event_fingerprint", "shape", "axes", "dtype",
        )},
        "selection": selection or {},
        "action": action,
        "params": params or {},
        "timing": timing,
        "scope": scope,
    }
    return H.canonical_hash(payload)


def build_edit_spec(
    edit_id: str,
    order: int,
    validated: Mapping[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(dict(validated["target"]))
    action = str(validated["action"])
    params = copy.deepcopy(dict(validated["params"]))
    selection = copy.deepcopy(dict(validated["selection"]))
    timing = str(validated["timing"])
    scope = str(validated["scope"])
    return {
        "id": str(edit_id),
        "order": int(order),
        "action": action,
        "params": params,
        "selection": selection,
        "timing": timing,
        "scope": scope,
        "target": target,
        "signature": edit_signature(target, selection, action, params, timing, scope),
        "created_at": time.time(),
    }


def _cell_record(before_val: Any, after_val: Any) -> dict[str, Any]:
    def enc(v: Any) -> tuple[Any, str, bool]:
        try:
            fv = float(v)
        except Exception:
            return None, str(v), True
        if math.isnan(fv):
            return None, "nan", True
        if math.isinf(fv):
            return ("inf" if fv > 0 else "-inf"), ("inf" if fv > 0 else "-inf"), True
        return fv, repr(fv), False
    b_num, b_exact, b_nf = enc(before_val)
    a_num, a_exact, a_nf = enc(after_val)
    delta_exact = None
    delta_num = None
    if not b_nf and not a_nf and b_num is not None and a_num is not None:
        d = float(a_num) - float(b_num)
        delta_num = d
        delta_exact = repr(d)
    return {
        "before": b_num, "after": a_num, "delta": delta_num,
        "before_exact": b_exact, "after_exact": a_exact, "delta_exact": delta_exact,
        "nonfinite_before": b_nf, "nonfinite_after": a_nf,
    }


def compare_tensors(
    before: torch.Tensor,
    after: torch.Tensor,
    axes: Sequence[str],
    shape: Sequence[int],
    *,
    max_cells: int = MAX_COMPARE_CELLS,
    priority_coords: Sequence[Sequence[int]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    before_d = before.detach().to("cpu")
    after_d = after.detach().to("cpu")
    if tuple(before_d.shape) != tuple(after_d.shape):
        return {
            "comparable": False,
            "reason": "shape_mismatch",
            "before_shape": list(before_d.shape),
            "after_shape": list(after_d.shape),
        }, []
    b64 = before_d.to(torch.float64)
    a64 = after_d.to(torch.float64)
    delta = a64 - b64
    finite_delta = torch.isfinite(delta)
    abs_delta = delta.abs()
    abs_delta = torch.where(finite_delta, abs_delta, torch.zeros_like(abs_delta))
    changed_mask = (torch.isnan(delta) & ~(torch.isnan(b64) & torch.isnan(a64))) | (
        ~torch.isnan(delta) & (delta != 0)
    )
    changed_count = int(changed_mask.sum().item())
    max_abs = float(abs_delta.max().item()) if abs_delta.numel() else 0.0
    sum_abs = float(abs_delta.sum().item()) if abs_delta.numel() else 0.0
    l2 = float(torch.sqrt((abs_delta * abs_delta).sum()).item()) if abs_delta.numel() else 0.0
    mean_delta = float((delta[finite_delta].mean().item()) if finite_delta.any() else 0.0)
    flat_b = before_d.reshape(-1)
    flat_a = after_d.reshape(-1)
    flat_shape = list(before_d.shape)
    total = int(flat_b.numel())
    limit = max(1, int(max_cells))
    selected_indices: list[int] = []
    seen: set[int] = set()

    def add_index(i: int):
        if 0 <= i < total and i not in seen:
            seen.add(i)
            selected_indices.append(i)

    for coord in priority_coords or []:
        if len(coord) != len(flat_shape):
            continue
        idx = 0
        ok = True
        for c, dim in zip(coord, flat_shape):
            ci = int(c)
            if ci < 0 or ci >= dim:
                ok = False
                break
            idx = idx * dim + ci
        if ok:
            add_index(idx)
    if total <= limit:
        for i in range(total):
            add_index(i)
    else:
        # Deterministic top-|delta| cells, plus first cells if needed.
        k = min(total, limit - len(selected_indices)) if len(selected_indices) < limit else 0
        if k > 0:
            top = torch.topk(abs_delta.reshape(-1), k, largest=True, sorted=True).indices.tolist()
            for i in top:
                if len(selected_indices) >= limit:
                    break
                add_index(int(i))
        for i in range(min(total, max(0, limit - len(selected_indices)))):
            add_index(i)
    cells: list[dict[str, Any]] = []
    for i in selected_indices[:limit]:
        coord = Sl._coords_for_flat(i, flat_shape)
        rec = _cell_record(flat_b[i].item(), flat_a[i].item())
        cells.append({
            "flat_index": int(i),
            "coord": [int(c) for c in coord],
            "coord_axes": {str(axes[k]): int(coord[k]) for k in range(min(len(axes), len(coord)))},
            "changed": bool(changed_mask.reshape(-1)[i].item()),
            "value": rec["after"],
            "exact": rec["after_exact"],
            "masked": False,
            "nonfinite": bool(rec["nonfinite_after"]),
            **rec,
        })
    summary = {
        "comparable": True,
        "shape": list(flat_shape),
        "axes": [str(a) for a in axes],
        "total": total,
        "changed_count": changed_count,
        "before_fingerprint": tensor_fingerprint(before_d),
        "after_fingerprint": tensor_fingerprint(after_d),
        "delta_fingerprint": tensor_fingerprint(torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta)).to(torch.float32)) if before_d.dtype != torch.bool else None,
        "max_abs_delta": max_abs,
        "sum_abs_delta": sum_abs,
        "l2_delta": l2,
        "mean_delta": mean_delta,
        "finite_delta_count": int(finite_delta.sum().item()),
        "unchanged_count": int(total - changed_count),
        "returned_cells": len(cells),
        "truncated": bool(len(cells) < total),
        "labels": {
            "values": "exact replay-derived before/after tensors; delta = after - before in float64",
            "cells": "bounded signed-difference cells; full counts are exact over every element",
        },
    }
    return summary, cells


class EditResolver:
    """Value-edit callback bound to one isolated replay step sequence."""

    def __init__(self, edits: Sequence[Mapping[str, Any]]):
        self.edits = [copy.deepcopy(dict(e)) for e in edits]
        self.next_event_index = 0
        self.applied_by_event: dict[int, list[dict[str, Any]]] = {}
        self.applied_total = 0
        self.skipped_total = 0

    def set_next_event_index(self, idx: int) -> None:
        self.next_event_index = int(idx)

    def __call__(self, info: Mapping[str, Any], tensor: torch.Tensor):
        idx = int(self.next_event_index)
        result, applied = apply_edits_to_tensor(
            tensor, info.get("axes") or (), info, self.edits, idx, strict=False,
        )
        real = [a for a in applied if not a.get("skipped")]
        skipped = [a for a in applied if a.get("skipped")]
        if skipped:
            self.skipped_total += len(skipped)
        if not real and not skipped:
            return tensor, None
        self.applied_total += len(real)
        if applied:
            self.applied_by_event.setdefault(idx, []).extend(copy.deepcopy(applied))
        meta = {
            "event_index": idx,
            "operation": info.get("operation"),
            "timing": info.get("timing"),
            "slot": int(info.get("slot", -1)),
            "source_layer": int(info.get("source_layer", -1)),
            "occurrence": int(info.get("occurrence", 0)),
            "applied": copy.deepcopy(applied),
        }
        if not real:
            # Persistent edits that do not fit this event shape are recorded but leave the tensor unchanged.
            return tensor, None
        return result, meta


class EditChild:
    """One isolated child replay with active edits and optional boundary captures."""

    def __init__(
        self,
        *,
        cp: H.Checkpoint,
        model: Any,
        tok: Any,
        recorded: Callable[[int], dict[str, Any] | None],
        edits: Sequence[Mapping[str, Any]],
        verify_until: int,
        max_event_index: int,
        budgets: Sl.SliceBudgets,
    ):
        self.cp = cp
        self.edits = [copy.deepcopy(dict(e)) for e in edits]
        self.resolver = EditResolver(self.edits)
        self.max_event_index = int(max_event_index)
        self.budgets = budgets
        self.run = H.ReplayRun(
            cp, model, tok, recorded, self.max_event_index,
            value_edit=self.resolver,
            verify_until=int(verify_until),
            allow_complete=True,
        )
        self.captures: dict[int, torch.Tensor] = {}
        self.events: dict[int, dict[str, Any]] = {}
        self.capture_indices: set[int] = set()
        self.steps_taken = 0
        self.started_at = time.monotonic()
        self._prepare_probe()

    @property
    def next_event_index(self) -> int:
        return int(self.run.events_done)

    @property
    def computed_through_event(self) -> int:
        return int(self.run.events_done) - 1

    @property
    def status(self) -> str:
        if self.run.completed or self.run.runner.status in ("complete",):
            return "complete"
        if self.run.runner.status in ("failed", "aborted", "stale"):
            return str(self.run.runner.status)
        return "paused"

    def _prepare_probe(self) -> None:
        current_holder = {"next": int(self.run.events_done)}

        def probe(operation: str, tensor: torch.Tensor, info: Mapping[str, Any] | None = None):
            idx = int(self.run.events_done)
            if idx in self.capture_indices and idx not in self.captures:
                clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
                clone.requires_grad_(False)
                self.captures[idx] = clone
            return None

        self.run.runner._step_probe = probe
        self.run.runner._value_edit = self.resolver

    def set_capture_indices(self, indices: Iterable[int]) -> None:
        self.capture_indices = {int(i) for i in indices}

    def step_one(self, *, capture: bool = True) -> dict[str, Any] | None:
        if self.run.done() or self.run.completed:
            return None
        if self.run.runner.status in ("complete", "failed", "aborted", "stale"):
            self.run.completed = True
            return None
        self.resolver.set_next_event_index(int(self.run.events_done))
        if self.run.runner._step_probe is None:
            self._prepare_probe()
        ev = self.run.step_once()
        if ev is not None:
            self.events[int(ev["index"])] = copy.deepcopy(ev)
            self.steps_taken += 1
        return ev

    def advance_to(self, target_event_index: int, *, max_steps: int | None = None) -> dict[str, Any] | None:
        target = min(int(target_event_index), int(self.max_event_index))
        steps = 0
        last = None
        while not self.run.done() and not self.run.completed and int(self.run.events_done) <= target:
            if max_steps is not None and steps >= int(max_steps):
                break
            last = self.step_one()
            if last is None:
                break
            steps += 1
        return last

    def info(self) -> dict[str, Any]:
        base = self.run.info("counterfactual_replay")
        base.update({
            "child_run_id": self.run.session.run_id,
            "child_branch": self.run.session.branch,
            "computed_through_event": int(self.computed_through_event),
            "status": self.status,
            "steps_taken": int(self.steps_taken),
            "applied_edit_count": int(self.resolver.applied_total),
            "applied_by_event": copy.deepcopy(self.resolver.applied_by_event),
            "skipped_edit_count": int(self.resolver.skipped_total),
            "captured_events": sorted(int(i) for i in self.captures),
            "edits": [str(e.get("id")) for e in self.edits],
            "parent_untouched": True,
            "child_isolated_clone": True,
            "rng_policy": "isolated sampler state cloned from checkpoint; edit noise uses local seeded generator",
        })
        return base

    def close(self) -> None:
        try:
            self.run.runner.abort()
        except Exception:
            pass
        try:
            self.run.runner._step_probe = None
            self.run.runner._value_edit = None
            self.run.runner._pending = None
            self.run.runner._last_logits = None
            self.run.runner.current = None
        except Exception:
            pass
        try:
            self.run.session.trace = None
        except Exception:
            pass
        self.captures.clear()


def capture_events(
    *,
    cp: H.Checkpoint,
    model: Any,
    tok: Any,
    recorded: Callable[[int], dict[str, Any] | None],
    target_indices: Iterable[int],
    up_to_event_index: int,
    budgets: Sl.SliceBudgets,
) -> tuple[dict[int, torch.Tensor], dict[int, dict[str, Any]]]:
    """Isolated read-only parent recapture for explicit event indices."""
    wanted = {int(i) for i in target_indices}
    max_idx = int(up_to_event_index)
    captures: dict[int, torch.Tensor] = {}
    events: dict[int, dict[str, Any]] = {}
    run: H.ReplayRun | None = None
    try:
        with torch.no_grad():
            run = H.ReplayRun(cp, model, tok, recorded, max_idx)

            def probe(operation: str, tensor: torch.Tensor, info: Mapping[str, Any] | None = None):
                idx = int(run.events_done)
                if idx in wanted and idx not in captures:
                    clone = tensor.detach().to("cpu").clone(memory_format=torch.preserve_format)
                    clone.requires_grad_(False)
                    captures[idx] = clone
                return None

            run.runner._step_probe = probe
            while not run.done():
                if run.events_done > max_idx:
                    break
                ev = run.step_once()
                if ev is None:
                    break
                if int(ev["index"]) in wanted or int(ev["index"]) >= min(wanted or {max_idx}):
                    events[int(ev["index"])] = copy.deepcopy(ev)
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
    return captures, events


def preview_edit(
    *,
    history: Any,
    event: Mapping[str, Any],
    validated: Mapping[str, Any],
    existing_edits: Sequence[Mapping[str, Any]],
    parent_tensor: torch.Tensor,
    order: int,
) -> dict[str, Any]:
    ev = event_summary(event)
    candidate = build_edit_spec("preview", order, validated)
    info = {
        "operation": ev["operation"], "slot": ev["slot"], "source_layer": ev["source_layer"],
        "occurrence": ev["occurrence"], "timing": validated["timing"],
        "axes": ev["axes"], "shape": ev["shape"], "dtype": ev["dtype"],
    }
    duplicate = next((e for e in existing_edits if str(e.get("signature")) == candidate["signature"]), None)
    # Compose existing edits that match this boundary, then the candidate unless exact duplicate.
    combined = [copy.deepcopy(dict(e)) for e in existing_edits]
    candidate_id = "preview"
    if duplicate is not None:
        candidate_id = str(duplicate.get("id"))
    else:
        combined = combined + [candidate]
    out, applied = apply_edits_to_tensor(parent_tensor, ev["axes"], info, combined, ev["event_index"], strict=True)
    candidate_applied = next((a for a in applied if a.get("id") == candidate_id), None)
    compiled = validated["compiled"]
    priority = compiled["coordinates"]
    summary, cells = compare_tensors(
        parent_tensor, out, ev["axes"], ev["shape"], max_cells=min(MAX_COMPARE_CELLS, max(1, int(compiled["count"]) + 8)), priority_coords=priority,
    )
    conflicts: list[dict[str, Any]] = []
    for e in existing_edits:
        target = e.get("target") or {}
        same_boundary = (
            str(target.get("operation")) == ev["operation"]
            and int(target.get("slot", -1)) == ev["slot"]
            and int(target.get("source_layer", -1)) == ev["source_layer"]
            and int(target.get("occurrence", 0)) == ev["occurrence"]
            and (str(e.get("scope")) == "persistent" or int(target.get("event_index", -1)) == ev["event_index"])
        )
        if not same_boundary:
            continue
        try:
            prev_compiled = compile_selection(ev["shape"], ev["axes"], e.get("selection"))
        except EditError:
            prev_compiled = None
        overlap = True
        if prev_compiled is not None:
            # Coarse overlap check on sampled coordinates (plus exact equality signature).
            prev_coords = set(tuple(c) for c in prev_compiled["coordinates"])
            cand_coords = set(tuple(c) for c in compiled["coordinates"])
            overlap = bool(prev_coords & cand_coords) or compiled["count"] > MAX_PREVIEW_COORDS or prev_compiled["count"] > MAX_PREVIEW_COORDS
        conflicts.append({
            "id": e.get("id"),
            "order": int(e.get("order", 0)),
            "action": e.get("action"),
            "scope": e.get("scope"),
            "timing": e.get("timing"),
            "overlap": bool(overlap),
            "duplicate": str(e.get("signature")) == candidate["signature"],
            "relation": "duplicate" if str(e.get("signature")) == candidate["signature"] else ("composes_after" if overlap else "separate_region"),
        })
    dup = duplicate
    return {
        "schema": EDIT_SCHEMA,
        "version": EDIT_VERSION,
        "ok": True,
        "valid": True,
        "event": ev,
        "action": validated["action"],
        "params": copy.deepcopy(validated["params"]),
        "selection": copy.deepcopy(validated["selection"]),
        "timing": validated["timing"],
        "timings_allowed": validated["timings_allowed"],
        "scope": validated["scope"],
        "scopes_allowed": list(SCOPES),
        "actions_allowed": validated["actions_allowed"],
        "dtype": validated["dtype"],
        "selected_shape": list(compiled["shape"]),
        "selected_axes": list(compiled["axes"]),
        "selected_count": int(compiled["count"]),
        "affected_coordinates": compiled["coordinates"],
        "affected_truncated": bool(compiled["truncated"]),
        "order": int(order),
        "candidate_applied": candidate_applied,
        "duplicate_of": dup.get("id") if isinstance(dup, Mapping) else None,
        "conflicts": conflicts,
        "target_preview": {
            "before": copy.deepcopy(ev),
            "comparison": summary,
            "cells": cells,
            "labels": {
                "preview": "derived exact transformation on the parent boundary tensor (before downstream commit)",
                "governing_input": "this tensor is governed by the named upstream event parents recorded on the boundary; no value is recomputed from a detached snapshot",
            },
        },
        "governing_input": {
            "event_index": ev["event_index"],
            "operation": ev["operation"],
            "input_parents": list(ev.get("input_parents") or []),
            "note": "Edit applies to the real Python forward-boundary tensor before downstream operations consume it; derived summaries and reductions link to this governing boundary input.",
        },
    }


def compare_child_with_parent(
    *,
    workspace: "EditWorkspace",
    child: EditChild,
    parent_history: Any,
    compare_tensor_indices: Sequence[int],
    compare_meta_indices: Sequence[int],
    parent_captures: dict[int, torch.Tensor],
    priority_coords: Sequence[Sequence[int]] | None,
) -> dict[str, Any]:
    events_out: list[dict[str, Any]] = []
    for idx in sorted(set(int(i) for i in compare_tensor_indices)):
        parent_ev = parent_history.event_at(idx)
        child_ev = child.events.get(idx)
        if parent_ev is None:
            continue
        entry: dict[str, Any] = {
            "event_index": idx,
            "operation": parent_ev.get("operation"),
            "phase": parent_ev.get("phase"),
            "stage": parent_ev.get("stage"),
            "slot": parent_ev.get("slot"),
            "source_layer": parent_ev.get("source_layer"),
            "occurrence": parent_ev.get("occurrence"),
            "axes": parent_ev.get("axes"),
            "shape": parent_ev.get("shape"),
            "dtype": parent_ev.get("dtype"),
            "parent_fingerprint": parent_ev.get("fingerprint"),
            "child_fingerprint": child_ev.get("fingerprint") if child_ev else None,
            "computed": bool(child_ev is not None and idx in child.captures and idx in parent_captures),
            "changed": bool(child_ev is not None and child_ev.get("fingerprint") != parent_ev.get("fingerprint")),
            "parent_metrics": copy.deepcopy(parent_ev.get("metrics")),
            "child_metrics": copy.deepcopy(child_ev.get("metrics")) if child_ev else None,
            "applied_edits": copy.deepcopy((child_ev or {}).get("details", {}).get("edit") if isinstance((child_ev or {}).get("details"), Mapping) else None),
            "labels": {
                "before": "parent isolated replay-derived exact tensor at this event",
                "after": "child counterfactual replay-derived exact tensor at this event",
                "delta": "after - before in float64 (derived); nonfinite pairs are not subtracted",
            },
        }
        if child_ev is None:
            entry["pending"] = True
            entry["message"] = "Child replay has not reached this downstream boundary yet; use Step child or Run to compare."
            entry["cells"] = []
            entry["comparison"] = None
        elif idx not in child.captures or idx not in parent_captures:
            entry["computed"] = False
            entry["message"] = "Tensor capture unavailable for this comparison event."
            entry["cells"] = []
            entry["comparison"] = None
        else:
            before = parent_captures[idx]
            after = child.captures[idx]
            ev_axes = [str(a) for a in (parent_ev.get("axes") or [])]
            ev_shape = [int(n) for n in (parent_ev.get("shape") or [])]
            summary, cells = compare_tensors(
                before, after, ev_axes, ev_shape,
                priority_coords=_priority_for_event(workspace.edits, ev_axes, ev_shape) or priority_coords,
            )
            entry["comparison"] = summary
            entry["cells"] = cells
            entry["parent_event_fingerprint"] = parent_ev.get("fingerprint")
            entry["child_event_fingerprint"] = child_ev.get("fingerprint")
            entry["event_changed"] = child_ev.get("fingerprint") != parent_ev.get("fingerprint")
        events_out.append(entry)
    meta_out: list[dict[str, Any]] = []
    for idx in sorted(set(int(i) for i in compare_meta_indices)):
        parent_ev = parent_history.event_at(idx)
        child_ev = child.events.get(idx)
        if parent_ev is None:
            continue
        def _draw_summary(ev: Mapping[str, Any] | None) -> dict[str, Any] | None:
            if ev is None:
                return None
            det = ev.get("details") if isinstance(ev.get("details"), Mapping) else {}
            out = {
                "operation": ev.get("operation"),
                "fingerprint": ev.get("fingerprint"),
                "metrics": copy.deepcopy(ev.get("metrics")),
                "chosen": copy.deepcopy(det.get("chosen") if isinstance(det.get("chosen"), Mapping) else None),
            }
            if "token_id" in det:
                out["token_id"] = det.get("token_id")
            if ev.get("operation") == "draw" and isinstance(det.get("record"), Mapping):
                rec = det.get("record") or {}
                out["record"] = {
                    "chosen": copy.deepcopy(rec.get("chosen")),
                    "final_alive": rec.get("final_alive"),
                    "final_entropy": rec.get("final_entropy"),
                    "draw": copy.deepcopy(rec.get("draw")),
                    "mode": rec.get("mode"),
                }
            if "stop_reason" in det:
                out["stop_reason"] = det.get("stop_reason")
            return out
        before_s = _draw_summary(parent_ev)
        after_s = _draw_summary(child_ev) if child_ev else None
        meta_out.append({
            "event_index": idx,
            "operation": parent_ev.get("operation"),
            "phase": parent_ev.get("phase"),
            "stage": parent_ev.get("stage"),
            "computed": bool(child_ev is not None),
            "changed": bool(child_ev is not None and child_ev.get("fingerprint") != parent_ev.get("fingerprint")),
            "parent": before_s,
            "child": after_s,
            "labels": {"before": "parent recorded execution summary", "after": "child counterfactual replay summary (isolated RNG cloned from checkpoint)"},
        })
    return {
        "schema": EDIT_SCHEMA,
        "version": EDIT_VERSION,
        "parent": {
            "control_id": workspace.control_id,
            "run_id": workspace.parent_run_id,
            "branch": workspace.parent_branch,
            "parent_untouched": True,
            "session_revision": workspace.parent_session_revision,
        },
        "child": {
            "run_id": child.run.session.run_id,
            "branch": child.run.session.branch,
            "source_checkpoint": child.cp.id,
            "source_checkpoint_event": int(child.cp.event_index),
            "computed_through_event": int(child.computed_through_event),
            "status": child.status,
            "unchanged_before_edit": int(child.run.matched_before_edit),
            "first_diverged_event": child.run.diverged_at,
            "diverged_events": int(child.run.diverged_events),
            "captured_events": sorted(int(i) for i in child.captures),
            "applied_edits": copy.deepcopy(child.resolver.applied_by_event),
            "isolated": True,
        },
        "events": events_out,
        "metadata_events": meta_out,
        "priority_coordinates": [list(c) for c in (priority_coords or [])],
        "labels": {
            "values": "before = parent exact replay-derived values; after = isolated child counterfactual replay values; signed delta = after - before",
            "baseline": "explicit parent-child comparison bound to parent control/run/branch and child counterfactual run; distinct from same-control stale/mismatched slice baseline",
        },
    }


def _priority_for_event(edits: Sequence[Mapping[str, Any]], axes: Sequence[str], shape: Sequence[int]) -> list[list[int]]:
    axes_l = [str(a) for a in axes]
    shape_l = [int(n) for n in shape]
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for e in edits:
        target = e.get("target") or {}
        t_axes = [str(a) for a in (target.get("axes") or [])]
        try:
            compiled = compile_selection(target.get("shape") or [], t_axes, e.get("selection"))
        except EditError:
            continue
        for c in compiled["coordinates"][:16]:
            by_axis = {t_axes[i]: int(c[i]) for i in range(min(len(t_axes), len(c)))}
            coord: list[int] = []
            ok = True
            for ax, dim in zip(axes_l, shape_l):
                raw = by_axis.get(ax)
                if raw is None and ax == "query":
                    raw = by_axis.get("token")
                if raw is None and ax == "token" and "query" in by_axis:
                    raw = by_axis.get("query")
                if raw is None:
                    raw = 0
                if raw < 0 or raw >= dim:
                    ok = False
                    break
                coord.append(int(raw))
            if not ok:
                continue
            t = tuple(coord)
            if t not in seen:
                seen.add(t)
                out.append(coord)
            if len(out) >= 32:
                return out
    return out


class EditWorkspace:
    """Per-control edit stack, isolated child replay and comparison previews."""

    def __init__(self, *, control_id: str, parent_run_id: str, parent_branch: int, parent_session_revision: int):
        self.control_id = control_id
        self.parent_run_id = parent_run_id
        self.parent_branch = int(parent_branch)
        self.parent_session_revision = int(parent_session_revision)
        self.edits: list[dict[str, Any]] = []
        self.undo_stack: list[list[dict[str, Any]]] = []
        self.redo_stack: list[list[dict[str, Any]]] = []
        self.seq = 0
        self.child: EditChild | None = None
        self.comparison: dict[str, Any] | None = None
        self.child_info: dict[str, Any] | None = None
        self.baseline_captures: dict[int, tuple[str, torch.Tensor]] = {}
        self.updated_at = time.time()
        self.last_action: str | None = None
        self.last_error: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return bool(self.edits)

    def close(self) -> None:
        if self.child is not None:
            self.child.close()
            self.child = None

    def _abort_child(self) -> None:
        if self.child is not None:
            self.child.close()
        self.child = None
        self.comparison = None
        self.child_info = None

    def summary(self) -> dict[str, Any]:
        return {
            "schema": EDIT_SCHEMA,
            "version": EDIT_VERSION,
            "workspace_id": f"editws-{self.control_id}",
            "active": self.active,
            "parent": {
                "control_id": self.control_id,
                "run_id": self.parent_run_id,
                "branch": self.parent_branch,
                "session_revision": self.parent_session_revision,
                "untouched": True,
            },
            "edits": [
                {
                    **{k: copy.deepcopy(v) for k, v in e.items() if k not in ("signature",)},
                    "signature_preview": str(e.get("signature"))[:20],
                }
                for e in self.edits
            ],
            "undo_count": len(self.undo_stack),
            "redo_count": len(self.redo_stack),
            "next_order": len(self.edits) + 1,
            "orphaned_edits": copy.deepcopy(list(getattr(self, "orphaned_edits", []) or [])),
            "child": self.child_info,
            "comparison": self.comparison,
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "parent": "live parent control/session is never mutated by edits; undo/reset re-derive the isolated child from the same checkpoint",
                "child": "isolated counterfactual replay on a cloned session with copy-on-write boundary edits",
                "edits": "declarative finite transformations bound to recorded event fingerprint and real forward boundary",
            },
        }

    # ------------------------------------------------------------- validation
    def validate(
        self,
        *,
        history: Any,
        request: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        event = validate_event_binding(history, request)
        validated = validate_edit_spec(
            event,
            action=str(request.get("action") or ""),
            params=request.get("params") or {},
            selection=request.get("selection"),
            timing=str(request.get("timing") or "after"),
            scope=str(request.get("scope") or "one_shot"),
        )
        return event, validated

    def _check_duplicate(self, validated: Mapping[str, Any]) -> dict[str, Any] | None:
        spec = build_edit_spec("candidate", len(self.edits) + 1, validated)
        return next((e for e in self.edits if e.get("signature") == spec["signature"]), None)

    # ----------------------------------------------------------- parent capture
    def _capture_parent(self, history: Any, cp: H.Checkpoint, model: Any, tok: Any, indices: Iterable[int], max_index: int, budgets: Sl.SliceBudgets):
        wanted = {int(i) for i in indices}
        missing: list[int] = []
        for idx in sorted(wanted):
            ev = history.event_at(idx)
            if ev is None:
                continue
            cached = self.baseline_captures.get(idx)
            if cached is None or cached[0] != str(ev.get("fingerprint")):
                missing.append(idx)
        if missing:
            captured, _events = capture_events(
                cp=cp, model=model, tok=tok, recorded=history.event_at,
                target_indices=missing, up_to_event_index=max_index, budgets=budgets,
            )
            for idx, tensor in captured.items():
                ev = history.event_at(idx)
                self.baseline_captures[int(idx)] = (str(ev.get("fingerprint")) if ev else "", tensor)
        out: dict[int, torch.Tensor] = {}
        for idx in wanted:
            cached = self.baseline_captures.get(idx)
            if cached is not None:
                out[idx] = cached[1]
        return out

    def _compare_indices(self, history: Any, edits: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[int]]:
        events = list(history.events)
        last_index = int(history.next_index) - 1
        tensor_indices: list[int] = []
        seen: set[int] = set()
        targets = sorted({int(e["target"]["event_index"]) for e in edits})
        for t in targets:
            if t not in seen and history.event_at(t) is not None and Sl.event_is_tensor(history.event_at(t)):
                seen.add(t)
                tensor_indices.append(t)
        for t in targets:
            for op in ("scores", "logits"):
                found = None
                for ev in events:
                    idx = int(ev["index"])
                    if idx > t and idx <= last_index and ev.get("operation") == op and Sl.event_is_tensor(ev):
                        found = idx
                        break
                if found is not None and found not in seen and len(tensor_indices) < 6:
                    seen.add(found)
                    tensor_indices.append(found)
        meta_indices: list[int] = []
        for t in targets[:1]:
            for op in ("draw", "forward", "complete"):
                found = None
                for ev in events:
                    idx = int(ev["index"])
                    if idx > t and idx <= last_index and ev.get("operation") == op:
                        found = idx
                        break
                if found is not None and found not in meta_indices:
                    meta_indices.append(found)
        return sorted(tensor_indices), sorted(meta_indices)[:3]

    def _hard_priority_coords(self, edits: Sequence[Mapping[str, Any]]) -> list[list[int]]:
        coords: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for e in edits:
            try:
                compiled = compile_selection(
                    (e.get("target") or {}).get("shape") or [],
                    (e.get("target") or {}).get("axes") or [],
                    e.get("selection"),
                )
            except EditError:
                continue
            for c in compiled["coordinates"][:32]:
                t = tuple(c)
                if t not in seen:
                    seen.add(t)
                    coords.append(list(c))
        return coords

    def rebuild(
        self,
        *,
        history: Any,
        cp: H.Checkpoint | None,
        model: Any,
        tok: Any,
        budgets: Sl.SliceBudgets,
        auto_run: bool = True,
        target_event_override: int | None = None,
    ) -> None:
        self._abort_child()
        if not self.edits:
            self.baseline_captures.clear()
            self.updated_at = time.time()
            return
        if cp is None:
            raise _err("evicted", "no checkpoint at or before the earliest edit target", status=409, reason="checkpoint_evicted")
        H.validate_checkpoint_compat(cp, model, tok)
        earliest = min(int(e["target"]["event_index"]) for e in self.edits)
        parent_last = int(history.next_index) - 1
        compare_tensor, compare_meta = self._compare_indices(history, self.edits)
        run_to = int(target_event_override) if target_event_override is not None else max([parent_last, earliest] + compare_tensor)
        run_to = min(run_to, max(parent_last, earliest))
        # Check replay budget before starting.
        required = max(0, run_to + 1 - int(cp.event_index))
        if required > budgets.max_replay_steps:
            raise _err(
                "oversized",
                f"counterfactual replay needs {required} step(s), above budget {budgets.max_replay_steps}",
                status=413, reason="replay_steps_budget", required_steps=required, max_replay_steps=int(budgets.max_replay_steps),
            )
        child_horizon = min(
            int(cp.event_index) + max(1, int(budgets.max_replay_steps)) - 1,
            max(int(parent_last), int(earliest), int(run_to)) + 64,
        )
        child = EditChild(
            cp=cp,
            model=model,
            tok=tok,
            recorded=history.event_at,
            edits=self.edits,
            verify_until=earliest - 1,
            max_event_index=child_horizon,
            budgets=budgets,
        )
        child.set_capture_indices(compare_tensor)
        try:
            if auto_run:
                child.advance_to(run_to)
            # Parent baseline captures are read-only isolated replay at requested events.
            parent_caps = self._capture_parent(
                history, cp, model, tok,
                [i for i in compare_tensor if child.events.get(i) is not None],
                run_to, budgets,
            )
        except Exception:
            child.close()
            raise
        self.child = child
        self.child_info = child.info()
        priority = self._hard_priority_coords(self.edits)
        self.comparison = compare_child_with_parent(
            workspace=self,
            child=child,
            parent_history=history,
            compare_tensor_indices=compare_tensor,
            compare_meta_indices=compare_meta,
            parent_captures=parent_caps,
            priority_coords=priority,
        )
        # Attach per-event applied edits from child events into comparison entries.
        for entry in self.comparison.get("events", []):
            ev = self.child.events.get(int(entry["event_index"]))
            if ev is not None:
                det = ev.get("details") if isinstance(ev.get("details"), Mapping) else {}
                entry["applied_edits"] = copy.deepcopy(det.get("edit") if isinstance(det, Mapping) else None)
        self.updated_at = time.time()

    # ------------------------------------------------------------ child stepping
    def step_child(
        self,
        *,
        history: Any,
        model: Any,
        tok: Any,
        budgets: Sl.SliceBudgets,
        mode: str = "step",
        max_steps: int = 512,
    ) -> dict[str, Any]:
        if not self.edits or self.child is None:
            raise _err("invalid_transition", "no active edit child to step", status=409, reason="no_active_child")
        child = self.child
        parent_last = int(history.next_index) - 1
        compare_tensor, compare_meta = self._compare_indices(history, self.edits)
        child.set_capture_indices(set(compare_tensor) | set(child.captures))
        if mode == "step":
            child.step_one()
        else:
            if child.computed_through_event < parent_last:
                target = parent_last
            elif not child.run.completed:
                # Run up to max_steps operations beyond the current child frontier.
                target = int(child.computed_through_event) + max(1, int(max_steps))
            else:
                target = int(child.computed_through_event)
            # Grow the child replay horizon on demand within the replay-step budget so
            # an edit made at an early pause can still catch up with resumed generation.
            horizon_cap = int(child.cp.event_index) + max(1, int(budgets.max_replay_steps)) - 1
            target = max(int(child.run.target_event_index), min(int(target), horizon_cap))
            if target > child.max_event_index:
                child.max_event_index = target
            child.run.target_event_index = max(int(child.run.target_event_index), target)
            child.advance_to(target, max_steps=int(max_steps))
        # Capture any newly computed compare events not yet captured? They were captured during stepping.
        parent_caps = self._capture_parent(
            history, child.cp, model, tok,
            [i for i in compare_tensor if child.events.get(i) is not None],
            max([int(child.computed_through_event), 0] + compare_tensor), budgets,
        )
        self.child_info = child.info()
        self.comparison = compare_child_with_parent(
            workspace=self,
            child=child,
            parent_history=history,
            compare_tensor_indices=compare_tensor,
            compare_meta_indices=compare_meta,
            parent_captures=parent_caps,
            priority_coords=self._hard_priority_coords(self.edits),
        )
        for entry in self.comparison.get("events", []):
            ev = child.events.get(int(entry["event_index"]))
            if ev is not None:
                det = ev.get("details") if isinstance(ev.get("details"), Mapping) else {}
                entry["applied_edits"] = copy.deepcopy(det.get("edit") if isinstance(det, Mapping) else None)
        self.updated_at = time.time()
        return self.comparison

    # -------------------------------------------------------------- mutations
    def _push_undo(self) -> None:
        self.undo_stack.append(copy.deepcopy(self.edits))
        if len(self.undo_stack) > MAX_EDIT_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def apply(
        self,
        *,
        history: Any,
        cp: H.Checkpoint | None,
        model: Any,
        tok: Any,
        budgets: Sl.SliceBudgets,
        validated: Mapping[str, Any],
        auto_run: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        dup = self._check_duplicate(validated)
        if dup is not None:
            # Repeating Apply returns the existing edit without compounding the delta.
            self.last_action = "apply_deduplicated"
            if self.child is None:
                self.rebuild(history=history, cp=cp, model=model, tok=tok, budgets=budgets, auto_run=auto_run)
            return dup, True
        next_id = f"edit-{self.seq + 1}"
        spec = build_edit_spec(next_id, len(self.edits) + 1, validated)
        new_edits = [copy.deepcopy(e) for e in self.edits] + [spec]
        old_edits = copy.deepcopy(self.edits)
        old_child = self.child
        old_child_info = self.child_info
        old_comparison = self.comparison
        old_updated = self.updated_at
        # Rebuild into temporary workspace state first; commit only on success (atomic).
        self.edits = new_edits
        try:
            self.rebuild(history=history, cp=cp, model=model, tok=tok, budgets=budgets, auto_run=auto_run)
        except Exception:
            self.close()
            self.edits = old_edits
            self.child = old_child
            self.child_info = old_child_info
            self.comparison = old_comparison
            self.updated_at = old_updated
            raise
        if old_child is not None:
            old_child.close()
        self.seq += 1
        self.undo_stack.append(old_edits)
        if len(self.undo_stack) > MAX_EDIT_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.last_action = "apply"
        self.updated_at = time.time()
        return spec, False

    def undo(self, *, history: Any, cp_builder: Callable[[int], H.Checkpoint | None], model: Any, tok: Any, budgets: Sl.SliceBudgets) -> bool:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo", status=409, reason="undo_empty")
        prev = self.undo_stack[-1]
        current = copy.deepcopy(self.edits)
        cp = cp_builder(min((int(e["target"]["event_index"]) for e in prev), default=0)) if prev else None
        old = (copy.deepcopy(self.edits), self.child, self.child_info, self.comparison, self.updated_at)
        self.edits = prev
        try:
            self.rebuild(history=history, cp=cp, model=model, tok=tok, budgets=budgets, auto_run=True)
        except Exception:
            self.edits, self.child, self.child_info, self.comparison, self.updated_at = old
            raise
        if old[1] is not None:
            old[1].close()
        self.undo_stack.pop()
        self.redo_stack.append(current)
        self.last_action = "undo"
        self.updated_at = time.time()
        return True

    def redo(self, *, history: Any, cp_builder: Callable[[int], H.Checkpoint | None], model: Any, tok: Any, budgets: Sl.SliceBudgets) -> bool:
        if not self.redo_stack:
            raise _err("invalid_transition", "nothing to redo", status=409, reason="redo_empty")
        nxt = self.redo_stack[-1]
        current = copy.deepcopy(self.edits)
        cp = cp_builder(min(int(e["target"]["event_index"]) for e in nxt)) if nxt else None
        old = (copy.deepcopy(self.edits), self.child, self.child_info, self.comparison, self.updated_at)
        self.edits = nxt
        try:
            self.rebuild(history=history, cp=cp, model=model, tok=tok, budgets=budgets, auto_run=True)
        except Exception:
            self.edits, self.child, self.child_info, self.comparison, self.updated_at = old
            raise
        if old[1] is not None:
            old[1].close()
        self.redo_stack.pop()
        self.undo_stack.append(current)
        if len(self.undo_stack) > MAX_EDIT_UNDO:
            self.undo_stack.pop(0)
        self.last_action = "redo"
        self.updated_at = time.time()
        return True

    def reset(self) -> bool:
        if not self.edits and self.child is None:
            self.last_action = "reset_noop"
            self.updated_at = time.time()
            return False
        self.undo_stack.append(copy.deepcopy(self.edits))
        if len(self.undo_stack) > MAX_EDIT_UNDO:
            self.undo_stack.pop(0)
        self.edits = []
        self._abort_child()
        self.baseline_captures.clear()
        self.redo_stack.clear()
        self.last_action = "reset"
        self.updated_at = time.time()
        return True
