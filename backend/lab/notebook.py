"""Ticket 30 · local experiment records, versioned manifests and parameter sweeps.

This module provides two related capabilities on top of the authoritative Python
model/session:

* Local experiment records (JSON files under a private local store) that capture
  a child snapshot, deterministic reference output, model/tokenizer/knob/weight
  fingerprints, sampler/seed config, graph plan, ordered edits, branch lineage,
  bookmarks, 23 viewport state, selections, camera and metric definitions.  A
  downloadable versioned manifest is *redacted by default* (no prompt text,
  prompt tokens/ids, snapshots, outputs, or prompt-derived fingerprints/values);
  callers opt in explicitly to include prompt content and modified weights.
  Imports validate schema/version, digests, safety and compatibility completely
  before a single new local record is atomically written.

* Grid and seeded random sweeps over validated sampler controls, executed on
  isolated clones of a captured session snapshot inside bounded workers.  Jobs
  report a cost estimate first, enforce resource limits, use paired seeds across
  points for each repeated trial, support idempotent cancellation/resumption
  without duplicate trials, and expose CSV/JSON results, distributions,
  uncertainty intervals, Pareto tradeoffs and exact run links.

Model calculations stay in Python.  Values are labelled as authoritative model
math, derived aggregates or sampled draws.
"""
from __future__ import annotations

import base64
import copy
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import secrets
import statistics
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from . import history as H
from .sampler import DEFAULT_SAMPLER, STAGES

NOTEBOOK_SCHEMA = "glassbox.v2.notebook"
NOTEBOOK_VERSION = 1
EXPERIMENT_SCHEMA = "glassbox.v2.experiment"
EXPERIMENT_VERSION = 1
MANIFEST_SCHEMA = "glassbox.v2.experiment-manifest"
MANIFEST_VERSION = 1
SWEEP_SCHEMA = "glassbox.v2.sweep"
SWEEP_VERSION = 1

DEFAULT_MAX_RECORDS = 256
DEFAULT_MAX_RECORD_BYTES = 48 * 1024 * 1024
DEFAULT_MAX_MANIFEST_BYTES = 48 * 1024 * 1024
DEFAULT_MAX_WEIGHTS_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_VIEW_STATE_BYTES = 512 * 1024
DEFAULT_MAX_SWEEP_POINTS = 64
DEFAULT_MAX_SWEEP_TRIALS = 8
DEFAULT_MAX_SWEEP_RUNS = 128
DEFAULT_MAX_SWEEP_TOKENS = 32
DEFAULT_MAX_SWEEP_FORWARD_TOKENS = 300_000
DEFAULT_MAX_SWEEP_JOBS = 12
MAX_OUTPUT_TOKENS = 16
MAX_OBJECTIVES = 4
MAX_AXES = 6
MAX_AXIS_VALUES = 32

_ID_RE = re.compile(r"^exp-[0-9a-f]{12}$")
_SWEEP_ID_RE = re.compile(r"^sw-\d{4}-[0-9a-f]{8}$")
_CTRL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_PACK_TENSOR_KEY = "__gb_tensor__"
_PACK_NUMBER_KEY = "__gb_number__"
_DTYPE_TAGS = {
    "f32": torch.float32,
    "f64": torch.float64,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "i64": torch.int64,
    "i32": torch.int32,
    "u8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_TO_TAG = {v: k for k, v in _DTYPE_TAGS.items()}

# Forbidden keys/strings in downloaded/imported manifests.  Snapshot/tensor
# payloads are validated by their own strict schemas and never deserialized with
# pickle/eval.
_FORBIDDEN_KEYS = {
    "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__", "__globals__",
    "__builtins__", "__class__", "__bases__", "__subclasses__", "__import__",
    "__proto__", "script", "javascript", "exec", "eval", "shell", "subprocess",
    "pickle", "code", "command", "entrypoint", "payload", "href", "url",
}
_PATH_KEYS = {"path", "file", "filename", "filepath", "dir", "directory", "root", "asset_path", "weights_path"}
_UNSAFE_STR_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")
_SAFE_TEXT_RE = re.compile(r"^[^\x00-\x1f\x7f]*$")

# Validated sampler controls.  Values are the only mutation applied by sweeps;
# everything else in the snapshot (context, interventions, weights, graph and
# order) stays fixed.
CONTROL_CATALOG: dict[str, dict[str, Any]] = {
    "mode": {"type": "enum", "values": ["sample", "greedy", "mirostat"], "default": "sample", "label": "Sampler mode"},
    "temperature": {"type": "float", "min": 0.0, "max": 4.0, "default": 0.7, "label": "Temperature"},
    "top_k": {"type": "int", "min": 0, "max": 1000, "default": 50, "label": "Top-k"},
    "top_p": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.95, "label": "Top-p"},
    "min_p": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0, "label": "Min-p"},
    "typical_p": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0, "label": "Typical-p"},
    "repetition_penalty": {"type": "float", "min": 0.5, "max": 2.0, "default": 1.0, "label": "Repetition penalty"},
    "frequency_penalty": {"type": "float", "min": -2.0, "max": 2.0, "default": 0.0, "label": "Frequency penalty"},
    "presence_penalty": {"type": "float", "min": -2.0, "max": 2.0, "default": 0.0, "label": "Presence penalty"},
    "no_repeat_ngram": {"type": "int", "min": 0, "max": 16, "default": 0, "label": "No-repeat n-gram"},
    "xtc_threshold": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.1, "label": "XTC threshold"},
    "xtc_probability": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0, "label": "XTC probability"},
    "mirostat_tau": {"type": "float", "min": 0.1, "max": 20.0, "default": 5.0, "label": "Mirostat tau"},
    "mirostat_eta": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.1, "label": "Mirostat eta"},
    "penalty_window": {"type": "int", "min": 0, "max": 256, "default": 64, "label": "Penalty window"},
    "ignore_eos": {"type": "bool", "default": False, "label": "Ignore EOS"},
}

METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "mean_logprob": {
        "unit": "nats/token", "direction_default": "max",
        "label": "Mean raw model log-probability",
        "definition": "Mean over generated tokens of log softmax(raw model logits at that prediction step)[chosen_token], computed in Python before sampler stages.",
        "kind": "derived_model_metric",
    },
    "sequence_logprob": {
        "unit": "nats", "direction_default": "max",
        "label": "Sequence raw log-probability",
        "definition": "Sum of raw model log-probabilities of the generated tokens (includes an ending EOS token if sampled).",
        "kind": "derived_model_metric",
    },
    "mean_entropy_bits": {
        "unit": "bits/token", "direction_default": "min",
        "label": "Mean predictive entropy",
        "definition": "Mean over generated tokens of Shannon entropy (bits) of softmax(raw model logits) before sampler stages; model uncertainty, independent of the chosen draw.",
        "kind": "authoritative_model_metric",
    },
    "perplexity": {
        "unit": "dimensionless", "direction_default": "min",
        "label": "Perplexity",
        "definition": "exp(-sequence_logprob / max(length, 1)); capped at 1e308 when non-representable.",
        "kind": "derived_model_metric",
    },
    "length": {
        "unit": "tokens", "direction_default": None,
        "label": "Generated length",
        "definition": "Number of tokens chosen by the sampler, including a stopping EOS token if present.",
        "kind": "derived_count",
    },
    "distinct_1": {
        "unit": "ratio", "direction_default": "max",
        "label": "Distinct-1",
        "definition": "Unique generated token IDs divided by generated length (0 for empty output).",
        "kind": "derived_diversity",
    },
    "distinct_2": {
        "unit": "ratio", "direction_default": "max",
        "label": "Distinct-2",
        "definition": "Unique adjacent token-ID bigrams divided by (length - 1), or 0 when length < 2.",
        "kind": "derived_diversity",
    },
    "repeat_rate": {
        "unit": "ratio", "direction_default": "min",
        "label": "Repeat rate",
        "definition": "1 - distinct_1 (fraction of generated tokens that are repeats of earlier generated tokens).",
        "kind": "derived_diversity",
    },
}

SLICE_SAFE_KEYS = {
    "selPos", "selLayer", "selHead", "selToken", "selWord", "selOutputToken",
    "selSamplerStage", "layerChoice", "phaseFilter", "stageFilter", "slice",
    "selected_cells", "selectedCell", "appliedSelection", "selectedBin",
    "selectedGroup", "selectedEventIndex", "eventIndex", "eventFingerprint",
    "axes", "shape", "coord", "dtype", "masked", "nonfinite", "operation",
    "revision", "cursor", "runId", "branch", "sequence", "controlId",
    "token_uid", "slot", "layer", "head", "position", "channel", "bin",
    "token", "token_index", "logit", "probability", "rank",
}
_PRIVATE_VALUE_KEYS = {
    "text", "raw", "content", "messages", "prompt", "prompt_text", "rendered",
    "output", "output_text", "output_tokens", "tokens", "token", "token_text", "piece",
    "exact", "exact_value", "value", "label", "preview", "sequence", "context",
    "ctx", "compose", "cache", "snapshot", "snapshot_packed", "prompt_tokens",
    "prompt_ids", "ids", "tags", "title", "name",
}


class NotebookError(Exception):
    """Structured notebook/manifest/sweep failure with no partial mutation."""

    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> NotebookError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return NotebookError(code, message, status=status, details=d)


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _jnum(v: Any) -> float | int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return int(v)
    f = _finite(v)
    return None if f is None else float(f)


def _canon(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ tensor packing
def _pack_tensor(t: torch.Tensor) -> dict[str, Any]:
    x = t.detach().cpu().contiguous()
    tag = _DTYPE_TO_TAG.get(x.dtype)
    if tag is None:
        x = x.to(torch.float32)
        tag = "f32"
    try:
        raw = x.reshape(-1).view(torch.uint8).numpy().tobytes()
    except Exception:
        raw = x.reshape(-1).to(torch.float32).numpy().tobytes()
        tag = "f32"
    return {
        _PACK_TENSOR_KEY: {
            "dtype": tag,
            "shape": [int(s) for s in x.shape],
            "b64": base64.b64encode(raw).decode("ascii"),
        }
    }


def _unpack_tensor(spec: Any) -> torch.Tensor:
    if not isinstance(spec, Mapping) or set(spec.keys()) != {"dtype", "shape", "b64"}:
        raise NotebookError("invalid_manifest", "malformed packed tensor descriptor", details={"reason": "malformed_tensor"})
    dtype = _DTYPE_TAGS.get(str(spec.get("dtype")))
    shape = spec.get("shape")
    b64 = spec.get("b64")
    if dtype is None or not isinstance(shape, list) or not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= 10_000_000 for s in shape):
        raise NotebookError("invalid_manifest", "malformed packed tensor descriptor", details={"reason": "malformed_tensor"})
    if not isinstance(b64, str) or len(b64) > 80_000_000:
        raise NotebookError("invalid_manifest", "packed tensor payload is invalid or oversized", details={"reason": "malformed_tensor"})
    try:
        raw = base64.b64decode(b64.encode("ascii"), validate=True)
    except Exception:
        raise NotebookError("invalid_manifest", "packed tensor base64 is malformed", details={"reason": "malformed_tensor"})
    numel = 1
    for s in shape:
        numel *= int(s)
    itemsize = torch.empty((), dtype=dtype).element_size()
    if numel * itemsize != len(raw):
        raise NotebookError("invalid_manifest", "packed tensor byte length does not match shape", details={"reason": "malformed_tensor"})
    if numel == 0:
        return torch.empty(shape, dtype=dtype)
    try:
        if dtype == torch.bfloat16:
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.bfloat16)
        elif dtype == torch.bool:
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.bool)
        else:
            buf = torch.frombuffer(bytearray(raw), dtype=dtype)
        return buf.reshape(shape).clone()
    except Exception:
        raise NotebookError("invalid_manifest", "packed tensor could not be decoded", details={"reason": "malformed_tensor"})


def pack_tree(obj: Any, *, depth: int = 0) -> Any:
    if depth > 40:
        raise NotebookError("invalid_request", "object is nested too deeply to store", details={"reason": "nesting_limit"})
    if isinstance(obj, torch.Tensor):
        return _pack_tensor(obj)
    if isinstance(obj, float):
        if math.isfinite(obj):
            return float(obj)
        return {_PACK_NUMBER_KEY: "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")}
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): pack_tree(v, depth=depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [pack_tree(v, depth=depth + 1) for v in obj]
    if isinstance(obj, set):
        return [pack_tree(v, depth=depth + 1) for v in sorted(obj, key=str)]
    if hasattr(obj, "item"):
        try:
            return pack_tree(obj.item(), depth=depth + 1)
        except Exception:
            pass
    return str(obj)


def unpack_tree(obj: Any, *, depth: int = 0) -> Any:
    if depth > 40:
        raise NotebookError("invalid_manifest", "packed payload is nested too deeply", details={"reason": "malformed_payload"})
    if isinstance(obj, Mapping):
        if set(obj.keys()) == {_PACK_TENSOR_KEY}:
            return _unpack_tensor(obj[_PACK_TENSOR_KEY])
        if set(obj.keys()) == {_PACK_NUMBER_KEY}:
            tag = obj[_PACK_NUMBER_KEY]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
            raise NotebookError("invalid_manifest", "malformed special number marker", details={"reason": "malformed_payload"})
        return {str(k): unpack_tree(v, depth=depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unpack_tree(v, depth=depth + 1) for v in obj]
    return obj


# ---------------------------------------------------------------- validation
def _check_safe_text(raw: Any, field: str, *, max_len: int = 200) -> str:
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{field} must be a string", reason="invalid_string", field=field)
    s = raw
    if len(s) > max_len or _CTRL_CHARS.search(s):
        raise _err("invalid_request", f"{field} is too long or contains control characters", reason="invalid_string", field=field)
    if _UNSAFE_STR_RE.search(s) or s.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", s):
        raise _err("invalid_request", f"{field} contains an unsafe path", reason="unsafe_path", field=field)
    low = s.lower()
    if any(tok in low for tok in ("javascript:", "data:text/html", "file://", "<script", "__reduce__", "__globals__", "__import__")):
        raise _err("invalid_request", f"{field} contains an executable payload", reason="executable_payload", field=field)
    return s


def _scan_forbidden(obj: Any, *, path: str = "manifest", skip_keys: set[str] | None = None) -> None:
    skip = skip_keys or set()
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise _err("invalid_manifest", "object keys must be strings", reason="malformed_manifest")
            if k in skip:
                continue
            kl = k.lower()
            if kl in _FORBIDDEN_KEYS:
                raise _err("invalid_manifest", f"forbidden key {k!r} in {path}", reason="executable_payload", field=f"{path}.{k}")
            if kl in _PATH_KEYS:
                raise _err("invalid_manifest", f"path field {k!r} is not accepted in manifests", reason="unsafe_path", field=f"{path}.{k}")
            if k == "b64":
                continue
            if k == "name" and isinstance(v, str):
                _check_safe_text(v, f"{path}.name", max_len=160)
            _scan_forbidden(v, path=f"{path}.{k}", skip_keys=skip)
    elif isinstance(obj, list):
        if len(obj) > 5000:
            raise _err("invalid_manifest", f"list too long at {path}", reason="malformed_manifest")
        for i, v in enumerate(obj):
            _scan_forbidden(v, path=f"{path}[{i}]", skip_keys=skip)
    elif isinstance(obj, str):
        if len(obj) > 1_000_000:
            return
        if _UNSAFE_STR_RE.search(obj) or obj.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", obj):
            raise _err("invalid_manifest", f"unsafe path string at {path}", reason="unsafe_path", field=path)
        low = obj.lower()
        if any(tok in low for tok in ("javascript:", "data:text/html", "file://", "<script", "__reduce__", "__globals__", "__import__")):
            raise _err("invalid_manifest", f"executable payload at {path}", reason="executable_payload", field=path)
        if _CTRL_CHARS.search(obj):
            raise _err("invalid_manifest", f"control characters at {path}", reason="malformed_manifest", field=path)
    elif isinstance(obj, (int, float, bool)) or obj is None:
        if isinstance(obj, float) and not math.isfinite(obj):
            raise _err("invalid_manifest", f"non-finite number at {path}", reason="malformed_manifest", field=path)


def _sanitize_json_value(raw: Any, *, depth: int = 0, max_depth: int = 12, max_items: int = 500, field: str = "view_state") -> Any:
    if depth > max_depth:
        raise _err("invalid_request", f"{field} is nested too deeply", reason="nesting_limit")
    if raw is None or isinstance(raw, (bool, str)):
        if isinstance(raw, str):
            if len(raw) > 1000 or _CTRL_CHARS.search(raw):
                raise _err("invalid_request", f"{field} contains an oversized or control string", reason="invalid_string")
        return raw
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            raise _err("invalid_request", f"{field} contains a non-finite number", reason="invalid_number")
        return raw
    if isinstance(raw, list):
        if len(raw) > max_items:
            raise _err("invalid_request", f"{field} contains too many items", reason="payload_too_large")
        return [_sanitize_json_value(v, depth=depth + 1, max_depth=max_depth, max_items=max_items, field=field) for v in raw]
    if isinstance(raw, Mapping):
        if len(raw) > max_items:
            raise _err("invalid_request", f"{field} contains too many fields", reason="payload_too_large")
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or len(k) > 120 or _CTRL_CHARS.search(k):
                raise _err("invalid_request", f"{field} contains an invalid key", reason="invalid_key")
            kl = k.lower()
            if kl in _FORBIDDEN_KEYS or kl.startswith("__") or kl in _PATH_KEYS:
                raise _err("invalid_request", f"{field} contains forbidden key {k!r}", reason="executable_payload", field=k)
            out[k] = _sanitize_json_value(v, depth=depth + 1, max_depth=max_depth, max_items=max_items, field=f"{field}.{k}")
        return out
    raise _err("invalid_request", f"{field} contains a non-JSON value", reason="invalid_json")


def _check_camera(raw: Any, field: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", f"{field} must be an object", reason="invalid_camera")
    proj = raw.get("projection")
    if proj not in ("perspective", "orthographic"):
        raise _err("invalid_request", f"{field}.projection must be perspective or orthographic", reason="invalid_camera")

    def vec(name: str) -> list[float]:
        v = raw.get(name)
        if not isinstance(v, list) or len(v) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in v):
            raise _err("invalid_request", f"{field}.{name} must be three finite numbers", reason="invalid_camera")
        return [float(x) for x in v]

    out: dict[str, Any] = {
        "projection": proj,
        "position": vec("position"),
        "target": vec("target"),
        "fov": float(raw.get("fov")) if isinstance(raw.get("fov"), (int, float)) and not isinstance(raw.get("fov"), bool) and math.isfinite(float(raw.get("fov"))) and float(raw.get("fov")) > 0 else 50.0,
        "zoom": float(raw.get("zoom")) if isinstance(raw.get("zoom"), (int, float)) and not isinstance(raw.get("zoom"), bool) and math.isfinite(float(raw.get("zoom"))) and float(raw.get("zoom")) > 0 else 1.0,
        "orthoHeight": float(raw.get("orthoHeight")) if isinstance(raw.get("orthoHeight"), (int, float)) and not isinstance(raw.get("orthoHeight"), bool) and math.isfinite(float(raw.get("orthoHeight"))) and float(raw.get("orthoHeight")) > 0 else 1.0,
    }
    return out


def _check_clip(raw: Any, field: str) -> dict[str, Any]:
    if raw is None:
        return {"enabled": False, "axis": "x", "value": 0.0, "flip": False}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", f"{field} must be an object", reason="invalid_clip")
    axis = raw.get("axis", "x")
    if axis not in ("x", "y", "z"):
        raise _err("invalid_request", f"{field}.axis must be x, y or z", reason="invalid_clip")
    val = raw.get("value", 0.0)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise _err("invalid_request", f"{field}.value must be finite", reason="invalid_clip")
    return {"enabled": bool(raw.get("enabled", False)), "axis": axis, "value": float(val), "flip": bool(raw.get("flip", False))}


def _check_id_list(raw: Any, field: str, *, max_items: int = 256) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > max_items:
        raise _err("invalid_request", f"{field} must be a bounded list of strings", reason="invalid_selection")
    out: list[str] = []
    for i, x in enumerate(raw):
        if not isinstance(x, str) or not x or len(x) > 200 or _CTRL_CHARS.search(x) or _UNSAFE_STR_RE.search(x) or x.startswith(("/", "\\")) or "<" in x or ">" in x:
            raise _err("invalid_request", f"{field}[{i}] is not a valid stable selection id", reason="invalid_selection")
        out.append(x)
    return out


def _sanitize_view_state(raw: Any) -> dict[str, Any]:
    """Validate the browser-provided 23 viewport/selection state (structural)."""
    if raw is None:
        return {"captured_at": None, "viewports": {}, "selection": {}, "selected_cells": []}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "view_state must be an object", reason="invalid_view_state")
    encoded = json.dumps(_sanitize_json_value(raw, field="view_state"), ensure_ascii=True, allow_nan=False)
    if len(encoded.encode("utf-8")) > DEFAULT_MAX_VIEW_STATE_BYTES:
        raise _err("oversized", "view_state exceeds the local view-state budget", status=413, reason="view_state_too_large", max_bytes=DEFAULT_MAX_VIEW_STATE_BYTES)
    allowed_top = {"captured_at", "viewports", "selection", "selected_cells"}
    unknown = sorted(set(raw.keys()) - allowed_top)
    if unknown:
        raise _err("invalid_request", f"view_state has unknown field(s): {', '.join(unknown[:4])}", reason="invalid_view_state", unknown=unknown[:8])
    captured = raw.get("captured_at")
    captured_at = float(captured) if isinstance(captured, (int, float)) and not isinstance(captured, bool) and math.isfinite(float(captured)) else None
    viewports_raw = raw.get("viewports") or {}
    if not isinstance(viewports_raw, Mapping) or len(viewports_raw) > 32:
        raise _err("invalid_request", "view_state.viewports must be a bounded object", reason="invalid_view_state")
    viewports: dict[str, Any] = {}
    for vk, vv in viewports_raw.items():
        if not isinstance(vk, str) or not vk or len(vk) > 120 or _CTRL_CHARS.search(vk) or _UNSAFE_STR_RE.search(vk) or vk.startswith(("/", "\\")):
            raise _err("invalid_request", "invalid viewport key", reason="unsafe_path")
        if not isinstance(vv, Mapping):
            raise _err("invalid_request", "each viewport state must be an object", reason="invalid_view_state")
        out: dict[str, Any] = {"viewKey": _check_safe_text(vv.get("viewKey", vk), "viewports.viewKey", max_len=120)}
        if out["viewKey"] != vk:
            raise _err("invalid_request", "viewport key and viewKey disagree", reason="invalid_view_state")
        scene = vv.get("sceneKind", "")
        out["sceneKind"] = _check_safe_text(str(scene), "viewports.sceneKind", max_len=80) if scene is not None else ""
        out["selectedIds"] = _check_id_list(vv.get("selectedIds"), f"viewports.{vk}.selectedIds")
        primary = vv.get("primaryId")
        if primary is not None:
            primary_ids = _check_id_list([primary], f"viewports.{vk}.primaryId", max_items=1)
            out["primaryId"] = primary_ids[0] if primary_ids else None
        else:
            out["primaryId"] = None
        if "camera" in vv and vv.get("camera") is not None:
            out["camera"] = _check_camera(vv.get("camera"), f"viewports.{vk}.camera")
        clip = _check_clip(vv.get("clip"), f"viewports.{vk}.clip")
        out["clip"] = clip
        saved_views = vv.get("savedViews") or []
        if not isinstance(saved_views, list) or len(saved_views) > 32:
            raise _err("invalid_request", "savedViews must be a bounded list", reason="invalid_view_state")
        clean_saved = []
        for i, sv in enumerate(saved_views):
            if not isinstance(sv, Mapping):
                raise _err("invalid_request", "saved view must be an object", reason="invalid_view_state")
            clean_saved.append({
                "name": _check_safe_text(sv.get("name", f"View {i + 1}"), f"viewports.{vk}.savedViews[{i}].name", max_len=80),
                "camera": _check_camera(sv.get("camera"), f"viewports.{vk}.savedViews[{i}].camera"),
                "clip": _check_clip(sv.get("clip"), f"viewports.{vk}.savedViews[{i}].clip"),
                "savedAt": float(sv.get("savedAt")) if isinstance(sv.get("savedAt"), (int, float)) and not isinstance(sv.get("savedAt"), bool) and math.isfinite(float(sv.get("savedAt"))) else 0.0,
            })
        out["savedViews"] = clean_saved
        if "webglState" in vv:
            out["webglState"] = _check_safe_text(str(vv.get("webglState") or ""), "viewports.webglState", max_len=32)
        viewports[vk] = out
    selection_raw = raw.get("selection") or {}
    if not isinstance(selection_raw, Mapping):
        raise _err("invalid_request", "view_state.selection must be an object", reason="invalid_view_state")
    selection = _sanitize_json_value(selection_raw, field="view_state.selection")
    cells_raw = raw.get("selected_cells") or []
    if not isinstance(cells_raw, list) or len(cells_raw) > 256:
        raise _err("invalid_request", "view_state.selected_cells must be a bounded list", reason="invalid_view_state")
    cells = [_sanitize_json_value(c, field="view_state.selected_cells") for c in cells_raw]
    return {"captured_at": captured_at, "viewports": viewports, "selection": selection, "selected_cells": cells}


def _redacted_view_state(vs: Mapping[str, Any]) -> dict[str, Any]:
    """Structural subset safe for redacted manifests (no prompt-derived values)."""
    viewports: dict[str, Any] = {}
    cameras: dict[str, Any] = {}
    for vk, vv in (vs.get("viewports") or {}).items():
        if not isinstance(vv, Mapping):
            continue
        vout = {
            "viewKey": vk,
            "sceneKind": vv.get("sceneKind", ""),
            "selectedIds": list(vv.get("selectedIds") or []),
            "primaryId": vv.get("primaryId"),
            "clip": copy.deepcopy(vv.get("clip") or {"enabled": False, "axis": "x", "value": 0.0, "flip": False}),
            "savedViews": copy.deepcopy(vv.get("savedViews") or []),
        }
        if "camera" in vv:
            vout["camera"] = copy.deepcopy(vv["camera"])
            cameras[vk] = copy.deepcopy(vv["camera"])
        viewports[vk] = vout

    def scrub(obj: Any, depth: int = 0) -> Any:
        if depth > 10:
            return None
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in _PRIVATE_VALUE_KEYS or kl in _FORBIDDEN_KEYS or kl in _PATH_KEYS or kl.startswith("__"):
                    continue
                out[str(k)] = scrub(v, depth + 1)
            return out
        if isinstance(obj, list):
            return [scrub(v, depth + 1) for v in obj[:128]]
        if isinstance(obj, str):
            return obj[:200]
        if isinstance(obj, (int, float, bool)) or obj is None:
            return obj
        return None

    selection = scrub(vs.get("selection") or {})
    cells = []
    for c in (vs.get("selected_cells") or [])[:128]:
        clean = scrub(c)
        if isinstance(clean, dict):
            cells.append(clean)
        elif isinstance(clean, list):
            cells.append(clean)
        else:
            cells.append({"cell": clean})
    return {"captured_at": vs.get("captured_at"), "viewports": viewports, "selection": selection, "selected_cells": cells}


def _input_str(body: Mapping[str, Any], key: str, *, default: str = "", max_len: int = 160) -> str:
    raw = body.get(key, default)
    if raw is None:
        raw = default
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{key} must be a string", reason="invalid_string", field=key)
    s = raw.strip()
    if not s:
        s = default
    if len(s) > max_len or not _SAFE_TEXT_RE.match(s):
        raise _err("invalid_request", f"{key} is too long or has control characters", reason="invalid_string", field=key)
    if _UNSAFE_STR_RE.search(s) or s.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", s):
        raise _err("invalid_request", f"{key} contains an unsafe path", reason="unsafe_path", field=key)
    low = s.lower()
    if any(tok in low for tok in ("javascript:", "data:text/html", "file://", "<script", "__reduce__", "__globals__", "__import__")):
        raise _err("invalid_request", f"{key} contains an executable payload", reason="executable_payload", field=key)
    return s


def _input_bool(body: Mapping[str, Any], key: str, default: bool = False) -> bool:
    raw = body.get(key, default)
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    raise _err("invalid_request", f"{key} must be a boolean", reason="invalid_boolean", field=key)


def _input_int(body: Mapping[str, Any], key: str, default: int, *, min_v: int, max_v: int) -> int:
    raw = body.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{key} must be an integer", reason="invalid_integer", field=key)
    if raw < min_v or raw > max_v:
        raise _err("invalid_request", f"{key}={raw} outside [{min_v}, {max_v}]", reason="value_out_of_range", field=key, value=raw, min=min_v, max=max_v)
    return int(raw)


# ------------------------------------------------------------ control + metrics
def _validate_control_value(control: str, value: Any, *, field: str = "value") -> Any:
    spec = CONTROL_CATALOG.get(control)
    if spec is None:
        raise _err("invalid_request", f"unknown sweep control {control!r}", reason="unknown_control", control=control, allowed=sorted(CONTROL_CATALOG))
    kind = spec["type"]
    if kind == "enum":
        if not isinstance(value, str) or value not in spec["values"]:
            raise _err("invalid_request", f"{control} must be one of {spec['values']}", reason="invalid_control_value", control=control)
        return str(value)
    if kind == "bool":
        if not isinstance(value, bool):
            raise _err("invalid_request", f"{control} must be a boolean", reason="invalid_control_value", control=control)
        return bool(value)
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise _err("invalid_request", f"{control} must be an integer", reason="invalid_control_value", control=control)
        if value < int(spec["min"]) or value > int(spec["max"]):
            raise _err("invalid_request", f"{control}={value} outside [{spec['min']}, {spec['max']}]", reason="invalid_control_value", control=control)
        return int(value)
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _err("invalid_request", f"{control} must be a finite number", reason="invalid_control_value", control=control)
        f = float(value)
        if not math.isfinite(f) or f < float(spec["min"]) or f > float(spec["max"]):
            raise _err("invalid_request", f"{control}={value} outside [{spec['min']}, {spec['max']}]", reason="invalid_control_value", control=control)
        return round(f, 6)
    raise _err("invalid_request", f"unsupported control type for {control}", reason="invalid_control")


def _metric_catalog_public() -> dict[str, Any]:
    return copy.deepcopy(METRIC_DEFINITIONS)


def _objectives_validate(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return [
            {"metric": "mean_logprob", "direction": "max"},
            {"metric": "mean_entropy_bits", "direction": "min"},
        ]
    if not isinstance(raw, list) or not (1 <= len(raw) <= MAX_OBJECTIVES):
        raise _err("invalid_request", f"objectives must be a list of 1..{MAX_OBJECTIVES} objectives", reason="invalid_objectives")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise _err("invalid_request", f"objectives[{i}] must be an object", reason="invalid_objectives")
        unknown = set(item.keys()) - {"metric", "direction"}
        if unknown:
            raise _err("invalid_request", f"objectives[{i}] has unknown fields", reason="invalid_objectives")
        metric = item.get("metric")
        direction = item.get("direction")
        if not isinstance(metric, str) or metric not in METRIC_DEFINITIONS:
            raise _err("invalid_request", f"objectives[{i}].metric is unknown", reason="unknown_metric", allowed=sorted(METRIC_DEFINITIONS))
        if direction not in ("max", "min"):
            raise _err("invalid_request", f"objectives[{i}].direction must be max or min", reason="invalid_objectives")
        if metric in seen:
            raise _err("invalid_request", "objectives must name distinct metrics", reason="duplicate_objective", metric=metric)
        seen.add(metric)
        out.append({"metric": metric, "direction": direction})
    return out


def _round_trip_cfg(base_cfg: Mapping[str, Any], overrides: Mapping[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = copy.deepcopy(dict(base_cfg))
    for control, value in overrides.items():
        cfg[control] = value
    cfg["seed"] = int(seed)
    # Resolve the controlled surface for readable results (the full cfg remains
    # the authoritative sampler config used for the trial).
    resolved = {}
    for name, spec in CONTROL_CATALOG.items():
        v = cfg.get(name, DEFAULT_SAMPLER.get(name, spec.get("default")))
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            v = spec.get("default")
        resolved[name] = v
    resolved["seed"] = int(seed)
    return cfg, resolved


# ------------------------------------------------------------- sweep planning
def _control_axis_grid(axes_raw: Any) -> list[dict[str, Any]]:
    if not isinstance(axes_raw, list) or not (1 <= len(axes_raw) <= MAX_AXES):
        raise _err("invalid_request", f"grid sweeps need 1..{MAX_AXES} axes", reason="invalid_axes")
    axes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, ax in enumerate(axes_raw):
        if not isinstance(ax, Mapping):
            raise _err("invalid_request", f"axes[{i}] must be an object", reason="invalid_axes")
        if set(ax.keys()) - {"control", "values"}:
            raise _err("invalid_request", f"axes[{i}] has unsupported fields", reason="invalid_axes")
        control = ax.get("control")
        if not isinstance(control, str) or control not in CONTROL_CATALOG:
            raise _err("invalid_request", f"axes[{i}].control is unknown", reason="unknown_control", allowed=sorted(CONTROL_CATALOG))
        if control in seen:
            raise _err("invalid_request", f"duplicate sweep control {control!r}", reason="duplicate_control", control=control)
        seen.add(control)
        vals_raw = ax.get("values")
        if not isinstance(vals_raw, list) or not (1 <= len(vals_raw) <= MAX_AXIS_VALUES):
            raise _err("invalid_request", f"axes[{i}].values must contain 1..{MAX_AXIS_VALUES} values", reason="invalid_axes")
        vals = [_validate_control_value(control, v, field=f"axes[{i}].values") for v in vals_raw]
        if len({json.dumps(v, sort_keys=True) for v in vals}) != len(vals):
            raise _err("invalid_request", f"axes[{i}].values contains duplicates", reason="duplicate_axis_value", control=control)
        axes.append({"control": control, "values": vals})
    return axes


def _control_axis_random(axes_raw: Any) -> list[dict[str, Any]]:
    if not isinstance(axes_raw, list) or not (1 <= len(axes_raw) <= MAX_AXES):
        raise _err("invalid_request", f"random sweeps need 1..{MAX_AXES} axes", reason="invalid_axes")
    axes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, ax in enumerate(axes_raw):
        if not isinstance(ax, Mapping):
            raise _err("invalid_request", f"axes[{i}] must be an object", reason="invalid_axes")
        if set(ax.keys()) - {"control", "values", "min", "max"}:
            raise _err("invalid_request", f"axes[{i}] has unsupported fields", reason="invalid_axes")
        control = ax.get("control")
        spec = CONTROL_CATALOG.get(control) if isinstance(control, str) else None
        if spec is None:
            raise _err("invalid_request", f"axes[{i}].control is unknown", reason="unknown_control", allowed=sorted(CONTROL_CATALOG))
        if control in seen:
            raise _err("invalid_request", f"duplicate sweep control {control!r}", reason="duplicate_control", control=control)
        seen.add(control)
        if spec["type"] in ("enum", "bool"):
            if "values" not in ax:
                raise _err("invalid_request", f"axes[{i}] for {control} needs a values list", reason="invalid_axes")
            vals_raw = ax.get("values")
            if not isinstance(vals_raw, list) or not (1 <= len(vals_raw) <= MAX_AXIS_VALUES):
                raise _err("invalid_request", f"axes[{i}].values must be a non-empty bounded list", reason="invalid_axes")
            vals = [_validate_control_value(control, v, field=f"axes[{i}].values") for v in vals_raw]
            if len({json.dumps(v, sort_keys=True) for v in vals}) != len(vals):
                raise _err("invalid_request", f"axes[{i}].values contains duplicates", reason="duplicate_axis_value", control=control)
            axes.append({"control": control, "values": vals})
        elif "values" in ax:
            if "min" in ax or "max" in ax:
                raise _err("invalid_request", f"axes[{i}] must choose values or min/max, not both", reason="invalid_axes")
            vals_raw = ax.get("values")
            if not isinstance(vals_raw, list) or not (1 <= len(vals_raw) <= MAX_AXIS_VALUES):
                raise _err("invalid_request", f"axes[{i}].values must be a non-empty bounded list", reason="invalid_axes")
            vals = [_validate_control_value(control, v, field=f"axes[{i}].values") for v in vals_raw]
            if len({json.dumps(v, sort_keys=True) for v in vals}) != len(vals):
                raise _err("invalid_request", f"axes[{i}].values contains duplicates", reason="duplicate_axis_value", control=control)
            axes.append({"control": control, "values": vals})
        else:
            lo, hi = ax.get("min"), ax.get("max")
            if lo is None or hi is None:
                raise _err("invalid_request", f"axes[{i}] needs min and max or a values list", reason="invalid_axes")
            if isinstance(lo, bool) or isinstance(hi, bool):
                raise _err("invalid_request", f"axes[{i}] min/max must be numbers", reason="invalid_control_value", control=control)
            if spec["type"] == "int":
                if not isinstance(lo, int) or not isinstance(hi, int) or lo > hi:
                    raise _err("invalid_request", f"axes[{i}] min/max must be integers with min <= max", reason="invalid_control_value", control=control)
            else:
                if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)) or not math.isfinite(float(lo)) or not math.isfinite(float(hi)) or float(lo) > float(hi):
                    raise _err("invalid_request", f"axes[{i}] min/max must be finite numbers with min <= max", reason="invalid_control_value", control=control)
            _validate_control_value(control, lo, field=f"axes[{i}].min")
            _validate_control_value(control, hi, field=f"axes[{i}].max")
            axes.append({"control": control, "min": lo, "max": hi})
    return axes


def prepare_sweep_plan(spec: Any, *, base_sampler_cfg: Mapping[str, Any], prompt_len: int, limits: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a sweep spec and compute its deterministic unit plan + cost estimate."""
    if not isinstance(spec, Mapping):
        raise _err("invalid_request", "sweep spec must be an object", reason="invalid_sweep")
    allowed = {"mode", "axes", "points", "random_seed", "trials", "seed", "base_seed", "max_new_tokens", "objectives", "max_runs", "limits"}
    unknown = sorted(set(spec.keys()) - allowed)
    if unknown:
        raise _err("invalid_request", f"sweep has unknown field(s): {', '.join(unknown[:4])}", reason="invalid_sweep", unknown=unknown[:8])
    limits_in = dict(limits) if isinstance(limits, Mapping) else {}
    spec_limits = spec.get("limits")
    if spec_limits is not None:
        if not isinstance(spec_limits, Mapping):
            raise _err("invalid_request", "spec.limits must be an object", reason="invalid_limits")
        limits_in.update(dict(spec_limits))

    def limit(name: str, hard: int, default: int) -> int:
        v = limits_in.get(name)
        if v is None:
            return int(default if name != "max_runs" else hard)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise _err("invalid_request", f"limits.{name} must be a positive integer", reason="invalid_limits")
        return min(int(v), int(hard))

    max_points = limit("max_points", DEFAULT_MAX_SWEEP_POINTS, DEFAULT_MAX_SWEEP_POINTS)
    max_trials = limit("max_trials", DEFAULT_MAX_SWEEP_TRIALS, DEFAULT_MAX_SWEEP_TRIALS)
    max_runs = limit("max_runs", DEFAULT_MAX_SWEEP_RUNS, DEFAULT_MAX_SWEEP_RUNS)
    max_new_tokens_cap = limit("max_new_tokens", DEFAULT_MAX_SWEEP_TOKENS, DEFAULT_MAX_SWEEP_TOKENS)
    max_fwd_tokens = limit("max_forward_tokens", DEFAULT_MAX_SWEEP_FORWARD_TOKENS, DEFAULT_MAX_SWEEP_FORWARD_TOKENS)

    mode = spec.get("mode", "grid")
    if mode not in ("grid", "random"):
        raise _err("invalid_request", "mode must be 'grid' or 'random'", reason="invalid_sweep")
    trials = _input_int({"trials": spec.get("trials")}, "trials", 1, min_v=1, max_v=max_trials)
    default_seed = 42 if spec.get("seed") is None else spec.get("seed")
    if default_seed is None and spec.get("base_seed") is not None:
        default_seed = spec.get("base_seed")
    base_seed = _input_int({"seed": default_seed}, "seed", 42, min_v=-(2 ** 31) + 1, max_v=2 ** 31 - 1)
    max_new_tokens = _input_int({"max_new_tokens": spec.get("max_new_tokens")}, "max_new_tokens", 4, min_v=1, max_v=max_new_tokens_cap)
    objectives = _objectives_validate(spec.get("objectives"))
    requested_max_runs = spec.get("max_runs")
    effective_max_runs = max_runs
    if requested_max_runs is not None:
        if isinstance(requested_max_runs, bool) or not isinstance(requested_max_runs, int) or requested_max_runs < 1:
            raise _err("invalid_request", "max_runs must be a positive integer", reason="invalid_limits")
        effective_max_runs = min(int(requested_max_runs), max_runs)
    if prompt_len <= 0:
        raise _err("unsupported_state", "the live context is empty; add tokens before running a sweep", status=409, reason="empty_context")

    points: list[dict[str, Any]] = []
    public_spec: dict[str, Any] = {
        "mode": mode, "trials": trials, "seed": base_seed, "max_new_tokens": max_new_tokens,
        "objectives": objectives, "max_runs": effective_max_runs, "paired_draws": True,
    }
    if mode == "grid":
        axes = _control_axis_grid(spec.get("axes"))
        public_spec["axes"] = copy.deepcopy(axes)
        # preserve axis order; each point carries a stable id and override dict
        def rec(idx: int, current: dict[str, Any]) -> None:
            if len(current) == len(axes):
                overrides = {name: current[name] for name in sorted(current)}
                points.append({"index": len(points), "point_id": f"p{len(points)}", "overrides": overrides})
                return
            ax = axes[idx]
            for v in ax["values"]:
                current[ax["control"]] = v
                rec(idx + 1, current)
            current.pop(ax["control"], None)
        rec(0, {})
    else:
        axes = _control_axis_random(spec.get("axes"))
        public_spec["axes"] = copy.deepcopy(axes)
        n_points = _input_int({"points": spec.get("points")}, "points", 4, min_v=1, max_v=max_points)
        random_seed = _input_int({"random_seed": spec.get("random_seed")}, "random_seed", 42, min_v=-(2 ** 31) + 1, max_v=2 ** 31 - 1)
        public_spec["points"] = n_points
        public_spec["random_seed"] = random_seed
        rng = random.Random(random_seed)
        seen: set[str] = set()
        attempts = 0
        while len(points) < n_points:
            attempts += 1
            if attempts > 20000:
                raise _err("invalid_request", "random sweep cannot draw enough distinct configurations from the supplied ranges/lists", reason="sweep_points_exceed_space", requested=n_points, drawn=len(points))
            overrides: dict[str, Any] = {}
            for ax in axes:
                control = ax["control"]
                spec_c = CONTROL_CATALOG[control]
                if "values" in ax:
                    val = rng.choice(ax["values"])
                elif spec_c["type"] == "int":
                    val = rng.randint(int(ax["min"]), int(ax["max"]))
                else:
                    val = round(rng.uniform(float(ax["min"]), float(ax["max"])), 6)
                    if val < float(ax["min"]):
                        val = float(ax["min"])
                    if val > float(ax["max"]):
                        val = float(ax["max"])
                overrides[control] = _validate_control_value(control, val, field=f"random.{control}")
            key = json.dumps(overrides, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            points.append({"index": len(points), "point_id": f"p{len(points)}", "overrides": {k: overrides[k] for k in sorted(overrides)}})
        public_spec["drawn_transformation"] = "sorted control overrides from seeded Python random.Random(random_seed)"

    if len(points) > max_points:
        raise _err("oversized", f"sweep has {len(points)} points; limit is {max_points}", status=413, reason="sweep_budget_exceeded", points=len(points), max_points=max_points)

    total_units = len(points) * trials
    seeds = [int(base_seed + t) for t in range(trials)]
    # Cost estimate: logical counts and an upper-bound token-forward estimate.
    pending_bound = int(prompt_len)
    estimated_forwards_upper = total_units * (max_new_tokens + 1)
    estimated_forward_tokens = total_units * (pending_bound + max_new_tokens)
    estimate = {
        "points": len(points),
        "trials": trials,
        "total_runs": total_units,
        "prompt_tokens_bound": pending_bound,
        "max_new_tokens": max_new_tokens,
        "estimated_generated_tokens": total_units * max_new_tokens,
        "estimated_forwards_upper_bound": int(estimated_forwards_upper),
        "estimated_forward_tokens_upper_bound": int(estimated_forward_tokens),
        "seeds": list(seeds),
        "paired_draws": True,
        "limits": {
            "max_points": max_points, "max_trials": max_trials, "max_runs": effective_max_runs,
            "max_new_tokens": max_new_tokens_cap, "max_forward_tokens": max_fwd_tokens,
        },
        "labels": {
            "cost": "Derived upper-bound logical cost estimate computed in Python before work starts; wall-clock time is not promised.",
            "budget": "All sweep limits are enforced before the job starts; the plan is rejected without running any trial if any limit is exceeded.",
        },
    }
    violations: list[dict[str, Any]] = []
    if total_units > effective_max_runs:
        violations.append({"kind": "runs", "requested": total_units, "limit": effective_max_runs})
    if len(points) > max_points:
        violations.append({"kind": "points", "requested": len(points), "limit": max_points})
    if trials > max_trials:
        violations.append({"kind": "trials", "requested": trials, "limit": max_trials})
    if estimated_forward_tokens > max_fwd_tokens:
        violations.append({"kind": "forward_tokens", "requested": int(estimated_forward_tokens), "limit": int(max_fwd_tokens)})
    estimate["within_budget"] = not violations
    estimate["violations"] = violations

    # Resolve per-point sampler configs once (authoritative reproduction record).
    for p in points:
        base_resolved, _ = _round_trip_cfg(base_sampler_cfg, {}, base_seed)
        # validate merged values for all overridden controls (already done)
        p["label"] = ", ".join(f"{k}={p['overrides'][k]}" for k in sorted(p["overrides"])) or "baseline controls"

    return {
        "mode": mode,
        "points": points,
        "trials": trials,
        "seeds": seeds,
        "seed": base_seed,
        "max_new_tokens": max_new_tokens,
        "objectives": objectives,
        "public_spec": public_spec,
        "estimate": estimate,
        "violations": violations,
        "total_units": total_units,
        "base_sampler_cfg": copy.deepcopy(dict(base_sampler_cfg)),
        "metric_definitions": _metric_catalog_public(),
        "labels": {
            "sampled": "Generated tokens are sampled by the configured authoritative Python sampler chain on an isolated clone of the captured snapshot with seed = base seed + trial index; greedy controls are labelled accordingly.",
            "authoritative": "Raw logits, log-probabilities and predictive entropies are computed by the Python model; aggregate means/std/CI, distinct counts and Pareto dominance are derived in Python from committed trials.",
            "pairing": "Within one trial index every sweep point uses the same seed (paired draws) and the same captured prompt/context snapshot.",
            "frontier": "The sweep public state keeps staged (planned, not yet committed) units distinct from the committed frontier (completed trials stored in the job).",
        },
        "assumptions": [
            "Only the validated sampler controls in CONTROL_CATALOG are swept; context, interventions, graph, weights, sampler order and other cfg fields stay fixed from the captured live snapshot.",
            "Each committed unit is one (point, trial) run; cancellation keeps committed units and leaves the rest staged so resume executes only staged units.",
            "Confidence intervals use the normal approximation mean ± 1.96 * sample_std / sqrt(n) and are null for n < 2.",
            "EOS stops a trial when ignore_eos is false; the stopping token is included in generated length and log-probability.",
        ],
    }


# ------------------------------------------------------------------ job worker
class _Cancelled(Exception):
    pass


class _SweepJob:
    def __init__(self, job_id: str, plan: dict[str, Any], snapshot: Mapping[str, Any], binding: dict[str, Any], *, command_id: str | None = None, on_unit=None, on_trial_step=None):
        self.id = job_id
        self.plan = plan
        self.snapshot = snapshot
        self.binding = copy.deepcopy(binding)
        self.command_id = command_id
        self.on_unit = on_unit
        self.on_trial_step = on_trial_step
        self.cancel_event = threading.Event()
        self._lock = threading.RLock()
        self.status = "queued"
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.unit_results: dict[int, dict[str, Any]] = {}
        self.result: dict[str, Any] | None = None
        self.error: dict[str, Any] | None = None
        self.resume_count = 0
        self.cancel_requested = False
        self.eval_count = 0
        self.thread: threading.Thread | None = None
        self.total_units = int(plan["total_units"])
        self.max_runs = int(plan["estimate"]["limits"]["max_runs"])
        self.cleanup: dict[str, Any] = {"isolated_clones": 0, "live_session_touched": False}

    def unit_ids(self) -> list[str]:
        return [f"u{ui}" for ui in range(self.total_units)]

    def staged_ids(self) -> list[str]:
        return [f"u{ui}" for ui in range(self.total_units) if ui not in self.unit_results]

    def committed_ids(self) -> list[str]:
        return [f"u{ui}" for ui in sorted(self.unit_results.keys())]

    def progress(self) -> dict[str, Any]:
        committed = len(self.unit_results)
        return {
            "completed_units": committed,
            "committed_units": committed,
            "staged_units": max(0, self.total_units - committed),
            "total_units": self.total_units,
            "fraction": (committed / self.total_units) if self.total_units else 1.0,
            "eval_count": int(self.eval_count),
            "max_runs": int(self.max_runs),
            "partial": committed < self.total_units and self.status in ("cancelled", "failed", "running", "queued"),
        }

    def can_resume(self) -> bool:
        return (
            self.status in ("cancelled", "failed")
            and len(self.unit_results) < self.total_units
            and int(self.eval_count) < int(self.max_runs)
        )

    def snapshot_public(self, *, live_binding: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            staged = self.staged_ids()
            committed = self.committed_ids()
            result = copy.deepcopy(self.result) if self.result is not None else None
            prog = self.progress()
            stale = False
            stale_reasons: list[str] = []
            if isinstance(live_binding, Mapping):
                for key in ("session_revision", "model_revision", "model_fingerprint", "tokenizer_fingerprint", "knobs_fingerprint"):
                    if key in self.binding and key in live_binding and self.binding.get(key) != live_binding.get(key):
                        stale = True
                        stale_reasons.append(key)
            return {
                "schema": SWEEP_SCHEMA,
                "version": SWEEP_VERSION,
                "ok": self.status != "failed" or not self.error,
                "job_id": self.id,
                "status": self.status,
                "binding": copy.deepcopy(self.binding),
                "stale_against_live": bool(stale),
                "stale_reasons": stale_reasons,
                "spec": copy.deepcopy(self.plan["public_spec"]),
                "estimate": copy.deepcopy(self.plan["estimate"]),
                "seeds": list(self.plan["seeds"]),
                "metric_definitions": copy.deepcopy(self.plan["metric_definitions"]),
                "labels": copy.deepcopy(self.plan["labels"]),
                "assumptions": copy.deepcopy(self.plan["assumptions"]),
                "job": {
                    "id": self.id,
                    "state": self.status,
                    "status": self.status,
                    "command_id": self.command_id,
                    "created_at": self.created_at,
                    "updated_at": self.updated_at,
                    "started_at": self.started_at,
                    "finished_at": self.finished_at,
                    "resume_count": self.resume_count,
                    "cancel_requested": bool(self.cancel_requested),
                    "progress": prog,
                    "can_resume": self.can_resume(),
                    "can_cancel": self.status in ("queued", "running"),
                    "error": copy.deepcopy(self.error),
                    "cleanup": copy.deepcopy(self.cleanup),
                },
                "public_state": {
                    "staged": {"units": staged, "count": len(staged), "meaning": "planned units that have not committed a trial result (including cancelled/pending work)"},
                    "committed": {"units": committed, "count": len(committed), "meaning": "completed trial results stored on this job; resume skips these units"},
                },
                "staged_frontier": staged,
                "staged_count": len(staged),
                "committed_frontier": committed,
                "committed_count": len(committed),
                "result": result,
            }


class SweepJobManager:
    def __init__(self, session: Any, model: Any, tok: Any, *, max_jobs: int = DEFAULT_MAX_SWEEP_JOBS):
        self.s = session
        self.m = model
        self.tok = tok
        self.max_jobs = int(max_jobs)
        self._lock = threading.RLock()
        self._jobs: "OrderedDict[str, _SweepJob]" = OrderedDict()
        self._seq = 0

    def start_job(
        self,
        plan: dict[str, Any],
        snapshot: Mapping[str, Any],
        *, binding: dict[str, Any], command_id: str | None = None,
        on_unit=None, on_trial_step=None,
    ) -> _SweepJob:
        with self._lock:
            # one active sweep at a time keeps the CPU/heap budget bounded and cancellation unambiguous
            for j in self._jobs.values():
                if j.status in ("queued", "running"):
                    raise _err("busy", "a sweep job is already running; cancel it or wait for completion", status=409, reason="sweep_job_active", job_id=j.id)
            while len(self._jobs) >= self.max_jobs:
                victim = next((jid for jid, j in self._jobs.items() if j.status in ("completed", "cancelled", "failed")), None)
                if victim is None:
                    raise _err("busy", "too many active sweep jobs", status=409, reason="sweep_job_limit")
                self._jobs.pop(victim, None)
            self._seq += 1
            jid = f"sw-{self._seq:04d}-{secrets.token_hex(4)}"
            job = _SweepJob(jid, plan, snapshot, binding, command_id=command_id, on_unit=on_unit, on_trial_step=on_trial_step)
            self._jobs[jid] = job
            self._launch(job)
            return job

    def _launch(self, job: _SweepJob) -> None:
        job.cancel_event.clear()
        job.cancel_requested = False
        with job._lock:
            job.status = "running"
            job.started_at = job.started_at or time.time()
            job.updated_at = time.time()
            job.finished_at = None
            job.error = None
        t = threading.Thread(target=self._worker, args=(job,), name=f"sweep-{job.id}", daemon=True)
        job.thread = t
        t.start()

    def get(self, job_id: str) -> _SweepJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str, *, wait_timeout: float = 5.0) -> _SweepJob:
        job = self.get(job_id)
        if job is None:
            raise _err("not_found", "unknown sweep job id", status=404, reason="unknown_job")
        with job._lock:
            if job.status in ("queued", "running"):
                job.cancel_requested = True
                job.cancel_event.set()
                job.updated_at = time.time()
        t = job.thread
        if t is not None and t.is_alive():
            t.join(timeout=wait_timeout)
        return job

    def resume(self, job_id: str) -> _SweepJob:
        job = self.get(job_id)
        if job is None:
            raise _err("not_found", "unknown sweep job id", status=404, reason="unknown_job")
        with job._lock:
            if job.status in ("queued", "running"):
                raise _err("invalid_transition", "sweep job is already running", status=409, reason="job_running")
            if job.status == "completed":
                raise _err("invalid_transition", "sweep job is already complete", status=409, reason="job_completed")
            if len(job.unit_results) >= job.total_units:
                raise _err("invalid_transition", "sweep job has no remaining staged units", status=409, reason="sweep_complete")
            if int(job.eval_count) >= int(job.max_runs):
                raise _err("oversized", "sweep job exhausted its run budget and cannot resume", status=413, reason="budget_exhausted")
            job.resume_count += 1
            job.cancel_requested = False
        self._launch(job)
        return job

    def _run_trial(self, job: _SweepJob, point: dict[str, Any], trial_index: int, seed: int) -> dict[str, Any]:
        plan = job.plan
        base_cfg = plan["base_sampler_cfg"]
        cfg, resolved = _round_trip_cfg(base_cfg, point["overrides"], seed)
        clone = H.clone_session_from_snapshot(self.m, self.tok, job.snapshot)
        clone.sampler.cfg = cfg
        clone.sampler.reseed()
        n_tokens = int(plan["max_new_tokens"])
        ignore_eos = bool(cfg.get("ignore_eos", False))
        try:
            eos_id = int(getattr(self.tok, "eos_id", 0) or 0)
        except Exception:
            eos_id = 0
        stop_ids = set() if ignore_eos else {eos_id, 0}
        history = [int(t["id"]) for t in clone.ctx]
        bias_fn = getattr(clone, "logit_bias", None)
        bias = bias_fn() if callable(bias_fn) else {}
        token_rows: list[dict[str, Any]] = []
        chosen_ids: list[int] = []
        stop_reason = "length"
        with torch.no_grad():
            for step in range(n_tokens):
                if job.cancel_event.is_set():
                    raise _Cancelled()
                logits, _processed = clone.process_pending()
                raw = logits.detach().float().reshape(-1).clone()
                logp = torch.log_softmax(raw, dim=-1)
                p = torch.softmax(raw, dim=-1)
                # authoritative model metrics computed before sampler stages
                nz = p[p > 0]
                entropy_nats = float(-(nz * nz.log()).sum().item()) if nz.numel() else 0.0
                entropy_bits = entropy_nats / math.log(2.0)
                tid, _rec = clone.sampler.process(logits, history, bias)
                tid = int(tid)
                chosen_logprob = float(logp[tid].item())
                chosen_prob = float(p[tid].item())
                if not math.isfinite(chosen_logprob):
                    chosen_logprob = -700.0
                token_rows.append({
                    "index": step,
                    "id": tid,
                    "text": self.tok.text(tid),
                    "logprob": chosen_logprob,
                    "prob": chosen_prob,
                    "entropy_bits": entropy_bits,
                })
                chosen_ids.append(tid)
                history.append(tid)
                clone.append_token(tid, "gen")
                if job.on_trial_step is not None:
                    job.on_trial_step(job, step, token_rows)
                if tid in stop_ids:
                    stop_reason = "eos"
                    break
                if job.cancel_event.is_set():
                    raise _Cancelled()
        length = len(chosen_ids)
        seq_lp = float(sum(t["logprob"] for t in token_rows))
        mean_lp = seq_lp / max(1, length)
        mean_ent = float(sum(t["entropy_bits"] for t in token_rows) / max(1, length))
        if seq_lp / max(1, length) > -700.0:
            try:
                ppl = math.exp(-mean_lp)
                if not math.isfinite(ppl) or ppl > 1e308:
                    ppl = 1e308
            except OverflowError:
                ppl = 1e308
        else:
            ppl = 1e308
        distinct1 = (len(set(chosen_ids)) / length) if length else 0.0
        bigrams = list(zip(chosen_ids, chosen_ids[1:]))
        distinct2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 0.0
        metrics = {
            "mean_logprob": float(mean_lp),
            "sequence_logprob": float(seq_lp),
            "mean_entropy_bits": float(mean_ent),
            "perplexity": float(ppl),
            "length": int(length),
            "distinct_1": float(distinct1),
            "distinct_2": float(distinct2),
            "repeat_rate": float(1.0 - distinct1),
        }
        text_out = ""
        try:
            text_out = self.tok.decode(chosen_ids) if chosen_ids else ""
        except Exception:
            text_out = ""
        unit_index = int(point["index"]) * int(plan["trials"]) + int(trial_index)
        run_id = f"{job.id}:p{int(point['index'])}:t{int(trial_index)}"
        link = {
            "run_id": run_id,
            "job_id": job.id,
            "unit_index": unit_index,
            "unit_id": f"u{unit_index}",
            "point_id": point["point_id"],
            "point_index": int(point["index"]),
            "trial_index": int(trial_index),
            "seed": int(seed),
            "hash": f"#sweep={job.id}&point={int(point['index'])}&trial={int(trial_index)}",
            "baseline_binding": {k: job.binding.get(k) for k in ("run_id", "branch", "session_revision", "model_fingerprint")},
        }
        return {
            "unit_index": unit_index,
            "unit_id": f"u{unit_index}",
            "point_id": point["point_id"],
            "point_index": int(point["index"]),
            "trial_index": int(trial_index),
            "seed": int(seed),
            "overrides": copy.deepcopy(point["overrides"]),
            "resolved_controls": resolved,
            "sampler_cfg": copy.deepcopy(cfg),
            "run_id": run_id,
            "run_link": link,
            "status": "committed",
            "complete": True,
            "stop_reason": stop_reason,
            "metrics": metrics,
            "tokens": token_rows,
            "token_ids": chosen_ids,
            "output_text": text_out,
            "labels": {
                "sampled": "tokens chosen by the authoritative sampler chain on an isolated snapshot clone",
                "model_metrics": "logprob, probability and predictive entropy computed in Python from raw model logits",
                "derived_metrics": "mean/std/CI, diversity ratios, perplexity and Pareto dominance derived from committed trial values",
            },
        }

    def _metric_stats(self, vals: list[float], *, integer: bool = False) -> dict[str, Any]:
        n = len(vals)
        if n == 0:
            return {"n": 0, "mean": None, "std": None, "stderr": None, "ci95": None, "min": None, "max": None}
        mean = float(statistics.fmean(vals))
        if n >= 2:
            std = float(statistics.stdev(vals))
            stderr = float(std / math.sqrt(n))
            ci95 = [float(mean - 1.96 * stderr), float(mean + 1.96 * stderr)]
        else:
            std = None
            stderr = None
            ci95 = None
        out = {
            "n": n,
            "mean": mean,
            "std": std,
            "stderr": stderr,
            "ci95": ci95,
            "min": float(min(vals)),
            "max": float(max(vals)),
            "ci_method": "normal_approx_95",
        }
        return out

    def _distribution(self, vals: list[float], *, bins: int = 10) -> dict[str, Any]:
        n = len(vals)
        if n == 0:
            return {"n": 0, "bins": 0, "lo": None, "hi": None, "counts": []}
        lo = float(min(vals))
        hi = float(max(vals))
        if hi - lo <= 1e-15:
            return {"n": n, "bins": 1, "lo": lo, "hi": hi, "counts": [n], "edges": [lo, hi]}
        nb = max(1, min(int(bins), n))
        width = (hi - lo) / nb
        counts = [0] * nb
        for v in vals:
            idx = int((float(v) - lo) / (hi - lo) * nb)
            if idx >= nb:
                idx = nb - 1
            if idx < 0:
                idx = 0
            counts[idx] += 1
        edges = [float(lo + i * width) for i in range(nb)] + [float(hi)]
        return {"n": n, "bins": nb, "lo": lo, "hi": hi, "counts": counts, "edges": edges, "bin_width": width}

    def build_result(self, job: _SweepJob, *, status: str) -> dict[str, Any]:
        plan = job.plan
        committed_units = sorted(job.unit_results.keys())
        trials_list = [copy.deepcopy(job.unit_results[ui]) for ui in committed_units]
        points_out: list[dict[str, Any]] = []
        objectives = plan["objectives"]
        metric_names = list(METRIC_DEFINITIONS.keys())
        for p in plan["points"]:
            pi = int(p["index"])
            rp = sorted([r for r in trials_list if int(r["point_index"]) == pi], key=lambda r: int(r["trial_index"]))
            agg: dict[str, Any] = {}
            for m in metric_names:
                vals = [float(r["metrics"][m]) for r in rp if m in r["metrics"]]
                agg[m] = self._metric_stats(vals, integer=(m == "length"))
            base_cfg, resolved = _round_trip_cfg(plan["base_sampler_cfg"], p["overrides"], plan["seed"])
            points_out.append({
                "point_id": p["point_id"],
                "index": pi,
                "label": p["label"],
                "overrides": copy.deepcopy(p["overrides"]),
                "resolved_controls": resolved,
                "trials_planned": int(plan["trials"]),
                "trials_committed": len(rp),
                "complete": len(rp) == int(plan["trials"]),
                "metrics": agg,
                "trial_links": [r["run_link"] for r in rp],
            })
        # Pareto dominance over committed point aggregates (partial results use committed trials only)
        pareto_members: list[dict[str, Any]] = []
        objective_defs = []
        for ob in objectives:
            metric = ob["metric"]
            objective_defs.append({
                "metric": metric, "direction": ob["direction"],
                "definition": copy.deepcopy(METRIC_DEFINITIONS[metric]),
            })
        usable = [p for p in points_out if p["trials_committed"] > 0]
        def obj_value(p: dict[str, Any], metric: str) -> float:
            v = p["metrics"].get(metric, {}).get("mean")
            return float(v) if v is not None else float("nan")
        dominated: set[int] = set()
        for i, a in enumerate(usable):
            for j, b in enumerate(usable):
                if i == j:
                    continue
                better_or_equal = True
                strictly_better = False
                for ob in objectives:
                    va = obj_value(a, ob["metric"])
                    vb = obj_value(b, ob["metric"])
                    if not (math.isfinite(va) and math.isfinite(vb)):
                        better_or_equal = False
                        break
                    sign = 1.0 if ob["direction"] == "max" else -1.0
                    da = sign * va
                    db = sign * vb
                    if da < db - 1e-12:
                        better_or_equal = False
                        break
                    if da > db + 1e-12:
                        strictly_better = True
                if better_or_equal and strictly_better:
                    dominated.add(int(a["index"]))
                    break
        for p in usable:
            member = {
                "point_id": p["point_id"], "index": p["index"], "label": p["label"], "complete": p["complete"],
                "objectives": {ob["metric"]: p["metrics"].get(ob["metric"], {}).get("mean") for ob in objectives},
                "trial_links": p["trial_links"],
                "pareto": int(p["index"]) not in dominated,
                "dominated": int(p["index"]) in dominated,
            }
            pareto_members.append(member)
        frontier_ids = [m["point_id"] for m in pareto_members if m["pareto"]]
        # distributions over all committed trial values
        distributions: dict[str, Any] = {}
        for m in metric_names:
            vals = [float(r["metrics"][m]) for r in trials_list if m in r["metrics"]]
            distributions[m] = {
                "metric": m,
                "definition": copy.deepcopy(METRIC_DEFINITIONS[m]),
                **self._distribution(vals, bins=10),
            }
        result = {
            "schema": SWEEP_SCHEMA,
            "version": SWEEP_VERSION,
            "ok": True,
            "job_id": job.id,
            "status": status,
            "partial": bool(status != "completed"),
            "complete": bool(status == "completed" and len(committed_units) == job.total_units),
            "binding": copy.deepcopy(job.binding),
            "spec": copy.deepcopy(plan["public_spec"]),
            "estimate": copy.deepcopy(plan["estimate"]),
            "seeds": list(plan["seeds"]),
            "seeds_by_trial": [{"trial_index": i, "seed": s, "paired_across_points": True} for i, s in enumerate(plan["seeds"])],
            "metric_definitions": copy.deepcopy(plan["metric_definitions"]),
            "objectives": objective_defs,
            "points": points_out,
            "trials": trials_list,
            "pareto": {
                "objectives": objective_defs,
                "frontier": frontier_ids,
                "members": pareto_members,
                "method": "non-dominated means over committed trials; ties (within 1e-12) are both non-dominated; directions from objective definitions",
            },
            "distributions": distributions,
            "committed_frontier": [f"u{ui}" for ui in committed_units],
            "staged_frontier": [f"u{ui}" for ui in range(job.total_units) if ui not in job.unit_results],
            "committed_count": len(committed_units),
            "staged_count": int(job.total_units - len(committed_units)),
            "total_units": int(job.total_units),
            "labels": copy.deepcopy(plan["labels"]),
            "assumptions": copy.deepcopy(plan["assumptions"]),
        }
        return result

    def _worker(self, job: _SweepJob) -> None:
        plan = job.plan
        try:
            for point in plan["points"]:
                for trial_index, seed in enumerate(plan["seeds"]):
                    ui = int(point["index"]) * int(plan["trials"]) + int(trial_index)
                    if ui in job.unit_results:
                        continue
                    if job.cancel_event.is_set():
                        raise _Cancelled()
                    if int(job.eval_count) >= int(job.max_runs):
                        raise _err("oversized", "sweep run budget exhausted", status=413, reason="sweep_budget_exceeded")
                    out = self._run_trial(job, point, int(trial_index), int(seed))
                    with job._lock:
                        # no duplicate commits: unit keys are unique and skipped above
                        if ui not in job.unit_results:
                            job.unit_results[ui] = out
                        job.eval_count = len(job.unit_results)
                        job.updated_at = time.time()
                        partial_status = "running"
                        job.result = self.build_result(job, status=partial_status)
                    if job.on_unit is not None:
                        job.on_unit(ui, job.unit_results, job)
                    if job.cancel_event.is_set() and len(job.unit_results) < job.total_units:
                        raise _Cancelled()
            with job._lock:
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.status = "completed"
                job.cleanup["isolated_clones"] = len(job.unit_results)
                job.result = self.build_result(job, status="completed")
        except _Cancelled:
            with job._lock:
                job.status = "cancelled"
                job.cancel_requested = True
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup["isolated_clones"] = len(job.unit_results)
                job.result = self.build_result(job, status="cancelled")
        except NotebookError as exc:
            with job._lock:
                job.status = "failed"
                job.error = {"code": exc.code, "message": exc.message, "details": copy.deepcopy(exc.details)}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup["isolated_clones"] = len(job.unit_results)
                if job.unit_results:
                    job.result = self.build_result(job, status="failed")
        except Exception as exc:
            with job._lock:
                job.status = "failed"
                job.error = {"code": "failed", "message": f"{type(exc).__name__}: {exc}", "details": {"reason": "sweep_failed"}}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                job.cleanup["isolated_clones"] = len(job.unit_results)
                if job.unit_results:
                    job.result = self.build_result(job, status="failed")


# ------------------------------------------------------------------- manager
class NotebookManager:
    """Owns local experiment records, manifests and sweep jobs for one session."""

    def __init__(
        self,
        session: Any,
        model: Any,
        tok: Any,
        *,
        control: Any = None,
        weights: Any = None,
        store_dir: str | Path | None = None,
        max_records: int = DEFAULT_MAX_RECORDS,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
        max_weights_bytes: int = DEFAULT_MAX_WEIGHTS_BYTES,
        sweep_limits: Mapping[str, Any] | None = None,
    ):
        self.s = session
        self.m = model
        self.tok = tok
        self.control = control
        self.weights = weights
        env_dir = os.environ.get("LAB_NOTEBOOK_DIR")
        if store_dir is not None:
            root = Path(store_dir)
        elif env_dir:
            root = Path(env_dir)
        else:
            root = Path(__file__).resolve().parent.parent.parent / "notebook-data"
        self.store_dir = root
        self.records_dir = self.store_dir / "records"
        self.max_records = int(max_records)
        self.max_record_bytes = int(max_record_bytes)
        self.max_manifest_bytes = int(max_manifest_bytes)
        self.max_weights_bytes = int(max_weights_bytes)
        self.sweep_limits = dict(sweep_limits or {})
        self._lock = threading.RLock()
        self.sweeps = SweepJobManager(session, model, tok)

    # --------------------------------------------------------- safe fs helpers
    def _ensure_dirs(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.store_dir, 0o700)
        except Exception:
            pass
        self.records_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.records_dir, 0o700)
        except Exception:
            pass
        # refuse symlinked store roots
        for p in (self.store_dir, self.records_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "notebook store directory must not be a symlink", reason="unsafe_path")

    def _record_path(self, record_id: str) -> Path:
        if not isinstance(record_id, str) or not _ID_RE.match(record_id):
            raise _err("invalid_request", "invalid record id", reason="invalid_record_id")
        return self.records_dir / f"{record_id}.json"

    def _write_atomic(self, record_id: str, payload: Mapping[str, Any]) -> None:
        self._ensure_dirs()
        target = self._record_path(record_id)
        if target.exists() or target.is_symlink():
            raise _err("invalid_request", "record id already exists", reason="record_exists", record_id=record_id)
        data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(data) > self.max_record_bytes:
            raise _err("oversized", f"record is {len(data)} bytes; limit is {self.max_record_bytes}", status=413, reason="record_too_large", bytes=len(data), max_bytes=self.max_record_bytes)
        fd, tmp_name = tempfile.mkstemp(prefix=".record-", suffix=".tmp", dir=str(self.records_dir))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
            try:
                os.chmod(target, 0o600)
            except Exception:
                pass
        except Exception:
            try:
                os.unlink(tmp_name)
            except Exception:
                pass
            raise
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except Exception:
                pass

    def _load_record_file(self, record_id: str) -> dict[str, Any]:
        path = self._record_path(record_id)
        try:
            if path.is_symlink():
                raise _err("unsafe_path", "record file must not be a symlink", reason="unsafe_path")
            if not path.is_file():
                raise _err("not_found", "record not found", status=404, reason="unknown_record", record_id=record_id)
            raw = path.read_text(encoding="utf-8")
        except NotebookError:
            raise
        except Exception:
            raise _err("not_found", "record not found", status=404, reason="unknown_record", record_id=record_id)
        if len(raw.encode("utf-8")) > self.max_record_bytes:
            raise _err("oversized", "stored record is too large", status=413, reason="record_too_large")
        try:
            obj = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception:
            raise _err("corrupt_record", "stored record is not valid JSON", status=409, reason="corrupt_record", record_id=record_id)
        if not isinstance(obj, dict) or obj.get("schema") != EXPERIMENT_SCHEMA or obj.get("version") != EXPERIMENT_VERSION:
            raise _err("corrupt_record", "stored record schema/version is unsupported", status=409, reason="unsupported_version", record_id=record_id)
        return obj

    def _list_record_ids(self) -> list[str]:
        if not self.records_dir.is_dir():
            return []
        if self.records_dir.is_symlink():
            raise _err("unsafe_path", "notebook records directory must not be a symlink", reason="unsafe_path")
        out = []
        try:
            for p in sorted(self.records_dir.iterdir()):
                if p.is_symlink() or not p.is_file() or p.suffix != ".json":
                    continue
                rid = p.stem
                if _ID_RE.match(rid):
                    out.append(rid)
        except Exception:
            return []
        return out

    # --------------------------------------------------------- control helpers
    def _control_ctx(self) -> dict[str, Any]:
        if self.control is not None and hasattr(self.control, "notebook_context"):
            try:
                return copy.deepcopy(self.control.notebook_context())
            except Exception:
                pass
        return {"active": False, "state": None, "control_id": None, "bookmarks": [], "lineage": [], "history": None, "ordered_events": []}

    def _reject_if_control_running(self) -> dict[str, Any]:
        ctx = self._control_ctx()
        if ctx.get("active") and ctx.get("state") in ("running", "pause_requested"):
            raise _err(
                "busy", "live debug control is executing; pause or finish it before saving/running a sweep",
                status=409, reason="control_running", control_state=ctx.get("state"), control_id=ctx.get("control_id"),
            )
        return ctx

    def _live_binding_locked(self) -> dict[str, Any]:
        return {
            "session_revision": int(self.s.revision),
            "compute_revision": int(self.s.compute_revision),
            "model_revision": int(getattr(self.s, "model_revision", 0)),
            "run_id": self.s.run_id,
            "branch": int(self.s.branch) if getattr(self.s, "branch", None) is not None else 0,
            "model_version": int(getattr(self.m, "version", 0)),
            "cache_version": int(getattr(getattr(self.s, "cache", None), "version", 0)),
            "model_fingerprint": H.model_fingerprint(self.m),
            "tokenizer_fingerprint": H.tokenizer_fingerprint(self.tok),
            "knobs_fingerprint": H.knobs_fingerprint(self.m),
        }

    def _ordered_edits_locked(self, interventions: list[dict[str, Any]]) -> dict[str, Any]:
        ivs = []
        ordered: list[dict[str, Any]] = []
        for idx, iv in enumerate(interventions or []):
            if not isinstance(iv, Mapping):
                continue
            safe = copy.deepcopy(dict(iv))
            # never persist arbitrary prompt-like nested text in edit metadata exports
            entry = {
                "order": len(ordered),
                "kind": "intervention",
                "index": idx,
                "id": safe.get("id"),
                "type": safe.get("type"),
                "enabled": bool(safe.get("enabled", True)),
                "layer": safe.get("layer"),
                "heads": safe.get("heads"),
                "token": safe.get("token"),
            }
            ivs.append(safe)
            ordered.append(entry)
        weight_edits: list[dict[str, Any]] = []
        if self.weights is not None and hasattr(self.weights, "workspace_summary"):
            try:
                summary = self.weights.workspace_summary()
                for ent in list(summary.get("entries") or [])[-32:]:
                    if not isinstance(ent, Mapping):
                        continue
                    params = copy.deepcopy(ent.get("params") or {})
                    if isinstance(params, dict):
                        params.pop("probe_text", None)
                        params.pop("text", None)
                    weight_edits.append({
                        "seq": ent.get("seq"),
                        "action": ent.get("action"),
                        "op": ent.get("op"),
                        "params": params,
                        "targets": list(ent.get("targets") or [])[:32],
                        "changed": bool(ent.get("changed", False)),
                    })
            except Exception:
                weight_edits = []
        for w in weight_edits:
            ordered.append({"order": len(ordered), "kind": "weights", "seq": w.get("seq"), "action": w.get("action"), "op": w.get("op"), "targets": w.get("targets")})
        return {
            "interventions": ivs,
            "weights": weight_edits,
            "modified_weights": sorted(getattr(self.m, "modified", set()) or []),
            "ordered": ordered,
        }

    def _lineage_locked(self, control_ctx: Mapping[str, Any] | None = None) -> dict[str, Any]:
        bid = getattr(self.s, "branch", None)
        chain: list[dict[str, Any]] = []
        seen: set[Any] = set()
        branches = getattr(self.s, "branches", {}) or {}
        while bid in branches and bid not in seen:
            seen.add(bid)
            b = branches[bid]
            chain.append({
                "branch": bid,
                "parent": b.get("parent"),
                "fork_at": b.get("fork_at"),
                "created": b.get("created"),
                "token_count": len(b.get("tokens") or []),
            })
            bid = b.get("parent")
        chain.reverse()
        cur = branches.get(getattr(self.s, "branch", None)) or {}
        ctx = control_ctx or {}
        return {
            "run_id": self.s.run_id,
            "branch": int(self.s.branch) if getattr(self.s, "branch", None) is not None else 0,
            "parent_branch": cur.get("parent"),
            "fork_at": cur.get("fork_at"),
            "ancestors": chain,
            "control": {
                "active": bool(ctx.get("active")),
                "control_id": ctx.get("control_id"),
                "state": ctx.get("state"),
                "revision": ctx.get("revision"),
                "cursor": ctx.get("cursor"),
                "run_id": ctx.get("run_id"),
                "branch": ctx.get("branch"),
            },
            "history_lineage": copy.deepcopy(ctx.get("lineage") or []),
        }

    def _graph_public_locked(self) -> dict[str, Any]:
        knobs = copy.deepcopy(dict(getattr(self.m, "knobs", {}) or {}))
        g = knobs.get("graph")
        try:
            plan = self.m.graph_plan(knobs) if hasattr(self.m, "graph_plan") else []
        except Exception:
            plan = []
        plan_pub = []
        for i, p in enumerate(plan or []):
            if isinstance(p, Mapping):
                plan_pub.append({
                    "slot": int(p.get("slot", i)),
                    "slot_id": str(p.get("slot_id") or f"slot-{i}"),
                    "source": int(p.get("source", i)),
                    "occurrence": int(p.get("occurrence", 0)),
                    "bypass": bool(p.get("bypass", False)),
                    "attn_scale": _jnum(p.get("attn_scale")),
                    "mlp_scale": _jnum(p.get("mlp_scale")),
                    "activation": p.get("activation"),
                    "mask": p.get("mask"),
                })
        return {
            "knobs": knobs,
            "knobs_fingerprint": H.knobs_fingerprint(self.m),
            "graph_active": bool(getattr(self.m, "graph_active", lambda: False)()),
            "graph": copy.deepcopy(g) if isinstance(g, Mapping) else None,
            "layer_order": list(knobs.get("layer_order") or []) if isinstance(knobs.get("layer_order"), list) else None,
            "plan": plan_pub,
        }

    def _sampler_public_locked(self, sampler_cfg: Mapping[str, Any] | None = None, *, rng_state_digest: str | None = None) -> dict[str, Any]:
        cfg = copy.deepcopy(dict(sampler_cfg if sampler_cfg is not None else (getattr(self.s.sampler, "cfg", {}) or {})))
        out = {
            "cfg": cfg,
            "seed": cfg.get("seed"),
            "order": list(cfg.get("order") or []),
            "rng_state_digest": rng_state_digest,
        }
        # validate config fields are JSON-safe primitives for later packing
        try:
            json.dumps(out, allow_nan=False)
        except Exception:
            out["cfg"] = {k: v for k, v in cfg.items() if isinstance(v, (str, int, float, bool)) or v is None}
            out["cfg_note"] = "non-JSON sampler fields omitted from metadata"
        return out

    def _weights_public_locked(self, *, include_tensors: bool = False) -> dict[str, Any]:
        modified = sorted(getattr(self.m, "modified", set()) or [])
        out: dict[str, Any] = {
            "external": not include_tensors,
            "included": bool(include_tensors),
            "scope": "modified_weights_only" if include_tensors else "external_current_runtime_model",
            "model_fingerprint": H.model_fingerprint(self.m),
            "modified_names": modified,
            "note": "Model weights are kept external to manifests unless the caller explicitly opts in to export modified weight tensors.",
        }
        if include_tensors:
            packed: dict[str, Any] = {}
            total = 0
            for name in modified:
                t = self.m.W.get(name)
                if not isinstance(t, torch.Tensor):
                    raise _err("unsupported_state", f"modified weight {name!r} is missing from the runtime model", status=409, reason="missing_weights", missing=name)
                pt = pack_tree(t)
                sz = len(json.dumps(pt, separators=(",", ":")).encode("utf-8"))
                total += sz
                if total > self.max_weights_bytes:
                    raise _err("oversized", "exported modified weights exceed the explicit weights export budget", status=413, reason="weights_export_budget_exceeded", max_bytes=self.max_weights_bytes)
                packed[name] = pt
            out["tensors"] = packed
            out["tensor_digest"] = _canon({"names": sorted(packed.keys()), "tensors": packed})
            out["bytes_bound"] = int(total)
        return out

    def _envelope_locked(self) -> dict[str, Any]:
        fps = H.envelope_fingerprints(self.s, self.m, self.tok)
        try:
            cache = self.s.cache
            fps["cache_slots"] = len(cache.meta)
            fps["cache_bytes"] = int(cache.nbytes())
        except Exception:
            pass
        return copy.deepcopy(fps)

    def _output_from_snapshot(self, snap: Mapping[str, Any], n_tokens: int) -> dict[str, Any]:
        clone = H.clone_session_from_snapshot(self.m, self.tok, snap)
        ids: list[int] = []
        stop_reason = "length"
        recs = list(clone.generate(int(n_tokens)))
        for rec in recs:
            if rec.get("type") == "token":
                try:
                    ids.append(int(rec["chosen"]["id"]))
                except Exception:
                    pass
            elif rec.get("type") == "done":
                stop_reason = str(rec.get("reason") or "done")
        tokens = [{"id": int(i), "text": self.tok.text(int(i))} for i in ids]
        try:
            text = self.tok.decode(ids) if ids else ""
        except Exception:
            text = ""
        return {
            "ids": ids,
            "text": text,
            "tokens": tokens,
            "count": len(ids),
            "requested_tokens": int(n_tokens),
            "stop_reason": stop_reason,
            "method": "isolated_snapshot_sampler_replay",
            "labels": {
                "sampled": "Generated by the authoritative sampler chain on an isolated clone restored from the captured snapshot (same sampler cfg and RNG state).",
                "binding": "Reference output is bound to the saved model/tokenizer/knob fingerprints and snapshot.",
            },
        }

    # --------------------------------------------------------- record summaries
    def _camera_from_view_state(self, vs: Mapping[str, Any]) -> dict[str, Any]:
        cams = {}
        saved = {}
        for vk, vv in (vs.get("viewports") or {}).items():
            if isinstance(vv, Mapping):
                if isinstance(vv.get("camera"), Mapping):
                    cams[vk] = copy.deepcopy(vv["camera"])
                if vv.get("savedViews"):
                    saved[vk] = copy.deepcopy(vv.get("savedViews"))
        return {"viewports": cams, "saved_views": saved}

    def _selections_public(self, record: Mapping[str, Any]) -> dict[str, Any]:
        vs = record.get("view_state") or {}
        cells = []
        for c in (vs.get("selected_cells") or [])[:128]:
            if isinstance(c, Mapping):
                cell = {k: copy.deepcopy(v) for k, v in c.items() if str(k).lower() in SLICE_SAFE_KEYS or str(k) in ("viewKey", "primaryId", "selectedIds", "coords", "views")}
                if cell:
                    cells.append(cell)
                else:
                    cells.append(copy.deepcopy(dict(c)))
            elif isinstance(c, (str, int, float, bool)):
                cells.append(c)
        return {
            "viewports": {
                vk: {
                    "selectedIds": list(vv.get("selectedIds") or []),
                    "primaryId": vv.get("primaryId"),
                }
                for vk, vv in (vs.get("viewports") or {}).items()
            },
            "selected_cells": cells,
            "has_selection": bool(cells or any((vv.get("selectedIds") or []) for vv in (vs.get("viewports") or {}).values())),
        }

    def _summary_public(self, record: Mapping[str, Any], *, reopened: dict[str, Any] | None = None) -> dict[str, Any]:
        out = {
            "schema": NOTEBOOK_SCHEMA,
            "version": NOTEBOOK_VERSION,
            "ok": True,
            "id": record["id"],
            "name": record.get("name", ""),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "prompt_redacted": True,
            "prompt_included": False,
            "local_private_snapshot": bool(record.get("snapshot_packed") is not None),
            "reopen_supported": bool(record.get("reopen_supported", record.get("snapshot_packed") is not None)),
            "reopen_reason": record.get("reopen_reason"),
            "output_token_count": len((record.get("output") or {}).get("ids") or []),
            "compatibility": copy.deepcopy(record.get("compatibility")),
            "lineage": copy.deepcopy(record.get("lineage")),
            "bookmarks": copy.deepcopy(record.get("bookmarks") or []),
            "camera": copy.deepcopy(record.get("camera") or {}),
            "selections": self._selections_public(record),
            "metric_definitions": copy.deepcopy(record.get("metric_definitions")),
            "privacy": {
                "local_snapshot": "private_local_store_mode_0600",
                "redacted_export_default": True,
                "note": "List/save responses never include prompt text, prompt token ids, snapshots or output; local record files are private to this machine.",
            },
        }
        if reopened is not None:
            out["reopened"] = reopened
        return out

    # --------------------------------------------------------------- save
    def save_record(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"name", "output_tokens", "view_state"}
        if unknown:
            raise _err("invalid_request", f"unknown save field(s): {', '.join(sorted(unknown)[:4])}", reason="invalid_request")
        name = _input_str(body, "name", default="Experiment", max_len=120)
        if not name:
            name = "Experiment"
        output_tokens = _input_int(body, "output_tokens", 4, min_v=1, max_v=MAX_OUTPUT_TOKENS)
        view_state = _sanitize_view_state(body.get("view_state"))

        with self._lock:
            ctx = self._reject_if_control_running()
            if len(self._list_record_ids()) >= self.max_records:
                raise _err("oversized", f"local experiment record limit reached ({self.max_records})", status=413, reason="record_limit", max_records=self.max_records)
            self._ensure_dirs()
            with self.s.lock:
                if not self.s.ctx:
                    raise _err("unsupported_state", "the live context is empty; nothing to save as a child", status=409, reason="empty_context", state="empty")
                snapshot = H.session_snapshot(self.s)
                fps = self._envelope_locked()
                graph = self._graph_public_locked()
                control_ctx = ctx
                lineage = self._lineage_locked(control_ctx)
                interventions = copy.deepcopy(list(getattr(self.s, "interventions", []) or []))
                edits = self._ordered_edits_locked(interventions)
                sampler_cfg = copy.deepcopy(dict(getattr(self.s.sampler, "cfg", {}) or {}))
                sampler_public = self._sampler_public_locked(sampler_cfg, rng_state_digest=None)
                state_now = {
                    "revision": int(self.s.revision),
                    "compute_revision": int(self.s.compute_revision),
                    "run_id": self.s.run_id,
                    "branch": int(self.s.branch) if self.s.branch is not None else 0,
                    "sequence": self.s.sequence_fingerprint(),
                }
                model_fp = H.model_fingerprint(self.m)
                tok_fp = H.tokenizer_fingerprint(self.tok)
                knobs_fp = H.knobs_fingerprint(self.m)
                modified_weights = sorted(getattr(self.m, "modified", set()) or [])
                compat = {
                    "model_fingerprint": model_fp,
                    "tokenizer_fingerprint": tok_fp,
                    "knobs_fingerprint": knobs_fp,
                    "model_version": int(getattr(self.m, "version", 0)),
                    "tokenizer": {
                        "class": f"{type(self.tok).__module__}.{type(self.tok).__name__}",
                        "size": int(getattr(self.tok, "size", 0) or 0),
                    },
                    "architecture": self.m.architecture() if hasattr(self.m, "architecture") else {},
                    "weights": {
                        "external": True,
                        "included": False,
                        "modified_names": modified_weights,
                        "model_fingerprint": model_fp,
                        "requirement": "runtime_model_fingerprint",
                    },
                }
            # Release the session lock while the isolated replay runs (model is
            # read-only for this operation; compatibility was captured above).
            # Note: keep lock to avoid concurrent weight mutation unless we snapshot weights;
            # snapshot contains K/V and ctx only.  Recompute under lock for exact parity.
            with self.s.lock:
                output = self._output_from_snapshot(snapshot, output_tokens)
                snapshot_packed = pack_tree(snapshot)
                record_id = f"exp-{secrets.token_hex(6)}"
                now = time.time()
                record = {
                    "schema": EXPERIMENT_SCHEMA,
                    "version": EXPERIMENT_VERSION,
                    "id": record_id,
                    "name": name,
                    "created_at": now,
                    "updated_at": now,
                    "privacy": {
                        "local_private_snapshot": True,
                        "prompt_included_locally": True,
                        "redacted_export_default": True,
                    },
                    "prompt_redacted": False,
                    "reopen_supported": True,
                    "reopen_reason": None,
                    "compatibility": compat,
                    "lineage": lineage,
                    "history": {
                        "bookmarks": copy.deepcopy(control_ctx.get("bookmarks") or []),
                        "lineage": copy.deepcopy(control_ctx.get("lineage") or []),
                        "control": copy.deepcopy(lineage.get("control") or {}),
                        "history_summary": copy.deepcopy(control_ctx.get("history")),
                    },
                    "graph": graph,
                    "sampler": sampler_public,
                    "seeds": {"configured_sampler_seed": sampler_cfg.get("seed"), "output_replay_tokens": int(output_tokens)},
                    "edits": edits,
                    "fingerprints": fps,
                    "snapshot_packed": snapshot_packed,
                    "output": output,
                    "view_state": view_state,
                    "camera": self._camera_from_view_state(view_state),
                    "metric_definitions": _metric_catalog_public(),
                    "bookmarks": copy.deepcopy(control_ctx.get("bookmarks") or []),
                    "assets": {
                        "items": [
                            {"id": "model_weights", "kind": "model", "required": True, "included": False, "fingerprint": model_fp, "source": "runtime_model"},
                            {"id": "tokenizer", "kind": "tokenizer", "required": True, "included": False, "fingerprint": tok_fp, "source": "runtime_tokenizer"},
                            {"id": "modified_weights", "kind": "weights", "required": bool(modified_weights), "included": False, "names": modified_weights, "model_fingerprint": model_fp, "source": "runtime_model"},
                        ]
                    },
                }
                record["view_state_digest"] = _canon(view_state)
                record["output_digest"] = _canon(output.get("ids") or [])
                self._write_atomic(record_id, record)
                return self._summary_public(record)

    # --------------------------------------------------------------- list
    def list_records(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for rid in self._list_record_ids():
                try:
                    rec = self._load_record_file(rid)
                except NotebookError:
                    continue
                items.append(self._summary_public(rec))
            items.sort(key=lambda r: float(r.get("created_at") or 0), reverse=True)
            return {
                "schema": NOTEBOOK_SCHEMA,
                "version": NOTEBOOK_VERSION,
                "ok": True,
                "records": items,
                "count": len(items),
                "labels": {
                    "prompt_privacy": "Record listings are redacted: no prompt text, token ids, snapshots or outputs are returned. Local files are private to this machine (mode 0600).",
                    "redaction": "Downloaded manifests are redacted by default and include prompt content only with explicit opt-in.",
                },
            }

    # --------------------------------------------------------- manifest build
    def _redacted_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        vs = record.get("view_state") or {}
        red_vs = _redacted_view_state(vs)
        compat = copy.deepcopy(record.get("compatibility") or {})
        weights = copy.deepcopy(compat.get("weights") or {})
        weights["external"] = True
        weights["included"] = False
        weights.pop("tensors", None)
        compat["weights"] = weights
        sg = copy.deepcopy(record.get("graph") or {})
        sampler = copy.deepcopy(record.get("sampler") or {})
        sampler["rng_state_digest"] = None
        sampler["cfg"] = copy.deepcopy(sampler.get("cfg") or {})
        def strip_keys(obj: Any, depth: int = 0) -> Any:
            if depth > 8:
                return None
            if isinstance(obj, Mapping):
                return {
                    str(k): strip_keys(v, depth + 1)
                    for k, v in obj.items()
                    if str(k).lower() not in _PRIVATE_VALUE_KEYS and str(k).lower() not in _FORBIDDEN_KEYS and str(k).lower() not in _PATH_KEYS
                }
            if isinstance(obj, list):
                return [strip_keys(v, depth + 1) for v in obj[:64]]
            if isinstance(obj, str):
                return obj[:200]
            if isinstance(obj, (int, float, bool)) or obj is None:
                return obj
            return None

        edits = copy.deepcopy(record.get("edits") or {})
        # ordered interventions keep structural fields only; weight params stay config-like
        edits["interventions"] = [
            {k: copy.deepcopy(v) for k, v in iv.items() if k in ("id", "type", "enabled", "layer", "heads", "token", "order")}
            for iv in (edits.get("interventions") or []) if isinstance(iv, Mapping)
        ]
        edits["weights"] = [
            {
                "seq": w.get("seq"), "action": w.get("action"), "op": w.get("op"),
                "params": strip_keys(w.get("params") or {}),
                "targets": list(w.get("targets") or [])[:32],
                "changed": bool(w.get("changed", False)),
            }
            for w in (edits.get("weights") or []) if isinstance(w, Mapping)
        ]
        edits["modified_weights"] = list(edits.get("modified_weights") or [])
        edits["ordered"] = [
            {k: copy.deepcopy(v) for k, v in ent.items() if k in ("order", "kind", "index", "id", "type", "enabled", "layer", "heads", "token", "seq", "action", "op", "targets")}
            for ent in (edits.get("ordered") or []) if isinstance(ent, Mapping)
        ]
        lineage = copy.deepcopy(record.get("lineage") or {})
        ctrl = lineage.get("control") or {}
        # drop active control cursor/revision? structural pointers allowed, no prompt/sequence
        lineage["control"] = {k: copy.deepcopy(v) for k, v in ctrl.items() if k in ("active", "control_id", "state", "revision", "cursor", "run_id", "branch")}
        lineage["ancestors"] = [
            {k: copy.deepcopy(v) for k, v in a.items() if k in ("branch", "parent", "fork_at", "created")}
            for a in (lineage.get("ancestors") or []) if isinstance(a, Mapping)
        ]
        bookmarks = []
        for bm in record.get("bookmarks") or []:
            if not isinstance(bm, Mapping):
                continue
            bookmarks.append({k: copy.deepcopy(bm.get(k)) for k in ("id", "event_index", "label", "operation", "phase", "stage", "created_at", "stale") if k in bm})
        hist = record.get("history") or {}
        history = {
            "bookmarks": bookmarks,
            "lineage": copy.deepcopy(hist.get("lineage") or []),
            "control": copy.deepcopy(hist.get("control") or {}),
            "history_summary": copy.deepcopy(hist.get("history_summary")),
        }
        # safe fingerprint subset: no context/sequence/cache/sampler RNG hashes
        fps_in = record.get("fingerprints") or {}
        fps = {k: copy.deepcopy(fps_in[k]) for k in ("model", "tokenizer", "knobs", "branch", "run_id", "revision", "compute_revision") if k in fps_in}
        assets_items = copy.deepcopy((record.get("assets") or {}).get("items") or [])
        for it in assets_items:
            if isinstance(it, dict) and it.get("id") == "modified_weights" and it.get("included"):
                it["included"] = False
                it.pop("tensors", None)
        return {
            "id": record["id"],
            "name": record.get("name", ""),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "prompt_redacted": True,
            "reopen_supported": False,
            "reopen_reason": "prompt_redacted",
            "compatibility": compat,
            "lineage": lineage,
            "history": history,
            "bookmarks": bookmarks,
            "graph": sg,
            "sampler": sampler,
            "seeds": copy.deepcopy(record.get("seeds") or {}),
            "edits": edits,
            "fingerprints": fps,
            "camera": copy.deepcopy(record.get("camera") or {}),
            "view_state": red_vs,
            "selections": {
                "viewports": {vk: {"selectedIds": list(vv.get("selectedIds") or []), "primaryId": vv.get("primaryId")} for vk, vv in red_vs["viewports"].items()},
                "selected_cells": copy.deepcopy(red_vs["selected_cells"]),
            },
            "metric_definitions": copy.deepcopy(record.get("metric_definitions") or METRIC_DEFINITIONS),
            "assets": {"items": assets_items},
            "privacy": {
                "redacted": True,
                "prompt_included": False,
                "snapshot_included": False,
                "output_included": False,
                "note": "Redacted manifest omits prompt text, prompt token ids/token texts, snapshots, outputs, prompt-derived fingerprints and selected/derived values.",
            },
        }

    def _full_record_export(self, record: Mapping[str, Any], *, include_weights: bool) -> dict[str, Any]:
        rec = copy.deepcopy(dict(record))
        rec["prompt_redacted"] = False
        rec["privacy"] = {
            "redacted": False,
            "prompt_included": True,
            "snapshot_included": True,
            "output_included": True,
            "note": "Full manifest explicitly includes private prompt snapshot and reference output by caller opt-in; share carefully.",
        }
        rec["reopen_supported"] = rec.get("snapshot_packed") is not None
        rec["reopen_reason"] = None if rec["reopen_supported"] else "missing_snapshot"
        weights = copy.deepcopy((rec.get("compatibility") or {}).get("weights") or {})
        modified = list(weights.get("modified_names") or [])
        if include_weights:
            with self._lock:
                w_pub = self._weights_public_locked(include_tensors=True)
            weights.update({
                "external": False,
                "included": True,
                "scope": "modified_weights_only",
                "tensors": copy.deepcopy(w_pub.get("tensors") or {}),
                "tensor_digest": w_pub.get("tensor_digest"),
                "bytes_bound": w_pub.get("bytes_bound"),
            })
            for it in (rec.get("assets") or {}).get("items", []):
                if isinstance(it, dict) and it.get("id") == "modified_weights":
                    it["included"] = True
                    it["tensor_digest"] = weights.get("tensor_digest")
                    it["names"] = modified
                    it.pop("source", None)
        else:
            weights.update({"external": True, "included": False, "scope": "external_current_runtime_model"})
            weights.pop("tensors", None)
            weights.pop("tensor_digest", None)
        rec.setdefault("compatibility", {})["weights"] = weights
        rec.pop("view_state_digest", None)
        rec.pop("output_digest", None)
        return rec

    def _private_prompt_strings(self, record: Mapping[str, Any]) -> list[str]:
        prom: list[str] = []
        snap = record.get("snapshot_packed")
        if isinstance(snap, Mapping):
            try:
                snap_obj = unpack_tree(snap)
            except Exception:
                snap_obj = {}
            ctx = snap_obj.get("ctx") or []
            ids: list[int] = []
            for t in ctx:
                if isinstance(t, Mapping) and isinstance(t.get("id"), int):
                    ids.append(int(t["id"]))
            if ids:
                try:
                    txt = self.tok.decode(ids)
                    if isinstance(txt, str) and len(txt) >= 4:
                        prom.append(txt)
                except Exception:
                    pass
            comp = snap_obj.get("compose") or {}
            if isinstance(comp, Mapping):
                raw = comp.get("raw")
                if isinstance(raw, str) and len(raw) >= 4:
                    prom.append(raw)
                for msg in comp.get("messages") or []:
                    if isinstance(msg, Mapping):
                        c = msg.get("content")
                        if isinstance(c, str) and len(c) >= 4:
                            prom.append(c)
        out = record.get("output") or {}
        if isinstance(out.get("text"), str) and len(out["text"]) >= 4:
            prom.append(out["text"])
        return list(dict.fromkeys(prom))

    def export_manifest(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"record_id", "include_prompt", "include_weights"}
        if unknown:
            raise _err("invalid_request", "unknown export field(s)", reason="invalid_request")
        record_id = body.get("record_id")
        include_prompt = _input_bool(body, "include_prompt", False)
        include_weights = _input_bool(body, "include_weights", False)
        if include_weights and not include_prompt:
            raise _err("invalid_request", "include_weights requires include_prompt opt-in as well", reason="prompt_opt_in_required")
        with self._lock:
            record = self._load_record_file(record_id)
            if include_prompt and not record.get("snapshot_packed"):
                raise _err(
                    "unsupported_state", "this local record has no private child snapshot/prompt (imported redacted); full export is unavailable",
                    status=409, reason="prompt_unavailable", record_id=record_id,
                )
            # Open/manifest can be generated for redacted or full records.
            if include_prompt:
                exported = self._full_record_export(record, include_weights=include_weights)
                redacted = False
            else:
                exported = self._redacted_record(record)
                redacted = True
            manifest = {
                "schema": MANIFEST_SCHEMA,
                "version": MANIFEST_VERSION,
                "kind": "manifest",
                "created_at": time.time(),
                "redacted": redacted,
                "prompt_included": bool(include_prompt),
                "weights_included": bool(include_weights),
                "record": exported,
                "integrity": {
                    "algorithm": "sha256",
                    "record_digest": _canon(exported),
                },
                "labels": {
                    "prompt": "Redacted manifests contain no prompt text, token ids, snapshots, outputs or prompt-derived hashes. Prompt content is included only with explicit opt-in.",
                    "weights": "Weights are external by default; modified weight tensors are included only with explicit include_weights opt-in.",
                    "compatibility": "Import validates schema/version, integrity digest, safety and model/tokenizer/knob/assets compatibility before writing a new local record.",
                },
            }
            if redacted:
                # Fail-closed self check: no known private prompt/output string may
                # appear anywhere in the serialized redacted manifest.
                txt = json.dumps(manifest, ensure_ascii=True, allow_nan=False, sort_keys=True)
                for priv in self._private_prompt_strings(record):
                    if priv and priv in txt:
                        raise _err("redaction_failed", "redacted manifest self-check detected private prompt/output content; export refused", status=500, reason="redaction_self_check_failed")
                for bad_key in ('"snapshot_packed"', '"output"', '"prompt_tokens"', '"prompt_ids"'):
                    if bad_key in txt:
                        raise _err("redaction_failed", f"redacted manifest self-check found private field {bad_key}; export refused", status=500, reason="redaction_self_check_failed")
            json_text = json.dumps(manifest, ensure_ascii=True, allow_nan=False, indent=2)
            if len(json_text.encode("utf-8")) > self.max_manifest_bytes:
                raise _err("oversized", "manifest exceeds the manifest byte budget", status=413, reason="manifest_too_large", max_bytes=self.max_manifest_bytes)
            return {
                "schema": NOTEBOOK_SCHEMA,
                "version": NOTEBOOK_VERSION,
                "ok": True,
                "record_id": record_id,
                "redacted": redacted,
                "prompt_included": bool(include_prompt),
                "weights_included": bool(include_weights),
                "filename": f"{record_id}-{'full' if include_prompt else 'redacted'}-manifest.json",
                "manifest": manifest,
                "json_text": json_text,
            }

    # --------------------------------------------------------------- import
    def _validate_manifest_envelope(self, manifest: Any) -> dict[str, Any]:
        if not isinstance(manifest, Mapping):
            raise _err("malformed_manifest", "manifest must be a JSON object", reason="malformed_manifest")
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise _err("malformed_manifest", "manifest schema is missing or unsupported", reason="unsupported_schema", schema=manifest.get("schema"))
        version = manifest.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise _err("malformed_manifest", "manifest version must be an integer", reason="malformed_version", version=version)
        if version != MANIFEST_VERSION:
            raise _err("unsupported_version", f"manifest version {version} is not supported (expected {MANIFEST_VERSION})", status=409, reason="unsupported_version", version=version, expected=MANIFEST_VERSION)
        allowed_top = {"schema", "version", "kind", "created_at", "redacted", "prompt_included", "weights_included", "record", "integrity", "labels"}
        unknown = sorted(set(manifest.keys()) - allowed_top)
        if unknown:
            raise _err("malformed_manifest", f"manifest has unknown top-level field(s): {', '.join(unknown[:4])}", reason="unknown_field", unknown=unknown[:8])
        if not isinstance(manifest.get("record"), Mapping):
            raise _err("malformed_manifest", "manifest record must be an object", reason="malformed_manifest")
        rec = manifest["record"]
        allowed_rec = {
            "schema", "version", "id", "name", "created_at", "updated_at", "prompt_redacted", "reopen_supported", "reopen_reason",
            "compatibility", "lineage", "history", "bookmarks", "graph", "sampler", "seeds", "edits",
            "fingerprints", "camera", "view_state", "selections", "metric_definitions", "assets", "privacy",
            "snapshot_packed", "output", "view_state_digest", "output_digest",
        }
        unk_rec = sorted(set(rec.keys()) - allowed_rec)
        if unk_rec:
            raise _err("malformed_manifest", f"manifest record has unknown field(s): {', '.join(unk_rec[:4])}", reason="unknown_field", unknown=unk_rec[:8])
        if rec.get("schema") not in (None, EXPERIMENT_SCHEMA):
            raise _err("malformed_manifest", "manifest record schema is unsupported", reason="unsupported_schema")
        if rec.get("version") not in (None, EXPERIMENT_VERSION):
            raise _err("malformed_manifest", "manifest record version is unsupported", reason="unsupported_version")
        redacted = manifest.get("redacted")
        if not isinstance(redacted, bool):
            raise _err("malformed_manifest", "manifest.redacted must be boolean", reason="malformed_manifest")
        if bool(manifest.get("prompt_included")) != (not redacted):
            raise _err("malformed_manifest", "manifest redacted/prompt_included flags disagree", reason="malformed_manifest")
        if not isinstance(manifest.get("integrity"), Mapping) or manifest["integrity"].get("algorithm") != "sha256" or not isinstance(manifest["integrity"].get("record_digest"), str):
            raise _err("malformed_manifest", "manifest integrity block is missing or malformed", reason="missing_integrity")
        # Report a missing required asset before a digest mismatch so callers
        # get the truthful unavailable-asset reason even for an incomplete copy.
        items0 = (rec.get("assets") or {}).get("items") if isinstance(rec.get("assets"), Mapping) else None
        if not isinstance(items0, list):
            raise _err("missing_asset", "manifest assets.items is missing", status=409, reason="asset_missing", asset="assets.items")
        ids0 = {it.get("id") for it in items0 if isinstance(it, Mapping)}
        compat0 = rec.get("compatibility") if isinstance(rec.get("compatibility"), Mapping) else {}
        req0 = {"model_weights", "tokenizer"}
        if (compat0.get("weights") or {}).get("modified_names"):
            req0.add("modified_weights")
        for aid in sorted(req0 - ids0):
            raise _err("missing_asset", f"required asset {aid!r} is missing from the manifest", status=409, reason="asset_missing", asset=aid)
        if _canon(rec) != manifest["integrity"].get("record_digest"):
            raise _err("manifest_integrity_failed", "manifest record does not match its integrity digest", status=409, reason="integrity_mismatch")
        # scan structure for forbidden keys/paths/executable payloads (skip packed blob content)
        skip = {"snapshot_packed", "view_state", "selections", "metric_definitions", "history", "bookmarks", "assets", "graph", "sampler", "edits", "lineage", "compatibility", "fingerprints", "camera"}
        _scan_forbidden({k: v for k, v in manifest.items() if k != "record"}, path="manifest")
        for key in ("compatibility", "lineage", "history", "bookmarks", "graph", "sampler", "seeds", "edits", "fingerprints", "camera", "assets", "selections", "metric_definitions", "privacy"):
            if key in rec:
                _scan_forbidden(rec[key], path=f"manifest.record.{key}")
        if "name" in rec:
            _check_safe_text(rec.get("name"), "manifest.record.name", max_len=160)
        return dict(manifest)

    def _validate_assets(self, rec: Mapping[str, Any], compat: Mapping[str, Any], *, want_full: bool) -> None:
        items = (rec.get("assets") or {}).get("items")
        if not isinstance(items, list):
            raise _err("missing_asset", "manifest assets.items is missing", status=409, reason="asset_missing", asset="assets.items")
        by_id: dict[str, Mapping[str, Any]] = {}
        for it in items:
            if not isinstance(it, Mapping) or not isinstance(it.get("id"), str):
                raise _err("malformed_manifest", "malformed asset entry", reason="malformed_asset")
            if it["id"] in by_id:
                raise _err("malformed_manifest", f"duplicate asset id {it['id']!r}", reason="malformed_asset")
            by_id[it["id"]] = it
        modified_names = list((compat.get("weights") or {}).get("modified_names") or [])
        required = {"model_weights", "tokenizer"}
        if modified_names:
            required.add("modified_weights")
        for aid in required:
            if aid not in by_id:
                raise _err("missing_asset", f"required asset {aid!r} is missing from the manifest", status=409, reason="asset_missing", asset=aid)
        allowed_ids = {"model_weights", "tokenizer", "modified_weights"}
        for aid, it in by_id.items():
            if aid not in allowed_ids:
                raise _err("missing_asset", f"asset {aid!r} is not supported by this runtime", status=409, reason="unsupported_asset", asset=aid)
            if not bool(it.get("required", True)):
                continue
            if aid == "model_weights":
                if it.get("included"):
                    raise _err("invalid_manifest", "inline full model weights are not supported; keep model weights external by fingerprint", reason="unsupported_inline_asset", asset=aid)
                if it.get("fingerprint") != compat.get("model_fingerprint"):
                    raise _err("manifest_integrity_failed", "model asset fingerprint disagrees with compatibility block", reason="asset_fingerprint_mismatch", asset=aid)
            elif aid == "tokenizer":
                if it.get("included"):
                    raise _err("invalid_manifest", "inline tokenizer assets are not supported; keep tokenizer external by fingerprint", reason="unsupported_inline_asset", asset=aid)
                if it.get("fingerprint") != compat.get("tokenizer_fingerprint"):
                    raise _err("manifest_integrity_failed", "tokenizer asset fingerprint disagrees with compatibility block", reason="asset_fingerprint_mismatch", asset=aid)
            elif aid == "modified_weights":
                weights = compat.get("weights") or {}
                if bool(it.get("included")) != bool(weights.get("included")):
                    raise _err("manifest_integrity_failed", "modified_weights asset inclusion disagrees with compatibility.weights", reason="asset_inclusion_mismatch", asset=aid)
                if weights.get("included"):
                    tensors = weights.get("tensors")
                    if not isinstance(tensors, Mapping):
                        raise _err("missing_asset", "manifest declares included modified weights but tensors are missing", status=409, reason="asset_missing", asset=aid)
                    want_digest = weights.get("tensor_digest")
                    got_digest = _canon({"names": sorted(tensors.keys()), "tensors": tensors})
                    if not isinstance(want_digest, str) or want_digest != got_digest:
                        raise _err("manifest_integrity_failed", "included modified weight tensors failed digest verification", status=409, reason="asset_digest_mismatch", asset=aid)
                    names = sorted(tensors.keys())
                    if names != sorted(modified_names):
                        raise _err("manifest_integrity_failed", "included modified weight names disagree with compatibility.weights.modified_names", reason="asset_names_mismatch", asset=aid)
                    for nm in names:
                        if nm not in getattr(self.m, "W", {}):
                            raise _err("missing_asset", f"included weight tensor {nm!r} cannot be decoded", status=409, reason="unsupported_weight_asset", asset=nm)
                        t = unpack_tree(tensors[nm])
                        if not isinstance(t, torch.Tensor):
                            raise _err("malformed_manifest", "included weight asset is not a tensor", reason="malformed_asset", asset=nm)
                else:
                    # external weights live in the runtime model; compatibility below verifies the fingerprint
                    if not modified_names:
                        pass
        # model/tokenizer/knob compatibility against the running runtime
        cur_model = H.model_fingerprint(self.m)
        cur_tok = H.tokenizer_fingerprint(self.tok)
        cur_knobs = H.knobs_fingerprint(self.m)
        if compat.get("model_fingerprint") != cur_model:
            raise _err(
                "incompatible_model", "manifest model weight fingerprint does not match the running model (weights are external; required asset unavailable)",
                status=409, reason="model_fingerprint_changed",
                manifest_model=compat.get("model_fingerprint"), current_model=cur_model,
                asset="model_weights",
            )
        if compat.get("tokenizer_fingerprint") != cur_tok:
            raise _err(
                "incompatible_tokenizer", "manifest tokenizer fingerprint does not match the running tokenizer",
                status=409, reason="tokenizer_fingerprint_changed",
                manifest_tokenizer=compat.get("tokenizer_fingerprint"), current_tokenizer=cur_tok,
                asset="tokenizer",
            )
        if compat.get("knobs_fingerprint") != cur_knobs:
            raise _err(
                "incompatible_knobs", "manifest graph/knob fingerprint does not match the running model; restore the recorded knobs before import",
                status=409, reason="knobs_changed",
                manifest_knobs=compat.get("knobs_fingerprint"), current_knobs=cur_knobs,
            )

    def import_manifest(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"manifest", "name"}
        if unknown:
            raise _err("invalid_request", "unknown import field(s)", reason="invalid_request")
        manifest = body.get("manifest")
        if not isinstance(manifest, Mapping):
            raise _err("malformed_manifest", "import requires a manifest object", reason="malformed_manifest")
        raw_txt = json.dumps(manifest, allow_nan=False)
        if len(raw_txt.encode("utf-8")) > self.max_manifest_bytes:
            raise _err("oversized", "manifest exceeds the manifest byte budget", status=413, reason="manifest_too_large", max_bytes=self.max_manifest_bytes)
        manifested = self._validate_manifest_envelope(manifest)
        rec = manifested["record"]
        redacted = bool(manifested.get("redacted"))
        compat = rec.get("compatibility")
        if not isinstance(compat, Mapping):
            raise _err("malformed_manifest", "manifest compatibility block is missing", reason="missing_compatibility")
        for key in ("model_fingerprint", "tokenizer_fingerprint", "knobs_fingerprint"):
            if not isinstance(compat.get(key), str) or not compat.get(key):
                raise _err("malformed_manifest", f"manifest compatibility.{key} is missing", reason="missing_compatibility")
        # validate view state strictly through the same sanitizer (no huge/malformed payloads)
        vs_raw = rec.get("view_state")
        if not isinstance(vs_raw, Mapping):
            raise _err("malformed_manifest", "manifest record.view_state must be an object", reason="invalid_view_state")
        vs = _sanitize_view_state(vs_raw)
        # Full vs redacted consistency
        if redacted:
            if manifest.get("prompt_included") or manifest.get("weights_included"):
                raise _err("malformed_manifest", "redacted manifest cannot declare prompt/weights inclusion", reason="malformed_manifest")
            if rec.get("snapshot_packed") is not None or rec.get("output") is not None:
                raise _err("malformed_manifest", "redacted manifest must not carry snapshot or output", reason="malformed_manifest")
        else:
            if not manifest.get("prompt_included"):
                raise _err("malformed_manifest", "full manifest must declare prompt_included", reason="malformed_manifest")
            if "snapshot_packed" not in rec or rec.get("snapshot_packed") is None:
                raise _err("missing_asset", "full manifest is missing the child snapshot asset", status=409, reason="asset_missing", asset="snapshot")
            if not isinstance(rec.get("output"), Mapping):
                raise _err("malformed_manifest", "full manifest is missing reference output", reason="malformed_manifest")
        # verify assets + compatibility BEFORE decoding snapshots or writing anything
        self._validate_assets(rec, compat, want_full=not redacted)
        # verify optional included weights decode/digest
        weights = compat.get("weights") or {}
        if weights.get("included"):
            if not manifest.get("weights_included"):
                raise _err("malformed_manifest", "manifest weights inclusion flags disagree", reason="malformed_manifest")
            for nm, packed in (weights.get("tensors") or {}).items():
                t = unpack_tree(packed)
                if not isinstance(t, torch.Tensor) or nm not in getattr(self.m, "W", {}):
                    raise _err("malformed_manifest", "malformed included weight tensor", reason="malformed_asset", asset=nm)
                rt = self.m.W[nm]
                if tuple(t.shape) != tuple(rt.shape):
                    raise _err("manifest_integrity_failed", f"included weight {nm!r} shape does not match runtime model", status=409, reason="asset_shape_mismatch", asset=nm)
        # verify edits/interventions/fingerprints shapes
        for key in ("lineage", "graph", "sampler", "seeds", "edits", "fingerprints", "assets", "metric_definitions"):
            if not isinstance(rec.get(key), (Mapping, list)):
                raise _err("malformed_manifest", f"manifest record.{key} is malformed", reason="malformed_manifest")
        # decode + verify snapshot for full manifests; validate envelope/fingerprints before any write
        snapshot = None
        output_replay = None
        if not redacted:
            snapshot = unpack_tree(rec.get("snapshot_packed"))
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("ctx"), list) or not snapshot["ctx"]:
                raise _err("malformed_manifest", "manifest snapshot is malformed or empty", reason="malformed_snapshot")
            fps = rec.get("fingerprints") if isinstance(rec.get("fingerprints"), Mapping) else {}
            try:
                H.validate_envelope(
                    {
                        "model": compat.get("model_fingerprint"),
                        "tokenizer": compat.get("tokenizer_fingerprint"),
                        "knobs": compat.get("knobs_fingerprint"),
                    },
                    H.model_weight_names(self.m),
                    self.m, self.tok,
                )
            except H.ReplayError as exc:
                raise _err("missing_asset" if exc.code == "missing_weights" else "incompatible_model", exc.message, status=409, **exc.details)
            # validate snapshot structural fields and replay reference output in isolated clone
            try:
                clone = H.clone_session_from_snapshot(self.m, self.tok, snapshot)
                out_spec = rec.get("output") or {}
                want_ids = out_spec.get("ids")
                n_tok = len(want_ids) if isinstance(want_ids, list) and want_ids else int(out_spec.get("requested_tokens") or 0) or 1
                if n_tok < 1 or n_tok > MAX_OUTPUT_TOKENS:
                    raise ValueError("bad output token count")
                actual = self._output_from_snapshot(snapshot, int(n_tok))
                if not isinstance(want_ids, list) or [int(x) for x in actual["ids"]] != [int(x) for x in want_ids]:
                    raise _err("malformed_manifest", "manifest reference output does not match isolated replay of its snapshot", status=409, reason="output_reference_mismatch")
                output_replay = actual
            except NotebookError:
                raise
            except Exception as exc:
                raise _err("malformed_manifest", f"manifest snapshot failed validation: {type(exc).__name__}: {exc}", reason="malformed_snapshot")
        else:
            # redacted import: must not pretend reopen is possible
            pass
        # All validation passed.  Create one new local record atomically.
        new_id = f"exp-{secrets.token_hex(6)}"
        now = time.time()
        name = _input_str(body, "name", default=str(rec.get("name") or "Imported experiment"), max_len=120) or "Imported experiment"
        if redacted:
            new_rec = copy.deepcopy(dict(rec))
            new_rec["id"] = new_id
            new_rec["name"] = name
            new_rec["created_at"] = now
            new_rec["updated_at"] = now
            new_rec["prompt_redacted"] = True
            new_rec["reopen_supported"] = False
            new_rec["reopen_reason"] = "prompt_redacted"
            new_rec["snapshot_packed"] = None
            new_rec["output"] = None
            new_rec["view_state"] = vs
            new_rec["view_state_digest"] = _canon(vs)
            new_rec["imported"] = {"source_record_id": rec.get("id"), "imported_at": now, "redacted": True}
        else:
            new_rec = copy.deepcopy(dict(rec))
            new_rec["id"] = new_id
            new_rec["name"] = name
            new_rec["created_at"] = now
            new_rec["updated_at"] = now
            new_rec["prompt_redacted"] = False
            new_rec["reopen_supported"] = True
            new_rec["reopen_reason"] = None
            new_rec["snapshot_packed"] = rec.get("snapshot_packed")
            new_rec["output"] = copy.deepcopy(rec.get("output")) if output_replay is None else output_replay
            new_rec["view_state"] = vs
            new_rec["view_state_digest"] = _canon(vs)
            new_rec["output_digest"] = _canon((new_rec.get("output") or {}).get("ids") or [])
            new_rec["imported"] = {"source_record_id": rec.get("id"), "imported_at": now, "redacted": False}
        # Keep local record schema fields consistent
        new_rec["schema"] = EXPERIMENT_SCHEMA
        new_rec["version"] = EXPERIMENT_VERSION
        new_rec["privacy"] = {
            "local_private_snapshot": not redacted,
            "prompt_included_locally": not redacted,
            "redacted_export_default": True,
        }
        with self._lock:
            count = len(self._list_record_ids())
            if count >= self.max_records:
                raise _err("oversized", f"local experiment record limit reached ({self.max_records})", status=413, reason="record_limit", max_records=self.max_records)
            self._write_atomic(new_id, new_rec)
            return {
                "schema": NOTEBOOK_SCHEMA,
                "version": NOTEBOOK_VERSION,
                "ok": True,
                "imported": True,
                "record": self._summary_public(new_rec),
                "verified": {
                    "schema_version": True,
                    "integrity": True,
                    "safety": True,
                    "compatibility": True,
                    "assets": True,
                    "redacted": redacted,
                    "reopen_supported": bool(new_rec.get("reopen_supported")),
                    "reopen_reason": new_rec.get("reopen_reason"),
                },
            }

    # --------------------------------------------------------------- reopen
    def reopen_record(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"record_id", "include_prompt"}
        if unknown:
            raise _err("invalid_request", "unknown reopen field(s)", reason="invalid_request")
        record_id = body.get("record_id")
        include_prompt = _input_bool(body, "include_prompt", False)
        with self._lock:
            record = self._load_record_file(record_id)
            if not record.get("snapshot_packed"):
                raise _err(
                    "unsupported_state", "this record was imported redacted and has no local child snapshot; reopen is unavailable",
                    status=409, reason="prompt_redacted", record_id=record_id, reopen_supported=False,
                )
            compat = record.get("compatibility") or {}
            cur_model = H.model_fingerprint(self.m)
            cur_tok = H.tokenizer_fingerprint(self.tok)
            cur_knobs = H.knobs_fingerprint(self.m)
            if compat.get("model_fingerprint") != cur_model:
                raise _err("incompatible_model", "saved child is bound to a different model weight fingerprint", status=409, reason="model_fingerprint_changed", saved=compat.get("model_fingerprint"), current=cur_model)
            if compat.get("tokenizer_fingerprint") != cur_tok:
                raise _err("incompatible_tokenizer", "saved child is bound to a different tokenizer fingerprint", status=409, reason="tokenizer_fingerprint_changed", saved=compat.get("tokenizer_fingerprint"), current=cur_tok)
            if compat.get("knobs_fingerprint") != cur_knobs:
                raise _err("incompatible_knobs", "saved child is bound to different model knobs/graph; restore them before reopening", status=409, reason="knobs_changed", saved=compat.get("knobs_fingerprint"), current=cur_knobs)
            try:
                snapshot = unpack_tree(record.get("snapshot_packed"))
            except NotebookError:
                raise
            except Exception:
                raise _err("corrupt_record", "stored snapshot could not be decoded", status=409, reason="corrupt_snapshot")
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("ctx"), list) or not snapshot["ctx"]:
                raise _err("corrupt_record", "stored snapshot is malformed or empty", status=409, reason="corrupt_snapshot")
            try:
                H.validate_envelope(
                    {
                        "model": compat.get("model_fingerprint"),
                        "tokenizer": compat.get("tokenizer_fingerprint"),
                        "knobs": compat.get("knobs_fingerprint"),
                    },
                    H.model_weight_names(self.m), self.m, self.tok,
                )
            except H.ReplayError as exc:
                raise _err("missing_asset" if exc.code == "missing_weights" else "incompatible_model", exc.message, status=409, **exc.details)
            out_saved = record.get("output") or {}
            want_ids = [int(x) for x in (out_saved.get("ids") or [])]
            n_tok = len(want_ids) if want_ids else int(out_saved.get("requested_tokens") or 1)
            actual = self._output_from_snapshot(snapshot, max(1, min(MAX_OUTPUT_TOKENS, int(n_tok))))
            out_match = [int(x) for x in actual["ids"]] == want_ids
            vs = record.get("view_state") or {}
            vs_match = _canon(vs) == record.get("view_state_digest", _canon(vs))
            # reopen never mutates the live session; restored child is isolated
            reopened = {
                "record_id": record_id,
                "name": record.get("name", ""),
                "prompt_redacted": not include_prompt,
                "include_prompt": bool(include_prompt),
                "supported": True,
                "matches": bool(out_match and vs_match),
                "parity": {
                    "output_match": bool(out_match),
                    "selected_cells_match": bool(vs_match),
                    "expected_ids": want_ids,
                    "actual_ids": [int(x) for x in actual["ids"]],
                    "expected_output_text": out_saved.get("text", ""),
                    "actual_output_text": actual.get("text", ""),
                    "view_state_digest": record.get("view_state_digest"),
                },
                "output": actual,
                "selected_cells": copy.deepcopy(vs.get("selected_cells") or []),
                "view_state": copy.deepcopy(vs),
                "camera": copy.deepcopy(record.get("camera") or {}),
                "selections": self._selections_public(record),
                "lineage": copy.deepcopy(record.get("lineage") or {}),
                "bookmarks": copy.deepcopy(record.get("bookmarks") or []),
                "compatibility": copy.deepcopy(compat),
                "read_only": True,
                "labels": {
                    "replay": "Output was recomputed in Python on an isolated clone restored from the saved snapshot (same model/tokenizer/knobs and sampler RNG state); the live session was not mutated.",
                    "parity": "output_match compares exact token ids; selected_cells_match verifies the stored 23 viewport/selection state digest.",
                    "prompt": "Prompt text/token ids are omitted from reopen responses even on success unless include_prompt is explicitly true.",
                },
            }
            if include_prompt:
                # Explicit opt-in only: expose restored prompt tokens/text.
                try:
                    ids = [int(t["id"]) for t in snapshot.get("ctx", []) if isinstance(t, Mapping) and isinstance(t.get("id"), int)]
                    reopened["prompt"] = {
                        "ids": ids,
                        "text": self.tok.decode(ids) if ids else "",
                        "tokens": [{"id": i, "text": self.tok.text(i)} for i in ids],
                    }
                except Exception:
                    reopened["prompt"] = {"ids": [], "text": "", "tokens": []}
            else:
                reopened["prompt"] = {"redacted": True, "included": False}
            return {
                "schema": NOTEBOOK_SCHEMA,
                "version": NOTEBOOK_VERSION,
                "ok": True,
                "record": self._summary_public(record),
                "reopened": reopened,
            }

    def delete_record(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        record_id = body.get("record_id")
        with self._lock:
            path = self._record_path(record_id)
            if path.is_symlink():
                raise _err("unsafe_path", "record file must not be a symlink", reason="unsafe_path")
            if not path.is_file():
                raise _err("not_found", "record not found", status=404, reason="unknown_record", record_id=record_id)
            path.unlink()
            return {"schema": NOTEBOOK_SCHEMA, "version": NOTEBOOK_VERSION, "ok": True, "deleted": True, "record_id": record_id}

    # --------------------------------------------------------------- sweeps
    def _sweep_snapshot_locked(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        binding = self._live_binding_locked()
        snapshot = H.session_snapshot(self.s)
        base_cfg = copy.deepcopy(dict(getattr(self.s.sampler, "cfg", {}) or DEFAULT_SAMPLER))
        prompt_len = len(self.s.ctx)
        return snapshot, binding, base_cfg, {"prompt_tokens": prompt_len}

    def sweep_preview(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"spec", "limits"}
        if unknown:
            raise _err("invalid_request", "unknown preview field(s)", reason="invalid_request")
        spec = body.get("spec", {})
        limits = body.get("limits")
        if limits is not None and not isinstance(limits, Mapping):
            raise _err("invalid_request", "limits must be an object", reason="invalid_limits")
        with self.s.lock:
            self._reject_if_control_running()
            if not self.s.ctx:
                raise _err("unsupported_state", "the live context is empty; add tokens before previewing a sweep", status=409, reason="empty_context")
            binding = self._live_binding_locked()
            base_cfg = copy.deepcopy(dict(getattr(self.s.sampler, "cfg", {}) or DEFAULT_SAMPLER))
            prompt_len = len(self.s.ctx)
        merged_limits = dict(self.sweep_limits)
        if isinstance(limits, Mapping):
            merged_limits.update(dict(limits))
        try:
            plan = prepare_sweep_plan(spec, base_sampler_cfg=base_cfg, prompt_len=prompt_len, limits=merged_limits)
        except NotebookError as exc:
            if exc.code == "oversized" and exc.details.get("reason") == "sweep_budget_exceeded":
                return {
                    "schema": SWEEP_SCHEMA, "version": SWEEP_VERSION, "ok": False,
                    "feasible": False, "error": {"code": exc.code, "message": exc.message, "details": copy.deepcopy(exc.details)},
                    "labels": {"budget": "Derived cost estimate; the plan exceeds resource limits and would be rejected before any run starts."},
                }
            raise
        return {
            "schema": SWEEP_SCHEMA,
            "version": SWEEP_VERSION,
            "ok": bool(plan["estimate"].get("within_budget")),
            "feasible": bool(plan["estimate"].get("within_budget")),
            "binding": copy.deepcopy(binding),
            "spec": copy.deepcopy(plan["public_spec"]),
            "points": copy.deepcopy(plan["points"]),
            "estimate": copy.deepcopy(plan["estimate"]),
            "seeds": list(plan["seeds"]),
            "metric_definitions": copy.deepcopy(plan["metric_definitions"]),
            "labels": copy.deepcopy(plan["labels"]),
            "assumptions": copy.deepcopy(plan["assumptions"]),
        }

    def sweep_start(self, body: Any, *, on_unit=None, on_trial_step=None) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        unknown = set(body.keys()) - {"spec", "limits", "command_id"}
        if unknown:
            raise _err("invalid_request", "unknown sweep field(s)", reason="invalid_request")
        command_id = body.get("command_id")
        if command_id is not None and (not isinstance(command_id, str) or len(command_id) > 128):
            raise _err("invalid_request", "command_id must be a short string", reason="invalid_command_id")
        spec = body.get("spec", {})
        limits = body.get("limits")
        if limits is not None and not isinstance(limits, Mapping):
            raise _err("invalid_request", "limits must be an object", reason="invalid_limits")
        with self.s.lock:
            self._reject_if_control_running()
            if not self.s.ctx:
                raise _err("unsupported_state", "the live context is empty; add tokens before starting a sweep", status=409, reason="empty_context")
            snapshot, binding, base_cfg, meta = self._sweep_snapshot_locked()
            prompt_len = int(meta["prompt_tokens"])
        merged_limits = dict(self.sweep_limits)
        if isinstance(limits, Mapping):
            merged_limits.update(dict(limits))
        plan = prepare_sweep_plan(spec, base_sampler_cfg=base_cfg, prompt_len=prompt_len, limits=merged_limits)
        violations = plan.get("violations") or []
        if violations:
            raise _err(
                "oversized", "sweep plan exceeds the enforced resource limits; no trial was run", status=413,
                reason="sweep_budget_exceeded", violations=violations, estimate=plan["estimate"],
            )
        binding["framing"] = "sweep runs on isolated clones of this captured snapshot; live session context/cache/RNG are not mutated"
        job = self.sweeps.start_job(plan, snapshot, binding=binding, command_id=command_id, on_unit=on_unit, on_trial_step=on_trial_step)
        return job.snapshot_public(live_binding=self._live_binding_locked())

    def _sweep_job(self, body: Mapping[str, Any], *, action: str) -> _SweepJob:
        job_id = body.get("job_id")
        if not isinstance(job_id, str) or not _SWEEP_ID_RE.match(job_id):
            raise _err("invalid_request", "invalid sweep job id", reason="invalid_job_id")
        job = self.sweeps.get(job_id)
        if job is None:
            raise _err("not_found", "unknown sweep job id", status=404, reason="unknown_job", job_id=job_id)
        return job

    def sweep_status(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        if set(body.keys()) - {"job_id"}:
            raise _err("invalid_request", "unknown status field(s)", reason="invalid_request")
        with self.s.lock:
            live_binding = self._live_binding_locked()
        job = self._sweep_job(body, action="status")
        return job.snapshot_public(live_binding=live_binding)

    def sweep_cancel(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        if set(body.keys()) - {"job_id"}:
            raise _err("invalid_request", "unknown cancel field(s)", reason="invalid_request")
        job = self._sweep_job(body, action="cancel")
        job = self.sweeps.cancel(job.id)
        with self.s.lock:
            live_binding = self._live_binding_locked()
        return job.snapshot_public(live_binding=live_binding)

    def sweep_resume(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        if set(body.keys()) - {"job_id"}:
            raise _err("invalid_request", "unknown resume field(s)", reason="invalid_request")
        job = self._sweep_job(body, action="resume")
        job = self.sweeps.resume(job.id)
        with self.s.lock:
            live_binding = self._live_binding_locked()
        return job.snapshot_public(live_binding=live_binding)

    def sweep_results(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be an object", reason="invalid_request")
        if set(body.keys()) - {"job_id", "format"}:
            raise _err("invalid_request", "unknown results field(s)", reason="invalid_request")
        fmt = body.get("format", "json")
        if fmt not in ("json", "csv"):
            raise _err("invalid_request", "format must be json or csv", reason="invalid_format")
        job = self._sweep_job(body, action="results")
        snap = job.snapshot_public()
        result = snap.get("result") or {}
        if fmt == "json":
            payload = {
                "schema": SWEEP_SCHEMA,
                "version": SWEEP_VERSION,
                "kind": "sweep-results-json",
                "job_id": job.id,
                "status": snap.get("status"),
                "binding": snap.get("binding"),
                "spec": snap.get("spec"),
                "estimate": snap.get("estimate"),
                "result": result,
                "staged_frontier": snap.get("staged_frontier"),
                "committed_frontier": snap.get("committed_frontier"),
                "labels": snap.get("labels"),
            }
            content = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2)
            return {
                "schema": SWEEP_SCHEMA, "version": SWEEP_VERSION, "ok": True, "job_id": job.id,
                "format": "json", "filename": f"sweep-{job.id}.json", "mime": "application/json",
                "content": content, "row_count": len(result.get("trials") or []),
            }
        # CSV: one row per committed trial, deterministic columns, formula-injection safe text cells
        trials = result.get("trials") or []
        metric_names = list(METRIC_DEFINITIONS.keys())
        cols = [
            "job_id", "status", "partial", "run_id", "unit_index", "point_id", "point_index",
            "trial_index", "seed", "seed_pairing", "overrides", "complete", "stop_reason",
        ] + metric_names + ["output_text", "run_hash", "bound_run_id", "bound_branch", "bound_session_revision", "bound_model_fingerprint"]
        def cell(v: Any) -> Any:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not (isinstance(v, float) and not math.isfinite(v)):
                return v
            s = "" if v is None else str(v)
            # Prevent spreadsheet formula execution on text cells.
            if s.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
                s = "'" + s
            return s
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(cols)
        for t in trials:
            overrides_public = ", ".join(f"{k}={v}" for k, v in sorted((t.get("overrides") or {}).items()))
            lnk = t.get("run_link") or {}
            b = lnk.get("baseline_binding") or {}
            row = [
                job.id, snap.get("status"), bool(snap.get("status") != "completed"), t.get("run_id"), t.get("unit_index"),
                t.get("point_id"), t.get("point_index"), t.get("trial_index"), t.get("seed"), "paired_across_points",
                overrides_public, bool(t.get("complete")), t.get("stop_reason"),
            ]
            for m in metric_names:
                row.append((t.get("metrics") or {}).get(m))
            row += [
                t.get("output_text", ""), lnk.get("hash", ""), b.get("run_id"), b.get("branch"),
                b.get("session_revision"), b.get("model_fingerprint"),
            ]
            w.writerow([cell(x) for x in row])
        content = buf.getvalue()
        return {
            "schema": SWEEP_SCHEMA, "version": SWEEP_VERSION, "ok": True, "job_id": job.id,
            "format": "csv", "filename": f"sweep-{job.id}.csv", "mime": "text/csv",
            "content": content, "row_count": len(trials),
            "labels": {"safe_text": "Text cells beginning with = + - @ are prefixed with an apostrophe to prevent spreadsheet formula execution."},
        }

    def sweep_reset_for_tests(self) -> None:
        # test helper: forget jobs without touching the live session
        with self.sweeps._lock:
            self.sweeps._jobs.clear()

    def shutdown(self) -> None:
        """Cancel sweep workers when the owning workspace expires or is deleted."""
        try:
            mgr = self.sweeps
            with mgr._lock:
                jobs = list(mgr._jobs.values())
            for job in jobs:
                try:
                    with job._lock:
                        job.cancel_requested = True
                        job.cancel_event.set()
                    t = getattr(job, "thread", None)
                    if t is not None and t.is_alive():
                        t.join(timeout=2.0)
                except Exception:
                    pass
            with mgr._lock:
                mgr._jobs.clear()
        except Exception:
            pass
