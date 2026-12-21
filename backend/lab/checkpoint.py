"""Ticket 47 · versioned, atomic, owner-private training checkpoints.

Checkpoint directories contain only safe, inspectable data:

* ``manifest.json``       — schema/version, ids, file sizes + sha256, alias map,
                            corpus fingerprints/split ids, transforms, metrics
* ``config.json``         — model config (same schema the registry validates)
* ``tokenizer.json``      — tokenizer (plus optional trained-codec sibling JSON)
* ``model.safetensors``   — safe float32 model weights (no pickles/code)
* ``state_tensors.safetensors`` — optimizer shadow weights, moments,
                            accumulated gradient sums, initial snapshot and pins
* ``state.json``          — FitJob.serializable_state metadata (optimizer
                            groups, scheduler, step, plan cursor, sampler,
                            CPU RNG, dropout policy, metrics, provenance)

Snapshots are staged in a private temp directory, fsynced, fully validated
(schema, sizes, checksums, registry model validation, tensor shapes/finiteness)
and only then atomically renamed into place.  Loading validates every byte and
tensor before any active model/job/plan is mutated.  Portable weights-only zip
exports contain config/tokenizer/model weights plus text-free provenance; job
state, prompts, samples, rows and optimizer state are excluded by default.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load_file, save_file

from . import backward as BACKMOD
from . import batch as BATCHMOD
from . import builder as BUILDERMOD
from . import fit as FITMOD
from . import optimizer as OPTMOD
from . import registry as REGMOD
from . import workspace as WSMOD

CHECKPOINT_SCHEMA = "glassbox.v2.checkpoint"
CHECKPOINT_VERSION = 1
WEIGHTS_EXPORT_SCHEMA = "glassbox.v2.weights-export"
WEIGHTS_EXPORT_VERSION = 1

CHECKPOINT_ID_RE = re.compile(r"^ckpt-[a-z0-9][a-z0-9-]{0,79}$")
_NAME_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_STATE_BYTES = 64 * 1024 * 1024
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_TOKENIZER_BYTES = 64 * 1024 * 1024
MAX_AUX_BYTES = 16 * 1024 * 1024
MAX_STATE_TENSORS_BYTES = int(os.environ.get("LAB_CHECKPOINT_MAX_STATE_TENSOR_BYTES", str(4 * 1024 * 1024 * 1024)))
MAX_MODEL_TENSORS_BYTES = int(os.environ.get("LAB_CHECKPOINT_MAX_MODEL_TENSOR_BYTES", str(2 * 1024 * 1024 * 1024)))
MAX_ZIP_BYTES = int(os.environ.get("LAB_CHECKPOINT_MAX_PORTABLE_BYTES", str(64 * 1024 * 1024)))
MAX_ZIP_UNCOMPRESSED = int(os.environ.get("LAB_CHECKPOINT_MAX_PORTABLE_UNCOMPRESSED", str(512 * 1024 * 1024)))
DEFAULT_RETENTION = int(os.environ.get("LAB_CHECKPOINT_RETENTION", "8"))
MAX_RETENTION = 128

REQUIRED_FILES = ("config.json", "tokenizer.json", "model.safetensors", "state.json", "state_tensors.safetensors")
OPTIONAL_FILES = ("export.json", "glassbox.builder.json")
ALLOWED_FILES = set(REQUIRED_FILES) | set(OPTIONAL_FILES)
PORTABLE_REQUIRED = ("config.json", "tokenizer.json", "model.safetensors", "provenance.json")
PORTABLE_ALLOWED = set(PORTABLE_REQUIRED) | {"export.json", "glassbox.builder.json"}
_UNSAFE_EXTENSIONS = (
    ".py", ".pyw", ".pyc", ".pyo", ".pyd", ".pyi", ".pkl", ".pickle", ".dill", ".pt", ".pth",
    ".ckpt", ".joblib", ".sh", ".bash", ".bat", ".cmd", ".ps1", ".so", ".dylib", ".dll",
    ".exe", ".com", ".jar", ".class", ".wasm", ".elf", ".bin",
)
_UNSAFE_MAGIC = (
    b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"\x80\x06",
    b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"MZ",
)
_DTYPE_TO_CODE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
}
_DTYPE_FROM_STRING = {
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
}
_HEADER_DTYPE_TO_TORCH = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}
_HEADER_DTYPE_TO_STR = {
    "F32": "torch.float32",
    "F16": "torch.float16",
    "BF16": "torch.bfloat16",
}
_STORE_LOCKS: dict[str, threading.RLock] = {}
_STORE_LOCKS_GUARD = threading.Lock()

LABELS = {
    "storage": "owner-private workspace checkpoint directories (mode 0700 dirs, 0600 files, staged + fsynced + atomically renamed)",
    "safety": "only JSON and safe safetensors are read; no pickle/torch.load/executable payloads or arbitrary paths",
    "validation": "manifest schema/version, file sizes, sha256 checksums, registry model validation and tensor shapes/finiteness are verified before any active state is replaced",
    "atomic_save": "a failed save removes its staging directory and leaves all prior snapshots untouched",
    "boundary": "jobs save only while paused/completed at a clean boundary; partial gradient accumulation is preserved explicitly, never a half-applied update",
    "authoritative": "weights, optimizer moments, gradients, scheduler state, batch sampler/generator state and losses are authoritative Python/PyTorch tensors/values",
    "derived": "latest/best markers and disk preview are derived from manifest timestamps and stored validation/train metrics; tie-breaks prefer newer snapshots",
    "portable": "weights-only export contains config, tokenizer, safetensors model weights and provenance with checksums; optimizer/scheduler/cursor/job state, prompts, samples, raw rows and metrics text are excluded by default",
    "reproducibility": "resume is exact for the saved CPU configuration; different torch thread counts, hardware backends or app/library versions can change floating-point rounding, and absent corpus rows/shards or changed splits are refused rather than guessed",
    "reopen": "loading snapshot weights into the active model validates model/tokenizer compatibility first; mismatches are rejected and the previous active model state is kept on failure",
}


class CheckpointError(Exception):
    """Structured checkpoint failure (never includes private row/prompt text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = dict(details)
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> CheckpointError:
    return CheckpointError(code, message, status=status, reason=reason, **details)


def _now() -> float:
    return time.time()


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _parse_safe_json(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"{label} is not valid finite JSON: {type(exc).__name__}",
                   status=409, reason="invalid_json", file=label) from None


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _lock_for(root: Path) -> threading.RLock:
    try:
        key = str(root.resolve())
    except Exception:
        key = str(root)
    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STORE_LOCKS[key] = lock
        return lock


def _clean_name(raw: Any, *, default: str = "snapshot") -> str:
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise _err("invalid_request", "checkpoint name must be a string", reason="invalid_name", field="name")
    txt = " ".join(raw.replace("\t", " ").split())
    if _NAME_CTRL_RE.search(txt):
        raise _err("invalid_request", "checkpoint name contains control characters", reason="invalid_name", field="name")
    txt = txt[:120].strip()
    return txt or default


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "snapshot").lower()).strip("-")
    return (s[:24].strip("-") or "snapshot")


def _read_regular(path: Path, *, max_bytes: int, label: str, missing_code: str = "corrupt_checkpoint",
                  missing_reason: str = "missing_file") -> bytes:
    if path.is_symlink():
        raise _err("unsafe_path", f"{label} must not be a symlink", status=409, reason="unsafe_path", file=label)
    if not path.is_file():
        if missing_code == "missing_shard":
            raise _err("missing_shard", f"checkpoint shard {label} is missing", status=409,
                       reason="missing_shard", file=label)
        raise _err(missing_code, f"checkpoint file {label} is missing", status=409,
                   reason=missing_reason, file=label)
    try:
        size = int(path.stat().st_size)
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"could not stat {label}: {type(exc).__name__}", status=409,
                   reason="read_failed", file=label)
    if size > int(max_bytes):
        raise _err("oversized", f"checkpoint file {label} is {size} bytes; limit is {max_bytes}",
                   status=413, reason="file_too_large", file=label, bytes=size, max_bytes=int(max_bytes))
    try:
        raw = path.read_bytes()
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"could not read {label}: {type(exc).__name__}", status=409,
                   reason="read_failed", file=label)
    if len(raw) != size:
        raise _err("corrupt_checkpoint", f"checkpoint file {label} changed while reading; truncated or unstable",
                   status=409, reason="size_mismatch", file=label, expected_bytes=size, actual_bytes=len(raw))
    return raw


def _max_file_bytes(name: str) -> int:
    if name == "manifest.json":
        return MAX_MANIFEST_BYTES
    if name == "state.json":
        return MAX_STATE_BYTES
    if name == "config.json":
        return MAX_CONFIG_BYTES
    if name == "tokenizer.json":
        return MAX_TOKENIZER_BYTES
    if name in ("export.json", "glassbox.builder.json"):
        return MAX_AUX_BYTES
    if name == "model.safetensors":
        return MAX_MODEL_TENSORS_BYTES
    if name == "state_tensors.safetensors":
        return MAX_STATE_TENSORS_BYTES
    return 0


# ----------------------------------------------------------------- tensor codec
def _decode_b64_tensor(entry: Any, key: str) -> torch.Tensor:
    if not isinstance(entry, Mapping):
        raise _err("invalid_state", f"serialized tensor {key!r} is malformed", status=500, reason="invalid_tensor_data")
    shape = entry.get("shape")
    dtype_s = entry.get("dtype")
    b64 = entry.get("b64")
    if (not isinstance(shape, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape)
            or not isinstance(dtype_s, str) or dtype_s not in _DTYPE_FROM_STRING or not isinstance(b64, str)):
        raise _err("invalid_state", f"serialized tensor {key!r} has an invalid shape/dtype/encoding",
                   status=500, reason="invalid_tensor_data", tensor=key)
    try:
        raw = base64.b64decode(b64.encode("ascii"), validate=True)
    except Exception:
        raise _err("invalid_state", f"serialized tensor {key!r} is not valid base64", status=500,
                   reason="invalid_tensor_data", tensor=key)
    dtype = _DTYPE_FROM_STRING[dtype_s]
    numel = 1
    for d in shape:
        numel *= int(d)
    if len(raw) != int(numel) * int(torch.empty((), dtype=dtype).element_size()):
        raise _err("invalid_state", f"serialized tensor {key!r} byte length disagrees with shape/dtype",
                   status=500, reason="invalid_tensor_data", tensor=key)
    try:
        if len(raw) == 0:
            return torch.empty(shape, dtype=dtype)
        t = torch.frombuffer(bytearray(raw), dtype=dtype).clone().reshape(shape)
        return t.to("cpu").contiguous()
    except Exception as exc:
        raise _err("invalid_state", f"serialized tensor {key!r} could not be decoded: {type(exc).__name__}",
                   status=500, reason="invalid_tensor_data", tensor=key) from None


def _dtype_code(t: torch.Tensor) -> str:
    code = _DTYPE_TO_CODE.get(t.dtype)
    if code is None:
        raise _err("unsupported_dtype", f"tensor dtype {t.dtype} is not supported by checkpoints",
                   status=409, reason="unsupported_dtype")
    return code


def _tensor_spec(t: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": [int(x) for x in t.shape],
        "dtype": _dtype_code(t),
        "numel": int(t.numel()),
        "bytes": int(t.numel() * t.element_size()),
    }


def _safe_tensor_for_save(t: torch.Tensor, key: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise _err("invalid_state", f"checkpoint tensor {key!r} is not a tensor", status=500, reason="invalid_tensor_data")
    if not t.is_floating_point():
        raise _err("unsupported_dtype", f"checkpoint tensor {key!r} is not floating point", status=409,
                   reason="unsupported_dtype")
    _dtype_code(t)
    tt = t.detach().to("cpu").contiguous()
    if not bool(torch.isfinite(tt).all().item()):
        raise _err("nonfinite_tensor", f"checkpoint tensor {key!r} contains non-finite values", status=409,
                   reason="nonfinite_tensor", tensor=key)
    return tt.clone()


def _check_finite_tensor(t: torch.Tensor, key: str) -> None:
    if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
        raise _err("corrupt_checkpoint", f"checkpoint tensor {key!r} contains non-finite values", status=409,
                   reason="nonfinite_tensor", tensor=key)


def _alias_map_for_model(model: Any) -> dict[str, Any]:
    meta = OPTMOD._build_model_meta(model)
    groups = [{"canonical": g["canonical"], "aliases": sorted(str(a) for a in g["aliases"])}
              for g in meta["groups"]]
    alias_to_can = {str(a): str(c) for c, a in meta["name_to_canonical"].items()}
    return {
        "model_keys": sorted(str(k) for k in (getattr(model, "W", {}) or {}).keys()),
        "groups": groups,
        "canonical_by_alias": alias_to_can,
        "storage_alias_groups": [g["aliases"] for g in groups if len(g["aliases"]) > 1],
        "tied_shared": bool(meta["tied_shared"]),
        "embed_key": str(meta["embed_key"]),
        "unembed_key": str(meta["unembed_key"]),
        "note": "storage-sharing aliases keep one canonical tensor and are linked again on restore; equal-value distinct storage remains distinct",
    }


def _validate_alias_map(alias_map: Any, model_tensors: Mapping[str, torch.Tensor],
                        *, allow_extra_keys: bool = False) -> dict[str, Any]:
    if not isinstance(alias_map, Mapping):
        raise _err("corrupt_checkpoint", "checkpoint alias map is missing or malformed", status=409,
                   reason="invalid_alias_map")
    groups = alias_map.get("groups")
    if not isinstance(groups, list) or not groups:
        raise _err("corrupt_checkpoint", "checkpoint alias map has no parameter groups", status=409,
                   reason="invalid_alias_map")
    keys = set(str(k) for k in model_tensors.keys())
    seen: set[str] = set()
    canonical_by_alias: dict[str, str] = {}
    for g in groups:
        if not isinstance(g, Mapping):
            raise _err("corrupt_checkpoint", "checkpoint alias group is malformed", status=409, reason="invalid_alias_map")
        can = g.get("canonical")
        aliases = g.get("aliases")
        if not isinstance(can, str) or not can or not isinstance(aliases, list) or not aliases:
            raise _err("corrupt_checkpoint", "checkpoint alias group is malformed", status=409, reason="invalid_alias_map")
        aliases = [str(a) for a in aliases]
        if can not in aliases or can not in model_tensors:
            raise _err("corrupt_checkpoint", "checkpoint alias canonical tensor is missing", status=409,
                       reason="invalid_alias_map", canonical=can)
        for alias in aliases:
            if alias not in model_tensors or alias in seen:
                raise _err("corrupt_checkpoint", "checkpoint alias map has a missing/duplicate alias", status=409,
                           reason="invalid_alias_map", alias=alias)
            if tuple(model_tensors[alias].shape) != tuple(model_tensors[can].shape):
                raise _err("corrupt_checkpoint", "checkpoint aliased tensors have mismatched shapes", status=409,
                           reason="shape_mismatch", tensor=alias)
            if not torch.equal(model_tensors[alias].detach().to(torch.float32),
                               model_tensors[can].detach().to(torch.float32)):
                raise _err("corrupt_checkpoint", "checkpoint shared-storage aliases disagree in value", status=409,
                           reason="alias_mismatch", tensor=alias)
            seen.add(alias)
            canonical_by_alias[alias] = can
    if not allow_extra_keys and seen != keys:
        missing = sorted(keys - seen)
        raise _err("corrupt_checkpoint", "checkpoint alias map does not cover every model tensor", status=409,
                   reason="invalid_alias_map", missing=missing[:8])
    expected = {str(a): str(c) for a, c in canonical_by_alias.items()}
    saved_map = alias_map.get("canonical_by_alias")
    if isinstance(saved_map, Mapping):
        saved_norm = {str(a): str(c) for a, c in saved_map.items()}
        if saved_norm != expected:
            raise _err("corrupt_checkpoint", "checkpoint canonical alias map is inconsistent", status=409,
                       reason="invalid_alias_map")
    return canonical_by_alias


def _weights_from_canonical(tensors: Mapping[str, torch.Tensor], alias_map: Mapping[str, Any],
                            *, prefix: str, required: bool = True) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for group in alias_map["groups"]:
        can = str(group["canonical"])
        key = f"{prefix}{can}"
        t = tensors.get(key)
        if t is None:
            if required:
                raise _err("corrupt_checkpoint", f"checkpoint is missing tensor {key!r}", status=409,
                           reason="missing_tensor", tensor=key)
            continue
        if not isinstance(t, torch.Tensor):
            raise _err("corrupt_checkpoint", f"checkpoint tensor {key!r} is malformed", status=409,
                       reason="invalid_tensor_data", tensor=key)
        shared = t.detach().to("cpu").contiguous().clone()
        for alias in group["aliases"]:
            out[str(alias)] = shared
    return out


def _tensor_counts(tensors: Mapping[str, torch.Tensor], alias_map: Mapping[str, Any] | None = None) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors.values():
        if not isinstance(t, torch.Tensor) or id(t) in seen:
            continue
        seen.add(id(t))
        total += int(t.numel())
    return total


# ------------------------------------------------------------- corpus & metrics
def _corpus_snapshot(job: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    plan_state = state.get("batch_plan_state") if isinstance(state.get("batch_plan_state"), Mapping) else {}
    plan_binding = plan_state.get("binding") if isinstance(plan_state.get("binding"), Mapping) else {}
    ds_binding = plan_binding.get("dataset") if isinstance(plan_binding.get("dataset"), Mapping) else {}
    val_points = (state.get("job") or {}).get("validation_points") or []
    last_val_fp = val_points[-1].get("evaluation_rows_fingerprint") if val_points and isinstance(val_points[-1], Mapping) else None
    corpus: dict[str, Any] = {
        "dataset_id": str(job.dataset_id),
        "dataset_revision": int(job.dataset_revision),
        "dataset_fingerprint": ds_binding.get("dataset_fingerprint"),
        "rows_fingerprint": ds_binding.get("rows_fingerprint"),
        "train_rows_fingerprint": ds_binding.get("train_rows_fingerprint"),
        "evaluation_rows_fingerprint": last_val_fp,
        "dataset_binding": copy.deepcopy(dict(ds_binding)),
        "transforms": [],
        "filters": [],
        "split": None,
    }
    try:
        detail = job.corpus_store.detail(str(job.dataset_id), offset=0, limit=1, include_excluded=True)
    except Exception:
        detail = None
    if isinstance(detail, Mapping):
        corpus["dataset_fingerprint"] = detail.get("dataset_fingerprint") or corpus.get("dataset_fingerprint")
        corpus["transforms"] = copy.deepcopy(detail.get("transforms") or [])
        corpus["filters"] = copy.deepcopy(detail.get("filters") or [])
        split = detail.get("split") if isinstance(detail.get("split"), Mapping) else None
        if split is not None:
            assignments = split.get("assignments") if isinstance(split.get("assignments"), Mapping) else {}
            assignments_norm = {str(k): str(v) for k, v in sorted(assignments.items())}
            split_ids: dict[str, list[str]] = {}
            for rid, sp in sorted(assignments_norm.items()):
                split_ids.setdefault(str(sp), []).append(rid)
            assign_bytes = _json_bytes(assignments_norm)
            ids_bytes = _json_bytes(split_ids)
            corpus["split"] = {
                "available": True,
                "ready_for_training": bool(split.get("ready_for_training")),
                "stale": bool(split.get("stale")),
                "config": copy.deepcopy(split.get("config")),
                "summary": copy.deepcopy(split.get("summary")),
                "basis_digest": split.get("basis_digest"),
                "row_counts": copy.deepcopy(((split.get("summary") or {}).get("row_counts"))),
                "assignments_count": len(assignments_norm),
                "assignments_sha256": _sha256_bytes(assign_bytes),
                "assignments": assignments_norm if len(assign_bytes) <= 262144 else None,
                "split_ids_sha256": _sha256_bytes(ids_bytes),
                "split_ids": split_ids if len(ids_bytes) <= 262144 else None,
            }
    return corpus


def _metrics_snapshot(job: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    raw = (state.get("job") or {}).get("raw_points") or []
    val = (state.get("job") or {}).get("validation_points") or []
    last_train = raw[-1] if raw and isinstance(raw[-1], Mapping) else None
    last_val = val[-1] if val and isinstance(val[-1], Mapping) else None
    def _fin(x: Any) -> float | None:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    last_train_loss = _fin(last_train.get("train_loss")) if last_train else None
    last_val_loss = _fin(last_val.get("loss")) if last_val else None
    val_losses = [v for v in (_fin(p.get("loss")) for p in val if isinstance(p, Mapping)) if v is not None]
    train_losses = [v for v in (_fin(p.get("train_loss")) for p in raw if isinstance(p, Mapping)) if v is not None]
    best_val = min(val_losses) if val_losses else None
    best_train = min(train_losses) if train_losses else None
    if best_val is not None:
        metric_name, score = "validation_loss", best_val
    elif best_train is not None:
        metric_name, score = "train_loss", best_train
    else:
        metric_name, score = None, None
    return {
        "updates_completed": int(job.updates_completed),
        "optimizer_step": int(getattr(job.opt_session, "global_step", job.scheduler_step) or 0),
        "batches_used": int(job.batches_used),
        "tokens_used": int(job.tokens_used),
        "last_train_loss": last_train_loss,
        "last_validation_loss": last_val_loss,
        "last_validation_perplexity": _fin(last_val.get("perplexity")) if last_val else None,
        "best_train_loss": best_train,
        "best_validation_loss": best_val,
        "selection_metric": metric_name,
        "selection_loss": score,
        "raw_point_count": len(raw),
        "validation_point_count": len(val),
        "label": "derived from authoritative raw_points/validation_points in state.json; small held-out sets may be noisy",
    }


def _selection_score(manifest: Mapping[str, Any]) -> tuple[str | None, float | None]:
    m = manifest.get("metrics") if isinstance(manifest.get("metrics"), Mapping) else {}
    name = m.get("selection_metric") if isinstance(m.get("selection_metric"), str) else None
    val = m.get("selection_loss")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return None, None
    return name, float(val)


def _rng_hex_validate(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        raise _err("corrupt_checkpoint", "checkpoint is missing CPU RNG state", status=409,
                   reason="invalid_rng_state")
    if len(value) % 2 or not re.fullmatch(r"[0-9a-f]+", value):
        raise _err("corrupt_checkpoint", "checkpoint CPU RNG state is not valid hex", status=409,
                   reason="invalid_rng_state")
    try:
        raw = bytes.fromhex(value)
    except Exception:
        raise _err("corrupt_checkpoint", "checkpoint CPU RNG state is not valid hex", status=409,
                   reason="invalid_rng_state") from None
    expected = len(torch.get_rng_state().numpy().tobytes())
    if len(raw) != expected:
        raise _err("corrupt_checkpoint", f"checkpoint CPU RNG state has {len(raw)} bytes; expected {expected}",
                   status=409, reason="invalid_rng_state", bytes=len(raw), expected_bytes=expected)
    return raw


# --------------------------------------------------------------- checkpoint build
def _build_save_payload(job: Any, *, name: str) -> dict[str, Any]:
    """Serialize a paused/completed FitJob into safe metadata + tensor payloads."""
    if not isinstance(job, FITMOD.FitJob):
        raise _err("invalid_request", "job_id does not refer to a training job", reason="invalid_request")
    if job.status == "running" or job._thread is not None or job._busy_op not in (None, "checkpoint_save"):
        raise _err("busy", "pause the training job before saving a checkpoint", status=409,
                   reason="job_running", job_status=job.status, job_id=job.job_id)
    if job.status not in ("paused", "completed"):
        raise _err("invalid_state", f"cannot save checkpoint while job is {job.status}", status=409,
                   reason="invalid_job_state", job_status=job.status, job_id=job.job_id)
    if job._cancel_event.is_set():
        raise _err("cancelled", "training job was cancelled", status=409, reason="job_cancelled", job_id=job.job_id)
    if job.resources_released or job.initial_weights is None:
        raise _err("resources_released", "training job resources were released and cannot be checkpointed",
                   status=409, reason="resources_released", job_id=job.job_id)
    problem = job._binding_problem()
    if problem is not None:
        raise _err("stale", f"training job is stale and cannot be saved: {problem}", status=409,
                   reason=problem, job_id=job.job_id)
    sess = job.opt_session
    if sess is None:
        raise _err("invalid_state", "training job has no optimizer session", status=409, reason="invalid_state")
    if getattr(sess, "status", None) == "stepped" or getattr(sess, "pending", None) is not None:
        raise _err("pending_update", "optimizer has a pending uncommitted update; commit/discard before saving",
                   status=409, reason="pending_update", job_id=job.job_id)
    accum_count = len(getattr(sess, "microbatches", []) or [])
    accum_target = int(sess.config.get("accumulation_steps", 1))
    boundary = "paused_clean_boundary" if job.status == "paused" else "completed_clean_boundary"
    partial = bool(accum_count > 0 and accum_count < accum_target)

    serialized = job.serializable_state(include_tensor_data=True)
    tensors_b64 = serialized.pop("tensors", None)
    if not isinstance(tensors_b64, Mapping):
        raise _err("invalid_state", "FitJob.serializable_state did not return tensor payloads", status=500,
                   reason="invalid_tensor_data")
    decoded: dict[str, torch.Tensor] = {}
    for key, entry in tensors_b64.items():
        decoded[str(key)] = _decode_b64_tensor(entry, str(key))

    alias_map = _alias_map_for_model(job.model)
    canonical_by_alias = {str(k): str(v) for k, v in alias_map["canonical_by_alias"].items()}
    canonical_set = {str(g["canonical"]) for g in alias_map["groups"]}

    # --- model.safetensors: every live W key exactly once (registry-compatible keys)
    model_tensors: dict[str, torch.Tensor] = {}
    model_keys = sorted(str(k) for k in job.model.W.keys())
    if sorted(str(k) for k in decoded if k.startswith("model.")) != [f"model.{k}" for k in model_keys]:
        raise _err("invalid_state", "serialized model tensor keys do not match live model.W", status=500,
                   reason="invalid_tensor_data")
    for k in model_keys:
        t = decoded[f"model.{k}"]
        live = job.model.W[k]
        if list(t.shape) != list(live.shape):
            raise _err("invalid_state", f"serialized model tensor {k!r} shape drifted", status=500,
                       reason="shape_mismatch", tensor=k)
        model_tensors[k] = _safe_tensor_for_save(t, f"model.{k}")

    # --- state_tensors.safetensors: optimizer state, initial snapshot and pins (canonical)
    state_tensors: dict[str, torch.Tensor] = {}
    for key, t in decoded.items():
        if key.startswith("model."):
            continue
        if key.startswith("initial_weights."):
            name_part = key[len("initial_weights."):]
            can = canonical_by_alias.get(name_part)
            if can is None:
                raise _err("invalid_state", f"initial snapshot tensor {name_part!r} is not in the model alias map",
                           status=500, reason="invalid_tensor_data")
            out_key = f"initial_weights.{can}"
        elif key.startswith("pin."):
            rest = key[len("pin."):]
            pin_id = None
            for p in sorted(job.pins, key=lambda x: len(str(x.get("pin_id"))), reverse=True):
                pid = str(p.get("pin_id"))
                if rest.startswith(pid + "."):
                    pin_id = pid
                    name_part = rest[len(pid) + 1:]
                    break
            if pin_id is None:
                raise _err("invalid_state", "pin tensor key does not match a pinned checkpoint", status=500,
                           reason="invalid_tensor_data")
            can = canonical_by_alias.get(name_part)
            if can is None:
                raise _err("invalid_state", "pin tensor is not in the model alias map", status=500,
                           reason="invalid_tensor_data")
            out_key = f"pin.{pin_id}.{can}"
        elif key.startswith("optimizer."):
            rest = key[len("optimizer."):]
            if "." not in rest:
                raise _err("invalid_state", "optimizer tensor key is malformed", status=500, reason="invalid_tensor_data")
            kind, can = rest.split(".", 1)
            if kind not in ("weights", "momentum", "exp_avg", "exp_avg_sq", "accum") or can not in canonical_set:
                raise _err("invalid_state", f"optimizer tensor key {key!r} is not recognized", status=500,
                           reason="invalid_tensor_data")
            out_key = f"optimizer.{kind}.{can}"
        else:
            raise _err("invalid_state", f"serialized tensor key {key!r} has no recognized prefix", status=500,
                       reason="invalid_tensor_data")
        if out_key in state_tensors:
            if not torch.equal(state_tensors[out_key].to(torch.float32), t.to(torch.float32)):
                raise _err("invalid_state", f"duplicate serialized tensors for {out_key!r} disagree", status=500,
                           reason="alias_mismatch")
            continue
        state_tensors[out_key] = _safe_tensor_for_save(t, out_key)

    # Validate every reference against live aliases/state.
    for group in alias_map["groups"]:
        can = str(group["canonical"])
        shape = tuple(model_tensors[can].shape)
        for pfx in ("initial_weights.",):
            t = state_tensors.get(pfx + can)
            if t is None or tuple(t.shape) != shape:
                raise _err("invalid_state", "initial snapshot is missing a canonical tensor or shape drifted",
                           status=500, reason="shape_mismatch")
        if sess.state.get("weights", {}).get(can) is not None and tuple(sess.state["weights"][can].shape) != shape:
            raise _err("invalid_state", "optimizer weight shadow shape drifted", status=500, reason="shape_mismatch")
        for kind in ("momentum", "exp_avg", "exp_avg_sq"):
            t = sess.state.get(kind, {}).get(can)
            if t is not None:
                st = state_tensors.get(f"optimizer.{kind}.{can}")
                if st is None or tuple(st.shape) != shape:
                    raise _err("invalid_state", f"optimizer {kind} tensor is missing or shape drifted", status=500,
                               reason="shape_mismatch", param=can)
    for p in job.pins:
        pid = str(p.get("pin_id"))
        for group in alias_map["groups"]:
            can = str(group["canonical"])
            t = state_tensors.get(f"pin.{pid}.{can}")
            if t is None or tuple(t.shape) != tuple(model_tensors[can].shape):
                raise _err("invalid_state", f"pinned checkpoint {pid} is missing a tensor or shape drifted",
                           status=500, reason="shape_mismatch", pin_id=pid)
    for can in sorted(canonical_set):
        for kind in ("accum",):
            if f"optimizer.{kind}.{can}" in state_tensors:
                if tuple(state_tensors[f"optimizer.{kind}.{can}"].shape) != tuple(model_tensors[can].shape):
                    raise _err("invalid_state", "accumulated gradient shape drifted", status=500,
                               reason="shape_mismatch", param=can)
        for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
            key = f"optimizer.{kind}.{can}"
            if key in state_tensors and tuple(state_tensors[key].shape) != tuple(model_tensors[can].shape):
                raise _err("invalid_state", "optimizer tensor shape drifted", status=500,
                           reason="shape_mismatch", param=can)

    # Read model config/tokenizer files without following symlinks.
    model_path = Path(getattr(job.model, "path", "")) if getattr(job.model, "path", None) else None
    if model_path is None or not model_path.is_dir():
        raise _err("invalid_state", "active model has no local checkpoint directory to copy config/tokenizer from",
                   status=409, reason="missing_model_files")
    config_bytes = _read_regular(model_path / "config.json", max_bytes=MAX_CONFIG_BYTES, label="config.json",
                                 missing_reason="missing_config")
    tokenizer_bytes = _read_regular(model_path / "tokenizer.json", max_bytes=MAX_TOKENIZER_BYTES,
                                    label="tokenizer.json", missing_reason="missing_tokenizer")
    aux_files: dict[str, bytes] = {}
    for aux_name in OPTIONAL_FILES:
        p = model_path / aux_name
        if p.is_symlink():
            raise _err("unsafe_path", f"model auxiliary file {aux_name} must not be a symlink", status=409,
                       reason="unsafe_path", file=aux_name)
        if p.is_file():
            aux_files[aux_name] = _read_regular(p, max_bytes=MAX_AUX_BYTES, label=aux_name,
                                                missing_reason="missing_tokenizer_aux")

    # Enrich state metadata (all authoritative values come from serializable_state/job).
    state = copy.deepcopy(serialized)
    opt_ns = state.setdefault("optimizer", {}) if isinstance(state.get("optimizer"), dict) else {}
    accum_names = sorted(str(k)[len("optimizer.accum."):] for k in state_tensors if k.startswith("optimizer.accum."))
    if opt_ns is not None:
        opt_ns["accum_names"] = accum_names
    raw_dropout = job.training_config.get("dropout_prob")
    if raw_dropout is None:
        raw_dropout = (getattr(job.model, "cfg", {}) or {}).get("dropout", 0.0)
    try:
        dropout_prob = float(raw_dropout) if raw_dropout is not None else 0.0
    except Exception:
        dropout_prob = 0.0
    if not math.isfinite(dropout_prob) or dropout_prob < 0.0:
        dropout_prob = 0.0
    state["dropout"] = {
        "prob": job.training_config.get("dropout_prob"),
        "effective_prob": float(dropout_prob),
        "seed_base": int(job.training_config.get("seed", 42)),
        "next_batch_seq": int(job.batch_seq) + 1,
        "seed_formula": "seed * 1315423911 + batch_seq * 2654435761 (mod 2^63)",
        "next_seed": int(((int(job.training_config.get("seed", 42)) * 1315423911
                           + int(job.batch_seq + 1) * 2654435761) & ((1 << 63) - 1))),
        "state": "closed-form deterministic per-batch seed; no mutable dropout RNG is consumed",
        "label": "dropout seed is derived from batch_seq; exact next-batch dropout is preserved through batch_seq",
    }
    state["checkpoint_runtime"] = {
        "accum_stats": copy.deepcopy(job._accum_stats),
        "accum_meta": {
            str(can): {str(k): copy.deepcopy(v) for k, v in rec.items() if k != "sum"}
            for can, rec in (getattr(sess, "accum", {}) or {}).items()
            if isinstance(rec, Mapping)
        },
        "initial_plan_config": copy.deepcopy(getattr(job, "initial_plan_config", {}) or {}),
        "pin_counter": int(getattr(job, "pin_counter", 0) or 0),
        "optimizer_last_update": copy.deepcopy(getattr(sess, "last_update", None)),
        "optimizer_history": copy.deepcopy(getattr(sess, "history", []) or []),
        "optimizer_edit_log": copy.deepcopy(getattr(sess, "edit_log", []) or []),
        "scheduler_step": int(getattr(job, "scheduler_step", 0) or 0),
        "memory_limit_bytes": int(getattr(job, "memory_limit_bytes", 0) or 0),
        "model_version": int(getattr(job, "model_version", 0) or 0),
        "live_fingerprint": str(getattr(job, "live_fingerprint", "") or ""),
        "plan_id": str(job.plan_id),
        "plan_revision": int(job.plan_revision),
    }
    corpus = _corpus_snapshot(job, state)
    state["corpus"] = corpus
    state["alias_map"] = alias_map
    state["checkpoint"] = {
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "boundary": boundary,
        "partial_accumulation": partial,
        "accumulated_microbatches": int(accum_count),
        "accumulation_steps": int(accum_target),
        "source_job_id": str(job.job_id),
        "source_job_name": job._named(),
        "source_status": job.status,
        "source_step": int(job.updates_completed),
        "source_optimizer_step": int(getattr(sess, "global_step", job.scheduler_step) or 0),
        "lineage": copy.deepcopy(getattr(job, "checkpoint_lineage", {}) or {}),
    }
    metrics = _metrics_snapshot(job, state)
    state["checkpoint"]["metrics"] = copy.deepcopy(metrics)
    model_summary = {
        "config_digest": _sha256_bytes(config_bytes),
        "config_file_bytes": len(config_bytes),
        "adapter_id": getattr(job.model, "adapter_id", None),
        "family": getattr(job.model, "family", None),
        "hidden_size": int(getattr(job.model, "d", 0) or 0),
        "layers": int(getattr(job.model, "L", 0) or 0),
        "vocab_size": int(getattr(job.model, "V", 0) or 0),
        "tied_embeddings": bool(getattr(job.model, "tied", True)),
        "param_count": int(sum(int(t.numel()) for t in model_tensors.values())),
        "tensor_count": len(model_tensors),
        "model_keys": model_keys,
        "tokenizer_fingerprint": state.get("job", {}).get("binding", {}).get("tokenizer_fingerprint"),
        "local_training": copy.deepcopy(getattr(job.model, "fit_provenance", None)),
        "weights_digest": BUILDERMOD.weight_digest({str(k): v for k, v in model_tensors.items()}),
    }
    state["model"] = model_summary
    state["checkpoint_id"] = None  # filled by caller/manifest

    # Ensure everything is JSON serializable before touching disk.
    try:
        _json_bytes(state)
    except Exception as exc:
        raise _err("invalid_state", f"training state is not JSON serializable: {type(exc).__name__}", status=500,
                   reason="invalid_tensor_data") from None

    return {
        "name": name,
        "state": state,
        "config_bytes": config_bytes,
        "tokenizer_bytes": tokenizer_bytes,
        "aux_files": aux_files,
        "model_tensors": model_tensors,
        "state_tensors": state_tensors,
        "alias_map": alias_map,
        "model_summary": model_summary,
        "corpus": corpus,
        "metrics": metrics,
        "boundary": boundary,
        "partial_accumulation": partial,
        "accumulated_microbatches": accum_count,
        "accumulation_steps": accum_target,
    }


# ------------------------------------------------------------------- validation
def _validate_manifest_shape(manifest: Any, *, expected_id: str | None = None) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise _err("corrupt_checkpoint", "checkpoint manifest must be a JSON object", status=409,
                   reason="invalid_manifest")
    if manifest.get("schema") != CHECKPOINT_SCHEMA:
        raise _err("incompatible_checkpoint",
                   f"checkpoint schema {manifest.get('schema')!r} is not {CHECKPOINT_SCHEMA!r}; it was not loaded",
                   status=409, reason="incompatible_schema", found_schema=manifest.get("schema"),
                   supported_schema=CHECKPOINT_SCHEMA)
    ver = manifest.get("version")
    if isinstance(ver, bool) or not isinstance(ver, int) or int(ver) != CHECKPOINT_VERSION:
        raise _err("incompatible_checkpoint",
                   f"checkpoint version {ver!r} is not supported (this app reads version {CHECKPOINT_VERSION}); it was not loaded and active state is unchanged",
                   status=409, reason="incompatible_version", found_version=ver,
                   supported_version=CHECKPOINT_VERSION)
    cid = manifest.get("checkpoint_id")
    if not isinstance(cid, str) or not CHECKPOINT_ID_RE.match(cid):
        raise _err("corrupt_checkpoint", "checkpoint manifest has an invalid id", status=409, reason="invalid_manifest")
    if expected_id is not None and cid != expected_id:
        raise _err("corrupt_checkpoint", "checkpoint manifest id does not match its directory", status=409,
                   reason="invalid_manifest")
    if not isinstance(manifest.get("name"), str):
        raise _err("corrupt_checkpoint", "checkpoint manifest has no name", status=409, reason="invalid_manifest")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise _err("corrupt_checkpoint", "checkpoint manifest has no file table", status=409, reason="invalid_manifest")
    seen: set[str] = set()
    clean_files: list[dict[str, Any]] = []
    for item in files:
        if not isinstance(item, Mapping):
            raise _err("corrupt_checkpoint", "checkpoint manifest file entry is malformed", status=409,
                       reason="invalid_manifest")
        name = item.get("name")
        nbytes = item.get("bytes")
        sha = item.get("sha256")
        if (not isinstance(name, str) or name not in ALLOWED_FILES or name in seen
                or isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0
                or not isinstance(sha, str) or not _SHA256_RE.match(sha)):
            raise _err("corrupt_checkpoint", "checkpoint manifest file table is malformed", status=409,
                       reason="invalid_manifest")
        seen.add(name)
        clean_files.append({"name": name, "bytes": int(nbytes), "sha256": sha})
    missing_required = [n for n in REQUIRED_FILES if n not in seen]
    if missing_required:
        shard_missing = [n for n in missing_required if n.endswith(".safetensors")]
        if shard_missing:
            raise _err("missing_shard", f"checkpoint manifest is missing required shard {shard_missing[0]}",
                       status=409, reason="missing_shard", file=shard_missing[0])
        raise _err("corrupt_checkpoint", f"checkpoint manifest is missing required file {missing_required[0]}",
                   status=409, reason="missing_file", file=missing_required[0])
    tensors = manifest.get("tensors")
    if not isinstance(tensors, Mapping) or not isinstance(tensors.get("model"), Mapping) \
            or not isinstance(tensors.get("state"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint manifest has no tensor specification", status=409,
                   reason="invalid_manifest")
    for bucket in ("model", "state"):
        for key, spec in tensors[bucket].items():
            if (not isinstance(key, str) or not isinstance(spec, Mapping)
                    or not isinstance(spec.get("shape"), list)
                    or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in spec["shape"])
                    or spec.get("dtype") not in _HEADER_DTYPE_TO_TORCH):
                raise _err("corrupt_checkpoint", "checkpoint manifest tensor specification is malformed", status=409,
                           reason="invalid_manifest", tensor=str(key))
    if not isinstance(manifest.get("alias_map"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint manifest has no alias map", status=409, reason="invalid_manifest")
    if not isinstance(manifest.get("metrics"), Mapping) or not isinstance(manifest.get("model"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint manifest has no metrics/model summary", status=409,
                   reason="invalid_manifest")
    return manifest


def _read_manifest_from_dir(path: Path, *, expected_id: str | None = None) -> dict[str, Any]:
    raw = _read_regular(path / "manifest.json", max_bytes=MAX_MANIFEST_BYTES, label="manifest.json",
                        missing_reason="missing_manifest")
    manifest = _parse_safe_json(raw, label="manifest.json")
    return _validate_manifest_shape(manifest, expected_id=expected_id)


def _read_safetensors_header_safe(path: Path, *, label: str) -> dict[str, dict[str, Any]]:
    reader = REGMOD.SmolLMAdapter()
    lim = dict(REGMOD.limits_from_env())
    lim["max_header_bytes"] = max(int(lim.get("max_header_bytes", 0)), 64 * 1024 * 1024)
    try:
        header, _raw, _size = reader._read_safetensors_header(path, lim)
        return header
    except REGMOD.RegistryError as exc:
        reason = str(exc.details.get("reason") or exc.code)
        if reason == "missing_shard":
            raise _err("missing_shard", f"checkpoint shard {label} is missing", status=409,
                       reason="missing_shard", file=label) from None
        raise _err("corrupt_checkpoint", f"checkpoint tensor file {label} failed header validation: {exc.message}",
                   status=409, reason=reason, file=label, tensor=exc.details.get("tensor")) from None
    except CheckpointError:
        raise
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"checkpoint tensor file {label} header is invalid: {type(exc).__name__}",
                   status=409, reason="invalid_header", file=label) from None


def _load_and_check_tensors(path: Path, *, bucket: str, manifest: Mapping[str, Any],
                            max_bytes: int, registry_required: bool) -> dict[str, torch.Tensor]:
    file_name = "model.safetensors" if bucket == "model" else "state_tensors.safetensors"
    p = path / file_name
    if p.is_symlink():
        raise _err("unsafe_path", f"{file_name} must not be a symlink", status=409, reason="unsafe_path", file=file_name)
    if not p.is_file():
        raise _err("missing_shard", f"checkpoint shard {file_name} is missing", status=409,
                   reason="missing_shard", file=file_name)
    try:
        size = int(p.stat().st_size)
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"could not stat {file_name}: {type(exc).__name__}", status=409,
                   reason="read_failed", file=file_name)
    if size > int(max_bytes):
        raise _err("oversized", f"checkpoint shard {file_name} is {size} bytes; limit is {max_bytes}",
                   status=413, reason="file_too_large", file=file_name)
    header = _read_safetensors_header_safe(p, label=file_name)
    specs = (manifest.get("tensors") or {}).get(bucket) or {}
    if not isinstance(specs, Mapping):
        raise _err("corrupt_checkpoint", "checkpoint manifest tensor specs are malformed", status=409,
                   reason="invalid_manifest")
    expected_keys = set(str(k) for k in specs.keys())
    actual_keys = set(header.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing and bucket == "model" and "lm_head.weight" in missing:
            raise _err("corrupt_checkpoint", "checkpoint model shard is missing lm_head.weight", status=409,
                       reason="shape_mismatch", missing=missing[:8])
        raise _err("corrupt_checkpoint", "checkpoint tensor keys do not match its manifest", status=409,
                   reason="unexpected_tensor_keys" if extra else "missing_tensor",
                   missing=missing[:8], extra=extra[:8], file=file_name)
    for key, spec in specs.items():
        h = header[str(key)]
        if list(h["shape"]) != list(spec["shape"]) or str(h["dtype"]) != str(spec["dtype"]):
            raise _err("corrupt_checkpoint", f"checkpoint tensor {key!r} shape/dtype disagrees with its manifest",
                       status=409, reason="shape_mismatch", tensor=str(key), file=file_name)
    try:
        loaded = load_file(str(p), device="cpu")
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"checkpoint tensor file {file_name} could not be loaded safely: {type(exc).__name__}",
                   status=409, reason="invalid_safetensors", file=file_name) from None
    if set(loaded.keys()) != expected_keys:
        raise _err("corrupt_checkpoint", f"loaded {file_name} tensor set drifted", status=409,
                   reason="unexpected_tensor_keys", file=file_name)
    out: dict[str, torch.Tensor] = {}
    for key in sorted(expected_keys):
        t = loaded[key]
        spec = specs[key]
        if list(t.shape) != list(spec["shape"]) or _dtype_code(t) != str(spec["dtype"]):
            raise _err("corrupt_checkpoint", f"checkpoint tensor {key!r} shape/dtype drifted after load",
                       status=409, reason="shape_mismatch", tensor=key, file=file_name)
        _check_finite_tensor(t, key)
        out[key] = t.detach().to("cpu").contiguous()
    return out


def _validate_bundle_state(state: Mapping[str, Any], manifest: Mapping[str, Any],
                           model_tensors: Mapping[str, torch.Tensor],
                           state_tensors: Mapping[str, torch.Tensor],
                           config_bytes: bytes) -> dict[str, Any]:
    if not isinstance(state, dict) or state.get("schema") != FITMOD.FIT_STATE_SCHEMA:
        raise _err("corrupt_checkpoint", "checkpoint state has an unsupported schema", status=409,
                   reason="invalid_state")
    sver = state.get("version")
    if isinstance(sver, bool) or not isinstance(sver, int) or int(sver) != FITMOD.FIT_STATE_VERSION:
        raise _err("incompatible_checkpoint",
                   f"checkpoint state version {sver!r} is not supported (expected {FITMOD.FIT_STATE_VERSION})",
                   status=409, reason="incompatible_version", found_version=sver,
                   supported_version=FITMOD.FIT_STATE_VERSION)
    for key in ("job", "optimizer", "scheduler", "batch_plan_state", "counters", "rng"):
        if key not in state:
            raise _err("corrupt_checkpoint", f"checkpoint state is missing {key!r}", status=409,
                       reason="invalid_state")
    job_state = state.get("job")
    opt_ns = state.get("optimizer")
    plan_state = state.get("batch_plan_state")
    if not isinstance(job_state, Mapping) or not isinstance(opt_ns, Mapping) or not isinstance(plan_state, Mapping):
        raise _err("corrupt_checkpoint", "checkpoint state metadata is malformed", status=409, reason="invalid_state")
    binding = job_state.get("binding") if isinstance(job_state.get("binding"), Mapping) else None
    if binding is None or not isinstance(job_state.get("training_config"), Mapping) \
            or not isinstance(job_state.get("progress"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint job binding/config/progress is malformed", status=409,
                   reason="invalid_state")
    if not isinstance(opt_ns.get("groups"), list) or not isinstance(opt_ns.get("config"), Mapping) \
            or not isinstance(opt_ns.get("microbatches"), list):
        raise _err("corrupt_checkpoint", "checkpoint optimizer metadata is malformed", status=409, reason="invalid_state")
    if not isinstance(plan_state.get("sampler"), Mapping) or not isinstance(plan_state.get("generators"), Mapping) \
            or not isinstance(plan_state.get("cursor"), Mapping) or not isinstance(plan_state.get("config"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint batch plan state is malformed", status=409, reason="invalid_state")
    _rng_hex_validate((state.get("rng") or {}).get("cpu_rng_state_hex"))

    alias_map = manifest.get("alias_map")
    canonical_by_alias = _validate_alias_map(alias_map, model_tensors)
    alias_map = dict(alias_map)

    # Manifest model digest/config digest must match actual files/tensors.
    model_meta = manifest["model"]
    if model_meta.get("config_digest") != _sha256_bytes(config_bytes):
        raise _err("corrupt_checkpoint", "checkpoint config digest disagrees with manifest", status=409,
                   reason="checksum_mismatch", file="config.json")
    wdigest = BUILDERMOD.weight_digest({str(k): v for k, v in model_tensors.items()})
    if model_meta.get("weights_digest") and str(model_meta.get("weights_digest")) != wdigest:
        raise _err("corrupt_checkpoint", "checkpoint weight digest disagrees with manifest", status=409,
                   reason="checksum_mismatch", file="model.safetensors")

    groups = list(alias_map["groups"])
    canonical_set = {str(g["canonical"]) for g in groups}

    # Optimizer tensor names declared by state must exist exactly with model shapes.
    def _keys_with_prefix(pfx: str) -> set[str]:
        return {str(k)[len(pfx):] for k in state_tensors.keys() if str(k).startswith(pfx)}

    state_names = opt_ns.get("state_tensor_names")
    if not isinstance(state_names, Mapping):
        raise _err("corrupt_checkpoint", "checkpoint optimizer tensor names are missing", status=409, reason="invalid_state")
    for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
        declared = state_names.get(kind)
        if not isinstance(declared, list):
            raise _err("corrupt_checkpoint", "checkpoint optimizer state names are malformed", status=409,
                       reason="invalid_state")
        decl = {str(x) for x in declared}
        actual = _keys_with_prefix(f"optimizer.{kind}.")
        if decl != actual:
            raise _err("corrupt_checkpoint", f"checkpoint optimizer {kind} tensor list disagrees with stored tensors",
                       status=409, reason="missing_tensor" if decl - actual else "unexpected_tensor_keys",
                       kind=kind)
        for can in decl:
            if can not in canonical_set:
                raise _err("corrupt_checkpoint", "checkpoint optimizer tensor refers to an unknown parameter",
                           status=409, reason="invalid_state", param=can)
            t = state_tensors[f"optimizer.{kind}.{can}"]
            can_shape = tuple(model_tensors[can].shape)
            if tuple(t.shape) != can_shape:
                raise _err("corrupt_checkpoint", "checkpoint optimizer tensor shape disagrees with model parameter",
                           status=409, reason="shape_mismatch", param=can, kind=kind)
    accum_decl = opt_ns.get("accum_names")
    actual_accum = _keys_with_prefix("optimizer.accum.")
    if accum_decl is None:
        accum_decl = sorted(actual_accum)
    if not isinstance(accum_decl, list):
        raise _err("corrupt_checkpoint", "checkpoint accumulated gradient list is malformed", status=409,
                   reason="invalid_state")
    accum_set = {str(x) for x in accum_decl}
    if accum_set != actual_accum:
        raise _err("corrupt_checkpoint", "checkpoint accumulated gradient tensors disagree with state",
                   status=409, reason="missing_tensor" if accum_set - actual_accum else "unexpected_tensor_keys")
    for can in accum_set:
        if can not in canonical_set or tuple(state_tensors[f"optimizer.accum.{can}"].shape) != tuple(model_tensors[can].shape):
            raise _err("corrupt_checkpoint", "checkpoint accumulated gradient shape or parameter is invalid",
                       status=409, reason="shape_mismatch", param=can)
    if not isinstance(opt_ns.get("param_steps"), Mapping):
        raise _err("corrupt_checkpoint", "checkpoint optimizer param_steps are malformed", status=409,
                   reason="invalid_state")
    for can, step in opt_ns["param_steps"].items():
        if str(can) not in canonical_set or isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise _err("corrupt_checkpoint", "checkpoint optimizer param_steps entry is invalid", status=409,
                       reason="invalid_state")
    gstep = opt_ns.get("global_step")
    if isinstance(gstep, bool) or not isinstance(gstep, int) or gstep < 0:
        raise _err("corrupt_checkpoint", "checkpoint optimizer global_step is invalid", status=409,
                   reason="invalid_state")
    den = opt_ns.get("accum_denominator")
    if isinstance(den, bool) or not isinstance(den, (int, float)) or not math.isfinite(float(den)) or float(den) < 0:
        raise _err("corrupt_checkpoint", "checkpoint accumulation denominator is invalid", status=409,
                   reason="invalid_state")
    # Initial snapshot / pin tensor completeness.
    init_keys = _keys_with_prefix("initial_weights.")
    if init_keys != canonical_set:
        raise _err("corrupt_checkpoint", "checkpoint initial snapshot tensors are missing or extra", status=409,
                   reason="missing_tensor" if canonical_set - init_keys else "unexpected_tensor_keys")
    for can in init_keys:
        if tuple(state_tensors[f"initial_weights.{can}"].shape) != tuple(model_tensors[can].shape):
            raise _err("corrupt_checkpoint", "checkpoint initial snapshot shape disagrees with model",
                       status=409, reason="shape_mismatch", param=can)
    pins = job_state.get("pins") or []
    if not isinstance(pins, list):
        raise _err("corrupt_checkpoint", "checkpoint pin metadata is malformed", status=409, reason="invalid_state")
    pin_ids = []
    for p in pins:
        if not isinstance(p, Mapping) or not isinstance(p.get("pin_id"), str):
            raise _err("corrupt_checkpoint", "checkpoint pin entry is malformed", status=409, reason="invalid_state")
        pin_ids.append(str(p["pin_id"]))
    pin_keys = {str(k)[len("pin."):] for k in state_tensors if str(k).startswith("pin.")}
    expected_pin_keys: set[str] = set()
    for pid in pin_ids:
        for can in canonical_set:
            key = f"{pid}.{can}"
            expected_pin_keys.add(key)
            if key not in pin_keys:
                raise _err("corrupt_checkpoint", f"checkpoint pin {pid} is missing tensor {can}", status=409,
                           reason="missing_tensor", pin_id=pid)
            if tuple(state_tensors[f"pin.{key}"].shape) != tuple(model_tensors[can].shape):
                raise _err("corrupt_checkpoint", f"checkpoint pin {pid} tensor shape disagrees with model",
                           status=409, reason="shape_mismatch", pin_id=pid)
    if pin_keys != expected_pin_keys:
        raise _err("corrupt_checkpoint", "checkpoint contains unexpected pin tensors", status=409,
                   reason="unexpected_tensor_keys")
    # Alias map sanity relative to config/state not relying on manifest tensor specs alone.
    meta_groups = (state.get("alias_map") or {}).get("groups") if isinstance(state.get("alias_map"), Mapping) else None
    if isinstance(meta_groups, list) and meta_groups != groups:
        raise _err("corrupt_checkpoint", "checkpoint state alias map disagrees with manifest", status=409,
                   reason="invalid_alias_map")
    return {"alias_map": alias_map, "canonical_by_alias": canonical_by_alias}


def _validate_checkpoint_dir(path: Path, *, expected_id: str | None = None) -> dict[str, Any]:
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise _err("not_found", "checkpoint directory was not found", status=404, reason="checkpoint_not_found")
    manifest = _read_manifest_from_dir(path, expected_id=expected_id)
    # Directory must only contain manifest.json + allowed listed files.
    try:
        children = list(path.iterdir())
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"could not list checkpoint: {type(exc).__name__}", status=409,
                   reason="read_failed")
    listed = {str(item["name"]) for item in manifest["files"]}
    actual_names: set[str] = set()
    for child in children:
        if child.name == "manifest.json":
            if child.is_symlink() or not child.is_file():
                raise _err("unsafe_path", "manifest.json must be a regular file", status=409, reason="unsafe_path")
            continue
        if child.is_symlink() or not child.is_file():
            raise _err("unsafe_path", "checkpoint contains a non-regular file or directory", status=409,
                       reason="unsafe_path", file=child.name)
        if child.name not in ALLOWED_FILES:
            raise _err("corrupt_checkpoint", f"checkpoint contains an unexpected file {child.name!r}", status=409,
                       reason="unexpected_file", file=child.name)
        actual_names.add(child.name)
    missing_required = sorted(n for n in REQUIRED_FILES if n not in actual_names)
    if missing_required:
        shard_missing = [n for n in missing_required if n.endswith(".safetensors")]
        if shard_missing:
            raise _err("missing_shard", f"checkpoint shard {shard_missing[0]} is missing", status=409,
                       reason="missing_shard", file=shard_missing[0])
        raise _err("corrupt_checkpoint", f"checkpoint file {missing_required[0]} is missing", status=409,
                   reason="missing_file", file=missing_required[0])
    if listed != actual_names:
        extra_listed = sorted(listed - actual_names)
        if extra_listed:
            shard_missing = [n for n in extra_listed if n.endswith(".safetensors")]
            reason = "missing_shard" if shard_missing else "missing_file"
            raise _err("missing_shard" if shard_missing else "corrupt_checkpoint",
                       f"checkpoint file {extra_listed[0]} listed in manifest is missing", status=409,
                       reason=reason, file=extra_listed[0])
        raise _err("corrupt_checkpoint", "checkpoint contains files not listed in its manifest", status=409,
                   reason="unexpected_file", extra=sorted(actual_names - listed)[:8])

    contents: dict[str, bytes] = {}
    for item in manifest["files"]:
        name = str(item["name"])
        max_b = _max_file_bytes(name)
        raw = _read_regular(path / name, max_bytes=max_b, label=name,
                            missing_code="missing_shard" if name.endswith(".safetensors") else "corrupt_checkpoint",
                            missing_reason="missing_shard" if name.endswith(".safetensors") else "missing_file")
        if len(raw) != int(item["bytes"]):
            raise _err("corrupt_checkpoint", f"checkpoint file {name} size disagrees with manifest (truncated or changed)",
                       status=409, reason="size_mismatch", file=name,
                       expected_bytes=int(item["bytes"]), actual_bytes=len(raw))
        digest = _sha256_bytes(raw)
        if digest != str(item["sha256"]):
            raise _err("corrupt_checkpoint", f"checkpoint file {name} sha256 checksum mismatch",
                       status=409, reason="checksum_mismatch", file=name,
                       expected_sha256=str(item["sha256"]), actual_sha256=digest)
        contents[name] = raw

    config_bytes = contents["config.json"]
    tok_bytes = contents["tokenizer.json"]
    config = _parse_safe_json(config_bytes, label="config.json")
    _parse_safe_json(tok_bytes, label="tokenizer.json")
    state = _parse_safe_json(contents["state.json"], label="state.json")
    if not isinstance(config, dict):
        raise _err("corrupt_checkpoint", "checkpoint config.json must be a JSON object", status=409,
                   reason="invalid_config")

    # Reuse the local registry adapter to validate config/tokenizer/model.safetensors
    # (shapes, tie rules, special ids, safe headers, memory bounds) before loading tensors.
    info = REGMOD.LocalModelRegistry().inspect_path(path, model_id=str(manifest["checkpoint_id"]))
    if not info.get("compatible"):
        reasons = list(info.get("reasons") or [])
        first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint model is incompatible"}
        code = str(first.get("code") or "invalid_checkpoint")
        detail = first.get("detail") if isinstance(first.get("detail"), Mapping) else {}
        reason = str(detail.get("reason") or code)
        if code in ("missing_weights", "missing_shard") or reason == "missing_shard":
            raise _err("missing_shard", f"checkpoint model shard is missing: {first.get('message')}", status=409,
                       reason="missing_shard", file=detail.get("shard"), registry_reason=reason)
        raise _err("corrupt_checkpoint", f"checkpoint model failed registry validation: {first.get('message')}",
                   status=409, reason=reason, registry_code=code)

    model_tensors = _load_and_check_tensors(path, bucket="model", manifest=manifest,
                                            max_bytes=MAX_MODEL_TENSORS_BYTES, registry_required=True)
    state_tensors = _load_and_check_tensors(path, bucket="state", manifest=manifest,
                                            max_bytes=MAX_STATE_TENSORS_BYTES, registry_required=False)
    checked = _validate_bundle_state(state, manifest, model_tensors, state_tensors, config_bytes)

    # Manifest model summary must agree with actual model/tensor facts.
    mm = manifest["model"]
    if mm.get("adapter_id") and info.get("adapter_id") and str(mm.get("adapter_id")) != str(info.get("adapter_id")):
        raise _err("corrupt_checkpoint", "checkpoint manifest adapter disagrees with model config", status=409,
                   reason="invalid_manifest")
    if mm.get("param_count") is not None:
        actual_params = int(sum(int(t.numel()) for t in model_tensors.values()))
        if int(mm["param_count"]) != actual_params:
            raise _err("corrupt_checkpoint", "checkpoint manifest parameter count disagrees with tensors",
                       status=409, reason="invalid_manifest")

    aux_files = {name: contents[name] for name in OPTIONAL_FILES if name in contents}
    return {
        "checkpoint_id": str(manifest["checkpoint_id"]),
        "manifest": manifest,
        "state": state,
        "config": config,
        "config_bytes": config_bytes,
        "tokenizer_bytes": tok_bytes,
        "aux_files": aux_files,
        "model_tensors": model_tensors,
        "state_tensors": state_tensors,
        "alias_map": checked["alias_map"],
    }


# ------------------------------------------------------------------ store class
class CheckpointStore:
    """Owner-private durable snapshot store below one workspace directory."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "checkpoints"
        self.snapshots_dir = self.root / "snapshots"
        self.settings_path = self.root / "settings.json"
        self._lock = _lock_for(self.root)

    def _check_root(self, *, create: bool = True) -> Path:
        for p in (self.root, self.snapshots_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "checkpoint storage directory must not be a symlink", status=409,
                           reason="unsafe_path")
        if create:
            try:
                for d in (self.root, self.snapshots_dir):
                    d.mkdir(parents=True, exist_ok=True)
                    os.chmod(d, 0o700)
            except Exception as exc:
                raise _err("save_failed", f"could not create checkpoint storage: {type(exc).__name__}",
                           status=500, reason="save_failed") from None
        if not self.snapshots_dir.is_dir():
            return self.root
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve()
            snap_r = self.snapshots_dir.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve checkpoint storage", status=409, reason="unsafe_path")
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "checkpoint storage escaped the workspace directory", status=409,
                       reason="unsafe_path")
        if snap_r != root_r and root_r not in snap_r.parents:
            raise _err("unsafe_path", "checkpoint snapshots escaped their store", status=409, reason="unsafe_path")
        return self.root

    @staticmethod
    def validate_id(checkpoint_id: Any) -> str:
        if not isinstance(checkpoint_id, str) or not CHECKPOINT_ID_RE.match(checkpoint_id):
            raise _err("invalid_request", "checkpoint id is invalid", status=400, reason="invalid_checkpoint_id")
        return checkpoint_id

    def _snapshot_path(self, checkpoint_id: str) -> Path:
        cid = self.validate_id(checkpoint_id)
        self._check_root(create=False)
        p = self.snapshots_dir / cid
        if p.is_symlink() or not p.is_dir():
            raise _err("not_found", f"checkpoint {cid!r} was not found in this private workspace", status=404,
                       reason="checkpoint_not_found", checkpoint_id=cid)
        try:
            if p.resolve().parent != self.snapshots_dir.resolve():
                raise _err("unsafe_path", "checkpoint path escaped its store", status=409, reason="unsafe_path")
        except CheckpointError:
            raise
        except Exception:
            raise _err("unsafe_path", "cannot resolve checkpoint path", status=409, reason="unsafe_path")
        return p

    # ------------------------------------------------------------- settings
    def _load_settings(self) -> dict[str, Any]:
        default_max = max(1, min(MAX_RETENTION, int(DEFAULT_RETENTION)))
        out = {"max_snapshots": default_max, "source": "default"}
        try:
            if self.settings_path.is_symlink() or not self.settings_path.is_file():
                return out
            if self.settings_path.stat().st_size > 65536:
                return out
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
            if isinstance(raw, dict) and raw.get("schema") == "glassbox.v2.checkpoint-settings" \
                    and isinstance(raw.get("max_snapshots"), int) and not isinstance(raw.get("max_snapshots"), bool):
                val = max(1, min(MAX_RETENTION, int(raw["max_snapshots"])))
                return {"max_snapshots": val, "source": "workspace"}
        except Exception:
            pass
        return out

    def set_retention(self, max_snapshots: Any, *, prune: bool = True) -> dict[str, Any]:
        if isinstance(max_snapshots, bool) or not isinstance(max_snapshots, int) \
                or max_snapshots < 1 or max_snapshots > MAX_RETENTION:
            raise _err("invalid_request", f"max_snapshots must be an integer in [1, {MAX_RETENTION}]",
                       reason="invalid_retention", field="max_snapshots", value=max_snapshots)
        with self._lock:
            self._check_root(create=True)
            payload = {
                "schema": "glassbox.v2.checkpoint-settings",
                "version": 1,
                "max_snapshots": int(max_snapshots),
                "updated_at": _now(),
            }
            try:
                WSMOD._atomic_write(self.settings_path, _json_bytes(payload), mode=0o600)
            except Exception as exc:
                raise _err("save_failed", f"could not write retention settings: {type(exc).__name__}",
                           status=500, reason="save_failed") from None
            removed = self._prune_locked(max_snapshots=int(max_snapshots)) if prune else []
            return {
                "ok": True,
                "max_snapshots": int(max_snapshots),
                "removed": removed,
                "retention": self._retention_public(),
                "checks": self.list_state()["checkpoints"],
            }

    def _retention_public(self) -> dict[str, Any]:
        st = self._load_settings()
        return {
            "max_snapshots": int(st["max_snapshots"]),
            "source": st["source"],
            "max_allowed": MAX_RETENTION,
            "policy": "on save/setting change retain the newest snapshots up to max_snapshots, preferentially preserving the best validation-loss snapshot within the limit",
            "label": "retention is a derived policy over valid snapshots; corrupt snapshots are reported but never treated as candidates",
        }

    # ------------------------------------------------------------- inspect/list
    def _list_entries_locked(self) -> list[dict[str, Any]]:
        self._check_root(create=False)
        out: list[dict[str, Any]] = []
        if not self.snapshots_dir.is_dir():
            return out
        for child in sorted(self.snapshots_dir.iterdir(), key=lambda p: p.name):
            if child.is_symlink() or not child.is_dir() or not CHECKPOINT_ID_RE.match(child.name):
                continue
            entry: dict[str, Any] = {"checkpoint_id": child.name, "valid": False}
            try:
                manifest = _read_manifest_from_dir(child, expected_id=child.name)
                total = 0
                for item in manifest["files"]:
                    p = child / str(item["name"])
                    if p.is_symlink() or not p.is_file():
                        raise _err("corrupt_checkpoint", "checkpoint file is missing", status=409,
                                   reason="missing_file", file=str(item["name"]))
                    total += int(p.stat().st_size)
                entry = self._summary_from_manifest(manifest, total_bytes=total)
            except CheckpointError as exc:
                entry.update({
                    "valid": False,
                    "error": {"code": exc.code, "reason": exc.details.get("reason"), "message": exc.message},
                    "name": child.name, "created_at": 0.0,
                })
            except Exception as exc:
                entry.update({
                    "valid": False,
                    "error": {"code": "corrupt_checkpoint", "reason": "read_failed", "message": type(exc).__name__},
                    "name": child.name, "created_at": 0.0,
                })
            out.append(entry)
        valid = [e for e in out if e.get("valid")]
        latest_id = None
        if valid:
            latest = max(valid, key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("checkpoint_id"))))
            latest_id = latest["checkpoint_id"]
        best_id = None
        val_scores = [e for e in valid if e.get("selection_metric") == "validation_loss" and e.get("selection_loss") is not None]
        pool = val_scores if val_scores else [e for e in valid if e.get("selection_loss") is not None]
        if pool:
            best = min(pool, key=lambda e: (float(e["selection_loss"]), -float(e.get("created_at") or 0.0)))
            best_id = best["checkpoint_id"]
        for e in out:
            if e.get("valid"):
                e["is_latest"] = bool(e["checkpoint_id"] == latest_id)
                e["is_best"] = bool(e["checkpoint_id"] == best_id)
        out.sort(key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("checkpoint_id"))), reverse=True)
        return out

    @staticmethod
    def _summary_from_manifest(manifest: Mapping[str, Any], *, total_bytes: int) -> dict[str, Any]:
        metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), Mapping) else {}
        model = manifest.get("model") if isinstance(manifest.get("model"), Mapping) else {}
        corpus = manifest.get("corpus") if isinstance(manifest.get("corpus"), Mapping) else {}
        split = corpus.get("split") if isinstance(corpus.get("split"), Mapping) else {}
        source = manifest.get("source") if isinstance(manifest.get("source"), Mapping) else {}
        sched = manifest.get("scheduler") if isinstance(manifest.get("scheduler"), Mapping) else {}
        opt = manifest.get("optimizer") if isinstance(manifest.get("optimizer"), Mapping) else {}
        return {
            "valid": True,
            "checkpoint_id": str(manifest["checkpoint_id"]),
            "name": str(manifest.get("name")),
            "created_at": float(manifest.get("created_at") or 0.0),
            "schema": manifest.get("schema"),
            "version": manifest.get("version"),
            "format": manifest.get("format"),
            "size_bytes": int(total_bytes),
            "source": copy.deepcopy(dict(source)),
            "lineage": copy.deepcopy(dict(manifest.get("lineage") or {})) if isinstance(manifest.get("lineage"), Mapping) else {},
            "step": metrics.get("updates_completed", source.get("step")),
            "optimizer_step": metrics.get("optimizer_step", source.get("optimizer_step")),
            "boundary": source.get("boundary"),
            "partial_accumulation": bool(source.get("partial_accumulation", False)),
            "accumulated_microbatches": source.get("accumulated_microbatches"),
            "accumulation_steps": source.get("accumulation_steps"),
            "metrics": copy.deepcopy(dict(metrics)),
            "selection_metric": metrics.get("selection_metric"),
            "selection_loss": metrics.get("selection_loss"),
            "model": {
                k: copy.deepcopy(model.get(k)) for k in (
                    "adapter_id", "family", "hidden_size", "layers", "vocab_size", "tied_embeddings",
                    "param_count", "tensor_count", "config_digest", "weights_digest",
                    "tokenizer_fingerprint", "local_training",
                )
            },
            "corpus": {
                "dataset_id": corpus.get("dataset_id"),
                "dataset_revision": corpus.get("dataset_revision"),
                "dataset_fingerprint": corpus.get("dataset_fingerprint"),
                "rows_fingerprint": corpus.get("rows_fingerprint"),
                "train_rows_fingerprint": corpus.get("train_rows_fingerprint"),
                "evaluation_rows_fingerprint": corpus.get("evaluation_rows_fingerprint"),
                "split_ready": split.get("ready_for_training") if split else None,
                "split_stale": split.get("stale") if split else None,
                "row_counts": copy.deepcopy(split.get("row_counts")) if split else None,
                "transforms_count": len(corpus.get("transforms") or []),
                "filters_count": len(corpus.get("filters") or []),
            },
            "scheduler": {"step": sched.get("step"), "schedule": copy.deepcopy(sched.get("schedule"))},
            "optimizer": {
                "groups": len(opt.get("groups") or []),
                "state_bytes": opt.get("state_bytes"),
                "optimizer": opt.get("config", {}).get("optimizer") if isinstance(opt.get("config"), Mapping) else None,
            },
            "rng": {"has_cpu_rng_state": bool((manifest.get("rng") or {}).get("cpu_rng_state_hex"))},
            "dropout": copy.deepcopy(dict(manifest.get("dropout") or {})) if isinstance(manifest.get("dropout"), Mapping) else {},
            "files": copy.deepcopy(list(manifest.get("files") or [])),
            "aliases": {
                "tied_shared": bool((manifest.get("alias_map") or {}).get("tied_shared")),
                "storage_alias_groups": copy.deepcopy((manifest.get("alias_map") or {}).get("storage_alias_groups") or []),
            },
            "labels": copy.deepcopy(dict(manifest.get("labels") or {})) if isinstance(manifest.get("labels"), Mapping) else {},
        }

    def disk_preview(self, *, next_estimate_bytes: int | None = None) -> dict[str, Any]:
        with self._lock:
            entries = self._list_entries_locked()
            total = int(sum(int(e.get("size_bytes") or 0) for e in entries))
            by_file: dict[str, int] = {}
            for e in entries:
                if not e.get("valid"):
                    continue
                for f in e.get("files") or []:
                    by_file[str(f.get("name"))] = by_file.get(str(f.get("name")), 0) + int(f.get("bytes") or 0)
            usage = None
            try:
                target = self.root if self.root.exists() else self.workspace_dir
                du = shutil.disk_usage(str(target))
                usage = {"total_bytes": int(du.total), "used_bytes": int(du.used), "free_bytes": int(du.free)}
            except Exception:
                usage = None
            ret = self._load_settings()
            estimate = int(next_estimate_bytes) if next_estimate_bytes is not None else (
                max((int(e.get("size_bytes") or 0) for e in entries if e.get("valid")), default=0) or None
            )
            return {
                "count": len([e for e in entries if e.get("valid")]),
                "corrupt_count": len([e for e in entries if not e.get("valid")]),
                "total_snapshot_bytes": total,
                "bytes_by_file": by_file,
                "max_snapshots": int(ret["max_snapshots"]),
                "remaining_slots": max(0, int(ret["max_snapshots"]) - len([e for e in entries if e.get("valid")])),
                "estimated_next_snapshot_bytes": estimate,
                "disk": usage,
                "label": "derived byte counts from validated snapshot files; estimated next save uses the largest existing snapshot or the current job estimate; free/used space comes from the local filesystem",
            }

    def list_state(self, *, next_estimate_bytes: int | None = None) -> dict[str, Any]:
        with self._lock:
            entries = self._list_entries_locked()
            latest = next((e["checkpoint_id"] for e in entries if e.get("is_latest")), None)
            best = next((e["checkpoint_id"] for e in entries if e.get("is_best")), None)
            disk = self.disk_preview(next_estimate_bytes=next_estimate_bytes)
            return {
                "ok": True,
                "schema": CHECKPOINT_SCHEMA,
                "version": CHECKPOINT_VERSION,
                "checkpoints": entries,
                "latest_checkpoint_id": latest,
                "best_checkpoint_id": best,
                "retention": self._retention_public(),
                "disk_preview": disk,
                "labels": copy.deepcopy(LABELS),
            }

    def resolve_checkpoint_id(self, *, checkpoint_id: Any = None, which: Any = None) -> str:
        if checkpoint_id is not None:
            return self.validate_id(checkpoint_id)
        if which is None:
            which = "latest"
        if which not in ("latest", "best"):
            raise _err("invalid_request", "which must be 'latest' or 'best'", reason="invalid_request", field="which")
        with self._lock:
            entries = [e for e in self._list_entries_locked() if e.get("valid")]
            if not entries:
                raise _err("not_found", "no valid saved checkpoints exist in this workspace", status=404,
                           reason="no_checkpoints")
            if which == "latest":
                return max(entries, key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("checkpoint_id"))))["checkpoint_id"]
            val_scores = [e for e in entries if e.get("selection_metric") == "validation_loss" and e.get("selection_loss") is not None]
            pool = val_scores if val_scores else [e for e in entries if e.get("selection_loss") is not None]
            if not pool:
                raise _err("invalid_state", "no checkpoint stores a finite selection metric", status=409,
                           reason="no_selection_metric")
            return min(pool, key=lambda e: (float(e["selection_loss"]), -float(e.get("created_at") or 0.0)))["checkpoint_id"]

    def load_snapshot(self, checkpoint_id: Any) -> dict[str, Any]:
        cid = self.validate_id(checkpoint_id)
        with self._lock:
            path = self._snapshot_path(cid)
            bundle = _validate_checkpoint_dir(path, expected_id=cid)
            bundle["path"] = path
            return bundle

    def get_public(self, checkpoint_id: Any) -> dict[str, Any]:
        cid = self.validate_id(checkpoint_id)
        with self._lock:
            path = self._snapshot_path(cid)
            manifest = _read_manifest_from_dir(path, expected_id=cid)
            total = 0
            for item in manifest["files"]:
                p = path / str(item["name"])
                if p.is_symlink() or not p.is_file():
                    raise _err("corrupt_checkpoint", "checkpoint file is missing", status=409,
                               reason="missing_file", file=str(item["name"]))
                total += int(p.stat().st_size)
            return {
                "ok": True,
                "schema": CHECKPOINT_SCHEMA,
                "version": CHECKPOINT_VERSION,
                "checkpoint": self._summary_from_manifest(manifest, total_bytes=total),
                "manifest": copy.deepcopy(manifest),
                "labels": copy.deepcopy(LABELS),
            }

    # ------------------------------------------------------------- save/delete
    def _allocate_id(self, name: str) -> str:
        for _ in range(50):
            cid = f"ckpt-{_slugify(name)}-{uuid.uuid4().hex[:10]}"
            if CHECKPOINT_ID_RE.match(cid) and not (self.snapshots_dir / cid).exists() \
                    and not (self.snapshots_dir / cid).is_symlink():
                return cid
        return f"ckpt-{uuid.uuid4().hex[:16]}"

    def save_job(self, job: Any, *, name: Any = None, retention: bool = True) -> dict[str, Any]:
        with job.model_lock:
            with job._state_lock:
                if job._busy_op is not None:
                    raise _err("busy", "training job is busy with another operation", status=409, reason="job_busy")
                job._busy_op = "checkpoint_save"
            try:
                with job._state_lock:
                    step = int(job.updates_completed)
                    clean_name = _clean_name(name if name is not None else f"{job._named()} · step {step}")
                    payload = _build_save_payload(job, name=clean_name)
                    return self._write_snapshot(payload, retention=retention)
            finally:
                with job._state_lock:
                    job._busy_op = None

    def _write_snapshot(self, payload: Mapping[str, Any], *, retention: bool = True) -> dict[str, Any]:
        with self._lock:
            snapshots_dir = self._check_root(create=True) / "snapshots"
            name = str(payload["name"])
            cid = self._allocate_id(name)
            created_at = _now()
            staging: Path | None = None
            final: Path | None = None
            try:
                staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(snapshots_dir)))
                os.chmod(staging, 0o700)
                config_bytes = payload["config_bytes"]
                tokenizer_bytes = payload["tokenizer_bytes"]
                aux_files = payload["aux_files"]
                model_tensors = payload["model_tensors"]
                state_tensors = payload["state_tensors"]
                alias_map = payload["alias_map"]
                state = copy.deepcopy(payload["state"])
                state["checkpoint_id"] = cid
                state_bytes = _json_bytes(state)

                WSMOD._atomic_write(staging / "config.json", config_bytes, mode=0o600)
                WSMOD._atomic_write(staging / "tokenizer.json", tokenizer_bytes, mode=0o600)
                for aux_name, raw in aux_files.items():
                    WSMOD._atomic_write(staging / aux_name, raw, mode=0o600)

                model_path = staging / "model.safetensors"
                save_file({k: v.detach().to("cpu").contiguous() for k, v in sorted(model_tensors.items())},
                          str(model_path))
                os.chmod(model_path, 0o600)
                _fsync_file(model_path)
                state_path = staging / "state_tensors.safetensors"
                save_file({k: v.detach().to("cpu").contiguous() for k, v in sorted(state_tensors.items())},
                          str(state_path),
                          metadata={"format": "glassbox-checkpoint-state", "schema": CHECKPOINT_SCHEMA,
                                    "version": str(CHECKPOINT_VERSION)})
                os.chmod(state_path, 0o600)
                _fsync_file(state_path)
                WSMOD._atomic_write(staging / "state.json", state_bytes, mode=0o600)

                file_entries = []
                for fname in sorted(set(REQUIRED_FILES) | set(aux_files.keys())):
                    if fname in ("state.json",):
                        raw = state_bytes
                    elif fname in ("config.json", "tokenizer.json"):
                        raw = config_bytes if fname == "config.json" else tokenizer_bytes
                    elif fname in aux_files:
                        raw = aux_files[fname]
                    else:
                        raw = (staging / fname).read_bytes()
                    file_entries.append({"name": fname, "bytes": len(raw), "sha256": _sha256_bytes(raw)})

                model_specs = {str(k): _tensor_spec(v) for k, v in sorted(model_tensors.items())}
                state_specs = {str(k): _tensor_spec(v) for k, v in sorted(state_tensors.items())}
                boundary = str(payload["boundary"])
                partial = bool(payload["partial_accumulation"])
                manifest = {
                    "schema": CHECKPOINT_SCHEMA,
                    "version": CHECKPOINT_VERSION,
                    "min_reader_version": 1,
                    "checkpoint_id": cid,
                    "name": name,
                    "created_at": created_at,
                    "format": "glassbox-checkpoint-directory",
                    "files": file_entries,
                    "source": {
                        "kind": "training_job_snapshot",
                        "job_id": state.get("job", {}).get("job_id"),
                        "status": state.get("job", {}).get("status"),
                        "step": state.get("job", {}).get("progress", {}).get("updates_completed"),
                        "optimizer_step": state.get("job", {}).get("progress", {}).get("scheduler_step"),
                        "boundary": boundary,
                        "partial_accumulation": partial,
                        "accumulated_microbatches": int(payload["accumulated_microbatches"]),
                        "accumulation_steps": int(payload["accumulation_steps"]),
                        "save_boundary": (
                            "paused clean update boundary with partial accumulation preserved exactly"
                            if partial else "clean update boundary (no pending/uncommitted optimizer step)"
                        ),
                    },
                    "lineage": copy.deepcopy(state.get("checkpoint", {}).get("lineage") or {}),
                    "model": copy.deepcopy(payload["model_summary"]),
                    "alias_map": copy.deepcopy(alias_map),
                    "corpus": copy.deepcopy(payload["corpus"]),
                    "transforms": copy.deepcopy(payload["corpus"].get("transforms") or []),
                    "split": copy.deepcopy(payload["corpus"].get("split")),
                    "metrics": copy.deepcopy(payload["metrics"]),
                    "optimizer": {
                        "config": copy.deepcopy(state.get("optimizer", {}).get("config")),
                        "groups": copy.deepcopy(state.get("optimizer", {}).get("groups")),
                        "global_step": state.get("optimizer", {}).get("global_step"),
                        "param_steps_count": len(state.get("optimizer", {}).get("param_steps") or {}),
                        "state_bytes": state.get("optimizer", {}).get("state_bytes"),
                        "accumulated_microbatches": len(state.get("optimizer", {}).get("microbatches") or []),
                        "accumulation_steps": int((state.get("optimizer", {}).get("config") or {}).get("accumulation_steps", 1)),
                        "accum_denominator": state.get("optimizer", {}).get("accum_denominator"),
                    },
                    "scheduler": copy.deepcopy(state.get("scheduler") or {}),
                    "rng": copy.deepcopy(state.get("rng") or {}),
                    "dropout": copy.deepcopy(state.get("dropout") or {}),
                    "tensors": {"model": model_specs, "state": state_specs},
                    "tensor_counts": {
                        "model": len(model_specs), "state": len(state_specs),
                        "params": int(sum(int(v["numel"]) for v in model_specs.values())),
                    },
                    "labels": copy.deepcopy(LABELS),
                    "reproducibility_limits": [
                        "exact resume matches deterministic CPU training with the same torch build, thread count and device; floating-point rounding may differ across hardware/backends/threads or library versions",
                        "resume requires the active model architecture/config/tokenizer and the local corpus split fingerprints to match this snapshot; missing shards, changed/stale datasets or bad shapes are refused before any active state is replaced",
                        "portable weights exports intentionally omit optimizer/scheduler/cursor/job state and private sample/prompt/row text, so resume and training provenance beyond model weights are not possible from a portable export",
                        "no live autograd graph is serialized; saves are accepted only at clean paused/completed boundaries with any partial gradient accumulation stored explicitly",
                    ],
                }
                WSMOD._atomic_write(staging / "manifest.json", _json_bytes(manifest), mode=0o600)

                # Validate the complete staged snapshot (hashes, registry, shapes, state semantics) before visibility.
                _validate_checkpoint_dir(staging, expected_id=cid)
                final = snapshots_dir / cid
                if final.exists() or final.is_symlink():
                    raise _err("conflict", "checkpoint id collided", status=409, reason="checkpoint_exists")
                os.rename(staging, final)
                staging = None
                os.chmod(final, 0o700)
                _fsync_dir(snapshots_dir)
                pruned: list[str] = []
                if retention:
                    pruned = self._prune_locked(max_snapshots=self._load_settings()["max_snapshots"],
                                                protect={cid})
                entries = self._list_entries_locked()
                summary = next((e for e in entries if e.get("checkpoint_id") == cid), None)
                if summary is None:
                    summary = self._summary_from_manifest(manifest, total_bytes=sum(int(f["bytes"]) for f in file_entries))
                return {
                    "ok": True,
                    "schema": CHECKPOINT_SCHEMA,
                    "version": CHECKPOINT_VERSION,
                    "saved": True,
                    "checkpoint": copy.deepcopy(summary),
                    "checkpoint_id": cid,
                    "name": name,
                    "source": copy.deepcopy(manifest["source"]),
                    "pruned": pruned,
                    "retention": self._retention_public(),
                    "disk_preview": self.disk_preview(),
                    "labels": copy.deepcopy(LABELS),
                }
            except CheckpointError:
                if staging is not None:
                    try:
                        WSMOD.remove_tree_within(staging, snapshots_dir)
                    except Exception:
                        pass
                raise
            except Exception as exc:
                if staging is not None:
                    try:
                        WSMOD.remove_tree_within(staging, snapshots_dir)
                    except Exception:
                        pass
                raise _err("save_failed",
                           f"could not save checkpoint ({type(exc).__name__}); existing snapshots were left unchanged",
                           status=500, reason="save_failed", error_type=type(exc).__name__) from None

    def _prune_locked(self, *, max_snapshots: int, protect: set[str] | None = None) -> list[str]:
        entries = [e for e in self._list_entries_locked() if e.get("valid")]
        if len(entries) <= int(max_snapshots):
            return []
        by_newest = sorted(entries, key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("checkpoint_id"))),
                           reverse=True)
        protect = set(protect or set())
        keep: list[str] = []
        for cid in protect:
            if len(keep) < int(max_snapshots) and any(str(e["checkpoint_id"]) == cid for e in entries):
                keep.append(cid)
        if by_newest and len(keep) < int(max_snapshots) and str(by_newest[0]["checkpoint_id"]) not in keep:
            keep.append(str(by_newest[0]["checkpoint_id"]))
        val_scores = [e for e in entries if e.get("selection_metric") == "validation_loss" and e.get("selection_loss") is not None]
        pool = val_scores if val_scores else [e for e in entries if e.get("selection_loss") is not None]
        best_id = None
        if pool and best_id is None:
            best = min(pool, key=lambda e: (float(e["selection_loss"]), -float(e.get("created_at") or 0.0)))
            best_id = str(best["checkpoint_id"])
        if best_id and best_id not in keep and len(keep) < int(max_snapshots):
            keep.append(best_id)
        for e in by_newest:
            if len(keep) >= int(max_snapshots):
                break
            cid = str(e["checkpoint_id"])
            if cid not in keep:
                keep.append(cid)
        removed: list[str] = []
        for e in by_newest:
            cid = str(e["checkpoint_id"])
            if cid in keep:
                continue
            p = self.snapshots_dir / cid
            try:
                WSMOD.remove_tree_within(p, self.snapshots_dir)
                removed.append(cid)
            except Exception:
                pass
        if removed:
            _fsync_dir(self.snapshots_dir)
        return removed

    def delete(self, checkpoint_id: Any) -> dict[str, Any]:
        cid = self.validate_id(checkpoint_id)
        with self._lock:
            self._check_root(create=False)
            p = self._snapshot_path(cid)
            try:
                WSMOD.remove_tree_within(p, self.snapshots_dir)
                _fsync_dir(self.snapshots_dir)
            except Exception as exc:
                raise _err("delete_failed", f"could not delete checkpoint: {type(exc).__name__}", status=500,
                           reason="delete_failed") from None
            return {
                "ok": True,
                "deleted": True,
                "checkpoint_id": cid,
                "state": self.list_state(),
                "labels": {"delete": "explicit owner action removed this checkpoint directory; other snapshots and active model/jobs are untouched"},
            }

    # ------------------------------------------------------------- portable export
    def export_manifest(self, checkpoint_id: Any) -> dict[str, Any]:
        cid = self.validate_id(checkpoint_id)
        with self._lock:
            bundle = self.load_snapshot(cid)
            manifest = bundle["manifest"]
            provenance = self._portable_provenance(bundle)
            return {
                "ok": True,
                "schema": WEIGHTS_EXPORT_SCHEMA,
                "version": WEIGHTS_EXPORT_VERSION,
                "format": "glassbox-checkpoint-weights-zip",
                "checkpoint_id": cid,
                "provenance": provenance,
                "files": copy.deepcopy(provenance["files"]),
                "text_included": False,
                "download": f"/api/checkpoints/{cid}/export",
                "labels": {
                    "portable": LABELS["portable"],
                    "text": "no prompts, continuations, rows, edit-log text, optimizer state or job logs are included; provenance carries checksums and numeric training metadata only",
                },
            }

    def _portable_provenance(self, bundle: Mapping[str, Any]) -> dict[str, Any]:
        manifest = bundle["manifest"]
        state = bundle["state"]
        model_meta = manifest.get("model") if isinstance(manifest.get("model"), Mapping) else {}
        metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), Mapping) else {}
        model_tensors = bundle["model_tensors"]
        files = []
        for fname in sorted({"config.json", "tokenizer.json", "model.safetensors"} | set(bundle["aux_files"].keys())):
            if fname == "config.json":
                raw = bundle["config_bytes"]
            elif fname == "tokenizer.json":
                raw = bundle["tokenizer_bytes"]
            elif fname in bundle["aux_files"]:
                raw = bundle["aux_files"][fname]
            else:
                raw = (Path(bundle["path"]) / fname).read_bytes()
            files.append({"name": fname, "bytes": len(raw), "sha256": _sha256_bytes(raw)})
        provenance = {
            "schema": WEIGHTS_EXPORT_SCHEMA,
            "version": WEIGHTS_EXPORT_VERSION,
            "format": "glassbox-checkpoint-weights-zip",
            "created_at": _now(),
            "source": {"checkpoint_id": str(manifest["checkpoint_id"])},
            "files": files,
            "tensors": {str(k): _tensor_spec(v) for k, v in sorted(model_tensors.items())},
            "alias_map": copy.deepcopy(bundle["alias_map"]),
            "model": {
                "config_digest": _sha256_bytes(bundle["config_bytes"]),
                "weights_digest": model_meta.get("weights_digest"),
                "tokenizer_fingerprint": model_meta.get("tokenizer_fingerprint"),
                "adapter_id": model_meta.get("adapter_id"),
                "family": model_meta.get("family"),
                "hidden_size": model_meta.get("hidden_size"),
                "layers": model_meta.get("layers"),
                "vocab_size": model_meta.get("vocab_size"),
                "tied_embeddings": model_meta.get("tied_embeddings"),
                "param_count": model_meta.get("param_count"),
                "tensor_count": model_meta.get("tensor_count"),
            },
            "training": {
                "updates_completed": metrics.get("updates_completed"),
                "optimizer_step": metrics.get("optimizer_step"),
                "batches_used": metrics.get("batches_used"),
                "tokens_used": metrics.get("tokens_used"),
                "last_train_loss": metrics.get("last_train_loss"),
                "last_validation_loss": metrics.get("last_validation_loss"),
                "selection_metric": metrics.get("selection_metric"),
                "selection_loss": metrics.get("selection_loss"),
                "dataset_id": (manifest.get("corpus") or {}).get("dataset_id"),
                "dataset_fingerprint": (manifest.get("corpus") or {}).get("dataset_fingerprint"),
                "label": "numeric training provenance only; no dataset rows, prompts or samples are present",
            },
            "included": sorted({"config.json", "tokenizer.json", "model.safetensors", "provenance.json"} | set(bundle["aux_files"].keys())),
            "excluded_by_default": ["state.json", "state_tensors.safetensors", "optimizer_moments", "scheduler_state", "batch_cursor", "sampler_generators", "prompts", "sample_continuations", "raw_rows", "metrics_history_text", "edit_log"],
            "labels": copy.deepcopy(LABELS),
        }
        return provenance

    def export_zip(self, checkpoint_id: Any) -> bytes:
        cid = self.validate_id(checkpoint_id)
        with self._lock:
            bundle = self.load_snapshot(cid)
            provenance = self._portable_provenance(bundle)
            payloads: dict[str, bytes] = {
                "config.json": bundle["config_bytes"],
                "tokenizer.json": bundle["tokenizer_bytes"],
                "model.safetensors": (Path(bundle["path"]) / "model.safetensors").read_bytes(),
                "provenance.json": _json_bytes(provenance),
            }
            for name, raw in bundle["aux_files"].items():
                payloads[name] = raw
            total = sum(len(v) for v in payloads.values())
            if total > MAX_ZIP_UNCOMPRESSED:
                raise _err("oversized", f"portable weights export would be {total} bytes; limit is {MAX_ZIP_UNCOMPRESSED}",
                           status=413, reason="export_too_large", max_bytes=MAX_ZIP_UNCOMPRESSED)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name in sorted(payloads):
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o600 << 16
                    zf.writestr(info, payloads[name])
            return buf.getvalue()

    def validate_portable_zip(self, raw: bytes) -> dict[str, Any]:
        if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
            raise _err("invalid_request", "portable weights upload is empty", reason="empty_upload")
        if len(raw) > MAX_ZIP_BYTES:
            raise _err("oversized", f"portable weights upload is {len(raw)} bytes; limit is {MAX_ZIP_BYTES}",
                       status=413, reason="file_too_large", max_bytes=MAX_ZIP_BYTES)
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw), "r")
        except Exception as exc:
            raise _err("invalid_weights_export", f"upload is not a readable zip archive: {type(exc).__name__}",
                       status=409, reason="invalid_zip")
        with zf:
            infos = zf.infolist()
            if len(infos) > len(PORTABLE_ALLOWED) + 4:
                raise _err("invalid_weights_export", "upload contains too many zip entries", status=409,
                           reason="unexpected_file")
            names: set[str] = set()
            total_uncompressed = 0
            files: dict[str, bytes] = {}
            for info in infos:
                name = info.filename
                if (not isinstance(name, str) or not name or "/" in name or "\\" in name or ".." in name
                        or name.startswith(".") or name != Path(name).name):
                    raise _err("unsafe_path", "portable weights archive contains an unsafe path", status=409,
                               reason="unsafe_path", file=str(name)[:120])
                if name in names:
                    raise _err("invalid_weights_export", "portable weights archive contains duplicate entries",
                               status=409, reason="invalid_zip", file=name)
                names.add(name)
                if name not in PORTABLE_ALLOWED:
                    raise _err("invalid_weights_export", f"unexpected file {name!r} is not allowed in portable weights",
                               status=409, reason="unexpected_file", file=name)
                low = name.lower()
                if any(low.endswith(ext) for ext in _UNSAFE_EXTENSIONS):
                    raise _err("unsafe_payload", "executable/pickle payloads are not allowed in portable weights",
                               status=409, reason="unsafe_payload", file=name)
                if info.is_dir():
                    raise _err("invalid_weights_export", "portable weights archive must not contain directories",
                               status=409, reason="invalid_zip")
                size = int(info.file_size)
                total_uncompressed += size
                if size > MAX_ZIP_UNCOMPRESSED or total_uncompressed > MAX_ZIP_UNCOMPRESSED:
                    raise _err("oversized", "portable weights archive expands beyond the configured bound",
                               status=413, reason="file_too_large", file=name)
                try:
                    data = zf.read(info)
                except Exception as exc:
                    raise _err("invalid_weights_export",
                               f"portable weights archive entry could not be read: {type(exc).__name__}",
                               status=409, reason="invalid_zip", file=name) from None
                if len(data) != size:
                    raise _err("invalid_weights_export", "portable weights archive entry size changed while reading",
                               status=409, reason="size_mismatch", file=name)
                if any(data.startswith(magic) for magic in _UNSAFE_MAGIC):
                    raise _err("unsafe_payload", "pickle/executable magic bytes are not allowed in portable weights",
                               status=409, reason="unsafe_payload", file=name)
                files[name] = data
            missing = [n for n in PORTABLE_REQUIRED if n not in files]
            if missing:
                raise _err("invalid_weights_export", f"portable weights archive is missing {missing[0]}", status=409,
                           reason="missing_shard" if missing[0] == "model.safetensors" else "missing_file",
                           file=missing[0])
            provenance = _parse_safe_json(files["provenance.json"], label="provenance.json")
            if not isinstance(provenance, dict):
                raise _err("invalid_weights_export", "portable weights provenance must be a JSON object", status=409,
                           reason="invalid_provenance")
            if provenance.get("schema") != WEIGHTS_EXPORT_SCHEMA:
                raise _err("incompatible_checkpoint",
                           f"portable weights schema {provenance.get('schema')!r} is not supported",
                           status=409, reason="incompatible_schema", found_schema=provenance.get("schema"),
                           supported_schema=WEIGHTS_EXPORT_SCHEMA)
            if isinstance(provenance.get("version"), bool) or provenance.get("version") != WEIGHTS_EXPORT_VERSION:
                raise _err("incompatible_checkpoint",
                           f"portable weights version {provenance.get('version')!r} is not supported (expected {WEIGHTS_EXPORT_VERSION})",
                           status=409, reason="incompatible_version", found_version=provenance.get("version"),
                           supported_version=WEIGHTS_EXPORT_VERSION)
            fentries = provenance.get("files")
            if not isinstance(fentries, list) or not fentries:
                raise _err("invalid_weights_export", "portable weights provenance has no file checksums", status=409,
                           reason="invalid_provenance")
            seen = set()
            for item in fentries:
                if not isinstance(item, Mapping):
                    raise _err("invalid_weights_export", "portable weights file entry is malformed", status=409,
                               reason="invalid_provenance")
                name = item.get("name")
                if not isinstance(name, str) or name not in PORTABLE_ALLOWED or name in seen:
                    raise _err("invalid_weights_export", "portable weights file entry is malformed", status=409,
                               reason="invalid_provenance")
                seen.add(name)
                if name not in files:
                    raise _err("invalid_weights_export", f"portable weights checksum lists missing file {name}",
                               status=409, reason="missing_shard" if name == "model.safetensors" else "missing_file",
                               file=name)
                if int(item.get("bytes", -1)) != len(files[name]):
                    raise _err("invalid_weights_export", f"portable weights file {name} size mismatch", status=409,
                               reason="size_mismatch", file=name)
                if str(item.get("sha256")) != _sha256_bytes(files[name]):
                    raise _err("invalid_weights_export", f"portable weights file {name} checksum mismatch", status=409,
                               reason="checksum_mismatch", file=name)
            expected_required = {"config.json", "tokenizer.json", "model.safetensors"}
            if not expected_required.issubset(seen) or seen != (set(files.keys()) - {"provenance.json"}):
                raise _err("invalid_weights_export", "portable weights provenance file list is incomplete or extra",
                           status=409, reason="invalid_provenance")
            config = _parse_safe_json(files["config.json"], label="config.json")
            _parse_safe_json(files["tokenizer.json"], label="tokenizer.json")
            if not isinstance(config, dict):
                raise _err("invalid_weights_export", "portable weights config.json is not an object", status=409,
                           reason="invalid_config")
            # Materialize in a private staging dir inside the checkpoint root, validate via registry.
            root = self._check_root(create=True)
            staging = Path(tempfile.mkdtemp(prefix=".import-", dir=str(root)))
            os.chmod(staging, 0o700)
            try:
                for name, data in files.items():
                    if name == "provenance.json":
                        continue
                    WSMOD._atomic_write(staging / name, data, mode=0o600)
                info = REGMOD.LocalModelRegistry().inspect_path(staging, model_id="portable-weights")
                if not info.get("compatible"):
                    reasons = list(info.get("reasons") or [])
                    first = reasons[0] if reasons else {"code": "incompatible_model", "message": "weights are incompatible"}
                    detail = first.get("detail") if isinstance(first.get("detail"), Mapping) else {}
                    raise _err("invalid_weights_export",
                               f"portable weights failed model validation: {first.get('message')}", status=409,
                               reason=str(detail.get("reason") or first.get("code") or "invalid_model"),
                               registry_code=first.get("code"))
                model_tensors = load_file(str(staging / "model.safetensors"), device="cpu")
                expected_specs = provenance.get("tensors")
                if not isinstance(expected_specs, Mapping):
                    raise _err("invalid_weights_export", "portable weights provenance has no tensor manifest",
                               status=409, reason="invalid_provenance")
                if set(model_tensors.keys()) != set(str(k) for k in expected_specs.keys()):
                    raise _err("invalid_weights_export", "portable weights tensor keys disagree with provenance",
                               status=409, reason="unexpected_tensor_keys")
                for key, spec in expected_specs.items():
                    t = model_tensors[str(key)]
                    if not isinstance(spec, Mapping) or list(t.shape) != list(spec.get("shape") or []) \
                            or _dtype_code(t) != str(spec.get("dtype")):
                        raise _err("invalid_weights_export", "portable weights tensor shape/dtype disagrees with provenance",
                                   status=409, reason="shape_mismatch", tensor=str(key))
                    _check_finite_tensor(t, str(key))
                alias_map = provenance.get("alias_map")
                _validate_alias_map(alias_map, model_tensors)
                model_meta = provenance.get("model")
                if not isinstance(model_meta, Mapping):
                    raise _err("invalid_weights_export", "portable weights provenance has no model summary",
                               status=409, reason="invalid_provenance")
                if str(model_meta.get("config_digest")) != _sha256_bytes(files["config.json"]):
                    raise _err("invalid_weights_export", "portable weights config digest mismatch", status=409,
                               reason="checksum_mismatch", file="config.json")
                wdigest = BUILDERMOD.weight_digest(model_tensors)
                if model_meta.get("weights_digest") and str(model_meta.get("weights_digest")) != wdigest:
                    raise _err("invalid_weights_export", "portable weights digest mismatch", status=409,
                               reason="checksum_mismatch", file="model.safetensors")
                # Verify tokenizer loads and matches provenance fingerprint.
                try:
                    from .tokenizer import Tok
                    tmp_tok = Tok(staging)
                    tok_fp = BATCHMOD._active_tokenizer_fingerprint(tmp_tok)[0]
                except Exception as exc:
                    raise _err("invalid_weights_export", f"portable weights tokenizer could not be loaded: {type(exc).__name__}",
                               status=409, reason="invalid_tokenizer") from None
                if model_meta.get("tokenizer_fingerprint") and str(model_meta.get("tokenizer_fingerprint")) != str(tok_fp):
                    raise _err("invalid_weights_export", "portable weights tokenizer fingerprint disagrees with provenance",
                               status=409, reason="tokenizer_mismatch")
                return {
                    "provenance": provenance,
                    "config": config,
                    "config_bytes": files["config.json"],
                    "tokenizer_bytes": files["tokenizer.json"],
                    "model_tensors": {str(k): v.detach().to("cpu").contiguous() for k, v in model_tensors.items()},
                    "alias_map": alias_map,
                    "tokenizer_fingerprint": tok_fp,
                    "training": copy.deepcopy(provenance.get("training") or {}),
                    "model_meta": copy.deepcopy(model_meta),
                    "bytes": len(files["model.safetensors"]),
                }
            except CheckpointError:
                raise
            except Exception as exc:
                raise _err("invalid_weights_export", f"portable weights validation failed: {type(exc).__name__}",
                           status=409, reason="invalid_weights_export") from None
            finally:
                try:
                    WSMOD.remove_tree_within(staging, root)
                except Exception:
                    pass


# ------------------------------------------------------------- active compatibility
_CORE_CONFIG_FIELDS = (
    "model_type", "hidden_size", "num_attention_heads", "num_key_value_heads",
    "num_hidden_layers", "intermediate_size", "vocab_size", "max_position_embeddings",
    "tie_word_embeddings",
)


def _config_core(config: Mapping[str, Any]) -> dict[str, Any]:
    c = dict(config or {})
    h = c.get("num_attention_heads")
    out = {k: c.get(k) for k in _CORE_CONFIG_FIELDS}
    if out.get("num_key_value_heads") is None:
        out["num_key_value_heads"] = h
    if out.get("tie_word_embeddings") is None:
        out["tie_word_embeddings"] = True
    return out


def _assert_active_compatible(runtime: Any, *, config: Mapping[str, Any],
                             model_tensors: Mapping[str, torch.Tensor],
                             alias_map: Mapping[str, Any],
                             expected_tokenizer_fingerprint: str | None = None,
                             expected_family: str | None = None) -> dict[str, Any]:
    model = getattr(runtime, "model", None)
    tok = getattr(runtime, "tok", None)
    if getattr(runtime, "model_state", "loaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model and tokenizer before restoring checkpoint weights",
                   status=409, reason="model_unloaded")
    active_cfg = getattr(model, "cfg", {}) or {}
    if _config_core(active_cfg) != _config_core(config):
        raise _err("incompatible_checkpoint",
                   "checkpoint model architecture/config does not match the active model; load a compatible model first",
                   status=409, reason="model_config_mismatch",
                   active=_config_core(active_cfg), checkpoint=_config_core(config))
    if expected_family and str(getattr(model, "family", "")) != str(expected_family):
        raise _err("incompatible_checkpoint", "checkpoint model family does not match the active model",
                   status=409, reason="model_family_mismatch",
                   active=getattr(model, "family", None), checkpoint=expected_family)
    live_W = getattr(model, "W", {}) or {}
    if sorted(live_W.keys()) != sorted(model_tensors.keys()):
        missing = sorted(set(model_tensors.keys()) - set(live_W.keys()))
        extra = sorted(set(live_W.keys()) - set(model_tensors.keys()))
        raise _err("incompatible_checkpoint", "checkpoint weight tensor set does not match the active model",
                   status=409, reason="weight_key_mismatch", missing=missing[:8], extra=extra[:8])
    for name, live_t in live_W.items():
        t = model_tensors[name]
        if tuple(live_t.shape) != tuple(t.shape):
            raise _err("incompatible_checkpoint", f"checkpoint tensor {name!r} shape does not match the active model",
                       status=409, reason="shape_mismatch", tensor=name,
                       active_shape=[int(x) for x in live_t.shape],
                       checkpoint_shape=[int(x) for x in t.shape])
    # Shared-storage alias layout must match so aliases stay preserved.
    live_meta = OPTMOD._build_model_meta(model)
    live_groups = sorted(sorted(str(a) for a in g["aliases"]) for g in live_meta["groups"] if len(g["aliases"]) > 1)
    cp_groups = sorted(sorted(str(a) for a in g["aliases"]) for g in alias_map["groups"] if len(g["aliases"]) > 1)
    if live_groups != cp_groups:
        raise _err("incompatible_checkpoint", "checkpoint shared-storage alias layout does not match the active model",
                   status=409, reason="alias_layout_mismatch")
    tokenizer_fp = None
    try:
        tokenizer_fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
    except Exception:
        tokenizer_fp = None
    if expected_tokenizer_fingerprint is not None and str(tokenizer_fp) != str(expected_tokenizer_fingerprint):
        raise _err("incompatible_checkpoint",
                   "checkpoint tokenizer fingerprint does not match the active tokenizer",
                   status=409, reason="tokenizer_mismatch",
                   active_tokenizer_fingerprint=tokenizer_fp,
                   checkpoint_tokenizer_fingerprint=expected_tokenizer_fingerprint)
    return {"tokenizer_fingerprint": tokenizer_fp, "live_meta": live_meta}


def _copy_model_tensors_into_live(model: Any, model_tensors: Mapping[str, torch.Tensor]) -> int:
    """Copy validated tensors into live model.W preserving existing alias objects."""
    live_W = getattr(model, "W", {})
    for name, t in model_tensors.items():
        live = live_W.get(name)
        if not isinstance(live, torch.Tensor):
            raise _err("invalid_state", f"active model tensor {name!r} is missing", status=409, reason="missing_tensor")
        if list(live.shape) != list(t.shape):
            raise _err("shape_mismatch", f"active tensor {name!r} shape changed", status=409,
                       reason="shape_mismatch", tensor=name)
        live.copy_(t.detach().to(dtype=live.dtype, device=live.device))
    return int(len(model_tensors))


def _restore_rng_from_state(state: Mapping[str, Any], *, apply: bool = True) -> bytes:
    raw = _rng_hex_validate(((state.get("rng") or {}) if isinstance(state.get("rng"), Mapping) else {}).get("cpu_rng_state_hex"))
    if apply:
        torch.set_rng_state(torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone())
    return raw


def _default_revision_bump(ws: Any, action: str, checkpoint_id: str, *, revision: int | None = None) -> int:
    rt = ws.runtime
    new_rev = int(revision) if revision is not None else int(rt.model_revision) + 1
    rt.model_revision = new_rev
    if rt.model is not None:
        try:
            setattr(rt.model, "model_revision", new_rev)
        except Exception:
            pass
    if rt.S is not None:
        try:
            setattr(rt.S, "model_revision", new_rev)
        except Exception:
            pass
    log = getattr(ws, "model_revision_log", None)
    if isinstance(log, list):
        log.append({"at": _now(), "action": action, "model_revision": int(new_rev),
                    "model_id": getattr(rt, "model_id", None), "checkpoint_id": checkpoint_id})
    try:
        ws.touch()
    except Exception:
        pass
    return new_rev


def _set_fit_provenance(job: Any, state: Mapping[str, Any], *, checkpoint_id: str, mode: str,
                        source_job_id: Any, source_step: Any) -> dict[str, Any]:
    updates = int(job.updates_completed)
    prov = {
        "source": "local_fit",
        "job_id": job.job_id,
        "updates": int(updates),
        "optimizer_steps": int(job.scheduler_step),
        "last_update_at": _now(),
        "dataset_id": job.dataset_id,
        "plan_id": job.plan_id,
        "checkpoint_id": str(checkpoint_id),
        "restored_from_checkpoint": True,
        "restored_mode": str(mode),
        "source_job_id": source_job_id,
        "source_step": source_step,
        "note": (
            "locally trained from scratch on a small local corpus; restored from a saved checkpoint; this is not a pretrained general model"
            if updates > 0 else "restored from a checkpoint before any committed local update; no local training updates are active"
        ),
    }
    try:
        setattr(job.model, "fit_provenance", copy.deepcopy(prov))
    except Exception:
        pass
    rt = job.runtime
    if rt is not None:
        try:
            if isinstance(getattr(rt, "model_info", None), dict):
                rt.model_info["local_training"] = copy.deepcopy(prov)
                if updates > 0:
                    rt.model_info["untrained"] = False
                    rt.model_info["training_status"] = "locally_trained"
                elif job.initial_untrained:
                    rt.model_info["untrained"] = True
                    rt.model_info["training_status"] = "untrained"
                else:
                    rt.model_info["training_status"] = "pretrained_or_unknown"
        except Exception:
            pass
    return prov


def _restore_opt_session(job: Any, bundle: Mapping[str, Any]) -> None:
    state = bundle["state"]
    state_tensors = bundle["state_tensors"]
    sess = job.opt_session
    opt_ns = state.get("optimizer") or {}
    extra = state.get("checkpoint_runtime") if isinstance(state.get("checkpoint_runtime"), Mapping) else {}
    alias_map = bundle["alias_map"]
    canonical_set = {str(g["canonical"]) for g in alias_map["groups"]}
    saved_groups = opt_ns.get("groups")
    if not isinstance(saved_groups, list) or not saved_groups:
        raise _err("corrupt_checkpoint", "checkpoint optimizer groups are missing", status=409, reason="invalid_state")
    for g in saved_groups:
        if not isinstance(g, Mapping) or not isinstance(g.get("group_id"), str) \
                or not isinstance(g.get("members"), list):
            raise _err("corrupt_checkpoint", "checkpoint optimizer group is malformed", status=409, reason="invalid_state")
        for m in g["members"]:
            if str(m) not in canonical_set:
                raise _err("corrupt_checkpoint", "checkpoint optimizer group refers to an unknown parameter",
                           status=409, reason="invalid_state", param=str(m))
    sess.groups = copy.deepcopy([dict(g) for g in saved_groups])
    # Preserve checkpoint group overrides / frozen flags even if the checkpoint
    # state was restored into a freshly created optimizer session.
    job.optimizer_config = copy.deepcopy(sess.config)
    new_state: dict[str, dict[str, torch.Tensor]] = {k: {} for k in ("weights", "momentum", "exp_avg", "exp_avg_sq")}
    for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
        for can in (opt_ns.get("state_tensor_names") or {}).get(kind) or []:
            key = f"optimizer.{kind}.{can}"
            t = state_tensors.get(key)
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(sess.by_canonical[can]["shape"]):
                raise _err("corrupt_checkpoint", f"optimizer state tensor {key!r} is missing or wrong shape",
                           status=409, reason="shape_mismatch", tensor=key)
            new_state[kind][str(can)] = t.detach().clone()
    sess.state = new_state
    sess.param_steps = {str(k): int(v) for k, v in (opt_ns.get("param_steps") or {}).items()}
    sess.global_step = int(opt_ns.get("global_step", 0))
    sess.accum_denominator = float(opt_ns.get("accum_denominator", 0.0))
    sess.microbatches = copy.deepcopy(list(opt_ns.get("microbatches") or []))
    accum_meta = extra.get("accum_meta") if isinstance(extra.get("accum_meta"), Mapping) else {}
    accum_names = [str(c) for c in (opt_ns.get("accum_names") or [])]
    new_accum: dict[str, dict[str, Any]] = {}
    for can in accum_names:
        if can not in canonical_set or can not in sess.by_canonical:
            raise _err("corrupt_checkpoint", "accumulated gradient refers to an unknown parameter", status=409,
                       reason="invalid_state", param=can)
        t = state_tensors.get(f"optimizer.accum.{can}")
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(sess.by_canonical[can]["shape"]):
            raise _err("corrupt_checkpoint", "accumulated gradient tensor is missing or wrong shape", status=409,
                       reason="shape_mismatch", param=can)
        base = copy.deepcopy(accum_meta.get(can)) if isinstance(accum_meta.get(can), Mapping) else {}
        rec = {
            "sum": t.detach().clone(),
            "present": bool(base.get("present", True)),
            "uses": int(base.get("uses", 0) or 0),
            "contributions": copy.deepcopy(base.get("contributions") or []),
        }
        for k, v in base.items():
            if k not in rec:
                rec[str(k)] = copy.deepcopy(v)
        new_accum[can] = rec
    sess.accum = new_accum
    sess.status = "ready"
    sess.pending = None
    sess.pending_snapshot = None
    sess.revision = int(opt_ns.get("revision", 1) or 1)
    sess.last_update = copy.deepcopy(extra.get("optimizer_last_update"))
    sess.history = copy.deepcopy(extra.get("optimizer_history") or [])
    sess.edit_log = copy.deepcopy(extra.get("optimizer_edit_log") or [])
    sess.created_at = _now()
    sess.last_used = sess.created_at
    sess._released = False
    sess.cancelled_at = None
    sess.expired_at = None
    sess.release_reason = None
    sess.live_version = int(getattr(job.model, "version", 0) or 0)
    sess.live_fingerprint = BACKMOD._live_weights_fingerprint(job.model)
    sess.binding.update({
        "model_version": sess.live_version,
        "live_fingerprint": sess.live_fingerprint,
        "model_revision": int(job.model_revision),
        "job_id": job.job_id,
        "plan_id": job.plan_id,
        "plan_revision": int(job.plan_revision),
        "binding_fingerprint": job.binding_fingerprint,
        "dataset_id": job.dataset_id,
        "dataset_revision": int(job.dataset_revision),
    })


def restore_training_job(*, ws: Any, store: CheckpointStore, manager: Any,
                         snapshot_id: Any = None, which: Any = None, fork: bool = False,
                         corpus_store: Any, vocab_store: Any, batch_store: Any,
                         optimizer_manager: Any, revision_bump: Any = None,
                         name: Any = None) -> dict[str, Any]:
    """Validate a checkpoint and restore it into a new paused training job.

    All validation (checksums, registry, tensor shapes, active model/tokenizer
    compatibility, link shapes, plan freshness and RNG state) happens before
    any live model, plan, optimizer or job is touched.  On failure active state
    is left unchanged.
    """
    cid = store.resolve_checkpoint_id(checkpoint_id=snapshot_id, which=which)
    bundle = store.load_snapshot(cid)
    state = bundle["state"]
    manifest = bundle["manifest"]
    rt = ws.runtime
    model = getattr(rt, "model", None)
    tok = getattr(rt, "tok", None)
    if getattr(rt, "model_state", "loaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model and tokenizer before resuming a checkpoint",
                   status=409, reason="model_unloaded")
    with ws.model_lock:
        # ---- validation phase (no mutation) ---------------------------------
        expected_tok_fp = (state.get("job", {}).get("binding") or {}).get("tokenizer_fingerprint")
        if expected_tok_fp is None:
            expected_tok_fp = (manifest.get("model") or {}).get("tokenizer_fingerprint")
        _assert_active_compatible(
            rt, config=bundle["config"], model_tensors=bundle["model_tensors"],
            alias_map=bundle["alias_map"], expected_tokenizer_fingerprint=expected_tok_fp,
            expected_family=(manifest.get("model") or {}).get("family"),
        )
        plan_state = state.get("batch_plan_state")
        active = {
            "tok": tok, "model_id": rt.model_id, "model_revision": int(rt.model_revision),
            "model_vocab_size": int(getattr(model, "V", 0) or 0),
            "model_info": dict(rt.model_info or {}),
        }
        try:
            batch_store.validate_plan_restore(plan_state, corpus_store, vocab_store, active)
        except BATCHMOD.BatchError as exc:
            details = copy.deepcopy(dict(exc.details or {}))
            reason = str(details.get("reason") or exc.code)
            raise _err("stale" if reason in ("plan_stale", "dataset_revision_changed", "dataset_fingerprint_changed",
                                            "train_rows_fingerprint_changed", "tokenizer_fingerprint_changed")
                       else exc.code,
                       f"checkpoint cannot resume against current local data: {exc.message}",
                       status=exc.status, reason=reason, stale_reasons=details.get("stale_reasons")) from None
        except Exception as exc:
            if isinstance(exc, CheckpointError):
                raise
            raise _err("invalid_plan_state", f"saved batch plan could not be validated: {type(exc).__name__}",
                       status=409, reason="invalid_plan_state") from None
        # Validate configs constructively before mutating (same validators FitJob uses).
        try:
            FITMOD._validate_training_config(state["job"]["training_config"])
        except FITMOD.FitError as exc:
            raise _err("invalid_checkpoint", f"checkpoint training config is invalid: {exc.message}", status=409,
                       reason="invalid_config", field=exc.details.get("field")) from None
        try:
            OPTMOD.validate_config(state["optimizer"]["config"])
        except OPTMOD.OptimizerError as exc:
            raise _err("invalid_checkpoint", f"checkpoint optimizer config is invalid: {exc.message}", status=409,
                       reason="invalid_config") from None
        # Validate optimizer groups/param_steps/accum shapes before touching anything.
        alias_map = bundle["alias_map"]
        canonical_set = {str(g["canonical"]) for g in alias_map["groups"]}
        groups = state["optimizer"].get("groups") or []
        if not isinstance(groups, list) or not groups:
            raise _err("corrupt_checkpoint", "checkpoint optimizer groups are missing", status=409, reason="invalid_state")
        for g in groups:
            if not isinstance(g, Mapping) or not isinstance(g.get("members"), list):
                raise _err("corrupt_checkpoint", "checkpoint optimizer group is malformed", status=409, reason="invalid_state")
            for m in g["members"]:
                if str(m) not in canonical_set:
                    raise _err("corrupt_checkpoint", "checkpoint optimizer group refers to an unknown parameter",
                               status=409, reason="invalid_state", param=str(m))
        # RNG state must validate now; apply only after plan/model mutations.
        _rng_hex_validate(((state.get("rng") or {}).get("cpu_rng_state_hex")))
        # Reject running/busy jobs now; paused jobs are superseded after success.
        for j in list(manager.jobs.values()):
            if j.status == "running" or j._thread is not None or j._busy_op is not None:
                raise _err("busy", "pause/cancel the active training worker before restoring a checkpoint",
                           status=409, reason="job_running", job_id=j.job_id)
        if manager.jobs:
            # Only one active job per workspace is allowed by FitManager; paused/completed
            # jobs from the same live model will be superseded by this restored job.
            pass

        # ---- mutation phase with rollback -----------------------------------
        old_weights = {name: t.detach().clone() for name, t in model.W.items()}
        old_version = int(getattr(model, "version", 0) or 0)
        old_fit_prov = copy.deepcopy(getattr(model, "fit_provenance", None))
        old_model_info = copy.deepcopy(rt.model_info) if isinstance(rt.model_info, Mapping) else None
        old_rev = int(rt.model_revision)
        old_S_attrs = {}
        if rt.S is not None:
            for attr in ("revision", "compute_revision", "trace_dirty"):
                old_S_attrs[attr] = copy.deepcopy(getattr(rt.S, attr, None))
        old_rng = torch.get_rng_state().clone()
        old_opt_sessions = set(optimizer_manager.sessions.keys())
        plan_id_new = None
        restored_job = None
        new_rev = old_rev
        try:
            # 1) Restore a fresh copy of the saved plan state (validated again).
            try:
                plan_res = batch_store.restore_plan_state(plan_state, corpus_store, vocab_store, active)
            except BATCHMOD.BatchError as exc:
                details = copy.deepcopy(dict(exc.details or {}))
                reason = str(details.get("reason") or exc.code)
                raise _err("stale" if reason == "plan_stale" else exc.code,
                           f"checkpoint plan could not be restored: {exc.message}", status=exc.status,
                           reason=reason, stale_reasons=details.get("stale_reasons")) from None
            plan_id_new = plan_res["plan_id"]
            plan_revision = int(plan_res["plan_revision"])
            plan_binding = copy.deepcopy(plan_res["binding"])
            binding_fp = str(plan_res["binding_fingerprint"])
            plan_cfg = copy.deepcopy(plan_res["config"])
            dataset_binding = plan_res.get("dataset") or {}
            dataset_id = str(dataset_binding.get("dataset_id") or "")
            dataset_revision = int(dataset_binding.get("dataset_revision", 0) or 0)
            if not dataset_id:
                raise _err("corrupt_checkpoint", "checkpoint batch plan is missing dataset id", status=409,
                           reason="invalid_state")

            # 2) Apply validated model weights and CPU RNG.
            _copy_model_tensors_into_live(model, bundle["model_tensors"])
            _restore_rng_from_state(state, apply=True)
            if rt.S is not None and hasattr(rt.S, "weights_changed"):
                rt.S.weights_changed()
            else:
                model.version = old_version + 1
            if callable(revision_bump):
                new_rev = int(revision_bump(ws, "checkpoint_fork" if fork else "checkpoint_resume", cid))
            else:
                new_rev = _default_revision_bump(ws, "checkpoint_fork" if fork else "checkpoint_resume", cid)
            rt = ws.runtime

            # 3) Build the restored job (single authoritative FitJob; fresh optimizer session).
            job_state = state["job"]
            extra = state.get("checkpoint_runtime") if isinstance(state.get("checkpoint_runtime"), Mapping) else {}
            opt_ns = state.get("optimizer") or {}
            binding = job_state.get("binding") or {}
            optim_cfg = copy.deepcopy((opt_ns.get("config") if isinstance(opt_ns.get("config"), Mapping)
                                       else job_state.get("optimizer_config")) or {})
            training_cfg = copy.deepcopy(dict(job_state.get("training_config") or {}))
            if extra.get("memory_limit_bytes") and training_cfg.get("memory_limit_bytes") is None:
                training_cfg["memory_limit_bytes"] = int(extra["memory_limit_bytes"])
            source_name = str(job_state.get("name") or job_state.get("job_id") or "fit")
            suffix = " (fork)" if fork else " (resumed)"
            body_name = _clean_name(name) if name else None
            restored_name = body_name or (source_name[:110] + suffix)
            job = FITMOD.FitJob(
                job_id=FITMOD._new_job_id(), body_named=restored_name,
                model=model, tok=tok, live_session=rt.S,
                model_revision=int(new_rev), model_id=rt.model_id,
                model_info=dict(rt.model_info or {}),
                corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
                optimizer_manager=optimizer_manager, runtime=rt, model_lock=ws.model_lock,
                plan_id=plan_res["plan_id"], plan_revision=plan_revision,
                plan_config=plan_cfg, plan_binding=plan_binding, binding_fingerprint=binding_fp,
                dataset_id=dataset_id, dataset_revision=dataset_revision,
                optimizer_config=optim_cfg, training_config=training_cfg,
                initial_weights={}, initial_untrained=bool(state.get("initial_untrained", False)),
            )
            restored_job = job
            # Initial weights snapshot + pins (alias-preserving).
            init_weights = _weights_from_canonical(bundle["state_tensors"], alias_map, prefix="initial_weights.")
            job.initial_weights = init_weights
            job.initial_snapshot_bytes = FITMOD._weights_bytes(init_weights)
            pins_restored: list[dict[str, Any]] = []
            for p in job_state.get("pins") or []:
                pmeta = copy.deepcopy(dict(p))
                pid = str(pmeta.get("pin_id"))
                pweights = _weights_from_canonical(bundle["state_tensors"], alias_map, prefix=f"pin.{pid}.")
                pmeta["_weights"] = pweights
                pmeta["weights_bytes"] = FITMOD._weights_bytes(pweights)
                pins_restored.append(pmeta)
            job.pins = pins_restored
            job.pin_counter = int(extra.get("pin_counter", len(pins_restored)) or len(pins_restored))
            # Restore optimizer session state/moments/accum/groups.
            _restore_opt_session(job, bundle)
            # Restore job counters / curves / metrics / provenance.
            prog = job_state.get("progress") or {}
            job.updates_completed = int(prog.get("updates_completed", 0) or 0)
            job.scheduler_step = int(job.opt_session.global_step)
            job.batches_used = int(prog.get("batches_used", 0) or 0)
            job.tokens_used = int(prog.get("tokens_used", 0) or 0)
            job.seconds_used = float(prog.get("seconds_used", 0.0) or 0.0)
            job.batch_seq = int(prog.get("batch_seq", 0) or 0)
            job.raw_points = copy.deepcopy(list(job_state.get("raw_points") or []))
            job.validation_points = copy.deepcopy(list(job_state.get("validation_points") or []))
            job.batch_log = copy.deepcopy(list(job_state.get("batch_log") or []))
            job.detailed_steps = copy.deepcopy(list(job_state.get("detailed_steps") or []))
            job.samples = copy.deepcopy(list(job_state.get("samples") or []))
            job.validation_status = copy.deepcopy(dict(job_state.get("validation_status") or {"available": None, "reason": None}))
            early = job_state.get("early_stopping") or {}
            job.best_loss = early.get("best_loss")
            job.best_step = early.get("best_step")
            job.best_metric = early.get("best_metric")
            job.bad_validations = int(early.get("bad_validations", 0) or 0)
            job.edit_log = copy.deepcopy(list(job_state.get("edit_log") or []))
            job.events = copy.deepcopy(list(job_state.get("events") or []))
            job.nonfinite_events = copy.deepcopy(list(job_state.get("nonfinite_events") or []))
            job._accum_stats = copy.deepcopy(list(extra.get("accum_stats") or []))
            job.initial_plan_config = copy.deepcopy(dict(extra.get("initial_plan_config") or plan_cfg))
            job.memory_limit_bytes = int(extra.get("memory_limit_bytes") or job._resolve_memory_limit())
            job.model_version = int(getattr(model, "version", 0) or 0)
            job.live_fingerprint = BACKMOD._live_weights_fingerprint(model)
            job.tokenizer_fingerprint = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
            job.status = "paused"
            job.stop_reason = None
            job.last_run_reason = "restored_from_checkpoint"
            job.error = None
            job.paused_at = _now()
            job.created_at = _now()
            job.updated_at = job.created_at
            job.started_at = job.created_at
            job.completed_at = None
            job.cancelled_at = None
            job.failed_at = None
            job.resources_released = False
            job.revision = max(1, int(job_state.get("revision", 1) or 1))
            job._goal_updates = None
            job._busy_op = None
            lineage = copy.deepcopy(manifest.get("lineage") or {})
            if not isinstance(lineage, dict):
                lineage = {}
            source_job_id = job_state.get("job_id")
            source_step = int(job.updates_completed)
            lineage["root_checkpoint_id"] = lineage.get("root_checkpoint_id") or cid
            lineage["last_restored_checkpoint_id"] = cid
            lineage["mode"] = "fork" if fork else "resume"
            lineage["restored_at"] = _now()
            lineage["restore_count"] = int(lineage.get("restore_count", 0) or 0) + 1
            job.checkpoint_lineage = lineage
            job.checkpoint_source = {
                "checkpoint_id": cid, "mode": "fork" if fork else "resume",
                "source_job_id": source_job_id, "source_step": source_step,
                "source_job_name": source_name, "restored_at": _now(),
            }
            _set_fit_provenance(job, state, checkpoint_id=cid, mode="fork" if fork else "resume",
                                source_job_id=source_job_id, source_step=source_step)
            job._record_event("restored_from_checkpoint", {
                "checkpoint_id": cid, "mode": "fork" if fork else "resume",
                "source_job_id": source_job_id, "source_step": source_step,
                "step": int(job.updates_completed), "optimizer_step": int(job.scheduler_step),
                "partial_accumulation": bool(extra.get("accum_meta")),
                "plan_id": job.plan_id,
            })
            job._bump_revision()
            # 4) Register new job before retiring superseded paused/completed jobs.
            superseded: list[str] = []
            for old_job in list(manager.jobs.values()):
                if old_job.job_id == job.job_id:
                    continue
                try:
                    if old_job.status in ("paused", "running"):
                        old_job.cancel(f"superseded_by_checkpoint_{'fork' if fork else 'resume'}")
                        superseded.append(old_job.job_id)
                except Exception:
                    pass
            with manager._lock:
                manager.jobs[job.job_id] = job
                manager._prune()
            partial_now = len(job.opt_session.microbatches)
            accum_target = int(job.opt_session.config.get("accumulation_steps", 1))
            return {
                "ok": True,
                "schema": CHECKPOINT_SCHEMA,
                "version": CHECKPOINT_VERSION,
                "action": "fork" if fork else "resume",
                "checkpoint_id": cid,
                "job_id": job.job_id,
                "created": True,
                "superseded_job_ids": superseded,
                "restored": {
                    "mode": "fork" if fork else "resume",
                    "checkpoint_id": cid,
                    "source_job_id": source_job_id,
                    "source_step": source_step,
                    "step": int(job.updates_completed),
                    "optimizer_step": int(job.scheduler_step),
                    "next_batch_seq": int(job.batch_seq) + 1,
                    "plan_id": job.plan_id,
                    "plan_revision": int(job.plan_revision),
                    "dataset_fingerprint": dataset_binding.get("dataset_fingerprint"),
                    "train_rows_fingerprint": dataset_binding.get("train_rows_fingerprint"),
                    "partial_accumulation": bool(0 < partial_now < accum_target),
                    "accumulated_microbatches": int(partial_now),
                    "accumulation_steps": int(accum_target),
                    "model_revision": int(new_rev),
                    "model_version": int(job.model_version),
                    "tokenizer_fingerprint": job.tokenizer_fingerprint,
                    "rng_restored": True,
                    "aliases_preserved": copy.deepcopy(alias_map.get("storage_alias_groups") or []),
                },
                "state": job.state_payload(),
                "labels": {
                    **copy.deepcopy(LABELS),
                    "resume": "new paused FitJob restored from validated checkpoint state on the active model; next batch uses the exact saved sampler/generator cursor and optimizer moments/scheduler",
                    "fork": "new paused FitJob branched from the checkpoint; the saved checkpoint and source job records remain immutable/unchanged",
                    "supersede": "previously paused/running jobs on the same live model were cancelled after the restored job was ready because the live model now carries the checkpoint weights",
                },
            }
        except Exception as exc:
            # Roll back every live mutation attempted above.
            try:
                torch.set_rng_state(old_rng)
            except Exception:
                pass
            try:
                for name, backup in old_weights.items():
                    live = model.W.get(name)
                    if isinstance(live, torch.Tensor):
                        live.copy_(backup)
            except Exception:
                pass
            try:
                model.version = old_version
                if old_fit_prov is None:
                    if hasattr(model, "fit_provenance"):
                        delattr(model, "fit_provenance")
                else:
                    setattr(model, "fit_provenance", copy.deepcopy(old_fit_prov))
                rt.model_info = old_model_info if isinstance(old_model_info, dict) else rt.model_info
            except Exception:
                pass
            try:
                if rt.S is not None:
                    for attr, old_val in old_S_attrs.items():
                        if old_val is not None:
                            setattr(rt.S, attr, old_val)
            except Exception:
                pass
            try:
                if new_rev != old_rev:
                    if callable(revision_bump):
                        revision_bump(ws, "checkpoint_restore_rollback", cid, revision=old_rev)
                    else:
                        _default_revision_bump(ws, "checkpoint_restore_rollback", cid, revision=old_rev)
            except Exception:
                pass
            try:
                if plan_id_new is not None:
                    WSMOD.remove_tree_within(batch_store.plans_dir / plan_id_new, batch_store.plans_dir)
            except Exception:
                pass
            try:
                for sid in list(optimizer_manager.sessions.keys()):
                    if sid not in old_opt_sessions:
                        optimizer_manager.sessions.pop(sid, None)
            except Exception:
                pass
            if restored_job is not None:
                try:
                    with manager._lock:
                        manager.jobs.pop(restored_job.job_id, None)
                except Exception:
                    pass
            if isinstance(exc, CheckpointError):
                raise
            raise _err("restore_failed", f"checkpoint restore failed and was rolled back: {type(exc).__name__}",
                       status=500, reason="restore_failed") from None


def apply_weights_to_active(*, ws: Any, cfg: Mapping[str, Any], model_tensors: Mapping[str, torch.Tensor],
                            alias_map: Mapping[str, Any], expected_tokenizer_fingerprint: str | None = None,
                            expected_family: str | None = None, provenance: Mapping[str, Any] | None = None,
                            action: str = "checkpoint_load", source_id: str | None = None,
                            revision_bump: Any = None, optimizer_manager: Any = None,
                            fit_manager: Any = None) -> dict[str, Any]:
    """Validate then atomically copy weights/provenance into the active model.

    Used by Debug reopen and portable weights-only import.  Validation happens
    before any live mutation; failures leave active model/jobs untouched.
    """
    rt = ws.runtime
    model = getattr(rt, "model", None)
    if getattr(rt, "model_state", "loaded") != "loaded" or model is None or rt.tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        compat = _assert_active_compatible(
            rt, config=cfg, model_tensors=model_tensors, alias_map=alias_map,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint, expected_family=expected_family,
        )
        if fit_manager is not None:
            for j in list(fit_manager.jobs.values()):
                if j.status == "running" or j._thread is not None or j._busy_op is not None:
                    raise _err("busy", "pause/cancel the active training job before loading weights",
                               status=409, reason="job_running", job_id=j.job_id)
        old_weights = {name: t.detach().clone() for name, t in model.W.items()}
        old_version = int(getattr(model, "version", 0) or 0)
        old_fit_prov = copy.deepcopy(getattr(model, "fit_provenance", None))
        old_model_info = copy.deepcopy(rt.model_info) if isinstance(rt.model_info, Mapping) else None
        old_rev = int(rt.model_revision)
        new_rev = old_rev
        try:
            _copy_model_tensors_into_live(model, model_tensors)
            if rt.S is not None and hasattr(rt.S, "weights_changed"):
                rt.S.weights_changed()
            else:
                model.version = old_version + 1
            if callable(revision_bump):
                new_rev = int(revision_bump(ws, action, source_id or "weights"))
            else:
                new_rev = _default_revision_bump(ws, action, source_id or "weights")
            prov = copy.deepcopy(dict(provenance or {}))
            try:
                setattr(model, "fit_provenance", prov if prov else None)
            except Exception:
                pass
            try:
                if isinstance(getattr(rt, "model_info", None), dict):
                    if prov:
                        rt.model_info["local_training"] = copy.deepcopy(prov)
                        updates = int(prov.get("updates") or 0)
                        if updates > 0:
                            rt.model_info["untrained"] = False
                            rt.model_info["training_status"] = "locally_trained"
                    else:
                        rt.model_info.pop("local_training", None)
            except Exception:
                pass
            superseded: list[str] = []
            if fit_manager is not None:
                for old_job in list(fit_manager.jobs.values()):
                    try:
                        if old_job.status in ("paused", "running"):
                            old_job.cancel(f"superseded_by_{action}")
                            superseded.append(old_job.job_id)
                    except Exception:
                        pass
            return {
                "ok": True,
                "loaded": True,
                "action": action,
                "model_revision": int(new_rev),
                "model_version": int(getattr(model, "version", 0) or 0),
                "superseded_job_ids": superseded,
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "alias_groups": copy.deepcopy(alias_map.get("storage_alias_groups") or []),
                "labels": copy.deepcopy(LABELS),
            }
        except Exception as exc:
            try:
                for name, backup in old_weights.items():
                    live = model.W.get(name)
                    if isinstance(live, torch.Tensor):
                        live.copy_(backup)
            except Exception:
                pass
            try:
                model.version = old_version
                if old_fit_prov is None:
                    if hasattr(model, "fit_provenance"):
                        delattr(model, "fit_provenance")
                else:
                    setattr(model, "fit_provenance", copy.deepcopy(old_fit_prov))
                rt.model_info = old_model_info if isinstance(old_model_info, dict) else rt.model_info
            except Exception:
                pass
            try:
                if new_rev != old_rev:
                    if callable(revision_bump):
                        revision_bump(ws, "checkpoint_restore_rollback", source_id or "weights", revision=old_rev)
                    else:
                        _default_revision_bump(ws, "checkpoint_restore_rollback", source_id or "weights", revision=old_rev)
            except Exception:
                pass
            if isinstance(exc, CheckpointError):
                raise
            raise _err("load_failed", f"weights load failed and was rolled back: {type(exc).__name__}",
                       status=500, reason="load_failed") from None


def reopen_checkpoint_in_active(*, ws: Any, store: CheckpointStore, checkpoint_id: Any,
                                revision_bump: Any = None, fit_manager: Any = None) -> dict[str, Any]:
    cid = store.validate_id(checkpoint_id)
    bundle = store.load_snapshot(cid)
    manifest = bundle["manifest"]
    state = bundle["state"]
    job_state = state.get("job") or {}
    metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), Mapping) else {}
    prov = {
        "source": "local_fit",
        "job_id": job_state.get("job_id"),
        "updates": int(job_state.get("progress", {}).get("updates_completed", 0) or 0),
        "optimizer_steps": int(job_state.get("progress", {}).get("scheduler_step", 0) or 0),
        "last_update_at": _now(),
        "dataset_id": (manifest.get("corpus") or {}).get("dataset_id"),
        "plan_id": (job_state.get("binding") or {}).get("plan_id"),
        "checkpoint_id": cid,
        "reopened_in_debug": True,
        "note": "checkpoint weights loaded into the active workspace model for Debug/inspection; optimizer moments remain only in the saved checkpoint, not on the live model",
    }
    res = apply_weights_to_active(
        ws=ws, cfg=bundle["config"], model_tensors=bundle["model_tensors"],
        alias_map=bundle["alias_map"],
        expected_tokenizer_fingerprint=(manifest.get("model") or {}).get("tokenizer_fingerprint"),
        expected_family=(manifest.get("model") or {}).get("family"),
        provenance=prov, action="checkpoint_reopen", source_id=cid,
        revision_bump=revision_bump, fit_manager=fit_manager,
    )
    res.update({
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "checkpoint_id": cid,
        "name": manifest.get("name"),
        "step": metrics.get("updates_completed"),
        "optimizer_step": metrics.get("optimizer_step"),
        "training_provenance_restored": copy.deepcopy(prov),
        "labels": {
            **copy.deepcopy(LABELS),
            "reopen": "validated checkpoint weights are now live in the active model at a new model_revision; use Debug to inspect them. Full optimizer/cursor resume requires Resume/Fork in Training",
        },
    })
    return res


def import_portable_weights(*, ws: Any, store: CheckpointStore, raw: bytes,
                            revision_bump: Any = None, fit_manager: Any = None) -> dict[str, Any]:
    bundle = store.validate_portable_zip(raw)
    prov = bundle["provenance"]
    training = bundle.get("training") if isinstance(bundle.get("training"), Mapping) else {}
    fit_prov = {
        "source": "portable_weights_import",
        "updates": int(training.get("updates_completed") or 0),
        "optimizer_steps": int(training.get("optimizer_step") or 0),
        "last_update_at": _now(),
        "dataset_id": training.get("dataset_id"),
        "dataset_fingerprint": training.get("dataset_fingerprint"),
        "note": "weights-only portable export loaded into the active model; optimizer state, scheduler, cursor and private text were not included",
    }
    res = apply_weights_to_active(
        ws=ws, cfg=bundle["config"], model_tensors=bundle["model_tensors"],
        alias_map=bundle["alias_map"],
        expected_tokenizer_fingerprint=bundle.get("tokenizer_fingerprint"),
        expected_family=(bundle.get("model_meta") or {}).get("family"),
        provenance=fit_prov, action="weights_import", source_id=None,
        revision_bump=revision_bump, fit_manager=fit_manager,
    )
    res.update({
        "schema": WEIGHTS_EXPORT_SCHEMA,
        "version": WEIGHTS_EXPORT_VERSION,
        "imported": True,
        "bytes": int(bundle.get("bytes") or 0),
        "training": copy.deepcopy(dict(training)),
        "text_included": False,
        "labels": {
            **copy.deepcopy(LABELS),
            "import": "portable weights-only zip validated (checksums, registry, shapes, tokenizer, no pickle/executable payload) then applied atomically to the compatible active model; no private text is read from the archive",
        },
    })
    return res


__all__ = [
    "CHECKPOINT_SCHEMA", "CHECKPOINT_VERSION", "WEIGHTS_EXPORT_SCHEMA", "WEIGHTS_EXPORT_VERSION",
    "CheckpointError", "CheckpointStore", "LABELS",
    "restore_training_job", "apply_weights_to_active", "reopen_checkpoint_in_active",
    "import_portable_weights",
]
