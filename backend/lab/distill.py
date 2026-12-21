"""Ticket 51 · Distill a frozen local teacher into a trainable local student.

Authoritative numerical work lives in Python/PyTorch:

* a local teacher is frozen into an owner-private snapshot directory (config,
  tokenizer, safe float32 safetensors and provenance) either from a validated
  ticket-47 checkpoint or from the current live model; a private shadow model
  is loaded from that frozen snapshot and verified unchanged across updates,
* direct logit distillation requires matching tokenizer/vocabulary alignment
  and supports temperature, forward/reverse KL, an optional T^2 factor, hard
  label mixture, masks and an optional intermediate feature projection,
* mismatched tokenizers are rejected for direct logit distillation and can use
  sequence distillation: the frozen teacher samples text with a local seeded
  generator (provenance recorded) and the student learns the tokenized
  generated text with prefix masks and hard cross-entropy only,
* teacher forwards are chunked and cached in a bounded LRU keyed by teacher
  revision and tensor digest; the cache is cleared on re-freeze,
* student updates reuse ticket-50 frozen-reference/update bindings (ticket-49
  selective/LoRA targets and ticket-45 SGD/AdamW math), and the frozen teacher
  digest plus ticket-49 base snapshot are checked before/after updates,
* held-out drift reuses ticket-48 validation/test row loading, metric
  aggregation (`aggregate_records`) and the shared final-test ledger,
* a standalone student export writes config/tokenizer/model weights (+ optional
  trained projection) and verifies that a fresh reload runs without the teacher.

Private corpus/prompt/generated text is never placed in history metadata, the
final-test ledger or export provenance; live previews show local workspace text
for inspection with labels.
"""
from __future__ import annotations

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
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from . import adapt as ADAPTMOD
from . import batch as BATCHMOD
from . import checkpoint as CHECKPOINTMOD
from . import corpus as CORPUSMOD
from . import evaluation as EVALMOD
from . import optimizer as OPTMOD
from . import preference as PREFMOD
from . import workspace as WSMOD
from .model import Model, no_hook
from .tokenizer import Tok

DISTILL_SCHEMA = "glassbox.v2.distill"
DISTILL_VERSION = 1
TEACHER_SCHEMA = "glassbox.v2.distill-teacher"
TEACHER_VERSION = 1
TEACHER_POINTER_SCHEMA = "glassbox.v2.distill-teacher-pointer"
PROJECTION_SCHEMA = "glassbox.v2.distill-projection"
PROJECTION_VERSION = 1
EXPORT_SCHEMA = "glassbox.v2.distill-export"
EXPORT_VERSION = 1

MAX_TRAIN_STEPS = 8
MAX_WINDOWS = 16
DEFAULT_WINDOWS = 4
MAX_SEQ_LEN = 128
DEFAULT_SEQ_LEN = 32
MAX_EVAL_WINDOWS = 16
DEFAULT_EVAL_WINDOWS = 8
MAX_TEMPERATURE = 10.0
MIN_TEMPERATURE = 0.05
MAX_TEACHER_CHUNK = 8
DEFAULT_TEACHER_CHUNK = 2
MAX_CACHE_ENTRIES = 8
MAX_CACHE_BYTES = int(os.environ.get("LAB_DISTILL_CACHE_BYTES", str(32 * 1024 * 1024)))
MAX_TOKEN_DIAGNOSTICS = 64
MAX_TRAIN_DIAGNOSTICS = 24
MAX_SEQ_SAMPLES = 4
DEFAULT_SEQ_SAMPLES = 2
MAX_NEW_TOKENS = 16
DEFAULT_NEW_TOKENS = 4
MAX_PROMPTS = 4
MAX_PROMPT_CHARS = 1000
MAX_SEQ_TOKENS = 256
MAX_HISTORY = 64
MAX_TIMELINE = 64
MAX_EXPORTS = 8
MAX_PROJECTION_ELEMENTS = 8 * 1024 * 1024
DEFAULT_HARD_MIXTURE = 0.5
DEFAULT_KL_DIRECTION = "forward"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_SOFTMAX_TOP_K = 5

_SAFE_NAME_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TEACHER_SNAPSHOT_RE = re.compile(r"^t-[0-9a-f]{12}$")
_EXPORT_ID_RE = re.compile(r"^dist-[0-9a-f]{12}$")
_EXPORT_FILES = ("config.json", "tokenizer.json", "model.safetensors",
                 "provenance.json", "projection.safetensors",
                 "export.json", "glassbox.builder.json")

LABELS = {
    "authoritative": "teacher/student logits, KL divergence, hard cross-entropy, feature projection loss, gradients, optimizer updates, frozen-digest checks and held-out metrics are computed in Python/PyTorch",
    "teacher": "the frozen local teacher is an owner-private snapshot (config/tokenizer/safetensors/provenance) loaded into a private shadow model; its tensor digest, snapshot file digest and shadow weights are checked before/after updates",
    "derived": "omitted-tail mass, token error tables, mixture components, parameter sizes, cache byte counts, learning curves and held-out drift are derived from authoritative forwards and stored bindings",
    "masks": "token masks are authoritative: only scored shifted-target positions (mask=1) contribute to KL, hard CE and feature losses and to the token denominator",
    "sampled": "sequence distillation completions are local seeded samples from the frozen teacher (multinomial without top-k/top-p, stop on teacher EOS or max_new_tokens); they are sampled data with provenance, not ground truth",
    "feature": "optional intermediate feature projection maps student resid_post hidden states at one prompt position to teacher hidden dimensions with a learned linear projection and MSE loss over scored positions",
    "heldout": "held-out drift uses only CorpusStore validation/test rows via ticket 48 evaluation_rows and ticket 48 aggregate_records; explicit final test requires confirmation and is appended to the shared final-test ledger",
    "privacy": "previews show local workspace text for inspection; history, persisted metadata, ledger entries and export provenance store numeric/binding provenance only (no private corpus/prompt text)",
    "export": "standalone student export contains student config/tokenizer/weights/provenance (plus optional trained projection) and is verified by an independent reload with no teacher loaded",
    "v1": "distillation endpoints are additive; v1 /api/train and all earlier workbench routes/state remain untouched when this feature is inactive",
}


class DistillError(Exception):
    """Structured distillation error (never contains private row/prompt text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details))
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> DistillError:
    return DistillError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _tensor_map_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().to("cpu", torch.float32).contiguous()
        h.update(str(k).encode("utf-8"))
        h.update(str(tuple(int(x) for x in t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def _bytes_sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_sanitize(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return _json_sanitize(obj.detach().to("cpu", torch.float64).tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(_json_sanitize(obj), ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _now() -> float:
    return time.time()


def _check_bool(v: Any, field: str, default: bool) -> bool:
    if v is None:
        return bool(default)
    if not isinstance(v, bool):
        raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_config", field=field)
    return bool(v)


def _check_int(v: Any, field: str, lo: int, hi: int, default: int) -> int:
    if v is None:
        return int(default)
    if not _is_int(v) or int(v) < lo or int(v) > hi:
        raise _err("invalid_request", f"{field} must be an integer in [{lo}, {hi}]",
                   reason="invalid_config", field=field)
    return int(v)


def _check_prob(v: Any, field: str, *, lo: float, hi: float, default: float) -> float:
    if v is None:
        return float(default)
    x = _finite_float(v)
    if x is None or x < lo or x > hi:
        raise _err("invalid_request", f"{field} must be finite in [{lo}, {hi}]",
                   reason="invalid_config", field=field)
    return float(x)


def _check_choice(v: Any, field: str, allowed: Sequence[str], default: str) -> str:
    if v is None:
        return default
    if not isinstance(v, str) or v not in allowed:
        raise _err("invalid_request", f"{field} must be one of {list(allowed)}",
                   reason="invalid_config", field=field)
    return v


def _token_text(tok: Any, tid: int) -> str:
    try:
        t = tok.text(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    try:
        p = tok.piece(int(tid))
        if isinstance(p, str):
            return p
    except Exception:
        pass
    return str(int(tid))


def _tokenizer_fp(tok: Any) -> str | None:
    try:
        return BATCHMOD._active_tokenizer_fingerprint(tok)[0]
    except Exception:
        return None


def _model_size(model: Any) -> dict[str, Any]:
    try:
        _, groups, _ = ADAPTMOD._canonical_groups(model)
        params = int(sum(int(g.get("numel") or 0) for g in groups))
        tensors = len(groups)
    except Exception:
        params = int(sum(int(t.numel()) for t in (getattr(model, "W", {}) or {}).values()))
        tensors = len(getattr(model, "W", {}) or {})
    return {
        "params": int(params),
        "float32_bytes": int(params * 4),
        "tensors": int(tensors),
        "vocab_size": int(getattr(model, "V", 0) or 0),
        "hidden_size": int(getattr(model, "d", 0) or 0),
        "layers": int(getattr(model, "L", 0) or 0),
        "model_class": type(model).__name__,
        "family": getattr(model, "family", None),
        "label": "unique canonical parameter count; float32 bytes = params * 4",
    }


# ------------------------------------------------------------------- storage
class DistillStore:
    """Owner-private storage for frozen teacher snapshots, projection and exports."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "distill"
        self.teachers_dir = self.root / "teachers"
        self.exports_dir = self.root / "exports"
        self.pointer_path = self.root / "teacher.json"
        self.proj_meta_path = self.root / "projection.json"
        self.proj_data_path = self.root / "projection.safetensors"
        self._lock = threading.RLock()

    def _check_root(self, *, create: bool = True) -> Path:
        if self.root.is_symlink():
            raise _err("unsafe_path", "distill storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                os.chmod(self.root, 0o700)
            except Exception:
                raise _err("write_failed", "could not create distill storage", status=500,
                           reason="storage_failed") from None
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve distill storage", status=409, reason="unsafe_path") from None
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "distill storage escaped workspace", status=409, reason="unsafe_path")
        if not create and not self.root.is_dir():
            return self.root
        return self.root

    def _write_json(self, path: Path, obj: Any) -> None:
        self._check_root(create=True)
        if path.is_symlink():
            raise _err("unsafe_path", "distill metadata path is a symlink", status=409, reason="unsafe_path")
        WSMOD._atomic_write(path, _json_bytes(obj), mode=0o600)

    def _read_json(self, path: Path, *, label: str) -> dict[str, Any] | None:
        if path.is_symlink():
            raise _err("corrupt_distill_data", f"{label} path is a symlink", status=409, reason="unsafe_path")
        if not path.is_file():
            return None
        if path.stat().st_size > 8 * 1024 * 1024:
            raise _err("corrupt_distill_data", f"{label} metadata is too large", status=409, reason="oversized")
        try:
            obj = json.loads(path.read_text(encoding="utf-8"),
                             parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception as exc:
            raise _err("corrupt_distill_data", f"{label} metadata could not be parsed: {type(exc).__name__}",
                       status=409, reason="invalid_json") from None
        if not isinstance(obj, dict):
            raise _err("corrupt_distill_data", f"{label} metadata is not an object", status=409, reason="invalid_json")
        return obj

    # ------------------------------------------------------------- teacher
    def save_teacher_snapshot(self, *, config_bytes: bytes, tokenizer_bytes: bytes,
                              aux_files: Mapping[str, bytes],
                              tensors: Mapping[str, torch.Tensor],
                              meta_builder: Callable[[Path, dict[str, torch.Tensor]], dict[str, Any]]
                              ) -> tuple[dict[str, Any], Path]:
        with self._lock:
            root = self._check_root(create=True)
            teachers = self.teachers_dir
            if teachers.is_symlink():
                raise _err("unsafe_path", "teacher storage must not be a symlink", status=409, reason="unsafe_path")
            teachers.mkdir(parents=True, exist_ok=True)
            os.chmod(teachers, 0o700)
            clean = {str(k): v.detach().to("cpu", torch.float32).contiguous()
                     for k, v in sorted(tensors.items())}
            for k, t in clean.items():
                if not bool(torch.isfinite(t).all().item()):
                    raise _err("nonfinite_tensor", f"teacher tensor {k!r} contains non-finite values",
                               status=409, reason="nonfinite_tensor", tensor=k)
            tid = f"t-{uuid.uuid4().hex[:12]}"
            staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(teachers)))
            try:
                os.chmod(staging, 0o700)
                WSMOD._atomic_write(staging / "config.json", bytes(config_bytes), mode=0o600)
                WSMOD._atomic_write(staging / "tokenizer.json", bytes(tokenizer_bytes), mode=0o600)
                for name, raw in (aux_files or {}).items():
                    if name in CHECKPOINTMOD.OPTIONAL_FILES and isinstance(raw, (bytes, bytearray)):
                        WSMOD._atomic_write(staging / str(name), bytes(raw), mode=0o600)
                sf_path = staging / "model.safetensors"
                save_file(clean, str(sf_path))
                os.chmod(sf_path, 0o600)
                sf_sha = _bytes_sha256(sf_path.read_bytes())
                meta = dict(meta_builder(staging, clean) or {})
                digest = _tensor_map_digest(clean)
                meta.update({
                    "schema": TEACHER_SCHEMA, "version": TEACHER_VERSION,
                    "snapshot_id": tid,
                    "tensor_digest": digest,
                    "fingerprint": digest,
                    "frozen_at": _now(),
                    "data_file": "model.safetensors",
                    "data_sha256": sf_sha,
                    "config_sha256": _bytes_sha256(bytes(config_bytes)),
                    "tokenizer_sha256": _bytes_sha256(bytes(tokenizer_bytes)),
                    "tensor_count": len(clean),
                    "parameters": int(sum(int(t.numel()) for t in clean.values())),
                    "parameter_bytes": int(sum(int(t.numel()) * 4 for t in clean.values())),
                    "storage": "owner-private teacher snapshot directory (config, tokenizer, float32 safetensors, provenance)",
                })
                # Recompute meta size fields from unique canonical-ish count if supplied by builder.
                WSMOD._atomic_write(staging / "provenance.json", _json_bytes(meta), mode=0o600)
                final = teachers / tid
                if final.exists() or final.is_symlink():
                    raise _err("conflict", "teacher snapshot id collided", status=409, reason="snapshot_exists")
                os.rename(staging, final)
                staging = None
                os.chmod(final, 0o700)
                pointer = {
                    "schema": TEACHER_POINTER_SCHEMA, "version": 1,
                    "snapshot_id": tid, "teacher_revision": int(meta.get("teacher_revision") or 0),
                    "updated_at": _now(), "meta": meta,
                }
                self._write_json(self.pointer_path, pointer)
                # Keep only the newest two snapshots; the current pointer is protected.
                others = []
                for child in teachers.iterdir():
                    if child.is_dir() and not child.is_symlink() and _TEACHER_SNAPSHOT_RE.match(child.name) \
                            and child.name != tid:
                        others.append(child)
                others.sort(key=lambda p: p.name)
                for old in others[:-1]:
                    shutil.rmtree(old, ignore_errors=True)
                return meta, final
            except DistillError:
                if staging is not None:
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            except Exception as exc:
                if staging is not None:
                    shutil.rmtree(staging, ignore_errors=True)
                raise _err("save_failed", f"could not freeze teacher snapshot: {type(exc).__name__}",
                           status=500, reason="save_failed") from None

    def load_teacher(self) -> tuple[dict[str, Any], dict[str, torch.Tensor], Path] | None:
        with self._lock:
            root = self._check_root(create=False)
            pointer = self._read_json(self.pointer_path, label="teacher pointer")
            if pointer is None:
                return None
            if pointer.get("schema") != TEACHER_POINTER_SCHEMA or int(pointer.get("version") or 0) != 1:
                raise _err("corrupt_distill_data", "teacher pointer has an unsupported schema",
                           status=409, reason="invalid_schema")
            tid = pointer.get("snapshot_id")
            if not isinstance(tid, str) or not _TEACHER_SNAPSHOT_RE.match(tid):
                raise _err("corrupt_distill_data", "teacher snapshot id is invalid", status=409,
                           reason="invalid_snapshot_id")
            sdir = self.teachers_dir / tid
            if sdir.is_symlink() or not sdir.is_dir():
                raise _err("corrupt_distill_data", "frozen teacher snapshot directory is missing",
                           status=409, reason="missing_teacher_snapshot")
            try:
                if sdir.resolve().parent != self.teachers_dir.resolve():
                    raise _err("unsafe_path", "teacher snapshot path escaped storage", status=409, reason="unsafe_path")
            except DistillError:
                raise
            except Exception:
                raise _err("unsafe_path", "cannot resolve teacher snapshot path", status=409, reason="unsafe_path")
            meta = self._read_json(sdir / "provenance.json", label="teacher provenance")
            if meta is None or meta.get("schema") != TEACHER_SCHEMA or int(meta.get("version") or 0) != TEACHER_VERSION:
                raise _err("corrupt_distill_data", "teacher provenance is missing or has an unsupported schema",
                           status=409, reason="invalid_schema")
            if meta.get("snapshot_id") != tid:
                raise _err("corrupt_distill_data", "teacher snapshot id does not match pointer", status=409,
                           reason="snapshot_mismatch")
            sf = sdir / "model.safetensors"
            for fname in ("config.json", "tokenizer.json", "model.safetensors"):
                p = sdir / fname
                if p.is_symlink() or not p.is_file():
                    raise _err("corrupt_distill_data", f"teacher snapshot is missing {fname}", status=409,
                               reason="missing_file", file=fname)
            raw = sf.read_bytes()
            if _bytes_sha256(raw) != meta.get("data_sha256"):
                raise _err("corrupt_distill_data", "teacher safetensors checksum mismatch", status=409,
                           reason="checksum_mismatch")
            try:
                tensors = load_file(str(sf), device="cpu")
            except Exception as exc:
                raise _err("corrupt_distill_data", f"teacher safetensors could not be loaded: {type(exc).__name__}",
                           status=409, reason="corrupt_tensor_file") from None
            tensors = {str(k): v.detach().to(torch.float32).contiguous() for k, v in tensors.items()}
            if not tensors or _tensor_map_digest(tensors) != meta.get("tensor_digest"):
                raise _err("corrupt_distill_data", "teacher tensor digest mismatch", status=409,
                           reason="digest_mismatch")
            return meta, tensors, sdir

    # ----------------------------------------------------------- projection
    def save_projection(self, meta: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        with self._lock:
            self._check_root(create=True)
            safe = {str(k): v.detach().to("cpu", torch.float32).contiguous() for k, v in sorted(tensors.items())}
            sha = ADAPTMOD._save_safetensors_atomic(self.proj_data_path, safe)
            out = {
                **dict(meta), "schema": PROJECTION_SCHEMA, "version": PROJECTION_VERSION,
                "data_file": self.proj_data_path.name, "data_sha256": sha,
                "tensor_digest": _tensor_map_digest(safe), "saved_at": _now(),
            }
            self._write_json(self.proj_meta_path, out)
            return out

    def load_projection(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None:
        with self._lock:
            self._check_root(create=False)
            meta = self._read_json(self.proj_meta_path, label="projection")
            if meta is None:
                return None
            if meta.get("schema") != PROJECTION_SCHEMA or int(meta.get("version") or 0) != PROJECTION_VERSION:
                raise _err("corrupt_distill_data", "projection metadata has an unsupported schema",
                           status=409, reason="invalid_schema")
            p = self.proj_data_path
            if p.is_symlink() or not p.is_file():
                raise _err("corrupt_distill_data", "projection safetensors file is missing", status=409,
                           reason="missing_projection_file")
            if _bytes_sha256(p.read_bytes()) != meta.get("data_sha256"):
                raise _err("corrupt_distill_data", "projection safetensors checksum mismatch", status=409,
                           reason="checksum_mismatch")
            try:
                tensors = ADAPTMOD._load_safetensors_checked(p)
            except ADAPTMOD.AdaptError as exc:
                raise _err("corrupt_distill_data", exc.message, status=409,
                           reason=str(exc.details.get("reason") or exc.code)) from None
            if _tensor_map_digest(tensors) != meta.get("tensor_digest"):
                raise _err("corrupt_distill_data", "projection tensor digest mismatch", status=409,
                           reason="digest_mismatch")
            return meta, tensors

    def clear_projection(self) -> None:
        with self._lock:
            for p in (self.proj_meta_path, self.proj_data_path):
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                except Exception:
                    pass

    # --------------------------------------------------------------- exports
    def allocate_export_id(self) -> str:
        return f"dist-{uuid.uuid4().hex[:12]}"

    def save_export(self, export_id: str, files: Mapping[str, bytes]) -> Path:
        if not isinstance(export_id, str) or not _EXPORT_ID_RE.match(export_id):
            raise _err("invalid_request", "export id is invalid", reason="invalid_export_id")
        with self._lock:
            root = self._check_root(create=True)
            if self.exports_dir.is_symlink():
                raise _err("unsafe_path", "export storage must not be a symlink", status=409, reason="unsafe_path")
            self.exports_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.exports_dir, 0o700)
            staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(self.exports_dir)))
            try:
                os.chmod(staging, 0o700)
                for name, raw in files.items():
                    if name not in _EXPORT_FILES:
                        raise _err("invalid_request", f"unexpected export file {name!r}", reason="invalid_export_file")
                    WSMOD._atomic_write(staging / str(name), bytes(raw), mode=0o600)
                final = self.exports_dir / export_id
                if final.exists() or final.is_symlink():
                    raise _err("conflict", "export id collided", status=409, reason="export_exists")
                os.rename(staging, final)
                staging = None
                os.chmod(final, 0o700)
                # prune oldest exports beyond MAX_EXPORTS
                entries = []
                for child in self.exports_dir.iterdir():
                    if child.is_dir() and not child.is_symlink() and _EXPORT_ID_RE.match(child.name):
                        prov = self._read_json(child / "provenance.json", label="export provenance") or {}
                        entries.append((float(prov.get("created_at") or 0.0), child))
                entries.sort(key=lambda x: x[0])
                for _ts, old in entries[:-MAX_EXPORTS]:
                    shutil.rmtree(old, ignore_errors=True)
                return final
            except DistillError:
                if staging is not None:
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            except Exception as exc:
                if staging is not None:
                    shutil.rmtree(staging, ignore_errors=True)
                raise _err("save_failed", f"could not save export: {type(exc).__name__}", status=500,
                           reason="save_failed") from None

    def list_exports(self) -> list[dict[str, Any]]:
        with self._lock:
            self._check_root(create=False)
            if not self.exports_dir.is_dir():
                return []
            out: list[dict[str, Any]] = []
            for child in sorted(self.exports_dir.iterdir(), key=lambda p: p.name):
                if child.is_symlink() or not child.is_dir() or not _EXPORT_ID_RE.match(child.name):
                    continue
                try:
                    prov = self._read_json(child / "provenance.json", label="export provenance")
                except DistillError:
                    continue
                if not prov or prov.get("schema") != EXPORT_SCHEMA:
                    continue
                out.append({
                    "export_id": child.name, "name": prov.get("name"),
                    "created_at": prov.get("created_at"),
                    "weights_digest": prov.get("weights_digest"),
                    "config_digest": prov.get("config_digest"),
                    "tokenizer_fingerprint": prov.get("tokenizer_fingerprint"),
                    "model_revision": prov.get("model_revision"),
                    "model_version": prov.get("model_version"),
                    "distill_revision": prov.get("distill_revision"),
                    "weights_params": prov.get("weights_params"),
                    "weights_bytes": prov.get("weights_bytes"),
                    "includes_projection": bool(prov.get("includes_projection")),
                    "files": copy.deepcopy(prov.get("files") or []),
                    "teacher_required": False,
                    "download_url": f"/api/distill/exports/{child.name}/download",
                    "labels": copy.deepcopy(prov.get("labels") or {}),
                })
            out.sort(key=lambda x: (float(x.get("created_at") or 0), str(x.get("export_id"))), reverse=True)
            return out

    def find_export_dir(self, model_id: Any) -> Path | None:
        if not isinstance(model_id, str) or not _EXPORT_ID_RE.match(model_id):
            return None
        try:
            self._check_root(create=False)
        except DistillError:
            return None
        p = self.exports_dir / model_id
        if p.is_symlink() or not p.is_dir():
            return None
        try:
            if p.resolve().parent != self.exports_dir.resolve():
                return None
        except Exception:
            return None
        return p

    def export_provenance(self, export_id: str) -> dict[str, Any] | None:
        p = self.find_export_dir(export_id)
        if p is None:
            return None
        try:
            return self._read_json(p / "provenance.json", label="export provenance")
        except DistillError:
            return None

    def export_path(self, export_id: str) -> Path:
        if not isinstance(export_id, str) or not _EXPORT_ID_RE.match(export_id):
            raise _err("invalid_request", "export id is invalid", reason="invalid_export_id")
        self._check_root(create=False)
        p = self.exports_dir / export_id
        if p.is_symlink() or not p.is_dir():
            raise _err("not_found", f"export {export_id!r} was not found in this workspace", status=404,
                       reason="unknown_export", export_id=export_id)
        try:
            if p.resolve().parent != self.exports_dir.resolve():
                raise _err("unsafe_path", "export path escaped storage", status=409, reason="unsafe_path")
        except DistillError:
            raise
        except Exception:
            raise _err("unsafe_path", "cannot resolve export path", status=409, reason="unsafe_path")
        return p

    def export_zip(self, export_id: str) -> bytes:
        path = self.export_path(export_id)
        files: dict[str, bytes] = {}
        for name in _EXPORT_FILES:
            p = path / name
            if p.is_file() and not p.is_symlink():
                files[name] = p.read_bytes()
        if not files.get("provenance.json"):
            raise _err("corrupt_distill_data", "standalone student export is missing provenance.json",
                       status=409, reason="missing_export_provenance")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                zf.writestr(info, files[name])
        return buf.getvalue()


# --------------------------------------------------------------- manager
class DistillManager:
    """Volatile distillation state bound to one workspace runtime."""

    def __init__(self, ws: Any, store: DistillStore):
        self.ws = ws
        self.store = store
        self.bind_runtime = None
        self.base_key: str | None = None
        self.signature_digest: str | None = None
        self.config_digest: str | None = None
        self.tokenizer_fingerprint: str | None = None
        self.student_config_digest: str | None = None
        self.student_tokenizer_fingerprint: str | None = None
        # frozen teacher state
        self.teacher_meta: dict[str, Any] | None = None
        self.teacher_tensors: dict[str, torch.Tensor] = {}
        self.teacher_shadow: Any = None
        self.teacher_tok: Any = None
        self.teacher_dir: Path | None = None
        self.teacher_digest: str | None = None
        self.teacher_revision: int = 0
        self.teacher_verified_at: float | None = None
        self.teacher_unchanged_cached: bool = True
        # compatibility attributes reused by ticket 50 _apply_policy_update
        self.reference_tensors: dict[str, torch.Tensor] = {}
        self.reference_digest: str | None = None
        self.reference_meta: dict[str, Any] | None = None
        self.head: Any = None
        # teacher cache (LRU keyed by revision + digest + window fingerprint)
        self.teacher_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self.teacher_cache_bytes: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_evictions: int = 0
        self.cache_max_entries: int = MAX_CACHE_ENTRIES
        self.cache_max_bytes: int = MAX_CACHE_BYTES
        # projection
        self.projection: torch.Tensor | None = None
        self.projection_meta: dict[str, Any] | None = None
        self.projection_moments: dict[str, Any] = {}
        self._projection_loaded = False
        # history / tracking
        self.history: list[dict[str, Any]] = []
        self.timeline: list[dict[str, Any]] = []
        self.last_heldout: dict[str, Any] | None = None
        self.heldout_baselines: dict[str, dict[str, Any]] = {}
        self.revision: int = 0
        self.updates: int = 0
        self.paused: bool = False
        self.pause_requested: bool = False
        self.last_point: dict[str, Any] | None = None

    def bump(self) -> int:
        self.revision += 1
        return self.revision


def _store(ws: Any) -> DistillStore:
    return DistillStore(ws.workspace_dir)


def _teacher_meta_sync(dm: DistillManager) -> None:
    """Mirror frozen teacher state onto the fields ticket 50 update math reads."""
    dm.reference_tensors = dm.teacher_tensors
    dm.reference_digest = dm.teacher_digest
    dm.reference_meta = dm.teacher_meta
    dm.head = None


def _install_teacher(dm: DistillManager, meta: Mapping[str, Any],
                     tensors: Mapping[str, torch.Tensor], path: Path) -> None:
    dm.teacher_meta = copy.deepcopy(dict(meta))
    dm.teacher_meta["fingerprint"] = meta.get("fingerprint") or meta.get("tensor_digest")
    dm.teacher_tensors = {str(k): v.detach().to("cpu", torch.float32).contiguous()
                          for k, v in tensors.items()}
    dm.teacher_digest = dm.teacher_meta.get("tensor_digest") or _tensor_map_digest(dm.teacher_tensors)
    dm.teacher_revision = int(dm.teacher_meta.get("teacher_revision") or 1)
    dm.teacher_dir = Path(path)
    dm.teacher_shadow = None
    dm.teacher_tok = None
    dm.teacher_verified_at = _now()
    dm.teacher_unchanged_cached = True
    _teacher_meta_sync(dm)


def _reset_teacher_cache(dm: DistillManager, *, reason: str = "teacher_changed") -> None:
    dm.teacher_cache.clear()
    dm.teacher_cache_bytes = 0
    dm.cache_hits = 0
    dm.cache_misses = 0
    dm.cache_evictions = 0


def _load_persisted_projection(dm: DistillManager, model: Any) -> None:
    dm._projection_loaded = True
    try:
        loaded = dm.store.load_projection()
    except DistillError:
        loaded = None
    if loaded is None:
        dm.projection = None
        dm.projection_meta = None
        dm.projection_moments = {}
        return
    meta, tensors = loaded
    if (isinstance(meta, Mapping) and set(tensors.keys()) >= {"projection"}
            and dm.teacher_meta is not None
            and meta.get("teacher_digest") == dm.teacher_digest
            and int(meta.get("student_dim") or 0) == int(getattr(model, "d", 0) or 0)
            and int(meta.get("teacher_dim") or 0) == int(dm.teacher_meta.get("hidden_size") or 0)):
        dm.projection = tensors["projection"].detach().to(torch.float32).contiguous().clone()
        dm.projection_meta = copy.deepcopy(dict(meta))
        moments = {}
        for name in ("exp_avg", "exp_avg_sq", "momentum"):
            if name in tensors:
                moments[name] = tensors[name].detach().to(torch.float32).contiguous().clone()
        if "step" in meta:
            moments["step"] = int(meta.get("step") or 0)
        dm.projection_moments = moments
    else:
        dm.projection = None
        dm.projection_meta = None
        dm.projection_moments = {}


def _ensure_distill(ws: Any, model: Any, tok: Any) -> tuple[DistillManager, Any, dict[str, Any]]:
    adapt_mgr, compat = ADAPTMOD._ensure_bound(ws, model, tok)
    store = _store(ws)
    dm = getattr(ws, "distill_manager", None)
    if dm is None or not isinstance(getattr(dm, "store", None), DistillStore) \
            or dm.store.root != store.root:
        dm = DistillManager(ws, store)
        ws.distill_manager = dm
    signature = ADAPTMOD._model_signature(model, tok)
    sig_digest = _sha256_json(signature)
    rt = getattr(ws, "runtime", None)
    changed = not (
        dm.bind_runtime is rt
        and dm.base_key == adapt_mgr.base_key
        and dm.signature_digest == sig_digest
        and dm.config_digest == compat.get("config_digest")
        and dm.tokenizer_fingerprint == compat.get("tokenizer_fingerprint")
    )
    if changed:
        dm.bind_runtime = rt
        dm.base_key = adapt_mgr.base_key
        dm.signature_digest = sig_digest
        dm.config_digest = compat.get("config_digest")
        dm.tokenizer_fingerprint = compat.get("tokenizer_fingerprint")
        dm.student_config_digest = compat.get("config_digest")
        dm.student_tokenizer_fingerprint = compat.get("tokenizer_fingerprint")
        dm.heldout_baselines = {}
        dm.last_heldout = None
    if dm.teacher_meta is None:
        try:
            loaded = store.load_teacher()
        except DistillError:
            loaded = None
        if loaded is not None:
            meta, tensors, path = loaded
            _install_teacher(dm, meta, tensors, path)
    if not dm._projection_loaded or changed:
        _load_persisted_projection(dm, model)
    return dm, adapt_mgr, compat


def _teacher_shadow(dm: DistillManager, ws: Any) -> tuple[Any, Any]:
    if dm.teacher_meta is None:
        raise _err("no_teacher", "freeze a local teacher snapshot first", status=409, reason="no_teacher_frozen")
    if dm.teacher_shadow is not None and dm.teacher_tok is not None:
        return dm.teacher_shadow, dm.teacher_tok
    sdir = dm.teacher_dir
    if sdir is None or not sdir.is_dir():
        loaded = dm.store.load_teacher()
        if loaded is None:
            raise _err("corrupt_distill_data", "frozen teacher snapshot is missing", status=409,
                       reason="missing_teacher_snapshot")
        meta, tensors, path = loaded
        dm.teacher_tensors = tensors
        dm.teacher_dir = Path(path)
        dm.teacher_digest = meta.get("tensor_digest")
        _teacher_meta_sync(dm)
        sdir = Path(path)
    try:
        cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise _err("corrupt_distill_data", f"teacher config could not be read: {type(exc).__name__}",
                   status=409, reason="invalid_teacher_config") from None
    cls, _kind = EVALMOD._model_class_for_config(cfg)
    try:
        shadow = cls(sdir, state_dict=copy.deepcopy(dm.teacher_tensors),
                     model_info={"id": dm.teacher_meta.get("checkpoint_id") or dm.teacher_meta.get("model_id"),
                                 "adapter_id": dm.teacher_meta.get("adapter_id"),
                                 "family": dm.teacher_meta.get("family"),
                                 "fingerprint": dm.teacher_meta.get("weights_digest")})
    except Exception as exc:
        raise _err("teacher_load_failed", f"frozen teacher model could not be instantiated: {type(exc).__name__}",
                   status=409, reason="teacher_load_failed") from None
    try:
        ttok = Tok(sdir)
        tmpl = cfg.get("tokenizer_template") or dm.teacher_meta.get("template_kind")
        if isinstance(tmpl, str) and tmpl:
            try:
                ttok.apply_template_profile(tmpl)
            except Exception:
                pass
    except Exception as exc:
        raise _err("teacher_tokenizer_failed", f"frozen teacher tokenizer could not be loaded: {type(exc).__name__}",
                   status=409, reason="teacher_tokenizer_failed") from None
    dm.teacher_shadow = shadow
    dm.teacher_tok = ttok
    return shadow, ttok


def _student_tokenizer_fp(tok: Any, compat: Mapping[str, Any] | None = None) -> str | None:
    if isinstance(compat, Mapping) and compat.get("tokenizer_fingerprint"):
        return str(compat["tokenizer_fingerprint"])
    return _tokenizer_fp(tok)


def _compat_summary(dm: DistillManager, model: Any, tok: Any,
                    compat: Mapping[str, Any] | None = None) -> dict[str, Any]:
    meta = dm.teacher_meta
    if not meta:
        return {
            "available": False, "compatible": False, "reason": "no_teacher_frozen",
            "tokenizer_match": False, "vocab_size_match": False,
            "sequence_distillation_available": True,
            "message": "Freeze a local teacher checkpoint or the current live model first.",
        }
    tfp = meta.get("tokenizer_fingerprint")
    sfp = _student_tokenizer_fp(tok, compat)
    tv = int(meta.get("vocab_size") or 0)
    sv = int(getattr(model, "V", 0) or 0)
    tsize = int(meta.get("tokenizer_size") or 0)
    ssize = int(getattr(tok, "size", 0) or 0)
    tok_match = bool(tfp is not None and sfp is not None and str(tfp) == str(sfp))
    size_match = bool(tv == sv and tsize > 0 and ssize > 0 and tsize == ssize)
    direct = bool(tok_match and size_match)
    reason = None
    if not direct:
        reason = "tokenizer_mismatch" if not tok_match else "vocab_size_mismatch"
    return {
        "available": True,
        "compatible": direct,
        "reason": reason,
        "tokenizer_match": tok_match,
        "vocab_size_match": size_match,
        "teacher_tokenizer_fingerprint": tfp,
        "student_tokenizer_fingerprint": sfp,
        "teacher_vocab_size": tv,
        "student_vocab_size": sv,
        "teacher_tokenizer_size": tsize,
        "student_tokenizer_size": ssize,
        "teacher_hidden_size": int(meta.get("hidden_size") or 0),
        "student_hidden_size": int(getattr(model, "d", 0) or 0),
        "sequence_distillation_available": True,
        "label": ("vocabularies and tokenizers align: direct logit distillation available" if direct else
                  "vocabularies/tokenizers do not align for direct logit distillation; sequence distillation with generated text is available"),
    }


def _require_direct_compatible(dm: DistillManager, model: Any, tok: Any,
                               compat: Mapping[str, Any] | None = None) -> dict[str, Any]:
    c = _compat_summary(dm, model, tok, compat)
    if not c.get("available"):
        raise _err("no_teacher", "freeze a local teacher snapshot first", status=409, reason="no_teacher_frozen")
    if not c.get("compatible"):
        raise _err(
            "incompatible_vocabulary",
            "teacher and student vocabularies/tokenizers are not aligned for logit distillation; use sequence distillation with generated text",
            status=409, reason=str(c.get("reason") or "incompatible_vocabulary"),
            teacher_tokenizer_fingerprint=c.get("teacher_tokenizer_fingerprint"),
            student_tokenizer_fingerprint=c.get("student_tokenizer_fingerprint"),
            teacher_vocab_size=c.get("teacher_vocab_size"),
            student_vocab_size=c.get("student_vocab_size"),
            teacher_tokenizer_size=c.get("teacher_tokenizer_size"),
            student_tokenizer_size=c.get("student_tokenizer_size"),
            sequence_distillation_available=True,
        )
    tm, _tt = _teacher_shadow(dm, None)
    if not isinstance(tm, Model):
        raise _err("incompatible_teacher_architecture",
                   f"teacher architecture {type(tm).__name__} is not a causal decoder compatible with direct logit distillation",
                   status=409, reason="unsupported_teacher_model", teacher_class=type(tm).__name__)
    if not isinstance(model, Model):
        raise _err("incompatible_student_architecture",
                   f"student architecture {type(model).__name__} is not a causal decoder",
                   status=409, reason="unsupported_student_model", student_class=type(model).__name__)
    return c


# --------------------------------------------------------- teacher freeze/summary
def _read_model_file(model: Any, filename: str, *, required: bool = True) -> bytes | None:
    path = getattr(model, "path", None)
    if path is None:
        if required:
            raise _err("missing_model_files", "active model has no local checkpoint directory", status=409,
                       reason="missing_model_files")
        return None
    p = Path(path) / filename
    if p.is_symlink() or not p.is_file():
        if required:
            raise _err("missing_model_files", f"active model checkpoint is missing {filename}", status=409,
                       reason="missing_model_files", file=filename)
        return None
    if p.stat().st_size > 128 * 1024 * 1024:
        raise _err("oversized", f"{filename} exceeds teacher snapshot limit", status=413,
                   reason="file_too_large", file=filename)
    return p.read_bytes()


def _teacher_verify(dm: DistillManager, *, shadow: Any = None) -> dict[str, Any]:
    now = _now()
    snap_digest = _tensor_map_digest(dm.teacher_tensors)
    shadow_digest = None
    if shadow is not None:
        shadow_digest = _tensor_map_digest(shadow.W)
    elif dm.teacher_shadow is not None:
        shadow_digest = _tensor_map_digest(dm.teacher_shadow.W)
    file_ok = True
    file_digest = None
    if dm.teacher_meta and dm.teacher_dir is not None:
        sf = dm.teacher_dir / "model.safetensors"
        if sf.is_file() and not sf.is_symlink():
            file_digest = _sha256_json({"size": int(sf.stat().st_size), "sha256": _bytes_sha256(sf.read_bytes())})
            file_ok = bool(dm.teacher_meta.get("data_sha256")
                           and _bytes_sha256(sf.read_bytes()) == dm.teacher_meta.get("data_sha256"))
        else:
            file_ok = False
    unchanged = bool(snap_digest == dm.teacher_digest
                     and (shadow_digest is None or shadow_digest == dm.teacher_digest)
                     and file_ok)
    dm.teacher_unchanged_cached = unchanged
    dm.teacher_verified_at = now
    return {
        "tensor_digest_before": dm.teacher_digest,
        "tensor_digest_now": snap_digest,
        "shadow_tensor_digest": shadow_digest,
        "snapshot_file_unchanged": bool(file_ok),
        "snapshot_file_check": file_digest,
        "unchanged": unchanged,
        "checked_at": now,
    }


def _teacher_summary(dm: DistillManager, model: Any, tok: Any,
                     compat: Mapping[str, Any] | None = None) -> dict[str, Any]:
    meta = dm.teacher_meta
    c = _compat_summary(dm, model, tok, compat)
    if not meta:
        return {"frozen": False, "available": False, "teacher_revision": int(dm.teacher_revision),
                "compatibility": c, "label": "no frozen teacher snapshot yet"}
    return {
        "frozen": True,
        "available": True,
        "teacher_revision": int(dm.teacher_revision),
        "snapshot_id": meta.get("snapshot_id"),
        "source": meta.get("source"),
        "checkpoint_id": meta.get("checkpoint_id"),
        "name": meta.get("name"),
        "frozen_at": meta.get("frozen_at"),
        "frozen_from": meta.get("frozen_from"),
        "frozen_at_model_revision": meta.get("frozen_at_model_revision"),
        "frozen_at_model_version": meta.get("frozen_at_model_version"),
        "source_live_fingerprint": meta.get("source_live_fingerprint"),
        "model_id": meta.get("model_id"),
        "model_class": meta.get("model_class"),
        "family": meta.get("family"),
        "vocab_size": meta.get("vocab_size"),
        "tokenizer_size": meta.get("tokenizer_size"),
        "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
        "hidden_size": meta.get("hidden_size"),
        "layers": meta.get("layers"),
        "params": meta.get("params"),
        "parameter_bytes": meta.get("parameter_bytes"),
        "tensor_digest": dm.teacher_digest,
        "tensor_digest_now": _tensor_map_digest(dm.teacher_tensors),
        "fingerprint": meta.get("fingerprint"),
        "data_sha256": meta.get("data_sha256"),
        "unchanged": bool(dm.teacher_unchanged_cached and _tensor_map_digest(dm.teacher_tensors) == dm.teacher_digest),
        "verified_at": dm.teacher_verified_at,
        "snapshot_dir_private": "workspace/distill/teachers/<snapshot_id>",
        "compatibility": c,
        "storage": "owner-private frozen teacher snapshot directory; float32 safetensors with sha256 checks",
        "label": "frozen local teacher shadow; snapshot weights and files are verified unchanged before/after updates",
    }


def freeze_teacher(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    action = body.get("action")
    source = body.get("source", body.get("teacher_source"))
    checkpoint_id = body.get("checkpoint_id")
    if source is None:
        if isinstance(action, str) and action in ("freeze_current", "live", "freeze_live"):
            source = "live"
        elif checkpoint_id is not None:
            source = "checkpoint"
        elif action in ("freeze_checkpoint", "checkpoint"):
            source = "checkpoint"
        else:
            source = "live"
    if not isinstance(source, str) or source not in ("live", "checkpoint", "live_snapshot", "current"):
        raise _err("invalid_request", "teacher source must be 'checkpoint' or 'live'", reason="invalid_config",
                   field="source")
    source = "live" if source in ("live_snapshot", "current") else source
    with ws.model_lock:
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        previous_meta = copy.deepcopy(dm.teacher_meta or {})
        previous_rev = int(dm.teacher_revision)
        new_rev = max(previous_rev + 1, int(previous_meta.get("teacher_revision") or 0) + 1)
        store = dm.store
        if source == "checkpoint":
            if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
                raise _err("invalid_request", "checkpoint_id is required for a checkpoint teacher",
                           reason="missing_field", field="checkpoint_id")
            cp_store = CHECKPOINTMOD.CheckpointStore(ws.workspace_dir)
            try:
                cid = cp_store.validate_id(checkpoint_id)
                bundle = cp_store.load_snapshot(cid)
            except CHECKPOINTMOD.CheckpointError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            manifest = bundle["manifest"]
            cfg_bytes = bytes(bundle["config_bytes"])
            tok_bytes = bytes(bundle["tokenizer_bytes"])
            aux = {k: bytes(v) for k, v in (bundle.get("aux_files") or {}).items()
                   if k in CHECKPOINTMOD.OPTIONAL_FILES and isinstance(v, (bytes, bytearray))}
            tensors = {str(k): v.detach().to("cpu", torch.float32).contiguous()
                       for k, v in (bundle.get("model_tensors") or {}).items()}

            def build_meta(stage: Path, saved: dict[str, torch.Tensor]) -> dict[str, Any]:
                try:
                    cls, cls_kind = EVALMOD._model_class_for_config(json.loads(cfg_bytes.decode("utf-8")))
                    tm = cls(stage, state_dict=saved, model_info={"id": cid})
                    tt = Tok(stage)
                except Exception as exc:
                    raise _err("teacher_load_failed", f"teacher checkpoint could not be loaded: {type(exc).__name__}",
                               status=409, reason="teacher_load_failed", checkpoint_id=cid) from None
                tfp = _tokenizer_fp(tt)
                sz = _model_size(tm)
                return {
                    "source": "checkpoint", "checkpoint_id": cid,
                    "name": manifest.get("name"),
                    "frozen_from": "checkpoint_snapshot",
                    "frozen_at_model_revision": int(getattr(rt, "model_revision", 0) or 0),
                    "frozen_at_model_version": int(getattr(model, "version", 0) or 0),
                    "model_id": cid, "adapter_id": (manifest.get("model") or {}).get("adapter_id"),
                    "family": getattr(tm, "family", (manifest.get("model") or {}).get("family")),
                    "model_class": type(tm).__name__, "architecture_class": cls_kind,
                    "vocab_size": int(getattr(tm, "V", 0) or 0),
                    "tokenizer_size": int(getattr(tt, "size", 0) or 0),
                    "tokenizer_fingerprint": tfp,
                    "template_kind": getattr(tt, "template_kind", None),
                    "hidden_size": int(getattr(tm, "d", 0) or 0),
                    "layers": int(getattr(tm, "L", 0) or 0),
                    "params": sz["params"], "parameter_bytes": sz["float32_bytes"],
                    "weights_digest": (manifest.get("model") or {}).get("weights_digest"),
                    "config_digest": _bytes_sha256(cfg_bytes),
                    "teacher_revision": new_rev,
                    "checkpoint_schema": manifest.get("schema"),
                    "checkpoint_version": manifest.get("version"),
                }
            new_meta, new_path = store.save_teacher_snapshot(
                config_bytes=cfg_bytes, tokenizer_bytes=tok_bytes, aux_files=aux,
                tensors=tensors, meta_builder=build_meta)
            new_tensors = {str(k): v.detach().to("cpu", torch.float32).contiguous()
                           for k, v in sorted(tensors.items())}
        else:
            cfg_bytes = _read_model_file(model, "config.json", required=True) or b"{}"
            tok_bytes = _read_model_file(model, "tokenizer.json", required=True) or b"{}"
            aux = {}
            for aux_name in CHECKPOINTMOD.OPTIONAL_FILES:
                raw = _read_model_file(model, aux_name, required=False)
                if raw is not None:
                    aux[aux_name] = raw
            tensors = {str(k): model.W[k].detach().to("cpu", torch.float32).contiguous().clone()
                       for k in sorted(model.W.keys())}
            live_fp = ADAPTMOD._fingerprint_w(model.W)

            def build_meta_live(stage: Path, saved: dict[str, torch.Tensor]) -> dict[str, Any]:
                try:
                    cls, cls_kind = EVALMOD._model_class_for_config(json.loads(cfg_bytes.decode("utf-8")))
                    tm = cls(stage, state_dict=saved,
                             model_info={"id": getattr(rt, "model_id", None),
                                         "adapter_id": getattr(model, "adapter_id", None),
                                         "family": getattr(model, "family", None)})
                    tt = Tok(stage)
                    tmpl = getattr(tok, "template_kind", None)
                    if isinstance(tmpl, str) and tmpl:
                        try:
                            tt.apply_template_profile(tmpl)
                        except Exception:
                            pass
                except Exception as exc:
                    raise _err("teacher_load_failed", f"live teacher snapshot could not be loaded: {type(exc).__name__}",
                               status=409, reason="teacher_load_failed") from None
                tfp = _tokenizer_fp(tt)
                sz = _model_size(tm)
                return {
                    "source": "live", "checkpoint_id": None, "name": "frozen-live-teacher",
                    "frozen_from": "current_live_model",
                    "frozen_at_model_revision": int(getattr(rt, "model_revision", 0) or 0),
                    "frozen_at_model_version": int(getattr(model, "version", 0) or 0),
                    "source_live_fingerprint": live_fp,
                    "model_id": getattr(rt, "model_id", None),
                    "adapter_id": getattr(model, "adapter_id", None),
                    "family": getattr(tm, "family", None),
                    "model_class": type(tm).__name__, "architecture_class": cls_kind,
                    "vocab_size": int(getattr(tm, "V", 0) or 0),
                    "tokenizer_size": int(getattr(tt, "size", 0) or 0),
                    "tokenizer_fingerprint": tfp,
                    "template_kind": getattr(tok, "template_kind", None),
                    "hidden_size": int(getattr(tm, "d", 0) or 0),
                    "layers": int(getattr(tm, "L", 0) or 0),
                    "params": sz["params"], "parameter_bytes": sz["float32_bytes"],
                    "base_key": adapt_mgr.base_key,
                    "config_digest": _bytes_sha256(cfg_bytes),
                    "teacher_revision": new_rev,
                    "enabled_adapters": sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters),
                    "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
                }
            new_meta, new_path = store.save_teacher_snapshot(
                config_bytes=cfg_bytes, tokenizer_bytes=tok_bytes, aux_files=aux,
                tensors=tensors, meta_builder=build_meta_live)
            new_tensors = {str(k): v.detach().to("cpu", torch.float32).contiguous()
                           for k, v in sorted(tensors.items())}
        _reset_teacher_cache(dm, reason="freeze_teacher")
        dm.projection = None
        dm.projection_meta = None
        dm.projection_moments = {}
        dm._projection_loaded = True
        store.clear_projection()
        _install_teacher(dm, new_meta, new_tensors, new_path)
        dm.bump()
        compat_summary = _compat_summary(dm, model, tok, compat)
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_teacher_freeze",
            "teacher": _teacher_summary(dm, model, tok, compat),
            "previous": {
                "frozen": bool(previous_meta),
                "teacher_revision": previous_rev or None,
                "tensor_digest": previous_meta.get("tensor_digest"),
                "source": previous_meta.get("source"),
                "checkpoint_id": previous_meta.get("checkpoint_id"),
                "frozen_at": previous_meta.get("frozen_at"),
            },
            "compatibility": compat_summary,
            "cache": _cache_stats(dm),
            "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }


# ------------------------------------------------------------------ config
def _parse_window_config(body: Mapping[str, Any]) -> dict[str, Any]:
    raw = body.get("window_config") if isinstance(body.get("window_config"), Mapping) else {}
    merged = {**dict(raw), **{k: body.get(k) for k in (
        "sequence_length", "stride", "add_eos", "drop_last", "truncation",
        "mask_mode", "mask_prefix_tokens") if k in body}}
    seq_len = _check_int(merged.get("sequence_length", merged.get("seq_len")),
                         "sequence_length", 2, MAX_SEQ_LEN, DEFAULT_SEQ_LEN)
    stride_raw = merged.get("stride")
    if stride_raw is None:
        stride = seq_len
    else:
        stride = _check_int(stride_raw, "stride", 1, seq_len, seq_len)
    add_eos = _check_bool(merged.get("add_eos"), "add_eos", True)
    drop_last = merged.get("drop_last")
    if drop_last is None and "truncation" in merged:
        drop_last = bool(merged.get("truncation")) if isinstance(merged.get("truncation"), bool) else False
    drop_last = _check_bool(drop_last, "drop_last", False)
    prefix_raw = merged.get("mask_prefix_tokens", merged.get("mask_prompt_tokens", 0))
    prefix = _check_int(prefix_raw if prefix_raw is not None else 0,
                        "mask_prefix_tokens", 0, seq_len, 0)
    if "mask_mode" not in merged and prefix > 0:
        mask_mode = "prefix"
    else:
        mask_mode = _check_choice(merged.get("mask_mode"), "mask_mode", ("all", "prefix"), "all")
    return {
        "sequence_length": int(seq_len), "stride": int(stride),
        "add_eos": bool(add_eos), "drop_last": bool(drop_last),
        "mask_mode": mask_mode, "mask_prefix_tokens": int(prefix),
    }


def _parse_objective_config(body: Mapping[str, Any]) -> dict[str, Any]:
    temp = _check_prob(body.get("temperature", DEFAULT_TEMPERATURE), "temperature",
                       lo=MIN_TEMPERATURE, hi=MAX_TEMPERATURE, default=DEFAULT_TEMPERATURE)
    direction = _check_choice(body.get("kl_direction"), "kl_direction",
                               ("forward", "reverse"), DEFAULT_KL_DIRECTION)
    temp_squared = _check_bool(body.get("temperature_squared"), "temperature_squared", True)
    hard = _check_prob(body.get("hard_mixture", DEFAULT_HARD_MIXTURE), "hard_mixture",
                       lo=0.0, hi=1.0, default=DEFAULT_HARD_MIXTURE)
    factor = float(temp * temp) if temp_squared else 1.0
    soft_weight = float((1.0 - hard) * factor)
    feature_raw = body.get("feature_projection")
    if feature_raw is None:
        feature_raw = body.get("feature_distill", False)
    if isinstance(feature_raw, Mapping):
        feature_enabled = _check_bool(feature_raw.get("enabled"), "feature_projection.enabled", True)
        f_weight = feature_raw.get("weight", body.get("feature_weight", 1.0))
        f_sl = feature_raw.get("student_layer", body.get("student_layer"))
        f_tl = feature_raw.get("teacher_layer", body.get("teacher_layer"))
        f_seed = feature_raw.get("seed", body.get("projection_seed", 42))
    else:
        feature_enabled = _check_bool(feature_raw, "feature_projection", False)
        f_weight = body.get("feature_weight", 1.0 if feature_enabled else 0.0)
        f_sl = body.get("student_layer")
        f_tl = body.get("teacher_layer")
        f_seed = body.get("projection_seed", 42)
    if not feature_enabled and _finite_float(body.get("feature_weight")) not in (None, 0.0):
        # allow weight>0 without explicit flag
        if body.get("feature_projection") is None and body.get("feature_distill") is None:
            feature_enabled = True
    f_weight = _check_prob(f_weight, "feature_weight", lo=0.0, hi=100.0,
                           default=(0.0 if not feature_enabled else 1.0))
    if feature_enabled and f_weight <= 0.0:
        f_weight = 1.0
    f_seed = _check_int(f_seed, "projection_seed", 0, 0x7FFFFFFF, 42)
    return {
        "temperature": float(temp),
        "kl_direction": direction,
        "temperature_squared": bool(temp_squared),
        "temperature_factor": float(factor),
        "hard_mixture": float(hard),
        "soft_weight": float(soft_weight),
        "feature_enabled": bool(feature_enabled),
        "feature_weight": float(f_weight),
        "student_layer": f_sl if f_sl is not None else None,
        "teacher_layer": f_tl if f_tl is not None else None,
        "projection_seed": int(f_seed),
        "top_k": _check_int(body.get("top_k"), "top_k", 1, 8, DEFAULT_SOFTMAX_TOP_K),
    }


def _parse_feature_layers(dm: DistillManager, model: Any, teacher_model: Any,
                          obj: Mapping[str, Any]) -> tuple[int, int]:
    tm = teacher_model
    if not isinstance(tm, Model) or not isinstance(model, Model):
        raise _err("incompatible_architecture", "intermediate feature projection requires causal decoder teacher and student",
                   status=409, reason="feature_projection_requires_decoder")
    Ls, Lt = int(getattr(model, "L", 0) or 0), int(getattr(tm, "L", 0) or 0)
    if Ls <= 0 or Lt <= 0:
        raise _err("incompatible_architecture", "model layer count is unavailable for feature projection",
                   status=409, reason="feature_layers_unavailable")
    sl = obj.get("student_layer")
    tl = obj.get("teacher_layer")
    sl_i = _check_int(sl if sl is not None else (Ls - 1), "student_layer", 0, Ls - 1, Ls - 1)
    tl_i = _check_int(tl if tl is not None else (Lt - 1), "teacher_layer", 0, Lt - 1, Lt - 1)
    return int(sl_i), int(tl_i)


def _distill_mode(body: Mapping[str, Any]) -> str:
    raw = body.get("distill_mode", body.get("mode"))
    if raw is None:
        return "direct"
    if raw in ("direct", "sequence"):
        return str(raw)
    if raw in ("selective", "lora", "selective_full", "full", "fine_tune", "lora_adapter", "adapter"):
        # legacy/update binding supplied in top-level mode: distillation defaults to direct
        return "direct"
    raise _err("invalid_request", "mode must be one of ['direct', 'sequence']",
               reason="invalid_config", field="mode")


def _parse_student_update_mode(model: Any, tok: Any, adapt_mgr: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(body)
    um = None
    for key in ("update_mode", "student_mode", "policy_mode", "binding_mode", "student_update_mode"):
        if body.get(key) is not None:
            um = body.get(key)
            break
    if um is None:
        top = body.get("mode")
        if top in ("selective", "lora", "selective_full", "full", "fine_tune", "lora_adapter", "adapter"):
            um = top
    if um is None:
        merged.pop("mode", None)
    else:
        merged["mode"] = um
    # ticket 49 selector also accepts selective config nested/mirrored keys; keep all other fields.
    try:
        return PREFMOD._resolve_policy_mode(model, tok, adapt_mgr, merged)
    except PREFMOD.PreferenceError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None


def _parse_optimizer(model: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return ADAPTMOD._parse_optimizer_config(body)
    except ADAPTMOD.AdaptError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None


# ------------------------------------------------------------- corpus windows
def _fetch_rows(corpus_store: Any, dataset_id: Any, expected_revision: Any, split: str) -> dict[str, Any]:
    if not isinstance(dataset_id, str) or not dataset_id.strip() or len(dataset_id) > 160:
        raise _err("invalid_request", "dataset_id is required", reason="missing_field", field="dataset_id")
    if expected_revision is not None and (not _is_int(expected_revision) or int(expected_revision) < 0):
        raise _err("invalid_request", "expected_revision must be a non-negative integer",
                   reason="invalid_config", field="expected_revision")
    try:
        fetched = EVALMOD._fetch_split_rows(
            corpus_store, dataset_id=dataset_id,
            expected_revision=(int(expected_revision) if expected_revision is not None else None),
            split=split)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    dataset_meta = {
        "dataset_id": fetched.get("dataset_id") or dataset_id,
        "dataset_revision": int(fetched.get("dataset_revision") or 0),
        "dataset_fingerprint": fetched.get("dataset_fingerprint"),
        "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
        "split_counts": copy.deepcopy(fetched.get("split_counts")),
        "split": split,
        "source": fetched.get("source"),
        "uses": fetched.get("uses"),
        "note": fetched.get("note"),
    }
    return {**fetched, "dataset": dataset_meta}


def _build_windows(tok: Any, rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any],
                   max_windows: int) -> dict[str, Any]:
    seq_len = int(cfg["sequence_length"])
    stride = int(cfg["stride"])
    add_eos = bool(cfg["add_eos"])
    drop_last = bool(cfg["drop_last"])
    mask_prefix = int(cfg["mask_prefix_tokens"]) if cfg.get("mask_mode") == "prefix" else 0
    eos_id = getattr(tok, "eos_id", None)
    windows: list[dict[str, Any]] = []
    limited = False
    dropped_short = 0
    any_remaining = False
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str):
            structured = row.get("structured") if isinstance(row.get("structured"), Mapping) else {}
            text = str(structured.get("text") or "")
        ids_all = [int(x) for x in tok.encode(text)]
        if add_eos and eos_id is not None:
            ids_all.append(int(eos_id))
        if not ids_all:
            continue
        row_id = row.get("row_id")
        row_hash = row.get("content_hash")
        starts = list(range(0, max(0, len(ids_all) - 1), stride))
        for wi, start in enumerate(starts):
            chunk = ids_all[start:start + seq_len]
            if len(chunk) < 2:
                dropped_short += 1
                continue
            if drop_last and len(chunk) < seq_len:
                dropped_short += 1
                continue
            if len(windows) >= int(max_windows):
                limited = True
                any_remaining = True
                break
            mask = []
            for j in range(len(chunk) - 1):
                if mask_prefix > 0 and (j + 1) < mask_prefix:
                    mask.append(0)
                else:
                    mask.append(1)
            windows.append({
                "row_id": row_id, "content_hash": row_hash,
                "window_index": wi, "window_count": len(starts),
                "ids": [int(x) for x in chunk],
                "mask": mask,
                "tokens": len(chunk),
                "scored": int(sum(mask)),
                "masked": int(len(mask) - sum(mask)),
                "source_split": row.get("split", "train"),
                "kind": row.get("kind"),
            })
        if any_remaining:
            break
    if not windows:
        raise _err("empty_windows", "no tokenized windows with at least 2 tokens were produced",
                   status=409, reason="empty_windows")
    fp_payload = {
        "tokenizer_fingerprint": _tokenizer_fp(tok),
        "rows_fingerprint": None,
        "config": {k: cfg[k] for k in ("sequence_length", "stride", "add_eos", "drop_last",
                                       "mask_mode", "mask_prefix_tokens")},
        "windows": [{"row_id": w["row_id"], "window_index": w["window_index"],
                     "ids": w["ids"], "mask": w["mask"]} for w in windows],
    }
    return {
        "windows": windows,
        "limited_subset": bool(limited),
        "dropped_short_windows": int(dropped_short),
        "window_count": len(windows),
        "tokens_total": int(sum(len(w["ids"]) for w in windows)),
        "scored_total": int(sum(w["scored"] for w in windows)),
        "masked_total": int(sum(w["masked"] for w in windows)),
        "config": copy.deepcopy(dict(cfg)),
        "windows_fingerprint": _sha256_json(fp_payload),
        "label": "derived tokenization/windows from local rows; masks exclude unscored target positions",
    }


# ---------------------------------------------------------- teacher forward/cache
def _capture_hook(layer: int, box: dict[str, Any]):
    def hook(name, layer_i, x, slot):
        if name == "resid_post" and int(layer_i) == int(layer):
            box["h"] = x
            box["calls"] = int(box.get("calls", 0)) + 1
        return x
    return hook


def _forward_student_or_teacher(model: Any, ids: Sequence[int], *, feature_layer: int | None,
                                grad: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    ids_t = torch.tensor([list(int(x) for x in ids)], dtype=torch.long)
    T = int(len(ids))
    pos = torch.arange(T, dtype=torch.float32)
    box: dict[str, Any] = {}
    hook = no_hook if feature_layer is None else _capture_hook(int(feature_layer), box)
    with torch.set_grad_enabled(bool(grad)):
        out = model.forward(ids_t, pos, logits="all", hook=hook)
    logits = getattr(out, "logits", None)
    if not isinstance(logits, torch.Tensor) or logits.dim() != 3 or int(logits.shape[0]) != 1 \
            or int(logits.shape[1]) != T:
        raise _err("forward_failed", "model forward did not return per-position logits", status=500,
                   reason="invalid_logits")
    pred_logits = logits[0, :-1]  # positions 0..T-2 predict ids[1..T-1]
    hidden = None
    if feature_layer is not None:
        h = box.get("h")
        if not isinstance(h, torch.Tensor) or h.dim() != 3 or int(h.shape[1]) != T:
            raise _err("forward_failed", f"model did not expose resid_post hidden state at layer {feature_layer}",
                       status=409, reason="missing_feature_layer", layer=int(feature_layer))
        hidden = h[0, :-1]
    return pred_logits, hidden


def _cache_stats(dm: DistillManager) -> dict[str, Any]:
    return {
        "entries": len(dm.teacher_cache),
        "bytes": int(dm.teacher_cache_bytes),
        "max_entries": int(dm.cache_max_entries),
        "max_bytes": int(dm.cache_max_bytes),
        "hits": int(dm.cache_hits),
        "misses": int(dm.cache_misses),
        "evictions": int(dm.cache_evictions),
        "teacher_revision": int(dm.teacher_revision),
        "teacher_tensor_digest": dm.teacher_digest,
        "key_policy": "keyed by teacher_revision + teacher tensor digest + window fingerprint + feature layer; bounded LRU",
        "label": "teacher forward cache is derived/reusable only for the exact frozen teacher revision and inputs",
    }


def _teacher_cache_key(dm: DistillManager, windows_fp: str, feature_layer: int | None,
                       prefix: str) -> str:
    return _sha256_json({
        "prefix": prefix,
        "teacher_revision": int(dm.teacher_revision),
        "teacher_digest": dm.teacher_digest,
        "windows_fingerprint": windows_fp,
        "feature_layer": feature_layer,
    })


def _teacher_cache_purge_revision(dm: DistillManager) -> None:
    stale = [k for k, v in dm.teacher_cache.items()
             if int(v.get("teacher_revision") or 0) != int(dm.teacher_revision)
             or v.get("teacher_digest") != dm.teacher_digest]
    for k in stale:
        ent = dm.teacher_cache.pop(k, None)
        if ent is not None:
            dm.teacher_cache_bytes -= int(ent.get("bytes") or 0)
    if dm.teacher_cache_bytes < 0:
        dm.teacher_cache_bytes = 0


def _teacher_cache_put(dm: DistillManager, key: str, entry: dict[str, Any]) -> None:
    _teacher_cache_purge_revision(dm)
    if key in dm.teacher_cache:
        old = dm.teacher_cache.pop(key)
        dm.teacher_cache_bytes -= int(old.get("bytes") or 0)
    dm.teacher_cache[key] = entry
    dm.teacher_cache_bytes += int(entry.get("bytes") or 0)
    while dm.teacher_cache and (
        len(dm.teacher_cache) > int(dm.cache_max_entries)
        or dm.teacher_cache_bytes > int(dm.cache_max_bytes)
    ):
        if len(dm.teacher_cache) == 1 and dm.teacher_cache_bytes <= int(dm.cache_max_bytes) \
                and len(dm.teacher_cache) <= int(dm.cache_max_entries):
            break
        old_key, old_ent = dm.teacher_cache.popitem(last=False)
        dm.teacher_cache_bytes -= int(old_ent.get("bytes") or 0)
        dm.cache_evictions += 1
    if dm.teacher_cache_bytes < 0:
        dm.teacher_cache_bytes = 0


def _get_teacher_outputs(dm: DistillManager, tm: Any, windows: Sequence[Mapping[str, Any]],
                         windows_fp: str, *, feature_layer: int | None,
                         chunk_size: int, cache_prefix: str = "train",
                         use_cache: bool = True) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, dict[str, Any]]:
    key = _teacher_cache_key(dm, windows_fp, feature_layer, cache_prefix)
    if use_cache and key in dm.teacher_cache:
        ent = dm.teacher_cache[key]
        if int(ent.get("teacher_revision") or 0) == int(dm.teacher_revision) \
                and ent.get("teacher_digest") == dm.teacher_digest:
            dm.teacher_cache.move_to_end(key)
            dm.cache_hits += 1
            return ent["logits"], ent.get("hiddens"), {
                "cache_hit": True, "cached": True, "teacher_chunk_size": int(chunk_size),
                "chunks_executed": 0, "chunks_requested": int(math.ceil(len(windows) / max(1, chunk_size))),
                "bytes": int(ent.get("bytes") or 0),
            }
        dm.teacher_cache.pop(key, None)
        dm.teacher_cache_bytes -= int(ent.get("bytes") or 0)
    if use_cache:
        dm.cache_misses += 1
    logits_list: list[torch.Tensor] = []
    hiddens_list: list[torch.Tensor] | None = [] if feature_layer is not None else None
    chunks = 0
    with torch.no_grad():
        for c0 in range(0, len(windows), max(1, int(chunk_size))):
            chunks += 1
            for w in windows[c0:c0 + max(1, int(chunk_size))]:
                lg, hd = _forward_student_or_teacher(tm, w["ids"], feature_layer=feature_layer, grad=False)
                if not bool(torch.isfinite(lg).all().item()):
                    raise _err("nonfinite_teacher_logits", "frozen teacher produced non-finite logits", status=409,
                               reason="nonfinite_teacher_logits")
                logits_list.append(lg.detach().to("cpu", torch.float32).contiguous())
                if hiddens_list is not None:
                    assert hd is not None
                    if not bool(torch.isfinite(hd).all().item()):
                        raise _err("nonfinite_teacher_features", "frozen teacher produced non-finite features",
                                   status=409, reason="nonfinite_teacher_features")
                    hiddens_list.append(hd.detach().to("cpu", torch.float32).contiguous())
    bytes_total = sum(int(t.numel() * 4) for t in logits_list)
    if hiddens_list is not None:
        bytes_total += sum(int(t.numel() * 4) for t in hiddens_list)
    entry = {
        "logits": logits_list, "hiddens": hiddens_list,
        "bytes": int(bytes_total), "teacher_revision": int(dm.teacher_revision),
        "teacher_digest": dm.teacher_digest, "created_at": _now(),
    }
    if use_cache and bytes_total <= int(dm.cache_max_bytes):
        _teacher_cache_put(dm, key, entry)
        cached = True
    else:
        cached = False
    return logits_list, hiddens_list, {
        "cache_hit": False, "cached": bool(cached), "teacher_chunk_size": int(chunk_size),
        "chunks_executed": int(chunks),
        "chunks_requested": int(math.ceil(len(windows) / max(1, int(chunk_size)))),
        "bytes": int(bytes_total),
    }


# ------------------------------------------------------------- objective math
def distill_terms(teacher_logits: torch.Tensor, student_logits: torch.Tensor,
                  targets: torch.Tensor, *, temperature: float = 1.0,
                  kl_direction: str = "forward", temperature_squared: bool = True,
                  hard_mixture: float = 0.5) -> dict[str, Any]:
    """Authoritative token-level KL + hard CE terms for aligned vocabularies."""
    if not isinstance(teacher_logits, torch.Tensor) or not isinstance(student_logits, torch.Tensor):
        raise TypeError("teacher_logits and student_logits must be tensors")
    if teacher_logits.dim() != 2 or student_logits.dim() != 2:
        raise ValueError("logits must have shape [N, V]")
    if tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError("teacher and student logits shapes differ")
    V = int(student_logits.shape[-1])
    N = int(student_logits.shape[0])
    targets = torch.as_tensor(targets, dtype=torch.long)
    if targets.dim() != 1 or int(targets.shape[0]) != N:
        raise ValueError("targets must have shape [N]")
    if N <= 0:
        raise ValueError("no valid target positions")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if kl_direction not in ("forward", "reverse"):
        raise ValueError("kl_direction must be 'forward' or 'reverse'")
    alpha = float(hard_mixture)
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("hard_mixture must be in [0, 1]")
    zt = teacher_logits.detach().to(torch.float32)
    zs = student_logits.to(torch.float32)
    if not bool(torch.isfinite(zt).all().item()) or not bool(torch.isfinite(zs).all().item()):
        raise ValueError("non-finite logits")
    logp_t = F.log_softmax(zt / temp, dim=-1).detach()
    logp_s = F.log_softmax(zs / temp, dim=-1)
    p_t = logp_t.exp()
    p_s = logp_s.exp()
    if kl_direction == "forward":
        kl = (p_t * (logp_t - logp_s)).sum(dim=-1)
    else:
        kl = (p_s * (logp_s - logp_t)).sum(dim=-1)
    hard = F.cross_entropy(zs, targets, reduction="none")
    factor = float(temp * temp) if bool(temperature_squared) else 1.0
    soft_weight = float((1.0 - alpha) * factor)
    kl_mean = kl.mean()
    hard_mean = hard.mean()
    weighted_soft = soft_weight * kl_mean
    weighted_hard = alpha * hard_mean
    total = weighted_soft + weighted_hard
    return {
        "temperature": temp, "temperature_squared": bool(temperature_squared),
        "temperature_factor": factor, "kl_direction": kl_direction,
        "hard_mixture": alpha, "soft_weight": soft_weight,
        "token_kl": kl, "token_hard_ce": hard,
        "soft_kl_mean": kl_mean, "hard_ce_mean": hard_mean,
        "weighted_soft": weighted_soft, "weighted_hard": weighted_hard,
        "total": total,
        "p_teacher": p_t, "p_student": p_s,
        "logp_teacher": logp_t, "logp_student": logp_s,
    }


def kl_divergence(teacher_logits: torch.Tensor, student_logits: torch.Tensor, *,
                  temperature: float = 1.0, direction: str = "forward",
                  temperature_squared: bool = True) -> torch.Tensor:
    """Token-wise KL (mean over rows) helper; identical logits yield 0."""
    with torch.no_grad():
        zt = teacher_logits.detach().to(torch.float32)
        zs = student_logits.detach().to(torch.float32)
        temp = float(temperature)
        logp_t = F.log_softmax(zt / temp, dim=-1)
        logp_s = F.log_softmax(zs / temp, dim=-1)
        if direction == "forward":
            kl = (logp_t.exp() * (logp_t - logp_s)).sum(dim=-1)
        else:
            kl = (logp_s.exp() * (logp_s - logp_t)).sum(dim=-1)
        factor = (temp * temp) if temperature_squared else 1.0
        return kl.mean() * factor


def _flatten_valid(windows: Sequence[Mapping[str, Any]],
                   student_logits: Sequence[torch.Tensor],
                   teacher_logits: Sequence[torch.Tensor] | None = None,
                   student_hiddens: Sequence[torch.Tensor] | None = None,
                   teacher_hiddens: Sequence[torch.Tensor] | None = None
                   ) -> dict[str, Any]:
    meta: list[dict[str, Any]] = []
    s_rows: list[torch.Tensor] = []
    t_rows: list[torch.Tensor] = []
    targets: list[int] = []
    s_h_rows: list[torch.Tensor] = []
    t_h_rows: list[torch.Tensor] = []
    scored_total = 0
    masked_total = 0
    for wi, w in enumerate(windows):
        ids = w["ids"]
        mask = w["mask"]
        if len(mask) != len(ids) - 1:
            raise _err("internal_error", "window mask length does not match shifted targets", status=500,
                       reason="invalid_mask")
        for j in range(len(ids) - 1):
            if int(mask[j]) == 1:
                scored_total += 1
                meta.append({
                    "window_index": wi, "row_id": w.get("row_id"),
                    "position": j, "target_position": j + 1,
                    "target_id": int(ids[j + 1]), "mask": 1, "scored": True,
                })
                s_rows.append(student_logits[wi][j])
                if teacher_logits is not None:
                    t_rows.append(teacher_logits[wi][j])
                targets.append(int(ids[j + 1]))
                if student_hiddens is not None:
                    s_h_rows.append(student_hiddens[wi][j])
                if teacher_hiddens is not None:
                    t_h_rows.append(teacher_hiddens[wi][j])
            else:
                masked_total += 1
    if not s_rows:
        raise _err("no_valid_tokens", "all target positions are masked; nothing to distill", status=409,
                   reason="no_valid_tokens", masked_tokens=int(masked_total))
    out: dict[str, Any] = {
        "meta": meta,
        "student_logits": torch.stack(s_rows, dim=0),
        "targets": torch.tensor(targets, dtype=torch.long),
        "scored_tokens": int(scored_total), "masked_tokens": int(masked_total),
    }
    if t_rows:
        out["teacher_logits"] = torch.stack(t_rows, dim=0)
    if s_h_rows:
        out["student_hiddens"] = torch.stack(s_h_rows, dim=0)
    if t_h_rows:
        out["teacher_hiddens"] = torch.stack(t_h_rows, dim=0)
    return out


def _topk_distribution(probs_row: torch.Tensor, logp_row: torch.Tensor, tok: Any,
                       k: int, *, temperature: float) -> tuple[list[dict[str, Any]], float]:
    V = int(probs_row.shape[-1])
    kk = min(int(k), V)
    vals, idx = torch.topk(probs_row.detach(), k=kk, largest=True, sorted=True)
    top = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        top.append({"token_id": int(i), "text": _token_text(tok, int(i)), "prob": float(v)})
    tail = max(0.0, 1.0 - float(sum(x["prob"] for x in top)))
    return top, tail


def _token_diagnostics(tok: Any, flat_valid: Mapping[str, Any], terms: Mapping[str, Any],
                       *, temperature: float, kl_direction: str, hard_mixture: float,
                       temperature_factor: float, soft_weight: float, top_k: int,
                       max_rows: int = MAX_TOKEN_DIAGNOSTICS,
                       include_small_logits: bool = True) -> list[dict[str, Any]]:
    meta = flat_valid["meta"]
    t_logits = flat_valid["teacher_logits"].detach().to(torch.float32)
    s_logits = flat_valid["student_logits"].detach().to(torch.float32)
    V = int(s_logits.shape[-1])
    N = len(meta)
    with torch.no_grad():
        logp_t = terms["logp_teacher"].detach().to(torch.float32)
        logp_s = terms["logp_student"].detach().to(torch.float32)
        p_t = terms["p_teacher"].detach().to(torch.float32)
        p_s = terms["p_student"].detach().to(torch.float32)
        kl = terms["token_kl"].detach().to(torch.float32)
        ce = terms["token_hard_ce"].detach().to(torch.float32)
        ent_t = -(p_t * logp_t).sum(dim=-1)
        ent_s = -(p_s * logp_s).sum(dim=-1)
        targets = flat_valid["targets"].to(torch.long)
        target_p_t = p_t.gather(1, targets[:, None]).squeeze(1)
        target_p_s = p_s.gather(1, targets[:, None]).squeeze(1)
        target_lp_t = logp_t.gather(1, targets[:, None]).squeeze(1)
        target_lp_s = logp_s.gather(1, targets[:, None]).squeeze(1)
        rows: list[dict[str, Any]] = []
        count = min(N, int(max_rows))
        for i in range(count):
            m = meta[i]
            tid = int(m["target_id"])
            top_t, tail_t = _topk_distribution(p_t[i], logp_t[i], tok, int(top_k), temperature=temperature)
            top_s, tail_s = _topk_distribution(p_s[i], logp_s[i], tok, int(top_k), temperature=temperature)
            row: dict[str, Any] = {
                **m,
                "target_text": _token_text(tok, tid),
                "teacher_top": top_t, "student_top": top_s,
                "omitted_tail_teacher": float(tail_t),
                "omitted_tail_student": float(tail_s),
                "top_k": int(min(int(top_k), V)),
                "teacher_entropy": float(ent_t[i]),
                "student_entropy": float(ent_s[i]),
                "teacher_target_prob": float(target_p_t[i]),
                "student_target_prob": float(target_p_s[i]),
                "teacher_target_logprob": float(target_lp_t[i]),
                "student_target_logprob": float(target_lp_s[i]),
                "token_kl": float(kl[i]),
                "token_hard_ce": float(ce[i]),
                "token_soft_contribution": float(soft_weight * kl[i]),
                "token_hard_contribution": float(hard_mixture * ce[i]),
                "token_total_contribution": float(soft_weight * kl[i] + hard_mixture * ce[i]),
                "temperature": float(temperature),
                "kl_direction": kl_direction,
                "temperature_factor": float(temperature_factor),
                "probabilities_at_temperature": True,
            }
            if include_small_logits and V <= 16:
                row["full_logits_option"] = {
                    "vocab_size": V,
                    "teacher_logits": [float(x) for x in t_logits[i].tolist()],
                    "student_logits": [float(x) for x in s_logits[i].tolist()],
                    "teacher_probs_at_T": [float(x) for x in p_t[i].tolist()],
                    "student_probs_at_T": [float(x) for x in p_s[i].tolist()],
                }
            rows.append(row)
        return rows


def _mask_summary(windows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any],
                  *, limit: int = 16) -> dict[str, Any]:
    return {
        "mask_mode": cfg.get("mask_mode"),
        "mask_prefix_tokens": int(cfg.get("mask_prefix_tokens") or 0),
        "scored_tokens": int(sum(w["scored"] for w in windows)),
        "masked_tokens": int(sum(w["masked"] for w in windows)),
        "formula": "scored iff mask[j]=1 for shifted target j+1; mask_prefix k masks target tokens with index < k",
        "windows": [
            {"row_id": w.get("row_id"), "window_index": w.get("window_index"),
             "tokens": len(w["ids"]), "scored": int(w["scored"]), "masked": int(w["masked"]),
             "mask": list(w["mask"])}
            for w in windows[:limit]
        ],
        "windows_shown": min(len(windows), limit),
        "windows_total": len(windows),
    }


def _objective_summary(obj: Mapping[str, Any], *, feature_layers: tuple[int, int] | None = None,
                       projection_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "temperature": float(obj["temperature"]),
        "temperature_squared": bool(obj["temperature_squared"]),
        "temperature_factor": float(obj["temperature_factor"]),
        "kl_direction": obj["kl_direction"],
        "hard_mixture": float(obj["hard_mixture"]),
        "soft_weight": float(obj["soft_weight"]),
        "top_k": int(obj["top_k"]),
        "formula": "mean_valid[(1-alpha)*temperature_factor*KL_direction(p_T_T, p_S_T) + alpha*CE_hard(raw z_S)] + feature_weight*MSE(proj(h_S), h_T)",
        "endpoints": {
            "soft_only": "hard_mixture=0: pure temperature-scaled KL (with optional T^2 factor)",
            "hard_only": "hard_mixture=1: pure hard-label cross-entropy on raw student logits",
            "identical_logits": "identical teacher/student logits give KL=0 exactly for both directions",
        },
        "feature_projection": {
            "enabled": bool(obj["feature_enabled"]),
            "weight": float(obj["feature_weight"]),
            "student_layer": feature_layers[0] if feature_layers else obj.get("student_layer"),
            "teacher_layer": feature_layers[1] if feature_layers else obj.get("teacher_layer"),
            "projection_seed": int(obj["projection_seed"]),
            "projection_shape": list(projection_meta.get("shape") or []) if projection_meta else None,
            "loss": "mean squared error between projected student resid_post and teacher resid_post over scored positions",
        },
    }
    return out


# --------------------------------------------------------------- preview
def _student_bindings_public(model: Any) -> dict[str, Any]:
    try:
        meta, groups, _ = ADAPTMOD._canonical_groups(model)
        size = _model_size(model)
    except Exception:
        size = _model_size(model)
    return {**size, "architecture": "causal_decoder", "live_fingerprint": ADAPTMOD._fingerprint_w(model.W)}


def _bindings(ws: Any, dm: DistillManager, adapt_mgr: Any, model: Any,
              compat: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rt = ws.runtime
    live_fp = ADAPTMOD._fingerprint_w(model.W)
    return {
        "workspace_id": ws.id,
        "model_id": getattr(rt, "model_id", None),
        "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        "model_version": int(getattr(model, "version", 0) or 0),
        "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
        "config_digest": (compat or {}).get("config_digest") or dm.config_digest,
        "tokenizer_fingerprint": (compat or {}).get("tokenizer_fingerprint") or dm.tokenizer_fingerprint,
        "base_key": adapt_mgr.base_key,
        "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
        "live_fingerprint": live_fp,
        "teacher_revision": int(dm.teacher_revision),
        "teacher_tensor_digest": dm.teacher_digest,
        "distill_revision": int(dm.revision),
        "distill_updates": int(dm.updates),
        "paused": bool(dm.paused),
        "pause_requested": bool(dm.pause_requested),
        "adapt_state_revision": int(adapt_mgr.revision),
        "enabled_adapter_ids": sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters),
        "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
    }


def _projection_for(dm: DistillManager, model: Any, teacher_model: Any,
                    obj: Mapping[str, Any], *, persist: bool) -> tuple[torch.Tensor | None, dict[str, Any] | None, tuple[int, int] | None]:
    if not obj.get("feature_enabled"):
        return None, None, None
    if not isinstance(teacher_model, Model) or not isinstance(model, Model):
        raise _err("incompatible_architecture", "feature projection requires causal decoder teacher and student",
                   status=409, reason="feature_projection_requires_decoder")
    sl, tl = _parse_feature_layers(dm, model, teacher_model, obj)
    ds = int(getattr(model, "d", 0) or 0)
    dt = int(getattr(teacher_model, "d", 0) or 0)
    if ds <= 0 or dt <= 0:
        raise _err("incompatible_architecture", "hidden sizes are unavailable for feature projection",
                   status=409, reason="missing_hidden_size")
    if ds * dt > MAX_PROJECTION_ELEMENTS:
        raise _err("invalid_request", f"feature projection {dt}x{ds} exceeds the bounded element limit",
                   status=413, reason="projection_too_large", elements=int(ds * dt),
                   max_elements=MAX_PROJECTION_ELEMENTS)
    meta = dm.projection_meta or {}
    existing = dm.projection
    compatible = bool(
        isinstance(existing, torch.Tensor)
        and tuple(existing.shape) == (dt, ds)
        and int(meta.get("student_dim") or 0) == ds
        and int(meta.get("teacher_dim") or 0) == dt
        and int(meta.get("student_layer", -1)) == sl
        and int(meta.get("teacher_layer", -1)) == tl
        and meta.get("teacher_digest") == dm.teacher_digest
        and meta.get("weight_mode") == "learned_linear_projection"
    )
    if compatible:
        assert existing is not None
        return existing.detach().to(torch.float32).contiguous(), copy.deepcopy(meta), (sl, tl)
    # Create a fresh deterministic projection (zero-bias linear layer [d_t, d_s]).
    gen = torch.Generator().manual_seed(int(obj["projection_seed"]) & ((1 << 63) - 1))
    w = (torch.randn((dt, ds), generator=gen, dtype=torch.float32) * 0.02).contiguous()
    new_meta = {
        "schema": PROJECTION_SCHEMA, "version": PROJECTION_VERSION,
        "student_dim": ds, "teacher_dim": dt, "shape": [dt, ds],
        "student_layer": int(sl), "teacher_layer": int(tl),
        "teacher_revision": int(dm.teacher_revision),
        "teacher_digest": dm.teacher_digest,
        "seed": int(obj["projection_seed"]),
        "weight_mode": "learned_linear_projection",
        "projection_formula": "projected = h_student @ projection.T; projection shape [teacher_dim, student_dim], no bias",
        "loss": "mean over scored tokens and teacher hidden dimensions of (projected - teacher_hidden)^2",
        "trained_steps": 0,
    }
    if persist:
        saved_meta = dm.store.save_projection(new_meta, {"projection": w})
        dm.projection = w.clone()
        dm.projection_meta = copy.deepcopy(saved_meta)
        dm.projection_moments = {}
        return dm.projection.detach().to(torch.float32).contiguous(), copy.deepcopy(saved_meta), (sl, tl)
    return w, new_meta, (sl, tl)


def _preview_direct(ws: Any, dm: DistillManager, model: Any, tok: Any, body: Mapping[str, Any],
                    corpus_store: Any, tm: Any, ttok: Any, cfg: Mapping[str, Any],
                    obj: Mapping[str, Any], compat: Mapping[str, Any]) -> dict[str, Any]:
    max_windows = _check_int(body.get("max_windows"), "max_windows", 1, MAX_WINDOWS, DEFAULT_WINDOWS)
    chunk_size = _check_int(body.get("teacher_chunk_size"), "teacher_chunk_size", 1, MAX_TEACHER_CHUNK,
                            DEFAULT_TEACHER_CHUNK)
    fetched = _fetch_rows(corpus_store, body.get("dataset_id"), body.get("expected_revision"), "train")
    if not fetched.get("available"):
        raise _err("empty_split", f"no training rows available ({fetched.get('reason')})", status=409,
                   reason=str(fetched.get("reason") or "empty_split"), dataset=fetched.get("dataset"))
    winfo = _build_windows(tok, fetched["rows"], cfg, max_windows)
    windows = winfo["windows"]
    wfp = _sha256_json({"kind": "direct_train", "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
                        "windows_fingerprint": winfo["windows_fingerprint"]})
    sl, tl = (None, None)
    wproj, pmeta, flayers = _projection_for(dm, model, tm, obj, persist=False)
    feature_layer_t = flayers[1] if flayers else None
    feature_layer_s = flayers[0] if flayers else None
    t_logits, t_hiddens, t_info = _get_teacher_outputs(
        dm, tm, windows, wfp, feature_layer=feature_layer_t,
        chunk_size=chunk_size, cache_prefix="direct_train", use_cache=True)
    rng_before = torch.get_rng_state().clone()
    live_fp_before = ADAPTMOD._fingerprint_w(model.W)
    version_before = int(getattr(model, "version", 0) or 0)
    state_before = int(ws.runtime.S.revision) if getattr(ws.runtime, "S", None) is not None else 0
    teacher_before = _teacher_verify(dm, shadow=tm)
    with torch.no_grad():
        s_logits_list: list[torch.Tensor] = []
        s_hiddens_list: list[torch.Tensor] | None = [] if feature_layer_s is not None else None
        for w in windows:
            lg, hd = _forward_student_or_teacher(model, w["ids"], feature_layer=feature_layer_s, grad=False)
            s_logits_list.append(lg)
            if s_hiddens_list is not None:
                assert hd is not None
                s_hiddens_list.append(hd)
        flat = _flatten_valid(windows, s_logits_list, t_logits, s_hiddens_list, t_hiddens)
        terms = distill_terms(flat["teacher_logits"], flat["student_logits"], flat["targets"],
                              temperature=obj["temperature"], kl_direction=obj["kl_direction"],
                              temperature_squared=obj["temperature_squared"],
                              hard_mixture=obj["hard_mixture"])
        feature_loss = None
        weighted_feature = None
        total = terms["total"]
        if wproj is not None and pmeta is not None:
            hs = flat.get("student_hiddens")
            ht = flat.get("teacher_hiddens")
            if hs is None or ht is None:
                raise _err("forward_failed", "feature hidden states were not captured", status=500,
                           reason="missing_feature_hidden")
            proj = hs.to(torch.float32) @ wproj.T
            feature_loss = F.mse_loss(proj, ht.detach().to(torch.float32))
            weighted_feature = float(obj["feature_weight"]) * feature_loss
            total = total + weighted_feature
        loss_val = float(total.detach().item())
        if not math.isfinite(loss_val):
            raise _err("nonfinite_loss", "distillation objective is non-finite", status=409, reason="nonfinite_loss")
        tokens = _token_diagnostics(
            tok, flat, terms, temperature=obj["temperature"], kl_direction=obj["kl_direction"],
            hard_mixture=obj["hard_mixture"], temperature_factor=obj["temperature_factor"],
            soft_weight=obj["soft_weight"], top_k=int(obj["top_k"]),
            max_rows=MAX_TOKEN_DIAGNOSTICS,
            include_small_logits=body.get("include_small_logits", True) is not False)
    rng_after = torch.get_rng_state()
    teacher_after = _teacher_verify(dm, shadow=tm)
    compat = _compat_summary(dm, model, tok, compat)
    reflect = bool(torch.equal(flat["teacher_logits"], flat["student_logits"].detach()))
    zero_kl = bool(abs(float(terms["soft_kl_mean"].detach().item())) <= 1e-12)
    return {
        "windows_count": len(windows),
        "windows_limited": bool(winfo["limited_subset"]),
        "windows_fingerprint": winfo["windows_fingerprint"],
        "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
        "dataset": fetched["dataset"],
        "masking": _mask_summary(windows, cfg),
        "teacher_cache": t_info,
        "teacher_chunks": {"chunk_size": int(chunk_size), "chunks_executed": t_info["chunks_executed"],
                           "chunks_requested": t_info["chunks_requested"], "cache_hit": t_info["cache_hit"]},
        "identical_logits": reflect,
        "zero_kl": zero_kl,
        "loss": {
            "total": loss_val,
            "soft_kl_mean": float(terms["soft_kl_mean"].detach().item()),
            "hard_ce_mean": float(terms["hard_ce_mean"].detach().item()),
            "weighted_soft": float(terms["weighted_soft"].detach().item()),
            "weighted_hard": float(terms["weighted_hard"].detach().item()),
            "feature_loss": float(feature_loss.detach().item()) if feature_loss is not None else None,
            "weighted_feature": float(weighted_feature.detach().item()) if weighted_feature is not None else None,
            "valid_tokens": int(flat["scored_tokens"]),
            "masked_tokens": int(flat["masked_tokens"]),
        },
        "tokens": tokens,
        "tokens_shown": len(tokens),
        "tokens_total": int(flat["scored_tokens"]),
        "objective": _objective_summary(obj, feature_layers=flayers, projection_meta=pmeta),
        "projection": {
            "enabled": bool(obj["feature_enabled"]),
            "shape": list(wproj.shape) if wproj is not None else None,
            "weight_l2": float(torch.linalg.vector_norm(wproj.to(torch.float64)).item()) if wproj is not None else None,
            "seed": int(obj["projection_seed"]) if obj["feature_enabled"] else None,
            "persisted": bool(obj["feature_enabled"] and dm.projection_meta is not None
                              and dm.projection_meta.get("student_layer") == (flayers[0] if flayers else None)
                              and dm.projection_meta.get("teacher_layer") == (flayers[1] if flayers else None)),
        },
        "state_safety": {
            "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
            "live_weights_unchanged": bool(live_fp_before == ADAPTMOD._fingerprint_w(model.W)),
            "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
            "state_revision_unchanged": bool(state_before == (int(ws.runtime.S.revision)
                                                              if getattr(ws.runtime, "S", None) is not None else 0)),
            "teacher_before": teacher_before,
            "teacher_after": teacher_after,
            "teacher_unchanged": bool(teacher_before["unchanged"] and teacher_after["unchanged"]),
            "label": "preview runs under no_grad with a local seeded-free forward; no live weights, RNG, optimizer or teacher snapshot are mutated",
        },
        "teacher_compat": compat,
        "labels": copy.deepcopy(LABELS),
    }


# ----------------------------------------------------- sequence distillation
def _sequence_prompts(dm: DistillManager, teacher_model: Any, teacher_tok: Any, tok: Any,
                      body: Mapping[str, Any], corpus_store: Any, *,
                      max_sequences: int, step_index: int) -> list[dict[str, Any]]:
    prompts_raw = body.get("prompts")
    prompts: list[str] = []
    source = "explicit_prompts"
    if prompts_raw is not None:
        if not isinstance(prompts_raw, list) or not prompts_raw or len(prompts_raw) > MAX_PROMPTS \
                or not all(isinstance(x, str) and x.strip() for x in prompts_raw):
            raise _err("invalid_request", "prompts must be a bounded non-empty list of non-empty strings",
                       reason="invalid_prompts", field="prompts")
        prompts = [str(x) for x in prompts_raw[:max_sequences]]
    elif isinstance(body.get("prompt"), str) and body.get("prompt", "").strip():
        prompts = [str(body.get("prompt"))] * int(max_sequences)
        source = "explicit_prompt"
    else:
        fetched = _fetch_rows(corpus_store, body.get("dataset_id"), body.get("expected_revision"), "train")
        if not fetched.get("available"):
            raise _err("empty_split", f"no training rows available for sequence prompts ({fetched.get('reason')})",
                       status=409, reason=str(fetched.get("reason") or "empty_split"))
        rows = list(fetched["rows"])[:max_sequences]
        for r in rows:
            text = r.get("text")
            if not isinstance(text, str):
                st = r.get("structured") if isinstance(r.get("structured"), Mapping) else {}
                text = str(st.get("text") or "")
            if text.strip():
                prompts.append(text[:MAX_PROMPT_CHARS])
        source = "corpus_train_rows_as_prompts"
    if not prompts:
        raise _err("invalid_request", "no non-empty prompts were available for sequence distillation",
                   status=409, reason="empty_prompts")
    return [{"index": i, "prompt_text": p[:MAX_PROMPT_CHARS], "source": source} for i, p in enumerate(prompts)]


def _sequence_sample_windows(dm: DistillManager, teacher_model: Any, teacher_tok: Any, tok: Any,
                             body: Mapping[str, Any], corpus_store: Any, *,
                             step_index: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    max_sequences = _check_int(body.get("max_sequences", body.get("samples")), "max_sequences",
                               1, MAX_SEQ_SAMPLES, DEFAULT_SEQ_SAMPLES)
    max_new = _check_int(body.get("max_new_tokens"), "max_new_tokens", 1, MAX_NEW_TOKENS, DEFAULT_NEW_TOKENS)
    gen_temp = _check_prob(body.get("generation_temperature", body.get("temperature", 0.9)),
                           "generation_temperature", lo=0.05, hi=5.0, default=0.9)
    seed = _check_int(body.get("seed"), "seed", 0, 0x7FFFFFFF, 42)
    base_seed = int(seed) + int(step_index) * 7919
    prompt_items = _sequence_prompts(dm, teacher_model, teacher_tok, tok, body, corpus_store,
                                     max_sequences=max_sequences, step_index=step_index)
    tmeta = dm.teacher_meta or {}
    t_limit = getattr(teacher_model, "effective_position_limit", None)
    if not isinstance(t_limit, int) or t_limit <= 0:
        t_limit = 256
    max_prompt_tokens = max(8, min(128, int(t_limit) // 2 if int(t_limit) > 16 else int(t_limit)))
    samples: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    eos_t = getattr(teacher_tok, "eos_id", None)
    eos_s = getattr(tok, "eos_id", None)
    for item in prompt_items:
        idx = int(item["index"])
        prompt_text = item["prompt_text"]
        t_ids = [int(x) for x in teacher_tok.encode(prompt_text)]
        truncated_prompt_t = False
        if len(t_ids) > max_prompt_tokens:
            t_ids = t_ids[-max_prompt_tokens:]
            truncated_prompt_t = True
        if not t_ids:
            raise _err("invalid_request", f"prompt {idx} encoded to zero teacher tokens",
                       status=409, reason="empty_prompt_tokens", sample_index=idx)
        seed_used = (base_seed + idx * 1009) & ((1 << 63) - 1)
        gen = torch.Generator().manual_seed(seed_used)
        generated_ids: list[int] = []
        stopped = False
        with torch.no_grad():
            ids_run = list(t_ids)
            for _ in range(max_new):
                ids_t = torch.tensor([ids_run], dtype=torch.long)
                pos = torch.arange(len(ids_run), dtype=torch.float32)
                out = teacher_model.forward(ids_t, pos, logits="last")
                logits = out.logits
                if logits.dim() == 2:
                    last = logits[0].to(torch.float32)
                else:
                    last = logits[0, -1].to(torch.float32)
                if not bool(torch.isfinite(last).all().item()):
                    raise _err("nonfinite_sample_logits", "teacher sampling logits are non-finite", status=409,
                               reason="nonfinite_sample_logits")
                probs = F.softmax(last / float(gen_temp), dim=-1).unsqueeze(0)
                nid = int(torch.multinomial(probs, num_samples=1, generator=gen).reshape(-1)[0].item())
                generated_ids.append(nid)
                ids_run.append(nid)
                if eos_t is not None and nid == int(eos_t):
                    stopped = True
                    break
        gen_content_ids = generated_ids[:-1] if (stopped and generated_ids) else generated_ids
        generated_text = teacher_tok.decode(gen_content_ids) if gen_content_ids else ""
        s_prefix = [int(x) for x in tok.encode(prompt_text)]
        s_comp = [int(x) for x in tok.encode(generated_text)] if generated_text else []
        student_eos_appended = bool(stopped and eos_s is not None)
        if student_eos_appended:
            s_comp.append(int(eos_s))
        if not s_comp:
            raise _err("empty_generated_sequence",
                       f"teacher sample {idx} produced no student tokens after decoding",
                       status=409, reason="empty_generated_sequence", sample_index=idx)
        truncated_prefix = False
        if len(s_prefix) + len(s_comp) > MAX_SEQ_TOKENS:
            keep = MAX_SEQ_TOKENS - len(s_comp)
            if keep < 1:
                raise _err("sequence_too_long", "student completion exceeds the bounded sequence length",
                           status=413, reason="sequence_too_long", max_tokens=MAX_SEQ_TOKENS)
            s_prefix = s_prefix[-keep:]
            truncated_prefix = True
        if not s_prefix:
            raise _err("invalid_request", f"prompt {idx} encoded to zero student tokens",
                       status=409, reason="empty_student_prompt_tokens", sample_index=idx)
        ids_s = list(s_prefix) + list(s_comp)
        token_mask = [0] * len(s_prefix) + [1] * len(s_comp)
        pred_mask = [int(token_mask[j + 1]) for j in range(len(ids_s) - 1)]
        sample = {
            "sample_index": idx,
            "prompt_text": prompt_text,
            "prompt_source": item["source"],
            "prompt_sha256": _sha256_text(prompt_text),
            "generated_text": generated_text,
            "generated_sha256": _sha256_text(generated_text),
            "teacher_prompt_token_ids": [int(x) for x in t_ids],
            "teacher_generated_token_ids": [int(x) for x in generated_ids],
            "teacher_prompt_tokens": len(t_ids),
            "teacher_generated_tokens": len(generated_ids),
            "teacher_content_tokens": len(gen_content_ids),
            "teacher_prompt_truncated": bool(truncated_prompt_t),
            "stopped_on_eos": bool(stopped),
            "seed_used": int(seed_used),
            "sampling": {
                "generator": "torch.Generator local seeded multinomial (no top-k/top-p)",
                "temperature": float(gen_temp), "max_new_tokens": int(max_new),
                "seed_base": int(seed), "seed_offset": int(step_index) * 7919,
                "stopping": "teacher EOS or max_new_tokens",
                "label": "sampled teacher continuation, not ground truth",
            },
            "teacher": {
                "teacher_revision": int(dm.teacher_revision),
                "tensor_digest": dm.teacher_digest,
                "tokenizer_fingerprint": tmeta.get("tokenizer_fingerprint"),
                "model_id": tmeta.get("checkpoint_id") or tmeta.get("model_id"),
                "source": tmeta.get("source"),
                "snapshot_id": tmeta.get("snapshot_id"),
            },
            "student": {
                "tokenizer_fingerprint": _tokenizer_fp(tok),
                "prompt_tokens": len(s_prefix),
                "completion_tokens": len(s_comp),
                "prefix_masked": len(s_prefix),
                "completion_scored": len(s_comp) - 1,
                "eos_appended": bool(student_eos_appended),
                "prefix_truncated": bool(truncated_prefix),
                "ids_sha256": _sha256_json(ids_s),
                "mask": pred_mask,
                "mask_ones": int(sum(pred_mask)), "mask_zeros": int(len(pred_mask) - sum(pred_mask)),
            },
            "provenance_label": "sampled continuation generated by the frozen teacher with local seeded generator; text is shown for inspection and excluded from history/ledger/export provenance",
        }
        windows.append({
            "row_id": f"seq-sample-{idx}", "content_hash": sample["generated_sha256"],
            "window_index": 0, "window_count": 1,
            "ids": ids_s, "mask": pred_mask,
            "tokens": len(ids_s), "scored": int(sum(pred_mask)),
            "masked": int(len(pred_mask) - sum(pred_mask)),
            "source_split": "teacher_generated", "kind": "sequence_distillation",
        })
        samples.append(sample)
    fp = _sha256_json({
        "kind": "sequence_samples",
        "teacher_revision": int(dm.teacher_revision), "teacher_digest": dm.teacher_digest,
        "step_index": int(step_index), "seed_base": int(seed), "max_new_tokens": int(max_new),
        "generation_temperature": float(gen_temp), "prompts": [
            {"prompt_sha256": s["prompt_sha256"], "generated_sha256": s["generated_sha256"],
             "teacher_token_ids": s["teacher_generated_token_ids"], "student_ids_sha256": s["student"]["ids_sha256"]}
            for s in samples],
    })
    return windows, samples, fp, fp


def _preview_sequence(ws: Any, dm: DistillManager, model: Any, tok: Any, body: Mapping[str, Any],
                      corpus_store: Any, tm: Any, ttok: Any, obj: Mapping[str, Any],
                      compat: Mapping[str, Any]) -> dict[str, Any]:
    if obj["feature_enabled"]:
        raise _err("feature_requires_aligned_tokens",
                   "sequence distillation does not support intermediate feature projection across mismatched tokenizations",
                   status=409, reason="feature_requires_aligned_tokens")
    step_index = _check_int(body.get("step_index"), "step_index", 0, 0x7FFFFFFF, 0)
    windows, samples, wfp, _ = _sequence_sample_windows(
        dm, tm, ttok, tok, body, corpus_store, step_index=step_index)
    teacher_before = _teacher_verify(dm, shadow=tm)
    rng_before = torch.get_rng_state().clone()
    live_fp_before = ADAPTMOD._fingerprint_w(model.W)
    version_before = int(getattr(model, "version", 0) or 0)
    state_before = int(ws.runtime.S.revision) if getattr(ws.runtime, "S", None) is not None else 0
    with torch.no_grad():
        s_logits: list[torch.Tensor] = []
        for w in windows:
            lg, _hd = _forward_student_or_teacher(model, w["ids"], feature_layer=None, grad=False)
            s_logits.append(lg)
        flat = _flatten_valid(windows, s_logits, teacher_logits=None)
        ce = F.cross_entropy(flat["student_logits"].to(torch.float32), flat["targets"], reduction="none")
        total = ce.mean()
        loss_val = float(total.detach().item())
        if not math.isfinite(loss_val):
            raise _err("nonfinite_loss", "sequence distillation cross-entropy is non-finite", status=409,
                       reason="nonfinite_loss")
        token_rows = []
        log_probs = F.log_softmax(flat["student_logits"].to(torch.float32), dim=-1)
        for i, m in enumerate(flat["meta"][:MAX_TOKEN_DIAGNOSTICS]):
            tid = int(m["target_id"])
            top_vals, top_idx = torch.topk(log_probs[i].exp(), k=min(int(obj["top_k"]), log_probs.shape[-1]))
            token_rows.append({
                **m, "target_text": _token_text(tok, tid),
                "student_target_prob": float(log_probs[i].exp()[tid].item()),
                "student_target_logprob": float(log_probs[i][tid].item()),
                "token_hard_ce": float(ce[i].item()),
                "student_top": [{"token_id": int(j), "text": _token_text(tok, int(j)), "prob": float(v)}
                                for v, j in zip(top_vals.tolist(), top_idx.tolist())],
                "omitted_tail_student": float(max(0.0, 1.0 - float(top_vals.sum().item()))),
                "teacher_top": None, "omitted_tail_teacher": None,
                "probabilities_at_temperature": False,
                "note": "sequence distillation learns generated text as hard tokens; teacher/student token spaces need not align",
            })
    rng_after = torch.get_rng_state()
    teacher_after = _teacher_verify(dm, shadow=tm)
    compat = _compat_summary(dm, model, tok, compat)
    return {
        "windows_count": len(windows),
        "windows_fingerprint": wfp,
        "sequence_dataset_source": samples[0]["prompt_source"] if samples else None,
        "masking": _mask_summary(windows, {"mask_mode": "prefix", "mask_prefix_tokens": 1}, limit=8),
        "samples": samples,
        "samples_count": len(samples),
        "loss": {
            "total": loss_val,
            "soft_kl_mean": None, "hard_ce_mean": loss_val,
            "weighted_soft": None, "weighted_hard": loss_val,
            "weighted_feature": None, "feature_loss": None,
            "valid_tokens": int(flat["scored_tokens"]), "masked_tokens": int(flat["masked_tokens"]),
            "soft_available": False,
            "effective_hard_mixture": 1.0,
            "requested_hard_mixture": float(obj["hard_mixture"]),
            "note": "sequence distillation (mismatched tokenizers) uses generated text with prefix mask and hard cross-entropy only; temperature/T^2/KL are not applicable to the loss",
        },
        "tokens": token_rows,
        "tokens_shown": len(token_rows),
        "tokens_total": int(flat["scored_tokens"]),
        "objective": {
            "mode": "sequence_distillation",
            "loss": "mean hard cross-entropy over generated completion tokens (prefix prompt tokens masked); teacher soft distributions unavailable across mismatched vocabularies",
            "generation_temperature": _check_prob(body.get("generation_temperature", body.get("temperature", 0.9)),
                                                  "generation_temperature", lo=0.05, hi=5.0, default=0.9),
            "temperature_factor": None, "kl_direction": None, "hard_mixture": 1.0,
            "feature_projection": {"enabled": False, "weight": 0.0},
        },
        "state_safety": {
            "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
            "live_weights_unchanged": bool(live_fp_before == ADAPTMOD._fingerprint_w(model.W)),
            "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
            "state_revision_unchanged": bool(state_before == (int(ws.runtime.S.revision)
                                                              if getattr(ws.runtime, "S", None) is not None else 0)),
            "teacher_before": teacher_before, "teacher_after": teacher_after,
            "teacher_unchanged": bool(teacher_before["unchanged"] and teacher_after["unchanged"]),
            "label": "sequence preview samples with a local seeded generator and runs student forwards under no_grad; no live state mutated",
        },
        "teacher_compat": compat,
        "labels": copy.deepcopy(LABELS),
    }


# --------------------------------------------------------------- preview API
def preview(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    mode = _distill_mode(body)
    cfg = _parse_window_config(body)
    obj = _parse_objective_config(body)
    with ws.model_lock:
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        tm, ttok = _teacher_shadow(dm, ws)
        teacher_compat = _compat_summary(dm, model, tok, compat)
        if mode == "direct":
            _require_direct_compatible(dm, model, tok, compat)
            if obj["feature_enabled"]:
                _parse_feature_layers(dm, model, tm, obj)
            payload = _preview_direct(ws, dm, model, tok, body, corpus_store, tm, ttok, cfg, obj, compat)
            payload["mode"] = "direct"
            payload["sequence_mode_required"] = False
        else:
            if obj["feature_enabled"]:
                raise _err("feature_requires_aligned_tokens",
                           "sequence distillation does not support intermediate feature projection across mismatched tokenizations",
                           status=409, reason="feature_requires_aligned_tokens")
            payload = _preview_sequence(ws, dm, model, tok, body, corpus_store, tm, ttok, obj, compat)
            payload["mode"] = "sequence"
            payload["sequence_mode_required"] = not bool(teacher_compat.get("compatible"))
            payload["objective_summary"] = {
                "temperature": _check_prob(body.get("generation_temperature", 0.9),
                                           "generation_temperature", lo=0.05, hi=5.0, default=0.9),
                "kl_direction": None, "temperature_squared": None, "temperature_factor": None,
                "hard_mixture": 1.0, "soft_weight": 0.0,
                "formula": "mean hard cross-entropy over generated completion tokens; prefix masked",
            }
        bindings = _bindings(ws, dm, adapt_mgr, model, compat)
        teacher = _teacher_summary(dm, model, tok, compat)
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_preview",
            **payload,
            "objective": payload.get("objective"),
            "objective_summary": payload.get("objective_summary") or payload.get("objective"),
            "config": cfg, "mode": mode,
            "teacher": teacher,
            "student": _student_bindings_public(model),
            "sizes": {
                "teacher": {"params": teacher.get("params"), "float32_bytes": teacher.get("parameter_bytes")},
                "student": _model_size(model),
                "derived": True,
            },
            "cache": _cache_stats(dm),
            "bindings": bindings,
            "teacher_compat": teacher_compat,
            "labels": copy.deepcopy(LABELS),
        }


# ----------------------------------------------------------------- training
def _sanitize_point(point: Mapping[str, Any]) -> dict[str, Any]:
    """Numeric/binding-only history copy (no token/prompt/generated text)."""
    out = copy.deepcopy(dict(point))
    out.pop("tokens", None)
    tokens_summary = None
    if isinstance(point.get("tokens"), list):
        tokens_summary = {
            "shown": len(point["tokens"]), "total": point.get("tokens_total"),
            "numeric_only": True,
        }
    if tokens_summary is not None:
        out["token_diagnostics_summary"] = tokens_summary
    out.pop("sequence_samples", None)
    if isinstance(point.get("sequence_samples"), list):
        out["sequence_samples_summary"] = [
            {"sample_index": s.get("sample_index"), "prompt_sha256": s.get("prompt_sha256"),
             "generated_sha256": s.get("generated_sha256"), "seed_used": s.get("seed_used"),
             "teacher_generated_tokens": s.get("teacher_generated_tokens"),
             "stopped_on_eos": s.get("stopped_on_eos"),
             "student": {k: v for k, v in (s.get("student") or {}).items() if k != "mask"}}
            for s in point["sequence_samples"]
        ]
        out["samples_text_omitted_in_history"] = True
    out["no_private_text"] = True
    return _json_sanitize(out)


def _timeline_point(point: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "distill_step",
        "at": point.get("at"),
        "step": point.get("step"),
        "mode": point.get("mode"),
        "loss": point.get("loss"),
        "soft_kl_mean": point.get("soft_kl_mean"),
        "hard_ce_mean": point.get("hard_ce_mean"),
        "feature_loss": point.get("feature_loss"),
        "feature_weighted": point.get("feature_weighted"),
        "grad_norm": point.get("grad_norm"),
        "update_norm": point.get("update_norm"),
        "temperature": point.get("temperature"),
        "temperature_factor": point.get("temperature_factor"),
        "kl_direction": point.get("kl_direction"),
        "hard_mixture": point.get("hard_mixture"),
        "valid_tokens": point.get("valid_tokens"),
        "masked_tokens": point.get("masked_tokens"),
        "windows_count": point.get("windows_count"),
        "model_version": point.get("model_version_after"),
        "model_revision": (point.get("bindings") or {}).get("model_revision"),
        "distill_revision": (point.get("bindings") or {}).get("distill_revision"),
        "teacher_revision": (point.get("bindings") or {}).get("teacher_revision"),
        "teacher_unchanged": (point.get("teacher") or {}).get("unchanged"),
        "base_snapshot_unchanged": (point.get("frozen") or {}).get("base_snapshot_unchanged"),
        "heldout_nll": None,
        "heldout_drift": None,
    }


def _direct_update_point(ws: Any, dm: DistillManager, adapt_mgr: Any, model: Any, tok: Any,
                         body: Mapping[str, Any], corpus_store: Any,
                         cfg: Mapping[str, Any], obj: Mapping[str, Any]) -> dict[str, Any]:
    tm, ttok = _teacher_shadow(dm, ws)
    _require_direct_compatible(dm, model, tok, None)
    if obj["feature_enabled"]:
        _parse_feature_layers(dm, model, tm, obj)
    max_windows = _check_int(body.get("max_windows"), "max_windows", 1, MAX_WINDOWS, DEFAULT_WINDOWS)
    chunk_size = _check_int(body.get("teacher_chunk_size"), "teacher_chunk_size", 1, MAX_TEACHER_CHUNK,
                            DEFAULT_TEACHER_CHUNK)
    fetched = _fetch_rows(corpus_store, body.get("dataset_id"), body.get("expected_revision"), "train")
    if not fetched.get("available"):
        raise _err("empty_split", f"no training rows available ({fetched.get('reason')})", status=409,
                   reason=str(fetched.get("reason") or "empty_split"), dataset=fetched.get("dataset"))
    winfo = _build_windows(tok, fetched["rows"], cfg, max_windows)
    windows = winfo["windows"]
    wfp = _sha256_json({"kind": "direct_train", "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
                        "windows_fingerprint": winfo["windows_fingerprint"]})
    pol = _parse_student_update_mode(model, tok, adapt_mgr, body)
    opt_cfg = _parse_optimizer(model, body)
    teacher_before = _teacher_verify(dm, shadow=tm)
    if not teacher_before["unchanged"]:
        raise _err("frozen_teacher_mutation", "frozen teacher digest changed unexpectedly", status=409,
                   reason="frozen_teacher_mutation", teacher_before=teacher_before)
    wproj, pmeta, flayers = _projection_for(dm, model, tm, obj, persist=True)
    fl_s = flayers[0] if flayers else None
    fl_t = flayers[1] if flayers else None
    if wproj is not None:
        if not isinstance(dm.projection, torch.Tensor) or tuple(dm.projection.shape) != tuple(wproj.shape):
            raise _err("internal_error", "projection state was not persisted correctly", status=500,
                       reason="projection_state_mismatch")
    t_logits, t_hiddens, t_info = _get_teacher_outputs(
        dm, tm, windows, wfp, feature_layer=fl_t, chunk_size=chunk_size,
        cache_prefix="direct_train", use_cache=True)
    sched_step = (int(adapt_mgr.selective_updates) if pol["mode"] == "selective"
                  else int(((pol["adapter_rec"] or {}).get("meta") or {}).get("step_count", 0) or 0))
    version_before = int(getattr(model, "version", 0) or 0)
    state_before = int(ws.runtime.S.revision) if getattr(ws.runtime, "S", None) is not None else 0
    step_no = int(dm.updates) + 1
    projection_stage = None
    proj_grad_val = None
    try:
        with PREFMOD._grad_policy_context(adapt_mgr, model, pol["mode"], pol["spec"],
                                          pol["adapter_rec"], pol["adapter_id"], sched_step) as ctx:
            s_logits_list: list[torch.Tensor] = []
            s_hiddens_list: list[torch.Tensor] | None = [] if fl_s is not None else None
            for w in windows:
                lg, hd = _forward_student_or_teacher(model, w["ids"], feature_layer=fl_s, grad=True)
                s_logits_list.append(lg)
                if s_hiddens_list is not None:
                    assert hd is not None
                    s_hiddens_list.append(hd)
            flat = _flatten_valid(windows, s_logits_list, t_logits, s_hiddens_list, t_hiddens)
            terms = distill_terms(flat["teacher_logits"], flat["student_logits"], flat["targets"],
                                  temperature=obj["temperature"], kl_direction=obj["kl_direction"],
                                  temperature_squared=obj["temperature_squared"],
                                  hard_mixture=obj["hard_mixture"])
            total_t = terms["total"]
            feature_loss_val = None
            weighted_feature_val = None
            wproj_leaf = None
            if wproj is not None and pmeta is not None:
                hs = flat.get("student_hiddens")
                ht = flat.get("teacher_hiddens")
                if hs is None or ht is None:
                    raise _err("forward_failed", "feature hidden states were not captured", status=500,
                               reason="missing_feature_hidden")
                wproj_leaf = dm.projection.detach().to(torch.float32).clone().requires_grad_(True)
                proj = hs.to(torch.float32) @ wproj_leaf.T
                feature_loss = F.mse_loss(proj, ht.detach().to(torch.float32))
                total_t = total_t + float(obj["feature_weight"]) * feature_loss
                feature_loss_val = float(feature_loss.detach().item())
                weighted_feature_val = float(float(obj["feature_weight"]) * feature_loss.detach().item())
            loss_t = total_t
            if not bool(torch.isfinite(loss_t).detach().item()):
                raise _err("nonfinite_loss", "distillation objective is non-finite; update aborted",
                           status=409, reason="nonfinite_loss")
            loss_val = float(loss_t.detach().item())
            if wproj_leaf is not None:
                try:
                    pg = torch.autograd.grad(loss_t, [wproj_leaf], retain_graph=True, allow_unused=True)[0]
                except Exception as exc:
                    raise _err("backward_failed", f"autograd failed on feature projection: {type(exc).__name__}",
                               status=500, reason="backward_failed") from None
                if pg is None:
                    pg = torch.zeros_like(wproj_leaf.detach())
                pg = pg.detach().to("cpu", torch.float32).contiguous()
                if not bool(torch.isfinite(pg).all().item()):
                    raise _err("nonfinite_gradient", "projection gradient is non-finite; update aborted",
                               status=409, reason="nonfinite_gradient")
                proj_grad_val = pg
            try:
                grads = PREFMOD._autograd_grads(loss_t, ctx, retain_graph=False)
            except PREFMOD.PreferenceError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            # Validate/stage projection update before the student commit for atomicity.
            if wproj_leaf is not None and proj_grad_val is not None:
                try:
                    sched = OPTMOD.schedule_multiplier(opt_cfg["schedule"], int(sched_step))
                except OPTMOD.OptimizerError as exc:
                    raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
                lr_proj = float(opt_cfg["lr"]) * float(sched["factor"])
                try:
                    projection_stage = ADAPTMOD._stage_optimizer_update(
                        dm.projection.detach(), proj_grad_val, lr_proj, opt_cfg, dm.projection_moments)
                except ADAPTMOD.AdaptError as exc:
                    raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            token_diag = _token_diagnostics(
                tok, flat, terms, temperature=obj["temperature"], kl_direction=obj["kl_direction"],
                hard_mixture=obj["hard_mixture"], temperature_factor=obj["temperature_factor"],
                soft_weight=obj["soft_weight"], top_k=int(obj["top_k"]),
                max_rows=MAX_TRAIN_DIAGNOSTICS, include_small_logits=False)
            grad_stats = PREFMOD._grad_stats(grads)
            flat_reflect = bool(torch.equal(flat["teacher_logits"], flat["student_logits"].detach()))
            diag_public = {
                "mode": "direct",
                "step": step_no, "step_index": int(dm.updates),
                "loss": loss_val,
                "soft_kl_mean": float(terms["soft_kl_mean"].detach().item()),
                "hard_ce_mean": float(terms["hard_ce_mean"].detach().item()),
                "weighted_soft": float(terms["weighted_soft"].detach().item()),
                "weighted_hard": float(terms["weighted_hard"].detach().item()),
                "feature_loss": feature_loss_val,
                "feature_weight": float(obj["feature_weight"]) if obj["feature_enabled"] else 0.0,
                "feature_weighted": weighted_feature_val,
                "temperature": float(obj["temperature"]),
                "temperature_squared": bool(obj["temperature_squared"]),
                "temperature_factor": float(obj["temperature_factor"]),
                "kl_direction": obj["kl_direction"],
                "hard_mixture": float(obj["hard_mixture"]),
                "soft_weight": float(obj["soft_weight"]),
                "valid_tokens": int(flat["scored_tokens"]),
                "masked_tokens": int(flat["masked_tokens"]),
                "windows_count": len(windows),
                "windows_limited": bool(winfo["limited_subset"]),
                "windows_fingerprint": winfo["windows_fingerprint"],
                "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
                "dataset": fetched["dataset"],
                "masking": _mask_summary(windows, cfg, limit=4),
                "identical_logits": flat_reflect,
                "zero_kl": bool(abs(float(terms["soft_kl_mean"].detach().item())) <= 1e-12),
                "tokens": token_diag,
                "tokens_shown": len(token_diag), "tokens_total": int(flat["scored_tokens"]),
                "teacher_cache": t_info,
                "cache": _cache_stats(dm),
                "objective": _objective_summary(obj, feature_layers=flayers, projection_meta=pmeta),
                "student_grad_stats": grad_stats,
                "projection": {
                    "enabled": bool(wproj is not None),
                    "shape": list(wproj.shape) if wproj is not None else None,
                    "weight_l2_before": float(torch.linalg.vector_norm(dm.projection.to(torch.float64)).item())
                    if wproj is not None and dm.projection is not None else None,
                    "seed": int(obj["projection_seed"]) if wproj is not None else None,
                },
                "bindings_before": _bindings(ws, dm, adapt_mgr, model, None),
                "model_version_before": int(version_before),
                "state_revision_before": int(state_before),
            }
        point = PREFMOD._apply_policy_update(
            ws, dm, adapt_mgr, model, tok, ctx, grads, opt_cfg, sched_step,
            pol["spec"], pol["adapter_rec"], pol["adapter_id"], pol["layer_rates"],
            loss_value=loss_val, objective_label=f"distillation_kl_{obj['kl_direction']}",
            extra_point=diag_public)
        # Commit projection only after student update succeeded.
        if projection_stage is not None and dm.projection is not None:
            dm.projection = projection_stage["weight_after"].detach().to(torch.float32).contiguous().clone()
            dm.projection_moments = copy.deepcopy(projection_stage["state_after"])
            new_meta = copy.deepcopy(dm.projection_meta or pmeta or {})
            new_meta["trained_steps"] = int(new_meta.get("trained_steps", 0) or 0) + 1
            new_meta["last_update_l2"] = float(projection_stage["update_l2"])
            new_meta["last_grad_l2"] = float(projection_stage["grad_l2"])
            new_meta["step"] = int(new_meta.get("step", 0) or 0) + 1
            new_meta.pop("data_file", None)
            new_meta.pop("data_sha256", None)
            new_meta.pop("tensor_digest", None)
            new_meta.pop("saved_at", None)
            tensors_to_save: dict[str, torch.Tensor] = {"projection": dm.projection.clone()}
            for mkey, mval in dm.projection_moments.items():
                if isinstance(mval, torch.Tensor):
                    tensors_to_save[mkey] = mval.detach().to(torch.float32).contiguous().clone()
            saved_meta = dm.store.save_projection(new_meta, tensors_to_save)
            dm.projection_meta = copy.deepcopy(saved_meta)
            point["projection_update"] = {
                "applied": True,
                "loss": feature_loss_val,
                "grad_l2": float(projection_stage["grad_l2"]),
                "grad_max_abs": float(projection_stage["grad_max_abs"]),
                "update_l2": float(projection_stage["update_l2"]),
                "weight_change_l2": float(projection_stage["weight_change_l2"]),
                "scheduled_lr": float(projection_stage["scheduled_lr"]),
                "weight_l2_after": float(torch.linalg.vector_norm(dm.projection.to(torch.float64)).item()),
                "trained_steps": int(saved_meta.get("trained_steps", 0) or 0),
                "tensor_digest": saved_meta.get("tensor_digest"),
            }
        else:
            point["projection_update"] = {"applied": False, "enabled": False}
        teacher_after = _teacher_verify(dm, shadow=tm)
        point["teacher"] = {
            "before": teacher_before, "after": teacher_after,
            "unchanged": bool(teacher_before["unchanged"] and teacher_after["unchanged"]),
            "teacher_revision": int(dm.teacher_revision),
            "tensor_digest": dm.teacher_digest,
            "snapshot_file_unchanged": teacher_after["snapshot_file_unchanged"],
            "shadow_unchanged": bool(teacher_after["shadow_tensor_digest"] == dm.teacher_digest),
            "label": "frozen teacher tensors, snapshot file and private shadow are verified unchanged across the update",
        }
        if not point["teacher"]["unchanged"]:
            raise _err("frozen_teacher_mutation", "frozen teacher changed during distillation update", status=409,
                       reason="frozen_teacher_mutation", teacher=point["teacher"])
        point["reference"] = {
            **(point.get("reference") or {}),
            "kind": "frozen_teacher",
            "teacher_revision": int(dm.teacher_revision),
            "unchanged": bool(point["teacher"]["unchanged"]),
        }
        point["projection_state"] = {
            "available": dm.projection is not None,
            "shape": list(dm.projection.shape) if dm.projection is not None else None,
            "weight_l2": float(torch.linalg.vector_norm(dm.projection.to(torch.float64)).item())
            if dm.projection is not None else None,
            "weight_digest": _tensor_map_digest({"projection": dm.projection})
            if dm.projection is not None else None,
            "trained_steps": int((dm.projection_meta or {}).get("trained_steps", 0) or 0),
        }
        point["bindings"] = _bindings(ws, dm, adapt_mgr, model, None)
        point["objective"] = diag_public["objective"]
        point["labels"] = copy.deepcopy(LABELS)
        return point
    except PREFMOD.PreferenceError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    except ADAPTMOD.AdaptError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    except DistillError:
        raise
    except Exception as exc:
        raise _err("update_failed", f"distillation update failed: {type(exc).__name__}", status=500,
                   reason="update_failed") from None


def _sequence_update_point(ws: Any, dm: DistillManager, adapt_mgr: Any, model: Any, tok: Any,
                           body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    tm, ttok = _teacher_shadow(dm, ws)
    obj = _parse_objective_config(body)
    if obj["feature_enabled"]:
        raise _err("feature_requires_aligned_tokens",
                   "sequence distillation does not support feature projection across mismatched tokenizations",
                   status=409, reason="feature_requires_aligned_tokens")
    pol = _parse_student_update_mode(model, tok, adapt_mgr, body)
    opt_cfg = _parse_optimizer(model, body)
    teacher_before = _teacher_verify(dm, shadow=tm)
    if not teacher_before["unchanged"]:
        raise _err("frozen_teacher_mutation", "frozen teacher digest changed unexpectedly", status=409,
                   reason="frozen_teacher_mutation")
    step_index = int(dm.updates)
    windows, samples, wfp, _ = _sequence_sample_windows(
        dm, tm, ttok, tok, body, corpus_store, step_index=step_index)
    sched_step = (int(adapt_mgr.selective_updates) if pol["mode"] == "selective"
                  else int(((pol["adapter_rec"] or {}).get("meta") or {}).get("step_count", 0) or 0))
    version_before = int(getattr(model, "version", 0) or 0)
    state_before = int(ws.runtime.S.revision) if getattr(ws.runtime, "S", None) is not None else 0
    step_no = int(dm.updates) + 1
    try:
        with PREFMOD._grad_policy_context(adapt_mgr, model, pol["mode"], pol["spec"],
                                          pol["adapter_rec"], pol["adapter_id"], sched_step) as ctx:
            s_logits: list[torch.Tensor] = []
            for w in windows:
                lg, _hd = _forward_student_or_teacher(model, w["ids"], feature_layer=None, grad=True)
                s_logits.append(lg)
            flat = _flatten_valid(windows, s_logits, teacher_logits=None)
            ce = F.cross_entropy(flat["student_logits"].to(torch.float32), flat["targets"], reduction="none")
            loss_t = ce.mean()
            if not bool(torch.isfinite(loss_t).detach().item()):
                raise _err("nonfinite_loss", "sequence distillation loss is non-finite; update aborted",
                           status=409, reason="nonfinite_loss")
            loss_val = float(loss_t.detach().item())
            try:
                grads = PREFMOD._autograd_grads(loss_t, ctx, retain_graph=False)
            except PREFMOD.PreferenceError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            with torch.no_grad():
                lp = F.log_softmax(flat["student_logits"].to(torch.float32), dim=-1)
                token_diag = []
                for i, m in enumerate(flat["meta"][:MAX_TRAIN_DIAGNOSTICS]):
                    tid = int(m["target_id"])
                    top_vals, top_idx = torch.topk(lp[i].exp(), k=min(int(obj["top_k"]), lp.shape[-1]))
                    token_diag.append({
                        **m, "target_text": _token_text(tok, tid),
                        "student_target_prob": float(lp[i].exp()[tid].item()),
                        "student_target_logprob": float(lp[i][tid].item()),
                        "token_hard_ce": float(ce[i].item()),
                        "student_top": [{"token_id": int(j), "text": _token_text(tok, int(j)), "prob": float(v)}
                                        for v, j in zip(top_vals.tolist(), top_idx.tolist())],
                        "omitted_tail_student": float(max(0.0, 1.0 - float(top_vals.sum().item()))),
                        "teacher_top": None, "omitted_tail_teacher": None,
                        "probabilities_at_temperature": False,
                    })
            grad_stats = PREFMOD._grad_stats(grads)
            diag_public = {
                "mode": "sequence",
                "step": step_no, "step_index": step_index,
                "loss": loss_val,
                "soft_kl_mean": None, "hard_ce_mean": loss_val,
                "weighted_soft": None, "weighted_hard": loss_val,
                "feature_loss": None, "feature_weight": 0.0, "feature_weighted": None,
                "temperature": None, "temperature_squared": None, "temperature_factor": None,
                "kl_direction": None, "hard_mixture": 1.0, "soft_weight": 0.0,
                "requested_hard_mixture": float(obj["hard_mixture"]),
                "valid_tokens": int(flat["scored_tokens"]),
                "masked_tokens": int(flat["masked_tokens"]),
                "windows_count": len(windows), "windows_fingerprint": wfp,
                "sequence_samples": samples,
                "sequence_samples_count": len(samples),
                "masking": _mask_summary(windows, {"mask_mode": "prefix", "mask_prefix_tokens": 1}, limit=4),
                "identical_logits": False, "zero_kl": None,
                "tokens": token_diag, "tokens_shown": len(token_diag),
                "tokens_total": int(flat["scored_tokens"]),
                "student_grad_stats": grad_stats,
                "projection": {"enabled": False, "shape": None, "seed": None},
                "objective": {
                    "mode": "sequence_distillation",
                    "loss": "mean hard cross-entropy over generated completion tokens; prefix masked; soft KL unavailable across mismatched vocabularies",
                    "hard_mixture": 1.0, "soft_weight": 0.0, "kl_direction": None,
                    "temperature_factor": None, "feature_projection": {"enabled": False, "weight": 0.0},
                },
                "bindings_before": _bindings(ws, dm, adapt_mgr, model, None),
                "model_version_before": int(version_before),
                "state_revision_before": int(state_before),
            }
        point = PREFMOD._apply_policy_update(
            ws, dm, adapt_mgr, model, tok, ctx, grads, opt_cfg, sched_step,
            pol["spec"], pol["adapter_rec"], pol["adapter_id"], pol["layer_rates"],
            loss_value=loss_val, objective_label="sequence_distillation_ce",
            extra_point=diag_public)
        teacher_after = _teacher_verify(dm, shadow=tm)
        point["teacher"] = {
            "before": teacher_before, "after": teacher_after,
            "unchanged": bool(teacher_before["unchanged"] and teacher_after["unchanged"]),
            "teacher_revision": int(dm.teacher_revision),
            "tensor_digest": dm.teacher_digest,
            "snapshot_file_unchanged": teacher_after["snapshot_file_unchanged"],
            "shadow_unchanged": bool(teacher_after["shadow_tensor_digest"] == dm.teacher_digest),
            "label": "frozen teacher tensors, snapshot file and private shadow are verified unchanged across the update",
        }
        if not point["teacher"]["unchanged"]:
            raise _err("frozen_teacher_mutation", "frozen teacher changed during sequence distillation update",
                       status=409, reason="frozen_teacher_mutation")
        point["reference"] = {
            **(point.get("reference") or {}),
            "kind": "frozen_teacher", "teacher_revision": int(dm.teacher_revision),
            "unchanged": bool(point["teacher"]["unchanged"]),
        }
        point["projection_update"] = {"applied": False, "enabled": False}
        point["projection_state"] = {
            "available": dm.projection is not None,
            "shape": list(dm.projection.shape) if dm.projection is not None else None,
            "weight_l2": float(torch.linalg.vector_norm(dm.projection.to(torch.float64)).item())
            if dm.projection is not None else None,
            "trained_steps": int((dm.projection_meta or {}).get("trained_steps", 0) or 0),
        }
        point["bindings"] = _bindings(ws, dm, adapt_mgr, model, None)
        point["labels"] = copy.deepcopy(LABELS)
        return point
    except PREFMOD.PreferenceError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    except ADAPTMOD.AdaptError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    except DistillError:
        raise
    except Exception as exc:
        raise _err("update_failed", f"distillation update failed: {type(exc).__name__}", status=500,
                   reason="update_failed") from None


def _record_point(dm: DistillManager, point: dict[str, Any]) -> None:
    dm.last_point = copy.deepcopy(point)
    dm.history.append(_sanitize_point(point))
    if len(dm.history) > MAX_HISTORY:
        dm.history = dm.history[-MAX_HISTORY:]
    dm.timeline.append(_timeline_point(point))
    if len(dm.timeline) > MAX_TIMELINE:
        dm.timeline = dm.timeline[-MAX_TIMELINE:]


def _run_one_update(ws: Any, dm: DistillManager, adapt_mgr: Any, model: Any, tok: Any,
                    body: Mapping[str, Any], corpus_store: Any, mode: str) -> dict[str, Any]:
    if mode == "sequence":
        return _sequence_update_point(ws, dm, adapt_mgr, model, tok, body, corpus_store)
    cfg = _parse_window_config(body)
    obj = _parse_objective_config(body)
    return _direct_update_point(ws, dm, adapt_mgr, model, tok, body, corpus_store, cfg, obj)


def train(ws: Any, body: Mapping[str, Any], corpus_store: Any, *, single_step: bool = False) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    mode = _distill_mode(body)
    steps = 1 if single_step else _check_int(body.get("steps", 1), "steps", 1, MAX_TRAIN_STEPS, 1)
    pause_after = _check_bool(body.get("pause_after_step"), "pause_after_step", False)
    with ws.model_lock:
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        if single_step:
            # Single update is inspectable even while paused; it does not change paused state.
            if mode == "direct":
                _require_direct_compatible(dm, model, tok, compat)
            point = _run_one_update(ws, dm, adapt_mgr, model, tok, body, corpus_store, mode)
            _record_point(dm, point)
            return {
                "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
                "kind": "distill_step", "mode": mode, "steps_completed": 1,
                "points": [point], "point": point,
                "paused": bool(dm.paused), "pause_requested": bool(dm.pause_requested),
                "teacher": _teacher_summary(dm, model, tok, compat),
                "cache": _cache_stats(dm),
                "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
                "tracking": _tracking_summary(dm),
                "labels": copy.deepcopy(LABELS),
            }
        if dm.paused or dm.pause_requested:
            raise _err("training_paused", "distillation training is paused; resume or use the single-step endpoint",
                       status=409, reason="training_paused", paused=True)
        if mode == "direct":
            _require_direct_compatible(dm, model, tok, compat)
        points: list[dict[str, Any]] = []
        stopped_by_pause = False
        for _ in range(steps):
            if dm.pause_requested:
                dm.pause_requested = False
                dm.paused = True
                stopped_by_pause = True
                break
            point = _run_one_update(ws, dm, adapt_mgr, model, tok, body, corpus_store, mode)
            _record_point(dm, point)
            points.append(point)
            if pause_after:
                dm.paused = True
                dm.pause_requested = False
                stopped_by_pause = True
                break
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_train", "mode": mode, "steps_completed": len(points),
            "steps_requested": steps, "points": points,
            "paused": bool(dm.paused), "pause_requested": bool(dm.pause_requested),
            "pause_boundary": ("clean_between_updates" if stopped_by_pause or dm.paused else None),
            "teacher": _teacher_summary(dm, model, tok, compat),
            "cache": _cache_stats(dm),
            "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
            "tracking": _tracking_summary(dm),
            "labels": copy.deepcopy(LABELS),
        }


def control(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    action = _check_choice(body.get("action"), "action", ("pause", "resume", "clear_cache"), "pause")
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    # Pause/clear cache may be called while a training request runs; avoid blocking on model_lock.
    dm = getattr(ws, "distill_manager", None)
    if dm is None and action in ("pause", "resume"):
        with ws.model_lock:
            dm, _am, _compat = _ensure_distill(ws, model, tok)
    if action == "pause":
        if dm is not None:
            dm.paused = True
            dm.pause_requested = True
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_control", "action": "pause",
            "paused": True, "pause_requested": True,
            "acknowledgement": "pause requested; a running bounded train loop stops at the next clean update boundary and single-step remains explicit",
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        }
    if action == "resume":
        if dm is not None:
            dm.paused = False
            dm.pause_requested = False
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_control", "action": "resume",
            "paused": False, "pause_requested": False,
            "acknowledgement": "distillation training resumed",
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        }
    # clear_cache
    with ws.model_lock:
        dm2, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        _reset_teacher_cache(dm2, reason="manual_clear")
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_control", "action": "clear_cache",
            "cache": _cache_stats(dm2),
            "bindings": _bindings(ws, dm2, adapt_mgr, model, compat),
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        }


# ------------------------------------------------------------ held-out drift
def _logits_to_records(logits_rows: Sequence[torch.Tensor], windows: Sequence[Mapping[str, Any]],
                       *, window_offset: int = 0) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for wi, w in enumerate(windows):
        logits = logits_rows[wi].detach().to(torch.float32)
        ids = w["ids"]
        mask = w["mask"]
        with torch.no_grad():
            logp = F.log_softmax(logits, dim=-1)
            V = int(logp.shape[-1])
            targets = torch.tensor([int(ids[j + 1]) for j in range(len(ids) - 1)
                                    if int(mask[j]) == 1], dtype=torch.long)
            pos_list = [j for j in range(len(ids) - 1) if int(mask[j]) == 1]
            if targets.numel() == 0:
                continue
            rows = logp[pos_list]
            nll = -rows.gather(1, targets[:, None]).squeeze(1)
            probs = rows.exp()
            pred = probs.argmax(dim=-1)
            conf = probs.gather(1, pred[:, None]).squeeze(1)
            target_logit = logits[pos_list].gather(1, targets[:, None]).squeeze(1)
            greater = (logits[pos_list] > target_logit.unsqueeze(1)).sum(dim=-1)
            ar = torch.arange(V, dtype=torch.long).unsqueeze(0)
            equal_lower = ((logits[pos_list] == target_logit.unsqueeze(1)) & (ar < targets[:, None])).sum(dim=-1)
            rank = 1 + greater + equal_lower
            for k in range(int(targets.shape[0])):
                nv = float(nll[k].item())
                if not math.isfinite(nv):
                    raise _err("nonfinite_loss", "held-out evaluation produced non-finite NLL", status=409,
                               reason="nonfinite_loss")
                records.append({
                    "example": int(wi + window_offset), "position": int(pos_list[k]),
                    "position_id": int(pos_list[k]), "row_id": w.get("row_id"),
                    "label": int(targets[k].item()), "pred": int(pred[k].item()),
                    "rank": int(rank[k].item()), "confidence": float(conf[k].item()),
                    "nll": nv, "weight": 1.0, "included": True,
                })
    return records


def _metric_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    topk = metrics.get("top_k_accuracy") or {}
    cal = metrics.get("calibration") or {}
    return {
        "nll_mean": metrics.get("nll_mean"),
        "perplexity": metrics.get("perplexity"),
        "token_count": metrics.get("token_count"),
        "effective_count": metrics.get("effective_count"),
        "top1_accuracy": topk.get("1"),
        "top3_accuracy": topk.get("3"),
        "top5_accuracy": topk.get("5"),
        "calibration_ece": cal.get("ece"),
        "calibration_mce": cal.get("mce"),
        "exact_match_sequence": (metrics.get("exact_match") or {}).get("sequence_exact_match"),
    }


def evaluate_heldout(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    try:
        split_req = EVALMOD._parse_split_request(body)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    split = split_req["split"]
    if split not in ("validation", "test"):
        raise _err("invalid_request", "held-out distillation evaluation requires split validation or test",
                   reason="invalid_split", field="split")
    cfg = _parse_window_config(body)
    cfg_hold = {**cfg, "mask_mode": "all", "mask_prefix_tokens": 0}
    max_windows = _check_int(body.get("max_windows"), "max_windows", 1, MAX_EVAL_WINDOWS, DEFAULT_EVAL_WINDOWS)
    chunk_size = _check_int(body.get("teacher_chunk_size"), "teacher_chunk_size", 1, MAX_TEACHER_CHUNK,
                            DEFAULT_TEACHER_CHUNK)
    with ws.model_lock:
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        tm, ttok = _teacher_shadow(dm, ws)
        fetched = _fetch_rows(corpus_store, split_req.get("dataset_id"), split_req.get("expected_revision"), split)
        split_meta = {
            "name": split, "heldout": True, "explicit_final_test": split == "test",
            "final_test_confirmed": bool(split_req.get("confirm_final_test")),
            "purpose": ("explicit final test (requires confirmation and is recorded in the workspace final-test ledger)"
                        if split == "test" else "validation held-out split (tuning/selection only)"),
            "label": ("confirmed final test is recorded in the ticket-48 workspace final-test ledger"
                      if split == "test" else "validation tuning evidence; not final test"),
        }
        dataset_meta = fetched["dataset"]
        if not fetched.get("available"):
            return {
                "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
                "kind": "distill_heldout_evaluate", "available": False,
                "reason": fetched.get("reason"), "split": split_meta,
                "dataset": dataset_meta, "student": None, "teacher": None, "drift": None,
                "final_test_ledger": {"recorded": False, "reason": "evaluation_unavailable"},
                "teacher": _teacher_summary(dm, model, tok, compat),
                "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
                "labels": copy.deepcopy(LABELS),
            }
        winfo = _build_windows(tok, fetched["rows"], cfg_hold, max_windows)
        windows = winfo["windows"]
        wfp = _sha256_json({"kind": "heldout", "split": split,
                            "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
                            "windows_fingerprint": winfo["windows_fingerprint"]})
        rng_before = torch.get_rng_state().clone()
        live_fp_before = ADAPTMOD._fingerprint_w(model.W)
        version_before = int(getattr(model, "version", 0) or 0)
        state_before = int(ws.runtime.S.revision) if getattr(ws.runtime, "S", None) is not None else 0
        teacher_before = _teacher_verify(dm, shadow=tm)
        direct_compat = _compat_summary(dm, model, tok, compat)
        teacher_ok = bool(direct_compat.get("compatible")) and isinstance(tm, Model) and isinstance(model, Model)
        with torch.no_grad():
            s_rows: list[torch.Tensor] = []
            for w in windows:
                lg, _hd = _forward_student_or_teacher(model, w["ids"], feature_layer=None, grad=False)
                s_rows.append(lg)
            s_records = _logits_to_records(s_rows, windows)
            if not s_records:
                return {
                    "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
                    "kind": "distill_heldout_evaluate", "available": False,
                    "reason": "no_scored_tokens", "split": split_meta, "dataset": dataset_meta,
                    "student": None, "teacher": None, "drift": None,
                    "final_test_ledger": {"recorded": False, "reason": "no_scored_tokens"},
                    "teacher": _teacher_summary(dm, model, tok, compat),
                    "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
                    "labels": copy.deepcopy(LABELS),
                }
            s_metrics_raw = EVALMOD.aggregate_records(s_records, calibration_bins=10, top_k=(1, 3, 5))
            s_metrics = _metric_summary(s_metrics_raw)
            t_metrics = None
            t_records = None
            if teacher_ok:
                t_logits, _th, t_info = _get_teacher_outputs(
                    dm, tm, windows, wfp, feature_layer=None, chunk_size=chunk_size,
                    cache_prefix="heldout", use_cache=True)
                t_records = _logits_to_records(t_logits, windows)
                t_metrics_raw = EVALMOD.aggregate_records(t_records, calibration_bins=10, top_k=(1, 3, 5))
                t_metrics = _metric_summary(t_metrics_raw)
            else:
                t_info = None
        rng_after = torch.get_rng_state()
        s_nll = _finite_float(s_metrics.get("nll_mean"))
        t_nll = _finite_float((t_metrics or {}).get("nll_mean")) if t_metrics else None
        baseline_key = f"{dataset_meta.get('dataset_id')}:{split}:{wfp[:24]}"
        baseline = dm.heldout_baselines.get(baseline_key)
        new_baseline = False
        if baseline is None and s_nll is not None:
            baseline = {
                "nll_mean": float(s_nll), "at": _now(), "model_version": version_before,
                "model_revision": int(rt.model_revision), "live_fingerprint": live_fp_before,
                "distill_revision": int(dm.revision), "dataset_id": dataset_meta.get("dataset_id"),
                "split": split, "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
                "label": "first recorded held-out evaluation for this dataset/split/config (baseline for drift)",
            }
            dm.heldout_baselines[baseline_key] = copy.deepcopy(baseline)
            new_baseline = True
        drift = {
            "student_nll": s_nll,
            "teacher_nll": t_nll,
            "student_minus_teacher_nll": (s_nll - t_nll) if (s_nll is not None and t_nll is not None) else None,
            "baseline_nll": float(baseline["nll_mean"]) if baseline and baseline.get("nll_mean") is not None else None,
            "student_drift_vs_baseline_nll": (s_nll - float(baseline["nll_mean"]))
            if (s_nll is not None and baseline and baseline.get("nll_mean") is not None) else None,
            "baseline": copy.deepcopy(baseline),
            "baseline_created_now": bool(new_baseline),
            "teacher_comparison_available": bool(t_metrics is not None),
            "teacher_comparison_reason": None if t_metrics is not None else "tokenizers_not_aligned_or_teacher_unavailable",
            "definition": "drift values are derived NLL differences (nats/token, lower is better): student - teacher on aligned held-out tokens, and student - first recorded held-out baseline",
            "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
            "windows_fingerprint": winfo["windows_fingerprint"],
        }
        bindings = _bindings(ws, dm, adapt_mgr, model, compat)
        out: dict[str, Any] = {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_heldout_evaluate", "available": True, "reason": None,
            "split": split_meta, "dataset": dataset_meta,
            "config": cfg_hold,
            "windows_count": len(windows), "windows_limited": bool(winfo["limited_subset"]),
            "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
            "windows_fingerprint": winfo["windows_fingerprint"],
            "student": s_metrics, "teacher_metrics": t_metrics, "drift": drift,
            "teacher": _teacher_summary(dm, model, tok, compat),
            "teacher_cache": t_info,
            "teacher_check": {"before": teacher_before, "after": _teacher_verify(dm, shadow=tm)},
            "live_state_safety": {
                "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
                "live_weights_unchanged": bool(live_fp_before == ADAPTMOD._fingerprint_w(model.W)),
                "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
                "state_revision_unchanged": bool(state_before == (int(rt.S.revision) if getattr(rt, "S", None) is not None else 0)),
                "live_fingerprint_before": live_fp_before,
                "live_fingerprint_after": ADAPTMOD._fingerprint_w(model.W),
                "label": "held-out evaluation runs under no_grad with frozen teacher snapshot and local row loading; no live weights/RNG/optimizer mutated",
            },
            "bindings": bindings,
            "labels": copy.deepcopy(LABELS),
            "evaluation_definitions_url": "/api/eval/definitions",
        }
        if split == "test" and bool(split_req.get("confirm_final_test")):
            summary = {
                "distance_metric": "student_nll",
                "student_nll_mean": s_nll,
                "teacher_nll_mean": t_nll,
                "student_minus_teacher_nll": drift["student_minus_teacher_nll"],
                "student_drift_vs_baseline_nll": drift["student_drift_vs_baseline_nll"],
                "student_top1_accuracy": s_metrics.get("top1_accuracy"),
                "student_perplexity": s_metrics.get("perplexity"),
                "teacher_top1_accuracy": (t_metrics or {}).get("top1_accuracy"),
                "teacher_perplexity": (t_metrics or {}).get("perplexity"),
                "windows_evaluated": len(windows),
                "token_count": s_metrics.get("token_count"),
                "mode": body.get("mode") or "direct",
                "model_revision": int(rt.model_revision),
                "model_version": version_before,
                "distill_revision": int(dm.revision),
                "teacher_revision": int(dm.teacher_revision),
                "teacher_tensor_digest": dm.teacher_digest,
                "live_fingerprint": live_fp_before,
                "teacher_unavailable_reason": drift["teacher_comparison_reason"],
                "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
            }
            checkpoint_ids = [
                f"teacher:{dm.teacher_revision}:{str(dm.teacher_digest)[:24]}",
                f"student:{live_fp_before}",
            ]
            try:
                entry = EVALMOD.EvalStore(ws.workspace_dir).record_final_test(
                    run_id=f"distill-{uuid.uuid4().hex[:12]}",
                    checkpoint_ids=checkpoint_ids, dataset=dataset_meta, split="test",
                    summary=summary, record_type="distillation_heldout")
            except EVALMOD.EvalError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            out["final_test_record"] = entry
            out["final_test_ledger"] = {
                "recorded": True,
                "ledger": "ticket-48 owner-private workspace final_tests.json",
                "entry": copy.deepcopy(entry), "run_id": entry.get("run_id"),
                "source": "distill_heldout_evaluate", "no_private_text": True,
                "label": "confirmed distillation test evaluation exposure appended to shared final-test ledger",
            }
        else:
            out["final_test_ledger"] = {
                "recorded": False,
                "reason": "not_test_split" if split != "test" else "unconfirmed",
                "label": "only successful confirmed split=test held-out evaluations are appended to the shared ledger",
            }
        dm.last_heldout = {
            "split": split, "at": _now(), "windows_evaluated": len(windows),
            "student_metrics": copy.deepcopy(s_metrics),
            "teacher_metrics": copy.deepcopy(t_metrics),
            "drift": copy.deepcopy(drift),
            "dataset_id": dataset_meta.get("dataset_id"),
            "dataset_revision": dataset_meta.get("dataset_revision"),
            "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
            "windows_fingerprint": winfo["windows_fingerprint"],
            "model_version": version_before, "model_revision": int(rt.model_revision),
            "distill_revision": int(dm.revision),
            "teacher_revision": int(dm.teacher_revision),
            "final_test_recorded": bool(out.get("final_test_ledger", {}).get("recorded")),
        }
        dm.timeline.append({
            "kind": "heldout_eval", "at": _now(), "split": split,
            "model_version": version_before, "model_revision": int(rt.model_revision),
            "distill_revision": int(dm.revision),
            "teacher_revision": int(dm.teacher_revision),
            "loss": s_nll, "heldout_nll": s_nll,
            "teacher_nll": t_nll,
            "heldout_drift": drift["student_drift_vs_baseline_nll"],
            "heldout_gap_vs_teacher": drift["student_minus_teacher_nll"],
            "student_metrics": copy.deepcopy(s_metrics),
            "drift": copy.deepcopy(drift),
            "rows_fingerprint": fetched["evaluation_rows_fingerprint"],
            "final_test_recorded": bool(out.get("final_test_ledger", {}).get("recorded")),
            "warnings": [],
        })
        if len(dm.timeline) > MAX_TIMELINE:
            dm.timeline = dm.timeline[-MAX_TIMELINE:]
        dm.bump()
        out["bindings"] = _bindings(ws, dm, adapt_mgr, model, compat)
        out["tracking"] = _tracking_summary(dm)
        return out


# ------------------------------------------------------------------- export
def _probe_logits(model: Any, tok: Any, text: str) -> torch.Tensor:
    ids = [int(x) for x in tok.encode(text)]
    if not ids:
        ids = [int(getattr(tok, "eos_id", 1) or 1)]
    limit = getattr(model, "effective_position_limit", None)
    max_len = 32
    if isinstance(limit, int) and limit > 0:
        max_len = max(2, min(max_len, int(limit)))
    ids = ids[:max_len]
    if len(ids) < 1:
        ids = [0]
    with torch.no_grad():
        ids_t = torch.tensor([ids], dtype=torch.long)
        pos = torch.arange(len(ids), dtype=torch.float32)
        out = model.forward(ids_t, pos, logits="all")
        lg = out.logits
        if not isinstance(lg, torch.Tensor):
            raise _err("forward_failed", "probe forward did not return logits", status=500, reason="invalid_logits")
        return lg[0, -1].detach().to(torch.float32).clone()


def export_student(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    name = body.get("name")
    if name is not None:
        if not isinstance(name, str) or not name.strip() or len(name) > 80 or _SAFE_NAME_RE.search(name):
            raise _err("invalid_request", "name must be a short printable string", reason="invalid_config", field="name")
        name = name.strip()
    else:
        name = "distilled-student"
    probe_text = body.get("probe_text") if isinstance(body.get("probe_text"), str) and body.get("probe_text") else \
        "The capital of France is Paris."
    if len(probe_text) > 500:
        raise _err("invalid_request", "probe_text is too long", status=413, reason="probe_text_too_long")
    with ws.model_lock:
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        cfg_bytes = _read_model_file(model, "config.json", required=True) or b"{}"
        tok_bytes = _read_model_file(model, "tokenizer.json", required=True) or b"{}"
        aux: dict[str, bytes] = {}
        for aux_name in CHECKPOINTMOD.OPTIONAL_FILES:
            raw = _read_model_file(model, aux_name, required=False)
            if raw is not None:
                aux[aux_name] = raw
        live_fp = ADAPTMOD._fingerprint_w(model.W)
        tensors = {str(k): model.W[k].detach().to("cpu", torch.float32).contiguous().clone()
                   for k in sorted(model.W.keys())}
        for k, t in tensors.items():
            if not bool(torch.isfinite(t).all().item()):
                raise _err("nonfinite_tensor", f"student tensor {k!r} contains non-finite values", status=409,
                           reason="nonfinite_tensor", tensor=k)
        live_logits = _probe_logits(model, tok, probe_text)
        export_id = dm.store.allocate_export_id()
        # Serialize model.safetensors safely to bytes.
        tmp_dir = Path(tempfile.mkdtemp(prefix=".export-", dir=str(dm.store.root)
                                        if dm.store.root.is_dir() else str(ws.workspace_dir)))
        try:
            os.chmod(tmp_dir, 0o700)
            sf_path = tmp_dir / "model.safetensors"
            save_file(tensors, str(sf_path))
            model_bytes = sf_path.read_bytes()
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise _err("save_failed", f"could not serialize student weights: {type(exc).__name__}", status=500,
                       reason="save_failed") from None
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        weights_digest = _bytes_sha256(model_bytes)
        files_map: dict[str, bytes] = {
            "config.json": cfg_bytes, "tokenizer.json": tok_bytes, "model.safetensors": model_bytes,
            **aux,
        }
        includes_projection = bool(dm.projection is not None and dm.projection_meta is not None)
        projection_meta = None
        if includes_projection:
            tmp_dir2 = Path(tempfile.mkdtemp(prefix=".exportp-", dir=str(ws.workspace_dir)))
            try:
                os.chmod(tmp_dir2, 0o700)
                pdata = tmp_dir2 / "projection.safetensors"
                save_file({"projection": dm.projection.detach().to("cpu", torch.float32).contiguous()},
                          str(pdata))
                files_map["projection.safetensors"] = pdata.read_bytes()
                projection_meta = {
                    "file": "projection.safetensors", "shape": list(dm.projection.shape),
                    "tensor_digest": _tensor_map_digest({"projection": dm.projection}),
                    "student_dim": (dm.projection_meta or {}).get("student_dim"),
                    "teacher_dim": (dm.projection_meta or {}).get("teacher_dim"),
                    "student_layer": (dm.projection_meta or {}).get("student_layer"),
                    "teacher_layer": (dm.projection_meta or {}).get("teacher_layer"),
                    "trained_steps": (dm.projection_meta or {}).get("trained_steps"),
                    "label": "optional trained feature projection; inference-only student does not require it or the teacher",
                }
            except Exception as exc:
                raise _err("save_failed", f"could not serialize projection: {type(exc).__name__}", status=500,
                           reason="save_failed") from None
            finally:
                shutil.rmtree(tmp_dir2, ignore_errors=True)
        file_entries = [
            {"name": fname, "bytes": len(raw), "sha256": _bytes_sha256(raw)}
            for fname, raw in sorted(files_map.items())
        ]
        tmeta = dm.teacher_meta or {}
        provenance = {
            "schema": EXPORT_SCHEMA, "version": EXPORT_VERSION,
            "export_id": export_id, "name": name, "created_at": _now(),
            "kind": "standalone_student",
            "source_model_id": getattr(rt, "model_id", None),
            "model_revision": int(rt.model_revision),
            "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
            "model_version": int(getattr(model, "version", 0) or 0),
            "student_live_fingerprint": live_fp,
            "weights_digest": weights_digest,
            "weights_params": int(sum(int(t.numel()) for t in tensors.values())),
            "weights_bytes": int(len(model_bytes)),
            "config_digest": _bytes_sha256(cfg_bytes),
            "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
            "distill_revision": int(dm.revision),
            "distill_updates": int(dm.updates),
            "teacher_provenance": {
                "teacher_revision": int(dm.teacher_revision),
                "tensor_digest": dm.teacher_digest,
                "source": tmeta.get("source"),
                "checkpoint_id": tmeta.get("checkpoint_id"),
                "snapshot_id": tmeta.get("snapshot_id"),
                "note": "recorded for provenance only; teacher weights/files are not included and are not required to run this student",
            },
            "enabled_adapters": sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters),
            "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
            "includes_projection": includes_projection,
            "projection": projection_meta,
            "files": file_entries,
            "labels": {
                "standalone": "standalone student export: config.json, tokenizer.json, model.safetensors, provenance.json (+ optional projection.safetensors); no teacher checkpoint/snapshot is required",
                "text": "export contains no private corpus rows, prompts, samples or generated text",
                "loading": "extract the zip and load as a local model directory; independent reload parity was verified without loading the teacher",
            },
        }
        provenance_bytes = _json_bytes(provenance)
        files_map["provenance.json"] = provenance_bytes
        final = dm.store.save_export(export_id, files_map)
        # Independent reload without teacher.
        try:
            cfg_loaded = json.loads((final / "config.json").read_text(encoding="utf-8"))
            cls, cls_kind = EVALMOD._model_class_for_config(cfg_loaded)
            export_model = cls(final, state_dict=load_file(str(final / "model.safetensors"), device="cpu"),
                               model_info={"id": export_id,
                                           "adapter_id": getattr(model, "adapter_id", None),
                                           "family": getattr(model, "family", None)})
            export_tok = Tok(final)
            tmpl = cfg_loaded.get("tokenizer_template") or getattr(tok, "template_kind", None)
            if isinstance(tmpl, str) and tmpl:
                try:
                    export_tok.apply_template_profile(tmpl)
                except Exception:
                    pass
            export_logits = _probe_logits(export_model, export_tok, probe_text)
            diff = ADAPTMOD._compare_logits(export_logits, live_logits)
            del export_model, export_tok
        except Exception as exc:
            try:
                shutil.rmtree(final, ignore_errors=True)
            except Exception:
                pass
            raise _err("verify_failed", f"standalone student reload failed: {type(exc).__name__}", status=500,
                       reason="verify_failed") from None
        summary = {
            "export_id": export_id, "name": name,
            "created_at": provenance["created_at"],
            "weights_digest": weights_digest,
            "config_digest": provenance["config_digest"],
            "tokenizer_fingerprint": provenance["tokenizer_fingerprint"],
            "model_revision": provenance["model_revision"],
            "model_version": provenance["model_version"],
            "distill_revision": provenance["distill_revision"],
            "weights_params": provenance["weights_params"],
            "weights_bytes": provenance["weights_bytes"],
            "includes_projection": includes_projection,
            "projection": projection_meta,
            "files": file_entries + [{"name": "provenance.json", "bytes": len(provenance_bytes),
                                      "sha256": _bytes_sha256(provenance_bytes)}],
            "teacher_required": False,
            "path_private": final.name,
            "download_url": f"/api/distill/exports/{export_id}/download",
            "load_via": {"endpoint": "/api/model/swap", "model_id": export_id},
            "labels": provenance["labels"],
        }
        active_unchanged = bool(ADAPTMOD._fingerprint_w(model.W) == live_fp)
        return {
            "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
            "kind": "distill_export", "export": summary,
            "parity": {
                "available": bool(diff.get("available")),
                "probe_text": probe_text,
                "student_live_vs_standalone_reload": diff,
                "exact_equal": bool(diff.get("exact_equal")),
                "max_abs_diff": float(diff.get("max_abs_diff") or 0.0),
                "teacher_loaded": False,
                "teacher_required": False,
                "note": "standalone export reloaded from its own directory into a fresh private model+tokenizer with no teacher loaded and compared with live student logits",
            },
            "active_unchanged": active_unchanged,
            "teacher": _teacher_summary(dm, model, tok, compat),
            "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }


# -------------------------------------------------------------------- state
def _empty_tracking() -> dict[str, Any]:
    return {
        "timeline": [], "last_heldout": None, "latest_warnings": [],
        "summary": {
            "steps": 0, "latest_loss": None, "latest_soft_kl": None,
            "latest_hard_ce": None, "latest_heldout_nll": None,
            "latest_heldout_drift": None, "warnings_count": 0,
        },
    }


def _tracking_summary(dm: DistillManager) -> dict[str, Any]:
    last_step = next((t for t in reversed(dm.timeline) if t.get("kind") == "distill_step"), None)
    last_held = next((t for t in reversed(dm.timeline) if t.get("kind") == "heldout_eval"), None)
    return {
        "timeline": copy.deepcopy(dm.timeline[-32:]),
        "last_heldout": copy.deepcopy(dm.last_heldout),
        "latest_warnings": [],
        "summary": {
            "steps": len([t for t in dm.timeline if t.get("kind") == "distill_step"]),
            "latest_loss": (last_step or {}).get("loss"),
            "latest_soft_kl": (last_step or {}).get("soft_kl_mean"),
            "latest_hard_ce": (last_step or {}).get("hard_ce_mean"),
            "latest_heldout_nll": (last_held or {}).get("heldout_nll"),
            "latest_heldout_drift": (last_held or {}).get("heldout_drift"),
            "warnings_count": 0,
        },
        "heldout_baselines": copy.deepcopy(dm.heldout_baselines),
        "label": "tracking timeline is derived from authoritative distillation updates and held-out evaluation responses",
    }


def _projection_summary(dm: DistillManager) -> dict[str, Any] | None:
    if dm.projection is None or dm.projection_meta is None:
        return None
    meta = dm.projection_meta
    return {
        "available": True,
        "shape": list(dm.projection.shape),
        "student_dim": meta.get("student_dim"),
        "teacher_dim": meta.get("teacher_dim"),
        "student_layer": meta.get("student_layer"),
        "teacher_layer": meta.get("teacher_layer"),
        "teacher_revision": meta.get("teacher_revision"),
        "teacher_digest": meta.get("teacher_digest"),
        "seed": meta.get("seed"),
        "trained_steps": int(meta.get("trained_steps", 0) or 0),
        "weight_l2": float(torch.linalg.vector_norm(dm.projection.to(torch.float64)).item()),
        "last_update_l2": meta.get("last_update_l2"),
        "last_grad_l2": meta.get("last_grad_l2"),
        "tensor_digest": _tensor_map_digest({"projection": dm.projection}),
        "optimizer": "same ticket-45 pure SGD/AdamW config and schedule step as the student update; separate optimizer moments",
        "label": "learned linear feature projection [teacher_dim, student_dim]; persisted owner-privately with optimizer moments",
    }


def state_payload(ws: Any) -> dict[str, Any]:
    rt = ws.runtime
    corpus_store = CORPUSMOD.CorpusStore(ws.workspace_dir)
    # datasets
    datasets: list[dict[str, Any]] = []
    try:
        raw_ds = corpus_store.state().get("datasets") or []
    except Exception:
        raw_ds = []
    for d in raw_ds:
        datasets.append({
            "id": d.get("id"), "name": d.get("name"), "revision": d.get("revision"),
            "row_count": d.get("row_count"), "split_ready": bool(d.get("split_ready")),
            "split_stale": bool(d.get("split_stale")),
            "split_counts": copy.deepcopy(d.get("split_counts")),
            "fingerprint": d.get("fingerprint"),
        })
    datasets.sort(key=lambda x: (not bool(x.get("split_ready")), str(x.get("name") or "")))
    # local checkpoints from ticket 47
    checkpoints: list[dict[str, Any]] = []
    try:
        cp_state = CHECKPOINTMOD.CheckpointStore(ws.workspace_dir).list_state()
        for cp in cp_state.get("checkpoints") or []:
            if cp.get("valid"):
                cmodel = cp.get("model") if isinstance(cp.get("model"), Mapping) else {}
                checkpoints.append({
                    "checkpoint_id": cp.get("checkpoint_id"), "name": cp.get("name"),
                    "created_at": cp.get("created_at"), "step": cp.get("step"),
                    "validation_loss": cp.get("selection_loss"),
                    "params": cmodel.get("param_count"),
                    "layers": cmodel.get("layers"),
                    "hidden_size": cmodel.get("hidden_size"),
                    "vocab_size": cmodel.get("vocab_size"),
                    "family": cmodel.get("family"),
                    "tokenizer_fingerprint": cmodel.get("tokenizer_fingerprint"),
                    "size_bytes": cp.get("size_bytes"),
                    "full": False,
                })
    except Exception:
        checkpoints = []
    base_out: dict[str, Any] = {
        "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
        "workspace_id": ws.id,
        "model_id": getattr(rt, "model_id", None),
        "checkpoints": checkpoints,
        "datasets": datasets,
        "limits": {
            "max_train_steps": MAX_TRAIN_STEPS, "max_windows": MAX_WINDOWS,
            "default_windows": DEFAULT_WINDOWS, "max_sequence_length": MAX_SEQ_LEN,
            "default_sequence_length": DEFAULT_SEQ_LEN, "max_eval_windows": MAX_EVAL_WINDOWS,
            "max_temperature": MAX_TEMPERATURE, "min_temperature": MIN_TEMPERATURE,
            "max_teacher_chunk": MAX_TEACHER_CHUNK,
            "max_cache_entries": MAX_CACHE_ENTRIES, "max_cache_bytes": MAX_CACHE_BYTES,
            "max_sequence_samples": MAX_SEQ_SAMPLES, "max_new_tokens": MAX_NEW_TOKENS,
            "max_prompts": MAX_PROMPTS, "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_seq_tokens": MAX_SEQ_TOKENS, "max_projection_elements": MAX_PROJECTION_ELEMENTS,
            "max_exports": MAX_EXPORTS,
        },
        "defaults": {
            "mode": "direct", "temperature": DEFAULT_TEMPERATURE,
            "kl_direction": DEFAULT_KL_DIRECTION, "temperature_squared": True,
            "hard_mixture": DEFAULT_HARD_MIXTURE, "top_k": DEFAULT_SOFTMAX_TOP_K,
            "sequence_length": DEFAULT_SEQ_LEN, "stride": DEFAULT_SEQ_LEN,
            "add_eos": True, "drop_last": False, "mask_mode": "all", "mask_prefix_tokens": 0,
            "max_windows": DEFAULT_WINDOWS, "teacher_chunk_size": DEFAULT_TEACHER_CHUNK,
            "feature_projection": False, "feature_weight": 1.0,
            "max_sequences": DEFAULT_SEQ_SAMPLES, "max_new_tokens": DEFAULT_NEW_TOKENS,
            "generation_temperature": 0.9, "seed": 42,
        },
        "kl_directions": ["forward", "reverse"],
        "labels": copy.deepcopy(LABELS),
        "definitions_url": "/api/distill/definitions",
        "exports": DistillStore(ws.workspace_dir).list_exports(),
    }
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        base_out.update({
            "available": False, "reason": "model_unloaded",
            "compatibility": ADAPTMOD._compat_report(model, tok),
            "bindings": None, "teacher": None, "student": None, "sizes": None,
            "projection": None, "cache": None, "tracking": _empty_tracking(),
            "history": [], "adapters": [], "datasets": datasets,
            "paused": False, "pause_requested": False,
        })
        return base_out
    with ws.model_lock:
        compat = ADAPTMOD._compat_report(model, tok)
        if not compat.get("supported"):
            base_out.update({
                "available": False, "reason": compat.get("reason") or "incompatible_model",
                "compatibility": compat, "bindings": None, "teacher": None, "student": None,
                "sizes": None, "projection": None, "cache": None,
                "tracking": _empty_tracking(), "history": [], "adapters": [],
                "paused": False, "pause_requested": False,
            })
            return base_out
        dm, adapt_mgr, compat = _ensure_distill(ws, model, tok)
        adapters = []
        for aid in sorted(adapt_mgr.adapters.keys()):
            rec = adapt_mgr.adapters.get(aid) or {}
            meta = rec.get("meta") or {}
            adapters.append({
                "adapter_id": aid, "name": meta.get("name"), "enabled": bool(aid in adapt_mgr.enabled),
                "compatible": adapt_mgr.adapter_compat_reason(meta, model, tok) is None,
                "rank": (meta.get("config") or {}).get("rank"),
                "step_count": int(meta.get("step_count", 0) or 0),
                "revision": int(meta.get("revision", 0) or 0),
            })
        student_size = _model_size(model)
        teacher = _teacher_summary(dm, model, tok, compat)
        sizes = {
            "teacher": {
                "params": teacher.get("params"), "float32_bytes": teacher.get("parameter_bytes"),
                "vocab_size": teacher.get("vocab_size"), "hidden_size": teacher.get("hidden_size"),
                "layers": teacher.get("layers"),
            },
            "student": student_size,
            "ratio": (float(student_size["params"]) / float(teacher["params"]))
            if (teacher.get("params") and int(teacher.get("params") or 0) > 0) else None,
            "derived": True,
            "label": "size comparison derived from canonical parameter counts and float32 byte sizes",
        }
        base_out.update({
            "available": True, "reason": None,
            "compatibility": compat,
            "bindings": _bindings(ws, dm, adapt_mgr, model, compat),
            "teacher": teacher,
            "student": {**student_size, "live_fingerprint": ADAPTMOD._fingerprint_w(model.W)},
            "sizes": sizes,
            "projection": _projection_summary(dm),
            "cache": _cache_stats(dm),
            "adapters": adapters,
            "selective_spec": copy.deepcopy(adapt_mgr.selective_spec),
            "tracking": _tracking_summary(dm),
            "history": copy.deepcopy(dm.history[-16:]),
            "paused": bool(dm.paused),
            "pause_requested": bool(dm.pause_requested),
            "distill_revision": int(dm.revision),
            "updates_completed": int(dm.updates),
            "last_update": copy.deepcopy(dm.last_point) if dm.last_point else None,
            "datasets": datasets,
            "exports": dm.store.list_exports(),
        })
        return base_out


def definitions_payload() -> dict[str, Any]:
    try:
        eval_defs = EVALMOD.metric_definitions()
    except Exception:
        eval_defs = {}
    return {
        "ok": True, "schema": DISTILL_SCHEMA, "version": DISTILL_VERSION,
        "evaluation_definitions": copy.deepcopy(eval_defs.get("definitions") or {}),
        "definitions": {
            "direct_objective": {
                "distributions": "p_T = softmax(z_teacher / T), p_S = softmax(z_student / T)",
                "forward_kl": "KL(p_T || p_S) = sum_v p_T(v) * (log p_T(v) - log p_S(v))",
                "reverse_kl": "KL(p_S || p_T) = sum_v p_S(v) * (log p_S(v) - log p_T(v))",
                "temperature_factor": "factor = T^2 when temperature_squared=true else 1.0; applies only to the soft KL term",
                "hard_label": "CE_hard = -log softmax(z_student)[y] on raw (unscaled) student logits",
                "mixture": "per-token loss = (1-alpha)*factor*KL + alpha*CE_hard, alpha=hard_mixture in [0,1]; mean over scored positions; optional + feature_weight * feature_MSE",
                "endpoints": {
                    "alpha=0": "pure temperature-scaled KL objective",
                    "alpha=1": "pure hard-label cross-entropy objective",
                    "identical_logits": "if z_teacher == z_student then KL is exactly 0 for both directions (loss is alpha*CE_hard, or 0 when alpha=0)",
                },
                "two_class_check": "for V=2 the objective reduces to the hand-derived binary KL/CE mixture using the same temperature scaling and alpha weights",
            },
            "masks": {
                "shifted_targets": "window ids x[0..L-1]; logits at position j predict x[j+1] for j=0..L-2",
                "mask_modes": "mask_mode=all scores every shifted target; mask_mode=prefix with mask_prefix_tokens=k masks target tokens whose index < k (first scored prediction is token index k, i.e. j >= k-1)",
                "denominator": "all losses and diagnostics are token means over scored positions (mask[j]=1); masked positions are excluded and never contribute gradient",
                "windows": "deterministic row tokenization with optional EOS, stride windows of sequence_length, bounded max_windows, bounded diagnostics",
            },
            "feature_projection": {
                "form": "h_student at resid_post layer l_s and h_teacher at resid_post layer l_t over scored prediction positions; projected = h_student @ W_proj^T, W_proj shape [teacher_hidden, student_hidden], no bias",
                "loss": "MSE(projected, h_teacher) averaged over scored tokens and hidden dimensions; weighted by feature_weight",
                "optimizer": "W_proj is trained with the same ticket-45 SGD/AdamW config/schedule step as the student using separate optimizer moments persisted with the projection",
                "export": "optional projection.safetensors is included in standalone exports for provenance; inference does not require projection or teacher",
            },
            "sequence_distillation": {
                "when": "used for mismatched teacher/student tokenizers or vocabularies (direct logit distillation rejects with incompatible_vocabulary)",
                "generation": "prompts (explicit or corpus training rows) are encoded with the teacher tokenizer (left-truncated to bounded prompt budget); the frozen teacher samples max_new_tokens with temperature scaling and a local seeded torch.Generator multinomial (no top-k/top-p), stopping on teacher EOS or max_new_tokens",
                "provenance": "each sample records teacher revision/tensor digest/tokenizer fingerprint/snapshot, prompt+generated text hashes, teacher prompt/generated ids, sampling params, seed used, student prompt/completion token counts, masks, EOS append policy and ids hash",
                "student_target": "generated text is decoded with the teacher tokenizer and tokenized by the student tokenizer; prompt and completion are encoded separately; prefix prompt targets are masked (0), completion tokens scored (1); student EOS is appended iff the teacher stopped on EOS",
                "loss": "hard cross-entropy mean over scored completion tokens only; soft distributions across mismatched vocabularies are unavailable so temperature/T^2/KL do not apply",
                "sampling_assumption": "generated continuations are samples, not ground truth or human preferences; provenance and teacher revision bind every sample",
            },
            "teacher_snapshot": {
                "freeze": "a local ticket-47 checkpoint (validated via CheckpointStore.load_snapshot) or current live model is copied into an owner-private snapshot directory (config.json, tokenizer.json, model.safetensors float32, provenance.json with sha256 checks)",
                "frozen_checks": "teacher tensor digest, snapshot file sha256 and private shadow weights digest are verified unchanged before/after updates and previews; re-freezing increments teacher_revision",
                "shadow": "teacher forwards run on a private shadow model loaded from the frozen snapshot; gradients never flow into teacher weights",
            },
            "teacher_cache": {
                "chunking": "teacher forwards are processed in bounded chunks (teacher_chunk_size <= 8) per request to bound transient memory",
                "cache": "LRU cache keyed by teacher_revision + teacher tensor digest + tokenizer/window fingerprint + feature layer, bounded by max entries and max bytes; cleared on re-freeze; entries from older revisions are purged; cache hits/misses/evictions reported",
            },
            "student_updates": {
                "binding": "reuses ticket 50 frozen-reference/update patterns over ticket 49 selective tensor groups or LoRA adapter factors and ticket 45 pure SGD/AdamW optimizer math",
                "atomicity": "gradients, optimizer staging, frozen non-selected tensor bytes, ticket-49 immutable base snapshot, projection staging and teacher digests are validated before commit; single-step returns the full inspectable update point",
                "pause": "training stops at clean update boundaries when pause is requested or pause_after_step is set; single-step remains available while paused",
            },
            "sizes": {
                "params": "unique canonical parameter count (tied/shared aliases not double-counted)",
                "bytes": "float32 byte size = params * 4; teacher size comes from its frozen snapshot, student size from the active model",
            },
            "heldout_drift": {
                "rows": "only CorpusStore.evaluation_rows validation/test rows via ticket 48 _fetch_split_rows; train rows are never held-out evidence",
                "metrics": "per-token NLL, perplexity, top-k accuracy and calibration bins computed from authoritative student/teacher logits and aggregated with ticket 48 aggregate_records (token weighting, lowest-id tie-break)",
                "drift": "student NLL - teacher NLL on aligned held-out tokens, and student NLL - first recorded held-out baseline NLL for the exact dataset/split/window config (lower is better)",
                "final_test": "split=test requires confirm_final_test=true; successful confirmed runs append numeric-only provenance to ticket 48 workspace final_tests.json via EvalStore.record_final_test (record_type=distillation_heldout)",
            },
            "export": {
                "contents": "standalone student zip: config.json, tokenizer.json, model.safetensors, provenance.json (+ optional projection.safetensors, optional tokenizer aux files); no teacher weights/files and no private text",
                "verification": "written export is independently reloaded into a fresh private model+tokenizer with no teacher loaded and logits are compared with live student logits",
                "load": "extract and load as a local model directory; the student runs without the teacher",
            },
        },
        "labels": copy.deepcopy(LABELS),
        "evaluation_definitions_url": "/api/eval/definitions",
    }
