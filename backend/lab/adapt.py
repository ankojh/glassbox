"""Ticket 49 · Selective fine-tuning, layer-wise rates and low-rank adapters.

All authoritative numerical work is done in Python/PyTorch on the active
workspace model or private shadow copies:

* explicit trainable group/selector resolution with tied/shared-storage alias
  expansion (each canonical storage tensor is updated exactly once),
* layer-wise learning-rate multipliers,
* LoRA adapters on named 2-D linear projections with explicit rank, effective
  scale, dropout, initialization, low-rank factors and effective delta matrix,
* assistant-only / editable supervised label masks layered over ticket 42
  batch plans and ticket 43 label/weight edits,
* real optimizer updates on the active model using ticket 45 pure update math
  and ticket 46/48 loss/evaluation helpers,
* owner-private adapter persistence, export/import validation, reload,
  enable/disable, merge into a new standalone model copy and restore base.

No private row text, prompt text or token text is ever placed in errors or
adapter/provenance files.  Base weights are snapshotted per workspace/model so
frozen bytes can be checked and the active model can be restored exactly.
"""
from __future__ import annotations

import base64
import copy
import fnmatch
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
from . import corpus as CORPUSMOD
from . import evaluation as EVALMOD
from . import loss as LOSSMOD
from . import optimizer as OPTMOD
from . import registry as REGMOD
from . import vocab as VOCABMOD
from . import workspace as WSMOD
from .model import Model

ADAPT_SCHEMA = "glassbox.v2.adapt"
ADAPT_VERSION = 1
ADAPTER_SCHEMA = "glassbox.v2.lora-adapter"
ADAPTER_VERSION = 1
BASE_SCHEMA = "glassbox.v2.adapt-base"
BASE_VERSION = 1
MERGED_SCHEMA = "glassbox.v2.adapt-merged"
MERGED_VERSION = 1
ADAPTER_EXPORT_SCHEMA = "glassbox.v2.lora-adapter-export"
ADAPTER_EXPORT_VERSION = 1

ADAPTER_ID_RE = re.compile(r"^ad-[0-9a-f]{12}$")
MERGED_ID_RE = re.compile(r"^merged-[a-z0-9][a-z0-9-]{0,60}$")
_NAME_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

MAX_LORA_RANK = 64
MAX_TRAIN_STEPS = 64
MAX_HISTORY = 128
MAX_ADAPTERS = 32
MAX_ADAPTER_BYTES = 64 * 1024 * 1024
MAX_BASE_BYTES = 2 * 1024 * 1024 * 1024
MAX_ZIP_BYTES = 96 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED = 512 * 1024 * 1024
MAX_DELTA_PREVIEW = 8
MAX_MASK_EDITS = 2048
MAX_ADAPTER_TARGETS = 256
_PROJECTION_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
_UNSAFE_MAGIC = (
    b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"\x80\x06",
    b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"MZ",
)
_UNSAFE_EXTS = (
    ".py", ".pyw", ".pyc", ".pyo", ".pkl", ".pickle", ".pt", ".pth", ".ckpt",
    ".sh", ".bat", ".cmd", ".exe", ".dll", ".so", ".dylib", ".jar", ".bin",
)

LABELS = {
    "authoritative": "trainable selection, layer rates, LoRA effective deltas, masked loss, gradients, optimizer updates, held-out metrics and base drift are computed in Python/PyTorch",
    "masking": "supervised masks come from ticket 42 batch plans plus ticket 43 label/weight edit semantics; template, padding and cross-document targets are never scored",
    "frozen": "base snapshots are immutable owner-private safetensors; frozen tensor bytes are hashed before and after each update",
    "derived": "counts, memory estimates, gradients, effective-delta previews, drift summaries and charts are derived from authoritative tensors/records",
    "heldout": "evaluation uses ticket 48 metric definitions/LossEngine/held-out corpus splits on private shadow models; validation tuning is separate from explicit final test",
    "isolation": "adapters and base snapshots are owner-private JSON/safetensors files below this workspace; no pickle or executable payloads are accepted",
    "coalesce": "tied/shared-storage aliases are resolved to one canonical storage tensor and updated once; repair/restoration keeps aliases linked",
}


class AdaptError(Exception):
    """Structured adaptation error (never contains private row/prompt text)."""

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
         **details: Any) -> AdaptError:
    return AdaptError(code, message, status=status, reason=reason, **details)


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


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _parse_safe_json(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
    except Exception as exc:
        raise _err("corrupt_adapt_data", f"{label} is not valid finite JSON: {type(exc).__name__}",
                   status=409, reason="invalid_json", file=label) from None


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _tensor_sha256(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    x = t.detach().to("cpu", torch.float32).contiguous()
    h.update(str(tuple(int(v) for v in x.shape)).encode("utf-8"))
    h.update(str(x.dtype).encode("utf-8"))
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def _fingerprint_w(W: Mapping[str, torch.Tensor]) -> str:
    """Same algorithm as ticket 44 live fingerprint, over an arbitrary weight map."""
    h = hashlib.sha256()
    for k in sorted(W.keys()):
        t = W[k].detach().to("cpu")
        h.update(str(k).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        n = int(t.numel())
        if n <= 20000:
            h.update(t.contiguous().numpy().tobytes())
        else:
            flat = t.reshape(-1)
            idx = torch.linspace(0, n - 1, steps=min(4096, n)).long().clamp_(0, n - 1)
            h.update(flat[idx].contiguous().numpy().tobytes())
    return "sha256:" + h.hexdigest()[:32]


def _save_safetensors_atomic(path: Path, tensors: Mapping[str, torch.Tensor]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except Exception:
        pass
    tmp = path.parent / f".tmp-{uuid.uuid4().hex[:12]}.safetensors"
    clean = {}
    for k, v in sorted(tensors.items()):
        t = v.detach().to("cpu", torch.float32).contiguous()
        if not bool(torch.isfinite(t).all().item()):
            raise _err("nonfinite_tensor", f"tensor {k!r} contains non-finite values",
                       status=409, reason="nonfinite_tensor", tensor=str(k))
        clean[str(k)] = t
    try:
        save_file(clean, str(tmp))
        os.chmod(tmp, 0o600)
        _fsync_file(tmp)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
        digest = _sha256_bytes(path.read_bytes())
        try:
            dfd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except Exception:
            pass
        return digest
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _load_safetensors_checked(path: Path, *, max_bytes: int = MAX_ADAPTER_BYTES) -> dict[str, torch.Tensor]:
    if path.is_symlink() or not path.is_file():
        raise _err("not_found", "safetensors artifact is missing", status=404, reason="missing_file")
    if path.stat().st_size > int(max_bytes):
        raise _err("oversized", "safetensors artifact exceeds configured limit", status=413,
                   reason="file_too_large", bytes=int(path.stat().st_size), max_bytes=int(max_bytes))
    try:
        raw = path.read_bytes()
        if any(raw.startswith(m) for m in _UNSAFE_MAGIC):
            raise _err("unsafe_payload", "pickle/executable payload is not accepted", status=409,
                       reason="unsafe_payload")
        data = load_file(str(path), device="cpu")
    except AdaptError:
        raise
    except Exception as exc:
        raise _err("corrupt_adapt_data", f"could not load safe tensor file: {type(exc).__name__}",
                   status=409, reason="invalid_tensor_file") from None
    out: dict[str, torch.Tensor] = {}
    for k, t in data.items():
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            raise _err("corrupt_adapt_data", "adapter tensor is malformed", status=409, reason="invalid_tensor")
        f = t.to(torch.float32).contiguous()
        if not bool(torch.isfinite(f).all().item()):
            raise _err("corrupt_adapt_data", f"adapter tensor {k!r} is non-finite", status=409,
                       reason="nonfinite_tensor", tensor=str(k))
        out[str(k)] = f
    return out


def _clean_name(raw: Any, *, field: str = "name", default: str = "adapter") -> str:
    if raw is None:
        raw = default
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{field} must be a string", reason="invalid_config", field=field)
    name = " ".join(raw.replace("\t", " ").split())[:80].strip()
    if _NAME_CTRL_RE.search(name):
        raise _err("invalid_request", f"{field} contains control characters", reason="invalid_config", field=field)
    if not name:
        name = default
    return name


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "adapter").lower()).strip("-")
    return s[:24].strip("-") or "adapter"


# ------------------------------------------------------------------ storage
class AdapterStore:
    """Owner-private durable bases, adapters and merged copies."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "adapt"
        self.bases_dir = self.root / "bases"
        self.adapters_dir = self.root / "adapters"
        self.copies_dir = self.root / "copies"
        self._lock = threading.RLock()

    def _check_root(self, *, create: bool) -> Path:
        for p in (self.root, self.bases_dir, self.adapters_dir, self.copies_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "adapter storage directory must not be a symlink", status=409,
                           reason="unsafe_path")
        if create:
            for d in (self.root, self.bases_dir, self.adapters_dir, self.copies_dir):
                d.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(d, 0o700)
                except Exception:
                    pass
        if not self.root.exists():
            return self.root
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve()
        except Exception:
            raise _err("unsafe_path", "adapter storage path could not be resolved", status=409, reason="unsafe_path")
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "adapter storage escaped workspace", status=409, reason="unsafe_path")
        return self.root

    @staticmethod
    def validate_adapter_id(raw: Any) -> str:
        if not isinstance(raw, str) or not ADAPTER_ID_RE.match(raw):
            raise _err("invalid_request", "adapter_id is invalid", reason="invalid_adapter_id")
        return raw

    @staticmethod
    def validate_copy_id(raw: Any) -> str:
        if not isinstance(raw, str) or not MERGED_ID_RE.match(raw):
            raise _err("invalid_request", "copy_id is invalid", reason="invalid_copy_id")
        return raw

    def _allocate_adapter_id(self) -> str:
        self._check_root(create=True)
        for _ in range(100):
            aid = f"ad-{os.urandom(6).hex()}"
            if not (self.adapters_dir / aid).exists() and not (self.adapters_dir / aid).is_symlink():
                return aid
        raise _err("write_failed", "could not allocate adapter id", status=500, reason="adapter_store_failed")

    def _allocate_copy_id(self, name: str) -> str:
        self._check_root(create=True)
        base = f"merged-{_slugify(name)}"
        for _ in range(100):
            cid = f"{base}-{os.urandom(4).hex()}"
            if len(cid) <= 62 and not (self.copies_dir / cid).exists() and not (self.copies_dir / cid).is_symlink():
                return cid
        return f"merged-model-{os.urandom(5).hex()}"

    def _allocate_base_id(self, sig: dict[str, Any]) -> str:
        return "base-" + _sha256_json(sig).replace("sha256:", "")[:16]

    def base_paths(self, base_key: str) -> tuple[Path, Path]:
        if not isinstance(base_key, str) or not re.match(r"^base-[0-9a-f]{16}$", base_key):
            raise _err("corrupt_adapt_data", "base_key is invalid", status=409, reason="invalid_base_key")
        return self.bases_dir / f"{base_key}.json", self.bases_dir / f"{base_key}.safetensors"

    def save_base(self, base_key: str, meta: Mapping[str, Any], canonical_tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        with self._lock:
            self._check_root(create=True)
            meta_p, data_p = self.base_paths(base_key)
            stored = copy.deepcopy(dict(meta))
            stored.update({"schema": BASE_SCHEMA, "version": BASE_VERSION, "base_key": base_key})
            if data_p.is_file() and not data_p.is_symlink() and meta_p.is_file() and not meta_p.is_symlink():
                # Reuse an already validated immutable snapshot for the same base key.
                try:
                    existing = _parse_safe_json(meta_p.read_bytes(), label="base metadata")
                    if existing.get("fingerprint") == stored.get("fingerprint") and existing.get("tensors_sha256"):
                        if _sha256_bytes(data_p.read_bytes()) == existing["tensors_sha256"]:
                            return {"created": False, **existing}
                except Exception:
                    pass
            sha = _save_safetensors_atomic(data_p, canonical_tensors)
            stored["tensors_sha256"] = sha
            stored["bytes"] = int(data_p.stat().st_size)
            stored["saved_at"] = time.time()
            WSMOD._atomic_write(meta_p, _json_bytes(stored), mode=0o600)
            return {"created": True, **stored}

    def load_base(self, base_key: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        with self._lock:
            self._check_root(create=False)
            meta_p, data_p = self.base_paths(base_key)
            if meta_p.is_symlink() or not meta_p.is_file() or data_p.is_symlink() or not data_p.is_file():
                raise _err("corrupt_adapt_data", "stored base snapshot is missing", status=409, reason="missing_base")
            meta = _parse_safe_json(meta_p.read_bytes(), label="base metadata")
            if not isinstance(meta, dict) or meta.get("schema") != BASE_SCHEMA or isinstance(meta.get("version"), bool) or meta.get("version") != BASE_VERSION:
                raise _err("corrupt_adapt_data", "base snapshot metadata is incompatible", status=409, reason="invalid_base")
            if _sha256_bytes(data_p.read_bytes()) != meta.get("tensors_sha256"):
                raise _err("corrupt_adapt_data", "base snapshot checksum mismatch", status=409, reason="checksum_mismatch")
            tensors = _load_safetensors_checked(data_p, max_bytes=MAX_BASE_BYTES)
            groups = meta.get("alias_groups")
            if not isinstance(groups, list) or not groups:
                raise _err("corrupt_adapt_data", "base snapshot alias groups are missing", status=409, reason="invalid_base")
            full: dict[str, torch.Tensor] = {}
            for g in groups:
                can = str(g.get("canonical"))
                if can not in tensors:
                    raise _err("corrupt_adapt_data", f"base snapshot is missing {can}", status=409,
                               reason="missing_tensor", tensor=can)
                shared = tensors[can]
                for alias in g.get("aliases") or [can]:
                    full[str(alias)] = shared
            fp = _fingerprint_w(full)
            if fp != meta.get("fingerprint"):
                raise _err("corrupt_adapt_data", "base snapshot weights fingerprint mismatch", status=409,
                           reason="base_fingerprint_mismatch")
            return meta, full

    def list_base_metas(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.bases_dir.is_dir():
                return []
            out = []
            for p in sorted(self.bases_dir.glob("base-*.json")):
                if p.is_symlink() or not p.is_file() or p.stat().st_size > 4 * 1024 * 1024:
                    continue
                try:
                    obj = _parse_safe_json(p.read_bytes(), label=p.name)
                    if isinstance(obj, dict) and obj.get("schema") == BASE_SCHEMA and obj.get("version") == BASE_VERSION:
                        out.append(obj)
                except Exception:
                    continue
            out.sort(key=lambda x: (float(x.get("saved_at") or 0), str(x.get("base_key"))), reverse=True)
            return out

    def adapter_paths(self, adapter_id: str) -> tuple[Path, Path]:
        aid = self.validate_adapter_id(adapter_id)
        return self.adapters_dir / f"{aid}.json", self.adapters_dir / f"{aid}.safetensors"

    def save_adapter(self, meta: Mapping[str, Any], factors: Mapping[str, Mapping[str, torch.Tensor]]) -> dict[str, Any]:
        with self._lock:
            self._check_root(create=True)
            aid = self.validate_adapter_id(meta.get("adapter_id"))
            meta_p, data_p = self.adapter_paths(aid)
            flat: dict[str, torch.Tensor] = {}
            for can, pair in sorted(factors.items()):
                flat[f"A.{can}"] = pair["A"].detach().to("cpu", torch.float32).contiguous()
                flat[f"B.{can}"] = pair["B"].detach().to("cpu", torch.float32).contiguous()
            sha = _save_safetensors_atomic(data_p, flat)
            stored = copy.deepcopy(dict(meta))
            stored.update({
                "schema": ADAPTER_SCHEMA, "version": ADAPTER_VERSION,
                "adapter_id": aid, "factors_sha256": sha,
                "factors_bytes": int(data_p.stat().st_size),
                "updated_at": time.time(),
            })
            WSMOD._atomic_write(meta_p, _json_bytes(stored), mode=0o600)
            return stored

    def load_adapter(self, adapter_id: str) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
        with self._lock:
            self._check_root(create=False)
            meta_p, data_p = self.adapter_paths(adapter_id)
            if meta_p.is_symlink() or not meta_p.is_file() or data_p.is_symlink() or not data_p.is_file():
                raise _err("not_found", f"adapter {adapter_id!r} was not found", status=404,
                           reason="unknown_adapter", adapter_id=adapter_id)
            meta = _parse_safe_json(meta_p.read_bytes(), label="adapter metadata")
            if (not isinstance(meta, dict) or meta.get("schema") != ADAPTER_SCHEMA
                    or isinstance(meta.get("version"), bool) or meta.get("version") != ADAPTER_VERSION
                    or meta.get("adapter_id") != adapter_id):
                raise _err("corrupt_adapt_data", "adapter metadata is incompatible or malformed", status=409,
                           reason="invalid_adapter")
            if _sha256_bytes(data_p.read_bytes()) != meta.get("factors_sha256"):
                raise _err("corrupt_adapt_data", "adapter factor checksum mismatch", status=409,
                           reason="checksum_mismatch", adapter_id=adapter_id)
            tensors = _load_safetensors_checked(data_p)
            config = meta.get("config") if isinstance(meta.get("config"), Mapping) else {}
            targets = meta.get("targets") if isinstance(meta.get("targets"), list) else []
            factors: dict[str, dict[str, torch.Tensor]] = {}
            expected_keys: set[str] = set()
            rank = int(config.get("rank") or 0)
            for spec in targets:
                can = str((spec or {}).get("tensor"))
                shape = [int(x) for x in (spec or {}).get("shape") or []]
                if len(shape) != 2 or rank < 1:
                    raise _err("corrupt_adapt_data", "adapter target shape/rank is invalid", status=409,
                               reason="invalid_adapter_target", tensor=can)
                ak, bk = f"A.{can}", f"B.{can}"
                expected_keys.add(ak); expected_keys.add(bk)
                A = tensors.get(ak); B = tensors.get(bk)
                if A is None or B is None or tuple(A.shape) != (rank, shape[1]) or tuple(B.shape) != (shape[0], rank):
                    raise _err("corrupt_adapt_data", f"adapter factor shapes for {can!r} are invalid",
                               status=409, reason="shape_mismatch", tensor=can)
                factors[can] = {"A": A.clone(), "B": B.clone()}
            if set(tensors.keys()) != expected_keys:
                raise _err("corrupt_adapt_data", "adapter factor tensor keys do not match its target list",
                           status=409, reason="unexpected_tensor_keys")
            return meta, factors

    def list_adapter_ids(self) -> list[str]:
        with self._lock:
            if not self.adapters_dir.is_dir():
                return []
            out = []
            for p in sorted(self.adapters_dir.glob("ad-*.json")):
                if p.is_symlink() or not p.is_file() or not ADAPTER_ID_RE.match(p.stem):
                    continue
                out.append(p.stem)
            return out

    def delete_adapter(self, adapter_id: str) -> None:
        with self._lock:
            meta_p, data_p = self.adapter_paths(adapter_id)
            for p in (meta_p, data_p):
                if p.is_symlink():
                    raise _err("unsafe_path", "adapter file must not be a symlink", status=409, reason="unsafe_path")
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
            try:
                os.chmod(self.adapters_dir, 0o700)
            except Exception:
                pass

    def adapter_paths_for_copy(self, copy_id: str) -> Path:
        cid = self.validate_copy_id(copy_id)
        self._check_root(create=False)
        p = self.copies_dir / cid
        if p.is_symlink() or not p.is_dir():
            raise _err("not_found", f"merged copy {cid!r} was not found", status=404,
                       reason="unknown_copy", copy_id=cid)
        try:
            if p.resolve().parent != self.copies_dir.resolve():
                raise _err("unsafe_path", "merged copy escaped its store", status=409, reason="unsafe_path")
        except AdaptError:
            raise
        except Exception:
            raise _err("unsafe_path", "merged copy path could not be resolved", status=409, reason="unsafe_path")
        return p

    def resolve_copy_path(self, copy_id: str) -> Path | None:
        try:
            return self.adapter_paths_for_copy(copy_id)
        except AdaptError:
            return None

    def list_copies(self) -> list[dict[str, Any]]:
        try:
            self._check_root(create=False)
        except AdaptError:
            return []
        if not self.copies_dir.is_dir():
            return []
        out = []
        for p in sorted(self.copies_dir.iterdir(), key=lambda x: x.name):
            if p.is_symlink() or not p.is_dir() or not MERGED_ID_RE.match(p.name):
                continue
            prov_p = p / "provenance.json"
            if prov_p.is_symlink() or not prov_p.is_file():
                continue
            try:
                prov = _parse_safe_json(prov_p.read_bytes(), label="copy provenance")
                if not isinstance(prov, dict) or prov.get("schema") != MERGED_SCHEMA:
                    continue
                out.append({
                    "copy_id": p.name, "name": prov.get("name"), "created_at": prov.get("created_at"),
                    "source_model_id": prov.get("source_model_id"), "source_base_key": prov.get("source_base_key"),
                    "enabled_adapters": copy.deepcopy(prov.get("enabled_adapters") or []),
                    "selected_tensors": list(prov.get("selected_tensors") or []),
                    "weights_digest": prov.get("weights_digest"),
                    "bytes": sum(int(f.stat().st_size) for f in p.iterdir() if f.is_file() and not f.is_symlink()),
                    "download": f"/api/adapt/copies/{p.name}/export",
                    "load_via": f"/api/model/swap model_id={p.name}",
                    "labels": {"copy": "standalone merged safetensors model copy; the original base model files/snapshot are unchanged"},
                })
            except Exception:
                continue
        out.sort(key=lambda x: (float(x.get("created_at") or 0), str(x.get("copy_id"))), reverse=True)
        return out


def copy_path_for_model(workspace_dir: str | Path, model_id: Any) -> Path | None:
    """Resolve an owner-private merged model copy id (used by model registry routes)."""
    if not isinstance(model_id, str) or not MERGED_ID_RE.match(model_id):
        return None
    return AdapterStore(workspace_dir).resolve_copy_path(model_id)


def copy_provenance(path: Path) -> dict[str, Any] | None:
    p = Path(path) / "provenance.json"
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 4 * 1024 * 1024:
        return None
    try:
        obj = _parse_safe_json(p.read_bytes(), label="copy provenance")
        return obj if isinstance(obj, dict) and obj.get("schema") == MERGED_SCHEMA else None
    except Exception:
        return None


# ------------------------------------------------------------ model helpers
def _config_digest(model: Any) -> str:
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    payload = {"cfg": cfg, "family": getattr(model, "family", None),
               "d": getattr(model, "d", None), "L": getattr(model, "L", None),
               "V": getattr(model, "V", None), "tied": bool(getattr(model, "tied", False))}
    return _sha256_json(payload)


def _tokenizer_fingerprint(tok: Any) -> str | None:
    try:
        fp, _trained = BATCHMOD._active_tokenizer_fingerprint(tok)
        return fp
    except Exception:
        return None


def _model_meta(model: Any) -> dict[str, Any]:
    return OPTMOD._build_model_meta(model)


def _compat_report(model: Any, tok: Any) -> dict[str, Any]:
    reasons: list[dict[str, Any]] = []
    if model is None or tok is None:
        return {"supported": False, "reason": "model_unloaded", "reasons": [{"code": "model_unloaded"}]}
    if not isinstance(model, Model):
        reasons.append({"code": "unsupported_model", "message": "only causal local transformer models support adaptation"})
    else:
        ok, why = BACKMOD._supports_backward(model)
        if not ok:
            reasons.append({"code": str(why or "unsupported_model"),
                            "message": f"model class {type(model).__name__} is not supported by the training/adaptation path"})
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    for qk in ("quantization_config", "quantized", "load_in_4bit", "load_in_8bit"):
        if cfg.get(qk):
            reasons.append({"code": "quantized_storage_unsupported",
                            "message": f"model config declares quantized storage ({qk}); adaptation requires floating-point storage"})
            break
    W = getattr(model, "W", {}) or {}
    if not W:
        reasons.append({"code": "no_weights", "message": "active model has no weights"})
        return {"supported": False, "reason": "no_weights", "reasons": reasons}
    for name, t in sorted(W.items()):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            reasons.append({"code": "unsupported_storage_dtype", "message": f"tensor {name!r} is not a supported floating dtype",
                            "tensor": str(name), "dtype": str(getattr(t, "dtype", None))})
            break
        if str(getattr(t, "dtype", "")) == "torch.float32" and not bool(torch.isfinite(t).all().item()):
            reasons.append({"code": "nonfinite_weights", "message": f"tensor {name!r} has non-finite values", "tensor": str(name)})
            break
    original = getattr(model, "original", {}) or {}
    orig_dtypes = sorted({str(t.dtype) for t in original.values() if isinstance(t, torch.Tensor)})
    allowed_orig = {"torch.float32", "torch.float16", "torch.bfloat16"}
    if any(dt not in allowed_orig for dt in orig_dtypes):
        reasons.append({"code": "quantized_storage_unsupported",
                        "message": "checkpoint tensors use unsupported/quantized storage dtypes",
                        "storage_dtypes": orig_dtypes})
    alias_groups = []
    tied_aliases = []
    total_bytes = 0
    total_params = 0
    try:
        meta = _model_meta(model)
        for g in meta["groups"]:
            can = str(g["canonical"])
            aliases = [str(a) for a in g.get("aliases") or [can]]
            if any(a not in W for a in aliases):
                raise ValueError("alias_missing")
            ref = W[can]
            for a in aliases:
                t = W[a]
                if tuple(t.shape) != tuple(ref.shape) or not torch.equal(t.detach().to(torch.float32), ref.detach().to(torch.float32)):
                    reasons.append({"code": "alias_mismatch", "message": f"shared-storage aliases for {can!r} disagree",
                                    "canonical": can, "alias": a})
            total_params += int(ref.numel())
            total_bytes += int(ref.numel() * 4)
            if len(aliases) > 1:
                alias_groups.append({"canonical": can, "aliases": aliases})
            if g.get("tied_shared"):
                tied_aliases.append({"canonical": can, "aliases": aliases})
    except Exception as exc:
        reasons.append({"code": "alias_map_failed", "message": f"model alias map could not be built: {type(exc).__name__}"})
    cfg_digest = _config_digest(model)
    tok_fp = _tokenizer_fingerprint(tok)
    return {
        "supported": not reasons,
        "reason": reasons[0]["code"] if reasons else None,
        "reasons": reasons,
        "model_class": type(model).__name__,
        "family": getattr(model, "family", None),
        "adapter_id": getattr(model, "adapter_id", None),
        "layers": int(getattr(model, "L", 0) or 0),
        "hidden_size": int(getattr(model, "d", 0) or 0),
        "vocab_size": int(getattr(model, "V", 0) or 0),
        "tied_embeddings": bool(getattr(model, "tied", False)),
        "storage_dtypes": orig_dtypes or ["torch.float32"],
        "compute_dtype": "torch.float32",
        "quantized": False,
        "shared_storage_alias_groups": alias_groups,
        "tied_storage_groups": tied_aliases,
        "total_params": int(total_params),
        "total_tensors": len(_model_meta(model)["groups"]) if not reasons else 0,
        "parameter_bytes": int(total_bytes),
        "config_digest": cfg_digest,
        "tokenizer_fingerprint": tok_fp,
    }


def _require_compatible(model: Any, tok: Any) -> dict[str, Any]:
    report = _compat_report(model, tok)
    if not report.get("supported"):
        first = (report.get("reasons") or [{"code": "incompatible_model"}])[0]
        raise _err("incompatible_model",
                   first.get("message") or "active model is not compatible with selective/LoRA fine-tuning",
                   status=409, reason=str(first.get("code") or report.get("reason") or "incompatible_model"),
                   compatibility=report)
    return report


def _canonical_groups(model: Any) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    meta = _model_meta(model)
    groups = meta["groups"]
    by_can = {str(g["canonical"]): g for g in groups}
    return meta, groups, by_can


def _model_signature(model: Any, tok: Any) -> dict[str, Any]:
    meta, groups, _ = _canonical_groups(model)
    W = model.W
    return {
        "family": getattr(model, "family", None),
        "adapter_id": getattr(model, "adapter_id", None),
        "layers": int(getattr(model, "L", 0) or 0),
        "hidden_size": int(getattr(model, "d", 0) or 0),
        "vocab_size": int(getattr(model, "V", 0) or 0),
        "tied": bool(getattr(model, "tied", False)),
        "config_digest": _config_digest(model),
        "tokenizer_fingerprint": _tokenizer_fingerprint(tok),
        "tensor_shapes": {str(k): [int(x) for x in W[k].shape] for k in sorted(W.keys())},
        "alias_groups": [
            {"canonical": str(g["canonical"]), "aliases": [str(a) for a in g["aliases"]],
             "shape": [int(x) for x in g["shape"]], "kind": g.get("kind"), "layer": int(g.get("layer", -1))}
            for g in groups
        ],
        "storage_alias_groups": copy.deepcopy(meta.get("storage_alias_groups") or []),
        "tied_shared": bool(meta.get("tied_shared", False)),
    }


def _base_tensors_from_model(model: Any) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return (full alias map sharing canonical tensors, canonical map)."""
    _, groups, _ = _canonical_groups(model)
    canonical: dict[str, torch.Tensor] = {}
    full: dict[str, torch.Tensor] = {}
    for g in groups:
        can = str(g["canonical"])
        t = model.W[can].detach().to("cpu", torch.float32).contiguous().clone()
        canonical[can] = t
        for alias in g["aliases"]:
            full[str(alias)] = t
    return full, canonical


def _clone_w_groups(W: Mapping[str, torch.Tensor], groups: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for g in groups:
        can = str(g["canonical"])
        t = W[can].detach().to("cpu", torch.float32).contiguous().clone()
        for alias in g["aliases"]:
            out[str(alias)] = t
    return out


def _layer_rate_for(layer_rates: Mapping[str, Any], layer: int) -> float:
    by_layer = layer_rates.get("by_layer") if isinstance(layer_rates, Mapping) else None
    default = float(layer_rates.get("default", 1.0)) if isinstance(layer_rates, Mapping) else 1.0
    if isinstance(by_layer, Mapping) and int(layer) >= 0:
        v = by_layer.get(str(int(layer)), by_layer.get(int(layer)) if int(layer) in by_layer else None)
        if v is not None:
            return float(v)
    return default


def _parse_layer_rates(raw: Any, layers: int) -> dict[str, Any]:
    default = 1.0
    by_layer: dict[str, float] = {}
    source = "default"
    if raw is None:
        return {"default": 1.0, "by_layer": {}, "layers": int(layers), "source": "default",
                "formula": "effective_lr = base_lr * schedule_factor * group_multiplier * layer_rate"}
    if isinstance(raw, bool) or not isinstance(raw, (int, float, Mapping, list, tuple)):
        raise _err("invalid_request", "layer_rates must be a number, list or object", reason="invalid_layer_rates",
                   field="layer_rates")
    source = "explicit"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        default = _finite_float(raw)
        if default is None or default < 0 or default > 1e6:
            raise _err("invalid_request", "layer_rates scalar must be finite and in [0, 1e6]", reason="invalid_layer_rates",
                       field="layer_rates")
    elif isinstance(raw, (list, tuple)):
        if len(raw) != int(layers):
            raise _err("invalid_request", f"layer_rates list must have exactly {int(layers)} entries",
                       reason="invalid_layer_rates", field="layer_rates", expected=int(layers), actual=len(raw))
        for i, v in enumerate(raw):
            x = _finite_float(v)
            if x is None or x < 0 or x > 1e6:
                raise _err("invalid_request", f"layer_rates[{i}] must be finite in [0, 1e6]",
                           reason="invalid_layer_rates", field="layer_rates", index=i)
            by_layer[str(i)] = float(x)
    else:
        allowed_keys = {"default", "all"} | {str(i) for i in range(int(layers))} | {f"layer:{i}" for i in range(int(layers))}
        unknown = sorted(str(k) for k in raw.keys() if str(k) not in allowed_keys)
        if unknown:
            raise _err("invalid_request", f"unknown layer_rates key(s): {', '.join(unknown)}",
                       reason="invalid_layer_rates", field="layer_rates", unknown=unknown)
        for k, v in raw.items():
            x = _finite_float(v)
            if x is None or x < 0 or x > 1e6:
                raise _err("invalid_request", f"layer_rates[{k!r}] must be finite in [0, 1e6]",
                           reason="invalid_layer_rates", field="layer_rates", key=str(k))
            ks = str(k)
            if ks in ("default", "all"):
                default = float(x)
            elif ks.startswith("layer:"):
                by_layer[ks.split(":", 1)[1]] = float(x)
            else:
                by_layer[ks] = float(x)
    return {
        "default": float(default), "by_layer": dict(sorted(by_layer.items(), key=lambda kv: int(kv[0]))),
        "layers": int(layers), "source": source,
        "formula": "effective_lr = base_lr * schedule_factor * group_multiplier * layer_rate(layer, default for non-layer tensors)",
    }


def _selector_patterns(selector: str, groups: Sequence[Mapping[str, Any]], max_layers: int) -> list[str]:
    s = str(selector).strip()
    if not s:
        return []
    low = s.lower()
    if low in ("all", "*"):
        return [str(g["canonical"]) for g in groups]
    if low in ("tied", "tied_aliases", "shared", "shared_storage"):
        return [str(g["canonical"]) for g in groups if g.get("shared")]
    if low in ("attention", "attn"):
        return [str(g["canonical"]) for g in groups if g.get("kind") == "attention"]
    if low in ("mlp", "ffn"):
        return [str(g["canonical"]) for g in groups if g.get("kind") == "mlp"]
    if low in ("norm", "norms", "layernorm", "rmsnorm"):
        return [str(g["canonical"]) for g in groups if g.get("kind") == "norm" or "norm" in str(g["canonical"])]
    if low in ("embed", "embedding", "embeddings"):
        return [str(g["canonical"]) for g in groups if g.get("kind") == "embedding" or "embed_tokens" in str(g["canonical"])]
    if low in ("readout", "head", "lm_head"):
        found = [str(g["canonical"]) for g in groups if g.get("kind") == "readout" or "lm_head" in str(g["canonical"])]
        if found:
            return found
        return [str(g["canonical"]) for g in groups if g.get("tied_shared")]
    m = re.match(r"^layer(?:s)?\s*[:=]\s*(.+)$", low)
    if m:
        tail = m.group(1).strip()
        # layer:0 or layer:0.mlp; support comma/range lists like layers:0-2.mlp
        parts = tail.split(".")
        layer_spec = parts[0]
        sub = parts[1] if len(parts) > 1 else ""
        indices: list[int] = []
        for piece in layer_spec.split(","):
            piece = piece.strip()
            if not piece:
                continue
            if "-" in piece:
                a, b = piece.split("-", 1)
                if not a.strip().isdigit() or not b.strip().isdigit():
                    raise _err("invalid_request", f"invalid layer selector {selector!r}", reason="unknown_selector",
                               selector=str(selector))
                lo, hi = int(a), int(b)
                if lo > hi or lo < 0 or hi >= int(max_layers):
                    raise _err("invalid_request", f"layer selector {selector!r} is outside [0, {int(max_layers) - 1}]",
                               reason="unknown_selector", selector=str(selector))
                indices.extend(range(lo, hi + 1))
            else:
                if not piece.isdigit() or int(piece) >= int(max_layers):
                    raise _err("invalid_request", f"layer selector {selector!r} is outside [0, {int(max_layers) - 1}]",
                               reason="unknown_selector", selector=str(selector))
                indices.append(int(piece))
        if not indices:
            return []
        out = []
        for g in groups:
            try:
                layer = int(g.get("layer", -1))
            except Exception:
                layer = -1
            if layer not in indices:
                continue
            kind = str(g.get("kind") or "")
            canon = str(g["canonical"])
            if sub:
                if sub in ("attn", "attention") and kind != "attention":
                    continue
                if sub in ("mlp", "ffn") and kind != "mlp":
                    continue
                if sub in ("norm", "norms") and kind != "norm" and "norm" not in canon:
                    continue
                if sub in ("embed", "embedding") and kind != "embedding":
                    continue
                if sub not in ("attn", "attention", "mlp", "ffn", "norm", "norms", "embed", "embedding"):
                    # treat unknown sub as tensor-name substring/fnmatch within the layers
                    if sub not in canon and not fnmatch.fnmatchcase(canon, f"*{sub}*"):
                        continue
            out.append(canon)
        return out
    if low.startswith("tensor:"):
        pat = s.split(":", 1)[1].strip()
        out = []
        for g in groups:
            for name in [str(g["canonical"])] + [str(a) for a in g.get("aliases") or []]:
                if fnmatch.fnmatchcase(name, pat) or pat in name:
                    out.append(str(g["canonical"]))
                    break
        return out
    # exact tensor alias/name match
    out = []
    for g in groups:
        names = [str(g["canonical"])] + [str(a) for a in g.get("aliases") or []]
        if s in names:
            out.append(str(g["canonical"]))
    if out:
        return out
    if low in ("lm_head.weight", "lm_head", "model.lm_head.weight"):
        tied_only = [str(g["canonical"]) for g in groups if g.get("tied_shared")]
        if tied_only:
            return tied_only
    # exact projection/name token match (q_proj etc.)
    for g in groups:
        can = str(g["canonical"])
        if low in can.lower() or any(fnmatch.fnmatchcase(str(a), s) for a in (g.get("aliases") or [])):
            # avoid substring surprises for common one-letter names; require segment-ish match
            if any(low == seg for seg in re.split(r"[^a-z0-9_]+", can.lower())) or any(ch in s for ch in "*?["):
                out.append(can)
    if out:
        return list(dict.fromkeys(out))
    if any(ch in s for ch in "*?["):
        for g in groups:
            names = [str(g["canonical"])] + [str(a) for a in g.get("aliases") or []]
            if any(fnmatch.fnmatchcase(n, s) for n in names):
                out.append(str(g["canonical"]))
        if out:
            return list(dict.fromkeys(out))
    raise _err("invalid_request", f"unknown trainable selector {selector!r}", reason="unknown_selector",
               selector=str(selector))


def resolve_trainable_spec(model: Any, request: Any, *, include_legacy_scope: bool = False) -> dict[str, Any]:
    """Resolve explicit trainable groups/selectors, aliases and layer-wise rates."""
    req = request if isinstance(request, Mapping) else {}
    meta, groups, by_can = _canonical_groups(model)
    layers = int(getattr(model, "L", 0) or 0)
    selectors_raw = None
    group_items: list[dict[str, Any]] = []
    if isinstance(req.get("groups"), list):
        selectors_raw = req.get("groups")
    elif isinstance(req.get("trainable_groups"), list):
        selectors_raw = req.get("trainable_groups")
    elif isinstance(req.get("trainable"), list):
        selectors_raw = req.get("trainable")
    elif isinstance(req.get("targets"), list):
        selectors_raw = req.get("targets")
    elif isinstance(req.get("trainable_groups"), str):
        selectors_raw = [req.get("trainable_groups")]
    elif isinstance(req.get("targets"), str):
        selectors_raw = [req.get("targets")]
    if selectors_raw is None and include_legacy_scope:
        scope = str(req.get("scope") or "all")
        layer = req.get("layer")
        if scope == "layer":
            if not _is_int(layer):
                raise _err("invalid_request", "scope='layer' requires an integer layer", reason="invalid_config", field="layer")
            selectors_raw = [f"layer:{int(layer)}"]
        elif scope == "layer_mlp":
            if not _is_int(layer):
                raise _err("invalid_request", "scope='layer_mlp' requires an integer layer", reason="invalid_config", field="layer")
            selectors_raw = [f"layer:{int(layer)}.mlp"]
        else:
            selectors_raw = [scope]
    if not isinstance(selectors_raw, list) or not selectors_raw:
        raise _err("invalid_request", "choose at least one trainable group/tensor selector", reason="no_trainable_groups")
    selected: dict[str, dict[str, Any]] = {}
    excluded: set[str] = set()
    parsed_groups: list[dict[str, Any]] = []
    for idx, item in enumerate(selectors_raw):
        if isinstance(item, str):
            item_obj = {"selectors": [item], "trainable": True, "lr_multiplier": 1.0, "name": item}
        elif isinstance(item, Mapping):
            item_obj = copy.deepcopy(dict(item))
        else:
            raise _err("invalid_request", f"groups[{idx}] must be a selector string or object",
                       reason="invalid_config", field="groups", index=idx)
        raw_sels = None
        for k in ("selectors", "patterns", "targets", "tensors", "members", "match"):
            if k in item_obj:
                raw_sels = item_obj.get(k)
                break
        if raw_sels is None and isinstance(item_obj.get("selector"), str):
            raw_sels = [item_obj["selector"]]
        if raw_sels is None and isinstance(item_obj.get("group"), str):
            raw_sels = [item_obj["group"]]
        if raw_sels is None and isinstance(item_obj.get("name"), str):
            raw_sels = [item_obj["name"]]
        if isinstance(raw_sels, str):
            raw_sels = [raw_sels]
        if not isinstance(raw_sels, list) or not raw_sels or not all(isinstance(x, str) for x in raw_sels):
            raise _err("invalid_request", f"groups[{idx}] needs a non-empty string selector list",
                       reason="invalid_config", field="groups", index=idx)
        trainable = item_obj.get("trainable", True)
        if not isinstance(trainable, bool):
            raise _err("invalid_request", f"groups[{idx}].trainable must be a boolean",
                       reason="invalid_config", field="groups", index=idx)
        lr_mult = item_obj.get("lr_multiplier", item_obj.get("multiplier", item_obj.get("lr_rate", item_obj.get("rate", 1.0))))
        lr_mult_f = _finite_float(lr_mult)
        if lr_mult_f is None or lr_mult_f < 0 or lr_mult_f > 1e6:
            raise _err("invalid_request", f"groups[{idx}] lr multiplier must be finite in [0, 1e6]",
                       reason="invalid_config", field="groups", index=idx)
        matched: list[str] = []
        for sel in raw_sels:
            found = _selector_patterns(sel, groups, layers)
            if not found:
                raise _err("invalid_request", f"selector {sel!r} matched no model tensors", reason="unknown_selector",
                           selector=str(sel))
            matched.extend(found)
        matched = list(dict.fromkeys(matched))
        gname = str(item_obj.get("name") or f"group-{idx}")
        parsed_groups.append({"name": gname, "selectors": list(raw_sels), "trainable": trainable,
                              "lr_multiplier": float(lr_mult_f), "matched": matched})
        if not trainable:
            for can in matched:
                excluded.add(can)
                selected.pop(can, None)
            continue
        for can in matched:
            if can in excluded:
                continue
            if can not in selected:
                selected[can] = {"canonical": can, "group_name": gname, "lr_multiplier": float(lr_mult_f)}
    if isinstance(req.get("exclude"), list):
        for sel in req.get("exclude") or []:
            if not isinstance(sel, str):
                raise _err("invalid_request", "exclude entries must be selector strings", reason="invalid_config", field="exclude")
            for can in _selector_patterns(sel, groups, layers):
                excluded.add(can)
                selected.pop(can, None)
    if not selected:
        raise _err("invalid_request", "trainable selection is empty after excludes/frozen groups",
                   reason="no_trainable_groups")
    raw_rates = req.get("layer_rates")
    if raw_rates is None:
        raw_rates = req.get("layer_lr_multipliers")
    if raw_rates is None:
        raw_rates = req.get("lr_multipliers")
    if raw_rates is None:
        raw_rates = req.get("layer_lr")
    layer_rates = _parse_layer_rates(raw_rates, layers)
    details: list[dict[str, Any]] = []
    total_params = 0
    trainable_params = 0
    total_tensors = len(groups)
    for g in groups:
        can = str(g["canonical"])
        numel = int(g.get("numel") or 0)
        total_params += numel
        layer = int(g.get("layer", -1))
        lr_rate = _layer_rate_for(layer_rates, layer)
        is_trainable = can in selected
        if is_trainable:
            trainable_params += numel
        item = {
            "canonical": can,
            "aliases": [str(a) for a in g.get("aliases") or [can]],
            "shape": [int(x) for x in g.get("shape") or []],
            "numel": numel,
            "layer": layer,
            "kind": str(g.get("kind") or "other"),
            "shared": bool(g.get("shared")),
            "tied_shared": bool(g.get("tied_shared")),
            "shared_aliases": len(g.get("aliases") or [can]) > 1,
            "trainable": bool(is_trainable),
            "group_name": selected[can]["group_name"] if is_trainable else None,
            "lr_multiplier": float(selected[can]["lr_multiplier"]) if is_trainable else 0.0,
            "layer_rate": float(lr_rate),
            "effective_lr_multiplier": float(selected[can]["lr_multiplier"] * lr_rate) if is_trainable else 0.0,
        }
        details.append(item)
    targets = sorted(selected.keys())
    frozen = [str(g["canonical"]) for g in groups if str(g["canonical"]) not in selected]
    tied_included = [str(g["canonical"]) for g in groups if g.get("tied_shared") and str(g["canonical"]) in selected]
    return {
        "selectors": parsed_groups,
        "targets": targets,
        "groups": details,
        "layer_rates": layer_rates,
        "excluded": sorted(excluded),
        "tied_aliases_included": tied_included,
        "counts": {
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_tensors": len(targets),
            "total_tensors": int(total_tensors),
            "frozen_params": int(total_params - trainable_params),
            "frozen_tensors": len(frozen),
            "trainable_fraction": (float(trainable_params) / float(total_params)) if total_params else 0.0,
        },
        "frozen": frozen,
    }


# ------------------------------------------------------------------ LoRA config
def _parse_bool(v: Any, field: str) -> bool:
    if not isinstance(v, bool):
        raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_config", field=field)
    return bool(v)


def _lora_match_targets(model: Any, raw_targets: Any, raw_layers: Any, *, allow_default: bool = True) -> tuple[list[str], list[int] | None]:
    meta, groups, by_can = _canonical_groups(model)
    layers = int(getattr(model, "L", 0) or 0)
    if raw_layers is None:
        layer_list = None
    elif isinstance(raw_layers, list) and all(_is_int(x) for x in raw_layers):
        layer_list = sorted(set(int(x) for x in raw_layers))
        if any(x < 0 or x >= layers for x in layer_list):
            raise _err("invalid_request", f"layers must be within [0, {layers - 1}]", reason="invalid_layers",
                       field="layers")
        if not layer_list:
            raise _err("invalid_request", "layers must not be empty", reason="invalid_layers", field="layers")
    else:
        raise _err("invalid_request", "layers must be null or a list of layer indices", reason="invalid_layers",
                   field="layers")
    if raw_targets is None and allow_default:
        raw_targets = list(_PROJECTION_SUFFIXES)
    if isinstance(raw_targets, str):
        raw_targets = [x.strip() for x in re.split(r"[,\n]+", raw_targets) if x.strip()]
    if not isinstance(raw_targets, list) or not raw_targets or not all(isinstance(x, str) and x.strip() for x in raw_targets):
        raise _err("invalid_request", "targets must be a non-empty list of projection/tensor selectors",
                   reason="invalid_lora_targets", field="targets")
    targets: list[str] = []
    for sel in raw_targets:
        s = sel.strip()
        low = s.lower()
        if low in ("all", "*", "all_linear", "linear"):
            found = [str(g["canonical"]) for g in groups if _is_linear_group(g)]
        elif low in ("attention", "attn"):
            found = [str(g["canonical"]) for g in groups
                     if ".self_attn." in str(g.get("canonical"))
                     and any(str(g.get("canonical")).endswith(f".{p}.weight")
                             for p in ("q_proj", "k_proj", "v_proj", "o_proj"))]
        elif low in ("mlp", "ffn"):
            found = [str(g["canonical"]) for g in groups if g.get("kind") == "mlp" and _is_linear_group(g)]
        else:
            found = []
            # projection/token selector, exact tensor, or glob
            for g in groups:
                can = str(g["canonical"])
                names = [can] + [str(a) for a in g.get("aliases") or []]
                parts = can.split(".")
                matched = False
                if s in names:
                    matched = True
                elif any(ch in s for ch in "*?["):
                    matched = any(fnmatch.fnmatchcase(n, s) for n in names)
                elif low in [p.lower() for p in parts] or low in (can.lower(), can.lower().replace(".weight", "")):
                    matched = True
                elif any(can.endswith(f".{s}.weight") or can.endswith(f".{s}") for _ in (0,)):
                    matched = True
                if matched:
                    found.append(can)
            found = list(dict.fromkeys(found))
        if not found:
            raise _err("invalid_request", f"LoRA target selector {sel!r} matched no model tensors",
                       reason="unknown_lora_target", selector=str(sel))
        for can in found:
            g = by_can[can]
            if not _is_linear_group(g):
                raise _err("invalid_request",
                           f"LoRA target {can!r} is not a named linear projection weight",
                           reason="non_linear_target", tensor=can)
            if g.get("shared") or g.get("tied_shared") or len(g.get("aliases") or [can]) > 1:
                raise _err("shared_storage_unsupported",
                           f"LoRA target {can!r} uses tied/shared storage; adapter delta cannot be attached safely",
                           status=409, reason="shared_storage_unsupported", tensor=can,
                           aliases=list(g.get("aliases") or [can]))
            if layer_list is not None and int(g.get("layer", -1)) not in layer_list:
                continue
            if can not in targets:
                targets.append(can)
    if not targets:
        raise _err("invalid_request", "selected layers/targets contain no eligible linear projections",
                   reason="no_lora_targets")
    if len(targets) > MAX_ADAPTER_TARGETS:
        raise _err("invalid_request", f"LoRA target count exceeds limit {MAX_ADAPTER_TARGETS}",
                   reason="too_many_lora_targets")
    return targets, layer_list


def _is_linear_group(g: Mapping[str, Any]) -> bool:
    can = str(g.get("canonical") or "")
    if g.get("shape") and len(g.get("shape") or []) != 2:
        return False
    if not can.endswith(".weight"):
        return False
    base = can[len("transformer."):] if can.startswith("transformer.") else can
    if base == "lm_head.weight":
        return True
    parts = base.split(".")
    # model.layers.N.self_attn.q_proj.weight / mlp.gate_proj.weight
    if len(parts) >= 3 and parts[-2] in _PROJECTION_SUFFIXES:
        return True
    return any(base.endswith(f".{p}.weight") for p in _PROJECTION_SUFFIXES)


def parse_lora_config(model: Any, tok: Any, request: Any) -> dict[str, Any]:
    req = request if isinstance(request, Mapping) else {}
    cfg_src = req.get("config") if isinstance(req.get("config"), Mapping) else req
    # allow top-level fields when nested lora is passed as request["lora"]
    if isinstance(request, Mapping) and isinstance(request.get("lora"), Mapping):
        merged = dict(request)
        merged.update(copy.deepcopy(dict(request["lora"])))
        req = merged
        cfg_src = merged
    name_raw = req.get("name", cfg_src.get("name", "adapter"))
    name = _clean_name(name_raw, field="name", default="adapter")
    rank_raw = cfg_src.get("rank", cfg_src.get("lora_rank", req.get("rank", req.get("lora_rank", 4))))
    if not _is_int(rank_raw) or int(rank_raw) < 1 or int(rank_raw) > MAX_LORA_RANK:
        raise _err("invalid_request", f"LoRA rank must be an integer in [1, {MAX_LORA_RANK}]",
                   reason="invalid_rank", field="rank", value=rank_raw, max_rank=MAX_LORA_RANK)
    rank = int(rank_raw)
    raw_targets = cfg_src.get("targets", cfg_src.get("target_modules", cfg_src.get("target_projections", cfg_src.get("projections", req.get("targets")))))
    raw_layers = cfg_src.get("layers", req.get("layers"))
    targets, layers = _lora_match_targets(model, raw_targets, raw_layers)
    meta, groups, by_can = _canonical_groups(model)
    target_specs: list[dict[str, Any]] = []
    for can in targets:
        g = by_can[can]
        shape = [int(x) for x in g.get("shape") or []]
        if len(shape) != 2:
            raise _err("invalid_request", f"LoRA target {can!r} is not 2-D", reason="invalid_lora_target", tensor=can)
        out_features, in_features = int(shape[0]), int(shape[1])
        if int(rank) > min(out_features, in_features):
            raise _err("invalid_request",
                       f"LoRA rank {rank} exceeds min(out,in)={min(out_features, in_features)} for {can!r}",
                       reason="invalid_rank", field="rank", rank=int(rank), tensor=can,
                       shape=shape, max_rank=min(out_features, in_features))
        target_specs.append({
            "tensor": can, "canonical": can, "aliases": [str(a) for a in g.get("aliases") or [can]],
            "shape": shape, "out_features": out_features, "in_features": in_features,
            "rank": int(rank), "factor_shapes": {"A": [int(rank), in_features], "B": [out_features, int(rank)]},
            "layer": int(g.get("layer", -1)), "kind": str(g.get("kind") or "other"),
        })
    alpha_raw = cfg_src.get("alpha", cfg_src.get("lora_alpha", req.get("alpha", req.get("lora_alpha"))))
    scale_raw = cfg_src.get("scale", cfg_src.get("lora_scale", req.get("scale", req.get("lora_scale"))))
    if scale_raw is not None:
        scale = _finite_float(scale_raw)
        if scale is None or scale <= 0 or scale > 1e6:
            raise _err("invalid_request", "LoRA scale must be finite and in (0, 1e6]", reason="invalid_scale",
                       field="scale", value=scale_raw)
        alpha = _finite_float(alpha_raw) if alpha_raw is not None else None
    elif alpha_raw is not None:
        alpha = _finite_float(alpha_raw)
        if alpha is None or alpha <= 0 or alpha > 1e6:
            raise _err("invalid_request", "LoRA alpha must be finite and in (0, 1e6]", reason="invalid_scale",
                       field="alpha", value=alpha_raw)
        scale = float(alpha) / float(rank)
    else:
        alpha = None
        scale = 1.0
    dropout_raw = cfg_src.get("dropout", cfg_src.get("lora_dropout", req.get("dropout", req.get("lora_dropout", 0.0))))
    dropout = _finite_float(dropout_raw) if not isinstance(dropout_raw, bool) else None
    if dropout is None or dropout < 0.0 or dropout >= 1.0:
        raise _err("invalid_request", "LoRA dropout must be finite in [0, 1)", reason="invalid_dropout",
                   field="dropout", value=dropout_raw)
    init_raw = cfg_src.get("init", cfg_src.get("initialization", req.get("init", req.get("initialization", "zero"))))
    init_alias = {"zero": "zero", "zeros": "zero", "zero_init": "zero", "zero_initialized": "zero",
                  "normal": "normal", "random": "normal", "gaussian": "normal", "kaiming": "kaiming"}
    if not isinstance(init_raw, str) or init_raw.strip().lower() not in init_alias:
        raise _err("invalid_request", "LoRA init must be 'zero' (zero-initialized B) or 'normal'/'kaiming'",
                   reason="invalid_init", field="init", value=init_raw)
    init = init_alias[init_raw.strip().lower()]
    seed_raw = cfg_src.get("seed", req.get("seed", 42))
    if not _is_int(seed_raw) or int(seed_raw) < 0 or int(seed_raw) > (1 << 31) - 1:
        raise _err("invalid_request", "LoRA seed must be a non-negative 31-bit integer", reason="invalid_config",
                   field="seed", value=seed_raw)
    seed = int(seed_raw)
    factor_params = sum(int(rank) * (s["in_features"] + s["out_features"]) for s in target_specs)
    target_params = sum(int(s["shape"][0]) * int(s["shape"][1]) for s in target_specs)
    compat = _compat_report(model, tok)
    total_params = int(compat.get("total_params") or 0)
    return {
        "rank": int(rank), "alpha": float(alpha) if alpha is not None else None,
        "scale": float(scale),
        "scale_derivation": (f"alpha / rank = {alpha} / {rank}" if scale_raw is None and alpha is not None
                             else "explicit scale" if scale_raw is not None else "default scale 1.0"),
        "dropout": float(dropout), "init": init, "seed": int(seed),
        "targets": targets, "layers": layers, "target_specs": target_specs,
        "factor_params": int(factor_params), "target_params": int(target_params),
        "total_params": int(total_params),
        "trainable_fraction": (float(factor_params) / float(total_params)) if total_params else 0.0,
        "formula": "effective_delta = scale * (B @ dropout(A)); W_eff = W_base + effective_delta; init='zero' sets B=0 so delta is exactly zero",
    }


def init_lora_factors(cfg: Mapping[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
    rank = int(cfg["rank"])
    init = str(cfg["init"])
    seed = int(cfg.get("seed", 42))
    factors: dict[str, dict[str, torch.Tensor]] = {}
    for idx, spec in enumerate(cfg["target_specs"]):
        can = str(spec["tensor"])
        out_f, in_f = int(spec["out_features"]), int(spec["in_features"])
        g = torch.Generator().manual_seed((seed + idx * 1000003) & ((1 << 63) - 1))
        if init == "kaiming":
            std_a = math.sqrt(2.0 / max(1, in_f))
            A = torch.randn((rank, in_f), generator=g, dtype=torch.float32) * std_a
        else:
            A = torch.randn((rank, in_f), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(max(1, rank)))
        if init == "zero":
            B = torch.zeros((out_f, rank), dtype=torch.float32)
        elif init == "kaiming":
            B = torch.randn((out_f, rank), generator=g, dtype=torch.float32) * math.sqrt(2.0 / max(1, out_f)) * 0.01
        else:
            B = torch.randn((out_f, rank), generator=g, dtype=torch.float32) * (0.01 / math.sqrt(max(1, rank)))
        if not (bool(torch.isfinite(A).all().item()) and bool(torch.isfinite(B).all().item())):
            raise _err("invalid_config", "LoRA initialization produced non-finite factors", reason="invalid_init")
        factors[can] = {"A": A.contiguous(), "B": B.contiguous()}
    return factors


def _lora_delta(factors: Mapping[str, Any], can: str, scale: float, *, dropout: float = 0.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
    A = factors[can]["A"]
    B = factors[can]["B"]
    if dropout > 0.0:
        if generator is None:
            generator = torch.Generator().manual_seed(0)
        mask = (torch.rand(A.shape, generator=generator, dtype=torch.float32) >= float(dropout)).to(A.dtype)
        A_eff = A * mask / (1.0 - float(dropout))
    else:
        A_eff = A
    return float(scale) * (B.to(torch.float32) @ A_eff.to(torch.float32))


def _lora_delta_summary(cfg: Mapping[str, Any], factors: Mapping[str, Mapping[str, torch.Tensor]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    scale = float(cfg.get("scale", 1.0))
    for spec in cfg.get("target_specs") or []:
        can = str(spec["tensor"])
        pair = factors.get(can)
        if pair is None:
            continue
        delta = _lora_delta(factors, can, scale).detach().to(torch.float32)
        l2 = float(torch.linalg.vector_norm(delta.to(torch.float64)).item())
        max_abs = float(delta.abs().max().item()) if delta.numel() else 0.0
        mean_abs = float(delta.abs().mean().item()) if delta.numel() else 0.0
        nonzero = int((delta != 0).sum().item())
        r = int(cfg.get("rank", 0))
        try:
            eff_rank = int(torch.linalg.matrix_rank(delta).item()) if delta.numel() else 0
        except Exception:
            eff_rank = 0
        preview = delta[:MAX_DELTA_PREVIEW, :MAX_DELTA_PREVIEW].detach().cpu().tolist()
        out.append({
            "tensor": can, "shape": [int(x) for x in delta.shape],
            "rank": int(r), "rank_effective": int(eff_rank),
            "l2": l2, "max_abs": max_abs, "mean_abs": mean_abs,
            "nonzero": nonzero, "numel": int(delta.numel()),
            "all_zero": bool(nonzero == 0),
            "preview": preview, "preview_shape": [len(preview), len(preview[0]) if preview else 0],
            "factor_norms": {
                "A_l2": float(torch.linalg.vector_norm(pair["A"].to(torch.float64)).item()),
                "B_l2": float(torch.linalg.vector_norm(pair["B"].to(torch.float64)).item()),
                "A_max_abs": float(pair["A"].abs().max().item()) if pair["A"].numel() else 0.0,
                "B_max_abs": float(pair["B"].abs().max().item()) if pair["B"].numel() else 0.0,
            },
            "label": "derived effective delta = scale * (B @ A) without training dropout; preview is top-left cells",
        })
    return out


# --------------------------------------------------------------- runtime manager
class AdaptManager:
    """Volatile adaptation state bound to one workspace runtime's active base."""

    def __init__(self, ws: Any, store: AdapterStore):
        self.ws = ws
        self.store = store
        self.base_key: str | None = None
        self.base_meta: dict[str, Any] | None = None
        self.base_tensors: dict[str, torch.Tensor] = {}
        self.bind_runtime = None
        self.expected_live_fp: str | None = None
        self.model_signature: dict[str, Any] | None = None
        self.enabled: set[str] = set()
        self.adapters: dict[str, dict[str, Any]] = {}  # id -> {meta, factors}
        self.selective_delta: dict[str, torch.Tensor] = {}
        self.selective_spec: dict[str, Any] | None = None
        self.selective_updates: int = 0
        self.selective_moments: dict[str, dict[str, Any]] = {}
        self.lora_moments: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self.last_mask_summary: dict[str, Any] | None = None
        self.revision: int = 0

    def bump(self) -> int:
        self.revision += 1
        return self.revision

    def clear_active(self) -> None:
        self.enabled.clear()
        self.selective_delta.clear()
        self.selective_spec = None
        self.selective_moments.clear()
        self.lora_moments.clear()

    def bind_base(self, model: Any, tok: Any, compat: Mapping[str, Any], live_fp: str) -> None:
        sig = _model_signature(model, tok)
        base_identifier = {
            "fingerprint": live_fp,
            "config_digest": compat.get("config_digest"),
            "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
            "model_signature": sig,
        }
        base_key = self.store._allocate_base_id(base_identifier)
        meta = None
        full = None
        for candidate in self.store.list_base_metas():
            if (candidate.get("base_key") == base_key and candidate.get("fingerprint") == live_fp
                    and candidate.get("config_digest") == compat.get("config_digest")
                    and candidate.get("tokenizer_fingerprint") == compat.get("tokenizer_fingerprint")):
                try:
                    meta, full = self.store.load_base(base_key)
                    break
                except AdaptError:
                    meta = full = None
        if meta is None or full is None:
            full, canonical = _base_tensors_from_model(model)
            meta = {
                "base_key": base_key,
                "fingerprint": live_fp,
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "model_signature": sig,
                "model_id": getattr(model, "model_id", None),
                "family": compat.get("family"),
                "layers": compat.get("layers"),
                "hidden_size": compat.get("hidden_size"),
                "vocab_size": compat.get("vocab_size"),
                "alias_groups": [
                    {"canonical": str(g["canonical"]), "aliases": [str(a) for a in g["aliases"]],
                     "shape": [int(x) for x in g["shape"]]}
                    for g in _model_meta(model)["groups"]
                ],
                "total_params": compat.get("total_params"),
                "parameter_bytes": compat.get("parameter_bytes"),
            }
            saved = self.store.save_base(base_key, meta, canonical)
            meta = {k: v for k, v in saved.items() if k not in ("created",)}
            meta, full = self.store.load_base(base_key)
        self.base_key = base_key
        self.base_meta = copy.deepcopy(meta)
        self.base_tensors = full
        self.bind_runtime = self.ws.runtime if hasattr(self.ws, "runtime") else None
        self.expected_live_fp = live_fp
        self.model_signature = sig
        self.enabled = set()
        self.selective_delta = {}
        self.selective_spec = None
        self.selective_updates = 0
        self.selective_moments = {}
        self.lora_moments = {}
        self.history = []
        self.last_mask_summary = None
        self.revision = 0
        self.adapters = {}
        self._load_all_adapters()

    def _load_all_adapters(self) -> None:
        self.adapters = {}
        for aid in self.store.list_adapter_ids():
            try:
                meta, factors = self.store.load_adapter(aid)
            except AdaptError:
                continue
            self.adapters[aid] = {"meta": meta, "factors": factors}

    def reload_adapter(self, adapter_id: str) -> dict[str, Any]:
        aid = self.store.validate_adapter_id(adapter_id)
        meta, factors = self.store.load_adapter(aid)
        self.adapters[aid] = {"meta": meta, "factors": factors}
        return self.adapters[aid]

    def adapter_compat_reason(self, meta: Mapping[str, Any], model: Any, tok: Any) -> str | None:
        if self.base_key is None or not self.base_meta:
            return "base_not_bound"
        if meta.get("base_key") != self.base_key:
            return "base_key_mismatch"
        if meta.get("base_fingerprint") != self.base_meta.get("fingerprint"):
            return "base_fingerprint_mismatch"
        if meta.get("config_digest") != self.base_meta.get("config_digest"):
            return "config_mismatch"
        if meta.get("tokenizer_fingerprint") != self.base_meta.get("tokenizer_fingerprint"):
            return "tokenizer_mismatch"
        _, groups, by_can = _canonical_groups(model)
        for spec in meta.get("targets") or []:
            can = str(spec.get("tensor"))
            g = by_can.get(can)
            if g is None:
                return "target_missing"
            if [int(x) for x in g.get("shape") or []] != [int(x) for x in spec.get("shape") or []]:
                return "shape_mismatch"
        return None


def _manager(ws: Any) -> AdaptManager:
    mgr = getattr(ws, "adapt_manager", None)
    if mgr is None:
        mgr = AdaptManager(ws, AdapterStore(ws.workspace_dir))
        ws.adapt_manager = mgr
    return mgr


def _ensure_bound(ws: Any, model: Any, tok: Any) -> tuple[AdaptManager, dict[str, Any]]:
    compat = _require_compatible(model, tok)
    mgr = _manager(ws)
    live_fp = _fingerprint_w(model.W)
    rt = getattr(ws, "runtime", None)
    same_runtime = mgr.bind_runtime is rt and mgr.base_key is not None
    if same_runtime and mgr.expected_live_fp == live_fp:
        # Verify cache invalidation only if tokens/config still match.
        sig = _model_signature(model, tok)
        if mgr.model_signature == sig:
            return mgr, compat
    # Try to reuse a persisted base matching the current untouched live weights.
    base_identifier = {
        "fingerprint": live_fp,
        "config_digest": compat.get("config_digest"),
        "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
        "model_signature": _model_signature(model, tok),
    }
    base_key = mgr.store._allocate_base_id(base_identifier)
    for candidate in mgr.store.list_base_metas():
        if (candidate.get("base_key") == base_key and candidate.get("fingerprint") == live_fp
                and candidate.get("config_digest") == compat.get("config_digest")
                and candidate.get("tokenizer_fingerprint") == compat.get("tokenizer_fingerprint")):
            try:
                meta, full = mgr.store.load_base(base_key)
            except AdaptError:
                break
            mgr.base_key = base_key
            mgr.base_meta = copy.deepcopy(meta)
            mgr.base_tensors = full
            mgr.bind_runtime = rt
            mgr.expected_live_fp = live_fp
            mgr.model_signature = _model_signature(model, tok)
            mgr.enabled = set()
            mgr.selective_delta = {}
            mgr.selective_spec = None
            mgr.selective_updates = 0
            mgr.selective_moments = {}
            mgr.lora_moments = {}
            mgr.history = []
            mgr.last_mask_summary = None
            mgr.revision = 0
            mgr.adapters = {}
            mgr._load_all_adapters()
            return mgr, compat
    mgr.bind_base(model, tok, compat, live_fp)
    return mgr, compat


def _base_canonical(mgr: AdaptManager, canonical: str) -> torch.Tensor:
    t = mgr.base_tensors.get(canonical)
    if t is None:
        raise _err("corrupt_adapt_data", f"base snapshot has no tensor {canonical!r}", status=409,
                   reason="missing_base_tensor", tensor=canonical)
    return t


def _adapter_deltas_for(adapter_rec: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    meta = adapter_rec.get("meta") or {}
    cfg = meta.get("config") or {}
    scale = float(cfg.get("scale", 1.0))
    factors = adapter_rec.get("factors") or {}
    return {can: _lora_delta(factors, can, scale).detach().to(torch.float32)
            for can in (factors or {})}


def _lora_contribution(mgr: AdaptManager, canonical: str, *, exclude_adapter: str | None = None) -> torch.Tensor | None:
    total = None
    for aid in sorted(mgr.enabled):
        if exclude_adapter is not None and aid == exclude_adapter:
            continue
        rec = mgr.adapters.get(aid)
        if rec is None:
            continue
        meta = rec.get("meta") or {}
        if mgr.adapter_compat_reason(meta, mgr._model if hasattr(mgr, "_model") else None, None) not in (None,):
            # compatibility with tokenizer/model is checked at enable/create; here only shape matters
            pass
        factors = rec.get("factors") or {}
        if canonical not in factors:
            continue
        cfg = meta.get("config") or {}
        d = _lora_delta(factors, canonical, float(cfg.get("scale", 1.0))).to(torch.float32)
        total = d if total is None else (total + d)
    return total


def _desired_values(mgr: AdaptManager, canonical: str, *, include_adapters: bool = True,
                    adapter_override: Mapping[str, Any] | None = None,
                    exclude_adapter: str | None = None) -> torch.Tensor:
    val = _base_canonical(mgr, canonical).detach().to(torch.float32).clone()
    sel = mgr.selective_delta.get(canonical)
    if sel is not None:
        val = val + sel.detach().to(torch.float32)
    if include_adapters:
        for aid in sorted(mgr.enabled):
            if exclude_adapter is not None and aid == exclude_adapter:
                continue
            rec = mgr.adapters.get(aid)
            if rec is None:
                continue
            factors = rec.get("factors") or {}
            if canonical not in factors:
                continue
            cfg = (rec.get("meta") or {}).get("config") or {}
            val = val + _lora_delta(factors, canonical, float(cfg.get("scale", 1.0))).detach().to(torch.float32)
    if adapter_override is not None:
        factors = adapter_override.get("factors") or {}
        cfg = adapter_override.get("config") or {}
        if canonical in factors:
            val = val + _lora_delta(factors, canonical, float(cfg.get("scale", 1.0))).detach().to(torch.float32)
    return val


def _assign_group(model: Any, group: Mapping[str, Any], tensor: torch.Tensor) -> None:
    new = tensor.detach().to(device=model.W[str(group["canonical"])].device, dtype=model.W[str(group["canonical"])].dtype).contiguous().clone()
    for alias in group.get("aliases") or [group["canonical"]]:
        model.W[str(alias)] = new


def _sync_modified(model: Any, group: Mapping[str, Any]) -> None:
    modified = getattr(model, "modified", None)
    if not isinstance(modified, set):
        return
    can = str(group["canonical"])
    cur = model.W[can].detach().to(torch.float32)
    orig = getattr(model, "original", {}).get(can)
    eq = bool(orig is not None and torch.equal(cur, orig.detach().to(torch.float32)))
    for alias in group.get("aliases") or [can]:
        if eq:
            modified.discard(str(alias))
        else:
            modified.add(str(alias))


def _recompose_live(mgr: AdaptManager, model: Any, session: Any, *, override_adapters: Mapping[str, Any] | None = None,
                    only: Sequence[str] | None = None) -> dict[str, Any]:
    """Recompute live model weights as base + selective delta + enabled LoRA deltas."""
    _, groups, by_can = _canonical_groups(model)
    affected = set(mgr.selective_delta.keys()) | set(mgr.selective_spec.get("targets", []) if isinstance(mgr.selective_spec, Mapping) else [])
    for aid in set(mgr.enabled) | (set(override_adapters.keys()) if isinstance(override_adapters, Mapping) else set()):
        rec = mgr.adapters.get(aid) if not (isinstance(override_adapters, Mapping) and aid in override_adapters) else override_adapters[aid]
        if rec is None:
            continue
        affected |= set((rec.get("factors") or {}).keys())
    if override_adapters and isinstance(override_adapters, Mapping):
        for rec in override_adapters.values():
            affected |= set((rec.get("factors") or {}).keys())
    if only is not None:
        affected &= set(only)
    # Also restore groups that are currently different from their desired value.
    changed: list[str] = []
    for g in groups:
        can = str(g["canonical"])
        if can not in affected:
            continue
        desired = _desired_values(mgr, can, include_adapters=override_adapters is None,
                                  adapter_override=None)
        if isinstance(override_adapters, Mapping):
            desired = _base_canonical(mgr, can).detach().to(torch.float32).clone()
            sel = mgr.selective_delta.get(can)
            if sel is not None:
                desired = desired + sel.detach().to(torch.float32)
            for aid in sorted(mgr.enabled):
                rec = mgr.adapters.get(aid)
                if rec is None:
                    continue
                factors = rec.get("factors") or {}
                if can in factors:
                    cfg = (rec.get("meta") or {}).get("config") or {}
                    desired = desired + _lora_delta(factors, can, float(cfg.get("scale", 1.0))).detach().to(torch.float32)
            for aid in sorted(override_adapters.keys()):
                rec = override_adapters.get(aid)
                if rec is None:
                    continue
                factors = rec.get("factors") or {}
                if can in factors:
                    cfg = (rec.get("meta") or {}).get("config") or {}
                    desired = desired + _lora_delta(factors, can, float(cfg.get("scale", 1.0))).detach().to(torch.float32)
        cur = model.W[can]
        if not torch.equal(cur.detach().to(torch.float32), desired.detach().to(torch.float32)):
            _assign_group(model, g, desired)
            _sync_modified(model, g)
            changed.append(can)
        elif any(model.W[str(a)] is not model.W[can] for a in (g.get("aliases") or [can])):
            # Keep shared-storage aliases linked even when value equality already holds.
            new = cur.detach().clone()
            _assign_group(model, g, new)
            _sync_modified(model, g)
            changed.append(can)
    if changed:
        if session is not None and hasattr(session, "weights_changed"):
            session.weights_changed()
        else:
            model.version = int(getattr(model, "version", 0) or 0) + 1
    mgr.expected_live_fp = _fingerprint_w(model.W)
    return {"changed_tensors": changed, "effective_fingerprint": mgr.expected_live_fp,
            "base_fingerprint": (mgr.base_meta or {}).get("fingerprint")}


def _restore_live_base(mgr: AdaptManager, model: Any, session: Any) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    changed: list[str] = []
    for g in groups:
        can = str(g["canonical"])
        desired = _base_canonical(mgr, can).detach().to(torch.float32)
        cur = model.W[can]
        if not torch.equal(cur.detach().to(torch.float32), desired):
            _assign_group(model, g, desired)
            changed.append(can)
        # Ensure aliases share the canonical object even if values matched.
        if any(model.W[str(a)] is not model.W[can] for a in (g.get("aliases") or [can])):
            _assign_group(model, g, desired)
            if can not in changed:
                changed.append(can)
        _sync_modified(model, g)
    if changed and session is not None and hasattr(session, "weights_changed"):
        session.weights_changed()
    mgr.expected_live_fp = _fingerprint_w(model.W)
    return {"changed_tensors": changed, "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
            "live_fingerprint": mgr.expected_live_fp,
            "base_exact": _fingerprint_w(model.W) == (mgr.base_meta or {}).get("fingerprint")}


def _update_modified_all(model: Any) -> None:
    for g in _model_meta(model)["groups"]:
        _sync_modified(model, g)


def _logits_for(model: Any, tok: Any, text: str) -> torch.Tensor:
    if not isinstance(text, str) or not text:
        raise _err("invalid_request", "probe text must be a non-empty string", reason="invalid_probe_text")
    ids = [int(x) for x in tok.encode(text)]
    if not ids:
        raise _err("invalid_request", "probe text encoded to no tokens", reason="invalid_probe_text")
    V = int(getattr(model, "V", 0) or 0)
    if any(i < 0 or i >= V for i in ids):
        raise _err("tokenizer_model_mismatch", "probe text tokens are outside the model vocabulary",
                   status=409, reason="token_out_of_vocab")
    limit = getattr(model, "effective_position_limit", None) or getattr(model, "position_context_limit", None)
    if isinstance(limit, int) and limit > 1:
        ids = ids[:limit]
    ids_t = torch.tensor([ids], dtype=torch.long)
    pos_t = torch.arange(len(ids), dtype=torch.float32)
    with torch.no_grad():
        out = model.forward(ids_t, pos_t, logits="all")
    return out.logits[0].detach().to("cpu", torch.float32)


def _shadow_from_w(model: Any, W: Mapping[str, torch.Tensor], groups: Sequence[Mapping[str, Any]] | None = None) -> Any:
    shadow = copy.copy(model)
    shadow.cfg = copy.deepcopy(model.cfg) if isinstance(getattr(model, "cfg", None), Mapping) else getattr(model, "cfg", {})
    shadow.knobs = copy.deepcopy(dict(getattr(model, "knobs", {}) or {}))
    shadow.modified = set()
    shadow.version = int(getattr(model, "version", 0) or 0)
    shadow.W = _clone_w_groups(W, groups or _model_meta(model)["groups"])
    return shadow


def _compare_logits(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"available": False, "reason": "shape_mismatch", "shape_a": list(a.shape), "shape_b": list(b.shape)}
    d = (a.to(torch.float64) - b.to(torch.float64))
    max_abs = float(d.abs().max().item()) if d.numel() else 0.0
    mean_abs = float(d.abs().mean().item()) if d.numel() else 0.0
    base_norm = float(torch.linalg.vector_norm(b.to(torch.float64)).item())
    rel = float(torch.linalg.vector_norm(d).item() / max(base_norm, 1e-30))
    changed = int((a != b).sum().item()) if a.numel() else 0
    exact = bool(torch.equal(a, b))
    return {
        "available": True, "exact_equal": exact, "max_abs_diff": max_abs, "mean_abs_diff": mean_abs,
        "relative_l2": rel, "changed_values": changed, "numel": int(a.numel()),
        "shape": list(a.shape),
        "label": "derived comparison of float32 logits from authoritative forward passes",
    }


def _base_parity_logits(mgr: AdaptManager, model: Any, tok: Any, text: str) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    base_shadow = _shadow_from_w(model, mgr.base_tensors, groups)
    base_lg = _logits_for(base_shadow, tok, text)
    live_lg = _logits_for(model, tok, text)
    comp = _compare_logits(live_lg, base_lg)
    return {"probe_text": text, "base_vs_live": comp,
            "exact_equal": bool(comp.get("exact_equal")),
            "label": "zero-initialized delta live logits compared with immutable base snapshot logits"}


def _adapter_summary(mgr: AdaptManager, model: Any, tok: Any, rec: Mapping[str, Any], *,
                     include_delta: bool = True) -> dict[str, Any]:
    meta = copy.deepcopy(dict(rec.get("meta") or {}))
    factors = rec.get("factors") or {}
    aid = str(meta.get("adapter_id"))
    cfg = meta.get("config") or {}
    reason = mgr.adapter_compat_reason(meta, model, tok)
    factor_bytes = sum(int(t.numel() * t.element_size()) for pair in factors.values() for t in pair.values())
    memory = {
        "factor_bytes": int(factor_bytes),
        "factor_params": int(sum(int(t.numel()) for pair in factors.values() for t in pair.values())),
        "optimizer_state_bytes_adamw": int(factor_bytes * 2),
        "gradient_buffer_bytes": int(factor_bytes),
        "estimated_training_bytes": int(factor_bytes * 4),
        "label": "derived memory estimate; factors + two moments + one gradient buffer",
    }
    out = {
        "adapter_id": aid,
        "name": meta.get("name"),
        "kind": "lora",
        "compatible": reason is None,
        "compatible_reason": reason,
        "enabled": bool(aid in mgr.enabled and reason is None),
        "base_key": meta.get("base_key"),
        "base_fingerprint": meta.get("base_fingerprint"),
        "revision": int(meta.get("revision", 0)),
        "step_count": int(meta.get("step_count", 0)),
        "created_at": meta.get("created_at"),
        "updated_at": meta.get("updated_at"),
        "config": copy.deepcopy(cfg),
        "rank": int(cfg.get("rank", 0)),
        "alpha": cfg.get("alpha"),
        "scale": float(cfg.get("scale", 1.0)),
        "scale_derivation": cfg.get("scale_derivation"),
        "dropout": float(cfg.get("dropout", 0.0)),
        "init": cfg.get("init"),
        "targets": copy.deepcopy(meta.get("targets") or []),
        "factor_params": int(cfg.get("factor_params") or memory["factor_params"]),
        "target_params": int(cfg.get("target_params") or 0),
        "total_params": int(cfg.get("total_params") or 0),
        "trainable_fraction": float(cfg.get("trainable_fraction") or 0.0),
        "memory": memory,
        "training": copy.deepcopy(meta.get("training") or {}),
        "export_url": f"/api/adapt/adapters/{aid}/export",
        "labels": {
            "factors": "low-rank factors A [rank,in] and B [out,rank] are authoritative Python/PyTorch tensors persisted as safe float32 safetensors",
            "effective_delta": "delta = scale * B @ A (inference, no dropout); summaries/previews derived from this matrix",
            "training": "step_count/loss history came from real optimizer updates on this workspace's base snapshot",
        },
    }
    if include_delta:
        out["effective_deltas"] = _lora_delta_summary(cfg, factors)
    return out


def _adapter_delta_window(mgr: AdaptManager, model: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    aid = mgr.store.validate_adapter_id(body.get("adapter_id"))
    rec = mgr.adapters.get(aid)
    if rec is None:
        try:
            rec = mgr.reload_adapter(aid)
        except AdaptError:
            raise
    meta = rec.get("meta") or {}
    cfg = meta.get("config") or {}
    target = body.get("target")
    specs = [s for s in cfg.get("target_specs") or [] if target is None or s.get("tensor") == target]
    if target is None and specs:
        specs = specs[:1]
    if not specs:
        raise _err("invalid_request", "target is not part of this adapter", reason="unknown_adapter_target",
                   target=target)
    spec = specs[0]
    can = str(spec["tensor"])
    factors = rec.get("factors") or {}
    if can not in factors:
        raise _err("corrupt_adapt_data", "adapter factor target is missing", status=409, reason="missing_factor")
    delta = _lora_delta(factors, can, float(cfg.get("scale", 1.0))).detach()
    rows, cols = int(delta.shape[0]), int(delta.shape[1])
    r0 = body.get("row_start", 0); c0 = body.get("col_start", 0)
    if not _is_int(r0) or not _is_int(c0) or r0 < 0 or c0 < 0:
        raise _err("invalid_request", "row_start/col_start must be non-negative integers", reason="invalid_window")
    size = body.get("max_cells", MAX_DELTA_PREVIEW)
    if not _is_int(size) or size < 1 or size > 64:
        raise _err("invalid_request", "max_cells must be an integer in [1, 64]", reason="invalid_window")
    if r0 >= rows or c0 >= cols:
        raise _err("invalid_request", "window start is outside the effective delta matrix", reason="invalid_window")
    r1 = min(rows, int(r0) + int(size)); c1 = min(cols, int(c0) + int(size))
    win = delta[int(r0):r1, int(c0):c1].cpu()
    reason = mgr.adapter_compat_reason(meta, model, None) if model is not None else None
    return {
        "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
        "adapter_id": aid, "target": can, "shape": [rows, cols],
        "window": {"row_start": int(r0), "col_start": int(c0), "row_end": int(r1), "col_end": int(c1),
                   "shape": [int(r1 - r0), int(c1 - c0)],
                   "values": win.tolist(), "max_cells": int(size)},
        "rank": int(cfg.get("rank", 0)), "scale": float(cfg.get("scale", 1.0)),
        "dropout": float(cfg.get("dropout", 0.0)), "init": cfg.get("init"),
        "effective_delta": {
            "l2": float(torch.linalg.vector_norm(delta.to(torch.float64)).item()),
            "max_abs": float(delta.abs().max().item()) if delta.numel() else 0.0,
            "nonzero": int((delta != 0).sum().item()),
            "all_zero": bool((delta == 0).all().item()),
        },
        "compatible": reason is None, "compatible_reason": reason,
        "labels": {"matrix": "window of authoritative effective delta scale * B @ A; flattened row-major values are float32"},
    }


def create_adapter(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    ws_runtime = ws.runtime
    model = getattr(ws_runtime, "model", None)
    tok = getattr(ws_runtime, "tok", None)
    if getattr(ws_runtime, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model and tokenizer first", status=409, reason="model_unloaded")
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        req = body if isinstance(body, Mapping) else {}
        cfg = parse_lora_config(model, tok, req)
        name = _clean_name(req.get("name", "adapter"), field="name", default="adapter")
        # unique name among adapters for this base
        for rec in mgr.adapters.values():
            m = rec.get("meta") or {}
            if m.get("base_key") == mgr.base_key and str(m.get("name", "")).lower() == name.lower():
                raise _err("conflict", f"an adapter named {name!r} already exists for this base model",
                           status=409, reason="duplicate_adapter_name", name=name)
        if len(mgr.store.list_adapter_ids()) >= MAX_ADAPTERS:
            raise _err("quota_exceeded", f"adapter limit {MAX_ADAPTERS} reached", status=429, reason="adapter_quota_exceeded")
        factors = init_lora_factors(cfg)
        aid = mgr.store._allocate_adapter_id()
        first_target = cfg["target_specs"][0]
        out_f, in_f = int(first_target["out_features"]), int(first_target["in_features"])
        target_names = [s["tensor"] for s in cfg["target_specs"]]
        meta = {
            "adapter_id": aid, "name": name, "kind": "lora",
            "base_key": mgr.base_key,
            "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
            "config_digest": compat.get("config_digest"),
            "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
            "model_signature": copy.deepcopy(mgr.model_signature),
            "config": copy.deepcopy(cfg),
            "targets": copy.deepcopy(cfg["target_specs"]),
            "target_tensors": target_names,
            "target_shapes": {s["tensor"]: list(s["shape"]) for s in cfg["target_specs"]},
            "created_at": time.time(), "updated_at": time.time(),
            "revision": 0, "step_count": 0,
            "training": {"updates": 0, "last_loss": None, "last_grad_norm": None,
                         "history": [], "label": "numeric training summary only; no private text"},
            "labels": copy.deepcopy(LABELS),
        }
        stored = mgr.store.save_adapter(meta, factors)
        mgr.adapters[aid] = {"meta": stored, "factors": factors}
        probe_text = req.get("probe_text") if isinstance(req.get("probe_text"), str) and req.get("probe_text") else "The capital of France is Paris."
        # Compare the current live logits with the same live weights plus this adapter's delta.
        _, groups, _ = _canonical_groups(model)
        scale = float(cfg.get("scale", 1.0))
        w_zero = {}
        for g in groups:
            can = str(g["canonical"])
            val = model.W[can].detach().to(torch.float32).clone()
            if can in factors:
                val = val + _lora_delta(factors, can, scale).detach().to(torch.float32)
            for alias in g.get("aliases") or [can]:
                w_zero[str(alias)] = val
        zero_shadow = _shadow_from_w(model, w_zero, groups)
        live_lg = _logits_for(model, tok, probe_text)
        zero_lg = _logits_for(zero_shadow, tok, probe_text)
        delta_cmp = _compare_logits(zero_lg, live_lg)
        deltas = _lora_delta_summary(cfg, factors)
        all_zero = all(bool(d.get("all_zero")) for d in deltas) if deltas else False
        parity = {"available": True, "probe_text": probe_text,
                  "zero_delta_vs_live": delta_cmp,
                  "exact_equal": bool(delta_cmp.get("exact_equal")),
                  "zero_initialized_delta": bool(all_zero),
                  "delta_l2_max": max((float(d.get("l2") or 0.0) for d in deltas), default=0.0),
                  "note": "zero-initialized B factor makes effective delta exactly zero, so logits with the adapter equal base logits"}
        mgr.bump()
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "created": True,
            "adapter": _adapter_summary(mgr, model, tok, mgr.adapters[aid]),
            "parity": parity,
            "counts": {
                "trainable_params": int(cfg["factor_params"]),
                "total_params": int(cfg["total_params"]), "target_base_params": int(cfg["target_params"]),
                "trainable_tensors": len(cfg["targets"]), "total_tensors": int(compat["total_tensors"]),
                "trainable_fraction": float(cfg["trainable_fraction"]),
            },
            "memory": _adapter_summary(mgr, model, tok, mgr.adapters[aid])["memory"],
            "state": state_payload(ws),
        }


def enable_adapter(ws: Any, body: Mapping[str, Any], *, enabled: bool) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    aid_raw = body.get("adapter_id") if isinstance(body, Mapping) else None
    aid = AdapterStore.validate_adapter_id(aid_raw) if aid_raw is not None else None
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        if aid is None:
            raise _err("invalid_request", "adapter_id is required", reason="missing_field", field="adapter_id")
        if aid not in mgr.adapters:
            try:
                mgr.reload_adapter(aid)
            except AdaptError:
                raise _err("not_found", f"adapter {aid!r} was not found", status=404, reason="unknown_adapter", adapter_id=aid)
        rec = mgr.adapters[aid]
        meta = rec["meta"]
        problem = mgr.adapter_compat_reason(meta, model, tok)
        if problem is not None:
            raise _err("incompatible_model",
                       f"adapter {aid!r} is incompatible with the active base ({problem})",
                       status=409, reason=problem, adapter_id=aid, adapter_base_key=meta.get("base_key"),
                       active_base_key=mgr.base_key)
        probe_text = body.get("probe_text") if isinstance(body.get("probe_text"), str) and body.get("probe_text") else "The capital of France is Paris."
        before_lg = _logits_for(model, tok, probe_text)
        before_fp = _fingerprint_w(model.W)
        if enabled:
            mgr.enabled.add(aid)
        else:
            mgr.enabled.discard(aid)
        changed = _recompute(lws := mgr, model, rt.S if hasattr(rt, "S") else None)
        after_lg = _logits_for(model, tok, probe_text)
        base_lg = _logits_for(_shadow_from_w(model, mgr.base_tensors, _model_meta(model)["groups"]), tok, probe_text)
        parity = _compare_logits(after_lg, base_lg)
        cfg = meta.get("config") or {}
        zero_delta = all(bool(d.get("all_zero")) for d in _lora_delta_summary(cfg, rec.get("factors") or {}))
        mgr.bump()
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "action": "enable" if enabled else "disable",
            "adapter_id": aid, "enabled": bool(enabled and aid in mgr.enabled),
            "recompose": changed,
            "parity": {
                "probe_text": probe_text,
                "live_vs_base": parity,
                "exact_equal": bool(parity.get("exact_equal")),
                "zero_initialized_delta": bool(zero_delta),
                "changed_logits": not bool(parity.get("exact_equal")),
                "label": "after toggling adapter, live logits compared to immutable base snapshot logits",
            },
            "live_fingerprint_unchanged": bool(before_fp == _fingerprint_w(model.W)),
            "state": state_payload(ws),
        }


def _recompute(mgr: AdaptManager, model: Any, session: Any) -> dict[str, Any]:
    return _recompute_live_impl(mgr, model, session)


def _recompute_live_impl(mgr: AdaptManager, model: Any, session: Any) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    affected: set[str] = set()
    for g in groups:
        can = str(g["canonical"])
        desired = _desired_values(mgr, can)
        cur = model.W[can]
        if not torch.equal(cur.detach().to(torch.float32), desired.detach().to(torch.float32)):
            _assign_group(model, g, desired)
            _sync_modified(model, g)
            affected.add(can)
        elif any(model.W[str(a)] is not model.W[can] for a in (g.get("aliases") or [can])):
            _assign_group(model, g, desired)
            _sync_modified(model, g)
            affected.add(can)
    if affected:
        if session is not None and hasattr(session, "weights_changed"):
            session.weights_changed()
        else:
            model.version = int(getattr(model, "version", 0) or 0) + 1
    mgr.expected_live_fp = _fingerprint_w(model.W)
    return {"changed_tensors": sorted(affected), "effective_fingerprint": mgr.expected_live_fp,
            "base_fingerprint": (mgr.base_meta or {}).get("fingerprint")}


def delete_adapter(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    aid = AdapterStore.validate_adapter_id(body.get("adapter_id") if isinstance(body, Mapping) else None)
    with ws.model_lock:
        mgr, _ = _ensure_bound(ws, model, tok)
        if aid not in mgr.adapters:
            try:
                mgr.reload_adapter(aid)
            except AdaptError:
                raise _err("not_found", f"adapter {aid!r} was not found", status=404, reason="unknown_adapter", adapter_id=aid)
        was_enabled = aid in mgr.enabled
        mgr.enabled.discard(aid)
        mgr.store.delete_adapter(aid)
        mgr.adapters.pop(aid, None)
        recompose = _recompute(mgr, model, rt.S if hasattr(rt, "S") else None)
        mgr.bump()
        return {"ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
                "deleted": True, "adapter_id": aid, "was_enabled": was_enabled,
                "recompose": recompose, "state": state_payload(ws)}


def reload_adapter(ws: Any, body: Mapping[str, Any], adapter_id: str | None = None) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    aid_raw = adapter_id if adapter_id is not None else (body.get("adapter_id") if isinstance(body, Mapping) else None)
    aid = AdapterStore.validate_adapter_id(aid_raw)
    with ws.model_lock:
        mgr, _ = _ensure_bound(ws, model, tok)
        rec = mgr.reload_adapter(aid)
        problem = mgr.adapter_compat_reason(rec["meta"], model, tok)
        if problem is not None:
            mgr.adapters.pop(aid, None)
            raise _err("incompatible_model", f"adapter {aid!r} failed reload compatibility ({problem})",
                       status=409, reason=problem, adapter_id=aid)
        recompose = _recompute(mgr, model, rt.S if hasattr(rt, "S") else None) if aid in mgr.enabled else {
            "changed_tensors": [], "effective_fingerprint": mgr.expected_live_fp,
            "base_fingerprint": (mgr.base_meta or {}).get("fingerprint")}
        mgr.bump()
        return {"ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
                "reloaded": True, "adapter_id": aid,
                "adapter": _adapter_summary(mgr, model, tok, rec),
                "recompose": recompose, "state": state_payload(ws)}


def restore_base(ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        mgr, _ = _ensure_bound(ws, model, tok)
        disabled = sorted(mgr.enabled)
        mgr.enabled.clear()
        mgr.selective_delta.clear()
        mgr.selective_spec = None
        mgr.selective_updates = 0
        mgr.selective_moments.clear()
        mgr.lora_moments.clear()
        base_hash_before = _tensor_map_digest({can: _base_canonical(mgr, can) for can in _canonical_groups(model)[2]})
        res = _restore_live_base(mgr, model, rt.S if hasattr(rt, "S") else None)
        base_hash_after = _tensor_map_digest({can: _base_canonical(mgr, can) for can in _canonical_groups(model)[2]})
        mgr.history.append({
            "kind": "restore_base", "at": time.time(), "base_key": mgr.base_key,
            "disabled_adapters": disabled, "model_version": int(getattr(model, "version", 0) or 0),
        })
        if len(mgr.history) > MAX_HISTORY:
            mgr.history = mgr.history[-MAX_HISTORY:]
        mgr.bump()
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "restored": bool(res["base_exact"]), "disabled_adapter_ids": disabled,
            "base_exact": bool(res["base_exact"]),
            "base_snapshot_unchanged": bool(base_hash_before == base_hash_after),
            "base_fingerprint": res["base_fingerprint"],
            "live_fingerprint": res["live_fingerprint"],
            "recompose": res,
            "state": state_payload(ws),
        }


def _tensor_map_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        h.update(str(k).encode("utf-8"))
        h.update(bytes.fromhex(_tensor_sha256(tensors[k])))
    return "sha256:" + h.hexdigest()


# ------------------------------------------------------------------ label masks
def _parse_mask_edits(raw: Any) -> list[tuple[int, int, Any]]:
    out: list[tuple[int, int, Any]] = []
    if raw is None:
        return out
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            parts = str(k).replace(",", ":").split(":")
            if len(parts) != 2 or not all(p.strip().lstrip("-").isdigit() for p in parts):
                raise _err("invalid_request", "mask_edits object keys must be 'example:position'",
                           reason="invalid_mask_edits", key=str(k))
            out.append((int(parts[0]), int(parts[1]), v))
    elif isinstance(raw, list):
        if len(raw) > MAX_MASK_EDITS:
            raise _err("invalid_request", f"mask_edits is bounded to {MAX_MASK_EDITS} entries",
                       reason="invalid_mask_edits")
        for i, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise _err("invalid_request", f"mask_edits[{i}] must be an object", reason="invalid_mask_edits", index=i)
            ex = item.get("example", item.get("example_index"))
            pos = item.get("position", item.get("pos"))
            if not _is_int(ex) or not _is_int(pos):
                raise _err("invalid_request", f"mask_edits[{i}] requires integer example and position",
                           reason="invalid_mask_edits", index=i)
            if "value" in item or "label" in item:
                val = item.get("value", item.get("label"))
            elif "included" in item:
                if not isinstance(item.get("included"), bool):
                    raise _err("invalid_request", f"mask_edits[{i}].included must be a boolean",
                               reason="invalid_mask_edits", index=i)
                val = "__include__" if item.get("included") else BATCHMOD.IGNORE_INDEX
            else:
                raise _err("invalid_request", f"mask_edits[{i}] needs included or value/label",
                           reason="invalid_mask_edits", index=i)
            out.append((int(ex), int(pos), val))
    else:
        raise _err("invalid_request", "mask_edits must be an object map or list", reason="invalid_mask_edits")
    return out


def _example_chat_positions(ex: Mapping[str, Any], L: int) -> set[int]:
    positions: set[int] = set()
    for seg in ex.get("segments") or []:
        if not isinstance(seg, Mapping):
            continue
        if seg.get("is_chat"):
            try:
                s = max(0, int(seg.get("position_start", 0)))
                e = min(int(L), int(seg.get("position_end", 0)))
            except Exception:
                continue
            positions.update(range(s, e))
    return positions


def _mask_analysis(preview: Mapping[str, Any], model: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    examples = list(preview.get("examples") or [])
    input_ids = list(preview.get("input_ids") or [])
    labels0 = [list(r) for r in (preview.get("labels") or [])]
    mask0 = [list(r) for r in (preview.get("loss_mask") or [])]
    B = len(input_ids)
    L = len(input_ids[0]) if B else 0
    if B == 0 or L == 0:
        raise _err("empty_batch", "batch preview has no examples to mask", status=409, reason="empty_batch")
    mode_raw = body.get("mask_mode", body.get("chat_loss"))
    plan_mode = ((preview.get("config") or {}).get("chat_loss") if isinstance(preview.get("config"), Mapping) else None)
    if mode_raw is None:
        mode = "plan"
    elif str(mode_raw) in ("assistant", "assistant_only", "chat_assistant"):
        mode = "assistant"
    elif str(mode_raw) in ("all", "full"):
        mode = "all"
    elif str(mode_raw) in ("plan", "batch", "default"):
        mode = "plan"
    else:
        raise _err("invalid_request", "mask_mode must be plan, assistant or all", reason="invalid_mask_mode",
                   field="mask_mode", value=mode_raw)
    V = int(getattr(model, "V", 0) or 0) if model is not None else 0
    eff_labels = [list(r) for r in labels0]
    # baseline mode overlay
    baseline_edits: dict[tuple[int, int], int] = {}
    for e in range(B):
        ex = examples[e] if e < len(examples) else {}
        shifted = ex.get("shifted_target_ids") or [None] * L
        roles = ex.get("roles") or ["padding"] * L
        target_roles = ex.get("target_roles") or [None] * L
        chat_pos = _example_chat_positions(ex, L)
        for p in range(L):
            tid = shifted[p] if p < len(shifted) else None
            if mode == "all":
                new = int(tid) if tid is not None and int(tid) >= 0 else BATCHMOD.IGNORE_INDEX
            elif mode == "assistant":
                if tid is None or int(tid) < 0:
                    new = BATCHMOD.IGNORE_INDEX
                else:
                    p1 = p + 1
                    is_chat_seg = p1 in chat_pos
                    role = str(target_roles[p] or (roles[p1] if p1 < L else "") or "")
                    new = int(tid) if (not is_chat_seg or role == "assistant") else BATCHMOD.IGNORE_INDEX
            else:
                new = int(labels0[e][p])
            if int(new) != int(labels0[e][p]):
                baseline_edits[(e, p)] = int(new)
            eff_labels[e][p] = int(new)
    edits_map: dict[tuple[int, int], int] = dict(baseline_edits)
    user_edits: list[dict[str, Any]] = []
    raw_user = body.get("mask_edits") if body.get("mask_edits") is not None else body.get("label_edits")
    for ex, pos, val in _parse_mask_edits(raw_user):
        if ex < 0 or ex >= B or pos < 0 or pos >= L:
            raise _err("invalid_request", f"mask edit ({ex}, {pos}) is outside batch shape {[B, L]}",
                       reason="invalid_mask_edits", example=ex, position=pos)
        examples_ex = examples[ex]
        seg_ids = examples_ex.get("segment_ids") or [-1] * L
        if int(seg_ids[pos]) < 0:
            raise _err("invalid_request", f"cannot edit padding position ({ex}, {pos})",
                       reason="edit_padding_forbidden", example=ex, position=pos)
        shifted = examples_ex.get("shifted_target_ids") or [None] * L
        target_id = shifted[pos] if pos < len(shifted) else None
        if val == "__include__":
            if target_id is None or int(target_id) < 0:
                raise _err("invalid_request", f"position ({ex}, {pos}) has no same-segment next-token target to enable",
                           reason="cannot_supervise_boundary", example=ex, position=pos)
            new_label = int(target_id)
        else:
            if not _is_int(val):
                raise _err("invalid_request", "mask edit values must be integers (-100 ignore or token id)",
                           reason="invalid_mask_edits", example=ex, position=pos, value=val)
            new_label = int(val)
            if new_label != BATCHMOD.IGNORE_INDEX:
                if new_label < 0 or (V and new_label >= V):
                    raise _err("invalid_request", f"mask edit label {new_label} is outside vocabulary [0, {V - 1}]",
                               reason="invalid_mask_edits", example=ex, position=pos, label=new_label)
                if target_id is None or int(target_id) < 0:
                    # Allow explicit same-segment token labels only when target exists.
                    raise _err("invalid_request", f"position ({ex}, {pos}) has no same-segment target; only ignore is valid",
                               reason="cannot_supervise_boundary", example=ex, position=pos, label=new_label)
                new_label = int(target_id) if _is_int(val) and int(val) == int(target_id) else new_label
        edits_map[(ex, pos)] = int(new_label)
        eff_labels[ex][pos] = int(new_label)
        user_edits.append({"example": int(ex), "position": int(pos), "value": int(new_label),
                           "included": bool(new_label != BATCHMOD.IGNORE_INDEX)})
    # blank ignored labels? Only treat explicit -100 as ignored; arbitrary edited label counts.
    eff_mask = [[1 if int(eff_labels[e][p]) != BATCHMOD.IGNORE_INDEX else 0 for p in range(L)] for e in range(B)]
    label_edits = [{"example": int(e), "position": int(p), "value": int(val)}
                   for (e, p), val in sorted(edits_map.items()) if int(val) != int(labels0[e][p])]
    # Also include user edit even if same value as preview for traceability?
    for ue in user_edits:
        key = (ue["example"], ue["position"])
        if not any(item["example"] == key[0] and item["position"] == key[1] for item in label_edits):
            if int(eff_labels[key[0]][key[1]]) == int(labels0[key[0]][key[1]]):
                continue
    role_totals: dict[str, int] = {}
    supervised_by_role: dict[str, int] = {}
    examples_out: list[dict[str, Any]] = []
    for e in range(B):
        ex = examples[e]
        roles = list(ex.get("roles") or [ex.get("role") or "unknown"] * L)
        for r in roles:
            role_totals[str(r)] = role_totals.get(str(r), 0) + 1
        sup = int(sum(eff_mask[e]))
        sup_roles = {}
        target_roles_list = list(ex.get("target_roles") or [None] * L)
        roles_next = list(ex.get("roles") or ["padding"] * L)
        for p in range(L):
            if eff_mask[e][p]:
                r = str(target_roles_list[p] or (roles_next[p + 1] if p + 1 < len(roles_next) else "unknown") or "unknown")
                sup_roles[r] = sup_roles.get(r, 0) + 1
                supervised_by_role[r] = supervised_by_role.get(r, 0) + 1
        ex_copy = {
            "index": int(e),
            "row_ids": copy.deepcopy(ex.get("row_ids") or []),
            "roles": roles,
            "target_roles": copy.deepcopy(ex.get("target_roles") or [None] * L),
            "input_ids": list(input_ids[e]),
            "shifted_target_ids": copy.deepcopy(ex.get("shifted_target_ids") or [None] * L),
            "base_labels": list(labels0[e]),
            "base_loss_mask": list(mask0[e]),
            "effective_labels": list(eff_labels[e]),
            "effective_loss_mask": list(eff_mask[e]),
            "ignored_reasons": copy.deepcopy(ex.get("ignored_reasons") or ["none"] * L),
            "base_supervised_count": int(sum(int(x) for x in mask0[e])),
            "supervised_count": sup,
            "supervised_by_role": sup_roles,
            "role_summary": copy.deepcopy(ex.get("role_summary") or {}),
            "chat_segments": [copy.deepcopy(s) for s in ex.get("segments") or []],
        }
        examples_out.append(ex_copy)
    edits_public = []
    for e in range(B):
        for p in range(L):
            old = int(labels0[e][p]); new = int(eff_labels[e][p])
            if old != new:
                edits_public.append({
                    "example": int(e), "position": int(p), "old_label": old, "new_label": new,
                    "old_included": bool(old != BATCHMOD.IGNORE_INDEX),
                    "new_included": bool(new != BATCHMOD.IGNORE_INDEX),
                    "target_role": (examples[e].get("target_roles") or [None] * L)[p],
                    "source": "user" if any(ue["example"] == e and ue["position"] == p for ue in user_edits) else "mode_overlay",
                })
    return {
        "mask_mode": mode,
        "plan_chat_loss": plan_mode,
        "base_supervised_count": int(sum(int(x) for m in mask0 for x in m)),
        "effective_supervised_count": int(sum(sum(row) for row in eff_mask)),
        "label_edits": label_edits,
        "edits": edits_public,
        "user_edits": user_edits,
        "effective_labels": eff_labels,
        "effective_loss_mask": eff_mask,
        "examples": examples_out,
        "role_totals": dict(sorted(role_totals.items())),
        "supervised_by_role": dict(sorted(supervised_by_role.items())),
        "assistant_only_enforced_for_chat": bool(mode == "assistant"),
        "labels": {
            "authoritative": "effective labels/masks computed in Python from ticket 42 batch labels/roles plus explicit edits",
            "editing": "explicit mask_edits can ignore a supervised target (-100) or enable an eligible same-document target; template/padding/cross-document targets stay unscoreable",
            "role_masks": "assistant-only masking supervises only assistant content targets in chat segments; document rows keep structural targets",
        },
    }


def _resolve_plan_preview(ws: Any, body: Mapping[str, Any], corpus_store: Any, vocab_store: Any,
                          batch_store: Any, active: Mapping[str, Any],
                          *, expected_revision: int | None = None) -> dict[str, Any]:
    plan_id = body.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise _err("invalid_request", "plan_id is required", reason="missing_field", field="plan_id")
    expected = expected_revision if expected_revision is not None else body.get("expected_plan_revision", body.get("expected_revision"))
    if expected is not None and not _is_int(expected):
        raise _err("invalid_request", "expected_plan_revision must be an integer", reason="invalid_config",
                   field="expected_plan_revision")
    try:
        plan = batch_store.view_plan(plan_id, corpus_store, vocab_store, active)
    except BATCHMOD.BatchError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    if plan.get("stale"):
        raise _err("stale", "batch plan is stale against the active dataset/tokenizer; create a fresh plan",
                   status=409, reason="plan_stale", plan_id=plan_id,
                   stale_reasons=copy.deepcopy(plan.get("stale_reasons") or []))
    rev = int(plan.get("revision", 0))
    if expected is not None and int(expected) != rev:
        raise _err("stale", f"batch plan revision changed from {int(expected)} to {rev}", status=409,
                   reason="plan_revision_changed", plan_id=plan_id,
                   expected_revision=int(expected), current_revision=rev)
    preview = plan.get("preview")
    if not isinstance(preview, Mapping):
        raise _err("empty_batch", "batch plan preview is unavailable", status=409, reason="empty_batch",
                   plan_id=plan_id)
    return {"plan": plan, "preview": preview, "revision": rev, "plan_id": plan_id,
            "binding_fingerprint": plan.get("binding_fingerprint")}


def mask_preview(ws: Any, body: Mapping[str, Any], corpus_store: Any, vocab_store: Any, batch_store: Any) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        active = {"tok": tok, "model_id": rt.model_id, "model_revision": int(rt.model_revision),
                  "model_vocab_size": int(getattr(model, "V", 0) or 0),
                  "model_info": copy.deepcopy(rt.model_info) if isinstance(rt.model_info, Mapping) else {}}
        ctx = _resolve_plan_preview(ws, body, corpus_store, vocab_store, batch_store, active)
        mask = _mask_analysis(ctx["preview"], model, body)
        mgr, _ = _ensure_bound(ws, model, tok)
        mgr.last_mask_summary = {k: v for k, v in mask.items() if k not in ("examples", "effective_labels", "effective_loss_mask")}
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "plan_id": ctx["plan_id"], "plan_revision": ctx["revision"],
            "binding_fingerprint": ctx["binding_fingerprint"],
            "batch": {
                "batch_index": ctx["preview"].get("batch_index"),
                "shape": ctx["preview"].get("shape"),
                "epoch": ctx["preview"].get("epoch"),
                "partial": ctx["preview"].get("partial"),
                "ends_epoch": ctx["preview"].get("ends_epoch"),
                "supervised_count": ctx["preview"].get("supervised_count"),
                "examples": mask["examples"],
            },
            "mask": {k: v for k, v in mask.items() if k not in ("examples", "effective_labels", "effective_loss_mask")},
            "vocab_used": copy.deepcopy(ctx["preview"].get("vocab_used") or {}),
            "base_key": mgr.base_key,
            "model_revision": int(rt.model_revision),
            "model_version": int(getattr(model, "version", 0) or 0),
            "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
            "labels": mask["labels"],
        }


# --------------------------------------------------------------- optimization
def _parse_optimizer_config(body: Mapping[str, Any]) -> dict[str, Any]:
    raw = body.get("optimizer_config") if isinstance(body.get("optimizer_config"), Mapping) else {}
    cfg = copy.deepcopy(dict(raw))
    top_keys = ("optimizer", "lr", "momentum", "betas", "eps", "weight_decay", "clip_norm",
                "max_grad_norm", "schedule", "accumulation_steps")
    for k in top_keys:
        if k in body and body.get(k) is not None and k not in cfg:
            cfg[k] = body[k]
    if "max_grad_norm" in cfg and "clip_norm" not in cfg:
        cfg["clip_norm"] = cfg.get("max_grad_norm")
    allowed = {"optimizer", "lr", "momentum", "betas", "eps", "weight_decay", "clip_norm",
               "schedule", "accumulation_steps", "max_grad_norm", "name"}
    unknown = sorted(str(k) for k in cfg.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown optimizer_config field(s): {', '.join(unknown)}",
                   reason="invalid_config", fields=unknown)
    opt = cfg.get("optimizer", "adamw")
    if not isinstance(opt, str) or opt.lower() not in ("adamw", "adam", "sgd"):
        raise _err("invalid_request", "optimizer must be 'adamw', 'adam' or 'sgd'", reason="invalid_config",
                   field="optimizer", value=opt)
    opt = "adamw" if opt.lower() in ("adamw", "adam") else "sgd"
    lr = _finite_float(cfg.get("lr", 1e-3))
    if lr is None or lr <= 0 or lr > 10.0:
        raise _err("invalid_request", "lr must be finite in (0, 10]", reason="invalid_config", field="lr")
    momentum = _finite_float(cfg.get("momentum", 0.0 if opt == "sgd" else 0.9))
    if momentum is None or momentum < 0 or momentum >= 1:
        raise _err("invalid_request", "momentum must be finite in [0, 1)", reason="invalid_config", field="momentum")
    betas_raw = cfg.get("betas", [0.9, 0.999])
    if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
        raise _err("invalid_request", "betas must be [beta1, beta2]", reason="invalid_config", field="betas")
    b1 = _finite_float(betas_raw[0]); b2 = _finite_float(betas_raw[1])
    if b1 is None or b2 is None or not (0 <= b1 < 1 and 0 <= b2 < 1):
        raise _err("invalid_request", "betas must be finite in [0, 1)", reason="invalid_config", field="betas")
    eps = _finite_float(cfg.get("eps", 1e-8))
    if eps is None or eps <= 0:
        raise _err("invalid_request", "eps must be finite and > 0", reason="invalid_config", field="eps")
    wd = _finite_float(cfg.get("weight_decay", 0.0))
    if wd is None or wd < 0:
        raise _err("invalid_request", "weight_decay must be finite and >= 0", reason="invalid_config", field="weight_decay")
    clip_raw = cfg.get("clip_norm")
    if clip_raw is None:
        clip_norm = None
    else:
        clip_norm = _finite_float(clip_raw)
        if clip_norm is None or clip_norm <= 0:
            raise _err("invalid_request", "clip_norm must be null or finite > 0", reason="invalid_config", field="clip_norm")
    accum = cfg.get("accumulation_steps", 1)
    if not _is_int(accum) or int(accum) < 1 or int(accum) > 1024:
        raise _err("invalid_request", "accumulation_steps must be an integer in [1, 1024]", reason="invalid_config",
                   field="accumulation_steps")
    sched_raw = cfg.get("schedule", {"type": "constant", "warmup_steps": 0, "total_steps": None, "min_lr_ratio": 0.0})
    if not isinstance(sched_raw, Mapping):
        raise _err("invalid_request", "schedule must be an object", reason="invalid_config", field="schedule")
    sched = {"type": "constant", "warmup_steps": 0, "total_steps": None, "min_lr_ratio": 0.0}
    sched.update(copy.deepcopy(dict(sched_raw)))
    if sched.get("type") not in ("constant", "linear", "cosine"):
        raise _err("invalid_request", "schedule.type must be constant, linear or cosine", reason="invalid_schedule",
                   field="schedule.type")
    if not _is_int(sched.get("warmup_steps", 0)) or int(sched.get("warmup_steps", 0)) < 0:
        raise _err("invalid_request", "schedule.warmup_steps must be a non-negative integer", reason="invalid_schedule")
    if sched.get("total_steps") is not None and (not _is_int(sched.get("total_steps")) or int(sched["total_steps"]) < 1):
        raise _err("invalid_request", "schedule.total_steps must be null or a positive integer", reason="invalid_schedule")
    mr = _finite_float(sched.get("min_lr_ratio", 0.0))
    if mr is None or mr < 0 or mr > 1:
        raise _err("invalid_request", "schedule.min_lr_ratio must be in [0, 1]", reason="invalid_schedule")
    sched["min_lr_ratio"] = float(mr)
    try:
        OPTMOD.schedule_multiplier(sched, 0)
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    return {
        "optimizer": opt, "lr": float(lr), "momentum": float(momentum),
        "betas": [float(b1), float(b2)], "eps": float(eps), "weight_decay": float(wd),
        "clip_norm": clip_norm, "schedule": sched, "accumulation_steps": int(accum),
    }


def _stage_optimizer_update(weight: torch.Tensor, grad: torch.Tensor, lr: float,
                            cfg: Mapping[str, Any], state: Mapping[str, Any] | None) -> dict[str, Any]:
    state = state or {}
    w = weight.detach().to("cpu", torch.float32)
    g = grad.detach().to("cpu", torch.float32)
    if not bool(torch.isfinite(w).all().item()) or not bool(torch.isfinite(g).all().item()):
        raise _err("nonfinite_update", "weight or gradient is non-finite; update aborted", status=409,
                   reason="nonfinite_update")
    step_before = int(state.get("step", 0) or 0)
    try:
        if cfg["optimizer"] == "adamw":
            res = OPTMOD.adamw_update(
                w, g, lr=float(lr), beta1=float(cfg["betas"][0]), beta2=float(cfg["betas"][1]),
                eps=float(cfg["eps"]), weight_decay=float(cfg["weight_decay"]),
                exp_avg=state.get("exp_avg"), exp_avg_sq=state.get("exp_avg_sq"),
                param_step=step_before,
            )
            state_after = {"exp_avg": res["exp_avg_after"].detach().to(torch.float32).contiguous(),
                           "exp_avg_sq": res["exp_avg_sq_after"].detach().to(torch.float32).contiguous(),
                           "step": int(res["param_step_after"])}
        else:
            res = OPTMOD.sgd_update(
                w, g, lr=float(lr), momentum=float(cfg["momentum"]),
                weight_decay=float(cfg["weight_decay"]),
                momentum_buffer=state.get("momentum"),
            )
            buf = res.get("momentum_buffer_after")
            state_after = {"momentum": (buf.detach().to(torch.float32).contiguous() if isinstance(buf, torch.Tensor) else None),
                           "step": step_before + 1}
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    after = res["weight_after"].detach().to(torch.float32).contiguous()
    upd = res["update"].detach().to(torch.float32).contiguous()
    if not (bool(torch.isfinite(after).all().item()) and bool(torch.isfinite(upd).all().item())):
        raise _err("nonfinite_update", "optimizer update produced non-finite weights; update aborted atomically",
                   status=409, reason="nonfinite_update")
    for k, t in state_after.items():
        if isinstance(t, torch.Tensor) and not bool(torch.isfinite(t).all().item()):
            raise _err("nonfinite_update", f"optimizer moment {k} became non-finite; update aborted atomically",
                       status=409, reason="nonfinite_update", moment=k)
    return {
        "weight_after": after, "update": upd, "state_after": state_after,
        "scheduled_lr": float(lr), "step_before": step_before,
        "update_l2": float(torch.linalg.vector_norm(upd.to(torch.float64)).item()),
        "weight_change_l2": float(torch.linalg.vector_norm((after - w).to(torch.float64)).item()),
        "grad_l2": float(torch.linalg.vector_norm(g.to(torch.float64)).item()),
        "grad_max_abs": float(g.abs().max().item()) if g.numel() else 0.0,
        "grad_mean_abs": float(g.abs().mean().item()) if g.numel() else 0.0,
        "grad_nonzero": int((g != 0).sum().item()),
        "weight_decay_mode": "decoupled" if cfg["optimizer"] == "adamw" else "coupled",
    }


def _frozen_digest(model: Any, frozen_canonicals: Sequence[str], overrides: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any]:
    _, _, by_can = _canonical_groups(model)
    h = hashlib.sha256()
    bytes_total = 0
    for can in sorted(frozen_canonicals):
        t = overrides[can] if (overrides is not None and can in overrides) else model.W[can]
        tf = t.detach().to("cpu", torch.float32).contiguous()
        h.update(str(can).encode("utf-8"))
        h.update(bytes.fromhex(_tensor_sha256(tf)))
        bytes_total += int(tf.numel() * 4)
    return {"digest": "sha256:" + h.hexdigest(), "tensor_count": len(frozen_canonicals), "bytes": int(bytes_total)}


def _lora_enabled_sum(mgr: AdaptManager, canonical: str, *, exclude: str | None = None) -> torch.Tensor | None:
    total = None
    for aid in sorted(mgr.enabled):
        if aid == exclude:
            continue
        rec = mgr.adapters.get(aid)
        if rec is None:
            continue
        factors = rec.get("factors") or {}
        if canonical not in factors:
            continue
        cfg = (rec.get("meta") or {}).get("config") or {}
        d = _lora_delta(factors, canonical, float(cfg.get("scale", 1.0))).detach().to(torch.float32)
        total = d if total is None else total + d
    return total


def _batch_label_edits_for_loss(mask: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"example": int(x["example"]), "position": int(x["position"]), "value": int(x["value"])}
            for x in mask.get("label_edits") or []]


def _loss_for_preview(model: Any, tok: Any, preview: Mapping[str, Any], mask: Mapping[str, Any],
                      body: Mapping[str, Any], *, model_revision: int, model_id: str | None,
                      model_info: Mapping[str, Any], corpus_store: Any, vocab_store: Any,
                      batch_store: Any, plan_id: str, plan_revision: int, binding_fingerprint: str,
                      dropout_prob: float = 0.0, dropout_seed: int = 0) -> dict[str, Any]:
    weight_edits = body.get("weight_edits")
    if weight_edits is not None and not isinstance(weight_edits, (list, Mapping)):
        raise _err("invalid_request", "weight_edits must be a list or object map", reason="invalid_weight_edits")
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The \\.grad attribute of a Tensor that is not a leaf Tensor is being accessed")
            return LOSSMOD.compute_loss_bundle(
                model, tok, preview, objective="causal", mode="train",
                smoothing=0.0, dropout_prob=float(dropout_prob), dropout_seed=int(dropout_seed),
                label_edits=_batch_label_edits_for_loss(mask), weight_edits=weight_edits,
                include_gradients=False, model_revision=int(model_revision), model_id=model_id,
                model_info=model_info, corpus_store=corpus_store, vocab_store=vocab_store,
                batch_store=batch_store, plan_id=plan_id, plan_revision=int(plan_revision),
                binding_fingerprint=binding_fingerprint,
            )
    except LOSSMOD.LossError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None


def _stage_selective_step(mgr: AdaptManager, model: Any, tok: Any, preview: Mapping[str, Any],
                          mask: Mapping[str, Any], body: Mapping[str, Any], spec: Mapping[str, Any],
                          opt_cfg: Mapping[str, Any], schedule_step: int, *,
                          model_revision: int, model_id: str | None, model_info: Mapping[str, Any],
                          corpus_store: Any, vocab_store: Any, batch_store: Any,
                          plan_id: str, plan_revision: int, binding_fingerprint: str) -> dict[str, Any]:
    _, _, by_can = _canonical_groups(model)
    targets = list(spec.get("targets") or [])
    if not targets:
        raise _err("invalid_request", "trainable selection is empty", reason="no_trainable_groups")
    detail_by = {str(d["canonical"]): d for d in spec.get("groups") or []}
    frozen = [str(x) for x in spec.get("frozen") or []]
    frozen_before = _frozen_digest(model, frozen)
    base_before = _tensor_map_digest({can: _base_canonical(mgr, can) for can in targets})
    param_tensors = []
    old_requires: dict[str, bool] = {}
    for can in targets:
        w = model.W[can]
        old_requires[can] = bool(w.requires_grad)
        if not w.is_leaf:
            raise _err("internal_error", "target weight is not a leaf tensor", status=500, reason="non_leaf_weight")
        w.requires_grad_(True)
        param_tensors.append(w)
    try:
        out = _loss_for_preview(
            model, tok, preview, mask, body, model_revision=model_revision, model_id=model_id,
            model_info=model_info, corpus_store=corpus_store, vocab_store=vocab_store,
            batch_store=batch_store, plan_id=plan_id, plan_revision=plan_revision,
            binding_fingerprint=binding_fingerprint,
            dropout_prob=float(body.get("model_dropout", 0.0) or 0.0),
            dropout_seed=int(body.get("dropout_seed", schedule_step) or 0),
        )
        raw = out.get("_raw") or {}
        loss = raw.get("total_loss_tensor")
        red = out.get("reduction") or {}
        empty = bool((out.get("empty_batch") or {}).get("is_empty"))
        if empty or loss is None or not isinstance(loss, torch.Tensor):
            raise _err("empty_batch", "no supervised target tokens remain in this batch after masks",
                       status=409, reason="empty_batch")
        loss_v = _finite_float(red.get("total_loss"))
        if loss_v is None:
            raise _err("nonfinite_loss", "loss is non-finite; no update applied", status=409, reason="nonfinite_loss")
        try:
            grads_tuple = torch.autograd.grad(loss, param_tensors, allow_unused=True, create_graph=False)
        except Exception as exc:
            raise _err("backward_failed", f"autograd failed on selective targets: {type(exc).__name__}",
                       status=500, reason="backward_failed") from None
    finally:
        for can in targets:
            try:
                model.W[can].requires_grad_(old_requires.get(can, False))
            except Exception:
                pass
    grads: dict[str, torch.Tensor] = {}
    grad_missing: list[str] = []
    for can, g in zip(targets, grads_tuple):
        ref = model.W[can]
        if g is None:
            grad_missing.append(can)
            grads[can] = torch.zeros_like(ref, dtype=torch.float32)
        else:
            gf = g.detach().to("cpu", torch.float32).contiguous()
            if not bool(torch.isfinite(gf).all().item()):
                raise _err("nonfinite_gradient", f"gradient for {can!r} is non-finite; update aborted",
                           status=409, reason="nonfinite_gradient", tensor=can)
            grads[can] = gf
    try:
        clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
        sched = OPTMOD.schedule_multiplier(opt_cfg["schedule"], int(schedule_step))
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    clipped_grads = clipped["clipped_grads"]
    new_effective: dict[str, torch.Tensor] = {}
    new_delta: dict[str, torch.Tensor] = {}
    new_moments: dict[str, dict[str, Any]] = {}
    per_param: list[dict[str, Any]] = []
    total_update_norm_sq = 0.0
    for can in targets:
        detail = detail_by.get(can) or {"layer": int(by_can[can].get("layer", -1)),
                                         "lr_multiplier": 1.0, "layer_rate": 1.0,
                                         "effective_lr_multiplier": 1.0}
        lr_eff = float(opt_cfg["lr"]) * float(sched["factor"]) * float(detail.get("effective_lr_multiplier", 1.0))
        if not math.isfinite(lr_eff) or lr_eff < 0:
            raise _err("nonfinite_update", "scheduled learning rate is invalid", status=409, reason="nonfinite_update")
        staged = _stage_optimizer_update(model.W[can], clipped_grads[can], lr_eff, opt_cfg,
                                         mgr.selective_moments.get(can))
        new_effective[can] = staged["weight_after"]
        new_moments[can] = staged["state_after"]
        lora_sum = _lora_enabled_sum(mgr, can)
        base_w = _base_canonical(mgr, can).detach().to(torch.float32)
        effective_delta = staged["weight_after"] - base_w - (lora_sum if lora_sum is not None else 0.0)
        if not bool(torch.isfinite(effective_delta).all().item()):
            raise _err("nonfinite_update", "selective delta became non-finite; update aborted", status=409,
                       reason="nonfinite_update", tensor=can)
        new_delta[can] = effective_delta.detach().to(torch.float32).contiguous()
        total_update_norm_sq += float(staged["update_l2"]) ** 2
        per_param.append({
            "canonical": can, "family": by_can[can].get("kind"),
            "layer": int(detail.get("layer", -1)),
            "layer_rate": float(detail.get("layer_rate", 1.0)),
            "group_multiplier": float(detail.get("lr_multiplier", 1.0)),
            "effective_lr_multiplier": float(detail.get("effective_lr_multiplier", 1.0)),
            "scheduled_lr": float(lr_eff),
            "grad_l2": float(staged["grad_l2"]), "grad_max_abs": float(staged["grad_max_abs"]),
            "grad_mean_abs": float(staged["grad_mean_abs"]), "grad_nonzero": int(staged["grad_nonzero"]),
            "grad_missing": bool(can in grad_missing),
            "update_l2": float(staged["update_l2"]),
            "weight_change_l2": float(staged["weight_change_l2"]),
            "effective_delta_l2": float(torch.linalg.vector_norm(new_delta[can].to(torch.float64)).item()),
            "weight_after_l2": float(torch.linalg.vector_norm(new_effective[can].to(torch.float64)).item()),
        })
    frozen_after = _frozen_digest(model, frozen, overrides=new_effective)
    base_after = _tensor_map_digest({can: _base_canonical(mgr, can) for can in targets})
    if frozen_before["digest"] != frozen_after["digest"]:
        raise _err("frozen_mutation", "frozen tensor bytes changed unexpectedly; update aborted", status=500,
                   reason="frozen_mutation")
    if base_before != base_after:
        raise _err("base_mutation", "immutable base snapshot mutated unexpectedly; update aborted", status=500,
                   reason="base_mutation")
    point = {
        "kind": "selective_update", "loss": float(loss_v),
        "perplexity": (math.exp(float(loss_v)) if float(loss_v) < 700 else None),
        "grad_norm": float(clipped["global_grad_norm"]),
        "clip_applied": bool(clipped["applied"]), "clip_coefficient": float(clipped["coefficient"]),
        "schedule": copy.deepcopy(sched), "base_lr": float(opt_cfg["lr"]),
        "update_norm": math.sqrt(total_update_norm_sq),
        "weight_change_norm": math.sqrt(sum(float(p["weight_change_l2"]) ** 2 for p in per_param)),
        "selected_token_count": int((out.get("reduction") or {}).get("active_count") or 0),
        "effective_token_count": float((out.get("reduction") or {}).get("denominator") or 0.0),
        "mask": {k: v for k, v in mask.items() if k not in ("examples", "effective_labels", "effective_loss_mask")},
        "per_param": per_param,
        "gradient_missing": grad_missing,
        "frozen": {
            "before": frozen_before, "after": frozen_after,
            "unchanged": bool(frozen_before["digest"] == frozen_after["digest"]),
            "base_snapshot_unchanged": bool(base_before == base_after),
            "base_digest_before": base_before, "base_digest_after": base_after,
        },
        "labels": {
            "update": "authoritative optimizer update computed from real autograd gradients via ticket 45 pure SGD/AdamW math",
            "frozen": "all non-selected canonical tensors and base snapshot were byte-hashed before/after this update",
            "mask": "supervised targets use effective editable role/label masks for this batch",
        },
    }
    return {"new_effective": new_effective, "new_selective_delta": new_delta,
            "new_moments": new_moments, "point": point}


def _stage_lora_step(mgr: AdaptManager, model: Any, tok: Any, adapter_id: str, rec: Mapping[str, Any],
                     preview: Mapping[str, Any], mask: Mapping[str, Any], body: Mapping[str, Any],
                     opt_cfg: Mapping[str, Any], schedule_step: int, layer_rates: Mapping[str, Any],
                     *, model_revision: int, model_id: str | None, model_info: Mapping[str, Any],
                     corpus_store: Any, vocab_store: Any, batch_store: Any,
                     plan_id: str, plan_revision: int, binding_fingerprint: str) -> dict[str, Any]:
    meta = rec.get("meta") or {}
    cfg = meta.get("config") or {}
    factors = rec.get("factors") or {}
    targets = [str(s["tensor"]) for s in cfg.get("target_specs") or []]
    if not targets:
        raise _err("corrupt_adapt_data", "adapter has no targets", status=409, reason="invalid_adapter")
    _, groups, by_can = _canonical_groups(model)
    frozen = [str(g["canonical"]) for g in groups if str(g["canonical"]) not in set(targets)]
    frozen_before = _frozen_digest(model, frozen)
    base_before = _tensor_map_digest({can: _base_canonical(mgr, can) for can in targets})
    old_refs: dict[str, torch.Tensor] = {}
    leaves: list[torch.Tensor] = []
    leaf_keys: list[tuple[str, str, str]] = []
    live_exprs: dict[str, torch.Tensor] = {}
    dropout_seeds: dict[str, int] = {}
    dropout = float(cfg.get("dropout", 0.0) or 0.0)
    scale = float(cfg.get("scale", 1.0))
    rank = int(cfg.get("rank", 0) or 0)
    seed_base = int(cfg.get("seed", 42) or 42)
    for idx, can in enumerate(targets):
        g = by_can.get(can)
        if g is None:
            raise _err("incompatible_model", f"adapter target {can!r} is missing from active model",
                       status=409, reason="target_missing", tensor=can)
        if can not in factors:
            raise _err("corrupt_adapt_data", f"adapter factor for {can!r} is missing", status=409, reason="missing_factor")
        A = factors[can]["A"].detach().clone().requires_grad_(True)
        B = factors[can]["B"].detach().clone().requires_grad_(True)
        base_eff = _base_canonical(mgr, can).detach().to(torch.float32)
        sel = mgr.selective_delta.get(can)
        if sel is not None:
            base_eff = base_eff + sel.detach().to(torch.float32)
        other = _lora_enabled_sum(mgr, can, exclude=adapter_id)
        if other is not None:
            base_eff = base_eff + other.detach().to(torch.float32)
        if dropout > 0.0:
            dseed = (seed_base + int(schedule_step) * 1000003 + idx * 97) & ((1 << 63) - 1)
            gen = torch.Generator().manual_seed(dseed)
            mask_d = (torch.rand(A.shape, generator=gen, dtype=torch.float32) >= dropout).to(torch.float32)
            A_eff = A * mask_d / (1.0 - dropout)
            dropout_seeds[can] = int(dseed)
        else:
            A_eff = A
        delta = scale * (B @ A_eff)
        expr = base_eff + delta
        live_exprs[can] = expr
        leaves.extend([A, B])
        leaf_keys.extend([(can, "A", ""), (can, "B", "")])
    for can, expr in live_exprs.items():
        g = by_can[can]
        for alias in g.get("aliases") or [can]:
            alias_s = str(alias)
            if alias_s not in old_refs:
                old_refs[alias_s] = model.W[alias_s]
            model.W[alias_s] = expr
    try:
        out = _loss_for_preview(
            model, tok, preview, mask, body, model_revision=model_revision, model_id=model_id,
            model_info=model_info, corpus_store=corpus_store, vocab_store=vocab_store,
            batch_store=batch_store, plan_id=plan_id, plan_revision=plan_revision,
            binding_fingerprint=binding_fingerprint,
            dropout_prob=float(body.get("model_dropout", 0.0) or 0.0),
            dropout_seed=int(body.get("dropout_seed", schedule_step) or 0),
        )
        raw = out.get("_raw") or {}
        loss = raw.get("total_loss_tensor")
        red = out.get("reduction") or {}
        if bool((out.get("empty_batch") or {}).get("is_empty")) or loss is None or not isinstance(loss, torch.Tensor):
            raise _err("empty_batch", "no supervised target tokens remain in this batch after masks",
                       status=409, reason="empty_batch")
        loss_v = _finite_float(red.get("total_loss"))
        if loss_v is None:
            raise _err("nonfinite_loss", "loss is non-finite; no LoRA update applied", status=409, reason="nonfinite_loss")
        try:
            grads_tuple = torch.autograd.grad(loss, leaves, allow_unused=True, create_graph=False)
        except Exception as exc:
            raise _err("backward_failed", f"autograd failed on LoRA factors: {type(exc).__name__}",
                       status=500, reason="backward_failed") from None
    finally:
        for alias_s, ref in old_refs.items():
            model.W[alias_s] = ref
    grads: dict[str, torch.Tensor] = {}
    grad_missing: list[str] = []
    for (can, which, _), leaf, g in zip(leaf_keys, leaves, grads_tuple):
        key = f"{adapter_id}|{which}|{can}"
        if g is None:
            grad_missing.append(key)
            grads[key] = torch.zeros_like(leaf, dtype=torch.float32)
        else:
            gf = g.detach().to("cpu", torch.float32).contiguous()
            if not bool(torch.isfinite(gf).all().item()):
                raise _err("nonfinite_gradient", f"gradient for LoRA factor {which} on {can!r} is non-finite",
                           status=409, reason="nonfinite_gradient", tensor=can, factor=which)
            grads[key] = gf
    try:
        clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
        sched = OPTMOD.schedule_multiplier(opt_cfg["schedule"], int(schedule_step))
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    clipped_grads = clipped["clipped_grads"]
    new_factors: dict[str, dict[str, torch.Tensor]] = {}
    new_moments: dict[str, dict[str, Any]] = {}
    per_factor: list[dict[str, Any]] = []
    total_update_norm_sq = 0.0
    for idx, can in enumerate(targets):
        spec = next((s for s in cfg.get("target_specs") or [] if s.get("tensor") == can), {})
        layer = int(spec.get("layer", by_can[can].get("layer", -1)))
        layer_rate = _layer_rate_for(layer_rates, layer)
        lr_eff = float(opt_cfg["lr"]) * float(sched["factor"]) * float(layer_rate)
        if not math.isfinite(lr_eff) or lr_eff < 0:
            raise _err("nonfinite_update", "scheduled LoRA learning rate is invalid", status=409, reason="nonfinite_update")
        pair: dict[str, torch.Tensor] = {}
        for which, leaf in (("A", leaves[idx * 2]), ("B", leaves[idx * 2 + 1])):
            key = f"{adapter_id}|{which}|{can}"
            staged = _stage_optimizer_update(leaf.detach(), clipped_grads[key], lr_eff, opt_cfg,
                                             mgr.lora_moments.get(key))
            pair[which] = staged["weight_after"]
            new_moments[key] = staged["state_after"]
            total_update_norm_sq += float(staged["update_l2"]) ** 2
            per_factor.append({
                "canonical": can, "factor": which, "layer": layer, "layer_rate": float(layer_rate),
                "scheduled_lr": float(lr_eff), "grad_l2": float(staged["grad_l2"]),
                "grad_max_abs": float(staged["grad_max_abs"]), "grad_mean_abs": float(staged["grad_mean_abs"]),
                "grad_nonzero": int(staged["grad_nonzero"]), "grad_missing": bool(key in grad_missing),
                "update_l2": float(staged["update_l2"]), "weight_change_l2": float(staged["weight_change_l2"]),
                "weight_after_l2": float(torch.linalg.vector_norm(staged["weight_after"].to(torch.float64)).item()),
            })
        new_factors[can] = pair
    new_delta_summary = _lora_delta_summary(cfg, new_factors)
    # Compute staged effective weights for target groups and check frozen bytes.
    new_w_overrides: dict[str, torch.Tensor] = {}
    for can in targets:
        base_w = _base_canonical(mgr, can).detach().to(torch.float32)
        sel = mgr.selective_delta.get(can)
        if sel is not None:
            base_w = base_w + sel.detach().to(torch.float32)
        other = _lora_enabled_sum(mgr, can, exclude=adapter_id)
        if other is not None:
            base_w = base_w + other.detach().to(torch.float32)
        new_w_overrides[can] = (base_w + _lora_delta(new_factors, can, scale)).detach().to(torch.float32).contiguous()
    frozen_after = _frozen_digest(model, frozen, overrides=new_w_overrides)
    base_after = _tensor_map_digest({can: _base_canonical(mgr, can) for can in targets})
    if frozen_before["digest"] != frozen_after["digest"]:
        raise _err("frozen_mutation", "frozen tensor bytes changed unexpectedly; LoRA update aborted", status=500,
                   reason="frozen_mutation")
    if base_before != base_after:
        raise _err("base_mutation", "immutable base snapshot mutated unexpectedly; LoRA update aborted", status=500,
                   reason="base_mutation")
    point = {
        "kind": "lora_update", "adapter_id": adapter_id, "loss": float(loss_v),
        "perplexity": (math.exp(float(loss_v)) if float(loss_v) < 700 else None),
        "grad_norm": float(clipped["global_grad_norm"]),
        "clip_applied": bool(clipped["applied"]), "clip_coefficient": float(clipped["coefficient"]),
        "schedule": copy.deepcopy(sched), "base_lr": float(opt_cfg["lr"]),
        "update_norm": math.sqrt(total_update_norm_sq),
        "weight_change_norm": math.sqrt(sum(float(p["weight_change_l2"]) ** 2 for p in per_factor)),
        "rank": int(rank), "scale": float(scale), "dropout": float(dropout), "init": cfg.get("init"),
        "dropout_seeds": dropout_seeds,
        "selected_token_count": int((out.get("reduction") or {}).get("active_count") or 0),
        "effective_token_count": float((out.get("reduction") or {}).get("denominator") or 0.0),
        "mask": {k: v for k, v in mask.items() if k not in ("examples", "effective_labels", "effective_loss_mask")},
        "per_factor": per_factor,
        "effective_deltas": new_delta_summary,
        "gradient_missing": grad_missing,
        "frozen": {
            "before": frozen_before, "after": frozen_after,
            "unchanged": bool(frozen_before["digest"] == frozen_after["digest"]),
            "base_snapshot_unchanged": bool(base_before == base_after),
            "base_digest_before": base_before, "base_digest_after": base_after,
        },
        "labels": {
            "update": "authoritative optimizer update on low-rank factors via ticket 45 pure SGD/AdamW math; base and frozen weights untouched",
            "factors": "A [rank,in] and B [out,rank] updated; effective delta = scale * B @ A (inference, dropout off)",
            "frozen": "all non-target canonical tensors and immutable base snapshot were byte-hashed before/after",
        },
    }
    return {"new_factors": new_factors, "new_moments": new_moments, "new_w_overrides": new_w_overrides,
            "point": point}


def train_request(ws: Any, body: Mapping[str, Any], corpus_store: Any, vocab_store: Any,
                  batch_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model and tokenizer before training", status=409,
                   reason="model_unloaded")
    mode_raw = body.get("mode", body.get("kind"))
    if mode_raw is None:
        mode = "lora" if body.get("adapter_id") else "selective"
    elif str(mode_raw).lower() in ("selective", "full", "fine_tune", "sft", "selective_full"):
        mode = "selective"
    elif str(mode_raw).lower() in ("lora", "lora_adapter", "adapter"):
        mode = "lora"
    else:
        raise _err("invalid_request", "mode must be 'selective' or 'lora'", reason="invalid_config", field="mode")
    steps_raw = body.get("steps", 1)
    if not _is_int(steps_raw) or int(steps_raw) < 1 or int(steps_raw) > MAX_TRAIN_STEPS:
        raise _err("invalid_request", f"steps must be an integer in [1, {MAX_TRAIN_STEPS}]", reason="invalid_config",
                   field="steps", value=steps_raw)
    steps = int(steps_raw)
    opt_cfg = _parse_optimizer_config(body)
    mask_budget = float(body.get("model_dropout", 0.0) or 0.0)
    if not math.isfinite(mask_budget) or mask_budget < 0 or mask_budget >= 1:
        raise _err("invalid_request", "model_dropout must be finite in [0, 1)", reason="invalid_config", field="model_dropout")
    active = {"tok": tok, "model_id": rt.model_id, "model_revision": int(rt.model_revision),
              "model_vocab_size": int(getattr(model, "V", 0) or 0),
              "model_info": copy.deepcopy(rt.model_info) if isinstance(rt.model_info, Mapping) else {}}
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        spec = None
        adapter_rec = None
        adapter_id = None
        layer_rates = None
        if mode == "selective":
            req_sub = body.get("selective") if isinstance(body.get("selective"), Mapping) else {}
            merged_req = {**dict(body), **dict(req_sub)}
            selector_keys = ("groups", "trainable_groups", "trainable", "targets", "exclude",
                             "layer_rates", "layer_lr_multipliers", "lr_multipliers", "layer_lr")
            if any(k in merged_req for k in selector_keys):
                spec = resolve_trainable_spec(model, merged_req)
            elif mgr.selective_spec:
                spec = copy.deepcopy(mgr.selective_spec)
            else:
                raise _err("invalid_request", "selective training requires trainable groups/targets",
                           reason="no_trainable_groups")
        else:
            adapter_id = AdapterStore.validate_adapter_id(body.get("adapter_id"))
            if adapter_id not in mgr.adapters:
                try:
                    mgr.reload_adapter(adapter_id)
                except AdaptError:
                    raise _err("not_found", f"adapter {adapter_id!r} was not found", status=404,
                               reason="unknown_adapter", adapter_id=adapter_id)
            adapter_rec = mgr.adapters[adapter_id]
            problem = mgr.adapter_compat_reason(adapter_rec["meta"], model, tok)
            if problem is not None:
                raise _err("incompatible_model",
                           f"adapter {adapter_id!r} is incompatible with the active base ({problem})",
                           status=409, reason=problem, adapter_id=adapter_id)
            raw_rates = body.get("layer_rates", body.get("layer_lr_multipliers", body.get("lr_multipliers", body.get("layer_lr"))))
            layer_rates = _parse_layer_rates(raw_rates, int(getattr(model, "L", 0) or 0))
        # Validate plan once before any update.
        first_ctx = _resolve_plan_preview(ws, body, corpus_store, vocab_store, batch_store, active)
        plan_id = first_ctx["plan_id"]
        plan_rev = int(first_ctx["revision"])
        points: list[dict[str, Any]] = []
        mask_summary = None
        t_start = time.time()
        for step_i in range(steps):
            ctx = _resolve_plan_preview(ws, body, corpus_store, vocab_store, batch_store, active,
                                        expected_revision=plan_rev)
            preview = ctx["preview"]
            mask = _mask_analysis(preview, model, body)
            mask_summary = {k: v for k, v in mask.items() if k not in ("examples", "effective_labels", "effective_loss_mask")}
            mgr.last_mask_summary = mask_summary
            version_before = int(getattr(model, "version", 0) or 0)
            state_rev_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
            sched_step = (mgr.selective_updates if mode == "selective"
                          else int((adapter_rec["meta"].get("step_count", 0) if adapter_rec else 0)))
            if mode == "selective":
                obsolete_for_step = sorted(set(mgr.selective_delta.keys()) - set(spec.get("targets") or []))
                stage_spec = copy.deepcopy(spec)
                if obsolete_for_step:
                    # Tensors removed from the new selection are intentionally restored to base+LoRA,
                    # so they are not part of the frozen-byte invariance check for this update.
                    stage_spec["frozen"] = [c for c in (spec.get("frozen") or []) if c not in set(obsolete_for_step)]
                stage_frozen_scope = list(stage_spec.get("frozen") or [])
                staged = _stage_selective_step(
                    mgr, model, tok, preview, mask, body, stage_spec, opt_cfg, sched_step,
                    model_revision=int(rt.model_revision), model_id=rt.model_id,
                    model_info=active["model_info"], corpus_store=corpus_store, vocab_store=vocab_store,
                    batch_store=batch_store, plan_id=plan_id, plan_revision=plan_rev,
                    binding_fingerprint=ctx["binding_fingerprint"],
                )
                staged["point"]["restored_selective_tensors"] = obsolete_for_step
            else:
                staged = _stage_lora_step(
                    mgr, model, tok, adapter_id, adapter_rec, preview, mask, body, opt_cfg, sched_step,
                    layer_rates, model_revision=int(rt.model_revision), model_id=rt.model_id,
                    model_info=active["model_info"], corpus_store=corpus_store, vocab_store=vocab_store,
                    batch_store=batch_store, plan_id=plan_id, plan_revision=plan_rev,
                    binding_fingerprint=ctx["binding_fingerprint"],
                )
            # Advance the plan only after all math validated; any failure leaves plan cursor untouched.
            try:
                step_res = batch_store.step_plan(plan_id, {"expected_revision": plan_rev}, corpus_store, vocab_store, active)
            except BATCHMOD.BatchError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            new_plan_rev = int(((step_res.get("plan") or {}).get("revision", plan_rev + 1)))
            if mode == "selective":
                _, groups, by_can = _canonical_groups(model)
                old_selective = set(mgr.selective_delta.keys())
                new_targets = set(staged["new_effective"].keys())
                obsolete = sorted(old_selective - new_targets)
                # Any previously selected tensor outside the new selection must return to base + enabled LoRA.
                for can in obsolete:
                    mgr.selective_delta.pop(can, None)
                    if can in by_can:
                        desired = _desired_values(mgr, can)
                        _assign_group(model, by_can[can], desired)
                        _sync_modified(model, by_can[can])
                for can, tensor in staged["new_effective"].items():
                    g = by_can[can]
                    _assign_group(model, g, tensor)
                    _sync_modified(model, g)
                mgr.selective_delta = {can: t.detach().to(torch.float32).contiguous()
                                       for can, t in staged["new_selective_delta"].items()}
                mgr.selective_moments.update({can: st for can, st in staged["new_moments"].items()})
                mgr.selective_spec = copy.deepcopy(spec)
                mgr.selective_updates += 1
                if getattr(rt, "S", None) is not None and hasattr(rt.S, "weights_changed"):
                    rt.S.weights_changed()
                else:
                    model.version = int(getattr(model, "version", 0) or 0) + 1
                mgr.expected_live_fp = _fingerprint_w(model.W)
                committed_frozen = _frozen_digest(model, stage_frozen_scope)
                if committed_frozen["digest"] != staged["point"]["frozen"]["before"]["digest"]:
                    raise _err("frozen_mutation", "frozen tensor bytes changed on commit", status=500, reason="frozen_mutation")
                staged["point"]["frozen"]["after_commit"] = committed_frozen
                point = copy.deepcopy(staged["point"])
            else:
                # Commit new factors, enable adapter, recompute live weights and persist.
                old_meta = copy.deepcopy(adapter_rec["meta"])
                new_meta = copy.deepcopy(old_meta)
                new_meta["revision"] = int(old_meta.get("revision", 0)) + 1
                new_meta["step_count"] = int(old_meta.get("step_count", 0)) + 1
                training = copy.deepcopy(old_meta.get("training") or {})
                training["updates"] = int(new_meta["step_count"])
                training["last_loss"] = float(staged["point"]["loss"])
                training["last_grad_norm"] = float(staged["point"]["grad_norm"])
                hist = list(training.get("history") or [])
                hist.append({k: staged["point"].get(k) for k in
                             ("kind", "adapter_id", "loss", "grad_norm", "update_norm", "weight_change_norm",
                              "rank", "scale", "dropout", "effective_token_count")})
                training["history"] = hist[-32:]
                training["label"] = "numeric LoRA optimization history; no private text"
                new_meta["training"] = training
                adapter_rec["factors"] = staged["new_factors"]
                adapter_rec["meta"] = new_meta
                mgr.enabled.add(adapter_id)
                mgr.lora_moments.update(staged["new_moments"])
                recompose = _recompute(mgr, model, rt.S if hasattr(rt, "S") else None)
                # Enforce enabled adapter is part of recomposition even when weight values were accidentally equal.
                if adapter_id not in mgr.enabled:
                    mgr.enabled.add(adapter_id)
                _, groups_f, by_can_f = _canonical_groups(model)
                for can, desired in staged["new_w_overrides"].items():
                    if can in by_can_f and not torch.equal(model.W[can].detach().to(torch.float32), desired.detach().to(torch.float32)):
                        # Only happens if recompute skipped due to mapping mismatch; keep atomic.
                        raise _err("internal_error", "LoRA recomposition mismatch after commit", status=500,
                                   reason="recompose_mismatch")
                stored_meta = mgr.store.save_adapter(new_meta, staged["new_factors"])
                adapter_rec["meta"] = stored_meta
                mgr.adapters[adapter_id] = adapter_rec
                mgr.expected_live_fp = _fingerprint_w(model.W)
                committed_frozen = _frozen_digest(model, [str(g["canonical"]) for g in groups_f
                                                         if str(g["canonical"]) not in set(staged["new_w_overrides"].keys())])
                if committed_frozen["digest"] != staged["point"]["frozen"]["before"]["digest"]:
                    raise _err("frozen_mutation", "frozen tensor bytes changed on LoRA commit", status=500,
                               reason="frozen_mutation")
                staged["point"]["frozen"]["after_commit"] = committed_frozen
                base_after_commit = _tensor_map_digest({can: _base_canonical(mgr, can) for can in staged["new_w_overrides"]})
                staged["point"]["frozen"]["base_snapshot_unchanged"] = (
                    staged["point"]["frozen"]["base_snapshot_unchanged"]
                    and base_after_commit == staged["point"]["frozen"]["base_digest_before"]
                )
                point = copy.deepcopy(staged["point"])
                point["recompose"] = recompose
            point.update({
                "step": len(points) + 1, "mode": mode,
                "plan_id": plan_id, "plan_revision_before": int(plan_rev),
                "plan_revision_after": int(new_plan_rev),
                "batch_index": preview.get("batch_index"), "batch_epoch": preview.get("epoch"),
                "batch_shape": preview.get("shape"), "batch_partial": bool(preview.get("partial")),
                "model_version_before": int(version_before),
                "model_version_after": int(getattr(model, "version", 0) or 0),
                "model_revision": int(rt.model_revision),
                "state_revision_before": int(state_rev_before),
                "state_revision_after": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
                "at": time.time(), "seconds": round(time.time() - t_start, 6),
                "base_key": mgr.base_key,
            })
            mgr.history.append(copy.deepcopy(point))
            if len(mgr.history) > MAX_HISTORY:
                mgr.history = mgr.history[-MAX_HISTORY:]
            points.append(point)
            plan_rev = new_plan_rev
        mgr.bump()
        out: dict[str, Any] = {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "mode": mode, "steps_completed": len(points), "points": points,
            "plan_id": plan_id, "plan_revision": int(plan_rev),
            "mask": mask_summary,
            "optimizer_config": copy.deepcopy(opt_cfg),
            "base_key": mgr.base_key,
            "counts": counts_for(mgr, model, adapter_id=None if mode == "selective" else adapter_id,
                                 spec=spec if mode == "selective" else None),
            "memory": memory_for(mgr, model, mode=mode, adapter_id=None if mode == "selective" else adapter_id,
                                 spec=spec if mode == "selective" else None),
            "labels": {
                "authoritative": "losses, gradients, gradients clipping, scheduled layer rates, updates and frozen-byte checks are authoritative Python/PyTorch results",
                "binding": "each point is bound to plan revision, model revision/version, base_key and adapter revision",
                "private_text": "training responses contain counts/masks/gradients only; no private corpus text is placed in points",
            },
        }
        if mode == "selective":
            out["selective"] = {
                "active": True, "spec": copy.deepcopy(spec),
                "updates_completed": int(mgr.selective_updates),
                "targets_present": sorted(mgr.selective_delta.keys()),
            }
        else:
            out["adapter"] = _adapter_summary(mgr, model, tok, mgr.adapters[adapter_id])
            out["lora_layer_rates"] = copy.deepcopy(layer_rates)
        out["state"] = state_payload(ws)
        return out


# --------------------------------------------------------------- state helpers
def counts_for(mgr: AdaptManager, model: Any, *, adapter_id: str | None = None,
               spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    total_params = int(sum(int(g.get("numel") or 0) for g in groups))
    total_tensors = len(groups)
    total_bytes = total_params * 4
    if adapter_id is not None:
        rec = mgr.adapters.get(adapter_id)
        cfg = ((rec or {}).get("meta") or {}).get("config") or {}
        trainable = int(cfg.get("factor_params") or 0)
        target_base = int(cfg.get("target_params") or 0)
        kind = "lora_factors"
        trainable_tensors = len(cfg.get("targets") or []) * 2
    elif spec is not None:
        c = spec.get("counts") or {}
        trainable = int(c.get("trainable_params") or 0)
        target_base = trainable
        kind = "selective_full"
        trainable_tensors = int(c.get("trainable_tensors") or 0)
    else:
        trainable = 0
        target_base = 0
        kind = "none"
        trainable_tensors = 0
    frozen = max(0, total_params - (target_base if kind == "selective_full" else 0))
    return {
        "trainable_kind": kind,
        "trainable_params": int(trainable),
        "trainable_base_params": int(target_base),
        "total_params": int(total_params),
        "trainable_tensors": int(trainable_tensors),
        "total_tensors": int(total_tensors),
        "frozen_params": int(frozen),
        "frozen_tensors": int(total_tensors - (int((spec or {}).get("counts", {}).get("trainable_tensors", 0)) if kind == "selective_full" else 0)),
        "trainable_fraction": (float(trainable) / float(total_params)) if total_params else 0.0,
        "total_parameter_bytes": int(total_bytes),
        "label": ("trainable params are adapter factor parameters; target base weights stay frozen"
                  if kind == "lora_factors" else
                  "trainable params are selected canonical storage parameters plus their tied aliases updated once"
                  if kind == "selective_full" else "no trainable selection active"),
    }


def memory_for(mgr: AdaptManager, model: Any, *, mode: str = "state", adapter_id: str | None = None,
               spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    weight_bytes = sum(int(g.get("numel") or 0) * 4 for g in groups)
    base_bytes = sum(int(_base_canonical(mgr, str(g["canonical"])).numel()) * 4 for g in groups)
    selective_bytes = sum(int(t.numel()) * 4 for t in mgr.selective_delta.values())
    factor_bytes = 0
    for aid, rec in mgr.adapters.items():
        for pair in (rec.get("factors") or {}).values():
            for t in pair.values():
                factor_bytes += int(t.numel() * 4)
    if mode == "selective" and spec is not None:
        trainable = int((spec.get("counts") or {}).get("trainable_params") or 0)
    elif mode == "lora" and adapter_id and adapter_id in mgr.adapters:
        cfg = (mgr.adapters[adapter_id].get("meta") or {}).get("config") or {}
        trainable = int(cfg.get("factor_params") or 0)
    else:
        trainable = int(sum(int(t.numel()) for t in mgr.selective_delta.values()))
        if adapter_id and adapter_id in mgr.adapters:
            trainable = int(((mgr.adapters[adapter_id].get("meta") or {}).get("config") or {}).get("factor_params") or 0)
    opt_bytes = trainable * 8  # AdamW first+second moments in float32
    grad_bytes = trainable * 4
    estimated = weight_bytes + base_bytes + selective_bytes + factor_bytes + opt_bytes + grad_bytes
    return {
        "weights_bytes": int(weight_bytes),
        "base_snapshot_bytes": int(base_bytes),
        "selective_delta_bytes": int(selective_bytes),
        "all_adapter_factor_bytes": int(factor_bytes),
        "trainable_params_for_memory": int(trainable),
        "optimizer_state_bytes": int(opt_bytes),
        "gradient_buffer_bytes": int(grad_bytes),
        "estimated_working_bytes": int(estimated),
        "estimated_working_mb": round(estimated / (1024 * 1024), 3),
        "formula": "weights + base snapshot + selective deltas + adapter factors + two float32 optimizer moments + one gradient buffer",
        "label": "derived conservative memory estimate in bytes; actual allocation may differ by allocator/PyTorch overhead",
    }


def _selective_delta_summary(mgr: AdaptManager, model: Any) -> dict[str, Any]:
    out = []
    for can in sorted(mgr.selective_delta.keys()):
        d = mgr.selective_delta[can].detach().to(torch.float32)
        preview = d[:MAX_DELTA_PREVIEW, :MAX_DELTA_PREVIEW].cpu().tolist() if d.dim() == 2 else d.flatten()[:MAX_DELTA_PREVIEW].cpu().tolist()
        out.append({
            "tensor": can, "shape": [int(x) for x in d.shape],
            "l2": float(torch.linalg.vector_norm(d.to(torch.float64)).item()),
            "max_abs": float(d.abs().max().item()) if d.numel() else 0.0,
            "nonzero": int((d != 0).sum().item()),
            "preview": preview,
            "label": "derived delta = live selected tensor - immutable base tensor",
        })
    return {"active": bool(mgr.selective_delta), "targets": out,
            "updates_completed": int(mgr.selective_updates),
            "spec": copy.deepcopy(mgr.selective_spec) if mgr.selective_spec else None,
            "last_point": copy.deepcopy(mgr.history[-1]) if mgr.history and mgr.history[-1].get("kind") == "selective_update" else None}


def state_payload(ws: Any) -> dict[str, Any]:
    rt = ws.runtime
    store = AdapterStore(ws.workspace_dir)
    base_out: dict[str, Any] = {
        "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
        "workspace_id": ws.id,
        "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
        "model_id": getattr(rt, "model_id", None),
        "model_version": int(getattr(getattr(rt, "model", None), "version", 0) or 0),
        "copies": store.list_copies(),
        "limits": {
            "max_lora_rank": MAX_LORA_RANK, "max_train_steps": MAX_TRAIN_STEPS,
            "max_adapters": MAX_ADAPTERS, "max_delta_preview": MAX_DELTA_PREVIEW,
            "max_mask_edits": MAX_MASK_EDITS, "max_adapter_bytes": MAX_ADAPTER_BYTES,
        },
        "labels": copy.deepcopy(LABELS),
        "definitions_url": "/api/adapt/definitions",
    }
    corpus_store = CORPUSMOD.CorpusStore(ws.workspace_dir)
    try:
        datasets = corpus_store.state().get("datasets") or []
    except Exception:
        datasets = []
    base_out["datasets"] = [
        {"id": d.get("id"), "name": d.get("name"), "revision": d.get("revision"),
         "split_ready": bool(d.get("split_ready")), "split_stale": bool(d.get("split_stale")),
         "split_counts": copy.deepcopy(d.get("split_counts")), "row_count": d.get("row_count"),
         "fingerprint": d.get("fingerprint")}
        for d in datasets
    ]
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        base_out.update({"available": False, "reason": "model_unloaded", "plans": [],
                         "plans_note": "load a compatible model to list bound batch plans"})
        return base_out
    with ws.model_lock:
        compat = _compat_report(model, tok)
        try:
            vocabulary_store = VOCABMOD.VocabStore(ws.workspace_dir)
            batch_store = BATCHMOD.BatchStore(ws.workspace_dir)
            active = {"tok": tok, "model_id": rt.model_id, "model_revision": int(rt.model_revision),
                      "model_vocab_size": int(getattr(model, "V", 0) or 0),
                      "model_info": copy.deepcopy(rt.model_info) if isinstance(rt.model_info, Mapping) else {}}
            base_out["plans"] = batch_store.state(active, vocabulary_store).get("plans") or []
        except Exception:
            base_out["plans"] = []
        if not compat.get("supported"):
            base_out.update({
                "available": False, "reason": compat.get("reason") or "incompatible_model",
                "compatibility": compat, "adapters": [],
                "base": None, "selective": {"active": False}, "active": {"enabled_adapter_ids": []},
            })
            return base_out
        mgr, compat = _ensure_bound(ws, model, tok)
        _, groups, by_can = _canonical_groups(model)
        adapter_summaries = []
        for aid in store.list_adapter_ids():
            rec = mgr.adapters.get(aid)
            if rec is None:
                try:
                    rec = mgr.reload_adapter(aid)
                except AdaptError:
                    continue
            adapter_summaries.append(_adapter_summary(mgr, model, tok, rec))
        adapter_summaries.sort(key=lambda a: (not bool(a.get("enabled")), str(a.get("name") or "").lower(), str(a.get("adapter_id"))))
        base_fp = (mgr.base_meta or {}).get("fingerprint")
        live_fp = _fingerprint_w(model.W)
        # quantities for group table
        active_targets: set[str] = set()
        if mgr.selective_spec:
            active_targets |= set(mgr.selective_spec.get("targets") or [])
        for aid in mgr.enabled:
            rec = mgr.adapters.get(aid)
            if rec:
                active_targets |= set((rec.get("factors") or {}).keys())
        group_rows = []
        for g in groups:
            can = str(g["canonical"])
            group_rows.append({
                "canonical": can, "aliases": [str(a) for a in g.get("aliases") or [can]],
                "shape": [int(x) for x in g.get("shape") or []], "numel": int(g.get("numel") or 0),
                "bytes": int(g.get("bytes") or 0), "kind": g.get("kind"), "layer": int(g.get("layer", -1)),
                "shared": bool(g.get("shared")), "tied_shared": bool(g.get("tied_shared")),
                "shared_aliases": bool(g.get("shared_aliases")),
                "active_target": bool(can in active_targets),
            })
        base_out.update({
            "available": True,
            "compatibility": compat,
            "bindings": {
                "workspace_id": ws.id, "model_id": rt.model_id,
                "model_revision": int(rt.model_revision),
                "model_version": int(getattr(model, "version", 0) or 0),
                "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "base_key": mgr.base_key,
                "base_fingerprint": base_fp,
                "live_fingerprint": live_fp,
                "expected_effective_fingerprint": mgr.expected_live_fp,
                "live_matches_base": bool(live_fp == base_fp),
                "live_matches_expected_effective": bool(live_fp == mgr.expected_live_fp),
                "base_snapshot_unchanged": bool(_fingerprint_w(mgr.base_tensors) == base_fp),
            },
            "base": {
                "base_key": mgr.base_key, "fingerprint": base_fp,
                "saved": True, "saved_on_disk": True,
                "parameter_bytes": (mgr.base_meta or {}).get("parameter_bytes"),
                "tensor_count": len(groups),
                "snapshot_bytes": (mgr.base_meta or {}).get("bytes"),
                "model_id": (mgr.base_meta or {}).get("model_id"),
                "saved_at": (mgr.base_meta or {}).get("saved_at"),
                "label": "immutable owner-private base snapshot saved as safe float32 safetensors",
            },
            "groups": group_rows,
            "selective": _selective_delta_summary(mgr, model),
            "adapters": adapter_summaries,
            "active": {
                "enabled_adapter_ids": sorted(aid for aid in mgr.enabled if aid in mgr.adapters),
                "selective_active": bool(mgr.selective_delta),
                "active_target_canonicals": sorted(active_targets),
                "recomposition_policy": "W_live = W_base + selective_delta + sum(enabled LoRA effective deltas); strict base off restores base bytes",
            },
            "counts": counts_for(mgr, model,
                                 adapter_id=next(iter(mgr.enabled), None) if mgr.enabled and not mgr.selective_delta else None,
                                 spec=mgr.selective_spec if mgr.selective_delta else None),
            "memory": memory_for(mgr, model),
            "history": copy.deepcopy(mgr.history[-16:]),
            "state_revision_adapt": int(mgr.revision),
            "last_mask_summary": copy.deepcopy(mgr.last_mask_summary),
            "labels": copy.deepcopy(LABELS),
        })
        return base_out


def definitions_payload() -> dict[str, Any]:
    eval_defs = EVALMOD.metric_definitions()
    return {
        "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
        "evaluation_definitions": copy.deepcopy(eval_defs.get("definitions") or {}),
        "definitions": {
            "trainable_selection": {
                "rule": "explicit selectors match canonical parameter groups; tied/shared-storage aliases resolve to one canonical storage tensor updated once",
                "layer_rates": "effective_lr = base_lr * schedule_factor * group_lr_multiplier * layer_rate(layer); non-layer tensors use layer_rates.default",
                "counts": "trainable_params counts unique canonical storage elements; tied aliases are not double-counted or updated twice",
            },
            "lora": {
                "factors": "A has shape [rank, in_features], B has shape [out_features, rank]",
                "delta": "effective delta = scale * (B @ A); during training dropout>0 uses a deterministic local generator on A with inverted scaling; inference delta has dropout off",
                "effective_weight": "W_live = W_base + effective_delta on targeted named linear projections; non-target tensors and W_base snapshot stay byte-identical",
                "zero_init": "init=zero sets B=0 (and any A) so effective delta is exactly 0 and live logits equal base logits",
                "validation": "targets must be named 2-D linear projections; non-linear, tied/shared-storage targets, quantized storage, out-of-range rank/dropout/scale and incompatible bases are rejected",
            },
            "masks": {
                "sources": "ticket 42 batch labels/loss_mask/roles plus ticket 43 label edits; padding, document boundaries and template tokens are never targetable",
                "assistant_only": "mask_mode=assistant supervises only assistant content targets inside chat segments; explicit mask_edits may ignore any supervised target or enable an eligible same-segment target",
            },
            "frozen_base": {
                "check": "before/after each update all non-selected canonical tensors and the immutable base snapshot are SHA-256 hashed over exact float32 bytes",
                "restore": "restore base copies the immutable base snapshot back into live W, clears selective deltas and disables adapters without deleting saved adapters",
            },
            "base_drift": {
                "weights": "delta_t = W_live - W_base; L2/max_abs/nonzero/relative norm derived from float32 tensors",
                "logits": "same probe text forwarded through base shadow and adapted shadow; max_abs/mean_abs/relative L2 and top-1 agreement reported",
                "heldout": "validation/test rows come only from CorpusStore.evaluation_rows; ticket 48 LossEngine + aggregate_records/metric definitions compute NLL/perplexity/top-k/calibration/bytes and paired example deltas/bootstrap",
            },
            "merge": {
                "copy": "merged copy writes current effective live weights as a standalone owner-private safe safetensors model directory; reload parity compares logits of the reloaded copy against live enabled outputs",
            },
            "export_import": {
                "format": "zip containing adapter.json and adapter.safetensors only; checksums, shapes, rank/config and active base binding are validated before import; no pickle/executable payloads",
            },
        },
        "labels": copy.deepcopy(LABELS),
    }


# -------------------------------------------------------------------- merge copy
def _read_model_text_file(model: Any, filename: str) -> bytes:
    path = getattr(model, "path", None)
    if path is None:
        raise _err("missing_model_files", "active model has no local checkpoint directory", status=409,
                   reason="missing_model_files")
    p = Path(path) / filename
    if p.is_symlink() or not p.is_file():
        raise _err("missing_model_files", f"active model checkpoint is missing {filename}", status=409,
                   reason="missing_model_files", file=filename)
    if p.stat().st_size > 64 * 1024 * 1024:
        raise _err("oversized", f"{filename} exceeds copy limit", status=413, reason="file_too_large", file=filename)
    return p.read_bytes()


def merge_copy(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    body = body if isinstance(body, Mapping) else {}
    name = _clean_name(body.get("name", "merged-model"), field="name", default="merged-model")
    probe_text = body.get("probe_text") if isinstance(body.get("probe_text"), str) and body.get("probe_text") else "The capital of France is Paris."
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        store = mgr.store
        _, groups, _ = _canonical_groups(model)
        copy_id = store._allocate_copy_id(name)
        staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(store.copies_dir)))
        try:
            os.chmod(staging, 0o700)
            config_bytes = _read_model_text_file(model, "config.json")
            tok_bytes = _read_model_text_file(model, "tokenizer.json")
            WSMOD._atomic_write(staging / "config.json", config_bytes, mode=0o600)
            WSMOD._atomic_write(staging / "tokenizer.json", tok_bytes, mode=0o600)
            model_tensors = {}
            for g in groups:
                can = str(g["canonical"])
                t = model.W[can].detach().to("cpu", torch.float32).contiguous().clone()
                for alias in g.get("aliases") or [can]:
                    model_tensors[str(alias)] = t.clone()
            # Save all live W keys (including any shared alias keys) exactly.
            sf_path = staging / "model.safetensors"
            save_file({k: v.detach().to("cpu", torch.float32).contiguous() for k, v in sorted(model_tensors.items())}, str(sf_path))
            os.chmod(sf_path, 0o600)
            _fsync_file(sf_path)
            wdigest = BUILDERMOD.weight_digest(model_tensors)
            provenance = {
                "schema": MERGED_SCHEMA, "version": MERGED_VERSION,
                "copy_id": copy_id, "name": name, "created_at": time.time(),
                "source_model_id": rt.model_id, "source_base_key": mgr.base_key,
                "source_base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                "source_live_fingerprint": _fingerprint_w(model.W),
                "enabled_adapters": sorted(aid for aid in mgr.enabled if aid in mgr.adapters),
                "selected_tensors": sorted(mgr.selective_delta.keys()),
                "weights_digest": wdigest,
                "config_digest": _sha256_bytes(config_bytes),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "files": [
                    {"name": "config.json", "bytes": len(config_bytes), "sha256": _sha256_bytes(config_bytes)},
                    {"name": "tokenizer.json", "bytes": len(tok_bytes), "sha256": _sha256_bytes(tok_bytes)},
                    {"name": "model.safetensors", "bytes": int(sf_path.stat().st_size), "sha256": _sha256_bytes(sf_path.read_bytes())},
                ],
                "labels": {
                    "copy": "standalone merged model copy; original base/model files and base snapshot are unchanged",
                    "text": "model copy contains config/tokenizer/model weights and numeric provenance only; no private corpus rows/prompts",
                    "loading": "reload with /api/model/swap using this copy_id; it becomes a new active model base",
                },
            }
            WSMOD._atomic_write(staging / "provenance.json", _json_bytes(provenance), mode=0o600)
            info = REGMOD.LocalModelRegistry().inspect_path(staging, model_id=copy_id)
            if not info.get("compatible"):
                reasons = info.get("reasons") or []
                first = reasons[0] if reasons else {"code": "incompatible_model", "message": "merged copy failed registry validation"}
                raise _err("invalid_model", f"merged copy failed validation: {first.get('message')}",
                           status=409, reason=str(first.get("code") or "invalid_model"), reasons=reasons)
            final = store.copies_dir / copy_id
            if final.exists() or final.is_symlink():
                raise _err("conflict", "merged copy id collided", status=409, reason="copy_exists")
            os.rename(staging, final)
            os.chmod(final, 0o700)
            staging = None
        except AdaptError:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        except Exception as exc:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            raise _err("save_failed", f"could not save merged copy: {type(exc).__name__}", status=500,
                       reason="save_failed") from None
        # Reload the new copy as a completely separate model and compare outputs.
        try:
            copy_model, copy_tok, copy_info = REGMOD.LocalModelRegistry().load_path(final, model_id=copy_id)
            live_lg = _logits_for(model, tok, probe_text)
            copy_lg = _logits_for(copy_model, copy_tok, probe_text)
            parity = _compare_logits(copy_lg, live_lg)
        except Exception as exc:
            shutil.rmtree(final, ignore_errors=True)
            raise _err("verify_failed", f"merged copy reload failed: {type(exc).__name__}", status=500,
                       reason="verify_failed") from None
        copy_summary = {
            "copy_id": copy_id, "name": name, "path_private": final.name,
            "weights_digest": wdigest,
            "enabled_adapters": provenance["enabled_adapters"],
            "selected_tensors": provenance["selected_tensors"],
            "files": provenance["files"],
            "load_via": {"endpoint": "/api/model/swap", "model_id": copy_id},
            "labels": provenance["labels"],
        }
        mgr.bump()
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "merged": True, "copy": copy_summary,
            "parity": {
                "available": True, "probe_text": probe_text,
                "merged_vs_enabled": parity,
                "exact_equal": bool(parity.get("exact_equal")),
                "max_abs_diff": float(parity.get("max_abs_diff") or 0.0),
                "note": "new standalone copy reloaded into a private shadow model and compared with live enabled outputs",
            },
            "active_unchanged": bool(_fingerprint_w(model.W) == provenance["source_live_fingerprint"]),
            "base_snapshot_bypassed": True,
            "state": state_payload(ws),
        }


def export_copy_zip(ws: Any, copy_id: str) -> bytes:
    store = AdapterStore(ws.workspace_dir)
    path = store.adapter_paths_for_copy(copy_id)
    files = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors", "provenance.json"):
        p = path / name
        if p.is_symlink() or not p.is_file():
            raise _err("corrupt_adapt_data", f"merged copy is missing {name}", status=409, reason="missing_file", file=name)
        files[name] = p.read_bytes()
    return _zip_files(files, prefix="")


def _zip_files(files: Mapping[str, bytes], prefix: str = "") -> bytes:
    total = sum(len(v) for v in files.values())
    if total > MAX_ZIP_UNCOMPRESSED:
        raise _err("oversized", "archive exceeds configured uncompressed limit", status=413,
                   reason="archive_too_large", max_bytes=MAX_ZIP_UNCOMPRESSED)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(str(name), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, files[name])
    return buf.getvalue()


# ------------------------------------------------------------ export / import
def export_adapter(ws: Any, adapter_id: str) -> dict[str, Any]:
    store = AdapterStore(ws.workspace_dir)
    aid = store.validate_adapter_id(adapter_id)
    meta, factors = store.load_adapter(aid)
    _, data_p = store.adapter_paths(aid)
    raw_tensors = data_p.read_bytes()
    if _sha256_bytes(raw_tensors) != meta.get("factors_sha256"):
        raise _err("corrupt_adapt_data", "stored adapter factors changed on disk", status=409, reason="checksum_mismatch")
    adapter_meta = copy.deepcopy(dict(meta))
    adapter_meta.pop("factors_sha256", None)
    adapter_meta.pop("factors_bytes", None)
    manifest = {
        "schema": ADAPTER_EXPORT_SCHEMA, "version": ADAPTER_EXPORT_VERSION,
        "format": "glassbox-lora-adapter-zip",
        "exported_at": time.time(),
        "adapter": adapter_meta,
        "base_binding": {
            "base_key": meta.get("base_key"), "base_fingerprint": meta.get("base_fingerprint"),
            "config_digest": meta.get("config_digest"),
            "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
        },
        "training": copy.deepcopy(meta.get("training") or {}),
        "files": [{"name": "adapter.safetensors", "bytes": len(raw_tensors),
                   "sha256": _sha256_bytes(raw_tensors)}],
        "text_included": False,
        "labels": {
            "contents": "adapter.json metadata and adapter.safetensors factors only; no corpus text, prompts or base weights are included",
            "reload": "import via /api/adapt/adapters/import on a model with a matching base binding",
        },
    }
    return {"manifest": manifest, "archive": _zip_files({"adapter.json": _json_bytes(manifest),
                                                         "adapter.safetensors": raw_tensors})}


def _read_zip_safe(raw: bytes) -> dict[str, bytes]:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise _err("invalid_request", "adapter archive is empty", reason="empty_upload")
    if len(raw) > MAX_ZIP_BYTES:
        raise _err("oversized", "adapter archive exceeds limit", status=413, reason="file_too_large", max_bytes=MAX_ZIP_BYTES)
    try:
        zf = zipfile.ZipFile(io.BytesIO(bytes(raw)), "r")
    except Exception as exc:
        raise _err("invalid_adapter_export", f"upload is not a readable zip archive: {type(exc).__name__}",
                   status=409, reason="invalid_zip") from None
    files: dict[str, bytes] = {}
    total = 0
    with zf:
        infos = zf.infolist()
        if len(infos) > 4:
            raise _err("invalid_adapter_export", "archive contains too many entries", status=409, reason="unexpected_file")
        for info in infos:
            name = info.filename
            if (not isinstance(name, str) or not name or "/" in name or "\\" in name or ".." in name
                    or name.startswith(".") or name != Path(name).name):
                raise _err("unsafe_path", "archive contains an unsafe path", status=409, reason="unsafe_path")
            if name not in ("adapter.json", "adapter.safetensors"):
                raise _err("invalid_adapter_export", f"unexpected file {name!r} in adapter archive", status=409,
                           reason="unexpected_file", file=name)
            if info.is_dir():
                raise _err("invalid_adapter_export", "archive must not contain directories", status=409, reason="invalid_zip")
            if name in files:
                raise _err("invalid_adapter_export", "archive contains duplicate entries", status=409, reason="invalid_zip")
            size = int(info.file_size)
            total += size
            if size > MAX_ZIP_UNCOMPRESSED or total > MAX_ZIP_UNCOMPRESSED:
                raise _err("oversized", "archive expands beyond configured limit", status=413, reason="file_too_large")
            try:
                data = zf.read(info)
            except Exception as exc:
                raise _err("invalid_adapter_export", "archive entry could not be read", status=409, reason="invalid_zip") from None
            if len(data) != size:
                raise _err("invalid_adapter_export", "archive entry size changed", status=409, reason="size_mismatch", file=name)
            if any(data.startswith(m) for m in _UNSAFE_MAGIC) or any(name.lower().endswith(ext) for ext in _UNSAFE_EXTS):
                raise _err("unsafe_payload", "pickle or executable payload is not accepted", status=409, reason="unsafe_payload")
            files[name] = data
    if "adapter.json" not in files:
        raise _err("invalid_adapter_export", "archive is missing adapter.json", status=409, reason="missing_file", file="adapter.json")
    if "adapter.safetensors" not in files:
        raise _err("invalid_adapter_export", "archive is missing adapter.safetensors", status=409, reason="missing_shard",
                   file="adapter.safetensors")
    return files


def import_adapter(ws: Any, raw: bytes, *, name_override: Any = None) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    files = _read_zip_safe(raw)
    manifest = _parse_safe_json(files["adapter.json"], label="adapter.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != ADAPTER_EXPORT_SCHEMA:
        raise _err("incompatible_adapter", "adapter archive schema is not supported", status=409,
                   reason="incompatible_schema", found_schema=(manifest or {}).get("schema") if isinstance(manifest, dict) else None)
    if isinstance(manifest.get("version"), bool) or manifest.get("version") != ADAPTER_EXPORT_VERSION:
        raise _err("incompatible_adapter", "adapter archive version is not supported", status=409,
                   reason="incompatible_version", found_version=manifest.get("version"))
    file_entries = manifest.get("files")
    if not isinstance(file_entries, list) or len(file_entries) != 1:
        raise _err("invalid_adapter_export", "adapter archive file manifest is malformed", status=409, reason="invalid_manifest")
    fe = file_entries[0]
    if not isinstance(fe, Mapping) or fe.get("name") != "adapter.safetensors":
        raise _err("invalid_adapter_export", "adapter archive file manifest is malformed", status=409, reason="invalid_manifest")
    try:
        fe_bytes = int(fe.get("bytes"))
    except Exception:
        raise _err("invalid_adapter_export", "adapter archive file size is malformed", status=409, reason="invalid_manifest") from None
    if fe_bytes != len(files["adapter.safetensors"]) or str(fe.get("sha256")) != _sha256_bytes(files["adapter.safetensors"]):
        raise _err("invalid_adapter_export", "adapter.safetensors checksum does not match manifest", status=409,
                   reason="checksum_mismatch", file="adapter.safetensors")
    exported = manifest.get("adapter")
    if not isinstance(exported, Mapping):
        raise _err("invalid_adapter_export", "adapter metadata is missing", status=409, reason="invalid_manifest")
    cfg_raw = exported.get("config")
    targets_raw = exported.get("targets")
    if not isinstance(cfg_raw, Mapping) or not isinstance(targets_raw, list):
        raise _err("invalid_adapter_export", "adapter config/targets are missing", status=409, reason="invalid_manifest")
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        base_bind = manifest.get("base_binding") if isinstance(manifest.get("base_binding"), Mapping) else {}
        # First verify base compatibility before loading any tensor into live state.
        for key, actual in (("base_key", mgr.base_key),):
            if str(base_bind.get(key)) != str(actual):
                raise _err("incompatible_model", "adapter was trained for a different base model",
                           status=409, reason="base_key_mismatch", expected=base_bind.get(key), active=actual)
        if str(base_bind.get("base_fingerprint")) != str((mgr.base_meta or {}).get("fingerprint")):
            raise _err("incompatible_model", "adapter base weights fingerprint does not match active base",
                       status=409, reason="base_fingerprint_mismatch")
        if str(base_bind.get("config_digest")) != str(compat.get("config_digest")):
            raise _err("incompatible_model", "adapter base config digest does not match active model",
                       status=409, reason="config_mismatch")
        if str(base_bind.get("tokenizer_fingerprint")) != str(compat.get("tokenizer_fingerprint")):
            raise _err("incompatible_model", "adapter tokenizer fingerprint does not match active tokenizer",
                       status=409, reason="tokenizer_mismatch")
        # Validate config against active model using normal creation rules.
        req_cfg = {
            "name": name_override if name_override is not None else (exported.get("name") or "imported-adapter"),
            "rank": cfg_raw.get("rank"), "alpha": cfg_raw.get("alpha"), "scale": cfg_raw.get("scale"),
            "dropout": cfg_raw.get("dropout"), "init": cfg_raw.get("init"), "seed": cfg_raw.get("seed", 42),
            "targets": cfg_raw.get("targets"), "layers": cfg_raw.get("layers"),
        }
        cfg = parse_lora_config(model, tok, req_cfg)
        exp_specs = {str(s.get("tensor")): s for s in targets_raw if isinstance(s, Mapping)}
        if set(exp_specs.keys()) != set(cfg["targets"]):
            raise _err("invalid_adapter_export", "adapter target list does not match active model",
                       status=409, reason="target_mismatch")
        for can, exp in exp_specs.items():
            new_shape = next((s["shape"] for s in cfg["target_specs"] if s["tensor"] == can), None)
            if list(exp.get("shape") or []) != list(new_shape or []):
                raise _err("invalid_adapter_export", f"adapter target shape for {can!r} does not match active model",
                           status=409, reason="shape_mismatch", tensor=can)
        # Load factor tensors from a temporary private file within adapt root; safe loader validates.
        tmp_dir = mgr.store.root
        mgr.store._check_root(create=True)
        tmp = tmp_dir / f".import-{uuid.uuid4().hex[:12]}"
        tmp.mkdir(mode=0o700, parents=False, exist_ok=True)
        try:
            st_path = tmp / "factors.safetensors"
            WSMOD._atomic_write(st_path, files["adapter.safetensors"], mode=0o600)
            tensors = _load_safetensors_checked(st_path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        factors: dict[str, dict[str, torch.Tensor]] = {}
        expected_keys: set[str] = set()
        rank = int(cfg["rank"])
        for spec in cfg["target_specs"]:
            can = str(spec["tensor"])
            ak, bk = f"A.{can}", f"B.{can}"
            expected_keys.add(ak); expected_keys.add(bk)
            A = tensors.get(ak); B = tensors.get(bk)
            shp = spec["shape"]
            if A is None or B is None or tuple(A.shape) != (rank, int(shp[1])) or tuple(B.shape) != (int(shp[0]), rank):
                raise _err("invalid_adapter_export", f"adapter factor shape mismatch for {can!r}", status=409,
                           reason="shape_mismatch", tensor=can)
            factors[can] = {"A": A.clone(), "B": B.clone()}
        if set(tensors.keys()) != expected_keys:
            raise _err("invalid_adapter_export", "adapter archive factor keys do not match targets", status=409,
                       reason="unexpected_tensor_keys")
        name = _clean_name(req_cfg["name"], field="name", default="imported-adapter")
        for rec in mgr.adapters.values():
            m = rec.get("meta") or {}
            if m.get("base_key") == mgr.base_key and str(m.get("name", "")).lower() == name.lower():
                raise _err("conflict", f"an adapter named {name!r} already exists for this base model",
                           status=409, reason="duplicate_adapter_name", name=name)
        if len(mgr.store.list_adapter_ids()) >= MAX_ADAPTERS:
            raise _err("quota_exceeded", f"adapter limit {MAX_ADAPTERS} reached", status=429, reason="adapter_quota_exceeded")
        aid = mgr.store._allocate_adapter_id()
        meta = {
            "adapter_id": aid, "name": name, "kind": "lora",
            "base_key": mgr.base_key,
            "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
            "config_digest": compat.get("config_digest"),
            "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
            "model_signature": copy.deepcopy(mgr.model_signature),
            "config": copy.deepcopy(cfg),
            "targets": copy.deepcopy(cfg["target_specs"]),
            "target_tensors": list(cfg["targets"]),
            "target_shapes": {s["tensor"]: list(s["shape"]) for s in cfg["target_specs"]},
            "created_at": time.time(), "updated_at": time.time(),
            "revision": int(exported.get("revision", 0) or 0),
            "step_count": int(exported.get("step_count", 0) or 0),
            "training": copy.deepcopy(exported.get("training") or {"updates": int(exported.get("step_count", 0) or 0), "history": []}),
            "imported_from": {"exported_at": manifest.get("exported_at"), "source_adapter_id": exported.get("adapter_id")},
            "labels": copy.deepcopy(LABELS),
        }
        stored = mgr.store.save_adapter(meta, factors)
        mgr.adapters[aid] = {"meta": stored, "factors": factors}
        mgr.bump()
        return {
            "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
            "imported": True, "adapter": _adapter_summary(mgr, model, tok, mgr.adapters[aid]),
            "active_unchanged": True, "enabled": False,
            "state": state_payload(ws),
        }


def adapter_delta(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        mgr, _ = _ensure_bound(ws, model, tok)
        out = _adapter_delta_window(mgr, model, body)
        rt_out = dict(out)
        rt_out.update({"model_revision": int(rt.model_revision),
                       "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
                       "model_version": int(getattr(model, "version", 0) or 0),
                       "base_key": mgr.base_key})
        return rt_out


# --------------------------------------------------- held-out quality & drift
def _metrics_summary(scored: Mapping[str, Any]) -> dict[str, Any]:
    m = scored.get("metrics") or {}
    cov = scored.get("coverage") or {}
    return {
        "available": bool(m.get("nll_mean") is not None),
        "token_count": int(m.get("token_count") or 0),
        "effective_count": _finite_float(m.get("effective_count")),
        "skipped_count": int(m.get("skipped_count") or 0),
        "nll_mean": _finite_float(m.get("nll_mean")),
        "nats": _finite_float(m.get("nats")),
        "perplexity": _finite_float(m.get("perplexity")),
        "perplexity_overflow": bool(m.get("perplexity_overflow")),
        "top_k_accuracy": copy.deepcopy(m.get("top_k_accuracy") or {}),
        "exact_match": copy.deepcopy(m.get("exact_match") or {}),
        "calibration": {
            "available": bool((m.get("calibration") or {}).get("available")),
            "ece": (m.get("calibration") or {}).get("ece"),
            "mce": (m.get("calibration") or {}).get("mce"),
            "bins": (m.get("calibration") or {}).get("bins"),
        },
        "bits_per_byte": _finite_float(cov.get("bits_per_byte")),
        "bytes": {
            "available": bool(cov.get("available")),
            "reason": cov.get("reason"),
            "scored_utf8_bytes": cov.get("scored_utf8_bytes"),
            "bits_per_byte": _finite_float(cov.get("bits_per_byte")),
            "content_only": copy.deepcopy(cov.get("content_only") or {}),
        },
        "loss_engine_agreement": copy.deepcopy(scored.get("engine_agreement")),
        "windows_evaluated": len(scored.get("window_meta") or []),
        "limited_subset": bool(scored.get("limited_subset")),
        "raw_metrics": {
            "nll_mean": _finite_float(m.get("nll_mean")),
            "perplexity": _finite_float(m.get("perplexity")),
            "top_1_accuracy": (m.get("top_k_accuracy") or {}).get("1"),
            "token_count": m.get("token_count"),
            "effective_count": m.get("effective_count"),
        },
    }


def _paired_record_study(base_scored: Mapping[str, Any], adapt_scored: Mapping[str, Any],
                         *, resamples: int, seed: int) -> dict[str, Any]:
    base_recs = {(int(r["example"]), int(r["position"])): r for r in (base_scored.get("records") or [])}
    adapt_recs = {(int(r["example"]), int(r["position"])): r for r in (adapt_scored.get("records") or [])}
    keys = sorted(set(base_recs.keys()) & set(adapt_recs.keys()))
    if not keys:
        return {"available": False, "reason": "no_aligned_scored_tokens", "token_pairs": 0,
                "paired": None, "worst_regressions": [], "worst_improvements": [],
                "labels": {"deltas": "candidate (adapted) minus base; negative NLL delta means improvement"}}
    token_deltas = []
    by_example: dict[int, list[float]] = {}
    worst_reg: list[dict[str, Any]] = []
    worst_imp: list[dict[str, Any]] = []
    improved_tokens = regressed_tokens = tied_tokens = 0
    for e, p in keys:
        b = base_recs[(e, p)]; a = adapt_recs[(e, p)]
        if int(b.get("label", -1)) != int(a.get("label", -2)):
            continue
        d = float(a["nll"]) - float(b["nll"])
        token_deltas.append(d)
        by_example.setdefault(e, []).append(d)
        rec = {
            "example": int(e), "position": int(p), "row_id": b.get("row_id"),
            "window_index": b.get("window_index"), "label_id": b.get("label"),
            "nll_base": float(b["nll"]), "nll_adapted": float(a["nll"]), "delta_nll": d,
            "base_pred": b.get("pred"), "adapted_pred": a.get("pred"),
            "base_rank": b.get("rank"), "adapted_rank": a.get("rank"),
            "role": b.get("role"),
        }
        if d < -1e-12:
            improved_tokens += 1
        elif d > 1e-12:
            regressed_tokens += 1
        else:
            tied_tokens += 1
        worst_reg.append(rec); worst_imp.append(rec)
    if not token_deltas:
        return {"available": False, "reason": "labels_disagree_or_no_token_pairs", "token_pairs": 0,
                "paired": None, "worst_regressions": [], "worst_improvements": []}
    ex_deltas = [sum(v) / len(v) for _e, v in sorted(by_example.items())]
    boot = EVALMOD._paired_bootstrap(ex_deltas, resamples=int(resamples), seed=int(seed))
    worst_reg.sort(key=lambda r: (-float(r["delta_nll"]), int(r["example"]), int(r["position"])))
    worst_imp.sort(key=lambda r: (float(r["delta_nll"]), int(r["example"]), int(r["position"])))
    return {
        "available": True,
        "token_pairs": len(token_deltas),
        "example_count": len(ex_deltas),
        "token_delta_mean": sum(token_deltas) / len(token_deltas),
        "improved_tokens": improved_tokens,
        "regressed_tokens": regressed_tokens,
        "tied_tokens": tied_tokens,
        "paired": boot,
        "worst_regressions": worst_reg[:8],
        "worst_improvements": worst_imp[:8],
        "labels": {
            "deltas": "candidate (adapted) minus base: delta_nll < 0 means adaptation reduced NLL",
            "alignment": "paired only when both models scored the same (example,position,label_id) on the same held-out rows/config",
            "uncertainty": "deterministic paired bootstrap over aligned example mean deltas using isolated random.Random(seed)",
        },
    }


def _weight_drift_summary(mgr: AdaptManager, model: Any) -> dict[str, Any]:
    _, groups, _ = _canonical_groups(model)
    changed: list[dict[str, Any]] = []
    total_params = 0
    changed_params = 0
    delta_sq = 0.0
    base_sq = 0.0
    max_abs = 0.0
    for g in groups:
        can = str(g["canonical"])
        base = _base_canonical(mgr, can).detach().to(torch.float32)
        cur = model.W[can].detach().to(torch.float32)
        d = cur - base
        numel = int(base.numel())
        total_params += numel
        nz = int((d != 0).sum().item())
        changed_params += nz
        l2 = float(torch.linalg.vector_norm(d.to(torch.float64)).item())
        b_l2 = float(torch.linalg.vector_norm(base.to(torch.float64)).item())
        ma = float(d.abs().max().item()) if numel else 0.0
        delta_sq += l2 * l2
        base_sq += b_l2 * b_l2
        max_abs = max(max_abs, ma)
        if nz > 0:
            changed.append({
                "tensor": can, "kind": g.get("kind"), "layer": int(g.get("layer", -1)),
                "shape": [int(x) for x in base.shape], "numel": numel,
                "changed_values": nz, "delta_l2": l2, "delta_max_abs": ma,
                "relative_l2": (l2 / max(b_l2, 1e-30)),
            })
    changed.sort(key=lambda x: (-float(x["delta_l2"]), str(x["tensor"])))
    delta_l2 = math.sqrt(delta_sq)
    base_l2 = math.sqrt(base_sq)
    return {
        "changed_tensors": len(changed),
        "total_tensors": len(groups),
        "changed_params": int(changed_params),
        "total_params": int(total_params),
        "delta_l2": delta_l2,
        "delta_max_abs": max_abs,
        "base_l2": base_l2,
        "relative_l2": (delta_l2 / max(base_l2, 1e-30)),
        "per_tensor": changed[:32],
        "bound_to": {"base_key": mgr.base_key, "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                     "live_fingerprint": _fingerprint_w(model.W)},
        "labels": {
            "derived": "weight drift compares live effective weights against immutable base snapshot (float32 deltas)",
            "scope": "per_tensor list is bounded to the 32 largest delta-L2 changed canonical tensors",
        },
    }


def evaluate_drift(ws: Any, body: Mapping[str, Any], corpus_store: Any, vocab_store: Any,
                   batch_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    try:
        split_req = EVALMOD._parse_split_request(body)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    dataset_id = split_req.get("dataset_id")
    if not dataset_id:
        raise _err("invalid_request", "dataset_id is required", reason="missing_field", field="dataset_id")
    try:
        metric_opts = EVALMOD._parse_metric_options(body, default_samples=False)
        metric_opts["include_samples"] = False
        cfg_req = EVALMOD._resolve_eval_config(body.get("config"))
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    resamples_raw = body.get("bootstrap_resamples", 200)
    if not _is_int(resamples_raw) or int(resamples_raw) < 10 or int(resamples_raw) > 1000:
        raise _err("invalid_request", "bootstrap_resamples must be an integer in [10, 1000]",
                   reason="invalid_config", field="bootstrap_resamples")
    seed_raw = body.get("uncertainty_seed", 42)
    if not _is_int(seed_raw) or int(seed_raw) < 0:
        raise _err("invalid_request", "uncertainty_seed must be a non-negative integer",
                   reason="invalid_config", field="uncertainty_seed")
    resamples = int(resamples_raw)
    boot_seed = int(seed_raw)
    probe_text = body.get("probe_text") if isinstance(body.get("probe_text"), str) and body.get("probe_text") else "The capital of France is Paris."
    split = split_req["split"]
    with ws.model_lock:
        mgr, compat = _ensure_bound(ws, model, tok)
        _, groups, _ = _canonical_groups(model)
        rng_before = torch.get_rng_state().clone()
        live_fp_before = _fingerprint_w(model.W)
        model_version_before = int(getattr(model, "version", 0) or 0)
        state_rev_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        try:
            fetched = EVALMOD._fetch_split_rows(corpus_store, dataset_id=str(dataset_id),
                                                expected_revision=split_req.get("expected_revision"), split=split)
        except EVALMOD.EvalError as exc:
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        dataset_meta = {
            "dataset_id": fetched.get("dataset_id") or dataset_id,
            "dataset_revision": int(fetched.get("dataset_revision") or 0),
            "dataset_fingerprint": fetched.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
            "split_counts": copy.deepcopy(fetched.get("split_counts")),
            "expected_revision": split_req.get("expected_revision"),
            "split": split,
            "source": fetched.get("source"),
            "uses": fetched.get("uses"),
            "note": fetched.get("note"),
        }
        base_shadow = _shadow_from_w(model, mgr.base_tensors, groups)
        adapted_shadow = _shadow_from_w(model, model.W, groups)
        base_subject = {
            "kind": "adapt_base", "checkpoint_id": f"base:{mgr.base_key}",
            "name": "base snapshot", "weights_digest": (mgr.base_meta or {}).get("fingerprint"),
            "live_weight_fingerprint": _fingerprint_w(base_shadow.W),
            "architecture_class": "decoder", "model_class": type(model).__name__,
            "family": getattr(model, "family", None), "adapter_id": getattr(model, "adapter_id", None),
            "base_key": mgr.base_key, "labels": {"source": "immutable base snapshot loaded into private shadow model"},
        }
        adapt_subject = {
            "kind": "adapt_effective", "checkpoint_id": f"adapted:{mgr.base_key}:{mgr.revision}",
            "name": "adapted effective model", "weights_digest": _fingerprint_w(model.W),
            "live_weight_fingerprint": _fingerprint_w(adapted_shadow.W),
            "architecture_class": "decoder", "model_class": type(model).__name__,
            "family": getattr(model, "family", None), "adapter_id": getattr(model, "adapter_id", None),
            "base_key": mgr.base_key,
            "enabled_adapters": sorted(aid for aid in mgr.enabled if aid in mgr.adapters),
            "selective_targets": sorted(mgr.selective_delta.keys()),
            "labels": {"source": "private shadow copy of current live effective weights; evaluation never mutates live model"},
        }
        base_ctx = {"model": base_shadow, "tok": tok, "subject": base_subject}
        adapt_ctx = {"model": adapted_shadow, "tok": tok, "subject": adapt_subject}
        unavailable = not bool(fetched.get("available"))
        if unavailable:
            base_out = {
                "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
                "available": False, "reason": fetched.get("reason") or "empty_evaluation_split",
                "dataset": dataset_meta,
                "split": {
                    "name": split, "heldout": split in ("validation", "test"),
                    "explicit_final_test": split == "test",
                    "final_test_confirmed": bool(split_req.get("confirm_final_test")),
                    "purpose": ("explicit final test" if split == "test" else
                                "validation tuning/selection" if split == "validation" else "fit diagnostic only"),
                },
                "base_subject": base_subject, "adapted_subject": adapt_subject,
                "base_quality": None, "adapted_quality": None, "paired": None,
                "base_drift": {"weights": _weight_drift_summary(mgr, model)},
                "config": copy.deepcopy(cfg_req),
                "evaluation_definitions_url": "/api/adapt/definitions",
                "labels": copy.deepcopy(LABELS),
            }
        else:
            rows = fetched.get("rows") or []
            scored_base = None
            scored_adapt = None
            last_exc = None
            for label, ctx in (("base", base_ctx), ("adapted", adapt_ctx)):
                try:
                    engine = EVALMOD._loss_engine_for(ctx, corpus_store=corpus_store, vocab_store=vocab_store,
                                                       batch_store=batch_store)
                    scored = EVALMOD._evaluate_rows_with_engine(
                        engine=engine, subject=ctx, tok=tok, rows=rows, split=split,
                        cfg_req=cfg_req, metric_opts=copy.deepcopy(metric_opts),
                        dataset_meta=copy.deepcopy(dataset_meta), input_mode="dataset",
                    )
                    if label == "base":
                        scored_base = scored
                    else:
                        scored_adapt = scored
                except EVALMOD.EvalError as exc:
                    last_exc = exc
                    break
                except LOSSMOD.LossError as exc:
                    last_exc = EVALMOD._wrap_loss_error(exc)
                    break
            if last_exc is not None or scored_base is None or scored_adapt is None:
                raise _err(last_exc.code if last_exc else "evaluation_failed",
                           last_exc.message if last_exc else "evaluation failed",
                           status=last_exc.status if last_exc else 500,
                           **copy.deepcopy(last_exc.details if last_exc else {}))
            base_quality = _metrics_summary(scored_base)
            adapt_quality = _metrics_summary(scored_adapt)
            paired_tokens = _paired_record_study(scored_base, scored_adapt,
                                                 resamples=resamples, seed=boot_seed)
            nll_delta = (float(adapt_quality["nll_mean"]) - float(base_quality["nll_mean"])
                         if base_quality["nll_mean"] is not None and adapt_quality["nll_mean"] is not None else None)
            ppl_base = base_quality["perplexity"]; ppl_ad = adapt_quality["perplexity"]
            ppl_ratio = (float(ppl_ad) / float(ppl_base)) if (ppl_base and ppl_ad is not None and float(ppl_base) > 0) else None
            base_lg = _logits_for(base_shadow, tok, probe_text)
            adapt_lg = _logits_for(adapted_shadow, tok, probe_text)
            logits_cmp = _compare_logits(adapt_lg, base_lg)
            top_base = base_lg.argmax(dim=-1)
            top_adapt = adapt_lg.argmax(dim=-1)
            top1_agree = float((top_base == top_adapt).to(torch.float32).mean().item()) if top_base.numel() else None
            logits_drift = {
                "available": bool(logits_cmp.get("available")),
                "probe_text": probe_text,
                "comparison": logits_cmp,
                "top1_agreement": top1_agree,
                "top1_changed_positions": int((top_base != top_adapt).sum().item()) if top_base.numel() else 0,
                "token_positions": int(top_base.numel()),
                "labels": {"derived": "base shadow vs adapted shadow logits on the same probe text; top1 agreement is derived from argmax token ids"},
            }
            weight_drift = _weight_drift_summary(mgr, model)
            base_out = {
                "ok": True, "schema": ADAPT_SCHEMA, "version": ADAPT_VERSION,
                "available": True, "reason": None,
                "dataset": dataset_meta,
                "split": {
                    "name": split, "heldout": split in ("validation", "test"),
                    "explicit_final_test": split == "test",
                    "final_test_confirmed": bool(split_req.get("confirm_final_test")),
                    "purpose": ("explicit final test (requires confirmation and is recorded in the workspace final-test ledger)" if split == "test" else
                                "validation held-out split (may guide tuning/selection)" if split == "validation" else
                                "train split fit diagnostic (not held-out)"),
                    "label": ("confirmed final test is recorded in the ticket-48 workspace final-test ledger" if split == "test" else
                              "validation tuning and explicit final test are kept separate; train is not held-out evidence"),
                },
                "base_subject": base_subject, "adapted_subject": adapt_subject,
                "base_quality": base_quality, "adapted_quality": adapt_quality,
                "comparison": {
                    "available": bool(nll_delta is not None),
                    "delta_nll_adapted_minus_base": nll_delta,
                    "delta_perplexity": ((float(ppl_ad) - float(ppl_base)) if ppl_base is not None and ppl_ad is not None else None),
                    "perplexity_ratio_adapted_over_base": ppl_ratio,
                    "delta_top1_accuracy": (
                        (float((adapt_quality["top_k_accuracy"] or {}).get("1")) - float((base_quality["top_k_accuracy"] or {}).get("1")))
                        if (base_quality["top_k_accuracy"] or {}).get("1") is not None
                        and (adapt_quality["top_k_accuracy"] or {}).get("1") is not None else None),
                    "delta_bits_per_byte": (
                        (float(adapt_quality["bits_per_byte"]) - float(base_quality["bits_per_byte"]))
                        if base_quality["bits_per_byte"] is not None and adapt_quality["bits_per_byte"] is not None else None),
                    "negative_delta_nll_is_improvement": True,
                    "label": "derived comparison of paired held-out evaluation metrics; negative NLL/BPB delta means improvement",
                },
                "paired": paired_tokens,
                "base_drift": {
                    "weights": weight_drift,
                    "logits": logits_drift,
                    "labels": {"base": "base snapshot and live effective weights are compared as authoritative float32 tensors"},
                },
                "config": {
                    **copy.deepcopy(scored_adapt.get("resolved_config") or cfg_req),
                    "evaluation_config": metric_opts,
                    "objective": scored_adapt.get("objective"),
                    "mode": "eval",
                    "source": "ticket 48 LossEngine/aggregate_records/metric definitions on private shadow models",
                },
                "examples_fingerprint": scored_adapt.get("examples_fingerprint"),
                "evaluation_definitions_url": "/api/adapt/definitions",
                "labels": copy.deepcopy(LABELS),
            }
        rng_after = torch.get_rng_state()
        live_fp_after = _fingerprint_w(model.W)
        state_rev_after = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        base_out.update({
            "workspace_id": ws.id,
            "model_revision": int(rt.model_revision),
            "state_revision": state_rev_before,
            "model_version": model_version_before,
            "adapt_state_revision": int(mgr.revision),
            "bindings": {
                "base_key": mgr.base_key,
                "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                "live_fingerprint": live_fp_before,
                "enabled_adapter_ids": sorted(aid for aid in mgr.enabled if aid in mgr.adapters),
                "selective_targets": sorted(mgr.selective_delta.keys()),
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "dataset_revision": dataset_meta.get("dataset_revision"),
                "evaluation_rows_fingerprint": dataset_meta.get("evaluation_rows_fingerprint"),
                "examples_fingerprint": base_out.get("examples_fingerprint"),
                "evaluation_definitions_url": "/api/adapt/definitions",
            },
            "live_state_safety": {
                "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
                "live_weights_unchanged": bool(live_fp_before == live_fp_after),
                "model_version_unchanged": bool(model_version_before == int(getattr(model, "version", 0) or 0)),
                "state_revision_unchanged": bool(state_rev_before == state_rev_after),
                "live_fingerprint_before": live_fp_before, "live_fingerprint_after": live_fp_after,
                "label": "evaluation ran on private shadow copies only; live weights, RNG, model version and session revision are unchanged",
            },
            "evaluation_definitions_url": "/api/adapt/definitions",
            "labels": copy.deepcopy(LABELS),
        })
        if base_out.get("available") and split == "test" and bool(split_req.get("confirm_final_test")):
            # Reuse ticket 48's owner-private workspace final-test ledger so adapt test exposure
            # is visible alongside checkpoint evaluation history. Provenance is numeric/opaque only.
            enabled_ids = sorted(aid for aid in mgr.enabled if aid in mgr.adapters)
            b_top1 = (base_quality.get("top_k_accuracy") or {}).get("1")
            a_top1 = (adapt_quality.get("top_k_accuracy") or {}).get("1")
            provenance = {
                "source": "adapt_evaluate",
                "model_id": rt.model_id,
                "model_revision": int(rt.model_revision),
                "state_revision": int(state_rev_before),
                "model_version": int(model_version_before),
                "adapt_state_revision": int(mgr.revision),
                "base_key": mgr.base_key,
                "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                "base_weights_digest": base_subject.get("weights_digest"),
                "live_fingerprint": live_fp_before,
                "adapted_weights_digest": adapt_subject.get("weights_digest"),
                "enabled_adapter_ids": enabled_ids,
                "selective_targets": sorted(mgr.selective_delta.keys()),
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
            }
            summary = {
                "nll_mean": adapt_quality.get("nll_mean"),
                "top1_accuracy": a_top1,
                "bits_per_byte": adapt_quality.get("bits_per_byte"),
                "windows_evaluated": adapt_quality.get("windows_evaluated"),
                "base_nll_mean": base_quality.get("nll_mean"),
                "adapted_nll_mean": adapt_quality.get("nll_mean"),
                "delta_nll_adapted_minus_base": nll_delta,
                "base_top1_accuracy": b_top1,
                "adapted_top1_accuracy": a_top1,
                "base_bits_per_byte": base_quality.get("bits_per_byte"),
                "adapted_bits_per_byte": adapt_quality.get("bits_per_byte"),
                "paired_available": bool(paired_tokens.get("available")),
                "source": "adapt_evaluate",
                "model_revision": int(rt.model_revision),
                "state_revision": int(state_rev_before),
                "model_version": int(model_version_before),
                "adapt_state_revision": int(mgr.revision),
                "base_key": mgr.base_key,
                "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                "live_fingerprint": live_fp_before,
                "enabled_adapter_ids": enabled_ids,
                "selective_targets": sorted(mgr.selective_delta.keys()),
                "provenance": provenance,
            }
            checkpoint_ids = [str(base_subject.get("checkpoint_id")), str(adapt_subject.get("checkpoint_id"))]
            checkpoint_ids.extend([f"adapter:{aid}" for aid in enabled_ids])
            try:
                final_entry = EVALMOD.EvalStore(ws.workspace_dir).record_final_test(
                    run_id=f"adapt-{uuid.uuid4().hex[:12]}",
                    checkpoint_ids=checkpoint_ids,
                    dataset=dataset_meta,
                    split="test",
                    summary=summary,
                    record_type="adapt_evaluate",
                )
            except EVALMOD.EvalError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            base_out["final_test_record"] = final_entry
            base_out["final_test_ledger"] = {
                "recorded": True,
                "ledger": "ticket-48 owner-private workspace final_tests.json",
                "entry": copy.deepcopy(final_entry),
                "run_id": final_entry.get("run_id"),
                "source": "adapt_evaluate",
                "base_key": mgr.base_key,
                "base_fingerprint": (mgr.base_meta or {}).get("fingerprint"),
                "live_fingerprint": live_fp_before,
                "enabled_adapter_ids": enabled_ids,
                "no_private_text": True,
                "label": "confirmed adapt test evaluation exposure appended to the shared evaluation final-test ledger",
            }
        else:
            base_out["final_test_ledger"] = {
                "recorded": False,
                "reason": "not_test_split" if split != "test" else "evaluation_unavailable_or_unconfirmed",
                "label": "only successful confirmed split=test adapt evaluations are appended to the shared final-test ledger",
            }
        return base_out


# ----------------------------------------------------- v1 /api/train extension
def _token_losses_plain(model: Any, ids: Sequence[int]) -> list[float]:
    T = len(ids)
    with torch.no_grad():
        out = model.forward(torch.tensor([list(ids)]), torch.arange(T).float(), logits="all")
        lp = torch.log_softmax(out.logits[0, :-1], -1)
        loss = -lp.gather(1, torch.tensor(list(ids)[1:])[:, None]).squeeze(1)
    return loss.tolist()


def _v1_preview(tok: Any, text: str, prompt_text: str | None, only_last: bool) -> tuple[dict[str, Any], list[int]]:
    ids = [int(x) for x in tok.encode(text)]
    if len(ids) < 2:
        raise _err("invalid_request", "need at least 2 tokens", status=400, reason="need_two_tokens")
    T = len(ids)
    prompt_len = len(tok.encode(prompt_text)) if prompt_text else 0
    mask = [1] * (T - 1)
    if prompt_len:
        for p in range(min(max(0, prompt_len - 1), len(mask))):
            mask[p] = 0
    if only_last:
        mask[:-1] = [0] * (len(mask) - 1)
    labels = [BATCHMOD.IGNORE_INDEX] * T
    shifted: list[int | None] = [None] * T
    ignored = ["none"] * T
    roles = ["document"] * T
    for p in range(T):
        if p == T - 1:
            ignored[p] = "end_of_sequence"
            continue
        shifted[p] = int(ids[p + 1])
        if mask[p]:
            labels[p] = int(ids[p + 1])
        else:
            ignored[p] = "prompt_or_only_last_mask"
    preview = {
        "batch_index": 0, "epoch": 0, "batch_in_epoch": 0, "partial": False, "ends_epoch": False,
        "shape": [1, T], "shape_full": [1, T], "microbatch_size": 1, "sequence_length": T,
        "input_ids": [list(ids)], "labels": [labels], "loss_mask": [[int(x) for x in mask] + [0]],
        "shifted_target_ids": [shifted],
        "attention_mask": [[1] * T], "visible_keys": [list(range(1, T + 1))],
        "position_ids": [list(range(T))], "segment_ids": [[0] * T], "roles": [roles],
        "supervised_count": int(sum(mask)), "supervised_counts": [int(sum(mask))],
        "total_positions": T, "real_positions": T, "padding_positions": 0,
        "config": {"chat_loss": "all"},
        "examples": [{
            "index": 0, "row_ids": ["v1-text"],
            "input_ids": list(ids), "labels": labels, "loss_mask": [int(x) for x in mask] + [0],
            "shifted_target_ids": shifted, "ignored_reasons": ignored, "target_roles": roles,
            "roles": roles, "token_kinds": ["content"] * T, "position_ids": list(range(T)),
            "segment_ids": [0] * T, "source_row_ids": ["v1-text"] * T,
            "source_stream_indices": list(range(T)), "visible_keys": list(range(1, T + 1)),
            "attention_mask": [1] * T, "segments": [{"segment_id": 0, "row_id": "v1-text",
            "is_chat": False, "source_kind": "document", "position_start": 0, "position_end": T,
            "token_count": T, "dropped_tokens": 0, "role_counts": {"document": T}}],
            "role_summary": {"document": T}, "ignored_reason_summary": {"none": T - 1 - (T - 1 - sum(mask)),
                                                                        "end_of_sequence": 1},
            "supervised_count": int(sum(mask)), "real_tokens": T, "padding_tokens": 0,
        }],
    }
    return preview, ids


def _v1_loss(shadow: Any, tok: Any, preview: Mapping[str, Any]) -> tuple[torch.Tensor, float, int]:
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The \\.grad attribute of a Tensor that is not a leaf Tensor is being accessed")
            out = LOSSMOD.compute_loss_bundle(
                shadow, tok, preview, objective="causal", mode="train", smoothing=0.0,
                dropout_prob=0.0, dropout_seed=0, include_gradients=False,
            )
    except LOSSMOD.LossError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    loss = (out.get("_raw") or {}).get("total_loss_tensor")
    red = out.get("reduction") or {}
    if bool((out.get("empty_batch") or {}).get("is_empty")) or loss is None or not isinstance(loss, torch.Tensor):
        raise _err("empty_batch", "no supervised mask position remains for v1 training", status=409, reason="empty_batch")
    lv = _finite_float(red.get("total_loss"))
    if lv is None:
        raise _err("nonfinite_loss", "v1 training loss is non-finite; no update applied", status=409, reason="nonfinite_loss")
    return loss, lv, int(red.get("active_count") or 0)


def _v1_opt_cfg(optimizer: str, lr: float) -> dict[str, Any]:
    if isinstance(optimizer, bool) or not isinstance(optimizer, str) or optimizer.lower() not in ("adam", "adamw", "sgd"):
        raise _err("invalid_request", "optimizer must be 'adam', 'adamw' or 'sgd'", reason="invalid_config", field="optimizer")
    lr_f = _finite_float(lr)
    if lr_f is None or lr_f <= 0:
        raise _err("invalid_request", "lr must be finite and > 0", reason="invalid_config", field="lr")
    opt = "sgd" if optimizer.lower() == "sgd" else "adamw"
    return {
        "optimizer": opt, "lr": float(lr_f), "momentum": 0.0, "betas": [0.9, 0.999],
        "eps": 1e-8, "weight_decay": 0.0, "clip_norm": None,
        "schedule": {"type": "constant", "warmup_steps": 0, "total_steps": None, "min_lr_ratio": 0.0},
        "accumulation_steps": 1,
    }


def train_v1(model: Any, tok: Any, session: Any, text: str, *, steps: int = 10, lr: float = 1e-4,
             scope: str = "all", layer: int | None = None, optimizer: str = "adam",
             only_last: bool = False, prompt_text: str | None = None,
             trainable_groups: Any = None, targets: Any = None, groups: Any = None,
             layer_rates: Any = None, layer_lr_multipliers: Any = None,
             lora: Any = None, adapter_name: str | None = None, exclude: Any = None,
             clip_norm: float | None = None, weight_decay: float = 0.0) -> dict[str, Any]:
    """Real selective / LoRA-enabled v1 training extension (legacy path kept separate)."""
    if not _is_int(steps) or int(steps) < 1 or int(steps) > 1000:
        raise _err("invalid_request", "steps must be an integer in [1, 1000]", reason="invalid_config", field="steps")
    steps = int(steps)
    compat = _require_compatible(model, tok)
    _, groups_meta, by_can = _canonical_groups(model)
    preview, ids = _v1_preview(tok, text, prompt_text, bool(only_last))
    preview["examples"][0]["ignored_reason_summary"] = {
        "none": int(sum(1 for p in range(len(ids) - 1) if preview["loss_mask"][0][p])),
        "prompt_or_only_last_mask": int(sum(1 for p in range(len(ids) - 1) if not preview["loss_mask"][0][p])),
        "end_of_sequence": 1,
    }
    opt_cfg = _v1_opt_cfg(optimizer, lr)
    if clip_norm is not None:
        cf = _finite_float(clip_norm)
        if cf is None or cf <= 0:
            raise _err("invalid_request", "clip_norm must be finite > 0", reason="invalid_config", field="clip_norm")
        opt_cfg["clip_norm"] = float(cf)
    wd = _finite_float(weight_decay)
    if wd is None or wd < 0:
        raise _err("invalid_request", "weight_decay must be finite >= 0", reason="invalid_config", field="weight_decay")
    opt_cfg["weight_decay"] = float(wd)
    before_losses = _token_losses_plain(model, ids)
    tokens_text = [tok.text(i) for i in ids]
    t0 = time.time()
    use_lora = lora is not None and lora is not False
    if use_lora:
        lora_req = copy.deepcopy(dict(lora)) if isinstance(lora, Mapping) else {}
        if adapter_name is not None:
            lora_req["name"] = adapter_name
        elif "name" not in lora_req:
            lora_req["name"] = "v1-lora"
        cfg = parse_lora_config(model, tok, lora_req)
        target_canon = [str(s["tensor"]) for s in cfg["target_specs"]]
        frozen = [str(g["canonical"]) for g in groups_meta if str(g["canonical"]) not in set(target_canon)]
        frozen_before = _frozen_digest(model, frozen)
        base_target = {can: model.W[can].detach().to(torch.float32).clone() for can in target_canon}
        base_digest_before = _tensor_map_digest(base_target)
        factors = init_lora_factors(cfg)
        layer_rates_parsed = _parse_layer_rates(layer_rates if layer_rates is not None else layer_lr_multipliers,
                                                int(getattr(model, "L", 0) or 0))
        moments: dict[str, dict[str, Any]] = {}
        losses: list[float] = []
        gnorms: list[float] = []
        per_step = []
        scale = float(cfg["scale"])
        rank = int(cfg["rank"])
        dropout = float(cfg["dropout"])
        seed_base = int(cfg.get("seed", 42))
        # Build shadow by temporarily swapping target weights to expressions during loss call.
        old_refs: dict[str, torch.Tensor] = {}
        for step_i in range(steps):
            leaves: list[torch.Tensor] = []
            leaf_keys: list[tuple[str, str]] = []
            exprs: dict[str, torch.Tensor] = {}
            for idx, spec in enumerate(cfg["target_specs"]):
                can = str(spec["tensor"])
                A = factors[can]["A"].detach().clone().requires_grad_(True)
                B = factors[can]["B"].detach().clone().requires_grad_(True)
                if dropout > 0.0:
                    dseed = (seed_base + step_i * 1000003 + idx * 97) & ((1 << 63) - 1)
                    gen = torch.Generator().manual_seed(dseed)
                    dmask = (torch.rand(A.shape, generator=gen, dtype=torch.float32) >= dropout).to(torch.float32)
                    A_eff = A * dmask / (1.0 - dropout)
                else:
                    A_eff = A
                exprs[can] = base_target[can] + scale * (B @ A_eff)
                leaves.extend([A, B])
                leaf_keys.extend([(can, "A"), (can, "B")])
            old_refs = {}
            for can, expr in exprs.items():
                g = by_can[can]
                for alias in g.get("aliases") or [can]:
                    old_refs[str(alias)] = model.W[str(alias)]
                    model.W[str(alias)] = expr
            try:
                loss_t, loss_v, active_n = _v1_loss(model, tok, preview)
                try:
                    grads_t = torch.autograd.grad(loss_t, leaves, allow_unused=True)
                except Exception as exc:
                    raise _err("backward_failed", f"v1 LoRA autograd failed: {type(exc).__name__}", status=500,
                               reason="backward_failed") from None
            finally:
                for alias, ref in old_refs.items():
                    model.W[alias] = ref
            grads: dict[str, torch.Tensor] = {}
            missing = []
            for (can, which), leaf, g in zip(leaf_keys, leaves, grads_t):
                key = f"{which}|{can}"
                if g is None:
                    missing.append(key)
                    grads[key] = torch.zeros_like(leaf.detach(), dtype=torch.float32)
                else:
                    gf = g.detach().to("cpu", torch.float32).contiguous()
                    if not bool(torch.isfinite(gf).all().item()):
                        raise _err("nonfinite_gradient", f"v1 LoRA gradient for {which} on {can} is non-finite",
                                   status=409, reason="nonfinite_gradient", tensor=can)
                    grads[key] = gf
            try:
                clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
            except OPTMOD.OptimizerError as exc:
                raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
            step_per_factor = []
            for idx, spec in enumerate(cfg["target_specs"]):
                can = str(spec["tensor"])
                lr_layer = float(opt_cfg["lr"]) * _layer_rate_for(layer_rates_parsed, int(spec.get("layer", -1)))
                for which in ("A", "B"):
                    key = f"{which}|{can}"
                    st = _stage_optimizer_update(factors[can][which], clipped["clipped_grads"][key], lr_layer,
                                                 opt_cfg, moments.get(key))
                    factors[can][which] = st["weight_after"]
                    moments[key] = st["state_after"]
                    step_per_factor.append({"tensor": can, "factor": which, "scheduled_lr": lr_layer,
                                            "grad_l2": st["grad_l2"], "update_l2": st["update_l2"]})
            losses.append(loss_v); gnorms.append(float(clipped["global_grad_norm"]))
            per_step.append({"step": step_i + 1, "loss": loss_v, "grad_norm": float(clipped["global_grad_norm"]),
                             "active_count": active_n, "factors": step_per_factor, "gradient_missing": missing})
        # Commit final effective target weights into the live v1 model (only intended target tensors).
        final_effective = {}
        for spec in cfg["target_specs"]:
            can = str(spec["tensor"])
            final_effective[can] = (base_target[can] + _lora_delta(factors, can, scale)).detach().to(torch.float32).contiguous()
        for can, eff in final_effective.items():
            _assign_group(model, by_can[can], eff)
            _sync_modified(model, by_can[can])
        if session is not None and hasattr(session, "weights_changed"):
            session.weights_changed()
        frozen_after = _frozen_digest(model, frozen)
        base_digest_after = _tensor_map_digest(base_target)
        after_losses = _token_losses_plain(model, ids)
        deltas = _lora_delta_summary(cfg, factors)
        return {
            "mode": "v2_lora_v1", "losses": losses, "grad_norms": gnorms, "before": before_losses,
            "after": after_losses, "tokens": tokens_text,
            "params": int(cfg["factor_params"]), "total_params": int(cfg["total_params"]),
            "n_tensors": len(target_canon), "factor_tensors": len(target_canon) * 2,
            "seconds": time.time() - t0,
            "counts": {"trainable_params": int(cfg["factor_params"]), "total_params": int(cfg["total_params"]),
                       "trainable_tensors": len(target_canon) * 2, "total_tensors": int(compat["total_tensors"]),
                       "trainable_fraction": float(cfg["trainable_fraction"]),
                       "frozen_params": int(cfg["total_params"]) - int(cfg["factor_params"])},
            "lora": {
                "name": cfg.get("name"), "rank": rank, "alpha": cfg.get("alpha"), "scale": scale,
                "scale_derivation": cfg.get("scale_derivation"), "dropout": dropout, "init": cfg.get("init"),
                "targets": list(target_canon), "config": copy.deepcopy(cfg),
                "effective_deltas": deltas, "steps": per_step,
                "base_target_unchanged": bool(base_digest_before == base_digest_after),
                "base_target_digest": base_digest_before,
                "labels": {"factors": "trained low-rank factors A/B from real autograd; final effective delta merged into target live weights",
                           "base": "base_target copies remain unchanged; only target live weights and frozen non-target check are used in v1"},
            },
            "frozen_check": {
                "unchanged": bool(frozen_before["digest"] == frozen_after["digest"]),
                "before": frozen_before, "after": frozen_after,
                "frozen_tensor_count": int(frozen_before["tensor_count"]),
                "frozen_bytes": int(frozen_before["bytes"]),
            },
            "layer_rates": copy.deepcopy(layer_rates_parsed),
            "labels": {"authoritative": "v1 extended training uses the same Python/PyTorch loss, gradient and ticket-45 optimizer math as v2 adaptation"},
        }
    # selective full fine-tune on explicit groups/targets or legacy scope
    req: dict[str, Any] = {"scope": scope, "layer": layer}
    if groups is not None:
        req["groups"] = groups
    elif trainable_groups is not None:
        req["trainable_groups"] = trainable_groups
    elif targets is not None:
        req["targets"] = targets
    if exclude is not None:
        req["exclude"] = exclude
    if layer_rates is not None:
        req["layer_rates"] = layer_rates
    if layer_lr_multipliers is not None:
        req["layer_lr_multipliers"] = layer_lr_multipliers
    explicit_selector = groups is not None or trainable_groups is not None or targets is not None
    if explicit_selector:
        req.pop("scope", None)
        req.pop("layer", None)
    spec = resolve_trainable_spec(model, req, include_legacy_scope=not explicit_selector)
    target_canon = list(spec["targets"])
    detail_by = {str(d["canonical"]): d for d in spec["groups"]}
    frozen = list(spec.get("frozen") or [])
    frozen_before = _frozen_digest(model, frozen)
    # working shadow starts from live weights; only target canonical weights change.
    work = {str(k): v.detach().to(torch.float32).contiguous().clone() for k, v in model.W.items()}
    # preserve shared alias objects so tied aliases stay linked while working.
    work = _clone_w_groups(model.W, groups_meta)
    shadow = _shadow_from_w(model, work, groups_meta)
    moments: dict[str, dict[str, Any]] = {}
    losses: list[float] = []
    gnorms: list[float] = []
    per_step = []
    for step_i in range(steps):
        for can in target_canon:
            shadow.W[can].requires_grad_(True)
        try:
            loss_t, loss_v, active_n = _v1_loss(shadow, tok, preview)
            targets_t = [shadow.W[can] for can in target_canon]
            try:
                grads_t = torch.autograd.grad(loss_t, targets_t, allow_unused=True)
            except Exception as exc:
                raise _err("backward_failed", f"v1 selective autograd failed: {type(exc).__name__}", status=500,
                           reason="backward_failed") from None
        finally:
            for can in target_canon:
                try:
                    shadow.W[can].requires_grad_(False)
                except Exception:
                    pass
        grads = {}
        missing = []
        for can, g in zip(target_canon, grads_t):
            if g is None:
                missing.append(can)
                grads[can] = torch.zeros_like(shadow.W[can].detach(), dtype=torch.float32)
            else:
                gf = g.detach().to("cpu", torch.float32).contiguous()
                if not bool(torch.isfinite(gf).all().item()):
                    raise _err("nonfinite_gradient", f"v1 selective gradient for {can} is non-finite",
                               status=409, reason="nonfinite_gradient", tensor=can)
                grads[can] = gf
        try:
            clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
        except OPTMOD.OptimizerError as exc:
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        step_params = []
        for can in target_canon:
            detail = detail_by.get(can) or {"layer": int(by_can[can].get("layer", -1)), "effective_lr_multiplier": 1.0,
                                            "lr_multiplier": 1.0, "layer_rate": 1.0}
            lr_eff = float(opt_cfg["lr"]) * float(detail.get("effective_lr_multiplier", 1.0))
            st = _stage_optimizer_update(shadow.W[can].detach(), clipped["clipped_grads"][can], lr_eff,
                                         opt_cfg, moments.get(can))
            new_w = st["weight_after"]
            # update all alias entries in shadow to one shared leaf
            gmeta = by_can[can]
            new_leaf = new_w.detach().to(torch.float32).contiguous()
            for alias in gmeta.get("aliases") or [can]:
                shadow.W[str(alias)] = new_leaf
            moments[can] = st["state_after"]
            step_params.append({"canonical": can, "scheduled_lr": lr_eff,
                                "layer_rate": float(detail.get("layer_rate", 1.0)),
                                "lr_multiplier": float(detail.get("lr_multiplier", 1.0)),
                                "grad_l2": st["grad_l2"], "update_l2": st["update_l2"]})
        losses.append(loss_v); gnorms.append(float(clipped["global_grad_norm"]))
        per_step.append({"step": step_i + 1, "loss": loss_v, "grad_norm": float(clipped["global_grad_norm"]),
                         "active_count": active_n, "params": step_params, "gradient_missing": missing})
    # Commit final target weights into the real live model only.
    for can in target_canon:
        _assign_group(model, by_can[can], shadow.W[can].detach())
        _sync_modified(model, by_can[can])
    if session is not None and hasattr(session, "weights_changed"):
        session.weights_changed()
    frozen_after = _frozen_digest(model, frozen)
    if frozen_before["digest"] != frozen_after["digest"]:
        raise _err("frozen_mutation", "frozen tensor bytes changed unexpectedly", status=500, reason="frozen_mutation")
    after_losses = _token_losses_plain(model, ids)
    counts = spec["counts"]
    return {
        "mode": "v2_selective_v1", "losses": losses, "grad_norms": gnorms, "before": before_losses,
        "after": after_losses, "tokens": tokens_text, "params": int(counts["trainable_params"]),
        "n_tensors": int(counts["trainable_tensors"]), "seconds": time.time() - t0,
        "total_params": int(counts["total_params"]),
        "counts": {"trainable_params": int(counts["trainable_params"]), "total_params": int(counts["total_params"]),
                   "trainable_tensors": int(counts["trainable_tensors"]), "total_tensors": int(counts["total_tensors"]),
                   "trainable_fraction": float(counts["trainable_fraction"]),
                   "frozen_params": int(counts["frozen_params"]), "frozen_tensors": int(counts["frozen_tensors"])},
        "trainable_spec": copy.deepcopy(spec),
        "layer_rates": copy.deepcopy(spec["layer_rates"]),
        "steps": per_step,
        "frozen_check": {
            "unchanged": bool(frozen_before["digest"] == frozen_after["digest"]),
            "before": frozen_before, "after": frozen_after,
            "frozen_tensor_count": int(frozen_before["tensor_count"]),
            "frozen_bytes": int(frozen_before["bytes"]),
        },
        "labels": {"authoritative": "v1 selective training uses explicit groups/tied aliases/layer rates via the shared ticket-49 Python/PyTorch engine; v1 result shape preserved"},
    }


__all__ = [
    "ADAPT_SCHEMA", "ADAPT_VERSION", "ADAPTER_SCHEMA", "ADAPTER_VERSION",
    "AdaptError", "AdapterStore", "LABELS",
    "state_payload", "definitions_payload", "mask_preview", "create_adapter",
    "enable_adapter", "delete_adapter", "reload_adapter", "restore_base",
    "train_request", "adapter_delta", "merge_copy", "export_adapter",
    "import_adapter", "export_copy_zip", "evaluate_drift", "train_v1",
    "resolve_trainable_spec", "parse_lora_config", "init_lora_factors",
    "copy_path_for_model", "copy_provenance", "validate_adapter_id",
    "validate_copy_id", "counts_for", "memory_for",
]


def validate_adapter_id(raw: Any) -> str:
    return AdapterStore.validate_adapter_id(raw)


def validate_copy_id(raw: Any) -> str:
    return AdapterStore.validate_copy_id(raw)

