"""Ticket 31 · private workspace ownership and local file isolation.

Everything in this module is independent from the model math.  It provides:

* opaque workspace / file identifiers and strict safe-filename validation,
* a bounded, atomic, root-confined local file store (JSON metadata, no pickle),
* safe directory removal used when an abandoned workspace expires.

Workspace runtimes themselves (model, tokenizer, session, managers, controls and
notebook jobs) are owned by the server's workspace registry.  Keeping the file
store here makes it directly testable without loading a model.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

WORKSPACE_SCHEMA = "glassbox.v2.workspace"
WORKSPACE_VERSION = 1
FILE_SCHEMA = "glassbox.v2.workspace-file"
FILE_VERSION = 1

WORKSPACE_ID_RE = re.compile(r"^ws-[A-Za-z0-9_-]{16,64}$")
OWNER_CAPABILITY_RE = re.compile(r"^own-[A-Za-z0-9_-]{20,80}$")
FILE_ID_RE = re.compile(r"^file-[0-9a-f]{24}$")
OWNER_SCHEMA = "glassbox.v2.owner"
OWNER_VERSION = 1
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()+\-\[\]]{0,127}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Pickle / Python / native executable formats are never accepted as uploads.
# Files are also stored as opaque data (never imported or executed).
_UNSAFE_EXTENSIONS = {
    ".py", ".pyw", ".pyc", ".pyo", ".pyd", ".pyi",
    ".pkl", ".pickle", ".dill", ".pt", ".pth", ".ckpt", ".joblib",
    ".sh", ".bash", ".zsh", ".fish", ".ksh", ".csh",
    ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".wsf", ".wsh",
    ".so", ".dylib", ".dll", ".exe", ".com", ".msi", ".scr", ".pif", ".elf",
    ".jar", ".class", ".wasm",
}
_UNSAFE_MAGIC = (
    b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"\x80\x06",  # pickle protocols
    b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
    b"MZ",  # PE/DOS executable
)
_MAX_TTL_SECONDS = 31_536_000.0  # one year explicit upper bound


class WorkspaceError(Exception):
    """Structured workspace/file failure (safe to serialize to the client)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = dict(details)
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400,
         reason: str | None = None, **details: Any) -> WorkspaceError:
    return WorkspaceError(code, message, status=status, reason=reason, **details)


def env_int(name: str, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        value = int(default)
    else:
        try:
            value = int(str(raw).strip())
        except Exception:
            raise _err("invalid_config", f"{name} must be an integer", status=500, reason="invalid_config")
    value = max(int(minimum), int(value))
    if maximum is not None:
        value = min(int(maximum), value)
    return value


def env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        value = float(default)
    else:
        try:
            value = float(str(raw).strip())
        except Exception:
            raise _err("invalid_config", f"{name} must be a number", status=500, reason="invalid_config")
    if not math.isfinite(value):
        raise _err("invalid_config", f"{name} must be finite", status=500, reason="invalid_config")
    return max(float(minimum), float(value))


def new_workspace_id() -> str:
    return f"ws-{secrets.token_urlsafe(18)}"


def new_owner_capability() -> str:
    """Opaque persistent owner capability (only stored client-side in an HttpOnly cookie)."""
    return f"own-{secrets.token_urlsafe(24)}"


def validate_owner_capability(token: Any) -> str:
    if not isinstance(token, str) or not OWNER_CAPABILITY_RE.match(token):
        raise _err("invalid_owner", "owner capability is not valid", status=403, reason="invalid_owner")
    return token


def owner_storage_id(capability: str) -> str:
    """Non-reversible directory key for a capability (capability itself is never written to disk)."""
    return hashlib.sha256(str(capability).encode("ascii")).hexdigest()[:32]


def validate_workspace_id(token: Any) -> str:
    if not isinstance(token, str) or not WORKSPACE_ID_RE.match(token):
        raise _err("invalid_workspace", "workspace id is not a valid opaque token",
                   status=400, reason="invalid_workspace_id")
    if ".." in token or "/" in token or "\\" in token:
        raise _err("unsafe_path", "workspace id contains an unsafe path", reason="unsafe_path")
    return token


def validate_file_id(file_id: Any) -> str:
    if not isinstance(file_id, str) or not FILE_ID_RE.match(file_id):
        raise _err("invalid_request", "file id is not a valid opaque id",
                   status=400, reason="invalid_file_id")
    if ".." in file_id or "/" in file_id or "\\" in file_id:
        raise _err("unsafe_path", "file id contains an unsafe path", reason="unsafe_path")
    return file_id


def safe_filename(raw: Any) -> str:
    """Validate a display filename; reject traversal, control chars and executable types."""
    if not isinstance(raw, str):
        raise _err("invalid_request", "filename must be a string", reason="invalid_filename")
    name = raw.strip()
    if not name or len(name) > 128:
        raise _err("invalid_request", "filename must be 1..128 characters", reason="invalid_filename")
    if _CTRL_RE.search(name):
        raise _err("invalid_request", "filename contains control characters", reason="invalid_filename")
    if name.startswith("/") or name.startswith("\\") or re.match(r"^[A-Za-z]:[\\/]", name):
        raise _err("unsafe_path", "filename contains an absolute path", reason="unsafe_path")
    if "/" in name or "\\" in name or ".." in name:
        raise _err("unsafe_path", "filename contains a path traversal or separator", reason="unsafe_path")
    if name in (".", "..") or name.startswith("."):
        raise _err("unsafe_path", "hidden filenames are not accepted", reason="unsafe_path")
    if not _SAFE_NAME_RE.match(name):
        raise _err("invalid_request", "filename contains unsupported characters", reason="invalid_filename")
    ext = Path(name).suffix.lower()
    if ext in _UNSAFE_EXTENSIONS:
        raise _err("unsafe_content", f"file type {ext!r} is not accepted (no executable or pickle uploads)",
                   reason="executable_payload")
    low = name.lower()
    if any(tok in low for tok in ("javascript:", "data:text/html", "<script")):
        raise _err("unsafe_content", "filename contains an executable payload", reason="executable_payload")
    return name


def check_upload_content(data: bytes) -> None:
    if not isinstance(data, (bytes, bytearray)):
        raise _err("invalid_request", "file content must be bytes", reason="invalid_content")
    raw = bytes(data)
    if raw.startswith(b"#!"):
        raise _err("unsafe_content", "script payloads are not accepted", reason="executable_payload")
    for magic in _UNSAFE_MAGIC:
        if raw.startswith(magic):
            raise _err("unsafe_content", "pickle or executable payloads are not accepted",
                       reason="executable_payload")
    try:
        head = raw[:4096].decode("utf-8", "ignore").lower()
    except Exception:
        head = ""
    if "<script" in head or "javascript:" in head:
        raise _err("unsafe_content", "executable HTML/script payloads are not accepted",
                   reason="executable_payload")


def sanitize_content_type(raw: Any) -> str:
    if not isinstance(raw, str):
        return "application/octet-stream"
    value = raw.strip().lower()
    if not value or len(value) > 100 or _CTRL_RE.search(value):
        return "application/octet-stream"
    if not re.match(r"^[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+$", value):
        return "application/octet-stream"
    return value


def _atomic_write(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write a file atomically in its parent directory (temp + fsync + replace)."""
    parent = path.parent
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".part", dir=str(parent))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        try:
            os.chmod(path, mode)
        except Exception:
            pass
        try:
            dfd = os.open(str(parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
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


def remove_tree_within(path: str | Path, root: str | Path) -> None:
    """Remove a workspace directory/file only if it lies inside the configured root.

    Symlinks are unlinked, never followed.  Raises WorkspaceError on escape.
    """
    root_p = Path(root)
    try:
        root_r = root_p.resolve()
    except Exception:
        root_r = root_p.absolute()
    p = Path(path)
    if p.is_symlink():
        parent = p.parent.resolve()
        if parent != root_r and root_r not in parent.parents:
            raise _err("unsafe_path", "refusing to remove a symlink outside the configured root",
                       reason="unsafe_path")
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        return
    if not p.exists():
        return
    try:
        pr = p.resolve()
    except Exception:
        raise _err("unsafe_path", "cannot resolve workspace path", reason="unsafe_path")
    if pr != root_r and root_r not in pr.parents:
        raise _err("unsafe_path", "refusing to remove a path outside the configured root",
                   reason="unsafe_path")
    if pr.is_dir():
        shutil.rmtree(pr)
    else:
        pr.unlink()


class WorkspaceFileStore:
    """Private per-workspace artifact store with opaque IDs and bounded uploads."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_files: int | None = None,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
        default_ttl_seconds: float | None = None,
    ):
        self.root = Path(root)
        self.max_files = int(max_files if max_files is not None else env_int("LAB_WORKSPACE_MAX_FILES", 64, minimum=1))
        self.max_file_bytes = int(max_file_bytes if max_file_bytes is not None else env_int("LAB_MAX_FILE_BYTES", 5 * 1024 * 1024, minimum=1))
        if default_ttl_seconds is None:
            default_ttl_seconds = env_float("LAB_FILE_TTL_SECONDS", 86400.0, minimum=1.0)
        self.default_ttl_seconds = float(default_ttl_seconds)
        self.max_total_bytes = int(max_total_bytes if max_total_bytes is not None else env_int("LAB_WORKSPACE_MAX_BYTES", 20 * 1024 * 1024, minimum=1))
        self.files_dir = self.root / "files"
        self._lock = threading.RLock()

    # -------------------------------------------------------------- safe paths
    def _check_root(self) -> Path:
        root = self.root
        if root.is_symlink() or root.parent.is_symlink():
            raise _err("unsafe_path", "workspace file root must not be a symlink", reason="unsafe_path")
        root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(root, 0o700)
        except Exception:
            pass
        if root.is_symlink():
            raise _err("unsafe_path", "workspace file root must not be a symlink", reason="unsafe_path")
        files = self.files_dir
        if files.is_symlink():
            raise _err("unsafe_path", "workspace files directory must not be a symlink", reason="unsafe_path")
        files.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(files, 0o700)
        except Exception:
            pass
        if files.is_symlink():
            raise _err("unsafe_path", "workspace files directory must not be a symlink", reason="unsafe_path")
        root_r = root.resolve()
        files_r = files.resolve()
        if files_r != root_r and root_r not in files_r.parents:
            raise _err("unsafe_path", "workspace files directory escaped its configured root", reason="unsafe_path")
        return files_r

    def _safe_path(self, files_r: Path, filename: str) -> Path:
        if "/" in filename or "\\" in filename or ".." in filename or filename.startswith("."):
            raise _err("unsafe_path", "unsafe file path", reason="unsafe_path")
        p = self.files_dir / filename
        if p.is_symlink():
            raise _err("unsafe_path", "file path must not be a symlink", reason="unsafe_path")
        try:
            parent_r = p.parent.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve file path", reason="unsafe_path")
        if parent_r != files_r:
            raise _err("unsafe_path", "file path escaped the workspace root", reason="unsafe_path")
        return p

    def _meta_path(self, files_r: Path, file_id: str) -> Path:
        validate_file_id(file_id)
        return self._safe_path(files_r, f"{file_id}.json")

    def _data_path(self, files_r: Path, file_id: str) -> Path:
        validate_file_id(file_id)
        return self._safe_path(files_r, f"{file_id}.bin")

    # -------------------------------------------------------------- metadata
    @staticmethod
    def _public(meta: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "schema": FILE_SCHEMA,
            "version": FILE_VERSION,
            "id": meta["file_id"],
            "file_id": meta["file_id"],
            "name": meta["name"],
            "size": int(meta["size"]),
            "sha256": meta["sha256"],
            "content_type": meta.get("content_type") or "application/octet-stream",
            "created_at": meta["created_at"],
            "updated_at": meta.get("updated_at", meta["created_at"]),
            "expires_at": meta.get("expires_at"),
            "retention": meta.get("retention") or ("expires" if meta.get("expires_at") is not None else "forever"),
            "labels": {
                "storage": "private owner file (opaque id, mode 0600, atomic write)",
                "retention": "Lifetime is exactly expires_at (or none if forever); idle live-runtime expiry never shortens it.",
                "content": "Stored bytes are opaque data; never deserialized, imported, executed or fetched remotely.",
            },
        }

    def _load_meta(self, files_r: Path, file_id: str) -> dict[str, Any]:
        p = self._meta_path(files_r, file_id)
        if p.is_symlink():
            raise _err("unsafe_path", "metadata file must not be a symlink", reason="unsafe_path")
        try:
            raw = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise _err("not_found", "file not found", status=404, reason="unknown_file", file_id=file_id)
        except Exception:
            raise _err("not_found", "file not found", status=404, reason="unknown_file", file_id=file_id)
        if len(raw.encode("utf-8")) > 64 * 1024:
            raise _err("corrupt_file", "stored file metadata is too large", status=409, reason="corrupt_file", file_id=file_id)
        try:
            meta = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception:
            raise _err("corrupt_file", "stored file metadata is not valid JSON", status=409, reason="corrupt_file", file_id=file_id)
        if not isinstance(meta, dict) or meta.get("schema") != FILE_SCHEMA or int(meta.get("version", 0)) != FILE_VERSION:
            raise _err("corrupt_file", "unsupported file metadata schema", status=409, reason="corrupt_file", file_id=file_id)
        if meta.get("file_id") != file_id:
            raise _err("corrupt_file", "file metadata id mismatch", status=409, reason="corrupt_file", file_id=file_id)
        try:
            safe_filename(meta.get("name"))
            size = int(meta.get("size"))
            if size < 0 or size > self.max_file_bytes:
                raise ValueError("size")
            digest = str(meta.get("sha256") or "")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("digest")
            created = float(meta.get("created_at"))
            if not math.isfinite(created):
                raise ValueError("created")
            exp = meta.get("expires_at")
            if exp is not None:
                exp = float(exp)
                if not math.isfinite(exp):
                    raise ValueError("expires")
        except Exception:
            raise _err("corrupt_file", "stored file metadata failed validation", status=409, reason="corrupt_file", file_id=file_id)
        return meta

    def _delete_files(self, files_r: Path, file_id: str) -> None:
        for path in (self._data_path(files_r, file_id), self._meta_path(files_r, file_id)):
            if path.is_symlink():
                raise _err("unsafe_path", "refusing to delete a symlinked workspace file", reason="unsafe_path")
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _purge_expired_meta(self, files_r: Path, meta: Mapping[str, Any], now: float, file_id: str) -> bool:
        exp = meta.get("expires_at")
        if exp is not None and now >= float(exp):
            self._delete_files(files_r, file_id)
            return True
        return False

    def _list_meta(self, files_r: Path, *, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else float(now)
        out: list[dict[str, Any]] = []
        if not self.files_dir.is_dir():
            return out
        if self.files_dir.is_symlink():
            raise _err("unsafe_path", "workspace files directory must not be a symlink", reason="unsafe_path")
        try:
            entries = sorted(self.files_dir.iterdir())
        except Exception:
            return out
        for p in entries:
            if not p.is_file() or p.is_symlink() or p.suffix != ".json":
                continue
            fid = p.stem
            if not FILE_ID_RE.match(fid):
                continue
            try:
                meta = self._load_meta(files_r, fid)
            except WorkspaceError:
                continue
            if self._purge_expired_meta(files_r, meta, now, fid):
                continue
            out.append(meta)
        out.sort(key=lambda m: (float(m.get("created_at") or 0), str(m.get("file_id"))), reverse=True)
        return out

    # -------------------------------------------------------------- public ops
    def list_files(self) -> dict[str, Any]:
        with self._lock:
            if not self.root.exists() and not self.root.is_symlink():
                metas: list[dict[str, Any]] = []
            else:
                files_r = self._check_root()
                metas = self._list_meta(files_r)
            total = sum(int(m.get("size") or 0) for m in metas)
            return {
                "ok": True,
                "schema": FILE_SCHEMA,
                "version": FILE_VERSION,
                "files": [self._public(m) for m in metas],
                "count": len(metas),
                "total_bytes": total,
                "quota": {
                    "max_files": self.max_files,
                    "max_file_bytes": self.max_file_bytes,
                    "max_total_bytes": self.max_total_bytes,
                    "default_ttl_seconds": self.default_ttl_seconds,
                },
                "labels": {
                    "isolation": "Only files owned by the current private workspace are listed.",
                    "retention": "Files expire at expires_at; set retention explicitly or delete/export them.",
                },
            }

    def summary(self) -> dict[str, Any]:
        try:
            data = self.list_files()
            return {
                "count": data["count"],
                "total_bytes": data["total_bytes"],
                "quota": data["quota"],
            }
        except WorkspaceError:
            raise
        except Exception:
            return {
                "count": 0,
                "total_bytes": 0,
                "quota": {
                    "max_files": self.max_files,
                    "max_file_bytes": self.max_file_bytes,
                    "max_total_bytes": self.max_total_bytes,
                    "default_ttl_seconds": self.default_ttl_seconds,
                },
            }

    def upload(
        self,
        name: Any,
        data: bytes,
        *,
        content_type: Any = None,
        ttl_seconds: Any = None,
        ttl_provided: bool = False,
        expires_at: Any = None,
    ) -> dict[str, Any]:
        safe = safe_filename(name)
        raw = bytes(data)
        if len(raw) > self.max_file_bytes:
            raise _err("oversized", f"file is {len(raw)} bytes; limit is {self.max_file_bytes}",
                       status=413, reason="file_too_large", bytes=len(raw), max_bytes=self.max_file_bytes)
        check_upload_content(raw)
        now = time.time()
        if expires_at is not None:
            try:
                exp = float(expires_at)
            except Exception:
                raise _err("invalid_request", "expires_at must be a number", reason="invalid_retention")
            if not math.isfinite(exp):
                raise _err("invalid_request", "expires_at must be finite", reason="invalid_retention")
            expires = exp
        elif ttl_provided and ttl_seconds is None:
            expires = None
        elif ttl_seconds is not None:
            try:
                ttl = float(ttl_seconds)
            except Exception:
                raise _err("invalid_request", "ttl_seconds must be a number", reason="invalid_retention")
            if not math.isfinite(ttl) or ttl < 0 or ttl > _MAX_TTL_SECONDS:
                raise _err("invalid_request", "ttl_seconds must be between 0 and one year", reason="invalid_retention")
            expires = now + ttl
        else:
            expires = now + self.default_ttl_seconds
        with self._lock:
            files_r = self._check_root()
            existing = self._list_meta(files_r, now=now)
            if len(existing) >= self.max_files:
                raise _err("oversized", f"workspace file limit reached ({self.max_files})",
                           status=413, reason="file_quota_exceeded", max_files=self.max_files)
            total = sum(int(m.get("size") or 0) for m in existing)
            if total + len(raw) > self.max_total_bytes:
                raise _err("oversized", "workspace storage quota exceeded", status=413,
                           reason="workspace_quota_exceeded", used_bytes=total, max_total_bytes=self.max_total_bytes)
            file_id = ""
            for _ in range(8):
                cand = f"file-{secrets.token_hex(12)}"
                mp = self._meta_path(files_r, cand)
                dp = self._data_path(files_r, cand)
                if not mp.exists() and not dp.exists() and not mp.is_symlink() and not dp.is_symlink():
                    file_id = cand
                    break
            if not file_id:
                raise _err("busy", "could not allocate a unique file id", status=503, reason="file_id_collision")
            explicit_retention = bool(ttl_provided or expires_at is not None)
            retention_kind = "forever" if expires is None else ("explicit" if explicit_retention else "default")
            meta = {
                "schema": FILE_SCHEMA,
                "version": FILE_VERSION,
                "file_id": file_id,
                "name": safe,
                "size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "content_type": sanitize_content_type(content_type),
                "created_at": now,
                "updated_at": now,
                "expires_at": expires,
                "retention": retention_kind,
            }
            meta_bytes = json.dumps(meta, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            data_path = self._data_path(files_r, file_id)
            meta_path = self._meta_path(files_r, file_id)
            wrote_data = False
            try:
                _atomic_write(data_path, raw)
                wrote_data = True
                _atomic_write(meta_path, meta_bytes)
            except WorkspaceError:
                if wrote_data:
                    try:
                        data_path.unlink()
                    except Exception:
                        pass
                raise
            except Exception as exc:
                if wrote_data:
                    try:
                        data_path.unlink()
                    except Exception:
                        pass
                raise _err("write_failed", f"could not store file atomically: {type(exc).__name__}",
                           status=500, reason="write_failed")
            return self._public(meta)

    def read_file(self, file_id: Any) -> tuple[dict[str, Any], bytes]:
        fid = validate_file_id(file_id)
        with self._lock:
            files_r = self._check_root()
            now = time.time()
            meta = self._load_meta(files_r, fid)
            if self._purge_expired_meta(files_r, meta, now, fid):
                raise _err("not_found", "file expired", status=404, reason="file_expired", file_id=fid)
            data_path = self._data_path(files_r, fid)
            if data_path.is_symlink():
                raise _err("unsafe_path", "file must not be a symlink", reason="unsafe_path")
            try:
                raw = data_path.read_bytes()
            except FileNotFoundError:
                raise _err("corrupt_file", "stored file content is missing", status=409, reason="missing_content", file_id=fid)
            if len(raw) != int(meta["size"]) or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
                raise _err("corrupt_file", "stored file failed integrity verification",
                           status=409, reason="corrupt_file", file_id=fid)
            return self._public(meta), raw

    def delete_file(self, file_id: Any) -> dict[str, Any]:
        fid = validate_file_id(file_id)
        with self._lock:
            files_r = self._check_root()
            now = time.time()
            meta = self._load_meta(files_r, fid)
            if self._purge_expired_meta(files_r, meta, now, fid):
                return {"ok": True, "deleted": True, "file_id": fid, "already_expired": True}
            self._delete_files(files_r, fid)
            return {"ok": True, "deleted": True, "file_id": fid, "name": meta.get("name")}

    def set_retention(self, file_id: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "retention body must be an object", reason="invalid_retention")
        allowed = {"ttl_seconds", "expires_at"}
        unknown = set(body.keys()) - allowed
        if unknown:
            raise _err("invalid_request", f"unknown retention field(s): {', '.join(sorted(unknown))}",
                       reason="invalid_retention")
        if "ttl_seconds" not in body and "expires_at" not in body:
            raise _err("invalid_request", "provide ttl_seconds or expires_at", reason="invalid_retention")
        fid = validate_file_id(file_id)
        with self._lock:
            files_r = self._check_root()
            now = time.time()
            meta = self._load_meta(files_r, fid)
            if self._purge_expired_meta(files_r, meta, now, fid):
                raise _err("not_found", "file expired", status=404, reason="file_expired", file_id=fid)
            if "expires_at" in body:
                if body["expires_at"] is None:
                    expires = None
                else:
                    try:
                        expires = float(body["expires_at"])
                    except Exception:
                        raise _err("invalid_request", "expires_at must be a number or null", reason="invalid_retention")
                    if not math.isfinite(expires):
                        raise _err("invalid_request", "expires_at must be finite", reason="invalid_retention")
            else:
                ttl_raw = body.get("ttl_seconds")
                if ttl_raw is None:
                    expires = None
                else:
                    try:
                        ttl = float(ttl_raw)
                    except Exception:
                        raise _err("invalid_request", "ttl_seconds must be a number or null", reason="invalid_retention")
                    if not math.isfinite(ttl) or ttl < 0 or ttl > _MAX_TTL_SECONDS:
                        raise _err("invalid_request", "ttl_seconds must be between 0 and one year", reason="invalid_retention")
                    expires = now + ttl
            meta["expires_at"] = expires
            meta["retention"] = "forever" if expires is None else "explicit"
            meta["updated_at"] = now
            meta_bytes = json.dumps(meta, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            meta_path = self._meta_path(files_r, fid)
            try:
                _atomic_write(meta_path, meta_bytes)
            except Exception as exc:
                raise _err("write_failed", f"could not update retention atomically: {type(exc).__name__}",
                           status=500, reason="write_failed")
            if expires is not None and now >= float(expires):
                self._delete_files(files_r, fid)
                return {**self._public(meta), "deleted": True, "expired_now": True}
            return self._public(meta)

    def export_file(self, file_id: Any) -> dict[str, Any]:
        meta, raw = self.read_file(file_id)
        return {
            "ok": True,
            "schema": FILE_SCHEMA,
            "version": FILE_VERSION,
            **{k: v for k, v in meta.items() if k not in ("ok", "schema", "version")},
            "content_b64": base64.b64encode(raw).decode("ascii"),
            "content_encoding": "base64",
            "filename": meta["name"],
            "labels": {
                "export": "Explicit export of the authenticated workspace file; bytes are the exact stored content.",
            },
        }

    def prune(self, *, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        with self._lock:
            if not self.root.exists() and not self.root.is_symlink():
                return {"ok": True, "pruned": 0, "pruned_ids": []}
            files_r = self._check_root()
            removed: list[str] = []
            if self.files_dir.is_dir():
                for p in sorted(self.files_dir.iterdir()):
                    if not p.is_file() or p.is_symlink():
                        continue
                    if p.suffix == ".json" and FILE_ID_RE.match(p.stem):
                        fid = p.stem
                        try:
                            meta = self._load_meta(files_r, fid)
                        except WorkspaceError:
                            continue
                        if self._purge_expired_meta(files_r, meta, now, fid):
                            removed.append(fid)
                    elif p.suffix == ".part" and p.name.startswith(".tmp-"):
                        try:
                            if now - p.stat().st_mtime > 3600:
                                p.unlink()
                        except Exception:
                            pass
            return {"ok": True, "pruned": len(removed), "pruned_ids": removed}

    def wipe(self) -> dict[str, Any]:
        """Remove all content for a workspace (used by expiry/explicit deletion)."""
        with self._lock:
            removed = 0
            if self.root.is_symlink():
                raise _err("unsafe_path", "workspace file root must not be a symlink", reason="unsafe_path")
            if not self.root.exists():
                return {"ok": True, "removed": 0}
            files_r = self._check_root()
            if self.files_dir.is_dir():
                for p in list(self.files_dir.iterdir()):
                    if p.is_symlink():
                        try:
                            p.unlink()
                            removed += 1
                        except Exception:
                            pass
                        continue
                    if p.is_file() and (FILE_ID_RE.match(p.stem) or p.name.startswith(".tmp-")):
                        try:
                            p.unlink()
                            removed += 1
                        except Exception:
                            pass
            return {"ok": True, "removed": removed}
