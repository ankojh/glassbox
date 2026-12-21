"""Ticket 40 · local training corpus curation and grouped leakage-safe splits.

Everything in this module is authoritative Python data handling:

* imports (paste, bundled original tiny corpus, UTF-8 text, JSONL documents,
  conversation JSONL, preference JSONL) with explicit field mapping,
* reversible deterministic text transforms and reversible exclusion filters,
* duplicate / optional near-duplicate grouping, deterministic grouped seeded
  train/validation/test splits with leakage diagnostics,
* sampling weights, edit history with targeted undo, stable dataset
  fingerprint and explicit owner-private train rows for ticket 41,
* owner-private durable storage confined to this workspace directory.

Private text is stored only in the owner-private workspace store; it is never
printed, logged, echoed in error messages or placed in stable ids.  Parsers
stream source bytes within bounded limits and record rejected rows explicitly
in diagnostics rather than silently dropping them.
"""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Mapping

from . import workspace as WSMOD

CORPUS_SCHEMA = "glassbox.v2.corpus"
CORPUS_VERSION = 1
DATASET_SCHEMA = "glassbox.v2.corpus-dataset"
DATASET_VERSION = 1

DATASET_ID_RE = re.compile(r"^ds-[0-9a-f]{12}$")
SOURCE_ID_RE = re.compile(r"^src-[0-9a-f]{12}$")
ROW_ID_RE = re.compile(r"^r-[0-9]{6,}$")
HISTORY_ID_RE = re.compile(r"^h-[0-9]{6,}$")
FILTER_ID_RE = re.compile(r"^flt-[0-9]{6,}$")
TRANSFORM_ID_RE = re.compile(r"^tr-[0-9]{6,}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FIELD_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}$")
_ROLE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]{0,31}$")

VERY_SHORT_CHARS = 16
MAX_MESSAGES_PER_ROW = 256
MAX_DIAGNOSTIC_SAMPLES = 200
MAX_NEAR_PREVIEW_GROUPS = 100
MAX_GROUP_SAMPLES = 20
DEFAULT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SPLITS = ("train", "validation", "test")

TRANSFORM_INFO = {
    "unicode_nfkc": "Unicode NFKC normalization",
    "unicode_nfc": "Unicode NFC normalization",
    "lowercase": "Unicode lowercase",
    "normalize_newlines": "Convert CRLF and lone CR line endings to LF",
    "collapse_spaces": "Collapse runs of spaces/tabs to one space (newlines preserved)",
    "trim": "Trim leading and trailing whitespace",
    "remove_control_chars": "Remove control characters except newline and tab",
}

FILTER_INFO = {
    "exclude_empty": "Exclude empty or whitespace-only rows",
    "exclude_very_short": "Exclude rows shorter than 16 characters",
    "min_chars": "Exclude rows with transformed text shorter than N characters",
    "max_chars": "Exclude rows with transformed text longer than N characters",
    "min_bytes": "Exclude rows with transformed text smaller than N UTF-8 bytes",
    "max_bytes": "Exclude rows with transformed text larger than N UTF-8 bytes",
}

WEIGHT_MODES = ("uniform", "source", "row", "group_balanced")
FORMATS = ("paste", "bundled", "text", "jsonl", "conversation", "preference")
BOUNDARIES = ("blank_line", "newline", "whole", "custom")

_DATA_DIR = Path(__file__).resolve().parent / "data"
BUNDLED_CORPORA: dict[str, dict[str, Any]] = {
    "tiny-docs": {
        "id": "tiny-docs",
        "name": "Original tiny documents",
        "description": "Original synthetic multilingual documents written for this demo (CC0-1.0 public-domain dedication). Includes duplicate and near-duplicate lines, extra whitespace, CJK text and one very short document. No user data.",
        "format": "text",
        "kind": "document",
        "filename": "tiny_docs.txt",
        "source_file": "tiny_docs.txt",
        "boundary": "blank_line",
        "field_mapping": {"text": "text"},
        "permission_note": "Original synthetic demonstration text authored for Glassbox v2; CC0-1.0 public-domain dedication. Safe for local training and tests.",
    },
    "tiny-conversations": {
        "id": "tiny-conversations",
        "name": "Original tiny conversations",
        "description": "Original synthetic conversation JSONL rows written for this demo (CC0-1.0 public-domain dedication). No user data.",
        "format": "conversation",
        "kind": "conversation",
        "filename": "tiny_conversations.jsonl",
        "source_file": "tiny_conversations.jsonl",
        "boundary": None,
        "field_mapping": {"messages": "messages", "role": "role", "content": "content"},
        "permission_note": "Original synthetic demonstration text authored for Glassbox v2; CC0-1.0 public-domain dedication. Safe for local training and tests.",
    },
    "tiny-preferences": {
        "id": "tiny-preferences",
        "name": "Original tiny preference pairs",
        "description": "Original synthetic preference JSONL rows written for this demo (CC0-1.0 public-domain dedication). No user data.",
        "format": "preference",
        "kind": "preference",
        "filename": "tiny_preferences.jsonl",
        "source_file": "tiny_preferences.jsonl",
        "boundary": None,
        "field_mapping": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"},
        "permission_note": "Original synthetic demonstration text authored for Glassbox v2; CC0-1.0 public-domain dedication. Safe for local training and tests.",
    },
}


class CorpusError(Exception):
    """Structured corpus validation / storage failure (safe to serialize; no private text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> CorpusError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return CorpusError(code, message, status=status, details=d)


# ------------------------------------------------------------------ limits
def _limits() -> dict[str, int]:
    return {
        "max_datasets": WSMOD.env_int("LAB_CORPUS_MAX_DATASETS", 16, minimum=1, maximum=256),
        "max_source_bytes": WSMOD.env_int("LAB_CORPUS_MAX_SOURCE_BYTES", 5 * 1024 * 1024, minimum=1024),
        "max_rows": WSMOD.env_int("LAB_CORPUS_MAX_ROWS", 20000, minimum=1, maximum=500000),
        "max_row_chars": WSMOD.env_int("LAB_CORPUS_MAX_ROW_CHARS", 2_000_000, minimum=256),
        "max_transforms": WSMOD.env_int("LAB_CORPUS_MAX_TRANSFORMS", 16, minimum=1, maximum=64),
        "max_filters": WSMOD.env_int("LAB_CORPUS_MAX_FILTERS", 32, minimum=1, maximum=128),
        "max_history": WSMOD.env_int("LAB_CORPUS_MAX_HISTORY", 250, minimum=10, maximum=2000),
        "max_meta_bytes": WSMOD.env_int("LAB_CORPUS_MAX_META_BYTES", 8 * 1024 * 1024, minimum=65536),
        "max_stored_bytes": WSMOD.env_int("LAB_CORPUS_MAX_STORED_BYTES", 96 * 1024 * 1024, minimum=65536),
        "max_preview_chars": WSMOD.env_int("LAB_CORPUS_MAX_PREVIEW_CHARS", 1600, minimum=64, maximum=20000),
        "preview_limit": WSMOD.env_int("LAB_CORPUS_PREVIEW_LIMIT", 25, minimum=1, maximum=200),
        "preview_limit_max": WSMOD.env_int("LAB_CORPUS_PREVIEW_LIMIT_MAX", 100, minimum=1, maximum=500),
        "near_max_rows": WSMOD.env_int("LAB_CORPUS_NEAR_MAX_ROWS", 3000, minimum=1),
        "near_max_chars": WSMOD.env_int("LAB_CORPUS_NEAR_MAX_CHARS", 2_000_000, minimum=100),
        "max_weight_entries": WSMOD.env_int("LAB_CORPUS_MAX_WEIGHT_ENTRIES", 5000, minimum=1),
    }


# ------------------------------------------------------------------ helpers
def _json_canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(_json_canonical(obj).encode("utf-8"))


def _now() -> float:
    return time.time()


def _strict_json_loads(raw: str, *, what: str = "JSON") -> Any:
    try:
        return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
    except Exception as exc:
        raise _err("corrupt_dataset", f"stored {what} is not valid JSON", status=409, reason="corrupt_dataset") from None


def _check_body(body: Any, allowed: set[str], *, required: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}", reason="invalid_request",
                   fields=unknown, allowed=sorted(allowed))
    missing = sorted(k for k in (required or set()) if k not in body)
    if missing:
        raise _err("invalid_request", f"missing required field(s): {', '.join(missing)}", reason="invalid_request",
                   fields=missing)
    return body


def _validate_name(raw: Any, *, field: str = "name", max_len: int = 80) -> str:
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{field} must be a string", reason="invalid_request", field=field)
    name = raw.strip()
    if not name or len(name) > max_len:
        raise _err("invalid_request", f"{field} must be 1..{max_len} characters", reason="invalid_request", field=field)
    if _CTRL_RE.search(name):
        raise _err("invalid_request", f"{field} contains control characters", reason="invalid_request", field=field)
    return name


def _validate_expected_revision(meta: Mapping[str, Any], body: Mapping[str, Any]) -> None:
    if "expected_revision" not in body or body.get("expected_revision") is None:
        return
    exp = body.get("expected_revision")
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise _err("invalid_request", "expected_revision must be a non-negative integer", reason="invalid_request",
                   field="expected_revision")
    cur = int(meta.get("revision", 0))
    if int(exp) != cur:
        raise _err("stale", f"dataset revision changed from {int(exp)} to {cur}", status=409,
                   reason="dataset_revision_changed", expected_revision=int(exp), current_revision=cur)


def _safe_filename(raw: Any, default: str) -> str:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        return WSMOD.safe_filename(raw)
    except WSMOD.WorkspaceError as exc:
        raise _err("invalid_request", exc.message, status=exc.status, reason=exc.details.get("reason") or "invalid_filename")


def _sanitize_note(raw: Any, default: str, *, field: str = "permission_note") -> str:
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{field} must be a string", reason="invalid_request", field=field)
    note = " ".join(raw.split())
    if not note:
        return default
    if len(note) > 500:
        raise _err("invalid_request", f"{field} must be at most 500 characters", reason="invalid_request", field=field)
    if _CTRL_RE.search(note):
        raise _err("invalid_request", f"{field} contains control characters", reason="invalid_request", field=field)
    return note


def _validate_bool(v: Any, field: str, default: bool) -> bool:
    if v is None:
        return default
    if not isinstance(v, bool):
        raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_request", field=field)
    return v


def _validate_int(v: Any, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_request", field=field)
    if v < minimum or v > maximum:
        raise _err("invalid_request", f"{field} must be between {minimum} and {maximum}", reason="invalid_request",
                   field=field)
    return int(v)


def _validate_weight_value(v: Any, field: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _err("invalid_request", f"{field} weights must be numbers", reason="invalid_request", field=field)
    f = float(v)
    if not math.isfinite(f) or f < 0 or f > 1_000_000:
        raise _err("invalid_request", f"{field} weights must be finite and between 0 and 1,000,000",
                   reason="invalid_request", field=field)
    return f


# ------------------------------------------------------------ field mapping
def _resolve_mapping(kind: str, raw: Any) -> tuple[dict[str, str], str]:
    defaults = {
        "document": {"text": "text"},
        "conversation": {"messages": "messages", "role": "role", "content": "content"},
        "preference": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"},
    }[kind]
    if raw is None:
        return dict(defaults), "defaults"
    if not isinstance(raw, dict):
        raise _err("invalid_request", "field_mapping must be an object", reason="invalid_request", field="field_mapping")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in defaults)
    if unknown:
        raise _err("invalid_request", f"unknown field mapping key(s): {', '.join(unknown)}",
                   reason="invalid_request", field="field_mapping", allowed=sorted(defaults))
    out = dict(defaults)
    for k, v in raw.items():
        if not isinstance(v, str) or not _FIELD_NAME_RE.match(v):
            raise _err("invalid_request", f"field_mapping.{k} must be a field name (letters, digits, _ . -)",
                       reason="invalid_request", field="field_mapping")
        out[str(k)] = v
    return out, ("explicit" if raw else "defaults")


def _get_path(obj: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


# --------------------------------------------------------------- transforms
def _validate_transforms_list(transforms: Any) -> list[dict[str, Any]]:
    if not isinstance(transforms, list):
        return []
    out: list[dict[str, Any]] = []
    for item in transforms:
        if isinstance(item, Mapping) and item.get("op") in TRANSFORM_INFO:
            out.append({"id": str(item.get("id")), "op": str(item.get("op")), "params": {}})
    return out


def _apply_string_op(op: str, s: str) -> str:
    if op == "unicode_nfkc":
        return unicodedata.normalize("NFKC", s)
    if op == "unicode_nfc":
        return unicodedata.normalize("NFC", s)
    if op == "lowercase":
        return s.lower()
    if op == "normalize_newlines":
        return s.replace("\r\n", "\n").replace("\r", "\n")
    if op == "collapse_spaces":
        return re.sub(r"[ \t\f\v]+", " ", s)
    if op == "trim":
        return s.strip()
    if op == "remove_control_chars":
        return "".join(ch for ch in s if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C")
    raise _err("invalid_request", f"unsupported transform op {op!r}", reason="unsupported_transform", field="transform")


def _map_fields(kind: str, fields: Mapping[str, Any], ops: list[str]) -> dict[str, Any]:
    def tx(s: str) -> str:
        for op in ops:
            s = _apply_string_op(op, s)
        return s

    if kind == "document":
        return {"text": tx(str(fields.get("text", "")))}
    if kind == "conversation":
        msgs = fields.get("messages") or []
        return {"messages": [{"role": str(m.get("role", "")), "content": tx(str(m.get("content", "")))} for m in msgs]}
    if kind == "preference":
        return {
            "prompt": tx(str(fields.get("prompt", ""))),
            "chosen": tx(str(fields.get("chosen", ""))),
            "rejected": tx(str(fields.get("rejected", ""))),
        }
    raise _err("invalid_request", "unsupported row kind", reason="unsupported_kind")


def _content_blob(kind: str, fields: Mapping[str, Any]) -> str:
    if kind == "document":
        return str(fields.get("text", ""))
    if kind == "conversation":
        return "\n".join(str(m.get("content", "")) for m in (fields.get("messages") or []))
    return "\n".join(str(fields.get(k, "")) for k in ("prompt", "chosen", "rejected"))


def _render_text(kind: str, fields: Mapping[str, Any]) -> str:
    if kind == "document":
        return str(fields.get("text", ""))
    if kind == "conversation":
        return "".join(f"<|{m.get('role', '')}|>\n{m.get('content', '')}\n" for m in (fields.get("messages") or []))
    prompt = str(fields.get("prompt", ""))
    chosen = str(fields.get("chosen", ""))
    rejected = str(fields.get("rejected", ""))
    parts = []
    if prompt:
        parts.append("Prompt:\n" + prompt)
    parts.append("Chosen:\n" + chosen)
    parts.append("Rejected:\n" + rejected)
    return "\n\n".join(parts)


def _canonical_fields(kind: str, fields: Mapping[str, Any]) -> str:
    if kind == "document":
        obj = {"kind": "document", "text": str(fields.get("text", ""))}
    elif kind == "conversation":
        obj = {
            "kind": "conversation",
            "messages": [
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in (fields.get("messages") or [])
            ],
        }
    else:
        obj = {
            "kind": "preference",
            "prompt": str(fields.get("prompt", "")),
            "chosen": str(fields.get("chosen", "")),
            "rejected": str(fields.get("rejected", "")),
        }
    return _json_canonical(obj)


def _hash_fields(kind: str, fields: Mapping[str, Any]) -> str:
    return _sha256_bytes(_canonical_fields(kind, fields).encode("utf-8"))


def _whitespace_stats(text: str) -> dict[str, Any]:
    return {
        "leading_whitespace": bool(text[:1].isspace()),
        "trailing_whitespace": bool(text[-1:].isspace()),
        "tabs": "\t" in text,
        "crlf": "\r" in text,
        "multiple_spaces": bool(re.search(r" {2,}", text)),
        "blank_lines": bool(re.search(r"\n[ \t\r]*\n", text)),
        "newlines": int(text.count("\n")),
    }


def _script_of(ch: str) -> str | None:
    cp = ord(ch)
    if not unicodedata.category(ch).startswith("L"):
        return None
    if 0x0041 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF or 0x2C60 <= cp <= 0x2C7F:
        return "latin"
    if 0x0370 <= cp <= 0x03FF:
        return "greek"
    if 0x0400 <= cp <= 0x052F:
        return "cyrillic"
    if 0x0590 <= cp <= 0x05FF:
        return "hebrew"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
        return "arabic"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if 0x0E00 <= cp <= 0x0E7F:
        return "thai"
    if 0x3040 <= cp <= 0x309F:
        return "hiragana"
    if 0x30A0 <= cp <= 0x30FF:
        return "katakana"
    if 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF:
        return "cjk"
    if 0xAC00 <= cp <= 0xD7AF:
        return "hangul"
    return "other"


def _derive_row(row: dict[str, Any], op_names: list[str]) -> None:
    kind = row["kind"]
    raw = row["raw"]
    transformed = _map_fields(kind, raw, op_names)
    raw_blob = _content_blob(kind, raw)
    transformed_blob = _content_blob(kind, transformed)
    raw_chars = sum(len(str(m.get("content", ""))) for m in (raw.get("messages") or [])) if kind == "conversation" else len(raw_blob)
    raw_chars = sum(
        len(str(raw.get(k, ""))) for k in ("prompt", "chosen", "rejected")
    ) if kind == "preference" else raw_chars
    content_chars = sum(
        len(str(m.get("content", ""))) for m in (transformed.get("messages") or [])
    ) if kind == "conversation" else len(transformed_blob)
    content_chars = sum(
        len(str(transformed.get(k, ""))) for k in ("prompt", "chosen", "rejected")
    ) if kind == "preference" else content_chars

    raw_text = _render_text(kind, raw)
    transformed_text = _render_text(kind, transformed)
    raw_hash = _hash_fields(kind, raw)
    content_hash = _hash_fields(kind, transformed)
    scripts = sorted({s for s in (_script_of(ch) for ch in transformed_blob) if s})
    non_ascii = any(ord(ch) > 127 for ch in transformed_blob)
    flags = {
        "empty": content_chars == 0 or not transformed_blob.strip(),
        "very_short": bool(transformed_blob.strip()) and content_chars < VERY_SHORT_CHARS,
        "multiline": "\n" in transformed_text or "\r" in transformed_text,
        "non_ascii": bool(non_ascii),
        "multilingual_hint": len(scripts) >= 2,
        "scripts": scripts,
    }
    row.update({
        "transformed": transformed,
        "raw_text": raw_text,
        "transformed_text": transformed_text,
        "raw_sha256": raw_hash,
        "content_hash": content_hash,
        "raw_chars": len(raw_text),
        "raw_bytes": len(raw_text.encode("utf-8")),
        "content_chars": content_chars,
        "transformed_chars": len(transformed_text),
        "transformed_bytes": len(transformed_text.encode("utf-8")),
        "raw_content_chars": raw_chars,
        "whitespace_raw": _whitespace_stats(raw_blob),
        "whitespace": _whitespace_stats(transformed_blob),
        "normalization": list(op_names),
        "changed_by_transforms": raw_hash != content_hash,
        "flags": flags,
    })


def _recompute_rows(rows: list[dict[str, Any]], meta: Mapping[str, Any]) -> None:
    ops = [str(t["op"]) for t in meta.get("transforms", [])]
    for row in rows:
        _derive_row(row, ops)


# ------------------------------------------------------------------- parser
class _Diagnostics:
    def __init__(self, max_samples: int = MAX_DIAGNOSTIC_SAMPLES):
        self.max_samples = max_samples
        self.rejected = 0
        self.reasons: Counter[str] = Counter()
        self.samples: list[dict[str, Any]] = []
        self.samples_truncated = 0

    def add(self, line: int, reason: str, **details: Any) -> None:
        self.rejected += 1
        self.reasons[str(reason)] += 1
        if len(self.samples) < self.max_samples:
            item: dict[str, Any] = {"line": int(line), "reason": str(reason)}
            for k, v in details.items():
                if v is not None:
                    item[str(k)] = v
            self.samples.append(item)
        else:
            self.samples_truncated += 1

    def payload(self) -> dict[str, Any]:
        return {
            "rejected_rows": int(self.rejected),
            "reasons": dict(sorted(self.reasons.items())),
            "samples": copy.deepcopy(self.samples),
            "samples_truncated": int(self.samples_truncated),
            "max_samples": int(self.max_samples),
        }


def _iter_b_lines(raw: bytes):
    """Yield (line_number, byte_offset, line_bytes_without_lf) streaming."""
    n = len(raw)
    start = 0
    line_no = 1
    while start < n:
        idx = raw.find(b"\n", start)
        if idx == -1:
            yield line_no, start, raw[start:]
            break
        yield line_no, start, raw[start:idx]
        start = idx + 1
        line_no += 1


def _parse_text(raw: bytes, *, boundary: str, delimiter: str | None, max_row_chars: int) -> dict[str, Any]:
    diag = _Diagnostics()
    raw_rows: list[dict[str, Any]] = []
    accepted = 0
    rejected = 0
    blank_ignored = 0
    total = 0

    if boundary == "newline":
        for line_no, offset, raw_line in _iter_b_lines(raw):
            total += 1
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                rejected += 1
                diag.add(line_no, "invalid_utf8", byte_offset=offset + exc.start, column=exc.start + 1)
                continue
            if text.endswith("\r"):
                text = text[:-1]
            if len(text) > max_row_chars:
                rejected += 1
                diag.add(line_no, "row_too_large", chars=len(text), max_chars=max_row_chars)
                continue
            raw_rows.append({"raw": {"text": text}, "line_number": line_no})
            accepted += 1
    elif boundary == "whole":
        total = 1
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            rejected = 1
            diag.add(1, "invalid_utf8", byte_offset=exc.start, column=exc.start + 1)
        else:
            if len(text) > max_row_chars:
                rejected = 1
                diag.add(1, "row_too_large", chars=len(text), max_chars=max_row_chars)
            else:
                raw_rows.append({"raw": {"text": text}, "line_number": 1})
                accepted = 1
    elif boundary == "custom":
        assert delimiter
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            total = 1
            rejected = 1
            diag.add(1, "invalid_utf8", byte_offset=exc.start, column=exc.start + 1)
        else:
            chunks = text.split(delimiter)
            total = len(chunks)
            line_no = 1
            for chunk in chunks:
                if len(chunk) > max_row_chars:
                    rejected += 1
                    diag.add(line_no, "row_too_large", chars=len(chunk), max_chars=max_row_chars)
                else:
                    raw_rows.append({"raw": {"text": chunk}, "line_number": line_no})
                    accepted += 1
                line_no += chunk.count("\n") + delimiter.count("\n")
    else:
        # blank_line document boundaries: stream lines, reject a whole document
        # explicitly when any line inside it is not valid UTF-8.
        cur: list[str] = []
        cur_start: int | None = None
        cur_bad = False

        def flush() -> None:
            nonlocal cur, cur_start, cur_bad, accepted, rejected, total
            if cur_start is None and not cur_bad:
                return
            total += 1
            if cur_bad:
                rejected += 1
            else:
                doc = "\n".join(cur)
                if len(doc) > max_row_chars:
                    rejected += 1
                    diag.add(cur_start or 1, "row_too_large", chars=len(doc), max_chars=max_row_chars)
                else:
                    raw_rows.append({"raw": {"text": doc}, "line_number": cur_start or 1})
                    accepted += 1
            cur = []
            cur_start = None
            cur_bad = False

        for line_no, offset, raw_line in _iter_b_lines(raw):
            if raw_line.strip() == b"":
                blank_ignored += 1
                flush()
                continue
            if cur_start is None:
                cur_start = line_no
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                if not cur_bad:
                    diag.add(line_no, "invalid_utf8", byte_offset=offset + exc.start, column=exc.start + 1)
                cur_bad = True
                continue
            if not cur_bad:
                cur.append(text)
        flush()
        if accepted == 0 and rejected == 0 and len(raw) > 0:
            # whitespace-only input: keep one explicit (empty) document rather
            # than silently discarding the source.
            total = 1
            text = raw.decode("utf-8")
            if len(text) > max_row_chars:
                rejected = 1
                diag.add(1, "row_too_large", chars=len(text), max_chars=max_row_chars)
            else:
                raw_rows.append({"raw": {"text": text}, "line_number": 1})
                accepted = 1

    return {
        "rows": raw_rows,
        "accepted": accepted,
        "rejected": rejected,
        "total_records": total,
        "blank_lines_ignored": blank_ignored,
        "diagnostics": diag,
        "kind": "document",
    }


def _convert_structured_row(kind: str, obj: Mapping[str, Any], mapping: Mapping[str, str],
                            max_row_chars: int) -> tuple[dict[str, Any] | None, tuple[str, dict[str, Any]] | None]:
    if kind == "document":
        found, val = _get_path(obj, mapping["text"])
        if not found:
            return None, ("missing_field", {"field": mapping["text"]})
        if not isinstance(val, str):
            return None, ("field_not_string", {"field": mapping["text"]})
        if len(val) > max_row_chars:
            return None, ("row_too_large", {"field": mapping["text"], "chars": len(val)})
        return {"text": val}, None
    if kind == "conversation":
        found, val = _get_path(obj, mapping["messages"])
        if not found:
            return None, ("missing_field", {"field": mapping["messages"]})
        if not isinstance(val, list):
            return None, ("field_not_list", {"field": mapping["messages"]})
        if len(val) > MAX_MESSAGES_PER_ROW:
            return None, ("too_many_messages", {"count": len(val), "max": MAX_MESSAGES_PER_ROW})
        messages: list[dict[str, str]] = []
        total_chars = 0
        for i, msg in enumerate(val):
            if not isinstance(msg, Mapping):
                return None, ("invalid_message", {"message_index": i, "reason": "not_object"})
            rfound, role = _get_path(msg, mapping["role"])
            if not rfound or not isinstance(role, str) or not _ROLE_RE.match(role):
                return None, ("invalid_message", {"message_index": i, "field": mapping["role"]})
            cfound, content = _get_path(msg, mapping["content"])
            if not cfound or not isinstance(content, str):
                return None, ("invalid_message", {"message_index": i, "field": mapping["content"]})
            total_chars += len(content)
            if total_chars > max_row_chars:
                return None, ("row_too_large", {"field": mapping["content"], "chars": total_chars})
            messages.append({"role": role, "content": content})
        return {"messages": messages}, None
    # preference
    out: dict[str, Any] = {}
    for fld in ("chosen", "rejected"):
        found, val = _get_path(obj, mapping[fld])
        if not found:
            return None, ("missing_field", {"field": mapping[fld]})
        if not isinstance(val, str):
            return None, ("field_not_string", {"field": mapping[fld]})
        if not val.strip():
            return None, ("empty_field", {"field": mapping[fld]})
        out[fld] = val
    pfound, pval = _get_path(obj, mapping["prompt"])
    if not pfound or pval is None:
        prompt = ""
    elif not isinstance(pval, str):
        return None, ("field_not_string", {"field": mapping["prompt"]})
    else:
        prompt = pval
    out["prompt"] = prompt
    total_chars = len(prompt) + len(out["chosen"]) + len(out["rejected"])
    if total_chars > max_row_chars:
        return None, ("row_too_large", {"field": "preference", "chars": total_chars})
    return out, None


def _parse_structured(raw: bytes, *, kind: str, mapping: Mapping[str, str],
                      max_row_chars: int) -> dict[str, Any]:
    diag = _Diagnostics()
    raw_rows: list[dict[str, Any]] = []
    accepted = 0
    rejected = 0
    blank_ignored = 0
    total = 0
    for line_no, offset, raw_line in _iter_b_lines(raw):
        if raw_line.strip() == b"":
            blank_ignored += 1
            continue
        total += 1
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            rejected += 1
            diag.add(line_no, "invalid_utf8", byte_offset=offset + exc.start, column=exc.start + 1)
            continue
        line = line.rstrip("\r")
        try:
            obj = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except json.JSONDecodeError as exc:
            rejected += 1
            diag.add(line_no, "malformed_json", column=exc.colno, position=exc.pos)
            continue
        except Exception:
            rejected += 1
            diag.add(line_no, "malformed_json")
            continue
        if not isinstance(obj, dict):
            rejected += 1
            diag.add(line_no, "row_not_object")
            continue
        fields, problem = _convert_structured_row(kind, obj, mapping, max_row_chars)
        if problem is not None:
            rejected += 1
            reason, details = problem
            diag.add(line_no, reason, **details)
            continue
        assert fields is not None
        raw_rows.append({"raw": fields, "line_number": line_no})
        accepted += 1
    return {
        "rows": raw_rows,
        "accepted": accepted,
        "rejected": rejected,
        "total_records": total,
        "blank_lines_ignored": blank_ignored,
        "diagnostics": diag,
        "kind": kind,
    }


# ----------------------------------------------------- grouping / similarity
_GROUP_CACHE: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_GROUP_CACHE_LOCK = threading.RLock()
_GROUP_CACHE_MAX = 24


def _rows_cache_key(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(str(r["id"]).encode("ascii"))
        h.update(b"\0")
        h.update(str(r["content_hash"]).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _cached_groups(rows: list[dict[str, Any]], *, near_enabled: bool, threshold: float) -> dict[str, Any]:
    key = f"{_rows_cache_key(rows)}:{int(bool(near_enabled))}:{float(threshold):.6f}"
    with _GROUP_CACHE_LOCK:
        hit = _GROUP_CACHE.get(key)
        if hit is not None:
            _GROUP_CACHE.move_to_end(key)
            return hit
    result = _compute_groups(rows, near_enabled=near_enabled, threshold=threshold)
    with _GROUP_CACHE_LOCK:
        _GROUP_CACHE[key] = result
        _GROUP_CACHE.move_to_end(key)
        while len(_GROUP_CACHE) > _GROUP_CACHE_MAX:
            _GROUP_CACHE.popitem(last=False)
    return result


def _compute_groups(rows: list[dict[str, Any]], *, near_enabled: bool = False,
                    threshold: float = 0.8) -> dict[str, Any]:
    limits = _limits()
    ids = [str(r["id"]) for r in rows]
    r_by_id = {str(r["id"]): r for r in rows}
    parent: dict[str, str] = {rid: rid for rid in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    by_hash: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_hash[str(r["content_hash"])].append(str(r["id"]))
    for group_ids in by_hash.values():
        for other in group_ids[1:]:
            union(group_ids[0], other)

    near_info: dict[str, Any]
    if not near_enabled:
        near_info = {"status": "disabled", "threshold": float(threshold), "pair_count": 0, "pairs": []}
    else:
        eligible: list[tuple[str, str]] = []
        total_chars = 0
        for r in rows:
            txt = unicodedata.normalize("NFKC", str(r.get("transformed_text", ""))).casefold()
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) < 6:
                continue
            total_chars += len(txt)
            eligible.append((str(r["id"]), txt))
        if len(eligible) > limits["near_max_rows"] or total_chars > limits["near_max_chars"]:
            raise _err(
                "too_large",
                "near-duplicate grouping exceeds the bounded similarity limit; use exact grouping or raise the configured limit",
                status=413, reason="near_duplicate_limit",
                rows=len(eligible), chars=total_chars,
                max_rows=limits["near_max_rows"], max_chars=limits["near_max_chars"],
            )
        n = len(eligible)
        shingle_sets: dict[str, set[str]] = {}
        for rid, txt in eligible:
            if len(txt) < 5:
                shingle_sets[rid] = {txt}
            else:
                shingle_sets[rid] = {txt[i:i + 5] for i in range(len(txt) - 4)}
        pairs: list[dict[str, Any]] = []
        if n <= 300:
            elig_ids = [rid for rid, _ in eligible]
            for i in range(n):
                a = elig_ids[i]
                sa = shingle_sets[a]
                for j in range(i + 1, n):
                    b = elig_ids[j]
                    sb = shingle_sets[b]
                    inter = len(sa & sb)
                    if inter == 0:
                        continue
                    sim = inter / len(sa | sb)
                    if sim + 1e-12 >= threshold:
                        union(a, b)
                        pairs.append({"a": a, "b": b, "similarity": round(float(sim), 6)})
        else:
            inv: dict[str, list[str]] = defaultdict(list)
            for rid, _ in eligible:
                for sh in shingle_sets[rid]:
                    inv[sh].append(rid)
            max_df = max(32, n // 4)
            candidates: set[tuple[str, str]] = set()
            too_many = False
            for lst in inv.values():
                if len(lst) < 2 or len(lst) > max_df:
                    continue
                for i in range(len(lst)):
                    for j in range(i + 1, len(lst)):
                        pair = (lst[i], lst[j]) if lst[i] < lst[j] else (lst[j], lst[i])
                        candidates.add(pair)
                        if len(candidates) > 250000:
                            too_many = True
                            break
                    if too_many:
                        break
                if too_many:
                    break
            if too_many:
                raise _err(
                    "too_large", "near-duplicate candidate pairs exceed the bounded limit",
                    status=413, reason="near_duplicate_limit",
                    candidate_pairs=len(candidates), max_candidate_pairs=250000,
                )
            for a, b in sorted(candidates):
                sa = shingle_sets[a]
                sb = shingle_sets[b]
                inter = len(sa & sb)
                if inter == 0:
                    continue
                sim = inter / len(sa | sb)
                if sim + 1e-12 >= threshold:
                    union(a, b)
                    pairs.append({"a": a, "b": b, "similarity": round(float(sim), 6)})
        near_info = {
            "status": "computed",
            "threshold": float(threshold),
            "method": "character_5gram_jaccard",
            "pair_count": len(pairs),
            "pairs": pairs[:200],
            "bounded_rows": n,
            "bounded_chars": total_chars,
        }

    by_root: dict[str, list[str]] = defaultdict(list)
    for rid in ids:
        by_root[find(rid)].append(rid)
    row_group: dict[str, str] = {}
    groups: list[dict[str, Any]] = []
    for members in by_root.values():
        members_sorted = sorted(members)
        hashes = sorted({str(r_by_id[rid]["content_hash"]) for rid in members_sorted})
        gid = "g-" + hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()[:12]
        for rid in members_sorted:
            row_group[rid] = gid
        groups.append({
            "group_id": gid,
            "row_ids": members_sorted,
            "size": len(members_sorted),
            "content_hashes": hashes,
            "exact_duplicate": len(hashes) == 1,
            "near_linked": len(hashes) > 1,
            "sources": sorted({str(r_by_id[rid]["source_id"]) for rid in members_sorted}),
            "kinds": sorted({str(r_by_id[rid]["kind"]) for rid in members_sorted}),
        })
    groups.sort(key=lambda g: g["group_id"])
    duplicate_groups = [g for g in groups if g["size"] > 1]
    return {
        "row_group": row_group,
        "groups": groups,
        "near": near_info,
        "group_count": len(groups),
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_rows": sum(g["size"] for g in duplicate_groups),
        "exact_duplicate_group_count": sum(1 for g in duplicate_groups if g["exact_duplicate"]),
        "near_linked_group_count": sum(1 for g in duplicate_groups if g["near_linked"]),
    }


def _groups_public(groups_result: Mapping[str, Any], *, limit: int = MAX_NEAR_PREVIEW_GROUPS) -> dict[str, Any]:
    multi = [g for g in groups_result.get("groups", []) if int(g.get("size", 0)) > 1]
    preview = []
    for g in multi[:limit]:
        preview.append({
            "group_id": g["group_id"],
            "row_ids": g["row_ids"],
            "size": g["size"],
            "exact_duplicate": g["exact_duplicate"],
            "near_linked": g["near_linked"],
            "sources": g["sources"],
            "kinds": g["kinds"],
            "content_hashes": g["content_hashes"][:8],
        })
    return {
        "group_count": int(groups_result.get("group_count", 0)),
        "duplicate_group_count": int(groups_result.get("duplicate_group_count", 0)),
        "rows_in_duplicate_groups": int(groups_result.get("duplicate_rows", 0)),
        "exact_duplicate_group_count": int(groups_result.get("exact_duplicate_group_count", 0)),
        "near_linked_group_count": int(groups_result.get("near_linked_group_count", 0)),
        "groups": preview,
        "groups_truncated": max(0, len(multi) - len(preview)),
    }


# -------------------------------------------------------------- exclusions
def _matches_filter(rule: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    typ = rule.get("type")
    val = rule.get("value")
    if typ == "exclude_empty":
        return bool(row["flags"].get("empty"))
    if typ == "exclude_very_short":
        return bool(row["flags"].get("very_short"))
    if typ == "min_chars":
        return int(row["transformed_chars"]) < int(val)
    if typ == "max_chars":
        return int(row["transformed_chars"]) > int(val)
    if typ == "min_bytes":
        return int(row["transformed_bytes"]) < int(val)
    if typ == "max_bytes":
        return int(row["transformed_bytes"]) > int(val)
    return False


def _exclusion_map(meta: Mapping[str, Any], rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    filters = meta.get("filters") or []
    manual = meta.get("manual_exclusions") or {}
    out: dict[str, list[str]] = {}
    for row in rows:
        rid = str(row["id"])
        reasons: list[str] = []
        for f in filters:
            if _matches_filter(f, row):
                reasons.append(str(f["id"]))
        if rid in manual:
            reasons.append("manual")
        if reasons:
            out[rid] = reasons
    return out


def _normalize_filter(rule: Any) -> dict[str, Any]:
    if not isinstance(rule, Mapping):
        raise _err("invalid_request", "filter must be an object", reason="invalid_request", field="filter")
    allowed = {"type", "value"}
    unknown = sorted(str(k) for k in rule.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown filter field(s): {', '.join(unknown)}", reason="invalid_request",
                   field="filter")
    typ = rule.get("type")
    if typ not in FILTER_INFO:
        raise _err("invalid_request", f"unsupported filter type {typ!r}", reason="unsupported_filter", field="filter")
    if typ in ("exclude_empty", "exclude_very_short"):
        return {"type": typ, "value": None}
    val = rule.get("value")
    if typ in ("min_chars", "min_bytes"):
        v = _validate_int(val, "filter.value", minimum=1, maximum=1_000_000_000)
    else:
        v = _validate_int(val, "filter.value", minimum=0, maximum=1_000_000_000)
    return {"type": typ, "value": int(v)}


# ------------------------------------------------------------------ weights
def _validate_weight_map(raw: Any, valid_ids: set[str], field: str, max_entries: int) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise _err("invalid_request", f"{field} must be an object", reason="invalid_request", field=field)
    if len(raw) > max_entries:
        raise _err("invalid_request", f"{field} has too many entries (limit {max_entries})", reason="invalid_request",
                   field=field)
    out: dict[str, float] = {}
    for k, v in raw.items():
        key = str(k)
        if key not in valid_ids:
            raise _err("invalid_request", f"{field} references an unknown id", reason="unknown_weight_id", field=field)
        out[key] = _validate_weight_value(v, field)
    return out


def _validate_weights_config(raw: Mapping[str, Any], meta: Mapping[str, Any], rows: list[dict[str, Any]],
                             *, strict: bool = True) -> dict[str, Any]:
    limits = _limits()
    mode = raw.get("mode", "uniform")
    if mode not in WEIGHT_MODES:
        raise _err("invalid_request", f"unsupported weight mode {mode!r}", reason="unsupported_weight_mode",
                   field="weights.mode", allowed=list(WEIGHT_MODES))
    src_ids = {str(s["id"]) for s in meta.get("sources", [])}
    row_ids = {str(r["id"]) for r in rows}
    source_weights = _validate_weight_map(raw.get("source_weights"), src_ids, "source_weights",
                                          limits["max_weight_entries"])
    row_weights = _validate_weight_map(raw.get("row_weights"), row_ids, "row_weights", limits["max_weight_entries"])
    normalize = raw.get("normalize", False)
    if not isinstance(normalize, bool):
        raise _err("invalid_request", "weights.normalize must be a boolean", reason="invalid_request",
                   field="weights.normalize")
    # Keep zero weights explicitly; they are surfaced as warnings, never dropped.
    return {
        "mode": mode,
        "source_weights": dict(sorted(source_weights.items())),
        "row_weights": dict(sorted(row_weights.items())),
        "normalize": bool(normalize),
    }


def _effective_weights(meta: Mapping[str, Any], rows: list[dict[str, Any]], exclusions: Mapping[str, list[str]],
                       exact_groups: Mapping[str, Any], *, strict: bool = False) -> tuple[dict[str, float], dict[str, Any]]:
    cfg = meta.get("weights") or {"mode": "uniform", "source_weights": {}, "row_weights": {}, "normalize": False}
    mode = cfg.get("mode", "uniform")
    sw = cfg.get("source_weights") or {}
    rw = cfg.get("row_weights") or {}
    sizes: Counter[str] = Counter()
    if mode == "group_balanced":
        rg = exact_groups.get("row_group") or {}
        for row in rows:
            if str(row["id"]) not in exclusions:
                sizes[str(rg.get(str(row["id"]), ""))] += 1
    raw: dict[str, float] = {}
    for row in rows:
        rid = str(row["id"])
        if mode == "uniform":
            w = 1.0
        elif mode == "source":
            w = float(sw.get(str(row["source_id"]), 1.0))
        elif mode == "row":
            w = float(rw.get(rid, 1.0))
        else:
            gid = str((exact_groups.get("row_group") or {}).get(rid, ""))
            w = 1.0 / max(1, int(sizes.get(gid, 1)))
        raw[rid] = float(w)
    info: dict[str, Any] = {
        "mode": mode,
        "source_weights": dict(sw),
        "row_weights": dict(rw),
        "normalize": bool(cfg.get("normalize", False)),
        "normalized": False,
        "mean_before_normalize": None,
        "zero_weight_rows": 0,
        "label": "sampling weights are derived deterministically from this workspace config (not fitted); ticket 42 samples with them",
    }
    eff = dict(raw)
    included = [rid for rid in raw if rid not in exclusions]
    info["zero_weight_rows"] = sum(1 for rid in included if raw[rid] == 0.0)
    if info["normalize"] and included:
        total = sum(raw[rid] for rid in included)
        mean = total / len(included)
        info["mean_before_normalize"] = float(mean)
        if mean <= 0:
            if strict:
                raise _err("invalid_request", "cannot normalize weights: the mean weight of included rows is zero",
                           reason="zero_total_weight", field="weights")
            info["normalize_skipped_reason"] = "zero_total_weight"
        else:
            eff = {rid: (w / mean) for rid, w in raw.items()}
            info["normalized"] = True
    return eff, info


# -------------------------------------------------------------------- store
_ROOT_LOCKS: dict[str, threading.RLock] = {}
_ROOT_LOCKS_GUARD = threading.Lock()


def _lock_for_root(root: str) -> threading.RLock:
    with _ROOT_LOCKS_GUARD:
        lk = _ROOT_LOCKS.get(root)
        if lk is None:
            lk = threading.RLock()
            _ROOT_LOCKS[root] = lk
        return lk


def _basis_digest(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: str(r["id"])):
        h.update(str(row["id"]).encode("ascii"))
        h.update(b"\0")
        h.update(str(row["content_hash"]).encode("ascii"))
        h.update(b"\0")
        h.update(str(row["kind"]).encode("ascii"))
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


def _bucket_for(n: int) -> str:
    if n <= 0:
        return "0"
    if n < 16:
        return "1-15"
    if n < 64:
        return "16-63"
    if n < 256:
        return "64-255"
    if n < 1024:
        return "256-1023"
    if n < 4096:
        return "1024-4095"
    return "4096+"


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def _length_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"min": 0, "median": 0.0, "p90": 0.0, "max": 0, "mean": 0.0}
    vals = sorted(int(v) for v in values)
    return {
        "min": int(vals[0]),
        "median": _percentile(vals, 0.5),
        "p90": _percentile(vals, 0.9),
        "max": int(vals[-1]),
        "mean": round(sum(vals) / len(vals), 3),
    }


def _truncate_string(s: str, max_chars: int) -> tuple[str, bool]:
    if len(s) <= max_chars:
        return s, False
    return s[:max_chars], True


def _truncate_fields(kind: str, fields: Mapping[str, Any], max_chars: int) -> tuple[dict[str, Any], bool]:
    truncated = False

    def t(s: Any) -> str:
        nonlocal truncated
        out, cut = _truncate_string(str(s), max_chars)
        truncated = truncated or cut
        return out

    if kind == "document":
        return {"text": t(fields.get("text", ""))}, truncated
    if kind == "conversation":
        msgs = []
        for m in fields.get("messages") or []:
            msgs.append({"role": str(m.get("role", "")), "content": t(m.get("content", ""))})
        return {"messages": msgs}, truncated
    return {
        "prompt": t(fields.get("prompt", "")),
        "chosen": t(fields.get("chosen", "")),
        "rejected": t(fields.get("rejected", "")),
    }, truncated


def _assign_split(eligible_rows: list[dict[str, Any]], row_group: Mapping[str, str], seed: int,
                  ratios: Mapping[str, float]) -> tuple[dict[str, str], dict[str, str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for row in eligible_rows:
        rid = str(row["id"])
        groups[str(row_group[rid])].append(rid)

    def sort_key(gid: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{gid}".encode("utf-8")).hexdigest(), gid

    ordered = sorted(groups.keys(), key=sort_key)
    n = len(eligible_rows)
    targets = {s: float(ratios.get(s, 0.0)) * n for s in SPLITS}
    assigned = {s: 0 for s in SPLITS}
    row_split: dict[str, str] = {}
    group_split: dict[str, str] = {}
    for gid in ordered:
        members = sorted(groups[gid])
        size = len(members)
        best = None
        best_deficit = -1e30
        for idx, s in enumerate(SPLITS):
            if float(ratios.get(s, 0.0)) <= 0.0:
                continue
            deficit = targets[s] - assigned[s]
            if deficit > best_deficit + 1e-12:
                best = s
                best_deficit = deficit
            elif abs(deficit - best_deficit) <= 1e-12 and best is not None:
                if SPLITS.index(s) < SPLITS.index(best):
                    best = s
        if best is None:
            best = "train"
        group_split[gid] = best
        assigned[best] += size
        for rid in members:
            row_split[rid] = best
    return row_split, group_split


def _validate_ratios(raw: Any) -> dict[str, float]:
    if raw is None:
        raw = dict(DEFAULT_RATIOS)
    if not isinstance(raw, dict):
        raise _err("invalid_request", "ratios must be an object with train/validation/test",
                   reason="invalid_request", field="ratios")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in SPLITS)
    if unknown:
        raise _err("invalid_request", f"unknown split ratio name(s): {', '.join(unknown)}",
                   reason="invalid_request", field="ratios", allowed=list(SPLITS))
    vals: dict[str, float] = {}
    for s in SPLITS:
        v = raw.get(s, DEFAULT_RATIOS[s])
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _err("invalid_request", f"ratios.{s} must be a number", reason="invalid_request", field="ratios")
        f = float(v)
        if not math.isfinite(f) or f < 0:
            raise _err("invalid_request", f"ratios.{s} must be finite and non-negative",
                       reason="invalid_request", field="ratios")
        vals[s] = f
    total = sum(vals.values())
    if total <= 0:
        raise _err("invalid_request", "split ratios must have a positive total", reason="invalid_request",
                   field="ratios")
    return {s: vals[s] / total for s in SPLITS}


class CorpusStore:
    """Owner-private corpus curation store rooted inside one workspace directory."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "corpus"
        self.datasets_dir = self.root / "datasets"
        self._lock = _lock_for_root(str(self.workspace_dir.resolve()) if self.workspace_dir.exists() else str(self.workspace_dir))

    # ---------------------------------------------------------- safe storage
    def _check_root(self, *, create: bool) -> Path:
        ws = self.workspace_dir
        for p in (ws, self.root, self.datasets_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "corpus storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                os.chmod(self.root, 0o700)
                self.datasets_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(self.datasets_dir, 0o700)
            except Exception as exc:
                raise _err("write_failed", f"could not create corpus storage: {type(exc).__name__}",
                           status=500, reason="corpus_store_failed")
        try:
            ws_r = ws.resolve()
            ds_r = self.datasets_dir.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve corpus storage", status=409, reason="unsafe_path")
        if ds_r != ws_r and ws_r not in ds_r.parents:
            raise _err("unsafe_path", "corpus storage escaped the workspace directory", status=409, reason="unsafe_path")
        return self.datasets_dir

    def _ds_id(self, raw: Any) -> str:
        if not isinstance(raw, str) or not DATASET_ID_RE.match(raw):
            raise _err("invalid_request", "invalid dataset id", reason="invalid_dataset_id")
        return raw

    def _ds_dir(self, ds_id: str) -> Path:
        if not DATASET_ID_RE.match(ds_id):
            raise _err("invalid_request", "invalid dataset id", reason="invalid_dataset_id")
        return self.datasets_dir / ds_id

    def _source_ids(self, ds_dir: Path, ds_id: str) -> set[str]:
        base = self._load(ds_dir.name)[0]
        return {str(s["id"]) for s in base.get("sources", [])}

    def _load(self, ds_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        ds_id = self._ds_id(ds_id)
        ds_dir = self._ds_dir(ds_id)
        if ds_dir.is_symlink():
            raise _err("unsafe_path", "dataset directory must not be a symlink", status=409, reason="unsafe_path")
        if not ds_dir.is_dir():
            raise _err("not_found", "dataset was not found in this workspace", status=404, reason="unknown_dataset",
                       dataset_id=ds_id)
        meta_path = ds_dir / "meta.json"
        rows_path = ds_dir / "rows.jsonl"
        for p in (meta_path, rows_path):
            if p.is_symlink():
                raise _err("unsafe_path", "dataset storage file must not be a symlink", status=409, reason="unsafe_path")
        if not meta_path.is_file():
            raise _err("corrupt_dataset", "dataset metadata is missing", status=409, reason="corrupt_dataset")
        limits = _limits()
        try:
            if meta_path.stat().st_size > limits["max_meta_bytes"]:
                raise _err("corrupt_dataset", "dataset metadata exceeds the size budget", status=409,
                           reason="corrupt_dataset")
            meta = _strict_json_loads(meta_path.read_text(encoding="utf-8"), what="dataset metadata")
        except CorpusError:
            raise
        except Exception:
            raise _err("corrupt_dataset", "dataset metadata could not be read", status=409, reason="corrupt_dataset")
        if not isinstance(meta, dict) or meta.get("schema") != DATASET_SCHEMA \
                or int(meta.get("version", 0) or 0) != DATASET_VERSION or meta.get("id") != ds_id:
            raise _err("corrupt_dataset", "dataset metadata schema/version/id is invalid", status=409,
                       reason="corrupt_dataset")
        for key, default in (
            ("sources", []), ("transforms", []), ("filters", []), ("manual_exclusions", {}),
            ("history", []), ("split", None), ("duplicate_analysis", None),
        ):
            if key not in meta:
                meta[key] = copy.deepcopy(default)
        if not isinstance(meta.get("weights"), dict):
            meta["weights"] = {"mode": "uniform", "source_weights": {}, "row_weights": {}, "normalize": False}
        try:
            raw_rows = rows_path.read_bytes() if rows_path.exists() else b""
        except Exception:
            raise _err("corrupt_dataset", "dataset rows could not be read", status=409, reason="corrupt_dataset")
        if len(raw_rows) > limits["max_stored_bytes"]:
            raise _err("corrupt_dataset", "dataset rows exceed the stored size budget", status=409,
                       reason="corrupt_dataset")
        if _sha256_bytes(raw_rows) != meta.get("rows_sha256"):
            raise _err("corrupt_dataset", "dataset rows failed integrity verification", status=409,
                       reason="corrupt_dataset", reason_detail="rows_sha256_mismatch")
        rows: list[dict[str, Any]] = []
        if raw_rows:
            for line in raw_rows.splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line.decode("utf-8"),
                                     parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
                except Exception:
                    raise _err("corrupt_dataset", "dataset rows are not valid JSONL", status=409,
                               reason="corrupt_dataset")
                if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) \
                        or not isinstance(obj.get("raw"), dict) or obj.get("kind") not in ("document", "conversation", "preference"):
                    raise _err("corrupt_dataset", "dataset row failed validation", status=409, reason="corrupt_dataset")
                rows.append(obj)
        if len(rows) != int(meta.get("row_count", len(rows))):
            raise _err("corrupt_dataset", "dataset row count mismatch", status=409, reason="corrupt_dataset")
        return meta, rows

    def _write(self, meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        ds_id = self._ds_id(meta.get("id"))
        ds_dir = self._ds_dir(ds_id)
        self._check_root(create=True)
        if ds_dir.is_symlink():
            raise _err("unsafe_path", "dataset directory must not be a symlink", status=409, reason="unsafe_path")
        try:
            ds_dir.mkdir(mode=0o700, exist_ok=True)
            os.chmod(ds_dir, 0o700)
        except Exception as exc:
            raise _err("write_failed", f"could not create dataset directory: {type(exc).__name__}",
                       status=500, reason="corpus_store_failed")
        rows_bytes = b"".join(
            json.dumps(row, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"
            for row in rows
        )
        if len(rows_bytes) > _limits()["max_stored_bytes"]:
            raise _err("oversized", "dataset rows exceed the stored size budget", status=413, reason="row_store_too_large")
        meta = dict(meta)
        meta["row_count"] = len(rows)
        meta["rows_sha256"] = _sha256_bytes(rows_bytes)
        meta_bytes = json.dumps(meta, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(meta_bytes) > _limits()["max_meta_bytes"]:
            raise _err("oversized", "dataset metadata exceeds the size budget", status=413, reason="meta_too_large")
        rows_path = ds_dir / "rows.jsonl"
        meta_path = ds_dir / "meta.json"
        old_rows = rows_path.read_bytes() if rows_path.is_file() else None
        try:
            WSMOD._atomic_write(rows_path, rows_bytes, mode=0o600)
            WSMOD._atomic_write(meta_path, meta_bytes, mode=0o600)
        except Exception as exc:
            if old_rows is not None:
                try:
                    WSMOD._atomic_write(rows_path, old_rows, mode=0o600)
                except Exception:
                    pass
            raise _err("write_failed", f"could not save dataset atomically: {type(exc).__name__}",
                       status=500, reason="corpus_store_failed")

    def _raw_path(self, ds_dir: Path, source_id: str) -> Path:
        if not SOURCE_ID_RE.match(source_id):
            raise _err("invalid_request", "invalid source id", reason="invalid_source_id")
        src_dir = ds_dir / "sources"
        if src_dir.is_symlink():
            raise _err("unsafe_path", "corpus source directory must not be a symlink", status=409, reason="unsafe_path")
        path = src_dir / f"{source_id}.raw"
        if path.is_symlink():
            raise _err("unsafe_path", "corpus source copy must not be a symlink", status=409, reason="unsafe_path")
        return path

    def _delete_raw(self, ds_dir: Path, source_id: str) -> bool:
        path = self._raw_path(ds_dir, source_id)
        if path.is_symlink():
            raise _err("unsafe_path", "corpus source copy must not be a symlink", status=409, reason="unsafe_path")
        if path.is_file():
            path.unlink()
            return True
        return False

    def _new_source_id(self, existing: set[str]) -> str:
        for _ in range(16):
            cand = f"src-{secrets.token_hex(6)}"
            if cand not in existing:
                return cand
        raise _err("busy", "could not allocate a unique source id", status=503, reason="source_id_collision")

    def _new_dataset_id(self) -> str:
        existing = set(self._list_ds_ids())
        for _ in range(16):
            cand = f"ds-{secrets.token_hex(6)}"
            if cand not in existing:
                return cand
        raise _err("busy", "could not allocate a unique dataset id", status=503, reason="dataset_id_collision")

    def _list_ds_ids(self) -> list[str]:
        if not self.datasets_dir.is_dir() or self.datasets_dir.is_symlink():
            return []
        out = []
        try:
            for p in sorted(self.datasets_dir.iterdir()):
                if p.is_symlink() or not p.is_dir():
                    continue
                if DATASET_ID_RE.match(p.name) and (p / "meta.json").is_file():
                    out.append(p.name)
        except Exception:
            return []
        return out

    def _push_history(self, meta: dict[str, Any], op: str, summary: str, *,
                     inverse: dict[str, Any] | None = None, reversible: bool = True) -> dict[str, Any]:
        now = _now()
        seq = int(meta.get("next_history_seq", 1))
        meta["next_history_seq"] = seq + 1
        entry: dict[str, Any] = {
            "id": f"h-{seq:06d}",
            "at": now,
            "op": str(op),
            "summary": str(summary),
            "reversible": bool(reversible and inverse is not None),
            "undone": False,
        }
        if inverse is not None and reversible:
            entry["inverse"] = copy.deepcopy(inverse)
        hist = list(meta.get("history") or [])
        hist.append(entry)
        max_hist = _limits()["max_history"]
        if len(hist) > max_hist:
            hist = hist[-max_hist:]
        meta["history"] = hist
        return entry

    def _touch(self, meta: dict[str, Any]) -> None:
        meta["revision"] = int(meta.get("revision", 0)) + 1
        meta["updated_at"] = _now()

    # ------------------------------------------------------------- summaries
    def _public_history(self, meta: Mapping[str, Any]) -> list[dict[str, Any]]:
        out = []
        for e in meta.get("history") or []:
            out.append({
                "id": e.get("id"),
                "at": e.get("at"),
                "op": e.get("op"),
                "summary": e.get("summary"),
                "reversible": bool(e.get("reversible")),
                "undone": bool(e.get("undone")),
                "undone_at": e.get("undone_at"),
            })
        return out

    def _public_source(self, s: Mapping[str, Any]) -> dict[str, Any]:
        src = copy.deepcopy(dict(s))
        src.pop("raw_filename", None)
        return src

    def _split_view(self, meta: Mapping[str, Any], rows: list[dict[str, Any]],
                    exclusions: Mapping[str, list[str]], exact_groups: Mapping[str, Any],
                    configured_groups: Mapping[str, Any] | None, configured_groups_error: CorpusError | None,
                    weights_eff: Mapping[str, float]) -> dict[str, Any] | None:
        split = meta.get("split")
        if not isinstance(split, Mapping):
            return None
        cfg = copy.deepcopy(dict(split.get("config") or {}))
        assignments = {str(k): str(v) for k, v in (split.get("assignments") or {}).items()}
        basis_now = _basis_digest(rows)
        stale = split.get("basis_digest") != basis_now
        stale_reasons = ["rows_or_transforms_changed_since_split"] if stale else []
        counts = {s: 0 for s in SPLITS}
        bytes_sum = {s: 0 for s in SPLITS}
        weight_sums = {s: 0.0 for s in SPLITS}
        group_ids_by_split: dict[str, set[str]] = {s: set() for s in SPLITS}
        unassigned = 0
        excluded_assigned = 0
        unknown_assigned = 0
        N = 0
        group_map = (configured_groups or {}).get("row_group") or split.get("row_groups") or {}
        row_ids = {str(r["id"]) for r in rows}
        for aid in assignments:
            if aid not in row_ids:
                unknown_assigned += 1
        for row in rows:
            rid = str(row["id"])
            excluded = rid in exclusions
            assign = assignments.get(rid)
            if assign in counts:
                if excluded:
                    excluded_assigned += 1
                else:
                    N += 1
                    counts[assign] += 1
                    bytes_sum[assign] += int(row["transformed_bytes"])
                    weight_sums[assign] += float(weights_eff.get(rid, 1.0))
                    gid = group_map.get(rid)
                    if gid:
                        group_ids_by_split[assign].add(str(gid))
            elif not excluded:
                unassigned += 1
        group_counts = {s: len(group_ids_by_split[s]) for s in SPLITS}

        # Leakage checks on live groups.
        def spanning(group_result: Mapping[str, Any] | None) -> list[dict[str, Any]]:
            if not group_result:
                return []
            rg = group_result.get("row_group") or {}
            gid_splits: dict[str, set[str]] = defaultdict(set)
            gid_rows: dict[str, list[str]] = defaultdict(list)
            for row in rows:
                rid = str(row["id"])
                if rid in exclusions:
                    continue
                assign = assignments.get(rid)
                if assign not in counts:
                    continue
                gid = rg.get(rid)
                if gid:
                    gid_splits[str(gid)].add(assign)
                    gid_rows[str(gid)].append(rid)
            out = []
            for gid, sps in sorted(gid_splits.items()):
                if len(sps) > 1:
                    out.append({"group_id": gid, "splits": sorted(sps), "row_ids": sorted(gid_rows[gid])[:40],
                                "size": len(gid_rows[gid])})
            return out

        configured_spans = spanning(configured_groups) if configured_groups is not None else []
        exact_spans = spanning(exact_groups)
        near_status: dict[str, Any]
        near_spans: list[dict[str, Any]] = []
        if cfg.get("grouping") == "near" and configured_groups is not None:
            near_status = {"status": "covered_by_grouping", "threshold": float(cfg.get("near_threshold", 0.8))}
        elif configured_groups_error is not None and cfg.get("grouping") == "near":
            near_status = {"status": "skipped", "reason": "configured_grouping_unavailable"}
        else:
            near_threshold = float(cfg.get("near_threshold", 0.8))
            try:
                near_groups = _cached_groups(rows, near_enabled=True, threshold=near_threshold)
                near_all_spans = spanning(near_groups)
                # report near-linked cross-split groups separately from exact duplicates
                near_linked_ids = {g["group_id"] for g in near_groups.get("groups", []) if g.get("near_linked")}
                near_spans = [s for s in near_all_spans if s["group_id"] in near_linked_ids]
                near_status = {
                    "status": "computed",
                    "threshold": near_threshold,
                    "method": "character_5gram_jaccard_bounded",
                    "cross_split_near_linked_groups": len(near_spans),
                }
            except CorpusError as exc:
                near_status = {
                    "status": "skipped",
                    "reason": str(exc.details.get("reason") or exc.code),
                    "threshold": near_threshold,
                    "message": "near-duplicate leakage check did not run within the bounded limit",
                }
        leaks = list(configured_spans)
        # If near check found near-linked spans across splits for exact grouping,
        # include them in the leakage warning/report.
        leakage_safe = len(leaks) == 0 and len(near_spans) == 0
        complete = (configured_groups_error is None) and (near_status.get("status") != "skipped")
        if configured_groups_error is not None:
            leakage_safe = False
        total = N
        ratios = cfg.get("ratios") or {}
        actual = {s: (counts[s] / total if total else 0.0) for s in SPLITS}
        warnings: list[dict[str, Any]] = []
        if stale:
            warnings.append({
                "code": "split_stale", "severity": "warn",
                "message": "Rows or transforms changed after this split was generated; regenerate the split before training.",
                "reasons": stale_reasons,
            })
        if unassigned > 0:
            warnings.append({
                "code": "unassigned_included_rows", "severity": "warn",
                "message": f"{unassigned} included row(s) have no split assignment; regenerate the split.",
                "count": unassigned,
            })
        if unknown_assigned > 0:
            warnings.append({
                "code": "stale_split_assignments", "severity": "warn",
                "message": f"{unknown_assigned} saved split assignment(s) refer to removed rows.",
                "count": unknown_assigned,
            })
        if configured_groups_error is not None:
            warnings.append({
                "code": "configured_grouping_unavailable", "severity": "danger",
                "message": "The configured near-duplicate grouping could not be evaluated within limits; regenerate with exact grouping or raise limits.",
                "reason": configured_groups_error.details.get("reason"),
            })
        if leaks:
            warnings.append({
                "code": "group_isolation_leak", "severity": "danger",
                "message": f"{len(leaks)} duplicate/near-duplicate group(s) span more than one split.",
                "count": len(leaks),
            })
        if exact_spans and not leaks:
            warnings.append({
                "code": "exact_duplicate_cross_split", "severity": "danger",
                "message": f"{len(exact_spans)} exact duplicate group(s) span more than one split.",
                "count": len(exact_spans),
            })
        if near_spans:
            warnings.append({
                "code": "near_duplicate_leakage", "severity": "danger",
                "message": f"{len(near_spans)} near-duplicate group(s) span splits while exact grouping is selected; regenerate using near-duplicate grouping or lower the threshold.",
                "count": len(near_spans),
            })
        if near_status.get("status") == "skipped":
            warnings.append({
                "code": "near_duplicate_check_skipped", "severity": "warn",
                "message": "Near-duplicate cross-split check did not run within the bounded similarity limit.",
                "reason": near_status.get("reason"),
            })
        for s in SPLITS:
            if float(ratios.get(s, 0.0)) > 0 and total > 0 and counts[s] == 0:
                warnings.append({
                    "code": f"empty_{s}_split", "severity": "warn",
                    "message": f"The {s} split has no rows although its target ratio is positive (too few groups).",
                })
        if total > 0 and any(float(ratios.get(s, 0.0)) > 0 and abs(actual[s] - float(ratios[s])) > 0.25 for s in SPLITS):
            warnings.append({
                "code": "split_proportions_differ_from_targets", "severity": "warn",
                "message": "Actual split proportions differ from target ratios because whole groups are kept together.",
                "target": {s: float(ratios.get(s, 0.0)) for s in SPLITS},
                "actual": {s: round(actual[s], 4) for s in SPLITS},
            })
        ready = (not stale) and unassigned == 0 and unknown_assigned == 0 and leakage_safe and counts["train"] > 0
        return {
            "config": cfg,
            "created_at": split.get("created_at"),
            "basis_digest": split.get("basis_digest"),
            "current_basis_digest": basis_now,
            "stale": bool(stale),
            "stale_reasons": stale_reasons,
            "assignments": {k: assignments[k] for k in sorted(assignments)},
            "group_splits": dict(sorted((split.get("group_splits") or {}).items())),
            "summary": {
                "row_counts": counts,
                "group_counts": group_counts,
                "bytes": bytes_sum,
                "weight_sums": {s: round(weight_sums[s], 6) for s in SPLITS},
                "total_included_rows": total,
                "unassigned_rows": unassigned,
                "excluded_assigned_rows": excluded_assigned,
                "unknown_assigned_rows": unknown_assigned,
                "target_ratios": {s: float(ratios.get(s, 0.0)) for s in SPLITS},
                "actual_fractions": {s: round(actual[s], 6) for s in SPLITS},
            },
            "leakage": {
                "safe": bool(leakage_safe),
                "complete": bool(complete),
                "group_isolation_ok": len(leaks) == 0,
                "groups_spanning_splits": leaks[:MAX_GROUP_SAMPLES],
                "groups_spanning_count": len(leaks),
                "exact_duplicate_cross_split_groups": len(exact_spans),
                "near_duplicate_cross_split_groups": len(near_spans),
                "near_duplicate_examples": near_spans[:MAX_GROUP_SAMPLES],
                "near_duplicate_check": near_status,
            },
            "warnings": warnings,
            "ready_for_training": bool(ready),
            "label": "seeded deterministic grouped split; group membership is computed before tokenizer fitting and never split across train/validation/test",
        }

    def _duplicates_view(self, meta: Mapping[str, Any], rows: list[dict[str, Any]],
                         exact_groups: Mapping[str, Any]) -> dict[str, Any]:
        basis = _basis_digest(rows)
        exact_public = _groups_public(exact_groups)
        out: dict[str, Any] = {
            "exact": {
                **exact_public,
                "method": "exact sha256 of transformed canonical content (authoritative)",
                "label": "exact duplicate grouping always available",
            },
            "near": None,
            "label": "near-duplicate grouping is optional and uses a bounded derived similarity estimate; exact grouping is authoritative",
        }
        near_cfg = meta.get("duplicate_analysis")
        if isinstance(near_cfg, Mapping) and near_cfg.get("near_enabled"):
            threshold = float(near_cfg.get("threshold", 0.8))
            try:
                ng = _cached_groups(rows, near_enabled=True, threshold=threshold)
            except CorpusError as exc:
                out["near"] = {
                    "enabled": True,
                    "threshold": threshold,
                    "stale": True,
                    "computed_at": near_cfg.get("computed_at"),
                    "basis_digest": near_cfg.get("basis_digest"),
                    "current_basis_digest": basis,
                    "error": exc.code,
                    "reason": exc.details.get("reason"),
                    "message": exc.message,
                    "method": "character 5-gram Jaccard with bounded candidate search (derived estimate)",
                }
            else:
                pub = _groups_public(ng)
                out["near"] = {
                    "enabled": True,
                    "threshold": threshold,
                    "computed_at": near_cfg.get("computed_at"),
                    "stale": near_cfg.get("basis_digest") != basis,
                    "basis_digest": near_cfg.get("basis_digest"),
                    "current_basis_digest": basis,
                    "pair_count": int(ng.get("near", {}).get("pair_count", 0)),
                    "method": "character 5-gram Jaccard with bounded candidate search (derived similarity estimate)",
                    **pub,
                }
        return out

    def _fingerprint(self, meta: Mapping[str, Any], rows: list[dict[str, Any]],
                     exclusions: Mapping[str, list[str]], weights_eff: Mapping[str, float],
                     split_view: Mapping[str, Any] | None) -> str:
        rows_payload = []
        for row in sorted(rows, key=lambda r: str(r["id"])):
            rid = str(row["id"])
            reasons = list(exclusions.get(rid, []))
            rows_payload.append({
                "id": rid,
                "source_id": str(row["source_id"]),
                "kind": str(row["kind"]),
                "content_hash": str(row["content_hash"]),
                "excluded": bool(reasons),
                "exclusion_reasons": reasons,
                "sampling_weight": round(float(weights_eff.get(rid, 1.0)), 9),
            })
        split_payload = None
        if split_view is not None:
            split_payload = {
                "config": split_view.get("config"),
                "stale": bool(split_view.get("stale")),
                "assignments": dict(sorted((split_view.get("assignments") or {}).items())),
            }
        payload = {
            "schema": DATASET_SCHEMA,
            "version": DATASET_VERSION,
            "transforms": [
                {"op": str(t["op"]), "params": dict(t.get("params") or {})}
                for t in (meta.get("transforms") or [])
            ],
            "filters": [
                {"type": str(f["type"]), "value": f.get("value")}
                for f in (meta.get("filters") or [])
            ],
            "manual_exclusions": sorted(str(k) for k in (meta.get("manual_exclusions") or {}).keys()),
            "weights": {
                "mode": meta["weights"].get("mode"),
                "source_weights": dict(sorted((meta["weights"].get("source_weights") or {}).items())),
                "row_weights": dict(sorted((meta["weights"].get("row_weights") or {}).items())),
                "normalize": bool(meta["weights"].get("normalize")),
            },
            "split": split_payload,
            "rows": rows_payload,
        }
        return _sha256_json(payload)

    def _row_view(self, meta: Mapping[str, Any], row: Mapping[str, Any], *, exclusions: Mapping[str, list[str]],
                  weights_eff: Mapping[str, float], group_map: Mapping[str, str],
                  assignments: Mapping[str, str], max_preview_chars: int) -> dict[str, Any]:
        rid = str(row["id"])
        reasons = list(exclusions.get(rid, []))
        raw_preview, cut_r = _truncate_fields(str(row["kind"]), row["raw"], max_preview_chars)
        trans_preview, cut_t = _truncate_fields(str(row["kind"]), row["transformed"], max_preview_chars)
        raw_text, cut_rt = _truncate_string(str(row["raw_text"]), max_preview_chars)
        trans_text, cut_tt = _truncate_string(str(row["transformed_text"]), max_preview_chars)
        return {
            "id": rid,
            "row_id": rid,
            "source_id": row["source_id"],
            "line_number": int(row.get("line_number", 0)),
            "source_row": int(row.get("source_row", 0)),
            "kind": row["kind"],
            "raw": raw_preview,
            "transformed": trans_preview,
            "raw_text": raw_text,
            "transformed_text": trans_text,
            "raw_chars": int(row["raw_chars"]),
            "raw_bytes": int(row["raw_bytes"]),
            "transformed_chars": int(row["transformed_chars"]),
            "transformed_bytes": int(row["transformed_bytes"]),
            "content_chars": int(row.get("content_chars", 0)),
            "raw_content_chars": int(row.get("raw_content_chars", 0)),
            "raw_sha256": row["raw_sha256"],
            "content_hash": row["content_hash"],
            "whitespace_raw": row["whitespace_raw"],
            "whitespace": row["whitespace"],
            "normalization": list(row.get("normalization") or []),
            "changed_by_transforms": bool(row.get("changed_by_transforms")),
            "flags": row["flags"],
            "excluded": bool(reasons),
            "exclusion_reasons": reasons,
            "manual_exclusion": rid in (meta.get("manual_exclusions") or {}),
            "group_id": group_map.get(rid),
            "split": assignments.get(rid),
            "sampling_weight": float(weights_eff.get(rid, 1.0)),
            "preview_truncated": bool(cut_r or cut_t or cut_rt or cut_tt),
            "preview_max_chars": int(max_preview_chars),
        }

    def _build_detail(self, meta: Mapping[str, Any], rows: list[dict[str, Any]], *,
                      offset: int = 0, limit: int = 25, include_excluded: bool = True,
                      split_filter: str | None = None, source_filter: str | None = None) -> dict[str, Any]:
        limits = _limits()
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise _err("invalid_request", "offset must be a non-negative integer", reason="invalid_pagination")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > limits["preview_limit_max"]:
            raise _err("invalid_request", f"limit must be between 1 and {limits['preview_limit_max']}",
                       reason="invalid_pagination")
        if not isinstance(include_excluded, bool):
            raise _err("invalid_request", "include_excluded must be a boolean", reason="invalid_request")
        if split_filter in ("", None):
            split_filter = None
        elif split_filter not in ("train", "validation", "test", "unassigned"):
            raise _err("invalid_request", "split filter must be train, validation, test, unassigned or omitted",
                       reason="invalid_request", field="split")
        if source_filter in ("", None):
            source_filter = None
        elif not isinstance(source_filter, str) or not SOURCE_ID_RE.match(source_filter):
            raise _err("invalid_request", "source filter is not a valid source id", reason="invalid_request",
                       field="source")

        exclusions = _exclusion_map(meta, rows)
        exact_groups = _cached_groups(rows, near_enabled=False, threshold=0.8)
        weights_eff, weight_info = _effective_weights(meta, rows, exclusions, exact_groups)
        weight_warnings: list[dict[str, Any]] = []
        if weight_info.get("normalize_skipped_reason"):
            weight_warnings.append({
                "code": "weights_normalize_skipped", "severity": "warn",
                "message": "Weight normalization could not be applied because the mean included weight is zero.",
                "reason": weight_info.get("normalize_skipped_reason"),
            })
        if weight_info.get("zero_weight_rows", 0) > 0:
            weight_warnings.append({
                "code": "zero_weight_included_rows", "severity": "warn",
                "message": f"{weight_info['zero_weight_rows']} included row(s) have effective sampling weight 0 (kept explicitly, not dropped).",
                "count": int(weight_info["zero_weight_rows"]),
            })

        # Groups used for row display (split config has priority, then the
        # latest optional near-duplicate analysis).
        display_groups: Mapping[str, Any] | None = exact_groups
        display_groups_error: CorpusError | None = None
        split_cfg = (meta.get("split") or {}).get("config") if isinstance(meta.get("split"), Mapping) else None
        display_near = False
        display_threshold = 0.8
        if isinstance(split_cfg, Mapping) and split_cfg.get("grouping") == "near":
            display_near = True
            display_threshold = float(split_cfg.get("near_threshold", 0.8))
        elif isinstance(meta.get("duplicate_analysis"), Mapping) and meta["duplicate_analysis"].get("near_enabled"):
            display_near = True
            display_threshold = float(meta["duplicate_analysis"].get("threshold", 0.8))
        if display_near:
            try:
                display_groups = _cached_groups(rows, near_enabled=True, threshold=display_threshold)
            except CorpusError as exc:
                display_groups_error = exc
                display_groups = exact_groups
        # Groups strictly determined by the saved split config for leakage checks.
        configured_groups: Mapping[str, Any] | None = exact_groups
        configured_groups_error: CorpusError | None = None
        if isinstance(split_cfg, Mapping) and split_cfg.get("grouping") == "near":
            if display_near and display_groups_error is None:
                configured_groups = display_groups
            else:
                try:
                    configured_groups = _cached_groups(rows, near_enabled=True,
                                                       threshold=float(split_cfg.get("near_threshold", 0.8)))
                except CorpusError as exc:
                    configured_groups_error = exc
                    configured_groups = exact_groups
        group_map = (display_groups or exact_groups).get("row_group") or {}
        split_view = self._split_view(meta, rows, exclusions, exact_groups, configured_groups,
                                      configured_groups_error, weights_eff)
        duplicates_view = self._duplicates_view(meta, rows, exact_groups)
        assignments = (split_view or {}).get("assignments") or {}
        fingerprint = self._fingerprint(meta, rows, exclusions, weights_eff, split_view)

        # Row filtering for preview pagination.
        visible: list[dict[str, Any]] = []
        for row in rows:
            rid = str(row["id"])
            excluded = rid in exclusions
            if not include_excluded and excluded:
                continue
            if source_filter is not None and str(row["source_id"]) != source_filter:
                continue
            if split_filter is not None:
                assigned = assignments.get(rid)
                if split_filter == "unassigned":
                    if assigned is not None:
                        continue
                elif assigned != split_filter:
                    continue
            visible.append(row)
        page_rows = visible[offset:offset + limit]
        max_prev = limits["max_preview_chars"]
        row_views = [
            self._row_view(meta, r, exclusions=exclusions, weights_eff=weights_eff, group_map=group_map,
                           assignments=assignments, max_preview_chars=max_prev)
            for r in page_rows
        ]

        # Summary / distributions over included rows.
        included_rows = [r for r in rows if str(r["id"]) not in exclusions]
        excluded_by_reason: Counter[str] = Counter()
        for reasons in exclusions.values():
            for reason in reasons:
                excluded_by_reason[str(reason)] += 1
        flags_counts = {k: 0 for k in ("empty", "very_short", "multiline", "non_ascii", "multilingual_hint")}
        for r in included_rows:
            for k in flags_counts:
                if r["flags"].get(k):
                    flags_counts[k] += 1
        ws_raw = {k: 0 for k in ("leading_whitespace", "trailing_whitespace", "tabs", "crlf", "multiple_spaces", "blank_lines")}
        ws_tx = dict(ws_raw)
        for r in included_rows:
            for k in ws_raw:
                if r["whitespace_raw"].get(k):
                    ws_raw[k] += 1
                if r["whitespace"].get(k):
                    ws_tx[k] += 1
        dist_bytes: Counter[str] = Counter()
        dist_chars: Counter[str] = Counter()
        for r in included_rows:
            dist_bytes[_bucket_for(int(r["transformed_bytes"]))] += 1
            dist_chars[_bucket_for(int(r["transformed_chars"]))] += 1
        bucket_order = ["0", "1-15", "16-63", "64-255", "256-1023", "1024-4095", "4096+"]
        dist_bytes_out = {b: int(dist_bytes.get(b, 0)) for b in bucket_order}
        dist_chars_out = {b: int(dist_chars.get(b, 0)) for b in bucket_order}
        total_weight = sum(float(weights_eff.get(str(r["id"]), 1.0)) for r in included_rows)
        summary = {
            "row_count": len(rows),
            "included_rows": len(included_rows),
            "excluded_rows": len(rows) - len(included_rows),
            "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
            "raw_total_bytes": sum(int(r["raw_bytes"]) for r in rows),
            "transformed_total_bytes": sum(int(r["transformed_bytes"]) for r in rows),
            "raw_total_chars": sum(int(r["raw_chars"]) for r in rows),
            "transformed_total_chars": sum(int(r["transformed_chars"]) for r in rows),
            "included_transformed_bytes": sum(int(r["transformed_bytes"]) for r in included_rows),
            "included_transformed_chars": sum(int(r["transformed_chars"]) for r in included_rows),
            "flags": flags_counts,
            "whitespace": {"raw": ws_raw, "transformed": ws_tx},
            "length_distribution": {
                "by_transformed_bytes": dist_bytes_out,
                "by_transformed_chars": dist_chars_out,
                "buckets": bucket_order,
                "label": "derived counts over included non-excluded rows",
            },
            "length_stats": {
                "by_transformed_bytes": _length_stats([int(r["transformed_bytes"]) for r in included_rows]),
                "by_transformed_chars": _length_stats([int(r["transformed_chars"]) for r in included_rows]),
                "label": "derived summary statistics over included non-excluded rows",
            },
            "sampling_weight_total": round(total_weight, 6),
            "sampling_weight_mean": round(total_weight / len(included_rows), 6) if included_rows else 0.0,
        }

        # Aggregate diagnostics (no private text).
        agg_reasons: Counter[str] = Counter()
        agg_samples: list[dict[str, Any]] = []
        rejected_total = 0
        samples_trunc = 0
        blank_ignored = 0
        sources_with_rejections = 0
        sources_deleted = 0
        for src in meta.get("sources") or []:
            diag = src.get("diagnostics") or {}
            rj = int(diag.get("rejected_rows", 0))
            rejected_total += rj
            if rj > 0:
                sources_with_rejections += 1
            for k, v in (diag.get("reasons") or {}).items():
                agg_reasons[str(k)] += int(v)
            samples_trunc += int(diag.get("samples_truncated", 0))
            for smp in diag.get("samples") or []:
                if len(agg_samples) < 50:
                    item = copy.deepcopy(dict(smp))
                    item["source_id"] = src.get("id")
                    agg_samples.append(item)
            blank_ignored += int(src.get("blank_lines_ignored", 0))
            if src.get("deleted_at") is not None:
                sources_deleted += 1
        diagnostics = {
            "rejected_total": rejected_total,
            "reasons": dict(sorted(agg_reasons.items())),
            "samples": agg_samples,
            "samples_truncated": samples_trunc,
            "sources_with_rejections": sources_with_rejections,
            "blank_lines_ignored": blank_ignored,
            "label": "every rejected row or invalid source line is counted here; no rows are silently dropped",
        }

        # Global warnings.
        warnings: list[dict[str, Any]] = []
        warnings.extend(weight_warnings)
        if not rows:
            warnings.append({"code": "no_rows", "severity": "info",
                             "message": "This dataset has no accepted rows yet. Import a source to begin."})
        if rejected_total > 0:
            warnings.append({
                "code": "rejected_rows_recorded", "severity": "warn",
                "message": f"{rejected_total} row(s) were rejected during import and are listed in diagnostics (never silently dropped).",
                "count": rejected_total,
            })
        for src in meta.get("sources") or []:
            if src.get("deleted_at") is not None and src.get("rows_removed") is False:
                warnings.append({
                    "code": "source_raw_copy_deleted_rows_kept", "severity": "info",
                    "message": "A source's workspace raw copy was deleted on request while its transformed rows were kept.",
                    "source_id": src.get("id"),
                })
        if rows and len(included_rows) == 0:
            warnings.append({"code": "all_rows_excluded", "severity": "warn",
                             "message": "All rows are currently excluded by filters or manual exclusions."})
        if flags_counts["empty"] > 0:
            warnings.append({"code": "empty_documents", "severity": "warn",
                             "message": f"{flags_counts['empty']} included row(s) are empty or whitespace-only.",
                             "count": flags_counts["empty"]})
        if flags_counts["very_short"] > 0:
            warnings.append({"code": "very_short_documents", "severity": "info",
                             "message": f"{flags_counts['very_short']} included row(s) are very short (under {VERY_SHORT_CHARS} content characters).",
                             "count": flags_counts["very_short"]})
        if flags_counts["multilingual_hint"] > 0:
            warnings.append({"code": "multilingual_rows", "severity": "info",
                             "message": f"{flags_counts['multilingual_hint']} included row(s) look multilingual (derived script heuristic).",
                             "count": flags_counts["multilingual_hint"]})
        exact_pub = duplicates_view["exact"]
        if exact_pub["duplicate_group_count"] > 0:
            warnings.append({
                "code": "exact_duplicates", "severity": "info",
                "message": f"{exact_pub['duplicate_group_count']} exact duplicate group(s) contain {exact_pub['rows_in_duplicate_groups']} rows (kept; grouped to prevent split leakage).",
                "group_count": exact_pub["duplicate_group_count"], "row_count": exact_pub["rows_in_duplicate_groups"],
            })
        near_pub = duplicates_view.get("near")
        if isinstance(near_pub, Mapping) and near_pub.get("enabled") and not near_pub.get("error"):
            if near_pub.get("duplicate_group_count", 0) > 0:
                warnings.append({
                    "code": "near_duplicates", "severity": "info",
                    "message": f"{near_pub['duplicate_group_count']} near-duplicate group(s) found at threshold {near_pub.get('threshold')} (derived similarity estimate).",
                    "group_count": near_pub["duplicate_group_count"],
                    "threshold": near_pub.get("threshold"),
                })
            if near_pub.get("stale"):
                warnings.append({"code": "near_duplicates_stale", "severity": "warn",
                                 "message": "Near-duplicate analysis was computed before later content changes; recompute it."})
        if isinstance(near_pub, Mapping) and near_pub.get("error"):
            warnings.append({"code": "near_duplicates_unavailable", "severity": "warn",
                             "message": near_pub.get("message") or "Near-duplicate analysis is unavailable."})
        if split_view is not None:
            warnings.extend(split_view.get("warnings") or [])
        if split_view is None:
            warnings.append({"code": "split_missing", "severity": "info",
                             "message": "No train/validation/test split has been generated yet."})

        dataset_public = {
            "id": meta["id"],
            "name": meta["name"],
            "created_at": meta.get("created_at"),
            "updated_at": meta.get("updated_at"),
            "revision": int(meta.get("revision", 0)),
            "row_count": len(rows),
            "fingerprint": fingerprint,
        }
        result = {
            "ok": True,
            "schema": CORPUS_SCHEMA,
            "version": CORPUS_VERSION,
            "dataset": dataset_public,
            "dataset_id": meta["id"],
            "dataset_revision": int(meta.get("revision", 0)),
            "dataset_fingerprint": fingerprint,
            "name": meta["name"],
            "created_at": meta.get("created_at"),
            "updated_at": meta.get("updated_at"),
            "sources": [self._public_source(s) for s in (meta.get("sources") or [])],
            "transforms": copy.deepcopy(meta.get("transforms") or []),
            "available_transforms": [{"op": k, "label": v} for k, v in TRANSFORM_INFO.items()],
            "filters": copy.deepcopy(meta.get("filters") or []),
            "available_filters": [{"type": k, "label": v, "needs_value": k not in ("exclude_empty", "exclude_very_short")}
                                  for k, v in FILTER_INFO.items()],
            "weights": {
                "config": {
                    "mode": meta["weights"].get("mode", "uniform"),
                    "source_weights": dict(meta["weights"].get("source_weights") or {}),
                    "row_weights": dict(meta["weights"].get("row_weights") or {}),
                    "normalize": bool(meta["weights"].get("normalize")),
                },
                "derived": weight_info,
                "available_modes": [{"mode": m, "label": {
                    "uniform": "every included row weight 1",
                    "source": "per-source weights (default 1)",
                    "row": "per-row manual overrides (default 1)",
                    "group_balanced": "each exact-duplicate group contributes equal total weight (1/group size)",
                }[m]} for m in WEIGHT_MODES],
            },
            "duplicates": duplicates_view,
            "split": split_view,
            "summary": summary,
            "warnings": warnings,
            "diagnostics": diagnostics,
            "rows": {
                "offset": offset,
                "limit": limit,
                "total": len(visible),
                "count": len(row_views),
                "include_excluded": include_excluded,
                "split_filter": split_filter,
                "source_filter": source_filter,
                "rows": row_views,
            },
            "history": self._public_history(meta),
            "limits": limits,
            "labels": {
                "privacy": "corpus sources, rows and workspace copies live only in this owner-private workspace store; private text is never logged or included in errors",
                "fingerprint": "dataset_fingerprint is a stable sha256 over transforms, filters, exclusions, sampling weights, split config/assignments and row content hashes; same state -> same fingerprint across reopen",
                "weights": weight_info.get("label"),
                "duplicates": "exact groups use sha256 of transformed content; near-duplicate groups are optional bounded similarity estimates and marked derived",
                "split": "seeded deterministic grouped split; group assignment computed before tokenizer fitting",
                "no_silent_drops": "rejected rows are counted with safe diagnostics; excluded rows stay stored and reversible",
                "revision": "mutations are bound to dataset_revision; stale expected_revision requests are rejected with 409",
            },
        }
        return result

    # ------------------------------------------------------------- state API
    def state(self) -> dict[str, Any]:
        limits = _limits()
        with self._lock:
            datasets: list[dict[str, Any]] = []
            ds_ids = self._list_ds_ids() if (self.root.exists() and not self.root.is_symlink()) else []
            for ds_id in ds_ids:
                try:
                    meta, rows = self._load(ds_id)
                    detail = self._build_detail(meta, rows, offset=0, limit=1, include_excluded=True)
                except CorpusError:
                    continue
                summary = detail["summary"]
                split = detail["split"]
                diag = detail["diagnostics"]
                datasets.append({
                    "id": meta["id"],
                    "name": meta["name"],
                    "created_at": meta.get("created_at"),
                    "updated_at": meta.get("updated_at"),
                    "revision": int(meta.get("revision", 0)),
                    "source_count": len(meta.get("sources") or []),
                    "row_count": len(rows),
                    "included_rows": summary["included_rows"],
                    "excluded_rows": summary["excluded_rows"],
                    "rejected_rows_total": diag["rejected_total"],
                    "split_ready": bool(split and split.get("ready_for_training")),
                    "split_stale": bool(split and split.get("stale")),
                    "split_counts": (split or {}).get("summary", {}).get("row_counts") if split else None,
                    "exact_duplicate_groups": detail["duplicates"]["exact"]["duplicate_group_count"],
                    "fingerprint": detail["dataset_fingerprint"],
                    "warnings_count": len(detail["warnings"]),
                    "warnings": [{"code": w.get("code"), "severity": w.get("severity"), "message": w.get("message")}
                                 for w in detail["warnings"][:8]],
                })
            datasets.sort(key=lambda d: float(d.get("updated_at") or 0), reverse=True)
        bundled = []
        for b in BUNDLED_CORPORA.values():
            source_path = _DATA_DIR / b["source_file"]
            try:
                size = source_path.stat().st_size if source_path.is_file() else 0
            except Exception:
                size = 0
            bundled.append({
                "id": b["id"],
                "name": b["name"],
                "description": b["description"],
                "format": b["format"],
                "kind": b["kind"],
                "filename": b["filename"],
                "boundary": b["boundary"],
                "field_mapping": dict(b["field_mapping"]),
                "permission_note": b["permission_note"],
                "size_bytes": size,
                "original_synthetic": True,
                "no_private_user_data": True,
            })
        return {
            "ok": True,
            "schema": CORPUS_SCHEMA,
            "version": CORPUS_VERSION,
            "datasets": datasets,
            "dataset_count": len(datasets),
            "bundled_corpora": bundled,
            "limits": limits,
            "labels": {
                "storage": "each dataset is durable, owner-private and confined to this workspace directory; deleting a dataset removes its workspace directory copy",
                "bundled": "bundled corpora are original synthetic CC0 demonstration data shipped with the app; no private user data is used",
                "weights": "derived sampling weights are deterministic from config",
                "split": "seeded deterministic grouped splits; fingerprint binds displayed rows to the dataset revision",
            },
        }

    def create_dataset(self, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"name"})
        name = _validate_name(body.get("name"))
        limits = _limits()
        with self._lock:
            ds_root = self._check_root(create=True)
            existing = self._list_ds_ids()
            if len(existing) >= limits["max_datasets"]:
                raise _err("too_large", f"dataset limit reached ({limits['max_datasets']})", status=413,
                           reason="dataset_limit", max_datasets=limits["max_datasets"])
            ds_id = self._new_dataset_id()
            now = _now()
            meta = {
                "schema": DATASET_SCHEMA,
                "version": DATASET_VERSION,
                "id": ds_id,
                "name": name,
                "created_at": now,
                "updated_at": now,
                "revision": 1,
                "next_row_seq": 1,
                "next_source_seq": 1,
                "next_history_seq": 1,
                "next_filter_seq": 1,
                "next_transform_seq": 1,
                "sources": [],
                "transforms": [],
                "filters": [],
                "manual_exclusions": {},
                "weights": {"mode": "uniform", "source_weights": {}, "row_weights": {}, "normalize": False},
                "duplicate_analysis": None,
                "split": None,
                "history": [],
                "row_count": 0,
                "rows_sha256": _sha256_bytes(b""),
            }
            self._write(meta, [])
            rows_path = self._ds_dir(ds_id) / "rows.jsonl"
            if not rows_path.exists():
                WSMOD._atomic_write(rows_path, b"", mode=0o600)
            return self._build_detail(meta, [])
        return {}

    def detail(self, dataset_id: str, *, offset: int = 0, limit: int = 25,
               include_excluded: bool = True, split: str | None = None,
               source_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            meta, rows = self._load(dataset_id)
            return self._build_detail(meta, rows, offset=offset, limit=limit,
                                      include_excluded=include_excluded, split_filter=split,
                                      source_filter=source_id)

    def _load_and_detail(self, ds_id: str, meta: dict[str, Any], rows: list[dict[str, Any]],
                         extra: dict[str, Any] | None = None, *, page_limit: int = 25) -> dict[str, Any]:
        out = self._build_detail(meta, rows, offset=0, limit=page_limit if page_limit <= _limits()["preview_limit_max"] else _limits()["preview_limit_max"])
        if extra:
            out["result"] = extra
        return out

    # ---------------------------------------------------------------- import
    def _read_bundled(self, bundled_id: Any, limits: Mapping[str, int]) -> tuple[dict[str, Any], bytes]:
        if not isinstance(bundled_id, str) or bundled_id not in BUNDLED_CORPORA:
            raise _err("invalid_request", "unknown bundled corpus id", reason="unknown_bundled_corpus",
                       field="bundled_id", allowed=sorted(BUNDLED_CORPORA.keys()))
        spec = BUNDLED_CORPORA[bundled_id]
        path = _DATA_DIR / spec["source_file"]
        try:
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError
            raw = path.read_bytes()
        except Exception:
            raise _err("not_found", "bundled corpus file is missing", status=404, reason="bundled_missing")
        if len(raw) > limits["max_source_bytes"]:
            raise _err("oversized", "bundled corpus exceeds the source byte limit", status=413, reason="source_too_large")
        return spec, raw

    def import_source(self, dataset_id: str, body: Any) -> dict[str, Any]:
        allowed = {
            "format", "filename", "content", "content_b64", "bundled_id", "field_mapping",
            "permission_note", "boundary", "delimiter", "expected_revision",
        }
        body = _check_body(body, allowed)
        fmt = body.get("format")
        if fmt is None and body.get("bundled_id") is not None:
            fmt = "bundled"
        if fmt not in FORMATS:
            raise _err("invalid_request", f"format must be one of {', '.join(FORMATS)}", reason="unsupported_format",
                       field="format", allowed=list(FORMATS))
        limits = _limits()
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            blob_b64 = body.get("content_b64")
            text_content = body.get("content")
            delimiter = body.get("delimiter")
            field_mapping_raw = body.get("field_mapping")
            boundary = body.get("boundary")
            if fmt == "bundled":
                spec, raw = self._read_bundled(body.get("bundled_id"), limits)
                parse_kind = {"text": "document", "jsonl": "document", "conversation": "conversation",
                              "preference": "preference"}[spec["format"]]
                parse_format = spec["format"]
                parse_mode = "text" if spec["format"] == "text" else "structured"
                mapping, mapping_mode = _resolve_mapping(parse_kind, spec["field_mapping"])
                boundary = spec["boundary"]
                filename = _safe_filename(None, spec["filename"])
                permission_note = spec["permission_note"]
                delimiter = None
            else:
                parse_format = fmt
                if fmt == "paste":
                    parse_format = "text"
                if fmt == "jsonl":
                    parse_kind = "document"
                elif fmt == "conversation":
                    parse_kind = "conversation"
                elif fmt == "preference":
                    parse_kind = "preference"
                else:
                    parse_kind = "document"
                parse_mode = "text" if fmt in ("paste", "text") else "structured"
                mapping, mapping_mode = _resolve_mapping(parse_kind, field_mapping_raw)
                filename_default = {
                    "paste": "pasted.txt", "text": "upload.txt", "jsonl": "upload.jsonl",
                    "conversation": "conversation.jsonl", "preference": "preference.jsonl",
                }[fmt]
                filename = _safe_filename(body.get("filename"), filename_default)
                permission_note = _sanitize_note(
                    body.get("permission_note"),
                    "Imported locally by this workspace owner. Use only data you have permission to train on; kept private in this owner workspace.",
                )
                if blob_b64 is not None and text_content is not None:
                    raise _err("invalid_request", "provide either content or content_b64, not both",
                               reason="invalid_request", field="content")
                if blob_b64 is not None:
                    if not isinstance(blob_b64, str):
                        raise _err("invalid_request", "content_b64 must be a string", reason="invalid_request",
                                   field="content_b64")
                    if len(blob_b64) > limits["max_source_bytes"] * 2 + 16:
                        raise _err("oversized", "source exceeds the byte limit", status=413, reason="source_too_large",
                                   max_bytes=limits["max_source_bytes"])
                    try:
                        raw = base64.b64decode(blob_b64, validate=True)
                    except (binascii.Error, ValueError):
                        raise _err("invalid_request", "content_b64 is not valid base64", reason="invalid_base64",
                                   field="content_b64")
                elif text_content is not None:
                    if not isinstance(text_content, str):
                        raise _err("invalid_request", "content must be a string", reason="invalid_request",
                                   field="content")
                    try:
                        raw = text_content.encode("utf-8")
                    except UnicodeEncodeError:
                        raise _err("invalid_request", "content contains unpaired surrogates", reason="invalid_text",
                                   field="content")
                else:
                    raise _err("invalid_request", "content or content_b64 is required", reason="invalid_request",
                               field="content")
                if len(raw) > limits["max_source_bytes"]:
                    raise _err("oversized", f"source is {len(raw)} bytes; limit is {limits['max_source_bytes']}",
                               status=413, reason="source_too_large", bytes=len(raw),
                               max_bytes=limits["max_source_bytes"])
                if len(raw) == 0:
                    raise _err("invalid_request", "source content is empty (0 bytes)", reason="empty_source",
                               field="content")
                if parse_mode == "text":
                    if boundary is None:
                        boundary = "blank_line"
                    if boundary not in BOUNDARIES:
                        raise _err("invalid_request", f"boundary must be one of {', '.join(BOUNDARIES)}",
                                   reason="invalid_request", field="boundary", allowed=list(BOUNDARIES))
                    if boundary == "custom":
                        if not isinstance(delimiter, str) or not (1 <= len(delimiter) <= 64) or "\x00" in delimiter:
                            raise _err("invalid_request", "custom delimiter must be 1..64 characters without NUL",
                                       reason="invalid_request", field="delimiter")
                    else:
                        delimiter = None
                else:
                    boundary = None
                    delimiter = None

            # Parse before mutating anything.
            if parse_mode == "text":
                parsed = _parse_text(raw, boundary=str(boundary), delimiter=delimiter,
                                     max_row_chars=limits["max_row_chars"])
            else:
                parsed = _parse_structured(raw, kind=parse_kind, mapping=mapping,
                                           max_row_chars=limits["max_row_chars"])
            if len(rows) + len(parsed["rows"]) > limits["max_rows"]:
                raise _err(
                    "too_large",
                    f"adding {len(parsed['rows'])} accepted rows would exceed the dataset row limit ({limits['max_rows']})",
                    status=413, reason="row_limit", existing_rows=len(rows), accepted_rows=len(parsed["rows"]),
                    max_rows=limits["max_rows"],
                )
            existing_sources = {str(s["id"]) for s in (meta.get("sources") or [])}
            source_id = self._new_source_id(existing_sources)
            source_seq = int(meta.get("next_source_seq", 1))
            meta["next_source_seq"] = source_seq + 1
            now = _now()
            ops = [str(t["op"]) for t in (meta.get("transforms") or [])]
            new_rows: list[dict[str, Any]] = []
            for idx, parsed_row in enumerate(parsed["rows"], start=1):
                seq = int(meta.get("next_row_seq", 1))
                meta["next_row_seq"] = seq + 1
                row = {
                    "id": f"r-{seq:06d}",
                    "source_id": source_id,
                    "source_row": idx,
                    "line_number": int(parsed_row.get("line_number") or idx),
                    "kind": parse_kind,
                    "raw": copy.deepcopy(parsed_row["raw"]),
                }
                _derive_row(row, ops)
                new_rows.append(row)
            diagnostics_payload = parsed["diagnostics"].payload()
            source_meta = {
                "id": source_id,
                "format": fmt,
                "parse_format": parse_format,
                "kind": parse_kind,
                "filename": filename,
                "raw_stored": True,
                "raw_deleted_at": None,
                "deleted_at": None,
                "rows_removed": False,
                "raw_bytes": len(raw),
                "raw_sha256": _sha256_bytes(raw),
                "imported_at": now,
                "field_mapping": dict(mapping),
                "field_mapping_mode": mapping_mode,
                "boundary": boundary,
                "delimiter": delimiter,
                "permission_note": permission_note,
                "accepted_rows": int(parsed["accepted"]),
                "rejected_rows": int(parsed["rejected"]),
                "total_records": int(parsed["total_records"]),
                "blank_lines_ignored": int(parsed["blank_lines_ignored"]),
                "diagnostics": diagnostics_payload,
                "warnings": (
                    ([{"code": "rejected_rows", "message": f"{parsed['rejected']} record(s) rejected; see diagnostics"}] if parsed["rejected"] else [])
                    + ([{"code": "no_rows_accepted", "message": "No rows were accepted from this source"}] if parsed["accepted"] == 0 else [])
                ),
                "raw_copy": "owner-private workspace copy, mode 0600; delete on request",
            }
            # Write raw copy first, then rows/meta; roll back raw copy on save failure.
            src_dir = self._ds_dir(dataset_id) / "sources"
            if src_dir.is_symlink():
                raise _err("unsafe_path", "corpus source directory must not be a symlink", status=409, reason="unsafe_path")
            try:
                src_dir.mkdir(mode=0o700, exist_ok=True)
                os.chmod(src_dir, 0o700)
            except Exception as exc:
                raise _err("write_failed", f"could not create corpus source directory: {type(exc).__name__}",
                           status=500, reason="corpus_store_failed")
            raw_path = self._raw_path(self._ds_dir(dataset_id), source_id)
            new_meta = copy.deepcopy(meta)
            new_meta["sources"] = list(new_meta.get("sources") or []) + [source_meta]
            new_rows_all = list(rows) + new_rows
            self._push_history(
                new_meta, "import_source",
                f"Imported {fmt} source {filename} ({parsed['accepted']} accepted, {parsed['rejected']} rejected)",
                inverse={"kind": "remove_source", "source_id": source_id}, reversible=True,
            )
            self._touch(new_meta)
            try:
                WSMOD._atomic_write(raw_path, raw, mode=0o600)
            except Exception as exc:
                raise _err("write_failed", f"could not store source copy: {type(exc).__name__}",
                           status=500, reason="corpus_store_failed")
            try:
                self._write(new_meta, new_rows_all)
            except Exception:
                try:
                    if raw_path.exists():
                        raw_path.unlink()
                except Exception:
                    pass
                raise
            return self._load_and_detail(dataset_id, new_meta, new_rows_all, extra={
                "op": "import_source",
                "source_id": source_id,
                "source": self._public_source(source_meta),
                "accepted_rows": int(parsed["accepted"]),
                "rejected_rows": int(parsed["rejected"]),
                "diagnostics": diagnostics_payload,
            })

    # ------------------------------------------------------------ transforms
    def transforms_action(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"action", "transform", "op", "transform_id", "expected_revision"}, required={"action"})
        action = body.get("action")
        limits = _limits()
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            new_meta = copy.deepcopy(meta)
            meta_changed_rows = False
            if action == "add":
                raw_t = body.get("transform")
                if raw_t is None and body.get("op") is not None:
                    raw_t = {"op": body.get("op")}
                if not isinstance(raw_t, Mapping):
                    raise _err("invalid_request", "transform must be an object with an op", reason="invalid_request",
                               field="transform")
                unknown = sorted(str(k) for k in raw_t.keys() if str(k) not in ("op", "params"))
                if unknown:
                    raise _err("invalid_request", f"unknown transform field(s): {', '.join(unknown)}",
                               reason="invalid_request", field="transform")
                op = raw_t.get("op")
                if op not in TRANSFORM_INFO:
                    raise _err("invalid_request", f"unsupported transform op {op!r}", reason="unsupported_transform",
                               field="transform.op", allowed=list(TRANSFORM_INFO))
                params = raw_t.get("params")
                if params not in (None, {}):
                    raise _err("invalid_request", "transforms do not accept parameters", reason="invalid_request",
                               field="transform.params")
                tlist = list(new_meta.get("transforms") or [])
                if len(tlist) >= limits["max_transforms"]:
                    raise _err("too_large", f"transform limit reached ({limits['max_transforms']})", status=413,
                               reason="transform_limit", max_transforms=limits["max_transforms"])
                if any(t.get("op") == op for t in tlist):
                    raise _err("conflict", f"transform {op!r} is already active", status=409,
                               reason="duplicate_transform", field="transform.op")
                seq = int(new_meta.get("next_transform_seq", 1))
                new_meta["next_transform_seq"] = seq + 1
                tid = f"tr-{seq:06d}"
                tlist.append({"id": tid, "op": op, "params": {}})
                new_meta["transforms"] = tlist
                self._push_history(new_meta, "add_transform", f"Added transform {op}",
                                   inverse={"kind": "remove_transform", "transform_id": tid})
                meta_changed_rows = True
            elif action == "remove":
                tid = body.get("transform_id")
                tlist = list(new_meta.get("transforms") or [])
                idx = next((i for i, t in enumerate(tlist) if t.get("id") == tid), None)
                if idx is None:
                    raise _err("not_found", "transform is not active", status=404, reason="unknown_transform",
                               transform_id=tid)
                removed = tlist[idx]
                tlist = tlist[:idx] + tlist[idx + 1:]
                new_meta["transforms"] = tlist
                self._push_history(new_meta, "remove_transform", f"Removed transform {removed.get('op')}",
                                   inverse={"kind": "restore_transform", "index": idx, "transform": removed})
                meta_changed_rows = True
            elif action == "clear":
                old = copy.deepcopy(new_meta.get("transforms") or [])
                if not old:
                    raise _err("conflict", "no transforms are active", status=409, reason="nothing_to_clear")
                new_meta["transforms"] = []
                self._push_history(new_meta, "clear_transforms", f"Cleared {len(old)} transform(s)",
                                   inverse={"kind": "restore_transforms", "transforms": old})
                meta_changed_rows = True
            else:
                raise _err("invalid_request", "action must be add, remove or clear", reason="invalid_request",
                           field="action")
            if meta_changed_rows:
                _recompute_rows(rows, new_meta)
            self._touch(new_meta)
            self._write(new_meta, rows)
            return self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": f"transforms.{action}",
                "transforms": copy.deepcopy(new_meta.get("transforms") or []),
            })

    # --------------------------------------------------------------- filters
    def filters_action(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"action", "filter", "filter_id", "expected_revision"}, required={"action"})
        action = body.get("action")
        limits = _limits()
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            new_meta = copy.deepcopy(meta)
            if action == "add":
                rule = _normalize_filter(body.get("filter"))
                flist = list(new_meta.get("filters") or [])
                if len(flist) >= limits["max_filters"]:
                    raise _err("too_large", f"filter limit reached ({limits['max_filters']})", status=413,
                               reason="filter_limit", max_filters=limits["max_filters"])
                if any(f.get("type") == rule["type"] and f.get("value") == rule["value"] for f in flist):
                    raise _err("conflict", "an identical filter rule is already active", status=409,
                               reason="duplicate_filter", field="filter")
                seq = int(new_meta.get("next_filter_seq", 1))
                new_meta["next_filter_seq"] = seq + 1
                fid = f"flt-{seq:06d}"
                entry = {"id": fid, **rule}
                flist.append(entry)
                new_meta["filters"] = flist
                self._push_history(new_meta, "add_filter", f"Added filter {rule['type']}" +
                                   (f" ({rule['value']})" if rule["value"] is not None else ""),
                                   inverse={"kind": "remove_filter", "filter_id": fid})
            elif action == "remove":
                fid = body.get("filter_id")
                flist = list(new_meta.get("filters") or [])
                idx = next((i for i, f in enumerate(flist) if f.get("id") == fid), None)
                if idx is None:
                    raise _err("not_found", "filter is not active", status=404, reason="unknown_filter", filter_id=fid)
                removed = flist[idx]
                flist = flist[:idx] + flist[idx + 1:]
                new_meta["filters"] = flist
                self._push_history(new_meta, "remove_filter", f"Removed filter {removed.get('type')}",
                                   inverse={"kind": "restore_filter", "index": idx, "filter": removed})
            elif action == "clear":
                old = copy.deepcopy(new_meta.get("filters") or [])
                if not old:
                    raise _err("conflict", "no filters are active", status=409, reason="nothing_to_clear")
                new_meta["filters"] = []
                self._push_history(new_meta, "clear_filters", f"Cleared {len(old)} filter(s)",
                                   inverse={"kind": "restore_filters", "filters": old})
            else:
                raise _err("invalid_request", "action must be add, remove or clear", reason="invalid_request",
                           field="action")
            # Filter changes are metadata-only, no row recomputation required.
            self._touch(new_meta)
            self._write(new_meta, rows)
            return self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": f"filters.{action}",
                "filters": copy.deepcopy(new_meta.get("filters") or []),
            })

    def row_exclusions(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"row_id", "row_ids", "excluded", "expected_revision"}, required={"excluded"})
        excluded = _validate_bool(body.get("excluded"), "excluded", True)
        raw_ids: list[Any] = []
        if body.get("row_id") is not None:
            raw_ids.append(body.get("row_id"))
        if body.get("row_ids") is not None:
            if not isinstance(body.get("row_ids"), list):
                raise _err("invalid_request", "row_ids must be a list", reason="invalid_request", field="row_ids")
            raw_ids.extend(body.get("row_ids"))
        if not raw_ids:
            raise _err("invalid_request", "row_id or row_ids is required", reason="invalid_request", field="row_ids")
        if len(raw_ids) > 2000:
            raise _err("invalid_request", "at most 2000 row ids per request", reason="invalid_request", field="row_ids")
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            row_ids = {str(r["id"]) for r in rows}
            ids = [str(x) for x in raw_ids]
            unknown = [x for x in ids if x not in row_ids]
            if unknown:
                raise _err("invalid_request", "row id was not found in this dataset", reason="unknown_row",
                           field="row_ids", count=len(unknown))
            ids = sorted(set(ids))
            new_meta = copy.deepcopy(meta)
            manual = dict(new_meta.get("manual_exclusions") or {})
            prev: dict[str, Any] = {}
            changed = 0
            now = _now()
            for rid in ids:
                prev[rid] = copy.deepcopy(manual.get(rid))
                if excluded:
                    if rid not in manual:
                        manual[rid] = {"excluded_at": now}
                        changed += 1
                else:
                    if rid in manual:
                        manual.pop(rid, None)
                        changed += 1
            if changed == 0:
                return self._load_and_detail(dataset_id, meta, rows, extra={
                    "op": "row_exclusions", "changed": 0, "excluded": excluded,
                })
            new_meta["manual_exclusions"] = manual
            self._push_history(
                new_meta, "row_exclusions",
                f"{'Excluded' if excluded else 'Included'} {changed} row(s) manually (reversible)",
                inverse={"kind": "restore_exclusions", "previous": prev},
            )
            self._touch(new_meta)
            self._write(new_meta, rows)
            return self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": "row_exclusions", "changed": changed, "excluded": excluded, "row_ids": ids,
            })

    # --------------------------------------------------------------- weights
    def set_weights(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"mode", "source_weights", "row_weights", "normalize", "expected_revision"})
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            current = meta.get("weights") or {}
            merged = {
                "mode": body.get("mode", current.get("mode", "uniform")),
                "source_weights": body.get("source_weights", current.get("source_weights") or {}),
                "row_weights": body.get("row_weights", current.get("row_weights") or {}),
                "normalize": body.get("normalize", current.get("normalize", False)),
            }
            cfg = _validate_weights_config(merged, meta, rows, strict=True)
            new_meta = copy.deepcopy(meta)
            old_cfg = copy.deepcopy(new_meta.get("weights") or {})
            new_meta["weights"] = cfg
            exclusions = _exclusion_map(new_meta, rows)
            exact_groups = _cached_groups(rows, near_enabled=False, threshold=0.8)
            _effective_weights(new_meta, rows, exclusions, exact_groups, strict=True)
            self._push_history(
                new_meta, "weights_update",
                f"Updated sampling weights (mode {cfg['mode']}, normalize={cfg['normalize']})",
                inverse={"kind": "restore_weights", "weights": old_cfg},
            )
            self._touch(new_meta)
            self._write(new_meta, rows)
            return self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": "weights_update", "weights": copy.deepcopy(cfg),
            })

    # ------------------------------------------------------------ duplicates
    def analyze_duplicates(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"near_enabled", "threshold", "expected_revision"})
        near_enabled = _validate_bool(body.get("near_enabled"), "near_enabled", True)
        threshold_raw = body.get("threshold", 0.8)
        if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, (int, float)):
            raise _err("invalid_request", "threshold must be a number", reason="invalid_request", field="threshold")
        threshold = float(threshold_raw)
        if not math.isfinite(threshold) or threshold < 0.05 or threshold > 1.0:
            raise _err("invalid_request", "threshold must be finite and between 0.05 and 1.0",
                       reason="invalid_request", field="threshold")
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            if near_enabled:
                _cached_groups(rows, near_enabled=True, threshold=threshold)
            new_meta = copy.deepcopy(meta)
            new_meta["duplicate_analysis"] = {
                "near_enabled": bool(near_enabled),
                "threshold": threshold,
                "computed_at": _now(),
                "basis_digest": _basis_digest(rows),
            }
            self._push_history(
                new_meta, "near_duplicate_analysis",
                f"{'Computed' if near_enabled else 'Disabled'} near-duplicate grouping (threshold {threshold})",
                reversible=False,
            )
            self._touch(new_meta)
            self._write(new_meta, rows)
            return self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": "duplicates_analysis", "near_enabled": bool(near_enabled), "threshold": threshold,
            })

    # ----------------------------------------------------------------- split
    def make_split(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"seed", "ratios", "grouping", "near_threshold", "expected_revision"})
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            seed_raw = body.get("seed", ((meta.get("split") or {}).get("config") or {}).get("seed", 42))
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0 or seed_raw > 2**63 - 1:
                raise _err("invalid_request", "seed must be an integer between 0 and 2^63-1", reason="invalid_request",
                           field="seed")
            seed = int(seed_raw)
            ratios = _validate_ratios(body.get("ratios"))
            grouping = body.get("grouping", "exact")
            if grouping not in ("exact", "near"):
                raise _err("invalid_request", "grouping must be exact or near", reason="invalid_request",
                           field="grouping", allowed=["exact", "near"])
            threshold_raw = body.get("near_threshold", 0.8)
            if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, (int, float)):
                raise _err("invalid_request", "near_threshold must be a number", reason="invalid_request",
                           field="near_threshold")
            near_threshold = float(threshold_raw)
            if not math.isfinite(near_threshold) or near_threshold < 0.05 or near_threshold > 1.0:
                raise _err("invalid_request", "near_threshold must be finite and between 0.05 and 1.0",
                           reason="invalid_request", field="near_threshold")
            groups = _cached_groups(rows, near_enabled=(grouping == "near"), threshold=near_threshold)
            exclusions = _exclusion_map(meta, rows)
            eligible = [r for r in rows if str(r["id"]) not in exclusions]
            row_split, group_split = _assign_split(eligible, groups["row_group"], seed, ratios)
            basis = _basis_digest(rows)
            new_meta = copy.deepcopy(meta)
            old_split = copy.deepcopy(new_meta.get("split"))
            split_obj = {
                "config": {
                    "seed": seed,
                    "ratios": ratios,
                    "grouping": grouping,
                    "near_threshold": near_threshold,
                },
                "basis_digest": basis,
                "assignments": {k: row_split[k] for k in sorted(row_split)},
                "group_splits": dict(sorted(group_split.items())),
                "row_groups": {str(r["id"]): str(groups["row_group"][str(r["id"])]) for r in rows},
                "created_at": _now(),
                "group_count": len(group_split),
            }
            new_meta["split"] = split_obj
            self._push_history(
                new_meta, "split",
                f"Generated seeded grouped split (seed {seed}, grouping {grouping}, {len(eligible)} included rows, {len(group_split)} groups)",
                inverse={"kind": "restore_split", "split": old_split},
            )
            self._touch(new_meta)
            self._write(new_meta, rows)
            out = self._load_and_detail(dataset_id, new_meta, rows, extra={
                "op": "split", "split_created": True,
            })
            return out

    # ------------------------------------------------- held-out evaluation only
    def evaluation_rows(self, dataset_id: str, body: Any = None) -> dict[str, Any]:
        """Included validation/test rows for read-only evaluation (never fitting).

        Ticket 41 uses this only to report held-out coverage/compression.  The
        rows and their fingerprint are explicitly separate from the authoritative
        train rows returned by :meth:`train_rows`.
        """
        if body is None:
            body = {}
        body = _check_body(body if isinstance(body, dict) else {}, {"expected_revision"})
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            detail = self._build_detail(meta, rows, offset=0, limit=1, include_excluded=True)
            split_view = detail.get("split")
            if split_view is None:
                raise _err("stale", "no train/validation/test split has been generated", status=409,
                           reason="split_missing")
            if split_view.get("stale"):
                raise _err("stale", "split is stale because rows or transforms changed; regenerate the split",
                           status=409, reason="split_stale", stale_reasons=split_view.get("stale_reasons"))
            summary = split_view["summary"]
            if summary.get("unassigned_rows", 0) > 0 or summary.get("unknown_assigned_rows", 0) > 0:
                raise _err("stale", "split assignments are incomplete after row changes; regenerate the split",
                           status=409, reason="split_incomplete",
                           unassigned_rows=summary.get("unassigned_rows", 0),
                           unknown_assigned_rows=summary.get("unknown_assigned_rows", 0))
            leakage = split_view.get("leakage") or {}
            if not leakage.get("safe", False):
                raise _err("conflict", "leakage detected across splits; regenerate the split before evaluation rows",
                           status=409, reason="leakage_detected",
                           groups_spanning_count=leakage.get("groups_spanning_count", 0),
                           near_duplicate_cross_split_groups=leakage.get("near_duplicate_cross_split_groups", 0))
            exclusions = _exclusion_map(meta, rows)
            exact_groups = _cached_groups(rows, near_enabled=False, threshold=0.8)
            weights_eff, _weight_info = _effective_weights(meta, rows, exclusions, exact_groups)
            assignments = split_view.get("assignments") or {}
            out_rows: list[dict[str, Any]] = []
            for row in sorted(rows, key=lambda r: str(r["id"])):
                rid = str(row["id"])
                if rid in exclusions:
                    continue
                split = assignments.get(rid)
                if split not in ("validation", "test"):
                    continue
                out_rows.append({
                    "row_id": rid,
                    "id": rid,
                    "split": split,
                    "kind": row["kind"],
                    "text": row["transformed_text"],
                    "structured": copy.deepcopy(row["transformed"]),
                    "content_hash": row["content_hash"],
                    "source_id": row["source_id"],
                    "sampling_weight": float(weights_eff.get(rid, 1.0)),
                })
            dataset_fp = detail["dataset_fingerprint"]
            eval_fp = _sha256_json({
                "dataset_fingerprint": dataset_fp,
                "rows": [{"row_id": r["row_id"], "split": r["split"],
                          "content_hash": r["content_hash"]} for r in out_rows],
            })
            return {
                "ok": True, "schema": CORPUS_SCHEMA, "version": CORPUS_VERSION,
                "dataset_id": meta["id"], "dataset_revision": int(meta.get("revision", 0)),
                "dataset_fingerprint": dataset_fp,
                "evaluation_rows_fingerprint": eval_fp,
                "count": len(out_rows),
                "split_counts": {
                    "validation": sum(1 for r in out_rows if r["split"] == "validation"),
                    "test": sum(1 for r in out_rows if r["split"] == "test"),
                },
                "rows": out_rows,
                "labels": {
                    "usage": "held-out evaluation rows only; never used to fit pair counts, merges or vocabulary",
                    "fingerprint": "evaluation_rows_fingerprint binds the exact held-out rows and split assignment",
                },
            }

    # ------------------------------------------------------------ train rows
    def train_rows(self, dataset_id: str, body: Any = None) -> dict[str, Any]:
        if body is None:
            body = {}
        body = _check_body(body if isinstance(body, dict) else {}, {"expected_revision"})
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            limits = _limits()
            detail = self._build_detail(meta, rows, offset=0, limit=1, include_excluded=True)
            split_view = detail.get("split")
            if split_view is None:
                raise _err("stale", "no train/validation/test split has been generated", status=409,
                           reason="split_missing")
            if split_view.get("stale"):
                raise _err("stale", "split is stale because rows or transforms changed; regenerate the split",
                           status=409, reason="split_stale", stale_reasons=split_view.get("stale_reasons"))
            summary = split_view["summary"]
            if summary.get("unassigned_rows", 0) > 0 or summary.get("unknown_assigned_rows", 0) > 0:
                raise _err("stale", "split assignments are incomplete after row changes; regenerate the split",
                           status=409, reason="split_incomplete",
                           unassigned_rows=summary.get("unassigned_rows", 0),
                           unknown_assigned_rows=summary.get("unknown_assigned_rows", 0))
            leakage = split_view.get("leakage") or {}
            if not leakage.get("safe", False):
                raise _err("conflict", "leakage detected across splits; regenerate the split before using training rows",
                           status=409, reason="leakage_detected",
                           groups_spanning_count=leakage.get("groups_spanning_count", 0),
                           near_duplicate_cross_split_groups=leakage.get("near_duplicate_cross_split_groups", 0))
            exclusions = _exclusion_map(meta, rows)
            exact_groups = _cached_groups(rows, near_enabled=False, threshold=0.8)
            weights_eff, weight_info = _effective_weights(meta, rows, exclusions, exact_groups)
            split_cfg = split_view["config"]
            if split_cfg.get("grouping") == "near":
                groups = _cached_groups(rows, near_enabled=True, threshold=float(split_cfg.get("near_threshold", 0.8)))
            else:
                groups = exact_groups
            group_map = groups["row_group"]
            assignments = split_view.get("assignments") or {}
            train_rows_out: list[dict[str, Any]] = []
            for row in sorted(rows, key=lambda r: str(r["id"])):
                rid = str(row["id"])
                if rid in exclusions:
                    continue
                if assignments.get(rid) != "train":
                    continue
                train_rows_out.append({
                    "row_id": rid,
                    "id": rid,
                    "kind": row["kind"],
                    "text": row["transformed_text"],
                    "structured": copy.deepcopy(row["transformed"]),
                    "content_hash": row["content_hash"],
                    "group_id": group_map.get(rid),
                    "source_id": row["source_id"],
                    "sampling_weight": float(weights_eff.get(rid, 1.0)),
                    "transformed_bytes": int(row["transformed_bytes"]),
                    "transformed_chars": int(row["transformed_chars"]),
                    "normalization": list(row.get("normalization") or []),
                    "flags": copy.deepcopy(row["flags"]),
                })
            if not train_rows_out:
                raise _err("conflict", "the train split has no included rows", status=409, reason="empty_train_split")
            dataset_fp = detail["dataset_fingerprint"]
            rows_fp = _sha256_json([
                {"row_id": r["row_id"], "content_hash": r["content_hash"],
                 "sampling_weight": round(float(r["sampling_weight"]), 9)}
                for r in train_rows_out
            ])
            train_fingerprint = _sha256_json({
                "dataset_fingerprint": dataset_fp,
                "split_config": split_view.get("config"),
                "rows": [{"row_id": r["row_id"], "content_hash": r["content_hash"],
                          "sampling_weight": round(float(r["sampling_weight"]), 9)} for r in train_rows_out],
            })
            total_weight = sum(float(r["sampling_weight"]) for r in train_rows_out)
            counts = split_view["summary"]["row_counts"]
            return {
                "ok": True,
                "schema": CORPUS_SCHEMA,
                "version": CORPUS_VERSION,
                "dataset_id": meta["id"],
                "dataset_revision": int(meta.get("revision", 0)),
                "dataset_fingerprint": dataset_fp,
                "split": "train",
                "split_config": copy.deepcopy(split_cfg),
                "count": len(train_rows_out),
                "total_weight": round(total_weight, 6),
                "rows_fingerprint": rows_fp,
                "train_rows_fingerprint": train_fingerprint,
                "rows": train_rows_out,
                "excluded_from_train": {
                    "validation_rows": int(counts.get("validation", 0)),
                    "test_rows": int(counts.get("test", 0)),
                    "excluded_or_manual_rows": int(detail["summary"]["excluded_rows"]),
                },
                "leakage": copy.deepcopy(leakage),
                "weights": copy.deepcopy(weight_info),
                "limits": limits,
                "labels": {
                    "explicit": "these are the explicit authoritative training rows for ticket 41; validation, test and excluded rows are excluded",
                    "tokenizer": "fit tokenizer vocabulary/merges on these train rows only; never on validation or test rows",
                    "fingerprint": "train_rows_fingerprint binds this exact ordered row list, content hashes, weights, split config and dataset fingerprint",
                    "weights": "sampling weights are derived from config, not fitted",
                },
            }

    # ------------------------------------------------------------------ undo
    def undo(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"expected_revision"})
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            hist = list(meta.get("history") or [])
            target_idx = None
            for i in range(len(hist) - 1, -1, -1):
                e = hist[i]
                if e.get("reversible") and not e.get("undone") and isinstance(e.get("inverse"), Mapping):
                    target_idx = i
                    break
            if target_idx is None:
                raise _err("conflict", "no reversible edit is available to undo", status=409,
                           reason="nothing_to_undo")
            new_meta = copy.deepcopy(meta)
            new_rows = copy.deepcopy(rows)
            target = new_meta["history"][target_idx]
            inv = target["inverse"]
            kind = inv.get("kind")
            rows_changed = False
            raw_delete: str | None = None
            if kind == "remove_source":
                sid = str(inv.get("source_id"))
                src = next((s for s in new_meta.get("sources") or [] if s.get("id") == sid), None)
                if src is None:
                    raise _err("conflict", "undo target source no longer exists", status=409, reason="undo_unavailable")
                new_meta["sources"] = [s for s in new_meta.get("sources") or [] if s.get("id") != sid]
                new_rows = [r for r in new_rows if r.get("source_id") != sid]
                for rid in [r for r in list((new_meta.get("manual_exclusions") or {}).keys())
                            if not any(str(x["id"]) == rid for x in new_rows)]:
                    new_meta["manual_exclusions"].pop(rid, None)
                if isinstance(new_meta.get("weights"), dict):
                    (new_meta["weights"].get("source_weights") or {}).pop(sid, None)
                raw_delete = sid
                rows_changed = True
            elif kind == "remove_transform":
                tid = inv.get("transform_id")
                tlist = list(new_meta.get("transforms") or [])
                idx = next((i for i, t in enumerate(tlist) if t.get("id") == tid), None)
                if idx is None:
                    raise _err("conflict", "undo target transform no longer exists", status=409,
                               reason="undo_unavailable")
                new_meta["transforms"] = tlist[:idx] + tlist[idx + 1:]
                rows_changed = True
            elif kind == "restore_transform":
                t = copy.deepcopy(inv.get("transform"))
                if not isinstance(t, Mapping) or t.get("op") not in TRANSFORM_INFO:
                    raise _err("conflict", "undo target transform is invalid", status=409, reason="undo_unavailable")
                tlist = list(new_meta.get("transforms") or [])
                used = {x.get("id") for x in tlist}
                if t.get("id") in used:
                    seq = int(new_meta.get("next_transform_seq", 1))
                    new_meta["next_transform_seq"] = seq + 1
                    t["id"] = f"tr-{seq:06d}"
                idx = max(0, min(int(inv.get("index", len(tlist))), len(tlist)))
                tlist.insert(idx, {"id": t["id"], "op": t["op"], "params": {}})
                new_meta["transforms"] = tlist
                rows_changed = True
            elif kind == "restore_transforms":
                new_meta["transforms"] = copy.deepcopy(inv.get("transforms") or [])
                rows_changed = True
            elif kind == "remove_filter":
                fid = inv.get("filter_id")
                flist = list(new_meta.get("filters") or [])
                idx = next((i for i, f in enumerate(flist) if f.get("id") == fid), None)
                if idx is None:
                    raise _err("conflict", "undo target filter no longer exists", status=409, reason="undo_unavailable")
                new_meta["filters"] = flist[:idx] + flist[idx + 1:]
            elif kind == "restore_filter":
                f = copy.deepcopy(inv.get("filter"))
                if not isinstance(f, Mapping) or f.get("type") not in FILTER_INFO:
                    raise _err("conflict", "undo target filter is invalid", status=409, reason="undo_unavailable")
                flist = list(new_meta.get("filters") or [])
                used = {x.get("id") for x in flist}
                if f.get("id") in used:
                    seq = int(new_meta.get("next_filter_seq", 1))
                    new_meta["next_filter_seq"] = seq + 1
                    f["id"] = f"flt-{seq:06d}"
                idx = max(0, min(int(inv.get("index", len(flist))), len(flist)))
                flist.insert(idx, dict(f))
                new_meta["filters"] = flist
            elif kind == "restore_filters":
                new_meta["filters"] = copy.deepcopy(inv.get("filters") or [])
            elif kind == "restore_exclusions":
                manual = dict(new_meta.get("manual_exclusions") or {})
                for rid, prev in (inv.get("previous") or {}).items():
                    if prev is None:
                        manual.pop(rid, None)
                    else:
                        manual[rid] = copy.deepcopy(prev)
                new_meta["manual_exclusions"] = manual
            elif kind == "restore_weights":
                w = copy.deepcopy(inv.get("weights") or {})
                new_meta["weights"] = {
                    "mode": w.get("mode", "uniform"),
                    "source_weights": dict(w.get("source_weights") or {}),
                    "row_weights": dict(w.get("row_weights") or {}),
                    "normalize": bool(w.get("normalize", False)),
                }
            elif kind == "restore_split":
                new_meta["split"] = copy.deepcopy(inv.get("split"))
            else:
                raise _err("conflict", "undo target is not supported", status=409, reason="undo_unavailable")
            if rows_changed:
                _recompute_rows(new_rows, new_meta)
            target["undone"] = True
            target["undone_at"] = _now()
            self._push_history(
                new_meta, "undo", f"Undid earlier edit: {target.get('op')} ({target.get('summary')})",
                reversible=False,
            )
            self._touch(new_meta)
            self._write(new_meta, new_rows)
            if raw_delete is not None:
                try:
                    self._delete_raw(self._ds_dir(dataset_id), raw_delete)
                except CorpusError:
                    pass
            return self._load_and_detail(dataset_id, new_meta, new_rows, extra={
                "op": "undo", "undone_edit": {
                    "id": target.get("id"), "op": target.get("op"), "summary": target.get("summary"),
                },
            })

    # --------------------------------------------------------- source delete
    def delete_source(self, dataset_id: str, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"source_id", "remove_rows", "expected_revision"}, required={"source_id"})
        source_id = body.get("source_id")
        if not isinstance(source_id, str) or not SOURCE_ID_RE.match(source_id):
            raise _err("invalid_request", "source_id is not a valid source id", reason="invalid_request",
                       field="source_id")
        remove_rows = _validate_bool(body.get("remove_rows"), "remove_rows", True)
        with self._lock:
            meta, rows = self._load(dataset_id)
            _validate_expected_revision(meta, body)
            src = next((s for s in meta.get("sources") or [] if s.get("id") == source_id), None)
            if src is None:
                raise _err("not_found", "source was not found in this dataset", status=404, reason="unknown_source",
                           source_id=source_id)
            ds_dir = self._ds_dir(dataset_id)
            new_meta = copy.deepcopy(meta)
            new_src = next(s for s in new_meta["sources"] if s.get("id") == source_id)
            raw_existed = self._raw_path(ds_dir, source_id).is_file()
            now = _now()
            removed_rows = 0
            new_rows = list(rows)
            if remove_rows:
                before = len(new_rows)
                new_rows = [r for r in new_rows if r.get("source_id") != source_id]
                removed_rows = before - len(new_rows)
                new_src["rows_removed"] = True
                new_src["rows_removed_count"] = removed_rows
                new_src["raw_stored"] = False
                new_src["raw_deleted_at"] = now
                new_src["deleted_at"] = now
                removed_ids = {str(r["id"]) for r in rows if r.get("source_id") == source_id}
                manual = dict(new_meta.get("manual_exclusions") or {})
                for rid in removed_ids:
                    manual.pop(rid, None)
                new_meta["manual_exclusions"] = manual
                if isinstance(new_meta.get("weights"), dict):
                    rw = dict(new_meta["weights"].get("row_weights") or {})
                    for rid in removed_ids:
                        rw.pop(rid, None)
                    new_meta["weights"]["row_weights"] = rw
                    sw = dict(new_meta["weights"].get("source_weights") or {})
                    sw.pop(source_id, None)
                    new_meta["weights"]["source_weights"] = sw
            else:
                new_src["raw_stored"] = False
                new_src["raw_deleted_at"] = now
                new_src["deleted_at"] = None
                new_src["rows_removed"] = False
            self._push_history(
                new_meta, "delete_source",
                f"Deleted workspace copy of source {new_src.get('filename')} on request" +
                (f" and removed {removed_rows} row(s)" if remove_rows else " (rows kept)"),
                reversible=False,
            )
            self._touch(new_meta)
            self._write(new_meta, new_rows)
            # Delete the raw workspace copy only after metadata/rows saved.
            raw_deleted = False
            try:
                raw_deleted = self._delete_raw(ds_dir, source_id)
            except CorpusError:
                raw_deleted = False
            out = self._load_and_detail(dataset_id, new_meta, new_rows, extra={
                "op": "delete_source",
                "source_id": source_id,
                "workspace_copy_deleted": bool(raw_deleted or raw_existed is False),
                "raw_copy_existed": bool(raw_existed),
                "rows_removed": int(removed_rows),
                "rows_kept": 0 if remove_rows else int(new_src.get("accepted_rows", 0)),
                "source_deleted": True,
                "note": "workspace raw copy removed and verified absent" if not self._raw_path(ds_dir, source_id).exists()
                        else "workspace raw copy was not present",
            })
            return out

    def delete_dataset(self, dataset_id: str) -> dict[str, Any]:
        ds_id = self._ds_id(dataset_id)
        with self._lock:
            ds_dir = self._ds_dir(ds_id)
            if ds_dir.is_symlink():
                raise _err("unsafe_path", "dataset directory must not be a symlink", status=409, reason="unsafe_path")
            if not ds_dir.is_dir():
                raise _err("not_found", "dataset was not found in this workspace", status=404, reason="unknown_dataset",
                           dataset_id=ds_id)
            files_removed = 0
            bytes_removed = 0
            try:
                for p in ds_dir.rglob("*"):
                    if p.is_file() and not p.is_symlink():
                        files_removed += 1
                        bytes_removed += p.stat().st_size
            except Exception:
                pass
            try:
                WSMOD.remove_tree_within(ds_dir, self.workspace_dir)
            except WSMOD.WorkspaceError as exc:
                raise _err("unsafe_path", exc.message, status=exc.status, reason=exc.details.get("reason"))
            still_present = ds_dir.exists() or ds_dir.is_symlink()
            if still_present:
                raise _err("write_failed", "dataset workspace directory could not be deleted", status=500,
                           reason="delete_failed")
            return {
                "ok": True,
                "schema": CORPUS_SCHEMA,
                "version": CORPUS_VERSION,
                "dataset_id": ds_id,
                "deleted": True,
                "workspace_copy_deleted": True,
                "workspace_copy_present": False,
                "files_removed": files_removed,
                "bytes_removed": bytes_removed,
                "labels": {
                    "deletion": "the owner-private workspace directory for this dataset (raw source copies, rows, metadata) was removed and verified absent",
                },
            }
