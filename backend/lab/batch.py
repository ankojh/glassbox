"""Ticket 42 · reproducible training batch preparation, stepping and inspection.

Authoritative Python batch construction for the subsequent loss and training
tickets.  Everything that determines model input or loss supervision lives in
this module:

* explicit corpus train rows only (``CorpusStore.train_rows`` bound to the
  dataset revision, dataset fingerprint, rows fingerprint and train rows
  fingerprint); validation/test rows are read-only and never sampled,
* tokenizer binding to the active loaded ``Tok`` (including sibling trained
  codec metadata / builder vocab-binding fingerprint) or to a ticket-41 trained
  vocabulary export loaded through its sibling ``export.json`` metadata with
  exact codec fingerprint verification,
* seeded shuffle / sequential / weighted sampling with serializable sampler
  position and generator states,
* fixed length windows with stride, truncation, optional packing with document
  isolation, BOS/EOS insertion, left/right padding, causal attention masks with
  position resets, and shifted target loss masks (including assistant-only chat
  role masking),
* compact batch × time arrays for visible keys, shifted labels and
  supervision counts plus a detailed per-example source → IDs → input → target
  inspection record,
* owner-private durable plan state under ``<workspace>/batch/plans/<id>`` with
  mode 0700 directories, mode 0600 atomic writes and stale-safe binding checks.

Private corpus text is read only from the owner-private corpus store and is
never logged or placed in errors.  Plan state is JSON (no pickle) and pinned
examples are bounded snapshots.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import corpus as CORPUSMOD
from . import vocab as VOCABMOD
from . import workspace as WSMOD
from .tokenizer import Tok

BATCH_SCHEMA = "glassbox.v2.batch"
BATCH_VERSION = 1
BATCH_PLAN_SCHEMA = "glassbox.v2.batch-plan"

PLAN_ID_RE = re.compile(r"^bt-[0-9a-f]{12}$")
IGNORE_INDEX = -100

SAMPLERS = ("shuffle", "weighted", "sequential")
PADDING_SIDES = ("right", "left")
CHAT_LOSS_MODES = ("all", "assistant")

MAX_SEQ_LEN = 512
MAX_MICROBATCH = 32
ATTENTION_MATRIX_MAX_LEN = 128
LOOKAHEAD_BATCHES = 4
SOURCE_TEXT_PREVIEW_CHARS = 900
MAX_PLAN_STATE_BYTES = 4 * 1024 * 1024
MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15

DEFAULT_CONFIG: dict[str, Any] = {
    "sequence_length": 64,
    "stride": None,
    "truncation": False,
    "packing": False,
    "add_bos": False,
    "add_eos": True,
    "bos_id": None,
    "eos_id": None,
    "pad_id": None,
    "padding_side": "right",
    "microbatch_size": 4,
    "sampler": "shuffle",
    "seed": 1337,
    "chat_loss": "all",
}

_CONFIG_KEYS = set(DEFAULT_CONFIG.keys())


class BatchError(Exception):
    """Structured batch failure; never contains private row text."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> BatchError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return BatchError(code, message, status=status, details=d)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _now() -> float:
    return time.time()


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


def _int_value(raw: Any, field: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_request", field=field)
    if raw < minimum or (maximum is not None and raw > maximum):
        rng = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise _err("invalid_request", f"{field} must be an integer in {rng}", reason="invalid_request",
                   field=field, value=raw)
    return int(raw)


def _bool_value(raw: Any, field: str) -> bool:
    if not isinstance(raw, bool):
        raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_request", field=field)
    return bool(raw)


def _wrap_corpus_error(exc: CORPUSMOD.CorpusError) -> BatchError:
    return BatchError(exc.code, exc.message, status=exc.status, details=copy.deepcopy(exc.details))


def _wrap_vocab_error(exc: VOCABMOD.VocabError) -> BatchError:
    return BatchError(exc.code, exc.message, status=exc.status, details=copy.deepcopy(exc.details))


# ------------------------------------------------------------ deterministic RNG
class SplitMix64:
    """Explicit deterministic generator with a fully serializable integer state."""

    __slots__ = ("state",)

    def __init__(self, state: int = 0):
        self.state = int(state) & MASK64

    @classmethod
    def from_json(cls, obj: Mapping[str, Any]) -> "SplitMix64":
        if not isinstance(obj, Mapping) or obj.get("algo") != "splitmix64":
            raise ValueError("unsupported generator state")
        raw = obj.get("state")
        if isinstance(raw, bool) or not isinstance(raw, (int, str)):
            raise ValueError("generator state must be an integer or decimal string")
        try:
            val = int(raw)
        except Exception:
            raise ValueError("generator state is not an integer") from None
        return cls(val & MASK64)

    def to_json(self) -> dict[str, Any]:
        return {"algo": "splitmix64", "state": str(self.state)}

    def next_u64(self) -> int:
        self.state = (self.state + _GAMMA) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def randbelow(self, n: int) -> int:
        if n <= 1:
            return 0
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            x = self.next_u64()
            if x < limit:
                return x % n

    def random(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def shuffle(self, items: list[Any]) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.randbelow(i + 1)
            items[i], items[j] = items[j], items[i]


def _initial_generators(seed: int) -> dict[str, SplitMix64]:
    seed = int(seed) & MASK64
    return {
        "order": SplitMix64((seed + _GAMMA) & MASK64),
        "sampling": SplitMix64((seed + 2 * _GAMMA) & MASK64),
    }


def _load_generators(state: Mapping[str, Any]) -> dict[str, SplitMix64]:
    gens = state.get("generators")
    if not isinstance(gens, Mapping):
        raise _err("corrupt_plan", "batch plan has no generator states", status=409, reason="corrupt_plan")
    try:
        return {str(name): SplitMix64.from_json(obj) for name, obj in gens.items()}
    except Exception:
        raise _err("corrupt_plan", "batch plan generator state failed validation", status=409,
                   reason="corrupt_plan")


def _store_generators(state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> None:
    state["generators"] = {str(name): gen.to_json() for name, gen in gens.items()}


# ------------------------------------------------------------- tokenizer binding
def _valid_token_id(raw: Any, size: int) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return int(raw) if 0 <= raw < int(size) else None


def _default_special_ids(tok: Any, special: Mapping[str, int]) -> tuple[int | None, int | None]:
    size = int(getattr(tok, "size", 0) or 0)
    eos = _valid_token_id(getattr(tok, "eos_id", None), size)
    bos = _valid_token_id(special.get("<s>"), size)
    if bos is None:
        template = getattr(tok, "template", None)
        if isinstance(template, Mapping):
            bos = _valid_token_id(special.get(str(template.get("start") or "")), size)
    if bos is None:
        bos = _valid_token_id(special.get("<|endoftext|>"), size)
    return bos, eos


def _active_tokenizer_fingerprint(tok: Any) -> tuple[str | None, bool]:
    fp = getattr(tok, "vocab_fingerprint", None)
    custom = getattr(tok, "_custom_codec", None)
    trained = bool(isinstance(fp, str) and custom is not None)
    if trained:
        return fp, True
    raw = getattr(tok, "_raw_json", None)
    if isinstance(raw, Mapping):
        return VOCABMOD.tokenizer_structural_fingerprint(raw), False
    return None, False


def active_tokenizer_summary(active: Mapping[str, Any] | None) -> dict[str, Any]:
    """Public summary of the workspace's active tokenizer for planning."""
    if not isinstance(active, Mapping) or active.get("tok") is None:
        return {
            "available": False,
            "reason": "active_model_unloaded",
            "label": "no active model tokenizer is loaded; load a model or choose a trained vocabulary export",
        }
    tok = active["tok"]
    fp, trained = _active_tokenizer_fingerprint(tok)
    special = {str(k): int(v) for k, v in (getattr(tok, "special", {}) or {}).items()}
    bos, eos = _default_special_ids(tok, special)
    info = active.get("model_info") if isinstance(active.get("model_info"), Mapping) else {}
    builder = info.get("builder") if isinstance(info.get("builder"), Mapping) else None
    vb = builder.get("vocab_binding") if isinstance(builder, Mapping) and isinstance(builder.get("vocab_binding"), Mapping) else None
    sibling = {
        "has_custom_codec": bool(trained),
        "builder_vocab_binding": copy.deepcopy(dict(vb)) if isinstance(vb, Mapping) else None,
        "vocab_binding_fingerprint": vb.get("fingerprint") if isinstance(vb, Mapping) else None,
        "export_id": vb.get("export_id") if isinstance(vb, Mapping) else None,
        "matches_builder_vocab_binding": bool(vb is not None and vb.get("fingerprint") == fp) if isinstance(vb, Mapping) else None,
        "source": "active Tok loaded by the server; sibling export.json / glassbox.builder.json metadata is read by Tok",
    }
    return {
        "available": True,
        "source": "active",
        "model_id": active.get("model_id"),
        "model_revision": int(active.get("model_revision") or 0),
        "model_vocab_size": int(active.get("model_vocab_size") or 0),
        "tokenizer_size": int(getattr(tok, "size", 0) or 0),
        "fingerprint": fp,
        "fingerprint_kind": "trained_codec" if trained else "raw_structural",
        "trained_codec": trained,
        "codec": "glassbox_vocab_python" if trained else "tokenizers_json",
        "template_kind": getattr(tok, "template_kind", None),
        "special_ids": special,
        "default_bos_id": bos,
        "default_eos_id": eos,
        "sibling_metadata": sibling,
        "labels": {
            "source": "derived from the active workspace tokenizer object; codec fingerprint is exact tokenizer content, structural fingerprint covers a raw tokenizer.json",
            "metadata": "sibling metadata is read from the trained export / builder provenance; a builder vocab binding fingerprint must match the loaded codec hash",
        },
    }


def _resolve_tokenizer(vocab_store: VOCABMOD.VocabStore, req: Any,
                       active: Mapping[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    if req is None:
        req = {"source": "active"}
    if not isinstance(req, Mapping):
        raise _err("invalid_request", "tokenizer must be a JSON object", reason="invalid_request", field="tokenizer")
    unknown = sorted(str(k) for k in req.keys() if str(k) not in {"source", "export_id", "fingerprint"})
    if unknown:
        raise _err("invalid_request", f"unknown tokenizer field(s): {', '.join(unknown)}", reason="invalid_request",
                   field="tokenizer", allowed=["source", "export_id", "fingerprint"])
    source = str(req.get("source") or "active")
    if source not in ("active", "vocab_export"):
        raise _err("invalid_config", "tokenizer.source must be 'active' or 'vocab_export'", reason="unsupported_tokenizer_source",
                   field="tokenizer.source", value=source, supported=["active", "vocab_export"])
    requested_fp = req.get("fingerprint")
    if source == "active":
        if not isinstance(active, Mapping) or active.get("tok") is None:
            raise _err("tokenizer_unavailable",
                       "no active model tokenizer is loaded; load a model or choose a trained vocabulary export",
                       status=409, reason="active_model_unloaded")
        tok = active["tok"]
        fp, trained = _active_tokenizer_fingerprint(tok)
        if fp is None:
            raise _err("tokenizer_unavailable", "active tokenizer has no usable fingerprint", status=409,
                       reason="tokenizer_fingerprint_unavailable")
        if requested_fp is not None and str(requested_fp) != str(fp):
            raise _err("stale", "requested tokenizer fingerprint does not match the active tokenizer", status=409,
                       reason="tokenizer_fingerprint_mismatch", expected_fingerprint=requested_fp,
                       active_fingerprint=fp)
        summary = active_tokenizer_summary(active)
        special = dict(summary["special_ids"])
        if isinstance(summary["sibling_metadata"].get("builder_vocab_binding"), Mapping):
            vb_fp = summary["sibling_metadata"].get("vocab_binding_fingerprint")
            if vb_fp is not None and str(vb_fp) != str(fp):
                raise _err("tokenizer_binding_mismatch",
                           "active tokenizer codec fingerprint does not match the stored builder vocab_binding fingerprint",
                           status=409, reason="vocab_binding_fingerprint_mismatch",
                           tokenizer_fingerprint=fp, vocab_binding_fingerprint=vb_fp)
        binding = {
            "source": "active",
            "model_id": summary.get("model_id"),
            "model_revision": summary.get("model_revision"),
            "model_vocab_size": summary.get("model_vocab_size"),
            "tokenizer_size": summary["tokenizer_size"],
            "fingerprint": fp,
            "fingerprint_kind": summary["fingerprint_kind"],
            "trained_codec": bool(trained),
            "codec": summary["codec"],
            "template_kind": summary["template_kind"],
            "special_ids": special,
            "default_bos_id": summary["default_bos_id"],
            "default_eos_id": summary["default_eos_id"],
            "sibling_metadata": copy.deepcopy(summary["sibling_metadata"]),
            "labels": {
                "source": "active workspace Tok; tokenizer content is bound by fingerprint and template",
                "metadata": "sibling metadata from the loaded tokenizer directory / builder provenance is included; trained codec replay is exact",
            },
        }
        return tok, binding

    # ticket 41 trained vocabulary export with sibling export.json metadata
    export_id = req.get("export_id")
    if not isinstance(export_id, str) or not VOCABMOD.EXPORT_ID_RE.match(export_id):
        raise _err("invalid_request", "tokenizer.export_id must be a vocab export id (vx-<12 hex>)",
                   reason="invalid_request", field="tokenizer.export_id")
    try:
        exp = vocab_store._load_export(export_id)
    except VOCABMOD.VocabError as exc:
        raise _wrap_vocab_error(exc) from None
    fp = exp.get("fingerprint")
    if not isinstance(fp, str):
        raise _err("corrupt_export", "vocab export has no fingerprint", status=409, reason="corrupt_export")
    if requested_fp is not None and str(requested_fp) != str(fp):
        raise _err("stale", "requested tokenizer fingerprint does not match the stored vocab export", status=409,
                   reason="tokenizer_fingerprint_mismatch", expected_fingerprint=requested_fp,
                   export_fingerprint=fp, export_id=export_id)
    try:
        tok = Tok(vocab_store._export_dir(export_id))
    except Exception as exc:
        raise _err("tokenizer_unavailable",
                   f"could not load trained tokenizer export with sibling metadata: {type(exc).__name__}",
                   status=409, reason="invalid_tokenizer_export", export_id=export_id) from None
    if getattr(tok, "_custom_codec", None) is None or getattr(tok, "vocab_fingerprint", None) != fp:
        raise _err("tokenizer_binding_mismatch",
                   "trained codec loaded from sibling export metadata does not match the export fingerprint",
                   status=409, reason="tokenizer_binding_mismatch", export_id=export_id,
                   expected_fingerprint=fp, loaded_fingerprint=getattr(tok, "vocab_fingerprint", None))
    effective = int(exp.get("effective_vocab") or 0)
    if int(getattr(tok, "size", 0) or 0) != effective:
        raise _err("tokenizer_binding_mismatch", "trained tokenizer size disagrees with the export effective vocabulary",
                   status=409, reason="tokenizer_binding_mismatch", export_id=export_id,
                   effective_vocab=effective, tokenizer_size=int(getattr(tok, "size", 0) or 0))
    special = {str(k): int(v) for k, v in (exp.get("special_ids") or {}).items()}
    bos, eos = _default_special_ids(tok, special)
    sibling = {
        "directory": f"vocab/exports/{export_id}",
        "files": ["export.json", "tokenizer.json"],
        "config": copy.deepcopy(exp.get("config")),
        "reserved_symbols": copy.deepcopy(exp.get("reserved_symbols")),
        "special_ids": copy.deepcopy(special),
        "vocab_binding_fingerprint": fp,
        "export_fingerprint": exp.get("export_fingerprint"),
        "run_id": exp.get("run_id"),
        "run_revision": exp.get("run_revision"),
        "codec": "glassbox_vocab_python",
    }
    binding = {
        "source": "vocab_export",
        "export_id": export_id,
        "run_id": exp.get("run_id"),
        "run_revision": exp.get("run_revision"),
        "fingerprint": fp,
        "export_fingerprint": exp.get("export_fingerprint"),
        "fingerprint_kind": "trained_codec",
        "trained_codec": True,
        "codec": "glassbox_vocab_python",
        "effective_vocab": effective,
        "merge_count": int(exp.get("merge_count") or 0),
        "tokenizer_size": int(getattr(tok, "size", 0) or 0),
        "template_kind": getattr(tok, "template_kind", None),
        "special_ids": special,
        "default_bos_id": bos,
        "default_eos_id": eos,
        "sibling_metadata": sibling,
        "labels": {
            "source": "ticket-41 trained vocab export loaded through its sibling export.json metadata using the exact Python byte-level BPE codec",
            "binding": "vocab_binding_fingerprint equals the codec content hash and is verified against the loaded codec; export_fingerprint also binds the run and train rows",
        },
    }
    return tok, binding


# ------------------------------------------------------------------ config
def _resolve_config(raw: Any, tok: Any, binding: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_config", "config must be a JSON object", reason="invalid_config", field="config")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in _CONFIG_KEYS)
    if unknown:
        raise _err("invalid_config", f"unknown batch config field(s): {', '.join(unknown)}",
                   reason="invalid_config", field="config", fields=unknown, allowed=sorted(_CONFIG_KEYS))
    merged = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in raw.items():
        merged[str(k)] = copy.deepcopy(v)
    derived: dict[str, str] = {}

    L = merged["sequence_length"]
    if isinstance(L, bool) or not isinstance(L, int) or L < 2 or L > MAX_SEQ_LEN:
        raise _err("invalid_config", f"sequence_length must be an integer in [2, {MAX_SEQ_LEN}]",
                   reason="invalid_config", field="sequence_length", value=L, maximum=MAX_SEQ_LEN)
    seq_len = int(L)

    for key in ("truncation", "packing", "add_bos", "add_eos"):
        if not isinstance(merged[key], bool):
            raise _err("invalid_config", f"{key} must be a boolean", reason="invalid_config", field=key)
    truncation = bool(merged["truncation"])
    packing = bool(merged["packing"])
    add_bos = bool(merged["add_bos"])
    add_eos = bool(merged["add_eos"])

    stride_raw = merged.get("stride")
    if stride_raw is None:
        stride = seq_len
        derived["stride"] = "defaulted to sequence_length"
    else:
        if isinstance(stride_raw, bool) or not isinstance(stride_raw, int) or stride_raw < 1 or stride_raw > seq_len:
            raise _err("invalid_config", f"stride must be an integer in [1, {seq_len}]", reason="invalid_config",
                       field="stride", value=stride_raw, maximum=seq_len)
        stride = int(stride_raw)
    if packing and stride != seq_len:
        raise _err("invalid_config",
                   "packing fills fixed-length slots contiguously; stride < sequence_length is not supported with packing",
                   reason="stride_not_supported_with_packing", field="stride", stride=stride,
                   sequence_length=seq_len)

    B = merged["microbatch_size"]
    if isinstance(B, bool) or not isinstance(B, int) or B < 1 or B > MAX_MICROBATCH:
        raise _err("invalid_config", f"microbatch_size must be an integer in [1, {MAX_MICROBATCH}]",
                   reason="invalid_config", field="microbatch_size", value=B, maximum=MAX_MICROBATCH)
    micro = int(B)

    sampler = merged["sampler"]
    if not isinstance(sampler, str) or sampler not in SAMPLERS:
        raise _err("invalid_config", f"sampler must be one of {list(SAMPLERS)}", reason="unsupported_sampler",
                   field="sampler", value=sampler, supported=list(SAMPLERS))

    seed = merged["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (1 << 63) - 1:
        raise _err("invalid_config", "seed must be an integer in [0, 2^63-1]", reason="invalid_config",
                   field="seed", value=seed)
    seed = int(seed)

    pad_side = merged["padding_side"]
    if not isinstance(pad_side, str) or pad_side not in PADDING_SIDES:
        raise _err("invalid_config", f"padding_side must be one of {list(PADDING_SIDES)}", reason="invalid_config",
                   field="padding_side", value=pad_side, supported=list(PADDING_SIDES))

    chat_loss = merged["chat_loss"]
    if not isinstance(chat_loss, str) or chat_loss not in CHAT_LOSS_MODES:
        raise _err("invalid_config", f"chat_loss must be one of {list(CHAT_LOSS_MODES)}", reason="invalid_config",
                   field="chat_loss", value=chat_loss, supported=list(CHAT_LOSS_MODES))

    size = int(getattr(tok, "size", 0) or 0)

    def _id_field(key: str, default_value: int | None) -> int | None:
        val = merged.get(key)
        if val is None:
            if default_value is not None:
                derived[key] = "defaulted from bound tokenizer"
            return default_value
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val >= size:
            raise _err("invalid_config", f"{key} must be a token id in [0, {size - 1}]", reason="invalid_config",
                       field=key, value=val, tokenizer_size=size)
        return int(val)

    eos_id = _id_field("eos_id", binding.get("default_eos_id"))
    bos_id = _id_field("bos_id", binding.get("default_bos_id"))
    pad_default = eos_id if eos_id is not None else (0 if size > 0 else None)
    pad_id = _id_field("pad_id", pad_default)
    if add_eos and eos_id is None:
        raise _err("invalid_config", "add_eos=true requires eos_id (the bound tokenizer exposes no default EOS id)",
                   reason="missing_eos_id", field="eos_id")
    if add_bos and bos_id is None:
        raise _err("invalid_config", "add_bos=true requires bos_id (the bound tokenizer exposes no default BOS id)",
                   reason="missing_bos_id", field="bos_id")
    if pad_id is None:
        raise _err("invalid_config", "pad_id could not be resolved for this tokenizer", reason="missing_pad_id",
                   field="pad_id")

    resolved = {
        "sequence_length": seq_len,
        "stride": stride,
        "truncation": truncation,
        "packing": packing,
        "add_bos": add_bos,
        "add_eos": add_eos,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": int(pad_id),
        "padding_side": pad_side,
        "microbatch_size": micro,
        "sampler": sampler,
        "seed": seed,
        "chat_loss": chat_loss,
    }
    return resolved, derived


# --------------------------------------------------------------- dataset binding
def _load_train_binding(corpus_store: CORPUSMOD.CorpusStore, dataset_id: Any, expected_revision: Any,
                        expected_train_fp: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise _err("invalid_request", "dataset_id must be a non-empty string", reason="invalid_request",
                   field="dataset_id")
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
        raise _err("invalid_request", "expected_revision must be a non-negative integer", reason="invalid_request",
                   field="expected_revision")
    try:
        train = corpus_store.train_rows(dataset_id, {"expected_revision": int(expected_revision)})
    except CORPUSMOD.CorpusError as exc:
        raise _wrap_corpus_error(exc) from None
    if expected_train_fp is not None and str(expected_train_fp) != str(train.get("train_rows_fingerprint")):
        raise _err("stale", "train rows fingerprint changed since it was read", status=409,
                   reason="train_rows_fingerprint_mismatch", expected_train_fingerprint=expected_train_fp,
                   current_train_fingerprint=train.get("train_rows_fingerprint"))
    rows = train.get("rows")
    if not isinstance(rows, list) or not rows:
        raise _err("conflict", "train split has no rows available for batching", status=409,
                   reason="empty_train_split")
    for row in rows:
        w = row.get("sampling_weight", 1.0)
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or float(w) < 0:
            raise _err("invalid_config", "train rows contain an invalid sampling weight", reason="invalid_sampling_weight")
    binding = {
        "dataset_id": str(train.get("dataset_id") or dataset_id),
        "dataset_revision": int(train.get("dataset_revision", 0)),
        "dataset_fingerprint": str(train.get("dataset_fingerprint")),
        "train_rows_fingerprint": str(train.get("train_rows_fingerprint")),
        "rows_fingerprint": str(train.get("rows_fingerprint")),
        "split": "train",
        "row_count": int(train.get("count", len(rows))),
        "total_weight": float(train.get("total_weight", 0.0)),
        "split_config": copy.deepcopy(train.get("split_config")),
        "excluded_from_train": copy.deepcopy(train.get("excluded_from_train") or {}),
        "weights": {
            "label": "sampling weights are derived by CorpusStore from the bound dataset config, not fitted",
            "config": copy.deepcopy((train.get("weights") or {}).get("config") if isinstance(train.get("weights"), Mapping) else None),
            "mode": (train.get("weights") or {}).get("mode") if isinstance(train.get("weights"), Mapping) else None,
        },
        "labels": {
            "explicit": "only explicit CorpusStore.train_rows entries are sampled; validation and test rows stay read-only and excluded",
            "fingerprints": "dataset revision, dataset fingerprint, rows fingerprint and train_rows_fingerprint are all bound and rechecked before every preview, pin and step",
        },
    }
    return train, binding


def _plan_binding_fingerprint(dataset_binding: Mapping[str, Any], tok_binding: Mapping[str, Any],
                              config: Mapping[str, Any]) -> str:
    ds = dataset_binding
    tb = tok_binding
    payload = {
        "schema": BATCH_PLAN_SCHEMA,
        "version": BATCH_VERSION,
        "dataset": {
            "dataset_id": ds.get("dataset_id"),
            "dataset_revision": ds.get("dataset_revision"),
            "dataset_fingerprint": ds.get("dataset_fingerprint"),
            "rows_fingerprint": ds.get("rows_fingerprint"),
            "train_rows_fingerprint": ds.get("train_rows_fingerprint"),
        },
        "tokenizer": {
            "source": tb.get("source"),
            "export_id": tb.get("export_id"),
            "fingerprint": tb.get("fingerprint"),
            "export_fingerprint": tb.get("export_fingerprint"),
            "tokenizer_size": tb.get("tokenizer_size"),
            "template_kind": tb.get("template_kind"),
        },
        "config": dict(config),
    }
    return _sha256_json(payload)


# ------------------------------------------------------------- token encoding
def _norm_roles_from_offsets(tok: Any, text: str, segments: Sequence[Mapping[str, Any]],
                             info_tokens: Sequence[Mapping[str, Any]], ids: Sequence[int]) -> tuple[list[str], list[str]]:
    n = len(ids)
    roles = ["template"] * n
    kinds = ["template"] * n
    if not segments:
        return ["document"] * n, ["content"] * n
    norm_text = None
    codec = getattr(tok, "_custom_codec", None)
    if codec is not None:
        try:
            norm_text = codec.normalize(text)
        except Exception:
            norm_text = None
    same = (norm_text is None) or (norm_text == text)
    if same:
        spans = []
        for seg in segments:
            role = str(seg.get("role") or "content").lower() if seg.get("kind") == "content" else "template"
            kind = "content" if seg.get("kind") == "content" else "template"
            spans.append((int(seg.get("start", 0)), int(seg.get("end", 0)), role, kind))
    else:
        def norm_len(prefix: str) -> int:
            try:
                return len(codec.normalize(text[:len(prefix)]))
            except Exception:
                return len(prefix)
        spans = []
        for seg in segments:
            role = str(seg.get("role") or "content").lower() if seg.get("kind") == "content" else "template"
            kind = "content" if seg.get("kind") == "content" else "template"
            s = norm_len(text[:int(seg.get("start", 0))])
            e = norm_len(text[:int(seg.get("end", 0))])
            spans.append((s, e, role, kind))
    if not spans:
        return ["document"] * n, ["content"] * n
    spans.sort(key=lambda item: item[0])
    if len(info_tokens) != n:
        return roles, kinds
    for i in range(n):
        tok_info = info_tokens[i]
        offs = tok_info.get("offsets") if isinstance(tok_info, Mapping) else None
        if isinstance(offs, (list, tuple)) and len(offs) == 2:
            start = int(offs[0])
        else:
            start = -1
        chosen = None
        for s, e, role, kind in spans:
            if s <= start < e:
                chosen = (role, kind)
                break
        if chosen is None:
            # zero-length / boundary token: attribute to last span starting at or before offset
            prev = None
            for s, e, role, kind in spans:
                if s <= start:
                    prev = (role, kind)
            chosen = prev or (spans[0][2], spans[0][3])
        roles[i], kinds[i] = chosen
    return roles, kinds


class _BatchBuilder:
    """Encodes bound train rows and builds one deterministic microbatch at a time."""

    def __init__(self, tok: Any, cfg: Mapping[str, Any], train_rows: Sequence[Mapping[str, Any]]):
        self.tok = tok
        self.cfg = cfg
        self.rows = {str(r["row_id"]): r for r in train_rows}
        self.row_ids = sorted(self.rows.keys())
        self.weights = {rid: float(self.rows[rid].get("sampling_weight", 1.0)) for rid in self.row_ids}
        self._encoded: dict[str, dict[str, Any]] = {}
        self._piece_cache: dict[int, tuple[str, str]] = {}

    # ---------------------------------------------------------------- encoding
    def _piece_text(self, tid: int) -> tuple[str, str]:
        key = int(tid)
        hit = self._piece_cache.get(key)
        if hit is not None:
            return hit
        try:
            piece = str(self.tok.piece(key))
        except Exception:
            piece = str(key)
        try:
            text = str(self.tok.text(key))
        except Exception:
            text = piece
        self._piece_cache[key] = (piece, text)
        return piece, text

    def _encode_row(self, row_id: str) -> dict[str, Any]:
        hit = self._encoded.get(row_id)
        if hit is not None:
            return hit
        row = self.rows[row_id]
        kind = str(row.get("kind") or "document")
        structured = row.get("structured") if isinstance(row.get("structured"), Mapping) else {}
        chat = False
        content: list[dict[str, Any]]
        display_text = ""
        rendered_full = ""
        segments_meta: list[dict[str, Any]] = []
        if kind == "conversation":
            chat = True
            msgs_raw = structured.get("messages") if isinstance(structured, Mapping) else None
            msgs: list[dict[str, str]] = []
            if isinstance(msgs_raw, list):
                for m in msgs_raw:
                    if isinstance(m, Mapping):
                        msgs.append({"role": str(m.get("role", "")), "content": str(m.get("content", ""))})
            try:
                text, segments, _meta = self.tok.render_chat_segments(msgs)
            except Exception:
                text = str(row.get("text") or "")
                segments = [{"kind": "content", "text": text, "start": 0, "end": len(text),
                             "role": "assistant" if msgs and str(msgs[-1].get("role")) == "assistant" else "user"}]
            rendered_full = text
            info = self.tok.encode_with_offsets(text)
            ids = [int(x) for x in (info.get("ids") or [])]
            seg_roles: list[str] = []
            seg_kinds: list[str] = []
            seg_ids: list[int] = []
            for seg in segments:
                seg_text = str(seg.get("text") or "")
                if not seg_text:
                    continue
                enc = [int(x) for x in self.tok.encode(seg_text)]
                role = str(seg.get("role") or "content").lower() if seg.get("kind") == "content" else "template"
                skind = "content" if seg.get("kind") == "content" else "template"
                seg_ids.extend(enc)
                seg_roles.extend([role] * len(enc))
                seg_kinds.extend([skind] * len(enc))
            if seg_ids == ids:
                roles, tok_kinds = seg_roles, seg_kinds
            else:
                roles, tok_kinds = _norm_roles_from_offsets(self.tok, text, segments, info.get("tokens") or [], ids)
            content = [
                {"id": ids[i], "role": roles[i], "kind": tok_kinds[i], "chat": True}
                for i in range(len(ids))
            ]
            for idx, seg in enumerate(segments):
                if not isinstance(seg, Mapping):
                    continue
                role = str(seg.get("role") or "content").lower() if seg.get("kind") == "content" else "template"
                segments_meta.append({
                    "index": idx,
                    "kind": "content" if seg.get("kind") == "content" else (
                        "template_injected" if seg.get("kind") == "template_injected" else "template"),
                    "role": role,
                    "char_start": int(seg.get("start", 0)),
                    "char_end": int(seg.get("end", 0)),
                    "chars": max(0, int(seg.get("end", 0)) - int(seg.get("start", 0))),
                })
            display_text = text
        else:
            text = str(row.get("text") or "")
            rendered_full = text
            info = self.tok.encode_with_offsets(text)
            ids = [int(x) for x in (info.get("ids") or [])]
            content = [{"id": tid, "role": "document", "kind": "content", "chat": False} for tid in ids]
            display_text = text
        # add BOS/EOS and assign stream indices
        stream: list[dict[str, Any]] = []
        if self.cfg.get("add_bos"):
            stream.append({"id": int(self.cfg["bos_id"]), "role": "special", "kind": "bos",
                           "chat": bool(chat), "stream_index": 0})
        for item in content:
            stream.append({
                "id": int(item["id"]), "role": str(item["role"]), "kind": str(item["kind"]),
                "chat": bool(item["chat"]), "stream_index": len(stream),
            })
        if self.cfg.get("add_eos"):
            stream.append({"id": int(self.cfg["eos_id"]), "role": "special", "kind": "eos",
                           "chat": bool(chat), "stream_index": len(stream)})
        enc = {
            "row_id": row_id,
            "kind": kind,
            "is_chat": bool(chat),
            "source_id": row.get("source_id"),
            "tokens": stream,
            "stream_length": len(stream),
            "rendered_text": rendered_full,
            "display_text": display_text,
            "chat_segments": segments_meta,
            "dropped_tokens": 0,
        }
        self._encoded[row_id] = enc
        return enc

    def _windows(self, enc: Mapping[str, Any]) -> tuple[list[list[dict[str, Any]]], int]:
        L = int(self.cfg["sequence_length"])
        stride = int(self.cfg["stride"])
        toks = list(enc["tokens"])
        n = len(toks)
        if self.cfg["truncation"]:
            return ([toks[:L]] if n > 0 else []), max(0, n - L)
        windows: list[list[dict[str, Any]]] = []
        start = 0
        while start < n:
            windows.append(toks[start:start + L])
            if start + L >= n:
                break
            start += stride
        return windows, 0

    def _pieces(self, enc: Mapping[str, Any]) -> tuple[list[list[dict[str, Any]]], int]:
        L = int(self.cfg["sequence_length"])
        toks = list(enc["tokens"])
        n = len(toks)
        if n == 0:
            return [], 0
        if self.cfg["truncation"]:
            return [toks[:L]], max(0, n - L)
        return [toks[i:i + L] for i in range(0, n, L)], 0

    # ---------------------------------------------------------------- sampling
    def _draw_row_id(self, state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> str:
        sampler = state["sampler"]
        mode = self.cfg["sampler"]
        if mode == "weighted":
            eligible = [(rid, self.weights[rid]) for rid in self.row_ids if self.weights[rid] > 0.0]
            total = sum(w for _, w in eligible)
            if not eligible or total <= 0.0:
                raise _err("invalid_config", "weighted sampling requires at least one train row with positive weight",
                           status=409, reason="zero_total_weight")
            u = gens["sampling"].random()
            target = u * total
            cum = 0.0
            chosen = eligible[-1][0]
            for rid, w in eligible:
                cum += w
                if target < cum:
                    chosen = rid
                    break
            sampler["position"] = int(sampler.get("position", 0)) + 1
            return chosen
        order = sampler.get("order")
        pos = int(sampler.get("position", 0))
        if not isinstance(order, list) or pos >= len(order):
            raise _err("corrupt_plan", "sampler order is missing or exhausted unexpectedly", status=409,
                       reason="corrupt_plan")
        rid = str(order[pos])
        if rid not in self.rows:
            raise _err("corrupt_plan", "sampler order references an unknown train row", status=409,
                       reason="corrupt_plan")
        sampler["position"] = pos + 1
        return rid

    def _advance_epoch(self, state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> None:
        sampler = state["sampler"]
        sampler["epoch"] = int(sampler.get("epoch", 0)) + 1
        sampler["position"] = 0
        sampler["pending_row"] = None
        sampler["pending_piece"] = None
        sampler["open_slot"] = []
        mode = self.cfg["sampler"]
        if mode == "shuffle":
            order = list(self.row_ids)
            gens["order"].shuffle(order)
            sampler["order"] = order
        elif mode == "sequential":
            sampler["order"] = list(self.row_ids)
        else:
            sampler["order"] = None
        state["cursor"]["batch_in_epoch"] = 0

    def _init_sampler(self, row_ids: Sequence[str], state: dict[str, Any],
                      gens: Mapping[str, SplitMix64]) -> None:
        mode = self.cfg["sampler"]
        if mode == "weighted":
            eligible = [rid for rid in row_ids if self.weights.get(rid, 0.0) > 0.0]
            if not eligible:
                raise _err("invalid_config", "weighted sampling requires at least one train row with positive weight",
                           reason="zero_total_weight", field="sampler")
            order = None
            draws = len(eligible)
        elif mode == "shuffle":
            order = list(row_ids)
            gens["order"].shuffle(order)
            draws = len(order)
        else:
            order = list(row_ids)
            draws = len(order)
        state["sampler"] = {
            "mode": mode,
            "epoch": 0,
            "position": 0,
            "draws_per_epoch": int(draws),
            "order": order,
            "pending_row": None,
            "pending_piece": None,
            "open_slot": [],
        }

    # ----------------------------------------------------------- next example
    def _next_example(self, state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> tuple[dict[str, Any] | None, bool]:
        if self.cfg["packing"]:
            return self._next_packed(state, gens)
        return self._next_window(state, gens)

    def _next_window(self, state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> tuple[dict[str, Any] | None, bool]:
        sampler = state["sampler"]
        while True:
            pending = sampler.get("pending_row")
            if pending is None:
                if int(sampler.get("position", 0)) >= int(sampler.get("draws_per_epoch", 0)):
                    return None, False
                rid = self._draw_row_id(state, gens)
                enc = self._encode_row(rid)
                windows, dropped = self._windows(enc)
                if not windows:
                    continue
                pending = {"row_id": rid, "window_index": 0, "window_count": len(windows), "dropped": int(dropped)}
                sampler["pending_row"] = pending
                enc_use = enc
                windows_use = windows
            else:
                rid = str(pending["row_id"])
                enc_use = self._encode_row(rid)
                windows_use, dropped = self._windows(enc_use)
                if int(pending.get("window_index", 0)) >= len(windows_use):
                    sampler["pending_row"] = None
                    continue
            idx = int(pending["window_index"])
            window = windows_use[idx]
            last_window = idx == len(windows_use) - 1
            if last_window:
                sampler["pending_row"] = None
            else:
                pending["window_index"] = idx + 1
                pending["window_count"] = len(windows_use)
            ends_epoch = bool(
                last_window
                and int(sampler.get("position", 0)) >= int(sampler.get("draws_per_epoch", 0))
                and sampler.get("pending_row") is None
            )
            example = {
                "kind": "window",
                "segments": [{
                    "row_id": rid,
                    "tokens": window,
                    "window_index": idx,
                    "window_count": len(windows_use),
                    "piece_index": None,
                    "piece_count": None,
                    "dropped_tokens": int(pending.get("dropped", 0)) if last_window else 0,
                    "is_chat": bool(enc_use["is_chat"]),
                    "source_kind": enc_use["kind"],
                    "rendered_text": enc_use["rendered_text"],
                    "stream_length": enc_use["stream_length"],
                    "chat_segments": enc_use["chat_segments"],
                }],
                "ends_epoch": ends_epoch,
                "closed_by": "last_window" if ends_epoch else "window",
            }
            return example, ends_epoch

    def _slot_example(self, state: Mapping[str, Any], refs: Sequence[Mapping[str, Any]],
                      closed_by: str) -> dict[str, Any]:
        segments: list[dict[str, Any]] = []
        for ref in refs:
            rid = str(ref["row_id"])
            enc = self._encode_row(rid)
            pieces, dropped = self._pieces(enc)
            idx = int(ref["piece_index"])
            if idx < 0 or idx >= len(pieces):
                raise _err("corrupt_plan", "packed slot references an unknown row piece", status=409,
                           reason="corrupt_plan")
            piece = pieces[idx]
            segments.append({
                "row_id": rid,
                "tokens": piece,
                "window_index": None,
                "window_count": None,
                "piece_index": idx,
                "piece_count": len(pieces),
                "dropped_tokens": int(dropped) if idx == 0 else 0,
                "is_chat": bool(enc["is_chat"]),
                "source_kind": enc["kind"],
                "rendered_text": enc["rendered_text"],
                "stream_length": enc["stream_length"],
                "chat_segments": enc["chat_segments"],
            })
        return {
            "kind": "packed",
            "segments": segments,
            "ends_epoch": False,
            "closed_by": closed_by,
        }

    def _next_packed(self, state: dict[str, Any], gens: Mapping[str, SplitMix64]) -> tuple[dict[str, Any] | None, bool]:
        sampler = state["sampler"]
        L = int(self.cfg["sequence_length"])
        while True:
            pending_piece = sampler.get("pending_piece")
            if pending_piece is None:
                if int(sampler.get("position", 0)) >= int(sampler.get("draws_per_epoch", 0)):
                    open_slot = sampler.get("open_slot") or []
                    if open_slot:
                        ex = self._slot_example(state, open_slot, "epoch_end")
                        sampler["open_slot"] = []
                        ex["ends_epoch"] = True
                        return ex, True
                    return None, False
                rid = self._draw_row_id(state, gens)
                enc = self._encode_row(rid)
                pieces, dropped = self._pieces(enc)
                if not pieces:
                    continue
                pending_piece = {
                    "row_id": rid,
                    "piece_index": 0,
                    "piece_count": len(pieces),
                    "dropped_tokens": int(dropped),
                }
                sampler["pending_piece"] = pending_piece
            else:
                rid = str(pending_piece["row_id"])
                enc = self._encode_row(rid)
                pieces, _dropped = self._pieces(enc)
            idx = int(pending_piece.get("piece_index", 0))
            if idx < 0 or idx >= len(pieces):
                raise _err("corrupt_plan", "sampler pending piece is out of range", status=409,
                           reason="corrupt_plan")
            piece = pieces[idx]
            open_slot = list(sampler.get("open_slot") or [])
            used = sum(int(ref.get("length", 0)) for ref in open_slot)
            remaining = L - used
            if len(piece) > remaining:
                if not open_slot:
                    raise _err("corrupt_plan", "packed piece exceeds empty slot capacity", status=409,
                               reason="corrupt_plan")
                ex = self._slot_example(state, open_slot, "slot_full_before_piece")
                sampler["open_slot"] = []
                # pending_piece stays unconsumed for the next slot
                return ex, False
            ref = {
                "row_id": str(pending_piece["row_id"]),
                "piece_index": idx,
                "length": len(piece),
            }
            open_slot.append(ref)
            sampler["open_slot"] = open_slot
            if idx + 1 >= len(pieces):
                sampler["pending_piece"] = None
            else:
                pending_piece["piece_index"] = idx + 1
                pending_piece["piece_count"] = len(pieces)
            used_new = sum(int(r["length"]) for r in open_slot)
            if used_new == L:
                ex = self._slot_example(state, open_slot, "slot_full")
                sampler["open_slot"] = []
                ends_epoch = bool(
                    int(sampler.get("position", 0)) >= int(sampler.get("draws_per_epoch", 0))
                    and sampler.get("pending_piece") is None
                )
                ex["ends_epoch"] = ends_epoch
                return ex, ends_epoch
            # else continue filling the open slot from the next piece

    # --------------------------------------------------------------- batch detail
    def _build_example_detail(self, raw_example: Mapping[str, Any], index: int, L: int,
                              pad_id: int, pad_side: str, vocab_used: dict[int, dict[str, str]]) -> dict[str, Any]:
        segments = raw_example["segments"]
        total_real = sum(len(seg["tokens"]) for seg in segments)
        if total_real > L:
            raise _err("corrupt_plan", "example token count exceeds sequence length", status=409,
                       reason="corrupt_plan")
        pad_count = L - total_real
        left = pad_side == "left"
        input_ids: list[int] = []
        roles: list[str] = []
        kinds: list[str] = []
        seg_ids: list[int] = []
        pos_ids: list[int] = []
        source_row_ids: list[str | None] = []
        source_stream_indices: list[int | None] = []
        chats: list[bool] = []
        segment_meta: list[dict[str, Any]] = []
        source_rows: list[dict[str, Any]] = []

        def add_pad() -> None:
            input_ids.append(int(pad_id))
            roles.append("padding")
            kinds.append("padding")
            seg_ids.append(-1)
            pos_ids.append(0)
            source_row_ids.append(None)
            source_stream_indices.append(None)
            chats.append(False)

        if left:
            for _ in range(pad_count):
                add_pad()
        pos_cursor = len(input_ids)
        for seg_id, seg in enumerate(segments):
            tokens = seg["tokens"]
            seg_start = pos_cursor
            role_counts: dict[str, int] = {}
            for local_i, tok in enumerate(tokens):
                tid = int(tok["id"])
                input_ids.append(tid)
                role = str(tok.get("role") or "document")
                role_counts[role] = role_counts.get(role, 0) + 1
                roles.append(role)
                kinds.append(str(tok.get("kind") or "content"))
                seg_ids.append(seg_id)
                pos_ids.append(local_i)
                source_row_ids.append(str(seg["row_id"]))
                source_stream_indices.append(int(tok.get("stream_index", 0)))
                chats.append(bool(tok.get("chat", seg.get("is_chat", False))))
                if tid not in vocab_used:
                    piece, text = self._piece_text(tid)
                    vocab_used[tid] = {"piece": piece, "text": text}
                pos_cursor += 1
            seg_end = pos_cursor
            segment_meta.append({
                "segment_id": seg_id,
                "row_id": str(seg["row_id"]),
                "source_kind": seg.get("source_kind"),
                "is_chat": bool(seg.get("is_chat", False)),
                "window_index": seg.get("window_index"),
                "window_count": seg.get("window_count"),
                "piece_index": seg.get("piece_index"),
                "piece_count": seg.get("piece_count"),
                "token_count": len(tokens),
                "dropped_tokens": int(seg.get("dropped_tokens", 0)),
                "position_start": seg_start,
                "position_end": seg_end,
                "role_counts": dict(sorted(role_counts.items())),
            })
            rendered = str(seg.get("rendered_text") or "")
            truncated = len(rendered) > SOURCE_TEXT_PREVIEW_CHARS
            source_rows.append({
                "row_id": str(seg["row_id"]),
                "source_id": self.rows[str(seg["row_id"])].get("source_id") if str(seg["row_id"]) in self.rows else None,
                "kind": seg.get("source_kind"),
                "is_chat": bool(seg.get("is_chat", False)),
                "window_index": seg.get("window_index"),
                "window_count": seg.get("window_count"),
                "piece_index": seg.get("piece_index"),
                "piece_count": seg.get("piece_count"),
                "dropped_tokens": int(seg.get("dropped_tokens", 0)),
                "stream_length": int(seg.get("stream_length", 0)),
                "rendered_text": rendered[:SOURCE_TEXT_PREVIEW_CHARS],
                "rendered_text_truncated": truncated,
                "chat_segments": copy.deepcopy(seg.get("chat_segments") or []),
            })
        if not left:
            for _ in range(pad_count):
                add_pad()
        if pad_id not in vocab_used:
            piece, text = self._piece_text(int(pad_id))
            vocab_used[int(pad_id)] = {"piece": piece, "text": text}

        valid = [seg_ids[i] >= 0 for i in range(L)]
        shifted_targets: list[int | None] = [None] * L
        labels: list[int] = [IGNORE_INDEX] * L
        loss_mask: list[int] = [0] * L
        ignored_reasons: list[str] = ["none"] * L
        target_roles: list[str | None] = [None] * L
        for pos in range(L):
            if not valid[pos]:
                ignored_reasons[pos] = "padding"
                continue
            if pos + 1 >= L:
                ignored_reasons[pos] = "end_of_sequence"
                continue
            if not valid[pos + 1]:
                ignored_reasons[pos] = "padding_target"
                continue
            if seg_ids[pos + 1] != seg_ids[pos] or source_row_ids[pos + 1] != source_row_ids[pos]:
                ignored_reasons[pos] = "document_boundary"
                continue
            target_id = int(input_ids[pos + 1])
            shifted_targets[pos] = target_id
            target_roles[pos] = roles[pos + 1]
            if self.cfg["chat_loss"] == "assistant" and chats[pos + 1] and roles[pos + 1] != "assistant":
                ignored_reasons[pos] = "role_mask"
                continue
            loss_mask[pos] = 1
            labels[pos] = target_id
            ignored_reasons[pos] = "none"
            if target_id not in vocab_used:
                piece, text = self._piece_text(target_id)
                vocab_used[target_id] = {"piece": piece, "text": text}

        visible_keys: list[int] = [0] * L
        seg_first_pos: dict[int, int] = {}
        for pos in range(L):
            if not valid[pos]:
                continue
            sid = seg_ids[pos]
            first = seg_first_pos.setdefault(sid, pos)
            visible_keys[pos] = pos - first + 1

        attention_matrix: list[list[int]] | None = None
        attention_matrix_note = None
        if L <= ATTENTION_MATRIX_MAX_LEN:
            attention_matrix = [
                [1 if (valid[i] and valid[j] and seg_ids[j] == seg_ids[i] and j <= i) else 0 for j in range(L)]
                for i in range(L)
            ]
        else:
            attention_matrix_note = (
                f"query × key attention matrix omitted for sequence_length {L} > {ATTENTION_MATRIX_MAX_LEN}; "
                "visible_keys and segment_ids carry the authoritative mask compactly"
            )

        role_summary: dict[str, int] = {}
        for role in roles:
            role_summary[role] = role_summary.get(role, 0) + 1
        ignored_summary: dict[str, int] = {}
        for reason in ignored_reasons:
            ignored_summary[reason] = ignored_summary.get(reason, 0) + 1
        supervised_count = int(sum(loss_mask))
        return {
            "index": index,
            "row_ids": [str(seg["row_id"]) for seg in segments],
            "closed_by": raw_example.get("closed_by"),
            "ends_epoch": bool(raw_example.get("ends_epoch")),
            "input_ids": input_ids,
            "labels": labels,
            "shifted_target_ids": shifted_targets,
            "loss_mask": loss_mask,
            "ignored_reasons": ignored_reasons,
            "target_roles": target_roles,
            "roles": roles,
            "token_kinds": kinds,
            "position_ids": pos_ids,
            "segment_ids": seg_ids,
            "source_row_ids": source_row_ids,
            "source_stream_indices": source_stream_indices,
            "visible_keys": visible_keys,
            "attention_mask": [1 if v else 0 for v in valid],
            "attention_matrix": attention_matrix,
            "attention_matrix_note": attention_matrix_note,
            "segments": segment_meta,
            "source_rows": source_rows,
            "role_summary": dict(sorted(role_summary.items())),
            "ignored_reason_summary": dict(sorted(ignored_summary.items())),
            "supervised_count": supervised_count,
            "real_tokens": int(total_real),
            "padding_tokens": int(pad_count),
        }

    def build_next_batch(self, state: dict[str, Any], gens: dict[str, SplitMix64]) -> dict[str, Any]:
        cfg = self.cfg
        B = int(cfg["microbatch_size"])
        L = int(cfg["sequence_length"])
        pad_id = int(cfg["pad_id"])
        pad_side = str(cfg["padding_side"])
        sampler = state["sampler"]
        cursor = state["cursor"]
        budget_before = int(cursor.get("supervised_tokens", 0))
        raw_examples: list[dict[str, Any]] = []
        ends_epoch = False
        batch_epoch: int | None = None
        batch_bin_epoch: int | None = None
        attempts = 0
        while len(raw_examples) < B:
            epoch_at_call = int(sampler.get("epoch", 0))
            bin_at_call = int(cursor.get("batch_in_epoch", 0))
            ex, ended = self._next_example(state, gens)
            if ex is None:
                if not raw_examples:
                    self._advance_epoch(state, gens)
                    attempts += 1
                    if attempts > 2:
                        raise _err("empty_batch",
                                   "no training examples could be constructed from the train rows; check tokenizer ids, BOS/EOS and truncation",
                                   status=409, reason="empty_batch")
                    continue
                ends_epoch = True
                self._advance_epoch(state, gens)
                break
            if not raw_examples:
                batch_epoch = epoch_at_call
                batch_bin_epoch = bin_at_call
            raw_examples.append(ex)
            if ended:
                ends_epoch = True
                self._advance_epoch(state, gens)
                break
        if not raw_examples:
            raise _err("empty_batch", "no training examples could be constructed from the train rows",
                       status=409, reason="empty_batch")
        if batch_epoch is None:
            batch_epoch = int(sampler.get("epoch", 0))
        if batch_bin_epoch is None:
            batch_bin_epoch = 0

        vocab_used: dict[int, dict[str, str]] = {}
        examples = [
            self._build_example_detail(raw, i, L, pad_id, pad_side, vocab_used)
            for i, raw in enumerate(raw_examples)
        ]
        b_actual = len(examples)
        supervised_count = int(sum(e["supervised_count"] for e in examples))
        padding_positions = int(sum(e["padding_tokens"] for e in examples))
        total_positions = b_actual * L
        ignored_summary: dict[str, int] = {}
        for ex in examples:
            for reason, count in ex["ignored_reason_summary"].items():
                ignored_summary[reason] = ignored_summary.get(reason, 0) + int(count)

        batch_index = int(cursor.get("batches_stepped", 0))
        cursor["batches_stepped"] = batch_index + 1
        cursor["examples_consumed"] = int(cursor.get("examples_consumed", 0)) + b_actual
        cursor["supervised_tokens"] = budget_before + supervised_count
        cursor["input_tokens"] = int(cursor.get("input_tokens", 0)) + int(total_positions - padding_positions)
        cursor["padding_tokens"] = int(cursor.get("padding_tokens", 0)) + padding_positions
        if ends_epoch:
            cursor["batch_in_epoch"] = 0
        else:
            cursor["batch_in_epoch"] = int(batch_bin_epoch) + 1

        _store_generators(state, gens)
        batch = {
            "batch_index": batch_index,
            "plan_revision": int(state.get("revision", 0)),
            "binding_fingerprint": state.get("binding_fingerprint"),
            "epoch": int(batch_epoch),
            "batch_in_epoch": int(batch_bin_epoch),
            "starts_epoch": int(batch_bin_epoch) == 0,
            "ends_epoch": bool(ends_epoch),
            "partial": b_actual < B,
            "shape": [b_actual, L],
            "shape_full": [B, L],
            "microbatch_size": B,
            "sequence_length": L,
            "input_ids": [e["input_ids"] for e in examples],
            "labels": [e["labels"] for e in examples],
            "shifted_target_ids": [
                [(v if v is not None else -1) for v in e["shifted_target_ids"]] for e in examples
            ],
            "loss_mask": [e["loss_mask"] for e in examples],
            "attention_mask": [e["attention_mask"] for e in examples],
            "visible_keys": [e["visible_keys"] for e in examples],
            "position_ids": [e["position_ids"] for e in examples],
            "segment_ids": [e["segment_ids"] for e in examples],
            "roles": [e["roles"] for e in examples],
            "examples": examples,
            "supervised_count": supervised_count,
            "supervised_counts": [e["supervised_count"] for e in examples],
            "total_positions": total_positions,
            "real_positions": int(total_positions - padding_positions),
            "padding_positions": padding_positions,
            "ignored_real_positions": int(total_positions - padding_positions - supervised_count),
            "ignored_reason_summary": dict(sorted(ignored_summary.items())),
            "budget_before": budget_before,
            "effective_token_budget": budget_before + supervised_count,
            "vocab_used": {str(k): v for k, v in sorted(vocab_used.items())},
            "next_cursor": copy.deepcopy(cursor),
            "next_sampler_epoch": int(sampler.get("epoch", 0)),
            "labels_meta": {
                "authoritative": "tokens, masks, shifted labels, visible keys and counts are computed in Python from bound train rows and tokenizer",
                "shifted_labels": "labels[t] = input_ids[t+1] only when both positions are real tokens in the same document/segment and supervision mask passes; otherwise -100",
                "shifted_target_ids": "-1 marks no next token within the same document/segment (padding, sequence end or document boundary); role-masked positions may still show a shifted target id with loss_mask 0",
                "loss_mask": "1 = supervised next-token target position; applies same-document/segment, non-padding and optional assistant-only chat role mask",
                "role_mask": "chat_loss='assistant' supervises only target tokens whose role is 'assistant' in conversation rows; document/preference rows keep all structural targets",
                "attention": "causal within each document/segment; padding keys/rows invisible; packing isolates documents and resets positions per segment",
                "effective_token_budget": "cumulative supervised target tokens consumed by this plan cursor including this batch; padding and masked positions never count",
                "partial": "partial=true when fewer than microbatch_size examples remain before an epoch boundary (no sequence is silently dropped)",
                "dataset": "bound to dataset revision, dataset fingerprint, rows fingerprint and train_rows_fingerprint; validation/test rows are read-only and never sampled",
            },
        }
        return batch


# --------------------------------------------------------------- plan state
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for_root(root: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(root)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[root] = lock
        return lock


def _plan_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    binding = state.get("binding") if isinstance(state.get("binding"), Mapping) else {}
    ds = binding.get("dataset") if isinstance(binding.get("dataset"), Mapping) else {}
    tb = binding.get("tokenizer") if isinstance(binding.get("tokenizer"), Mapping) else {}
    cfg = state.get("config") if isinstance(state.get("config"), Mapping) else {}
    cursor = state.get("cursor") if isinstance(state.get("cursor"), Mapping) else {}
    sampler = state.get("sampler") if isinstance(state.get("sampler"), Mapping) else {}
    return {
        "plan_id": state.get("plan_id"),
        "revision": int(state.get("revision", 0)),
        "created_at": state.get("created_at"),
        "updated_at": state.get("updated_at"),
        "dataset_id": ds.get("dataset_id"),
        "dataset_revision": ds.get("dataset_revision"),
        "train_rows_fingerprint": ds.get("train_rows_fingerprint"),
        "tokenizer_source": tb.get("source"),
        "tokenizer_export_id": tb.get("export_id"),
        "tokenizer_fingerprint": tb.get("fingerprint"),
        "config_summary": {
            "sequence_length": cfg.get("sequence_length"),
            "microbatch_size": cfg.get("microbatch_size"),
            "sampler": cfg.get("sampler"),
            "packing": cfg.get("packing"),
            "padding_side": cfg.get("padding_side"),
            "chat_loss": cfg.get("chat_loss"),
        },
        "cursor": {
            "batches_stepped": int(cursor.get("batches_stepped", 0)),
            "examples_consumed": int(cursor.get("examples_consumed", 0)),
            "supervised_tokens": int(cursor.get("supervised_tokens", 0)),
            "epoch": int(sampler.get("epoch", 0)),
        },
        "has_pin": bool(state.get("pinned")),
    }


class BatchStore:
    """Owner-private durable batch plans with serializable sampler/generator state."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "batch"
        self.plans_dir = self.root / "plans"
        try:
            key = str(self.workspace_dir.resolve())
        except Exception:
            key = str(self.workspace_dir)
        self._lock = _lock_for_root(key)

    def _check_root(self, *, create: bool) -> Path:
        for p in (self.root, self.plans_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "batch storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                for d in (self.root, self.plans_dir):
                    d.mkdir(parents=True, exist_ok=True)
                    os.chmod(d, 0o700)
            except Exception as exc:
                raise _err("write_failed", f"could not create batch storage: {type(exc).__name__}",
                           status=500, reason="batch_store_failed")
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve() if self.root.exists() else (ws_r / "batch")
        except Exception:
            raise _err("unsafe_path", "cannot resolve batch storage", status=409, reason="unsafe_path")
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "batch storage escaped the workspace directory", status=409, reason="unsafe_path")
        return self.root

    @staticmethod
    def _validate_plan_id(plan_id: Any) -> str:
        if not isinstance(plan_id, str) or not PLAN_ID_RE.match(plan_id):
            raise _err("invalid_request", "invalid batch plan id", reason="invalid_plan_id")
        return plan_id

    def _plan_dir(self, plan_id: str) -> Path:
        return self.plans_dir / self._validate_plan_id(plan_id)

    def _new_plan_id(self) -> str:
        self._check_root(create=True)
        for _ in range(100):
            pid = f"bt-{os.urandom(6).hex()}"
            if not (self.plans_dir / pid).exists() and not (self.plans_dir / pid).is_symlink():
                return pid
        raise _err("write_failed", "could not allocate a batch plan id", status=500, reason="batch_store_failed")

    def _max_plans(self) -> int:
        return WSMOD.env_int("LAB_BATCH_MAX_PLANS", 64, minimum=1, maximum=256)

    def _load_plan(self, plan_id: str) -> dict[str, Any]:
        self._check_root(create=False)
        d = self._plan_dir(plan_id)
        if d.is_symlink() or not d.is_dir():
            raise _err("not_found", "batch plan was not found in this workspace", status=404,
                       reason="unknown_plan", plan_id=plan_id)
        p = d / "state.json"
        if p.is_symlink() or not p.is_file():
            raise _err("not_found", "batch plan state is missing", status=404, reason="unknown_plan", plan_id=plan_id)
        try:
            if p.stat().st_size > MAX_PLAN_STATE_BYTES:
                raise _err("corrupt_plan", "batch plan state exceeds the stored size budget", status=409,
                           reason="corrupt_plan")
            state = json.loads(p.read_text(encoding="utf-8"),
                               parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except BatchError:
            raise
        except Exception:
            raise _err("corrupt_plan", "batch plan state is not valid JSON", status=409, reason="corrupt_plan")
        if (not isinstance(state, dict) or state.get("schema") != BATCH_PLAN_SCHEMA
                or int(state.get("version", 0) or 0) != BATCH_VERSION
                or state.get("plan_id") != plan_id
                or not isinstance(state.get("config"), Mapping)
                or not isinstance(state.get("binding"), Mapping)
                or not isinstance(state.get("sampler"), Mapping)
                or not isinstance(state.get("generators"), Mapping)
                or not isinstance(state.get("cursor"), Mapping)):
            raise _err("corrupt_plan", "batch plan state failed schema validation", status=409, reason="corrupt_plan")
        return state

    def _save_plan(self, state: dict[str, Any]) -> None:
        self._check_root(create=True)
        plan_id = self._validate_plan_id(state.get("plan_id"))
        d = self._plan_dir(plan_id)
        if d.is_symlink():
            raise _err("unsafe_path", "batch plan directory must not be a symlink", status=409, reason="unsafe_path")
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except Exception:
            pass
        state["updated_at"] = _now()
        raw = json.dumps(state, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_PLAN_STATE_BYTES:
            raise _err("oversized", "batch plan state exceeds the stored size budget", status=413,
                       reason="plan_state_too_large", bytes=len(raw), max_bytes=MAX_PLAN_STATE_BYTES)
        WSMOD._atomic_write(d / "state.json", raw, mode=0o600)

    @staticmethod
    def _check_expected_revision(state: Mapping[str, Any], body: Mapping[str, Any]) -> None:
        if "expected_revision" not in body or body.get("expected_revision") is None:
            raise _err("invalid_request", "expected_revision is required", reason="invalid_request",
                       field="expected_revision")
        exp = body.get("expected_revision")
        if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
            raise _err("invalid_request", "expected_revision must be a non-negative integer", reason="invalid_request",
                       field="expected_revision")
        cur = int(state.get("revision", 0))
        if int(exp) != cur:
            raise _err("stale", f"batch plan revision changed from {int(exp)} to {cur}", status=409,
                       reason="plan_revision_changed", expected_revision=int(exp), current_revision=cur)

    # -------------------------------------------------------------- freshness
    def _freshness_check(self, state: Mapping[str, Any], corpus_store: CORPUSMOD.CorpusStore,
                         vocab_store: VOCABMOD.VocabStore, active: Mapping[str, Any] | None
                         ) -> tuple[tuple[dict[str, Any], Any] | None, list[dict[str, Any]]]:
        reasons: list[dict[str, Any]] = []
        binding = state["binding"]
        ds = binding["dataset"]
        train: dict[str, Any] | None = None
        try:
            train = corpus_store.train_rows(ds["dataset_id"], {"expected_revision": int(ds["dataset_revision"])})
        except CORPUSMOD.CorpusError as exc:
            reasons.append({
                "component": "dataset",
                "code": exc.code,
                "reason": str(exc.details.get("reason") or exc.code),
                "message": exc.message,
            })
        except Exception as exc:
            reasons.append({
                "component": "dataset",
                "code": "dataset_unavailable",
                "reason": "dataset_unavailable",
                "message": f"dataset could not be read: {type(exc).__name__}",
            })
        if train is not None:
            checks = [
                ("dataset_revision", train.get("dataset_revision"), ds.get("dataset_revision")),
                ("dataset_fingerprint", train.get("dataset_fingerprint"), ds.get("dataset_fingerprint")),
                ("train_rows_fingerprint", train.get("train_rows_fingerprint"), ds.get("train_rows_fingerprint")),
                ("rows_fingerprint", train.get("rows_fingerprint"), ds.get("rows_fingerprint")),
            ]
            for name, current, stored in checks:
                if current != stored:
                    reasons.append({
                        "component": "dataset",
                        "code": "changed",
                        "reason": f"{name}_changed",
                        "message": f"dataset {name} no longer matches the plan binding",
                        "stored": stored,
                        "current": current,
                    })
        tok = None
        tb = binding["tokenizer"]
        source = tb.get("source")
        if source == "active":
            if not isinstance(active, Mapping) or active.get("tok") is None:
                reasons.append({
                    "component": "tokenizer", "code": "tokenizer_unavailable",
                    "reason": "active_model_unloaded",
                    "message": "no active model tokenizer is currently loaded",
                })
            else:
                tok = active["tok"]
                fp, trained = _active_tokenizer_fingerprint(tok)
                if fp != tb.get("fingerprint"):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_fingerprint_changed",
                        "message": "active tokenizer content no longer matches the plan binding",
                        "stored": tb.get("fingerprint"), "current": fp,
                    })
                if int(getattr(tok, "size", 0) or 0) != int(tb.get("tokenizer_size") or 0):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_size_changed",
                        "message": "active tokenizer size no longer matches the plan binding",
                        "stored": tb.get("tokenizer_size"),
                        "current": int(getattr(tok, "size", 0) or 0),
                    })
                if getattr(tok, "template_kind", None) != tb.get("template_kind"):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_template_changed",
                        "message": "active tokenizer chat template no longer matches the plan binding",
                        "stored": tb.get("template_kind"), "current": getattr(tok, "template_kind", None),
                    })
                if bool(trained) != bool(tb.get("trained_codec")):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_codec_changed",
                        "message": "active tokenizer codec kind no longer matches the plan binding",
                        "stored": bool(tb.get("trained_codec")), "current": bool(trained),
                    })
        elif source == "vocab_export":
            export_id = tb.get("export_id")
            exp = None
            try:
                exp = vocab_store._load_export(export_id)
            except VOCABMOD.VocabError as exc:
                reasons.append({
                    "component": "tokenizer",
                    "code": exc.code,
                    "reason": str(exc.details.get("reason") or exc.code),
                    "message": exc.message,
                })
            except Exception as exc:
                reasons.append({
                    "component": "tokenizer", "code": "tokenizer_unavailable",
                    "reason": "tokenizer_export_unavailable",
                    "message": f"vocab export could not be read: {type(exc).__name__}",
                })
            if exp is not None:
                if exp.get("fingerprint") != tb.get("fingerprint"):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_fingerprint_changed",
                        "message": "vocab export fingerprint no longer matches the plan binding",
                        "stored": tb.get("fingerprint"), "current": exp.get("fingerprint"),
                    })
                if exp.get("export_fingerprint") != tb.get("export_fingerprint"):
                    reasons.append({
                        "component": "tokenizer", "code": "changed",
                        "reason": "tokenizer_export_changed",
                        "message": "vocab export metadata fingerprint no longer matches the plan binding",
                        "stored": tb.get("export_fingerprint"), "current": exp.get("export_fingerprint"),
                    })
                try:
                    tok = Tok(vocab_store._export_dir(export_id))
                    if (getattr(tok, "_custom_codec", None) is None
                            or getattr(tok, "vocab_fingerprint", None) != tb.get("fingerprint")):
                        reasons.append({
                            "component": "tokenizer", "code": "tokenizer_binding_mismatch",
                            "reason": "tokenizer_binding_mismatch",
                            "message": "trained codec loaded from sibling export metadata does not match the bound fingerprint",
                            "stored": tb.get("fingerprint"),
                            "current": getattr(tok, "vocab_fingerprint", None),
                        })
                    elif int(getattr(tok, "size", 0) or 0) != int(tb.get("tokenizer_size") or 0):
                        reasons.append({
                            "component": "tokenizer", "code": "changed",
                            "reason": "tokenizer_size_changed",
                            "message": "trained tokenizer size no longer matches the plan binding",
                        })
                except Exception as exc:
                    reasons.append({
                        "component": "tokenizer", "code": "tokenizer_unavailable",
                        "reason": "invalid_tokenizer_export",
                        "message": f"trained tokenizer export could not be loaded: {type(exc).__name__}",
                    })
        else:
            reasons.append({
                "component": "tokenizer", "code": "corrupt_plan",
                "reason": "unknown_tokenizer_source",
                "message": "plan tokenizer source is not supported",
            })
        if reasons:
            return None, reasons
        assert train is not None and tok is not None
        return (train, tok), []

    def _builder_for(self, state: Mapping[str, Any], train: Mapping[str, Any], tok: Any) -> _BatchBuilder:
        return _BatchBuilder(tok, state["config"], train["rows"])

    @staticmethod
    def _sampler_public(state: Mapping[str, Any]) -> dict[str, Any]:
        sampler = state.get("sampler") or {}
        return {
            "mode": sampler.get("mode"),
            "epoch": int(sampler.get("epoch", 0)),
            "position": int(sampler.get("position", 0)),
            "draws_per_epoch": int(sampler.get("draws_per_epoch", 0)),
            "order": copy.deepcopy(sampler.get("order")),
            "pending_row": copy.deepcopy(sampler.get("pending_row")),
            "pending_piece": copy.deepcopy(sampler.get("pending_piece")),
            "open_slot": copy.deepcopy(sampler.get("open_slot") or []),
        }

    @staticmethod
    def _generators_public(state: Mapping[str, Any]) -> dict[str, Any]:
        gens = state.get("generators") or {}
        return {str(k): copy.deepcopy(v) for k, v in gens.items()}

    @staticmethod
    def _batch_summary(batch: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "batch_index": batch.get("batch_index"),
            "epoch": batch.get("epoch"),
            "batch_in_epoch": batch.get("batch_in_epoch"),
            "starts_epoch": batch.get("starts_epoch"),
            "ends_epoch": batch.get("ends_epoch"),
            "partial": batch.get("partial"),
            "shape": batch.get("shape"),
            "supervised_count": batch.get("supervised_count"),
            "effective_token_budget": batch.get("effective_token_budget"),
            "padding_positions": batch.get("padding_positions"),
            "row_ids": [list(e.get("row_ids") or []) for e in (batch.get("examples") or [])],
        }

    # ------------------------------------------------------------------- state
    def state(self, active: Mapping[str, Any] | None = None,
              vocab_store: VOCABMOD.VocabStore | None = None) -> dict[str, Any]:
        plans: list[dict[str, Any]] = []
        with self._lock:
            self._check_root(create=False)
            if self.plans_dir.is_dir():
                for child in sorted(self.plans_dir.iterdir(), key=lambda p: p.name):
                    if child.is_symlink() or not child.is_dir() or not PLAN_ID_RE.match(child.name):
                        continue
                    try:
                        st = self._load_plan(child.name)
                    except BatchError:
                        continue
                    plans.append(_plan_summary(st))
            plans.sort(key=lambda item: (float(item.get("updated_at") or 0), str(item.get("plan_id"))), reverse=True)
            exports: list[dict[str, Any]] = []
            if vocab_store is not None:
                try:
                    exports = vocab_store.list_exports().get("exports") or []
                except Exception:
                    exports = []
            return {
                "ok": True,
                "schema": BATCH_SCHEMA,
                "version": BATCH_VERSION,
                "plans": plans,
                "active_tokenizer": active_tokenizer_summary(active),
                "vocab_exports": exports,
                "limits": {
                    "max_plans": self._max_plans(),
                    "max_sequence_length": MAX_SEQ_LEN,
                    "max_microbatch_size": MAX_MICROBATCH,
                    "attention_matrix_max_length": ATTENTION_MATRIX_MAX_LEN,
                    "lookahead_batches": LOOKAHEAD_BATCHES,
                    "default_config": copy.deepcopy(DEFAULT_CONFIG),
                },
                "options": {
                    "samplers": list(SAMPLERS),
                    "padding_sides": list(PADDING_SIDES),
                    "chat_loss_modes": list(CHAT_LOSS_MODES),
                },
                "labels": {
                    "authoritative": "batch construction, masks, labels and counts are computed in Python",
                    "state": "plans are owner-private JSON under workspace/batch/plans with mode 0700/0600 atomic writes; sampler and generator states are serialized",
                },
            }

    # ------------------------------------------------------------------ create
    def create_plan(self, corpus_store: CORPUSMOD.CorpusStore, vocab_store: VOCABMOD.VocabStore,
                    body: Any, active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = _check_body(body, {"dataset_id", "expected_revision", "tokenizer", "config",
                                  "train_rows_fingerprint"}, required={"dataset_id", "expected_revision"})
        with self._lock:
            tok, tok_binding = _resolve_tokenizer(vocab_store, body.get("tokenizer"), active)
            cfg, derived = _resolve_config(body.get("config"), tok, tok_binding)
            train, ds_binding = _load_train_binding(
                corpus_store, body.get("dataset_id"), body.get("expected_revision"),
                body.get("train_rows_fingerprint"),
            )
            self._check_root(create=False)
            existing = 0
            if self.plans_dir.is_dir():
                existing = sum(1 for c in self.plans_dir.iterdir()
                               if c.is_dir() and not c.is_symlink() and PLAN_ID_RE.match(c.name))
            if existing >= self._max_plans():
                raise _err("quota_exceeded",
                           f"batch plan quota reached ({self._max_plans()} plans); delete plans from the workspace storage",
                           status=429, reason="batch_plan_quota_exceeded", max_plans=self._max_plans())
            plan_id = self._new_plan_id()
            now = _now()
            gens = _initial_generators(int(cfg["seed"]))
            state: dict[str, Any] = {
                "schema": BATCH_PLAN_SCHEMA,
                "version": BATCH_VERSION,
                "plan_id": plan_id,
                "created_at": now,
                "updated_at": now,
                "revision": 0,
                "binding": {
                    "dataset": ds_binding,
                    "tokenizer": tok_binding,
                    "labels": {
                        "dataset": "authoritative train rows from CorpusStore.train_rows; validation/test rows are read-only and never included",
                        "tokenizer": "bound tokenizer fingerprint/codec and sibling metadata; recomputed and checked before every preview, pin and step",
                        "config": "resolved config is part of the binding fingerprint; derived defaults are labelled",
                    },
                },
                "binding_fingerprint": _plan_binding_fingerprint(ds_binding, tok_binding, cfg),
                "config": cfg,
                "config_derivation": derived,
                "sampler": {},
                "generators": {},
                "cursor": {
                    "batches_stepped": 0,
                    "examples_consumed": 0,
                    "supervised_tokens": 0,
                    "input_tokens": 0,
                    "padding_tokens": 0,
                    "batch_in_epoch": 0,
                },
                "pinned": None,
                "last_step": None,
            }
            builder = self._builder_for(state, train, tok)
            builder._init_sampler(builder.row_ids, state, gens)
            _store_generators(state, gens)
            # Validate that a first batch can be built before persisting the plan.
            probe = copy.deepcopy(state)
            probe_gens = _load_generators(probe)
            builder.build_next_batch(probe, probe_gens)
            self._save_plan(state)
            out = self.view_plan(plan_id, corpus_store, vocab_store, active)
            out["created"] = True
            return out

    # -------------------------------------------------------------------- view
    def view_plan(self, plan_id: str, corpus_store: CORPUSMOD.CorpusStore,
                  vocab_store: VOCABMOD.VocabStore, active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            state = self._load_plan(plan_id)
            fresh, reasons = self._freshness_check(state, corpus_store, vocab_store, active)
            base: dict[str, Any] = {
                "ok": True,
                "schema": BATCH_SCHEMA,
                "version": BATCH_VERSION,
                "plan_id": state["plan_id"],
                "revision": int(state.get("revision", 0)),
                "created_at": state.get("created_at"),
                "updated_at": state.get("updated_at"),
                "binding": copy.deepcopy(state["binding"]),
                "binding_fingerprint": state.get("binding_fingerprint"),
                "config": copy.deepcopy(state["config"]),
                "config_derivation": copy.deepcopy(state.get("config_derivation") or {}),
                "sampler": self._sampler_public(state),
                "generators": self._generators_public(state),
                "cursor": copy.deepcopy(state["cursor"]),
                "staleness": {
                    "fresh": fresh is not None,
                    "stale": fresh is None,
                    "reasons": reasons,
                    "checked_against": {
                        "dataset_revision": (state["binding"]["dataset"] or {}).get("dataset_revision"),
                        "train_rows_fingerprint": (state["binding"]["dataset"] or {}).get("train_rows_fingerprint"),
                        "tokenizer_fingerprint": (state["binding"]["tokenizer"] or {}).get("fingerprint"),
                    },
                    "label": "freshness is checked live against CorpusStore.train_rows and the bound tokenizer before preview, pin and step",
                },
                "stale": fresh is None,
                "stale_reasons": reasons,
                "can_step": fresh is not None,
                "labels": {
                    "authoritative": "batch construction and masks are computed in Python; preview and lookahead are derived from the serialized sampler/generator state without mutating it",
                    "pinned": "pinned examples are bounded snapshots stored in owner-private plan state; stale data is marked and stepping is blocked",
                },
            }
            pinned = state.get("pinned")
            if isinstance(pinned, Mapping):
                pin_view = copy.deepcopy(dict(pinned))
                pin_view["stale"] = fresh is None
                pin_view["stale_reasons"] = copy.deepcopy(reasons) if fresh is None else []
                base["pinned"] = pin_view
            else:
                base["pinned"] = None
            base["last_step"] = copy.deepcopy(state.get("last_step"))
            if fresh is None:
                base["preview"] = None
                base["lookahead"] = []
                base["preview_after"] = None
                return base
            train, tok = fresh
            builder = self._builder_for(state, train, tok)
            work = copy.deepcopy(state)
            work_gens = _load_generators(work)
            preview = builder.build_next_batch(work, work_gens)
            preview["plan_revision"] = int(state.get("revision", 0))
            # lookahead simulates on a further copy so preview remains the exact next batch
            lookahead = [self._batch_summary(preview)]
            look_state = copy.deepcopy(work)
            look_gens = _load_generators(look_state)
            for _ in range(LOOKAHEAD_BATCHES - 1):
                try:
                    b = builder.build_next_batch(look_state, look_gens)
                except BatchError:
                    break
                lookahead.append(self._batch_summary(b))
            # preview_after projects the state after consuming only the preview batch
            preview_after = {
                "cursor": preview["next_cursor"],
                "sampler": self._sampler_public(work),
                "generators": self._generators_public(work),
                "next_epoch": preview.get("next_sampler_epoch"),
                "ends_epoch": preview.get("ends_epoch"),
                "partial": preview.get("partial"),
            }
            base["preview"] = preview
            base["lookahead"] = lookahead
            base["preview_after"] = preview_after
            base["preview_effect"] = {
                "cursor_after_preview": preview["next_cursor"],
                "sampler_after_preview": self._sampler_public(work),
                "generators_after_preview": self._generators_public(work),
                "rollover": bool(preview.get("ends_epoch")),
                "partial": bool(preview.get("partial")),
                "remainder_examples_in_batch": int(preview["shape_full"][0] - preview["shape"][0]) if preview.get("partial") else 0,
                "label": "derived projection only; stored cursor/sampler/generators are unchanged until a step",
            }
            return base

    # -------------------------------------------------------------------- step
    def step_plan(self, plan_id: str, body: Any, corpus_store: CORPUSMOD.CorpusStore,
                  vocab_store: VOCABMOD.VocabStore, active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = _check_body(body, {"expected_revision"})
        with self._lock:
            state = self._load_plan(plan_id)
            self._check_expected_revision(state, body)
            fresh, reasons = self._freshness_check(state, corpus_store, vocab_store, active)
            if fresh is None:
                raise _err("stale", "batch plan is stale and cannot be stepped; create a new plan against current data",
                           status=409, reason="plan_stale", stale_reasons=reasons)
            train, tok = fresh
            builder = self._builder_for(state, train, tok)
            work = copy.deepcopy(state)
            gens = _load_generators(work)
            batch = builder.build_next_batch(work, gens)
            work["revision"] = int(state.get("revision", 0)) + 1
            work["last_step"] = {
                **self._batch_summary(batch),
                "stepped_at": _now(),
                "revision_after": int(work["revision"]),
            }
            self._save_plan(work)
            view = self.view_plan(plan_id, corpus_store, vocab_store, active)
            return {
                "ok": True,
                "schema": BATCH_SCHEMA,
                "version": BATCH_VERSION,
                "plan_id": plan_id,
                "batch": batch,
                "plan": view,
            }

    # --------------------------------------------------------------------- pin
    def pin_plan(self, plan_id: str, body: Any, corpus_store: CORPUSMOD.CorpusStore,
                 vocab_store: VOCABMOD.VocabStore, active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = _check_body(body, {"expected_revision", "example_index"}, required={"expected_revision"})
        with self._lock:
            state = self._load_plan(plan_id)
            self._check_expected_revision(state, body)
            fresh, reasons = self._freshness_check(state, corpus_store, vocab_store, active)
            if fresh is None:
                raise _err("stale", "batch plan is stale; pin is blocked until a fresh plan is created",
                           status=409, reason="plan_stale", stale_reasons=reasons)
            example_index = body.get("example_index")
            if example_index is None:
                state["pinned"] = None
                state["revision"] = int(state.get("revision", 0)) + 1
                self._save_plan(state)
                out = self.view_plan(plan_id, corpus_store, vocab_store, active)
                out["pinned_action"] = "unpin"
                return out
            if isinstance(example_index, bool) or not isinstance(example_index, int) or example_index < 0:
                raise _err("invalid_request", "example_index must be a non-negative integer or null to unpin",
                           reason="invalid_request", field="example_index")
            train, tok = fresh
            builder = self._builder_for(state, train, tok)
            work = copy.deepcopy(state)
            gens = _load_generators(work)
            preview = builder.build_next_batch(work, gens)
            preview["plan_revision"] = int(state.get("revision", 0))
            examples = preview.get("examples") or []
            if example_index >= len(examples):
                raise _err("invalid_request",
                           f"example_index {example_index} is outside the preview batch (0..{len(examples) - 1})",
                           reason="invalid_example_index", field="example_index",
                           example_count=len(examples))
            example = examples[example_index]
            used_ids: set[str] = set()
            for arr in (example["input_ids"], [v for v in example["shifted_target_ids"] if v is not None]):
                for tid in arr:
                    used_ids.add(str(int(tid)))
            for tid in example["labels"]:
                if tid != IGNORE_INDEX:
                    used_ids.add(str(int(tid)))
            vocab_used = {k: preview["vocab_used"][k] for k in sorted(used_ids) if k in preview["vocab_used"]}
            state["pinned"] = {
                "pinned_at": _now(),
                "pinned_at_revision": int(state.get("revision", 0)),
                "binding_fingerprint": state.get("binding_fingerprint"),
                "batch_index": preview["batch_index"],
                "batch_epoch": preview["epoch"],
                "example_index": int(example_index),
                "example": copy.deepcopy(example),
                "vocab_used": vocab_used,
                "config": copy.deepcopy(state["config"]),
            }
            state["revision"] = int(state.get("revision", 0)) + 1
            self._save_plan(state)
            out = self.view_plan(plan_id, corpus_store, vocab_store, active)
            out["pinned_action"] = "pin"
            return out

    def state_json(self, plan_id: str) -> dict[str, Any]:
        """Full serializable plan state (for inspection/export of sampler + generator state)."""
        with self._lock:
            state = self._load_plan(plan_id)
            return {
                "ok": True,
                "schema": BATCH_SCHEMA,
                "version": BATCH_VERSION,
                "plan_id": plan_id,
                "state": copy.deepcopy(state),
                "labels": {
                    "state": "authoritative owner-private JSON state including sampler position, pending work and SplitMix64 generator states",
                },
            }

    # ------------------------------------------------------- ticket 47 restore
    def _prepare_restored_plan(self, plan_state: Mapping[str, Any],
                               corpus_store: CORPUSMOD.CorpusStore,
                               vocab_store: VOCABMOD.VocabStore,
                               active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Validate a saved plan state against current corpus/tokenizer without writing.

        Used by checkpoint resume/fork before any live model/state mutation so a
        stale dataset, missing split or bad cursor aborts atomically.
        """
        if not isinstance(plan_state, Mapping):
            raise _err("invalid_plan_state", "saved batch plan state is missing or malformed",
                       reason="invalid_plan_state")
        st = copy.deepcopy(dict(plan_state))
        if (st.get("schema") != BATCH_PLAN_SCHEMA
                or int(st.get("version", 0) or 0) != BATCH_VERSION
                or not isinstance(st.get("config"), Mapping)
                or not isinstance(st.get("binding"), Mapping)
                or not isinstance(st.get("sampler"), Mapping)
                or not isinstance(st.get("generators"), Mapping)
                or not isinstance(st.get("cursor"), Mapping)
                or not isinstance(st.get("revision"), int) or isinstance(st.get("revision"), bool)
                or int(st["revision"]) < 0):
            raise _err("invalid_plan_state", "saved batch plan state failed schema validation",
                       reason="invalid_plan_state")
        fresh, reasons = self._freshness_check(st, corpus_store, vocab_store, active)
        if fresh is None:
            raise _err("stale", "saved batch plan no longer matches the current corpus, split or tokenizer",
                       status=409, reason="plan_stale", stale_reasons=copy.deepcopy(reasons))
        train, tok = fresh
        builder = self._builder_for(st, train, tok)
        probe = copy.deepcopy(st)
        try:
            gens = _load_generators(probe)
            builder.build_next_batch(probe, gens)
        except BatchError:
            raise
        except Exception as exc:
            raise _err("invalid_plan_state", f"saved sampler/generator state could not build the next batch: {type(exc).__name__}",
                       reason="invalid_plan_state")
        return {
            "state": st,
            "config": copy.deepcopy(st["config"]),
            "binding": copy.deepcopy(st["binding"]),
            "binding_fingerprint": str(st.get("binding_fingerprint") or ""),
            "revision": int(st.get("revision", 0)),
            "dataset": copy.deepcopy((st["binding"].get("dataset") or {})),
            "tokenizer": copy.deepcopy((st["binding"].get("tokenizer") or {})),
            "cursor": copy.deepcopy(st.get("cursor") or {}),
            "sampler": copy.deepcopy(st.get("sampler") or {}),
            "generators": copy.deepcopy(st.get("generators") or {}),
        }

    def validate_plan_restore(self, plan_state: Mapping[str, Any],
                              corpus_store: CORPUSMOD.CorpusStore,
                              vocab_store: VOCABMOD.VocabStore,
                              active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            prep = self._prepare_restored_plan(plan_state, corpus_store, vocab_store, active)
            return {
                "ok": True,
                "valid": True,
                "plan_id": prep["state"].get("plan_id"),
                "revision": prep["revision"],
                "binding_fingerprint": prep["binding_fingerprint"],
                "cursor": prep["cursor"],
                "labels": {
                    "validation": "saved sampler/generator state and corpus/tokenizer fingerprints were verified against current local data before any mutation",
                },
            }

    def restore_plan_state(self, plan_state: Mapping[str, Any],
                           corpus_store: CORPUSMOD.CorpusStore,
                           vocab_store: VOCABMOD.VocabStore,
                           active: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Restore a saved plan cursor into a fresh owner-private plan copy.

        The original plan id is never overwritten; the copy keeps revision,
        sampler order, pending work, SplitMix64 generators and binding intact so
        the very next batch is identical to an uninterrupted run.
        """
        with self._lock:
            prep = self._prepare_restored_plan(plan_state, corpus_store, vocab_store, active)
            self._check_root(create=True)
            existing = 0
            if self.plans_dir.is_dir():
                existing = sum(1 for c in self.plans_dir.iterdir()
                               if c.is_dir() and not c.is_symlink() and PLAN_ID_RE.match(c.name))
            if existing >= self._max_plans():
                raise _err("quota_exceeded",
                           f"batch plan quota reached ({self._max_plans()} plans); delete plans from the workspace storage",
                           status=429, reason="batch_plan_quota_exceeded", max_plans=self._max_plans())
            new_id = self._new_plan_id()
            st = copy.deepcopy(prep["state"])
            old_id = st.get("plan_id")
            st["plan_id"] = new_id
            st["restored_from_plan_id"] = old_id if isinstance(old_id, str) else None
            st["restored_at"] = _now()
            st["revision"] = int(st.get("revision", 0))
            self._save_plan(st)
            view = self.view_plan(new_id, corpus_store, vocab_store, active)
            return {
                "ok": True,
                "plan_id": new_id,
                "plan_revision": int(st["revision"]),
                "config": copy.deepcopy(st["config"]),
                "binding": copy.deepcopy(st["binding"]),
                "binding_fingerprint": str(st.get("binding_fingerprint") or ""),
                "dataset": copy.deepcopy((st["binding"].get("dataset") or {})),
                "restored_from_plan_id": old_id if isinstance(old_id, str) else None,
                "plan": view,
                "state": copy.deepcopy(st),
                "labels": {
                    "restore": "fresh plan id with identical sampler position, pending work, SplitMix64 generator states and revision; source plan and checkpoint are unchanged",
                },
            }
