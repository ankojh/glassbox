"""Ticket 41 · trainable byte-level BPE vocabulary workbench.

Authoritative Python implementation of:

* a byte baseline tokenizer (every byte covered, reversible for any UTF-8),
* deterministic byte-level BPE fitted **exclusively** on
  ``CorpusStore.train_rows(dataset_id, expected_revision=...)``,
* explicit reserved symbols, normalization, pre-tokenization, vocabulary
  target, minimum frequency and deterministic tie-break rules,
* durable step / pause / resume / undo merge runs with pair counts, winning
  merge, frequency changes, examples, compression and held-out coverage,
* custom-text tokenization comparison against the byte baseline,
* export of vocabulary, merge order, decoder and special IDs with a stable
  fingerprint, and binding metadata for the model builder.

Private corpus text is read only from the owner-private corpus store and is
written only into this workspace's owner-private vocab store.  Held-out rows
are read through the corpus store's read-only evaluation helper and are *never*
used for fitting.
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
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import corpus as CORPUSMOD
from . import workspace as WSMOD
from .tokenizer import bytes_to_unicode

VOCAB_SCHEMA = "glassbox.v2.vocab"
VOCAB_VERSION = 1
VOCAB_RUN_SCHEMA = "glassbox.v2.vocab-run"
VOCAB_EXPORT_SCHEMA = "glassbox.v2.vocab-export"
VOCAB_TOKENIZER_SCHEMA = "glassbox.v2.vocab-tokenizer"

RUN_ID_RE = re.compile(r"^voc-[0-9a-f]{12}$")
EXPORT_ID_RE = re.compile(r"^vx-[0-9a-f]{12}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_BYTE_BASE = 256
_MAX_VOCAB_TARGET = 131072
_MAX_RESERVED = 32
_MAX_RESERVED_CHARS = 64
_MAX_TEXT_CHARS = 200000
_MAX_SEGMENT_STORE_CHARS = 8_000_000
_MAX_MERGE_STORE_BYTES = 64 * 1024 * 1024

NORMALIZATIONS = {
    "none": "no normalization (identity; exact Unicode round-trip)",
    "nfc": "Unicode NFC normalization",
    "nfkc": "Unicode NFKC normalization (compatibility characters fold)",
}
PRETOKENIZATIONS = {
    "raw": "no pre-tokenization: each non-reserved run is encoded as one stream",
    "whitespace": "runs of whitespace and non-whitespace (\\s+|\\S+) stay separate",
    "word_piece": "runs of word characters, whitespace and other symbols stay separate",
}
DEFAULT_CONFIG = {
    "reserved_symbols": ["<|endoftext|>"],
    "normalization": "none",
    "pretokenization": "whitespace",
    "vocab_target": 300,
    "min_frequency": 2,
    "tie_break": "lexicographic",
}
WEIGHTS_POLICIES = ("reinitialize", "row_remap")


class VocabError(Exception):
    """Structured vocab failure; never contains private corpus text."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> VocabError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return VocabError(code, message, status=status, details=d)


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


def _positive_int(raw: Any, field: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum or (maximum is not None and raw > maximum):
        rng = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise _err("invalid_request", f"{field} must be an integer {rng}", reason="invalid_request",
                   field=field, value=raw)
    return int(raw)


def normalize_text(text: str, mode: str) -> str:
    if mode == "nfc":
        return unicodedata.normalize("NFC", text)
    if mode == "nfkc":
        return unicodedata.normalize("NFKC", text)
    return text


def validate_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_config", "config must be a JSON object", reason="invalid_config", field="config")
    allowed = set(DEFAULT_CONFIG.keys())
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_config", f"unknown vocab config field(s): {', '.join(unknown)}",
                   reason="invalid_config", field="config", fields=unknown, allowed=sorted(allowed))
    merged = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in raw.items():
        merged[str(k)] = copy.deepcopy(v)

    reserved_raw = merged.get("reserved_symbols")
    if not isinstance(reserved_raw, list):
        raise _err("invalid_config", "reserved_symbols must be a list of strings",
                   reason="invalid_config", field="reserved_symbols")
    if len(reserved_raw) > _MAX_RESERVED:
        raise _err("invalid_config", f"at most {_MAX_RESERVED} reserved symbols are supported",
                   reason="invalid_config", field="reserved_symbols", maximum=_MAX_RESERVED)
    reserved: list[str] = []
    base_pieces = set(bytes_to_unicode().values())
    seen: set[str] = set()
    for idx, sym in enumerate(reserved_raw):
        if not isinstance(sym, str) or not sym or len(sym) > _MAX_RESERVED_CHARS:
            raise _err("invalid_config", f"reserved symbol #{idx} must be a non-empty string <= {_MAX_RESERVED_CHARS} characters",
                       reason="invalid_reserved_symbol", field="reserved_symbols", index=idx)
        if _CTRL_RE.search(sym) or any(ch.isspace() for ch in sym):
            raise _err("invalid_config", "reserved symbols may not contain control characters or whitespace",
                       reason="invalid_reserved_symbol", field="reserved_symbols", index=idx)
        if sym in seen:
            raise _err("invalid_config", f"duplicate reserved symbol {sym!r}",
                       reason="duplicate_reserved_symbol", field="reserved_symbols", symbol=sym)
        if len(sym) == 1 and sym in base_pieces:
            raise _err("invalid_config",
                       f"reserved symbol {sym!r} collides with a single-byte base token piece",
                       reason="reserved_collision_base", field="reserved_symbols", symbol=sym)
        seen.add(sym)
        reserved.append(sym)

    norm = merged.get("normalization")
    if not isinstance(norm, str) or norm not in NORMALIZATIONS:
        raise _err("invalid_config", f"normalization must be one of {list(NORMALIZATIONS)}",
                   reason="unsupported_normalization", field="normalization", value=norm,
                   supported=list(NORMALIZATIONS))
    for sym in reserved:
        if normalize_text(sym, norm) != sym:
            raise _err("invalid_config",
                       f"reserved symbol {sym!r} is changed by normalization {norm!r}",
                       reason="reserved_collision_normalization", field="reserved_symbols", symbol=sym,
                       normalization=norm)

    pretok = merged.get("pretokenization")
    if not isinstance(pretok, str) or pretok not in PRETOKENIZATIONS:
        raise _err("invalid_config", f"pretokenization must be one of {list(PRETOKENIZATIONS)}",
                   reason="unsupported_pretokenization", field="pretokenization", value=pretok,
                   supported=list(PRETOKENIZATIONS))

    target = merged.get("vocab_target")
    if isinstance(target, bool) or not isinstance(target, int):
        raise _err("invalid_config", "vocab_target must be an integer", reason="invalid_config",
                   field="vocab_target", value=target)
    base_size = _BYTE_BASE + len(reserved)
    if target < base_size:
        raise _err("invalid_config",
                   f"vocab_target {target} is below the base vocabulary size {base_size} (256 byte tokens + {len(reserved)} reserved symbols)",
                   reason="target_below_base", field="vocab_target", vocab_target=target, base_size=base_size)
    if target > _MAX_VOCAB_TARGET:
        raise _err("invalid_config", f"vocab_target must be <= {_MAX_VOCAB_TARGET}",
                   reason="vocab_target_exceeds_limit", field="vocab_target", maximum=_MAX_VOCAB_TARGET)

    min_freq = merged.get("min_frequency")
    if isinstance(min_freq, bool) or not isinstance(min_freq, int) or min_freq < 1 or min_freq > 1_000_000_000:
        raise _err("invalid_config", "min_frequency must be an integer >= 1",
                   reason="invalid_config", field="min_frequency", value=min_freq)

    tie = merged.get("tie_break")
    if tie != "lexicographic":
        raise _err("invalid_config", "tie_break must be 'lexicographic' (highest count, then lexicographically smallest pair)",
                   reason="unsupported_tie_break", field="tie_break", value=tie,
                   supported=["lexicographic"])

    return {
        "reserved_symbols": reserved,
        "normalization": norm,
        "pretokenization": pretok,
        "vocab_target": int(target),
        "min_frequency": int(min_freq),
        "tie_break": "lexicographic",
    }


# ------------------------------------------------------------------ codec
class ByteBPECodec:
    """Deterministic byte-level BPE encoder/decoder for one explicit config."""

    def __init__(self, config: Mapping[str, Any], merges: Sequence[Sequence[str]]):
        self.config = copy.deepcopy(dict(config))
        self.reserved = list(self.config.get("reserved_symbols") or [])
        self.normalization = str(self.config.get("normalization") or "none")
        self.pretokenization = str(self.config.get("pretokenization") or "raw")
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.base_pieces = [self.b2u[b] for b in range(_BYTE_BASE)]
        self.base_piece_set = set(self.base_pieces)
        self.special_ids = {sym: _BYTE_BASE + i for i, sym in enumerate(self.reserved)}
        self.special_by_id = {_BYTE_BASE + i: sym for i, sym in enumerate(self.reserved)}
        self.reserved_set = set(self.reserved)
        self.merges: list[tuple[str, str]] = [tuple(str(x) for x in pair) for pair in merges]
        self.merge_rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[str, int] = {self.base_pieces[b]: b for b in range(_BYTE_BASE)}
        for sym, tid in self.special_ids.items():
            self.vocab[sym] = tid
        self.merged_pieces: list[str] = []
        self.merged_ids: list[int] = []
        next_id = _BYTE_BASE + len(self.reserved)
        for i, (a, b) in enumerate(self.merges):
            piece = a + b
            if piece in self.vocab:
                raise VocabError("corrupt_vocab", "merge order reuses an existing token piece", status=409,
                                 details={"reason": "corrupt_vocab", "rank": i})
            pid = next_id + i
            self.vocab[piece] = pid
            self.merged_pieces.append(piece)
            self.merged_ids.append(pid)
        self.effective_vocab = _BYTE_BASE + len(self.reserved) + len(self.merges)
        self.id_to_piece = {v: k for k, v in self.vocab.items()}
        pattern = "|".join(re.escape(s) for s in sorted(self.reserved, key=lambda x: (-len(x), x)))
        self._reserved_re = re.compile(pattern) if pattern else None
        self._word_cache: dict[str, list[str]] = {}

    def normalize(self, text: str) -> str:
        return normalize_text(text, self.normalization)

    def split_reserved(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        if self._reserved_re is None:
            return [("text", text)]
        out: list[tuple[str, str]] = []
        last = 0
        for m in self._reserved_re.finditer(text):
            if m.start() > last:
                out.append(("text", text[last:m.start()]))
            out.append(("reserved", m.group(0)))
            last = m.end()
        if last < len(text):
            out.append(("text", text[last:]))
        return out

    def pretokenize(self, segment: str) -> list[str]:
        if not segment:
            return []
        if self.pretokenization == "raw":
            return [segment]
        if self.pretokenization == "whitespace":
            return re.findall(r"\s+|\S+", segment)
        return re.findall(r"\w+|\s+|[^\w\s]+", segment)

    def _word_parts(self, word: str) -> tuple[str, ...]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return tuple(cached)
        parts = [self.b2u[b] for b in word.encode("utf-8")]
        changed = True
        while changed and len(parts) > 1:
            changed = False
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i + 1])
                r = self.merge_rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged_piece = a + b
            out: list[str] = []
            i = 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                    out.append(merged_piece)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            if len(out) != len(parts):
                parts = out
                changed = True
        result = tuple(parts)
        if len(self._word_cache) < 50000:
            self._word_cache[word] = list(result)
        return result

    def encode(self, text: Any) -> list[int]:
        if not isinstance(text, str):
            raise _err("invalid_request", "text must be a string", reason="invalid_request", field="text")
        normalized = self.normalize(text)
        ids: list[int] = []
        for kind, seg in self.split_reserved(normalized):
            if kind == "reserved":
                ids.append(self.special_ids[seg])
            else:
                for word in self.pretokenize(seg):
                    for piece in self._word_parts(word):
                        ids.append(self.vocab[piece])
        return ids

    def piece_bytes(self, piece: str) -> list[int]:
        if piece in self.reserved_set:
            return list(piece.encode("utf-8"))
        out: list[int] = []
        for ch in piece:
            b = self.u2b.get(ch)
            if b is not None:
                out.append(b)
            else:
                out.extend(ch.encode("utf-8"))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(bytes(buf).decode("utf-8", "replace"))
                buf.clear()

        for raw_id in ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError(f"token id must be an integer, got {raw_id!r}")
            if raw_id in self.special_by_id:
                flush()
                out.append(self.special_by_id[raw_id])
                continue
            piece = self.id_to_piece.get(int(raw_id))
            if piece is None:
                raise ValueError(f"token id {raw_id} is outside this vocabulary [0, {self.effective_vocab})")
            for ch in piece:
                b = self.u2b.get(ch)
                if b is not None:
                    buf.append(b)
                else:
                    buf.extend(ch.encode("utf-8"))
        flush()
        return "".join(out)

    def token_details(self, text: str) -> dict[str, Any]:
        normalized = self.normalize(text)
        tokens: list[dict[str, Any]] = []
        merge_start = _BYTE_BASE + len(self.reserved)
        for kind, seg in self.split_reserved(normalized):
            if kind == "reserved":
                tid = self.special_ids[seg]
                raw = list(seg.encode("utf-8"))
                tokens.append({
                    "id": tid, "piece": seg, "bytes": raw, "byte_len": len(raw),
                    "text": seg, "special": True, "merged": False,
                    "kind": "reserved",
                })
            else:
                for word in self.pretokenize(seg):
                    for piece in self._word_parts(word):
                        tid = self.vocab[piece]
                        raw = self.piece_bytes(piece)
                        tokens.append({
                            "id": tid, "piece": piece, "bytes": raw, "byte_len": len(raw),
                            "text": bytes(raw).decode("utf-8", "replace"),
                            "special": False, "merged": tid >= merge_start,
                            "kind": "merge" if tid >= merge_start else "byte",
                        })
        return {
            "normalized_text": normalized,
            "tokens": tokens,
            "ids": [t["id"] for t in tokens],
            "count": len(tokens),
        }


# ------------------------------------------------------------------ helpers
def _decode_piece_seq(codec: ByteBPECodec, seq: Sequence[str]) -> str:
    raw: list[int] = []
    for piece in seq:
        raw.extend(codec.piece_bytes(piece))
    return bytes(raw).decode("utf-8", "replace")


def _apply_pair_to_segments(seg_freq: Mapping[tuple[str, ...], int], a: str, b: str,
                            merged: str) -> dict[tuple[str, ...], int]:
    new: dict[tuple[str, ...], int] = {}
    for seq, freq in seg_freq.items():
        if len(seq) < 2:
            new[seq] = new.get(seq, 0) + freq
            continue
        out: list[str] = []
        i = 0
        changed = False
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                out.append(merged)
                i += 2
                changed = True
            else:
                out.append(seq[i])
                i += 1
        key = tuple(out) if changed else seq
        new[key] = new.get(key, 0) + freq
    return new


def _count_pairs(seg_freq: Mapping[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for seq, freq in seg_freq.items():
        for i in range(len(seq) - 1):
            counts[(seq[i], seq[i + 1])] += freq
    return counts


def _top_pairs(pair_counts: Mapping[tuple[str, str], int], limit: int = 12) -> list[dict[str, Any]]:
    items = sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:limit]
    return [{"pair": [a, b], "count": int(c)} for (a, b), c in items]


def _choose_next(codec: ByteBPECodec, pair_counts: Mapping[tuple[str, str], int],
                  vocab_target: int, min_frequency: int) -> tuple[dict[str, Any] | None, str | None, list[dict[str, Any]]]:
    if codec.effective_vocab >= vocab_target:
        return None, "target_reached", []
    eligible = sorted(
        ((pair, count) for pair, count in pair_counts.items() if count >= min_frequency),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
    )
    collisions: list[dict[str, Any]] = []
    reserved_collision = False
    for pair, count in eligible:
        a, b = pair
        merged = a + b
        if merged in codec.vocab:
            if merged in codec.reserved_set:
                reserved_collision = True
            collisions.append({"pair": [a, b], "merged": merged, "count": int(count),
                               "reason": "reserved_collision" if merged in codec.reserved_set else "piece_collision"})
            continue
        return {
            "pair": [a, b], "count": int(count), "merged": merged,
            "piece_id": int(codec.effective_vocab),
            "merges_remaining": int(max(0, vocab_target - codec.effective_vocab)),
        }, None, []
    if not pair_counts:
        return None, "exhausted_pairs", []
    if collisions:
        return None, ("reserved_collision" if reserved_collision else "piece_collision"), collisions
    return None, "min_frequency", []


def codec_fingerprint(codec: ByteBPECodec) -> str:
    return _merge_vocab_fingerprint({}, codec)


def _merge_vocab_fingerprint(config: Mapping[str, Any], codec: ByteBPECodec) -> str:
    payload = {
        "schema": VOCAB_TOKENIZER_SCHEMA,
        "version": VOCAB_VERSION,
        "normalization": codec.normalization,
        "pretokenization": codec.pretokenization,
        "reserved_symbols": list(codec.reserved),
        "special_ids": dict(codec.special_ids),
        "vocabulary": [[codec.id_to_piece[i], i] for i in range(codec.effective_vocab)],
        "merges": [[a, b] for a, b in codec.merges],
    }
    return _sha256_json(payload)


def tokenizer_structural_fingerprint(raw: Mapping[str, Any]) -> str:
    """Fingerprint for a standard tokenizer.json that carries no trained metadata."""
    model = raw.get("model") if isinstance(raw, Mapping) else None
    vocab = model.get("vocab") if isinstance(model, Mapping) else {}
    merges_raw = model.get("merges") if isinstance(model, Mapping) else []
    merges: list[list[str]] = []
    if isinstance(merges_raw, list):
        for m in merges_raw:
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2:
                    merges.append([parts[0], parts[1]])
            elif isinstance(m, (list, tuple)) and len(m) == 2:
                merges.append([str(m[0]), str(m[1])])
    added = []
    for item in raw.get("added_tokens", []) if isinstance(raw, Mapping) else []:
        if isinstance(item, Mapping) and isinstance(item.get("id"), int) and isinstance(item.get("content"), str):
            added.append({"id": int(item["id"]), "content": str(item["content"]),
                          "special": bool(item.get("special", False))})
    added.sort(key=lambda x: x["id"])
    vocab_pairs = sorted(
        (str(piece), int(tid)) for piece, tid in (vocab or {}).items()
        if isinstance(piece, str) and isinstance(tid, int) and not isinstance(tid, bool)
    )
    special_ids = {a["content"]: a["id"] for a in added if a["special"]}
    by_id: dict[int, str] = {tid: piece for piece, tid in vocab_pairs}
    for a in added:
        by_id.setdefault(a["id"], a["content"])
    payload = {
        "schema": "glassbox.v2.raw-tokenizer",
        "version": VOCAB_VERSION,
        "reserved_symbols": [a["content"] for a in added],
        "special_ids": special_ids,
        "vocabulary": [[by_id[i], i] for i in sorted(by_id.keys())],
        "merges": merges,
    }
    return _sha256_json(payload)


def _make_tokenizer_json(config: Mapping[str, Any], codec: ByteBPECodec, vocab_fingerprint: str) -> dict[str, Any]:
    model_vocab: dict[str, int] = {}
    for i in range(codec.effective_vocab):
        if i in codec.special_by_id:
            continue
        model_vocab[codec.id_to_piece[i]] = i
    added = [
        {
            "id": int(tid), "content": sym, "single_word": False, "lstrip": False,
            "rstrip": False, "normalized": False, "special": True,
        }
        for sym, tid in sorted(codec.special_ids.items(), key=lambda kv: kv[1])
    ]
    normalizer = None
    if codec.normalization == "nfc":
        normalizer = {"type": "NFC"}
    elif codec.normalization == "nfkc":
        normalizer = {"type": "NFKC"}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None,
            "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
            "vocab": model_vocab,
            "merges": [f"{a} {b}" for a, b in codec.merges],
        },
    }


def _byte_baseline_text(text: str, normalization: str) -> dict[str, Any]:
    normalized = normalize_text(text, normalization)
    raw = normalized.encode("utf-8")
    b2u = bytes_to_unicode()
    tokens = []
    for idx, b in enumerate(raw):
        piece = b2u[b]
        tokens.append({
            "id": b, "piece": piece, "bytes": [b], "byte_len": 1,
            "text": bytes([b]).decode("utf-8", "replace"),
            "special": False, "merged": False, "kind": "byte",
        })
    decoded = raw.decode("utf-8", "replace")
    return {
        "name": "byte_baseline",
        "normalized_text": normalized,
        "tokens": tokens,
        "ids": list(raw),
        "count": len(tokens),
        "bytes": len(raw),
        "bytes_per_token": 1.0 if raw else None,
        "decoded": decoded,
        "roundtrip_ok": decoded == normalized,
        "covers_all_bytes": True,
        "labels": {
            "source": "authoritative Python byte baseline: each UTF-8 byte is one token id 0..255",
            "note": "covers every possible byte value; individual UTF-8 continuation bytes render as replacement characters but the full sequence decodes exactly",
        },
    }


# ------------------------------------------------------------------ store
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for_root(root: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(root)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[root] = lock
        return lock


class VocabStore:
    """Owner-private durable vocabulary training runs and exports."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "vocab"
        self.runs_dir = self.root / "runs"
        self.exports_dir = self.root / "exports"
        try:
            key = str(self.workspace_dir.resolve())
        except Exception:
            key = str(self.workspace_dir)
        self._lock = _lock_for_root(key)

    def _check_root(self, *, create: bool) -> Path:
        for p in (self.root, self.runs_dir, self.exports_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "vocab storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                for d in (self.root, self.runs_dir, self.exports_dir):
                    d.mkdir(parents=True, exist_ok=True)
                    os.chmod(d, 0o700)
            except Exception as exc:
                raise _err("write_failed", f"could not create vocab storage: {type(exc).__name__}",
                           status=500, reason="vocab_store_failed")
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve() if self.root.exists() else (ws_r / "vocab")
        except Exception:
            raise _err("unsafe_path", "cannot resolve vocab storage", status=409, reason="unsafe_path")
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "vocab storage escaped the workspace directory", status=409, reason="unsafe_path")
        return self.root

    @staticmethod
    def _validate_run_id(run_id: Any) -> str:
        if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
            raise _err("invalid_request", "invalid vocab run id", reason="invalid_run_id")
        return run_id

    @staticmethod
    def _validate_export_id(export_id: Any) -> str:
        if not isinstance(export_id, str) or not EXPORT_ID_RE.match(export_id):
            raise _err("invalid_request", "invalid vocab export id", reason="invalid_export_id")
        return export_id

    def _run_dir(self, run_id: str) -> Path:
        run_id = self._validate_run_id(run_id)
        return self.runs_dir / run_id

    def _export_dir(self, export_id: str) -> Path:
        export_id = self._validate_export_id(export_id)
        return self.exports_dir / export_id

    def _new_run_id(self) -> str:
        while True:
            rid = f"voc-{os.urandom(6).hex()}"
            if not (self.runs_dir / rid).exists() and not (self.runs_dir / rid).is_symlink():
                return rid

    def _new_export_id(self) -> str:
        while True:
            eid = f"vx-{os.urandom(6).hex()}"
            if not (self.exports_dir / eid).exists() and not (self.exports_dir / eid).is_symlink():
                return eid

    def _load_run(self, run_id: str) -> dict[str, Any]:
        self._check_root(create=False)
        d = self._run_dir(run_id)
        if d.is_symlink() or not d.is_dir():
            raise _err("not_found", "vocab run was not found in this workspace", status=404, reason="unknown_run",
                       run_id=run_id)
        p = d / "state.json"
        if p.is_symlink() or not p.is_file():
            raise _err("not_found", "vocab run state is missing", status=404, reason="unknown_run", run_id=run_id)
        try:
            if p.stat().st_size > _MAX_MERGE_STORE_BYTES:
                raise _err("corrupt_run", "vocab run state exceeds the stored size budget", status=409,
                           reason="corrupt_run")
            state = json.loads(p.read_text(encoding="utf-8"),
                               parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except VocabError:
            raise
        except Exception:
            raise _err("corrupt_run", "vocab run state is not valid JSON", status=409, reason="corrupt_run")
        if (not isinstance(state, dict) or state.get("schema") != VOCAB_RUN_SCHEMA
                or int(state.get("version", 0) or 0) != VOCAB_VERSION
                or state.get("run_id") != run_id
                or not isinstance(state.get("config"), Mapping)
                or not isinstance(state.get("binding"), Mapping)
                or not isinstance(state.get("base_segments"), list)
                or not isinstance(state.get("merges"), list)):
            raise _err("corrupt_run", "vocab run state failed schema validation", status=409, reason="corrupt_run")
        return state

    def _save_run(self, state: dict[str, Any]) -> None:
        self._check_root(create=True)
        run_id = self._validate_run_id(state.get("run_id"))
        d = self._run_dir(run_id)
        if d.is_symlink():
            raise _err("unsafe_path", "vocab run directory must not be a symlink", status=409, reason="unsafe_path")
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except Exception:
            pass
        state["updated_at"] = _now()
        raw = json.dumps(state, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > _MAX_MERGE_STORE_BYTES:
            raise _err("oversized", "vocab run state exceeds the stored size budget", status=413,
                       reason="run_state_too_large")
        WSMOD._atomic_write(d / "state.json", raw, mode=0o600)

    def _load_export(self, export_id: str) -> dict[str, Any]:
        self._check_root(create=False)
        d = self._export_dir(export_id)
        if d.is_symlink() or not d.is_dir():
            raise _err("not_found", "vocab export was not found in this workspace", status=404,
                       reason="unknown_export", export_id=export_id)
        p = d / "export.json"
        if p.is_symlink() or not p.is_file():
            raise _err("not_found", "vocab export file is missing", status=404, reason="unknown_export",
                       export_id=export_id)
        try:
            obj = json.loads(p.read_text(encoding="utf-8"),
                             parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception:
            raise _err("corrupt_export", "vocab export is not valid JSON", status=409, reason="corrupt_export")
        if (not isinstance(obj, dict) or obj.get("schema") != VOCAB_EXPORT_SCHEMA
                or int(obj.get("version", 0) or 0) != VOCAB_VERSION
                or obj.get("export_id") != export_id):
            raise _err("corrupt_export", "vocab export failed schema validation", status=409, reason="corrupt_export")
        return obj

    def _save_export(self, export_id: str, export: dict[str, Any], tokenizer_json: dict[str, Any]) -> None:
        self._check_root(create=True)
        d = self._export_dir(export_id)
        if d.is_symlink():
            raise _err("unsafe_path", "vocab export directory must not be a symlink", status=409, reason="unsafe_path")
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except Exception:
            pass
        exp_bytes = json.dumps(export, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2).encode("utf-8")
        tok_bytes = json.dumps(tokenizer_json, ensure_ascii=True, allow_nan=False, sort_keys=True,
                               separators=(",", ":")).encode("utf-8")
        WSMOD._atomic_write(d / "export.json", exp_bytes, mode=0o600)
        WSMOD._atomic_write(d / "tokenizer.json", tok_bytes, mode=0o600)

    # ------------------------------------------------------ derived training
    def _derived(self, state: Mapping[str, Any]) -> tuple[ByteBPECodec, dict[tuple[str, ...], int], Counter[tuple[str, str]]]:
        config = validate_config(state.get("config"))
        codec = ByteBPECodec(config, [m["pair"] for m in state.get("merges", [])])
        b2u = bytes_to_unicode()
        seg_freq: dict[tuple[str, ...], int] = {}
        for item in state.get("base_segments", []):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise _err("corrupt_run", "base segments are malformed", status=409, reason="corrupt_run")
            text, count = str(item[0]), int(item[1])
            seq = tuple(b2u[b] for b in text.encode("utf-8"))
            if not seq or count <= 0:
                continue
            seg_freq[seq] = seg_freq.get(seq, 0) + count
        for m in state.get("merges", []):
            a, b = (str(m["pair"][0]), str(m["pair"][1]))
            seg_freq = _apply_pair_to_segments(seg_freq, a, b, str(m["merged"]))
        return codec, seg_freq, _count_pairs(seg_freq)

    def _variant_dir(self, runs: list[dict[str, Any]], exports: list[dict[str, Any]]) -> dict[str, Any]:
        return {"runs": runs, "exports": exports}

    def _public_export_meta(self, export: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "export_id": export.get("export_id"),
            "run_id": export.get("run_id"),
            "run_revision": export.get("run_revision"),
            "created_at": export.get("created_at"),
            "fingerprint": export.get("fingerprint"),
            "export_fingerprint": export.get("export_fingerprint"),
            "effective_vocab": export.get("effective_vocab"),
            "merge_count": export.get("merge_count"),
            "special_ids": copy.deepcopy(export.get("special_ids")),
            "reserved_symbols": copy.deepcopy(export.get("reserved_symbols")),
            "config": copy.deepcopy(export.get("config")),
            "binding": copy.deepcopy(export.get("binding")),
        }

    # -------------------------------------------------------------- metrics
    def _compute_view(self, state: dict[str, Any], corpus_store: CORPUSMOD.CorpusStore | None,
                      last_merge_detail: Mapping[str, Any] | None = None) -> dict[str, Any]:
        config = validate_config(state.get("config"))
        codec, seg_freq, pair_counts = self._derived(state)
        binding = dict(state.get("binding") or {})
        vocab_target = int(config["vocab_target"])
        next_merge, stop_reason, collisions = _choose_next(codec, pair_counts, vocab_target,
                                                           int(config["min_frequency"]))
        reserved_counts = {str(k): int(v) for k, v in (state.get("reserved_counts") or {}).items() if int(v) > 0}
        train_tokens = sum(len(seq) * freq for seq, freq in seg_freq.items()) + sum(reserved_counts.values())
        train_bytes = int(binding.get("train_normalized_bytes") or 0)
        merge_start = _BYTE_BASE + len(codec.reserved)
        token_counts: Counter[int] = Counter()
        for seq, freq in seg_freq.items():
            for piece in seq:
                token_counts[codec.vocab[piece]] += freq
        for sym, count in reserved_counts.items():
            tid = codec.special_ids.get(sym)
            if tid is not None:
                token_counts[tid] += count
        merged_tokens = sum(c for tid, c in token_counts.items() if tid >= merge_start)
        special_tokens = sum(c for tid, c in token_counts.items() if tid in codec.special_by_id)

        # Held-out rows: strictly read-only evaluation through the corpus store.
        held_out: dict[str, Any]
        if corpus_store is None:
            held_out = {"available": False, "reason": "corpus_store_unavailable",
                        "label": "held-out coverage unavailable without the corpus store"}
        else:
            try:
                ev = corpus_store.evaluation_rows(
                    str(binding.get("dataset_id")), {"expected_revision": binding.get("dataset_revision")},
                )
                if ev.get("dataset_fingerprint") != binding.get("dataset_fingerprint"):
                    held_out = {"available": False, "reason": "dataset_binding_stale",
                                "label": "held-out coverage unavailable because the dataset fingerprint changed"}
                else:
                    ev_rows = ev.get("rows") or []
                    h_tokens = 0
                    h_bytes = 0
                    h_merge = 0
                    h_special = 0
                    h_seen = 0
                    train_id_set = set(token_counts.keys())
                    token_sample: list[dict[str, Any]] = []
                    for row in ev_rows:
                        text = str(row.get("text", ""))
                        norm = codec.normalize(text)
                        raw_b = norm.encode("utf-8")
                        ids = codec.encode(text)
                        h_bytes += len(raw_b)
                        h_tokens += len(ids)
                        for tid in ids:
                            if tid >= merge_start:
                                h_merge += 1
                            if tid in codec.special_by_id:
                                h_special += 1
                            if tid in train_id_set:
                                h_seen += 1
                        if len(token_sample) < 16:
                            token_sample.append({
                                "row_id": row.get("row_id"), "split": row.get("split"),
                                "bytes": len(raw_b), "tokens": len(ids),
                                "bytes_per_token": round(len(raw_b) / len(ids), 6) if ids else None,
                            })
                    held_out = {
                        "available": True,
                        "row_count": len(ev_rows),
                        "split_counts": copy.deepcopy(ev.get("split_counts") or {}),
                        "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
                        "dataset_fingerprint": ev.get("dataset_fingerprint"),
                        "bytes": h_bytes,
                        "tokens": h_tokens,
                        "bytes_per_token": round(h_bytes / h_tokens, 6) if h_tokens else None,
                        "token_savings_vs_byte_baseline": round(1.0 - (h_tokens / h_bytes), 6) if h_bytes else None,
                        "merge_token_fraction": round(h_merge / h_tokens, 6) if h_tokens else None,
                        "special_token_fraction": round(h_special / h_tokens, 6) if h_tokens else None,
                        "seen_in_train_token_coverage": round(h_seen / h_tokens, 6) if h_tokens else None,
                        "row_sample": token_sample,
                        "labels": {
                            "coverage": "seen_in_train_token_coverage is the fraction of held-out token occurrences whose token id also occurs when encoding the train rows",
                            "exclusion": "held-out validation/test rows are evaluated for coverage/compression only and never contribute to pair counts, merges or vocabulary",
                            "rows": "row_sample is a derived per-row summary; row text is not returned",
                        },
                    }
            except CORPUSMOD.CorpusError as exc:
                held_out = {"available": False, "reason": exc.code,
                            "error_reason": exc.details.get("reason"),
                            "label": "held-out coverage unavailable because the corpus split binding is stale or missing"}

        paused = bool(state.get("paused"))
        status = "paused" if paused and stop_reason is None else (stop_reason or "active")
        merges_out = copy.deepcopy(state.get("merges") or [])
        merges_truncated = False
        if len(merges_out) > 2000:
            merges_truncated = True
            merges_out = merges_out[-2000:]
        last_detail = copy.deepcopy(dict(last_merge_detail)) if last_merge_detail else (copy.deepcopy(merges_out[-1]) if merges_out else None)
        return {
            "schema": VOCAB_SCHEMA,
            "version": VOCAB_VERSION,
            "run_id": state.get("run_id"),
            "revision": int(state.get("revision", 0)),
            "created_at": state.get("created_at"),
            "updated_at": state.get("updated_at"),
            "paused": paused,
            "status": status,
            "stop_reason": stop_reason,
            "can_step": (not paused) and stop_reason is None,
            "can_undo": bool(state.get("merges")),
            "config": config,
            "binding": copy.deepcopy(binding),
            "base_size": _BYTE_BASE + len(codec.reserved),
            "vocab_size": codec.effective_vocab,
            "vocab_target": vocab_target,
            "merge_count": len(codec.merges),
            "merges_remaining": max(0, vocab_target - codec.effective_vocab),
            "special_ids": dict(codec.special_ids),
            "reserved_symbols": list(codec.reserved),
            "next_merge": next_merge,
            "blocked_collisions": collisions[:8],
            "pair_counts_top": _top_pairs(pair_counts, 12),
            "pair_count_distinct": len(pair_counts),
            "pair_count_total": int(sum(pair_counts.values())),
            "compression": {
                "train_tokens": int(train_tokens),
                "train_bytes": int(train_bytes),
                "bytes_per_token": round(train_bytes / train_tokens, 6) if train_tokens else None,
                "token_savings_vs_byte_baseline": round(1.0 - (train_tokens / train_bytes), 6) if train_bytes else None,
                "byte_baseline_tokens": int(train_bytes),
                "merges_applied": len(codec.merges),
                "merge_token_fraction": round(merged_tokens / train_tokens, 6) if train_tokens else None,
                "special_token_fraction": round(special_tokens / train_tokens, 6) if train_tokens else None,
                "labels": {
                    "source": "authoritative Python counts over the stored train-row segmentation for this run",
                    "bytes": "normalized UTF-8 bytes of the explicit train rows; byte baseline uses one token per byte",
                },
            },
            "held_out": held_out,
            "merges": merges_out,
            "merges_truncated": merges_truncated,
            "last_merge": last_detail,
            "labels": {
                "fit": "fitted exclusively on CorpusStore.train_rows for the bound dataset revision; validation/test rows never fit pair counts or merges",
                "baseline": "byte baseline tokenizes every UTF-8 byte as id 0..255",
                "deterministic": "step results are deterministic: highest pair count wins; ties choose the lexicographically smallest (left, right) pair; id order is 256 bytes, reserved symbols in configured order, then merge rank",
                "reserved": "reserved symbols are matched literally before pre-tokenization and never participate in merges; colliding merge candidates are skipped explicitly",
                "derived": "pair counts, compression and held-out coverage are computed in Python and bound to this run revision and dataset fingerprints",
                "held_out": "held-out coverage is evaluation-only and labelled separately from train fit statistics",
            },
        }

    # -------------------------------------------------------------- API ops
    def state(self, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        with self._lock:
            runs_meta: list[dict[str, Any]] = []
            exports_meta: list[dict[str, Any]] = []
            if self.root.exists() and not self.root.is_symlink():
                self._check_root(create=False)
                if self.runs_dir.is_dir():
                    for child in sorted(self.runs_dir.iterdir(), key=lambda p: p.name):
                        if child.is_symlink() or not child.is_dir() or not RUN_ID_RE.match(child.name):
                            continue
                        try:
                            st = self._load_run(child.name)
                        except VocabError:
                            continue
                        runs_meta.append({
                            "run_id": st["run_id"], "revision": int(st.get("revision", 0)),
                            "paused": bool(st.get("paused")), "merge_count": len(st.get("merges", [])),
                            "config": copy.deepcopy(st.get("config")),
                            "binding": copy.deepcopy(st.get("binding")),
                            "created_at": st.get("created_at"), "updated_at": st.get("updated_at"),
                        })
                if self.exports_dir.is_dir():
                    for child in sorted(self.exports_dir.iterdir(), key=lambda p: p.name):
                        if child.is_symlink() or not child.is_dir() or not EXPORT_ID_RE.match(child.name):
                            continue
                        try:
                            exp = self._load_export(child.name)
                        except VocabError:
                            continue
                        exports_meta.append(self._public_export_meta(exp))
            runs_meta.sort(key=lambda r: (float(r.get("created_at") or 0), str(r.get("run_id"))), reverse=True)
            exports_meta.sort(key=lambda e: (float(e.get("created_at") or 0), str(e.get("export_id"))), reverse=True)
            return {
                "ok": True,
                "schema": VOCAB_SCHEMA,
                "version": VOCAB_VERSION,
                "runs": runs_meta,
                "exports": exports_meta,
                "available_config": {
                    "normalizations": [{"value": k, "label": v} for k, v in NORMALIZATIONS.items()],
                    "pretokenizations": [{"value": k, "label": v} for k, v in PRETOKENIZATIONS.items()],
                    "tie_breaks": [{"value": "lexicographic",
                                    "label": "highest pair count, then lexicographically smallest (left, right)"}],
                    "defaults": copy.deepcopy(DEFAULT_CONFIG),
                    "base_byte_tokens": _BYTE_BASE,
                    "weights_policies": list(WEIGHTS_POLICIES),
                },
                "labels": {
                    "fit": "vocab runs fit only explicit CorpusStore.train_rows; held-out validation/test rows are evaluation-only",
                    "baseline": "every run can be compared with the byte baseline tokenizer on custom text",
                },
            }

    def create_run(self, corpus_store: CORPUSMOD.CorpusStore, body: Any) -> dict[str, Any]:
        body = _check_body(body, {"dataset_id", "expected_revision", "config"}, required={"dataset_id"})
        dataset_id = body.get("dataset_id")
        if not isinstance(dataset_id, str) or not CORPUSMOD.DATASET_ID_RE.match(dataset_id):
            raise _err("invalid_request", "dataset_id must be a valid corpus dataset id", reason="invalid_dataset_id",
                       field="dataset_id")
        expected = body.get("expected_revision")
        train_body: dict[str, Any] = {}
        if expected is not None:
            if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
                raise _err("invalid_request", "expected_revision must be a non-negative integer",
                           reason="invalid_request", field="expected_revision")
            train_body["expected_revision"] = int(expected)
        config = validate_config(body.get("config"))
        with self._lock:
            # Authoritative fitting rows only.
            train = corpus_store.train_rows(dataset_id, train_body)
            rows = train.get("rows") or []
            reserved = list(config["reserved_symbols"])
            reserved_set = set(reserved)
            pattern = "|".join(re.escape(s) for s in sorted(reserved, key=lambda x: (-len(x), x)))
            reserved_re = re.compile(pattern) if pattern else None
            merged_counts: dict[str, int] = {}
            reserved_counts: Counter[str] = Counter()
            norm_bytes = 0
            for row in rows:
                text = str(row.get("text", ""))
                norm = normalize_text(text, config["normalization"])
                norm_bytes += len(norm.encode("utf-8"))
                if reserved_re is None:
                    chunks = [("text", norm)] if norm else []
                else:
                    chunks = []
                    last = 0
                    for m in reserved_re.finditer(norm):
                        if m.start() > last:
                            chunks.append(("text", norm[last:m.start()]))
                        chunks.append(("reserved", m.group(0)))
                        last = m.end()
                    if last < len(norm):
                        chunks.append(("text", norm[last:]))
                for kind, seg in chunks:
                    if kind == "reserved":
                        if seg in reserved_set:
                            reserved_counts[seg] += 1
                    else:
                        if config["pretokenization"] == "raw":
                            words = [seg] if seg else []
                        elif config["pretokenization"] == "whitespace":
                            words = re.findall(r"\s+|\S+", seg)
                        else:
                            words = re.findall(r"\w+|\s+|[^\w\s]+", seg)
                        for w in words:
                            if w:
                                merged_counts[w] = merged_counts.get(w, 0) + 1
            base_segments = [[w, c] for w, c in sorted(merged_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
            if sum(len(w.encode("utf-8")) for w, _ in merged_counts.items()) > _MAX_SEGMENT_STORE_CHARS:
                raise _err("oversized", "pre-tokenized training segments exceed the run storage budget",
                           status=413, reason="segment_store_too_large")
            binding = {
                "dataset_id": dataset_id,
                "dataset_revision": int(train["dataset_revision"]),
                "dataset_fingerprint": train["dataset_fingerprint"],
                "rows_fingerprint": train["rows_fingerprint"],
                "train_rows_fingerprint": train["train_rows_fingerprint"],
                "train_row_count": int(train["count"]),
                "train_total_weight": float(train.get("total_weight") or 0.0),
                "train_normalized_bytes": int(norm_bytes),
                "fitted_on": "CorpusStore.train_rows",
                "held_out_policy": "validation/test rows never contribute to fitting",
            }
            run_id = self._new_run_id()
            state = {
                "schema": VOCAB_RUN_SCHEMA,
                "version": VOCAB_VERSION,
                "run_id": run_id,
                "created_at": _now(),
                "updated_at": _now(),
                "revision": 0,
                "paused": False,
                "config": config,
                "binding": binding,
                "base_segments": base_segments,
                "reserved_counts": {k: int(v) for k, v in reserved_counts.items()},
                "merges": [],
            }
            self._save_run(state)
            view = self._compute_view(state, corpus_store)
            return {
                "ok": True,
                "schema": VOCAB_SCHEMA,
                "version": VOCAB_VERSION,
                "created": True,
                "run": view,
                "labels": {
                    "fit": "created deterministically from the explicit train rows returned by CorpusStore.train_rows",
                    "reserved_collisions": "reserved symbols were excluded from fitting and checked against base byte pieces",
                },
            }

    def get_run(self, run_id: str, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        with self._lock:
            state = self._load_run(run_id)
            return {"ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION,
                    "run": self._compute_view(state, corpus_store)}

    def _step_once(self, state: dict[str, Any], corpus_store: CORPUSMOD.CorpusStore) -> dict[str, Any] | None:
        config = validate_config(state.get("config"))
        codec, seg_freq, pair_counts = self._derived(state)
        winner, reason, _collisions = _choose_next(codec, pair_counts, int(config["vocab_target"]),
                                                   int(config["min_frequency"]))
        if winner is None:
            return None
        a, b = winner["pair"]
        merged = winner["merged"]
        reserved_counts = state.get("reserved_counts") or {}
        before_tokens = sum(len(seq) * freq for seq, freq in seg_freq.items()) + sum(int(v) for v in reserved_counts.values())
        examples: list[dict[str, Any]] = []
        for seq, freq in seg_freq.items():
            if len(examples) >= 4:
                break
            if len(seq) < 2:
                continue
            if not any(seq[i] == a and seq[i + 1] == b for i in range(len(seq) - 1)):
                continue
            new_seq = _apply_pair_to_segments({seq: 1}, a, b, merged)
            after_seq = next(iter(new_seq.keys()))
            examples.append({
                "text": _decode_piece_seq(codec, seq)[:160],
                "frequency": int(freq),
                "before_tokens": list(seq[:24]),
                "after_tokens": list(after_seq[:24]),
                "before_count": len(seq),
                "after_count": len(after_seq),
            })
        before_counts = dict(pair_counts)
        new_seg_freq = _apply_pair_to_segments(seg_freq, a, b, merged)
        after_counts = dict(_count_pairs(new_seg_freq))
        before_tokens_map = _top_pairs(before_counts, 6)
        after_tokens_map = _top_pairs(after_counts, 6)
        changed = set(before_counts.keys()) | set(after_counts.keys())
        inc: list[dict[str, Any]] = []
        dec: list[dict[str, Any]] = []
        for pair in changed:
            before = int(before_counts.get(pair, 0))
            after = int(after_counts.get(pair, 0))
            if after > before:
                inc.append({"pair": [pair[0], pair[1]], "before": before, "after": after, "delta": after - before})
            elif before > after:
                dec.append({"pair": [pair[0], pair[1]], "before": before, "after": after, "delta": after - before})
        inc.sort(key=lambda x: (-x["delta"], x["pair"][0], x["pair"][1]))
        dec.sort(key=lambda x: (x["delta"], x["pair"][0], x["pair"][1]))
        after_total_seg = sum(len(seq) * freq for seq, freq in new_seg_freq.items())
        after_tokens = after_total_seg + sum(int(v) for v in reserved_counts.values())
        detail = {
            "rank": len(state["merges"]),
            "pair": [a, b],
            "merged": merged,
            "piece_id": int(winner["piece_id"]),
            "count": int(winner["count"]),
            "pair_counts_before_top": before_tokens_map,
            "pair_counts_after_top": after_tokens_map,
            "frequency_changes": {"increased": inc[:8], "decreased": dec[:8]},
            "examples": examples,
            "before_tokens": int(before_tokens),
            "after_tokens": int(after_tokens),
            "tokens_removed": int(before_tokens - after_tokens),
        }
        state["merges"].append(detail)
        return detail

    def step_run(self, run_id: str, body: Any, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body if body is not None else {}, {"steps", "expected_revision"})
        steps = body.get("steps", 1)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 64:
            raise _err("invalid_request", "steps must be an integer in [1, 64]", reason="invalid_request",
                       field="steps")
        with self._lock:
            state = self._load_run(run_id)
            if "expected_revision" in body and body["expected_revision"] is not None:
                exp = body["expected_revision"]
                if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
                    raise _err("invalid_request", "expected_revision must be a non-negative integer",
                               reason="invalid_request", field="expected_revision")
                if exp != int(state.get("revision", 0)):
                    raise _err("stale", f"expected run revision {exp} does not match current revision {int(state.get('revision', 0))}",
                               status=409, reason="run_revision_changed", current_revision=int(state.get("revision", 0)),
                               expected_revision=exp)
            if state.get("paused"):
                raise _err("paused", "vocab run is paused; resume before stepping", status=409, reason="paused")
            applied: list[dict[str, Any]] = []
            for _ in range(steps):
                detail = self._step_once(state, corpus_store)
                if detail is None:
                    break
                applied.append(detail)
            if applied:
                state["revision"] = int(state.get("revision", 0)) + 1
                self._save_run(state)
            view = self._compute_view(state, corpus_store or CORPUSMOD.CorpusStore(self.workspace_dir),
                                      last_merge_detail=applied[-1] if applied else None)
            return {
                "ok": True,
                "schema": VOCAB_SCHEMA,
                "version": VOCAB_VERSION,
                "steps_requested": int(steps),
                "applied": applied,
                "applied_count": len(applied),
                "merge": applied[-1] if applied else None,
                "stopped_reason": view.get("stop_reason"),
                "run": view,
            }

    def pause_run(self, run_id: str, body: Any = None, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body if body is not None else {}, {"expected_revision"})
        with self._lock:
            state = self._load_run(run_id)
            self._check_expected(state, body)
            if not state.get("paused"):
                state["paused"] = True
                state["revision"] = int(state.get("revision", 0)) + 1
                self._save_run(state)
            view = self._compute_view(state, corpus_store or CORPUSMOD.CorpusStore(self.workspace_dir))
            return {"ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION,
                    "paused": True, "changed": True, "run": view}

    def resume_run(self, run_id: str, body: Any = None, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body if body is not None else {}, {"expected_revision"})
        with self._lock:
            state = self._load_run(run_id)
            self._check_expected(state, body)
            if state.get("paused"):
                state["paused"] = False
                state["revision"] = int(state.get("revision", 0)) + 1
                self._save_run(state)
            view = self._compute_view(state, corpus_store or CORPUSMOD.CorpusStore(self.workspace_dir))
            return {"ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION,
                    "paused": False, "changed": True, "run": view}

    @staticmethod
    def _check_expected(state: Mapping[str, Any], body: Mapping[str, Any]) -> None:
        if "expected_revision" in body and body["expected_revision"] is not None:
            exp = body["expected_revision"]
            if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
                raise _err("invalid_request", "expected_revision must be a non-negative integer",
                           reason="invalid_request", field="expected_revision")
            if exp != int(state.get("revision", 0)):
                raise _err("stale", f"expected run revision {exp} does not match current revision {int(state.get('revision', 0))}",
                           status=409, reason="run_revision_changed", current_revision=int(state.get("revision", 0)),
                           expected_revision=exp)

    def undo_run(self, run_id: str, body: Any = None, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body if body is not None else {}, {"steps", "expected_revision"})
        steps = body.get("steps", 1)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 64:
            raise _err("invalid_request", "steps must be an integer in [1, 64]", reason="invalid_request",
                       field="steps")
        with self._lock:
            state = self._load_run(run_id)
            self._check_expected(state, body)
            if not state.get("merges"):
                raise _err("nothing_to_undo", "this vocab run has no merges to undo", status=409,
                           reason="nothing_to_undo")
            undone: list[dict[str, Any]] = []
            for _ in range(steps):
                if not state.get("merges"):
                    break
                undone.append(state["merges"].pop())
            state["revision"] = int(state.get("revision", 0)) + 1
            self._save_run(state)
            view = self._compute_view(state, corpus_store or CORPUSMOD.CorpusStore(self.workspace_dir))
            return {
                "ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION,
                "undone_count": len(undone), "undone": undone, "run": view,
            }

    def compare_run(self, run_id: str, body: Any, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body, {"text", "expected_revision"}, required={"text"})
        text = body.get("text")
        if not isinstance(text, str):
            raise _err("invalid_request", "text must be a string", reason="invalid_request", field="text")
        if len(text) > _MAX_TEXT_CHARS:
            raise _err("invalid_request", f"text must be <= {_MAX_TEXT_CHARS} characters", reason="invalid_request",
                       field="text", maximum=_MAX_TEXT_CHARS)
        with self._lock:
            state = self._load_run(run_id)
            self._check_expected(state, body)
            config = validate_config(state.get("config"))
            codec = ByteBPECodec(config, [m["pair"] for m in state.get("merges", [])])
            baseline = _byte_baseline_text(text, config["normalization"])
            detail = codec.token_details(text)
            normalized = detail["normalized_text"]
            ids = detail["ids"]
            decoded = codec.decode(ids)
            b_tokens = len(ids)
            b_bytes = len(normalized.encode("utf-8"))
            merged_count = sum(1 for t in detail["tokens"] if t["merged"])
            special_count = sum(1 for t in detail["tokens"] if t["special"])
            tokens_full = detail["tokens"]
            truncated = False
            tokens_out = tokens_full
            if len(tokens_out) > 2000:
                tokens_out = tokens_out[:2000]
                truncated = True
            base_tokens = baseline["tokens"]
            base_truncated = False
            if len(base_tokens) > 2000:
                base_tokens = base_tokens[:2000]
                base_truncated = True
            return {
                "ok": True,
                "schema": VOCAB_SCHEMA,
                "version": VOCAB_VERSION,
                "run_id": state["run_id"],
                "run_revision": int(state.get("revision", 0)),
                "vocab_size": codec.effective_vocab,
                "merge_count": len(codec.merges),
                "config": config,
                "input_chars": len(text),
                "input_bytes": len(text.encode("utf-8")),
                "normalized_bytes": b_bytes,
                "normalization_changed_text": normalized != text,
                "baseline": {
                    "name": "byte_baseline",
                    "count": baseline["count"],
                    "bytes": baseline["bytes"],
                    "bytes_per_token": baseline["bytes_per_token"],
                    "tokens": base_tokens,
                    "truncated": base_truncated,
                    "decoded": baseline["decoded"],
                    "roundtrip_ok": baseline["roundtrip_ok"],
                },
                "bpe": {
                    "name": "trained_byte_bpe",
                    "count": b_tokens,
                    "bytes": b_bytes,
                    "bytes_per_token": round(b_bytes / b_tokens, 6) if b_tokens else None,
                    "token_savings_vs_byte_baseline": round(1.0 - (b_tokens / baseline["count"]), 6) if baseline["count"] else None,
                    "merged_token_count": merged_count,
                    "special_token_count": special_count,
                    "tokens": tokens_out,
                    "truncated": truncated,
                    "ids": ids,
                    "decoded": decoded,
                    "roundtrip_ok": decoded == normalized,
                },
                "labels": {
                    "authoritative": "both tokenizations and decoding are calculated in Python using the run's saved config and merge order",
                    "normalization": f"input is normalized with {config['normalization']} before tokenization; roundtrip_ok compares against the normalized text",
                    "baseline": "byte baseline uses one token per UTF-8 byte of normalized text",
                },
            }

    def export_run(self, run_id: str, body: Any = None, corpus_store: CORPUSMOD.CorpusStore | None = None) -> dict[str, Any]:
        body = _check_body(body if body is not None else {}, {"expected_revision"})
        with self._lock:
            state = self._load_run(run_id)
            self._check_expected(state, body)
            config = validate_config(state.get("config"))
            codec = ByteBPECodec(config, [m["pair"] for m in state.get("merges", [])])
            vocab_fingerprint = _merge_vocab_fingerprint(config, codec)
            tokenizer_json = _make_tokenizer_json(config, codec, vocab_fingerprint)
            binding = copy.deepcopy(state.get("binding") or {})
            export_id = self._new_export_id()
            created_at = _now()
            vocabulary = {codec.id_to_piece[i]: i for i in range(codec.effective_vocab)}
            decoder_map: dict[str, Any] = {}
            for i in range(codec.effective_vocab):
                piece = codec.id_to_piece[i]
                if i in codec.special_by_id:
                    decoder_map[piece] = {"id": i, "kind": "reserved", "special": True,
                                          "text": codec.special_by_id[i],
                                          "bytes": list(codec.special_by_id[i].encode("utf-8"))}
                else:
                    decoder_map[piece] = {"id": i, "kind": "byte" if i < _BYTE_BASE else "merge",
                                          "special": False, "bytes": codec.piece_bytes(piece)}
            merge_records = [
                {"rank": int(m.get("rank", idx)), "pair": [str(m["pair"][0]), str(m["pair"][1])],
                 "merged": str(m["merged"]), "id": int(m.get("piece_id", m.get("id"))),
                 "count_at_merge": int(m.get("count", 0))}
                for idx, m in enumerate(state.get("merges", []))
            ]
            export_fingerprint_payload = {
                "vocab_fingerprint": vocab_fingerprint,
                "run_id": state["run_id"],
                "run_revision": int(state.get("revision", 0)),
                "binding": binding,
            }
            export_fingerprint = _sha256_json(export_fingerprint_payload)
            export = {
                "ok": True,
                "schema": VOCAB_EXPORT_SCHEMA,
                "version": VOCAB_VERSION,
                "export_id": export_id,
                "created_at": created_at,
                "run_id": state["run_id"],
                "run_revision": int(state.get("revision", 0)),
                "fingerprint": vocab_fingerprint,
                "export_fingerprint": export_fingerprint,
                "effective_vocab": codec.effective_vocab,
                "base_size": _BYTE_BASE + len(codec.reserved),
                "vocab_target": int(config["vocab_target"]),
                "merge_count": len(codec.merges),
                "merge_order": [[a, b] for a, b in codec.merges],
                "merges": [f"{a} {b}" for a, b in codec.merges],
                "merge_records": merge_records,
                "vocabulary": vocabulary,
                "decoder": {
                    "type": "byte_level_bpe",
                    "byte_to_unicode": {str(k): v for k, v in codec.b2u.items()},
                    "unicode_to_byte": {k: int(v) for k, v in codec.u2b.items()},
                    "pieces": decoder_map,
                    "special_ids": dict(codec.special_ids),
                    "labels": {
                        "bytes": "base and merge pieces decode to their original UTF-8 bytes; reserved symbols decode literally as their content",
                        "special": "special IDs are reserved literals matched before pre-tokenization and never merged",
                    },
                },
                "special_ids": dict(codec.special_ids),
                "reserved_symbols": list(codec.reserved),
                "config": config,
                "binding": binding,
                "tokenizer_json": tokenizer_json,
                "labels": {
                    "fit": "tokenizer content was fitted only on CorpusStore.train_rows for the bound dataset fingerprints",
                    "fingerprint": "fingerprint is a stable sha256 over config, reserved symbols, special IDs, full vocabulary and merge order; same tokenizer content reproduces it",
                    "export_fingerprint": "export_fingerprint additionally binds the run id/revision and train dataset/row fingerprints",
                    "decoder": "decoder maps every vocabulary piece back to bytes or literal reserved content",
                },
            }
            self._save_export(export_id, export, tokenizer_json)
            return {
                "ok": True,
                "schema": VOCAB_SCHEMA,
                "version": VOCAB_VERSION,
                "export": {k: v for k, v in export.items() if k != "tokenizer_json"},
                "tokenizer_json": tokenizer_json,
                "stored": True,
                "labels": copy.deepcopy(export["labels"]),
            }

    def list_exports(self) -> dict[str, Any]:
        with self._lock:
            out: list[dict[str, Any]] = []
            if self.exports_dir.is_dir() and not self.exports_dir.is_symlink():
                for child in sorted(self.exports_dir.iterdir(), key=lambda p: p.name):
                    if child.is_symlink() or not child.is_dir() or not EXPORT_ID_RE.match(child.name):
                        continue
                    try:
                        exp = self._load_export(child.name)
                    except VocabError:
                        continue
                    out.append(self._public_export_meta(exp))
            out.sort(key=lambda e: (float(e.get("created_at") or 0), str(e.get("export_id"))), reverse=True)
            return {"ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION, "exports": out}

    def get_export(self, export_id: str) -> dict[str, Any]:
        with self._lock:
            exp = self._load_export(export_id)
            return {"ok": True, "schema": VOCAB_SCHEMA, "version": VOCAB_VERSION,
                    "export": {k: v for k, v in exp.items() if k != "tokenizer_json"},
                    "tokenizer_json": exp.get("tokenizer_json")}
