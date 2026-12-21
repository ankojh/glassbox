"""Text, bytes and tokenizer-decision inspection with a reversible sandbox (ticket 10).

Everything in this module is metadata/tokenization inspection.  Authoritative
server-side model math never moves here.  The installed tokenizer files are
read-only: merge overrides live in a workspace snapshot and are validated
against the installed vocabulary before they are used.

Two tokenization paths are kept explicitly distinct:

* ``installed`` (default, no overrides): final ids/offsets come directly from
  the installed ``tokenizers`` encoder.  Merge and byte tracks are reconstructed
  from ``tokenizer.json`` and marked reconstructed, with a comparison flag
  against the installed ids.
* ``literal`` or any active sandbox merge override: a Python replay of BPE
  produces ids from the installed vocabulary.  This path is always labelled
  reconstructed and never rewrites the tokenizer assets.
"""
from __future__ import annotations

import bisect
import copy
import difflib
import hashlib
import json
import math
import time
from collections import OrderedDict
from typing import Any, Mapping, Sequence

from . import runner as R
from .tokenizer import bytes_to_unicode

TEXT_SCHEMA = "glassbox.v2.text"
TEXT_VERSION = 1

SPECIAL_POLICIES = ("installed", "literal")
TEMPLATE_KEYS = ("start", "end", "after_role", "after_end", "default_system", "generation_prompt")
MAX_TOKEN_OVERRIDES = 256
MAX_MERGE_OVERRIDES = 128
MAX_UNDO = 48

_WS_ESCAPES = {
    " ": "␠",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\v": "\\v",
    "\f": "\\f",
    "\u00a0": "\\u00a0",
    "\u200b": "\\u200b",
    "\ufeff": "\\ufeff",
}


class TextError(Exception):
    """Structured atomic text-inspection / sandbox failure."""

    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> TextError:
    d = dict(details)
    if reason is not None:
        d["reason"] = reason
    return TextError(code, message, status=status, details=d)


def _now() -> float:
    return time.time()


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------ byte helpers
def _u2b() -> dict[str, int]:
    return {v: k for k, v in bytes_to_unicode().items()}


def piece_bytes(tok: Any, piece: str, *, special: bool = False) -> tuple[bytes, bool]:
    """Return (bytes, fallback_used) for a token piece honestly.

    For ordinary byte-level BPE pieces every character maps back through the
    GPT-2 byte-to-unicode table.  A character outside that table indicates a
    non-byte-level piece and is UTF-8 encoded with ``fallback_used=True``.
    """
    if special:
        return str(piece).encode("utf-8"), False
    table = _u2b()
    out = bytearray()
    fallback = False
    for ch in str(piece):
        b = table.get(ch)
        if b is None:
            fallback = True
            out.extend(ch.encode("utf-8"))
        else:
            out.append(b)
    return bytes(out), fallback


def char_byte_offsets(text: str) -> list[int]:
    off = [0]
    acc = 0
    for ch in text:
        acc += len(ch.encode("utf-8"))
        off.append(acc)
    return off


def byte_to_char_span(offsets: Sequence[int], b0: int, b1: int) -> tuple[int, int, bool]:
    """Map a UTF-8 byte range onto the character span containing it."""
    n = len(offsets) - 1
    if n <= 0:
        return 0, 0, False
    if b1 <= b0:
        idx = max(0, min(n, bisect.bisect_right(offsets, b0) - 1))
        return idx, idx, (offsets[idx] != b0)
    b0 = max(0, min(int(offsets[-1]), int(b0)))
    b1 = max(b0 + 1, min(int(offsets[-1]), int(b1)))
    start = max(0, min(n - 1, bisect.bisect_right(offsets, b0) - 1))
    end_c = max(0, min(n - 1, bisect.bisect_right(offsets, b1 - 1) - 1))
    end = end_c + 1
    partial = bool(offsets[start] != b0 or offsets[end] != b1)
    return start, end, partial


def escaped_text(text: Any) -> str:
    s = str(text)
    out = []
    for ch in s:
        if ch in _WS_ESCAPES:
            out.append(_WS_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def escaped_piece(piece: Any) -> str:
    return escaped_text(piece)


# ------------------------------------------------------------ merge overrides
def _base_merge_compatible(tok: Any) -> bool:
    cached = getattr(tok, "_base_merge_compatible_cache", None)
    if cached is not None:
        return bool(cached)
    ok = True
    vocab = getattr(tok, "vocab", {}) or {}
    for pair in getattr(tok, "merges", []) or []:
        if len(pair) == 2 and (pair[0] + pair[1]) not in vocab:
            ok = False
            break
    try:
        setattr(tok, "_base_merge_compatible_cache", ok)
    except Exception:
        pass
    return ok


def _norm_pair(pair: Any) -> tuple[str, str]:
    if isinstance(pair, str):
        parts = pair.split(" ") if " " in pair else list(pair)
    elif isinstance(pair, (list, tuple)):
        parts = list(pair)
    else:
        raise _err("invalid_request", "merge override pair must be a [left, right] pair of strings", reason="invalid_merge_pair")
    if len(parts) != 2 or not all(isinstance(p, str) and p for p in parts):
        raise _err("invalid_request", "merge override pair must be two non-empty strings", reason="invalid_merge_pair", pair=pair)
    return str(parts[0]), str(parts[1])


def normalize_merge_overrides(tok: Any, overrides: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if overrides is None:
        return []
    if not isinstance(overrides, (list, tuple)):
        raise _err("invalid_request", "merge_overrides must be a list", reason="invalid_merge_overrides")
    if len(overrides) > MAX_MERGE_OVERRIDES:
        raise _err("invalid_request", f"at most {MAX_MERGE_OVERRIDES} merge overrides are allowed", reason="too_many_merge_overrides", limit=MAX_MERGE_OVERRIDES)
    out: list[dict[str, Any]] = []
    for i, raw in enumerate(overrides):
        if not isinstance(raw, Mapping):
            raise _err("invalid_request", f"merge override {i} must be an object", reason="invalid_merge_overrides", index=i)
        unknown = set(raw.keys()) - {"pair", "op", "mode", "rank", "label", "id"}
        if unknown:
            raise _err("invalid_request", f"merge override {i} has unknown field(s): {', '.join(sorted(unknown))}", reason="unknown_merge_override_field", index=i, fields=sorted(unknown))
        pair = _norm_pair(raw.get("pair"))
        op_raw = str(raw.get("op") or raw.get("mode") or "disable").strip().lower()
        if op_raw in ("rank", "set_rank", "setrank", "prioritize", "reorder"):
            op = "set_rank"
        elif op_raw in ("disable", "disabled", "remove_rule", "block"):
            op = "disable"
        elif op_raw in ("add", "enable", "append"):
            op = "add"
        elif op_raw in ("remove", "clear", "reset_override", "undo_override"):
            op = "remove"
        else:
            raise _err("invalid_request", f"unknown merge override operation {op_raw!r}; allowed: disable, set_rank, add, remove", reason="unknown_merge_override_op", index=i, operation=op_raw)
        entry: dict[str, Any] = {"pair": [pair[0], pair[1]], "op": op}
        if op in ("set_rank", "add"):
            if "rank" not in raw:
                raise _err("invalid_request", f"merge override {op} requires an integer rank", reason="missing_merge_rank", index=i)
            rank = raw.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, int):
                raise _err("invalid_request", "merge override rank must be an integer", reason="invalid_merge_rank", index=i, rank=rank)
            if rank < 0 or rank >= max(1, int(getattr(tok, "n_merges", 0))):
                raise _err("invalid_request", f"merge rank {rank} is outside [0, {max(1, int(getattr(tok, 'n_merges', 0)))})", reason="invalid_merge_rank", index=i, rank=rank, n_merges=int(getattr(tok, "n_merges", 0)))
            entry["rank"] = int(rank)
        if raw.get("label"):
            entry["label"] = str(raw["label"])[:80]
        out.append(entry)
    return out


def merge_override_report(tok: Any, overrides: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """Validate overrides against the installed vocabulary and build an effective rank map.

    Nothing here mutates ``tok`` or any tokenizer file.  A merge override is
    accepted only when both operand pieces and the resulting merged piece exist
    in the installed vocabulary (so no new vocabulary item can be invented).
    """
    raw_overrides = normalize_merge_overrides(tok, overrides)
    vocab = getattr(tok, "vocab", {}) or {}
    base_merges = [tuple(p) for p in (getattr(tok, "merges", []) or sorted(getattr(tok, "merge_rank", {}), key=lambda p: getattr(tok, "merge_rank")[p]))]
    base_rank = {p: i for i, p in enumerate(base_merges)}
    if not raw_overrides:
        base_ok = _base_merge_compatible(tok)
        return {
            "base_merges": len(base_merges),
            "effective_merges": len(base_merges),
            "active_overrides": [],
            "removed_overrides": [],
            "checks": [],
            "_effective_rank": getattr(tok, "merge_rank", base_rank),
            "_effective_list": base_merges,
            "base_compatible": bool(base_ok),
            "missing_base_results": [],
            "compatibility": {
                "ok": bool(base_ok),
                "vocab_size": int(getattr(tok, "size", len(vocab))),
                "installed_merges": len(base_merges),
                "effective_merges": len(base_merges),
                "checks": [],
                "rule": "both operand pieces and the merged result must already exist in the installed vocabulary; tokenizer assets are never modified",
                "labels": {
                    "path": "installed tokenizer merge order (no sandbox override active)",
                    "installed_rank_unchanged": True,
                },
            },
            "labels": {
                "overrides": "no active sandbox overrides; installed merge rank map used read-only",
                "effective_rank": "installed pair->rank map (read-only)",
            },
        }
    active: "OrderedDict[tuple[str, str], dict[str, Any]]" = OrderedDict()
    checks: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []

    def check_pair(entry: Mapping[str, Any], op: str) -> dict[str, Any]:
        a, b = entry["pair"]
        result = a + b
        left_ok = a in vocab
        right_ok = b in vocab
        result_id = vocab.get(result)
        result_ok = result_id is not None and 0 <= int(result_id) < int(getattr(tok, "size", len(vocab)))
        row = {
            "pair": [a, b],
            "result": result,
            "op": op,
            "rank": entry.get("rank"),
            "left_in_vocab": bool(left_ok),
            "right_in_vocab": bool(right_ok),
            "result_in_vocab": bool(result_ok),
            "result_id": int(result_id) if result_id is not None else None,
            "vocab_size": int(getattr(tok, "size", len(vocab))),
            "base_rank": base_rank.get((a, b)),
            "existing_merge": (a, b) in base_rank,
            "compatible": bool(left_ok and right_ok and result_ok),
            "reason": None,
        }
        if not left_ok or not right_ok:
            row["reason"] = "merge_piece_not_in_vocabulary"
        elif not result_ok:
            row["reason"] = "merge_result_not_in_vocabulary"
        return row

    for i, entry in enumerate(raw_overrides):
        pair = (entry["pair"][0], entry["pair"][1])
        op = entry["op"]
        if op == "remove":
            if pair in active:
                prev = active.pop(pair)
                removed.append({"pair": list(pair), "removed": prev})
            else:
                removed.append({"pair": list(pair), "removed": None})
            checks.append({"pair": list(pair), "op": "remove", "compatible": True, "removed": bool(removed[-1]["removed"])})
            continue
        row = check_pair(entry, op)
        if not row["left_in_vocab"] or not row["right_in_vocab"] or not row["result_in_vocab"]:
            row["reason"] = row.get("reason") or "merge_result_not_in_vocabulary"
            raise _err(
                "invalid_request",
                f"sandbox merge override {entry['op']} {entry['pair']} is incompatible with the installed vocabulary: "
                + (
                    f"operand piece is not in the vocabulary"
                    if not (row["left_in_vocab"] and row["right_in_vocab"])
                    else f"merged token {row['result']!r} has no vocabulary id (cannot invent a new vocabulary entry)"
                ),
                reason=str(row["reason"]),
                compatibility=row,
                override_index=i,
                merge_overrides=list(raw_overrides),
            )
        if op in ("disable", "set_rank"):
            if pair not in base_rank and pair not in active:
                raise _err(
                    "invalid_request",
                    f"merge override {op} targets unknown merge pair {list(pair)}",
                    reason="unknown_merge_pair",
                    compatibility=row,
                    override_index=i,
                )
        elif op == "add":
            if pair in base_rank or pair in active:
                raise _err(
                    "invalid_request",
                    f"merge override add targets existing merge pair {list(pair)}; use set_rank to change its rank",
                    reason="duplicate_merge_pair",
                    compatibility=row,
                    override_index=i,
                )
        entry_norm = {
            "pair": [pair[0], pair[1]],
            "op": op,
            **({"rank": int(entry["rank"])} if "rank" in entry else {}),
            **({"label": entry["label"]} if entry.get("label") else {}),
        }
        active[pair] = entry_norm
        checks.append({**row, "override_index": i})

    # Apply active overrides in deterministic insertion order to a copy of the merge list.
    effective = list(base_merges)
    for entry in active.values():
        pair = (entry["pair"][0], entry["pair"][1])
        op = entry["op"]
        if op == "disable":
            if pair in effective:
                effective.remove(pair)
        elif op == "add":
            idx = int(entry["rank"])
            idx = max(0, min(len(effective), idx))
            effective.insert(idx, pair)
        elif op == "set_rank":
            if pair in effective:
                effective.remove(pair)
            idx = int(entry["rank"])
            idx = max(0, min(len(effective), idx))
            effective.insert(idx, pair)
    merge_rank = {pair: i for i, pair in enumerate(effective)}

    base_ok = _base_merge_compatible(tok)
    missing_effective = [list(p) for p in effective[:0]]  # populated only if base is incompatible
    if not base_ok and not active:
        # Keep validation explicit without scanning 48k entries on every call.
        missing_effective = [list(p) for p in base_merges if (p[0] + p[1]) not in vocab][:8]
    override_list = list(active.values())
    return {
        "base_merges": len(base_merges),
        "effective_merges": len(effective),
        "active_overrides": override_list,
        "removed_overrides": removed,
        "checks": checks,
        "_effective_rank": merge_rank,
        "_effective_list": effective,
        "base_compatible": bool(base_ok),
        "missing_base_results": missing_effective,
        "compatibility": {
            "ok": bool(base_ok),
            "vocab_size": int(getattr(tok, "size", len(vocab))),
            "installed_merges": len(base_merges),
            "effective_merges": len(effective),
            "checks": copy.deepcopy(checks),
            "rule": "both operand pieces and the merged result must already exist in the installed vocabulary; tokenizer assets are never modified",
            "labels": {
                "path": "sandbox merge override (reconstructed Python BPE); reversible in workspace only",
                "installed_rank_unchanged": True,
            },
        },
        "labels": {
            "overrides": "sandbox-only rank/disable/add overrides layered over tokenizer.json merges; installed assets and Tok.merge_rank are untouched",
            "effective_rank": "reconstructed effective pair->rank map after active overrides (used internally; not serialized)",
        },
    }


# ---------------------------------------------------------------- BPE replay
def _pretokenizer_items(tok: Any, text: str, a: int, b: int) -> list[dict[str, Any]]:
    if b <= a:
        return []
    sub = text[a:b]
    items: list[dict[str, Any]] = []
    pre = getattr(getattr(tok, "tk", None), "pre_tokenizer", None)
    if pre is not None and hasattr(pre, "pre_tokenize_str"):
        try:
            words = pre.pre_tokenize_str(sub)
        except Exception:
            words = None
        if words is not None:
            for mapped, span in words:
                if isinstance(mapped, bytes):
                    mapped = mapped.decode("utf-8", errors="replace")
                try:
                    s, e = int(span[0]), int(span[1])
                except Exception:
                    s, e = 0, len(sub)
                s = max(0, min(len(sub), s))
                e = max(s, min(len(sub), e))
                if e <= s:
                    continue
                mapped_text = str(mapped)
                c0, c1 = a + s, a + e
                byte_block = sub[s:e].encode("utf-8")
                decoded, fb = piece_bytes(tok, mapped_text)
                items.append({
                    "kind": "pretokenized",
                    "text": sub[s:e],
                    "mapped_text": mapped_text,
                    "char_span": [c0, c1],
                    "special_id": None,
                    "atomic": False,
                    "pretokenizer_available": True,
                    "provenance": "installed_pretokenizer",
                    "bytes_match_text": bool(decoded == byte_block),
                    "mapped_fallback": bool(fb),
                })
            if items or not sub:
                return items
    # Fallback when a tokenizer has no exposed pre-tokenizer: keep one honest
    # chunk and label that pre-tokenizer internals are unavailable.
    decoded, fb = piece_bytes(tok, sub)
    return [{
        "kind": "pretokenized_fallback",
        "text": sub,
        "mapped_text": sub,
        "char_span": [a, b],
        "special_id": None,
        "atomic": False,
        "pretokenizer_available": False,
        "provenance": "unavailable_fallback_whole_span",
        "bytes_match_text": bool(decoded == sub.encode("utf-8")),
        "mapped_fallback": bool(fb),
    }]


def _split_specials(tok: Any, text: str) -> list[dict[str, Any]]:
    specials = sorted(
        ((str(content), int(sid)) for content, sid in (getattr(tok, "special", {}) or {}).items() if content),
        key=lambda x: (-len(x[0]), x[0]),
    )
    chunks: list[dict[str, Any]] = []
    plain_start = 0
    i = 0
    while i < len(text):
        hit = None
        for content, sid in specials:
            if text.startswith(content, i):
                hit = (content, sid)
                break
        if hit is not None:
            if plain_start < i:
                chunks.extend(_pretokenizer_items(tok, text, plain_start, i))
            content, sid = hit
            byte_len = len(content.encode("utf-8"))
            chunks.append({
                "kind": "special_atomic",
                "text": content,
                "mapped_text": content,
                "char_span": [i, i + len(content)],
                "special_id": int(sid),
                "atomic": True,
                "pretokenizer_available": True,
                "provenance": "installed_added_token_match",
                "bytes_match_text": True,
                "mapped_fallback": False,
                "byte_len": byte_len,
            })
            i += len(content)
            plain_start = i
        else:
            i += 1
    if plain_start < len(text):
        chunks.extend(_pretokenizer_items(tok, text, plain_start, len(text)))
    return chunks


def _apply_bpe_merge(parts: list[str], pair: tuple[str, str]) -> tuple[list[str], list[list[int]]]:
    merged: list[str] = []
    occurrences: list[list[int]] = []
    i = 0
    while i < len(parts):
        if i < len(parts) - 1 and parts[i] == pair[0] and parts[i + 1] == pair[1]:
            occurrences.append([i, i + 1])
            merged.append(parts[i] + parts[i + 1])
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    return merged, occurrences


def replay_bpe_chunk(tok: Any, mapped_text: str, merge_rank: Mapping[tuple[str, str], int]) -> dict[str, Any]:
    """Reconstruct byte-level BPE merges step by step with candidate pairs and ranks."""
    parts = list(str(mapped_text))
    ranks = [None] * len(parts)

    def candidates(cur: list[str]) -> list[dict[str, Any]]:
        by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for i in range(len(cur) - 1):
            pair = (cur[i], cur[i + 1])
            if pair not in merge_rank:
                continue
            entry = by_pair.get(pair)
            if entry is None:
                entry = {
                    "left": pair[0],
                    "right": pair[1],
                    "pair": [pair[0], pair[1]],
                    "rank": int(merge_rank[pair]),
                    "positions": [],
                    "result": pair[0] + pair[1],
                    "result_id": tok.vocab.get(pair[0] + pair[1]) if isinstance(getattr(tok, "vocab", None), dict) else None,
                    "left_display": escaped_piece(pair[0]),
                    "right_display": escaped_piece(pair[1]),
                }
                by_pair[pair] = entry
            entry["positions"].append(i)
        return sorted(by_pair.values(), key=lambda c: (c["rank"], c["positions"][0]))

    def ids_for(cur: list[str]) -> list[int | None]:
        return [
            int(tok.vocab[p]) if isinstance(getattr(tok, "vocab", None), dict) and p in tok.vocab else None
            for p in cur
        ]

    def step_snapshot(step_no: int, cur: list[str], cur_ranks: list[int | None], *, selected: tuple[str, str] | None = None, rank: int | None = None, occ: list[list[int]] | None = None, cand: list[dict[str, Any]] | None = None, after_parts: list[str] | None = None, after_ranks: list[int | None] | None = None) -> dict[str, Any]:
        cands = cand if cand is not None else candidates(cur)
        nxt = cands[0] if cands else None
        return {
            "step": int(step_no),
            "parts": cur[:],
            "parts_display": [escaped_piece(p) for p in cur],
            "parts_bytes_hex": [piece_bytes(tok, p)[0].hex() for p in cur],
            "parts_ids": ids_for(cur),
            "parts_ranks": cur_ranks[:],
            "candidate_pairs": cands,
            "selected_merge": list(selected) if selected is not None else None,
            "rank": int(rank) if rank is not None else None,
            "merged_occurrences": occ or [],
            "next_selected_merge": list(nxt["pair"]) if nxt else None,
            "next_rank": int(nxt["rank"]) if nxt else None,
            "parts_after": after_parts[:] if after_parts is not None else None,
            "parts_after_ids": ids_for(after_parts) if after_parts is not None else None,
            "parts_after_ranks": after_ranks[:] if after_ranks is not None else None,
        }

    steps = [step_snapshot(0, parts, ranks)]
    while len(parts) > 1:
        cands = candidates(parts)
        if not cands:
            break
        selected = cands[0]
        pair = (selected["left"], selected["right"])
        rank = int(selected["rank"])
        new_parts, occ = _apply_bpe_merge(parts, pair)
        new_ranks: list[int | None] = []
        # Track the rank that formed each surviving part.
        src = 0
        oi = 0
        while src < len(parts):
            if oi < len(occ) and src == occ[oi][0]:
                new_ranks.append(rank)
                src += 2
                oi += 1
            else:
                new_ranks.append(ranks[src])
                src += 1
        steps.append(step_snapshot(
            len(steps), parts, ranks, selected=pair, rank=rank, occ=occ, cand=cands,
            after_parts=new_parts, after_ranks=new_ranks,
        ))
        parts, ranks = new_parts, new_ranks

    final_ids = ids_for(parts)
    missing = [i for i, x in enumerate(final_ids) if x is None]
    return {
        "steps": steps,
        "final_parts": parts[:],
        "final_part_ranks": ranks[:],
        "final_ids": final_ids,
        "missing_ids": missing,
        "n_merges_applied": max(0, len(steps) - 1),
        "initial_candidate_pairs": steps[0]["candidate_pairs"] if steps else [],
        "selected_merges": [
            {"step": s["step"], "pair": s["selected_merge"], "rank": s["rank"], "occurrences": s["merged_occurrences"]}
            for s in steps[1:]
        ],
    }


def _encode_sandbox(tok: Any, text: str, merge_rank: Mapping[tuple[str, str], int], special_policy: str) -> dict[str, Any]:
    """Reconstructed tokenization path used for literal policy and merge overrides."""
    if special_policy == "installed":
        chunks = _split_specials(tok, text)
    else:
        chunks = _pretokenizer_items(tok, text, 0, len(text)) if text else []
    byte_offsets = char_byte_offsets(text)
    text_bytes_chunk = text.encode("utf-8")
    derived_tokens: list[dict[str, Any]] = []
    merge_chunks: list[dict[str, Any]] = []
    chunk_out: list[dict[str, Any]] = []
    cursor_byte = 0
    for ci, chunk in enumerate(chunks):
        c0, c1 = chunk["char_span"]
        b0 = byte_offsets[c0]
        b1 = byte_offsets[c1]
        if chunk.get("atomic"):
            sid = int(chunk["special_id"])
            piece = str(getattr(tok, "piece", lambda _: chunk["text"])(sid))
            txt = str(getattr(tok, "text", lambda _: chunk["text"])(sid))
            content = chunk["text"]
            raw = content.encode("utf-8")
            token_index = len(derived_tokens)
            derived_tokens.append({
                "index": token_index,
                "id": sid,
                "piece": piece,
                "text": txt,
                "offsets": [c0, c1],
                "special": True,
                "char_span": [c0, c1],
                "byte_span": [b0, b1],
                "token_bytes": raw,
                "merge_rank": None,
                "chunk_index": ci,
                "merge_step": None,
                "atomic_special": True,
                "splits_multibyte": False,
            })
            merge_chunk = {
                "chunk_index": ci,
                "kind": "special_atomic",
                "text": content,
                "mapped_text": chunk.get("mapped_text", content),
                "char_span": [c0, c1],
                "byte_span": [b0, b1],
                "byte_length": len(raw),
                "token_indices": [token_index],
                "token_ids": [sid],
                "atomic_special": True,
                "special_id": sid,
                "steps": [],
                "n_merges_applied": 0,
                "final_parts": [content],
                "final_part_ranks": [None],
                "final_ids": [sid],
                "missing_ids": [],
                "reconstructed": False,
                "provenance": "installed_added_token_atomic",
                "label": "added/special token matched atomically before the pre-tokenizer; no byte-level merges applied",
            }
            merge_chunks.append(merge_chunk)
            chunk_out.append({
                **chunk,
                "chunk_index": ci,
                "byte_span": [b0, b1],
                "bytes_hex": raw.hex(),
                "escaped_text": escaped_text(content),
                "escaped_mapped_text": escaped_text(chunk.get("mapped_text", content)),
                "token_indices": [token_index],
                "token_ids": [sid],
                "bytes_match_text": True,
            })
            cursor_byte = b1
            continue

        mapped_text = str(chunk.get("mapped_text", chunk["text"]))
        replay = replay_bpe_chunk(tok, mapped_text, merge_rank)
        # Walk byte spans from the byte-level pieces (exact for byte-level BPE).
        rel = 0
        token_indices: list[int] = []
        tokens_here: list[dict[str, Any]] = []
        for pi, part in enumerate(replay["final_parts"]):
            raw, fb = piece_bytes(tok, part)
            tb0 = b0 + rel
            tb1 = tb0 + len(raw)
            rel += len(raw)
            tid = replay["final_ids"][pi]
            cs, ce, partial = byte_to_char_span(byte_offsets, tb0, tb1)
            token_index = len(derived_tokens)
            token_indices.append(token_index)
            piece = part
            txt = ""
            if tid is not None:
                try:
                    txt = str(tok.text(int(tid)))
                except Exception:
                    txt = ""
            tok_rec = {
                "index": token_index,
                "id": int(tid) if tid is not None else -1,
                "piece": piece,
                "text": txt,
                "offsets": [cs, ce],
                "special": False,
                "char_span": [cs, ce],
                "char_span_partial": bool(partial),
                "byte_span": [tb0, tb1],
                "token_bytes": raw,
                "merge_rank": replay["final_part_ranks"][pi],
                "chunk_index": ci,
                "merge_step": len(replay["steps"]) - 1,
                "atomic_special": False,
                "splits_multibyte": bool(partial),
                "bytes_fallback": bool(fb),
                "missing_vocab_id": bool(tid is None),
            }
            derived_tokens.append(tok_rec)
            tokens_here.append(tok_rec)
        if rel != (b1 - b0) and chunk.get("bytes_match_text"):
            # Honest flag: a reconstructed piece stream did not cover the chunk bytes.
            chunk["bytes_match_text"] = False
        merge_chunk = {
            "chunk_index": ci,
            "kind": chunk.get("kind", "pretokenized"),
            "text": chunk["text"],
            "mapped_text": mapped_text,
            "mapped_text_escaped": escaped_piece(mapped_text),
            "char_span": [c0, c1],
            "byte_span": [b0, b1],
            "byte_length": b1 - b0,
            "token_indices": token_indices,
            "token_ids": [t["id"] for t in tokens_here],
            "atomic_special": False,
            "special_id": None,
            "steps": replay["steps"],
            "n_merges_applied": int(replay["n_merges_applied"]),
            "final_parts": replay["final_parts"],
            "final_part_ranks": replay["final_part_ranks"],
            "final_ids": replay["final_ids"],
            "missing_ids": replay["missing_ids"],
            "initial_candidate_pairs": replay["initial_candidate_pairs"],
            "selected_merges": replay["selected_merges"],
            "reconstructed": True,
            "provenance": "reconstructed_python_bpe_from_tokenizer_json",
            "label": "reconstructed Python BPE replay from tokenizer.json merges/ranks (not Rust tokenizer internals)",
            "pretokenizer_available": bool(chunk.get("pretokenizer_available", True)),
            "pretokenizer_provenance": chunk.get("provenance"),
        }
        merge_chunks.append(merge_chunk)
        chunk_out.append({
            **chunk,
            "chunk_index": ci,
            "byte_span": [b0, b1],
            "bytes_hex": text_bytes_chunk[b0:b1].hex(),
            "escaped_text": escaped_text(chunk["text"]),
            "escaped_mapped_text": escaped_piece(mapped_text),
            "token_indices": token_indices,
            "token_ids": [t["id"] for t in tokens_here],
            "bytes_match_text": bool(chunk.get("bytes_match_text", True)),
        })
        cursor_byte = b1

    return {
        "chunks": chunks,
        "chunk_out": chunk_out,
        "merge_chunks": merge_chunks,
        "tokens": derived_tokens,
        "ids": [int(t["id"]) for t in derived_tokens],
        "missing_ids": any(t.get("missing_vocab_id") for t in derived_tokens),
    }


class _SandboxAdapter:
    """Adapter feeding reconstructed tokens through runner.build_prompt_encoding."""

    def __init__(self, tok: Any, sandbox: Mapping[str, Any], special_policy: str):
        self._tok = tok
        self._sandbox = sandbox
        self.encoder = "sandbox_bpe_reconstructed"
        self.special = dict(getattr(tok, "special", {}) or {}) if special_policy == "installed" else {}
        self._tokens = list(sandbox["tokens"])

    def encode_with_offsets(self, text: str) -> dict[str, Any]:
        tokens = []
        ids = []
        offsets = []
        for i, t in enumerate(self._tokens):
            tid = int(t["id"])
            txt = str(t.get("text", ""))
            piece = str(t.get("piece", ""))
            special = bool(t.get("special", False)) or tid in set(self.special.values()) or piece in self.special or txt in self.special
            offs = [int(t.get("offsets", [0, 0])[0]), int(t.get("offsets", [0, 0])[1])]
            tokens.append({
                "index": i,
                "id": tid,
                "piece": piece,
                "text": txt,
                "offsets": offs,
                "special": bool(special),
                "ambiguous": False,
                "ambiguous_reasons": [],
            })
            ids.append(tid)
            offsets.append(offs)
        return {"ids": ids, "offsets": offsets, "tokens": tokens, "encoder": self.encoder}


def _apply_token_overrides(tok: Any, model_vocab_size: int | None, tokens: list[dict[str, Any]], overrides: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if overrides is None:
        return [], []
    if not isinstance(overrides, (list, tuple)):
        raise _err("invalid_request", "token_overrides must be a list", reason="invalid_token_overrides")
    if len(overrides) > MAX_TOKEN_OVERRIDES:
        raise _err("invalid_request", f"at most {MAX_TOKEN_OVERRIDES} token overrides are allowed", reason="too_many_token_overrides", limit=MAX_TOKEN_OVERRIDES)
    tok_size = int(getattr(tok, "size", 0))
    emb_size = tok_size if model_vocab_size is None else int(model_vocab_size)
    max_vocab = min(tok_size, emb_size)
    normalized: list[dict[str, Any]] = []
    for i, raw in enumerate(overrides):
        if not isinstance(raw, Mapping):
            raise _err("invalid_request", f"token override {i} must be an object", reason="invalid_token_overrides", index=i)
        kind = str(raw.get("kind") or raw.get("op") or "").strip().lower()
        if kind in ("force_id", "forceid", "id", "token_id"):
            kind = "force_id"
        elif kind in ("set_position", "position", "pos"):
            kind = "set_position"
        else:
            raise _err("invalid_request", f"unknown token override kind {kind!r}", reason="unknown_token_override_kind", index=i, kind=kind)
        idx = raw.get("token_index", raw.get("index"))
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise _err("invalid_request", "token override token_index must be an integer", reason="invalid_token_index", index=i, token_index=idx)
        if idx < 0 or idx >= len(tokens):
            raise _err(
                "invalid_request",
                f"token_index {idx} is outside encoded token range [0, {len(tokens)})",
                reason="token_index_out_of_bounds",
                token_index=idx,
                token_count=len(tokens),
            )
        if kind == "force_id":
            tid = raw.get("id")
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise _err("invalid_request", "forced token id must be an integer", reason="invalid_token_id", token_index=idx, id=tid)
            if tid < 0 or tid >= max_vocab:
                raise _err(
                    "invalid_request",
                    f"forced token id {tid} is outside safe vocabulary range [0, {max_vocab}); invalid ids never reach embeddings",
                    reason="invalid_token_id",
                    token_index=idx,
                    id=tid,
                    tokenizer_size=tok_size,
                    embeddings_size=emb_size,
                    accepted_range=[0, max_vocab - 1 if max_vocab > 0 else -1],
                )
            normalized.append({"kind": "force_id", "token_index": int(idx), "id": int(tid)})
        else:
            pos = raw.get("position")
            if pos is None:
                normalized.append({"kind": "set_position", "token_index": int(idx), "position": None})
            else:
                if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not math.isfinite(float(pos)):
                    raise _err(
                        "invalid_request",
                        "forced position must be a finite number or null",
                        reason="nonfinite_position",
                        token_index=idx,
                        position=str(pos),
                    )
                normalized.append({"kind": "set_position", "token_index": int(idx), "position": float(pos)})

    # Apply in order; later overrides for the same token/kind win (deduplicated).
    force_map: dict[int, int] = {}
    pos_map: dict[int, float | None] = {}
    for ov in normalized:
        if ov["kind"] == "force_id":
            force_map[int(ov["token_index"])] = int(ov["id"])
        else:
            pos_map[int(ov["token_index"])] = ov["position"]
    out_tokens: list[dict[str, Any]] = []
    for i, t in enumerate(tokens):
        tt = copy.deepcopy(t)
        tt["source_id"] = tt.get("id")
        tt["source_piece"] = tt.get("piece")
        tt["source_text"] = tt.get("source_text") if isinstance(tt.get("source_text"), str) else tt.get("text")
        if i in force_map:
            new_id = int(force_map[i])
            # Defense-in-depth: validate again immediately before replacement.
            if new_id < 0 or new_id >= max_vocab:
                raise _err("invalid_request", f"forced token id {new_id} is out of range", reason="invalid_token_id", token_index=i, id=new_id)
            piece = str(tok.piece(new_id))
            txt = str(tok.text(new_id))
            tt["original_id"] = tt.get("id")
            tt["forced_id"] = True
            tt["id"] = new_id
            tt["piece"] = piece
            tt["text"] = txt
            special_map = getattr(tok, "special", {}) or {}
            special_ids = set(int(v) for v in special_map.values())
            tt["special"] = bool(new_id in special_ids or piece in special_map or txt in special_map)
            tt["token_bytes_hex"] = piece_bytes(tok, piece, special=bool(tt["special"]))[0].hex()
        if i in pos_map:
            tt["position_override"] = pos_map[i]
            tt["forced_position"] = pos_map[i] is not None
        out_tokens.append(tt)
    active_overrides = []
    for idx in sorted(set(force_map) | set(pos_map)):
        if idx in force_map:
            active_overrides.append({"kind": "force_id", "token_index": idx, "id": force_map[idx]})
        if idx in pos_map:
            active_overrides.append({"kind": "set_position", "token_index": idx, "position": pos_map[idx]})
    return out_tokens, active_overrides


# --------------------------------------------------------------- inspection
def _source_identity(tok_desc: Mapping[str, Any]) -> str:
    src = tok_desc.get("source_text") or ("template" if tok_desc.get("template") else "rendered")
    sp = tok_desc.get("source_span") or tok_desc.get("rendered_span") or [0, 0]
    return f"{src}@[{int(sp[0])},{int(sp[1])})"


def _role_delimiters(tok: Any, rendered: Mapping[str, Any], byte_offsets: Sequence[int]) -> list[dict[str, Any]]:
    out = []
    special = getattr(tok, "special", {}) or {}
    for seg in rendered.get("segments", []) or []:
        if not seg.get("template"):
            continue
        text = str(seg.get("text", ""))
        is_marker = bool(seg.get("special_token") or text in special or seg.get("role") or seg.get("generation_prompt"))
        if not is_marker:
            continue
        a, b = int(seg["start"]), int(seg["end"])
        out.append({
            "kind": seg.get("kind"),
            "text": text,
            "escaped_text": escaped_text(text),
            "role": seg.get("role"),
            "generation_prompt": bool(seg.get("generation_prompt", False)),
            "special_id": int(special[text]) if text in special else None,
            "char_span": [a, b],
            "byte_span": [byte_offsets[a], byte_offsets[b]],
            "source": seg.get("source") or "template",
            "source_span": [0, len(text)],
            "identity": f"template@[{a},{b})",
        })
    return out


def _candidate_adapter(tok: Any, sandbox: Mapping[str, Any], special_policy: str):
    return _SandboxAdapter(tok, sandbox, special_policy)


def inspect_compose(
    tok: Any,
    compose: Mapping[str, Any] | None,
    *,
    model_vocab_size: int | None = None,
    special_policy: str = "installed",
    merge_overrides: Sequence[Mapping[str, Any]] | None = None,
    token_overrides: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build aligned raw/rendered/normalized/pre-tokenized/UTF-8/merge/ID/decoded tracks."""
    policy = str(special_policy or "installed")
    if policy not in SPECIAL_POLICIES:
        raise _err("invalid_request", f"unknown special_policy {policy!r}; allowed: {', '.join(SPECIAL_POLICIES)}", reason="invalid_special_policy", special_policy=policy)
    spec = R.resolve_compose_spec(None, compose=dict(compose or {"mode": "raw", "raw": ""}))
    rendered = R.render_prompt_spec(tok, spec)
    text = str(rendered["rendered_text"])
    report = merge_override_report(tok, merge_overrides or [])
    active_overrides = report["active_overrides"]
    use_sandbox = policy == "literal" or bool(active_overrides)
    sandbox = _encode_sandbox(tok, text, report["_effective_rank"], policy)

    if use_sandbox:
        adapter = _candidate_adapter(tok, sandbox, policy)
        enc = R.build_prompt_encoding(adapter, rendered)
        encoder = "sandbox_bpe_reconstructed"
        derived_ids_cmp = [int(t["id"]) for t in sandbox["tokens"]]
        installed_matches = None
        try:
            if hasattr(tok, "encode"):
                installed_matches = bool(derived_ids_cmp == [int(x) for x in tok.encode(text)])
        except Exception:
            installed_matches = None
        ids_provenance = "reconstructed"
        id_label = (
            "reconstructed Python BPE over the installed vocabulary using sandbox merge overrides "
            "(installed tokenizer assets untouched); matches_installed_encoder compares the resulting ids to the installed encoder for this text"
            if policy == "installed"
            else "reconstructed Python BPE with special-looking text treated literally (special policy=literal); matches_installed_encoder compares the resulting ids to the installed encoder for this text"
        )
    else:
        enc = R.build_prompt_encoding(tok, rendered)
        encoder = str(enc.get("encoder", "tokenizers"))
        derived_ids = [int(t["id"]) for t in sandbox["tokens"]]
        installed_matches = bool(derived_ids == [int(x) for x in enc["ids"]])
        ids_provenance = "installed"
        id_label = "installed tokenizer encoder ids/offsets (authoritative installed path)"

    # Validate + layer token-level forced ids and positions.
    tokens = list(enc["tokens"])
    tokens, active_token_overrides = _apply_token_overrides(tok, model_vocab_size, tokens, token_overrides or [])
    enc["tokens"] = tokens
    enc["ids"] = [int(t.get("id", -1)) for t in tokens]
    enc["offsets"] = [list(t.get("offsets", [0, 0])) for t in tokens]
    enc["encoder"] = encoder
    enc["special_policy"] = policy

    # Byte alignment: cumulative UTF-8 bytes are exact for installed byte-level pieces.
    text_bytes = text.encode("utf-8")
    byte_offsets = char_byte_offsets(text)
    derived_tokens = sandbox["tokens"]
    derived_by_index = {i: t for i, t in enumerate(derived_tokens)}
    linked_derived = bool(installed_matches) or use_sandbox
    cursor = 0
    tok_size = int(getattr(tok, "size", 0))
    safe_max = tok_size if model_vocab_size is None else min(tok_size, int(model_vocab_size))
    special_map = getattr(tok, "special", {}) or {}
    special_ids = set(int(v) for v in special_map.values())
    forced_ids: list[dict[str, Any]] = []
    forced_positions: list[dict[str, Any]] = []
    byte_fallback_tokens: list[int] = []
    for i, t in enumerate(tokens):
        tid = int(t.get("id", -1))
        piece = str(t.get("piece", ""))
        special = bool(t.get("special", False))
        raw, fb = piece_bytes(tok, piece, special=special)
        # Prefer derived token bytes when a sandbox path produced them and indices align.
        if linked_derived and i in derived_by_index and not t.get("forced_id"):
            d = derived_by_index[i]
            raw = bytes(d.get("token_bytes", raw))
            fb = bool(d.get("bytes_fallback", fb))
        b0 = cursor
        b1 = cursor + len(raw)
        # If accumulated bytes drift from source bytes, mark honestly and clamp display.
        bytes_exact = bool(text_bytes[b0:b1] == raw)
        cursor = b1
        t["byte_span"] = [b0, b1]
        t["token_bytes_hex"] = raw.hex()
        t["token_bytes_len"] = len(raw)
        t["source_bytes_hex"] = (bytes_exact and raw.hex()) or ""
        t["bytes_match_source"] = bool(bytes_exact)
        t["escaped_text"] = escaped_text(t.get("text", ""))
        t["escaped_piece"] = escaped_piece(piece)
        t["display"] = escaped_text(t.get("text", "")) or "∅"
        t["whitespace"] = bool(any(ch.isspace() for ch in str(t.get("text", ""))) or "Ġ" in piece)
        t["source_identity"] = _source_identity(t)
        t["identity"] = t["source_identity"]
        t["special_id"] = bool(special or tid in special_ids or piece in special_map or str(t.get("text", "")) in special_map)
        t["char_span"] = list(t.get("offsets", [0, 0]))
        # Merge rank / chunk linkage from reconstructed tracks.
        d = derived_by_index.get(i) if linked_derived and not t.get("forced_id") else None
        if d is not None:
            t["merge_rank"] = d.get("merge_rank")
            t["chunk_index"] = d.get("chunk_index")
            t["merge_step"] = d.get("merge_step")
            t["atomic_special"] = bool(d.get("atomic_special", False))
            t["char_span_partial"] = bool(d.get("char_span_partial", False))
            splits = bool(d.get("splits_multibyte", False))
        else:
            t["merge_rank"] = None
            t["chunk_index"] = None
            t["merge_step"] = None
            t["atomic_special"] = bool(special)
            t["char_span_partial"] = False
            splits = False
        # Byte fallback heuristics: partial UTF-8 codepoint or decoder mismatch.
        cs, ce = t.get("char_span", [0, 0])
        char_slice = text[cs:ce] if 0 <= cs <= ce <= len(text) else ""
        decode_mismatch = bool(char_slice and str(t.get("text", "")) != char_slice and not special)
        partial_utf8 = False
        if 0 <= b0 < b1 <= len(text_bytes):
            partial_utf8 = (b0 > 0 and (text_bytes[b0] & 0xC0) == 0x80) or (
                b1 < len(text_bytes) and (text_bytes[b1] & 0xC0) == 0x80
            )
        byte_fallback = bool(fb or splits or partial_utf8 or decode_mismatch)
        t["byte_fallback"] = byte_fallback
        reasons = []
        if fb:
            reasons.append("non_byte_level_piece_fallback_utf8")
        if splits or partial_utf8:
            reasons.append("splits_utf8_codepoint_across_tokens")
        if decode_mismatch:
            reasons.append("decoded_piece_differs_from_char_slice")
        t["byte_fallback_reasons"] = reasons
        if byte_fallback:
            byte_fallback_tokens.append(i)
        if t.get("forced_id"):
            forced_ids.append({"token_index": i, "original_id": t.get("original_id"), "id": tid})
        if t.get("forced_position"):
            forced_positions.append({"token_index": i, "position": float(t.get("position_override"))})
        if tid < 0 or tid >= safe_max:
            raise _err("invalid_request", f"token id {tid} at index {i} is outside safe vocabulary range [0, {safe_max})", reason="invalid_token_id", token_index=i, id=tid)

    # Map reconstructed merge chunks to final token indices (honest when derivation mismatches).
    merge_chunks = copy.deepcopy(sandbox["merge_chunks"])
    if not linked_derived:
        for mc in merge_chunks:
            mc["token_indices"] = []
            mc["token_ids"] = []
            mc["label"] = "reconstructed replay did not match installed ids; merge-to-token indices withheld"
    else:
        for mc in merge_chunks:
            # token_indices from sandbox order align with final encoding token order.
            pass

    # Decoded track: per-token text + decoder prefixes + full text (derived, not authoritative model output).
    ids_list = [int(x) for x in enc["ids"]]
    decode = getattr(tok, "decode", None)
    try:
        full_decoded = str(decode(ids_list)) if callable(decode) else "".join(str(t.get("text", "")) for t in tokens)
    except Exception:
        full_decoded = "".join(str(t.get("text", "")) for t in tokens)
    per_token = []
    prefixes = []
    try:
        for i, tid in enumerate(ids_list):
            txt = str(tok.text(tid)) if hasattr(tok, "text") else ""
            per_token.append({
                "index": i,
                "id": tid,
                "text": txt,
                "escaped": escaped_text(txt),
                "piece": str(tok.piece(tid)) if hasattr(tok, "piece") else "",
                "reconstructed": True,
            })
            if i < 256 and len(text) <= 20000:
                try:
                    prefixes.append({"index": i, "text": str(decode(ids_list[: i + 1]))})
                except Exception:
                    prefixes.append({"index": i, "text": "".join(str(t.get("text", "")) for t in tokens[: i + 1])})
    except Exception:
        pass
    roundtrip_equal = bool(full_decoded == text)

    # Enrich source units with bytes and stable source identity.
    source_units = []
    for u in enc.get("source_units", []) or []:
        uu = copy.deepcopy(u)
        rs = uu.get("rendered_span", [0, 0])
        if len(rs) == 2 and 0 <= rs[0] <= rs[1] <= len(byte_offsets) - 1:
            uu["byte_span"] = [byte_offsets[rs[0]], byte_offsets[rs[1]]]
        else:
            uu["byte_span"] = [0, 0]
        uu["source_identity"] = {
            "source": uu.get("source"),
            "message_index": uu.get("message_index"),
            "source_span": uu.get("source_span"),
            "rendered_span": uu.get("rendered_span"),
            "id": f"{uu.get('source')}@[{uu.get('source_span', [0, 0])[0]},{uu.get('source_span', [0, 0])[1]})",
        }
        uu["escaped_text"] = escaped_text(uu.get("text", ""))
        source_units.append(uu)
    enc["source_units"] = source_units

    profile = tok.profile() if hasattr(tok, "profile") else {
        "vocab_size": tok_size, "vocabulary": {"total": tok_size, "added": len(special_map), "special": len(special_map), "merges": int(getattr(tok, "n_merges", 0))},
        "unavailable_internals": [], "labels": {},
    }
    normalizer_cfg = (getattr(tok, "tokenizer_config", {}) or {}).get("normalizer")
    normalized_track = {
        "text": text,
        "configured": copy.deepcopy(normalizer_cfg),
        "identity": normalizer_cfg is None,
        "reconstructed": True,
        "provenance": "reconstructed_identity" if normalizer_cfg is None else "unavailable_intermediate",
        "label": (
            "No normalizer is configured in tokenizer.json; normalized text is the identity fallback over rendered text (reconstructed)."
            if normalizer_cfg is None
            else "Normalizer is configured but its intermediate rules are not exposed; normalized text shown as rendered text without claiming exact intermediate stages."
        ),
        "char_length": len(text),
        "utf8_bytes": len(text_bytes),
    }
    raw_mode = rendered["mode"] == "raw"
    raw_track = {
        "mode": rendered["mode"],
        "text": spec.get("raw") if raw_mode else None,
        "messages": copy.deepcopy(spec.get("messages")) if not raw_mode else None,
        "template": copy.deepcopy(spec.get("template")),
        "char_length": len(spec.get("raw") or "") if raw_mode else None,
        "utf8_bytes": len((spec.get("raw") or "").encode("utf-8")) if raw_mode else None,
        "provenance": "installed_compose_spec",
        "label": "authored prompt input before chat template rendering",
    }
    rendered_track = {
        "text": text,
        "segments": copy.deepcopy(rendered.get("segments", [])),
        "template_spans": copy.deepcopy(rendered.get("template_spans", [])),
        "role_delimiters": _role_delimiters(tok, rendered, byte_offsets),
        "default_system_applied": bool(rendered.get("default_system_applied", False)),
        "template_mismatch": bool(rendered.get("template_mismatch", False)),
        "mapping_approximate": bool(rendered.get("mapping_approximate", False)),
        "used_template": copy.deepcopy(rendered.get("used_template")),
        "char_length": len(text),
        "utf8_bytes": len(text_bytes),
        "provenance": "reconstructed_from_compose_segments" if rendered.get("mapping_approximate") else "installed_template_render",
        "label": "exact rendered string passed to the tokenizer, with source/template char segments",
    }
    pretokenized_track = {
        "chunks": copy.deepcopy(sandbox["chunk_out"]),
        "reconstructed": True,
        "provenance": "installed_pretokenizer_output_with_reconstructed_byte_alignment",
        "label": "pre-tokenized chunks from installed pre-tokenizer when available; added/special tokens matched atomically before pre-tokenization; readable text/bytes reconstructed",
        "pretokenizer": copy.deepcopy((getattr(tok, "tokenizer_config", {}) or {}).get("pre_tokenizer")),
    }
    utf8_track = {
        "text_utf8_bytes": len(text_bytes),
        "text_bytes_hex": text_bytes.hex() if len(text_bytes) <= 2048 else text_bytes[:2048].hex(),
        "text_bytes_truncated": bool(len(text_bytes) > 2048),
        "tokens": [
            {
                "index": i,
                "byte_span": t.get("byte_span"),
                "char_span": t.get("char_span"),
                "bytes_hex": t.get("token_bytes_hex"),
                "bytes_len": t.get("token_bytes_len"),
                "byte_fallback": bool(t.get("byte_fallback")),
                "byte_fallback_reasons": t.get("byte_fallback_reasons", []),
                "bytes_match_source": bool(t.get("bytes_match_source")),
            }
            for i, t in enumerate(tokens)
        ],
        "byte_fallback_tokens": byte_fallback_tokens,
        "byte_level_mapping": {
            "reversible": True,
            "table_size": 256,
            "note": "GPT-2 byte-to-unicode table; token pieces decode back to exact UTF-8 bytes unless fallback was used",
        },
        "provenance": "reconstructed_byte_alignment",
        "label": "UTF-8 bytes and char/byte offset alignment; byte_fallback marks pieces that split a UTF-8 codepoint or used non-byte-level fallback",
    }
    merges_track = {
        "chunks": merge_chunks,
        "n_merges": int(getattr(tok, "n_merges", 0)),
        "base_merges": int(getattr(tok, "n_merges", 0)),
        "effective_merges": int(report["effective_merges"]),
        "overrides": copy.deepcopy({k: v for k, v in report.items() if not str(k).startswith("_")}),
        "reconstructed": True,
        "matches_installed_encoder": installed_matches,
        "matches_installed": installed_matches,
        "provenance": "reconstructed_python_bpe_from_tokenizer_json",
        "label": "Python replay of tokenizer.json merges and ranks; not Rust tokenizer internal state. Candidate pairs and selected merge are shown per step.",
        "unavailable_internals": copy.deepcopy(profile.get("unavailable_internals", [])),
    }
    ids_track = {
        "ids": ids_list,
        "tokens": tokens,
        "unforced_ids": [int(t.get("original_id", t.get("id"))) for t in tokens],
        "special_tokens": copy.deepcopy(enc.get("special_tokens", {})),
        "vocabulary": copy.deepcopy(profile.get("vocabulary", {})),
        "vocab_size": int(tok_size),
        "forced_ids": forced_ids,
        "forced_positions": forced_positions,
        "offsets_convention": {
            "character": "Unicode code point offsets into rendered text",
            "byte": "UTF-8 byte offsets in rendered text",
        },
        "provenance": ids_provenance,
        "label": id_label,
    }
    decoded_track = {
        "per_token": per_token,
        "prefix_texts": prefixes,
        "prefixes_truncated": bool(len(tokens) > 256 or len(text) > 20000),
        "text": full_decoded,
        "escaped_text": escaped_text(full_decoded),
        "roundtrip_equal": roundtrip_equal,
        "reconstructed": True,
        "provenance": "derived_decoder_output",
        "label": "Decoded text is derived via the tokenizer decoder; byte-fragment tokens may show replacement characters alone until combined. Not model output.",
    }
    unavailable = copy.deepcopy(profile.get("unavailable_internals", []))
    labels = {
        "raw": "authored input specification",
        "rendered": "installed chat template rendering with source segments",
        "normalized": normalized_track["label"],
        "pretokenized": pretokenized_track["label"],
        "utf8": utf8_track["label"],
        "merges": merges_track["label"],
        "ids": id_label,
        "decoded": decoded_track["label"],
        "source_identity": "edits and source units keep source/message identity plus source-local spans so duplicate text is never matched by string search",
        "unavailable": unavailable,
    }
    return {
        "schema": TEXT_SCHEMA,
        "version": TEXT_VERSION,
        "ok": True,
        "compose": copy.deepcopy(spec),
        "rendered": copy.deepcopy(rendered),
        "rendered_text": text,
        "mode": rendered["mode"],
        "encoder": encoder,
        "special_policy": policy,
        "matches_installed_encoder": installed_matches,
        "matches_installed": installed_matches,
        "track_order": ["raw", "rendered", "normalized", "pretokenized", "utf8", "merges", "ids", "decoded"],
        "ids": ids_list,
        "tokens": tokens,
        "offsets": enc["offsets"],
        "source_segments": copy.deepcopy(enc.get("source_segments", [])),
        "source_units": source_units,
        "special_tokens": copy.deepcopy(enc.get("special_tokens", {})),
        "ambiguous_tokens": copy.deepcopy(enc.get("ambiguous_tokens", [])),
        "ambiguous_byte_tokens": copy.deepcopy(enc.get("ambiguous_byte_tokens", [])),
        "ambiguous_template_tokens": copy.deepcopy(enc.get("ambiguous_template_tokens", [])),
        "encoding": copy.deepcopy(enc),
        "profile": copy.deepcopy(profile),
        "tracks": {
            "raw": raw_track,
            "rendered": rendered_track,
            "normalized": normalized_track,
            "pretokenized": pretokenized_track,
            "utf8": utf8_track,
            "merges": merges_track,
            "ids": ids_track,
            "decoded": decoded_track,
        },
        "merge_overrides": copy.deepcopy(active_overrides),
        "merge_compatibility": copy.deepcopy(report["compatibility"]),
        "token_overrides": active_token_overrides,
        "forced_ids": forced_ids,
        "forced_positions": forced_positions,
        "byte_fallback_tokens": byte_fallback_tokens,
        "reconstructed_paths": [
            "normalized identity fallback" if normalizer_cfg is None else "normalized intermediate unavailable",
            "merge replay from tokenizer.json merges/ranks",
            "byte offset alignment from byte-level pieces",
            "decoded text derived via tokenizer decoder",
            *(
                ["sandbox literal-BPE path (special-looking text tokenized literally)"]
                if policy == "literal"
                else (["sandbox merge-override rebuilt BPE"] if active_overrides else [])
            ),
        ],
        "unavailable_internals": unavailable,
        "labels": labels,
        "value_kind": "tokenizer_metadata",
    }


# -------------------------------------------------------------- preview/diff
def _token_brief(t: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": int(t.get("index", 0)),
        "id": int(t.get("id", -1)),
        "piece": t.get("piece"),
        "text": t.get("text"),
        "escaped_text": t.get("escaped_text"),
        "char_span": list(t.get("offsets", [0, 0])),
        "rendered_span": list(t.get("rendered_span", t.get("offsets", [0, 0]))),
        "byte_span": list(t.get("byte_span", [0, 0])),
        "source": t.get("source"),
        "source_text": t.get("source_text"),
        "source_span": t.get("source_span"),
        "identity": t.get("identity"),
        "special": bool(t.get("special", False)),
        "forced_id": bool(t.get("forced_id", False)),
        "position_override": t.get("position_override"),
    }


def _span_overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    if a0 == a1:
        return b0 <= a0 < b1 or (b0 == b1 and a0 == b0)
    if b0 == b1:
        return a0 < b0 <= a1 or (a0 == b0 and a1 == b1)
    return a0 < b1 and a1 > b0


def build_preview(
    *,
    baseline: Mapping[str, Any] | None,
    candidate: Mapping[str, Any],
    session: Any | None = None,
    edit_region: Mapping[str, Any] | None = None,
    session_matches_baseline: bool | None = None,
) -> dict[str, Any]:
    """Derive retokenization boundaries, cost and affected cache range for a candidate state."""
    before_tokens = list((baseline or {}).get("tokens", [])) if baseline else []
    after_tokens = list(candidate.get("tokens", []))
    before_ids = [int(t.get("id", -1)) for t in before_tokens]
    after_ids = [int(t.get("id", -1)) for t in after_tokens]
    # Common token prefix by exact id (source identity is not required because the prompt is ordered).
    prefix = 0
    while prefix < min(len(before_ids), len(after_ids)) and before_ids[prefix] == after_ids[prefix]:
        prefix += 1
    # Common suffix only for diff readability, not cache reuse.
    suffix = 0
    while (
        suffix < (len(before_ids) - prefix)
        and suffix < (len(after_ids) - prefix)
        and before_ids[len(before_ids) - 1 - suffix] == after_ids[len(after_ids) - 1 - suffix]
    ):
        suffix += 1
    before_mid = before_tokens[prefix: len(before_tokens) - suffix if suffix else len(before_tokens)]
    after_mid = after_tokens[prefix: len(after_tokens) - suffix if suffix else len(after_tokens)]

    region = None
    if isinstance(edit_region, Mapping):
        region = copy.deepcopy(dict(edit_region))
    elif baseline is not None and candidate is not None:
        # Derive a focused region from the first changed token span if caller did not supply one.
        if before_mid or after_mid:
            b_span = before_mid[0].get("rendered_span", before_mid[0].get("offsets", [0, 0])) if before_mid else None
            a_span = after_mid[0].get("rendered_span", after_mid[0].get("offsets", [0, 0])) if after_mid else None
            region = {
                "source": None,
                "source_span": None,
                "rendered_before": list(b_span) if b_span else None,
                "rendered_after": list(a_span) if a_span else None,
                "inferred": True,
            }
    old_region = (region or {}).get("rendered_before")
    new_region = (region or {}).get("rendered_after")
    if old_region is None and new_region is not None:
        old_region = new_region
    if new_region is None and old_region is not None:
        new_region = old_region

    changed_before = []
    for t in before_mid:
        span = t.get("rendered_span", t.get("offsets", [0, 0]))
        overlaps = bool(old_region and _span_overlaps(int(span[0]), int(span[1]), int(old_region[0]), int(old_region[1])))
        outside = bool(old_region and not (int(span[0]) >= int(old_region[0]) and int(span[1]) <= int(old_region[1])))
        changed_before.append({**_token_brief(t), "overlaps_edit": overlaps, "outside_edit": outside})
    changed_after = []
    for t in after_mid:
        span = t.get("rendered_span", t.get("offsets", [0, 0]))
        overlaps = bool(new_region and _span_overlaps(int(span[0]), int(span[1]), int(new_region[0]), int(new_region[1])))
        outside = bool(new_region and not (int(span[0]) >= int(new_region[0]) and int(span[1]) <= int(new_region[1])))
        changed_after.append({**_token_brief(t), "overlaps_edit": overlaps, "outside_edit": outside})

    neighbor_tokens = [
        {"side": side, **t}
        for side, arr in (("before", changed_before), ("after", changed_after))
        for t in arr
        if t.get("outside_edit")
    ]
    boundary_changed = False
    if old_region is not None or new_region is not None:
        for side, arr, reg in (("before", changed_before, old_region), ("after", changed_after, new_region)):
            if not reg:
                continue
            a, b = int(reg[0]), int(reg[1])
            for t in arr:
                span = t.get("rendered_span", t.get("char_span", [0, 0]))
                s, e = int(span[0]), int(span[1])
                if (s < a < e) or (s < b < e) or (s == a) or (e == b) or (s < a and e > b):
                    boundary_changed = True
                    break
            if boundary_changed:
                break
        if changed_before or changed_after:
            # If the edit changed tokenization at all along its boundary, the boundary changed.
            if old_region is not None or new_region is not None:
                boundary_changed = True
    else:
        boundary_changed = bool(changed_before or changed_after)
    neighbor_retokenized = bool(neighbor_tokens) or any(
        t.get("overlaps_edit") and t.get("outside_edit") for t in changed_before + changed_after
    )

    def tok_len(tracks: Mapping[str, Any] | None) -> int:
        if not tracks:
            return 0
        return len((tracks.get("tokens") or []))

    text_before = str((baseline or {}).get("rendered_text", ""))
    text_after = str(candidate.get("rendered_text", ""))
    bytes_before = len(text_before.encode("utf-8"))
    bytes_after = len(text_after.encode("utf-8"))
    cost = {
        "tokens_before": len(before_ids),
        "tokens_after": len(after_ids),
        "delta_tokens": len(after_ids) - len(before_ids),
        "chars_before": len(text_before),
        "chars_after": len(text_after),
        "delta_chars": len(text_after) - len(text_before),
        "utf8_bytes_before": bytes_before,
        "utf8_bytes_after": bytes_after,
        "delta_utf8_bytes": bytes_after - bytes_before,
        "reused_prefix_tokens": int(prefix),
        "changed_tokens_before": len(before_mid),
        "changed_tokens_after": len(after_mid),
        "retokenized_tokens": max(len(before_mid), len(after_mid)),
        "neighbor_retokenized": bool(neighbor_retokenized),
        "labels": {
            "cost": "derived token/character/UTF-8 byte deltas from the installed tokenizer/sandbox BPE preview",
            "retokenized": "tokens outside the unchanged ID prefix differ; a changed boundary can also retokenize adjacent text",
        },
    }
    retokenization = {
        "prefix_tokens": int(prefix),
        "suffix_tokens": int(suffix),
        "first_changed_token": int(prefix) if (before_mid or after_mid) else None,
        "changed_before": changed_before,
        "changed_after": changed_after,
        "changed_count_before": len(before_mid),
        "changed_count_after": len(after_mid),
        "boundary_changed": bool(boundary_changed),
        "neighbor_retokenized": bool(neighbor_retokenized),
        "neighbor_tokens": neighbor_tokens[:64],
        "edit_region": region,
        "labels": {
            "before": "tokens from the baseline workspace/session state",
            "after": "tokens from the candidate edit/tokenization policy/merge overrides",
            "neighbor": "tokens whose spans extend outside the edited region and changed, demonstrating boundary retokenization",
        },
    }

    # Cache/cost preview against the live session when available.
    cache_preview: dict[str, Any] | None = None
    if session is not None:
        try:
            with session.lock:
                old_ctx = [dict(t) for t in getattr(session, "ctx", [])]
                old_ids = [int(t.get("id", -1)) for t in old_ctx]
                old_pos = [float(session.eff_pos(i)) for i in range(len(old_ctx))]
                cache_meta = list(getattr(session.cache, "meta", []))
                cache_policy = getattr(session, "policy", "truncate")
                offset = int(getattr(session, "pos_offset", 0) or 0)
                new_pos = []
                for i, t in enumerate(after_tokens):
                    po = t.get("position_override")
                    new_pos.append(float(po) if po is not None else float(i + offset))
                reusable = 0
                while (
                    reusable < min(len(old_ids), len(after_ids))
                    and old_ids[reusable] == after_ids[reusable]
                    and old_pos[reusable] == new_pos[reusable]
                    and not bool(old_ctx[reusable].get("hidden", False))
                ):
                    reusable += 1
                cached_by_index: dict[int, int] = {}
                for slot, mt in enumerate(cache_meta):
                    if mt.get("ghost") or mt.get("stale"):
                        continue
                    uid = mt.get("uid")
                    for idx, ct in enumerate(old_ctx):
                        if ct.get("uid") == uid:
                            cached_by_index[idx] = slot
                            break
                reused_slots = sorted(s for idx, s in cached_by_index.items() if idx < reusable)
                invalidated_slots = sorted(s for idx, s in cached_by_index.items() if idx >= reusable)
                first_affected = int(reusable) if (before_mid or after_mid or old_ids != after_ids or old_pos != new_pos) else None
                old_len, new_len = len(old_ids), len(after_ids)
                affected_range = [int(reusable), max(old_len, new_len)] if first_affected is not None else []
                cache_preview = {
                    "session_revision": int(getattr(session, "revision", 0)),
                    "session_run_id": getattr(session, "run_id", None),
                    "session_branch": getattr(session, "branch", None),
                    "session_sequence": session.sequence_fingerprint() if hasattr(session, "sequence_fingerprint") else None,
                    "cache_version": int(getattr(getattr(session, "cache", None), "version", 0)),
                    "cache_policy": cache_policy,
                    "cache_slots_before": len(cache_meta),
                    "session_context_tokens": old_len,
                    "candidate_tokens": new_len,
                    "baseline_matches_session": session_matches_baseline,
                    "reusable_prefix_tokens": int(reusable),
                    "reused_cache_slots": len(reused_slots),
                    "reused_cache_slot_indices": reused_slots[:64],
                    "invalidated_cache_slots": len(invalidated_slots),
                    "invalidated_cache_slot_indices": invalidated_slots[:64],
                    "first_affected_token": first_affected,
                    "affected_cache_range": affected_range,
                    "affected_cache_range_tokens": (affected_range[1] - affected_range[0]) if affected_range else 0,
                    "recompute_tokens": max(0, new_len - reusable) if first_affected is not None else 0,
                    "labels": {
                        "cache": "derived preview against the current live session cache at the bound revision; applying later may invalidate more if state changed",
                        "reuse": "prefix reuse requires identical token id and effective position at each index; cache slots beyond the first change are invalidated",
                    },
                }
        except Exception as exc:
            cache_preview = {
                "unavailable": True,
                "reason": f"{type(exc).__name__}: {exc}",
                "labels": {"cache": "cache preview unavailable; session state could not be read"},
            }
    return {
        "schema": TEXT_SCHEMA,
        "version": TEXT_VERSION,
        "baseline_present": baseline is not None,
        "retokenization": retokenization,
        "cost": cost,
        "cache": cache_preview,
        "labels": {
            "preview": "read-only derived preview; nothing is committed to the live session",
            "boundaries": "char/byte offsets are rendered-text coordinates; source identity uses source-local message/raw spans",
        },
    }


# ----------------------------------------------------------------- workspace
def _blank_summary(ws: "TextWorkspace") -> dict[str, Any]:
    return ws.summary()


class TextWorkspace:
    """Reversible sandbox state layered over the installed tokenizer.

    The workspace owns a compose spec, a special policy, merge overrides and
    token-level forced id/position overrides.  Every edit keeps a previous
    snapshot for undo/redo; reset restores the initial state.  Installed assets
    are never written.
    """

    def __init__(
        self,
        *,
        workspace_id: str,
        compose: Mapping[str, Any] | None,
        tok: Any | None = None,
        model_vocab_size: int | None = None,
        parent: Mapping[str, Any] | None = None,
        branch_key: str | None = None,
    ):
        self.workspace_id = str(workspace_id)
        self.tok_helper = tok
        initial_compose = R.resolve_compose_spec(None, compose=dict(compose or {"mode": "raw", "raw": ""}))
        self.initial_state: dict[str, Any] = {
            "compose": copy.deepcopy(initial_compose),
            "special_policy": "installed",
            "merge_overrides": [],
            "token_overrides": [],
        }
        self.state: dict[str, Any] = copy.deepcopy(self.initial_state)
        self.model_vocab_size = model_vocab_size
        self.parent = copy.deepcopy(dict(parent or {}))
        self.branch_key = branch_key
        self.revision = 0
        self.seq = 0
        self.undo_stack: list[dict[str, Any]] = []
        self.redo_stack: list[dict[str, Any]] = []
        self.updated_at = _now()
        self.last_action: str | None = None
        self.created_at = self.updated_at

    # ------------------------------------------------------------- inspection
    def inspection(self) -> dict[str, Any]:
        return inspect_compose(
            self.tok_helper,
            self.state["compose"],
            model_vocab_size=self.model_vocab_size,
            special_policy=self.state["special_policy"],
            merge_overrides=self.state["merge_overrides"],
            token_overrides=self.state["token_overrides"],
        )

    def _inspect_with(self, tok: Any, model_vocab_size: int | None, state: Mapping[str, Any]) -> dict[str, Any]:
        return inspect_compose(
            tok,
            state.get("compose"),
            model_vocab_size=model_vocab_size if model_vocab_size is not None else self.model_vocab_size,
            special_policy=state.get("special_policy", "installed"),
            merge_overrides=state.get("merge_overrides", []),
            token_overrides=state.get("token_overrides", []),
        )

    def summary(self, *, tok: Any | None = None) -> dict[str, Any]:
        return {
            "schema": TEXT_SCHEMA,
            "version": TEXT_VERSION,
            "workspace_id": self.workspace_id,
            "active": bool(self.undo_stack or self.state != self.initial_state or self.revision > 0),
            "revision": int(self.revision),
            "seq": int(self.seq),
            "branch_key": self.branch_key,
            "parent": copy.deepcopy(self.parent),
            "compose": copy.deepcopy(self.state["compose"]),
            "special_policy": self.state["special_policy"],
            "merge_overrides": copy.deepcopy(self.state["merge_overrides"]),
            "token_overrides": copy.deepcopy(self.state["token_overrides"]),
            "undo_count": len(self.undo_stack),
            "redo_count": len(self.redo_stack),
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "sandbox": "reversible workspace snapshot; installed tokenizer files and Tok.merge_rank are never modified",
                "branch": "workspace is bound to its parent control/branch; edits are isolated from other branches/sessions until explicitly applied",
            },
        }

    def _ensure_tok(self, tok: Any) -> None:
        if self.tok_helper is None:
            self.tok_helper = tok

    # ------------------------------------------------------------ op compile
    def _candidate_state(self, tok: Any, op: str, params: Mapping[str, Any] | None, *, model_vocab_size: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (candidate_state, meta) without mutating the workspace."""
        self._ensure_tok(tok)
        p = dict(params or {})
        state = copy.deepcopy(self.state)
        meta: dict[str, Any] = {"op": op}
        op_s = str(op or "").strip().lower()
        if op_s == "edit_span":
            meta.update(self._op_edit_span(state, p))
        elif op_s in ("edit_template", "template"):
            meta.update(self._op_edit_template(state, p))
        elif op_s in ("edit_role", "role"):
            meta.update(self._op_edit_role(state, p))
        elif op_s in ("set_special_policy", "special_policy"):
            meta.update(self._op_special_policy(state, p))
        elif op_s in ("merge_override", "merge_overrides"):
            meta.update(self._op_merge_override(state, p, tok))
        elif op_s in ("force_id", "force_token_id"):
            meta.update(self._op_token_override(state, p, "force_id"))
        elif op_s in ("set_position", "position"):
            meta.update(self._op_token_override(state, p, "set_position"))
        elif op_s in ("remove_token_override", "clear_token_override"):
            meta.update(self._op_remove_token_override(state, p))
        elif op_s in ("undo", "redo", "reset"):
            meta["server_history_op"] = op_s
        else:
            raise _err("invalid_request", f"unknown text workspace operation {op!r}", reason="unknown_text_op", op=op, allowed=self.allowed_ops())
        return state, meta

    def allowed_ops(self) -> list[str]:
        return [
            "edit_span", "edit_template", "edit_role", "set_special_policy",
            "merge_override", "force_id", "set_position", "remove_token_override",
            "undo", "redo", "reset",
        ]

    def _op_edit_span(self, state: dict[str, Any], p: Mapping[str, Any]) -> dict[str, Any]:
        source = p.get("source", p.get("source_text"))
        if source is None and p.get("message_index") is not None:
            mi = p.get("message_index")
            if isinstance(mi, bool) or not isinstance(mi, int):
                raise _err("invalid_request", "message_index must be an integer", reason="invalid_source_identity")
            source = f"message:{mi}"
        if not isinstance(source, str) or not source:
            raise _err("invalid_request", "edit_span requires a source identity such as 'raw' or 'message:0'", reason="missing_source_identity")
        start = p.get("start")
        end = p.get("end")
        if isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
            raise _err("invalid_request", "edit_span start/end must be integers", reason="invalid_span")
        if start < 0 or end < start:
            raise _err("invalid_request", f"invalid span [{start}, {end})", reason="invalid_span", start=start, end=end)
        replacement = p.get("text", p.get("replacement", ""))
        if not isinstance(replacement, str):
            raise _err("invalid_request", "edit_span replacement must be a string", reason="invalid_replacement")
        compose = state["compose"]
        if source == "raw" or source == "rendered_raw":
            if compose.get("mode") != "raw":
                raise _err("invalid_request", "source 'raw' is only available in raw mode", reason="source_not_found", source=source)
            base = str(compose.get("raw", ""))
            if end > len(base):
                raise _err("invalid_request", f"span [{start}, {end}) is outside raw length {len(base)}", reason="span_out_of_bounds", source=source, start=start, end=end, source_length=len(base))
            compose["raw"] = base[:start] + replacement + base[end:]
            old_text = base[start:end]
            source_span = [start, end]
            message_index = None
            role = "raw"
        elif source.startswith("message:"):
            try:
                idx = int(source.split(":", 1)[1])
            except Exception:
                raise _err("invalid_request", f"invalid message source {source!r}", reason="invalid_source_identity", source=source)
            msgs = compose.get("messages") or []
            if idx < 0 or idx >= len(msgs):
                raise _err("invalid_request", f"message index {idx} not found (compose has {len(msgs)} message(s))", reason="source_not_found", source=source, message_count=len(msgs))
            base = str(msgs[idx].get("content", ""))
            if end > len(base):
                raise _err("invalid_request", f"span [{start}, {end}) is outside message:{idx} length {len(base)}", reason="span_out_of_bounds", source=source, start=start, end=end, source_length=len(base))
            msgs[idx] = {**msgs[idx], "content": base[:start] + replacement + base[end:]}
            compose["messages"] = msgs
            old_text = base[start:end]
            source_span = [start, end]
            message_index = idx
            role = msgs[idx].get("role")
        else:
            raise _err("invalid_request", f"unknown source identity {source!r}; use 'raw' or 'message:<index>'", reason="invalid_source_identity", source=source)
        expected = p.get("expected_text")
        if expected is not None and str(expected) != old_text:
            raise _err(
                "stale",
                f"source span {source}@[{start},{end}) no longer holds the expected text",
                status=409,
                reason="span_text_mismatch",
                source=source,
                source_span=[start, end],
                expected=expected,
                actual=old_text,
            )
        return {
            "source": source,
            "source_span": source_span,
            "message_index": message_index,
            "role": role,
            "replaced_text": old_text,
            "replacement": replacement,
            "old_length": len(old_text),
            "new_length": len(replacement),
        }

    def _op_edit_template(self, state: dict[str, Any], p: Mapping[str, Any]) -> dict[str, Any]:
        tmpl = p.get("template", p)
        if isinstance(tmpl, Mapping) and "template" in tmpl and isinstance(tmpl.get("template"), Mapping):
            tmpl = tmpl["template"]
        if not isinstance(tmpl, Mapping):
            raise _err("invalid_request", "edit_template requires a template object", reason="invalid_template")
        allowed = set(TEMPLATE_KEYS) | {"reset"}
        unknown = set(tmpl.keys()) - allowed
        if unknown:
            raise _err("invalid_request", f"unknown template field(s): {', '.join(sorted(unknown))}", reason="unknown_template_field", fields=sorted(unknown))
        compose = state["compose"]
        if compose.get("mode") != "chat":
            raise _err("invalid_request", "template edits require chat mode", reason="template_requires_chat")
        current = copy.deepcopy(compose.get("template") or {})
        if tmpl.get("reset"):
            compose["template"] = None
            return {"template": None, "reset": True}
        cleaned: dict[str, Any] = {}
        for k, v in tmpl.items():
            if k == "reset":
                continue
            if k == "generation_prompt":
                if not isinstance(v, bool):
                    raise _err("invalid_request", "template.generation_prompt must be a boolean", reason="invalid_template_field", field=k)
                cleaned[k] = v
            elif k == "default_system":
                if v is None:
                    cleaned[k] = ""
                elif isinstance(v, str):
                    cleaned[k] = v
                else:
                    raise _err("invalid_request", "template.default_system must be a string", reason="invalid_template_field", field=k)
            else:
                if not isinstance(v, str):
                    raise _err("invalid_request", f"template.{k} must be a string", reason="invalid_template_field", field=k)
                cleaned[k] = v
        current.update(cleaned)
        compose["template"] = current
        return {"template_patch": cleaned, "template": copy.deepcopy(current)}

    def _op_edit_role(self, state: dict[str, Any], p: Mapping[str, Any]) -> dict[str, Any]:
        compose = state["compose"]
        if compose.get("mode") != "chat":
            raise _err("invalid_request", "role edits require chat mode", reason="role_requires_chat")
        idx = p.get("message_index", p.get("index"))
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise _err("invalid_request", "edit_role requires an integer message_index", reason="invalid_message_index")
        msgs = compose.get("messages") or []
        if idx < 0 or idx >= len(msgs):
            raise _err("invalid_request", f"message index {idx} not found (compose has {len(msgs)} message(s))", reason="message_index_out_of_bounds", message_index=idx, message_count=len(msgs))
        role = p.get("role")
        if not isinstance(role, str) or not role.strip() or len(role) > 64:
            raise _err("invalid_request", "role must be a non-empty string (<= 64 chars)", reason="invalid_role")
        old_role = msgs[idx].get("role")
        msgs[idx] = {**msgs[idx], "role": role}
        compose["messages"] = msgs
        return {"message_index": idx, "old_role": old_role, "role": role}

    def _op_special_policy(self, state: dict[str, Any], p: Mapping[str, Any]) -> dict[str, Any]:
        policy = p.get("policy", p.get("special_policy"))
        if policy not in SPECIAL_POLICIES:
            raise _err("invalid_request", f"unknown special policy {policy!r}; allowed: {', '.join(SPECIAL_POLICIES)}", reason="invalid_special_policy", policy=policy)
        old = state["special_policy"]
        state["special_policy"] = policy
        return {"old_policy": old, "policy": policy}

    def _op_merge_override(self, state: dict[str, Any], p: Mapping[str, Any], tok: Any) -> dict[str, Any]:
        raw_override = p.get("override")
        if raw_override is None:
            raw_override = {k: v for k, v in p.items() if k not in ("override",)}
        existing = list(state.get("merge_overrides") or [])
        # Allow direct list replacement for preview/testing.
        if p.get("overrides") is not None:
            candidate = normalize_merge_overrides(tok, p.get("overrides"))
        else:
            candidate = list(existing)
            op_raw = str(raw_override.get("op") or raw_override.get("mode") or ("disable" if "rank" not in raw_override else "set_rank")).strip().lower()
            if op_raw in ("remove", "clear", "reset_override", "undo_override"):
                pair = _norm_pair(raw_override.get("pair"))
                candidate = [
                    o for o in candidate
                    if [str(x) for x in (o.get("pair") or [])] != [pair[0], pair[1]]
                ]
            else:
                if "pair" not in raw_override:
                    raise _err("invalid_request", "merge_override requires a [left, right] pair", reason="missing_merge_pair")
                if op_raw == "rank":
                    raw_override = {**raw_override, "op": "set_rank"}
                candidate = candidate + [dict(raw_override)]
                candidate = normalize_merge_overrides(tok, candidate)
        report = merge_override_report(tok, candidate)
        state["merge_overrides"] = copy.deepcopy(report["active_overrides"])
        return {
            "merge_overrides": copy.deepcopy(state["merge_overrides"]),
            "compatibility": copy.deepcopy(report["compatibility"]),
            "override_count": len(state["merge_overrides"]),
        }

    def _op_token_override(self, state: dict[str, Any], p: Mapping[str, Any], kind: str) -> dict[str, Any]:
        existing = list(state.get("token_overrides") or [])
        if p.get("overrides") is not None:
            # Candidate list replacement; still validated against candidate encoding later.
            state["token_overrides"] = copy.deepcopy(list(p.get("overrides") or []))
            return {"token_overrides": copy.deepcopy(state["token_overrides"])}
        idx = p.get("token_index", p.get("index"))
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise _err("invalid_request", f"{kind} requires an integer token_index", reason="invalid_token_index", token_index=idx)
        if idx < 0:
            raise _err("invalid_request", "token_index must be >= 0", reason="invalid_token_index", token_index=idx)
        # Remove previous override of same kind on this token.
        candidate = [
            o for o in existing
            if not (int(o.get("token_index", -1)) == idx and str(o.get("kind")) == kind)
        ]
        if kind == "force_id":
            if "id" not in p:
                raise _err("invalid_request", "force_id requires an integer id", reason="missing_token_id")
            candidate.append({"kind": "force_id", "token_index": idx, "id": p.get("id")})
        else:
            candidate.append({"kind": "set_position", "token_index": idx, "position": p.get("position")})
        state["token_overrides"] = candidate
        return {"token_overrides": copy.deepcopy(candidate)}

    def _op_remove_token_override(self, state: dict[str, Any], p: Mapping[str, Any]) -> dict[str, Any]:
        idx = p.get("token_index", p.get("index"))
        kind = p.get("kind")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise _err("invalid_request", "remove_token_override requires an integer token_index", reason="invalid_token_index")
        existing = list(state.get("token_overrides") or [])
        kept = [
            o for o in existing
            if not (int(o.get("token_index", -1)) == idx and (kind is None or str(o.get("kind")) == str(kind)))
        ]
        if len(kept) == len(existing):
            raise _err("invalid_request", "no matching token override to remove", reason="token_override_not_found", token_index=idx, kind=kind)
        state["token_overrides"] = kept
        return {"removed": len(existing) - len(kept), "token_overrides": copy.deepcopy(kept)}

    # ------------------------------------------------------------- execution
    def preview(self, tok: Any, op: str, params: Mapping[str, Any] | None, *, session: Any | None = None, session_matches_baseline: bool | None = None) -> dict[str, Any]:
        self._ensure_tok(tok)
        op_s = str(op or "").strip().lower()
        if op_s in ("undo", "redo", "reset"):
            return self._preview_history(tok, op_s, session=session, session_matches_baseline=session_matches_baseline)
        baseline = self._inspect_with(tok, self.model_vocab_size, self.state)
        candidate_state, meta = self._candidate_state(tok, op_s, params, model_vocab_size=self.model_vocab_size)
        candidate = self._inspect_with(tok, self.model_vocab_size, candidate_state)
        edit_region = None
        if op_s == "edit_span":
            # Map source span to rendered spans in baseline/candidate for honest boundary preview.
            edit_region = self._edit_region_for(baseline, candidate, meta)
        preview = build_preview(
            baseline=baseline,
            candidate=candidate,
            session=session,
            edit_region=edit_region,
            session_matches_baseline=session_matches_baseline,
        )
        preview["op"] = op_s
        preview["op_meta"] = copy.deepcopy(meta)
        preview["candidate_state"] = {
            "compose": copy.deepcopy(candidate_state["compose"]),
            "special_policy": candidate_state["special_policy"],
            "merge_overrides": copy.deepcopy(candidate_state["merge_overrides"]),
            "token_overrides": copy.deepcopy(candidate_state["token_overrides"]),
        }
        preview["candidate"] = candidate
        preview["baseline"] = baseline
        preview["workspace_revision"] = int(self.revision)
        preview["workspace_id"] = self.workspace_id
        preview["read_only_preview"] = True
        return preview

    def _edit_region_for(self, baseline: Mapping[str, Any], candidate: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any] | None:
        source = meta.get("source")
        span = meta.get("source_span")
        if not isinstance(span, list) or len(span) != 2:
            return None
        repl_len = len(str(meta.get("replacement", "")))
        def rendered_span(insp: Mapping[str, Any], *, after: bool) -> list[int] | None:
            for seg in insp.get("source_segments", []) or []:
                if seg.get("source") == source and not seg.get("template") and seg.get("kind") != "template":
                    base = int(seg["start"]) + int(span[0])
                    return [base, base + repl_len] if after else [base, int(seg["start"]) + int(span[1])]
            if source == "raw":
                for seg in insp.get("source_segments", []) or []:
                    if seg.get("source") == "raw":
                        base = int(seg["start"]) + int(span[0])
                        return [base, base + repl_len] if after else [base, int(seg["start"]) + int(span[1])]
            return None
        old = rendered_span(baseline, after=False)
        new = rendered_span(candidate, after=True)
        if source in ("raw",) and baseline.get("mode") == "raw":
            old = [int(span[0]), int(span[1])]
        if source in ("raw",) and candidate.get("mode") == "raw":
            new = [int(span[0]), int(span[0]) + repl_len]
        return {
            "source": source,
            "source_span": list(span),
            "replaced_text": meta.get("replaced_text"),
            "replacement": meta.get("replacement"),
            "rendered_before": old,
            "rendered_after": new,
        }

    def _preview_history(self, tok: Any, op: str, *, session: Any | None = None, session_matches_baseline: bool | None = None) -> dict[str, Any]:
        baseline = self._inspect_with(tok, self.model_vocab_size, self.state)
        if op == "undo":
            if not self.undo_stack:
                raise _err("invalid_transition", "nothing to undo in text workspace", status=409, reason="undo_empty")
            state = copy.deepcopy(self.undo_stack[-1])
        elif op == "redo":
            if not self.redo_stack:
                raise _err("invalid_transition", "nothing to redo in text workspace", status=409, reason="redo_empty")
            state = copy.deepcopy(self.redo_stack[-1])
        else:
            state = copy.deepcopy(self.initial_state)
        candidate = self._inspect_with(tok, self.model_vocab_size, state)
        preview = build_preview(baseline=baseline, candidate=candidate, session=session, session_matches_baseline=session_matches_baseline)
        preview.update({
            "op": op,
            "op_meta": {"history_op": op},
            "candidate_state": {
                "compose": copy.deepcopy(state["compose"]),
                "special_policy": state["special_policy"],
                "merge_overrides": copy.deepcopy(state["merge_overrides"]),
                "token_overrides": copy.deepcopy(state["token_overrides"]),
            },
            "candidate": candidate,
            "baseline": baseline,
            "workspace_revision": int(self.revision),
            "workspace_id": self.workspace_id,
            "read_only_preview": True,
        })
        return preview

    def apply(self, tok: Any, op: str, params: Mapping[str, Any] | None, *, session: Any | None = None, session_matches_baseline: bool | None = None) -> dict[str, Any]:
        self._ensure_tok(tok)
        op_s = str(op or "").strip().lower()
        if op_s in ("undo", "redo", "reset"):
            if op_s == "undo":
                if not self.undo_stack:
                    raise _err("invalid_transition", "nothing to undo in text workspace", status=409, reason="undo_empty")
            elif op_s == "redo":
                if not self.redo_stack:
                    raise _err("invalid_transition", "nothing to redo in text workspace", status=409, reason="redo_empty")
            before_state = copy.deepcopy(self.state)
            baseline = self._inspect_with(tok, self.model_vocab_size, before_state)
            if op_s == "undo":
                nxt = self.undo_stack.pop()
                self.redo_stack.append(before_state)
                if len(self.redo_stack) > MAX_UNDO:
                    self.redo_stack.pop(0)
                self.state = nxt
            elif op_s == "redo":
                nxt = self.redo_stack.pop()
                self.undo_stack.append(before_state)
                if len(self.undo_stack) > MAX_UNDO:
                    self.undo_stack.pop(0)
                self.state = nxt
            else:
                self.undo_stack.append(before_state)
                if len(self.undo_stack) > MAX_UNDO:
                    self.undo_stack.pop(0)
                self.redo_stack.clear()
                self.state = copy.deepcopy(self.initial_state)
            self.revision += 1
            self.updated_at = _now()
            self.last_action = op_s
            candidate = self._inspect_with(tok, self.model_vocab_size, self.state)
            pv = build_preview(
                baseline=baseline, candidate=candidate, session=session,
                session_matches_baseline=session_matches_baseline,
            )
            pv.update({
                "op": op_s,
                "op_meta": {"history_op": op_s},
                "workspace_revision": int(self.revision),
                "workspace_id": self.workspace_id,
                "read_only_preview": False,
                "candidate": candidate,
                "baseline": baseline,
            })
            return self._commit_result(
                tok, op_s, {"history_op": op_s}, session=session,
                session_matches_baseline=session_matches_baseline,
                preview=pv, baseline=baseline,
            )

        # Validate candidate fully before mutating (atomic on failure).
        baseline = self._inspect_with(tok, self.model_vocab_size, self.state)
        candidate_state, meta = self._candidate_state(tok, op_s, params, model_vocab_size=self.model_vocab_size)
        candidate = self._inspect_with(tok, self.model_vocab_size, candidate_state)
        edit_region = self._edit_region_for(baseline, candidate, meta) if op_s == "edit_span" else None
        preview = build_preview(
            baseline=baseline,
            candidate=candidate,
            session=session,
            edit_region=edit_region,
            session_matches_baseline=session_matches_baseline,
        )
        old_state = copy.deepcopy(self.state)
        self.state = candidate_state
        self.undo_stack.append(old_state)
        if len(self.undo_stack) > MAX_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.seq += 1
        self.revision += 1
        self.updated_at = _now()
        self.last_action = op_s
        preview.update({
            "op": op_s,
            "op_meta": copy.deepcopy(dict(meta)),
            "workspace_revision": int(self.revision),
            "workspace_id": self.workspace_id,
            "read_only_preview": False,
            "candidate": candidate,
            "baseline": baseline,
        })
        result = self._commit_result(
            tok, op_s, meta, session=session, session_matches_baseline=session_matches_baseline,
            preview=preview, baseline=baseline,
        )
        return result

    def _commit_result(self, tok: Any, op: str, meta: Mapping[str, Any], *, session: Any | None = None, session_matches_baseline: bool | None = None, preview: Mapping[str, Any] | None = None, baseline: Mapping[str, Any] | None = None) -> dict[str, Any]:
        inspection = self._inspect_with(tok, self.model_vocab_size, self.state)
        out = {
            "schema": TEXT_SCHEMA,
            "version": TEXT_VERSION,
            "ok": True,
            "op": op,
            "op_meta": copy.deepcopy(dict(meta)),
            "workspace_id": self.workspace_id,
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "inspection": inspection,
            "inspection_tracks": inspection.get("tracks"),
            "session_revision": int(getattr(session, "revision", 0)) if session is not None else None,
        }
        if preview is not None:
            out["preview"] = copy.deepcopy(dict(preview))
        if baseline is not None:
            out["baseline"] = copy.deepcopy(dict(baseline))
        return out


# --------------------------------------------------------- v1 sandbox manager
class TextSandboxManager:
    """Branch-isolated, idempotent command manager for text sandboxes (v1 + Tokens/ContextPanel)."""

    def __init__(self, session: Any, tok: Any, model: Any | None = None):
        self.s = session
        self.tok = tok
        self.model = model
        self.model_vocab_size = int(getattr(model, "V", getattr(tok, "size", 0))) if model is None else int(model.V)
        self._workspaces: "OrderedDict[str, TextWorkspace]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}
        self._lock = getattr(session, "lock", None)
        self._seq = 0

    def _key_for_branch(self) -> str:
        with self.s.lock:
            bid = getattr(self.s, "branch", None)
            return f"v1:branch:{bid}"

    def _parent(self) -> dict[str, Any]:
        with self.s.lock:
            return {
                "kind": "v1_session",
                "branch_key": self._key_for_branch(),
                "branch": getattr(self.s, "branch", None),
                "run_id": getattr(self.s, "run_id", None),
                "session_revision": int(getattr(self.s, "revision", 0)),
                "control_id": None,
            }

    def workspace_for_current_branch(self) -> TextWorkspace:
        key = self._key_for_branch()
        ws = self._workspaces.get(key)
        if ws is None:
            with self.s.lock:
                compose = copy.deepcopy(getattr(self.s, "compose", {"mode": "raw", "raw": ""}))
            ws = TextWorkspace(
                workspace_id=f"textws-v1-{key}",
                compose=compose,
                tok=self.tok,
                model_vocab_size=self.model_vocab_size,
                parent=self._parent(),
                branch_key=key,
            )
            self._workspaces[key] = ws
            self._commands[ws.workspace_id] = OrderedDict()
            while len(self._workspaces) > 32:
                old_key, _old = self._workspaces.popitem(last=False)
        return ws

    def _ws_for_id(self, workspace_id: str | None) -> TextWorkspace:
        if not workspace_id:
            return self.workspace_for_current_branch()
        for ws in self._workspaces.values():
            if ws.workspace_id == workspace_id:
                return ws
        raise _err("not_found", f"unknown text workspace {workspace_id}", status=404, reason="unknown_workspace", workspace_id=workspace_id)

    def _session_matches_baseline(self, ws: TextWorkspace, inspection: Mapping[str, Any]) -> bool:
        with self.s.lock:
            ids = [int(t["id"]) for t in getattr(self.s, "ctx", [])]
            return ids == [int(x) for x in inspection.get("ids", [])]

    def state(self, workspace_id: str | None = None, *, include_preview: bool = True) -> dict[str, Any]:
        with self.s.lock:
            ws = self._ws_for_id(workspace_id)
            inspection = ws.inspection()
            matches = self._session_matches_baseline(ws, inspection)
            out = {
                "schema": TEXT_SCHEMA,
                "version": TEXT_VERSION,
                "ok": True,
                "workspace": ws.summary(),
                "inspection": inspection,
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "baseline_matches_session": bool(matches),
                "profile": self.tok.profile() if hasattr(self.tok, "profile") else {},
                "labels": {
                    "state": "v1 branch-scoped sandbox state; read-only until an explicit command/apply",
                    "session": "live v1 session state bound to the returned revision; branch checkouts get separate workspaces",
                },
            }
            if include_preview:
                out["preview"] = {
                    "retokenization": {
                        "prefix_tokens": len(inspection["ids"]),
                        "changed_before": [],
                        "changed_after": [],
                        "changed_count_before": 0,
                        "changed_count_after": 0,
                        "boundary_changed": False,
                        "neighbor_retokenized": False,
                        "neighbor_tokens": [],
                        "edit_region": None,
                        "labels": {"state": "no pending edit; current workspace state"},
                    },
                    "cost": {
                        "tokens_before": len(inspection["ids"]),
                        "tokens_after": len(inspection["ids"]),
                        "delta_tokens": 0,
                        "chars_before": len(inspection["rendered_text"]),
                        "chars_after": len(inspection["rendered_text"]),
                        "delta_chars": 0,
                        "utf8_bytes_before": len(inspection["rendered_text"].encode("utf-8")),
                        "utf8_bytes_after": len(inspection["rendered_text"].encode("utf-8")),
                        "delta_utf8_bytes": 0,
                        "reused_prefix_tokens": 0,
                        "changed_tokens_before": 0,
                        "changed_tokens_after": 0,
                        "retokenized_tokens": 0,
                        "neighbor_retokenized": False,
                    },
                    "cache": build_preview(baseline=inspection, candidate=inspection, session=self.s, session_matches_baseline=matches).get("cache"),
                    "session_matches_baseline": bool(matches),
                    "labels": {"state": "current workspace inspection; no pending candidate"},
                }
            return out

    def preview(self, op: str, params: Mapping[str, Any] | None = None, *, workspace_id: str | None = None) -> dict[str, Any]:
        with self.s.lock:
            ws = self._ws_for_id(workspace_id)
            inspection_now = ws.inspection()
            matches = self._session_matches_baseline(ws, inspection_now)
            try:
                pv = ws.preview(self.tok, op, params or {}, session=self.s, session_matches_baseline=matches)
            except TextError:
                raise
            pv.update({
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "profile": self.tok.profile() if hasattr(self.tok, "profile") else {},
            })
            return pv

    def command(self, req: Mapping[str, Any]) -> dict[str, Any]:
        command_id = str(req.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for idempotent sandbox commands", reason="missing_command_id")
        op = str(req.get("op") or "").strip().lower()
        params = req.get("params") if isinstance(req.get("params"), Mapping) else {
            k: v for k, v in req.items() if k not in ("command_id", "op", "params", "expected_revision", "workspace_id", "expected_session_revision")
        }
        workspace_id = req.get("workspace_id")
        expected_revision = req.get("expected_revision")
        expected_session_revision = req.get("expected_session_revision")
        with self.s.lock:
            ws = self._ws_for_id(workspace_id)
            fp_payload = {
                "op": op,
                "params": copy.deepcopy(dict(params)),
                "workspace_id": ws.workspace_id,
                "expected_revision": expected_revision,
                "expected_session_revision": expected_session_revision,
            }
            fp = _canonical(fp_payload)
            log = self._commands.setdefault(ws.workspace_id, OrderedDict())
            if command_id in log:
                old_fp, stored = log[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different text sandbox request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            if expected_revision is not None and int(expected_revision) != int(ws.revision):
                raise _err(
                    "stale",
                    f"expected workspace revision {expected_revision} does not match current workspace revision {ws.revision}",
                    status=409,
                    reason="workspace_revision_mismatch",
                    workspace_revision=int(ws.revision),
                    expected_revision=expected_revision,
                )
            if expected_session_revision is not None and int(expected_session_revision) != int(self.s.revision):
                raise _err(
                    "stale",
                    f"expected session revision {expected_session_revision} does not match live session revision {self.s.revision}",
                    status=409,
                    reason="session_revision_mismatch",
                    session_revision=int(self.s.revision),
                    expected_revision=expected_session_revision,
                )
            matches = self._session_matches_baseline(ws, ws.inspection())
            if op == "apply_to_context":
                out = self._apply_to_context(ws, expected_session_revision)
                out["command"] = {"id": command_id, "replayed": False}
                log[command_id] = (fp, copy.deepcopy(out))
                while len(log) > 256:
                    log.popitem(last=False)
                return out
            out = ws.apply(self.tok, op, params, session=self.s, session_matches_baseline=matches)
            out["session_revision"] = int(self.s.revision)
            out["session_run_id"] = self.s.run_id
            out["session_branch"] = self.s.branch
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["command"] = {"id": command_id, "replayed": False}
            log[command_id] = (fp, copy.deepcopy(out))
            while len(log) > 256:
                log.popitem(last=False)
            return out

    def reset_from_session(self, command_id: str, *, expected_revision: Any = None) -> dict[str, Any]:
        """Create a fresh branch-scoped workspace from the current live v1 compose."""
        command_id = str(command_id or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars)", reason="missing_command_id")
        with self.s.lock:
            key = self._key_for_branch()
            old = self._workspaces.pop(key, None)
            if old is not None:
                self._commands.pop(old.workspace_id, None)
            compose = {k: copy.deepcopy(v) for k, v in getattr(self.s, "compose", {}).items() if k in ("mode", "messages", "raw", "template")}
            ws = TextWorkspace(
                workspace_id=f"textws-v1-{key}",
                compose=compose,
                tok=self.tok,
                model_vocab_size=self.model_vocab_size,
                parent=self._parent(),
                branch_key=key,
            )
            self._workspaces[key] = ws
            self._commands[ws.workspace_id] = OrderedDict()
            out = self.command({
                "command_id": command_id,
                "workspace_id": ws.workspace_id,
                "expected_revision": expected_revision if expected_revision is not None else 0,
                "op": "set_special_policy",
                "params": {"policy": "installed"},
            })
            out["reset_to_session"] = True
            out["session_revision"] = int(self.s.revision)
            out["session_branch"] = self.s.branch
            return out

    def _apply_to_context(self, ws: TextWorkspace, expected_session_revision: Any) -> dict[str, Any]:
        # Called under session lock; only explicit command path mutates v1 session.
        if expected_session_revision is not None and int(expected_session_revision) != int(self.s.revision):
            raise _err("stale", "session revision changed before applying text context", status=409, reason="session_revision_mismatch")
        inspection = ws.inspection()
        ids = [self.tok.validate_id(int(t["id"])) for t in inspection["tokens"]]
        if hasattr(self.s, "m"):
            V = int(getattr(self.s.m, "V", 0) or 0)
            if V <= 0:
                raise _err("invalid_request", "model vocabulary size unavailable for safe context apply", reason="invalid_token_id")
            for i, tid in enumerate(ids):
                if tid < 0 or tid >= V:
                    raise _err("invalid_request", f"token id {tid} at index {i} is outside model vocabulary [0, {V})", reason="invalid_token_id", token_index=i, id=tid, embeddings_size=V)
        before = {
            "revision": int(self.s.revision),
            "sequence": self.s.sequence_fingerprint(),
            "context_length": len(self.s.ctx),
            "cache_slots": len(self.s.cache.meta),
        }
        self.s.compose = copy.deepcopy(ws.state["compose"])
        self.s.set_ids(ids)
        ctx = [dict(t) for t in self.s.ctx]
        for ov in ws.state.get("token_overrides", []):
            if str(ov.get("kind")) == "set_position":
                idx = int(ov["token_index"])
                if 0 <= idx < len(ctx):
                    ctx[idx]["pos"] = ov.get("position")
        # Commit positions atomically (synchronize branch/cache from a distinct copy).
        self.s.commit(ctx)
        after = {
            "revision": int(self.s.revision),
            "sequence": self.s.sequence_fingerprint(),
            "context_length": len(self.s.ctx),
            "cache_slots": len(self.s.cache.meta),
            "hits": int(self.s.cache.hits),
            "misses": int(self.s.cache.misses),
        }
        ws.parent = {**ws.parent, "session_revision": int(self.s.revision)}
        return {
            "schema": TEXT_SCHEMA,
            "version": TEXT_VERSION,
            "ok": True,
            "op": "apply_to_context",
            "workspace_id": ws.workspace_id,
            "workspace": ws.summary(),
            "workspace_revision": int(ws.revision),
            "inspection": inspection,
            "applied": {
                "before": before,
                "after": after,
                "token_count": len(ids),
                "changed": bool(before["sequence"] != after["sequence"] or before["revision"] != after["revision"]),
                "used_sandbox_token_ids": True,
                "labels": {
                    "context": "explicitly applied sandbox token ids/positions to the live v1 branch; cache reconciled by Session.commit",
                    "reversible": "revert with a context edit or undo workspace state before applying again; installed tokenizer assets remain untouched",
                },
            },
            "session_revision": int(self.s.revision),
            "session_run_id": self.s.run_id,
            "session_branch": self.s.branch,
            "session_sequence": self.s.sequence_fingerprint(),
            "cache_version": int(self.s.cache.version),
        }
