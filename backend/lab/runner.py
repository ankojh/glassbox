"""Resumable forward-pass continuations and staged session passes.

One generator per pass is the single continuation: it pauses immediately after
each operation boundary and keeps its live tensors in its frame.  ``Model.forward``
drains the same generator for v1 speed without retaining step history;
``Model.start_forward`` and ``Session.start_pending`` expose stepping.

Session effects (KV cache append, cache-hit/miss counters, recompute eviction)
are staged privately and committed only when the pass completes.  Aborting or
invalidating a suspended pass closes the generator, drops staged references and
leaves context, weights, RNG and cache untouched.  A suspended pass is invalidated
whenever the session revision/compute revision or cache state changes, even if a
new context happens to reuse the same token/row addresses.
"""
from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from .sampler import SamplerContinuation


@dataclass(frozen=True)
class ForwardStep:
    """Metadata at a real operation boundary; never holds a tensor reference."""

    index: int
    operation: str
    slot: int
    source_layer: int
    occurrence: int
    address: str | None
    dtype: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    input_parents: tuple[str, ...] = ()
    token_uids: tuple[int, ...] = ()
    metrics: dict[str, Any] | None = None
    rank_probes: dict[str, Any] | None = None
    edit: dict[str, Any] | None = None


@dataclass(frozen=True)
class StageStep:
    """Metadata at a generation-loop stage boundary (no tensor reference)."""

    index: int
    operation: str
    slot: int = -1
    source_layer: int = -1
    occurrence: int = 0
    address: str | None = None
    dtype: str = "metadata"
    axes: tuple[str, ...] = ()
    shape: tuple[int, ...] = ()
    phase: str = "control"
    stage: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------- prompt helpers
_COMPOSE_KEYS = ("mode", "messages", "raw", "template")
_TEMPLATE_KEYS = ("start", "end", "after_role", "after_end", "default_system", "generation_prompt")
UNITS_RE = re.compile(r"\S+|\s+", re.UNICODE)
_BYTE_PIECE_RE = re.compile(r"<0x[0-9A-Fa-f]{2}>")


def decode_appended_token(tok: Any, tid: int, output_ids: list[int], output_text: str) -> dict[str, Any]:
    """Decode one chosen token against the already appended output IDs/text.

    Shared by the stepped decode stage and the ticket-19 sampling outcome trace
    so a preview and a real append report the same token bytes, boundary shift
    and appended text.
    """
    tid = int(tid)
    info = tok.info(tid) if hasattr(tok, "info") else {"id": tid}
    piece = tok.text(tid) if hasattr(tok, "text") else str(info.get("text", ""))
    try:
        decoded_token = tok.decode([tid]) if hasattr(tok, "decode") else piece
    except Exception:
        decoded_token = piece
    new_ids = list(output_ids) + [tid]
    try:
        cumulative = tok.decode(new_ids) if hasattr(tok, "decode") else output_text + piece
    except Exception:
        cumulative = output_text + piece
    prev = str(output_text)
    if cumulative.startswith(prev):
        new_text = cumulative[len(prev):]
        boundary_shift = False
    else:
        new_text = cumulative
        boundary_shift = True
    piece_fallback = bool(_BYTE_PIECE_RE.search(str(info.get("piece", ""))))
    ambiguous_bytes = bool(
        piece_fallback or "\ufffd" in cumulative or "\ufffd" in decoded_token or boundary_shift
    )
    return {
        "token_id": tid,
        "info": copy.deepcopy(info),
        "piece": piece,
        "decoded_token": decoded_token,
        "decoded_text": cumulative,
        "previous_text": prev,
        "new_text": new_text,
        "ambiguous_bytes": ambiguous_bytes,
        "byte_fallback": piece_fallback,
        "decode_boundary_shift": boundary_shift,
        "new_ids": new_ids,
    }


def _token_is_special(tok: Any, tid: int) -> bool:
    try:
        info = tok.info(int(tid)) if hasattr(tok, "info") else {}
        if isinstance(info, dict) and bool(info.get("special")):
            return True
    except Exception:
        pass
    try:
        piece = tok.piece(int(tid)) if hasattr(tok, "piece") else None
        special = getattr(tok, "special", None) or {}
        if piece is not None and isinstance(special, dict) and str(piece) in special:
            return True
        if isinstance(special, dict) and int(tid) in set(int(v) for v in special.values()):
            return True
    except Exception:
        pass
    return False


def tokenizer_stop_ids(tok: Any, *, include_zero_special: bool = True) -> set[int]:
    """Actual tokenizer stop ids for strict decoding paths.

    Always includes the tokenizer's declared ``eos_id`` when valid. Token id 0
    is included only when it is the tokenizer eos_id or tokenizer metadata
    marks it as a special token; an ordinary token id 0 (for example GPT-2's
    ``!``) is not a stop token. Legacy v1 stop decisions still use the historic
    ``{eos_id, 0}`` set unless ``strict_tokenizer_eos=True`` is passed.
    """
    out: set[int] = set()
    size = int(getattr(tok, "size", 0) or 0)

    def _valid(x: Any) -> bool:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            return False
        return size <= 0 or x < size

    eid = getattr(tok, "eos_id", None)
    if _valid(eid):
        out.add(int(eid))
    if include_zero_special and _valid(0) and (eid == 0 or _token_is_special(tok, 0)):
        out.add(0)
    return out


def evaluate_stop_decision(
    tok: Any,
    tid: int,
    cfg: dict[str, Any],
    *,
    output_tokens: list[dict[str, Any]],
    output_text: str,
    generated_count: int,
    max_tokens: int,
    position: float,
    max_positions: int | None,
    strict_tokenizer_eos: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Authoritative stop decision for a token already included in the output state.

    Returns (reason or None to continue, checks). Shared by the stepped stop
    stage and the sampling workbench's derived stop trace. With
    ``strict_tokenizer_eos=True`` the EOS set is tokenizer_stop_ids(tok)
    instead of the historic ``{eos_id, 0}`` assumption (v1 default unchanged).
    """
    tid = int(tid)
    cfg = dict(cfg or {})
    ignore_eos = bool(cfg.get("ignore_eos"))
    if ignore_eos:
        eos_ids: set[int] = set()
    elif strict_tokenizer_eos:
        eos_ids = tokenizer_stop_ids(tok)
    else:
        eos_ids = {getattr(tok, "eos_id", None), 0}
    eos_ids.discard(None)
    stop_strings = [x for x in cfg.get("stop_strings", []) if x]
    pieces_text = "".join(str(t.get("text", "")) for t in output_tokens)
    decoded_text = str(output_text)
    matched_stop = None
    for cand in stop_strings:
        if cand in decoded_text or cand in pieces_text:
            matched_stop = cand
            break
    reason = None
    if tid in eos_ids:
        reason = "eos"
    elif matched_stop is not None:
        reason = "stop_string"
    elif generated_count >= max_tokens:
        reason = "length"
    else:
        if max_positions is not None and float(position) >= max_positions:
            reason = "context_limit"
    checks = {
        "eos": bool(tid in eos_ids),
        "eos_ids": sorted(int(x) for x in eos_ids),
        "ignore_eos": ignore_eos,
        "stop_string": matched_stop,
        "stop_strings": stop_strings,
        "length": bool(generated_count >= max_tokens),
        "max_tokens": int(max_tokens),
        "context_limit": bool(max_positions is not None and float(position) >= int(max_positions)),
        "max_positions": max_positions,
        "token_id": tid,
        "output_count": int(generated_count),
        "output_text": decoded_text,
        "value_kind": "metadata",
    }
    if strict_tokenizer_eos:
        checks["eos_policy"] = "tokenizer_stop_ids"
    return reason, checks


def resolve_compose_spec(
    base: dict[str, Any] | None,
    *,
    prompt: str | None = None,
    prompt_mode: str | None = None,
    compose: dict[str, Any] | None = None,
    template: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge an optional new prompt/compose override over the session compose spec."""
    spec = {k: copy.deepcopy(v) for k, v in (base or {}).items() if k in _COMPOSE_KEYS}
    spec.setdefault("mode", "chat")
    spec.setdefault("messages", [])
    spec.setdefault("raw", "")
    if prompt is not None:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        mode = prompt_mode or "raw"
        if mode not in ("raw", "chat"):
            raise ValueError("prompt_mode must be 'raw' or 'chat'")
        spec["mode"] = mode
        if mode == "raw":
            spec["raw"] = prompt
        else:
            spec["messages"] = [{"role": "user", "content": prompt}]
    if compose is not None:
        if not isinstance(compose, dict):
            raise ValueError("compose must be an object")
        unknown = [k for k in compose if k not in _COMPOSE_KEYS]
        if unknown:
            raise ValueError(f"unknown compose field(s): {', '.join(sorted(unknown))}")
        if "mode" not in compose:
            if "raw" in compose and "messages" not in compose:
                spec["mode"] = "raw"
            elif "messages" in compose and "raw" not in compose:
                spec["mode"] = "chat"
        for k, v in compose.items():
            spec[k] = copy.deepcopy(v)
    if template is not None:
        if not isinstance(template, dict):
            raise ValueError("template must be an object")
        unknown = [k for k in template if k not in _TEMPLATE_KEYS]
        if unknown:
            raise ValueError(f"unknown template field(s): {', '.join(sorted(unknown))}")
        merged = dict(spec.get("template") or {})
        merged.update(copy.deepcopy(template))
        spec["template"] = merged
    mode = spec.get("mode")
    if mode not in ("raw", "chat"):
        raise ValueError("compose mode must be 'raw' or 'chat'")
    if mode == "raw":
        if not isinstance(spec.get("raw", ""), str):
            raise ValueError("compose raw must be a string")
    else:
        msgs = spec.get("messages")
        if not isinstance(msgs, list):
            raise ValueError("compose messages must be a list")
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                raise ValueError(f"compose message {i} needs role and content")
            if not isinstance(m["role"], str) or not isinstance(m["content"], str):
                raise ValueError(f"compose message {i} role and content must be strings")
        if spec.get("template") is not None and not isinstance(spec.get("template"), dict):
            raise ValueError("compose template must be an object")
    return spec


def render_prompt_spec(tok: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Render raw or chat text and return character-aligned source/template segments."""
    mode = spec["mode"]
    if mode == "raw":
        text = spec.get("raw", "")
        segments = [{
            "kind": "content", "source": "raw", "message_index": None, "role": "raw",
            "start": 0, "end": len(text), "text": text, "template": False,
        }] if text else []
        return {
            "mode": "raw", "rendered_text": text, "segments": segments,
            "template": None, "used_template": None, "default_system_applied": False,
            "template_spans": [], "mapping_approximate": False,
        }
    messages = copy.deepcopy(spec.get("messages") or [])
    template = copy.deepcopy(spec.get("template"))
    if hasattr(tok, "render_chat_segments"):
        text, segments, meta = tok.render_chat_segments(messages, template)
        mismatch = bool(meta.get("template_mismatch"))
        approximate = False
    else:
        text = tok.render_chat(messages, template)
        segments = [{
            "kind": "content", "source": "rendered", "message_index": None, "role": "chat",
            "start": 0, "end": len(text), "text": text, "template": False,
        }] if text else []
        mismatch = False
        approximate = True
    used = {**getattr(tok, "template", {}), **(template or {})}
    default_system = used.get("default_system")
    injected = bool(default_system and (not messages or messages[0].get("role") != "system"))
    template_spans = [
        {"start": s["start"], "end": s["end"], "kind": s["kind"], "text": s["text"]}
        for s in segments if s.get("template")
    ]
    return {
        "mode": "chat", "rendered_text": text, "segments": segments,
        "template": template, "used_template": used,
        "default_system_applied": injected, "template_spans": template_spans,
        "template_mismatch": mismatch, "mapping_approximate": approximate,
    }


def _fallback_encode(tok: Any, text: str) -> dict:
    """Best-effort offsets for lightweight/fake tokenizers without tokenizers.js offsets."""
    ids = list(tok.encode(text))
    special = dict(getattr(tok, "special", {}) or {})
    special_ids = set(special.values())
    cursor = 0
    tokens = []
    for idx, tid in enumerate(ids):
        piece = tok.piece(tid) if hasattr(tok, "piece") else str(tid)
        txt = tok.text(tid) if hasattr(tok, "text") else piece
        start = end = min(cursor, len(text))
        ambiguous = ["missing_offsets"]
        if txt and txt in text:
            pos = text.find(txt, cursor)
            if pos >= 0:
                start, end = pos, pos + len(txt)
                ambiguous = ["skipped_text"] if pos > cursor else []
                cursor = end
        is_special = tid in special_ids or piece in special or txt in special
        tokens.append({
            "index": idx, "id": int(tid), "piece": str(piece), "text": str(txt),
            "offsets": [int(start), int(end)], "special": bool(is_special),
            "ambiguous": bool(ambiguous), "ambiguous_reasons": ambiguous,
        })
    return {"ids": ids, "offsets": [t["offsets"] for t in tokens], "tokens": tokens, "encoder": "fallback"}


def build_prompt_encoding(tok: Any, rendered: dict[str, Any]) -> dict[str, Any]:
    """Tokenize rendered text and map every piece to source/template spans with ambiguity marks."""
    text = rendered["rendered_text"]
    segments = rendered["segments"]
    mode = rendered["mode"]
    if not text:
        return {
            "ids": [], "tokens": [], "offsets": [], "source_segments": segments,
            "rendered_text": text, "mode": mode, "encoder": "empty",
            "special_tokens": {"raw": [], "chat": []},
            "ambiguous_tokens": [], "ambiguous_byte_tokens": [],
            "ambiguous_template_tokens": [], "source_units": [],
        }
    if hasattr(tok, "encode_with_offsets"):
        enc = tok.encode_with_offsets(text)
        encoder = enc.get("encoder", "tokenizers")
    else:
        enc = _fallback_encode(tok, text)
        encoder = "fallback"
    special_map = dict(getattr(tok, "special", {}) or {})
    special_ids = set(special_map.values())
    tokens = []
    special_raw: list[dict[str, Any]] = []
    special_chat: list[dict[str, Any]] = []
    for raw_tok in enc["tokens"]:
        idx = int(raw_tok["index"])
        tid = int(raw_tok["id"])
        start, end = int(raw_tok["offsets"][0]), int(raw_tok["offsets"][1])
        piece = str(raw_tok.get("piece", ""))
        txt = str(raw_tok.get("text", piece))
        reasons = list(raw_tok.get("ambiguous_reasons", []))
        if raw_tok.get("ambiguous"):
            reasons.append("encoder_ambiguous")
        overlaps: list[dict] = []
        if start == end:
            point = start
            overlaps = [s for s in segments if s["start"] <= point < s["end"]]
            reasons.append("zero_width_offset")
        else:
            overlaps = [s for s in segments if start < s["end"] and end > s["start"]]
        template_segs = [s for s in overlaps if s.get("template")]
        content_segs = [s for s in overlaps if not s.get("template")]
        template = bool(template_segs) or mode == "chat" and not content_segs and bool(overlaps)
        if template_segs and content_segs:
            reasons.append("crosses_template_boundary")
        if len({(s.get("source"), s["start"], s["end"]) for s in overlaps}) > 1:
            reasons.append("overlaps_multiple_segments")
        if content_segs:
            seg = content_segs[0]
            source = seg.get("source", "rendered")
            message_index = seg.get("message_index")
            rel_start = max(0, min(seg["end"], start) - seg["start"]) if start != end else max(0, start - seg["start"])
            rel_end = max(rel_start, min(seg["end"], end) - seg["start"]) if start != end else rel_start
            if rel_end > len(seg.get("text", "")):
                rel_end = len(seg.get("text", ""))
            if len(content_segs) > 1 or template_segs:
                source_span = [max(0, start - seg["start"]), max(0, min(len(seg.get("text", "")), end - seg["start"]))]
                reasons.append("ambiguous_source_span")
            else:
                source_span = [int(rel_start), int(rel_end)]
        elif template_segs:
            seg = template_segs[0]
            source = "template"
            message_index = None
            source_span = [int(max(0, start - seg["start"])), int(max(0, min(len(seg.get("text", "")), end - seg["start"])))]
        else:
            source = "unmapped"
            message_index = None
            source_span = [start, end]
            reasons.append("unmapped_span")
        if template and not template_segs:
            reasons.append("template_source_ambiguous")
        # Byte/normalization ambiguity: decoded text should match the covered slice.
        sliced = text[start:end] if 0 <= start <= end <= len(text) else None
        piece_mismatch = False
        if sliced is not None and txt and start != end:
            if sliced != txt and sliced != piece:
                piece_mismatch = True
                reasons.append("byte_or_normalization")
        if start < 0 or end < start or end > len(text):
            piece_mismatch = True
            reasons.append("offset_out_of_range")
        if _BYTE_PIECE_RE.search(piece):
            piece_mismatch = True
            reasons.append("byte_fallback_piece")
        if start == end and not template:
            reasons.append("zero_width_non_template")
        is_special = bool(raw_tok.get("special")) or tid in special_ids or piece in special_map or txt in special_map
        if mode == "raw":
            special_kind = "raw" if is_special else None
            special_source = "raw" if is_special else None
        elif is_special:
            if template_segs:
                special_kind = "chat"
                special_source = "chat_template"
            else:
                special_kind = "raw"
                special_source = "content_literal"
        else:
            special_kind = None
            special_source = None
        reasons = list(dict.fromkeys(reasons))
        ambiguous = bool(reasons)
        tok_desc = {
            "index": idx,
            "id": tid,
            "piece": piece,
            "text": txt,
            "offsets": [start, end],
            "rendered_span": [start, end],
            "source": source,
            "source_text": "raw" if mode == "raw" else (
                f"message:{message_index}" if message_index is not None else ("template" if template else "rendered")
            ),
            "message_index": message_index,
            "source_span": source_span,
            "segments": [
                {"kind": s["kind"], "start": s["start"], "end": s["end"], "source": s.get("source"), "template": bool(s.get("template"))}
                for s in overlaps
            ],
            "template": bool(template),
            "special": is_special,
            "special_kind": special_kind,
            "special_source": special_source,
            "ambiguous": ambiguous,
            "ambiguous_template": bool(template_segs or "crosses_template_boundary" in reasons or "ambiguous_source_span" in reasons),
            "ambiguous_bytes": bool(piece_mismatch or "zero_width_offset" in reasons or "byte_fallback_piece" in reasons or "byte_or_normalization" in reasons),
            "ambiguous_reasons": reasons,
        }
        tokens.append(tok_desc)
        if is_special:
            summary = {
                "index": idx, "id": tid, "piece": piece, "text": txt,
                "offsets": [start, end], "special_kind": special_kind,
                "special_source": special_source,
            }
            if special_kind == "chat":
                special_chat.append(summary)
            elif special_kind == "raw":
                special_raw.append(summary)
    encoding = {
        "ids": [int(t["id"]) for t in tokens],
        "tokens": tokens,
        "offsets": [t["offsets"] for t in tokens],
        "source_segments": segments,
        "rendered_text": text,
        "mode": mode,
        "encoder": encoder,
        "special_tokens": {"raw": special_raw, "chat": special_chat},
        "ambiguous_tokens": [t["index"] for t in tokens if t["ambiguous"]],
        "ambiguous_byte_tokens": [t["index"] for t in tokens if t["ambiguous_bytes"]],
        "ambiguous_template_tokens": [t["index"] for t in tokens if t["ambiguous_template"]],
    }
    encoding["source_units"] = build_source_units(encoding)
    return encoding


def build_source_units(encoding: dict[str, Any]) -> list[dict[str, Any]]:
    """Word/whitespace units with all overlapping token indices (including ambiguity)."""
    units: list[dict[str, Any]] = []
    for seg in encoding["source_segments"]:
        if seg.get("template"):
            continue
        seg_text = seg.get("text", "")
        for m in UNITS_RE.finditer(seg_text):
            a, b = m.span()
            rendered_start, rendered_end = seg["start"] + a, seg["start"] + b
            mapped = _map_rendered_span_core(encoding, rendered_start, rendered_end)
            unit_text = m.group(0)
            units.append({
                "index": len(units),
                "kind": "whitespace" if unit_text.isspace() else "word",
                "text": unit_text,
                "source": seg.get("source"),
                "message_index": seg.get("message_index"),
                "source_span": [a, b],
                "rendered_span": [rendered_start, rendered_end],
                "token_indices": mapped["token_indices"],
                "templates": mapped["template_spans"],
                "ambiguous": mapped["ambiguous"],
                "ambiguous_bytes": mapped["ambiguous_bytes"],
                "ambiguous_template": mapped["ambiguous_template"],
                "ambiguous_reasons": mapped["ambiguous_reasons"],
            })
    return units


def _map_rendered_span_core(encoding: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    text = encoding["rendered_text"]
    if start < 0 or end < start or end > len(text):
        raise ValueError(f"span [{start}, {end}) is outside rendered text length {len(text)}")
    token_indices: list[int] = []
    for tok in encoding["tokens"]:
        ts, te = tok["offsets"]
        if te > ts:
            hit = ts < end and te > start
        else:
            hit = start <= ts < end or (start == end and ts == start)
        if hit:
            token_indices.append(tok["index"])
    template_spans = [
        {"start": s["start"], "end": s["end"], "text": s["text"], "kind": s["kind"]}
        for s in encoding["source_segments"]
        if s.get("template") and start < s["end"] and end > s["start"]
    ]
    overlap_tokens = [encoding["tokens"][i] for i in token_indices]
    reasons: list[str] = []
    if template_spans:
        reasons.append("template_span")
    if any(t["ambiguous_template"] for t in overlap_tokens):
        reasons.append("ambiguous_template_token")
    if any(t["ambiguous_bytes"] for t in overlap_tokens):
        reasons.append("ambiguous_bytes")
    if any(t["ambiguous"] for t in overlap_tokens):
        reasons.append("ambiguous_token")
    if any(t["offsets"][0] == t["offsets"][1] for t in overlap_tokens):
        reasons.append("zero_width_offset")
    if any(t["special"] for t in overlap_tokens):
        reasons.append("special_token")
    return {
        "span": [start, end],
        "rendered_span": [start, end],
        "text": text[start:end],
        "token_indices": token_indices,
        "tokens": [copy.deepcopy(encoding["tokens"][i]) for i in token_indices],
        "template_spans": template_spans,
        "ambiguous": bool(reasons),
        "ambiguous_bytes": any(k in reasons for k in ("ambiguous_bytes", "zero_width_offset")),
        "ambiguous_template": bool(template_spans or "ambiguous_template_token" in reasons),
        "ambiguous_reasons": list(dict.fromkeys(reasons)),
    }


def map_rendered_span(encoding: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    mapped = _map_rendered_span_core(encoding, int(start), int(end))
    mapped["units"] = [
        u for u in build_source_units(encoding)
        if start < u["rendered_span"][1] and end > u["rendered_span"][0]
    ]
    return mapped


def map_source_span(encoding: dict[str, Any], start: int, end: int, source: str | None = None) -> dict[str, Any]:
    """Map a char span in rendered text, raw source, or a message content to tokens.

    ``source`` accepts ``None``/``"rendered"``, ``"raw"``, or ``"message:<i>"``.
    Message/raw spans are converted through the encoded segment table before lookup.
    """
    src = source or "rendered"
    if src in ("rendered", "rendered_text"):
        return map_rendered_span(encoding, int(start), int(end))
    if src == "raw":
        candidates = [s for s in encoding["source_segments"] if s.get("source") == "raw" or s.get("kind") == "content" and encoding["mode"] == "raw"]
    elif src.startswith("message:"):
        m = re.fullmatch(r"message:(\d+)", src)
        if not m:
            raise ValueError(f"unknown span source {src!r}")
        idx = int(m.group(1))
        candidates = [
            s for s in encoding["source_segments"]
            if not s.get("template") and s.get("message_index") == idx
        ]
    else:
        raise ValueError(f"unknown span source {src!r}")
    if not candidates:
        raise ValueError(f"no source segment for {src!r}")
    seg = candidates[0]
    a, b = int(start), int(end)
    seg_len = len(seg.get("text", ""))
    if a < 0 or b < a or b > seg_len:
        raise ValueError(f"span [{a}, {b}) is outside {src} length {seg_len}")
    mapped = map_rendered_span(encoding, seg["start"] + a, seg["start"] + b)
    mapped["source"] = src
    mapped["source_span"] = [a, b]
    return mapped


def attach_context_to_encoding(encoding: dict[str, Any], session: Any) -> None:
    """Bind encoded prompt tokens to the live context UIDs/positions after application."""
    cached_uids = {mt["uid"] for mt in session.cache.meta if not mt.get("ghost") and not mt.get("stale")}
    for i, tok in enumerate(encoding["tokens"]):
        if i < len(session.ctx):
            ctx_tok = session.ctx[i]
            tok["uid"] = int(ctx_tok["uid"])
            tok["position"] = float(session.eff_pos(i))
            tok["consuming_position"] = float(session.eff_pos(i))
            if i + 1 < len(session.ctx):
                tok["predicting_position"] = float(session.eff_pos(i + 1))
            else:
                tok["predicting_position"] = float(len(session.ctx) + int(getattr(session, "pos_offset", 0)))
            tok["cached"] = bool(ctx_tok["uid"] in cached_uids)
            tok["context_source"] = ctx_tok.get("src")
        else:
            tok["uid"] = None
            tok["position"] = None
            tok["cached"] = False


class ContinuationError(RuntimeError):
    """Invalid continuation transition or state."""


class StaleContinuationError(ContinuationError):
    """The session changed while this pass was suspended."""


class ForwardContinuation:
    """Bounded stepped driver around one ``Model._forward_sequence`` generator."""

    def __init__(self, generator, *, meta: dict[str, Any] | None = None):
        self._gen = generator
        self.meta = dict(meta or {})
        self.status = "paused"  # paused | complete | aborted | failed | stale
        self.current: ForwardStep | None = None
        self.result = None
        self.steps = 0
        self.error: BaseException | None = None
        self.stale_reason: str | None = None

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def paused(self) -> bool:
        return self.status == "paused"

    @property
    def done(self) -> bool:
        return self.status != "paused"

    def _close_gen(self) -> None:
        gen, self._gen = self._gen, None
        if gen is not None:
            try:
                gen.close()
            finally:
                pass

    def step(self) -> ForwardStep | None:
        """Execute up to the next operation boundary. Returns None on completion."""
        if self.status == "complete":
            return None
        if self.status != "paused" or self._gen is None:
            raise ContinuationError(f"continuation is {self.status}")
        try:
            step = next(self._gen)
        except StopIteration as stop:
            self.result = stop.value
            self.status = "complete"
            self._close_gen()
            return None
        except BaseException as exc:
            self.error = exc
            self.status = "failed"
            self._close_gen()
            self.current = None
            self.result = None
            raise
        self.steps += 1
        self.current = step
        return step

    def run(self):
        """Drain the continuation without retaining step history."""
        while self.status == "paused":
            self.step()
        if self.status != "complete":
            if self.error is not None:
                raise self.error
            raise ContinuationError(f"continuation is {self.status}")
        return self.result

    def abort(self) -> bool:
        """Stop early, close the generator and release every staged reference."""
        if self.status == "complete":
            return False
        self._close_gen()
        self.current = None
        self.result = None
        self.status = "aborted"
        return True

    def invalidate(self, reason: str = "session changed while paused") -> bool:
        self._close_gen()
        self.current = None
        self.result = None
        self.stale_reason = reason
        self.status = "stale"
        return True

    def __del__(self):
        try:
            self._close_gen()
        except Exception:
            pass


class PendingPass:
    """One suspended/staged forward pass over pending Session context tokens."""

    def __init__(
        self,
        session: Any,
        continuation: ForwardContinuation,
        *,
        revision: int,
        compute_revision: int,
        cache: Any,
        cache_version: int,
        cache_len: int,
        cache_hits: int,
        cache_misses: int,
        recompute_slot: int | None,
        pending: list[int],
        metas: list[dict],
        hits_delta: int,
        misses_delta: int,
        commit: bool = True,
    ):
        self._session = session
        self._continuation = continuation
        self._revision = revision
        self._compute_revision = compute_revision
        self._cache = cache
        self._cache_version = cache_version
        self._cache_len = cache_len
        self._cache_hits = cache_hits
        self._cache_misses = cache_misses
        self._recompute_slot = recompute_slot
        self._pending = list(pending)
        self._metas = metas
        self._hits_delta = hits_delta
        self._misses_delta = misses_delta
        self._commit = bool(commit)
        self._status = "paused"  # paused | complete | aborted | failed | stale
        self._stale_reason: str | None = None
        self._committed = False
        self._hook = None
        self._past_k = None
        self._past_v = None
        self._past_visible = None
        self._ids = None
        self._pos = None
        self._key_visible = None
        self._staged_capture = None
        self._pass_seq = getattr(session.cache, "log_seq", 0)

    # ------------------------------------------------------------------ state
    @property
    def status(self) -> str:
        return self._status

    @property
    def steps(self) -> int:
        return self._continuation.steps

    @property
    def current(self) -> ForwardStep | None:
        return self._continuation.current

    @property
    def result(self):
        if self._status == "complete":
            return self._continuation.result
        return None

    @property
    def pending(self) -> tuple[int, ...]:
        return tuple(self._pending)

    @property
    def n_pending(self) -> int:
        return len(self._pending)

    @property
    def committed(self) -> bool:
        return self._committed

    @property
    def done(self) -> bool:
        return self._status != "paused"

    @property
    def stale_reason(self) -> str | None:
        return self._stale_reason

    # ------------------------------------------------------------- validation
    def _is_valid_locked(self) -> bool:
        s = self._session
        c = s.cache
        return (
            s.revision == self._revision
            and s.compute_revision == self._compute_revision
            and c is self._cache
            and getattr(c, "version", 0) == self._cache_version
            and len(c.meta) == self._cache_len
            and c.hits == self._cache_hits
            and c.misses == self._cache_misses
        )

    def _release_staged(self) -> None:
        self._hook = None
        self._past_k = None
        self._past_v = None
        self._past_visible = None
        self._ids = None
        self._pos = None
        self._key_visible = None
        self._staged_capture = None
        self._metas = []

    def staged_cache_view(self) -> dict[str, Any]:
        """Read-only snapshot of K/V tensors staged privately by this pass.

        Values appear after the layer's real ``k``/``v`` hook ran and remain
        uncommitted until the whole pass completes; abort/invalidate clears them.
        """
        s = self._session
        c = getattr(s, "cache", None)
        cap = self._staged_capture if isinstance(self._staged_capture, dict) else {}
        kcap = cap.get("k", {}) if isinstance(cap, dict) else {}
        vcap = cap.get("v", {}) if isinstance(cap, dict) else {}
        order = list(getattr(s.m, "order", lambda: [])() or [])
        n_meta = len(self._metas)
        layers = []
        staged_bytes = 0
        for slot in sorted(set(kcap.keys()) | set(vcap.keys())):
            k = kcap.get(slot)
            v = vcap.get(slot)
            k_ready = isinstance(k, torch.Tensor)
            v_ready = isinstance(v, torch.Tensor)
            kb = int(k.numel() * k.element_size()) if k_ready else 0
            vb = int(v.numel() * v.element_size()) if v_ready else 0
            staged_bytes += kb + vb
            entry = {
                "layer_slot": int(slot),
                "source_layer": int(order[slot]) if 0 <= int(slot) < len(order) else int(slot),
                "k_ready": bool(k_ready),
                "v_ready": bool(v_ready),
                "bytes_k": kb,
                "bytes_v": vb,
                "k_norms": k.detach().float().norm(dim=-1).tolist() if k_ready and k.dim() == 3 else None,
                "v_norms": v.detach().float().norm(dim=-1).tolist() if v_ready and v.dim() == 3 else None,
            }
            layers.append(entry)
        pending_tokens = []
        ctx = getattr(s, "ctx", [])
        for idx, mt in zip(self._pending, self._metas):
            i = int(idx)
            tok = ctx[i] if 0 <= i < len(ctx) else {}
            pending_tokens.append({
                "context_index": i, "uid": int(mt.get("uid", tok.get("uid", 0))), "id": int(mt.get("id", tok.get("id", -1))),
                "pos": mt.get("pos"), "hidden": bool(tok.get("hidden")), "src": tok.get("src"),
            })
        return {
            "active": self._status == "paused",
            "status": str(self._status),
            "committed": bool(self._committed),
            "pass_status": str(self._status),
            "pending_indices": [int(i) for i in self._pending],
            "pending_tokens": pending_tokens,
            "pending_count": n_meta,
            "layers_written": layers,
            "layers_written_count": len(layers),
            "total_layer_slots": len(order),
            "staged_bytes": int(staged_bytes),
            "committed_bytes": int(c.nbytes()) if c is not None else 0,
            "committed_slots": len(getattr(c, "meta", []) or []) if c is not None else 0,
            "recompute_slot": self._recompute_slot,
            "hits_delta": int(self._hits_delta),
            "misses_delta": int(self._misses_delta),
            "log_seq_at_start": int(self._pass_seq),
        }

    def _invalidate_locked(self, reason: str) -> None:
        self._stale_reason = reason
        self._continuation.invalidate(reason)
        self._release_staged()
        self._status = "stale"

    def _ensure_paused_locked(self) -> bool:
        if self._status == "complete":
            return False
        if self._status != "paused":
            if self._status == "stale":
                raise StaleContinuationError(self._stale_reason or "stale continuation")
            raise ContinuationError(f"continuation is {self._status}")
        if not self._is_valid_locked():
            reason = "session revision or cache changed while pass was paused"
            self._invalidate_locked(reason)
            raise StaleContinuationError(reason)
        return True

    # ------------------------------------------------------------------ commit
    def _commit_locked(self) -> None:
        if not self._is_valid_locked():
            reason = "session revision or cache changed before pass commit"
            self._invalidate_locked(reason)
            raise StaleContinuationError(reason)
        out = self._continuation.result
        if out is None:
            raise ContinuationError("forward pass finished without a result")
        s = self._session
        c = s.cache
        bytes_before = int(c.nbytes())
        slots_before = len(c.meta)
        version_before = int(c.version)
        recompute = None
        if self._recompute_slot is not None:
            j = int(self._recompute_slot)
            old = c.meta[j] if 0 <= j < len(c.meta) else {}
            recompute = {"slot": j, "uid": old.get("uid"), "pos": old.get("pos"), "id": old.get("id")}
            c.remove([j])
            c.record(
                "invalidate", reason="recompute_last_token", removed=[recompute],
                slots_before=slots_before, slots_after=len(c.meta), bytes_before=bytes_before,
                bytes_after=int(c.nbytes()), version_before=version_before,
                version_after=int(c.version), revision=int(s.revision),
            )
        c.hits += self._hits_delta
        c.misses += self._misses_delta
        append_start = len(c.meta)
        version_before_append = int(c.version)
        bytes_before_append = int(c.nbytes())
        c.append(out.new_k, out.new_v, self._metas)
        new_slots = list(range(append_start, len(c.meta)))
        c.record(
            "reuse", reason="pending_pass_commit", hits_delta=int(self._hits_delta),
            misses_delta=int(self._misses_delta), total_hits=int(c.hits), total_misses=int(c.misses),
            recompute_slot=self._recompute_slot, pending_count=len(self._metas),
            version=int(c.version), revision=int(s.revision),
        )
        c.record(
            "append", reason="pending_pass_commit", slots=new_slots,
            uids=[int(mt.get("uid")) for mt in self._metas],
            positions=[mt.get("pos") for mt in self._metas],
            slots_before=slots_before, slots_after=len(c.meta),
            bytes_before=bytes_before, bytes_after=int(c.nbytes()),
            bytes_added=int(c.nbytes()) - bytes_before_append,
            version_before=version_before_append, version_after=int(c.version),
            revision=int(s.revision), write_dependency="revisions recorded per slot",
        )
        self._committed = True
        getattr(s, "_after_cache_append_locked", lambda: None)()
        self._release_staged()

    # ------------------------------------------------------------- advancing
    def _advance_locked(self) -> ForwardStep | None:
        if not self._ensure_paused_locked():
            return None
        try:
            with torch.no_grad():
                step = self._continuation.step()
        except StaleContinuationError:
            raise
        except BaseException:
            self._status = "failed"
            self._release_staged()
            raise
        if step is None:
            try:
                if self._commit:
                    self._commit_locked()
                else:
                    self._release_staged()
            except StaleContinuationError:
                raise
            except BaseException:
                self._status = "failed"
                self._continuation.abort()
                self._release_staged()
                raise
            self._status = "complete"
        return step

    def step(self) -> ForwardStep | None:
        """Execute one real operation and pause before the next one starts."""
        with self._session.lock:
            return self._advance_locked()

    def run(self):
        """Fast path: drain the shared sequence without storing step history."""
        with self._session.lock:
            if self._status == "complete":
                return self._continuation.result
            while self._status == "paused":
                self._advance_locked()
            if self._status == "stale":
                raise StaleContinuationError(self._stale_reason or "stale continuation")
            if self._status != "complete":
                raise ContinuationError(f"continuation is {self._status}")
            return self._continuation.result

    def abort(self) -> bool:
        """Discard a suspended pass and all staged effects; already-complete passes stay committed."""
        with self._session.lock:
            if self._status == "complete":
                return False
            was_paused = self._status == "paused"
            if was_paused:
                self._continuation.abort()
                self._status = "aborted"
            self._release_staged()
            return was_paused

    def __del__(self):
        try:
            if self._status == "paused":
                self._continuation.abort()
        except Exception:
            pass


class GenerationRunner:
    """Drive one controlled run stage by stage with no run-ahead.

    Old (ticket 03) controls wrap a single ``PendingPass`` unchanged.  A prompt
    or generation control adds explicit compose -> template -> encode ->
    pending_input -> forward operations -> forward boundary -> sampler stages ->
    draw -> decode -> append -> stop stages, retaining only the logits/sampler
    state the next declared boundary actually needs.
    """

    def __init__(
        self,
        session: Any,
        *,
        legacy_pending: PendingPass | None = None,
        compose_base: dict[str, Any] | None = None,
        prompt: str | None = None,
        prompt_mode: str | None = None,
        compose: dict[str, Any] | None = None,
        template: dict[str, Any] | None = None,
        prefill: str = "parallel",
        generate: bool = False,
        max_tokens: int | None = None,
        manual_tokens: list[int] | None = None,
        collect_metrics: bool = False,
        value_edit=None,
    ):
        self.s = session
        self._collect_metrics = bool(collect_metrics)
        self._step_probe = None
        self._value_edit = value_edit
        self._legacy = legacy_pending is not None
        self.status = "paused"
        self.steps = 0
        self.current: ForwardStep | StageStep | None = None
        self.stop_reason: str | None = None
        self.stale_reason: str | None = None
        self.error: BaseException | None = None
        self._last_meta: dict[str, Any] = {}
        self._expected_revision = int(session.revision)
        self._expected_compute = int(session.compute_revision)
        self._expected_cache = session.cache
        self._expected_cache_version = int(session.cache.version)
        if legacy_pending is not None:
            self.prefill = "parallel"
            self.loop = False
            self.prompt_provided = False
            self._pending: PendingPass | None = legacy_pending
            self._pending_n_total = int(legacy_pending.n_pending)
            self._pass_meta: dict[str, Any] | None = None
            self._last_pass_meta: dict[str, Any] | None = None
            self._prompt_provided = False
            self._spec = None
            self._rendered = None
            self._encoding = None
            self._next_stage = "model"
            self._phase = "forward"
            self._last_logits = None
            self._pending_draw = None
            self._pending_decode = None
            self._last_draw = None
            self._last_decode = None
            self._last_append = None
            self._stop_details = None
            self._output_ids: list[int] = []
            self._output_tokens: list[dict[str, Any]] = []
            self._output_text = ""
            self._generated_count = 0
            self._manual_tokens: list[int] = []
            self._manual_idx = 0
            self._sample_plan: list[str] = []
            self._sample_index = 0
            self._sampler_pass: SamplerContinuation | None = None
            self._serial_queue: list[int] = []
            self._serial_hits_remaining = 0
            self._serial_total = 0
            self._serial_first = False
            self._prefill_done = False
            self._pass_index = 0
            self._pass_work_ms = 0.0
            self._sample_work_ms = 0.0
            self._pass_predicting_position = None
            self._any_committed = False
            self._pass_committed_current = False
            self.max_tokens = 0
            self._sampler_cfg: dict[str, Any] = {}
            self._cached_uids: set[int] = set()
            self._processed_uids: set[int] = set()
            self.equivalence = {
                "serial_parallel_valid": True,
                "reason": None,
                "message": "Legacy pending pass follows the existing forward path.",
            }
            return
        self._pending = None
        self.prefill = prefill if prefill in ("parallel", "serial") else "parallel"
        self.loop = bool(generate)
        self.prompt_provided = prompt is not None or compose is not None
        self._compose_base = copy.deepcopy(compose_base or {})
        self._spec = resolve_compose_spec(
            self._compose_base, prompt=prompt, prompt_mode=prompt_mode, compose=compose, template=template,
        ) if self.prompt_provided else None
        self._rendered = None
        self._encoding = None
        self._pending_n_total = 0
        self._pass_meta = None
        self._last_pass_meta = None
        self._next_stage = "compose" if self.prompt_provided else "pending_input"
        self._phase = self._next_stage
        self._last_logits: torch.Tensor | None = None
        self._pending_draw = None
        self._pending_decode = None
        self._last_draw = None
        self._last_decode = None
        self._last_append = None
        self._stop_details = None
        self._output_ids = []
        self._output_tokens = []
        self._output_text = ""
        self._generated_count = 0
        self._manual_tokens = [int(x) for x in (manual_tokens or [])]
        for tid in self._manual_tokens:
            if tid < 0 or tid >= int(session.m.V):
                raise ValueError(f"manual token id {tid} outside vocabulary 0..{int(session.m.V) - 1}")
        self._manual_idx = 0
        self._sample_plan = []
        self._sample_index = 0
        self._sampler_pass = None
        self._serial_queue = []
        self._serial_hits_remaining = 0
        self._serial_total = 0
        self._serial_first = False
        self._prefill_done = False
        self._pass_index = 0
        self._pass_work_ms = 0.0
        self._sample_work_ms = 0.0
        self._pass_predicting_position = None
        self._any_committed = False
        self._pass_committed_current = False
        self.max_tokens = int(max_tokens) if max_tokens is not None else 1
        self._sampler_cfg = copy.deepcopy(session.sampler.cfg)
        self._cached_uids = set()
        self._processed_uids = set()
        causal = bool(getattr(session.m, "knobs", {}).get("causal", True))
        self.equivalence = {
            "serial_parallel_valid": causal,
            "reason": None if causal else "noncausal_attention",
            "message": (
                "Token-at-a-time prefill is equivalent to batched prefill for a causal clean prefix."
                if causal else
                "Model attention is noncausal; serial and batched prefill are not equivalent."
            ),
        }

    @classmethod
    def from_forked_context(
        cls,
        session: Any,
        *,
        prompt_spec: dict[str, Any],
        rendered: dict[str, Any],
        encoding: dict[str, Any],
        output_ids: list[int],
        output_tokens: list[dict[str, Any]],
        output_text: str,
        last_logits: torch.Tensor,
        phase: str = "prefill",
        max_tokens: int = 8,
        step_obj: Any = None,
        details: dict[str, Any] | None = None,
    ) -> "GenerationRunner":
        """Build a paused generation runner positioned after a committed prefill.

        Used by ticket 29's fork-into-Debug action: the session already holds the
        exact prompt+branch tokens and isolated KV cache, ``last_logits`` predicts
        the next token from the last branch token, and the sampler RNG state is
        already installed.  The next Step enters the normal sample stage.
        """
        spec = copy.deepcopy(prompt_spec)
        runner = cls(
            session,
            compose_base=copy.deepcopy(getattr(session, "compose", {}) or {}),
            prompt=None,
            prompt_mode=None,
            compose=copy.deepcopy(spec),
            template=None,
            prefill="parallel",
            generate=True,
            max_tokens=int(max_tokens),
            manual_tokens=[],
            collect_metrics=True,
        )
        runner._spec = spec
        runner._rendered = copy.deepcopy(rendered)
        runner._encoding = copy.deepcopy(encoding)
        try:
            attach_context_to_encoding(runner._encoding, session)
        except Exception:
            pass
        runner._prompt_provided = True
        runner._prefill_done = True
        runner._next_stage = "sample"
        runner._phase = str(phase or "prefill")
        runner._last_logits = last_logits.detach().to("cpu").float().clone()
        runner._sampler_cfg = copy.deepcopy(session.sampler.cfg)
        runner._manual_tokens = []
        runner._manual_idx = 0
        runner._sample_plan = []
        runner._sample_index = 0
        runner._sampler_pass = None
        runner._pending = None
        runner._pending_n_total = 0
        runner._pending_draw = None
        runner._pending_decode = None
        runner._last_draw = None
        runner._last_decode = None
        runner._last_append = None
        runner._stop_details = None
        runner._serial_queue = []
        runner._serial_total = 0
        runner._serial_hits_remaining = 0
        runner._serial_first = False
        runner._output_ids = [int(x) for x in output_ids]
        runner._output_tokens = copy.deepcopy(output_tokens)
        runner._output_text = str(output_text or "")
        runner._generated_count = len(output_ids)
        runner._pass_index = 1
        runner._pass_work_ms = 0.0
        runner._sample_work_ms = 0.0
        runner._any_committed = True
        runner._pass_committed_current = True
        runner.steps = 0
        runner.status = "paused"
        runner.stop_reason = None
        runner.current = copy.deepcopy(step_obj)
        ctx = list(getattr(session, "ctx", []) or [])
        pos_offset = int(getattr(session, "pos_offset", 0) or 0)
        last_pos = float(session.eff_pos(len(ctx) - 1)) if ctx and hasattr(session, "eff_pos") else float(max(0, len(ctx) - 1) + pos_offset)
        next_pos = float(len(ctx) + pos_offset)
        runner._pass_predicting_position = last_pos
        runner._last_pass_meta = {
            "pass_index": 1,
            "mode": "parallel",
            "phase": str(phase or "prefill"),
            "batch_size": len(ctx),
            "pending_indices": [],
            "tokens": [],
            "positions": [],
            "hits_delta": 0,
            "misses_delta": len(ctx),
            "recompute_slot": None,
            "recompute_uid": None,
            "cached_before": 0,
            "predicting_position": last_pos,
            "consuming_position": next_pos,
            "next_append_position": next_pos,
            "serial_index": None,
            "serial_total": 0,
            "committed": True,
            "committed_at_revision": int(session.revision),
            "cache_after": {
                "slots": len(session.cache.meta),
                "hits": int(session.cache.hits),
                "misses": int(session.cache.misses),
                "revision": int(session.cache.version),
            },
            "ms_forward": 0.0,
        }
        runner._processed_uids = {
            int(mt["uid"]) for mt in session.cache.meta if not mt.get("ghost")
        }
        runner._cached_uids = {
            int(mt["uid"]) for mt in session.cache.meta if not mt.get("ghost") and not mt.get("stale")
        }
        runner._last_meta = {
            "phase": str(phase or "prefill"),
            "stage": "forward",
            "details": copy.deepcopy(details or {}),
            "pass": runner.pass_info(),
        }
        runner._refresh_expected_locked()
        return runner

    def _pass_probe(self, operation: str, tensor: torch.Tensor, info: dict[str, Any]):
        fn = getattr(self, "_step_probe", None)
        if fn is None:
            return None
        return fn(operation, tensor, info)

    # ---------------------------------------------------------------- internals
    @property
    def pending(self) -> PendingPass | None:
        return self._pending

    @property
    def last_logits(self) -> torch.Tensor | None:
        """Retained logits between the forward boundary and draw (real tensor, not metadata)."""
        return self._last_logits

    @property
    def done(self) -> bool:
        return self.status in ("complete", "aborted", "failed", "stale")

    @property
    def committed(self) -> bool:
        if self._legacy:
            return bool(self._pending.committed) if self._pending is not None and self._pending.status == "complete" else self._pass_committed_current
        return bool(self._pass_committed_current)

    @property
    def next_stage(self) -> str:
        return self._next_stage

    def _max_positions(self) -> int | None:
        cfg = getattr(self.s.m, "cfg", {}) or {}
        val = cfg.get("max_position_embeddings")
        if val is None:
            return None
        try:
            return int(val)
        except Exception:
            return None

    def _refresh_expected_locked(self) -> None:
        self._expected_revision = int(self.s.revision)
        self._expected_compute = int(self.s.compute_revision)
        self._expected_cache = self.s.cache
        self._expected_cache_version = int(self.s.cache.version)

    def _check_own_integrity_locked(self) -> bool:
        s = self.s
        if s.revision != self._expected_revision or s.compute_revision != self._expected_compute:
            return False
        if s.cache is not self._expected_cache or int(s.cache.version) != self._expected_cache_version:
            return False
        if self._pending is not None and self._pending.status == "paused":
            try:
                if not self._pending._is_valid_locked():
                    return False
            except Exception:
                return False
        return True

    def is_valid_locked(self) -> bool:
        if self._legacy:
            if self.status in ("complete", "aborted", "failed", "stale"):
                return True
            if self._pending is None:
                return False
            try:
                return bool(self._pending._is_valid_locked())
            except Exception:
                return False
        if self.status in ("complete", "aborted", "failed", "stale"):
            return True
        return self._check_own_integrity_locked()

    def pass_info(self) -> dict[str, Any]:
        if self._legacy:
            p = self._pending
            return {
                "pending_tokens": int(self._pending_n_total),
                "steps": int(self.steps),
                "committed": bool(p.committed) if p is not None else False,
                "done": self.done,
                "status": self.status,
            }
        if self._pass_meta is not None:
            n_pending = int(len(self._pass_meta.get("pending_indices", [])))
        else:
            n_pending = int(self._pending_n_total)
        return {
            "pending_tokens": n_pending,
            "steps": int(self.steps),
            "committed": bool(self._pass_committed_current),
            "done": self.done,
            "status": self.status,
        }

    def _pending_phase(self) -> str:
        if self._legacy:
            return "forward"
        return "decode" if self._prefill_done else "prefill"

    def _next_consuming_position(self) -> float | None:
        if self._legacy:
            return None
        return float(len(self.s.ctx) + int(getattr(self.s, "pos_offset", 0)))

    def boundary_meta(self) -> dict[str, Any]:
        if self._legacy:
            return {}
        meta = copy.deepcopy(self._last_meta)
        info = self.pass_info()
        meta.setdefault("pass", info)
        meta["run_step"] = int(self.steps)
        return meta

    def _emit(
        self,
        operation: str,
        *,
        phase: str,
        details: dict[str, Any] | None = None,
        stage: str | None = None,
        slot: int = -1,
        source_layer: int = -1,
        occurrence: int = 0,
        shape: tuple[int, ...] = (),
        axes: tuple[str, ...] = (),
        dtype: str = "metadata",
    ) -> StageStep:
        self.steps += 1
        details = details or {}
        step = StageStep(
            index=int(self.steps),
            operation=operation,
            slot=slot,
            source_layer=source_layer,
            occurrence=occurrence,
            address=None,
            dtype=dtype,
            axes=axes,
            shape=shape,
            phase=phase,
            stage=stage,
            details=details,
        )
        self.current = step
        self._phase = phase
        self._last_meta = {
            "phase": phase,
            "stage": stage or details.get("stage"),
            "details": copy.deepcopy(details),
            "pass": self.pass_info(),
        }
        return step

    def _emit_forward_step(self, step: ForwardStep) -> ForwardStep:
        self.steps += 1
        self.current = step
        meta = {
            "phase": self._pending_phase(),
            "stage": "forward",
            "details": {
                "pass_index": int(self._pass_meta.get("pass_index", self._pass_index)) if self._pass_meta else self._pass_index,
                "batch_size": int(self._pass_meta.get("batch_size", 0)) if self._pass_meta else 0,
                "pending_indices": list(self._pass_meta.get("pending_indices", [])) if self._pass_meta else [],
                "tokens": copy.deepcopy(self._pass_meta.get("tokens", [])) if self._pass_meta else [],
                "predicting_position": self._pass_meta.get("predicting_position") if self._pass_meta else None,
                "consuming_position": self._pass_meta.get("consuming_position") if self._pass_meta else None,
                "next_append_position": self._pass_meta.get("next_append_position") if self._pass_meta else None,
                "prefill": self.prefill,
                "equivalence": copy.deepcopy(self.equivalence),
            },
            "pass": self.pass_info(),
        }
        self._phase = meta["phase"]
        self._last_meta = meta
        return step

    # ------------------------------------------------------------------ legacy
    def _step_legacy(self):
        if self.status != "paused":
            raise ContinuationError(f"continuation is {self.status}")
        p = self._pending
        if p is None:
            raise ContinuationError("legacy pending pass is missing")
        try:
            step = p.step()
        except StaleContinuationError as exc:
            self.status = "stale"
            self.stale_reason = str(exc)
            raise
        except BaseException as exc:
            self.status = "failed"
            self.error = exc
            raise
        if step is None:
            self.status = "complete"
            self._pass_committed_current = bool(p.committed)
            self.committed_flag = bool(p.committed)
            self.stop_reason = "complete"
            self._phase = "complete"
            self._next_stage = "done"
            self.current = p.current if p.current is not None else self.current
            self._refresh_expected_locked()
            return None
        self.steps = int(p.steps)
        self._phase = "forward"
        self.current = step
        self._last_meta = {"phase": "forward", "details": {}, "pass": self.pass_info()}
        return step

    # ------------------------------------------------------------- stage helpers
    def _apply_prompt_to_session(self) -> dict[str, Any]:
        s = self.s
        spec = self._spec
        assert spec is not None
        rendered = self._rendered
        encoding = self._encoding
        ids = list(encoding["ids"])
        before = {
            "revision": int(s.revision),
            "cache_version": int(s.cache.version),
            "cache_slots": len(s.cache.meta),
            "sequence": s.sequence_fingerprint(),
            "context_length": len(s.ctx),
        }
        with s.lock:
            s.compose = copy.deepcopy(spec)
            s.set_ids(ids)
            attach_context_to_encoding(encoding, s)
            after = {
                "revision": int(s.revision),
                "cache_version": int(s.cache.version),
                "cache_slots": len(s.cache.meta),
                "sequence": s.sequence_fingerprint(),
                "context_length": len(s.ctx),
                "hits": int(s.cache.hits),
                "misses": int(s.cache.misses),
                "trace_dirty": bool(s.trace_dirty),
            }
            self._refresh_expected_locked()
            self._cached_uids = {
                mt["uid"] for mt in s.cache.meta
                if not mt.get("ghost") and not mt.get("stale")
            }
        return {
            "changed": bool(before["sequence"] != after["sequence"] or before["revision"] != after["revision"]),
            "before": before,
            "after": after,
            "prefix_reused": bool(before["context_length"] and after["cache_slots"] > 0),
            "previous_prompt_invalidated": bool(before["sequence"] != after["sequence"]),
        }

    def _resolve_word_span(self, span: dict[str, Any] | None) -> dict[str, Any]:
        if self._encoding is None:
            raise ValueError("prompt has not been encoded yet")
        if not isinstance(span, dict):
            raise ValueError("word target requires a span object")
        start, end = int(span.get("start", -1)), int(span.get("end", -1))
        return map_source_span(self._encoding, start, end, span.get("source"))

    def word_target_status(self, span: dict[str, Any] | None) -> str:
        """Resolve a selected source span to token coverage for run-until word targets."""
        if self._encoding is None:
            return "pending"
        try:
            mapped = self._resolve_word_span(span)
        except ValueError:
            return "invalid"
        indices = mapped["token_indices"]
        if not indices:
            return "invalid"
        tokens = [self._encoding["tokens"][i] for i in indices]
        required_uids = {t.get("uid") for t in tokens if t.get("uid") is not None}
        if len(required_uids) != len(tokens):
            return "pending"
        with self.s.lock:
            cached = {
                mt["uid"] for mt in self.s.cache.meta
                if not mt.get("ghost") and not mt.get("stale")
            }
        covered = required_uids <= (cached | self._processed_uids)
        return "covered" if covered else "pending"

    def _stage_compose(self) -> StageStep:
        spec = self._spec
        assert spec is not None
        mode = spec["mode"]
        self._rendered = None
        self._encoding = None
        self._next_stage = "template"
        details = {
            "mode": mode,
            "raw": spec.get("raw") if mode == "raw" else None,
            "messages": copy.deepcopy(spec.get("messages")) if mode == "chat" else None,
            "template": copy.deepcopy(spec.get("template")),
            "source_frame": "raw" if mode == "raw" else "chat",
            "labels": {
                "special_tokens_raw": "Special tokens written in the prompt text" if mode == "raw" else None,
                "special_tokens_chat": "Special tokens inserted by the chat template" if mode == "chat" else None,
            },
        }
        return self._emit("compose", phase="compose", stage="compose", details=details)

    def _stage_template(self) -> StageStep:
        spec = self._spec
        assert spec is not None
        rendered = render_prompt_spec(self.s.tok, spec)
        self._rendered = rendered
        self._next_stage = "encode"
        details = {
            "mode": rendered["mode"],
            "rendered_text": rendered["rendered_text"],
            "segments": copy.deepcopy(rendered["segments"]),
            "template_spans": copy.deepcopy(rendered["template_spans"]),
            "used_template": copy.deepcopy(rendered.get("used_template")),
            "default_system_applied": bool(rendered.get("default_system_applied")),
            "template_mismatch": bool(rendered.get("template_mismatch", False)),
            "mapping_approximate": bool(rendered.get("mapping_approximate", False)),
            "text_length": len(rendered["rendered_text"]),
        }
        return self._emit("template", phase="template", stage="template", details=details)

    def _stage_encode(self) -> StageStep:
        assert self._rendered is not None and self._spec is not None
        encoding = build_prompt_encoding(self.s.tok, self._rendered)
        self._encoding = encoding
        applied = self._apply_prompt_to_session()
        self._next_stage = "pending_input"
        details = {
            "mode": encoding["mode"],
            "encoder": encoding["encoder"],
            "ids": list(encoding["ids"]),
            "token_count": len(encoding["ids"]),
            "tokens": copy.deepcopy(encoding["tokens"]),
            "source_segments": copy.deepcopy(encoding["source_segments"]),
            "source_units": copy.deepcopy(encoding["source_units"]),
            "special_tokens": copy.deepcopy(encoding["special_tokens"]),
            "ambiguous_tokens": list(encoding["ambiguous_tokens"]),
            "ambiguous_byte_tokens": list(encoding["ambiguous_byte_tokens"]),
            "ambiguous_template_tokens": list(encoding["ambiguous_template_tokens"]),
            "template_spans": copy.deepcopy(self._rendered["template_spans"]),
            "empty": len(encoding["ids"]) == 0,
            "applied": applied,
            "value_kind": "tokenizer",
        }
        return self._emit("encode", phase="encode", stage="encode", details=details)

    def _new_pass(
        self,
        plan: dict[str, Any],
        *,
        pending_indices: list[int] | None,
        hits_delta: int,
        misses_delta: int,
        pass_phase: str,
        serial: bool,
        serial_index: int | None = None,
        serial_total: int = 0,
    ) -> None:
        s = self.s
        with s.lock:
            if pending_indices is None:
                pending = s.start_pending(
                    step_metrics=self._collect_metrics,
                    step_probe=self._pass_probe,
                    value_edit=self._value_edit,
                )
            else:
                pending = s.start_pending(
                    pending_indices=pending_indices,
                    hits_delta=hits_delta,
                    misses_delta=misses_delta,
                    step_metrics=self._collect_metrics,
                    step_probe=self._pass_probe,
                    value_edit=self._value_edit,
                )
            selected = list(pending.pending)
            token_descs = [
                {
                    "index": i,
                    "uid": int(s.ctx[i]["uid"]),
                    "id": int(s.ctx[i]["id"]),
                    "pos": float(s.eff_pos(i)),
                    "source": s.ctx[i].get("src"),
                    "hidden": bool(s.ctx[i].get("hidden")),
                }
                for i in selected
            ]
            # Last row of this pass predicts the next token; identify both positions.
            last_idx = selected[-1] if selected else len(s.ctx) - 1
            predict_pos = float(s.eff_pos(last_idx)) if s.ctx else None
            next_append = float(len(s.ctx) + int(getattr(s, "pos_offset", 0)))
            if last_idx + 1 < len(s.ctx):
                next_consume = float(s.eff_pos(last_idx + 1))
            else:
                next_consume = next_append
            self._pass_index += 1
            self._pending = pending
            self._pending_n_total = int(pending.n_pending)
            self._pass_committed_current = False
            self._pass_predicting_position = predict_pos
            self._pass_work_ms = 0.0
            self._pass_meta = {
                "pass_index": int(self._pass_index),
                "mode": "serial" if serial else "parallel",
                "phase": pass_phase,
                "batch_size": len(selected),
                "pending_indices": selected,
                "tokens": token_descs,
                "positions": [t["pos"] for t in token_descs],
                "hits_delta": int(hits_delta),
                "misses_delta": int(misses_delta),
                "recompute_slot": plan.get("recompute_slot"),
                "recompute_uid": plan.get("recompute_uid"),
                "cached_before": int(plan.get("effective_cache_len", 0)),
                "predicting_position": predict_pos,
                "consuming_position": next_consume,
                "next_append_position": next_append,
                "serial_index": serial_index,
                "serial_total": serial_total,
                "committed": False,
            }
            self._last_pass_meta = self._pass_meta

    def _stage_pending_input(self) -> StageStep:
        s = self.s
        if self._serial_queue:
            idx = self._serial_queue[0]
            with s.lock:
                plan = s.pending_plan()
                if idx >= len(s.ctx) or idx not in plan["pending"]:
                    raise StaleContinuationError("serial prompt token is no longer pending")
            hits = self._serial_hits_remaining
            self._serial_hits_remaining = 0
            serial_total = self._serial_total
            serial_index = idx
            serial = True
            pending_indices = [idx]
            misses = 1
        else:
            with s.lock:
                plan = s.pending_plan()
            serial = self.prefill == "serial"
            pending_indices = None
            hits = int(plan["hits_delta"])
            misses = int(plan["misses_delta"]) if not serial else 1
            serial_index = None
            serial_total = len(plan["pending"]) if serial else 0
            if serial and plan["pending"]:
                self._serial_queue = list(plan["pending"])
                self._serial_total = len(self._serial_queue)
                self._serial_hits_remaining = hits
                self._serial_first = True
                idx = self._serial_queue[0]
                pending_indices = [idx]
                serial_index = idx
                hits = self._serial_hits_remaining
                self._serial_hits_remaining = 0
                misses = 1
        pass_phase = self._pending_phase()
        if int(plan.get("context_length", 0)) == 0 or not plan.get("pending"):
            self._last_meta = {}
            self._pending = None
            self._pass_meta = None
            self._pass_committed_current = False
            self._next_stage = "stop"
            self._forced_stop_reason = "empty_input"
            details = {
                "empty": True,
                "pending_tokens": 0,
                "pending_indices": [],
                "tokens": [],
                "batch_size": 0,
                "mode": self.prefill,
                "phase": pass_phase,
                "context_length": int(plan.get("context_length", 0)),
                "cache": {
                    "policy": s.policy,
                    "slots": len(s.cache.meta),
                    "revision": int(s.cache.version),
                },
                "equivalence": copy.deepcopy(self.equivalence),
                "value_kind": "metadata",
            }
            return self._emit("pending_input", phase="pending_input", stage="pending_input", details=details)
        max_positions = self._max_positions()
        positions = [t["pos"] for t in plan.get("tokens", [])]
        if max_positions is not None and any(p >= max_positions for p in positions):
            self._pending = None
            self._pass_meta = None
            self._pass_committed_current = False
            self._next_stage = "stop"
            self._forced_stop_reason = "context_limit"
            details = {
                "empty": False,
                "blocked": "context_limit",
                "max_positions": int(max_positions),
                "positions": [float(p) for p in positions],
                "pending_indices": list(plan.get("pending", [])),
                "tokens": copy.deepcopy(plan.get("tokens", [])),
                "batch_size": len(plan.get("pending", [])),
                "mode": self.prefill,
                "phase": pass_phase,
                "context_length": int(plan.get("context_length", 0)),
                "cache": {
                    "policy": s.policy,
                    "slots": len(s.cache.meta),
                    "revision": int(s.cache.version),
                },
                "equivalence": copy.deepcopy(self.equivalence),
                "value_kind": "metadata",
            }
            return self._emit("pending_input", phase="pending_input", stage="pending_input", details=details)
        self._new_pass(
            plan,
            pending_indices=pending_indices,
            hits_delta=hits,
            misses_delta=misses,
            pass_phase=pass_phase,
            serial=serial,
            serial_index=serial_index,
            serial_total=serial_total,
        )
        assert self._pass_meta is not None
        meta = self._pass_meta
        self._next_stage = "model"
        details = {
            "empty": False,
            "mode": meta["mode"],
            "phase": meta["phase"],
            "pass_index": meta["pass_index"],
            "batch_size": meta["batch_size"],
            "pending_tokens": meta["batch_size"],
            "pending_indices": list(meta["pending_indices"]),
            "tokens": copy.deepcopy(meta["tokens"]),
            "positions": list(meta["positions"]),
            "hits_delta": meta["hits_delta"],
            "misses_delta": meta["misses_delta"],
            "remaining_pending": len(self._serial_queue) if serial else len(plan["pending"]),
            "serial_total": int(meta["serial_total"]),
            "recompute_slot": meta["recompute_slot"],
            "recompute_uid": meta["recompute_uid"],
            "cache": {
                "policy": s.policy,
                "slots": len(s.cache.meta),
                "hits": int(s.cache.hits),
                "misses": int(s.cache.misses),
                "revision": int(s.cache.version),
                "recompute": meta["recompute_slot"] is not None,
            },
            "predicting_position": meta["predicting_position"],
            "consuming_position": meta["consuming_position"],
            "next_append_position": meta.get("next_append_position"),
            "equivalence": copy.deepcopy(self.equivalence),
            "value_kind": "metadata",
        }
        return self._emit("pending_input", phase="pending_input", stage="pending_input", details=details)

    def _stage_model(self):
        p = self._pending
        if p is None:
            raise ContinuationError("model stage has no pending pass")
        t0 = time.perf_counter()
        try:
            step = p.step()
        except StaleContinuationError:
            self.status = "stale"
            raise
        except BaseException as exc:
            self.status = "failed"
            self.error = exc
            raise
        self._pass_work_ms += (time.perf_counter() - t0) * 1000.0
        if step is not None:
            return self._emit_forward_step(step)
        # Pass completion committed the staged cache changes.
        meta = dict(self._pass_meta or {})
        result = p.result
        if result is None:
            raise ContinuationError("forward pass finished without a result")
        logits = result.logits
        self._last_logits = logits[0].detach().clone() if logits is not None else None
        with self.s.lock:
            s = self.s
            self._pass_committed_current = True
            self._any_committed = True
            meta.update({
                "committed": True,
                "committed_at_revision": int(s.revision),
                "cache_after": {
                    "slots": len(s.cache.meta),
                    "hits": int(s.cache.hits),
                    "misses": int(s.cache.misses),
                    "revision": int(s.cache.version),
                },
                "ms_forward": round(self._pass_work_ms, 4),
            })
            self._pass_meta = meta
            self._last_pass_meta = meta
            self._pending = None
            self._refresh_expected_locked()
            self._processed_uids.update(mt["uid"] for mt in s.cache.meta if not mt.get("ghost"))
        serial_remaining = 0
        if self.prefill == "serial" and self._serial_queue:
            if self._serial_queue and self._serial_queue[0] == meta.get("serial_index"):
                self._serial_queue.pop(0)
            serial_remaining = len(self._serial_queue)
        if serial_remaining > 0:
            self._next_stage = "pending_input"
        else:
            self._serial_queue = []
            self._prefill_done = True
            if self.loop:
                self._next_stage = "sample"
                self._sample_plan = []
                self._sample_index = 0
                self._sample_work_ms = 0.0
            else:
                self._next_stage = "done"
                self.status = "complete"
                self.stop_reason = "complete"
                self._phase = "complete"
        details = {
            "pass_index": int(meta.get("pass_index", self._pass_index)),
            "mode": meta.get("mode"),
            "phase": meta.get("phase"),
            "batch_size": meta.get("batch_size"),
            "pending_indices": list(meta.get("pending_indices", [])),
            "tokens": copy.deepcopy(meta.get("tokens", [])),
            "processed_tokens": copy.deepcopy(meta.get("tokens", [])),
            "committed": True,
            "cache": copy.deepcopy(meta.get("cache_after")),
            "logits": {
                "shape": [int(n) for n in logits.shape] if logits is not None else None,
                "dtype": str(logits.dtype).replace("torch.", "") if logits is not None else None,
                "value_kind": "computed",
            },
            "predicting_position": meta.get("predicting_position"),
            "consuming_position": meta.get("consuming_position"),
            "next_consuming_position": meta.get("consuming_position"),
            "next_append_position": meta.get("next_append_position"),
            "predicts_next_position": meta.get("consuming_position"),
            "serial_remaining": serial_remaining,
            "prefill_mode": self.prefill,
            "equivalence": copy.deepcopy(self.equivalence),
            "ms_forward": round(self._pass_work_ms, 4),
            "value_kind": "computed",
        }
        if not self.loop:
            details["stop_reason"] = "complete"
        if self._next_stage == "done":
            self._last_meta = {"phase": self._phase, "stage": "forward", "details": details, "pass": self.pass_info()}
        step_out = self._emit("forward", phase=str(meta.get("phase") or self._pending_phase()), stage="forward", details=details)
        if self._next_stage == "done":
            # _emit overwrote phase; record the completed terminal state clearly.
            self._phase = "complete"
            self._last_meta["phase"] = "complete"
        return step_out

    def _stage_sample(self) -> StageStep:
        s = self.s
        if self._sampler_pass is None:
            if self._last_logits is None:
                raise ContinuationError("sample stage has no retained logits")
            with s.lock:
                history = [t["id"] for t in s.ctx]
                bias = s.logit_bias()
                self._sampler_cfg = copy.deepcopy(s.sampler.cfg)
            self._sampler_pass = SamplerContinuation(s.sampler, self._last_logits, history, bias)
            self._sample_plan = list(self._sampler_pass.plan)
            self._sample_index = 0
        t0 = time.perf_counter()
        res = self._sampler_pass.step_stage()
        self._sample_work_ms += (time.perf_counter() - t0) * 1000.0
        self._sample_index = int(res["index"]) + 1
        if self._sampler_pass.done:
            self._next_stage = "draw"
        details = {
            "stage": res["stage"],
            "index": int(res["index"]),
            "total": int(res["total"]),
            "applied": bool(res["applied"]),
            "changed": bool(res["changed"]),
            "snapshot": copy.deepcopy(res["snapshot"]),
            "sample_cycle": int(self._generated_count),
            "context_length": len(s.ctx),
            "predicting_position": self._pass_predicting_position,
            "consuming_position": self._next_consuming_position(),
            "value_kind": "derived",
            "label": "sampler stage on cloned RNG state",
            "ms_sample": round(self._sample_work_ms, 4),
        }
        return self._emit("sample", phase="sample", stage=res["stage"], details=details)

    def _stage_draw(self) -> StageStep:
        if self._sampler_pass is None:
            raise ContinuationError("draw stage has no sampler continuation")
        manual_token = None
        if self._manual_idx < len(self._manual_tokens):
            manual_token = int(self._manual_tokens[self._manual_idx])
        t0 = time.perf_counter()
        res = self._sampler_pass.draw(manual_token=manual_token)
        self._sample_work_ms += (time.perf_counter() - t0) * 1000.0
        if manual_token is not None:
            self._manual_idx += 1
        chose = res["chosen_id"]
        consuming_position = self._next_consuming_position()
        draw = {
            "chosen_id": int(chose),
            "record": copy.deepcopy(res["record"]),
            "draw_info": copy.deepcopy(res["draw_info"]),
            "gen_state": res["gen_state"],
            "mu": float(res["mu"]),
            "manual": bool(res["manual"]),
            "predicting_position": self._pass_predicting_position,
            "consuming_position": consuming_position,
            "token_index": len(self.s.ctx),
            "sample_cycle": int(self._generated_count),
            "ms_sample": round(self._sample_work_ms, 4),
        }
        self._pending_draw = draw
        self._last_draw = {k: v for k, v in draw.items() if k != "gen_state"}
        self._last_logits = None
        self._sampler_pass = None
        self._next_stage = "decode"
        details = {
            "chosen": copy.deepcopy(res["record"].get("chosen")),
            "token_id": int(chose),
            "manual": bool(res["manual"]),
            "draw": copy.deepcopy(res["draw_info"]),
            "record": copy.deepcopy(res["record"]),
            "predicting_position": self._pass_predicting_position,
            "consuming_position": consuming_position,
            "token_index": len(self.s.ctx),
            "rng": {
                "cloned": True,
                "committed": False,
                "manual_no_draw": bool(res["manual"]),
                "mu": float(res["mu"]),
            },
            "value_kind": "manual" if res["manual"] else "sampled",
            "ms_sample": round(self._sample_work_ms, 4),
        }
        return self._emit("draw", phase="draw", stage="draw", details=details)

    def _stage_decode(self) -> StageStep:
        draw = self._pending_draw
        if draw is None:
            raise ContinuationError("decode stage has no drawn token")
        tid = int(draw["chosen_id"])
        tok = self.s.tok
        decoded = decode_appended_token(tok, tid, self._output_ids, self._output_text)
        new_ids = decoded.pop("new_ids")
        decode = {
            **decoded,
            "token_index": len(self.s.ctx),
            "predicting_position": draw.get("predicting_position"),
            "consuming_position": draw.get("consuming_position"),
            "value_kind": "derived",
        }
        self._pending_decode = {
            **decode,
            "new_ids": new_ids,
            "sample_cycle": draw.get("sample_cycle"),
            "ms_sample": draw.get("ms_sample"),
        }
        self._last_decode = decode
        self._next_stage = "append"
        return self._emit("decode", phase="decode", stage="decode", details=decode)

    def _stage_append(self) -> StageStep:
        draw = self._pending_draw
        dec = self._pending_decode
        if draw is None or dec is None:
            raise ContinuationError("append stage has no decoded token")
        s = self.s
        tid = int(dec["token_id"])
        with s.lock:
            tok = s.new_tok(tid, "gen")
            s.ctx.append(tok)
            s.revision += 1
            s.trace_dirty = True
            s._sync_branch()
            SamplerContinuation.commit_state(s.sampler, draw["gen_state"], draw["mu"])
            appended_index = len(s.ctx) - 1
            record = copy.deepcopy(draw["record"])
            record.update({
                "type": "token",
                "index": int(appended_index),
                "uid": int(tok["uid"]),
                "chosen": copy.deepcopy(record.get("chosen", dec["info"])),
                "processed": int((self._pass_meta or {}).get("batch_size", 1)),
                "revision": int(s.revision),
                "ms_forward": round(float((self._pass_meta or {}).get("ms_forward", 0.0)), 4),
                "ms_sample": round(float(dec.get("ms_sample", 0.0)), 4),
                "cache_slots": len(s.cache.meta),
                "text": dec["piece"],
                "decoded_text": dec["decoded_text"],
                "predicting_position": draw.get("predicting_position"),
                "consuming_position": draw.get("consuming_position"),
            })
            s.last_step = record
            s.gen_log = (s.gen_log + [record])[-200:]
            self._output_ids = list(dec["new_ids"])
            self._output_text = str(dec["decoded_text"])
            self._output_tokens.append({
                "index": int(appended_index),
                "uid": int(tok["uid"]),
                "id": tid,
                "text": dec["piece"],
                "piece": str((dec["info"] or {}).get("piece", dec["piece"])),
                "special": bool((dec["info"] or {}).get("special", False)),
                "position": float(s.eff_pos(appended_index)),
                "predicting_position": draw.get("predicting_position"),
                "consuming_position": draw.get("consuming_position"),
                "manual": bool(draw.get("manual")),
                "ambiguous_bytes": bool(dec.get("ambiguous_bytes")),
            })
            self._generated_count += 1
            self._processed_uids.add(int(tok["uid"]))
            self._refresh_expected_locked()
            append_info = {
                "token_id": tid,
                "token": copy.deepcopy(dec["info"]),
                "index": int(appended_index),
                "uid": int(tok["uid"]),
                "position": float(s.eff_pos(appended_index)),
                "text": dec["piece"],
                "decoded_text": dec["decoded_text"],
                "predicting_position": draw.get("predicting_position"),
                "consuming_position": draw.get("consuming_position"),
                "manual": bool(draw.get("manual")),
                "revision": int(s.revision),
                "sampler_state_committed": True,
                "output_count": int(self._generated_count),
                "record": copy.deepcopy(record),
            }
        self._last_append = {k: v for k, v in append_info.items() if k != "record"}
        self._last_draw = {k: v for k, v in draw.items() if k != "gen_state"}
        self._pending_draw = None
        self._pending_decode = None
        self._next_stage = "stop"
        return self._emit("append", phase="append", stage="append", details=append_info)

    def _finish_stop(self, reason: str, details: dict[str, Any]) -> StageStep:
        self.status = "complete"
        self.stop_reason = reason
        self._next_stage = "done"
        self._phase = "complete"
        self._pending = None
        self._last_logits = None
        self._sampler_pass = None
        self._stop_details = {
            "reason": reason,
            **{k: v for k, v in details.items() if k != "stop"},
        }
        details = {"stop": True, "reason": reason, **details, "stop_details": copy.deepcopy(self._stop_details)}
        step = self._emit("stop", phase="stop", stage="stop", details=details)
        self._last_meta["phase"] = "complete"
        return step

    def _stage_stop(self) -> StageStep:
        s = self.s
        forced = getattr(self, "_forced_stop_reason", None)
        if forced:
            self._forced_stop_reason = None
            details = {
                "context_length": len(s.ctx),
                "output_count": int(self._generated_count),
                "max_tokens": int(self.max_tokens),
                "stop_strings": [x for x in self._sampler_cfg.get("stop_strings", []) if x],
                "empty": forced == "empty_input",
                "value_kind": "metadata",
            }
            return self._finish_stop(forced, details)
        app = self._last_append
        if app is None:
            raise ContinuationError("stop stage has no appended token")
        tid = int(app["token_id"])
        cfg = copy.deepcopy(s.sampler.cfg)
        reason, checks = evaluate_stop_decision(
            s.tok, tid, cfg,
            output_tokens=self._output_tokens,
            output_text=self._output_text,
            generated_count=int(self._generated_count),
            max_tokens=int(self.max_tokens),
            position=float(app["position"]),
            max_positions=self._max_positions(),
        )
        checks.update({
            "token_index": int(app["index"]),
            "context_length": len(s.ctx),
        })
        if reason is not None:
            return self._finish_stop(reason, checks)
        self._next_stage = "pending_input"
        self._phase = "decode"
        details = {
            "stop": False,
            "continue": True,
            "reason": None,
            **checks,
        }
        return self._emit("stop", phase="stop", stage="stop", details=details)

    def step(self):
        if self._legacy:
            return self._step_legacy()
        if self.status != "paused":
            if self.status == "complete":
                return None
            raise ContinuationError(f"continuation is {self.status}")
        stage = self._next_stage
        if stage == "compose":
            return self._stage_compose()
        if stage == "template":
            return self._stage_template()
        if stage == "encode":
            return self._stage_encode()
        if stage == "pending_input":
            return self._stage_pending_input()
        if stage == "model":
            return self._stage_model()
        if stage == "sample":
            return self._stage_sample()
        if stage == "draw":
            return self._stage_draw()
        if stage == "decode":
            return self._stage_decode()
        if stage == "append":
            return self._stage_append()
        if stage == "stop":
            return self._stage_stop()
        if stage == "done":
            return None
        raise ContinuationError(f"unknown runner stage {stage!r}")

    def abort(self) -> bool:
        if self._legacy:
            p = self._pending
            if p is None or self.status == "complete":
                return False
            was_paused = self.status == "paused"
            try:
                aborted = bool(p.abort())
            except Exception:
                aborted = False
            if was_paused:
                self.status = "aborted"
            self._pass_committed_current = False
            return bool(aborted) if was_paused else False
        if self.status == "complete":
            return False
        was_paused = self.status == "paused"
        had_staged = self._pending is not None or self._last_logits is not None or self._sampler_pass is not None or self._pending_draw is not None or self._pending_decode is not None
        if self._pending is not None:
            try:
                self._pending.abort()
            except Exception:
                pass
        self._pending = None
        self._last_logits = None
        self._sampler_pass = None
        self._pending_draw = None
        self._pending_decode = None
        self._stop_details = None
        if was_paused:
            self.status = "aborted"
        return bool(was_paused or had_staged)

    def snapshot(self) -> dict[str, Any]:
        """Plain metadata snapshot of prompt, pass, sampler/draw, output and stop state."""
        if self._legacy:
            return {
                "mode": "legacy",
                "loop": False,
                "prompt_provided": False,
                "prefill": "parallel",
                "phase": self._phase,
                "stage": self._next_stage,
                "next_stage": self._next_stage,
                "equivalence": copy.deepcopy(self.equivalence),
                "pass": self.pass_info(),
                "pass_detail": copy.deepcopy(self._last_pass_meta),
                "output": {"token_ids": [], "tokens": [], "text": "", "count": 0},
                "stop": None,
                "stats": {"steps": int(self.steps), "passes": 0},
            }
        prompt = None
        if self.prompt_provided:
            prompt = {
                "compose": copy.deepcopy(self._spec),
                "rendered": copy.deepcopy(self._rendered) if self._rendered is not None else None,
                "encoding": copy.deepcopy(self._encoding) if self._encoding is not None else None,
            }
        sample = {
            "plan": list(self._sample_plan),
            "completed": int(self._sample_index),
            "active": self._sampler_pass is not None,
            "completed_stages": int(self._sampler_pass.stages_done) if self._sampler_pass is not None else int(self._sample_index),
        }
        output = {
            "token_ids": list(self._output_ids),
            "tokens": copy.deepcopy(self._output_tokens),
            "text": self._output_text,
            "count": int(self._generated_count),
        }
        pass_detail = None
        if self._pass_meta is not None:
            pass_detail = {k: copy.deepcopy(v) for k, v in self._pass_meta.items()}
        return {
            "mode": "loop" if self.loop else "prompt",
            "loop": bool(self.loop),
            "prompt_provided": bool(self.prompt_provided),
            "prefill": self.prefill,
            "max_tokens": int(self.max_tokens),
            "manual_tokens_remaining": max(0, len(self._manual_tokens) - int(self._manual_idx)),
            "phase": self._phase,
            "stage": self._next_stage,
            "next_stage": self._next_stage,
            "equivalence": copy.deepcopy(self.equivalence),
            "prompt": prompt,
            "pass": self.pass_info(),
            "pass_detail": pass_detail,
            "sampling": sample,
            "draw": copy.deepcopy(self._last_draw),
            "decode": copy.deepcopy(self._last_decode),
            "append": copy.deepcopy(self._last_append),
            "stop": copy.deepcopy(self._stop_details),
            "output": output,
            "serial": {
                "queue_remaining": list(self._serial_queue),
                "total": int(self._serial_total),
            },
            "stats": {
                "steps": int(self.steps),
                "passes": int(self._pass_index),
                "tokens_generated": int(self._generated_count),
                "forward_ms": round(float((self._last_pass_meta or {}).get("ms_forward", 0.0)), 4),
                "sample_ms": round(float((self._last_draw or {}).get("ms_sample", 0.0)), 4),
            },
        }
