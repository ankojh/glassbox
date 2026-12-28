"""Tokenizer wrapper: encoding, decoding, a step-by-step BPE trace, and the chat template."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer


@lru_cache(maxsize=1)
def bytes_to_unicode():
    """GPT-2's byte -> printable-unicode table used by byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


@lru_cache(maxsize=1)
def _unicode_to_bytes() -> dict[str, int]:
    return {c: b for b, c in bytes_to_unicode().items()}


DEFAULT_TEMPLATE = {
    "start": "<|im_start|>",
    "end": "<|im_end|>",
    "after_role": "\n",
    "after_end": "\n",
    "default_system": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
    "generation_prompt": True,
}

# Plain continuation template used when a byte-level BPE tokenizer has no
# SmolLM/chat delimiters (for example a GPT-2-style local checkpoint).
PLAIN_TEMPLATE = {
    "start": "",
    "end": "",
    "after_role": ": ",
    "after_end": "\n",
    "default_system": "",
    "generation_prompt": False,
}


# Qwen2 / Qwen2.5 ChatML template.  Selected explicitly by the Qwen2 adapter
# when the local tokenizer provides the ChatML special tokens.
QWEN2_CHAT_TEMPLATE = {
    "kind": "qwen2_chat",
    "start": "<|im_start|>",
    "end": "<|im_end|>",
    "after_role": "\n",
    "after_end": "\n",
    "default_system": "You are a helpful assistant.",
    "generation_prompt": True,
}

# Mistral instruct template (v0.1-v0.3).  System content is folded into the
# first user turn; assistant turns end with the EOS marker, as in official
# Mistral tokenizer_config chat templates.
MISTRAL_INSTRUCT_TEMPLATE = {
    "kind": "mistral_instruct",
    "start": "[INST] ",
    "end": " [/INST]",
    "after_role": "",
    "after_end": "",
    "default_system": "",
    "generation_prompt": False,
    "eos_text": "</s>",
    "bos_text": "<s>",
}


class Tok:
    def __init__(self, path: str | Path, *, template_kind: str | None = None):
        path = Path(path)
        self.tk = Tokenizer.from_file(str(path / "tokenizer.json"))
        raw = json.loads((path / "tokenizer.json").read_text())
        self._raw_json = raw
        self._custom_codec = None
        self.vocab_fingerprint: str | None = None
        # Ticket 41 trained vocabulary: the standard tokenizer.json stays
        # loadable by the installed tokenizer library while a sibling export
        # record / builder provenance supplies the exact training config
        # (normalization, pre-tokenization, reserved priority).  Use the same
        # authoritative Python byte-level BPE codec for encoding/decoding.
        codec_config = None
        export_file = path / "export.json"
        builder_file = path / "glassbox.builder.json"
        try:
            if export_file.is_file():
                exp_obj = json.loads(export_file.read_text())
                if isinstance(exp_obj, dict) and exp_obj.get("schema") == "glassbox.v2.vocab-export" \
                        and isinstance(exp_obj.get("config"), dict):
                    codec_config = exp_obj["config"]
            if codec_config is None and builder_file.is_file():
                b_obj = json.loads(builder_file.read_text())
                vb = b_obj.get("vocab_binding") if isinstance(b_obj, dict) else None
                if isinstance(vb, dict) and vb.get("source") == "trained_vocab_export" \
                        and isinstance(vb.get("tokenizer_config"), dict):
                    codec_config = vb["tokenizer_config"]
        except Exception:
            codec_config = None
        if isinstance(codec_config, dict):
            try:
                from . import vocab as VOCABMOD
                pairs = []
                for m in raw["model"]["merges"]:
                    parts = m.split(" ") if isinstance(m, str) else list(m)
                    if len(parts) != 2:
                        raise ValueError("malformed trained merge rule")
                    pairs.append((parts[0], parts[1]))
                self._custom_codec = VOCABMOD.ByteBPECodec(codec_config, pairs)
                self.vocab_fingerprint = VOCABMOD.codec_fingerprint(self._custom_codec)
            except Exception as exc:
                raise ValueError(f"invalid glassbox trained tokenizer: {type(exc).__name__}: {exc}") from None
        merges = raw["model"]["merges"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
        self.merges = merges
        self.merge_rank = {m: i for i, m in enumerate(merges)}
        self.vocab = raw["model"]["vocab"]
        self.n_merges = len(merges)
        self.added_tokens = list(raw.get("added_tokens", []))
        self.special = {t["content"]: t["id"] for t in self.added_tokens}
        self.model_config = {
            k: raw["model"].get(k)
            for k in (
                "type", "dropout", "unk_token", "continuing_subword_prefix",
                "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges",
            )
        }
        self.tokenizer_config = {
            "version": raw.get("version"),
            "normalizer": raw.get("normalizer"),
            "pre_tokenizer": raw.get("pre_tokenizer"),
            "post_processor": raw.get("post_processor"),
            "decoder": raw.get("decoder"),
            "truncation": raw.get("truncation"),
            "padding": raw.get("padding"),
        }
        self.size = self._custom_codec.effective_vocab if self._custom_codec is not None else self.tk.get_vocab_size()
        if self._custom_codec is not None:
            # The Rust loader can compact sparse model vocab ids; the
            # authoritative trained tokenizer uses the exported contiguous id
            # map (256 bytes, reserved symbols in order, then merge rank).
            codec = self._custom_codec
            self.vocab = dict(codec.vocab)
            self._pieces = [codec.id_to_piece[i] for i in range(codec.effective_vocab)]
            self._texts = [
                codec.special_by_id[i] if i in codec.special_by_id
                else bytes(codec.piece_bytes(codec.id_to_piece[i])).decode("utf-8", "replace")
                for i in range(codec.effective_vocab)
            ]
        else:
            self._pieces = [self.tk.id_to_token(i) for i in range(self.size)]
            self._texts = [self.tk.decode([i], skip_special_tokens=False) for i in range(self.size)]
        self._profile_cache: dict | None = None
        if template_kind is None:
            if "<|im_start|>" in self.special and "<|im_end|>" in self.special:
                self.template = dict(DEFAULT_TEMPLATE)
                self.template_kind = "smollm_chat"
                self.eos_id = self.special.get("<|im_end|>", 2)
            else:
                self.template = dict(PLAIN_TEMPLATE)
                self.template_kind = "plain_continuation"
                if "<|endoftext|>" in self.special:
                    self.eos_id = int(self.special["<|endoftext|>"])
                elif "<|im_end|>" in self.special:
                    self.eos_id = int(self.special["<|im_end|>"])
                else:
                    self.eos_id = int(self.special.get("</s>", 2 if self.size > 2 else max(0, self.size - 1)))
        else:
            self.eos_id = int(self.special.get("</s>", self.special.get("<|im_end|>", self.special.get("<|endoftext|>", 2 if self.size > 2 else max(0, self.size - 1)))))
            self.apply_template_profile(template_kind)

    def apply_template_profile(self, kind: str) -> None:
        """Bind the explicit chat template selected by a validated model adapter."""
        kind = str(kind)
        if kind == "smollm_chat":
            if "<|im_start|>" not in self.special or "<|im_end|>" not in self.special:
                raise ValueError("smollm_chat template requires <|im_start|> and <|im_end|> added tokens")
            self.template = dict(DEFAULT_TEMPLATE)
            self.template_kind = "smollm_chat"
            if "<|im_end|>" in self.special:
                self.eos_id = int(self.special["<|im_end|>"])
        elif kind == "qwen2_chat":
            if "<|im_start|>" not in self.special or "<|im_end|>" not in self.special:
                raise ValueError("qwen2_chat template requires <|im_start|> and <|im_end|> added tokens")
            self.template = dict(QWEN2_CHAT_TEMPLATE)
            self.template_kind = "qwen2_chat"
        elif kind == "mistral_instruct":
            if "<s>" not in self.special or "</s>" not in self.special:
                raise ValueError("mistral_instruct template requires <s> and </s> added tokens")
            self.template = dict(MISTRAL_INSTRUCT_TEMPLATE)
            self.template_kind = "mistral_instruct"
            self.eos_id = int(self.special["</s>"])
        elif kind == "plain_continuation":
            self.template = dict(PLAIN_TEMPLATE)
            self.template_kind = "plain_continuation"
            if "<|endoftext|>" in self.special:
                self.eos_id = int(self.special["<|endoftext|>"])
            elif "<|im_end|>" in self.special:
                self.eos_id = int(self.special["<|im_end|>"])
            elif "</s>" in self.special:
                self.eos_id = int(self.special["</s>"])
            else:
                self.eos_id = int(self.special.get("</s>", 2 if self.size > 2 else max(0, self.size - 1)))
        else:
            raise ValueError(f"unknown tokenizer template profile {kind!r}")
        self._profile_cache = None

    def encode(self, text: str) -> list[int]:
        if self._custom_codec is not None:
            return self._custom_codec.encode(text)
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_with_offsets(self, text: str) -> dict:
        """Encode text retaining exact tokenizer character offsets and special flags."""
        if self._custom_codec is not None:
            codec = self._custom_codec
            detail = codec.token_details(text)
            normalized = detail["normalized_text"]
            char_at_byte = [0]
            pos = 0
            for ch in normalized:
                b = len(ch.encode("utf-8"))
                char_at_byte.extend([pos] * b)
                pos += 1
            char_at_byte.append(len(normalized))
            tokens = []
            offsets = []
            byte_cursor = 0
            for idx, tok in enumerate(detail["tokens"]):
                nbytes = int(tok["byte_len"])
                start = char_at_byte[min(byte_cursor, len(char_at_byte) - 1)]
                byte_cursor += nbytes
                end = char_at_byte[min(byte_cursor, len(char_at_byte) - 1)]
                offsets.append([int(start), int(end)])
                tokens.append({
                    "index": idx, "id": int(tok["id"]), "piece": tok["piece"],
                    "text": tok["text"], "offsets": [int(start), int(end)],
                    "special": bool(tok["special"]),
                })
            return {"ids": detail["ids"], "offsets": offsets, "tokens": tokens,
                    "encoder": "glassbox_vocab_python", "normalized_text": normalized}
        enc = self.tk.encode(text, add_special_tokens=False)
        ids = [int(i) for i in enc.ids]
        raw_offsets = list(getattr(enc, "offsets", []) or [])
        special_ids = set(self.special.values())
        tokens = []
        offsets = []
        for idx, tid in enumerate(ids):
            if idx < len(raw_offsets):
                a, b = raw_offsets[idx]
                start, end = int(a), int(b)
            else:
                start = end = 0
            offsets.append([start, end])
            piece = self.piece(tid)
            txt = self.text(tid)
            special = tid in special_ids or piece in self.special or txt in self.special
            tokens.append({
                "index": idx,
                "id": tid,
                "piece": piece,
                "text": txt,
                "offsets": [start, end],
                "special": bool(special),
            })
        return {"ids": ids, "offsets": offsets, "tokens": tokens, "encoder": "tokenizers"}

    def decode(self, ids) -> str:
        if self._custom_codec is not None:
            return self._custom_codec.decode(list(ids))
        return self.tk.decode(list(ids), skip_special_tokens=False)

    def piece(self, i: int) -> str:
        return self._pieces[i]

    def text(self, i: int) -> str:
        return self._texts[i]

    def bytes_of(self, i: int) -> list[int]:
        """The bytes a token stands for. A piece of a character has bytes of its own, although it has no letter."""
        piece = self._pieces[i]
        if i not in set(self.special.values()):
            u2b = _unicode_to_bytes()
            if all(ch in u2b for ch in piece):
                return [u2b[ch] for ch in piece]
        return list(self._texts[i].encode("utf-8"))

    def info(self, i: int) -> dict:
        return {"id": i, "piece": self._pieces[i], "text": self._texts[i], "special": self._pieces[i] in self.special}

    def validate_id(self, tid) -> int:
        """Validate a token id against this tokenizer's vocabulary without model math."""
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"token id must be an integer, got {tid!r}")
        if tid < 0 or tid >= int(self.size):
            raise ValueError(f"token id {tid} is outside vocabulary range [0, {self.size})")
        return int(tid)

    def interface_contract(self) -> dict:
        """Explicit tokenizer/stop-policy surface consumed by the local adapter registry."""
        return {
            "configuration": {"size": int(self.size), "template": dict(self.template),
                              "template_kind": getattr(self, "template_kind", "smollm_chat"),
                              "model_config": dict(self.model_config)},
            "tokenizer": {"byte_level_bpe": True, "vocab_entries": len(self.vocab), "merges": self.n_merges,
                          "added_tokens": len(self.added_tokens), "special": dict(self.special)},
            "modality": {"supported": ["text"]},
            "stop_policy": {"eos_id": int(self.eos_id), "special_ids": sorted(set(int(v) for v in self.special.values()))},
        }

    def profile(self) -> dict:
        """Honest summary of installed tokenizer configuration and vocabulary counts."""
        if self._profile_cache is not None:
            return self._profile_cache
        special_ids = sorted(set(int(v) for v in self.special.values()))
        special_set = set(special_ids)
        added_ids = sorted(int(t["id"]) for t in self.added_tokens if isinstance(t.get("id"), int))
        raw_model_vocab = len(self.vocab)
        b2u_vals = set(bytes_to_unicode().values())
        # A base-vocab entry is a single byte-level symbol iff it is one mapped byte.
        single_byte_pieces = 0
        for piece in self._pieces:
            if piece is not None and len(piece) == 1 and piece in b2u_vals:
                single_byte_pieces += 1
        unavailable = [
            {
                "field": "rust_internal_merge_schedule",
                "available": False,
                "label": "Rust tokenizers internal merge scheduling state is not exposed; merge replays are reconstructed in Python from tokenizer.json merges/ranks and verified against the installed encoder when enabled.",
            },
            {
                "field": "normalizer_internals",
                "available": bool(self.tokenizer_config.get("normalizer")),
                "label": (
                    "normalizer internals are unavailable; tokenizer.json declares no normalizer, so the normalized track is the identity derived from rendered text."
                    if not self.tokenizer_config.get("normalizer")
                    else "normalizer declared in tokenizer.json; exact intermediate rules are not exposed by this wrapper."
                ),
            },
            {
                "field": "pretokenizer_regex_engine",
                "available": False,
                "label": "Regex engine internals are not exposed; installed pre_tokenizer output is read from tokenizers.pre_tokenizer.pre_tokenize_str when available.",
            },
            {
                "field": "byte_fallback",
                "available": False,
                "label": "SentencePiece-style byte_fallback is disabled in this vocabulary; byte-level BPE pieces are decoded through the GPT-2 byte-to-unicode table instead.",
            },
        ]
        prof = {
            "type": self.model_config.get("type") or "BPE",
            "vocab_size": int(self.size),
            "model_vocab_entries": int(raw_model_vocab),
            "added_tokens": len(self.added_tokens),
            "special_tokens": len(self.special),
            "special_ids": special_ids,
            "merges": int(self.n_merges),
            "unique_merge_pairs": int(len(self.merge_rank)),
            "single_byte_pieces": int(single_byte_pieces),
            "vocabulary": {
                "total": int(self.size),
                "model_entries": int(raw_model_vocab),
                "added": len(self.added_tokens),
                "special": len(self.special),
                "merges": int(self.n_merges),
                "unique_merges": int(len(self.merge_rank)),
                "byte_level_single_byte_pieces": int(single_byte_pieces),
                "byte_fallback": bool(self.model_config.get("byte_fallback")),
                "unk_token": self.model_config.get("unk_token"),
                "dropout": self.model_config.get("dropout"),
                "ignore_merges": bool(self.model_config.get("ignore_merges")),
            },
            "normalizer": self.tokenizer_config.get("normalizer"),
            "pre_tokenizer": self.tokenizer_config.get("pre_tokenizer"),
            "post_processor": self.tokenizer_config.get("post_processor"),
            "decoder": self.tokenizer_config.get("decoder"),
            "model_config": dict(self.model_config),
            "special_tokens": [
                {"id": int(t["id"]), "content": t["content"], "special": bool(t.get("special", False))}
                for t in self.added_tokens
            ],
            "offsets": {
                "character": "Unicode code point offsets into rendered text (tokenizers offsets, exact when installed encoder is used)",
                "byte": "UTF-8 byte offsets reconstructed from byte-level token pieces and verified against text bytes",
            },
            "unavailable_internals": unavailable,
            "labels": {
                "source": "installed tokenizer.json metadata",
                "byte_level": "GPT-2 byte-level BPE mapping (reversible for all 256 byte values)",
            },
        }
        self._profile_cache = prof
        return prof

    def search(self, q: str, limit: int = 60) -> list[dict]:
        out = []
        if q.strip().lstrip("#").isdigit():
            i = int(q.strip().lstrip("#"))
            if 0 <= i < self.size:
                return [self.info(i)]
        ql = q.lower()
        exact = [i for i, t in enumerate(self._texts) if t == q or t.strip() == q]
        out.extend(exact)
        for i, t in enumerate(self._texts):
            if len(out) >= limit:
                break
            if i not in out and ql in t.lower():
                out.append(i)
        return [self.info(i) for i in out[:limit]]

    def _words(self, text: str) -> list[tuple[str, tuple]]:
        """The stretches merging never crosses, each written with the byte-level mapping."""
        b2u = bytes_to_unicode()
        known = set(b2u.values())
        words = self.tk.pre_tokenizer.pre_tokenize_str(text) if self.tk.pre_tokenizer else [(text, (0, len(text)))]
        # pre_tokenize_str already applies the byte-level mapping
        return [(w if all(ch in known for ch in w) else "".join(b2u[b] for b in w.encode()), span) for w, span in words]

    def _replay(self, word: str) -> list[dict]:
        """Merge one byte-mapped word, always taking the pair with the lowest rank, until no rule fits."""
        parts = list(word)
        steps = [{"parts": parts[:], "merged": None, "rank": None}]
        while len(parts) > 1:
            best, best_rank = None, None
            for a, b in zip(parts, parts[1:]):
                r = self.merge_rank.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = (a, b), r
            if best is None:
                break
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
            steps.append({"parts": parts[:], "merged": list(best), "rank": best_rank})
        return steps

    def bpe_trace(self, text: str) -> dict:
        """Replay byte-level BPE merges step by step for each pre-tokenized word."""
        result = []
        for w, span in self._words(text)[:40]:
            steps = self._replay(w)
            result.append({"word": w, "span": span, "steps": steps, "ids": [self.vocab.get(p) for p in steps[-1]["parts"]]})
        return {"words": result, "n_merges": self.n_merges}

    def word_around(self, ids: list[int], i: int, max_bytes: int = 48) -> dict:
        """The word that token ``i`` of a text was cut from, with the merges that made its pieces.

        ``made`` is False when the pieces in the text are not the ones the tokenizer would cut, which
        happens when the model wrote them or somebody edited them. A very long word is replayed for the
        one piece only (``scope`` "piece"); ``steps`` is None when this tokenizer cannot be replayed.
        """
        specials = set(self.special.values())
        base = {"i": i, "from": i, "to": i, "n_merges": self.n_merges, "special": ids[i] in specials,
                "scope": "piece", "made": True, "word": self.piece(ids[i]), "steps": None}
        if base["special"]:
            return base
        u2b = {c: b for b, c in bytes_to_unicode().items()}
        lo, hi = i, i + 1
        while lo > 0 and ids[lo - 1] not in specials:
            lo -= 1
        while hi < len(ids) and ids[hi] not in specials:
            hi += 1
        pieces = [self.piece(t) for t in ids[lo:hi]]

        def alone():
            """Only this piece. Its own merges are the same whatever stands around it."""
            piece = pieces[i - lo]
            if len(piece) <= 4 * max_bytes and all(ch in u2b for ch in piece):
                steps = self._replay(piece)
                if steps[-1]["parts"] == [piece]:
                    return {**base, "steps": steps}
            return base

        mapped = "".join(pieces)
        if not all(ch in u2b for ch in mapped):
            return alone()
        try:
            words = [w for w, _ in self._words(bytes(u2b[ch] for ch in mapped).decode("utf-8"))]
        except UnicodeDecodeError:
            return alone()  # an edit left half a character behind
        if "".join(words) != mapped:
            return alone()
        starts, at = [], 0
        for p in pieces:
            starts.append(at)
            at += len(p)
        a = 0
        for word in words:
            if starts[i - lo] < a + len(word):
                break
            a += len(word)
        b = a + len(word)
        inside = [k for k, p in enumerate(pieces) if starts[k] < b and starts[k] + len(p) > a]
        if len(word) > max_bytes:
            return alone()
        steps = self._replay(word)
        # A tokenizer with rules of its own (a trained export) may cut differently from this replay.
        if [self.vocab.get(p) for p in steps[-1]["parts"]] != self.encode(bytes(u2b[ch] for ch in word).decode("utf-8", "replace")):
            return base
        return {**base, "from": lo + inside[0], "to": lo + inside[-1], "scope": "word", "word": word, "steps": steps,
                "made": [pieces[k] for k in inside] == steps[-1]["parts"]}

    def render_chat(self, messages: list[dict], template: dict | None = None) -> str:
        return self.render_chat_segments(messages, template)[0]

    def render_chat_segments(self, messages: list[dict], template: dict | None = None):
        """Render the chat template and return segments aligned to the exact string.

        Template delimiters and an injected default system message are marked as
        template spans; explicit message contents keep their source message index
        and content-local character span.
        """
        t = {**self.template, **(template or {})}
        kind = str(t.get("kind") or getattr(self, "template_kind", "smollm_chat"))
        if kind == "mistral_instruct":
            return self._render_mistral_segments(messages, template)
        original = list(messages)
        msgs = list(original)
        if t.get("default_system") and (not msgs or msgs[0]["role"] != "system"):
            originals = [dict(m, _injected=False, _original_index=i) for i, m in enumerate(msgs)]
            msgs = [{
                "role": "system", "content": t["default_system"], "open": False,
                "_injected": True, "_original_index": None,
            }] + originals
        else:
            msgs = [dict(m, _injected=False, _original_index=i) for i, m in enumerate(msgs)]

        segments: list[dict] = []
        out: list[str] = []

        def add(kind: str, text: str, **meta):
            if not text:
                return
            start = sum(len(x) for x in out)
            out.append(text)
            seg = {"kind": kind, "text": text, "start": start, "end": start + len(text), **meta}
            segments.append(seg)

        for m in msgs:
            add("template", t["start"], template=True, special_token=t["start"] if t["start"] in self.special else None)
            add("template", m["role"], template=True, role=m["role"])
            add("template", t["after_role"], template=True, role=m["role"])
            content = m.get("content", "")
            kind = "template_injected" if m.get("_injected") else "content"
            add(
                kind, content,
                template=bool(m.get("_injected")),
                message_index=m.get("_original_index"),
                role=m.get("role"),
                source="template:default_system" if m.get("_injected") else f"message:{m.get('_original_index')}",
            )
            if not m.get("open"):
                add("template", t["end"], template=True, special_token=t["end"] if t["end"] in self.special else None)
                add("template", t["after_end"], template=True)
        if t.get("generation_prompt") and (not msgs or not msgs[-1].get("open")):
            add("template", t["start"], template=True, special_token=t["start"] if t["start"] in self.special else None, generation_prompt=True)
            add("template", "assistant" + t["after_role"], template=True, generation_prompt=True)
        text = "".join(out)
        # Defensive: keep the exact public render_chat output authoritative.
        expected = self._render_chat_text(messages, template)
        if expected != text:
            return expected, [{"kind": "rendered", "text": expected, "start": 0, "end": len(expected), "template": True}], {
                "template_mismatch": True,
            }
        return text, segments, {"template_mismatch": False}

    def _render_mistral_text(self, messages: list[dict], template: dict | None = None) -> str:
        t = {**self.template, **(template or {})}
        msgs = list(messages)
        if not msgs:
            return ""
        # Fold a leading system message into the first user turn, as the
        # official Mistral Instruct template does.
        system_text = ""
        if msgs and msgs[0].get("role") == "system":
            system_text = str(msgs[0].get("content", ""))
            msgs = msgs[1:]
        out = str(t.get("bos_text") or "")
        first_user = True
        for m in msgs:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            if role == "user":
                if first_user and system_text:
                    if content:
                        content = system_text + "\n\n" + content
                    else:
                        content = system_text
                first_user = False
                out += str(t.get("start") or "[INST] ") + content + str(t.get("end") or " [/INST]")
            elif role == "assistant":
                out += content + str(t.get("eos_text") or "</s>")
            elif role == "system":
                # A later system message is treated as leading context for the
                # next user turn rather than emitting an unsupported role tag.
                system_text = content
        return out

    def _render_mistral_segments(self, messages: list[dict], template: dict | None = None):
        t = {**self.template, **(template or {})}
        msgs = list(messages)
        segments: list[dict] = []
        out: list[str] = []

        def add(kind: str, text: str, **meta):
            if not text:
                return
            start = sum(len(x) for x in out)
            out.append(text)
            segments.append({"kind": kind, "text": text, "start": start, "end": start + len(text), **meta})

        add("template", str(t.get("bos_text") or ""), template=True, bos=True)
        system_idx = None
        if msgs and msgs[0].get("role") == "system":
            system_idx = 0
            system_content = str(msgs[0].get("content", "") or "")
            msgs = msgs[1:]
        else:
            system_content = ""
        first_user = True
        for m in msgs:
            role = str(m.get("role", "user"))
            content = str(m.get("content", "") or "")
            if role == "user":
                add("template", str(t.get("start") or "[INST] "), template=True, special_token=t.get("start") if str(t.get("start")) in self.special else None)
                if first_user and system_idx is not None and system_content:
                    add("template", system_content, template=True, template_injected=True, source="message:0", message_index=0, role="system")
                    if content:
                        add("template", "\n\n", template=True)
                first_user = False
                add("content", content, message_index=messages.index(m), role="user", source=f"message:{messages.index(m)}")
                add("template", str(t.get("end") or " [/INST]"), template=True, special_token=t.get("end") if str(t.get("end")) in self.special else None, generation_prompt=True)
            elif role == "assistant":
                add("content", content, message_index=messages.index(m), role="assistant", source=f"message:{messages.index(m)}")
                add("template", str(t.get("eos_text") or "</s>"), template=True, special_token=str(t.get("eos_text") or "</s>") if str(t.get("eos_text") or "</s>") in self.special else None)
            elif role == "system":
                add("template", content, template=True, template_injected=True, source=f"message:{messages.index(m)}", message_index=messages.index(m), role="system")
        text = "".join(out)
        expected = self._render_mistral_text(messages, template)
        if expected != text:
            return expected, [{"kind": "rendered", "text": expected, "start": 0, "end": len(expected), "template": True}], {
                "template_mismatch": True,
            }
        return text, segments, {"template_mismatch": False}

    def _render_chat_text(self, messages: list[dict], template: dict | None = None) -> str:
        t = {**self.template, **(template or {})}
        kind = str(t.get("kind") or getattr(self, "template_kind", "smollm_chat"))
        if kind == "mistral_instruct":
            return self._render_mistral_text(messages, template)
        msgs = list(messages)
        if t.get("default_system") and (not msgs or msgs[0]["role"] != "system"):
            msgs = [{"role": "system", "content": t["default_system"]}] + msgs
        s = ""
        for m in msgs:
            s += f'{t["start"]}{m["role"]}{t["after_role"]}{m["content"]}'
            if not m.get("open"):
                s += f'{t["end"]}{t["after_end"]}'
        if t.get("generation_prompt") and (not msgs or not msgs[-1].get("open")):
            s += f'{t["start"]}assistant{t["after_role"]}'
        return s
