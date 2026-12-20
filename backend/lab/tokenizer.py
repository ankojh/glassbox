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


DEFAULT_TEMPLATE = {
    "start": "<|im_start|>",
    "end": "<|im_end|>",
    "after_role": "\n",
    "after_end": "\n",
    "default_system": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
    "generation_prompt": True,
}


class Tok:
    def __init__(self, path: str | Path):
        path = Path(path)
        self.tk = Tokenizer.from_file(str(path / "tokenizer.json"))
        raw = json.loads((path / "tokenizer.json").read_text())
        merges = raw["model"]["merges"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
        self.merge_rank = {m: i for i, m in enumerate(merges)}
        self.vocab = raw["model"]["vocab"]
        self.n_merges = len(merges)
        self.special = {t["content"]: t["id"] for t in raw.get("added_tokens", [])}
        self.size = self.tk.get_vocab_size()
        self._pieces = [self.tk.id_to_token(i) for i in range(self.size)]
        self._texts = [self.tk.decode([i], skip_special_tokens=False) for i in range(self.size)]
        self.template = dict(DEFAULT_TEMPLATE)
        self.eos_id = self.special.get("<|im_end|>", 2)

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=False)

    def piece(self, i: int) -> str:
        return self._pieces[i]

    def text(self, i: int) -> str:
        return self._texts[i]

    def info(self, i: int) -> dict:
        return {"id": i, "piece": self._pieces[i], "text": self._texts[i], "special": self._pieces[i] in self.special}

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

    def bpe_trace(self, text: str) -> dict:
        """Replay byte-level BPE merges step by step for each pre-tokenized word."""
        b2u = bytes_to_unicode()
        words = self.tk.pre_tokenizer.pre_tokenize_str(text) if self.tk.pre_tokenizer else [(text, (0, len(text)))]
        result = []
        for w, span in words[:40]:
            # pre_tokenize_str already applies the byte-level mapping
            parts = list(w) if all(ch in b2u.values() for ch in w) else [b2u[b] for b in w.encode()]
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
            ids = [self.vocab.get(p) for p in parts]
            result.append({"word": w, "span": span, "steps": steps, "ids": ids})
        return {"words": result, "n_merges": self.n_merges}

    def render_chat(self, messages: list[dict], template: dict | None = None) -> str:
        t = {**self.template, **(template or {})}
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
