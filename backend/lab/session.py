"""The lab session: the context, the KV cache, interventions, sampling and generation.

Context tokens are dicts: {uid, id, pos (custom position or None), hidden, src}.
The KV cache is a list of slots. A slot remembers which context token (uid) it was
computed from, so it can become *stale* (the token changed but the cache kept the old
keys/values) or a *ghost* (the token was deleted but its keys/values are still there).
"""
from __future__ import annotations

import bisect
import copy
import difflib
import hashlib
import itertools
import math
import re
import threading
import time

import torch

from .events import json_safe
from .runner import ForwardContinuation, PendingPass
from .sampler import NEG, Sampler

ROW_DIM2 = {"scores", "pattern"}  # hooks whose query-row axis is dim 2 instead of dim 1
CAPTURE = ["embed", "resid_pre", "q", "k", "v", "pattern", "z", "attn_out", "resid_mid", "act", "mlp_out", "resid_post"]
_RUN_IDS = itertools.count(1)
_UNSET = object()
TRACE_ROWS = 16  # positions scored at a time while a trace is stored


def _iv_summary(iv: dict) -> dict:
    """Compact JSON-safe description of one intervention for provenance metadata."""
    out = {"id": iv.get("id"), "type": iv.get("type")}
    for k, v in iv.items():
        if k in ("id", "type"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = json_safe(v)
        elif isinstance(v, (list, tuple)) and len(v) <= 16 and all(
            isinstance(x, (str, int, float, bool)) or x is None for x in v
        ):
            out[k] = json_safe(list(v))
    return out


def apply_embed_edit_tensor(x: torch.Tensor, rows: torch.Tensor, iv: dict, E: torch.Tensor) -> torch.Tensor:
    """Apply one occurrence-scoped ``embed_edit`` intervention to embedding rows.

    Operates on the gathered embedding tensor ``x`` [B, T, d] after the stored
    row / optional embedding scale and before the effective embed hook output.
    The edit spec never stores a tensor: every mode re-derives its result from
    the current model row table (and a local seeded generator for noise), so
    the same helper drives live forward passes, previews and replays.
    """
    spec = iv.get("edit") if isinstance(iv.get("edit"), dict) else {}
    mode = str(spec.get("mode") or "")
    if not bool(rows.any()):
        return x
    sel = x[:, rows]
    out = sel.clone()
    if mode == "interpolate":
        other = E[int(spec.get("other_token_id", 0))].to(dtype=sel.dtype, device=sel.device)
        alpha = float(spec.get("alpha", 1.0))
        out = (1.0 - alpha) * sel + alpha * other
    elif mode == "swap":
        other = E[int(spec.get("other_token_id", 0))].to(dtype=sel.dtype, device=sel.device)
        out = other.expand_as(sel).clone()
    elif mode == "arithmetic":
        out = sel.clone()
        for term in spec.get("terms") or []:
            if not isinstance(term, dict):
                continue
            vec = E[int(term.get("token_id", 0))].to(dtype=sel.dtype, device=sel.device)
            out = out + float(term.get("coef", 0.0)) * vec
    elif mode == "noise":
        rms = sel.pow(2).mean(-1, keepdim=True).sqrt()
        g = torch.Generator().manual_seed(int(spec.get("seed", 0)))
        noise = torch.randn(sel.shape, generator=g, dtype=torch.float32).to(dtype=sel.dtype, device=sel.device)
        out = sel + noise * float(spec.get("std", 0.0)) * rms
    elif mode == "scale":
        out = sel * float(spec.get("factor", 1.0))
    y = x.clone()
    y[:, rows] = out.to(dtype=x.dtype, device=x.device)
    return y


class KVCache:
    """Committed KV storage plus a bounded audit log of cache reads/writes.

    ``meta`` carries one dict per slot (uid/id/pos plus edit/visibility state and
    write dependency revisions). ``K``/``V`` are the authoritative committed
    tensors [n_layers][Hkv][slots][dh]; pending writes live privately in a
    PendingPass until commit and are never counted in ``nbytes()``.
    """

    MAX_LOG = 256

    def __init__(self, n_slots: int, Hkv: int, dh: int):
        self.n_layers, self.Hkv, self.dh = n_slots, Hkv, dh
        self.K = [torch.zeros(Hkv, 0, dh) for _ in range(n_slots)]
        self.V = [torch.zeros(Hkv, 0, dh) for _ in range(n_slots)]
        self.meta: list[dict] = []
        self.hits = 0  # tokens served from cache (prefix reuse)
        self.misses = 0  # tokens that had to be computed
        self.version = 0  # bumps on every cache mutation (continuation validity)
        self.log: list[dict] = []
        self.log_seq = 0

    def record(self, op: str, **fields) -> dict:
        self.log_seq += 1
        entry = {"seq": int(self.log_seq), "op": str(op), "at": time.time(), "version": int(self.version), **copy.deepcopy(fields)}
        self.log.append(entry)
        if len(self.log) > self.MAX_LOG:
            self.log = self.log[-self.MAX_LOG:]
        return entry

    def __len__(self):
        return len(self.meta)

    def append(self, new_k, new_v, metas):
        for s in range(self.n_layers):
            self.K[s] = torch.cat([self.K[s], new_k[s][0].permute(1, 0, 2)], 1)
            self.V[s] = torch.cat([self.V[s], new_v[s][0].permute(1, 0, 2)], 1)
        self.meta.extend(metas)
        self.version += 1

    def remove(self, idx):
        idx = set(idx)
        if not idx:
            return
        keep = torch.tensor([i for i in range(len(self.meta)) if i not in idx], dtype=torch.long)
        for s in range(self.n_layers):
            self.K[s] = self.K[s][:, keep]
            self.V[s] = self.V[s][:, keep]
        self.meta = [m for i, m in enumerate(self.meta) if i not in idx]
        self.version += 1

    def nbytes(self):
        return sum(k.numel() * 4 + v.numel() * 4 for k, v in zip(self.K, self.V))


class Trace:
    """Everything captured from one full (uncached) forward pass over the context."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _finite(v):
    return v if v is None or math.isfinite(v) else None


def temperature_curve(logits: torch.Tensor, step: float = 0.05, top: float = 3.0) -> dict[str, Any]:
    """T * log(sum(exp(score / T))) on an even grid of temperatures from 0.

    With it a page gets the exact chance of any token at any temperature, over the
    whole vocabulary, as exp((score - free(T)) / T), without another run.
    """
    x = logits.detach().double().reshape(-1)
    x = x[torch.isfinite(x)]
    if not x.numel():
        return {"step": step, "free": []}
    free = [float(x.max())]
    for i in range(1, int(round(top / step)) + 1):
        t = i * step
        free.append(float(t * torch.logsumexp(x / t, 0)))
    return {"step": step, "free": free}


class Session:
    run_end: dict | None = None  # how the last writing run ended, and after which token

    def __init__(self, model, tok, *, auto_compose: bool = True):
        self.m = model
        self.tok = tok
        self.sampler = Sampler(tok)
        self.lock = threading.RLock()
        self.uids = itertools.count(1)
        self.ctx: list[dict] = []
        self.interventions: list[dict] = []
        self.iv_ids = itertools.count(1)
        self.vectors: dict[str, dict] = {}
        self.policy = "truncate"  # truncate | keep
        self.pos_offset = 0
        self.cache_window: int | None = None  # bounded KV cache capacity (None = unbounded)
        self.evicted_tokens: dict[int, dict] = {}  # uid -> token snapshot evicted by bounded cache
        self.cache = self._new_cache()
        self.trace: Trace | None = None
        self.trace_dirty = True
        self.stop_flag = False
        self.compose = {
            "mode": "chat",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Write one short sentence about the ocean."},
            ],
            "raw": "Once upon a time, in a small village by the sea,",
        }
        self.branches: dict[int, dict] = {}
        self.branch_ids = itertools.count(1)
        self.branch = None
        self.last_step = None
        self.gen_log: list[dict] = []
        self.run_id = f"run-{next(_RUN_IDS)}"
        self.revision = 0  # session state revision; every mutation bumps it
        self.compute_revision = 0  # weights/knobs/interventions affecting forward math
        self.pass_count = 0  # forward passes recorded with an event sink
        self.event_sink = None  # opt-in metadata sink; None keeps v1 behavior untouched
        if auto_compose:
            try:
                self.apply_compose()
            except ValueError as exc:
                # A tiny finite-context checkpoint (e.g. a GPT-2 fixture with a short
                # learned position table) may not fit the default demo prompt; keep
                # the session usable with the prefix that fits and let the caller
                # submit a shorter prompt.
                limit = getattr(model, "P", None) or getattr(model, "effective_position_limit", None)
                if (getattr(model, "position_scheme", "") == "learned_absolute_table"
                        or getattr(model, "enforce_position_policy", False)) and limit:
                    try:
                        ids = self.tok.encode(self.render_compose())[: int(limit)]
                        self.set_ids(ids)
                    except Exception:
                        self.ctx = []
                        self.reset_cache()
                else:
                    raise
        b = self._new_branch("main", None, None)
        self.branch = b["id"]

    # ------------------------------------------------------------------ cache
    def _new_cache(self):
        return KVCache(len(self.m.order()), self.m.Hkv, self.m.dh)

    def reset_cache(self, reason: str | None = None):
        old = getattr(self, "cache", None)
        self.cache = self._new_cache()
        self.evicted_tokens = {}
        if old is not None:
            self.cache.log = list(getattr(old, "log", []) or [])[-KVCache.MAX_LOG:]
            self.cache.log_seq = int(getattr(old, "log_seq", 0) or 0)
            if reason:
                self.cache.record(reason, revision=int(self.revision), slots_before=len(getattr(old, "meta", []) or []), bytes_before=int(old.nbytes()), slots_after=0, bytes_after=0)

    def set_cache_window(self, size: int | None) -> list[dict]:
        """Set the bounded KV cache capacity and evict oldest absolute positions.

        ``None`` disables bounding.  A positive integer keeps at most ``size``
        most-recent cache slots; absolute token positions are never rewritten.
        """
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("cache_window must be null or a positive integer")
            size = int(size)
        with self.lock:
            previous = getattr(self, "cache_window", None)
            self.cache_window = size
            if size is None and previous is not None and self.evicted_tokens:
                # Turning eviction off makes previously evicted tokens pending
                # again so the next prefill can restore the full cache.
                self.evicted_tokens = {}
                self.cache.version += 1
                self.revision += 1
                self.trace_dirty = True
                self.cache.record("cache_window_policy", enabled=False, reason="eviction_disabled",
                                  revision=int(self.revision), cache_version=int(self.cache.version),
                                  note="evicted tokens are pending again and will be recomputed")
                return []
            evicted = self._enforce_cache_window_locked(reason="bounded_cache_policy", bump_revision=True)
            return evicted

    def _enforce_cache_window_locked(self, *, reason: str = "bounded_cache", bump_revision: bool = False) -> list[dict]:
        """Evict oldest cache entries to honor ``self.cache_window``; preserve absolute positions."""
        size = getattr(self, "cache_window", None)
        c = self.cache
        if size is None or len(c.meta) <= int(size):
            return []
        order = sorted(range(len(c.meta)), key=lambda j: (float(c.meta[j].get("pos", 0.0)), j))
        keep = set(order[-int(size):])
        evict = sorted(j for j in range(len(c.meta)) if j not in keep)
        if not evict:
            return []
        bytes_before = int(c.nbytes())
        version_before = int(c.version)
        slots_before = len(c.meta)
        removed = []
        for j in evict:
            mt = c.meta[j]
            entry = {
                "slot": int(j), "uid": mt.get("uid"), "id": mt.get("id"),
                "pos": float(mt.get("pos", 0.0)), "bytes": int(mt.get("bytes", 0) or 0),
            }
            removed.append(entry)
            if mt.get("uid") is not None:
                self.evicted_tokens[int(mt["uid"])] = {
                    "uid": int(mt["uid"]), "id": mt.get("id"), "pos": float(mt.get("pos", 0.0)),
                    "hidden": bool(mt.get("hidden", False)), "evicted_revision": int(self.revision),
                }
        c.remove(evict)
        c.record(
            "evict", reason=str(reason), size=int(size), basis="absolute_position",
            removed=removed, evicted_slots=[int(j) for j in evict],
            slots_before=slots_before, slots_after=len(c.meta),
            bytes_before=bytes_before, bytes_after=int(c.nbytes()),
            bytes_freed=int(bytes_before) - int(c.nbytes()),
            version_before=version_before, version_after=int(c.version),
            revision=int(self.revision) + (1 if bump_revision else 0),
            absolute_positions_preserved=True,
        )
        self.trace_dirty = True
        if bump_revision:
            self.revision += 1
        return removed

    def _after_cache_append_locked(self) -> None:
        """Hook invoked by a committed pending pass after appending new K/V metas."""
        if getattr(self, "cache_window", None) is not None:
            self._enforce_cache_window_locked(reason="bounded_cache", bump_revision=False)

    def weights_changed(self):
        """Called after weights or knobs change."""
        self.m.version += 1
        self.revision += 1
        self.compute_revision += 1
        if self.policy == "truncate" or len(self.m.order()) != self.cache.n_layers:
            self.reset_cache()
        else:
            for mt in self.cache.meta:
                mt["stale"] = True
        self.trace_dirty = True

    # ---------------------------------------------------------------- context
    def eff_pos(self, i: int) -> float:
        p = self.ctx[i]["pos"]
        return float(p) if p is not None else float(i + self.pos_offset)

    def _validate_token_id(self, tid: int) -> int:
        """Reject invalid token ids before they can reach the embedding gather."""
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"token id must be an integer, got {tid!r}")
        V = int(getattr(self.m, "V", 0) or 0)
        if tid < 0 or (V > 0 and tid >= V):
            raise ValueError(f"token id {tid} is outside model vocabulary range [0, {V})")
        return int(tid)

    def new_tok(self, tid: int, src: str) -> dict:
        return {"uid": next(self.uids), "id": self._validate_token_id(tid), "pos": None, "hidden": False, "src": src}

    def commit(self, new_ctx: list[dict]):
        """Replace the context and reconcile the KV cache according to the policy."""
        validate_positions = getattr(self.m, "validate_positions_for_context", None)
        if callable(validate_positions):
            validate_positions(new_ctx, int(getattr(self, "pos_offset", 0) or 0))
        old = self.ctx
        old_pos = [self.eff_pos(i) for i in range(len(old))]
        self.ctx = new_ctx
        new_pos = [self.eff_pos(i) for i in range(len(new_ctx))]
        meta = self.cache.meta
        if self.policy == "truncate":
            i = 0
            while (
                i < min(len(old), len(new_ctx))
                and old[i]["uid"] == new_ctx[i]["uid"]
                and old[i]["id"] == new_ctx[i]["id"]
                and old_pos[i] == new_pos[i]
                and old[i]["hidden"] == new_ctx[i]["hidden"]
            ):
                i += 1
            valid = {t["uid"] for t in new_ctx[:i]}
            # a hidden token changes what every later token saw, so it invalidates from there on
            removed_idx = [s for s, mt in enumerate(meta) if mt["uid"] not in valid or mt.get("ghost") or mt.get("stale")]
            removed = [
                {"slot": int(s), "uid": meta[s].get("uid"), "pos": meta[s].get("pos"), "id": meta[s].get("id"),
                 "ghost": bool(meta[s].get("ghost")), "stale": bool(meta[s].get("stale"))}
                for s in removed_idx
            ]
            bytes_before = int(self.cache.nbytes())
            version_before = int(self.cache.version)
            slots_before = len(meta)
            self.cache.remove(removed_idx)
            if removed:
                self.cache.record(
                    "invalidate", reason="context_truncate", kept_prefix=len(meta) - len(removed), removed=removed,
                    slots_before=slots_before, slots_after=len(self.cache.meta), bytes_before=bytes_before,
                    bytes_after=int(self.cache.nbytes()), version_before=version_before, revision=int(self.revision) + 1,
                )
        else:
            by_uid = {t["uid"]: (j, t) for j, t in enumerate(new_ctx)}
            marked = []
            for mt in meta:
                if mt.get("ghost"):
                    continue
                if mt["uid"] not in by_uid:
                    mt["ghost"] = True
                    marked.append({"uid": mt["uid"], "kind": "ghost"})
                else:
                    j, t = by_uid[mt["uid"]]
                    if t["id"] != mt["id"] or new_pos[j] != mt["pos"]:
                        mt["stale"] = True
                        marked.append({"uid": mt["uid"], "kind": "stale", "old_pos": mt["pos"], "new_pos": new_pos[j]})
            if marked:
                self.cache.record(
                    "invalidate", reason="context_keep_stale", marked=marked, kept_slots=len(meta),
                    bytes_before=int(self.cache.nbytes()), bytes_after=int(self.cache.nbytes()),
                    version_before=int(self.cache.version), revision=int(self.revision) + 1,
                )
        # Evicted-token bookkeeping remains valid only for unchanged tokens still
        # present in the context; edited/replaced/deleted tokens become pending.
        new_by_uid = {t["uid"]: (j, t) for j, t in enumerate(new_ctx)}
        for uid, snap in list(self.evicted_tokens.items()):
            found = new_by_uid.get(uid)
            if found is None:
                self.evicted_tokens.pop(uid, None)
                continue
            j, tok = found
            if (tok.get("id") != snap.get("id") or new_pos[j] != snap.get("pos")
                    or bool(tok.get("hidden", False)) != bool(snap.get("hidden", False))):
                self.evicted_tokens.pop(uid, None)
        self.revision += 1
        self.trace_dirty = True
        self._sync_branch()

    def set_policy(self, policy: str):
        self.policy = policy
        if self.policy == "truncate":
            self.commit(list(self.ctx))
        else:
            self.revision += 1

    def sequence_fingerprint(self) -> str:
        """Stable fingerprint of the current token sequence (UIDs, IDs, positions, visibility)."""
        h = hashlib.sha256()
        for t in self.ctx:
            h.update(f"{t['uid']}:{t['id']}:{t['pos']}:{int(bool(t['hidden']))}|".encode("utf-8"))
        return "seq-" + h.hexdigest()[:12]

    @staticmethod
    def _public_plan(plan) -> list[dict]:
        out = []
        for idx, p in enumerate(plan):
            out.append({
                "slot": int(p.get("slot", idx)),
                "slot_id": str(p.get("slot_id") or f"slot-{idx}"),
                "source": int(p["source"]),
                "occurrence": int(p.get("occurrence", 0)),
            })
        return out

    def viewport_scope(self, model=None, plan=None) -> dict:
        """Revision + stable graph-plan metadata bound to every 3D viewport response.

        Mirrors the selection-scope fields used by the control debugger (run, branch,
        revision, sequence) and exposes the authoritative Python graph plan so views
        can key layer slots by their stable ``slot_id`` across graph surgery.
        """
        m = self.m if model is None else model
        raw_plan = plan if plan is not None else m.graph_plan(dict(m.knobs))
        plan_pub = self._public_plan(raw_plan)
        return {
            "revision": int(self.revision),
            "compute_revision": int(self.compute_revision),
            "run_id": self.run_id,
            "branch": int(self.branch) if self.branch is not None else 0,
            "sequence": self.sequence_fingerprint(),
            "model_version": int(m.version),
            "graph_active": bool(m.graph_active()),
            "graph_plan": plan_pub,
        }

    def _event_context(self, token_uids, phase: str, batch: int = 0) -> dict:
        """Envelope for one forward pass's opt-in event sink."""
        self.pass_count += 1
        return {
            "run": self.run_id,
            "branch": self.branch if self.branch is not None else 0,
            "revision": self.revision,
            "compute_revision": self.compute_revision,
            "sequence": self.sequence_fingerprint(),
            "phase": phase,
            "pass": self.pass_count,
            "batch": batch,
            "token_uids": [int(u) for u in token_uids],
        }

    def set_ids(self, ids: list[int], src="prompt"):
        """Set the context from token ids, keeping uids for unchanged runs (enables prefix reuse).

        A kept token belongs to the new text as well, so it gets ``src`` too, even if the model wrote it first.
        """
        ids = [self._validate_token_id(int(i) if isinstance(i, int) and not isinstance(i, bool) else i) for i in ids]
        old_ids = [t["id"] for t in self.ctx]
        sm = difflib.SequenceMatcher(a=old_ids, b=ids, autojunk=False)
        new = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                new.extend({**t, "src": src} for t in self.ctx[i1:i2])
            else:
                new.extend(self.new_tok(t, src) for t in ids[j1:j2])
        self.commit(new)

    def render_compose(self) -> str:
        c = self.compose
        if c["mode"] == "raw":
            return c["raw"]
        return self.tok.render_chat(c["messages"], c.get("template"))

    def apply_compose(self):
        self.set_ids(self.tok.encode(self.render_compose()))

    def _header(self, t: dict) -> str:
        return f"{t.get('start') or ''}assistant{t.get('after_role') or ''}"

    def _read_back(self, text: str) -> list[dict] | None:
        """The messages of a chat whose tokens were changed by hand, so that they render to exactly ``text``. A marker
        inside a message stays part of its words. None when there are no such messages."""
        c = self.compose
        t = {**self.tok.template, **(c.get("template") or {})}
        if not text or t.get("kind") == "mistral_instruct" or not t.get("after_role"):
            return None
        start, after_role, end, after_end = (str(t.get(k) or "") for k in ("start", "after_role", "end", "after_end"))
        header = f"{re.escape(start)}(?P<role>system|user|assistant){re.escape(after_role)}"
        messages = []
        for part in re.split(f"{re.escape(end + after_end)}(?={header.replace('?P<role>', '?:')})", text):
            head = re.match(header, part)
            if head is None:
                return None
            messages.append({"role": head["role"], "content": part[head.end():]})
        # What follows the last message when it is sent: its end, and the header of the answer. A part can be cut off.
        last, tail = messages[-1], end + after_end + (self._header(t) if t.get("generation_prompt") else "")
        least = len(end) or len(after_end)
        cut = next((k for k in range(len(tail), least - 1, -1) if last["content"].endswith(tail[:k])), 0) if least else 0
        if cut:
            last["content"] = last["content"][:-cut]
        else:
            last["open"] = True
            if t.get("generation_prompt") and last == {"role": "assistant", "content": "", "open": True}:
                messages.pop()
        if messages and messages[0] == {"role": "system", "content": t.get("default_system")} and [m.get("role") for m in c["messages"][:1]] != ["system"]:
            messages.pop(0)
        full = self.tok.render_chat(messages, c.get("template"))
        return messages if full.startswith(text) and tail.endswith(full[len(text):]) else None

    def prompt_view(self) -> dict:
        """How the live context relates to the saved prompt (``compose``).

        ``holds``: the context is exactly the rendered prompt, plus what was generated after it.
        ``length`` and ``text``: the part of the context before that. ``messages``: for a chat that does not hold, the
        ones the context has now, or None when it cannot be read as messages. ``own``: the token range of the last user
        message, and ``marks``: how many tokens are no part of any message.
        """
        c, ids = self.compose, [t["id"] for t in self.ctx]
        n = len(ids)
        while n and self.ctx[n - 1]["src"] in ("gen", "manual"):
            n -= 1
        chat = c.get("mode") == "chat"
        try:
            rendered, segments, _ = self.tok.render_chat_segments(c["messages"], c.get("template")) if chat else (c["raw"], [], None)
            want = self.tok.encode(rendered)
        except (KeyError, TypeError, ValueError):  # a restored or hand-made prompt that cannot be rendered
            return {"holds": False, "length": n, "text": self.tok.decode(ids[:n]), "messages": None, "own": None, "marks": 0}
        holds = n <= len(want) and ids[: len(want)] == want
        if holds:
            n = len(want)
        text = self.tok.decode(ids[:n])
        # An answer the model wrote can be cut differently from the same text when it is encoded.
        out = {"holds": holds or text == rendered, "length": n, "text": text, "messages": None, "own": None, "marks": 0}
        if not chat:
            return out
        messages = c["messages"]
        if not out["holds"]:
            messages = out["messages"] = self._read_back(text)
            if messages is None:
                return out
            rendered, segments, _ = self.tok.render_chat_segments(messages, c.get("template"))
        ends, at = [], 0
        for tid in ids[:n]:
            at += len(self.tok.bytes_of(tid))
            ends.append(at)
        said = [s for s in segments if s["kind"] != "template" or s.get("template_injected")]
        own = [s for s in said if s["kind"] == "content" and s.get("role") == "user"]
        if at != len(rendered[: len(text)].encode("utf-8")) or not own:
            return out

        place = [0, *itertools.accumulate(len(ch.encode("utf-8")) for ch in rendered)]

        def span(seg):
            a, b = place[seg["start"]], place[seg["end"]]
            return bisect.bisect_right(ends, a), min(n, bisect.bisect_left(ends, b) + 1)

        out["own"] = list(span(own[-1])) if [m["content"] for m in messages if m["role"] == "user"][-1] else [0, 0]
        out["marks"] = n - len({i for seg in said for i in range(*span(seg))})
        return out

    def reply(self, text: str):
        """Add the user's next message to the messages the context has now, and save them. What was generated becomes the
        assistant's message before it, and the tokens so far stay."""
        c = self.compose
        if c.get("mode") != "chat":
            raise ValueError("Only a chat can be replied to. This prompt is raw text.")
        t = {**self.tok.template, **(c.get("template") or {})}
        view, now = self.prompt_view(), self.tok.decode([x["id"] for x in self.ctx])
        messages = c["messages"] if view["holds"] else view["messages"] if self.ctx else []
        if messages is None:
            raise ValueError("Your reply was not added: this chat was changed by hand and can’t be split into messages any more. "
                             "Send your text again first, then reply.")
        messages = [dict(m) for m in messages]
        end, after_end, header = str(t.get("end") or ""), str(t.get("after_end") or ""), self._header(t)
        closers = [t["eos_text"]] if t.get("eos_text") else [end + after_end, end]
        answer, lead = now[len(view["text"]):], after_end + header
        # Without a generation prompt, or with a part of it cut off, the model may write the header of its answer itself.
        missing = lead[next((k for k in range(len(lead), -1, -1) if view["text"].endswith(end + lead[:k])), len(after_end)):]
        headed = bool(t.get("generation_prompt")) and not missing
        if missing and not (messages and messages[-1].get("open")) and answer.startswith(missing):
            headed, answer = True, answer[len(missing):]
        said = next((answer[: -len(e)] for e in closers if e and answer.endswith(e)), answer)
        if messages and messages[-1].pop("open", False):
            messages[-1]["content"] += said
        elif answer or headed:
            messages.append({"role": "assistant", "content": said})
        messages.append({"role": "user", "content": text})
        full = self.tok.render_chat(messages, c.get("template"))
        if self.ctx and full.startswith(now):
            self.commit([dict(x) for x in self.ctx] + [self.new_tok(i, "prompt") for i in self.tok.encode(full[len(now):])])
        else:
            self.set_ids(self.tok.encode(full))
        self.compose = {**c, "messages": messages}
        self._sync_branch()

    def context_op(self, op: dict):
        ctx = [dict(t) for t in self.ctx]
        kind = op["op"]
        if kind == "insert":
            ids = op.get("ids") or self.tok.encode(op.get("text", ""))
            at = int(op.get("at", len(ctx)))
            ctx[at:at] = [self.new_tok(t, "edit") for t in ids]
        elif kind == "insert_uid":
            ids = op.get("ids") or self.tok.encode(op.get("text", ""))
            after_uid = op.get("after_uid")
            before_uid = op.get("before_uid")
            at = None
            if after_uid is not None:
                for idx, t in enumerate(ctx):
                    if t["uid"] == int(after_uid):
                        at = idx + 1
                        break
            if at is None and before_uid is not None:
                for idx, t in enumerate(ctx):
                    if t["uid"] == int(before_uid):
                        at = idx
                        break
            if at is None:
                at = max(0, min(int(op.get("fallback_at", len(ctx))), len(ctx)))
            ctx[at:at] = [self.new_tok(t, "edit") for t in ids]
        elif kind == "reply":
            self.reply(str(op["text"]))
            return
        elif kind == "append_text":
            ctx += [self.new_tok(t, "prompt") for t in self.tok.encode(op["text"])]
        elif kind == "delete":
            s, e = int(op["start"]), int(op.get("end", op["start"] + 1))
            del ctx[s:e]
        elif kind == "delete_uid":
            uid = int(op["uid"])
            ctx = [t for t in ctx if t["uid"] != uid]
        elif kind == "replace":
            i = int(op["index"])
            t = self.new_tok(int(op["id"]), "edit")
            if self.policy == "keep":
                t["uid"] = ctx[i]["uid"]  # same slot, new token -> the cached K/V become stale
            ctx[i] = t
        elif kind == "replace_uid":
            uid = int(op["uid"])
            for i, tok in enumerate(ctx):
                if tok["uid"] == uid:
                    t = self.new_tok(int(op["id"]), "edit")
                    if self.policy == "keep":
                        t["uid"] = tok["uid"]
                    ctx[i] = t
                    break
        elif kind == "hide":
            for i in op["indices"]:
                ctx[i]["hidden"] = bool(op.get("hidden", True))
        elif kind == "hide_uid":
            uids = {int(u) for u in op.get("uids", [])}
            if "uid" in op and op["uid"] is not None:
                uids.add(int(op["uid"]))
            hidden_val = bool(op.get("hidden", True))
            for t in ctx:
                if t["uid"] in uids:
                    t["hidden"] = hidden_val
        elif kind == "set_pos":
            for i in op["indices"]:
                ctx[i]["pos"] = None if op.get("pos") is None else float(op["pos"])
        elif kind == "reset_pos":
            for t in ctx:
                t["pos"] = None
        elif kind == "freeze_pos":
            # pin every token to its current position, so later deletions don't shift RoPE angles
            for i, t in enumerate(ctx):
                t["pos"] = self.eff_pos(i)
        elif kind == "pos_offset":
            self.pos_offset = int(op["offset"])
        elif kind == "truncate":
            ctx = ctx[: int(op["at"])]
        elif kind == "set_text":
            self.set_ids(self.tok.encode(op["text"]))
            return
        elif kind == "clear":
            ctx = []
        else:
            raise ValueError(f"unknown op {kind}")
        if kind == "pos_offset":
            old_ctx = self.ctx
            self.ctx = []  # force positions comparison from scratch
            self.commit_from(old_ctx, ctx)
            return
        self.commit(ctx)

    def commit_from(self, old_ctx, new_ctx):
        if self.policy == "truncate":
            self.cache.remove(range(len(self.cache)))
            self.ctx = new_ctx
            self.revision += 1
            self.trace_dirty = True
            self._sync_branch()
        else:
            self.ctx = old_ctx
            self.commit(new_ctx)

    # --------------------------------------------------------------- branches
    def _new_branch(self, name, parent, fork_at):
        bid = next(self.branch_ids)
        b = {"id": bid, "name": name, "parent": parent, "fork_at": fork_at, "tokens": [dict(t) for t in self.ctx], "compose": dict(self.compose), "created": time.time()}
        self.branches[bid] = b
        return b

    def _sync_branch(self):
        if self.branch in self.branches:
            self.branches[self.branch]["tokens"] = [dict(t) for t in self.ctx]
            self.branches[self.branch]["compose"] = dict(self.compose)

    def fork(self, at: int, name: str | None = None):
        parent = self.branch
        new_ctx = [dict(t) for t in self.ctx[:at]]
        b = self._new_branch(name or f"branch {len(self.branches) + 1}", parent, at)
        self.branch = b["id"]
        self.commit(new_ctx)
        if getattr(self, "_weights_branch_state", None):
            from .weights import copy_branch_weights_on_fork
            copy_branch_weights_on_fork(self, parent, b["id"])
        if getattr(self, "_graph_branch_state", None):
            from .surgery import copy_branch_graph_on_fork
            copy_branch_graph_on_fork(self, parent, b["id"])
        return b

    def checkout(self, bid: int):
        self._sync_branch()  # A branch made elsewhere may not have its own prompt yet.
        b = self.branches[bid]
        old_branch = self.branch
        self.branch = None
        self.commit([dict(t) for t in b["tokens"]])
        self.branch = bid
        self.compose = dict(b.get("compose") or self.compose)
        if getattr(self, "_weights_branch_state", None):
            from .weights import switch_branch_weights
            self._last_branch_weight_switch = switch_branch_weights(
                self, old_branch, bid, reason="branch_weights_restore",
            )
        if getattr(self, "_graph_branch_state", None):
            from .surgery import switch_branch_graph
            self._last_branch_graph_switch = switch_branch_graph(
                self, old_branch, bid, reason="branch_graph_restore",
            )

    def branch_list(self):
        out = []
        for b in self.branches.values():
            ids = [t["id"] for t in b["tokens"]]
            fa = b["fork_at"] or 0
            out.append({
                "id": b["id"], "name": b["name"], "parent": b["parent"], "fork_at": b["fork_at"],
                "length": len(ids), "tail": self.tok.decode(ids[max(0, len(ids) - 40):]),
                "current": b["id"] == self.branch,
            })
        return out

    # ---------------------------------------------------------- interventions
    _INTERVENTION_KEYS: dict[str, set[str]] = {
        "logit_bias": {"token", "bias", "ban"},
        "steer": {"vector", "coef", "hook"},
        "noise": {"hook", "std", "seed"},
        "head": {"heads", "mode", "factor"},
        "attn_temp": {"heads", "temp"},
        "attn_block": {"heads", "keys"},
        "attn_force": {"heads", "key"},
        "score_temp": {"heads", "temp", "value"},
        "score_edit": {"heads", "keys", "key", "mode", "value"},
        "pattern_edit": {"heads", "keys", "key", "mode", "value"},
        "component": {"component", "scale"},
        "branch": {"branch", "scale", "factor", "bypass"},
        "neuron": {"neurons", "mode", "value"},
        "embed_mix": {"token", "alpha", "name"},
        "embed_edit": {"edit"},
    }
    _COMMON_INTERVENTION_KEYS: set[str] = {
        "id", "type", "enabled", "label", "source",
        "layer", "slot", "slots", "positions", "uids",
    }

    def _validate_intervention(self, iv: dict) -> dict:
        if not isinstance(iv, dict):
            raise ValueError("Intervention must be a JSON object.")
        t = iv.get("type")
        valid_types = tuple(self._INTERVENTION_KEYS.keys())
        if t is None:
            raise ValueError(
                f"Intervention is missing a 'type' field; expected one of: {', '.join(valid_types)}."
            )
        if not isinstance(t, str) or t not in self._INTERVENTION_KEYS:
            raise ValueError(
                f"Unknown intervention type {t!r}; expected one of: {', '.join(valid_types)}."
            )

        def _is_int(v) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _is_finite(v) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

        def _check_int_list(field: str, val) -> None:
            if not isinstance(val, list) or not all(_is_int(x) for x in val):
                raise ValueError(f"Intervention field {field!r} must be a list of integers.")

        def _check_opt_num(field: str) -> None:
            if field in iv and iv[field] is not None and not _is_finite(iv[field]):
                raise ValueError(f"Intervention field {field!r} must be a finite number.")

        def _check_opt_int(field: str) -> None:
            if field in iv and iv[field] is not None and not _is_int(iv[field]):
                raise ValueError(f"Intervention field {field!r} must be an integer.")

        def _check_opt_bool(field: str) -> None:
            if field in iv and iv[field] is not None and not isinstance(iv[field], bool):
                raise ValueError(f"Intervention field {field!r} must be a boolean.")

        _check_opt_bool("enabled")

        if "layer" in iv and iv["layer"] is not None and iv["layer"] != "all":
            L = iv["layer"]
            if isinstance(L, list):
                if not all(_is_int(x) for x in L):
                    raise ValueError("Intervention field 'layer' must be 'all', an integer, or a list of integers.")
            elif not _is_int(L):
                raise ValueError("Intervention field 'layer' must be 'all', an integer, or a list of integers.")

        _check_opt_int("slot")
        if "slots" in iv and iv["slots"] is not None:
            _check_int_list("slots", iv["slots"])

        if "positions" in iv and iv["positions"] is not None and iv["positions"] not in ("all", "last"):
            pos = iv["positions"]
            if not isinstance(pos, list) or not all(_is_int(x) for x in pos):
                raise ValueError("Intervention field 'positions' must be 'all', 'last', or a list of integers.")

        if "uids" in iv and iv["uids"] is not None:
            _check_int_list("uids", iv["uids"])

        if "heads" in iv and iv["heads"] is not None and iv["heads"] != "all":
            h = iv["heads"]
            if isinstance(h, list):
                if not all(_is_int(x) for x in h):
                    raise ValueError("Intervention field 'heads' must be 'all', an integer, or a list of integers.")
            elif not _is_int(h):
                raise ValueError("Intervention field 'heads' must be 'all', an integer, or a list of integers.")

        if t == "logit_bias":
            if "token" not in iv or not _is_int(iv["token"]):
                raise ValueError("A 'logit_bias' intervention requires an integer 'token' field.")
            V = int(getattr(self.m, "V", 0) or 0)
            if iv["token"] < 0 or (V > 0 and iv["token"] >= V):
                raise ValueError(f"Intervention 'token' {iv['token']} is outside vocabulary range [0, {V}).")
            _check_opt_num("bias")
            _check_opt_bool("ban")
        elif t == "steer":
            if "vector" in iv and iv["vector"] is not None and not isinstance(iv["vector"], str):
                raise ValueError("Intervention field 'vector' must be a string.")
            if "hook" in iv and iv["hook"] is not None and (not isinstance(iv["hook"], str) or not iv["hook"].strip()):
                raise ValueError("Intervention field 'hook' must be a non-empty string.")
            _check_opt_num("coef")
        elif t == "noise":
            if "hook" in iv and iv["hook"] is not None and (not isinstance(iv["hook"], str) or not iv["hook"].strip()):
                raise ValueError("Intervention field 'hook' must be a non-empty string.")
            _check_opt_num("std")
            _check_opt_int("seed")
        elif t == "head":
            if "mode" in iv and iv["mode"] is not None and iv["mode"] not in ("zero", "mean", "scale"):
                raise ValueError("A 'head' intervention's 'mode' must be 'zero', 'mean', or 'scale'.")
            _check_opt_num("factor")
        elif t == "attn_temp":
            _check_opt_num("temp")
        elif t == "attn_block":
            if "keys" in iv and iv["keys"] is not None:
                _check_int_list("keys", iv["keys"])
        elif t == "attn_force":
            _check_opt_int("key")
        elif t == "score_temp":
            _check_opt_num("temp")
            _check_opt_num("value")
        elif t in ("score_edit", "pattern_edit"):
            if "keys" in iv and iv["keys"] is not None:
                _check_int_list("keys", iv["keys"])
            _check_opt_int("key")
            if "mode" in iv and iv["mode"] is not None:
                if not isinstance(iv["mode"], str) or iv["mode"].strip().lower() not in ("set", "add", "delta", "scale"):
                    raise ValueError(f"A {t!r} intervention's 'mode' must be 'set', 'add', 'delta', or 'scale'.")
            _check_opt_num("value")
        elif t == "component":
            comp = iv.get("component", "attn")
            if comp not in ("attn", "mlp", "resid"):
                raise ValueError("A 'component' intervention's 'component' must be 'attn', 'mlp', or 'resid'.")
            _check_opt_num("scale")
        elif t == "branch":
            branch = iv.get("branch", "attn")
            if branch not in ("attn", "mlp"):
                raise ValueError("A 'branch' intervention's 'branch' must be 'attn' or 'mlp'.")
            _check_opt_num("scale")
            _check_opt_num("factor")
            _check_opt_bool("bypass")
        elif t == "neuron":
            if "neurons" in iv and iv["neurons"] is not None:
                _check_int_list("neurons", iv["neurons"])
            if "mode" in iv and iv["mode"] is not None and iv["mode"] not in ("set", "scale", "add"):
                raise ValueError("A 'neuron' intervention's 'mode' must be 'set', 'scale', or 'add'.")
            _check_opt_num("value")
        elif t == "embed_mix":
            _check_opt_int("token")
            if "token" in iv and iv["token"] is not None:
                V = int(getattr(self.m, "V", 0) or 0)
                if iv["token"] < 0 or (V > 0 and iv["token"] >= V):
                    raise ValueError(f"Intervention 'token' {iv['token']} is outside vocabulary range [0, {V}).")
            _check_opt_num("alpha")
        elif t == "embed_edit":
            edit = iv.get("edit")
            if not isinstance(edit, dict) or edit.get("mode") not in ("interpolate", "swap", "arithmetic", "noise", "scale"):
                raise ValueError("An 'embed_edit' intervention requires an 'edit' object with a valid 'mode'.")

        return dict(iv)

    def add_intervention(self, iv: dict):
        iv = self._validate_intervention(iv)
        iv["id"] = next(self.iv_ids)
        iv.setdefault("enabled", True)
        self.interventions.append(iv)
        self._iv_changed()
        return iv

    def update_intervention(self, iid: int, patch: dict):
        if not isinstance(patch, dict) or not patch:
            raise ValueError("Intervention update must be a non-empty JSON object.")
        if "id" in patch and patch["id"] != iid:
            raise ValueError("Intervention update cannot change 'id'.")
        target = None
        for iv in self.interventions:
            if iv["id"] == iid:
                target = iv
                break
        if target is None:
            return  # just removed, for example by another control: nothing left to change
        if not set(patch) & (self._COMMON_INTERVENTION_KEYS | self._INTERVENTION_KEYS.get(patch.get("type", target["type"]), set())):
            raise ValueError(f"Nothing in this update belongs to an intervention: {', '.join(sorted(map(str, patch)))}.")
        candidate = {**target, **patch}
        candidate["id"] = iid
        validated = self._validate_intervention(candidate)
        target.clear()
        target.update(validated)
        self._iv_changed()

    def remove_intervention(self, iid: int):
        self.interventions = [iv for iv in self.interventions if iv["id"] != iid]
        self._iv_changed()

    def _iv_changed(self):
        # interventions change what K/V would be; under 'truncate' the cache is recomputed
        self.revision += 1
        self.compute_revision += 1
        if self.policy == "truncate":
            self.reset_cache()
        self.trace_dirty = True

    def logit_bias(self) -> dict[int, float]:
        out = {}
        for iv in self.interventions:
            if iv["enabled"] and iv["type"] == "logit_bias":
                b = iv.get("bias", 0.0)
                out[int(iv["token"])] = NEG if iv.get("ban") else float(b)
        return out

    def _layers_match(self, iv, li):
        L = iv.get("layer", "all")
        if L == "all" or L is None:
            return True
        if isinstance(L, list):
            return li in L
        return int(L) == li

    def make_hook(self, ctx_index, key_cols=None, capture=None, ivs=None, extra=None):
        """Build the hook function for one forward pass.

        ctx_index: context index of each row (query token) in this pass.
        key_cols: context index (or None) of each attention column (cache slots then new tokens).
        capture: dict name -> {slot: tensor} to fill.
        extra: optional callable(name, layer, x, slot) -> x applied last (used by experiments).
        """
        ivs = [iv for iv in (self.interventions if ivs is None else ivs) if iv.get("enabled", True) and iv["type"] != "logit_bias"]
        ctx_index = list(ctx_index)
        n_ctx = len(self.ctx)
        T = len(ctx_index)
        row_cache = {}

        def rows_for(iv):
            key = id(iv)
            if key in row_cache:
                return row_cache[key]
            if iv.get("uids") is not None:
                uids = {int(u) for u in (iv.get("uids") or [])}
                r = torch.tensor(
                    [0 <= ci < len(self.ctx) and int(self.ctx[ci]["uid"]) in uids for ci in ctx_index],
                    dtype=torch.bool,
                )
                row_cache[key] = r
                return r
            p = iv.get("positions", "all")
            if p in (None, "all"):
                r = torch.ones(T, dtype=torch.bool)
            elif p == "last":
                r = torch.tensor([ci == n_ctx - 1 or ci == ctx_index[-1] for ci in ctx_index])
            else:
                s = set(int(x) for x in p)
                r = torch.tensor([ci in s for ci in ctx_index], dtype=torch.bool)
            row_cache[key] = r
            return r

        H = self.m.H

        def heads_of(iv):
            h = iv.get("heads")
            if h is None or h == "all":
                return list(range(H))
            return [int(x) for x in (h if isinstance(h, list) else [h])]

        def slot_matches(iv, slot):
            if "slot" in iv and iv.get("slot") is not None:
                return int(iv.get("slot")) == int(slot)
            slots = iv.get("slots")
            if slots is not None:
                try:
                    return int(slot) in {int(s) for s in slots}
                except Exception:
                    return False
            return True

        def apply(iv, name, li, x, slot=None):
            t = iv["type"]
            rows = rows_for(iv)
            if not rows.any():
                return x
            if t == "steer" and name == iv.get("hook", "resid_pre"):
                vec = self.vectors.get(iv.get("vector"), {}).get("vec")
                if vec is None or vec.shape[-1] != x.shape[-1]:
                    return x
                x = x.clone()
                x[:, rows] += float(iv.get("coef", 1.0)) * vec
            elif t == "noise" and name == iv.get("hook", "resid_pre"):
                g = torch.Generator().manual_seed(int(iv.get("seed", 0)) + li * 1000)
                x = x.clone()
                sel = x[:, rows]
                rms = sel.pow(2).mean(-1, keepdim=True).sqrt()
                x[:, rows] = sel + torch.randn(sel.shape, generator=g) * float(iv.get("std", 0.1)) * rms
            elif t == "head" and name == "z":
                x = x.clone()
                hs = heads_of(iv)
                mode = iv.get("mode", "zero")
                for h in hs:
                    if mode == "zero":
                        x[:, rows, h] = 0
                    elif mode == "mean":
                        x[:, rows, h] = x[:, :, h].mean(1, keepdim=True).expand_as(x[:, :, h])[:, rows]
                    elif mode == "scale":
                        x[:, rows, h] *= float(iv.get("factor", 0.0))
            elif t == "attn_temp" and name == "scores":
                x = x.clone()
                hs = heads_of(iv)
                x[:, hs] = x[:, hs] / max(float(iv.get("temp", 1.0)), 1e-4)
            elif t == "attn_block" and name == "scores" and key_cols is not None:
                kset = set(int(k) for k in iv.get("keys", []))
                cols = torch.tensor([kc is not None and kc in kset for kc in key_cols], dtype=torch.bool)
                if cols.any():
                    M = torch.zeros(x.shape[1:], dtype=torch.bool)  # [H, T, S]
                    hs = heads_of(iv)
                    for h in hs:
                        M[h] = rows[:, None] & cols[None, :]
                    x = x.masked_fill(M[None], float("-inf"))
            elif t == "attn_force" and name == "pattern" and key_cols is not None:
                target = int(iv.get("key", 0))
                cols = [c for c, kc in enumerate(key_cols) if kc == target]
                if cols:
                    x = x.clone()
                    for h in heads_of(iv):
                        r = rows.nonzero().flatten()
                        for ri in r.tolist():
                            if cols[0] <= ri + (x.shape[-1] - T):  # only attend backwards
                                x[:, h, ri] = 0
                                x[:, h, ri, cols[0]] = 1
            elif t == "score_temp" and name == "scores":
                x = x.clone()
                temp = max(float(iv.get("temp", iv.get("value", 1.0))), 1e-12)
                for h in heads_of(iv):
                    if 0 <= h < x.shape[1]:
                        x[:, h, rows, :] = x[:, h, rows, :] / temp
            elif t in ("score_edit", "pattern_edit") and name == {"score_edit": "scores", "pattern_edit": "pattern"}[t] and key_cols is not None:
                if iv.get("keys") is not None:
                    kset = set(int(k) for k in (iv.get("keys") or []))
                elif iv.get("key") is not None:
                    kset = {int(iv.get("key"))}
                else:
                    kset = set()
                cols = torch.tensor([kc is not None and kc in kset for kc in key_cols], dtype=torch.bool)
                if cols.any() and rows.any():
                    x = x.clone()
                    mask2 = rows[:, None] & cols[None, :]
                    mode = str(iv.get("mode", "set")).strip().lower()
                    val = float(iv.get("value", 0.0))
                    for h in heads_of(iv):
                        if not (0 <= h < x.shape[1]):
                            continue
                        for b in range(x.shape[0]):
                            block = x[b, h]
                            if mode == "set":
                                block[mask2] = val
                            elif mode in ("add", "delta"):
                                block[mask2] += val
                            elif mode == "scale":
                                block[mask2] *= val
            elif t == "component":
                comp = iv.get("component", "attn")
                target = {"attn": "attn_out", "mlp": "mlp_out", "resid": "resid_post"}[comp]
                if name == target:
                    x = x.clone()
                    x[:, rows] *= float(iv.get("scale", 0.0))
            elif t == "branch":
                branch = str(iv.get("branch", "attn"))
                target = {"attn": "attn_out", "mlp": "mlp_out"}.get(branch)
                if name == target:
                    bypass = bool(iv.get("bypass", False))
                    scale = 0.0 if bypass else float(iv.get("scale", iv.get("factor", 1.0)))
                    x = x.clone()
                    if bypass:
                        x[:, rows] = 0.0
                    elif scale != 1.0:
                        x[:, rows] = x[:, rows] * scale
            elif t == "neuron" and name == "act":
                x = x.clone()
                ns = [int(n) for n in (iv.get("neurons") or [])]
                mode, val = iv.get("mode", "set"), float(iv.get("value", 0.0))
                for n in ns:
                    if mode == "set":
                        x[:, rows, n] = val
                    elif mode == "scale":
                        x[:, rows, n] *= val
                    elif mode == "add":
                        x[:, rows, n] += val
            elif t == "embed_edit" and name == "embed":
                x = apply_embed_edit_tensor(x, rows, iv, self.m.E)
            elif t == "embed_mix" and name == "embed":
                x = x.clone()
                a = float(iv.get("alpha", 1.0))
                e = self.m.E[int(iv.get("token", 0))]
                x[:, rows] = (1 - a) * x[:, rows] + a * e
            return x

        table: dict[str, list] = {}
        hook_of = {
            "steer": lambda iv: [iv.get("hook", "resid_pre")],
            "noise": lambda iv: [iv.get("hook", "resid_pre")],
            "head": lambda iv: ["z"],
            "attn_temp": lambda iv: ["scores"],
            "attn_block": lambda iv: ["scores"],
            "attn_force": lambda iv: ["pattern"],
            "score_temp": lambda iv: ["scores"],
            "score_edit": lambda iv: ["scores"],
            "pattern_edit": lambda iv: ["pattern"],
            "component": lambda iv: [{"attn": "attn_out", "mlp": "mlp_out", "resid": "resid_post"}[iv.get("component", "attn")]],
            "branch": lambda iv: [{"attn": "attn_out", "mlp": "mlp_out"}[str(iv.get("branch", "attn"))]],
            "neuron": lambda iv: ["act"],
            "embed_mix": lambda iv: ["embed"],
            "embed_edit": lambda iv: ["embed"],
        }
        for iv in ivs:
            for hn in hook_of.get(iv["type"], lambda iv: [])(iv):
                table.setdefault(hn, []).append(iv)

        last: dict[str, object] = {"entry": None}

        def hook(name, li, x, slot):
            applied = []
            for iv in table.get(name, ()):
                if not slot_matches(iv, slot):
                    continue
                if name in ("embed", "final") or self._layers_match(iv, li):
                    x = apply(iv, name, li, x, slot)
                    applied.append(_iv_summary(iv))
            if extra is not None:
                x = extra(name, li, x, slot)
            if capture is not None and name in capture:
                v = x[0].detach()
                capture[name][slot] = v.half() if name == "pattern" else v.clone()
            last["entry"] = {"hook": name, "layer": li, "slot": slot, "applied": applied}
            return x

        def take_provenance():
            entry = last["entry"]
            last["entry"] = None
            return entry

        hook.take_provenance = take_provenance
        return hook

    # ------------------------------------------------------------ processing
    def past_visible(self):
        hidden = {t["uid"] for t in self.ctx if t["hidden"]}
        return torch.tensor([not mt.get("disabled") and mt["uid"] not in hidden for mt in self.cache.meta], dtype=torch.bool)

    def seed_cache_from_trace(self, tr: Trace | None = None):
        """Fill an empty clean KV cache directly from a fresh trace's post-hook K/V.

        Only runs when policy == 'truncate', the cache is empty (no ghost/stale/disabled/edited
        slots), and the trace matches the current context with no custom positions that would
        differ. Returns (last_logits, T) on success, or None if process_pending() must run.
        """
        if self.policy != "truncate" or len(self.cache) != 0:
            return None
        if tr is None:
            tr = self.trace
        if tr is None or self.trace_dirty or getattr(tr, "last_logits", None) is None:
            return None
        T = len(self.ctx)
        if T == 0 or len(tr.ids) != T or tr.version != self.m.version:
            return None
        if len(tr.order) != self.cache.n_layers or tr.order != self.m.order():
            return None
        for i, t in enumerate(self.ctx):
            tc = tr.ctx[i]
            if (
                t["uid"] != tc["uid"]
                or t["id"] != tc["id"]
                or bool(t["hidden"]) != bool(tc["hidden"])
                or t["pos"] is not None
                or self.eff_pos(i) != tr.pos[i]
            ):
                return None
        new_k = [tr.k[s].unsqueeze(0) for s in range(self.cache.n_layers)]
        new_v = [tr.v[s].unsqueeze(0) for s in range(self.cache.n_layers)]
        metas = [
            {
                "uid": t["uid"], "id": t["id"], "pos": self.eff_pos(i),
                "source_uid": int(t["uid"]), "origin": "computed",
                "write_revision": int(self.revision), "write_compute_revision": int(self.compute_revision),
                "write_model_version": int(getattr(self.m, "version", 0)),
            }
            for i, t in enumerate(self.ctx)
        ]
        bytes_before = int(self.cache.nbytes())
        version_before = int(self.cache.version)
        self.cache.append(new_k, new_v, metas)
        self.cache.record(
            "append", reason="seed_from_trace", slots=list(range(len(metas) - T, len(metas))),
            uids=[int(t["uid"]) for t in self.ctx], positions=[self.eff_pos(i) for i in range(T)],
            slots_before=0, slots_after=len(self.cache.meta), bytes_before=bytes_before,
            bytes_after=int(self.cache.nbytes()), bytes_added=int(self.cache.nbytes()) - bytes_before,
            version_before=version_before, version_after=int(self.cache.version), revision=int(self.revision),
        )
        self.cache.misses += T
        self.cache.record(
            "reuse", reason="seed_from_trace", hits_delta=0, misses_delta=T,
            total_hits=int(self.cache.hits), total_misses=int(self.cache.misses),
            version=int(self.cache.version), revision=int(self.revision),
        )
        return tr.last_logits.clone(), T

    def _pending_plan_locked(self) -> dict:
        """Inspect which context tokens the next staged pass would process."""
        meta = list(self.cache.meta)
        n_ctx = len(self.ctx)
        if n_ctx == 0:
            return {
                "context_length": 0,
                "pending": [],
                "hits_delta": 0,
                "misses_delta": 0,
                "recompute_slot": None,
                "recompute_uid": None,
                "cache_len": len(meta),
                "effective_cache_len": 0,
                "tokens": [],
            }
        uid2slot = {mt["uid"]: s for s, mt in enumerate(meta) if not mt.get("ghost")}
        last = n_ctx - 1
        recompute_slot = uid2slot.get(self.ctx[last]["uid"])
        effective_meta = [mt for s, mt in enumerate(meta) if s != recompute_slot]
        uid2slot_eff = {mt["uid"]: s for s, mt in enumerate(effective_meta) if not mt.get("ghost")}
        evicted_uids = set(getattr(self, "evicted_tokens", {}) or {})
        pending = [
            i for i, t in enumerate(self.ctx)
            if t["uid"] not in uid2slot_eff and t["uid"] not in evicted_uids
        ]
        cached_in_ctx = sum(1 for t in self.ctx if t["uid"] in uid2slot_eff)
        evicted_in_ctx = [i for i, t in enumerate(self.ctx) if t["uid"] in evicted_uids and t["uid"] not in uid2slot_eff]
        hits_delta = cached_in_ctx
        misses_delta = len(pending)
        return {
            "context_length": n_ctx,
            "pending": pending,
            "hits_delta": hits_delta,
            "misses_delta": misses_delta,
            "recompute_slot": recompute_slot,
            "recompute_uid": self.ctx[last]["uid"] if recompute_slot is not None else None,
            "cache_len": len(meta),
            "effective_cache_len": len(effective_meta),
            "cache_window": getattr(self, "cache_window", None),
            "evicted": [
                {
                    "index": i,
                    "uid": self.ctx[i]["uid"],
                    "id": self.ctx[i]["id"],
                    "pos": self.eff_pos(i),
                }
                for i in evicted_in_ctx
            ],
            "tokens": [
                {
                    "index": i,
                    "uid": self.ctx[i]["uid"],
                    "id": self.ctx[i]["id"],
                    "pos": self.eff_pos(i),
                    "source": self.ctx[i].get("src"),
                    "hidden": bool(self.ctx[i].get("hidden")),
                }
                for i in pending
            ],
        }

    def pending_plan(self) -> dict:
        """Public snapshot of the next pending plan without starting a generator."""
        with self.lock:
            return self._pending_plan_locked()

    def start_pending(
        self,
        event_sink=_UNSET,
        *,
        step_addresses: bool = True,
        pending_indices: list[int] | None = None,
        hits_delta: int | None = None,
        misses_delta: int | None = None,
        step_metrics: bool = False,
        step_probe=None,
        value_edit=None,
        commit: bool = True,
    ) -> PendingPass:
        """Prepare one staged forward pass over pending tokens without mutating the Session.

        The returned PendingPass holds one resumable continuation.  Cache append,
        hit/miss counters and any recompute eviction commit only when the pass
        completes; abort/invalidations leave session state untouched.  Passing
        ``pending_indices`` restricts the pass to a subset (used by token-at-a-time
        serial prefill) and lets the caller keep aggregate hit/miss counters exact.
        With ``commit=False`` the pass computes its result without committing it
        (used by read-only previews such as ``peek``).
        """
        sink = self.event_sink if event_sink is _UNSET else event_sink
        with self.lock:
            if not self.ctx:
                raise ValueError("context is empty")
            plan = self._pending_plan_locked()
            meta = list(self.cache.meta)
            recompute_slot = plan["recompute_slot"]
            effective_meta = [mt for s, mt in enumerate(meta) if s != recompute_slot]
            if pending_indices is None:
                pending = list(plan["pending"])
                hits_delta_val = plan["hits_delta"] if hits_delta is None else int(hits_delta)
                misses_delta_val = plan["misses_delta"] if misses_delta is None else int(misses_delta)
            else:
                allowed = set(plan["pending"])
                pending = sorted({int(i) for i in pending_indices})
                if any(i < 0 or i >= len(self.ctx) or i not in allowed for i in pending):
                    raise ValueError("pending_indices must select currently pending context tokens")
                hits_delta_val = (plan["hits_delta"] if hits_delta is None else int(hits_delta))
                misses_delta_val = (len(pending) if misses_delta is None else int(misses_delta))
            if not pending:
                raise ValueError("nothing pending to process")
            n_ctx = len(self.ctx)
            ids = torch.tensor([[self.ctx[i]["id"] for i in pending]])
            pos = torch.tensor([self.eff_pos(i) for i in pending])
            kvis = torch.tensor([not self.ctx[i]["hidden"] for i in pending])
            uid_to_idx = {t["uid"]: i for i, t in enumerate(self.ctx)}
            key_cols = [None if mt.get("ghost") else uid_to_idx.get(mt["uid"]) for mt in effective_meta] + pending
            staged_capture = {"k": {}, "v": {}}
            hook = self.make_hook(pending, key_cols, capture=staged_capture)
            S = len(effective_meta)
            if S:
                past_vis = torch.tensor(
                    [not mt.get("disabled") and mt["uid"] not in {t["uid"] for t in self.ctx if t["hidden"]} for mt in effective_meta],
                    dtype=torch.bool,
                )
                past_pos = torch.tensor([float(mt.get("pos", 0.0)) for mt in effective_meta], dtype=torch.float32)
                if recompute_slot is None:
                    past_k = self.cache.K
                    past_v = self.cache.V
                else:
                    past_k = [torch.cat([k[:, :recompute_slot], k[:, recompute_slot + 1:]], dim=1) for k in self.cache.K]
                    past_v = [torch.cat([v[:, :recompute_slot], v[:, recompute_slot + 1:]], dim=1) for v in self.cache.V]
            else:
                past_k = past_v = past_vis = None
                past_pos = None
            # Always carry real token UIDs, run/branch/revision metadata so stepped
            # control boundaries (even without a trace sink) have stable token identity.
            event_ctx = self._event_context(
                [self.ctx[i]["uid"] for i in pending],
                phase="prefill" if S == 0 else "decode",
            )
            metas = [
                {
                    "uid": self.ctx[i]["uid"], "id": self.ctx[i]["id"], "pos": self.eff_pos(i),
                    "source_uid": int(self.ctx[i]["uid"]), "origin": "computed",
                    "write_revision": int(self.revision), "write_compute_revision": int(self.compute_revision),
                    "write_model_version": int(getattr(self.m, "version", 0)),
                }
                for i in pending
            ]
            gen = self.m._forward_sequence(
                ids, pos,
                past_k=past_k, past_v=past_v,
                past_visible=past_vis,
                past_positions=past_pos,
                key_visible=kvis, hook=hook, logits="last",
                event_sink=sink, event_ctx=event_ctx,
                step_addresses=step_addresses,
                step_metrics=step_metrics,
                step_probe=step_probe,
                value_edit=value_edit,
            )
            cont = ForwardContinuation(gen, meta={"mode": "pending", "n_pending": len(pending)})
            pending_pass = PendingPass(
                self, cont,
                revision=self.revision,
                compute_revision=self.compute_revision,
                cache=self.cache,
                cache_version=self.cache.version,
                cache_len=len(self.cache.meta),
                cache_hits=self.cache.hits,
                cache_misses=self.cache.misses,
                recompute_slot=recompute_slot,
                pending=pending,
                metas=metas,
                hits_delta=hits_delta_val,
                misses_delta=misses_delta_val,
                commit=commit,
            )
            pending_pass._hook = hook
            pending_pass._staged_capture = staged_capture
            pending_pass._past_k = past_k
            pending_pass._past_v = past_v
            pending_pass._past_visible = past_vis
            pending_pass._ids = ids
            pending_pass._pos = pos
            pending_pass._key_visible = kvis
            return pending_pass

    def process_pending(self, event_sink=_UNSET):
        """Run the not-yet-cached context tokens through the model, attending to the cache."""
        pending_pass = self.start_pending(event_sink=event_sink, step_addresses=False)
        out = pending_pass.run()
        # The last token as this very run left it. With an old cache it is not what a fresh run would give.
        self.last_pass = {"revision": self.revision, "uid": self.ctx[-1]["uid"], "logits": out.logits[0].detach().clone(),
                          "h": out.h[0, -1].detach().clone(), "hf": out.hf[0, -1].detach().clone()}
        return out.logits[0], pending_pass.n_pending

    def peek(self):
        """Preview the next token without changing the session, cache, counters or RNG."""
        with self.lock:
            pending_pass = self.start_pending(step_addresses=False, commit=False)
            out = pending_pass.run()
            logits, n = out.logits[0], pending_pass.n_pending
            hist = [t["id"] for t in self.ctx]
            state = self.sampler.gen.get_state()
            mu = self.sampler.mu
            _, rec = self.sampler.process(logits, hist, self.logit_bias(), draw=True)
            self.sampler.gen.set_state(state)
            self.sampler.mu = mu
            rec["processed"] = n
            rec["temperature_curve"] = temperature_curve(logits)
            return rec

    def append_token(self, tid: int, src="manual"):
        with self.lock:
            self.commit(self.ctx + [self.new_tok(tid, src)])

    def _generate_one(self):
        # A streaming worker can change between yields. Finish the locked step on this thread.
        with self.lock:
            validate_positions = getattr(self.m, "validate_positions_for_context", None)
            if callable(validate_positions):
                try:
                    # The new word needs a place too, so there must be one before it is made.
                    validate_positions([*self.ctx, {"pos": None}], int(getattr(self, "pos_offset", 0) or 0))
                except ValueError as exc:
                    return {"type": "done", "reason": "context_limit", "error": str(exc)}
            t0 = time.perf_counter()
            logits, processed = self.process_pending()
            t1 = time.perf_counter()
            hist = [t["id"] for t in self.ctx]
            tid, rec = self.sampler.process(logits, hist, self.logit_bias())
            t2 = time.perf_counter()
            tok = self.new_tok(tid, "gen")
            self.ctx.append(tok)  # pending token: not cached yet, so no cache reconciliation
            self.revision += 1
            self.trace_dirty = True
            self._sync_branch()
            rec.update(
                type="token", index=len(self.ctx) - 1, uid=tok["uid"], processed=processed,
                revision=self.revision,
                ms_forward=(t1 - t0) * 1000, ms_sample=(t2 - t1) * 1000, cache_slots=len(self.cache),
            )
            self.last_step = rec
            self.gen_log = (self.gen_log + [rec])[-200:]
            return rec

    def last_run_end(self) -> dict | None:
        """What ended the last writing run, while its last token is still the last of the text."""
        end = self.run_end
        if end is None or not self.ctx or end["uid"] != self.ctx[-1]["uid"]:
            return None
        # Stop can be pressed between two one-token rounds, when no loop is there to see it.
        stopped = end["reason"] == "length" and self.stop_flag
        return {"reason": "stopped" if stopped else end["reason"], "phrase": end["phrase"]}

    def generate(self, n: int, continues: bool = False):
        """Yields one record per generated token.

        ``continues`` marks a further round of one long run, so a stop phrase can be spread over several rounds.
        """
        if getattr(self.m, "arch_mode", "decoder") in ("encoder", "encoder_decoder"):
            raise ValueError(
                "legacy causal Session.generate is disabled for encoder/encoder-decoder models; "
                "encoder-only is bidirectional with no causal generation, and encoder-decoder generation "
                "requires source memory through the /api/cross/generate workbench endpoint"
            )
        self.stop_flag = False
        stop_ids = set() if self.sampler.cfg.get("ignore_eos") else {self.tok.eos_id, 0}
        stop_strings = [s for s in self.sampler.cfg.get("stop_strings", []) if s]
        before, self.run_end = self.run_end, None
        joins = continues and before and self.ctx and before["uid"] == self.ctx[-1]["uid"] and before["reason"] == "length"
        gen_text = before["text"] if joins else ""

        def done(reason, phrase=None):
            self.run_end = {"reason": reason, "phrase": phrase, "text": gen_text,
                            "uid": self.ctx[-1]["uid"] if self.ctx else None}
            return {"type": "done", "reason": reason, **({"phrase": phrase} if phrase else {})}

        for step in range(n):
            if self.stop_flag:
                yield done("stopped")
                return
            rec = self._generate_one()
            if rec["type"] == "done":
                yield {**rec, **done(rec["reason"])}
                return
            yield rec
            tid = rec["chosen_id"]
            gen_text += self.tok.text(tid)
            if tid in stop_ids:
                yield done("eos")
                return
            phrase = next((s for s in stop_strings if s in gen_text), None)
            if phrase:
                yield done("stop string", phrase)
                return
        yield done("length")

    # ----------------------------------------------------------------- trace
    def ensure_trace(self, event_sink=_UNSET) -> Trace | None:
        sink = self.event_sink if event_sink is _UNSET else event_sink
        with self.lock:
            if not self.ctx:
                self.trace = None
                return None
            if not self.trace_dirty and self.trace is not None:
                return self.trace
            T = len(self.ctx)
            cap = {n: {} for n in CAPTURE}
            hook = self.make_hook(range(T), list(range(T)), capture=cap)
            ids = torch.tensor([[t["id"] for t in self.ctx]])
            pos = torch.tensor([self.eff_pos(i) for i in range(T)])
            kvis = torch.tensor([not t["hidden"] for t in self.ctx])
            event_ctx = None
            if sink is not None:
                event_ctx = self._event_context([t["uid"] for t in self.ctx], phase="trace")
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.m.forward(
                    ids, pos, key_visible=kvis, hook=hook, logits="all",
                    event_sink=sink, event_ctx=event_ctx,
                )
                # A row holds one score per vocabulary entry, so all rows at once need
                # several tables of T x V numbers. A few rows at a time stay in the CPU cache.
                last_logits = out.logits[0, -1].detach().clone()
                ent, top_ids, top_p, surprisal, ranks = [], [], [], [None], [None]
                id_list = ids[0].tolist()
                for lo in range(0, T, TRACE_ROWS):
                    logp = torch.log_softmax(out.logits[0, lo:lo + TRACE_ROWS], -1)
                    top = torch.topk(logp, 5, -1)
                    top_ids += top.indices.tolist()
                    top_p += top.values.exp().tolist()
                    for r in range(min(len(logp), T - 1 - lo)):
                        said = logp[r, id_list[lo + r + 1]]
                        surprisal.append(float(-said / math.log(2)))
                        ranks.append(int((logp[r] > said).sum()))
                    ent += (-logp.exp().mul_(logp).nan_to_num_().sum(-1) / math.log(2)).tolist()
                h_final, hf = out.h[0], out.hf[0]
                del out, logp
            ms = (time.perf_counter() - t0) * 1000
            order = self.m.order()
            plan = self._public_plan(self.m.graph_plan())

            def stack(name):
                if not order:
                    return torch.empty(0)
                if name == "act" and len(cap[name]) != len(order):
                    if not cap[name]:
                        return torch.empty(0)
                    sample = next(iter(cap[name].values()))
                    zero = torch.zeros_like(sample)
                    return torch.stack([cap[name].get(s, zero) for s in range(len(order))])
                # Free each layer as soon as it is copied: the attention tables alone
                # take gigabytes for a long text and must not be held twice.
                rows = cap[name]
                full = torch.empty((len(order), *rows[0].shape), dtype=rows[0].dtype)
                for i in range(len(order)):
                    full[i] = rows.pop(i)
                return full

            self.trace = Trace(
                ctx=[dict(t) for t in self.ctx], ids=ids[0].tolist(), pos=pos.tolist(), order=order,
                plan=plan,
                embed=cap["embed"][-1], resid_pre=stack("resid_pre"), resid_mid=stack("resid_mid"),
                resid_post=stack("resid_post"), attn_out=stack("attn_out"), mlp_out=stack("mlp_out"),
                q=stack("q"), k=stack("k"), v=stack("v"), z=stack("z"), act=stack("act"),
                pattern=stack("pattern"), h_final=h_final, hf=hf,
                last_logits=last_logits,
                entropy=ent, surprisal=surprisal, ranks=ranks,
                top_ids=top_ids, top_p=top_p, ms=ms,
                version=self.m.version,
            )
            self.trace_dirty = False
            return self.trace

    # ----------------------------------------------------------------- state
    def state(self) -> dict:
        with self.lock:
            if self.trace_dirty and 0 < len(self.ctx) <= 400:
                try:
                    self.ensure_trace()  # keeps surprisal/entropy colouring current after every edit
                except Exception:
                    pass
            tr = self.trace if not self.trace_dirty else None
            cached = {mt["uid"]: mt for mt in self.cache.meta if not mt.get("ghost")}
            tokens = []
            evicted_uids = set(getattr(self, "evicted_tokens", {}) or {})
            cache_slot_by_uid = {mt["uid"]: s for s, mt in enumerate(self.cache.meta) if not mt.get("ghost")}
            for i, t in enumerate(self.ctx):
                d = {
                    "i": i, "uid": t["uid"], "id": t["id"], "text": self.tok.text(t["id"]), "piece": self.tok.piece(t["id"]),
                    "pos": self.eff_pos(i), "custom_pos": t["pos"] is not None, "hidden": t["hidden"], "src": t["src"],
                    "cached": t["uid"] in cached, "stale": bool(cached.get(t["uid"], {}).get("stale")),
                    "evicted": bool(t["uid"] in evicted_uids and t["uid"] not in cached),
                    "cache_slot": cache_slot_by_uid.get(t["uid"]),
                }
                if tr is not None and i < len(tr.ids):
                    # A model that was broken on purpose (norms off) can overflow, and JSON has no way to write NaN.
                    d["surprisal"] = _finite(tr.surprisal[i])
                    d["entropy"] = _finite(tr.entropy[i])
                    if _finite(tr.top_p[i][0]) is not None:
                        d["rank"] = tr.ranks[i]
                        d["pred"] = {"id": tr.top_ids[i][0], "text": self.tok.text(tr.top_ids[i][0]), "p": tr.top_p[i][0]}
                tokens.append(d)
            meta = self.cache.meta
            return {
                "revision": self.revision,
                "run_id": self.run_id,
                "model_revision": int(getattr(self, "model_revision", 0)),
                "model_id": getattr(self, "model_id", None),
                "tokens": tokens,
                "text": self.tok.decode([t["id"] for t in self.ctx]),
                "traced": tr is not None,
                "cache": {
                    "slots": len(meta), "ghost": sum(1 for m in meta if m.get("ghost")),
                    "stale": sum(1 for m in meta if m.get("stale")), "disabled": sum(1 for m in meta if m.get("disabled")),
                    "edited": sum(1 for m in meta if m.get("edited")), "bytes": self.cache.nbytes(),
                    "hits": self.cache.hits, "misses": self.cache.misses, "policy": self.policy,
                    "window": getattr(self, "cache_window", None),
                    "evicted": len(getattr(self, "evicted_tokens", {}) or {}),
                    "ring_slots": [
                        {"slot": s, "uid": mt.get("uid"), "pos": mt.get("pos"),
                         "ring_slot": (int(float(mt.get("pos", 0.0))) % int(self.cache_window))
                         if getattr(self, "cache_window", None) else None}
                        for s, mt in enumerate(meta)
                    ],
                },
                "interventions": self.interventions,
                "vectors": [{"name": k, **{kk: vv for kk, vv in v.items() if kk != "vec"}} for k, v in self.vectors.items()],
                "sampler": self.sampler.cfg,
                "knobs": self.m.knobs,
                "default_knobs": self.m.default_knobs,
                "modified_weights": sorted(self.m.modified),
                # Goes up with every change to the weights or the switches, so a page can tell whether its result still holds.
                "weights_version": int(self.m.version),
                "compose": self.compose,
                "prompt": self.prompt_view(),
                "pos_offset": self.pos_offset,
                "branches": self.branch_list(),
                "branch": self.branch,
            }
