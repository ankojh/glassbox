"""The lab session: the context, the KV cache, interventions, sampling and generation.

Context tokens are dicts: {uid, id, pos (custom position or None), hidden, src}.
The KV cache is a list of slots. A slot remembers which context token (uid) it was
computed from, so it can become *stale* (the token changed but the cache kept the old
keys/values) or a *ghost* (the token was deleted but its keys/values are still there).
"""
from __future__ import annotations

import difflib
import itertools
import math
import threading
import time

import torch

from .sampler import NEG, Sampler

ROW_DIM2 = {"scores", "pattern"}  # hooks whose query-row axis is dim 2 instead of dim 1
CAPTURE = ["embed", "resid_pre", "q", "k", "v", "pattern", "z", "attn_out", "resid_mid", "act", "mlp_out", "resid_post"]


class KVCache:
    def __init__(self, n_slots: int, Hkv: int, dh: int):
        self.n_layers, self.Hkv, self.dh = n_slots, Hkv, dh
        self.K = [torch.zeros(Hkv, 0, dh) for _ in range(n_slots)]
        self.V = [torch.zeros(Hkv, 0, dh) for _ in range(n_slots)]
        self.meta: list[dict] = []
        self.hits = 0  # tokens served from cache (prefix reuse)
        self.misses = 0  # tokens that had to be computed

    def __len__(self):
        return len(self.meta)

    def append(self, new_k, new_v, metas):
        for s in range(self.n_layers):
            self.K[s] = torch.cat([self.K[s], new_k[s][0].permute(1, 0, 2)], 1)
            self.V[s] = torch.cat([self.V[s], new_v[s][0].permute(1, 0, 2)], 1)
        self.meta.extend(metas)

    def remove(self, idx):
        idx = set(idx)
        if not idx:
            return
        keep = torch.tensor([i for i in range(len(self.meta)) if i not in idx], dtype=torch.long)
        for s in range(self.n_layers):
            self.K[s] = self.K[s][:, keep]
            self.V[s] = self.V[s][:, keep]
        self.meta = [m for i, m in enumerate(self.meta) if i not in idx]

    def nbytes(self):
        return sum(k.numel() * 4 + v.numel() * 4 for k, v in zip(self.K, self.V))


class Trace:
    """Everything captured from one full (uncached) forward pass over the context."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class Session:
    def __init__(self, model, tok):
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
        self.apply_compose()
        b = self._new_branch("main", None, None)
        self.branch = b["id"]

    # ------------------------------------------------------------------ cache
    def _new_cache(self):
        return KVCache(len(self.m.order()), self.m.Hkv, self.m.dh)

    def reset_cache(self):
        self.cache = self._new_cache()

    def weights_changed(self):
        """Called after weights or knobs change."""
        self.m.version += 1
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

    def new_tok(self, tid: int, src: str) -> dict:
        return {"uid": next(self.uids), "id": int(tid), "pos": None, "hidden": False, "src": src}

    def commit(self, new_ctx: list[dict]):
        """Replace the context and reconcile the KV cache according to the policy."""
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
            self.cache.remove([s for s, mt in enumerate(meta) if mt["uid"] not in valid or mt.get("ghost") or mt.get("stale")])
        else:
            by_uid = {t["uid"]: (j, t) for j, t in enumerate(new_ctx)}
            for mt in meta:
                if mt.get("ghost"):
                    continue
                if mt["uid"] not in by_uid:
                    mt["ghost"] = True
                else:
                    j, t = by_uid[mt["uid"]]
                    if t["id"] != mt["id"] or new_pos[j] != mt["pos"]:
                        mt["stale"] = True
        self.trace_dirty = True
        self._sync_branch()

    def set_ids(self, ids: list[int], src="prompt"):
        """Set the context from token ids, keeping uids for unchanged runs (enables prefix reuse)."""
        old_ids = [t["id"] for t in self.ctx]
        sm = difflib.SequenceMatcher(a=old_ids, b=ids, autojunk=False)
        new = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                new.extend(dict(t) for t in self.ctx[i1:i2])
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
            self.trace_dirty = True
            self._sync_branch()
        else:
            self.ctx = old_ctx
            self.commit(new_ctx)

    # --------------------------------------------------------------- branches
    def _new_branch(self, name, parent, fork_at):
        bid = next(self.branch_ids)
        b = {"id": bid, "name": name, "parent": parent, "fork_at": fork_at, "tokens": [dict(t) for t in self.ctx], "created": time.time()}
        self.branches[bid] = b
        return b

    def _sync_branch(self):
        if self.branch in self.branches:
            self.branches[self.branch]["tokens"] = [dict(t) for t in self.ctx]

    def fork(self, at: int, name: str | None = None):
        parent = self.branch
        new_ctx = [dict(t) for t in self.ctx[:at]]
        b = self._new_branch(name or f"branch {len(self.branches) + 1}", parent, at)
        self.branch = b["id"]
        self.commit(new_ctx)
        return b

    def checkout(self, bid: int):
        b = self.branches[bid]
        self.branch = None
        self.commit([dict(t) for t in b["tokens"]])
        self.branch = bid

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
    def add_intervention(self, iv: dict):
        iv = dict(iv)
        iv["id"] = next(self.iv_ids)
        iv.setdefault("enabled", True)
        self.interventions.append(iv)
        self._iv_changed()
        return iv

    def update_intervention(self, iid: int, patch: dict):
        for iv in self.interventions:
            if iv["id"] == iid:
                iv.update(patch)
        self._iv_changed()

    def remove_intervention(self, iid: int):
        self.interventions = [iv for iv in self.interventions if iv["id"] != iid]
        self._iv_changed()

    def _iv_changed(self):
        # interventions change what K/V would be; under 'truncate' the cache is recomputed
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

        def apply(iv, name, li, x):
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
            elif t == "component":
                comp = iv.get("component", "attn")
                target = {"attn": "attn_out", "mlp": "mlp_out", "resid": "resid_post"}[comp]
                if name == target:
                    x = x.clone()
                    x[:, rows] *= float(iv.get("scale", 0.0))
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
            "component": lambda iv: [{"attn": "attn_out", "mlp": "mlp_out", "resid": "resid_post"}[iv.get("component", "attn")]],
            "neuron": lambda iv: ["act"],
            "embed_mix": lambda iv: ["embed"],
        }
        for iv in ivs:
            for hn in hook_of.get(iv["type"], lambda iv: [])(iv):
                table.setdefault(hn, []).append(iv)

        def hook(name, li, x, slot):
            for iv in table.get(name, ()):
                if name in ("embed", "final") or self._layers_match(iv, li):
                    x = apply(iv, name, li, x)
            if extra is not None:
                x = extra(name, li, x, slot)
            if capture is not None and name in capture:
                v = x[0].detach()
                capture[name][slot] = v.half() if name == "pattern" else v.clone()
            return x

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
        metas = [{"uid": t["uid"], "id": t["id"], "pos": self.eff_pos(i)} for i, t in enumerate(self.ctx)]
        self.cache.append(new_k, new_v, metas)
        self.cache.misses += T
        return tr.last_logits.clone(), T

    def process_pending(self):
        """Run the not-yet-cached context tokens through the model, attending to the cache."""
        if not self.ctx:
            raise ValueError("context is empty")
        meta = self.cache.meta
        uid2slot = {mt["uid"]: s for s, mt in enumerate(meta) if not mt.get("ghost")}
        last = len(self.ctx) - 1
        if self.ctx[last]["uid"] in uid2slot:
            # need fresh logits for the last token: drop its slot and recompute it
            self.cache.remove([uid2slot[self.ctx[last]["uid"]]])
            uid2slot = {mt["uid"]: s for s, mt in enumerate(self.cache.meta) if not mt.get("ghost")}
        pending = [i for i, t in enumerate(self.ctx) if t["uid"] not in uid2slot]
        self.cache.hits += len(self.ctx) - len(pending)
        self.cache.misses += len(pending)
        ids = torch.tensor([[self.ctx[i]["id"] for i in pending]])
        pos = torch.tensor([self.eff_pos(i) for i in pending])
        kvis = torch.tensor([not self.ctx[i]["hidden"] for i in pending])
        uid_to_idx = {t["uid"]: i for i, t in enumerate(self.ctx)}
        key_cols = [None if mt.get("ghost") else uid_to_idx.get(mt["uid"]) for mt in self.cache.meta] + pending
        hook = self.make_hook(pending, key_cols)
        S = len(self.cache)
        with torch.no_grad():
            out = self.m.forward(
                ids, pos,
                past_k=self.cache.K if S else None, past_v=self.cache.V if S else None,
                past_visible=self.past_visible() if S else None,
                key_visible=kvis, hook=hook, logits="last",
            )
        metas = [{"uid": self.ctx[i]["uid"], "id": self.ctx[i]["id"], "pos": self.eff_pos(i)} for i in pending]
        self.cache.append(out.new_k, out.new_v, metas)
        return out.logits[0], len(pending)

    def peek(self):
        with self.lock:
            logits, n = self.process_pending()
            hist = [t["id"] for t in self.ctx]
            state = self.sampler.gen.get_state()
            mu = self.sampler.mu
            _, rec = self.sampler.process(logits, hist, self.logit_bias(), draw=True)
            self.sampler.gen.set_state(state)
            self.sampler.mu = mu
            rec["processed"] = n
            return rec

    def append_token(self, tid: int, src="manual"):
        with self.lock:
            self.commit(self.ctx + [self.new_tok(tid, src)])

    def generate(self, n: int):
        """Yields one record per generated token."""
        self.stop_flag = False
        stop_ids = set() if self.sampler.cfg.get("ignore_eos") else {self.tok.eos_id, 0}
        stop_strings = [s for s in self.sampler.cfg.get("stop_strings", []) if s]
        gen_text = ""
        for step in range(n):
            if self.stop_flag:
                yield {"type": "done", "reason": "stopped"}
                return
            with self.lock:
                t0 = time.perf_counter()
                logits, processed = self.process_pending()
                t1 = time.perf_counter()
                hist = [t["id"] for t in self.ctx]
                tid, rec = self.sampler.process(logits, hist, self.logit_bias())
                t2 = time.perf_counter()
                tok = self.new_tok(tid, "gen")
                self.ctx.append(tok)  # pending token: not cached yet, so no cache reconciliation
                self.trace_dirty = True
                self._sync_branch()
                rec.update(
                    type="token", index=len(self.ctx) - 1, uid=tok["uid"], processed=processed,
                    ms_forward=(t1 - t0) * 1000, ms_sample=(t2 - t1) * 1000, cache_slots=len(self.cache),
                )
                self.last_step = rec
                self.gen_log = (self.gen_log + [rec])[-200:]
            yield rec
            gen_text += self.tok.text(tid)
            if tid in stop_ids:
                yield {"type": "done", "reason": "eos"}
                return
            if any(s in gen_text for s in stop_strings):
                yield {"type": "done", "reason": "stop string"}
                return
        yield {"type": "done", "reason": "length"}

    # ----------------------------------------------------------------- trace
    def ensure_trace(self) -> Trace | None:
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
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.m.forward(ids, pos, key_visible=kvis, hook=hook, logits="all")
                logp = torch.log_softmax(out.logits[0], -1)
                p = logp.exp()
                ent = -(p * logp).nan_to_num().sum(-1) / math.log(2)
                top = torch.topk(logp, 5, -1)
                surprisal = [None] + [float(-logp[i - 1, ids[0, i]] / math.log(2)) for i in range(1, T)]
                ranks = [None] + [int((logp[i - 1] > logp[i - 1, ids[0, i]]).sum()) for i in range(1, T)]
            ms = (time.perf_counter() - t0) * 1000
            order = self.m.order()

            def stack(name):
                if not order:
                    return torch.empty(0)
                return torch.stack([cap[name][s] for s in range(len(order))])

            self.trace = Trace(
                ctx=[dict(t) for t in self.ctx], ids=ids[0].tolist(), pos=pos.tolist(), order=order,
                embed=cap["embed"][-1], resid_pre=stack("resid_pre"), resid_mid=stack("resid_mid"),
                resid_post=stack("resid_post"), attn_out=stack("attn_out"), mlp_out=stack("mlp_out"),
                q=stack("q"), k=stack("k"), v=stack("v"), z=stack("z"), act=stack("act"),
                pattern=stack("pattern"), h_final=out.h[0], hf=out.hf[0],
                last_logits=out.logits[0, -1].detach().clone(),
                entropy=ent.tolist(), surprisal=surprisal, ranks=ranks,
                top_ids=top.indices.tolist(), top_p=top.values.exp().tolist(), ms=ms,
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
            toks = []
            for i, t in enumerate(self.ctx):
                d = {
                    "i": i, "uid": t["uid"], "id": t["id"], "text": self.tok.text(t["id"]), "piece": self.tok.piece(t["id"]),
                    "pos": self.eff_pos(i), "custom_pos": t["pos"] is not None, "hidden": t["hidden"], "src": t["src"],
                    "cached": t["uid"] in cached, "stale": bool(cached.get(t["uid"], {}).get("stale")),
                }
                if tr is not None and i < len(tr.ids):
                    d["surprisal"] = tr.surprisal[i]
                    d["rank"] = tr.ranks[i]
                    d["entropy"] = tr.entropy[i]
                    d["pred"] = {"id": tr.top_ids[i][0], "text": self.tok.text(tr.top_ids[i][0]), "p": tr.top_p[i][0]}
                toks.append(d)
            meta = self.cache.meta
            return {
                "tokens": toks,
                "text": self.tok.decode([t["id"] for t in self.ctx]),
                "traced": tr is not None,
                "cache": {
                    "slots": len(meta), "ghost": sum(1 for m in meta if m.get("ghost")),
                    "stale": sum(1 for m in meta if m.get("stale")), "disabled": sum(1 for m in meta if m.get("disabled")),
                    "edited": sum(1 for m in meta if m.get("edited")), "bytes": self.cache.nbytes(),
                    "hits": self.cache.hits, "misses": self.cache.misses, "policy": self.policy,
                },
                "interventions": self.interventions,
                "vectors": [{"name": k, **{kk: vv for kk, vv in v.items() if kk != "vec"}} for k, v in self.vectors.items()],
                "sampler": self.sampler.cfg,
                "knobs": self.m.knobs,
                "default_knobs": self.m.default_knobs,
                "modified_weights": sorted(self.m.modified),
                "compose": self.compose,
                "pos_offset": self.pos_offset,
                "branches": self.branch_list(),
                "branch": self.branch,
            }
