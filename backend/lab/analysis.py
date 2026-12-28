"""Read-outs and experiments built on top of a session trace."""
from __future__ import annotations

import base64
import math
import random
import time

import torch
import torch.nn.functional as F

from .sampler import Sampler
from . import search as SearchMod


def enc(t: torch.Tensor, dtype="f32") -> dict:
    t = t.detach().float().contiguous()
    if dtype == "u8":
        lo, hi = float(t.min()) if t.numel() else 0.0, float(t.max()) if t.numel() else 1.0
        q = ((t - lo) / max(hi - lo, 1e-12) * 255).round().clamp(0, 255).to(torch.uint8)
        return {"shape": list(t.shape), "dtype": "u8", "lo": lo, "hi": hi, "b64": base64.b64encode(q.numpy().tobytes()).decode()}
    return {"shape": list(t.shape), "dtype": "f32", "b64": base64.b64encode(t.numpy().astype("<f4").tobytes()).decode()}


def topk_tokens(tok, logits: torch.Tensor, k=10, probs=True):
    p = torch.softmax(logits.float(), -1) if probs else logits
    v, i = torch.topk(p, k)
    return [{"id": int(a), "text": tok.text(int(a)), "p": float(b)} for b, a in zip(v.tolist(), i.tolist())]


class Analysis:
    def __init__(self, session):
        self.s = session
        self.m = session.m
        self.tok = session.tok
        self._lens_cache = {}
        self._emb_cache = None

    # ------------------------------------------------------------------- flow
    def flow(self, *, read_only: bool = False):
        """Everything the Flow view needs for the next-token prediction after the current context.

        ``read_only`` avoids mutating the live session (no cache seeding and no
        pending-token processing) so viewing v1 Flow while a live control owns
        the session cannot alter its cache or invalidate a suspended pass.
        """
        s = self.s
        if not s.ctx:
            return {"empty": True}
        t0 = time.perf_counter()
        tr = s.ensure_trace()
        if tr is None:
            return {"empty": True}
        T = len(tr.ids)
        pos = T - 1

        # Embeddings averaged in blocks of 12 -> 48 values per token
        emb = tr.embed.float()
        if emb.shape[-1] % 48 == 0:
            strips = emb.reshape(T, 48, -1).mean(-1)
        else:
            strips = F.adaptive_avg_pool1d(emb.unsqueeze(1), 48).squeeze(1)
        emb_norms = emb.norm(dim=-1).tolist()

        # Logit lens at the last position only (single batched matmul over embed + all layers)
        with torch.no_grad():
            if len(tr.order) > 0:
                H = torch.cat([tr.embed[pos:pos + 1], tr.resid_post[:, pos]], dim=0)
            else:
                H = tr.embed[pos:pos + 1]
            lens_probs = torch.softmax(self.m.final_logits(H).float(), -1)
            lens_v, lens_i = torch.topk(lens_probs, 3, -1)
            winner = int(lens_probs[-1].argmax())
            winner_p = lens_probs[:, winner].tolist()

        def row_top(idx: int):
            return [
                {"id": int(tid), "text": self.tok.text(int(tid)), "p": float(pv)}
                for pv, tid in zip(lens_v[idx].tolist(), lens_i[idx].tolist())
            ]

        emb_top = row_top(0)
        layers = [{
            "name": "embed",
            "layer": -1,
            "guess": emb_top[0],
            "top": emb_top,
            "final_p": winner_p[0],
            "attn_norm": None,
            "mlp_norm": None,
            "attends": [],
        }]

        k_att = min(5, T)
        for slot, li in enumerate(tr.order):
            ltop = row_top(slot + 1)
            att_w = tr.pattern[slot, :, pos, :].float().mean(0)
            av, ai = torch.topk(att_w, k_att)
            attends = [
                {"i": int(j), "text": self.tok.text(tr.ids[int(j)]), "w": float(w)}
                for w, j in zip(av.tolist(), ai.tolist())
            ]
            layers.append({
                "name": f"L{li}",
                "layer": int(li),
                "guess": ltop[0],
                "top": ltop,
                "final_p": winner_p[slot + 1],
                "attn_norm": float(tr.attn_out[slot, pos].norm()),
                "mlp_norm": float(tr.mlp_out[slot, pos].norm()),
                "attends": attends,
            })

        # At a glance, for every layer: the most attention any single head gives each token (and which
        # head that is), and how many neurons clearly respond. Same definitions as flow_inside.
        looks = None
        if tr.order:
            strongest, by_head = tr.pattern[:len(tr.order), :, pos].float().max(1)
            acts = getattr(tr, "act", None)
            busy = [None] * len(tr.order)
            width = None
            if acts is not None and acts.numel():
                a = acts[:len(tr.order), pos].float().abs()
                busy = (a >= 0.05 * a.max(-1, keepdim=True).values).sum(-1).tolist()
                width = int(a.shape[-1])
            looks = {"w": enc(strongest, "f32"), "head": by_head.tolist(), "heads": int(tr.pattern.shape[1]),
                     "busy": busy, "width": width}

        # KV-cached next-token logits and sampler preview (matches peek() without consuming RNG).
        # When safe (truncate policy, empty clean cache, matching fresh trace), seed the KV cache
        # directly from the trace's post-hook K/V instead of running a second full forward pass.
        if read_only:
            # A live debug control owns the session: preview from the trace without touching
            # the cache, counters or context (the trace already forwards the full context).
            pending = s.pending_plan().get("pending", [])
            logits = tr.last_logits.clone() if getattr(tr, "last_logits", None) is not None else None
            n = len(pending)
            if logits is None:
                return {"empty": True}
        else:
            seeded = s.seed_cache_from_trace(tr)
            if seeded is not None:
                logits, n = seeded
            else:
                logits, n = s.process_pending()
        hist = [t["id"] for t in s.ctx]
        rng_state = s.sampler.gen.get_state()
        mu = s.sampler.mu
        _, rec = s.sampler.process(logits, hist, s.logit_bias(), draw=True)
        s.sampler.gen.set_state(rng_state)
        s.sampler.mu = mu
        rec["processed"] = n

        lf = logits.detach().float()
        k200 = min(200, lf.numel())
        lv, li_idx = torch.topk(lf, k200)
        logit_ids = li_idx.tolist()
        p_all = torch.softmax(lf, -1)
        tail_mass = max(0.0, float(1.0 - p_all[li_idx].sum()))
        tail_count = int(lf.numel() - k200)
        tv, ti = torch.topk(p_all, min(20, p_all.numel()))
        top20 = [
            {"id": int(idx), "text": self.tok.text(int(idx)), "p": float(prob), "logit": float(lf[int(idx)])}
            for prob, idx in zip(tv.tolist(), ti.tolist())
        ]

        tokens = [
            {
                "i": i,
                "uid": t["uid"],
                "id": t["id"],
                "text": self.tok.text(t["id"]),
                "special": self.tok.piece(t["id"]) in self.tok.special,
                "hidden": bool(t["hidden"]),
            }
            for i, t in enumerate(s.ctx)
        ]
        eos = int(self.tok.eos_id)
        end = None
        if 0 <= eos < lf.numel():
            end = {"id": eos, "text": self.tok.text(eos), "p": float(p_all[eos]),
                   "logit": float(lf[eos]), "rank": int((lf > lf[eos]).sum()) + 1}

        return {
            "pos": pos,
            "end": end,
            "final": {
                "before": float(tr.h_final[pos].norm()),
                "after": float(tr.hf[pos].norm()),
                "winner": {"id": winner, "text": self.tok.text(winner)},
            },
            "compose": {
                "mode": s.compose["mode"],
                "rendered": s.render_compose(),
                "template_used": s.compose["mode"] == "chat",
            },
            "tokens": tokens,
            "embeddings": {"strips": enc(strips, "f32"), "norms": emb_norms},
            "layers": layers,
            "looks": looks,
            "logits": {
                "ids": logit_ids,
                "values": lv.tolist(),
                "texts": [self.tok.text(i) for i in logit_ids],
                "tail_mass": tail_mass,
                "tail_count": tail_count,
            },
            "top": top20,
            "sampler": rec,
            "ms": (time.perf_counter() - t0) * 1000,
        }

    # -------------------------------------------------- flow: one layer, opened up
    def flow_inside(self, slot: int | None = None, head: int | None = None):
        """Every intermediate value of one layer, for the token whose successor is being predicted.

        Captured tensors (residuals, q, k, v, pattern, z, act) come straight from the
        trace. Values the trace does not keep (normalised input, unrotated query, raw
        scores, gate/up) are recomputed from them; ``checks`` reports whether each
        recomputation reproduces the captured result, so an active intervention can
        never be shown as if the arithmetic still added up.
        """
        tr = self.s.ensure_trace()
        if tr is None or not tr.order:
            return {"empty": True}
        m, kn = self.m, self.m.knobs
        n_slots, T = len(tr.order), len(tr.ids)
        slot = 0 if slot is None else int(slot)
        if not 0 <= slot < n_slots:
            raise ValueError(f"slot must be between 0 and {n_slots - 1}")
        H, Hkv, dh = m.H, m.Hkv, m.dh
        if head is not None and not 0 <= int(head) < H:
            raise ValueError(f"head must be between 0 and {H - 1}")
        pos, li = T - 1, int(tr.order[slot])
        sc = m.graph_plan()[slot]
        text = lambda i: self.tok.text(tr.ids[i])  # noqa: E731

        def flag(key, default):
            v = sc.get(key, "inherit")
            return bool(default) if v == "inherit" else bool(v)

        def eps_for(phase):
            ov = getattr(m, "norm_eps_overrides", None) or {}
            return float(ov.get(phase, kn["rms_eps"]))

        def strip(x, n=48):
            return F.adaptive_avg_pool1d(x.float().reshape(1, 1, -1), n).reshape(-1)

        def guesses(h):
            return topk_tokens(self.tok, m.final_logits(h[None])[0], 3)

        def norm_info(x, part, enabled, phase):
            y = m.norm_forward(x[None], m.lw(li, part), m.norm_bias(li, part), kind=m.norm_kind(),
                               eps=eps_for(phase), enabled=enabled)[0]
            return y, {
                "enabled": enabled, "kind": m.norm_kind(), "rms": float(x.pow(2).mean().sqrt()),
                "before": float(x.norm()), "after": float(y.norm()),
                "strip_before": strip(x).tolist(), "strip_after": strip(y).tolist(),
                "sample_before": x[:4].tolist(), "sample_after": y[:4].tolist(),
            }

        with torch.no_grad():
            pre, mid, post = tr.resid_pre[slot, pos], tr.resid_mid[slot, pos], tr.resid_post[slot, pos]
            _, norm1 = norm_info(pre, "input_layernorm", flag("input_norm", kn["layer_norms"]), "pre")
            x2, norm2 = norm_info(mid, "post_attention_layernorm", flag("post_norm", kn["layer_norms"]), "mid")

            # ---- heads
            rows = tr.pattern[slot, :, pos].float()  # [H, T]
            z = tr.z[slot, pos]  # [H, dh]
            out_norms = [None] * H
            heads_sum_ok = None
            Wo = m.W.get(m.layer_weight_key(li, "self_attn.o_proj") or "")
            if Wo is not None and tuple(Wo.shape) == (m.d, H * dh):
                parts = torch.stack([z[h] @ Wo[:, h * dh:(h + 1) * dh].T for h in range(H)])
                out_norms = parts.norm(dim=-1).tolist()
                heads_sum_ok = bool((parts.sum(0) - tr.attn_out[slot, pos]).abs().max()
                                    <= 1e-3 * max(1.0, float(tr.attn_out[slot, pos].abs().max())))
            back = rows.clone()
            back[:, pos] = -1.0
            if head is None:
                head = int(back.max(-1).values.argmax()) if T > 1 else 0
            head = int(head)
            rep = H // Hkv
            heads = []
            for h in range(H):
                j = int(rows[h].argmax())
                heads.append({"head": h, "kv_head": h // rep, "top": {"i": j, "text": text(j), "w": float(rows[h, j])},
                              "self_w": float(rows[h, pos]), "out_norm": out_norms[h]})

            # ---- one head: q · k -> mask -> softmax -> weighted values
            kvh = head // rep
            q, K, V = tr.q[slot, pos, head], tr.k[slot, :, kvh], tr.v[slot, :, kvh]
            scale = float(kn["attn_scale"]) / math.sqrt(dh)
            dots = K @ q
            scores = dots * scale
            allowed = torch.tensor([i == pos or not t["hidden"] for i, t in enumerate(tr.ctx)])
            window = m.effective_layer_window(li, kn)
            if window:
                pt = torch.tensor(tr.pos, dtype=torch.float32)
                allowed &= (pt >= pt[pos] - (int(window) - 1)) & (pt <= pt[pos])
                allowed[pos] = True
            weights = rows[head]
            again = torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1)
            v_norm = V.norm(dim=-1)
            mixed = weights @ V

            # ---- position: undo the rotation the captured query already carries
            rope_policy = str(sc.get("rope", "inherit"))
            use_rope = bool(kn["use_rope"]) if rope_policy == "inherit" else rope_policy == "on"
            rope = {"enabled": use_rope, "position": float(tr.pos[pos])}
            if use_rope:
                rk = dict(kn)
                for key in ("rope_theta", "rope_scale"):
                    if sc.get(key) is not None:
                        rk[key] = float(sc[key])
                inv, half = m.inv_freq(rk), dh // 2
                turns = float(tr.pos[pos]) / float(rk["rope_scale"]) * inv
                pairs = []
                for j in sorted({0, half // 4, half // 2, half - 1}):
                    a = float(turns[j])
                    x1, y1 = float(q[j]), float(q[j + half])
                    c, sn = math.cos(a), math.sin(a)
                    pairs.append({"pair": j, "angle": a, "per_token": float(inv[j] / rk["rope_scale"]),
                                  "before": [x1 * c + y1 * sn, -x1 * sn + y1 * c], "after": [x1, y1]})
                rope["pairs"], rope["n_pairs"] = pairs, half

            # ---- MLP
            act = tr.act[slot, pos] if getattr(tr, "act", None) is not None and tr.act.numel() else None
            mlp = {"kind": "other", "norm": norm2}
            if act is not None:
                Wg = m.W.get(m.layer_weight_key(li, "mlp.gate_proj") or "")
                Wu = m.W.get(m.layer_weight_key(li, "mlp.up_proj") or "")
                Wd = m.W.get(m.layer_weight_key(li, "mlp.down_proj") or "")
                gate = up = opened = None
                ff, fn_name = act.numel(), str(sc.get("activation", "inherit"))
                fn_name = str(kn["act_fn"]) if fn_name == "inherit" else fn_name
                if Wg is not None and Wu is not None and tuple(Wg.shape) == (ff, m.d) == tuple(Wu.shape):
                    from .model import ACTIVATIONS
                    gate, up = Wg @ x2, Wu @ x2
                    opened = ACTIVATIONS[fn_name](gate)
                peak = float(act.abs().max())
                idx = torch.topk(act.abs(), min(8, ff)).indices
                promoted = [None] * len(idx)
                if Wd is not None and tuple(Wd.shape) == (m.d, ff):
                    dirs = Wd[:, idx] * act[idx].sign()
                    if kn["final_norm"]:
                        dirs = dirs * m.norm_w[:, None]
                    promoted = [topk_tokens(self.tok, col, 3, probs=False) for col in (m.U @ dirs).T]
                n_bars = min(96, ff)
                mlp.update({
                    "kind": "gated" if gate is not None else "plain", "width": ff, "activation": fn_name,
                    "peak": peak, "busy": int((act.abs() >= 0.05 * peak).sum()),
                    "open": None if gate is None else int((gate > 0).sum()),
                    "bars": F.adaptive_max_pool1d(act.abs().reshape(1, 1, -1), n_bars).reshape(-1).tolist(),
                    "neurons": [{
                        "n": int(i), "act": float(act[i]),
                        "gate": None if gate is None else float(gate[i]),
                        "opened": None if opened is None else float(opened[i]),
                        "up": None if up is None else float(up[i]),
                        "promotes": [g["text"] for g in promoted[k]] if promoted[k] else [],
                    } for k, i in enumerate(idx.tolist())],
                    "matches": None if opened is None else bool(
                        (opened * up - act).abs().max() <= 1e-3 * max(1.0, peak)),
                })

            d_attn, d_mlp = mid - pre, post - mid
            return {
                "slot": slot, "layer": li, "n_slots": n_slots, "pos": pos, "head": head,
                "dims": {"d_model": m.d, "heads": H, "kv_heads": Hkv, "head_dim": dh},
                "norm1": norm1,
                "query": {
                    "q": q.tolist(), "q_norm": float(q.norm()), "scale": scale, "window": window,
                    "keys": [{
                        "i": i, "text": text(i), "position": float(tr.pos[i]), "allowed": bool(allowed[i]),
                        "dot": float(dots[i]), "score": float(scores[i]), "w": float(weights[i]),
                        "v_norm": float(v_norm[i]), "gives": float(weights[i] * v_norm[i]),
                    } for i in range(T)],
                    "best_key": K[int(weights.argmax())].tolist(), "best_value": V[int(weights.argmax())].tolist(),
                    "own_key": K[pos].tolist(), "own_value": V[pos].tolist(),
                    "mixed": mixed.tolist(), "mixed_norm": float(mixed.norm()),
                },
                "rope": rope,
                "heads": heads,
                "mlp": mlp,
                "stream": {
                    "pre": {"norm": float(pre.norm()), "strip": strip(pre).tolist(), "top": guesses(pre)},
                    "attn": {"norm": float(d_attn.norm()), "strip": strip(d_attn).tolist()},
                    "mid": {"norm": float(mid.norm()), "strip": strip(mid).tolist(), "top": guesses(mid)},
                    "mlp": {"norm": float(d_mlp.norm()), "strip": strip(d_mlp).tolist()},
                    "post": {"norm": float(post.norm()), "strip": strip(post).tolist(), "top": guesses(post)},
                    "sample": [[float(t[j]) for t in (pre, d_attn, mid, d_mlp, post)] for j in range(4)],
                },
                "checks": {
                    "attention": bool((again - weights).abs().max() <= 1e-3),
                    "mix": bool((mixed - z[head]).abs().max() <= 1e-3 * max(1.0, float(z[head].abs().max()))),
                    "heads_sum": heads_sum_ok,
                },
            }

    def flow_token(self, i: int):
        """One context token up close: its bytes, its embedding row and that row's nearest neighbours."""
        ctx = self.s.ctx
        if not ctx:
            return {"empty": True}
        i = int(i)
        if not 0 <= i < len(ctx):
            raise ValueError(f"token index must be between 0 and {len(ctx) - 1}")
        tid = int(ctx[i]["id"])
        E = self.m.E
        with torch.no_grad():
            row = E[tid].float()
            sims = (E.float() @ row) / (E.float().norm(dim=-1) * row.norm()).clamp_min(1e-12)
            sims[tid] = -2.0
            v, idx = torch.topk(sims, min(8, sims.numel() - 1))
        text = self.tok.text(tid)
        return {
            "i": i, "id": tid, "text": text, "bytes": list(text.encode("utf-8")),
            "norm": float(row.norm()), "sample": row[:8].tolist(), "dim": int(row.numel()), "vocab": int(E.shape[0]),
            "strip": F.adaptive_avg_pool1d(row.reshape(1, 1, -1), 48).reshape(-1).tolist(),
            "neighbors": [{"id": int(b), "text": self.tok.text(int(b)), "sim": float(a)}
                          for a, b in zip(v.tolist(), idx.tolist())],
        }

    # --------------------------------------------------------------- overview
    def norms(self):
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        token_uids = [int(t["uid"]) for t in tr.ctx]
        return {
            "order": tr.order,
            "resid": enc(tr.resid_post.norm(dim=-1)),  # [L, T]
            "resid_pre": enc(tr.resid_pre.norm(dim=-1)),
            "attn": enc(tr.attn_out.norm(dim=-1)),
            "mlp": enc(tr.mlp_out.norm(dim=-1)),
            "embed": tr.embed.norm(dim=-1).tolist(),
            "ms": tr.ms,
            "token_uids": token_uids,
            "scope": self.s.viewport_scope(self.m, plan=getattr(tr, "plan", None)),
            "labels": {
                "display": "derived",
                "values": "Derived in Python: L2 norm per execution slot and token of the captured float32 residual/attention/MLP tensors.",
                "height": "Browser display only: Skyline column height uses log scaling of each norm against the grid range; exact norms are listed in the linked table.",
            },
        }

    # ------------------------------------------------------------- logit lens
    def lens(self, start=None, end=None, k=3):
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        T = len(tr.ids)
        end = T if end is None else min(end, T)
        start = max(0, end - 40) if start is None else max(0, start)
        key = (id(tr), start, end, k)
        if key in self._lens_cache:
            return self._lens_cache[key]
        rows = []
        final_top = torch.tensor([tr.top_ids[i][0] for i in range(start, end)])
        with torch.no_grad():
            layers = [("embed", tr.embed[start:end])] + [(f"L{li}", tr.resid_post[s, start:end]) for s, li in enumerate(tr.order)]
            for name, h in layers:
                lp = torch.log_softmax(self.m.final_logits(h), -1)
                top = torch.topk(lp, k, -1)
                fp = lp.gather(1, final_top[:, None]).squeeze(1).exp()
                frank = (lp > lp.gather(1, final_top[:, None])).sum(-1)
                rows.append({
                    "layer": name,
                    "cells": [
                        {
                            "top": [{"id": int(i), "text": self.tok.text(int(i)), "p": float(math.exp(v))} for v, i in zip(top.values[j].tolist(), top.indices[j].tolist())],
                            "final_p": float(fp[j]), "final_rank": int(frank[j]),
                        }
                        for j in range(end - start)
                    ],
                })
        res = {"start": start, "end": end, "tokens": [self.tok.text(i) for i in tr.ids[start:end]], "rows": rows}
        self._lens_cache = {key: res}
        return res

    # -------------------------------------------------------------- attention
    def attention(self, slot: int, head: int | None):
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        P = tr.pattern[slot].float()  # [H, T, T]
        res = {"slot": slot, "layer": tr.order[slot], "T": P.shape[-1]}
        if head is None:
            res["heads"] = [enc(P[h], "u8") for h in range(P.shape[0])]
        else:
            res["pattern"] = enc(P[head])
            # per-head output size at each position (how much this head writes)
            Wo = self.m.lw(tr.order[slot], "self_attn.o_proj")
            dh = self.m.dh
            zo = tr.z[slot, :, head] @ Wo[:, head * dh:(head + 1) * dh].T
            res["out_norm"] = zo.norm(dim=-1).tolist()
        return res

    def head_stats(self):
        """Scores for every head from the current context: previous-token, first-token (sink), self, entropy, induction."""
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        P = tr.pattern.float()  # [L, H, T, T]
        L, H, T, _ = P.shape
        ids = tr.ids
        eps = 1e-12
        ent = -(P * (P + eps).log()).sum(-1).mean(-1) / math.log(2)
        first = P[..., :, 0].mean(-1)
        diag = torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)
        prev = torch.diagonal(P, offset=-1, dim1=-2, dim2=-1).mean(-1) if T > 1 else torch.zeros(L, H)
        # induction: from position i, attention to (j+1) where token j == token i and j < i
        pairs = []
        last_seen = {}
        for i, t in enumerate(ids):
            if t in last_seen and last_seen[t] + 1 < i:
                pairs.append((i, last_seen[t] + 1))
            last_seen[t] = i
        if pairs:
            qi = torch.tensor([a for a, _ in pairs])
            kj = torch.tensor([b for _, b in pairs])
            ind = P[..., qi, kj].mean(-1)
        else:
            ind = torch.zeros(L, H)
        return {
            "order": tr.order, "entropy": enc(ent), "first": enc(first), "self": enc(diag), "prev": enc(prev),
            "induction": enc(ind), "induction_pairs": len(pairs),
        }

    def induction_test(self, n=24, seed=0):
        """Random tokens repeated twice: induction heads light up on the second copy."""
        g = random.Random(seed)
        seq = [g.randrange(1000, 20000) for _ in range(n)]
        ids = [1] + seq + seq
        T = len(ids)
        cap = {"pattern": {}}
        hook = self.s.make_hook(range(T), list(range(T)), capture=cap)
        with torch.no_grad():
            out = self.m.forward(torch.tensor([ids]), torch.arange(T).float(), hook=hook, logits="all")
        P = torch.stack([cap["pattern"][s] for s in range(len(self.m.order()))]).float()
        qi = torch.arange(n + 1, 2 * n + 1)
        kj = qi - n + 1
        ind = P[..., qi[:-1], kj[:-1]].mean(-1)
        prev = torch.diagonal(P, offset=-1, dim1=-2, dim2=-1).mean(-1)
        logp = torch.log_softmax(out.logits[0], -1)
        tgt = torch.tensor(ids[1:])
        loss = -logp[:-1].gather(1, tgt[:, None]).squeeze(1)
        return {
            "order": self.m.order(), "induction": enc(ind), "prev": enc(prev),
            "loss_first": float(loss[: n].mean()), "loss_second": float(loss[n + 1:].mean()),
            "sequence": self.tok.decode(seq[:12]) + " …",
        }

    def qk_detail(self, slot: int, head: int, qpos: int):
        """How each RoPE frequency pair contributes to the attention score from qpos to every key."""
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        dh, H, Hkv = self.m.dh, self.m.H, self.m.Hkv
        kvh = head // (H // Hkv)
        q = tr.q[slot, qpos, head]  # [dh] post-RoPE
        K = tr.k[slot, : qpos + 1, kvh]  # [T, dh]
        half = dh // 2
        contrib = q[:half] * K[:, :half] + q[half:] * K[:, half:]  # [T, half]
        scale = self.m.knobs["attn_scale"] / math.sqrt(dh)
        inv = self.m.inv_freq()
        return {
            "contrib": enc(contrib * scale), "freqs": inv.tolist(),
            "wavelengths": (2 * math.pi / inv).tolist(), "q": q.tolist(), "kv_head": kvh,
            "v_norm": tr.v[slot, : qpos + 1, kvh].norm(dim=-1).tolist(),
        }

    # --------------------------------------------------------------- residual
    def dla(self, pos: int, target: int | None = None, alt: int | None = None):
        """Direct logit attribution: what each head / MLP / the embedding adds to one token's logit."""
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        m = self.m
        hfin = tr.h_final[pos]
        if target is None:
            target = tr.top_ids[pos][0]
        u = m.U[target].clone()
        if alt is not None:
            u = u - m.U[alt]
        if m.knobs["final_norm"]:
            rms = torch.sqrt(hfin.pow(2).mean() + m.knobs["rms_eps"])
            u = u * m.norm_w / rms
        u = u * m.knobs["unembed_scale"]
        dh = m.dh
        comps = [{"name": "embed", "kind": "embed", "layer": -1, "value": float(tr.embed[pos] @ u)}]
        heads = torch.zeros(len(tr.order), m.H)
        mlps = []
        for s, li in enumerate(tr.order):
            Wo = m.lw(li, "self_attn.o_proj")
            for h in range(m.H):
                c = tr.z[s, pos, h] @ Wo[:, h * dh:(h + 1) * dh].T
                heads[s, h] = float(c @ u)
            mv = float(tr.mlp_out[s, pos] @ u)
            mlps.append(mv)
            # anything an intervention added to the residual directly
        total = float(hfin @ u)
        accounted = comps[0]["value"] + float(heads.sum()) + sum(mlps)
        return {
            "pos": pos, "target": self.tok.info(target), "alt": self.tok.info(alt) if alt is not None else None,
            "order": tr.order, "heads": enc(heads), "mlps": mlps, "embed": comps[0]["value"],
            "total": total, "other": total - accounted,
        }

    def pca3d(self, normalize=True, skip_first=True, kind="resid"):
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        X = torch.cat([tr.embed[None], tr.resid_post], 0)  # [L+1, T, d]
        Lp1, T, d = X.shape
        flat = X.reshape(-1, d)
        if normalize:
            flat = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mask = torch.ones(Lp1, T, dtype=torch.bool)
        if skip_first and T > 1:
            mask[:, 0] = False
        fit = flat[mask.reshape(-1)]
        mean = fit.mean(0)
        U_, S_, V_ = torch.pca_lowrank(fit - mean, q=3, center=False)
        coords = (flat - mean) @ V_[:, :3]
        var = (S_[:3] ** 2) / ((fit - mean) ** 2).sum()
        return {
            "coords": enc(coords.reshape(Lp1, T, 3)),
            "explained": var.tolist(),
            "tokens": [self.tok.text(i) for i in tr.ids],
            "order": tr.order,
            "token_uids": [int(t["uid"]) for t in tr.ctx],
            "scope": self.s.viewport_scope(self.m, plan=getattr(tr, "plan", None)),
            "labels": {
                "display": "derived",
                "coords": "Derived in Python: 3-axis PCA projection (torch.pca_lowrank q=3) of embedding + residual vectors; 3 of d_model dimensions are shown and the axes are arbitrary.",
                "sample": f"PCA fitted on {int(mask.sum())} of {Lp1 * T} token vectors"
                + (" (first token excluded from the fit)" if skip_first and T > 1 else "")
                + (" after unit-length normalization" if normalize else " without normalization")
                + ".",
            },
        }

    # ----------------------------------------------------------------- neurons
    def neurons_top(self, slot: int, pos: int, k=24):
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        a = tr.act[slot, pos]
        idx = torch.topk(a.abs(), k).indices
        heat = tr.act[slot][:, idx]  # [T, k]
        return {
            "layer": tr.order[slot], "neurons": idx.tolist(), "values": a[idx].tolist(),
            "heat": enc(heat), "layer_heat": enc(tr.act[:, pos].abs().topk(64, -1).values),
            "sparsity": float((a.abs() < 0.05 * a.abs().max()).float().mean()),
        }

    def neuron(self, layer: int, n: int):
        tr = self.s.ensure_trace()
        m = self.m
        w_out = m.lw(layer, "mlp.down_proj")[:, n]
        direction = w_out * m.norm_w if m.knobs["final_norm"] else w_out
        eff = m.U @ direction
        up = topk_tokens(self.tok, eff, 12, probs=False)
        down = topk_tokens(self.tok, -eff, 12, probs=False)
        for r in down:
            r["p"] = -r["p"]
        w_gate = m.lw(layer, "mlp.gate_proj")[n] * m.lw(layer, "post_attention_layernorm")
        trig = m.E @ w_gate
        acts = None
        if tr is not None:
            slots = [s for s, li in enumerate(tr.order) if li == layer]
            if slots:
                acts = tr.act[slots[0], :, n].tolist()
        return {
            "layer": layer, "neuron": n, "promotes": up, "suppresses": down,
            "triggers": topk_tokens(self.tok, trig, 12, probs=False),
            "acts": acts, "tokens": [self.tok.text(i) for i in tr.ids] if tr else [],
            "w_out_norm": float(w_out.norm()), "w_in_norm": float(m.lw(layer, "mlp.up_proj")[n].norm()),
        }

    # -------------------------------------------------------------- embeddings
    def _emb_pca(self):
        key = self.m.version
        if self._emb_cache and self._emb_cache[0] == key:
            return self._emb_cache[1]
        E = self.m.E
        mean = E.mean(0)
        _, _, V = torch.pca_lowrank(E - mean, q=3, center=False)
        coords = (E - mean) @ V[:, :3]
        self._emb_cache = (key, (mean, V[:, :3], coords))
        return self._emb_cache[1]

    def embeddings3d(self, n=2500):
        mean, V, coords = self._emb_pca()
        tr = self.s.ensure_trace()
        vocab = int(getattr(self.m, "V", 100 + n))
        end = min(vocab, 100 + n)
        ids = list(range(100, end)) if end > 100 else []
        ctx_ids = sorted(set(tr.ids)) if tr else []
        all_ids = sorted(set(ids) | set(ctx_ids))
        sel = coords[all_ids]
        sample_note = (
            f"Bounded sample: token IDs 100..{ids[-1]} plus {len(ctx_ids)} context token ID(s); {len(all_ids)} points returned."
            if ids
            else f"Bounded sample: no base token IDs in [100, {end}) exist in this vocabulary; {len(ctx_ids)} context token ID(s) only; {len(all_ids)} points returned."
        )
        return {
            "ids": all_ids,
            "texts": [self.tok.text(i) for i in all_ids],
            "coords": enc(sel),
            "context": ctx_ids,
            "norms": enc(self.m.E[all_ids].norm(dim=-1)),
            "scope": self.s.viewport_scope(self.m),
            "labels": {
                "display": "derived",
                "coords": "Derived in Python: 3-axis PCA projection of embedding rows (mean-centered before projection); only 3 of d_model dimensions are shown and axes are arbitrary.",
                "sample": sample_note,
            },
        }

    def parse_expr(self, expr: str):
        """'king - man + woman' -> vector. Terms are words (first token) or #ids."""
        import re
        terms = re.findall(r"([+-]?)\s*([^+-]+)", expr)
        vec = torch.zeros(self.m.d)
        used = []
        for sign, term in terms:
            term = term.strip()
            if not term:
                continue
            if term.startswith("#") and term[1:].isdigit():
                tid = int(term[1:])
            else:
                ids = self.tok.encode(" " + term) or self.tok.encode(term)
                tid = ids[0]
            sgn = -1.0 if sign == "-" else 1.0
            vec += sgn * self.m.E[tid]
            used.append({"sign": "-" if sgn < 0 else "+", **self.tok.info(tid)})
        return vec, used

    def neighbors(self, expr: str, k=20):
        vec, used = self.parse_expr(expr)
        E = self.m.E
        sims = F.cosine_similarity(E, vec[None], dim=-1)
        top = torch.topk(sims, k + len(used))
        excl = {u["id"] for u in used} if len(used) > 1 else set()
        res = [{"id": int(i), "text": self.tok.text(int(i)), "sim": float(s)} for s, i in zip(top.values.tolist(), top.indices.tolist()) if int(i) not in excl][:k]
        mean, V, _ = self._emb_pca()
        return {"terms": used, "neighbors": res, "point": ((vec - mean) @ V).tolist(), "norm": float(vec.norm())}

    # ------------------------------------------------------------ attribution
    def attribution(self, target: int | None = None, method="grad", max_tokens=96):
        s = self.s
        T = len(s.ctx)
        if T < 2:
            return None
        ids = torch.tensor([[t["id"] for t in s.ctx]])
        pos = torch.tensor([s.eff_pos(i) for i in range(T)])
        kvis = torch.tensor([not t["hidden"] for t in s.ctx])
        with torch.no_grad():
            base = self.m.forward(ids, pos, key_visible=kvis, hook=s.make_hook(range(T), list(range(T))))
        lp = torch.log_softmax(base.logits[0], -1)
        if target is None:
            target = int(lp.argmax())
        base_lp = float(lp[target])
        if method == "grad":
            with torch.enable_grad():
                out = self.m.forward(ids, pos, key_visible=kvis, hook=s.make_hook(range(T), list(range(T))), grad_embeds=True)
                l = torch.log_softmax(out.logits[0], -1)[target]
                l.backward()
            g = out.embed_leaf.grad[0]
            e = out.embed_leaf.detach()[0]
            scores = (g * e).sum(-1)
            return {"method": "grad", "target": self.tok.info(target), "logprob": base_lp, "scores": scores.tolist(), "grad_norm": g.norm(dim=-1).tolist()}
        # occlusion: hide each token and measure the change
        idx = list(range(max(0, T - max_tokens), T - 1))
        deltas = [0.0] * T
        chunk = 12
        with torch.no_grad():
            for c in range(0, len(idx), chunk):
                part = idx[c:c + chunk]
                B = len(part)
                kv = kvis[None].repeat(B, 1).clone()
                for b, i in enumerate(part):
                    kv[b, i] = False
                out = self.m.forward(ids.repeat(B, 1), pos, key_visible=kv, hook=s.make_hook(range(T), list(range(T))))
                l = torch.log_softmax(out.logits, -1)[:, target]
                for b, i in enumerate(part):
                    deltas[i] = base_lp - float(l[b])
        return {"method": "occlusion", "target": self.tok.info(target), "logprob": base_lp, "scores": deltas}

    # ---------------------------------------------------------------- patching
    def patching(self, clean: str, corrupt: str, answer: str, wrong: str, what="resid"):
        s, m = self.s, self.m
        ci, xi = self.tok.encode(clean), self.tok.encode(corrupt)
        if len(ci) != len(xi):
            return {"error": f"Clean and corrupted prompts must have the same number of tokens ({len(ci)} vs {len(xi)})."}
        a = (self.tok.encode(" " + answer.strip()) or self.tok.encode(answer))[0]
        w = (self.tok.encode(" " + wrong.strip()) or self.tok.encode(wrong))[0]
        T = len(ci)
        pos = torch.arange(T).float()
        order = m.order()
        nL = len(order)

        def run(ids, capture=None, extra=None, start=0, h0=None, B=1):
            # patching runs on the model without hook interventions (weights and knobs still apply)
            hook = s.make_hook(range(T), list(range(T)), capture=capture, extra=extra, ivs=[])
            out = m.forward(torch.tensor([ids]).repeat(B, 1), pos, hook=hook, start=start, h0=h0)
            return out.logits[:, a] - out.logits[:, w]

        with torch.no_grad():
            cc = {"resid_pre": {}, "z": {}}
            xc = {"resid_pre": {}, "z": {}}
            ld_clean = float(run(ci, cc)[0])
            ld_corr = float(run(xi, xc)[0])
            denom = ld_clean - ld_corr if abs(ld_clean - ld_corr) > 1e-6 else 1e-6
            if what == "resid":
                grid = torch.zeros(nL, T)
                for sl in range(nL):
                    h0 = xc["resid_pre"][sl][None].repeat(T, 1, 1).clone()
                    for p in range(T):
                        h0[p, p] = cc["resid_pre"][sl][p]
                    ld = run(xi, start=sl, h0=h0, B=T)
                    grid[sl] = (ld - ld_corr) / denom
            else:
                grid = torch.zeros(nL, m.H)
                for sl in range(nL):
                    clean_z = cc["z"][sl]

                    def extra(name, li, x, slot, sl=sl, clean_z=clean_z):
                        if name == "z" and slot == sl:
                            x = x.clone()
                            for h in range(m.H):
                                x[h, :, h] = clean_z[:, h]
                        return x

                    h0 = xc["resid_pre"][sl][None].repeat(m.H, 1, 1)
                    ld = run(xi, extra=extra, start=sl, h0=h0, B=m.H)
                    grid[sl] = (ld - ld_corr) / denom
        return {
            "what": what, "grid": enc(grid), "order": order, "tokens": [self.tok.text(i) for i in ci],
            "corrupt_tokens": [self.tok.text(i) for i in xi], "ld_clean": ld_clean, "ld_corrupt": ld_corr,
            "answer": self.tok.info(a), "wrong": self.tok.info(w),
        }

    # ------------------------------------------------------------ comparisons
    def _variant(self, exclude: list[str]):
        m = self.m
        weights = None
        knobs = None
        ivs = None
        if "weights" in exclude and m.modified:
            weights = dict(m.W)
            for n in m.modified:
                weights[n] = m.original[n].float()
        if "knobs" in exclude:
            knobs = dict(m.default_knobs)
        if "interventions" in exclude:
            ivs = []
        return weights, knobs, ivs

    def _with_knobs(self, knobs, fn):
        if knobs is None:
            return fn()
        saved = self.m.knobs
        self.m.knobs = knobs
        try:
            return fn()
        finally:
            self.m.knobs = saved

    def local_generate(self, n=20, exclude=(), sampler_cfg=None, seed=0, base_ids=None):
        """Generate without touching the session cache or context."""
        s, m = self.s, self.m
        weights, knobs, ivs = self._variant(list(exclude))
        ids = list(base_ids) if base_ids is not None else [t["id"] for t in s.ctx]
        sampler = Sampler(self.tok)
        sampler.cfg = dict(sampler_cfg or {**s.sampler.cfg, "mode": "greedy"})
        sampler.cfg["seed"] = seed
        sampler.reseed()
        bias = s.logit_bias() if "interventions" not in exclude else {}

        def go():
            pk = pv = None
            pending = ids[:]
            start = 0
            out_ids = []
            stop = {self.tok.eos_id, 0}
            for _ in range(n):
                T = len(pending)
                hook = s.make_hook(range(start, start + T), list(range(start + T)), ivs=ivs)
                o = m.forward(torch.tensor([pending]), torch.arange(start, start + T).float(), past_k=pk, past_v=pv, hook=hook, weights=weights)
                ks = [k[0].permute(1, 0, 2) for k in o.new_k]
                vs = [v[0].permute(1, 0, 2) for v in o.new_v]
                pk = ks if pk is None else [torch.cat([a, b], 1) for a, b in zip(pk, ks)]
                pv = vs if pv is None else [torch.cat([a, b], 1) for a, b in zip(pv, vs)]
                start += T
                tid, _ = sampler.process(o.logits[0], ids + out_ids, bias)
                out_ids.append(tid)
                pending = [tid]
                if tid in stop:
                    break
            return out_ids

        with torch.no_grad():
            out_ids = self._with_knobs(knobs, go)
        return {"ids": out_ids, "text": self.tok.decode(out_ids)}

    def compare(self, exclude: list[str], n_gen=24):
        s, m = self.s, self.m
        T = len(s.ctx)
        ids = torch.tensor([[t["id"] for t in s.ctx]])
        pos = torch.tensor([s.eff_pos(i) for i in range(T)])
        kvis = torch.tensor([not t["hidden"] for t in s.ctx])
        weights, knobs, ivs = self._variant(exclude)
        with torch.no_grad():
            a = m.forward(ids, pos, key_visible=kvis, hook=s.make_hook(range(T), list(range(T))))
            b = self._with_knobs(knobs, lambda: m.forward(ids, pos, key_visible=kvis, hook=s.make_hook(range(T), list(range(T)), ivs=ivs), weights=weights))
        pa, pb = torch.softmax(a.logits[0], -1), torch.softmax(b.logits[0], -1)
        kl = float((pa * (pa.clamp_min(1e-12).log() - pb.clamp_min(1e-12).log())).sum())
        diff = pa - pb
        movers = torch.topk(diff.abs(), 12).indices
        ga = self.local_generate(n_gen, exclude=())
        gb = self.local_generate(n_gen, exclude=exclude)
        return {
            "with": topk_tokens(self.tok, a.logits[0], 12), "without": topk_tokens(self.tok, b.logits[0], 12),
            "kl": kl, "movers": [{"id": int(i), "text": self.tok.text(int(i)), "with": float(pa[i]), "without": float(pb[i])} for i in movers],
            "gen_with": ga["text"], "gen_without": gb["text"], "exclude": exclude,
        }

    def samples(self, n=6, length=24):
        n = int(n)
        length = int(length)
        try:
            raw = {
                "mode": "sample", "width": n, "max_new_tokens": length, "seed": 1000,
                "length_penalty": 0.0, "diversity": 0.0, "stop_on_eos": True, "stop_strings": [],
                "max_nodes": max(400, min(2000, n * length + 2)),
            }
            eng, payload = SearchMod.run_search(self.s, raw, preserve_sampler_mode=True)
            out = []
            for b in range(n):
                cands = [node for node in eng._nodes.values() if node.branch_index == b]
                if not cands:
                    out.append("")
                    continue
                leaf = max(cands, key=lambda node: (int(node.depth), int(node.seq)))
                out.append(SearchMod._decode_ids(self.tok, leaf.continuation_ids))
            return {"samples": out, "search": payload}
        except Exception:
            # Preserve v1 fallback for out-of-bound legacy requests.
            out = []
            for k in range(n):
                r = self.local_generate(length, sampler_cfg=dict(self.s.sampler.cfg), seed=1000 + k)
                out.append(r["text"])
            return {"samples": out}

    def beam(self, beams=3, depth=8):
        s, m = self.s, self.m
        ids = [t["id"] for t in s.ctx]
        T = len(ids)
        with torch.no_grad():
            o = m.forward(torch.tensor([ids]), torch.arange(T).float(), hook=s.make_hook(range(T), list(range(T))))
        pk = [k[0].permute(1, 0, 2) for k in o.new_k]
        pv = [v[0].permute(1, 0, 2) for v in o.new_v]
        lp = torch.log_softmax(o.logits[0], -1)
        live = [{"toks": [], "score": 0.0, "pk": pk, "pv": pv, "lp": lp, "node": None}]
        nodes = [{"id": 0, "parent": None, "text": "", "score": 0.0, "kept": True, "depth": 0}]
        for d in range(depth):
            cands = []
            for b in live:
                v, i = torch.topk(b["lp"], beams)
                for lv, ti in zip(v.tolist(), i.tolist()):
                    cands.append((b["score"] + lv, b, ti, lv))
            cands.sort(key=lambda c: -c[0])
            new_live = []
            for ci, c in enumerate(cands[: beams * 2]):
                nid = len(nodes)
                keep = ci < beams
                nodes.append({"id": nid, "parent": c[1]["node"] or 0, "text": self.tok.text(c[2]), "score": c[0], "lp": c[3], "kept": keep, "depth": d + 1})
                if keep:
                    b = c[1]
                    pos = T + len(b["toks"])
                    with torch.no_grad():
                        o = m.forward(torch.tensor([[c[2]]]), torch.tensor([float(pos)]), past_k=b["pk"], past_v=b["pv"], hook=s.make_hook([pos], list(range(pos + 1))))
                    nk = [torch.cat([a, k[0].permute(1, 0, 2)], 1) for a, k in zip(b["pk"], o.new_k)]
                    nv = [torch.cat([a, v[0].permute(1, 0, 2)], 1) for a, v in zip(b["pv"], o.new_v)]
                    new_live.append({"toks": b["toks"] + [c[2]], "score": c[0], "pk": nk, "pv": nv, "lp": torch.log_softmax(o.logits[0], -1), "node": nid})
            live = new_live
        final = [{"text": self.tok.decode(b["toks"]), "score": b["score"]} for b in live]
        search = None
        try:
            raw = {
                "mode": "beam", "width": int(beams), "max_new_tokens": int(depth), "seed": 0,
                "length_penalty": 0.0, "diversity": 0.0, "stop_on_eos": True, "stop_strings": [],
                "max_nodes": max(400, min(2000, max(32, int(beams) * int(depth) * 12))),
            }
            _eng, payload = SearchMod.run_search(s, raw, preserve_sampler_mode=True)
            search = payload
        except Exception:
            search = None
        return {"nodes": nodes, "final": final, "search": search}

    # ---------------------------------------------------------------- vectors
    def make_vector(self, spec: dict):
        s, m = self.s, self.m
        kind = spec.get("kind", "contrast")
        name = spec.get("name") or f"v{len(s.vectors) + 1}"
        layer = int(spec.get("layer", 10))
        hook_name = spec.get("hook", "resid_pre")
        if kind == "contrast":
            def mean_act(texts):
                acc = []
                for t in texts:
                    ids = self.tok.encode(t)
                    if not ids:
                        continue
                    T = len(ids)
                    cap = {hook_name: {}}
                    order = m.order()
                    hook = s.make_hook(range(T), list(range(T)), capture=cap, ivs=[])
                    with torch.no_grad():
                        m.forward(torch.tensor([ids]), torch.arange(T).float(), hook=hook, logits="none")
                    sl = order.index(layer) if layer in order else 0
                    a = cap[hook_name][sl]
                    acc.append(a[-1] if spec.get("reduce", "mean") == "last" else a.mean(0))
                return torch.stack(acc).mean(0)

            vec = mean_act(spec["positive"]) - mean_act(spec["negative"])
            meta = {"source": "contrast", "positive": spec["positive"], "negative": spec["negative"], "layer": layer, "hook": hook_name}
        elif kind == "token":
            tid = (self.tok.encode(" " + spec["text"].strip()) or self.tok.encode(spec["text"]))[0]
            vec = m.E[tid].clone()
            meta = {"source": f"embedding of {self.tok.text(tid)!r}"}
        elif kind == "neuron":
            vec = m.lw(int(spec["layer"]), "mlp.down_proj")[:, int(spec["neuron"])].clone()
            meta = {"source": f"output weights of neuron L{spec['layer']}.{spec['neuron']}"}
        elif kind == "expr":
            vec, used = self.parse_expr(spec["expr"])
            meta = {"source": f"embedding expression {spec['expr']}"}
        elif kind == "trace":
            tr = s.ensure_trace()
            sl = m.order().index(layer)
            vec = tr.resid_pre[sl, int(spec["pos"])].clone()
            meta = {"source": f"residual at L{layer}, position {spec['pos']}"}
        else:
            g = torch.Generator().manual_seed(int(spec.get("seed", 0)))
            vec = torch.randn(m.d, generator=g)
            meta = {"source": "random"}
        if spec.get("unit"):
            vec = vec / vec.norm().clamp_min(1e-6)
        meta["norm"] = float(vec.norm())
        s.vectors[name] = {"vec": vec, **meta}
        return {"name": name, **meta}

    # ------------------------------------------------------------------- cache
    def cache_view(self):
        s = self.s
        c = s.cache
        cache_labels = {
            "display": "derived",
            "values": "Derived in Python: L2 norms of the stored K and V vectors per [layer slot, KV head, cache slot]; slot flags come from the authoritative cache metadata.",
            "display_scale": "Browser display only: voxel size and colour scale each norm relative to the maximum in the displayed grid; exact norms are listed in the linked table.",
        }
        if not len(c):
            return {
                "slots": [], "k_norm": None, "v_norm": None,
                "scope": s.viewport_scope(self.m), "labels": cache_labels,
            }
        kn = torch.stack([k.norm(dim=-1) for k in c.K])  # [L, Hkv, S]
        vn = torch.stack([v.norm(dim=-1) for v in c.V])
        raw_plan = s.m.graph_plan()
        if len(raw_plan) == len(c.K):
            plan_used = raw_plan
        else:
            order = s.m.order()
            plan_used = [
                {"slot": i, "slot_id": f"v1-slot-{i}", "source": int(order[i]) if i < len(order) else i, "occurrence": 0}
                for i in range(len(c.K))
            ]
        uid_to_idx = {t["uid"]: i for i, t in enumerate(s.ctx)}
        hidden = {t["uid"] for t in s.ctx if t["hidden"]}
        slots = []
        for i, mt in enumerate(c.meta):
            slots.append({
                "slot": i, "id": mt["id"], "uid": int(mt["uid"]), "text": self.tok.text(mt["id"]),
                "pos": mt["pos"], "ctx": None if mt.get("ghost") else uid_to_idx.get(mt["uid"]),
                "ghost": bool(mt.get("ghost")), "stale": bool(mt.get("stale")), "disabled": bool(mt.get("disabled")),
                "edited": bool(mt.get("edited")), "hidden": mt["uid"] in hidden,
            })
        return {
            "slots": slots, "k_norm": enc(kn), "v_norm": enc(vn), "order": s.m.order(), "bytes": c.nbytes(),
            "hits": c.hits, "misses": c.misses,
            "scope": s.viewport_scope(self.m, plan=plan_used), "labels": cache_labels,
        }

    def cache_cell(self, slot: int, layer_slot: int, head: int):
        c = self.s.cache
        if not (0 <= slot < len(c)) or not (0 <= layer_slot < len(c.K)):
            return {"error": "no such cache slot (the cache may have been cleared)"}
        k = c.K[layer_slot][head, slot]
        v = c.V[layer_slot][head, slot]
        res = {"k": k.tolist(), "v": v.tolist()}
        tr = self.s.ensure_trace()
        mt = c.meta[slot]
        if tr is not None and not mt.get("ghost"):
            idx = next((i for i, t in enumerate(tr.ctx) if t["uid"] == mt["uid"]), None)
            if idx is not None:
                fk, fv = tr.k[layer_slot, idx, head], tr.v[layer_slot, idx, head]
                res["fresh_k"] = fk.tolist()
                res["fresh_v"] = fv.tolist()
                res["k_err"] = float((fk - k).norm() / fk.norm().clamp_min(1e-6))
                res["v_err"] = float((fv - v).norm() / fv.norm().clamp_min(1e-6))
        return res

    def cache_diff(self):
        """Relative difference between the cache and a fresh recomputation of the same context."""
        s = self.s
        tr = s.ensure_trace()
        c = s.cache
        if tr is None or not len(c):
            return None
        L = len(c.K)
        grid = torch.full((L, len(c.meta)), float("nan"))
        uid_to_idx = {t["uid"]: i for i, t in enumerate(tr.ctx)}
        for j, mt in enumerate(c.meta):
            if mt.get("ghost") or mt["uid"] not in uid_to_idx:
                continue
            i = uid_to_idx[mt["uid"]]
            for l in range(min(L, tr.k.shape[0])):
                fk = tr.k[l, i]  # [Hkv, dh]
                ck = c.K[l][:, j]
                fv = tr.v[l, i]
                cv = c.V[l][:, j]
                err = ((fk - ck).norm() + (fv - cv).norm()) / (fk.norm() + fv.norm()).clamp_min(1e-6)
                grid[l, j] = float(err)
        return {"grid": enc(torch.nan_to_num(grid, nan=-1.0)), "max": float(torch.nan_to_num(grid, nan=0).max())}

    def cache_edit(self, op: dict):
        s = self.s
        c = s.cache
        kind = op["op"]
        slots_before = len(c.meta)
        bytes_before = int(c.nbytes())
        version_before = int(c.version)
        log_before = int(getattr(c, "log_seq", 0) or 0)
        slots = [int(x) for x in op.get("slots", []) if 0 <= int(x) < len(c)]
        if kind == "evict":
            c.remove(slots)
        elif kind in ("disable", "enable"):
            for j in slots:
                c.meta[j]["disabled"] = kind == "disable"
        elif kind == "clear":
            s.reset_cache(reason="clear")
        elif kind in ("scale", "zero", "noise"):
            layers = op.get("layers", "all")
            layers = range(len(c.K)) if layers == "all" else [int(x) for x in layers]
            heads = op.get("heads", "all")
            heads = list(range(c.Hkv)) if heads == "all" else [int(h) for h in heads]
            which = op.get("which", "both")
            g = torch.Generator().manual_seed(int(op.get("seed", 0)))
            for l in layers:
                for arr_name in (["K", "V"] if which == "both" else [which]):
                    arr = getattr(c, arr_name)[l]
                    for j in slots:
                        for h in heads:
                            if kind == "scale":
                                arr[h, j] *= float(op.get("factor", 1.0))
                            elif kind == "zero":
                                arr[h, j] = 0
                            else:
                                arr[h, j] += torch.randn(arr.shape[-1], generator=g) * float(op.get("std", 0.5)) * arr[h, j].norm() / math.sqrt(arr.shape[-1])
            for j in slots:
                c.meta[j]["edited"] = True
        elif kind == "copy":
            src, dst = int(op["src"]), int(op["dst"])
            for l in range(len(c.K)):
                c.K[l][:, dst] = c.K[l][:, src]
                c.V[l][:, dst] = c.V[l][:, src]
            c.meta[dst]["edited"] = True
        elif kind == "implant":
            # compute a separate text's K/V and add them as ghost memories the model can attend to
            ids = s.tok.encode(op["text"])
            T = len(ids)
            start = float(op.get("pos_start", 0))
            pos = torch.arange(T).float() + start
            with torch.no_grad():
                o = s.m.forward(torch.tensor([ids]), pos, hook=s.make_hook(range(T), list(range(T))), logits="none")
            metas = [{"uid": -next(s.uids), "id": t, "pos": float(pos[i]), "ghost": True, "implanted": True} for i, t in enumerate(ids)]
            c.append(o.new_k, o.new_v, metas)
        elif kind == "rebuild":
            s.reset_cache()
            s.process_pending()
            s.cache.record(
                "rebuild", reason="legacy_v1_cache_edit", slots_before=slots_before, slots_after=len(s.cache.meta),
                bytes_before=bytes_before, bytes_after=int(s.cache.nbytes()), version_before=version_before,
                version_after=int(s.cache.version), revision=int(s.revision),
            )
        if s.cache is c:
            c.version += 1
            if int(getattr(c, "log_seq", 0) or 0) == log_before:
                ev_op = {"disable": "mask", "enable": "unmask", "zero": "scale"}.get(kind, kind)
                summary = {k: v for k, v in op.items() if k not in ("text",)}
                if kind == "implant":
                    summary["text_preview"] = str(op.get("text", ""))[:80]
                c.record(
                    ev_op, reason="legacy_v1_cache_edit", detail=summary, slots=slots,
                    slots_before=slots_before, slots_after=len(c.meta), bytes_before=bytes_before,
                    bytes_after=int(c.nbytes()), version_before=version_before,
                    version_after=int(c.version), revision=int(s.revision),
                )
        s.trace_dirty = True
        return self.cache_view()
