"""Read-outs and experiments built on top of a session trace."""
from __future__ import annotations

import base64
import math
import random
import time

import torch
import torch.nn.functional as F

from .sampler import Sampler, SamplerContinuation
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



def _layer_w(m, li: int, part: str):
    try:
        return m.lw(li, part)
    except KeyError:
        return None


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

        def in_48(rows):
            if rows.shape[-1] % 48 == 0:
                return rows.reshape(T, 48, -1).mean(-1)
            return F.adaptive_avg_pool1d(rows.unsqueeze(1), 48).squeeze(1)

        strips = in_48(emb)
        # Models with a learned place table add it before the first layer; what enters that layer is the real start.
        learned = bool(tr.order) and not getattr(self.m, "supports_rope", True)
        start = tr.resid_pre[0] if learned else tr.embed
        emb_norms = emb.norm(dim=-1).tolist()

        # Logit lens at the last position only (single batched matmul over embed + all layers)
        with torch.no_grad():
            if len(tr.order) > 0:
                H = torch.cat([start[pos:pos + 1], tr.resid_post[:, pos]], dim=0)
            else:
                H = start[pos:pos + 1]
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
            moe_layers = getattr(self.m, "moe_layers", set())
            if acts is not None and acts.numel():
                a = acts[:len(tr.order), pos].float().abs()
                counts = (a >= 0.05 * a.max(-1, keepdim=True).values).sum(-1).tolist()
                busy = [None if li in moe_layers else c for li, c in zip(tr.order, counts)]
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
        fresh = self._fresh_run(tr, logits)
        hist = [t["id"] for t in s.ctx]
        # Run on the sampler's private copy so even tiny chances outside the top list are exact.
        preview = SamplerContinuation(s.sampler, logits, hist, s.logit_bias())
        while not preview.done:
            preview.step_stage()
        rec = preview.draw()["record"]
        rec["processed"] = n

        lf = logits.detach().float()
        k200 = min(200, lf.numel())
        lv, li_idx = torch.topk(lf, k200)
        logit_ids = li_idx.tolist()
        p_all = torch.softmax(lf, -1)
        tail_mass = max(0.0, float(1.0 - p_all[li_idx].sum()))
        tail_count = int(lf.numel() - k200)
        tail_bins: list[list[float | int]] = []
        if tail_count > 0:
            tail_mask = torch.ones(lf.numel(), dtype=torch.bool, device=lf.device)
            tail_mask[li_idx] = False
            tv_tail = lf[tail_mask]
            tv_tail = tv_tail[torch.isfinite(tv_tail)]
            if tv_tail.numel() > 0:
                t_lo = float(tv_tail.min())
                t_hi = float(tv_tail.max())
                if t_hi - t_lo <= 1e-6:
                    tail_bins = [[round(t_hi, 4), int(tv_tail.numel())]]
                else:
                    n_bins = 64
                    scaled = ((tv_tail - t_lo) / (t_hi - t_lo) * (n_bins - 1)).clamp(0, n_bins - 1).to(torch.long)
                    counts = torch.bincount(scaled, minlength=n_bins)
                    sums = torch.zeros(n_bins, dtype=torch.float64, device=lf.device)
                    sums.scatter_add_(0, scaled, tv_tail.double())
                    # Highest-logit bins first so top-k / top-p / min-p walk the tail in score order.
                    for b in range(n_bins - 1, -1, -1):
                        c = int(counts[b].item())
                        if c > 0:
                            tail_bins.append([round(float(sums[b].item() / c), 4), c])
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
                # Byte by byte, so a character cut into several tokens can be put together again.
                "piece": self.tok.piece(t["id"]),
                "special": self.tok.piece(t["id"]) in self.tok.special,
                "hidden": bool(t["hidden"]),
            }
            for i, t in enumerate(s.ctx)
        ]
        eos = int(self.tok.eos_id)
        stop_ids = [i for i in dict.fromkeys([eos, 0]) if 0 <= i < lf.numel()]
        stops = [{"id": i, "text": self.tok.text(i), "p": float(p_all[i]),
                  "logit": float(lf[i]), "rank": int((lf > lf[i]).sum()) + 1} for i in stop_ids]
        stop_after = (float(rec["chosen_id"] in stop_ids) if preview.mode == "greedy"
                      else float(preview.final_distribution()[stop_ids].sum()))
        last = s.ctx[-1]
        ignored = s.sampler.cfg.get("ignore_eos")
        return {
            "pos": pos,
            "end": next((e for e in stops if e["id"] == eos), None),
            "stops": stops,
            "stop_after": 0.0 if ignored else stop_after,
            "finished": not ignored and last["src"] == "gen" and last["id"] in stop_ids,
            "run_end": s.last_run_end(),
            "cache_warning": self._cache_warning(),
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
            "embeddings": {"strips": enc(strips, "f32"), "norms": emb_norms,
                           "placed": enc(in_48(start.float()), "f32") if learned else None},
            "layers": layers,
            "looks": looks,
            "fresh": fresh,
            "logits": {
                "ids": logit_ids,
                "values": lv.tolist(),
                "texts": [self.tok.text(i) for i in logit_ids],
                "tail_mass": tail_mass,
                "tail_count": tail_count,
                "tail_bins": tail_bins,
            },
            "top": top20,
            "sampler": rec,
            "ms": (time.perf_counter() - t0) * 1000,
        }

    def _cache_warning(self):
        s = self.s
        for slot in self.m.graph_plan():
            mask = slot.get("mask", "inherit")
            if not (self.m.knobs["causal"] if mask == "inherit" else mask == "causal"):
                return "ahead"
        if any(t["hidden"] for t in s.ctx):
            return "hidden"
        if s.evicted_tokens:
            return "evicted"
        if any(mt.get(k) for mt in s.cache.meta for k in ("stale", "ghost", "edited", "disabled")):
            return "edited"
        return None

    def _fresh_run(self, tr, logits):
        """None when the layers shown lead to the answer shown.

        The layers always come from a fresh run over the whole text. An answer that used old or changed
        cache entries is another run. This says how many of them there are, and what the fresh run answers.
        """
        s, own = self.s, getattr(tr, "last_logits", None)
        if own is None or not s.ctx:
            return None
        a, b = logits.detach().float().reshape(-1), own.detach().float().reshape(-1)
        ok = torch.isfinite(a) & torch.isfinite(b)
        if not bool(ok.any()) or float((a - b)[ok].abs().max()) <= 0.02:
            return None
        meta = s.cache.meta
        p, shown = torch.softmax(b, -1), int(a.argmax())
        best = int(p.argmax())
        return {
            **{k: sum(1 for mt in meta if mt.get(k)) for k in ("stale", "ghost", "edited", "disabled")},
            "evicted": len(getattr(s, "evicted_tokens", {}) or {}),
            "p": float(p[shown]), "word": {"id": best, "text": self.tok.text(best), "p": float(p[best])},
        }

    def _last_pass(self, tr, live: bool):
        """The last token at the end of the run that made the answer on screen: its list, the list after the norm, its scores."""
        s, own = self.s, getattr(tr, "last_logits", None)
        q = getattr(s, "last_pass", None)
        if not live and q is not None and q["revision"] == s.revision and q["uid"] == s.ctx[-1]["uid"]:
            return q["h"].float(), q["hf"].float(), q["logits"].float().reshape(-1), False
        # Never commit pending cache work for a detail. A clean trace already is the original run.
        changed = bool(getattr(s, "evicted_tokens", None)) or any(
            mt.get(k) for mt in s.cache.meta for k in ("stale", "ghost", "edited", "disabled"))
        pos = len(tr.ids) - 1
        logits = None if own is None else own.detach().float().reshape(-1)
        return tr.h_final[pos].float(), tr.hf[pos].float(), logits, changed and not live

    def _norm_eps(self, phase: str, slot: int, layer: int) -> float:
        """The tiny number in one norm, found the way the forward pass finds it: this place, then this layer, then this kind."""
        ov = getattr(self.m, "norm_eps_overrides", None) or {}
        for key in (f"{phase}:{slot}", f"{phase}:{layer}", phase):
            if ov.get(key) is not None:
                return float(ov[key])
        return float(self.m.knobs["rms_eps"])

    #: Where each kind of edit changes a head: its scores, its shares, or what it gives in the end.
    _HEAD_EDITS = {"attn_temp": "scores", "attn_block": "scores", "score_temp": "scores", "score_edit": "scores",
                   "attn_force": "shares", "pattern_edit": "shares", "head": "result"}

    def _head_edits(self, layer: int, slot: int, head: int, pos: int) -> list[dict]:
        """The edits that change this head for the token at ``pos``, by the same rules as the session's hooks."""
        s, found = self.s, []
        for iv in s.interventions:
            where = self._HEAD_EDITS.get(iv.get("type"))
            if where is None or not iv.get("enabled", True) or not s._layers_match(iv, layer):
                continue
            if iv.get("slot") is not None and int(iv["slot"]) != slot:
                continue
            if iv.get("slot") is None and iv.get("slots") is not None and slot not in {int(x) for x in iv["slots"]}:
                continue
            heads = iv.get("heads")
            if heads not in (None, "all") and head not in [int(h) for h in (heads if isinstance(heads, list) else [heads])]:
                continue
            at = iv.get("positions", "all")
            # A head temperature applies to all rows, but only when the hook matched at least one.
            whole = iv["type"] == "attn_temp"
            if iv.get("uids") is not None:
                uids = {int(u) for u in iv["uids"]}
                if not (any(t["uid"] in uids for t in s.ctx) if whole else s.ctx[pos]["uid"] in uids):
                    continue
            elif at == "last":
                if not whole and pos != len(s.ctx) - 1:
                    continue
            elif at not in (None, "all"):
                places = {int(x) for x in at}
                if not (any(0 <= x < len(s.ctx) for x in places) if whole else pos in places):
                    continue
            found.append({"where": where, "type": iv["type"], "mode": iv.get("mode"), "id": iv.get("id")})
        return found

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

        def strip(x, n=48):
            return F.adaptive_avg_pool1d(x.float().reshape(1, 1, -1), n).reshape(-1)

        def guesses(h):
            return topk_tokens(self.tok, m.final_logits(h[None])[0], 3)

        def norm_info(x, part, enabled, phase):
            eps = self._norm_eps(phase, slot, li)
            w = m.lw(li, part)
            b = m.norm_bias(li, part)
            y = m.norm_forward(x[None], w, b, kind=m.norm_kind(),
                               eps=eps, enabled=enabled)[0]
            xf = x.float()
            mean = float(xf.mean())
            var = float((xf - mean).pow(2).mean())
            return y, {
                "enabled": enabled, "kind": m.norm_kind(), "rms": float(xf.pow(2).mean().sqrt()),
                "eps": eps, "mean": mean, "var": var,
                "before": float(xf.norm()), "after": float(y.float().norm()),
                "strip_before": strip(x).tolist(), "strip_after": strip(y).tolist(),
                "sample_before": x[:4].tolist(), "sample_after": y[:4].tolist(),
                "sample_gain": w[:4].float().tolist() if w is not None else None,
                "sample_bias": b[:4].float().tolist() if b is not None else None,
            }

        def align(a, b):
            na, nb = float(a.float().norm()), float(b.float().norm())
            if na <= 1e-12 or nb <= 1e-12:
                return None, None
            c = max(-1.0, min(1.0, float((a.float() @ b.float()) / (na * nb))))
            return c, math.degrees(math.acos(c))

        with torch.no_grad():
            pre, mid, post = tr.resid_pre[slot, pos], tr.resid_mid[slot, pos], tr.resid_post[slot, pos]
            _, norm1 = norm_info(pre, "input_layernorm", flag("input_norm", kn["layer_norms"]), "pre")
            x2, norm2 = norm_info(mid, "post_attention_layernorm", flag("post_norm", kn["layer_norms"]), "mid")

            # ---- heads
            rows = tr.pattern[slot, :, pos].float()  # [H, T]
            z = tr.z[slot, pos]  # [H, dh]
            out_norms = [None] * H
            heads_sum_ok = None
            attn_out = tr.attn_out[slot, pos]
            # The heads' results as they sit side by side before the output table reads them.
            output = {"joined": F.adaptive_avg_pool1d(z.float()[None], min(16, dh))[0].tolist(),
                      "joined_norms": z.norm(dim=-1).tolist(), "norm": float(attn_out.norm()),
                      "strip": strip(attn_out).tolist(), "parts": None, "bias_norm": None}
            Wo = _layer_w(m, li, "self_attn.o_proj")
            if Wo is not None and tuple(Wo.shape) == (m.d, H * dh):
                parts = torch.stack([z[h] @ Wo[:, h * dh:(h + 1) * dh].T for h in range(H)])
                out_norms = parts.norm(dim=-1).tolist()
                total = parts.sum(0)
                b_o = m.W.get(m.layer_bias_key(li, "self_attn.o_proj") or "")
                if b_o is not None:
                    total = total + b_o
                    output["bias_norm"] = float(b_o.norm())
                heads_sum_ok = bool((total - attn_out).abs().max()
                                    <= 1e-3 * max(1.0, float(attn_out.abs().max())))
                # `toward` is how far a head pushes along the finished update. Unlike the plain
                # sizes, these do add up (with the bias, if there is one) to the update's size.
                unit = attn_out / attn_out.norm().clamp_min(1e-12)
                output["parts"] = [{"head": h, "strip": strip(parts[h]).tolist(), "norm": out_norms[h],
                                    "toward": float(parts[h] @ unit)} for h in range(H)]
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
            # The tokens that give most, one by one, and everything else as one last part: they add up to `mixed`.
            given = weights[:, None] * V
            most = torch.topk(weights * v_norm, min(5, T)).indices.tolist()
            rest = torch.ones(T, dtype=torch.bool)
            rest[most] = False
            blend = {"rows": [{"i": i, "part": given[i].tolist()} for i in most],
                     "rest": given[rest].sum(0).tolist(), "rest_n": int(rest.sum()), "rest_w": float(weights[rest].sum())}
            mask_policy = str(sc.get("mask", "inherit"))
            causal = bool(kn["causal"]) if mask_policy == "inherit" else mask_policy == "causal"

            # ---- position: undo the rotation the captured query already carries
            supports_rope = bool(getattr(m, "supports_rope", True))
            rope_policy = str(sc.get("rope", "inherit"))
            use_rope = supports_rope and (bool(kn.get("use_rope", True)) if rope_policy == "inherit" else rope_policy == "on")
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
                rope["speeds"] = [float(x) / float(rk["rope_scale"]) for x in inv]
                rope["theta"], rope["scale"] = float(rk["rope_theta"]), float(rk["rope_scale"])

            # ---- MLP
            act = tr.act[slot, pos] if getattr(tr, "act", None) is not None and tr.act.numel() else None
            mlp = {"kind": "other", "norm": norm2}
            if li in getattr(m, "moe_layers", set()) and getattr(m, "moe_cfg", None):
                # A mixture of experts has no single bank of neurons to open up.
                mlp["experts"], mlp["top_k"] = int(m.moe_cfg["num_experts"]), int(m.moe_cfg["num_experts_per_tok"])
                act = None
            if act is not None:
                Wg = _layer_w(m, li, "mlp.gate_proj")
                Wu = _layer_w(m, li, "mlp.up_proj")
                Wd = _layer_w(m, li, "mlp.down_proj")
                gate = up = opened = None
                ff, fn_name = act.numel(), str(sc.get("activation", "inherit"))
                fn_name = str(kn["act_fn"]) if fn_name == "inherit" else fn_name
                gated = str(kn.get("mlp_formula", "auto") or "auto").lower() != "plain"
                if gated and Wg is not None and Wu is not None and tuple(Wg.shape) == (ff, m.d) == tuple(Wu.shape):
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
            attn_cos, attn_deg = align(pre, d_attn)
            mlp_cos, mlp_deg = align(mid, d_mlp)
            return {
                "slot": slot, "layer": li, "n_slots": n_slots, "pos": pos, "head": head,
                "dims": {"d_model": m.d, "heads": H, "kv_heads": Hkv, "head_dim": dh},
                "biases": [name for name in ("q", "k", "v", "up", "down", "gate")
                           if m.layer_bias_key(li, ("self_attn." if name in ("q", "k", "v") else "mlp.") + name + "_proj") in m.W],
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
                    "mixed": mixed.tolist(), "mixed_norm": float(mixed.norm()), "blend": blend,
                    # What this head really handed on, and the edits that made it differ from the blend.
                    "used": z[head].tolist(), "used_norm": float(z[head].norm()),
                    "edits": self._head_edits(li, slot, head, pos),
                },
                "mask": {"causal": causal, "window": window, "hidden": [i for i, t in enumerate(tr.ctx) if t["hidden"]]},
                "rope": rope,
                "heads": heads,
                "heads_rows": enc(rows, "u8"),
                "output": output,
                "mlp": mlp,
                "stream": {
                    "pre": {"norm": float(pre.norm()), "strip": strip(pre).tolist(), "top": guesses(pre)},
                    "attn": {"norm": float(d_attn.norm()), "strip": strip(d_attn).tolist(), "cos": attn_cos, "angle_deg": attn_deg},
                    "mid": {"norm": float(mid.norm()), "strip": strip(mid).tolist(), "top": guesses(mid)},
                    "mlp": {"norm": float(d_mlp.norm()), "strip": strip(d_mlp).tolist(), "cos": mlp_cos, "angle_deg": mlp_deg},
                    "post": {"norm": float(post.norm()), "strip": strip(post).tolist(), "top": guesses(post)},
                    "sample": [[float(t[j]) for t in (pre, d_attn, mid, d_mlp, post)] for j in range(4)],
                },
                "checks": {
                    "attention": bool((again - weights).abs().max() <= 1e-3),
                    "mix": bool((mixed - z[head]).abs().max() <= 1e-3 * max(1.0, float(z[head].abs().max()))),
                    "heads_sum": heads_sum_ok,
                },
            }

    def flow_match(self, slot: int, head: int, i: int):
        """One token's three lists in one head, and the products that make its score for the last token."""
        tr = self.s.ensure_trace()
        if tr is None or not tr.order:
            return {"empty": True}
        m, T = self.m, len(tr.ids)
        slot, head, i = int(slot), int(head), int(i)
        for name, value, size in (("slot", slot, len(tr.order)), ("head", head, m.H), ("token index", i, T)):
            if not 0 <= value < size:
                raise ValueError(f"{name} must be between 0 and {size - 1}")
        kvh = head // (m.H // m.Hkv)
        with torch.no_grad():
            q, k, v = tr.q[slot, T - 1, head], tr.k[slot, i, kvh], tr.v[slot, i, kvh]
            return {
                "slot": slot, "layer": int(tr.order[slot]), "head": head, "i": i, "text": self.tok.text(tr.ids[i]),
                "query": q.tolist(), "key": k.tolist(), "value": v.tolist(), "own_query": tr.q[slot, i, head].tolist(),
                "products": (q * k).tolist(), "dot": float(q @ k),
                "score": float(q @ k) * float(m.knobs["attn_scale"]) / math.sqrt(m.dh),
                "w": float(tr.pattern[slot, head, T - 1, i]),
            }

    def flow_walk(self, slot: int | None = None, head: int | None = None, n: int | None = None):
        """What the step-by-step path tells about attention beyond ``flow_inside``, for the last token.

        Everything is worked out from the captured lists and the raw tables. Directions in space keep one exact
        axis (reach along the query, or along the result), so a height read off the picture is a real number.
        """
        tr = self.s.ensure_trace()
        if tr is None or not tr.order:
            return {"empty": True}
        m, kn = self.m, self.m.knobs
        n_slots, T, dh = len(tr.order), len(tr.ids), m.dh
        slot, head = int(slot or 0), int(head or 0)
        if not 0 <= slot < n_slots:
            raise ValueError(f"slot must be between 0 and {n_slots - 1}")
        if not 0 <= head < m.H:
            raise ValueError(f"head must be between 0 and {m.H - 1}")
        if n is not None and not 0 <= int(n) < dh:
            raise ValueError(f"n must be between 0 and {dh - 1}")
        pos, li, sc = T - 1, int(tr.order[slot]), m.graph_plan()[slot]
        kvh = head // (m.H // m.Hkv)
        norms_on = sc.get("input_norm", "inherit")
        norms_on = bool(kn["layer_norms"]) if norms_on == "inherit" else bool(norms_on)

        def spread(vectors, axis, keep):
            """Points with one exact axis; the other two are the widest directions left. No sign is meaningful there."""
            unit = axis / axis.norm().clamp_min(1e-12)
            along = vectors @ unit
            rest = vectors - along[:, None] * unit
            basis = rest - rest.mean(0) if keep == "place" else rest
            _, _, vh = torch.linalg.svd(basis, full_matrices=False)
            two = basis @ vh[:2].T
            if two.shape[1] < 2:
                two = F.pad(two, (0, 2 - two.shape[1]))
            return torch.stack([along, two[:, 0], two[:, 1]], -1).tolist()

        with torch.no_grad():
            pre = tr.resid_pre[slot].float()
            x = m.norm_forward(pre, m.lw(li, "input_layernorm") if norms_on else None, m.norm_bias(li, "input_layernorm"),
                               kind=m.norm_kind(), eps=self._norm_eps("pre", slot, li), enabled=norms_on).float()
            size = x.norm(dim=-1)
            alike = (x @ x[pos]) / (size * size[pos]).clamp_min(1e-12)

            q, K, V = tr.q[slot, pos, head].float(), tr.k[slot, :, kvh].float(), tr.v[slot, :, kvh].float()
            scale = float(kn["attn_scale"]) / math.sqrt(dh)
            allowed = torch.tensor([i == pos or not t["hidden"] for i, t in enumerate(tr.ctx)])
            window = m.effective_layer_window(li, kn)
            at = torch.tensor([float(p) for p in tr.pos])
            if window:
                allowed &= (at >= at[pos] - (int(window) - 1)) & (at <= at[pos])
                allowed[pos] = True

            # ---- position: turn the captured lists back
            policy = str(sc.get("rope", "inherit"))
            use_rope = bool(getattr(m, "supports_rope", True)) and (bool(kn.get("use_rope", True)) if policy == "inherit" else policy == "on")
            q0, K0 = q, K
            if use_rope:
                rk = dict(kn)
                for key in ("rope_theta", "rope_scale"):
                    if sc.get(key) is not None:
                        rk[key] = float(sc[key])
                cos, sin = m.rope(at, rk)
                q0 = m.apply_rope(q[None, None, None], cos[pos:pos + 1], -sin[pos:pos + 1])[0, 0, 0]
                K0 = m.apply_rope(K[None, :, None], cos, -sin)[0, :, 0]
            unplaced = torch.softmax(((K0 @ q0) * scale).masked_fill(~allowed, float("-inf")), -1)

            # ---- one number of the query, worked out
            made, Wq = None, _layer_w(m, li, "self_attn.q_proj")
            if Wq is not None and tuple(Wq.shape) == (m.H * dh, m.d):
                n = int(q0.abs().argmax()) if n is None else int(n)
                row = Wq[head * dh + n].float()
                products = row * x[pos]
                b = m.W.get(m.layer_bias_key(li, "self_attn.q_proj") or "")
                bias = float(b[head * dh + n]) if b is not None else 0.0
                top = torch.topk(products.abs(), min(5, m.d)).indices
                total = float(products.double().sum()) + bias
                made = {"n": n, "parts": [{"i": i, "x": float(x[pos, i]), "w": float(row[i]), "product": float(products[i])} for i in top.tolist()],
                        "rest": float(products.double().sum() - products[top].double().sum()), "rest_n": m.d - int(top.numel()),
                        "bias": bias, "total": total, "matches": abs(total - float(q0[n])) <= 2e-3 * max(1.0, float(q0.abs().max()))}

            # ---- the weighted sum as arrows
            weights = tr.pattern[slot, head, pos].float()
            given = weights[:, None] * V
            most = torch.topk(weights * V.norm(dim=-1), min(5, T)).indices.tolist()
            left = torch.ones(T, dtype=torch.bool)
            left[most] = False
            arrows = torch.cat([given[most], given[left].sum(0, keepdim=True)])
            mixed = weights @ V
            return {
                "slot": slot, "layer": li, "head": head, "pos": pos,
                "levels": {"before": pre.norm(dim=-1).tolist(), "after": size.tolist()},
                "alike": alike.tolist(),
                "query": q0.tolist(), "notes": F.adaptive_avg_pool1d(x[pos].reshape(1, 1, -1), 48).reshape(-1).tolist(),
                "made": made, "unplaced": unplaced.tolist() if use_rope else None,
                "reach": {"size": float(q.norm()), "keys": spread(K, q, "place")},
                "arrows": {"size": float(mixed.norm()), "tokens": most, "parts": spread(arrows, mixed, "arrow")},
            }

    def flow_space(self, i: int | None = None, also: list[int] | None = None):
        """Where a token of the text sits among other words, in 3D.

        ``also`` names other places in the text to show with it. Each comes with its nearest words; other
        spellings of a word already there (" Ocean", "oceans") are passed over, so the reader meets new words.
        """
        ctx = self.s.ctx
        if not ctx:
            return {"empty": True}
        i = len(ctx) - 1 if i is None else int(i)
        also = [int(a) for a in also or []][:6]
        if any(not 0 <= a < len(ctx) for a in [i, *also]):
            raise ValueError(f"token index must be between 0 and {len(ctx) - 1}")
        E, tid = self.m.E, int(ctx[i]["id"])
        size = min(int(E.shape[0]), self.tok.size)

        def stem(t):
            bare = self.tok.text(t).strip().lower()
            return bare[:-1] if len(bare) > 3 and bare.endswith("s") else bare

        with torch.no_grad():
            unit = F.normalize(E[:size].float(), dim=-1)

            def nearest(t, k):
                s = unit @ unit[t]
                s[t] = -2.0
                v, idx = torch.topk(s, min(80, size - 1))
                seen, out = {stem(t)}, []
                for a, w in zip(idx.tolist(), v.tolist()):
                    name = stem(a)
                    if name in seen or len(out) == k:
                        continue
                    seen.add(name)
                    out.append((a, w))
                return out

            owns = [tid]
            for a in also:
                if int(ctx[a]["id"]) not in owns:
                    owns.append(int(ctx[a]["id"]))
            groups = [(t, nearest(t, 7 if g == 0 else 4)) for g, t in enumerate(owns)]
            ids = list(owns)
            group = list(range(len(owns)))
            for g, (_, near) in enumerate(groups):
                for t, _ in near:
                    if t not in ids:
                        ids.append(t)
                        group.append(g)
            points = unit[ids]
            centred = points - points.mean(0)
            _, s, vh = torch.linalg.svd(centred, full_matrices=False)
            xyz = centred @ vh[:3].T
            xyz = F.pad(xyz, (0, 3 - xyz.shape[1]))
            alike = points @ unit[tid]
            beside = [t for t in (tid - 2, tid - 1, tid + 1, tid + 2) if 0 <= t < size]
            return {
                "i": i, "id": tid, "text": self.tok.text(tid),
                "points": [{"id": t, "text": self.tok.text(t), "group": g, "own": n < len(owns), "at": p, "alike": a}
                           for n, (t, g, p, a) in enumerate(zip(ids, group, xyz.tolist(), alike.tolist()))],
                "kept": float((s[:3] ** 2).sum() / (s ** 2).sum().clamp_min(1e-12)),
                "near": [{"id": a, "text": self.tok.text(a), "alike": v} for a, v in groups[0][1][:4]],
                "beside": [{"id": t, "text": self.tok.text(t), "alike": float(unit[t] @ unit[tid])} for t in beside],
            }

    def flow_mlp(self, slot: int, n: int | None = None):
        """The MLP of one layer for the last token: every neuron, and one of them followed all the way through.

        The neurons' results come from the trace. The gate, the content and the products are worked out
        again from the weights; ``checks`` says whether they still lead to what the model really used.
        """
        tr = self.s.ensure_trace()
        if tr is None or not tr.order:
            return {"empty": True}
        m, kn = self.m, self.m.knobs
        slot = int(slot)
        if not 0 <= slot < len(tr.order):
            raise ValueError(f"slot must be between 0 and {len(tr.order) - 1}")
        li, pos, sc = int(tr.order[slot]), len(tr.ids) - 1, m.graph_plan()[slot]
        head = {"slot": slot, "layer": li, "pos": pos, "kind": "other"}
        captured = getattr(tr, "act", None)
        if li in getattr(m, "moe_layers", set()) or captured is None or not captured.numel():
            return head
        W = {k: _layer_w(m, li, f"mlp.{k}_proj") for k in ("gate", "up", "down")}
        b = {k: m.W.get(m.layer_bias_key(li, f"mlp.{k}_proj") or "") for k in ("gate", "up", "down")}
        act = captured[slot, pos].float()
        ff = act.numel()
        if W["up"] is None or W["down"] is None or tuple(W["up"].shape) != (ff, m.d) or tuple(W["down"].shape) != (m.d, ff):
            return head
        if n is not None and not 0 <= int(n) < ff:
            raise ValueError(f"neuron must be between 0 and {ff - 1}")
        gated = W["gate"] is not None and str(kn.get("mlp_formula", "auto") or "auto").lower() != "plain"
        fn_name = str(sc.get("activation", "inherit"))
        fn_name = str(kn["act_fn"]) if fn_name == "inherit" else fn_name

        def strip(x, k=48):
            return F.adaptive_avg_pool1d(x.float().reshape(1, 1, -1), min(k, x.numel())).reshape(-1).tolist()

        with torch.no_grad():
            from .model import ACTIVATIONS
            on = sc.get("post_norm", "inherit")
            eps = self._norm_eps("mid", slot, li)
            x = m.norm_forward(tr.resid_mid[slot, pos][None], m.lw(li, "post_attention_layernorm"),
                               m.norm_bias(li, "post_attention_layernorm"), kind=m.norm_kind(), eps=eps,
                               enabled=bool(kn["layer_norms"]) if on == "inherit" else bool(on))[0].float()
            table = {k: W[k] @ x + (b[k] if b[k] is not None else 0) for k in (("gate", "up") if gated else ("up",))}
            # What goes into the curve: the gate, or in a plain MLP the one widened list.
            into = table["gate"] if gated else table["up"]
            opened = ACTIVATIONS[fn_name](into)
            made = opened * table["up"] if gated else opened

            down, out = W["down"].float(), tr.mlp_out[slot, pos].float()
            sizes = act.abs() * down.norm(dim=0)
            unit = out / out.norm().clamp_min(1e-12)
            # How far each neuron pushes along the finished answer. With the bias these add up to its size.
            toward = act * (unit @ down)
            peak = float(act.abs().max())
            # The k largest, but never the zeros of a curve that shuts completely.
            most = lambda v, k: [int(i) for i in torch.topk(v, min(k, ff)).indices if float(v[i]) > 0]  # noqa: E731
            top, writers = most(act.abs(), 8), most(sizes, 5)
            n = int(n) if n is not None else (top[0] if top else 0)

            def words(i):
                push = down[:, i] * (1.0 if float(act[i]) >= 0 else -1.0)
                push = push * m.norm_w if kn["final_norm"] else push
                eff = m.U @ push
                return ([w["text"] for w in topk_tokens(self.tok, eff, min(6, m.V), probs=False)],
                        [w["text"] for w in topk_tokens(self.tok, -eff, min(6, m.V), probs=False)])

            def row(i):
                return {"n": i, "act": float(act[i]), "gate": float(into[i]), "opened": float(opened[i]),
                        "up": float(table["up"][i]) if gated else None, "size": float(sizes[i]), "toward": float(toward[i])}

            shown = writers if n in writers else writers[:4] + [n]
            rest = torch.ones(ff, dtype=torch.bool)
            rest[shown] = False
            others = down[:, rest] @ act[rest]
            biased = b["down"] is not None
            total = down @ act + (b["down"] if biased else 0)
            across = captured[slot].float().abs()  # [T, ff]
            per_token = across.max(-1, keepdim=True).values
            towards, away = words(n)
            return {
                **head, "kind": "gated" if gated else "plain", "width": ff, "activation": fn_name, "d_model": m.d, "peak": peak,
                "busy": int((act.abs() >= 0.05 * peak).sum()) if peak > 0 else 0, "open": int((into > 0).sum()),
                "acts": enc(act), "into": enc(into), "content": enc(table["up"]) if gated else None,
                "input": {"list": enc(x), "strip": strip(x), "norm": float(x.norm())},
                "top": [{**row(i), "words": words(i)[0]} for i in top],
                "neuron": {
                    **row(n), "rank": int((act.abs() > act[n].abs()).sum()) + 1,
                    "size_rank": int((sizes > sizes[n]).sum()) + 1, "column": float(down[:, n].norm()),
                    # This neuron's row of each table: multiplied with the token's list and added up, it gives the two numbers above.
                    "into_row": enc((W["gate"] if gated else W["up"])[n]),
                    "into_bias": float(b["gate" if gated else "up"][n]) if b["gate" if gated else "up"] is not None else 0.0,
                    "content_row": enc(W["up"][n]) if gated else None,
                    "content_bias": float(b["up"][n]) if gated and b["up"] is not None else 0.0,
                    "towards": towards, "away": away,
                    "over_text": captured[slot, :, n].tolist(),
                },
                "writers": [{**row(i), "strip": strip(down[:, i] * act[i])} for i in shown],
                "others": {"n": int(rest.sum()), "size": float(others.norm()), "toward": float(others @ unit), "strip": strip(others)},
                "bias": {"size": float(b["down"].norm()), "toward": float(b["down"] @ unit), "strip": strip(b["down"])} if biased else None,
                "answer": {"strip": strip(out), "norm": float(out.norm())},
                # Each token's own pattern over the same neurons, and how many of them clearly respond to it.
                "tokens": {"bars": enc(F.adaptive_max_pool1d((across / per_token.clamp_min(1e-12))[:, None], min(16, ff))[:, 0]),
                           "busy": ((across >= 0.05 * per_token) & (per_token > 0)).sum(-1).tolist()},
                "checks": {"product": bool((made - act).abs().max() <= 1e-3 * max(1.0, peak)),
                           "answer": bool((total - out).abs().max() <= 1e-3 * max(1.0, float(out.abs().max()))),
                           "added": bool(((tr.resid_post[slot, pos] - tr.resid_mid[slot, pos]) - out).abs().max()
                                         <= 1e-3 * max(1.0, float(tr.resid_mid[slot, pos].abs().max())))},
            }

    def flow_token(self, i: int | None = None, id: int | None = None):
        """One token up close: its bytes, its embedding row and that row's nearest neighbours.

        ``i`` is a place in the text. ``id`` asks for any row of the table instead; ``i`` is None in the answer then.
        With neither, it is the last token of the text.
        """
        ctx = self.s.ctx
        if not ctx and id is None:
            return {"empty": True}
        E = self.m.E
        if id is not None:
            i, tid = None, int(id)
            if not 0 <= tid < min(int(E.shape[0]), self.tok.size):
                raise ValueError(f"token id must be between 0 and {min(int(E.shape[0]), self.tok.size) - 1}")
        else:
            i = len(ctx) - 1 if i is None else int(i)
            if not 0 <= i < len(ctx):
                raise ValueError(f"token index must be between 0 and {len(ctx) - 1}")
            tid = int(ctx[i]["id"])
        with torch.no_grad():
            row = E[tid].float()
            dots, sizes = E.float() @ row, E.float().norm(dim=-1)
            sims = dots / (sizes * row.norm()).clamp_min(1e-12)
            sims[tid] = -2.0
            # Rows past the last real token are padding and have no name.
            sims[self.tok.size:] = -2.0
            v, idx = torch.topk(sims, min(8, sims.numel() - 1))
        text = self.tok.text(tid)
        return {
            "i": i, "id": tid, "text": text, "bytes": self.tok.bytes_of(tid),
            "norm": float(row.norm()), "sample": row[:8].tolist(), "dim": int(row.numel()), "vocab": int(E.shape[0]),
            "strip": F.adaptive_avg_pool1d(row.reshape(1, 1, -1), 48).reshape(-1).tolist(),
            "neighbors": [{"id": int(b), "text": self.tok.text(int(b)), "sim": float(a), "dot": float(dots[b]), "norm": float(sizes[b])}
                          for a, b in zip(v.tolist(), idx.tolist())],
        }

    def flow_out(self, id: int | None = None, *, read_only: bool = False):
        """From the last layer to one word's score: the final norm, then the finished list against one row of the output table.

        ``id`` is the word being followed; without it, the favourite. ``score.sum`` is added up here from the
        captured list and the raw table, so ``score.matches`` says whether it still explains the model's own score.
        List and score come from the run that made the answer on screen, also when that run used old cache entries.
        """
        tr = self.s.ensure_trace()
        if tr is None:
            return {"empty": True}
        m, kn, pos = self.m, self.m.knobs, len(tr.ids) - 1
        with torch.no_grad():
            x, y, kept, fresh = self._last_pass(tr, read_only)
            U = m.U.float()
            bias = m.W.get("lm_head.bias")
            scale = float(kn["unembed_scale"])
            made = (U @ y + (bias.float() if bias is not None else 0.0)) * scale
            logits = kept if kept is not None else made
            if id is not None and not 0 <= int(id) < logits.numel():
                raise ValueError(f"token id must be between 0 and {logits.numel() - 1}")
            tid = int(logits.argmax()) if id is None else int(id)
            row, products = U[tid], U[tid] * y * scale
            b = float(bias[tid]) * scale if bias is not None else 0.0
            total = float(products.double().sum()) + b
            lo, hi, n_bins = float(logits.min()), float(logits.max()), 64

            # The last few columns as they leave the final layer. Only the last of them goes on.
            first = max(0, pos - 11)
            columns = F.adaptive_avg_pool1d(torch.cat([tr.h_final[first:pos].float(), x[None]])[None], 12)[0]
            mean = float(x.mean())
            g = m.norm_w.float() if m.norm_w is not None else None
            nb = m.norm_bias(None, "norm") if m.norm_kind() == "layernorm" else None

            def strip(v, n=48):
                return F.adaptive_avg_pool1d(v.reshape(1, 1, -1), n).reshape(-1).tolist()

        return {
            "pos": pos,
            "fresh": fresh,
            "columns": {"first": first, "values": columns.tolist()},
            "norm": {
                "enabled": bool(kn["final_norm"]), "kind": m.norm_kind(), "rms": float(x.pow(2).mean().sqrt()),
                "eps": self._norm_eps("final", -1, -1), "mean": mean, "var": float((x - mean).pow(2).mean()),
                "before": float(x.norm()), "after": float(y.norm()),
                "strip_before": strip(x), "strip_after": strip(y),
                "sample_before": x[:4].tolist(), "sample_after": y[:4].tolist(),
                "sample_gain": g[:4].tolist() if g is not None else None,
                "sample_bias": nb[:4].float().tolist() if nb is not None else None,
            },
            "score": {
                "id": tid, "text": self.tok.text(tid), "logit": float(logits[tid]), "p": float(torch.softmax(logits, -1)[tid]),
                "rank": int((logits > logits[tid]).sum()) + 1,
                "list": enc(y), "row": enc(row), "products": enc(products),
                "scale": scale, "bias": b if bias is not None else None, "row_norm": float(row.norm()),
                "sum": total, "matches": abs(total - float(logits[tid])) <= 1e-3 * max(1.0, abs(float(logits[tid]))),
            },
            "spread": {
                "bins": torch.histc(logits, bins=n_bins, min=lo, max=hi).int().tolist() if hi > lo else [int(logits.numel())],
                "lo": lo, "hi": hi, "mean": float(logits.mean()), "count": int(logits.numel()),
            },
            "tied": "lm_head.weight" not in m.W,
        }

    def flow_word(self, i: int):
        """The word one context token was cut from, with its merges replayed."""
        ctx = self.s.ctx
        if not ctx:
            return {"empty": True}
        i = int(i)
        if not 0 <= i < len(ctx):
            raise ValueError(f"token index must be between 0 and {len(ctx) - 1}")
        return self.tok.word_around([int(t["id"]) for t in ctx], i)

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
    def attention(self, slot: int, head: int | None, start: int | None = None, size: int | None = None,
                  row: int | None = None, rows: int | None = None, col: int | None = None, cols: int | None = None):
        """One head's (or every head's) shares. `start` and `size` cut out a square of a long text;
        `row`, `rows`, `col` and `cols` cut out any block, so an early word can be seen from a late one."""
        tr = self.s.ensure_trace()
        if tr is None:
            return None
        if not 0 <= int(slot) < len(tr.order):
            raise ValueError(f"slot must be between 0 and {len(tr.order) - 1}")
        if head is not None and not 0 <= int(head) < self.m.H:
            raise ValueError(f"head must be between 0 and {self.m.H - 1}")
        P = tr.pattern[slot]  # [H, T, T], half precision; only the part that is asked for is converted
        T = P.shape[-1]
        res = {"slot": slot, "layer": tr.order[slot], "T": T}

        def cut(first, n):
            a = max(0, min(int(first or 0), T - 1))
            return a, T if n is None else min(T, a + max(1, int(n)))

        r, c = (0, T), (0, T)
        if any(v is not None for v in (row, rows, col, cols)):
            r, c = cut(row, rows), cut(col, cols)
            res.update({"row": r[0], "rows": r[1] - r[0], "col": c[0], "cols": c[1] - c[0]})
        elif start is not None or size is not None:
            r = c = cut(start, size)
            res.update({"start": r[0], "size": r[1] - r[0]})
        if head is not None:
            # A block can omit most columns. Even after a share edit the row total must be exact.
            res["row_sums"] = P[head, r[0]:r[1]].sum(-1, dtype=torch.float32).tolist()
            res["edited_rows"] = [
                i for i in range(*r)
                if any(e["where"] == "shares" for e in self._head_edits(tr.order[slot], slot, head, i))
            ]
        P = P[:, r[0]:r[1], c[0]:c[1]]
        if head is None:
            res["heads"] = [enc(P[h].float(), "u8") for h in range(P.shape[0])]
        else:
            res["pattern"] = enc(P[head].float())
            # per-head output size at each position (how much this head writes)
            Wo = self.m.lw(tr.order[slot], "self_attn.o_proj")
            dh = self.m.dh
            z = tr.z[slot, r[0]:r[1], head]
            zo = z @ Wo[:, head * dh:(head + 1) * dh].T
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
        if not torch.isfinite(flat).all():
            raise ValueError("Out of range float values in the notes")  # server.py says this in plain words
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

    def next_without(self, first: int, last: int, k: int = 5, most: int = 48, budget: int = 6000) -> dict:
        """The next token's chances now, and with one token of the text hidden, for each token in ``[first, last)``.

        Every row comes from a full run in which no token may look at the hidden one, so it is a measured effect and
        not an estimate. The last token is never hidden, because the guess is made there. The reader's own edits count
        on both sides, and nothing is changed by asking. A long text costs more per run, so then only the last tokens
        of the range are tried: ``skipped`` says how many were left out.
        """
        s = self.s
        T = len(s.ctx)
        if not T:
            raise ValueError("context is empty")
        if not 0 <= first <= last <= T:
            raise ValueError(f"first and last must be inside the text of {T} tokens")
        idx = [i for i in range(first, min(last, T - 1)) if not s.ctx[i]["hidden"]]
        kept = idx[-min(most, max(4, budget // T)):]
        ids = torch.tensor([[t["id"] for t in s.ctx]])
        pos = torch.tensor([s.eff_pos(i) for i in range(T)])
        kvis = torch.tensor([not t["hidden"] for t in s.ctx])

        def chances(hide: list[int | None]):
            see = kvis[None].repeat(len(hide), 1).clone()
            for row, i in enumerate(hide):
                if i is not None:
                    see[row, i] = False
            with torch.no_grad():
                out = self.m.forward(ids.repeat(len(hide), 1), pos, key_visible=see, hook=s.make_hook(range(T), list(range(T))))
            return [torch.softmax(row, -1) if torch.isfinite(row).all() else None for row in out.logits]

        def word(tid: int) -> dict:
            return {"id": tid, "text": self.tok.text(tid)}

        now = chances([None])[0]
        out = {"n_tokens": T, "first": first, "last": last, "skipped": len(idx) - len(kept), "guess": None, "rows": []}
        if now is None:
            return out
        best = torch.topk(now, k).indices.tolist()
        out["guess"] = {**word(best[0]), "p": float(now[best[0]])}
        for start in range(0, len(kept), 12):
            part = kept[start:start + 12]
            for i, p in zip(part, chances(part)):
                row = {"i": i, "text": self.tok.text(int(s.ctx[i]["id"])), "p": None, "guess": None, "chances": []}
                if p is not None:
                    top = torch.topk(p, k).indices.tolist()
                    row["p"] = float(p[best[0]])
                    row["guess"] = {**word(top[0]), "p": float(p[top[0]])}
                    row["chances"] = [{**word(t), "before": float(now[t]), "now": float(p[t])} for t in dict.fromkeys(best + top)]
                out["rows"].append(row)
        return out

    def next_effect(self, of: str, k: int = 5) -> dict:
        """The next token's chances now, and without one kind of change: "knobs" (Surgery) or "weights".

        Both come from a full run over the current text, so neither can lean on a cache the other made. Everything
        else the reader changed counts in both. Chances are the model's own, over the whole vocabulary. Nothing is
        changed by asking. ``rows`` is None on a side whose scores are no longer numbers.
        """
        if of not in ("knobs", "weights"):
            raise ValueError("of must be knobs or weights")
        s, m = self.s, self.m
        T = len(s.ctx)
        if not T:
            raise ValueError("context is empty")
        if of == "weights":
            changed = bool(m.modified)
        else:
            changed = any(v != m.default_knobs.get(key) for key, v in m.knobs.items())
        ids = torch.tensor([[t["id"] for t in s.ctx]])
        pos = torch.tensor([s.eff_pos(i) for i in range(T)])
        kvis = torch.tensor([not t["hidden"] for t in s.ctx])

        def run(weights=None):
            with torch.no_grad():
                out = m.forward(ids, pos, key_visible=kvis, hook=s.make_hook(range(T), list(range(T))), weights=weights)
            p = torch.softmax(out.logits[0].double(), -1)
            return p if bool(torch.isfinite(p).all()) else None

        now = run()
        before = now
        if changed:
            weights, knobs, _ = self._variant([of])
            before = self._with_knobs(knobs, lambda: run(weights))
        picked: list[int] = []
        for p in (before, now):
            if p is not None:
                picked += [i for i in torch.topk(p, min(k, p.numel())).indices.tolist() if i not in picked]

        def side(p):
            if p is None:
                return None
            v = {i: float(p[i]) for i in picked}
            top = max(picked, key=lambda i: v[i])
            return {"top": {"id": top, "text": self.tok.text(top), "p": v[top]}, "rows": [v[i] for i in picked]}

        return {
            "of": of, "changed": changed, "n_tokens": T,
            "tokens": [{"id": i, "text": self.tok.text(i)} for i in picked],
            "before": side(before), "now": side(now),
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
        s.revision += 1  # answers read before this edit are out of date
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
