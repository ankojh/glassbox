"""Turning logits into one token, with every stage recorded so it can be shown."""
from __future__ import annotations

import math

import torch

STAGES = ["bias", "repetition", "frequency", "no_repeat_ngram", "temperature", "top_k", "top_p", "min_p", "typical", "xtc"]

DEFAULT_SAMPLER = dict(
    mode="sample",  # sample | greedy | mirostat
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    min_p=0.0,
    typical_p=1.0,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    penalty_window=64,
    no_repeat_ngram=0,
    xtc_threshold=0.1,
    xtc_probability=0.0,
    mirostat_tau=5.0,
    mirostat_eta=0.1,
    order=list(STAGES),
    seed=42,
    ignore_eos=False,
    stop_strings=[],
)

NEG = float("-inf")


def entropy_bits(p: torch.Tensor) -> float:
    nz = p[p > 0]
    return float(-(nz * nz.log2()).sum())


class Sampler:
    def __init__(self, tok):
        self.tok = tok
        self.cfg = dict(DEFAULT_SAMPLER)
        self.gen = torch.Generator().manual_seed(self.cfg["seed"])
        self.mu = 2 * self.cfg["mirostat_tau"]

    def reseed(self):
        s = self.cfg.get("seed")
        if s is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(int(s))
        self.mu = 2 * self.cfg["mirostat_tau"]

    def _snap(self, name, logits, note="", extra=None, n=12):
        p = torch.softmax(logits, -1)
        p = torch.nan_to_num(p, 0.0)
        alive = int(torch.isfinite(logits).sum())
        top = torch.topk(p, min(n, p.numel()))
        rows = []
        for prob, i in zip(top.values.tolist(), top.indices.tolist()):
            if prob <= 0 and rows:
                break
            rows.append({"id": i, "text": self.tok.text(i), "p": prob, "logit": float(logits[i]) if math.isfinite(float(logits[i])) else None})
        st = {"stage": name, "alive": alive, "entropy": entropy_bits(p), "top": rows, "note": note}
        if extra:
            st.update(extra)
        return st, p

    def process(self, logits: torch.Tensor, history: list[int], bias: dict[int, float], draw=True):
        """Run the sampler chain. Returns (token_id or None, record)."""
        c = self.cfg
        l = logits.detach().float().clone()
        stages, probs = [], []

        def snap(name, note="", extra=None):
            st, p = self._snap(name, l, note, extra)
            stages.append(st)
            probs.append(p)

        snap("raw", "Softmax of the raw logits")
        mode = c["mode"]
        temp = float(c["temperature"])
        if mode == "sample" and temp <= 0:
            mode = "greedy"
        window = history[-int(c["penalty_window"]):] if c["penalty_window"] else history

        for name in c["order"]:
            if name == "bias" and bias:
                for t, b in bias.items():
                    l[t] = NEG if b == NEG or b <= -1e9 else l[t] + b
                snap("bias", f"{len(bias)} token bias(es)")
            elif name == "repetition" and c["repetition_penalty"] != 1.0 and window:
                r = float(c["repetition_penalty"])
                idx = torch.tensor(sorted(set(window)))
                v = l[idx]
                l[idx] = torch.where(v > 0, v / r, v * r)
                snap("repetition", f"÷{r} on {len(idx)} seen tokens")
            elif name == "frequency" and (c["frequency_penalty"] or c["presence_penalty"]) and window:
                counts = torch.bincount(torch.tensor(window), minlength=l.numel()).float()
                l -= c["frequency_penalty"] * counts + c["presence_penalty"] * (counts > 0).float()
                snap("frequency", "frequency/presence penalty")
            elif name == "no_repeat_ngram" and c["no_repeat_ngram"] and len(history) >= c["no_repeat_ngram"]:
                n = int(c["no_repeat_ngram"])
                prefix = tuple(history[-(n - 1):]) if n > 1 else ()
                banned = set()
                for i in range(len(history) - n + 1):
                    if tuple(history[i:i + n - 1]) == prefix:
                        banned.add(history[i + n - 1])
                for t in banned:
                    l[t] = NEG
                snap("no_repeat_ngram", f"banned {len(banned)} tokens")
            elif name == "temperature" and mode != "greedy" and temp != 1.0:
                l = l / temp
                snap("temperature", f"logits ÷ {temp}")
            elif mode == "mirostat":
                continue
            elif name == "top_k" and mode == "sample" and c["top_k"] and c["top_k"] < l.numel():
                k = int(c["top_k"])
                kth = torch.topk(l, k).values[-1]
                l[l < kth] = NEG
                snap("top_k", f"keep the {k} highest")
            elif name == "top_p" and mode == "sample" and c["top_p"] < 1.0:
                p = torch.softmax(l, -1)
                sp, si = torch.sort(p, descending=True)
                cum = torch.cumsum(sp, 0)
                remove = (cum - sp) > c["top_p"]
                l[si[remove]] = NEG
                snap("top_p", f"keep the smallest set with mass ≥ {c['top_p']}")
            elif name == "min_p" and mode == "sample" and c["min_p"] > 0:
                p = torch.softmax(l, -1)
                l[p < c["min_p"] * p.max()] = NEG
                snap("min_p", f"drop tokens below {c['min_p']}× the top probability")
            elif name == "typical" and mode == "sample" and c["typical_p"] < 1.0:
                p = torch.softmax(l, -1)
                logp = torch.log(p.clamp_min(1e-30))
                ent = -(p * logp).nansum()
                dev = (-logp - ent).abs()
                order = torch.argsort(dev)
                cum = torch.cumsum(p[order], 0)
                cut = int((cum < c["typical_p"]).sum()) + 1
                keep = order[:cut]
                mask = torch.ones_like(l, dtype=torch.bool)
                mask[keep] = False
                l[mask] = NEG
                snap("typical", f"keep tokens with near-average surprise, mass {c['typical_p']}")
            elif name == "xtc" and mode == "sample" and c["xtc_probability"] > 0:
                if float(torch.rand(1, generator=self.gen)) < c["xtc_probability"]:
                    p = torch.softmax(l, -1)
                    above = torch.nonzero(p >= c["xtc_threshold"]).flatten()
                    if len(above) > 1:
                        keep = above[torch.argmin(p[above])]
                        drop = above[above != keep]
                        l[drop] = NEG
                        snap("xtc", f"excluded {len(drop)} top choices")

        if mode == "mirostat":
            tau, eta = c["mirostat_tau"], c["mirostat_eta"]
            p = torch.softmax(l, -1)
            surprise = -torch.log2(p.clamp_min(1e-30))
            mask = surprise > self.mu
            if mask.all():
                mask[torch.argmax(p)] = False
            l[mask] = NEG
            snap("mirostat", f"keep tokens with surprise ≤ μ={self.mu:.2f} bits")

        final = torch.nan_to_num(torch.softmax(l, -1), 0.0)
        chosen, draw_info = None, None
        if draw:
            if mode == "greedy":
                chosen = int(torch.argmax(final))
                draw_info = {"greedy": True}
            else:
                sp, si = torch.sort(final, descending=True)
                cum = torch.cumsum(sp, 0)
                u = float(torch.rand(1, generator=self.gen))
                j = int(torch.searchsorted(cum, torch.tensor([u * float(cum[-1])])).clamp(max=len(si) - 1))
                chosen = int(si[j])
                draw_info = {"u": u, "rank": j, "lo": float(cum[j] - sp[j]), "hi": float(cum[j])}
            if mode == "mirostat":
                s = -math.log2(max(float(final[chosen]), 1e-30))
                self.mu -= c["mirostat_eta"] * (s - c["mirostat_tau"])
                draw_info["mu"] = self.mu

        record = {
            "stages": stages,
            "final_alive": int((final > 0).sum()),
            "final_entropy": entropy_bits(final),
            "draw": draw_info,
            "mode": mode,
        }
        if chosen is not None:
            record["chosen"] = self.tok.info(chosen)
            record["chosen_path"] = [float(p[chosen]) for p in probs]
            record["chosen_final_p"] = float(final[chosen])
            record["raw_rank"] = int((logits > logits[chosen]).sum())
        return chosen, record
