"""Browsing and editing the raw weights, plus a tiny training loop."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .analysis import enc


def group_of(name: str) -> str:
    if "embed" in name:
        return "embedding"
    if name == "model.norm.weight":
        return "final norm"
    parts = name.split(".")
    return f"layer {parts[2]}"


class Weights:
    def __init__(self, session):
        self.s = session
        self.m = session.m
        self._svd_cache = {}

    def list(self):
        out = []
        for n, w in self.m.W.items():
            out.append({
                "name": n, "group": group_of(n), "shape": list(w.shape), "numel": w.numel(),
                "modified": n in self.m.modified,
            })
        return out

    def stats(self, name: str):
        w = self.m.W[name]
        o = self.m.original[name].float()
        hist = torch.histc(w.flatten(), bins=60)
        lo, hi = float(w.min()), float(w.max())
        d = (w - o)
        res = {
            "name": name, "shape": list(w.shape), "mean": float(w.mean()), "std": float(w.std()), "min": lo, "max": hi,
            "abs_mean": float(w.abs().mean()), "frac_zero": float((w == 0).float().mean()),
            "hist": hist.tolist(), "hist_lo": lo, "hist_hi": hi, "modified": name in self.m.modified,
            "diff_norm": float(d.norm()), "rel_diff": float(d.norm() / o.norm().clamp_min(1e-9)), "changed": int((d != 0).sum()),
        }
        return res

    def view(self, name: str, r0=0, c0=0, rows=None, cols=None, max_cells=96, mode="overview", diff=False):
        w = self.m.W[name]
        if diff:
            w = w - self.m.original[name].float()
        if w.dim() == 1:
            w2 = w[None]
        else:
            w2 = w
        R, C = w2.shape
        if mode == "window":
            rows = min(rows or 32, R - r0)
            cols = min(cols or 32, C - c0)
            win = w2[r0:r0 + rows, c0:c0 + cols]
            return {"mode": "window", "r0": r0, "c0": c0, "data": enc(win), "R": R, "C": C}
        # overview: block-average |w| (and signed mean) down to at most max_cells per side
        br = math.ceil(R / max_cells)
        bc = math.ceil(C / max_cells)
        pr, pc = br * math.ceil(R / br) - R, bc * math.ceil(C / bc) - C
        x = F.pad(w2[None, None], (0, pc, 0, pr))[0, 0]
        x = x.reshape(x.shape[0] // br, br, x.shape[1] // bc, bc)
        signed = x.mean((1, 3))
        return {"mode": "overview", "block": [br, bc], "data": enc(signed), "R": R, "C": C}

    def svd(self, name: str):
        w = self.m.W[name]
        key = (name, self.m.version)
        if key in self._svd_cache:
            return self._svd_cache[key]
        if w.dim() != 2:
            return {"error": "1-D tensor"}
        sv = torch.linalg.svdvals(w)
        energy = torch.cumsum(sv ** 2, 0) / (sv ** 2).sum()
        res = {"sv": sv[:256].tolist(), "energy": energy[:256].tolist(), "rank": min(w.shape),
               "rank90": int((energy < 0.9).sum()) + 1, "rank99": int((energy < 0.99).sum()) + 1}
        self._svd_cache = {key: res}
        return res

    def _targets(self, op):
        names = op.get("names") or [op["name"]]
        out = []
        for n in names:
            if n.endswith("*"):
                out += [k for k in self.m.W if k.startswith(n[:-1])]
            else:
                out.append(n)
        return out

    def edit(self, op: dict):
        kind = op["op"]
        m = self.m
        g = torch.Generator().manual_seed(int(op.get("seed", 0)))
        touched = []
        if kind == "reset_all":
            for n in list(m.modified):
                m.W[n] = m.original[n].float().contiguous()
            touched = list(m.modified)
            m.modified.clear()
            self.s.weights_changed()
            return {"touched": touched}
        for n in self._targets(op):
            w = m.W[n]
            view = w if w.dim() == 2 else w[None]
            r0, r1 = int(op.get("r0", 0)), op.get("r1")
            c0, c1 = int(op.get("c0", 0)), op.get("c1")
            r1 = view.shape[0] if r1 is None else int(r1)
            c1 = view.shape[1] if c1 is None else int(c1)
            region = view[r0:r1, c0:c1]
            if kind == "reset":
                m.W[n] = m.original[n].float().contiguous()
                m.modified.discard(n)
                touched.append(n)
                continue
            if kind == "set":
                for (r, c, v) in op["cells"]:
                    view[int(r), int(c)] = float(v)
            elif kind == "scale":
                region *= float(op["factor"])
            elif kind == "add":
                region += float(op["value"])
            elif kind == "zero":
                region.zero_()
            elif kind == "noise":
                region += torch.randn(region.shape, generator=g) * float(op.get("std", 0.1)) * region.std()
            elif kind == "sign_flip":
                region.neg_()
            elif kind == "shuffle":
                flat = region.flatten()
                region.copy_(flat[torch.randperm(flat.numel(), generator=g)].view_as(region))
            elif kind == "prune":
                # magnitude pruning: zero the smallest fraction of weights
                frac = float(op.get("fraction", 0.5))
                thr = region.abs().flatten().kthvalue(max(1, int(frac * region.numel()))).values
                region[region.abs() <= thr] = 0
            elif kind == "quantize":
                bits = int(op.get("bits", 8))
                qmax = 2 ** (bits - 1) - 1
                if w.dim() == 2:
                    sc = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
                else:
                    sc = w.abs().max().clamp_min(1e-12) / qmax
                w.copy_((w / sc).round().clamp(-qmax - 1, qmax) * sc)
            elif kind == "low_rank":
                if w.dim() != 2:
                    continue
                r = int(op.get("rank", 32))
                U, S, Vh = torch.linalg.svd(w, full_matrices=False)
                w.copy_((U[:, :r] * S[:r]) @ Vh[:r])
            elif kind == "transpose_swap":
                # swap two rows (e.g. two tokens' embeddings, or two neurons)
                a, b = int(op["a"]), int(op["b"])
                tmp = view[a].clone()
                view[a] = view[b]
                view[b] = tmp
            m.modified.add(n)
            touched.append(n)
        self.s.weights_changed()
        return {"touched": touched}

    # ----------------------------------------------------------------- training
    def scope_params(self, scope: str, layer: int | None):
        names = []
        for n in self.m.W:
            if scope == "all":
                names.append(n)
            elif scope == "embedding" and "embed" in n:
                names.append(n)
            elif scope == "norms" and "norm" in n:
                names.append(n)
            elif scope == "attention" and "self_attn" in n:
                names.append(n)
            elif scope == "mlp" and ".mlp." in n:
                names.append(n)
            elif scope == "layer" and layer is not None and f"layers.{layer}." in n:
                names.append(n)
            elif scope == "layer_mlp" and layer is not None and f"layers.{layer}.mlp" in n:
                names.append(n)
        return names

    def token_losses(self, ids: list[int]):
        T = len(ids)
        with torch.no_grad():
            out = self.m.forward(torch.tensor([ids]), torch.arange(T).float(), logits="all")
            lp = torch.log_softmax(out.logits[0, :-1], -1)
            loss = -lp.gather(1, torch.tensor(ids[1:])[:, None]).squeeze(1)
        return loss.tolist()

    def train(self, text: str, steps=10, lr=1e-4, scope="all", layer=None, optimizer="adam", only_last=False, prompt_text=None):
        tok = self.s.tok
        ids = tok.encode(text)
        prompt_len = len(tok.encode(prompt_text)) if prompt_text else 0
        if len(ids) < 2:
            return {"error": "need at least 2 tokens"}
        names = self.scope_params(scope, layer)
        if not names:
            return {"error": "no parameters in scope"}
        params = [self.m.W[n] for n in names]
        before = self.token_losses(ids)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr) if optimizer == "adam" else torch.optim.SGD(params, lr=lr)
        x = torch.tensor([ids])
        tgt = torch.tensor(ids[1:])
        mask = torch.ones(len(ids) - 1)
        if prompt_len:
            mask[: max(0, prompt_len - 1)] = 0
        if only_last:
            mask[:-1] = 0
        losses, gnorms = [], []
        t0 = time.time()
        try:
            with torch.enable_grad():
                for _ in range(int(steps)):
                    out = self.m.forward(x, torch.arange(len(ids)).float(), logits="all")
                    l = F.cross_entropy(out.logits[0, :-1], tgt, reduction="none")
                    loss = (l * mask).sum() / mask.sum()
                    opt.zero_grad()
                    loss.backward()
                    gnorms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None))))
                    opt.step()
                    losses.append(loss.item())
        finally:
            for p in params:
                p.requires_grad_(False)
                p.grad = None
        self.m.modified.update(names)
        self.s.weights_changed()
        after = self.token_losses(ids)
        return {
            "losses": losses, "grad_norms": gnorms, "before": before, "after": after,
            "tokens": [tok.text(i) for i in ids], "params": sum(self.m.W[n].numel() for n in names),
            "n_tensors": len(names), "seconds": time.time() - t0,
        }
