"""A from-scratch Llama-style transformer with a hook at every step of the forward pass.

Nothing here is hidden behind a library: weights are plain tensors in `Model.W`, and
`Model.forward` spells out every operation. Each intermediate value passes through
`hook(name, layer, tensor, slot)`, which may read it (capture) or replace it (intervene).

Hook names, in the order they happen inside one layer:
    embed (layer -1)      token embeddings                     [B, T, d]
    resid_pre             residual stream entering the layer   [B, T, d]
    q, k, v               projections (q, k after RoPE)        [B, T, heads, dh]
    scores                q·k / sqrt(dh), before masking       [B, H, T, S+T]
    pattern               softmax(scores)                      [B, H, T, S+T]
    z                     per-head weighted sum of values      [B, T, H, dh]
    attn_out              attention block output               [B, T, d]
    resid_mid             residual after attention             [B, T, d]
    act                   MLP neuron activations act(g)*u      [B, T, ff]
    mlp_out               MLP block output                     [B, T, d]
    resid_post            residual leaving the layer           [B, T, d]
    final (layer -1)      after the final RMSNorm              [B, T, d]
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ACTIVATIONS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "identity": lambda x: x,
}


def no_hook(name, layer, x, slot):
    return x


@dataclass
class ForwardOut:
    logits: torch.Tensor | None
    h: torch.Tensor  # residual after the last layer [B, T, d]
    hf: torch.Tensor  # after final norm [B, T, d]
    new_k: list = field(default_factory=list)  # per layer-slot [B, T, Hkv, dh]
    new_v: list = field(default_factory=list)
    embed_leaf: torch.Tensor | None = None


class Model:
    def __init__(self, path: str | Path):
        path = Path(path)
        self.path = path
        self.name = path.name
        self.cfg = json.loads((path / "config.json").read_text())
        c = self.cfg
        self.d = c["hidden_size"]
        self.H = c["num_attention_heads"]
        self.Hkv = c["num_key_value_heads"]
        self.dh = self.d // self.H
        self.L = c["num_hidden_layers"]
        self.ff = c["intermediate_size"]
        self.V = c["vocab_size"]
        self.tied = bool(c.get("tie_word_embeddings", True))
        sd = load_file(str(path / "model.safetensors"))
        self.original = {k: v.clone() for k, v in sd.items()}  # pristine copy (bf16)
        self.W = {k: v.float().contiguous() for k, v in sd.items()}
        self.modified: set[str] = set()
        self.version = 0  # bumps whenever weights or knobs change
        self.default_knobs = dict(
            rope_theta=float(c.get("rope_theta", 10000.0)),
            rope_scale=1.0,  # positions are divided by this (linear position interpolation)
            use_rope=True,
            rms_eps=float(c.get("rms_norm_eps", 1e-5)),
            attn_scale=1.0,  # multiplier on 1/sqrt(dh)
            act_fn=c.get("hidden_act", "silu"),
            final_norm=True,
            layer_norms=True,
            causal=True,
            layer_order=None,  # list of layer indices; None = 0..L-1
            unembed_scale=1.0,
        )
        self.knobs = dict(self.default_knobs)

    # ---- weights -------------------------------------------------------------
    def lw(self, i: int, part: str) -> torch.Tensor:
        return self.W[f"model.layers.{i}.{part}.weight"]

    @property
    def E(self) -> torch.Tensor:
        return self.W["model.embed_tokens.weight"]

    @property
    def U(self) -> torch.Tensor:
        return self.W.get("lm_head.weight", self.E)

    @property
    def norm_w(self) -> torch.Tensor:
        return self.W["model.norm.weight"]

    def order(self) -> list[int]:
        o = self.knobs.get("layer_order")
        return list(range(self.L)) if o is None else list(o)

    def param_count(self) -> int:
        return sum(v.numel() for v in self.W.values())

    # ---- building blocks -----------------------------------------------------
    def rmsnorm(self, x, w, enabled=True):
        if not enabled:
            return x
        eps = self.knobs["rms_eps"]
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def inv_freq(self) -> torch.Tensor:
        dh = self.dh
        return 1.0 / (self.knobs["rope_theta"] ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))

    def rope(self, pos: torch.Tensor):
        ang = (pos.float()[:, None] / self.knobs["rope_scale"]) * self.inv_freq()[None, :]
        cos, sin = ang.cos(), ang.sin()
        return torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)

    @staticmethod
    def apply_rope(x, cos, sin):
        # x [B, T, heads, dh]; rotate-half convention (non-interleaved), like HF Llama
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], -1)
        return x * cos[None, :, None, :] + rot * sin[None, :, None, :]

    # ---- the forward pass ----------------------------------------------------
    def forward(
        self,
        ids: torch.Tensor,  # [B, T]
        pos: torch.Tensor,  # [T]
        *,
        past_k: list | None = None,  # per layer-slot [Hkv, S, dh]
        past_v: list | None = None,
        past_visible: torch.Tensor | None = None,  # [S] bool
        key_visible: torch.Tensor | None = None,  # [T] or [B, T] bool
        hook=no_hook,
        start: int = 0,
        h0: torch.Tensor | None = None,
        logits: str = "last",  # 'last' | 'all' | 'none'
        grad_embeds: bool = False,
        weights: dict | None = None,  # override weight dict (for with/without comparisons)
    ) -> ForwardOut:
        W = weights or self.W
        kn = self.knobs
        B, T = ids.shape
        H, Hkv, dh = self.H, self.Hkv, self.dh
        order = self.order()
        act_fn = ACTIVATIONS.get(kn["act_fn"], F.silu)
        ln = kn["layer_norms"]

        def lw(i, part):
            return W[f"model.layers.{i}.{part}.weight"]

        embed_leaf = None
        if h0 is None:
            h = W["model.embed_tokens.weight"][ids]
            if grad_embeds:
                h = h.detach().requires_grad_(True)
                embed_leaf = h
            h = hook("embed", -1, h, -1)
        else:
            h = h0

        S = past_k[0].shape[1] if past_k else 0
        allow = torch.ones(B, T, S + T, dtype=torch.bool)
        if S and past_visible is not None:
            allow[:, :, :S] &= past_visible[None, None, :]
        if kn["causal"]:
            allow[:, :, S:] &= torch.tril(torch.ones(T, T, dtype=torch.bool))
        if key_visible is not None:
            kv_ = key_visible if key_visible.dim() == 2 else key_visible[None].expand(B, -1)
            allow[:, :, S:] &= kv_[:, None, :]
        allow[:, :, S:] |= torch.eye(T, dtype=torch.bool)[None]  # a token can always see itself
        neg_mask = ~allow[:, None]  # [B, 1, T, S+T]

        if kn["use_rope"]:
            cos, sin = self.rope(pos)
        scale = kn["attn_scale"] / math.sqrt(dh)
        new_k, new_v = [], []
        rep = H // Hkv

        for slot, li in enumerate(order):
            if slot < start:
                new_k.append(None)
                new_v.append(None)
                continue
            h = hook("resid_pre", li, h, slot)
            x = self.rmsnorm(h, lw(li, "input_layernorm"), ln)
            q = (x @ lw(li, "self_attn.q_proj").T).view(B, T, H, dh)
            k = (x @ lw(li, "self_attn.k_proj").T).view(B, T, Hkv, dh)
            v = (x @ lw(li, "self_attn.v_proj").T).view(B, T, Hkv, dh)
            if kn["use_rope"]:
                q = self.apply_rope(q, cos, sin)
                k = self.apply_rope(k, cos, sin)
            q = hook("q", li, q, slot)
            k = hook("k", li, k, slot)
            v = hook("v", li, v, slot)
            new_k.append(k)
            new_v.append(v)
            Kt, Vt = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)  # [B, Hkv, T, dh]
            if S:
                Kt = torch.cat([past_k[slot][None].expand(B, -1, -1, -1), Kt], 2)
                Vt = torch.cat([past_v[slot][None].expand(B, -1, -1, -1), Vt], 2)
            Ke = Kt.repeat_interleave(rep, dim=1)  # grouped-query attention: share K/V across heads
            Ve = Vt.repeat_interleave(rep, dim=1)
            scores = torch.einsum("bthd,bhsd->bhts", q, Ke) * scale
            scores = hook("scores", li, scores, slot)
            scores = scores.masked_fill(neg_mask, float("-inf"))
            pattern = torch.nan_to_num(torch.softmax(scores, -1), nan=0.0)
            pattern = hook("pattern", li, pattern, slot)
            z = torch.einsum("bhts,bhsd->bthd", pattern, Ve)
            z = hook("z", li, z, slot)
            attn_out = z.reshape(B, T, H * dh) @ lw(li, "self_attn.o_proj").T
            attn_out = hook("attn_out", li, attn_out, slot)
            h = h + attn_out
            h = hook("resid_mid", li, h, slot)
            x2 = self.rmsnorm(h, lw(li, "post_attention_layernorm"), ln)
            gate = x2 @ lw(li, "mlp.gate_proj").T
            up = x2 @ lw(li, "mlp.up_proj").T
            act = act_fn(gate) * up
            act = hook("act", li, act, slot)
            mlp_out = act @ lw(li, "mlp.down_proj").T
            mlp_out = hook("mlp_out", li, mlp_out, slot)
            h = h + mlp_out
            h = hook("resid_post", li, h, slot)

        hf = self.rmsnorm(h, W["model.norm.weight"], kn["final_norm"])
        hf = hook("final", -1, hf, -1)
        U = W.get("lm_head.weight", W["model.embed_tokens.weight"])
        out = None
        if logits == "last":
            out = (hf[:, -1] @ U.T) * kn["unembed_scale"]
        elif logits == "all":
            out = (hf @ U.T) * kn["unembed_scale"]
        return ForwardOut(out, h, hf, new_k, new_v, embed_leaf)

    # ---- helpers used by analysis -------------------------------------------
    def final_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Residual vector(s) -> logits through the final norm and unembedding (logit lens)."""
        return (self.rmsnorm(h, self.norm_w, self.knobs["final_norm"]) @ self.U.T) * self.knobs["unembed_scale"]

    def architecture(self) -> dict:
        d, H, Hkv, dh, ff, L, V = self.d, self.H, self.Hkv, self.dh, self.ff, self.L, self.V
        attn = d * H * dh + 2 * d * Hkv * dh + H * dh * d
        mlp = 3 * d * ff
        norms = 2 * d
        per_layer = attn + mlp + norms
        embed = V * d
        return dict(
            name=self.name,
            d_model=d, n_heads=H, n_kv_heads=Hkv, d_head=dh, d_ff=ff, n_layers=L, vocab=V,
            tied_embeddings=self.tied,
            params=dict(
                embedding=embed, attention_per_layer=attn, mlp_per_layer=mlp, norms_per_layer=norms,
                per_layer=per_layer, all_layers=per_layer * L, final_norm=d, total=self.param_count(),
            ),
            flops_per_token=2 * (per_layer * L + V * d),
            kv_bytes_per_token_fp32=2 * L * Hkv * dh * 4,
            kv_bytes_per_token_if_mha=2 * L * H * dh * 4,
            max_position_embeddings=self.cfg.get("max_position_embeddings"),
            rope_theta=self.cfg.get("rope_theta"),
        )
