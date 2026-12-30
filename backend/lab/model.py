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

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import moe as MOEMOD
from .events import EventEmitter, dtype_name, tensor_metrics
from .memory import model_weights
from .runner import ForwardContinuation, ForwardStep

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


def effective_dropout_prob(cfg: Mapping[str, Any] | None, dropout_prob: Any = None) -> float:
    """Resolve scalar training dropout probability (eval path never calls this for application)."""
    if dropout_prob is not None:
        if isinstance(dropout_prob, bool) or not isinstance(dropout_prob, (int, float)):
            raise ValueError("dropout_prob must be a finite number in [0, 1)")
        p = float(dropout_prob)
        if not math.isfinite(p) or p < 0.0 or p >= 1.0:
            raise ValueError("dropout_prob must be a finite number in [0, 1)")
        return p
    c = cfg if isinstance(cfg, Mapping) else {}
    vals = []
    for k in ("attention_dropout", "resid_pdrop", "embd_pdrop", "dropout", "attn_pdrop"):
        v = c.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and 0.0 <= float(v) < 1.0:
            vals.append(float(v))
    return max(vals) if vals else 0.0


def make_dropout_state(training: bool, dropout_prob: Any, dropout_seed: Any, capture: list | None) -> dict[str, Any] | None:
    if not training:
        return None
    return {
        "training": True,
        "prob": float(dropout_prob or 0.0),
        "seed": int(dropout_seed or 0),
        "stream": 0,
        "capture": capture if isinstance(capture, list) else None,
    }


def apply_dropout_state(x: torch.Tensor, site: str, layer: int, state: dict[str, Any] | None,
                        *, mask_out: list | None = None) -> torch.Tensor:
    """Apply deterministic scalar inverted dropout using a local generator (never global RNG)."""
    if state is None or not state.get("training") or float(state.get("prob") or 0.0) <= 0.0:
        return x
    p = float(state["prob"])
    if p <= 0.0:
        return x
    if p >= 1.0 or not math.isfinite(p):
        raise ValueError("dropout probability must be in [0, 1)")
    state["stream"] = int(state.get("stream", 0)) + 1
    stream = int(state["stream"])
    seed = (int(state.get("seed", 0)) + stream * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    keep = torch.rand(tuple(x.shape), generator=g, dtype=torch.float32) >= p
    mask = keep.to(device=x.device)
    if mask_out is not None:
        mask_out.append(mask)
    y = x * mask / (1.0 - p)
    cap = state.get("capture")
    if cap is not None:
        token_keep = None
        preview = None
        preview_dims = None
        if x.dim() >= 3:
            token_keep = mask.to(torch.float32).mean(dim=-1).detach().to("cpu").tolist()
            if int(x.shape[0]) > 0 and int(x.shape[1]) > 0:
                flat = mask[0, 0].reshape(-1)
                preview_dims = int(flat.numel())
                preview = [bool(v) for v in flat[:128].detach().to("cpu").tolist()]
        cap.append({
            "site": str(site), "layer": int(layer),
            "prob": float(p), "keep_prob": float(1.0 - p),
            "seed": int(state.get("seed", 0)), "stream": stream, "derived_seed": int(seed),
            "shape": [int(v) for v in x.shape],
            "kept": int(mask.sum().item()), "dropped": int(mask.numel() - int(mask.sum().item())),
            "total": int(mask.numel()),
            "token_keep_fraction": token_keep,
            "first_token_mask_preview": preview,
            "first_token_mask_dims": preview_dims,
            "scale": float(1.0 / (1.0 - p)),
            "formula": "y = x * mask / (1 - p), mask ~ Bernoulli(1 - p) using a local seeded generator",
        })
    return y


@dataclass
class ForwardOut:
    logits: torch.Tensor | None
    h: torch.Tensor  # residual after the last layer [B, T, d]
    hf: torch.Tensor  # after final norm [B, T, d]
    new_k: list = field(default_factory=list)  # per layer-slot [B, T, Hkv, dh]
    new_v: list = field(default_factory=list)
    embed_leaf: torch.Tensor | None = None


class Model:
    def __init__(
        self,
        path: str | Path,
        *,
        state_dict: Mapping[str, torch.Tensor] | None = None,
        model_info: Mapping[str, Any] | None = None,
    ):
        path = Path(path)
        self.path = path
        self.name = path.name
        raw_cfg = json.loads((path / "config.json").read_text())
        summary_cfg = (model_info or {}).get("config") if isinstance((model_info or {}).get("config"), Mapping) else {}
        # Keep raw config authoritative, filling normalized/defaulted fields from
        # the validated adapter summary when the checkpoint omitted them.
        self.cfg = dict(raw_cfg)
        for key, val in summary_cfg.items():
            if key not in self.cfg or self.cfg.get(key) is None:
                self.cfg[key] = copy.deepcopy(val) if isinstance(val, (dict, list)) else val
        c = self.cfg
        self.d = int(c["hidden_size"])
        self.H = int(c["num_attention_heads"])
        self.Hkv = int(c.get("num_key_value_heads", self.H))
        self.dh = self.d // self.H
        self.L = int(c["num_hidden_layers"])
        self.ff = int(c["intermediate_size"])
        self.V = int(c["vocab_size"])
        self.tied = bool(c.get("tie_word_embeddings", True))
        self.adapter_id = str((model_info or {}).get("adapter_id") or "smollm-llama")
        self.family = str((model_info or {}).get("family") or c.get("model_type") or "llama")
        self.model_id = (model_info or {}).get("id")
        self.model_fingerprint = (model_info or {}).get("fingerprint")
        self.variant_config = copy.deepcopy(summary_cfg.get("variant")) if isinstance(summary_cfg.get("variant"), Mapping) else {}
        self.variant_profile = str(
            summary_cfg.get("profile")
            or self.variant_config.get("profile")
            or ({"llama": "llama_like", "qwen2": "qwen2_biased", "mistral": "mistral_sliding_window"}.get(self.family, ""))
            or ""
        )
        self.tokenizer_template = summary_cfg.get("tokenizer_template") or self.variant_config.get("tokenizer_template")
        self.rope_scaling = copy.deepcopy(summary_cfg.get("rope_scaling")) if isinstance(summary_cfg, Mapping) else None
        self.rope_scale_default = float(summary_cfg.get("rope_scale", 1.0) or 1.0) if isinstance(summary_cfg, Mapping) else 1.0
        explicit_type = str(raw_cfg.get("model_type") or "").strip().lower()
        direct_profile = not summary_cfg and explicit_type in ("llama", "qwen2", "mistral")
        if direct_profile:
            raw_sc = raw_cfg.get("rope_scaling")
            if isinstance(raw_sc, Mapping) and str(raw_sc.get("rope_type", raw_sc.get("type"))).lower() == "linear":
                try:
                    fac = float(raw_sc.get("factor", 1.0))
                except Exception:
                    fac = 1.0
                if math.isfinite(fac) and fac > 0:
                    self.rope_scale_default = fac
                    self.rope_scaling = {"type": "linear", "rope_type": "linear", "factor": fac}
        if not math.isfinite(self.rope_scale_default) or self.rope_scale_default <= 0:
            self.rope_scale_default = 1.0
        raw_windows = summary_cfg.get("layer_windows") if isinstance(summary_cfg, Mapping) else None
        if raw_windows is None and direct_profile:
            raw_len = int(c["num_hidden_layers"]) if isinstance(c.get("num_hidden_layers"), int) else 0
            sw = raw_cfg.get("sliding_window")
            use_sw = raw_cfg.get("use_sliding_window")
            if explicit_type == "qwen2" and use_sw is True and isinstance(sw, int) and not isinstance(sw, bool) and sw > 0:
                max_w = raw_cfg.get("max_window_layers", raw_len)
                max_w = max_w if isinstance(max_w, int) and not isinstance(max_w, bool) else raw_len
                raw_windows = [int(sw) if i < max_w else None for i in range(raw_len)]
            elif explicit_type == "mistral" and isinstance(sw, int) and not isinstance(sw, bool) and sw > 0 and use_sw is not False:
                raw_windows = [int(sw)] * raw_len
        self.default_window_sizes = self._coerce_window_list(raw_windows, strict=False)
        max_pos = c.get("max_position_embeddings")
        self.position_context_limit = int(max_pos) if isinstance(max_pos, int) and not isinstance(max_pos, bool) and max_pos > 0 else None
        self.effective_position_limit = (
            int(math.floor(self.position_context_limit * self.rope_scale_default))
            if self.position_context_limit is not None else None
        )
        self.enforce_position_policy = (
            bool(summary_cfg.get("profile") or self.variant_config or direct_profile)
            and bool(self.family in ("llama", "qwen2", "mistral"))
        )
        self.prompt_truncation_policy = "reject"
        if state_dict is None:
            # Legacy direct construction (v1/tests). The registry adapter validates
            # local checkpoints before calling us with a pre-loaded state dict.
            single = path / "model.safetensors"
            if single.is_file():
                sd = load_file(str(single))
            else:
                idx_path = path / "model.safetensors.index.json"
                if not idx_path.is_file():
                    raise FileNotFoundError(f"no local safetensors weights in {path}")
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                shards = sorted(set((idx.get("weight_map") or {}).values()))
                sd = {}
                for shard in shards:
                    if not isinstance(shard, str) or "/" in shard or "\\" in shard or ".." in shard:
                        raise ValueError("unsafe shard filename in local checkpoint index")
                    part = load_file(str(path / shard))
                    for k, v in part.items():
                        if k in sd:
                            raise ValueError(f"duplicate tensor {k} across shards")
                        sd[k] = v
        else:
            sd = dict(state_dict)
        # original: as stored, never edited. W: the live float32 weights. Untouched parts of both are shared between
        # workspaces, and any write, from anywhere, gives this model its own copy of what it changes.
        self.original, self.W, self.weights_shared = model_weights(sd)
        self.modified: set[str] = set()
        self.norm_eps_overrides: dict[str, float] = {}
        self.version = 0  # bumps whenever weights or knobs change
        self.position_scheme = "rope"
        self.supports_rope = True
        self.supports_gate = True
        self.fused_qkv = False
        rope_theta = c.get("rope_theta", 10000.0)
        if not isinstance(summary_cfg, Mapping) or summary_cfg.get("rope_theta") is None:
            rope_theta = raw_cfg.get("rope_theta", 10000.0)
        else:
            rope_theta = summary_cfg["rope_theta"]
        act_default = str(c.get("hidden_act", "silu") or "silu")
        self.default_knobs = dict(
            rope_theta=float(rope_theta),
            rope_scale=self.rope_scale_default,  # positions are divided by this (linear position interpolation)
            use_rope=True,
            rms_eps=float(c.get("rms_norm_eps", 1e-5)),
            attn_scale=1.0,  # multiplier on 1/sqrt(dh)
            act_fn=act_default,
            final_norm=True,
            layer_norms=True,
            causal=True,
            layer_order=None,  # list of layer indices; None = 0..L-1
            graph=None,  # optional validated Surgery graph config (inactive when None)
            unembed_scale=1.0,
            embed_scale=1.0,  # optional multiplier applied to gathered rows before embed hooks
        )
        self.moe_cfg = None
        self.moe_layers: set[int] = set()
        raw_moe = self.cfg.get(MOEMOD.MOE_CONFIG_KEY) if isinstance(self.cfg, Mapping) else None
        if raw_moe is not None:
            norm_moe, moe_errors = MOEMOD.validate_moe_config(raw_moe, hidden_size=self.d, num_layers=self.L)
            if moe_errors or norm_moe is None:
                first_err = moe_errors[0] if moe_errors else {"message": "invalid glassbox_moe config"}
                raise ValueError(f"unsupported {MOEMOD.MOE_CONFIG_KEY} config: {first_err.get('message')}")
            self.moe_cfg = norm_moe
            self.moe_layers = set(int(x) for x in norm_moe["layers"])
            self.default_knobs.update({
                "moe_top_k": int(norm_moe["num_experts_per_tok"]),
                "moe_capacity_factor": float(norm_moe["capacity_factor"]),
                "moe_forced_expert": None,
                "moe_aux_weight": float(norm_moe["aux_loss_weight"]),
                "moe_router_coefficients": [0.0] * int(norm_moe["num_experts"]),
                "moe_overflow_policy": str(norm_moe["overflow_policy"]),
                "moe_renormalize": bool(norm_moe["renormalize"]),
            })
        self.knobs = copy.deepcopy(self.default_knobs)

    @staticmethod
    def _coerce_window_list(raw: Any, strict: bool = True) -> list[int | None]:
        """Normalize per-layer window sizes: None/0 = global, positive int = local."""
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            items = [raw]
        out: list[int | None] = []
        for idx, val in enumerate(items):
            if val is None or val == 0:
                out.append(None)
                continue
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                if strict:
                    raise ValueError(
                        f"layer window at index {idx} must be null/0 (global) or a positive integer; got {val!r}"
                    )
                out.append(None)
                continue
            if val > 1_048_576:
                if strict:
                    raise ValueError(f"layer window at index {idx} exceeds local limit 1048576")
                out.append(None)
                continue
            out.append(int(val))
        return out

    def resolve_layer_windows(self, knobs: Mapping[str, Any] | None = None, *, strict: bool = True) -> list[int | None]:
        """Effective per-layer sliding-window policy (runtime knob override or configured default)."""
        kn = self.knobs if knobs is None else knobs
        raw = kn.get("layer_windows") if isinstance(kn, Mapping) and "layer_windows" in kn else None
        override = raw is not None
        if raw is None:
            raw = getattr(self, "default_window_sizes", None)
        parsed = self._coerce_window_list(raw, strict=strict) if raw is not None else []
        if not parsed:
            return [None] * int(self.L)
        if len(parsed) != int(self.L):
            if strict:
                raise ValueError(f"layer_windows must contain exactly {int(self.L)} entries; got {len(parsed)}")
            parsed = (parsed + [None] * int(self.L))[: int(self.L)]
        return parsed

    def effective_layer_window(self, layer: int, knobs: Mapping[str, Any] | None = None) -> int | None:
        windows = self.resolve_layer_windows(knobs, strict=False)
        idx = int(layer)
        return windows[idx] if 0 <= idx < len(windows) else None

    def layer_window_policies(self, knobs: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Derived per-layer mask policy summary bound to the configured defaults/knobs."""
        kn = self.knobs if knobs is None else knobs
        raw_override = isinstance(kn, Mapping) and "layer_windows" in kn and kn.get("layer_windows") is not None
        configured = self._coerce_window_list(getattr(self, "default_window_sizes", None), strict=False)
        configured = (configured + [None] * int(self.L))[: int(self.L)] if configured else [None] * int(self.L)
        effective = self.resolve_layer_windows(kn, strict=False)
        out = []
        for i, (cfg_w, eff_w) in enumerate(zip(configured, effective)):
            out.append({
                "layer": i,
                "configured_window": cfg_w,
                "window": eff_w,
                "policy": "local" if eff_w else "global",
                "source": "runtime_override" if raw_override else "config",
                "mask": (
                    f"key_pos in [query_pos - {int(eff_w) - 1}, query_pos] ({int(eff_w)} keys including self)"
                    if eff_w else "global causal mask (all cached keys <= query_pos)"
                ),
            })
        return out

    def visible_key_indices(
        self,
        query_positions: Sequence[float],
        key_positions: Sequence[float],
        layer: int = 0,
        *,
        knobs: Mapping[str, Any] | None = None,
        causal: bool = True,
    ) -> list[list[int]]:
        """Authoritative local/global visibility predicate shared with the inspector."""
        window = self.effective_layer_window(layer, knobs)
        q = torch.tensor([float(x) for x in query_positions], dtype=torch.float32).reshape(-1, 1)
        k = torch.tensor([float(x) for x in key_positions], dtype=torch.float32).reshape(1, -1)
        allow = torch.ones(q.shape[0], k.shape[1], dtype=torch.bool)
        if window:
            allow &= (k >= q - (int(window) - 1)) & (k <= q)
        elif causal:
            allow &= (k <= q)
        if not causal and window is None:
            allow[:] = True
        return [[int(j) for j in row.nonzero(as_tuple=False).reshape(-1).tolist()] for row in allow]

    def simulation_copy(self, *, knobs: Mapping[str, Any] | None = None,
                        cache_window: Any = None) -> "Model":
        """Shallow copy sharing immutable weight tensors with independent knobs."""
        clone = copy.copy(self)
        clone.cfg = copy.deepcopy(self.cfg)
        clone.knobs = dict(self.knobs)
        if knobs:
            clone.knobs.update(copy.deepcopy(dict(knobs)))
        clone.norm_eps_overrides = dict(getattr(self, "norm_eps_overrides", {}) or {})
        clone.modified = set(getattr(self, "modified", set()) or set())
        return clone

    # ---- weights -------------------------------------------------------------
    def embed_weight_key(self) -> str:
        return "model.embed_tokens.weight"

    def unembed_weight_key(self, W: Mapping[str, torch.Tensor] | None = None) -> str:
        W = self.W if W is None else W
        return "lm_head.weight" if "lm_head.weight" in W else "model.embed_tokens.weight"

    def final_norm_weight_key(self) -> str:
        return "model.norm.weight"

    def final_norm_bias_key(self) -> str:
        return "model.norm.bias"

    def norm_gain_key(self, layer: int | None, part: str) -> str:
        if layer is None:
            return "model.norm.weight"
        if part in ("input_layernorm", "pre"):
            return f"model.layers.{int(layer)}.input_layernorm.weight"
        if part in ("post_attention_layernorm", "mid"):
            return f"model.layers.{int(layer)}.post_attention_layernorm.weight"
        if part in ("norm", "final"):
            return "model.norm.weight"
        return f"model.layers.{int(layer)}.{part}.weight"

    def norm_bias_key(self, layer: int | None, part: str) -> str:
        if layer is None:
            return "model.norm.bias"
        if part in ("input_layernorm", "pre"):
            return f"model.layers.{int(layer)}.input_layernorm.bias"
        if part in ("post_attention_layernorm", "mid"):
            return f"model.layers.{int(layer)}.post_attention_layernorm.bias"
        if part in ("norm", "final"):
            return "model.norm.bias"
        return f"model.layers.{int(layer)}.{part}.bias"

    def layer_weight_key(self, layer: int, canonical_part: str) -> str | None:
        return f"model.layers.{int(layer)}.{canonical_part}.weight"

    def layer_bias_key(self, layer: int, canonical_part: str) -> str | None:
        key = f"model.layers.{int(layer)}.{canonical_part}.bias"
        return key if key in self.W else None

    def layer_param_keys(self, layer: int) -> list[str]:
        prefix = f"model.layers.{int(layer)}."
        return sorted(k for k in self.W if k.startswith(prefix))

    def layer_tensor_shapes(self, layer: int) -> dict[str, list[int]]:
        return {k: list(self.W[k].shape) for k in self.layer_param_keys(layer)}

    def projection_spec(self, layer: int, projection: str, W: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any] | None:
        W = self.W if W is None else W
        if projection == "logits":
            key = self.unembed_weight_key(W)
            if key not in W:
                return None
            return {
                "projection": projection, "weight_key": key,
                "bias_key": "lm_head.bias" if "lm_head.bias" in W else None,
                "weight_view": W[key], "bias_view": W.get("lm_head.bias"),
                "stored_shape": list(W[key].shape), "stored_axes": ["vocab", "hidden"],
                "orientation": "row_out", "fused": False, "slice": None,
                "output_dim": int(W[key].shape[0]), "input_dim": int(W[key].shape[1]),
            }
        part_map = {
            "q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
            "o_proj": "self_attn.o_proj", "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
            "down_proj": "mlp.down_proj",
        }
        part = part_map.get(projection)
        if part is None:
            return None
        key = f"model.layers.{int(layer)}.{part}.weight"
        if key not in W:
            return None
        bkey = f"model.layers.{int(layer)}.{part}.bias"
        w = W[key]
        return {
            "projection": projection, "weight_key": key,
            "bias_key": bkey if bkey in W else None,
            "weight_view": w, "bias_view": W.get(bkey),
            "stored_shape": list(w.shape), "stored_axes": ["out", "in"],
            "orientation": "linear_out_in", "fused": False, "slice": None,
            "output_dim": int(w.shape[0]), "input_dim": int(w.shape[1]),
        }

    def projection_weight_key(self, layer: int, projection: str) -> str | None:
        spec = self.projection_spec(layer, projection)
        return None if spec is None else spec["weight_key"]

    def projection_bias_key(self, layer: int, projection: str) -> str | None:
        spec = self.projection_spec(layer, projection)
        return None if spec is None else spec.get("bias_key")

    def validate_positions_for_context(self, ctx: list[dict], pos_offset: int = 0) -> None:
        if not getattr(self, "enforce_position_policy", False):
            return None
        limit = getattr(self, "effective_position_limit", None)
        for i, t in enumerate(ctx or []):
            raw = t.get("pos") if isinstance(t, Mapping) else None
            val = float(i + int(pos_offset or 0)) if raw is None else raw
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"position at context index {i} must be a finite number (got {val!r})")
            val = float(val)
            if val < 0:
                raise ValueError(f"position at context index {i} must be non-negative (got {val})")
            if limit is not None and val >= limit:
                raise ValueError(
                    f"position {val:g} at context index {i} exceeds the configured absolute context limit "
                    f"[0, {int(limit)}) ({getattr(self, 'variant_profile', 'rotary')} profile)"
                )
        return None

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

    def graph_active(self, knobs=None) -> bool:
        kn = self.knobs if knobs is None else knobs
        g = kn.get("graph") if isinstance(kn, Mapping) else None
        return bool(isinstance(g, Mapping) and g.get("active", True) and isinstance(g.get("slots"), (list, tuple)))

    def graph_plan(self, knobs=None) -> list[dict[str, Any]]:
        """Resolve ordered execution slots to source layers and per-slot policies.

        The legacy v1 path uses ``layer_order`` and default options.  An active
        Surgery graph compiles its ordered slots into the same execution list,
        dropping explicitly bypassed slots while preserving source-weight reuse.
        """
        kn = self.knobs if knobs is None else knobs
        defaults = {
            "bypass": False,
            "attn_scale": 1.0,
            "mlp_scale": 1.0,
            "mask": "inherit",
            "activation": "inherit",
            "input_norm": "inherit",
            "post_norm": "inherit",
            "rope": "inherit",
            "rope_theta": None,
            "rope_scale": None,
        }
        g = kn.get("graph") if isinstance(kn, Mapping) else None
        if isinstance(g, Mapping) and g.get("active", True) and isinstance(g.get("slots"), (list, tuple)):
            plan: list[dict[str, Any]] = []
            seen: dict[int, int] = {}
            for raw_idx, raw in enumerate(g.get("slots") or []):
                if not isinstance(raw, Mapping):
                    continue
                if bool(raw.get("bypass", False)):
                    continue
                source = int(raw.get("source", 0))
                occ = seen.get(source, 0)
                seen[source] = occ + 1
                entry: dict[str, Any] = {
                    "slot": len(plan),
                    "slot_id": str(raw.get("id") or f"slot-{raw_idx}"),
                    "source": source,
                    "occurrence": occ,
                }
                for key, dv in defaults.items():
                    val = raw.get(key, dv)
                    entry[key] = dv if val is None and key != "rope_theta" and key != "rope_scale" else val
                plan.append(entry)
            return plan
        o = kn.get("layer_order") if isinstance(kn, Mapping) else None
        order = list(range(self.L)) if o is None else [int(x) for x in list(o)]
        plan = []
        seen = {}
        for idx, source in enumerate(order):
            occ = seen.get(source, 0)
            seen[source] = occ + 1
            plan.append({
                "slot": idx,
                "slot_id": f"v1-slot-{idx}",
                "source": int(source),
                "occurrence": occ,
                **defaults,
            })
        return plan

    def order(self, knobs=None) -> list[int]:
        return [int(p["source"]) for p in self.graph_plan(knobs)]

    def param_count(self) -> int:
        return sum(v.numel() for v in self.W.values())

    # ---- building blocks -----------------------------------------------------
    def norm_kind(self) -> str:
        """Architecture normalization kind inferred from config / declared weights.

        RMSNorm is the default for Llama-style models. LayerNorm is only enabled
        when the model actually declares it (config flag/type or bias weights);
        this keeps unsupported mean subtraction and bias out of RMSNorm models.
        """
        c = self.cfg if isinstance(getattr(self, "cfg", None), Mapping) else {}
        for key in ("norm_type", "normalization", "layernorm_type", "layer_norm_type"):
            val = c.get(key)
            if isinstance(val, str):
                v = val.strip().lower().replace("-", "_")
                if v in ("layernorm", "layer_norm", "ln"):
                    return "layernorm"
                if v in ("rmsnorm", "rms_norm", "rms"):
                    return "rmsnorm"
        if bool(c.get("layer_norm", False)) or bool(c.get("use_layernorm", False)):
            return "layernorm"
        W = getattr(self, "W", {}) or {}
        for k in W.keys():
            ks = str(k)
            if ks == "model.norm.bias" or ks.endswith("layernorm.bias") or ks.endswith("_layernorm.bias"):
                return "layernorm"
        return "rmsnorm"

    def norm_bias(self, layer: int | None, part: str, W: Mapping | None = None):
        W = self.W if W is None else W
        if self.norm_kind() != "layernorm":
            return None
        return W.get(self.norm_bias_key(layer, part))

    def norm_forward(self, x, w, bias=None, *, kind=None, eps=None, enabled=True):
        """Normalization sheared by Model._forward_sequence and the norm inspector.

        RMSNorm keeps the exact original expression/order. LayerNorm (mean
        subtraction + bias) is only selected for a LayerNorm-supported model.
        """
        if not enabled:
            return x
        eps = self.knobs["rms_eps"] if eps is None else float(eps)
        kind = self.norm_kind() if kind is None else str(kind)
        if kind == "layernorm":
            mean = x.mean(-1, keepdim=True)
            xc = x - mean
            var = xc.pow(2).mean(-1, keepdim=True)
            y = xc * torch.rsqrt(var + eps)
            if w is not None:
                y = y * w
            if bias is not None:
                y = y + bias
            return y
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rmsnorm(self, x, w, enabled=True):
        if not enabled:
            return x
        eps = self.knobs["rms_eps"]
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def inv_freq(self, knobs=None):
        kn = self.knobs if knobs is None else knobs
        dh = self.dh
        return 1.0 / (kn["rope_theta"] ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))

    def rope(self, pos: torch.Tensor, knobs=None):
        kn = self.knobs if knobs is None else knobs
        ang = (pos.float()[:, None] / kn["rope_scale"]) * self.inv_freq(kn)[None, :]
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
    def _forward_sequence(
        self,
        ids: torch.Tensor,  # [B, T]
        pos: torch.Tensor,  # [T]
        *,
        past_k: list | None = None,  # per layer-slot [Hkv, S, dh]
        past_v: list | None = None,
        past_visible: torch.Tensor | None = None,  # [S] bool
        key_visible: torch.Tensor | None = None,  # [T] or [B, T] bool
        past_positions: torch.Tensor | None = None,  # absolute positions of cached keys [S]
        hook=no_hook,
        start: int = 0,
        h0: torch.Tensor | None = None,
        logits: str = "last",  # 'last' | 'all' | 'none'
        grad_embeds: bool = False,
        weights: dict | None = None,  # override weight dict (for with/without comparisons)
        event_sink=None,  # opt-in versioned metadata sink (off by default)
        event_ctx: dict | None = None,  # run/branch/revision/token UID descriptors
        step_addresses: bool = True,
        step_metrics: bool = False,
        step_probe=None,
        value_edit=None,  # isolated counterfactual child-run boundary edit hook
        knobs=None,  # optional candidate knobs override (never mutates self.knobs)
        norm_eps_overrides=None,  # optional per-path/slot epsilon overrides for inspection/counterfactuals
        input_edit=None,  # optional isolated counterfactual hook at linear-map inputs (matrix product inspector)
        moe_capture=None,  # optional list collecting per-layer MoE routing tensors/metadata
        training: bool = False,  # opt-in train-mode dropout (eval default unchanged)
        dropout_prob: float | None = None,
        dropout_seed: int | None = None,
        dropout_capture: list | None = None,
        backward_capture=None,  # opt-in ticket-44 reverse-trace capture (off by default)
    ):
        """Yield after every real operation boundary; return ForwardOut when drained.

        This one generator powers both ``forward`` (fast drain, no stored step
        history) and ``start_forward`` (stepped continuation).  A paused
        generator keeps all live tensors in its frame; nothing is executed
        until the next ``next()``.
        """
        W = weights or self.W
        kn = dict(self.knobs)
        if knobs:
            kn.update(knobs)
        _drop_state = make_dropout_state(bool(training), effective_dropout_prob(self.cfg, dropout_prob), dropout_seed, dropout_capture) if training else None
        _bc = backward_capture
        B, T = ids.shape
        if ids.numel():
            lo_id = int(ids.min().item())
            hi_id = int(ids.max().item())
            if lo_id < 0 or hi_id >= int(self.V):
                raise ValueError(f"token ids must be in [0, {int(self.V)}); got range [{lo_id}, {hi_id}]")
        H, Hkv, dh = self.H, self.Hkv, self.dh
        plan = self.graph_plan(kn)
        order = [int(p["source"]) for p in plan]
        has_mask_override = any(str(p.get("mask", "inherit")) != "inherit" for p in plan)
        layer_windows = self.resolve_layer_windows(kn, strict=True)
        any_local_window = any(w is not None for w in layer_windows)
        has_rope_override = any(
            str(p.get("rope", "inherit")) != "inherit"
            or p.get("rope_theta") is not None
            or p.get("rope_scale") is not None
            for p in plan
        )
        act_fn = ACTIVATIONS.get(kn["act_fn"], F.silu)
        ln = kn["layer_norms"]
        emitter = EventEmitter(self, ids, pos, event_sink, event_ctx) if (event_sink is not None or step_addresses or step_metrics or _bc is not None) else None
        stepped = bool(step_addresses or _bc is not None)
        step_index = 0

        def lw(i, part):
            return W[f"model.layers.{i}.{part}.weight"]

        norm_kind = self.norm_kind() if hasattr(self, "norm_kind") else "rmsnorm"
        layer_norm_bias_enabled = norm_kind == "layernorm"

        def lwb(i, part):
            if not layer_norm_bias_enabled:
                return None
            return W.get(f"model.layers.{i}.{part}.bias")

        def fbias():
            if not layer_norm_bias_enabled:
                return None
            return W.get("model.norm.bias")

        eps_ov: dict[str, Any] = dict(getattr(self, "norm_eps_overrides", {}) or {})
        if norm_eps_overrides:
            eps_ov.update({str(k): v for k, v in dict(norm_eps_overrides).items()})

        def eps_for(phase: str, slot_i: int, li_i: int) -> float:
            for key in (f"{phase}:{slot_i}", f"{phase}:{li_i}", phase):
                val = eps_ov.get(key)
                if val is not None:
                    return float(val)
            return float(kn["rms_eps"])

        def row_uid_list(row_tokens=None):
            uids: list[int] = []
            if emitter is not None:
                idxs = list(range(T)) if row_tokens is None else [int(t) for t in row_tokens]
                seen: set[int] = set()
                for b in range(B):
                    for t in idxs:
                        if 0 <= t < T:
                            u = int(emitter.uids[b][t])
                            if u not in seen:
                                seen.add(u)
                                uids.append(u)
            return uids

        def apply_value_edit(operation, tensor, axes, *, slot, source_layer, occurrence, timing, row_tokens=None):
            if value_edit is None or not callable(value_edit):
                return tensor, None
            info = {
                "operation": str(operation),
                "slot": int(slot),
                "source_layer": int(source_layer),
                "occurrence": int(occurrence),
                "timing": str(timing),
                "axes": tuple(str(a) for a in axes),
                "shape": tuple(int(n) for n in tensor.shape),
                "dtype": dtype_name(tensor),
                "token_uids": tuple(row_uid_list(row_tokens)),
            }
            result = value_edit(info, tensor)
            meta = None
            if isinstance(result, tuple) and len(result) == 2:
                result, meta = result
            if result is None or result is tensor:
                return tensor, meta
            if not isinstance(result, torch.Tensor):
                raise TypeError("value_edit must return a torch.Tensor or (torch.Tensor, metadata)")
            if tuple(result.shape) != tuple(tensor.shape):
                raise ValueError("value_edit must preserve tensor shape")
            return result, meta

        def merge_edit_meta(pre, post):
            items = []
            if pre:
                items.append({"timing": "before", "meta": copy.deepcopy(pre)})
            if post:
                items.append({"timing": "after", "meta": copy.deepcopy(post)})
            return {"hook_edits": items} if items else None

        def make_step(operation, tensor, axes, *, slot, source_layer, occurrence, address, row_tokens=None, edit_meta=None, input_parents=(), details=None):
            nonlocal step_index
            step_index += 1
            uids = row_uid_list(row_tokens)
            metrics = None
            if step_metrics:
                try:
                    metrics = tensor_metrics(tensor, axes)
                except Exception:
                    metrics = None
            rank_probes = None
            if step_probe is not None:
                try:
                    probed = step_probe(
                        str(operation), tensor,
                        {
                            "slot": int(slot),
                            "source_layer": int(source_layer),
                            "occurrence": int(occurrence),
                            "address": address,
                            "index": step_index,
                            "input_parents": tuple(str(p) for p in input_parents if p),
                            "details": copy.deepcopy(details) if isinstance(details, dict) else None,
                            "axes": tuple(str(a) for a in axes),
                            "shape": tuple(int(n) for n in tensor.shape),
                            "token_uids": tuple(uids),
                            "metrics": metrics,
                        },
                    )
                    if isinstance(probed, dict) and probed:
                        rank_probes = probed
                except Exception:
                    rank_probes = None
            return ForwardStep(
                index=step_index,
                operation=str(operation),
                slot=int(slot),
                source_layer=int(source_layer),
                occurrence=int(occurrence),
                address=address,
                dtype=dtype_name(tensor),
                axes=tuple(str(a) for a in axes),
                shape=tuple(int(n) for n in tensor.shape),
                input_parents=tuple(str(p) for p in input_parents if p),
                token_uids=tuple(uids),
                metrics=metrics,
                rank_probes=rank_probes,
                edit=copy.deepcopy(edit_meta) if edit_meta else None,
            )

        def op(operation, tensor, axes, *, slot=-1, source_layer=-1, occurrence=0,
               input_parents=(), row_tokens=None, details=None):
            tensor, edit_meta = apply_value_edit(
                operation, tensor, axes, slot=slot, source_layer=source_layer,
                occurrence=occurrence, timing="after", row_tokens=row_tokens,
            )
            event_details = details
            if edit_meta:
                event_details = {**dict(details or {}), "edit": copy.deepcopy(edit_meta)}
            addr = None
            if emitter is not None:
                if emitter.active:
                    addr = emitter.emit(
                        operation, tensor, axes,
                        slot=slot, source_layer=source_layer, occurrence=occurrence,
                        input_parents=input_parents, row_tokens=row_tokens, details=event_details,
                    )
                elif stepped:
                    addr = emitter.address(
                        operation, tensor, axes,
                        slot=slot, source_layer=source_layer, occurrence=occurrence,
                        row_tokens=row_tokens,
                    )
            step = make_step(
                operation, tensor, axes,
                slot=slot, source_layer=source_layer, occurrence=occurrence, address=addr,
                row_tokens=row_tokens, edit_meta=edit_meta or None,
                input_parents=input_parents, details=details,
            ) if stepped else None
            return tensor, addr, step

        def hooked(name, li, x, slot, axes, input_parents, occurrence, source_layer=None, details=None, row_tokens=None):
            sl = li if source_layer is None else source_layer
            addr = None
            x, pre_edit = apply_value_edit(
                name, x, axes, slot=slot, source_layer=sl, occurrence=occurrence,
                timing="before", row_tokens=row_tokens,
            )
            if pre_edit:
                details = {**dict(details or {}), "edit_before_hook": copy.deepcopy(pre_edit)}
            if emitter is not None and emitter.active:
                before = emitter.info(x, "pre_intervention")
                y = hook(name, li, x, slot)
                y, post_edit = apply_value_edit(
                    name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence,
                    timing="after", row_tokens=row_tokens,
                )
                if post_edit:
                    details = {**dict(details or {}), "edit_after_hook": copy.deepcopy(post_edit)}
                take = getattr(hook, "take_provenance", None)
                prov = take() if callable(take) else None
                after = emitter.info(y, "post_intervention")
                addr = emitter.emit(
                    name, y, axes,
                    slot=slot, source_layer=sl, occurrence=occurrence,
                    input_parents=input_parents, details=details,
                    intervention={
                        "before": before,
                        "after": after,
                        "changed": before["fingerprint"] != after["fingerprint"],
                        "applied": (prov or {}).get("applied", []),
                        "hook": name,
                    },
                )
            else:
                y = hook(name, li, x, slot)
                y, post_edit = apply_value_edit(
                    name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence,
                    timing="after", row_tokens=row_tokens,
                )
                if emitter is not None and stepped:
                    addr = emitter.address(
                        name, y, axes,
                        slot=slot, source_layer=sl, occurrence=occurrence,
                    )
            step = make_step(
                name, y, axes,
                slot=slot, source_layer=sl, occurrence=occurrence, address=addr,
                row_tokens=row_tokens, edit_meta=merge_edit_meta(pre_edit, post_edit),
                input_parents=input_parents, details=details,
            ) if stepped else None
            return y, addr, step

        def linear_input(operation, x, li_i, slot_i, occurrence, axes, row_tokens=None):
            if input_edit is None or not callable(input_edit):
                return x
            info = {
                "operation": str(operation),
                "slot": int(slot_i),
                "source_layer": int(li_i),
                "occurrence": int(occurrence),
                "timing": "before",
                "axes": tuple(str(a) for a in axes),
                "shape": tuple(int(n) for n in x.shape),
                "dtype": dtype_name(x),
                "token_uids": tuple(row_uid_list(row_tokens)),
            }
            if row_tokens is not None:
                info["row_tokens"] = tuple(int(t) for t in row_tokens)
            result = input_edit(info, x)
            if isinstance(result, tuple) and len(result) == 2:
                result = result[0]
            if result is None or result is x:
                return x
            if not isinstance(result, torch.Tensor):
                raise TypeError("input_edit must return a torch.Tensor or None")
            if tuple(result.shape) != tuple(x.shape):
                raise ValueError("input_edit must preserve tensor shape")
            return result

        def linear_out(operation, x, li_i, part, slot_i, occurrence, *, scale=1.0, row_tokens=None):
            # Authoritative gather-free linear map: X @ W.T (+ optional stored bias) * optional scale.
            y = x @ lw(li_i, part).T
            bias = W.get(f"model.layers.{li_i}.{part}.bias")
            if bias is not None:
                y = y + bias
            if float(scale) != 1.0:
                y = y * float(scale)
            return y

        embed_leaf = None
        a_last = None
        if h0 is None:
            h = W["model.embed_tokens.weight"][ids]
            if grad_embeds:
                h = h.detach().requires_grad_(True)
                embed_leaf = h
            embed_scale = float(kn.get("embed_scale", 1.0))
            if embed_scale != 1.0:
                h = h * embed_scale
            h, a_last, _st = hooked(
                "embed", -1, h, -1, ["batch", "token", "hidden"], [], 0,
                source_layer=-1, details={"grad_embeds": bool(grad_embeds), "embedding_scale": embed_scale},
            )
            if stepped: yield _st
            if _drop_state is not None and _drop_state.get("prob", 0.0) > 0.0:
                _embed_parent = a_last
                _embed_h_pre = h
                _mask_box: list = [] if _bc is not None else []
                h = apply_dropout_state(h, "embed_dropout", -1, _drop_state, mask_out=_mask_box if _bc is not None else None)
                if _bc is not None and _mask_box:
                    _cap_list = _drop_state.get("capture")
                    _cap = copy.deepcopy(_cap_list[-1]) if isinstance(_cap_list, list) and _cap_list else None
                    a_last = _bc.record_extra(
                        operation="embed_dropout", tensor=h, parent_address=_embed_parent,
                        meta={
                            "slot": -1, "source_layer": -1, "occurrence": 0,
                            "axes": ["batch", "token", "hidden"], "shape": [int(n) for n in h.shape],
                            "details": {
                                "site": "embed_dropout", "layer": -1,
                                "prob": float(_drop_state.get("prob") or 0.0),
                                "seed": int(_drop_state.get("seed") or 0),
                                "stream": int(_drop_state.get("stream") or 0),
                                "scale": float(1.0 / (1.0 - float(_drop_state.get("prob") or 0.0))),
                                "capture": _cap,
                            },
                        },
                        mask=_mask_box[0],
                    )
                else:
                    a_last = None
        else:
            h = h0

        S = past_k[0].shape[1] if past_k else 0
        pos_t = pos if isinstance(pos, torch.Tensor) else torch.tensor(pos, dtype=torch.float32)
        q_positions = pos_t.detach().to("cpu").float().reshape(-1)
        key_positions = None
        if any_local_window or past_positions is not None:
            if past_positions is not None:
                past_pos_t = torch.as_tensor(past_positions, dtype=torch.float32).detach().to("cpu").reshape(-1)
                if past_pos_t.numel() != S:
                    raise ValueError(f"past_positions must contain {S} entries for the cached keys; got {past_pos_t.numel()}")
            else:
                past_pos_t = torch.arange(S, dtype=torch.float32)
            if q_positions.numel() != T:
                q_positions = torch.arange(int(q_positions.numel() if q_positions.numel() else 0), dtype=torch.float32)
            key_positions = torch.cat([past_pos_t, q_positions], dim=0)

        def make_allow(causal_flag: bool, window: int | None = None) -> torch.Tensor:
            a = torch.ones(B, T, S + T, dtype=torch.bool)
            if S and past_visible is not None:
                a[:, :, :S] &= past_visible[None, None, :]
            if causal_flag:
                a[:, :, S:] &= torch.tril(torch.ones(T, T, dtype=torch.bool))
            if key_visible is not None:
                kv_ = key_visible if key_visible.dim() == 2 else key_visible[None].expand(B, -1)
                a[:, :, S:] &= kv_[:, None, :]
            if window:
                if key_positions is None:
                    raise RuntimeError("local window mask requires absolute key positions")
                qp = q_positions.reshape(T, 1)
                kp = key_positions.reshape(1, S + T)
                local = (kp >= qp - (int(window) - 1)) & (kp <= qp)
                a &= local[None, :, :]
            a[:, :, S:] |= torch.eye(T, dtype=torch.bool)[None]  # a token can always see itself
            return a

        allow = make_allow(bool(kn["causal"]))
        neg_mask = ~allow[:, None]  # [B, 1, T, S+T]
        if not has_mask_override:
            base_mask_details = {
                "causal": bool(kn["causal"]),
                "past_len": int(S),
                "has_past_visible": past_visible is not None,
                "has_key_visible": key_visible is not None,
            }
            if any_local_window:
                base_mask_details["layer_windows"] = list(layer_windows)
            # When every layer is local, each slot emits its own mask_setup below.
            if not any_local_window:
                neg_mask, a_mask_setup, _st = op(
                    "mask_setup", neg_mask, ["batch", "head_broadcast", "query", "key"],
                    details=base_mask_details,
                )
                if stepped: yield _st

        cos = sin = None
        rope_details = {"rope_theta": float(kn["rope_theta"]), "rope_scale": float(kn["rope_scale"])}
        if not has_rope_override and kn["use_rope"]:
            cos, sin = self.rope(pos, kn)
            cos, _, _st = op(
                "position_setup", cos, ["position", "d_head"],
                details=rope_details,
            )
            if stepped: yield _st
        scale = kn["attn_scale"] / math.sqrt(dh)
        new_k, new_v = [], []
        rep = H // Hkv

        for slot, sc in enumerate(plan):
            li = int(sc["source"])
            occ = int(sc["occurrence"])
            if slot < start:
                new_k.append(None)
                new_v.append(None)
                continue
            slot_mask_policy = str(sc.get("mask", "inherit"))
            if slot_mask_policy == "causal":
                slot_causal = True
            elif slot_mask_policy == "noncausal":
                slot_causal = False
            else:
                slot_causal = bool(kn["causal"])
            slot_window = layer_windows[li] if 0 <= li < len(layer_windows) else None
            if has_mask_override or any_local_window or slot_window is not None:
                slot_allow = make_allow(slot_causal, slot_window)
                slot_neg_mask = ~slot_allow[:, None]
                slot_mask_details = {
                    "causal": bool(slot_causal),
                    "past_len": int(S),
                    "has_past_visible": past_visible is not None,
                    "has_key_visible": key_visible is not None,
                    "policy": slot_mask_policy,
                    "mask_kind": "local_sliding_window" if slot_window is not None else "global_causal",
                    "layer_window": slot_window,
                }
                if slot_window is not None:
                    slot_mask_details["window"] = int(slot_window)
                    slot_mask_details["receptive_field_including_query"] = int(slot_window)
                    slot_mask_details["rule"] = (
                        f"key_pos >= query_pos - {int(slot_window) - 1} and key_pos <= query_pos"
                    )
                slot_neg_mask, _a_ms, _st = op(
                    "mask_setup", slot_neg_mask, ["batch", "head_broadcast", "query", "key"],
                    slot=slot, source_layer=li, occurrence=occ,
                    details=slot_mask_details,
                )
                if stepped: yield _st
            else:
                slot_neg_mask = neg_mask
            if has_rope_override:
                slot_rope_policy = str(sc.get("rope", "inherit"))
                if slot_rope_policy == "on":
                    slot_use_rope = True
                elif slot_rope_policy == "off":
                    slot_use_rope = False
                else:
                    slot_use_rope = bool(kn["use_rope"])
                slot_rope_theta = float(sc["rope_theta"]) if sc.get("rope_theta") is not None else float(kn["rope_theta"])
                slot_rope_scale = float(sc["rope_scale"]) if sc.get("rope_scale") is not None else float(kn["rope_scale"])
                slot_rope_details = {"rope_theta": slot_rope_theta, "rope_scale": slot_rope_scale}
                if slot_use_rope:
                    slot_rope_kn = dict(kn)
                    slot_rope_kn["rope_theta"] = slot_rope_theta
                    slot_rope_kn["rope_scale"] = slot_rope_scale
                    slot_cos, slot_sin = self.rope(pos, slot_rope_kn)
                    slot_cos, _, _st = op(
                        "position_setup", slot_cos, ["position", "d_head"],
                        slot=slot, source_layer=li, occurrence=occ,
                        details=slot_rope_details,
                    )
                    if stepped: yield _st
                else:
                    slot_cos = slot_sin = None
            else:
                slot_use_rope = bool(kn["use_rope"])
                slot_cos, slot_sin = cos, sin
                slot_rope_details = rope_details
            slot_attn_scale = float(sc.get("attn_scale", 1.0))
            slot_mlp_scale = float(sc.get("mlp_scale", 1.0))
            slot_act_key = str(sc.get("activation", "inherit"))
            slot_act_name = str(kn["act_fn"]) if slot_act_key == "inherit" else slot_act_key
            slot_act_fn = ACTIVATIONS.get(slot_act_name, act_fn)
            slot_in_norm_in = sc.get("input_norm", "inherit")
            slot_in_norm = ln if slot_in_norm_in == "inherit" else bool(slot_in_norm_in)
            slot_post_norm_in = sc.get("post_norm", "inherit")
            slot_post_norm = ln if slot_post_norm_in == "inherit" else bool(slot_post_norm_in)
            h, a_rpre, _st = hooked(
                "resid_pre", li, h, slot, ["batch", "token", "hidden"],
                [a_last], occ, details={"slot": slot, "layer_order_len": len(order)},
            )
            if stepped: yield _st
            a_last = a_rpre
            eps_pre = eps_for("pre", slot, li)
            x = self.norm_forward(h, lw(li, "input_layernorm"), lwb(li, "input_layernorm"), kind=norm_kind, eps=eps_pre, enabled=slot_in_norm)
            if slot_in_norm:
                x, a_x, _st = op(
                    "input_norm", x, ["batch", "token", "hidden"],
                    slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_rpre], details={"eps": eps_pre},
                )
                if stepped: yield _st
                a_x_in = a_x
            else:
                a_x_in = a_rpre

            # Q completes (projection, reshape, rotation, hook) before K starts,
            # so pausing after any Q boundary genuinely precedes K execution.
            q_proj = linear_out(
                "q_proj", linear_input("q_proj", x, li, slot, occ, ["batch", "token", "hidden"]),
                li, "self_attn.q_proj", slot, occ,
            )
            q_proj, a_qp, _st = op(
                "q_proj", q_proj, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x_in],
            )
            if stepped: yield _st
            q = q_proj.view(B, T, H, dh)
            q, a_qs, _st = op(
                "q_reshape", q, ["batch", "token", "head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_qp],
            )
            if stepped: yield _st
            if slot_use_rope:
                q = self.apply_rope(q, slot_cos, slot_sin)
                q, a_qr, _st = op(
                    "rope_q", q, ["batch", "token", "head", "d_head"],
                    slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_qs], details=slot_rope_details,
                )
                if _bc is not None and a_qr is not None:
                    _bc.annotate(a_qr, rope_cos=slot_cos, rope_sin=slot_sin)
                if stepped: yield _st
            else:
                a_qr = a_qs
            q, a_q, _st = hooked(
                "q", li, q, slot, ["batch", "token", "head", "d_head"], [a_qr], occ,
            )
            if stepped: yield _st

            k_proj = linear_out(
                "k_proj", linear_input("k_proj", x, li, slot, occ, ["batch", "token", "hidden"]),
                li, "self_attn.k_proj", slot, occ,
            )
            k_proj, a_kp, _st = op(
                "k_proj", k_proj, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x_in],
            )
            if stepped: yield _st
            k = k_proj.view(B, T, Hkv, dh)
            k, a_ks, _st = op(
                "k_reshape", k, ["batch", "token", "kv_head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_kp],
            )
            if stepped: yield _st
            if slot_use_rope:
                k = self.apply_rope(k, slot_cos, slot_sin)
                k, a_kr, _st = op(
                    "rope_k", k, ["batch", "token", "kv_head", "d_head"],
                    slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_ks], details=slot_rope_details,
                )
                if _bc is not None and a_kr is not None:
                    _bc.annotate(a_kr, rope_cos=slot_cos, rope_sin=slot_sin)
                if stepped: yield _st
            else:
                a_kr = a_ks
            k, a_k, _st = hooked(
                "k", li, k, slot, ["batch", "token", "kv_head", "d_head"], [a_kr], occ,
            )
            if stepped: yield _st

            v_proj = linear_out(
                "v_proj", linear_input("v_proj", x, li, slot, occ, ["batch", "token", "hidden"]),
                li, "self_attn.v_proj", slot, occ,
            )
            v_proj, a_vp, _st = op(
                "v_proj", v_proj, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x_in],
            )
            if stepped: yield _st
            v = v_proj.view(B, T, Hkv, dh)
            v, a_vs, _st = op(
                "v_reshape", v, ["batch", "token", "kv_head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_vp],
            )
            if stepped: yield _st
            v, a_v, _st = hooked(
                "v", li, v, slot, ["batch", "token", "kv_head", "d_head"], [a_vs], occ,
            )
            if stepped: yield _st
            new_k.append(k)
            new_v.append(v)
            k, a_wk, _st = op(
                "cache_write_k", k, ["batch", "token", "kv_head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_k], details={"staged": "kv_cache"},
            )
            if stepped: yield _st
            v, a_wv, _st = op(
                "cache_write_v", v, ["batch", "token", "kv_head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_v], details={"staged": "kv_cache"},
            )
            if stepped: yield _st
            new_k[-1] = k
            new_v[-1] = v
            Kt = k.permute(0, 2, 1, 3)  # [B, Hkv, T, dh]
            Kt, a_kt, _st = op(
                "k_permute", Kt, ["batch", "kv_head", "token", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_k],
            )
            if stepped: yield _st
            Vt = v.permute(0, 2, 1, 3)  # [B, Hkv, T, dh]
            Vt, a_vt, _st = op(
                "v_permute", Vt, ["batch", "kv_head", "token", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_v],
            )
            if stepped: yield _st
            if S:
                Kt = torch.cat([past_k[slot][None].expand(B, -1, -1, -1), Kt], 2)
                Kt, a_kt, _st = op(
                    "cache_read_k", Kt, ["batch", "kv_head", "key", "d_head"],
                    slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_kt], details={"past_len": int(S)},
                )
                if stepped: yield _st
                Vt = torch.cat([past_v[slot][None].expand(B, -1, -1, -1), Vt], 2)
                Vt, a_vt, _st = op(
                    "cache_read_v", Vt, ["batch", "kv_head", "key", "d_head"],
                    slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_vt], details={"past_len": int(S)},
                )
                if stepped: yield _st
            Ke = Kt.repeat_interleave(rep, dim=1)  # grouped-query attention: share K/V across heads
            Ke, a_ke, _st = op(
                "kv_expand_k", Ke, ["batch", "head", "key", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_kt],
                details={"kv_heads": Hkv, "query_heads": H, "group_size": rep, "shared_kv": True},
            )
            if stepped: yield _st
            Ve = Vt.repeat_interleave(rep, dim=1)
            Ve, a_ve, _st = op(
                "kv_expand_v", Ve, ["batch", "head", "key", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_vt],
                details={"kv_heads": Hkv, "query_heads": H, "group_size": rep, "shared_kv": True},
            )
            if stepped: yield _st
            scores = torch.einsum("bthd,bhsd->bhts", q, Ke) * scale
            scores, a_scores, _st = hooked(
                "scores", li, scores, slot, ["batch", "head", "query", "key"],
                [a_q, a_ke], occ, details={"scale": float(scale)},
            )
            if stepped: yield _st
            scores = scores.masked_fill(slot_neg_mask, float("-inf"))
            scores, a_masked, _st = op(
                "mask_apply", scores, ["batch", "head", "query", "key"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_scores],
            )
            if stepped: yield _st
            pattern = torch.nan_to_num(torch.softmax(scores, -1), nan=0.0)
            pattern, a_soft, _st = op(
                "softmax", pattern, ["batch", "head", "query", "key"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_masked],
            )
            if stepped: yield _st
            pattern, a_pattern, _st = hooked(
                "pattern", li, pattern, slot, ["batch", "head", "query", "key"], [a_soft], occ,
            )
            if stepped: yield _st
            z = torch.einsum("bhts,bhsd->bthd", pattern, Ve)
            z, a_vm, _st = op(
                "value_mix", z, ["batch", "token", "head", "d_head"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_pattern, a_ve],
            )
            if stepped: yield _st
            z, a_z, _st = hooked(
                "z", li, z, slot, ["batch", "token", "head", "d_head"], [a_vm], occ,
            )
            if stepped: yield _st
            attn_proj = linear_out(
                "o_proj",
                linear_input("o_proj", z.reshape(B, T, H * dh), li, slot, occ, ["batch", "token", "hidden"]),
                li, "self_attn.o_proj", slot, occ,
            )
            attn_proj, a_op, _st = op(
                "o_proj", attn_proj, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_z],
            )
            if stepped: yield _st
            attn_out, a_attn, _st = hooked(
                "attn_out", li, attn_proj, slot, ["batch", "token", "hidden"], [a_op], occ,
            )
            if stepped: yield _st
            _attn_mask_box: list = []
            attn_eff = apply_dropout_state(attn_out, "attn_resid_dropout", li, _drop_state,
                                           mask_out=_attn_mask_box if _bc is not None else None)
            a_attn_eff = a_attn
            if _bc is not None and _attn_mask_box:
                _cap_list = _drop_state.get("capture")
                _cap = copy.deepcopy(_cap_list[-1]) if isinstance(_cap_list, list) and _cap_list else None
                a_attn_eff = _bc.record_extra(
                    operation="attn_resid_dropout", tensor=attn_eff, parent_address=a_attn,
                    meta={
                        "slot": slot, "source_layer": li, "occurrence": occ,
                        "axes": ["batch", "token", "hidden"], "shape": [int(n) for n in attn_eff.shape],
                        "details": {
                            "site": "attn_resid_dropout", "layer": li,
                            "prob": float(_drop_state.get("prob") or 0.0),
                            "seed": int(_drop_state.get("seed") or 0),
                            "stream": int(_drop_state.get("stream") or 0),
                            "scale": float(1.0 / (1.0 - float(_drop_state.get("prob") or 0.0))),
                            "capture": _cap,
                        },
                    },
                    mask=_attn_mask_box[0],
                )
            if slot_attn_scale == 1.0:
                h = h + attn_eff
            else:
                h = h + attn_eff * slot_attn_scale
            h, a_add, _st = op(
                "attn_add", h, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_rpre, a_attn_eff],
                details=(None if slot_attn_scale == 1.0 else {"attn_scale": float(slot_attn_scale)}),
            )
            if stepped: yield _st
            h, a_mid, _st = hooked(
                "resid_mid", li, h, slot, ["batch", "token", "hidden"], [a_add], occ,
            )
            if stepped: yield _st
            eps_mid = eps_for("mid", slot, li)
            x2 = self.norm_forward(h, lw(li, "post_attention_layernorm"), lwb(li, "post_attention_layernorm"), kind=norm_kind, eps=eps_mid, enabled=slot_post_norm)
            if slot_post_norm:
                x2, a_x2, _st = op(
                    "post_attention_norm", x2, ["batch", "token", "hidden"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_mid],
                    details={"eps": eps_mid},
                )
                if stepped: yield _st
                a_x2_in = a_x2
            else:
                a_x2_in = a_mid
            if li in getattr(self, "moe_layers", set()) and getattr(self, "moe_cfg", None):
                moe_out_raw, moe_info = MOEMOD.moe_layer_forward(
                    x2, W, li, self.moe_cfg, act_fn=slot_act_fn, knobs=kn,
                )
                E_m = int(self.moe_cfg["num_experts"])
                moe_info["slot"] = slot
                moe_info["occurrence"] = occ
                rl = moe_info["router_logits"].reshape(B, T, E_m)
                rl, a_rl, _st = op(
                    "moe_router_logits", rl, ["batch", "token", "expert"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x2_in],
                    details={"num_experts": E_m, "layer": li, "router_coefficients": list(moe_info["router_coefficients"])},
                )
                if stepped: yield _st
                rp = moe_info["router_probs"].reshape(B, T, E_m)
                rp, a_rp, _st = op(
                    "moe_router_probs", rp, ["batch", "token", "expert"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_rl],
                    details={"formula": "softmax(router_logits)"},
                )
                if stepped: yield _st
                k_eff = int(moe_info["k_eff"])
                sw = moe_info["weights"].reshape(B, T, k_eff)
                sw, a_sw, _st = op(
                    "moe_topk_weights", sw, ["batch", "token", "top_k"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_rp],
                    details={
                        "selected_experts": moe_info["selected_list"],
                        "top_k": k_eff, "forced_expert": moe_info["forced_expert"],
                        "renormalize": bool(moe_info["renormalize"]),
                        "selection": "non-differentiable argsort; ties expert index ascending",
                    },
                )
                if stepped: yield _st
                routed_out_t = moe_info["routed_output"].reshape(B, T, self.d)
                routed_out_t, a_ro, _st = op(
                    "moe_experts", routed_out_t, ["batch", "token", "hidden"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x2_in, a_sw],
                    details={
                        "layer": li, "active_experts": list(moe_info["active_experts"]),
                        "capacity": int(moe_info["capacity"]),
                        "overflow_policy": str(moe_info["overflow_policy"]),
                        "counts": copy.deepcopy(moe_info["counts"]),
                    },
                )
                if stepped: yield _st
                moe_out_v = moe_out_raw.reshape(B, T, self.d)
                aux_val = float(moe_info["aux_unweighted"].detach().to("cpu")) if torch.is_tensor(moe_info["aux_unweighted"]) else float(moe_info["aux_unweighted"])
                moe_out_v, a_mo, _st = op(
                    "moe_combine", moe_out_v, ["batch", "token", "hidden"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_ro],
                    details={
                        "shared_expert": bool(self.moe_cfg.get("shared_expert", False)),
                        "aux_loss_unweighted": aux_val,
                        "aux_weight": float(moe_info["aux_weight"]),
                        "aux_loss_weighted": float(moe_info["aux_weighted"].detach().to("cpu")) if torch.is_tensor(moe_info["aux_weighted"]) else float(moe_info["aux_weighted"]),
                    },
                )
                if stepped: yield _st
                if moe_capture is not None:
                    moe_capture.append(moe_info)
                mlp_out, a_mlp, _st = hooked(
                    "mlp_out", li, moe_out_v, slot, ["batch", "token", "hidden"], [a_mo], occ,
                    details={"formula": "moe", "num_experts": E_m, "top_k": k_eff},
                )
                if stepped: yield _st
            else:
                mlp_formula_req = str(kn.get("mlp_formula", "auto") or "auto").strip().lower()
                mlp_has_gate = f"model.layers.{li}.mlp.gate_proj.weight" in W
                mlp_has_up = f"model.layers.{li}.mlp.up_proj.weight" in W
                if mlp_formula_req in ("gated", "plain"):
                    mlp_formula = mlp_formula_req
                else:
                    mlp_formula = "gated" if (mlp_has_gate and mlp_has_up) else "plain"
                if mlp_formula == "gated" and not (mlp_has_gate and mlp_has_up):
                    raise ValueError(f"layer {li} MLP gated formula requires both gate_proj and up_proj weights")
                if mlp_formula == "plain" and not mlp_has_up:
                    raise ValueError(f"layer {li} MLP plain formula requires up_proj weight")
                if mlp_formula == "gated":
                    gate = linear_out(
                        "gate_proj", linear_input("gate_proj", x2, li, slot, occ, ["batch", "token", "hidden"]),
                        li, "mlp.gate_proj", slot, occ,
                    )
                    gate, a_gate, _st = op(
                        "gate_proj", gate, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x2_in],
                    )
                    if stepped: yield _st
                    up = linear_out(
                        "up_proj", linear_input("up_proj", x2, li, slot, occ, ["batch", "token", "hidden"]),
                        li, "mlp.up_proj", slot, occ,
                    )
                    up, a_up, _st = op(
                        "up_proj", up, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x2_in],
                    )
                    if stepped: yield _st
                    gate_act = slot_act_fn(gate)
                    gate_act, a_gact, _st = op(
                        "gate_activation", gate_act, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_gate],
                        details={"activation": str(slot_act_name)},
                    )
                    if stepped: yield _st
                    act = gate_act * up
                    act, a_prod, _st = op(
                        "mlp_product", act, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_gact, a_up],
                    )
                    if stepped: yield _st
                else:
                    # Plain MLP formula by capability (gate_proj absent or isolated plain comparison):
                    #   act = activation(up_proj(x)); no elementwise gate product.
                    up = linear_out(
                        "up_proj", linear_input("up_proj", x2, li, slot, occ, ["batch", "token", "hidden"]),
                        li, "mlp.up_proj", slot, occ,
                    )
                    up, a_up, _st = op(
                        "up_proj", up, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_x2_in],
                        details={"formula": "plain"},
                    )
                    if stepped: yield _st
                    gate_act = slot_act_fn(up)
                    gate_act, a_gact, _st = op(
                        "gate_activation", gate_act, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_up],
                        details={"activation": str(slot_act_name), "formula": "plain"},
                    )
                    if stepped: yield _st
                    act = gate_act
                    act, a_prod, _st = op(
                        "mlp_product", act, ["batch", "token", "ff"],
                        slot=slot, source_layer=li, occurrence=occ, input_parents=[a_gact],
                        details={"formula": "plain"},
                    )
                    if stepped: yield _st
                act, a_act, _st = hooked(
                    "act", li, act, slot, ["batch", "token", "ff"], [a_prod], occ,
                )
                if stepped: yield _st
                mlp_proj = linear_out(
                    "down_proj", linear_input("down_proj", act, li, slot, occ, ["batch", "token", "ff"]),
                    li, "mlp.down_proj", slot, occ,
                )
                mlp_proj, a_down, _st = op(
                    "down_proj", mlp_proj, ["batch", "token", "hidden"],
                    slot=slot, source_layer=li, occurrence=occ, input_parents=[a_act],
                )
                if stepped: yield _st
                mlp_out, a_mlp, _st = hooked(
                    "mlp_out", li, mlp_proj, slot, ["batch", "token", "hidden"], [a_down], occ,
                )
                if stepped: yield _st
            _mlp_mask_box: list = []
            mlp_eff = apply_dropout_state(mlp_out, "mlp_resid_dropout", li, _drop_state,
                                          mask_out=_mlp_mask_box if _bc is not None else None)
            a_mlp_eff = a_mlp
            if _bc is not None and _mlp_mask_box:
                _cap_list = _drop_state.get("capture")
                _cap = copy.deepcopy(_cap_list[-1]) if isinstance(_cap_list, list) and _cap_list else None
                a_mlp_eff = _bc.record_extra(
                    operation="mlp_resid_dropout", tensor=mlp_eff, parent_address=a_mlp,
                    meta={
                        "slot": slot, "source_layer": li, "occurrence": occ,
                        "axes": ["batch", "token", "hidden"], "shape": [int(n) for n in mlp_eff.shape],
                        "details": {
                            "site": "mlp_resid_dropout", "layer": li,
                            "prob": float(_drop_state.get("prob") or 0.0),
                            "seed": int(_drop_state.get("seed") or 0),
                            "stream": int(_drop_state.get("stream") or 0),
                            "scale": float(1.0 / (1.0 - float(_drop_state.get("prob") or 0.0))),
                            "capture": _cap,
                        },
                    },
                    mask=_mlp_mask_box[0],
                )
            if slot_mlp_scale == 1.0:
                h = h + mlp_eff
            else:
                h = h + mlp_eff * slot_mlp_scale
            h, a_madd, _st = op(
                "mlp_add", h, ["batch", "token", "hidden"],
                slot=slot, source_layer=li, occurrence=occ, input_parents=[a_mid, a_mlp_eff],
                details=(None if slot_mlp_scale == 1.0 else {"mlp_scale": float(slot_mlp_scale)}),
            )
            if stepped: yield _st
            h, a_post, _st = hooked(
                "resid_post", li, h, slot, ["batch", "token", "hidden"], [a_madd], occ,
            )
            if stepped: yield _st
            a_last = a_post

        eps_final = eps_for("final", -1, -1)
        hf = self.norm_forward(h, W["model.norm.weight"], fbias(), kind=norm_kind, eps=eps_final, enabled=kn["final_norm"])
        if kn["final_norm"]:
            hf, a_fn, _st = op(
                "final_norm", hf, ["batch", "token", "hidden"],
                input_parents=[a_last], details={"eps": eps_final},
            )
            if stepped: yield _st
            a_hf_in = a_fn
        else:
            a_hf_in = a_last
        hf, a_final, _st = hooked(
            "final", -1, hf, -1, ["batch", "token", "hidden"], [a_hf_in], 0,
            source_layer=-1, details={"final_norm": bool(kn["final_norm"])},
        )
        if stepped: yield _st
        U = W.get("lm_head.weight", W["model.embed_tokens.weight"])

        def logits_input(operation, x, row_tokens=None):
            axes = ["batch", "token", "hidden"] if x.dim() >= 3 else ["batch", "hidden"]
            return linear_input(operation, x, -1, -1, 0, axes, row_tokens=row_tokens)

        def logits_out(operation, x, row_tokens=None):
            x_in = logits_input(operation, x, row_tokens=row_tokens)
            y = x_in @ U.T
            b = W.get("lm_head.bias")
            if b is not None:
                y = y + b
            return y * kn["unembed_scale"]

        out = None
        if logits == "last":
            out = logits_out("logits", hf[:, -1], row_tokens=[T - 1])
            out, _, _st = op(
                "logits", out, ["batch", "vocab"],
                input_parents=[a_final], row_tokens=[T - 1],
                details={"mode": "last", "unembed_scale": float(kn["unembed_scale"]), "tied": bool(self.tied)},
            )
            if stepped: yield _st
        elif logits == "all":
            out = logits_out("logits", hf)
            out, _, _st = op(
                "logits", out, ["batch", "token", "vocab"],
                input_parents=[a_final],
                details={"mode": "all", "unembed_scale": float(kn["unembed_scale"]), "tied": bool(self.tied)},
            )
            if stepped: yield _st
        return ForwardOut(out, h, hf, new_k, new_v, embed_leaf)

    def forward(
        self,
        ids: torch.Tensor,  # [B, T]
        pos: torch.Tensor,  # [T]
        *,
        past_k: list | None = None,
        past_v: list | None = None,
        past_visible: torch.Tensor | None = None,
        key_visible: torch.Tensor | None = None,
        past_positions: torch.Tensor | None = None,
        hook=no_hook,
        start: int = 0,
        h0: torch.Tensor | None = None,
        logits: str = "last",
        grad_embeds: bool = False,
        weights: dict | None = None,
        event_sink=None,
        event_ctx: dict | None = None,
        step_metrics: bool = False,
        step_probe=None,
        value_edit=None,
        knobs=None,
        norm_eps_overrides=None,
        input_edit=None,
        moe_capture=None,
        training: bool = False,
        dropout_prob: float | None = None,
        dropout_seed: int | None = None,
        dropout_capture: list | None = None,
        backward_capture=None,
    ) -> ForwardOut:
        """Fast path: drain the shared resumable sequence without storing step history."""
        _probe = step_probe
        if backward_capture is not None:
            def _probe(operation, tensor, meta):  # noqa: ANN001
                backward_capture.on_op(operation, tensor, meta)
                if step_probe is not None:
                    return step_probe(operation, tensor, meta)
                return None
        gen = self._forward_sequence(
            ids, pos,
            past_k=past_k, past_v=past_v, past_visible=past_visible, key_visible=key_visible,
            past_positions=past_positions,
            hook=hook, start=start, h0=h0, logits=logits, grad_embeds=grad_embeds,
            weights=weights, event_sink=event_sink, event_ctx=event_ctx,
            step_addresses=False, step_metrics=step_metrics, step_probe=_probe,
            value_edit=value_edit, knobs=knobs, norm_eps_overrides=norm_eps_overrides,
            input_edit=input_edit, moe_capture=moe_capture,
            training=training, dropout_prob=dropout_prob, dropout_seed=dropout_seed,
            dropout_capture=dropout_capture, backward_capture=backward_capture,
        )
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    def start_forward(
        self,
        ids: torch.Tensor,
        pos: torch.Tensor,
        **kwargs,
    ) -> ForwardContinuation:
        """Opt-in stepped execution sharing the exact same sequence as forward()."""
        kwargs.setdefault("step_addresses", True)
        gen = self._forward_sequence(ids, pos, **kwargs)
        return ForwardContinuation(gen, meta={"mode": "forward"})

    # ---- helpers used by analysis -------------------------------------------
    def final_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Residual vector(s) -> logits through the final norm and unembedding (logit lens)."""
        bias = self.norm_bias(None, "norm") if self.norm_kind() == "layernorm" else None
        eps = float(getattr(self, "norm_eps_overrides", {}).get("final", self.knobs["rms_eps"])) if getattr(self, "norm_eps_overrides", None) else self.knobs["rms_eps"]
        hf = self.norm_forward(h, self.norm_w, bias, kind=self.norm_kind(), eps=eps, enabled=self.knobs["final_norm"])
        return (hf @ self.U.T) * self.knobs["unembed_scale"]

    def interface_contract(self) -> dict[str, Any]:
        """Explicit adapter-facing summary of every model surface (ticket 32)."""
        eos = self.cfg.get("eos_token_id") if isinstance(self.cfg, Mapping) else None
        eos_ids = [int(x) for x in (eos if isinstance(eos, list) else ([] if eos is None else [eos]))
                   if isinstance(x, int) and not isinstance(x, bool)]
        return {
            "configuration": {
                "family": getattr(self, "family", "llama"),
                "model_type": self.cfg.get("model_type") if isinstance(self.cfg, Mapping) else None,
                "profile": getattr(self, "variant_profile", None),
                "context": self.cfg.get("max_position_embeddings") if isinstance(self.cfg, Mapping) else None,
                "position_scheme": str(getattr(self, "position_scheme", "rope")),
                "supports_rope": bool(getattr(self, "supports_rope", True)),
                "supports_gate": bool(getattr(self, "supports_gate", True)),
                "layer_windows": self.resolve_layer_windows(self.knobs, strict=False),
            },
            "shapes": {
                "d_model": self.d, "heads": self.H, "kv_heads": self.Hkv, "head_dim": self.dh,
                "layers": self.L, "ff": self.ff, "vocab": self.V,
                "projection_biases": copy.deepcopy(
                    (getattr(self, "variant_config", None) or {}).get("biases")
                    if isinstance(getattr(self, "variant_config", None), Mapping) else None
                ),
            },
            "weights": {"tensor_count": len(self.W), "params": self.param_count(),
                        "tied_embeddings": bool(self.tied), "compute_dtype": "float32",
                        "originals_preserved_in_memory": True},
            "graph_operations": {"hookable": True, "layer_plan": self.graph_plan(),
                                 "operations": ["embed", "attn_norm", "qkv", "rope", "scores", "pattern",
                                                "value_mix", "o_proj", "mlp_norm", "mlp_gate_up", "mlp_down",
                                                "final_norm", "logits"] + (["moe_router_logits", "moe_router_probs", "moe_topk_weights", "moe_experts", "moe_combine"] if getattr(self, "moe_cfg", None) else [])},
            "cache": {"kind": "grouped_query_kv", "layers": self.L, "kv_heads": self.Hkv,
                      "head_dim": self.dh, "bytes_per_token_fp32": 2 * self.L * self.Hkv * self.dh * 4,
                      "local_windows": self.resolve_layer_windows(self.knobs, strict=False)},
            "edits": {"workspace_scoped": True, "weight_edits": True, "knob_overrides": list(self.default_knobs),
                      "interventions": True},
            "gradients": {"autograd": True, "trainable": sorted(self.W)},
            "modality": {"supported": ["text"], "detail": "text-only causal decoder"},
            "stop_policy": {"eos_token_ids": eos_ids, "session_stop_flag": True, "stop_strings": True},
            "long_context": {
                "layer_windows": self.resolve_layer_windows(self.knobs, strict=False),
                "position_scheme": str(getattr(self, "position_scheme", "rope")),
                "rope_theta": float(self.knobs.get("rope_theta", 10000.0)),
                "rope_scale": float(self.knobs.get("rope_scale", 1.0)),
                "absolute_positions_preserved": True,
            },
            "moe": copy.deepcopy(MOEMOD.public_moe_config(self.moe_cfg)) if getattr(self, "moe_cfg", None) else None,
        }

    def architecture(self) -> dict:
        d, H, Hkv, dh, ff, L, V = self.d, self.H, self.Hkv, self.dh, self.ff, self.L, self.V
        per_layer_keys = [k for k in self.W if k.startswith("model.layers.")]
        # Totals over every stored layer; the *_per_layer fields below are their averages.
        attn = mlp = norms = 0
        layer_sizes = []
        for i in range(L):
            before = attn + mlp + norms
            for key in per_layer_keys:
                if not key.startswith(f"model.layers.{i}."):
                    continue
                n = int(self.W[key].numel())
                tail = key[len(f"model.layers.{i}."):]
                if tail.startswith(("self_attn.", "attn.")):
                    attn += n
                elif tail.startswith(("mlp.", "moe.")):
                    mlp += n
                elif "norm" in tail:
                    norms += n
            layer_sizes.append(attn + mlp + norms - before)
        embed = int(self.W["model.embed_tokens.weight"].numel()) if "model.embed_tokens.weight" in self.W else V * d
        head = sum(int(self.W[k].numel()) for k in self.W if k.startswith("lm_head."))
        final_norm = sum(int(v.numel()) for k, v in self.W.items() if k == "model.norm.weight" or k == "model.norm.bias")
        all_layers = attn + mlp + norms

        def average(total: int) -> int | float:
            """Mean per layer: a whole number when it divides evenly, never rounded otherwise."""
            if not L:
                return 0
            return total // L if total % L == 0 else total / L

        variant = getattr(self, "variant_config", {}) if isinstance(getattr(self, "variant_config", None), Mapping) else {}
        moe_cfg = getattr(self, "moe_cfg", None)
        moe_summary = MOEMOD.moe_param_counts(moe_cfg, d, total_params=self.param_count()) if moe_cfg else {
            "enabled": False,
            "resident": self.param_count(),
            "active": self.param_count(),
        }
        try:
            norm_kind = self.norm_kind()
        except Exception:
            norm_kind = "rmsnorm"
        windows = list(getattr(self, "default_window_sizes", []) or [None] * L)
        return dict(
            name=self.name,
            family=getattr(self, "family", None),
            model_type=(self.cfg.get("model_type") if isinstance(self.cfg, Mapping) else None),
            adapter_id=getattr(self, "adapter_id", None),
            profile=getattr(self, "variant_profile", None),
            variant=copy.deepcopy(variant) if variant else None,
            d_model=d, n_heads=H, n_kv_heads=Hkv, d_head=dh, d_ff=ff, n_layers=L, vocab=V,
            tied_embeddings=self.tied,
            tie_policy=variant.get("tie_policy") if isinstance(variant, Mapping) else ("tied" if self.tied else "untied"),
            projection_biases=copy.deepcopy(variant.get("biases")) if isinstance(variant, Mapping) else None,
            position_scheme=str(getattr(self, "position_scheme", "rope")),
            supports_rope=bool(getattr(self, "supports_rope", True)),
            supports_gate=bool(getattr(self, "supports_gate", True)),
            norm_kind=norm_kind,
            norm_placement="pre",
            dropout_policy="eval_disabled",
            activation=str(self.knobs.get("act_fn", self.cfg.get("hidden_act", "silu"))),
            rope_scaling=copy.deepcopy(getattr(self, "rope_scaling", None)),
            rope_scale=float(self.knobs.get("rope_scale", 1.0)),
            layer_windows=windows,
            tokenizer_template=variant.get("tokenizer_template") if isinstance(variant, Mapping) else None,
            effective_context_limit=getattr(self, "effective_position_limit", None),
            params=dict(
                embedding=embed, unembedding=head, attention_per_layer=average(attn), mlp_per_layer=average(mlp),
                norms_per_layer=average(norms), per_layer=average(all_layers), all_layers=all_layers,
                layers_equal=len(set(layer_sizes)) <= 1,
                final_norm=final_norm, total=self.param_count(),
            ),
            moe=moe_summary,
            # Two operations per stored layer weight plus the output scores. With MoE this counts
            # every resident expert, so it is an upper estimate rather than the routed compute.
            flops_per_token=2 * (all_layers + V * d),
            kv_bytes_per_token_fp32=2 * L * Hkv * dh * 4,
            kv_bytes_per_token_if_mha=2 * L * H * dh * 4,
            max_position_embeddings=self.cfg.get("max_position_embeddings"),
            rope_theta=self.knobs.get("rope_theta", self.cfg.get("rope_theta")),
            sample_tensor=("model.layers.0.mlp.down_proj.weight" if "model.layers.0.mlp.down_proj.weight" in self.W else next(iter(self.W), None)),
        )
