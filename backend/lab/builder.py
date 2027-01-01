"""Ticket 35 · schema-driven from-scratch CPU model builder.

This module turns a validated, explicit model specification into a real local
checkpoint (``config.json``, byte-level ``tokenizer.json``, safe
``model.safetensors`` and owner-private provenance metadata) that the existing
:mod:`lab.registry` adapters inspect and load unchanged.  All geometry checks,
parameter counts, memory estimates and initialized tensors are computed in
Python here; the browser only renders the schema and binds responses to their
revision.

No training is performed.  Built checkpoints are labelled untrained everywhere
they are surfaced (registry metadata, runtime model status and the UI).
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import save_file

from . import moe as MOEMOD
from . import cross as CROSSMOD
from . import state as STATEMOD
from . import registry as R
from . import variants as V
from . import workspace as WSMOD
from .gpt2 import parse_gpt2_config

BUILDER_SCHEMA = "glassbox.v2.builder"
BUILDER_VERSION = 1
PROVENANCE_SCHEMA = "glassbox.v2.builder-provenance"
PROVENANCE_VERSION = 1
BUILDER_META_FILE = "glassbox.builder.json"

FAMILIES = ("llama", "qwen2", "mistral", "gpt2")
ROTARY_FAMILIES = ("llama", "qwen2", "mistral")
ARCH_MODES = ("decoder", "encoder", "encoder_decoder", "ssm", "hybrid")
CROSS_ARCH_MODES = ("encoder", "encoder_decoder")
STATE_ARCH_MODES = ("ssm", "hybrid")
BUILDER_ID_RE = re.compile(r"^built-[A-Za-z0-9][A-Za-z0-9._-]{0,90}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,47}$")

# Practical CPU-builder ceilings (additional to the registry allocation limits).
MAX_LAYERS = 64
MAX_WIDTH = 4096
MAX_HEADS = 128
MAX_VOCAB = 131072
MAX_CONTEXT = 65536
MAX_FF = 16384
MAX_SEED = 4_294_967_295
DEFAULT_MAX_PARAMS = 10_000_000

BYTE_BASE = 256

# Template definitions: installed special added tokens and their IDs.
TEMPLATE_SPECIALS: dict[str, list[tuple[str, int, bool]]] = {
    "plain_continuation": [("<|endoftext|>", 256, True)],
    "smollm_chat": [("<|im_start|>", 256, True), ("<|im_end|>", 257, True)],
    "qwen2_chat": [("<|im_start|>", 256, True), ("<|im_end|>", 257, True)],
    "mistral_instruct": [("<s>", 256, True), ("</s>", 257, True)],
}
TEMPLATE_EOS: dict[str, int] = {
    "plain_continuation": 256,
    "smollm_chat": 257,
    "qwen2_chat": 257,
    "mistral_instruct": 257,
}
FAMILY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "llama": ("plain_continuation", "smollm_chat"),
    "qwen2": ("plain_continuation", "qwen2_chat"),
    "mistral": ("plain_continuation", "mistral_instruct", "qwen2_chat"),
    "gpt2": ("plain_continuation",),
}
ROTARY_ACTIVATIONS = ("silu", "gelu", "relu", "sigmoid", "tanh", "identity")
GPT2_ACTIVATIONS = ("gelu_new", "gelu")

_FAMILY_LABELS = {
    "llama": "Llama-like (RMSNorm, RoPE, SwiGLU, tied head by default)",
    "qwen2": "Qwen2-style (RMSNorm, RoPE, biased q/k/v, GQA, untied head by default)",
    "mistral": "Mistral-style (RMSNorm, RoPE, optional sliding window, untied head by default)",
    "gpt2": "GPT-2-style (LayerNorm, learned absolute positions, fused QKV, plain GELU MLP)",
}


class BuilderError(Exception):
    """Structured builder validation/storage/activation failure."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> BuilderError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return BuilderError(code, message, status=status, details=d)


def _finite_number(raw: Any) -> bool:
    return (not isinstance(raw, bool) and isinstance(raw, (int, float))
            and math.isfinite(float(raw)))


def _safe_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return int(raw)


def _preset_specs() -> dict[str, dict[str, Any]]:
    base = {
        "family": "llama",
        "vocab_size": 257,
        "max_position_embeddings": 128,
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "mlp_expansion": 2.0,
        "norm_type": "rmsnorm",
        "norm_placement": "pre",
        "norm_eps": 1e-5,
        "activation": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "position_scheme": "rope",
        "rope_theta": 10000.0,
        "rope_scaling_factor": None,
        "sliding_window": None,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "tokenizer_template": "plain_continuation",
        "eos_token_id": None,
        "bos_token_id": None,
        "pad_token_id": None,
        "initializer": {"kind": "normal", "std": 0.02},
        "seed": 42,
        # Optional sparse mixture-of-experts block (replaces the dense MLP in
        # the selected layers only; off by default so dense paths are unchanged).
        "moe_enabled": False,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_expert_expansion": 1.0,
        "moe_layers": "last",
        "moe_renormalize": True,
        "moe_shared_expert": False,
        "moe_capacity_factor": 1.0,
        "moe_overflow_policy": "drop",
        "moe_aux_weight": 0.01,
        # Optional tiny encoder / encoder-decoder mode (ticket 37). The default
        # "decoder" path emits the exact v1/v2 causal decoder config unchanged.
        "arch_mode": "decoder",
        "decoder_layers": 2,
        "source_vocab_size": 257,
        "target_vocab_size": 257,
        "mask_token_id": None,
        # Optional selective recurrent state-space block / hybrid stacks (ticket 38).
        # Defaults keep decoder mode byte-identical to v1/v2.
        "ssm_layers": "alternate",
        "ssm_state_dim": 8,
        "ssm_expand": 2.0,
        "ssm_conv_kernel": 4,
        "ssm_dt_min": 0.001,
        "ssm_dt_max": 0.5,
    }
    presets: dict[str, dict[str, Any]] = {}
    p = copy.deepcopy(base)
    p.update({"name": "tiny-llama-2l"})
    presets["llama_2l_byte"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-llama-2l-moe",
        "family": "llama",
        "moe_enabled": True,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_expert_expansion": 1.0,
        "moe_layers": "last",
        "moe_renormalize": True,
        "moe_shared_expert": False,
        "moe_capacity_factor": 1.0,
        "moe_overflow_policy": "drop",
        "moe_aux_weight": 0.01,
    })
    presets["llama_2l_moe"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-qwen2-2l",
        "family": "qwen2",
        "attention_bias": True,
        "tie_word_embeddings": False,
        "rope_theta": 1000000.0,
    })
    presets["qwen2_2l_byte"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-mistral-2l-window",
        "family": "mistral",
        "tie_word_embeddings": False,
        "sliding_window": 16,
    })
    presets["mistral_2l_window"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-gpt2-2l",
        "family": "gpt2",
        "num_key_value_heads": 4,
        "norm_type": "layernorm",
        "activation": "gelu_new",
        "attention_bias": True,
        "mlp_bias": True,
        "position_scheme": "learned_absolute_table",
        "rope_theta": None,
        "rope_scaling_factor": None,
        "tie_word_embeddings": True,
    })
    presets["gpt2_2l_byte"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-encoder-2l",
        "arch_mode": "encoder",
        "tie_word_embeddings": False,
        "source_vocab_size": 257,
        "target_vocab_size": 257,
    })
    presets["llama_encoder_tiny"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-encdec-2l-2l",
        "arch_mode": "encoder_decoder",
        "num_hidden_layers": 2,
        "decoder_layers": 2,
        "tie_word_embeddings": False,
        "source_vocab_size": 257,
        "target_vocab_size": 257,
    })
    presets["llama_encdec_tiny"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-ssm-2l",
        "arch_mode": "ssm",
        "ssm_layers": "all",
        "ssm_state_dim": 8,
        "ssm_expand": 2.0,
        "ssm_conv_kernel": 4,
        "ssm_dt_min": 0.001,
        "ssm_dt_max": 0.5,
    })
    presets["llama_ssm_tiny"] = p
    p = copy.deepcopy(base)
    p.update({
        "name": "tiny-hybrid-2l",
        "arch_mode": "hybrid",
        "ssm_layers": "alternate",
        "ssm_state_dim": 8,
        "ssm_expand": 2.0,
        "ssm_conv_kernel": 4,
        "ssm_dt_min": 0.001,
        "ssm_dt_max": 0.5,
    })
    presets["llama_hybrid_tiny"] = p
    return presets


PRESETS = _preset_specs()
DEFAULT_PRESET = "llama_2l_byte"
PRESET_FOR_FAMILY = {
    "llama": "llama_2l_byte",
    "qwen2": "qwen2_2l_byte",
    "mistral": "mistral_2l_window",
    "gpt2": "gpt2_2l_byte",
}


def builder_schema() -> dict[str, Any]:
    """Render the schema the builder UI uses to generate its form."""
    lim = R.limits_from_env()
    fields: list[dict[str, Any]] = [
        {"name": "name", "label": "Checkpoint name", "type": "text", "placeholder": "tiny-llama-2l",
         "help": "Short local display name; used to derive a safe opaque catalog id."},
        {"name": "family", "label": "Family / preset architecture", "type": "select",
         "options": [{"value": k, "label": _FAMILY_LABELS[k]} for k in FAMILIES],
         "help": "Selecting a family loads its compatible tiny preset; every field below remains editable and is validated against supported combinations."},
        {"name": "vocab_size", "label": "Vocabulary size", "type": "int", "min": 257, "max": MAX_VOCAB,
         "help": "Byte-level tokenizer: 256 byte tokens plus template special tokens (257 for plain, 258 for chat/mistral) and optional extra embedding rows."},
        {"name": "max_position_embeddings", "label": "Context length", "type": "int", "min": 1, "max": MAX_CONTEXT,
         "help": "Maximum absolute context positions (RoPE window limit or learned position table rows)."},
        {"name": "num_hidden_layers", "label": "Layers", "type": "int", "min": 1, "max": MAX_LAYERS},
        {"name": "hidden_size", "label": "Width (d_model)", "type": "int", "min": 8, "max": MAX_WIDTH,
         "help": "Must be divisible by query heads: hidden_size = heads × head_dim."},
        {"name": "num_attention_heads", "label": "Query heads", "type": "int", "min": 1, "max": MAX_HEADS},
        {"name": "num_key_value_heads", "label": "KV heads", "type": "int", "min": 1, "max": MAX_HEADS,
         "help": "Must divide query heads (GQA/MQA). GPT-2 requires KV heads = query heads."},
        {"name": "head_dim", "label": "Head dimension", "type": "int", "min": 1, "max": 512,
         "help": "Must equal hidden_size / query heads (editing it in the UI recomputes width). Rotary families require an even head dimension for rotate_half."},
        {"name": "mlp_expansion", "label": "MLP expansion", "type": "float", "min": 0.01, "max": 16, "step": 0.25,
         "help": "Intermediate size d_ff = width × expansion; must be an integer."},
        {"name": "norm_type", "label": "Norm type", "type": "select",
         "options": [{"value": "rmsnorm", "label": "RMSNorm (rotary families)"}, {"value": "layernorm", "label": "LayerNorm (GPT-2)"}],
         "help": "Only normalized combinations are supported: rmsnorm for llama/qwen2/mistral, layernorm for gpt2."},
        {"name": "norm_placement", "label": "Norm placement", "type": "select",
         "options": [{"value": "pre", "label": "pre-norm (before attention and MLP) + final norm"}, {"value": "post", "label": "post-norm (not implemented)"}],
         "help": "The CPU model implements pre-norm placement only; post is rejected explicitly, never ignored."},
        {"name": "norm_eps", "label": "Norm epsilon", "type": "float", "min": 1e-9, "max": 1, "step": 1e-6},
        {"name": "activation", "label": "MLP activation", "type": "select",
         "options": [{"value": a, "label": a} for a in ("silu", "gelu", "gelu_new", "relu", "sigmoid", "tanh", "identity")],
         "help": "Rotary families support silu/gelu/relu/sigmoid/tanh/identity; GPT-2 supports gelu_new/gelu only."},
        {"name": "attention_bias", "label": "Attention biases", "type": "bool",
         "help": "Qwen2 requires q/k/v biases (true), GPT-2 has qkv+output biases (true), llama/mistral are bias-free (false)."},
        {"name": "mlp_bias", "label": "MLP biases", "type": "bool",
         "help": "GPT-2 requires MLP biases (true); rotary families are bias-free (false)."},
        {"name": "position_scheme", "label": "Positional scheme", "type": "select",
         "options": [{"value": "rope", "label": "RoPE (rotary families)"}, {"value": "learned_absolute_table", "label": "Learned absolute table (GPT-2)"}],
         "help": "Fixed by family; mismatches are rejected."},
        {"name": "rope_theta", "label": "RoPE θ", "type": "float", "min": 1, "max": 1e9, "nullable": True,
         "help": "Positive for rotary families; must be empty/null for GPT-2."},
        {"name": "rope_scaling_factor", "label": "RoPE linear scale factor", "type": "float", "min": 0.01, "max": 64, "nullable": True,
         "help": "Optional linear position scaling (positions ÷ factor); null/empty means no rope_scaling. Not applicable to GPT-2."},
        {"name": "sliding_window", "label": "Sliding window", "type": "int", "min": 1, "max": 1048576, "nullable": True,
         "help": "Optional local window in keys for Qwen2/Mistral; must be empty for llama/gpt2."},
        {"name": "dropout", "label": "Dropout (recorded)", "type": "float", "min": 0, "max": 1, "step": 0.05,
         "help": "Recorded in config for training; inference runs in deterministic eval mode, so it is not applied to forward passes."},
        {"name": "tie_word_embeddings", "label": "Tie embedding / LM head rows", "type": "bool",
         "help": "Tied rows are stored and counted once. GPT-2 requires true; rotary families support both."},
        {"name": "tokenizer_template", "label": "Tokenizer template", "type": "select",
         "options": [{"value": t, "label": t} for t in TEMPLATE_SPECIALS],
         "help": "Byte-level tokenizer with the matching delimiters: llama supports plain/smollm_chat, qwen2 plain/qwen2_chat, mistral plain/mistral_instruct/qwen2_chat, gpt2 plain."},
        {"name": "eos_token_id", "label": "EOS token ID", "type": "int", "min": 0, "max": MAX_VOCAB - 1, "nullable": True,
         "help": "Blank uses the template EOS special ID; any provided ID must reference an existing tokenizer piece."},
        {"name": "bos_token_id", "label": "BOS token ID", "type": "int", "min": 0, "max": MAX_VOCAB - 1, "nullable": True,
         "help": "Optional; must reference an existing tokenizer piece."},
        {"name": "pad_token_id", "label": "PAD token ID", "type": "int", "min": 0, "max": MAX_VOCAB - 1, "nullable": True,
         "help": "Optional; must reference an existing tokenizer piece."},
        {"name": "initializer", "label": "Initializer", "type": "initializer",
         "options": [
             {"kind": "normal", "label": "normal (mean 0, std)", "field": "std", "default": 0.02, "min": 1e-6},
             {"kind": "uniform", "label": "uniform (-range, +range)", "field": "range", "default": 0.05, "min": 1e-6},
             {"kind": "xavier_uniform", "label": "xavier uniform × gain", "field": "gain", "default": 1.0, "min": 1e-6},
         ],
         "help": "Random matrices use the seeded CPU generator in a fixed order; norm gains start at 1 and biases at 0."},
        {"name": "seed", "label": "Seed", "type": "int", "min": 0, "max": MAX_SEED,
         "help": "Same spec and seed reproduce identical weights; a different seed changes them."},
        {"name": "moe_enabled", "label": "Mixture-of-experts block", "type": "bool",
         "help": "Replace the dense MLP with a trainable sparse routed expert block in the selected layers. Off keeps the original dense path unchanged; supported for rotary families (llama/qwen2/mistral), explicitly rejected for GPT-2."},
        {"name": "moe_num_experts", "label": "Experts (E)", "type": "int", "min": 1, "max": MOEMOD.MAX_MOE_EXPERTS,
         "help": "Number of routed expert MLPs per MoE layer; 1 is allowed to test one-expert equivalence, all experts are saved as resident parameters."},
        {"name": "moe_top_k", "label": "Top-k experts per token", "type": "int", "min": 1, "max": MOEMOD.MAX_MOE_EXPERTS,
         "help": "How many experts each token selects; must be <= E. k = E is equivalent to an explicit weighted sum over all experts."},
        {"name": "moe_expert_expansion", "label": "Expert MLP expansion", "type": "float", "min": 0.01, "max": 16, "step": 0.25,
         "help": "Expert intermediate size = hidden_size × expansion; must be an integer."},
        {"name": "moe_layers", "label": "MoE layers", "type": "select",
         "options": [{"value": "last", "label": "last layer only"}, {"value": "first", "label": "first layer only"}, {"value": "all", "label": "all layers"}],
         "help": "Layers whose dense MLP is replaced by the sparse MoE block; other layers keep the dense MLP."},
        {"name": "moe_renormalize", "label": "Renormalize top-k weights", "type": "bool",
         "help": "When true, selected gate weights are divided by their sum (k=1 becomes 1.0). When false, raw softmax probabilities weight each expert."},
        {"name": "moe_shared_expert", "label": "Shared expert branch", "type": "bool",
         "help": "Add one always-active shared gated MLP alongside the routed experts; counted in active parameters."},
        {"name": "moe_capacity_factor", "label": "Capacity factor", "type": "float", "min": 0.05, "max": 64, "step": 0.05,
         "help": "Per-layer expert capacity = ceil(capacity_factor × tokens / E), at least 1 token per expert."},
        {"name": "moe_overflow_policy", "label": "Overflow policy", "type": "select",
         "options": [{"value": "drop", "label": "drop overflow assignments"}, {"value": "drop_token", "label": "drop whole token on overflow"}, {"value": "keep", "label": "keep (capacity advisory)"}],
         "help": "What happens to assignments beyond capacity; every policy reports capacity, overflow and drop counts explicitly."},
        {"name": "moe_aux_weight", "label": "Load-balance auxiliary weight", "type": "float", "min": 0, "max": 100, "step": 0.01,
         "help": "Coefficient on E × Σ_e f_e P_e (dispatch fraction × mean router probability); 0 disables the auxiliary objective."},
        {"name": "arch_mode", "label": "Architecture mode", "type": "select",
         "options": [
             {"value": "decoder", "label": "causal decoder (existing behavior)"},
             {"value": "encoder", "label": "encoder-only · bidirectional masked-token encoding"},
             {"value": "encoder_decoder", "label": "encoder-decoder · cross-attention generation"},
             {"value": "ssm", "label": "selective state-space · recurrent token memory"},
             {"value": "hybrid", "label": "hybrid · attention + selective state-space layers"},
         ],
         "help": "decoder preserves the existing causal graph; encoder adds a bidirectional source stack with a masked-token output head; encoder_decoder adds a separate causal target decoder with cross-attention over source memory; ssm builds a pure selective recurrent state-space stack; hybrid mixes causal attention layers and selective state-space layers. Cross modes require a rotary family and no MoE; ssm/hybrid require a rotary family and no MoE/sliding window."},
        {"name": "decoder_layers", "label": "Decoder layers (encoder-decoder)", "type": "int", "min": 1, "max": MAX_LAYERS,
         "help": "Number of target decoder layers in encoder_decoder mode; each layer has causal self-attention, rectangular cross-attention (Q from target, K/V from source) and an MLP. Ignored in decoder and encoder-only modes."},
        {"name": "source_vocab_size", "label": "Source token space size", "type": "int", "min": 257, "max": MAX_VOCAB,
         "help": "Embedding rows and encoder output-head logits in the source token space. Separate from the target space; must cover the byte tokenizer vocabulary."},
        {"name": "target_vocab_size", "label": "Target token space size", "type": "int", "min": 257, "max": MAX_VOCAB,
         "help": "Embedding rows and decoder output-head logits in the target token space (encoder_decoder only). Separate tensors from the source token space."},
        {"name": "mask_token_id", "label": "Masked-token corruption id", "type": "int", "min": 0, "max": MAX_VOCAB - 1, "nullable": True,
         "help": "Existing tokenizer token id used to replace masked source positions for masked-token loss; blank uses the template EOS special token. Original source ids remain the labels."},
        {"name": "ssm_layers", "label": "SSM layer selection (hybrid)", "type": "select",
         "options": [
             {"value": "alternate", "label": "alternate (even layers SSM, odd layers attention)"},
             {"value": "first", "label": "first layer SSM only"},
             {"value": "last", "label": "last layer SSM only"},
             {"value": "all", "label": "all layers SSM (use arch_mode=ssm)"},
         ],
         "help": "Which layers are selective state-space layers in hybrid mode; the remaining layers are causal attention + MLP layers. In ssm mode every layer is a state-space layer. Hybrid requires at least one SSM and one attention layer."},
        {"name": "ssm_state_dim", "label": "SSM state dimension N", "type": "int", "min": 1, "max": STATEMOD.STATE_MAX_STATE_DIM,
         "help": "Per-channel recurrent state vector length N of the selective state-space block."},
        {"name": "ssm_expand", "label": "SSM expansion (inner / width)", "type": "float", "min": 0.125, "max": 16, "step": 0.25,
         "help": "Inner channel count d_inner = hidden_size × expansion; must be an integer and <= 256."},
        {"name": "ssm_conv_kernel", "label": "SSM causal conv kernel K", "type": "int", "min": 1, "max": STATEMOD.STATE_MAX_CONV_KERNEL,
         "help": "Depthwise causal convolution kernel width; the recurrent block keeps a K-1 token conv buffer per channel."},
        {"name": "ssm_dt_min", "label": "SSM time-step minimum", "type": "float", "min": STATEMOD.STATE_DT_MIN, "max": 1, "step": 0.001,
         "help": "Lower clamp for input-dependent softplus time step Δ; stable finite range [1e-5, 1]."},
        {"name": "ssm_dt_max", "label": "SSM time-step maximum", "type": "float", "min": STATEMOD.STATE_DT_MIN, "max": STATEMOD.STATE_DT_MAX_LIMIT, "step": 0.05,
         "help": "Upper clamp for Δ (must be > dt_min and <= 4). With A = -softplus(A_log) < 0, A_bar = exp(Δ A) stays in (0,1)."},
    ]
    return {
        "ok": True,
        "schema": BUILDER_SCHEMA,
        "version": BUILDER_VERSION,
        "default_preset": DEFAULT_PRESET,
        "presets": [
            {
                "id": pid, "label": spec.get("name") or pid, "family": spec["family"],
                "description": (
                    f"{spec['num_hidden_layers']}L × {spec['hidden_size']}d · {spec['num_attention_heads']}Q/{spec['num_key_value_heads']}KV · "
                    f"byte vocab {spec['vocab_size']} · ctx {spec['max_position_embeddings']} · {spec['norm_type']} · {spec['activation']}"
                    + (f" · MoE {spec['moe_num_experts']}E top-{spec['moe_top_k']} ({spec['moe_layers']})" if spec.get("moe_enabled") else "")
                    + (f" · {spec['arch_mode']} · source {spec['source_vocab_size']} / target {spec['target_vocab_size']}"
                       if spec.get("arch_mode", "decoder") != "decoder" and spec.get("arch_mode") in CROSS_ARCH_MODES else "")
                    + (f" · {spec['arch_mode']} · SSM N={spec['ssm_state_dim']} inner×{spec['ssm_expand']} K={spec['ssm_conv_kernel']} layers={spec['ssm_layers']}"
                       if spec.get("arch_mode") in STATE_ARCH_MODES else "")
                ),
                "spec": copy.deepcopy(spec),
            }
            for pid, spec in PRESETS.items()
        ],
        "fields": fields,
        "families": {
            fam: {
                "label": _FAMILY_LABELS[fam],
                "allowed_templates": list(FAMILY_TEMPLATES[fam]),
                "allowed_activations": list(GPT2_ACTIVATIONS if fam == "gpt2" else ROTARY_ACTIVATIONS),
                "norm_type": "layernorm" if fam == "gpt2" else "rmsnorm",
                "position_scheme": "learned_absolute_table" if fam == "gpt2" else "rope",
                "attention_bias": fam in ("qwen2", "gpt2"),
                "mlp_bias": fam == "gpt2",
                "tie_options": [True] if fam == "gpt2" else [True, False],
                "default_preset": PRESET_FOR_FAMILY[fam],
            }
            for fam in FAMILIES
        },
        "limits": {
            **lim,
            "builder_max_params": _max_params(lim),
            "builder_max_layers": MAX_LAYERS,
            "builder_max_width": MAX_WIDTH,
            "builder_max_vocab": MAX_VOCAB,
            "builder_max_context": MAX_CONTEXT,
        },
        "labels": {
            "source": "schema-driven from-scratch CPU model builder; derived previews never allocate tensors",
            "training": "built models are randomly initialized and untrained; no training is performed here",
            "dropout": "dropout probabilities are validated and recorded in config, but inference runs in eval mode",
            "values": "parameter counts, memory estimates, KV growth and operation shapes are derived in Python; logits and tensors are computed only after creation",
            "moe": "optional sparse mixture-of-experts block replaces the dense MLP only in selected layers; router and expert tensors are real trainable weights saved in the checkpoint; MoE is rejected for GPT-2",
            "active_params": "resident counts include every stored expert; active counts are a top-k proportional per-token upper bound computed in Python",
            "cross": "encoder-only and encoder_decoder modes use real bidirectional source attention and rectangular cross-attention with separate source/target token spaces, masks, position axes, shifted targets, output heads and caches; cross modes reject GPT-2 and MoE; decoder mode is unchanged",
            "state": "ssm mode builds a pure selective recurrent state-space causal LM with learned input projection, causal convolution buffer, input-dependent time step/coefficients, zero-order-hold discretization, state update, skip and SiLU gate; hybrid mixes SSM layers with causal attention + MLP layers; SSM recurrent memory is fixed-size and distinct from attention KV; state modes reject GPT-2, MoE and sliding windows; decoder mode is unchanged",
            "arch_modes": list(ARCH_MODES),
        },
    }


def _max_params(lim: Mapping[str, Any] | None = None) -> int:
    lim = dict(lim or R.limits_from_env())
    try:
        env_cap = int(os.environ.get("LAB_BUILDER_MAX_PARAMS", str(DEFAULT_MAX_PARAMS)))
    except Exception:
        env_cap = DEFAULT_MAX_PARAMS
    env_cap = max(1, env_cap)
    return max(1, min(int(lim.get("max_params", DEFAULT_MAX_PARAMS)), env_cap))


def _preset_for(body: Mapping[str, Any]) -> str:
    raw = body.get("preset")
    if raw is None:
        return DEFAULT_PRESET
    if not isinstance(raw, str) or raw not in PRESETS:
        raise _err("invalid_request", f"unknown builder preset {raw!r}", reason="unknown_preset",
                   field="preset", allowed=list(PRESETS))
    return raw


def _merge_spec(body: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(body, Mapping):
        return copy.deepcopy(PRESETS[DEFAULT_PRESET]), [_mkerr("body", "invalid_request", "request body must be a JSON object")]
    raw_spec = body.get("spec")
    if raw_spec is None:
        raw_spec = {}
    if not isinstance(raw_spec, Mapping):
        errors.append(_mkerr("spec", "invalid_request", "spec must be a JSON object"))
        raw_spec = {}
    preset = DEFAULT_PRESET
    try:
        if body.get("preset") is None and isinstance(raw_spec, Mapping):
            fam = raw_spec.get("family")
            if isinstance(fam, str) and fam in PRESET_FOR_FAMILY:
                preset = PRESET_FOR_FAMILY[fam]
        preset = _preset_for(body) if body.get("preset") is not None else preset
    except BuilderError as exc:
        errors.append(_mkerr("preset", "invalid_request", exc.message, allowed=list(PRESETS)))
    spec = copy.deepcopy(PRESETS[preset])
    for key, val in raw_spec.items():
        k = str(key)
        if k not in spec:
            errors.append(_mkerr(k, "unsupported_config", f"unknown builder field {k!r}"))
            continue
        spec[k] = copy.deepcopy(val)
    # If width or query heads changed without an explicit head_dim override,
    # derive head_dim from the new geometry (or leave it unset so only the
    # divisibility error is reported).
    if isinstance(raw_spec, Mapping) and "head_dim" not in raw_spec and (
        "hidden_size" in raw_spec or "num_attention_heads" in raw_spec
    ):
        h = spec.get("hidden_size")
        nh = spec.get("num_attention_heads")
        if isinstance(h, int) and not isinstance(h, bool) and isinstance(nh, int) and not isinstance(nh, bool) and h > 0 and nh > 0:
            spec["head_dim"] = (h // nh) if h % nh == 0 else None
        else:
            spec["head_dim"] = None
    if isinstance(raw_spec, Mapping) and spec.get("arch_mode", "decoder") in ("encoder", "encoder_decoder"):
        if "vocab_size" in raw_spec:
            if "source_vocab_size" not in raw_spec:
                spec["source_vocab_size"] = raw_spec["vocab_size"]
            if spec.get("arch_mode") == "encoder_decoder" and "target_vocab_size" not in raw_spec:
                spec["target_vocab_size"] = raw_spec["vocab_size"]
    return spec, errors


def _mkerr(field: str, code: str, message: str, **detail: Any) -> dict[str, Any]:
    d = {"field": field, **detail}
    return {"code": str(code), "message": str(message), "field": str(field), "detail": d}


def _validate_spec(spec_in: Mapping[str, Any], initial_errors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Validate a merged spec; returns normalized data, resolved config/tokenizer and all errors."""
    errors = list(initial_errors or [])
    warnings: list[dict[str, Any]] = []
    spec = copy.deepcopy(dict(spec_in))
    lim = R.limits_from_env()
    max_params = _max_params(lim)
    raw_errors_before = len(errors)

    # name
    name = spec.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name.strip()):
        errors.append(_mkerr("name", "invalid_config",
                             "name must be 1–48 characters: letters, digits, spaces, dot, underscore or hyphen",
                             value=name))
        name = "tiny-model"
    name = name.strip()

    family = spec.get("family")
    if not isinstance(family, str) or family not in FAMILIES:
        errors.append(_mkerr("family", "unsupported_family",
                             f"family must be one of {list(FAMILIES)}", value=family, supported=list(FAMILIES)))
        family = "llama"

    # Architecture mode (defaults to the existing causal decoder behavior).
    arch_mode_raw = spec.get("arch_mode", "decoder")
    if arch_mode_raw is None:
        arch_mode_raw = "decoder"
    if not isinstance(arch_mode_raw, str) or arch_mode_raw not in ARCH_MODES:
        errors.append(_mkerr("arch_mode", "invalid_config",
                             f"arch_mode must be one of {list(ARCH_MODES)}",
                             value=arch_mode_raw, supported=list(ARCH_MODES)))
        arch_mode = "decoder"
    else:
        arch_mode = arch_mode_raw
    cross_mode = arch_mode in CROSS_ARCH_MODES
    state_mode = arch_mode in STATE_ARCH_MODES
    decoder_layers_raw = spec.get("decoder_layers", 2)
    decoder_layers_val: int | None = None
    if _safe_int(decoder_layers_raw) is None or not (1 <= int(decoder_layers_raw) <= MAX_LAYERS):
        errors.append(_mkerr("decoder_layers", "invalid_config",
                             f"decoder_layers must be an integer in [1, {MAX_LAYERS}]", value=decoder_layers_raw))
    else:
        decoder_layers_val = int(decoder_layers_raw)

    # template
    templates = FAMILY_TEMPLATES[family]
    template = spec.get("tokenizer_template")
    if not isinstance(template, str) or template not in TEMPLATE_SPECIALS:
        errors.append(_mkerr("tokenizer_template", "unsupported_tokenizer", f"unknown tokenizer template {template!r}",
                             value=template, supported=list(TEMPLATE_SPECIALS)))
        template = templates[0]
    elif template not in templates:
        errors.append(_mkerr("tokenizer_template", "unsupported_tokenizer",
                             f"template {template!r} is not supported by family {family!r}",
                             value=template, supported=list(templates)))
        template = templates[0]

    specials = [{"id": i, "content": c, "special": s} for (c, i, s) in TEMPLATE_SPECIALS[template]]
    effective_vocab = BYTE_BASE + len(specials)
    eos_default = TEMPLATE_EOS[template]

    # vocabulary / context
    V_size = _safe_int(spec.get("vocab_size"))
    if V_size is None or V_size < BYTE_BASE:
        errors.append(_mkerr("vocab_size", "invalid_config", "vocab_size must be a positive integer >= 256 byte tokens",
                             value=spec.get("vocab_size")))
        V_size = effective_vocab
    elif V_size < effective_vocab:
        errors.append(_mkerr("vocab_size", "invalid_config",
                             f"vocab_size {V_size} cannot hold the {effective_vocab} tokenizer pieces (256 bytes + template specials)",
                             value=V_size, minimum=effective_vocab, template=template, special_ids=[s["id"] for s in specials]))
        V_size = effective_vocab
    elif V_size > MAX_VOCAB:
        errors.append(_mkerr("vocab_size", "value_out_of_range", f"vocab_size must be <= {MAX_VOCAB}", value=V_size, maximum=MAX_VOCAB))
    elif V_size > effective_vocab:
        warnings.append({"code": "unused_vocab_rows", "field": "vocab_size",
                         "message": f"{V_size - effective_vocab} extra embedding row(s) have no tokenizer piece and cannot be produced by encoding"})

    P = _safe_int(spec.get("max_position_embeddings"))
    if P is None or P < 1:
        errors.append(_mkerr("max_position_embeddings", "invalid_config", "max_position_embeddings must be a positive integer",
                             value=spec.get("max_position_embeddings")))
        P = 128
    elif P > MAX_CONTEXT:
        errors.append(_mkerr("max_position_embeddings", "value_out_of_range",
                             f"max_position_embeddings must be <= {MAX_CONTEXT}", value=P, maximum=MAX_CONTEXT))
    if P > 1_048_576:
        errors.append(_mkerr("max_position_embeddings", "context_unsupported",
                             "max_position_embeddings exceeds the local context limit", value=P, limit=1_048_576))

    # token ids
    token_ids: dict[str, int | None] = {}
    for key, default in (("eos_token_id", eos_default), ("bos_token_id", None), ("pad_token_id", None)):
        raw = spec.get(key)
        if raw is None:
            token_ids[key] = default
            continue
        val = _safe_int(raw)
        if val is None or val < 0:
            errors.append(_mkerr(key, "invalid_token_id", f"{key} must be a non-negative integer or null", value=raw))
            token_ids[key] = default
        elif val >= effective_vocab:
            errors.append(_mkerr(key, "invalid_token_id",
                                 f"{key}={val} is outside the tokenizer vocabulary [0, {effective_vocab})",
                                 value=val, effective_vocab=effective_vocab,
                                 tokenizer_ids=f"[0, {effective_vocab}) (256 byte tokens + template specials)"))
            token_ids[key] = default
        elif val >= V_size:
            errors.append(_mkerr(key, "invalid_token_id", f"{key}={val} is outside model vocab_size {V_size}", value=val, vocab_size=V_size))
            token_ids[key] = default
        else:
            token_ids[key] = int(val)

    # Cross architecture token spaces / masked-token id (inactive for decoder).
    source_vocab_val: int = V_size
    target_vocab_val: int = V_size
    mask_token_id_val: int | None = None
    if cross_mode:
        if family == "gpt2":
            errors.append(_mkerr("arch_mode", "unsupported_combination",
                                 "encoder/encoder_decoder modes require a rotary family (llama, qwen2 or mistral); GPT-2 is decoder-only",
                                 value=arch_mode, family=family, supported=list(ROTARY_FAMILIES)))
        special_ids = {int(s["id"]) for s in specials if s.get("special")}
        sv_raw = spec.get("source_vocab_size")
        sv_int = _safe_int(sv_raw)
        if sv_int is None or sv_int < effective_vocab or sv_int > MAX_VOCAB:
            errors.append(_mkerr("source_vocab_size", "invalid_config",
                                 f"source_vocab_size must be an integer in [{effective_vocab}, {MAX_VOCAB}]",
                                 value=sv_raw, minimum=effective_vocab, maximum=MAX_VOCAB))
            source_vocab_val = effective_vocab
        else:
            source_vocab_val = int(sv_int)
        if arch_mode == "encoder_decoder":
            tv_raw = spec.get("target_vocab_size")
            tv_int = _safe_int(tv_raw)
            if tv_int is None or tv_int < effective_vocab or tv_int > MAX_VOCAB:
                errors.append(_mkerr("target_vocab_size", "invalid_config",
                                     f"target_vocab_size must be an integer in [{effective_vocab}, {MAX_VOCAB}]",
                                     value=tv_raw, minimum=effective_vocab, maximum=MAX_VOCAB))
                target_vocab_val = effective_vocab
            else:
                target_vocab_val = int(tv_int)
        else:
            target_vocab_val = 0
        mask_raw = spec.get("mask_token_id")
        if mask_raw is None:
            mask_token_id_val = int(token_ids["eos_token_id"]) if token_ids["eos_token_id"] is not None else int(TEMPLATE_EOS[template])
        else:
            mid = _safe_int(mask_raw)
            if mid is None or mid < 0 or mid >= effective_vocab or mid not in special_ids:
                errors.append(_mkerr("mask_token_id", "invalid_token_id",
                                     f"mask_token_id must be one of the tokenizer's special token ids {sorted(special_ids)}",
                                     value=mask_raw, special_ids=sorted(special_ids)))
                mask_token_id_val = int(token_ids["eos_token_id"]) if token_ids["eos_token_id"] is not None else int(TEMPLATE_EOS[template])
            else:
                mask_token_id_val = int(mid)
        V_size = max(V_size, source_vocab_val, target_vocab_val)

    # layers / width / heads
    L = _safe_int(spec.get("num_hidden_layers"))
    if L is None or L < 1:
        errors.append(_mkerr("num_hidden_layers", "invalid_config", "num_hidden_layers must be a positive integer",
                             value=spec.get("num_hidden_layers")))
        L = 2
    elif L > MAX_LAYERS:
        errors.append(_mkerr("num_hidden_layers", "value_out_of_range", f"num_hidden_layers must be <= {MAX_LAYERS}",
                             value=L, maximum=MAX_LAYERS))

    d = _safe_int(spec.get("hidden_size"))
    if d is None or d < 1:
        errors.append(_mkerr("hidden_size", "invalid_config", "hidden_size must be a positive integer", value=spec.get("hidden_size")))
        d = 32
    elif d < 8 or d > MAX_WIDTH:
        errors.append(_mkerr("hidden_size", "value_out_of_range",
                             f"hidden_size must be between 8 and {MAX_WIDTH}", value=d, minimum=8, maximum=MAX_WIDTH))
    H = _safe_int(spec.get("num_attention_heads"))
    if H is None or H < 1:
        errors.append(_mkerr("num_attention_heads", "invalid_config", "num_attention_heads must be a positive integer",
                             value=spec.get("num_attention_heads")))
        H = 1
    elif H > MAX_HEADS:
        errors.append(_mkerr("num_attention_heads", "value_out_of_range", f"num_attention_heads must be <= {MAX_HEADS}",
                             value=H, maximum=MAX_HEADS))
    Hkv = _safe_int(spec.get("num_key_value_heads"))
    if Hkv is None or Hkv < 1:
        errors.append(_mkerr("num_key_value_heads", "invalid_config", "num_key_value_heads must be a positive integer",
                             value=spec.get("num_key_value_heads")))
        Hkv = H
    elif Hkv > H:
        errors.append(_mkerr("num_key_value_heads", "invalid_config",
                             "num_key_value_heads cannot exceed num_attention_heads",
                             value=Hkv, num_attention_heads=H))
    elif H > 0 and H % Hkv != 0:
        errors.append(_mkerr("num_key_value_heads", "invalid_config",
                             "num_attention_heads must be divisible by num_key_value_heads",
                             value=Hkv, num_attention_heads=H))
    if family == "gpt2" and Hkv != H:
        errors.append(_mkerr("num_key_value_heads", "unsupported_config",
                             "GPT-2 uses ordinary multi-head attention: num_key_value_heads must equal num_attention_heads",
                             value=Hkv, num_attention_heads=H))

    dh: int | None = None
    divisible = H > 0 and d % H == 0
    if not divisible:
        errors.append(_mkerr("hidden_size", "invalid_config",
                             "hidden_size must be divisible by num_attention_heads",
                             hidden_size=d, num_attention_heads=H))
        errors.append(_mkerr("num_attention_heads", "invalid_config",
                             "num_attention_heads must divide hidden_size",
                             hidden_size=d, num_attention_heads=H))
    else:
        dh = d // H
    raw_hd = spec.get("head_dim")
    if raw_hd is not None:
        hd = _safe_int(raw_hd)
        if hd is None or hd < 1:
            errors.append(_mkerr("head_dim", "invalid_config", "head_dim must be a positive integer", value=raw_hd))
        elif dh is not None and hd != dh:
            errors.append(_mkerr("head_dim", "invalid_config",
                                 f"head_dim {hd} must equal hidden_size / num_attention_heads = {dh}",
                                 value=hd, derived=dh, hidden_size=d, num_attention_heads=H))
        elif hd > 512:
            errors.append(_mkerr("head_dim", "value_out_of_range", "head_dim must be <= 512", value=hd, maximum=512))
    if dh is not None and dh < 1:
        errors.append(_mkerr("head_dim", "invalid_config", "head dimension must be positive", derived=dh))
        dh = None
    if dh is not None and dh > 512:
        errors.append(_mkerr("head_dim", "value_out_of_range", "head_dim must be <= 512", value=dh, maximum=512))
    # Rotary width requirement
    if family in ROTARY_FAMILIES and dh is not None and dh % 2 != 0:
        errors.append(_mkerr("head_dim", "invalid_rotary_width",
                             "rotary width (head_dim) must be even for RoPE rotate_half split-half pairs",
                             head_dim=dh, rule="full head_dim rotates as head_dim/2 cosine/sine pairs"))

    # MLP expansion
    exp_raw = spec.get("mlp_expansion")
    ff: int | None = None
    if not _finite_number(exp_raw) or float(exp_raw) <= 0:
        errors.append(_mkerr("mlp_expansion", "invalid_config", "mlp_expansion must be a finite positive number", value=exp_raw))
    else:
        prod = float(d) * float(exp_raw)
        if abs(prod - round(prod)) > 1e-6 or round(prod) < 1:
            errors.append(_mkerr("mlp_expansion", "invalid_config",
                                 f"hidden_size × mlp_expansion = {prod:g} must be a positive integer intermediate size",
                                 value=exp_raw, hidden_size=d, derived_product=prod))
        else:
            ff = int(round(prod))
            if ff > MAX_FF:
                errors.append(_mkerr("mlp_expansion", "value_out_of_range",
                                     f"derived intermediate_size {ff} exceeds builder limit {MAX_FF}",
                                     value=exp_raw, derived_ff=ff, maximum=MAX_FF))
    if ff is None:
        ff = max(1, int(round(d * (float(exp_raw) if _finite_number(exp_raw) and float(exp_raw) > 0 else 2.0))))

    # norm
    norm_type = spec.get("norm_type")
    wanted_norm = "layernorm" if family == "gpt2" else "rmsnorm"
    if not isinstance(norm_type, str) or norm_type not in ("rmsnorm", "layernorm"):
        errors.append(_mkerr("norm_type", "unsupported_config", "norm_type must be rmsnorm or layernorm",
                             value=norm_type, supported=["rmsnorm", "layernorm"]))
    elif norm_type != wanted_norm:
        errors.append(_mkerr("norm_type", "unsupported_combination",
                             f"family {family!r} supports only {wanted_norm} normalization",
                             value=norm_type, family=family, supported=[wanted_norm]))
    norm_placement = spec.get("norm_placement")
    if not isinstance(norm_placement, str) or norm_placement not in ("pre", "post"):
        errors.append(_mkerr("norm_placement", "unsupported_config", "norm_placement must be pre or post",
                             value=norm_placement, supported=["pre", "post"]))
    elif norm_placement != "pre":
        errors.append(_mkerr("norm_placement", "unsupported_combination",
                             "only pre-norm placement (norm before attention and MLP plus final norm) is implemented",
                             value=norm_placement, supported=["pre"]))
    norm_eps = spec.get("norm_eps")
    if not _finite_number(norm_eps) or float(norm_eps) <= 0 or float(norm_eps) > 1:
        errors.append(_mkerr("norm_eps", "invalid_config", "norm_eps must be a finite number in (0, 1]", value=norm_eps))
        norm_eps = 1e-5
    else:
        norm_eps = float(norm_eps)

    # activation
    act = spec.get("activation")
    allowed_act = GPT2_ACTIVATIONS if family == "gpt2" else ROTARY_ACTIVATIONS
    if not isinstance(act, str) or act not in allowed_act:
        errors.append(_mkerr("activation", "unsupported_activation",
                             f"activation {act!r} is not supported by family {family!r}",
                             value=act, family=family, supported=list(allowed_act)))
        act = allowed_act[0]

    # biases
    att_b = spec.get("attention_bias")
    wanted_att_b = family in ("qwen2", "gpt2")
    if not isinstance(att_b, bool):
        errors.append(_mkerr("attention_bias", "invalid_config", "attention_bias must be a boolean", value=att_b))
    elif att_b != wanted_att_b:
        msg = (
            "Qwen2-style profile requires q/k/v projection biases (attention_bias=true)"
            if family == "qwen2" else
            ("GPT-2 requires stored attention biases (attention_bias=true)" if family == "gpt2" else
             f"family {family!r} uses bias-free projections (attention_bias=false); choose qwen2 for biased q/k/v")
        )
        errors.append(_mkerr("attention_bias", "unsupported_combination", msg, value=att_b, family=family, supported=[wanted_att_b]))
    mlp_b = spec.get("mlp_bias")
    wanted_mlp_b = family == "gpt2"
    if not isinstance(mlp_b, bool):
        errors.append(_mkerr("mlp_bias", "invalid_config", "mlp_bias must be a boolean", value=mlp_b))
    elif mlp_b != wanted_mlp_b:
        errors.append(_mkerr("mlp_bias", "unsupported_combination",
                             ("GPT-2 requires stored MLP biases (mlp_bias=true)" if family == "gpt2"
                              else f"family {family!r} is bias-free in the MLP (mlp_bias=false)"),
                             value=mlp_b, family=family, supported=[wanted_mlp_b]))

    # position scheme / rope
    ps = spec.get("position_scheme")
    wanted_ps = "learned_absolute_table" if family == "gpt2" else "rope"
    if not isinstance(ps, str) or ps not in ("rope", "learned_absolute_table"):
        errors.append(_mkerr("position_scheme", "unsupported_config",
                             "position_scheme must be rope or learned_absolute_table", value=ps,
                             supported=["rope", "learned_absolute_table"]))
    elif ps != wanted_ps:
        errors.append(_mkerr("position_scheme", "unsupported_combination",
                             f"family {family!r} requires position_scheme={wanted_ps!r}",
                             value=ps, family=family, supported=[wanted_ps]))

    rope_theta_raw = spec.get("rope_theta")
    rope_theta: float | None = None
    if family == "gpt2":
        if rope_theta_raw is not None:
            errors.append(_mkerr("rope_theta", "unsupported_combination",
                                 "rope_theta is not applicable to GPT-2 learned absolute position tables; set it to null",
                                 value=rope_theta_raw))
    else:
        if rope_theta_raw is None or not _finite_number(rope_theta_raw) or float(rope_theta_raw) <= 0:
            errors.append(_mkerr("rope_theta", "invalid_config", "rope_theta must be a finite positive number for rotary families",
                                 value=rope_theta_raw))
        else:
            rope_theta = float(rope_theta_raw)

    rsf_raw = spec.get("rope_scaling_factor")
    rope_scaling_factor: float | None = None
    if family == "gpt2":
        if rsf_raw is not None:
            errors.append(_mkerr("rope_scaling_factor", "unsupported_combination",
                                 "rope_scaling_factor is not applicable to GPT-2 learned absolute positions; set it to null",
                                 value=rsf_raw))
    else:
        if rsf_raw is not None:
            if not _finite_number(rsf_raw) or float(rsf_raw) <= 0:
                errors.append(_mkerr("rope_scaling_factor", "invalid_config",
                                     "rope_scaling_factor must be null or a finite positive number", value=rsf_raw))
            else:
                factor = float(rsf_raw)
                if abs(factor - 1.0) > 1e-12:
                    rope_scaling_factor = factor

    # sliding window
    sw_raw = spec.get("sliding_window")
    sliding_window: int | None = None
    if sw_raw is not None:
        sw = _safe_int(sw_raw)
        if sw is None or sw < 1:
            errors.append(_mkerr("sliding_window", "invalid_config", "sliding_window must be null or a positive integer",
                                 value=sw_raw))
        elif sw > 1_048_576:
            errors.append(_mkerr("sliding_window", "value_out_of_range", "sliding_window exceeds local context limit",
                                 value=sw, maximum=1_048_576))
        elif family in ("llama", "gpt2"):
            errors.append(_mkerr("sliding_window", "unsupported_combination",
                                 f"family {family!r} is full attention; sliding_window is supported only by qwen2/mistral",
                                 value=sw, family=family))
        else:
            sliding_window = int(sw)
    if cross_mode and sliding_window is not None:
        errors.append(_mkerr("sliding_window", "unsupported_combination",
                             "encoder/encoder_decoder modes use full bidirectional/rectangular attention; sliding_window is not supported",
                             value=sliding_window, family=family))

    # dropout
    dropout_raw = spec.get("dropout")
    if not _finite_number(dropout_raw) or float(dropout_raw) < 0 or float(dropout_raw) > 1:
        errors.append(_mkerr("dropout", "invalid_config", "dropout must be a finite probability in [0, 1]", value=dropout_raw))
        dropout = 0.0
    else:
        dropout = float(dropout_raw)

    # tie
    tied = spec.get("tie_word_embeddings")
    if not isinstance(tied, bool):
        errors.append(_mkerr("tie_word_embeddings", "invalid_config", "tie_word_embeddings must be a boolean", value=tied))
        tied = family != "gpt2"
    elif family == "gpt2" and tied is False:
        errors.append(_mkerr("tie_word_embeddings", "unsupported_combination",
                             "GPT-2 adapter supports the tied LM head only (tie_word_embeddings=true)",
                             value=False, family="gpt2"))

    # initializer
    init_raw = spec.get("initializer")
    initializer: dict[str, Any] | None = None
    if not isinstance(init_raw, Mapping):
        errors.append(_mkerr("initializer", "invalid_config", "initializer must be an object like {'kind':'normal','std':0.02}",
                             value=init_raw))
    else:
        kind = init_raw.get("kind")
        allowed_keys = {"normal": {"kind", "std"}, "uniform": {"kind", "range"}, "xavier_uniform": {"kind", "gain"}}
        if not isinstance(kind, str) or kind not in allowed_keys:
            errors.append(_mkerr("initializer", "invalid_config",
                                 "initializer.kind must be normal, uniform or xavier_uniform",
                                 value=kind, supported=list(allowed_keys)))
        else:
            extra = sorted(str(k) for k in init_raw.keys() if str(k) not in allowed_keys[kind])
            if extra:
                errors.append(_mkerr("initializer", "invalid_config",
                                     f"initializer kind {kind!r} does not accept field(s) {extra}",
                                     value=dict(init_raw), allowed=sorted(allowed_keys[kind])))
            param_key = {"normal": "std", "uniform": "range", "xavier_uniform": "gain"}[kind]
            pval = init_raw.get(param_key)
            if not _finite_number(pval) or float(pval) <= 0 or float(pval) > 100:
                errors.append(_mkerr("initializer", "invalid_config",
                                     f"initializer.{param_key} must be a finite number in (0, 100]", value=pval,
                                     initializer_kind=kind, parameter=param_key))
            else:
                initializer = {"kind": kind, param_key: float(pval)}

    # seed
    seed = _safe_int(spec.get("seed"))
    if seed is None or seed < 0 or seed > MAX_SEED:
        errors.append(_mkerr("seed", "invalid_config", f"seed must be an integer in [0, {MAX_SEED}]", value=spec.get("seed")))
        seed = 42

    # Optional sparse mixture-of-experts block (field-level validation, never silently ignored).
    moe_enabled_raw = spec.get("moe_enabled")
    if not isinstance(moe_enabled_raw, bool):
        errors.append(_mkerr("moe_enabled", "invalid_config", "moe_enabled must be a boolean", value=moe_enabled_raw))
        moe_enabled = False
    else:
        moe_enabled = bool(moe_enabled_raw)
    moe_errors_before = len(errors)
    E_moe_raw = spec.get("moe_num_experts")
    E_moe: int | None = None
    if _safe_int(E_moe_raw) is None or not (1 <= int(E_moe_raw) <= MOEMOD.MAX_MOE_EXPERTS):
        errors.append(_mkerr("moe_num_experts", "invalid_config",
                             f"moe_num_experts must be an integer in [1, {MOEMOD.MAX_MOE_EXPERTS}]", value=E_moe_raw))
    else:
        E_moe = int(E_moe_raw)
    K_moe_raw = spec.get("moe_top_k")
    K_moe: int | None = None
    if _safe_int(K_moe_raw) is None or int(K_moe_raw) < 1:
        errors.append(_mkerr("moe_top_k", "invalid_config", "moe_top_k must be a positive integer", value=K_moe_raw))
    elif E_moe is not None and int(K_moe_raw) > E_moe:
        errors.append(_mkerr("moe_top_k", "invalid_config",
                             f"moe_top_k {int(K_moe_raw)} cannot exceed moe_num_experts {E_moe}",
                             value=K_moe_raw, num_experts=E_moe))
    else:
        K_moe = int(K_moe_raw)
    exp_moe_raw = spec.get("moe_expert_expansion")
    ff_e_moe: int | None = None
    if not _finite_number(exp_moe_raw) or float(exp_moe_raw) <= 0:
        errors.append(_mkerr("moe_expert_expansion", "invalid_config",
                             "moe_expert_expansion must be a finite positive number", value=exp_moe_raw))
    else:
        prod_e = float(d) * float(exp_moe_raw)
        if abs(prod_e - round(prod_e)) > 1e-6 or round(prod_e) < 1:
            errors.append(_mkerr("moe_expert_expansion", "invalid_config",
                                 f"hidden_size × moe_expert_expansion = {prod_e:g} must be a positive integer intermediate size",
                                 value=exp_moe_raw, hidden_size=d, derived_product=prod_e))
        else:
            ff_e_moe = int(round(prod_e))
            if ff_e_moe > MOEMOD.MAX_EXPERT_FF:
                errors.append(_mkerr("moe_expert_expansion", "value_out_of_range",
                                     f"derived expert intermediate size {ff_e_moe} exceeds limit {MOEMOD.MAX_EXPERT_FF}",
                                     value=exp_moe_raw, derived_ff=ff_e_moe, maximum=MOEMOD.MAX_EXPERT_FF))
                ff_e_moe = None
    moe_layers_sel = spec.get("moe_layers")
    moe_layer_indices: list[int] = []
    if not isinstance(moe_layers_sel, str) or moe_layers_sel not in ("last", "first", "all"):
        errors.append(_mkerr("moe_layers", "invalid_config",
                             "moe_layers must be one of last, first, all", value=moe_layers_sel,
                             supported=["last", "first", "all"]))
        moe_layers_sel = "last"
    L_eff = max(1, int(L)) if isinstance(L, int) and L > 0 else 1
    if moe_layers_sel == "last":
        moe_layer_indices = [L_eff - 1]
    elif moe_layers_sel == "first":
        moe_layer_indices = [0]
    else:
        moe_layer_indices = list(range(L_eff))
    renorm_moe = spec.get("moe_renormalize")
    if not isinstance(renorm_moe, bool):
        errors.append(_mkerr("moe_renormalize", "invalid_config", "moe_renormalize must be a boolean", value=renorm_moe))
        renorm_moe = False
    shared_moe = spec.get("moe_shared_expert")
    if not isinstance(shared_moe, bool):
        errors.append(_mkerr("moe_shared_expert", "invalid_config", "moe_shared_expert must be a boolean", value=shared_moe))
        shared_moe = False
    cf_moe_raw = spec.get("moe_capacity_factor")
    if not _finite_number(cf_moe_raw) or float(cf_moe_raw) <= 0 or float(cf_moe_raw) > 64:
        errors.append(_mkerr("moe_capacity_factor", "invalid_config",
                             "moe_capacity_factor must be a finite number in (0, 64]", value=cf_moe_raw))
        cf_moe = 0.0
    else:
        cf_moe = float(cf_moe_raw)
    policy_moe = spec.get("moe_overflow_policy")
    if not isinstance(policy_moe, str) or policy_moe not in MOEMOD.MOE_OVERFLOW_POLICIES:
        errors.append(_mkerr("moe_overflow_policy", "invalid_config",
                             f"moe_overflow_policy must be one of {list(MOEMOD.MOE_OVERFLOW_POLICIES)}",
                             value=policy_moe, supported=list(MOEMOD.MOE_OVERFLOW_POLICIES)))
        policy_moe = "drop"
    aux_moe_raw = spec.get("moe_aux_weight")
    if not _finite_number(aux_moe_raw) or float(aux_moe_raw) < 0 or float(aux_moe_raw) > 100:
        errors.append(_mkerr("moe_aux_weight", "invalid_config",
                             "moe_aux_weight must be a finite number in [0, 100]", value=aux_moe_raw))
        aux_moe = 0.0
    else:
        aux_moe = float(aux_moe_raw)
    if moe_enabled and family == "gpt2":
        errors.append(_mkerr("moe_enabled", "unsupported_combination",
                             "the sparse MoE block is supported for rotary families (llama, qwen2, mistral) only; "
                             "GPT-2 keeps its dense plain GELU MLP path",
                             value=True, family="gpt2", supported=["llama", "qwen2", "mistral"]))
    if cross_mode and moe_enabled:
        errors.append(_mkerr("moe_enabled", "unsupported_combination",
                             "mixture-of-experts is not combined with encoder/encoder_decoder modes; disable MoE or return to decoder mode",
                             value=True, arch_mode=arch_mode))
    moe_cfg: dict[str, Any] | None = None
    if moe_enabled and family != "gpt2" and E_moe is not None and K_moe is not None and ff_e_moe is not None:
        raw_moe_cfg = {
            "version": MOEMOD.MOE_CONFIG_VERSION,
            "num_experts": E_moe,
            "num_experts_per_tok": K_moe,
            "expert_intermediate_size": ff_e_moe,
            "layers": list(moe_layer_indices),
            "renormalize": bool(renorm_moe),
            "shared_expert": bool(shared_moe),
            "capacity_factor": float(cf_moe) if cf_moe > 0 else 1.0,
            "overflow_policy": policy_moe,
            "aux_loss_weight": float(aux_moe),
        }
        norm_moe, moe_verrs = MOEMOD.validate_moe_config(raw_moe_cfg, hidden_size=d, num_layers=L_eff)
        if moe_verrs:
            field_map = {
                "glassbox_moe.num_experts": "moe_num_experts",
                "glassbox_moe.num_experts_per_tok": "moe_top_k",
                "glassbox_moe.expert_intermediate_size": "moe_expert_expansion",
                "glassbox_moe.layers": "moe_layers",
                "glassbox_moe.renormalize": "moe_renormalize",
                "glassbox_moe.shared_expert": "moe_shared_expert",
                "glassbox_moe.capacity_factor": "moe_capacity_factor",
                "glassbox_moe.overflow_policy": "moe_overflow_policy",
                "glassbox_moe.aux_loss_weight": "moe_aux_weight",
            }
            for e in moe_verrs:
                errors.append(_mkerr(field_map.get(str(e.get("field")), "moe"), str(e.get("code") or "invalid_config"),
                                     str(e.get("message") or "invalid MoE config"), **(e.get("detail") or {})))
        else:
            moe_cfg = norm_moe
    # If MoE was disabled, no config object is emitted; dense behavior stays identical.
    moe_enabled_resolved = bool(moe_enabled and family != "gpt2" and moe_cfg is not None and len(errors) == moe_errors_before)
    if moe_cfg is not None and not moe_enabled_resolved:
        # Only keep the normalized config when there are no other errors blocking it;
        # this still exposes resolved values for diagnostics without constructing an invalid checkpoint.
        pass

    # Optional selective state-space block / hybrid stack (ticket 38).
    # Fields are validated explicitly even when arch_mode is decoder so bad
    # values are never silently ignored.
    ssm_sel = spec.get("ssm_layers")
    if not isinstance(ssm_sel, str) or ssm_sel not in ("alternate", "first", "last", "all"):
        errors.append(_mkerr("ssm_layers", "invalid_config",
                             "ssm_layers must be one of alternate, first, last, all",
                             value=ssm_sel, supported=["alternate", "first", "last", "all"]))
        ssm_sel = "alternate"
    ssm_N_raw = spec.get("ssm_state_dim")
    ssm_N: int | None = None
    if _safe_int(ssm_N_raw) is None or not (1 <= int(ssm_N_raw) <= STATEMOD.STATE_MAX_STATE_DIM):
        errors.append(_mkerr("ssm_state_dim", "invalid_config",
                             f"ssm_state_dim must be an integer in [1, {STATEMOD.STATE_MAX_STATE_DIM}]",
                             value=ssm_N_raw, maximum=STATEMOD.STATE_MAX_STATE_DIM))
    else:
        ssm_N = int(ssm_N_raw)
    ssm_exp_raw = spec.get("ssm_expand")
    ssm_inner: int | None = None
    if not _finite_number(ssm_exp_raw) or float(ssm_exp_raw) <= 0 or float(ssm_exp_raw) > 16:
        errors.append(_mkerr("ssm_expand", "invalid_config",
                             "ssm_expand must be a finite number in (0, 16]", value=ssm_exp_raw))
    else:
        prod_s = float(d) * float(ssm_exp_raw)
        if abs(prod_s - round(prod_s)) > 1e-6 or round(prod_s) < 1:
            errors.append(_mkerr("ssm_expand", "invalid_config",
                                 f"hidden_size × ssm_expand = {prod_s:g} must be a positive integer inner size",
                                 value=ssm_exp_raw, hidden_size=d, derived_product=prod_s))
        else:
            ssm_inner = int(round(prod_s))
            if ssm_inner > STATEMOD.STATE_MAX_INNER:
                errors.append(_mkerr("ssm_expand", "value_out_of_range",
                                     f"derived SSM inner size {ssm_inner} exceeds limit {STATEMOD.STATE_MAX_INNER}",
                                     value=ssm_exp_raw, derived_inner=ssm_inner, maximum=STATEMOD.STATE_MAX_INNER))
                ssm_inner = None
    ssm_K_raw = spec.get("ssm_conv_kernel")
    ssm_K: int | None = None
    if _safe_int(ssm_K_raw) is None or not (1 <= int(ssm_K_raw) <= STATEMOD.STATE_MAX_CONV_KERNEL):
        errors.append(_mkerr("ssm_conv_kernel", "invalid_config",
                             f"ssm_conv_kernel must be an integer in [1, {STATEMOD.STATE_MAX_CONV_KERNEL}]",
                             value=ssm_K_raw, maximum=STATEMOD.STATE_MAX_CONV_KERNEL))
    else:
        ssm_K = int(ssm_K_raw)
    ssm_dt_min_raw = spec.get("ssm_dt_min")
    ssm_dt_min_ok = _finite_number(ssm_dt_min_raw) and STATEMOD.STATE_DT_MIN <= float(ssm_dt_min_raw) <= 1.0
    if not ssm_dt_min_ok:
        errors.append(_mkerr("ssm_dt_min", "invalid_config",
                             f"ssm_dt_min must be a finite number in [{STATEMOD.STATE_DT_MIN}, 1]",
                             value=ssm_dt_min_raw))
    ssm_dt_max_raw = spec.get("ssm_dt_max")
    ssm_dt_max_ok = _finite_number(ssm_dt_max_raw) and STATEMOD.STATE_DT_MIN < float(ssm_dt_max_raw) <= STATEMOD.STATE_DT_MAX_LIMIT
    if not ssm_dt_max_ok:
        errors.append(_mkerr("ssm_dt_max", "invalid_config",
                             f"ssm_dt_max must be a finite number in ({STATEMOD.STATE_DT_MIN}, {STATEMOD.STATE_DT_MAX_LIMIT}]",
                             value=ssm_dt_max_raw))
    if ssm_dt_min_ok and ssm_dt_max_ok and float(ssm_dt_max_raw) <= float(ssm_dt_min_raw):
        errors.append(_mkerr("ssm_dt_max", "invalid_config", "ssm_dt_max must be greater than ssm_dt_min",
                             value=ssm_dt_max_raw, ssm_dt_min=ssm_dt_min_raw))
    if state_mode and family == "gpt2":
        errors.append(_mkerr("arch_mode", "unsupported_combination",
                             "ssm/hybrid modes require a rotary family (llama, qwen2 or mistral); GPT-2 is decoder-only",
                             value=arch_mode, family=family, supported=list(ROTARY_FAMILIES)))
    if state_mode and sliding_window is not None:
        errors.append(_mkerr("sliding_window", "unsupported_combination",
                             "ssm/hybrid modes do not support sliding_window; attention layers (if any) use full causal attention",
                             value=sliding_window, arch_mode=arch_mode))
    if state_mode and moe_enabled:
        errors.append(_mkerr("moe_enabled", "unsupported_combination",
                             "mixture-of-experts is not combined with ssm/hybrid state-space modes; disable MoE or return to decoder mode",
                             value=True, arch_mode=arch_mode))
    ssm_layer_indices: list[int] = []
    if arch_mode == "ssm":
        ssm_layer_indices = list(range(L_eff))
    elif arch_mode == "hybrid":
        if ssm_sel == "alternate":
            ssm_layer_indices = [i for i in range(L_eff) if i % 2 == 0]
        elif ssm_sel == "first":
            ssm_layer_indices = [0]
        elif ssm_sel == "last":
            ssm_layer_indices = [L_eff - 1]
        else:
            ssm_layer_indices = list(range(L_eff))
        if not ssm_layer_indices:
            errors.append(_mkerr("ssm_layers", "invalid_config", "hybrid mode requires at least one SSM layer",
                                 value=ssm_sel))
        elif len(ssm_layer_indices) >= L_eff:
            errors.append(_mkerr("ssm_layers", "unsupported_combination",
                                 "hybrid mode requires at least one attention layer; choose a subset of SSM layers or arch_mode=ssm for all SSM layers",
                                 value=ssm_sel, layer_count=L_eff, ssm_layers=ssm_layer_indices))
    ssm_cfg: dict[str, Any] | None = None
    if (state_mode and ssm_N is not None and ssm_inner is not None and ssm_K is not None
            and ssm_dt_min_ok and ssm_dt_max_ok and ssm_layer_indices):
        ssm_cfg = {
            "version": STATEMOD.STATE_CONFIG_VERSION,
            "arch_mode": arch_mode,
            "layers": list(ssm_layer_indices),
            "attention_layers": [i for i in range(L_eff) if i not in set(ssm_layer_indices)],
            "state_dim": int(ssm_N),
            "expand": float(ssm_exp_raw),
            "inner_size": int(ssm_inner),
            "conv_kernel": int(ssm_K),
            "dt_min": float(ssm_dt_min_raw),
            "dt_max": float(ssm_dt_max_raw),
            "recurrence": "selective_zoh",
            "skip": "D",
            "gate": "silu",
        }

    # If errors so far, still return partial normalized resolved for diagnostics; skip config/build.
    core_ok = not errors
    config: dict[str, Any] | None = None
    tokenizer: dict[str, Any] | None = None
    resolved: dict[str, Any] = {
        "name": name, "family": family, "layer_count": L, "hidden_size": d,
        "num_attention_heads": H, "num_key_value_heads": Hkv if Hkv > 0 else 1,
        "head_dim": dh, "intermediate_size": ff, "vocab_size": V_size,
        "max_position_embeddings": P, "template": template,
        "tokenizer_effective_vocab": effective_vocab, "special_tokens": specials,
        "eos_token_id": token_ids["eos_token_id"], "bos_token_id": token_ids["bos_token_id"],
        "pad_token_id": token_ids["pad_token_id"], "norm_type": norm_type if isinstance(norm_type, str) else wanted_norm,
        "norm_placement": norm_placement if isinstance(norm_placement, str) else "pre",
        "norm_eps": norm_eps, "activation": act if isinstance(act, str) else (GPT2_ACTIVATIONS[0] if family == "gpt2" else ROTARY_ACTIVATIONS[0]),
        "attention_bias": att_b if isinstance(att_b, bool) else wanted_att_b,
        "mlp_bias": mlp_b if isinstance(mlp_b, bool) else wanted_mlp_b,
        "position_scheme": ps if isinstance(ps, str) else wanted_ps,
        "rope_theta": rope_theta, "rope_scaling_factor": rope_scaling_factor,
        "sliding_window": sliding_window, "dropout": dropout, "tie_word_embeddings": bool(tied),
        "initializer": initializer, "seed": seed,
        "token_ids": dict(token_ids),
        "moe_enabled": bool(moe_enabled_resolved),
        "moe": copy.deepcopy(moe_cfg) if moe_cfg is not None else None,
        "arch_mode": arch_mode,
        "decoder_layers": int(decoder_layers_val or 0) if arch_mode == "encoder_decoder" else 0,
        "source_vocab_size": int(source_vocab_val),
        "target_vocab_size": int(target_vocab_val),
        "mask_token_id": mask_token_id_val if cross_mode else None,
        "cross": None,
        "ssm_layers_selector": ssm_sel if state_mode else None,
        "ssm": copy.deepcopy(ssm_cfg) if state_mode and ssm_cfg is not None else None,
    }
    cross_cfg: dict[str, Any] | None = None
    if cross_mode and arch_mode == "encoder_decoder" and decoder_layers_val is not None and dh is not None:
        tie_s = bool(tied) if isinstance(tied, bool) else False
        tie_t = bool(tied) if isinstance(tied, bool) else False
        cross_cfg = {
            "version": CROSSMOD.CROSS_CONFIG_VERSION,
            "arch_mode": arch_mode,
            "encoder_layers": int(L),
            "decoder_layers": int(decoder_layers_val),
            "source_vocab_size": int(source_vocab_val),
            "target_vocab_size": int(target_vocab_val),
            "source_max_position_embeddings": int(P),
            "target_max_position_embeddings": int(P),
            "source_embedding": "encoder.embed_tokens.weight",
            "source_output_head": "encoder.embed_tokens.weight" if tie_s else "encoder.lm_head.weight",
            "target_embedding": "decoder.embed_tokens.weight",
            "target_output_head": "decoder.embed_tokens.weight" if tie_t else "decoder.lm_head.weight",
            "tie_source_embeddings": tie_s,
            "tie_target_embeddings": tie_t,
            "shifted_targets": True,
            "mask_token_id": int(mask_token_id_val or 0),
            "source_attention": "bidirectional",
            "target_attention": "causal",
            "cross_attention_layers": int(decoder_layers_val),
            "decoupled_caches": True,
        }
    elif cross_mode and arch_mode == "encoder":
        tie_s = bool(tied) if isinstance(tied, bool) else False
        cross_cfg = {
            "version": CROSSMOD.CROSS_CONFIG_VERSION,
            "arch_mode": "encoder",
            "encoder_layers": int(L),
            "decoder_layers": 0,
            "source_vocab_size": int(source_vocab_val),
            "target_vocab_size": 0,
            "source_max_position_embeddings": int(P),
            "target_max_position_embeddings": 0,
            "source_embedding": "encoder.embed_tokens.weight",
            "source_output_head": "encoder.embed_tokens.weight" if tie_s else "encoder.lm_head.weight",
            "target_embedding": None,
            "target_output_head": None,
            "tie_source_embeddings": tie_s,
            "tie_target_embeddings": False,
            "shifted_targets": False,
            "mask_token_id": int(mask_token_id_val or 0),
            "source_attention": "bidirectional",
            "target_attention": None,
            "cross_attention_layers": 0,
            "decoupled_caches": True,
        }
    if cross_cfg is not None:
        resolved["cross"] = copy.deepcopy(cross_cfg)

    if core_ok or raw_errors_before == len(errors):
        # Build config from resolved (only when all errors are absent, or for diagnostics
        # if core geometry validated). To avoid surprising adapter exceptions, only build
        # config when there are no completion errors.
        pass
    if core_ok and initializer is not None:
        if family == "gpt2" and not cross_mode and not state_mode:
            config = {
                "model_type": "gpt2",
                "architectures": ["GPT2LMHeadModel"],
                "n_embd": d, "n_head": H, "n_layer": L, "n_positions": P, "n_inner": ff,
                "vocab_size": V_size,
                "activation_function": act,
                "layer_norm_epsilon": norm_eps,
                "resid_pdrop": dropout, "embd_pdrop": dropout, "attn_pdrop": dropout,
                "tie_word_embeddings": True,
                "norm_type": "layernorm",
                "position_embedding_type": "absolute",
                "attention_bias": True, "mlp_bias": True,
                "eos_token_id": int(token_ids["eos_token_id"]),
                "torch_dtype": "float32",
                "use_cache": True,
            }
            if token_ids["bos_token_id"] is not None:
                config["bos_token_id"] = int(token_ids["bos_token_id"])
            if token_ids["pad_token_id"] is not None:
                config["pad_token_id"] = int(token_ids["pad_token_id"])
            parsed, reasons = parse_gpt2_config(config)
        elif cross_mode:
            reasons: list[dict[str, Any]] = []
            if cross_cfg is None:
                reasons.append({"code": "invalid_config", "message": "cross configuration could not be resolved",
                                "detail": {"field": "arch_mode"}})
                config = None
            else:
                mtype = "glassbox_encoder_decoder" if arch_mode == "encoder_decoder" else "glassbox_encoder"
                config = {
                    "model_type": mtype,
                    "architectures": [CROSSMOD.CROSS_ARCHITECTURES[arch_mode]],
                    "hidden_size": d,
                    "num_attention_heads": H,
                    "num_key_value_heads": Hkv,
                    "head_dim": dh,
                    "num_hidden_layers": L,
                    "decoder_num_hidden_layers": int(decoder_layers_val or 0) if arch_mode == "encoder_decoder" else 0,
                    "intermediate_size": ff,
                    "vocab_size": V_size,
                    "max_position_embeddings": P,
                    "hidden_act": act,
                    "rms_norm_eps": float(norm_eps),
                    "rope_theta": float(rope_theta),
                    "rope_scaling": ({"type": "linear", "factor": float(rope_scaling_factor)}
                                     if rope_scaling_factor is not None else None),
                    "attention_bias": bool(att_b),
                    "mlp_bias": False,
                    "attention_dropout": dropout,
                    "tie_word_embeddings": bool(tied),
                    "norm_type": "rmsnorm",
                    "norm_placement": "pre",
                    "position_scheme": "rope",
                    "pretraining_tp": 1,
                    "eos_token_id": int(token_ids["eos_token_id"]),
                    "torch_dtype": "float32",
                    "use_cache": True,
                    "glassbox_family": family,
                    "tokenizer_template": template,
                    "glassbox_cross": copy.deepcopy(cross_cfg),
                }
                if token_ids["bos_token_id"] is not None:
                    config["bos_token_id"] = int(token_ids["bos_token_id"])
                if token_ids["pad_token_id"] is not None:
                    config["pad_token_id"] = int(token_ids["pad_token_id"])
                parsed, reasons = CROSSMOD.parse_cross_config(config)
        elif state_mode:
            reasons: list[dict[str, Any]] = []
            if ssm_cfg is None:
                reasons.append({"code": "invalid_config", "message": "state-space configuration could not be resolved",
                                "detail": {"field": "arch_mode"}})
                config = None
            else:
                mtype = "glassbox_ssm" if arch_mode == "ssm" else "glassbox_hybrid"
                config = {
                    "model_type": mtype,
                    "architectures": [STATEMOD.STATE_ARCHITECTURES[arch_mode]],
                    "hidden_size": d,
                    "num_attention_heads": H,
                    "num_key_value_heads": Hkv,
                    "head_dim": dh,
                    "num_hidden_layers": L,
                    "intermediate_size": ff,
                    "vocab_size": V_size,
                    "max_position_embeddings": P,
                    "hidden_act": act,
                    "rms_norm_eps": float(norm_eps),
                    "rope_theta": float(rope_theta),
                    "rope_scaling": ({"type": "linear", "factor": float(rope_scaling_factor)}
                                     if rope_scaling_factor is not None else None),
                    "attention_bias": bool(att_b),
                    "mlp_bias": False,
                    "attention_dropout": dropout,
                    "tie_word_embeddings": bool(tied),
                    "norm_type": "rmsnorm",
                    "norm_placement": "pre",
                    "position_scheme": "rope",
                    "pretraining_tp": 1,
                    "eos_token_id": int(token_ids["eos_token_id"]),
                    "torch_dtype": "float32",
                    "use_cache": True,
                    "glassbox_family": family,
                    "tokenizer_template": template,
                    "glassbox_ssm": copy.deepcopy(ssm_cfg),
                }
                if token_ids["bos_token_id"] is not None:
                    config["bos_token_id"] = int(token_ids["bos_token_id"])
                if token_ids["pad_token_id"] is not None:
                    config["pad_token_id"] = int(token_ids["pad_token_id"])
                parsed, reasons = STATEMOD.parse_state_config(config)
        else:
            config = {
                "model_type": family,
                "architectures": [{"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM", "mistral": "MistralForCausalLM"}[family]],
                "hidden_size": d,
                "num_attention_heads": H,
                "num_key_value_heads": Hkv,
                "head_dim": dh,
                "num_hidden_layers": L,
                "intermediate_size": ff,
                "vocab_size": V_size,
                "max_position_embeddings": P,
                "hidden_act": act,
                "rms_norm_eps": norm_eps,
                "rope_theta": float(rope_theta),
                "tie_word_embeddings": bool(tied),
                "attention_bias": bool(att_b),
                "mlp_bias": False,
                "attention_dropout": dropout,
                "norm_type": "rmsnorm",
                "pretraining_tp": 1,
                "eos_token_id": int(token_ids["eos_token_id"]),
                "torch_dtype": "float32",
                "use_cache": True,
            }
            if family == "llama":
                config["is_llama_config"] = True
            if token_ids["bos_token_id"] is not None:
                config["bos_token_id"] = int(token_ids["bos_token_id"])
            if token_ids["pad_token_id"] is not None:
                config["pad_token_id"] = int(token_ids["pad_token_id"])
            if rope_scaling_factor is not None:
                config["rope_scaling"] = {"type": "linear", "factor": float(rope_scaling_factor)}
            if family in ("qwen2", "mistral") and sliding_window is not None:
                config["sliding_window"] = int(sliding_window)
                if family == "qwen2":
                    config["use_sliding_window"] = True
                    config["max_window_layers"] = L
                else:
                    config["use_sliding_window"] = True
            elif family == "qwen2":
                config["use_sliding_window"] = False
            if resolved.get("moe"):
                config["glassbox_moe"] = copy.deepcopy(resolved["moe"])
            parsed, reasons = V.parse_variant_config(config, family)
        if reasons:
            for rsn in reasons:
                field = str((rsn.get("detail") or {}).get("field") or "config")
                errors.append(_mkerr(field, str(rsn.get("code") or "invalid_config"),
                                     str(rsn.get("message") or "invalid generated config"),
                                     adapter_reason=rsn))
            config = None
        else:
            tokenizer = {
                "version": "1.0", "truncation": None, "padding": None,
                "added_tokens": [
                    {
                        "id": int(s["id"]), "content": s["content"], "single_word": False,
                        "lstrip": False, "rstrip": False, "normalized": False, "special": bool(s["special"]),
                    }
                    for s in specials
                ],
                "normalizer": None,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
                "post_processor": None,
                "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
                "model": {
                    "type": "BPE", "dropout": None, "unk_token": None,
                    "continuing_subword_prefix": None, "end_of_word_suffix": None,
                    "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                    "vocab": {_byte_piece(i): i for i in range(BYTE_BASE)},
                    "merges": [],
                },
            }

    # ---- structural counts / memory / shapes ---------------------------------
    preview: dict[str, Any] | None = None
    if core_ok and config is not None and tokenizer is not None and dh is not None:
        tensors_shapes = _tensor_shapes(family, V_size, P, L, d, H, Hkv, dh, ff,
                                        bool(tied), bool(att_b), moe=resolved.get("moe"),
                                        cross=resolved.get("cross"), ssm=resolved.get("ssm"))
        total_params = sum(math.prod(shape) for shape in tensors_shapes.values())
        checkpoint_bytes = total_params * 4
        loaded_bytes = total_params * 8  # compute F32 W + F32 original copy in Model.__init__
        registry_est = checkpoint_bytes + (total_params * 4)  # storage + compute bytes
        if total_params > max_params:
            errors.append(_mkerr("memory", "allocation_limit",
                                 f"config requires {total_params} parameters; builder/registry limit is {max_params}",
                                 expected_params=total_params, max_params=max_params, reason="params_limit"))
        if registry_est > int(lim["max_alloc_bytes"]):
            errors.append(_mkerr("memory", "allocation_limit",
                                 f"estimated model allocation {registry_est} bytes exceeds limit {lim['max_alloc_bytes']}",
                                 expected_compute_bytes=total_params * 4, checkpoint_bytes=checkpoint_bytes,
                                 estimated_allocation_bytes=registry_est, max_alloc_bytes=int(lim["max_alloc_bytes"]),
                                 reason="allocation_limit"))
        if checkpoint_bytes > int(lim["max_total_bytes"]):
            errors.append(_mkerr("memory", "allocation_limit",
                                 f"checkpoint storage {checkpoint_bytes} bytes exceeds shard limit {lim['max_total_bytes']}",
                                 storage_bytes=checkpoint_bytes, max_total_bytes=int(lim["max_total_bytes"]),
                                 reason="shard_limit"))
        if errors:
            core_ok = False
        preview = _build_preview(resolved, config, tokenizer, tensors_shapes, lim, max_params)

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "spec": spec,
        "resolved": resolved,
        "config": config if not errors else None,
        "tokenizer": tokenizer if not errors else None,
        "preview": preview,
        "limits": {**lim, "builder_max_params": max_params},
    }


def _byte_piece(b: int) -> str:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for x in range(256):
        if x not in bs:
            bs.append(x)
            cs.append(256 + n)
            n += 1
    return chr(cs[bs.index(b)])


def _tensor_shapes(family: str, V: int, P: int, L: int, d: int, H: int, Hkv: int,
                   dh: int, ff: int, tied: bool, att_b: bool,
                   moe: Mapping[str, Any] | None = None,
                   cross: Mapping[str, Any] | None = None,
                   ssm: Mapping[str, Any] | None = None) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    if ssm:
        summary = {
            "hidden_size": d, "num_hidden_layers": L,
            "num_attention_heads": H, "num_key_value_heads": Hkv, "head_dim": dh,
            "intermediate_size": ff, "vocab_size": V, "attention_bias": att_b,
            "tie_word_embeddings": tied, "ssm": dict(ssm),
        }
        return STATEMOD.expected_shapes(summary)
    if cross:
        summary = {
            "hidden_size": d, "num_hidden_layers": int(cross.get("encoder_layers", L)),
            "decoder_num_hidden_layers": int(cross.get("decoder_layers", 0)),
            "num_attention_heads": H, "num_key_value_heads": Hkv, "head_dim": dh,
            "intermediate_size": ff, "vocab_size": V, "attention_bias": att_b,
            "cross": dict(cross),
        }
        return CROSSMOD.expected_shapes(summary)
    if family == "gpt2":
        p = "transformer."
        shapes[p + "wte.weight"] = (V, d)
        shapes[p + "wpe.weight"] = (P, d)
        for i in range(L):
            q = f"{p}h.{i}."
            shapes[q + "ln_1.weight"] = (d,)
            shapes[q + "ln_1.bias"] = (d,)
            shapes[q + "ln_2.weight"] = (d,)
            shapes[q + "ln_2.bias"] = (d,)
            shapes[q + "attn.c_attn.weight"] = (d, 3 * d)
            shapes[q + "attn.c_attn.bias"] = (3 * d,)
            shapes[q + "attn.c_proj.weight"] = (d, d)
            shapes[q + "attn.c_proj.bias"] = (d,)
            shapes[q + "mlp.c_fc.weight"] = (d, ff)
            shapes[q + "mlp.c_fc.bias"] = (ff,)
            shapes[q + "mlp.c_proj.weight"] = (ff, d)
            shapes[q + "mlp.c_proj.bias"] = (d,)
        shapes[p + "ln_f.weight"] = (d,)
        shapes[p + "ln_f.bias"] = (d,)
        return shapes
    moe_layers = set(int(x) for x in (moe or {}).get("layers", [])) if moe else set()
    shapes["model.embed_tokens.weight"] = (V, d)
    if not tied:
        shapes["lm_head.weight"] = (V, d)
    shapes["model.norm.weight"] = (d,)
    for i in range(L):
        p = f"model.layers.{i}."
        shapes[p + "input_layernorm.weight"] = (d,)
        shapes[p + "post_attention_layernorm.weight"] = (d,)
        shapes[p + "self_attn.q_proj.weight"] = (H * dh, d)
        shapes[p + "self_attn.k_proj.weight"] = (Hkv * dh, d)
        shapes[p + "self_attn.v_proj.weight"] = (Hkv * dh, d)
        shapes[p + "self_attn.o_proj.weight"] = (d, H * dh)
        if att_b and family == "qwen2":
            shapes[p + "self_attn.q_proj.bias"] = (H * dh,)
            shapes[p + "self_attn.k_proj.bias"] = (Hkv * dh,)
            shapes[p + "self_attn.v_proj.bias"] = (Hkv * dh,)
        if moe and i in moe_layers:
            shapes.update(MOEMOD.moe_tensor_shapes(moe, i, d))
        else:
            shapes[p + "mlp.gate_proj.weight"] = (ff, d)
            shapes[p + "mlp.up_proj.weight"] = (ff, d)
            shapes[p + "mlp.down_proj.weight"] = (d, ff)
    return shapes


def _build_preview(resolved: Mapping[str, Any], config: Mapping[str, Any], tokenizer: Mapping[str, Any],
                   shapes: Mapping[str, tuple[int, ...]], lim: Mapping[str, Any], max_params: int) -> dict[str, Any]:
    if resolved.get("cross"):
        return _cross_preview(resolved, config, tokenizer, shapes, lim, max_params)
    if resolved.get("ssm"):
        return _state_preview(resolved, config, tokenizer, shapes, lim, max_params)
    family = resolved["family"]
    V, P, L = resolved["vocab_size"], resolved["max_position_embeddings"], resolved["layer_count"]
    d, H, Hkv, dh, ff = resolved["hidden_size"], resolved["num_attention_heads"], resolved["num_key_value_heads"], resolved["head_dim"], resolved["intermediate_size"]
    tied = bool(resolved["tie_word_embeddings"])
    att_b = bool(resolved["attention_bias"])
    moe_cfg = resolved.get("moe") if isinstance(resolved.get("moe"), Mapping) else None

    # parameter counts from authoritative tensor shape inventory
    numel = {k: int(math.prod(v)) for k, v in shapes.items()}
    total = sum(numel.values())
    components: list[dict[str, Any]] = []
    if family == "gpt2":
        components.append({"block": "token_embeddings", "name": "wte.token embeddings", "params": numel["transformer.wte.weight"],
                           "tensors": [{"name": "transformer.wte.weight", "shape": list(shapes["transformer.wte.weight"]), "params": numel["transformer.wte.weight"]}]})
        components.append({"block": "position_embeddings", "name": "wpe.learned position table", "params": numel["transformer.wpe.weight"],
                           "tensors": [{"name": "transformer.wpe.weight", "shape": list(shapes["transformer.wpe.weight"]), "params": numel["transformer.wpe.weight"]}]})
        components.append({"block": "unembedding", "name": "LM head (tied to wte rows; counted once)", "params": 0,
                           "tensors": [], "tied_to": "transformer.wte.weight", "note": "no separate lm_head tensor is stored"})
        for i in range(L):
            pre = f"transformer.h.{i}."
            attn = sum(numel[pre + x] for x in ("attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias"))
            mlp = sum(numel[pre + x] for x in ("mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"))
            norms = sum(numel[pre + x] for x in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"))
            components.append({"block": f"layer_{i}", "name": f"layer {i}", "params": attn + mlp + norms,
                               "attention": attn, "mlp": mlp, "norms": norms,
                               "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]})
        final = sum(numel[f"transformer.{x}"] for x in ("ln_f.weight", "ln_f.bias"))
        components.append({"block": "final_norm", "name": "final LayerNorm (gain + bias)", "params": final,
                           "tensors": [{"name": f"transformer.{x}", "shape": list(shapes[f"transformer.{x}"]), "params": numel[f"transformer.{x}"]} for x in ("ln_f.weight", "ln_f.bias")]})
        per_layer_attn = sum(numel[f"transformer.h.{i}.attn.c_attn.weight"] + numel[f"transformer.h.{i}.attn.c_attn.bias"] + numel[f"transformer.h.{i}.attn.c_proj.weight"] + numel[f"transformer.h.{i}.attn.c_proj.bias"] for i in range(L)) // max(1, L)
        per_layer_mlp = sum(numel[f"transformer.h.{i}.mlp.c_fc.weight"] + numel[f"transformer.h.{i}.mlp.c_fc.bias"] + numel[f"transformer.h.{i}.mlp.c_proj.weight"] + numel[f"transformer.h.{i}.mlp.c_proj.bias"] for i in range(L)) // max(1, L)
        per_layer_norms = 4 * d
        per_layer_moe = 0
        embed = numel["transformer.wte.weight"]
        unembed = 0
        position = numel["transformer.wpe.weight"]
    else:
        embed = numel["model.embed_tokens.weight"]
        components.append({"block": "token_embeddings", "name": "token embeddings", "params": embed,
                           "tensors": [{"name": "model.embed_tokens.weight", "shape": list(shapes["model.embed_tokens.weight"]), "params": embed}]})
        if tied:
            unembed = 0
            components.append({"block": "unembedding", "name": "LM head (tied to embedding rows; counted once)", "params": 0,
                               "tensors": [], "tied_to": "model.embed_tokens.weight",
                               "note": "tied rows are stored once: lm_head.weight is not saved"})
        else:
            unembed = numel["lm_head.weight"]
            components.append({"block": "unembedding", "name": "LM head (untied separate rows)", "params": unembed,
                               "tensors": [{"name": "lm_head.weight", "shape": list(shapes["lm_head.weight"]), "params": unembed}]})
        position = 0
        for i in range(L):
            pre = f"model.layers.{i}."
            attn = sum(numel[k] for k in shapes if k.startswith(pre + "self_attn."))
            mlp = sum(numel[k] for k in shapes if k.startswith(pre + "mlp."))
            moe_p = sum(numel[k] for k in shapes if k.startswith(pre + "moe."))
            norms = sum(numel[k] for k in shapes if k.endswith("layernorm.weight") and k.startswith(pre))
            comp = {"block": f"layer_{i}", "name": f"layer {i}", "params": attn + mlp + moe_p + norms,
                    "attention": attn, "mlp": mlp, "norms": norms,
                    "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]}
            if moe_p:
                comp["moe"] = moe_p
            components.append(comp)
        final = numel["model.norm.weight"]
        components.append({"block": "final_norm", "name": "final norm gain", "params": final,
                           "tensors": [{"name": "model.norm.weight", "shape": list(shapes["model.norm.weight"]), "params": final}]})
        p0 = "model.layers.0."
        per_layer_attn = sum(numel[k] for k in shapes if k.startswith(p0 + "self_attn."))
        per_layer_mlp = sum(numel[k] for k in shapes if k.startswith(p0 + "mlp."))
        per_layer_moe = sum(numel[k] for k in shapes if k.startswith(p0 + "moe."))
        per_layer_norms = sum(numel[k] for k in shapes if k.endswith("layernorm.weight") and k.startswith(p0))

    sum_components = sum(c["params"] for c in components)
    assert sum_components == total, (sum_components, total)
    moe_summary = MOEMOD.moe_param_counts(moe_cfg, d, total_params=total)
    layer_breakdown = [
        {"layer": idx, **{k: c[k] for k in ("attention", "mlp", "moe", "norms", "params") if k in c}}
        for idx, c in enumerate([c for c in components if str(c.get("block", "")).startswith("layer_")])
    ]

    # operation shapes (symbolic B, T, S)
    if family == "gpt2":
        ops = [
            {"op": "embed", "inputs": [[ "B", "T"], ["B", "T"]], "output": ["B", "T", d], "detail": "wte[ids] + wpe[positions]"},
            {"op": "attn_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d], "detail": "LayerNorm gain+bias"},
            {"op": "qkv_proj", "inputs": [["B", "T", d]], "weight": [d, 3 * d], "output": ["B", "T", 3 * d], "detail": "fused Conv1D [in, out] + bias; sliced q|k|v"},
            {"op": "q_k_v", "inputs": [["B", "T", 3 * d]], "output": ["B", "T", H, dh], "detail": "each slice reshaped to ordinary MHA heads"},
            {"op": "scores", "inputs": [["B", H, "T", dh], ["B", H, "S+T", dh]], "output": ["B", H, "T", "S+T"], "detail": "q·k / sqrt(dh), causal mask"},
            {"op": "pattern", "inputs": [["B", H, "T", "S+T"]], "output": ["B", H, "T", "S+T"], "detail": "softmax over visible cached + current keys"},
            {"op": "value_mix", "inputs": [["B", H, "T", "S+T"], ["B", H, "S+T", dh]], "output": ["B", "T", H, dh]},
            {"op": "o_proj", "inputs": [["B", "T", H * dh]], "weight": [d, d], "output": ["B", "T", d], "detail": "Conv1D + bias"},
            {"op": "mlp_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d]},
            {"op": "mlp_fc", "inputs": [["B", "T", d]], "weight": [d, ff], "output": ["B", "T", ff], "detail": "c_fc Conv1D + bias -> GELU"},
            {"op": "mlp_out", "inputs": [["B", "T", ff]], "weight": [ff, d], "output": ["B", "T", d], "detail": "c_proj Conv1D + bias"},
            {"op": "final_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d]},
            {"op": "logits", "inputs": [["B", "T", d]], "weight": [V, d], "output": ["B", "T", V], "detail": "tied to wte.T"},
        ]
    else:
        bias_note = " + stored bias" if (att_b and family == "qwen2") else " (bias-free)"
        ops = [
            {"op": "embed", "inputs": [["B", "T"]], "output": ["B", "T", d], "detail": "token embedding gather"},
            {"op": "attn_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d], "detail": "RMSNorm"},
            {"op": "q_proj", "inputs": [["B", "T", d]], "weight": [H * dh, d], "output": ["B", "T", H, dh], "detail": f"linear{dot_suffix(att_b, family)}"},
            {"op": "k_proj", "inputs": [["B", "T", d]], "weight": [Hkv * dh, d], "output": ["B", "T", Hkv, dh], "detail": f"linear{dot_suffix(att_b, family)}"},
            {"op": "v_proj", "inputs": [["B", "T", d]], "weight": [Hkv * dh, d], "output": ["B", "T", Hkv, dh], "detail": f"linear{dot_suffix(att_b, family)}"},
            {"op": "rope", "inputs": [["B", "T", H, dh], ["B", "T", Hkv, dh]], "output": ["B", "T", H, dh], "detail": f"rotate_half, θ={resolved['rope_theta']}, scale factor {resolved['rope_scaling_factor'] or 1}"},
            {"op": "scores", "inputs": [["B", H, "T", dh], ["B", Hkv, "S+T", dh]], "output": ["B", H, "T", "S+T"], "detail": "GQA repeat_kv + local/global causal mask"},
            {"op": "pattern", "inputs": [["B", H, "T", "S+T"]], "output": ["B", H, "T", "S+T"], "detail": "softmax over visible key positions"},
            {"op": "value_mix", "inputs": [["B", H, "T", "S+T"], ["B", H, "S+T", dh]], "output": ["B", "T", H, dh]},
            {"op": "o_proj", "inputs": [["B", "T", H * dh]], "weight": [d, H * dh], "output": ["B", "T", d]},
            {"op": "mlp_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d], "detail": "RMSNorm"},
            {"op": "gate_proj", "inputs": [["B", "T", d]], "weight": [ff, d], "output": ["B", "T", ff], "detail": f"gate_proj -> {resolved['activation']}"},
            {"op": "up_proj", "inputs": [["B", "T", d]], "weight": [ff, d], "output": ["B", "T", ff]},
            {"op": "mlp_product", "inputs": [["B", "T", ff], ["B", "T", ff]], "output": ["B", "T", ff], "detail": "gated SwiGLU product"},
            {"op": "down_proj", "inputs": [["B", "T", ff]], "weight": [d, ff], "output": ["B", "T", d]},
            {"op": "final_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d]},
            {"op": "logits", "inputs": [["B", "T", d]], "weight": [V, d], "output": ["B", "T", V], "detail": "tied embedding.T" if tied else "separate lm_head"},
        ]
        if moe_cfg:
            E_m = int(moe_cfg["num_experts"])
            K_m = int(moe_cfg["num_experts_per_tok"])
            ff_m = int(moe_cfg["expert_intermediate_size"])
            ops.extend([
                {"op": "moe_router_logits", "inputs": [["B", "T", d]], "weight": [E_m, d], "output": ["B", "T", E_m],
                 "detail": f"layers {moe_cfg['layers']}: x2 @ router.T + editable router_coefficients"},
                {"op": "moe_router_probs", "inputs": [["B", "T", E_m]], "output": ["B", "T", E_m],
                 "detail": "softmax over experts; differentiable gate probabilities"},
                {"op": "moe_topk", "inputs": [["B", "T", E_m]], "output": ["B", "T", K_m],
                 "detail": f"deterministic top-{K_m}: probability desc, tie expert index asc; non-differentiable; renormalize={bool(moe_cfg['renormalize'])}"},
                {"op": "moe_capacity", "inputs": [["B", "T", K_m]], "output": ["B", "T", K_m],
                 "detail": f"capacity=ceil({moe_cfg['capacity_factor']} × B*T / {E_m}), overflow_policy={moe_cfg['overflow_policy']}; mask non-differentiable"},
                {"op": "moe_expert_mlp", "inputs": [["N_active", d]], "weight": [ff_m, d], "output": ["N_active", d],
                 "detail": f"only accepted assignments execute one of {E_m} gated expert MLPs (ff {ff_m})"},
                {"op": "moe_combine", "inputs": [["B", "T", d]], "output": ["B", "T", d],
                 "detail": f"weighted expert sum + shared_expert={bool(moe_cfg['shared_expert'])}; aux_weight={moe_cfg['aux_loss_weight']} on E×Σ f_e P_e"},
            ])
    # KV growth (fp32 compute cache bytes; derived; no allocation)
    kv_per_token = 2 * L * Hkv * dh * 4
    points = sorted(set([1, min(4, P), min(16, P), min(64, P), P]))
    kv_growth = [
        {"tokens": int(n), "bytes_fp32": int(n * kv_per_token), "mib": round(n * kv_per_token / (1024 * 1024), 6)}
        for n in points
    ]
    window_effective_bytes = int(min(P, resolved["sliding_window"]) * kv_per_token) if resolved.get("sliding_window") else None

    checkpoint_bytes = total * 4
    loaded_bytes = total * 8
    reg_est = total * 8
    training = {
        "basis": "derived fp32 CPU training-state estimate; not allocated by the builder or by model load",
        "weights_f32_bytes": total * 4,
        "gradients_f32_bytes": total * 4,
        "adam_m_f32_bytes": total * 4,
        "adam_v_f32_bytes": total * 4,
        "total_training_state_bytes": total * 16,
        "loaded_inference_model_bytes": loaded_bytes,
        "loaded_inference_note": "derived: F32 compute weights + F32 preserved original copy kept by Model",
        "checkpoint_f32_storage_bytes": checkpoint_bytes,
        "activation_scratch": "not included: depends on batch size, sequence length and chosen operations",
    }
    within = (total <= max_params and reg_est <= int(lim["max_alloc_bytes"]) and checkpoint_bytes <= int(lim["max_total_bytes"]))
    return {
        "labels": {
            "source": "derived from config and tensor-shape inventory before allocating tensors",
            "parameters": "hand-countable and equal to registry inspection; tied rows are stored and counted once",
            "memory": "estimated bytes; not allocated by preview",
            "training": "estimated buffers; no training happens during creation",
            "kv": "derived fp32 KV cache growth for full/unbounded cache; local windows can bound retention",
            "moe": "MoE resident counts include all stored experts; active counts are a top-k proportional per-token upper bound computed in Python; shared branch is always active",
        },
        "resolved": copy.deepcopy(dict(resolved)),
        "vocab_breakdown": {
            "byte_tokens": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "template": resolved["template"],
            "effective_tokenizer_vocab": resolved["tokenizer_effective_vocab"],
            "model_vocab_size": V,
            "extra_unused_rows": max(0, V - resolved["tokenizer_effective_vocab"]),
            "resolved_token_ids": {"eos": token_ids_preview(resolved, "eos_token_id"), "bos": resolved.get("bos_token_id"), "pad": resolved.get("pad_token_id")},
        },
        "params": {
            "total": int(total),
            "trainable": int(total),
            "resident": int(moe_summary.get("resident_total_params") if moe_cfg else total),
            "active": int(moe_summary.get("active_total_params") if moe_cfg else total),
            "moe": moe_summary,
            "tied_embeddings": bool(tied),
            "tied_rows_counted_once": True,
            "embedding_rows_params": int(embed),
            "lm_head_separate_params": int(unembed),
            "position_table_params": int(position),
            "per_layer": {
                "attention": int(per_layer_attn),
                "mlp": int(per_layer_mlp),
                "moe": int(per_layer_moe),
                "norms": int(per_layer_norms),
                "total": int(per_layer_attn + per_layer_mlp + per_layer_moe + per_layer_norms),
                "note": "layer-0 reference values; see layer_breakdown for mixed dense/MoE layer stacks",
            },
            "layer_breakdown": layer_breakdown,
            "all_layers": int(sum(c["params"] for c in components if str(c.get("block", "")).startswith("layer_"))),
            "components": components,
            "formula": (
                (
                    f"total(resident) = common({int(total - int(moe_summary['resident_moe_params']))}) + MoE resident({int(moe_summary['resident_moe_params'])} "
                    f"= {moe_summary['layer_count']} layers × [router {moe_summary['router_params_per_layer']} + "
                    f"{moe_summary['num_experts']} experts × {moe_summary['params_per_expert']} + shared {moe_summary['shared_params_per_layer']}]) ; "
                    f"active(top_k={moe_summary['top_k']} upper bound) = {int(moe_summary['active_total_params'])} "
                    f"= common({int(total - int(moe_summary['resident_moe_params']))}) + MoE active({int(moe_summary['active_moe_params'])})"
                ) if moe_cfg else (
                    ("total = wte(V×d) + wpe(P×d) + " if family == "gpt2" else "total = embed_tokens(V×d) + ")
                    + f"layers({L} × (attention {per_layer_attn} + MLP {per_layer_mlp} + norms {per_layer_norms})) + final_norm({final})"
                    + (" ; tied LM head counted once via wte" if family == "gpt2" else
                       (" ; tied LM head counted once via embed_tokens" if tied else f" + separate lm_head({unembed})"))
                )
            ),
        },
        "tensor_inventory": [{"name": k, "shape": list(v), "numel": int(math.prod(v)), "dtype": "F32"} for k, v in shapes.items()],
        "operation_shapes": {
            "symbols": {"B": "batch", "T": "current tokens/pass", "S": "cached keys", "d": d, "H": H, "Hk": Hkv, "dh": dh, "ff": ff, "V": V, "P": P, "L": L},
            "ops": ops,
            "block": {
                "layers": L, "input": ["B", "T", d],
                "attn_output": ["B", "T", d], "mlp_hidden": ["B", "T", ff],
                "kv_per_layer": ["B", Hkv, "S+T", dh],
            },
        },
        "training_buffers": training,
        "memory": {
            "checkpoint_f32_bytes": int(checkpoint_bytes),
            "registry_estimated_allocation_bytes": int(reg_est),
            "loaded_inference_model_bytes": int(loaded_bytes),
            "limits": {**dict(lim), "builder_max_params": max_params},
            "within_limits": bool(within),
            "kv_bytes_per_token_fp32": int(kv_per_token),
            "kv_bytes_per_token_mha_fp32": int(2 * L * H * dh * 4),
            "kv_growth": kv_growth,
            "kv_context_bytes_fp32": int(P * kv_per_token),
            "kv_window_bounded_bytes_fp32": window_effective_bytes,
            "kv_note": (
                f"sliding window {sliding_window} kept per local layer if cache eviction is enabled"
                if (sliding_window := resolved.get("sliding_window")) else "full causal attention (no sliding window)"
            ),
        },
        "config_preview": copy.deepcopy(dict(config)),
        "tokenizer_preview": {
            "type": "ByteLevel BPE (byte vocabulary, zero merges)",
            "base_bytes": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "effective_vocab": resolved["tokenizer_effective_vocab"],
            "template": resolved["template"],
        },
    }


def _cross_preview(resolved: Mapping[str, Any], config: Mapping[str, Any], tokenizer: Mapping[str, Any],
                   shapes: Mapping[str, tuple[int, ...]], lim: Mapping[str, Any], max_params: int) -> dict[str, Any]:
    cross = dict(resolved.get("cross") or {})
    d = int(resolved["hidden_size"]); H = int(resolved["num_attention_heads"])
    Hkv = int(resolved["num_key_value_heads"]); dh = int(resolved["head_dim"])
    ff = int(resolved["intermediate_size"]); L = int(resolved["layer_count"])
    Ld = int(cross.get("decoder_layers", 0)); P = int(resolved["max_position_embeddings"])
    Vs = int(cross.get("source_vocab_size", resolved["vocab_size"]))
    Vt = int(cross.get("target_vocab_size", 0)) or 0
    V = int(resolved["vocab_size"])
    tied_s = bool(cross.get("tie_source_embeddings")); tied_t = bool(cross.get("tie_target_embeddings"))
    att_b = bool(resolved.get("attention_bias"))
    numel = {k: int(math.prod(v)) for k, v in shapes.items()}
    total = sum(numel.values())
    components: list[dict[str, Any]] = [
        {"block": "source_embeddings", "name": f"source token embeddings (space {Vs})", "params": numel["encoder.embed_tokens.weight"],
         "tensors": [{"name": "encoder.embed_tokens.weight", "shape": list(shapes["encoder.embed_tokens.weight"]), "params": numel["encoder.embed_tokens.weight"]}]},
    ]
    if not tied_s:
        components.append({"block": "source_output_head", "name": f"encoder masked-token output head (source space {Vs})",
                           "params": numel["encoder.lm_head.weight"],
                           "tensors": [{"name": "encoder.lm_head.weight", "shape": list(shapes["encoder.lm_head.weight"]), "params": numel["encoder.lm_head.weight"]}]})
    else:
        components.append({"block": "source_output_head", "name": "encoder masked-token head (tied to source embeddings; counted once)",
                           "params": 0, "tensors": [], "tied_to": "encoder.embed_tokens.weight"})
    for i in range(L):
        pre = f"encoder.layers.{i}."
        attn = sum(numel[k] for k in shapes if k.startswith(pre + "self_attn."))
        mlp = sum(numel[k] for k in shapes if k.startswith(pre + "mlp."))
        norms = sum(numel[k] for k in shapes if k.endswith("layernorm.weight") and k.startswith(pre))
        components.append({"block": f"encoder_layer_{i}", "name": f"encoder layer {i} (bidirectional self-attention)", "params": attn + mlp + norms,
                           "attention": attn, "mlp": mlp, "norms": norms,
                           "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]})
    components.append({"block": "encoder_final_norm", "name": "encoder final RMSNorm", "params": numel["encoder.norm.weight"],
                       "tensors": [{"name": "encoder.norm.weight", "shape": list(shapes["encoder.norm.weight"]), "params": numel["encoder.norm.weight"]}]})
    if Ld > 0:
        components.append({"block": "target_embeddings", "name": f"target token embeddings (space {Vt})", "params": numel["decoder.embed_tokens.weight"],
                           "tensors": [{"name": "decoder.embed_tokens.weight", "shape": list(shapes["decoder.embed_tokens.weight"]), "params": numel["decoder.embed_tokens.weight"]}]})
        if not tied_t:
            components.append({"block": "target_output_head", "name": f"decoder target output head (space {Vt})", "params": numel["decoder.lm_head.weight"],
                               "tensors": [{"name": "decoder.lm_head.weight", "shape": list(shapes["decoder.lm_head.weight"]), "params": numel["decoder.lm_head.weight"]}]})
        else:
            components.append({"block": "target_output_head", "name": "decoder target head (tied to target embeddings; counted once)",
                               "params": 0, "tensors": [], "tied_to": "decoder.embed_tokens.weight"})
        for j in range(Ld):
            pre = f"decoder.layers.{j}."
            attn = sum(numel[k] for k in shapes if k.startswith(pre + "self_attn."))
            cross_attn = sum(numel[k] for k in shapes if k.startswith(pre + "cross_attn."))
            mlp = sum(numel[k] for k in shapes if k.startswith(pre + "mlp."))
            norms = sum(numel[k] for k in shapes if k.endswith("layernorm.weight") and k.startswith(pre))
            components.append({"block": f"decoder_layer_{j}", "name": f"decoder layer {j} (causal self + rectangular cross-attention)", "params": attn + cross_attn + mlp + norms,
                               "attention": attn + cross_attn, "self_attention": attn, "cross_attention": cross_attn,
                               "mlp": mlp, "norms": norms,
                               "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]})
        components.append({"block": "decoder_final_norm", "name": "decoder final RMSNorm", "params": numel["decoder.norm.weight"],
                           "tensors": [{"name": "decoder.norm.weight", "shape": list(shapes["decoder.norm.weight"]), "params": numel["decoder.norm.weight"]}]})
    sum_c = sum(int(c["params"]) for c in components)
    assert sum_c == total, (sum_c, total)
    layer_breakdown = [
        {"layer": idx, **{k: c[k] for k in ("name", "attention", "mlp", "norms", "params") if k in c}}
        for idx, c in enumerate([c for c in components if str(c.get("block", "")).startswith(("encoder_layer_", "decoder_layer_"))])
    ]
    ops: list[dict[str, Any]] = [
        {"op": "encoder_embed", "inputs": [["B", "Ts"]], "output": ["B", "Ts", d], "detail": f"source token space {Vs}"},
        {"op": "encoder_qkv_proj", "inputs": [["B", "Ts", d]], "output": ["B", "Ts", H, dh], "detail": f"RoPE on source position axis; GQA {H}Q/{Hkv}KV" + (" + stored biases" if att_b else " (bias-free)")},
        {"op": "encoder_scores", "inputs": [["B", H, "Ts", dh], ["B", H, "Ts", dh]], "output": ["B", H, "Ts", "Ts"], "detail": "bidirectional source self-attention square matrix; no future mask"},
        {"op": "encoder_pattern", "inputs": [["B", H, "Ts", "Ts"]], "output": ["B", H, "Ts", "Ts"], "detail": "softmax over visible source keys (visibility masks padding and hidden source span)"},
        {"op": "encoder_value_mix", "inputs": [["B", H, "Ts", "Ts"], ["B", H, "Ts", dh]], "output": ["B", "Ts", H, dh]},
        {"op": "encoder_mlp", "inputs": [["B", "Ts", d]], "output": ["B", "Ts", d], "detail": f"gated SwiGLU MLP ff={ff}; residual branches added to encoder stream"},
        {"op": "encoder_memory", "inputs": [["B", "Ts", d]], "output": ["B", "Ts", d], "detail": "final RMSNorm hidden state; source cache stores this memory"},
        {"op": "encoder_logits", "inputs": [["B", "Ts", d]], "output": ["B", "Ts", Vs], "detail": f"source output head over source space {Vs}"},
    ]
    if Ld > 0:
        ops.extend([
            {"op": "decoder_embed", "inputs": [["B", "Tt"]], "output": ["B", "Tt", d], "detail": f"separate target token space {Vt}; target position axis resets at 0"},
            {"op": "decoder_self_scores", "inputs": [["B", H, "Tt", dh], ["B", H, "S+Tt", dh]], "output": ["B", H, "Tt", "S+Tt"], "detail": "causal target self-attention: key_pos <= query_pos; future target tokens hidden"},
            {"op": "decoder_cross_scores", "inputs": [["B", H, "Tt", dh], ["B", H, "Ts", dh]], "output": ["B", H, "Tt", "Ts"], "detail": "rectangular cross-attention: Q from target decoder, K/V from source encoder memory (per decoder layer)"},
            {"op": "decoder_cross_pattern", "inputs": [["B", H, "Tt", "Ts"]], "output": ["B", H, "Tt", "Ts"], "detail": "softmax over source keys; source padding and hidden source span masked; source cache invalidation recomputes cross K/V"},
            {"op": "decoder_cross_value_mix", "inputs": [["B", H, "Tt", "Ts"], ["B", H, "Ts", dh]], "output": ["B", "Tt", H, dh]},
            {"op": "decoder_cross_add", "inputs": [["B", "Tt", d]], "output": ["B", "Tt", d], "detail": "separate residual branch after self-attention and before MLP; editable cross scale/head ablation"},
            {"op": "decoder_mlp", "inputs": [["B", "Tt", d]], "output": ["B", "Tt", d], "detail": "gated SwiGLU MLP; own residual branch"},
            {"op": "decoder_logits", "inputs": [["B", "Tt", d]], "output": ["B", "Tt", Vt], "detail": f"target output head over target space {Vt}; teacher forcing shifts inputs=target[:-1], labels=target[1:]"},
        ])
    kv_per_token_enc = 2 * L * Hkv * dh * 4
    kv_per_token_dec = 2 * Ld * Hkv * dh * 4
    kv_per_token_cross = 2 * Ld * Hkv * dh * 4
    kv_per_token = kv_per_token_enc + kv_per_token_dec + kv_per_token_cross
    points = sorted(set([1, min(4, P), min(16, P), P]))
    kv_growth = [{"tokens": int(n), "bytes_fp32": int(n * kv_per_token), "mib": round(n * kv_per_token / (1024 * 1024), 6)} for n in points]
    checkpoint_bytes = total * 4; loaded_bytes = total * 8; reg_est = total * 8
    training = {
        "basis": "derived fp32 CPU training-state estimate; not allocated by the builder or by model load",
        "weights_f32_bytes": total * 4, "gradients_f32_bytes": total * 4,
        "adam_m_f32_bytes": total * 4, "adam_v_f32_bytes": total * 4,
        "total_training_state_bytes": total * 16,
        "loaded_inference_model_bytes": loaded_bytes,
        "loaded_inference_note": "derived: F32 compute weights + F32 preserved original copy kept by Model",
        "checkpoint_f32_storage_bytes": checkpoint_bytes,
        "activation_scratch": "not included: depends on batch size, source/target lengths and chosen operations",
    }
    within = (total <= max_params and reg_est <= int(lim["max_alloc_bytes"]) and checkpoint_bytes <= int(lim["max_total_bytes"]))
    return {
        "labels": {
            "source": "derived from cross config and tensor-shape inventory before allocating tensors",
            "parameters": "hand-countable and equal to registry inspection; source and target token spaces have separate embeddings/heads",
            "memory": "estimated bytes; not allocated by preview",
            "training": "estimated buffers; no training happens during creation",
            "kv": "derived fp32 KV growth for separate source, cross-KV and target caches",
            "cross": "encoder-only uses bidirectional source attention and a masked-token head; encoder_decoder adds causal target self-attention and rectangular cross-attention with shifted targets; all math is in Python",
        },
        "resolved": copy.deepcopy(dict(resolved)),
        "vocab_breakdown": {
            "byte_tokens": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "template": resolved["template"],
            "effective_tokenizer_vocab": resolved["tokenizer_effective_vocab"],
            "model_vocab_size": V,
            "source_vocab_size": Vs, "target_vocab_size": Vt,
            "extra_unused_rows": max(0, V - resolved["tokenizer_effective_vocab"]),
            "resolved_token_ids": {"eos": token_ids_preview(resolved, "eos_token_id"), "bos": resolved.get("bos_token_id"),
                                   "pad": resolved.get("pad_token_id"), "mask": resolved.get("mask_token_id")},
        },
        "params": {
            "total": int(total), "trainable": int(total), "resident": int(total), "active": int(total),
            "moe": {"enabled": False, "resident": int(total), "active": int(total)},
            "tied_embeddings": bool(tied_s), "tied_rows_counted_once": True,
            "embedding_rows_params": int(numel["encoder.embed_tokens.weight"]),
            "lm_head_separate_params": int(numel.get("encoder.lm_head.weight", 0) + numel.get("decoder.lm_head.weight", 0)),
            "position_table_params": 0,
            "per_layer": {
                "attention": int(sum(int(c.get("attention", 0)) for c in components if c.get("block", "").startswith("encoder_layer_"))) // max(1, L),
                "mlp": int(sum(int(c.get("mlp", 0)) for c in components if c.get("block", "").startswith("encoder_layer_"))) // max(1, L),
                "norms": int(sum(int(c.get("norms", 0)) for c in components if c.get("block", "").startswith("encoder_layer_"))) // max(1, L),
                "total": int(sum(int(c.get("params", 0)) for c in components if c.get("block", "").startswith("encoder_layer_"))) // max(1, L),
            },
            "layer_breakdown": layer_breakdown,
            "all_layers": int(sum(int(c.get("params", 0)) for c in components if str(c.get("block", "")).startswith(("encoder_layer_", "decoder_layer_")))),
            "components": components,
            "formula": (
                f"total = source_embed({numel['encoder.embed_tokens.weight']})"
                + (f" + source_head({numel.get('encoder.lm_head.weight', 0)})" if not tied_s else "")
                + f" + encoder_layers({L} × [bidirectional attention + SwiGLU MLP + norms]) + encoder_norm({numel['encoder.norm.weight']})"
                + (f" + target_embed({numel.get('decoder.embed_tokens.weight', 0)})" if Ld else "")
                + (f" + target_head({numel.get('decoder.lm_head.weight', 0)})" if Ld and not tied_t else "")
                + (f" + decoder_layers({Ld} × [causal self-attention + cross-attention {H}Q->{Hkv}KV + MLP + norms]) + decoder_norm({numel.get('decoder.norm.weight', 0)})" if Ld else "")
                + (" ; tied heads reuse embedding rows counted once per side" if tied_s or tied_t else " ; separate source/target embeddings and output heads")
            ),
        },
        "tensor_inventory": [{"name": k, "shape": list(v), "numel": int(math.prod(v)), "dtype": "F32"} for k, v in shapes.items()],
        "operation_shapes": {
            "symbols": {"B": "batch", "Ts": "source tokens", "Tt": "target tokens", "S": "cached target keys",
                        "d": d, "H": H, "Hk": Hkv, "dh": dh, "ff": ff, "Vs": Vs, "Vt": Vt, "P": P, "L": L, "Ld": Ld},
            "ops": ops,
            "block": {"encoder_layers": L, "decoder_layers": Ld, "position_axes": ["source positions", "target positions"],
                      "separate_caches": ["source_encoder_memory", "cross_source_kv", "target_self_kv"] if Ld else ["source_encoder_memory"]},
        },
        "training_buffers": training,
        "memory": {
            "checkpoint_f32_bytes": int(checkpoint_bytes),
            "registry_estimated_allocation_bytes": int(reg_est),
            "loaded_inference_model_bytes": int(loaded_bytes),
            "limits": {**dict(lim), "builder_max_params": max_params},
            "within_limits": bool(within),
            "kv_bytes_per_token_fp32": int(kv_per_token),
            "kv_bytes_per_token_mha_fp32": int(2 * (L + 2 * Ld) * H * dh * 4),
            "kv_growth": kv_growth,
            "kv_context_bytes_fp32": int(P * kv_per_token),
            "kv_window_bounded_bytes_fp32": None,
            "kv_note": f"separate caches: encoder self {kv_per_token_enc} B/token + decoder self {kv_per_token_dec} B/token + cross source K/V {kv_per_token_cross} B/token (fp32, {Hkv} KV heads)",
        },
        "config_preview": copy.deepcopy(dict(config)),
        "tokenizer_preview": {
            "type": "ByteLevel BPE (byte vocabulary, zero merges)",
            "base_bytes": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "effective_vocab": resolved["tokenizer_effective_vocab"],
            "template": resolved["template"],
        },
        "cross": {
            "enabled": True, "arch_mode": resolved["arch_mode"],
            "source_vocab_size": Vs, "target_vocab_size": Vt,
            "encoder_layers": L, "decoder_layers": Ld,
            "source_attention": "bidirectional",
            "target_attention": "causal" if Ld else None,
            "shifted_targets": Ld > 0,
            "mask_token_id": resolved.get("mask_token_id"),
            "source_output_head": cross.get("source_output_head"),
            "target_output_head": cross.get("target_output_head"),
            "position_axes": {"source": "source_positions [0..Ts-1]", "target": "target_positions [0..Tt-1]" if Ld else None},
            "separate_caches": ["source_encoder_memory", "cross_source_kv", "target_self_kv"] if Ld else ["source_encoder_memory"],
            "config": copy.deepcopy(config.get("glassbox_cross") if isinstance(config, Mapping) else cross),
        },
    }


def _state_preview(resolved: Mapping[str, Any], config: Mapping[str, Any], tokenizer: Mapping[str, Any],
                   shapes: Mapping[str, tuple[int, ...]], lim: Mapping[str, Any], max_params: int) -> dict[str, Any]:
    ssm = dict(resolved.get("ssm") or {})
    d = int(resolved["hidden_size"]); H = int(resolved["num_attention_heads"])
    Hkv = int(resolved["num_key_value_heads"]); dh = int(resolved["head_dim"])
    ff = int(resolved["intermediate_size"]); L = int(resolved["layer_count"])
    P = int(resolved["max_position_embeddings"]); V = int(resolved["vocab_size"])
    tied = bool(resolved["tie_word_embeddings"]); att_b = bool(resolved.get("attention_bias"))
    Din = int(ssm.get("inner_size", 0)); N = int(ssm.get("state_dim", 0)); K = int(ssm.get("conv_kernel", 0))
    ssm_layers = [int(x) for x in ssm.get("layers", [])]
    attn_layers = [int(x) for x in ssm.get("attention_layers", [])]
    ssm_set = set(ssm_layers)
    numel = {k: int(math.prod(v)) for k, v in shapes.items()}
    total = sum(numel.values())
    components: list[dict[str, Any]] = [
        {"block": "token_embeddings", "name": "token embeddings", "params": numel["model.embed_tokens.weight"],
         "tensors": [{"name": "model.embed_tokens.weight", "shape": list(shapes["model.embed_tokens.weight"]), "params": numel["model.embed_tokens.weight"]}]},
    ]
    if tied:
        components.append({"block": "unembedding", "name": "LM head (tied to embedding rows; counted once)", "params": 0,
                           "tensors": [], "tied_to": "model.embed_tokens.weight",
                           "note": "tied rows are stored once: lm_head.weight is not saved"})
    else:
        components.append({"block": "unembedding", "name": "LM head (untied separate rows)", "params": numel["lm_head.weight"],
                           "tensors": [{"name": "lm_head.weight", "shape": list(shapes["lm_head.weight"]), "params": numel["lm_head.weight"]}]})
    for i in range(L):
        pre = f"model.layers.{i}."
        norms = sum(numel[k] for k in shapes if k.endswith("layernorm.weight") and k.startswith(pre))
        if i in ssm_set:
            ssm_p = sum(numel[k] for k in shapes if k.startswith(pre + "ssm."))
            comp = {"block": f"ssm_layer_{i}", "name": f"layer {i} (selective recurrent state-space block)",
                    "params": ssm_p + norms, "attention": 0, "mlp": 0, "recurrent": ssm_p, "norms": norms,
                    "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]}
        else:
            attn = sum(numel[k] for k in shapes if k.startswith(pre + "self_attn."))
            mlp = sum(numel[k] for k in shapes if k.startswith(pre + "mlp."))
            comp = {"block": f"attention_layer_{i}", "name": f"layer {i} (causal attention + MLP)", "params": attn + mlp + norms,
                    "attention": attn, "mlp": mlp, "recurrent": 0, "norms": norms,
                    "tensors": [{"name": k, "shape": list(shapes[k]), "params": numel[k]} for k in shapes if k.startswith(pre)]}
        components.append(comp)
    final = numel["model.norm.weight"]
    components.append({"block": "final_norm", "name": "final RMSNorm gain", "params": final,
                       "tensors": [{"name": "model.norm.weight", "shape": list(shapes["model.norm.weight"]), "params": final}]})
    sum_components = sum(int(c["params"]) for c in components)
    assert sum_components == total, (sum_components, total)
    layer_components = [c for c in components if str(c.get("block", "")).startswith(("ssm_layer_", "attention_layer_"))]
    layer_breakdown = [
        {"layer": idx, "kind": "ssm" if idx in ssm_set else "attention",
         "name": c.get("name"), "attention": c.get("attention", 0), "mlp": c.get("mlp", 0),
         "recurrent": c.get("recurrent", 0), "norms": c.get("norms", 0), "params": c.get("params", 0)}
        for idx, c in enumerate(layer_components)
    ]
    ssm_params_total = sum(int(c.get("recurrent", 0)) for c in layer_components)
    attn_params_total = sum(int(c.get("attention", 0)) + int(c.get("mlp", 0)) for c in layer_components)
    norm_layer_params = sum(int(c.get("norms", 0)) for c in layer_components)
    ops: list[dict[str, Any]] = [
        {"op": "embed", "inputs": [["B", "T"]], "output": ["B", "T", d], "detail": "token embedding gather"},
    ]
    if ssm_layers:
        ops += [
            {"op": "ssm_input_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d], "detail": "RMSNorm pre-norm gain"},
            {"op": "ssm_in_proj", "inputs": [["B", "T", d]], "weight": [2 * Din, d], "output": ["B", "T", 2 * Din],
             "detail": "learned input projection; rows [0:d_in) = u_raw, rows [d_in:2*d_in) = gate pre-activation z"},
            {"op": "ssm_conv1d", "inputs": [["B", "T", Din]], "weight": [Din, 1, K], "output": ["B", "T", Din],
             "detail": f"causal depthwise conv kernel {K}; conv buffer [B,{Din},{max(0, K - 1)}] holds last K-1 inputs (zero left padding)"},
            {"op": "ssm_dt_softplus", "inputs": [["B", "T", Din]], "weight": [Din, Din], "output": ["B", "T", Din],
             "detail": f"dt = decay_scale * clamp(softplus(c @ W_dt^T + b_dt), {ssm.get('dt_min')}, {ssm.get('dt_max')}) (input-dependent time step)"},
            {"op": "ssm_B_proj", "inputs": [["B", "T", Din]], "weight": [N, Din], "output": ["B", "T", N],
             "detail": "input-dependent coefficient B_t"},
            {"op": "ssm_C_proj", "inputs": [["B", "T", Din]], "weight": [N, Din], "output": ["B", "T", N],
             "detail": "input-dependent coefficient C_t"},
            {"op": "ssm_discretize", "inputs": [["B", "T", Din], ["B", "T", N]], "output": ["B", "T", Din, N],
             "detail": "A = -softplus(A_log) < 0; A_bar = exp(dt * A); B_bar = dt * B (zero-order-hold decay, Euler input)"},
            {"op": "ssm_state_update", "inputs": [["B", "T", Din, N]], "output": ["B", "T", Din, N],
             "detail": "s_t = A_bar_t * s_{t-1} + B_bar_t * c_t; recurrent state [B, Din, N] is fixed-size and distinct from KV"},
            {"op": "ssm_output", "inputs": [["B", "T", Din, N]], "weight": [Din], "output": ["B", "T", Din],
             "detail": "y_t = sum_n C_t[n] * s_t[:,n] + D * c_t (skip D)"},
            {"op": "ssm_gate", "inputs": [["B", "T", Din]], "output": ["B", "T", Din], "detail": "gate = silu(z_t)"},
            {"op": "ssm_out_proj", "inputs": [["B", "T", Din]], "weight": [d, Din], "output": ["B", "T", d],
             "detail": "out = (y * silu(z)) @ W_out^T; residual add into stream"},
        ]
    if attn_layers:
        ops += [
            {"op": "attn_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d], "detail": "RMSNorm on attention layers only"},
            {"op": "qkv_proj", "inputs": [["B", "T", d]], "weight": [H * dh, d], "output": ["B", "T", H, dh],
             "detail": f"causal attention GQA {H}Q/{Hkv}KV with RoPE"},
            {"op": "scores", "inputs": [["B", H, "T", dh], ["B", H, "T", dh]], "output": ["B", H, "T", "T"],
             "detail": "causal mask key_pos <= query_pos"},
            {"op": "pattern", "inputs": [["B", H, "T", "T"]], "output": ["B", H, "T", "T"], "detail": "softmax over visible keys"},
            {"op": "value_mix", "inputs": [["B", H, "T", "T"], ["B", H, "T", dh]], "output": ["B", "T", H, dh]},
            {"op": "o_proj", "inputs": [["B", "T", H * dh]], "weight": [d, H * dh], "output": ["B", "T", d]},
            {"op": "mlp", "inputs": [["B", "T", d]], "weight": [ff, d], "output": ["B", "T", d], "detail": "gated SwiGLU MLP"},
        ]
    ops += [
        {"op": "final_norm", "inputs": [["B", "T", d]], "output": ["B", "T", d]},
        {"op": "logits", "inputs": [["B", "T", d]], "weight": [V, d], "output": ["B", "T", V],
         "detail": "tied embedding.T" if tied else "separate lm_head"},
    ]
    mem = STATEMOD.memory_comparison(ssm, Hkv=Hkv, dh=dh, P=P)
    kv_per_token = int(mem["kv"]["bytes_per_token_fp32"])
    recurrent_total = int(mem["recurrent"]["bytes_total_fp32"])
    kv_growth = [
        {"tokens": int(row["tokens"]), "bytes_fp32": int(row["kv_bytes_fp32"]),
         "recurrent_bytes_fp32": int(row["recurrent_bytes_fp32"]),
         "total_bytes_fp32": int(row["total_bytes_fp32"]),
         "mib": round(row["kv_bytes_fp32"] / (1024 * 1024), 6)}
        for row in mem["growth"]
    ]
    summary_for_caps = {
        "hidden_size": d, "num_attention_heads": H, "num_key_value_heads": Hkv, "head_dim": dh,
        "num_hidden_layers": L, "intermediate_size": ff, "vocab_size": V,
        "max_position_embeddings": P, "hidden_act": resolved.get("activation"),
        "rms_norm_eps": resolved.get("norm_eps"), "rope_theta": resolved.get("rope_theta"),
        "tie_word_embeddings": tied, "attention_bias": att_b, "arch_mode": resolved["arch_mode"],
        "glassbox_family": resolved["family"], "ssm": ssm,
    }
    caps = STATEMOD.capabilities_from_summary(summary_for_caps, {
        "effective_vocab_size": resolved.get("tokenizer_effective_vocab"), "eos_id": resolved.get("eos_token_id"),
    })
    inv = STATEMOD.parameter_inventory(
        ssm, hidden_size=d, heads=H, kv_heads=Hkv, head_dim=dh, ff=ff, vocab=V,
        tied=tied, att_b=att_b, layer_count=L,
    )
    checkpoint_bytes = total * 4; loaded_bytes = total * 8; reg_est = total * 8
    training = {
        "basis": "derived fp32 CPU training-state estimate; not allocated by the builder or by model load",
        "weights_f32_bytes": total * 4, "gradients_f32_bytes": total * 4,
        "adam_m_f32_bytes": total * 4, "adam_v_f32_bytes": total * 4,
        "total_training_state_bytes": total * 16,
        "loaded_inference_model_bytes": loaded_bytes,
        "loaded_inference_note": "derived: F32 compute weights + F32 preserved original copy kept by Model",
        "checkpoint_f32_storage_bytes": checkpoint_bytes,
        "activation_scratch": "not included: depends on batch size, sequence length and chosen operations",
    }
    within = (total <= max_params and reg_est <= int(lim["max_alloc_bytes"]) and checkpoint_bytes <= int(lim["max_total_bytes"]))
    ssm_per_layer = ssm_params_total // max(1, len(ssm_layers))
    attn_per_layer = attn_params_total // max(1, len(attn_layers))
    return {
        "labels": {
            "source": "derived from state-space config and tensor-shape inventory before allocating tensors",
            "parameters": "hand-countable and equal to registry inspection; tied rows are counted once",
            "memory": "estimated bytes; not allocated by preview",
            "training": "estimated buffers; no training happens during creation",
            "kv": "KV growth applies only to attention layers (0 B/token in pure ssm); recurrent state + conv buffer is fixed-size per SSM layer and distinct from KV",
            "state": "selective state-space recurrence and optional attention layers; all math is in Python",
        },
        "resolved": copy.deepcopy(dict(resolved)),
        "vocab_breakdown": {
            "byte_tokens": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "template": resolved["template"],
            "effective_tokenizer_vocab": resolved["tokenizer_effective_vocab"],
            "model_vocab_size": V,
            "extra_unused_rows": max(0, V - resolved["tokenizer_effective_vocab"]),
            "resolved_token_ids": {"eos": token_ids_preview(resolved, "eos_token_id"),
                                   "bos": resolved.get("bos_token_id"), "pad": resolved.get("pad_token_id")},
        },
        "params": {
            "total": int(total), "trainable": int(total), "resident": int(total), "active": int(total),
            "moe": {"enabled": False, "resident": int(total), "active": int(total)},
            "tied_embeddings": tied, "tied_rows_counted_once": True,
            "embedding_rows_params": int(numel["model.embed_tokens.weight"]),
            "lm_head_separate_params": int(numel.get("lm_head.weight", 0)),
            "position_table_params": 0,
            "per_layer": {
                "attention": int(attn_per_layer), "mlp": 0, "moe": 0, "recurrent": int(ssm_per_layer),
                "norms": int(norm_layer_params // max(1, L)),
                "total": int((ssm_per_layer if ssm_layers else 0) + (attn_per_layer if attn_layers else 0)),
                "note": "layer reference values; see layer_breakdown for mixed SSM/attention layers",
            },
            "layer_breakdown": layer_breakdown,
            "all_layers": int(ssm_params_total + attn_params_total + norm_layer_params),
            "components": components,
            "formula": (
                f"total = embed_tokens({numel['model.embed_tokens.weight']})"
                + (f" + lm_head({numel.get('lm_head.weight', 0)})" if not tied else " ; tied LM head counted once")
                + f" + SSM layers({len(ssm_layers)} × selective block) = {ssm_params_total}"
                + (f" + attention+MLP layers({len(attn_layers)}) = {attn_params_total}" if attn_layers else "")
                + f" + layer norms({norm_layer_params}) + final_norm({final})"
            ),
        },
        "tensor_inventory": [{"name": k, "shape": list(v), "numel": int(math.prod(v)), "dtype": "F32"} for k, v in shapes.items()],
        "operation_shapes": {
            "symbols": {"B": "batch", "T": "tokens", "S": "cached attention keys", "d": d, "H": H, "Hk": Hkv,
                        "dh": dh, "ff": ff, "V": V, "P": P, "L": L, "Din": Din, "N": N, "K": K},
            "ops": ops,
            "block": {"layers": L, "ssm_layers": ssm_layers, "attention_layers": attn_layers,
                      "input": ["B", "T", d], "recurrent_state_per_layer": ["B", Din, N],
                      "conv_buffer_per_layer": ["B", Din, max(0, K - 1)],
                      "attention_kv_per_layer": ["B", Hkv, "S+T", dh] if attn_layers else None},
        },
        "training_buffers": training,
        "memory": {
            "checkpoint_f32_bytes": int(checkpoint_bytes),
            "registry_estimated_allocation_bytes": int(reg_est),
            "loaded_inference_model_bytes": int(loaded_bytes),
            "limits": {**dict(lim), "builder_max_params": max_params},
            "within_limits": bool(within),
            "kv_bytes_per_token_fp32": int(kv_per_token),
            "kv_bytes_per_token_mha_fp32": int(2 * len(attn_layers) * H * dh * 4),
            "kv_growth": kv_growth,
            "kv_context_bytes_fp32": int(P * kv_per_token),
            "kv_window_bounded_bytes_fp32": None,
            "recurrent_memory_bytes_fp32": int(recurrent_total),
            "recurrent_memory_bytes_per_layer_fp32": int(mem["recurrent"]["bytes_per_layer_fp32"]),
            "recurrent_memory_note": "fixed-size per SSM layer, independent of sequence length; distinct from KV",
            "kv_note": mem["kv"]["note"],
        },
        "config_preview": copy.deepcopy(dict(config)),
        "tokenizer_preview": {
            "type": "ByteLevel BPE (byte vocabulary, zero merges)",
            "base_bytes": BYTE_BASE,
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "effective_vocab": resolved["tokenizer_effective_vocab"],
            "template": resolved["template"],
        },
        "state": {
            "enabled": True, "arch_mode": resolved["arch_mode"],
            "ssm_layers": ssm_layers, "attention_layers": attn_layers,
            "recurrent_layers": ssm_layers,
            "state_dim": N, "inner_size": Din, "conv_kernel": K,
            "dt_min": ssm.get("dt_min"), "dt_max": ssm.get("dt_max"),
            "recurrence": STATEMOD.recurrence_doc(ssm),
            "parameter_inventory": inv,
            "memory_comparison": mem,
            "capabilities": caps,
            "attention_tools": {
                "supported": bool(attn_layers), "layers": attn_layers,
                "unavailable_tools": list(caps["attention"]["unavailable_tools"]),
            },
            "unavailable_attention_tools": list(caps["attention"]["unavailable_tools"]),
            "config": copy.deepcopy(config.get(STATEMOD.STATE_CONFIG_KEY) if isinstance(config, Mapping) else ssm),
        },
    }


def token_ids_preview(resolved: Mapping[str, Any], key: str) -> int | None:
    return resolved.get(key)


def dot_suffix(att_b: bool, family: str) -> str:
    return " + stored bias" if (att_b and family == "qwen2") else " (bias-free)"


def validate_request(body: Any, *, allow_create_fields: bool = False) -> dict[str, Any]:
    """Public validation entry used by preview/create endpoints."""
    spec, errors = _merge_spec(body)
    if allow_create_fields and isinstance(body, Mapping):
        allowed = {"spec", "preset", "activate", "expected_model_revision", "swap_id"}
        for k in body.keys():
            if str(k) not in allowed:
                errors.append(_mkerr(str(k), "invalid_request", f"unknown request field {k!r}", allowed=sorted(allowed)))
    elif isinstance(body, Mapping):
        allowed = {"spec", "preset"}
        for k in body.keys():
            if str(k) not in allowed:
                errors.append(_mkerr(str(k), "invalid_request", f"unknown request field {k!r}", allowed=sorted(allowed)))
    res = _validate_spec(spec, errors)
    return res


def preview_request(body: Any) -> dict[str, Any]:
    res = validate_request(body)
    out = {
        "ok": True,
        "schema": BUILDER_SCHEMA,
        "version": BUILDER_VERSION,
        "valid": bool(res["valid"]),
        "errors": res["errors"],
        "warnings": res["warnings"],
        "spec": res["spec"],
        "resolved": res["resolved"],
        "preview": res["preview"],
        "limits": res["limits"],
        "labels": {
            "preview": "derived counts, shapes and memory estimates before tensor allocation; no model state changed",
            "errors": "field-level diagnostics; creation rejects invalid geometry or excessive memory",
            "untrained": "any created model starts randomly initialized and untrained",
        },
    }
    return out


# ---------------------------------------------------------------- tensor init
def _xavier_limit(shape: Sequence[int], name: str) -> tuple[int, int]:
    if len(shape) == 2:
        if name.startswith("transformer.") and any(x in name for x in ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")):
            # GPT-2 Conv1D weights are stored [in, out]
            return int(shape[0]), int(shape[1])
        return int(shape[1]), int(shape[0])
    return int(shape[-1]), int(shape[-1])


def build_tensors(resolved: Mapping[str, Any], config: Mapping[str, Any], shapes: Mapping[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
    """Deterministic seeded initialization in a fixed tensor order."""
    family = resolved["family"]
    init = resolved["initializer"]
    if not isinstance(init, Mapping):
        raise _err("invalid_config", "initializer is missing", reason="invalid_initializer")
    kind = str(init["kind"])
    seed = int(resolved["seed"])
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out: dict[str, torch.Tensor] = {}

    def random_tensor(name: str, shape: Sequence[int]) -> torch.Tensor:
        if kind == "normal":
            t = torch.randn(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * float(init["std"])
        elif kind == "uniform":
            rng = float(init["range"])
            t = (torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * rng
        else:
            fan_in, fan_out = _xavier_limit(shape, name)
            limit = float(init["gain"]) * math.sqrt(6.0 / max(1, fan_in + fan_out))
            t = (torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * limit
        return t.contiguous()

    def fixed(name: str) -> torch.Tensor:
        shape = shapes[name]
        if name.endswith((".bias", ".c_attn.bias", ".c_proj.bias", ".c_fc.bias", ".q_proj.bias", ".k_proj.bias", ".v_proj.bias", ".ln_1.bias", ".ln_2.bias", "ln_f.bias")):
            return torch.zeros(tuple(int(x) for x in shape), dtype=torch.float32)
        return torch.ones(tuple(int(x) for x in shape), dtype=torch.float32)

    if resolved.get("cross"):
        order = CROSSMOD.tensor_init_order(resolved["cross"])
        shape_keys = set(shapes.keys())
        for name in order:
            if name not in shapes:
                continue
            if name.endswith("norm.weight"):
                out[name] = torch.ones(tuple(int(x) for x in shapes[name]), dtype=torch.float32)
            elif name.endswith(".bias"):
                out[name] = torch.zeros(tuple(int(x) for x in shapes[name]), dtype=torch.float32)
            else:
                out[name] = random_tensor(name, shapes[name])
        missing_cross = sorted(shape_keys - set(out.keys()))
        if missing_cross:
            for name in missing_cross:
                if name.endswith("norm.weight"):
                    out[name] = torch.ones(tuple(int(x) for x in shapes[name]), dtype=torch.float32)
                elif name.endswith(".bias"):
                    out[name] = torch.zeros(tuple(int(x) for x in shapes[name]), dtype=torch.float32)
                else:
                    out[name] = random_tensor(name, shapes[name])
    elif resolved.get("ssm"):
        ssm_cfg = resolved["ssm"]
        order = STATEMOD.tensor_init_order(
            ssm_cfg, layer_count=int(resolved["layer_count"]),
            tied=bool(resolved["tie_word_embeddings"]), att_b=bool(resolved["attention_bias"]),
        )
        shape_keys = set(shapes.keys())

        def state_random(name: str) -> torch.Tensor:
            t = random_tensor(name, shapes[name])
            # Keep the seeded draw order identical; scale SSM block matrices so
            # random-weight recurrent state trajectories are visible in the
            # workbench while remaining finite and well-conditioned.
            if ".ssm." in name:
                if name.endswith("conv1d.weight"):
                    t = t * 25.0
                elif name.endswith(("B_proj.weight", "C_proj.weight")):
                    t = t * 20.0
                elif name.endswith(("in_proj.weight", "out_proj.weight")):
                    t = t * 10.0
                elif name.endswith("dt_proj.weight"):
                    t = t * 5.0
            return t.contiguous()

        for name in order:
            if name not in shapes:
                continue
            shape = tuple(int(x) for x in shapes[name])
            if name.endswith("ssm.A_log"):
                out[name] = STATEMOD.init_a_log(shape, ssm_cfg)
            elif name.endswith("ssm.D"):
                out[name] = torch.ones(shape, dtype=torch.float32)
            elif name.endswith("ssm.dt_proj.bias"):
                out[name] = STATEMOD.init_dt_bias(shape, ssm_cfg)
            elif name.endswith(".bias"):
                out[name] = torch.zeros(shape, dtype=torch.float32)
            elif name.endswith(".weight") and ("layernorm" in name or name == "model.norm.weight"):
                out[name] = torch.ones(shape, dtype=torch.float32)
            else:
                out[name] = state_random(name)
        missing_state = sorted(shape_keys - set(out.keys()))
        if missing_state:
            for name in missing_state:
                shape = tuple(int(x) for x in shapes[name])
                if name.endswith("ssm.A_log"):
                    out[name] = STATEMOD.init_a_log(shape, ssm_cfg)
                elif name.endswith("ssm.D"):
                    out[name] = torch.ones(shape, dtype=torch.float32)
                elif name.endswith("ssm.dt_proj.bias"):
                    out[name] = STATEMOD.init_dt_bias(shape, ssm_cfg)
                elif name.endswith(".bias"):
                    out[name] = torch.zeros(shape, dtype=torch.float32)
                elif name.endswith(".weight") and ("layernorm" in name or name == "model.norm.weight"):
                    out[name] = torch.ones(shape, dtype=torch.float32)
                else:
                    out[name] = state_random(name)
    elif family == "gpt2":
        # The order is fixed and documented; every random matrix consumes from the same seeded generator.
        order = ["transformer.wte.weight", "transformer.wpe.weight"]
        for i in range(int(resolved["layer_count"])):
            p = f"transformer.h.{i}."
            order += [p + "ln_1.weight", p + "ln_1.bias", p + "ln_2.weight", p + "ln_2.bias",
                      p + "attn.c_attn.weight", p + "attn.c_attn.bias", p + "attn.c_proj.weight", p + "attn.c_proj.bias",
                      p + "mlp.c_fc.weight", p + "mlp.c_fc.bias", p + "mlp.c_proj.weight", p + "mlp.c_proj.bias"]
        order += ["transformer.ln_f.weight", "transformer.ln_f.bias"]
        for name in order:
            if name not in shapes:
                continue
            if name.endswith((".ln_1.weight", ".ln_2.weight", "ln_f.weight")):
                out[name] = torch.ones(tuple(shapes[name]), dtype=torch.float32)
            elif name.endswith((".bias",)):
                out[name] = torch.zeros(tuple(shapes[name]), dtype=torch.float32)
            else:
                out[name] = random_tensor(name, shapes[name])
    else:
        order = ["model.embed_tokens.weight"]
        if not bool(resolved["tie_word_embeddings"]):
            order.append("lm_head.weight")
        moe_cfg = resolved.get("moe") if isinstance(resolved.get("moe"), Mapping) else None
        moe_layers = set(int(x) for x in moe_cfg.get("layers", [])) if moe_cfg else set()
        for i in range(int(resolved["layer_count"])):
            p = f"model.layers.{i}."
            order += [p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
                      p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight",
                      p + "self_attn.o_proj.weight"]
            if p + "self_attn.q_proj.bias" in shapes:
                order += [p + "self_attn.q_proj.bias", p + "self_attn.k_proj.bias", p + "self_attn.v_proj.bias"]
            if moe_cfg and i in moe_layers:
                E_m = int(moe_cfg["num_experts"])
                order.append(p + "moe.router.weight")
                for e in range(E_m):
                    ep = p + f"moe.experts.{e}."
                    order += [ep + "gate_proj.weight", ep + "up_proj.weight", ep + "down_proj.weight"]
                if bool(moe_cfg.get("shared_expert", False)):
                    sp = p + "moe.shared."
                    order += [sp + "gate_proj.weight", sp + "up_proj.weight", sp + "down_proj.weight"]
            else:
                order += [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"]
        order += ["model.norm.weight"]
        for name in order:
            if name not in shapes:
                continue
            if name.endswith((".bias",)):
                out[name] = torch.zeros(tuple(shapes[name]), dtype=torch.float32)
            elif name.endswith(".weight") and ("layernorm" in name or name == "model.norm.weight"):
                out[name] = torch.ones(tuple(shapes[name]), dtype=torch.float32)
            else:
                out[name] = random_tensor(name, shapes[name])
    if set(out.keys()) != set(shapes.keys()):
        missing = sorted(set(shapes) - set(out))
        extra = sorted(set(out) - set(shapes))
        raise _err("internal_error", f"initializer tensor inventory mismatch missing={missing[:4]} extra={extra[:4]}",
                   status=500, reason="tensor_inventory_mismatch")
    for name, t in out.items():
        if tuple(t.shape) != tuple(shapes[name]):
            raise _err("internal_error", f"tensor {name} shape mismatch", status=500, reason="shape_mismatch")
    return out


def weight_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().to("cpu", torch.float32).contiguous()
        h.update(name.encode("utf-8"))
        h.update(json.dumps(list(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def _tensor_summary(name: str, t: torch.Tensor) -> dict[str, Any]:
    x = t.detach().float()
    return {
        "name": name, "shape": list(t.shape), "numel": int(t.numel()),
        "mean": float(x.mean()) if x.numel() else 0.0,
        "std": float(x.std(unbiased=False)) if x.numel() > 1 else 0.0,
        "min": float(x.min()) if x.numel() else 0.0,
        "max": float(x.max()) if x.numel() else 0.0,
        "abs_mean": float(x.abs().mean()) if x.numel() else 0.0,
    }


def distribution_report(tensors: Mapping[str, torch.Tensor], resolved: Mapping[str, Any]) -> dict[str, Any]:
    per_tensor = [_tensor_summary(name, t) for name, t in tensors.items()]
    total = sum(int(t.numel()) for t in tensors.values())
    sum_mean = sum(s["mean"] * s["numel"] for s in per_tensor) / max(1, total)
    # exact global std from per-tensor sums (avoid concatenating large tensors)
    mean_sq = sum((float(t.detach().float().pow(2).sum())) for t in tensors.values()) / max(1, total)
    var = max(0.0, mean_sq - sum_mean * sum_mean)
    lo = min((s["min"] for s in per_tensor), default=0.0)
    hi = max((s["max"] for s in per_tensor), default=0.0)
    init = resolved.get("initializer") or {}
    theoretical = {}
    if init.get("kind") == "normal":
        theoretical = {"kind": "normal", "mean": 0.0, "std": float(init.get("std", 0.0))}
    elif init.get("kind") == "uniform":
        r = float(init.get("range", 0.0))
        theoretical = {"kind": "uniform", "mean": 0.0, "std": r / math.sqrt(3.0), "range": r}
    else:
        theoretical = {"kind": "xavier_uniform", "note": "fan-in/out dependent bound × gain; no single global std"}
    return {
        "labels": {
            "source": "sampled after deterministic CPU initialization; exact per-tensor statistics",
            "theoretical": "derived from the initializer parameters (not sampled)",
        },
        "overall": {
            "tensors": len(per_tensor), "values": int(total),
            "mean": sum_mean, "std": math.sqrt(var), "min": lo, "max": hi,
        },
        "theoretical": theoretical,
        "tensors": per_tensor,
    }


# ---------------------------------------------------------------- checkpoints
def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", str(name or "model")).strip("-").lower()
    return (s[:28] or "model")


def _is_scratch_trained_meta(meta: Mapping[str, Any] | None) -> bool:
    return bool(
        isinstance(meta, Mapping)
        and meta.get("source") == "scratch_training"
        and meta.get("trained") is True
        and meta.get("untrained") is False
        and int(meta.get("training_steps") or 0) > 0
    )


def _format_scratch_training_label(trained: Mapping[str, Any]) -> str:
    t_rounds = int(trained.get("rounds") or 0)
    t_title = str(trained.get("text_title") or "your text")
    t_size = str(trained.get("size_label") or trained.get("size") or "")
    t_secs = trained.get("seconds")
    label = (
        f"trained from scratch on {t_title}"
        + (f" ({t_size})" if t_size else "")
        + f" for {t_rounds:,} rounds"
        + (f" in {float(t_secs):g} seconds" if isinstance(t_secs, (int, float)) else "")
    )
    if trained.get("edited"):
        label += ", then edited"
    return label


class BuiltModelStore:
    """Owner-private immutable checkpoints below one workspace directory.

    All paths are derived from a validated opaque ``built-...`` id; clients never
    supply filesystem paths.  Checkpoints are staged, validated by the registry
    adapter, then renamed atomically into place.  Files are mode 0600 and
    directories mode 0700.
    """

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "builder"
        self.models_dir = self.root / "models"
        self._lock = threading.RLock()

    def _check_models_dir(self, *, create: bool = True) -> Path:
        for p in (self.root, self.models_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "builder storage directory must not be a symlink", status=409, reason="unsafe_path")
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.root, 0o700)
            except Exception:
                pass
            self.models_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.models_dir, 0o700)
            except Exception:
                pass
        if not self.models_dir.is_dir():
            return self.models_dir
        try:
            root_r = self.workspace_dir.resolve()
            md_r = self.models_dir.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve builder storage root", status=409, reason="unsafe_path")
        if md_r != root_r and root_r not in md_r.parents:
            raise _err("unsafe_path", "builder storage escaped the workspace directory", status=409, reason="unsafe_path")
        return self.models_dir

    @staticmethod
    def validate_id(model_id: Any) -> str:
        if not isinstance(model_id, str) or not BUILDER_ID_RE.match(model_id) or ".." in model_id or "/" in model_id or "\\" in model_id:
            raise _err("invalid_request", "built model id is invalid", status=400, reason="invalid_model_id")
        return model_id

    def path_for(self, model_id: str) -> Path:
        model_id = self.validate_id(model_id)
        models_dir = self._check_models_dir(create=False)
        p = models_dir / model_id
        if p.is_symlink() or not p.is_dir():
            raise _err("not_found", f"built model {model_id!r} was not found in this private workspace", status=404,
                       reason="unknown_model", model_id=model_id)
        try:
            if p.resolve().parent != models_dir.resolve():
                raise _err("unsafe_path", "built model path escaped its store", status=409, reason="unsafe_path")
        except BuilderError:
            raise
        except Exception:
            raise _err("unsafe_path", "cannot resolve built model path", status=409, reason="unsafe_path")
        return p

    def exists(self, model_id: str) -> bool:
        try:
            self.path_for(model_id)
            return True
        except BuilderError:
            return False

    def delete(self, model_id: str) -> None:
        shutil.rmtree(self.path_for(model_id))

    def _allocate_id(self, name: str, digest: str, models_dir: Path) -> str:
        suffix = re.sub(r"[^0-9a-f]", "", str(digest).lower())[:10] or secrets_hex(5)
        base = f"built-{_slugify(name)}-{suffix}"
        if len(base) > 96:
            base = base[:96]
        candidate = base
        idx = 2
        while (models_dir / candidate).exists() or (models_dir / candidate).is_symlink():
            candidate = f"{base}-{idx}"
            idx += 1
        if not BUILDER_ID_RE.match(candidate):
            base = f"built-model-{suffix}"
            candidate = base
            idx = 2
            while (models_dir / candidate).exists() or (models_dir / candidate).is_symlink():
                candidate = f"{base}-{idx}"
                idx += 1
        return candidate

    def _read_meta(self, model_id: str) -> dict[str, Any] | None:
        p = self.path_for(model_id) / BUILDER_META_FILE
        if p.is_symlink() or not p.is_file():
            return None
        try:
            if p.stat().st_size > 262144:
                return None
            obj = json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
            if not isinstance(obj, dict) or obj.get("schema") != PROVENANCE_SCHEMA or int(obj.get("version", 0)) != PROVENANCE_VERSION:
                return None
            return obj
        except Exception:
            return None

    def provenance(self, model_id: str) -> dict[str, Any] | None:
        meta = self._read_meta(model_id)
        if meta is None:
            return None
        is_trained = _is_scratch_trained_meta(meta)
        raw_labels = meta.get("labels") if isinstance(meta.get("labels"), Mapping) else {}
        scratch_meta = copy.deepcopy(dict(meta["scratch_training"])) if is_trained and isinstance(meta.get("scratch_training"), Mapping) else None
        training_label = (
            str(raw_labels.get("training"))
            if is_trained and raw_labels.get("training")
            else (
                "untrained: randomly initialized from scratch; snapshot includes workspace weight edits, still no training performed"
                if meta.get("live_edit_snapshot") else
                "untrained: randomly initialized from scratch; no training or fine-tuning was performed"
            )
        )
        # Re-shape as a small untrusted-data-safe public dict (no object identity fields).
        out = {
            "schema": PROVENANCE_SCHEMA,
            "version": PROVENANCE_VERSION,
            "model_id": str(meta.get("model_id") or model_id),
            "name": str(meta.get("name") or model_id),
            "family": str(meta.get("family") or ""),
            "preset": str(meta.get("preset") or ""),
            "source": "scratch_training" if is_trained else "builder_from_scratch",
            "trained": is_trained,
            "untrained": not is_trained,
            "training_steps": int(meta.get("training_steps") or 0) if is_trained else 0,
            "scratch_training": scratch_meta,
            "seed": meta.get("seed"),
            "initializer": copy.deepcopy(meta.get("initializer")) if isinstance(meta.get("initializer"), Mapping) else None,
            "created_at": meta.get("created_at"),
            "weight_digest": meta.get("weight_digest"),
            "config_digest": meta.get("config_digest"),
            "snapshot_of": meta.get("snapshot_of"),
            "edited_tensors": list(meta.get("edited_tensors") or []) if isinstance(meta.get("edited_tensors"), list) else [],
            "live_edit_snapshot": bool(meta.get("live_edit_snapshot", False)),
            "spec": copy.deepcopy(meta.get("spec")) if isinstance(meta.get("spec"), Mapping) else None,
            "moe": copy.deepcopy(meta.get("moe")) if isinstance(meta.get("moe"), Mapping) else None,
            "cross": copy.deepcopy(meta.get("cross")) if isinstance(meta.get("cross"), Mapping) else None,
            "ssm": copy.deepcopy(meta.get("ssm")) if isinstance(meta.get("ssm"), Mapping) else None,
            "vocab_binding": copy.deepcopy(meta.get("vocab_binding")) if isinstance(meta.get("vocab_binding"), Mapping) else None,
            "weights_policy": meta.get("weights_policy"),
            "remapped_from": copy.deepcopy(meta.get("remapped_from")) if isinstance(meta.get("remapped_from"), Mapping) else None,
            "labels": {
                "training": training_label,
                "storage": "owner-private workspace checkpoint files (mode 0600, atomic stage+rename)",
            },
        }
        return out

    def files_manifest(self, model_id: str) -> list[dict[str, Any]]:
        d = self.path_for(model_id)
        out: list[dict[str, Any]] = []
        for name in ("config.json", "tokenizer.json", "model.safetensors", BUILDER_META_FILE):
            p = d / name
            if p.is_symlink() or not p.is_file():
                continue
            data = p.read_bytes()
            out.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        return out

    def list_models(self) -> list[dict[str, Any]]:
        try:
            models_dir = self._check_models_dir(create=False)
        except BuilderError:
            return []
        if not models_dir.is_dir():
            return []
        reg = R.LocalModelRegistry()
        out: list[dict[str, Any]] = []
        for child in sorted(models_dir.iterdir(), key=lambda p: p.name):
            if child.is_symlink() or not child.is_dir() or not BUILDER_ID_RE.match(child.name):
                continue
            mid = child.name
            meta = self._read_meta(mid)
            prov = self.provenance(mid)
            is_trained = bool(prov and prov.get("trained"))
            try:
                info = reg.inspect_path(child, model_id=mid)
            except Exception as exc:
                out.append({
                    "id": mid, "name": (prov or {}).get("name") or mid, "built": True,
                    "source": "workspace_builder", "untrained": not is_trained, "trained": is_trained,
                    "provenance": prov, "compatible": False, "loadable": False,
                    "reasons": [{"code": "inspect_failed", "message": f"{type(exc).__name__}"}],
                    "fingerprint": None, "config": {}, "weights": {}, "tokenizer": {}, "estimate": {},
                })
                continue
            entry = dict(info)
            entry.update({
                "id": mid,
                "built": True,
                "source": "workspace_builder",
                "owner_private": True,
                "untrained": not is_trained,
                "trained": is_trained,
                "provenance": prov,
                "builder": prov,
                "created_at": (prov or {}).get("created_at") or meta.get("created_at") if meta else None,
                "files": self.files_manifest(mid),
            })
            if is_trained and isinstance((prov or {}).get("scratch_training"), Mapping):
                entry["training_status"] = "locally_trained"
                entry["local_training"] = {
                    "source": "scratch_training",
                    "updates": int((prov or {}).get("training_steps") or 0),
                    **copy.deepcopy(dict(prov["scratch_training"])),
                }
            # Add human friendly builder name for catalog display without exposing paths.
            entry["name"] = (prov or {}).get("name") or mid
            out.append(entry)
        out.sort(key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("id") or "")), reverse=True)
        return out

    def save_checkpoint(self, *, name: str, spec: Mapping[str, Any], resolved: Mapping[str, Any],
                        config: Mapping[str, Any], tokenizer: Mapping[str, Any],
                        tensors: Mapping[str, torch.Tensor], distributions: Mapping[str, Any],
                        preset: str = "", extra_provenance: Mapping[str, Any] | None = None,
                        trained: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            models_dir = self._check_models_dir(create=True)
            # serialize payloads deterministically
            config_bytes = json.dumps(dict(config), ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2).encode("utf-8")
            tok_bytes = json.dumps(dict(tokenizer), ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            wdigest = weight_digest(tensors)
            cdigest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
            model_id = self._allocate_id(name, wdigest.replace("sha256:", "")[:10], models_dir)
            staging: Path | None = None
            final: Path | None = None
            try:
                staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(models_dir)))
                os.chmod(staging, 0o700)
                WSMOD._atomic_write(staging / "config.json", config_bytes, mode=0o600)
                WSMOD._atomic_write(staging / "tokenizer.json", tok_bytes, mode=0o600)
                # Safetensors: deterministic contiguous CPU F32 tensors, safe loader only.
                sf_path = staging / "model.safetensors"
                save_file({k: v.detach().to("cpu", torch.float32).contiguous() for k, v in tensors.items()}, str(sf_path))
                try:
                    os.chmod(sf_path, 0o600)
                except Exception:
                    pass
                sf_bytes = sf_path.read_bytes()
                sf_sha = hashlib.sha256(sf_bytes).hexdigest()
                provenance = {
                    "schema": PROVENANCE_SCHEMA,
                    "version": PROVENANCE_VERSION,
                    "model_id": model_id,
                    "name": name,
                    "family": resolved.get("family"),
                    "preset": preset,
                    "source": "builder_from_scratch",
                    "trained": False,
                    "untrained": True,
                    "training_steps": 0,
                    "created_at": time.time(),
                    "seed": resolved.get("seed"),
                    "initializer": copy.deepcopy(resolved.get("initializer")),
                    "weight_digest": wdigest,
                    "config_digest": cdigest,
                    "safetensors_sha256": sf_sha,
                    "tensor_count": len(tensors),
                    "params": int(sum(t.numel() for t in tensors.values())),
                    "spec": copy.deepcopy(dict(spec)),
                    "resolved": copy.deepcopy(dict(resolved)),
                    "moe": copy.deepcopy(resolved.get("moe")) if isinstance(resolved.get("moe"), Mapping) else None,
                    "cross": copy.deepcopy(resolved.get("cross")) if isinstance(resolved.get("cross"), Mapping) else None,
                    "ssm": copy.deepcopy(resolved.get("ssm")) if isinstance(resolved.get("ssm"), Mapping) else None,
                    "distributions_overall": copy.deepcopy(dict(distributions.get("overall") or {})),
                    "labels": {
                        "training": "untrained: randomly initialized from scratch; no training or fine-tuning was performed",
                        "weights": "safe safetensors F32 checkpoint; original pretrained files are never modified",
                        "moe": "optional sparse mixture-of-experts block: router and expert tensors are stored as ordinary F32 weights and remain untrained",
                        "cross": "encoder-only/encoder_decoder tensors are stored as ordinary F32 weights; source and target token spaces have separate embeddings and output heads; still untrained",
                        "state": "selective state-space / hybrid tensors (in_proj, conv1d, dt_proj, B_proj, C_proj, A_log, D, out_proj) are stored as ordinary F32 weights; recurrent state memory is distinct from attention KV; still untrained",
                    },
                }
                if extra_provenance:
                    for k, v in extra_provenance.items():
                        if k == "labels" and isinstance(v, Mapping):
                            provenance["labels"].update(copy.deepcopy(dict(v)))
                        elif k in ("schema", "version", "model_id", "untrained", "trained", "training_steps"):
                            continue
                        else:
                            provenance[k] = copy.deepcopy(v)
                if trained is not None:
                    t_rounds = int(trained.get("rounds") or 0)
                    t_title = str(trained.get("text_title") or "your text")
                    t_size = str(trained.get("size_label") or trained.get("size") or "")
                    t_secs = trained.get("seconds")
                    provenance["source"] = "scratch_training"
                    provenance["trained"] = True
                    provenance["untrained"] = False
                    provenance["training_steps"] = t_rounds
                    st_rec: dict[str, Any] = {
                        "text_id": str(trained.get("text_id") or ""),
                        "text_title": t_title,
                        "size": str(trained.get("size") or ""),
                        "size_label": t_size,
                        "rounds": t_rounds,
                        "seconds": float(t_secs) if isinstance(t_secs, (int, float)) else None,
                        "held_out_loss": float(trained["held_out_loss"]) if isinstance(trained.get("held_out_loss"), (int, float)) else None,
                    }
                    if trained.get("edited"):
                        st_rec["edited"] = True
                    provenance["scratch_training"] = st_rec
                    provenance["labels"]["training"] = _format_scratch_training_label(st_rec)
                meta_bytes = json.dumps(provenance, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2).encode("utf-8")
                WSMOD._atomic_write(staging / BUILDER_META_FILE, meta_bytes, mode=0o600)
                # Validate through the same registry path used for activation before making it visible.
                check = R.LocalModelRegistry().inspect_path(staging, model_id=model_id)
                if not check.get("compatible"):
                    reasons = check.get("reasons") or []
                    raise _err("incompatible_built_model",
                               f"generated checkpoint failed registry validation: {reasons[0]['message'] if reasons else 'incompatible'}",
                               status=500, reason="built_checkpoint_invalid", reasons=reasons)
                final = models_dir / model_id
                if final.exists() or final.is_symlink():
                    raise _err("conflict", "built model id collided", status=409, reason="model_exists")
                os.rename(staging, final)
                staging = None
                try:
                    dfd = os.open(str(models_dir), os.O_RDONLY)
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
                except Exception:
                    pass
                saved_prov = self.provenance(model_id)
                is_trained = bool(saved_prov and saved_prov.get("trained"))
                return {
                    "model_id": model_id,
                    "name": name,
                    "saved": True,
                    "untrained": not is_trained,
                    "trained": is_trained,
                    "weight_digest": wdigest,
                    "config_digest": cdigest,
                    "safetensors_sha256": sf_sha,
                    "params": int(sum(t.numel() for t in tensors.values())),
                    "tensor_count": len(tensors),
                    "files": self.files_manifest(model_id),
                    "provenance": saved_prov,
                    "registry": check,
                    "labels": {
                        "storage": "owner-private durable workspace checkpoint: mode 0700 directory, 0600 files, staged + atomically renamed",
                        "training": (saved_prov or {}).get("labels", {}).get("training") or "untrained: randomly initialized from scratch; no training performed",
                    },
                }
            except BuilderError:
                if staging is not None:
                    try:
                        WSMOD.remove_tree_within(staging, models_dir)
                    except Exception:
                        pass
                raise
            except Exception as exc:
                if staging is not None:
                    try:
                        WSMOD.remove_tree_within(staging, models_dir)
                    except Exception:
                        pass
                raise _err("save_failed", f"could not save built checkpoint: {type(exc).__name__}: {exc}",
                           status=500, reason="save_failed")

    def remove_checkpoint(self, model_id: str) -> bool:
        with self._lock:
            try:
                p = self.path_for(model_id)
                models_dir = self._check_models_dir(create=False)
                WSMOD.remove_tree_within(p, models_dir)
                return True
            except Exception:
                return False

    def read_files(self, model_id: str) -> dict[str, bytes]:
        d = self.path_for(model_id)
        out: dict[str, bytes] = {}
        total = 0
        for name in ("config.json", "tokenizer.json", "model.safetensors", BUILDER_META_FILE):
            p = d / name
            if p.is_symlink() or not p.is_file():
                raise _err("corrupt_built_model", f"built checkpoint is missing {name}", status=409, reason="corrupt_built_model", file=name)
            size = int(p.stat().st_size)
            total += size
            if total > 256 * 1024 * 1024:
                raise _err("oversized", "built checkpoint exceeds local export size bound", status=413, reason="export_too_large")
            out[name] = p.read_bytes()
        return out

    def export_zip(self, model_id: str) -> bytes:
        files = self.read_files(model_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                zf.writestr(info, files[name])
        return buf.getvalue()

    def export_manifest(self, model_id: str) -> dict[str, Any]:
        prov = self.provenance(model_id)
        files = self.read_files(model_id)
        return {
            "ok": True,
            "schema": BUILDER_SCHEMA,
            "version": BUILDER_VERSION,
            "model_id": model_id,
            "format": "glassbox-built-checkpoint-zip",
            "files": [
                {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in sorted(files.items())
            ],
            "config": json.loads(files["config.json"].decode("utf-8")),
            "tokenizer_summary": {
                "byte_tokens": BYTE_BASE,
                "effective_vocab": len(json.loads(files["tokenizer.json"].decode("utf-8")).get("model", {}).get("vocab", {})) + len(json.loads(files["tokenizer.json"].decode("utf-8")).get("added_tokens", [])),
                "merges": 0,
            },
            "provenance": prov,
            "download": f"/api/builder/models/{model_id}/export",
            "labels": {
                "export": "explicit download of the stored config.json, tokenizer.json, model.safetensors and provenance; safe checkpoint files only",
                **(
                    {"training": prov["labels"]["training"]}
                    if prov and prov.get("trained")
                    else {"untrained": "randomly initialized from scratch; no training performed"}
                ),
            },
        }


def secrets_hex(n: int) -> str:
    import secrets
    return secrets.token_hex(n)


_VOCAB_ROW_NAMES = {
    "model.embed_tokens.weight", "lm_head.weight",
    "transformer.wte.weight", "transformer.lm_head.weight",
    "encoder.embed_tokens.weight", "encoder.lm_head.weight",
    "decoder.embed_tokens.weight", "decoder.lm_head.weight",
}


def _tokenizer_piece_maps(tokenizer_json: Mapping[str, Any]) -> tuple[dict[int, str], dict[str, int], dict[str, int], int]:
    model = tokenizer_json.get("model") if isinstance(tokenizer_json, Mapping) else None
    vocab = model.get("vocab") if isinstance(model, Mapping) else None
    added = tokenizer_json.get("added_tokens") if isinstance(tokenizer_json, Mapping) else None
    if not isinstance(vocab, dict) or not isinstance(added, list):
        raise _err("incompatible_tokenizer", "trained tokenizer export is missing vocabulary or added tokens",
                   status=409, reason="invalid_tokenizer_export")
    id_to_piece: dict[int, str] = {}
    piece_to_id: dict[str, int] = {}
    specials: dict[str, int] = {}
    for piece, tid in vocab.items():
        if not isinstance(piece, str) or isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise _err("incompatible_tokenizer", "trained tokenizer vocabulary is malformed",
                       status=409, reason="invalid_tokenizer_export")
        if tid in id_to_piece:
            raise _err("incompatible_tokenizer", "trained tokenizer vocabulary reuses an id",
                       status=409, reason="invalid_tokenizer_export")
        id_to_piece[int(tid)] = str(piece)
        piece_to_id[str(piece)] = int(tid)
    for item in added:
        if not isinstance(item, Mapping):
            raise _err("incompatible_tokenizer", "trained tokenizer added_tokens entry is malformed",
                       status=409, reason="invalid_tokenizer_export")
        tid = item.get("id")
        content = item.get("content")
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or not isinstance(content, str) or not content:
            raise _err("incompatible_tokenizer", "trained tokenizer added_tokens entry is malformed",
                       status=409, reason="invalid_tokenizer_export")
        if int(tid) in id_to_piece:
            raise _err("incompatible_tokenizer", "trained tokenizer reuses an id across vocab and added tokens",
                       status=409, reason="invalid_tokenizer_export")
        id_to_piece[int(tid)] = content
        piece_to_id[content] = int(tid)
        if item.get("special"):
            specials[content] = int(tid)
    effective_vocab = (max(id_to_piece.keys()) + 1) if id_to_piece else 0
    if effective_vocab <= BYTE_BASE:
        raise _err("incompatible_tokenizer", "trained tokenizer does not cover the 256 byte base tokens",
                   status=409, reason="invalid_tokenizer_export")
    for b in range(BYTE_BASE):
        if b not in id_to_piece:
            raise _err("incompatible_tokenizer", "trained tokenizer is missing a byte base token",
                       status=409, reason="invalid_tokenizer_export", missing_id=b)
    return id_to_piece, piece_to_id, specials, effective_vocab


def _bind_tokenizer_export(res: dict[str, Any], vocab_export: Mapping[str, Any]) -> dict[str, Any]:
    """Replace a validated builder's zero-merge tokenizer with a trained export."""
    tok_json = vocab_export.get("tokenizer_json") if isinstance(vocab_export, Mapping) else None
    if not isinstance(tok_json, Mapping):
        raise _err("incompatible_tokenizer", "trained vocabulary export contains no tokenizer.json object",
                   status=409, reason="invalid_tokenizer_export")
    tok_json = copy.deepcopy(dict(tok_json))
    _id_to_piece, _piece_to_id, specials, effective_vocab = _tokenizer_piece_maps(tok_json)
    resolved = res.get("resolved") or {}
    V = int(resolved.get("vocab_size") or 0)
    if V < effective_vocab:
        raise _err("vocab_too_small",
                   f"model vocab_size {V} cannot hold the trained tokenizer's {effective_vocab} token ids",
                   status=400, reason="vocab_too_small", field="vocab_size", vocab_size=V,
                   effective_vocab=effective_vocab, required_vocab_size=effective_vocab)
    if effective_vocab > int(MAX_VOCAB):
        raise _err("vocab_too_small", "trained tokenizer exceeds the builder vocabulary ceiling",
                   status=400, reason="vocab_too_large", effective_vocab=effective_vocab, maximum=MAX_VOCAB)
    template = str(resolved.get("template"))
    expected = {content: int(tid) for content, tid, _special in TEMPLATE_SPECIALS.get(template, [])}
    if specials != expected:
        raise _err("incompatible_tokenizer",
                   f"trained tokenizer special tokens do not match builder template {template!r}",
                   status=409, reason="special_tokens_incompatible", field="tokenizer_template",
                   template=template, expected_specials=expected, tokenizer_specials=specials,
                   allowed_templates=list(FAMILY_TEMPLATES.get(resolved.get("family"), ())))
    # Attach the trained export and keep derived preview labels honest.
    res["tokenizer"] = tok_json
    resolved["tokenizer_effective_vocab"] = int(effective_vocab)
    resolved["special_tokens"] = [
        {"id": int(tid), "content": content, "special": True}
        for content, tid in sorted(specials.items(), key=lambda kv: kv[1])
    ]
    fingerprint = vocab_export.get("fingerprint")
    resolved["tokenizer_fingerprint"] = fingerprint
    added_items = [item for item in tok_json.get("added_tokens", []) if isinstance(item, Mapping)]
    ordered_added = sorted(added_items, key=lambda item: int(item.get("id", 0)))
    gv = tok_json.get("glassbox_vocab")
    binding = {
        "source": "trained_vocab_export",
        "export_id": vocab_export.get("export_id"),
        "fingerprint": fingerprint,
        "run_id": vocab_export.get("run_id"),
        "effective_vocab": int(effective_vocab),
        "merge_count": int(len((tok_json.get("model") or {}).get("merges") or [])),
        "special_ids": dict(specials),
        "reserved_symbols": [str(item.get("content")) for item in ordered_added],
        "template": template,
        "tokenizer_config": copy.deepcopy(vocab_export.get("config")) if isinstance(vocab_export.get("config"), Mapping)
        else (copy.deepcopy((gv or {}).get("config")) if isinstance(gv, Mapping) else None),
    }
    preview = res.get("preview")
    if isinstance(preview, dict):
        if isinstance(preview.get("vocab_breakdown"), dict):
            vb = preview["vocab_breakdown"]
            vb["special_tokens"] = copy.deepcopy(resolved["special_tokens"])
            vb["effective_tokenizer_vocab"] = int(effective_vocab)
            vb["extra_unused_rows"] = max(0, V - int(effective_vocab))
        if isinstance(preview.get("resolved"), dict):
            preview["resolved"]["tokenizer_effective_vocab"] = int(effective_vocab)
            preview["resolved"]["special_tokens"] = copy.deepcopy(resolved["special_tokens"])
            preview["resolved"]["tokenizer_fingerprint"] = fingerprint
        preview["tokenizer_preview"] = {
            "type": f"Trained ByteLevel BPE ({binding['merge_count']} merges)",
            "base_bytes": BYTE_BASE,
            "reserved_symbols": copy.deepcopy(binding["reserved_symbols"]),
            "special_tokens": copy.deepcopy(resolved["special_tokens"]),
            "effective_vocab": int(effective_vocab),
            "merge_count": int(binding["merge_count"]),
            "fingerprint": binding["fingerprint"],
            "template": template,
            "source": "trained vocab export (citation: export fingerprint)",
        }
    return binding


def create_from_request(store: BuiltModelStore, body: Any, *, vocab_export: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build, save and optionally activate a checkpoint; never leaves partial state."""
    res = validate_request(body, allow_create_fields=True)
    if not res["valid"]:
        errors = res["errors"]
        first = errors[0] if errors else {"code": "invalid_config", "message": "invalid model specification", "field": "spec"}
        status = 413 if any(e.get("code") == "allocation_limit" for e in errors) else 400
        raise _err(str(first.get("code") or "invalid_config"), str(first.get("message") or "invalid model specification"),
                   status=status, reason="invalid_builder_config", field=first.get("field"),
                   errors=errors, warnings=res.get("warnings") or [], resolved=res.get("resolved"),
                   preview=res.get("preview"))
    spec = res["spec"]
    resolved = res["resolved"]
    config = res["config"]
    tokenizer = res["tokenizer"]
    preview = res["preview"]
    assert config is not None and tokenizer is not None and preview is not None
    vocab_binding = _bind_tokenizer_export(res, vocab_export) if vocab_export is not None else None
    if vocab_binding is not None:
        resolved = res["resolved"]
        tokenizer = res["tokenizer"]
        preview = res["preview"]
    shapes = {k: tuple(v) for k, v in _tensor_shapes(
        resolved["family"], resolved["vocab_size"], resolved["max_position_embeddings"],
        resolved["layer_count"], resolved["hidden_size"], resolved["num_attention_heads"],
        resolved["num_key_value_heads"], resolved["head_dim"], resolved["intermediate_size"],
        bool(resolved["tie_word_embeddings"]), bool(resolved["attention_bias"]),
        moe=resolved.get("moe"), cross=resolved.get("cross"), ssm=resolved.get("ssm"),
    ).items()}
    tensors = build_tensors(resolved, config, shapes)
    dist = distribution_report(tensors, resolved)
    preset = "custom"
    try:
        # Report preset id when the resulting spec exactly matches a preset's non-name fields.
        for pid, pspec in PRESETS.items():
            a = {k: v for k, v in spec.items() if k != "name"}
            b = {k: v for k, v in pspec.items() if k != "name"}
            if a == b:
                preset = pid
                break
    except Exception:
        pass
    extra_prov = None
    if vocab_binding is not None:
        extra_prov = {
            "vocab_binding": copy.deepcopy(vocab_binding),
            "weights_policy": "reinitialize",
            "labels": {
                "vocab": "bound to a trained vocabulary export; weights were explicitly reinitialized from scratch and remain untrained",
            },
        }
    saved = store.save_checkpoint(
        name=resolved["name"], spec=spec, resolved=resolved, config=config,
        tokenizer=tokenizer, tensors=tensors, distributions=dist, preset=preset,
        extra_provenance=extra_prov,
    )
    return {
        "ok": True,
        "schema": BUILDER_SCHEMA,
        "version": BUILDER_VERSION,
        "created": True,
        "model_id": saved["model_id"],
        "saved": saved,
        "preview": preview,
        "distributions": dist,
        "config": config,
        "tokenizer_summary": preview["tokenizer_preview"],
        "spec": spec,
        "resolved": resolved,
        "vocab_binding": copy.deepcopy(vocab_binding),
        "weights_policy": "reinitialize" if vocab_binding is not None else None,
        "warnings": res.get("warnings") or [],
        "labels": {
            "training": "untrained: randomly initialized from scratch; no training performed",
            "determinism": "same spec and seed reproduce identical weights; a different seed changes them",
            "preview": "counts and shapes derived before allocation; distributions sampled from the created tensors",
            "storage": "owner-private durable workspace store; current model is preserved if validation, saving or activation fails",
            "vocab": (
                "bound trained vocabulary: incompatible weights were explicitly reinitialized, not silently reused"
                if vocab_binding is not None else "byte vocabulary with zero merges"
            ),
        },
    }


def _template_for_specials(family: str, specials: Mapping[str, int], preferred: str | None) -> str | None:
    allowed = list(FAMILY_TEMPLATES.get(family, ()))
    def matches(template: str) -> bool:
        expected = {content: int(tid) for content, tid, _special in TEMPLATE_SPECIALS.get(template, [])}
        return expected == dict(specials)
    if isinstance(preferred, str) and preferred in allowed and matches(preferred):
        return preferred
    for t in allowed:
        if matches(t):
            return t
    return None


def create_from_existing_remap(store: BuiltModelStore, vocab_export: Mapping[str, Any],
                               old_spec: Mapping[str, Any], old_resolved: Mapping[str, Any],
                               old_tensors: Mapping[str, torch.Tensor], old_pieces: Sequence[str],
                               old_tokenizer_fp: str | None, old_model_id: str | None,
                               *, name: str | None = None) -> dict[str, Any]:
    """Create a new checkpoint from existing built-model weights via explicit row remap.

    Common token pieces keep their embedding / output-head rows by piece identity;
    rows for new trained tokens are deterministically initialized from the builder
    seed; non-vocabulary tensors are copied only when every shape matches.
    """
    if not isinstance(old_spec, Mapping) or not isinstance(old_resolved, Mapping):
        raise _err("requires_builder", "row remap needs the active built model's stored builder specification",
                   status=409, reason="not_builder_model")
    tok_json = vocab_export.get("tokenizer_json")
    if not isinstance(tok_json, Mapping):
        raise _err("incompatible_tokenizer", "trained vocabulary export contains no tokenizer.json object",
                   status=409, reason="invalid_tokenizer_export")
    new_id_to_piece, new_piece_to_id, new_specials, effective_vocab = _tokenizer_piece_maps(tok_json)
    family = str(old_spec.get("family"))
    template = _template_for_specials(family, new_specials, old_spec.get("tokenizer_template"))
    if template is None:
        raise _err("incompatible_tokenizer",
                   "trained tokenizer special tokens match no template supported by this model family",
                   status=409, reason="special_tokens_incompatible", field="tokenizer_template",
                   family=family, tokenizer_specials=dict(new_specials),
                   allowed_templates=list(FAMILY_TEMPLATES.get(family, ())))
    new_spec = copy.deepcopy(dict(old_spec))
    old_vocab = int(old_resolved.get("vocab_size") or old_spec.get("vocab_size") or 0)
    new_V = max(old_vocab, int(effective_vocab))
    new_spec["vocab_size"] = new_V
    new_spec["tokenizer_template"] = template
    arch_mode = new_spec.get("arch_mode", "decoder")
    if arch_mode in CROSS_ARCH_MODES:
        new_spec["source_vocab_size"] = max(int(new_spec.get("source_vocab_size") or old_vocab), int(effective_vocab))
        if arch_mode == "encoder_decoder":
            new_spec["target_vocab_size"] = max(int(new_spec.get("target_vocab_size") or old_vocab), int(effective_vocab))
    base_name = str(name or (str(old_spec.get("name") or "tiny-model") + "-vocab"))
    if len(base_name) > 48:
        base_name = base_name[:48].rstrip(" ._-")
    if not _NAME_RE.match(base_name):
        base_name = "tiny-model-vocab"
    new_spec["name"] = base_name
    # Explicit new seed deterministic init for rows with no matching old piece.
    res = validate_request({"spec": new_spec})
    if not res["valid"]:
        errors = res["errors"]
        first = errors[0] if errors else {"code": "invalid_config", "message": "invalid model specification", "field": "spec"}
        raise _err(str(first.get("code") or "invalid_config"), str(first.get("message") or "invalid model specification"),
                   status=400, reason="invalid_builder_config", field=first.get("field"),
                   errors=errors, resolved=res.get("resolved"), preview=res.get("preview"))
    binding = _bind_tokenizer_export(res, vocab_export)
    spec = res["spec"]
    resolved = res["resolved"]
    config = res["config"]
    tokenizer = res["tokenizer"]
    preview = res["preview"]
    assert config is not None and tokenizer is not None and preview is not None

    def shapes_of(resolved_cfg: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
        return {k: tuple(v) for k, v in _tensor_shapes(
            resolved_cfg["family"], resolved_cfg["vocab_size"], resolved_cfg["max_position_embeddings"],
            resolved_cfg["layer_count"], resolved_cfg["hidden_size"], resolved_cfg["num_attention_heads"],
            resolved_cfg["num_key_value_heads"], resolved_cfg["head_dim"], resolved_cfg["intermediate_size"],
            bool(resolved_cfg["tie_word_embeddings"]), bool(resolved_cfg["attention_bias"]),
            moe=resolved_cfg.get("moe"), cross=resolved_cfg.get("cross"), ssm=resolved_cfg.get("ssm"),
        ).items()}

    new_shapes = shapes_of(resolved)
    old_shapes = shapes_of(old_resolved)
    if set(new_shapes.keys()) != set(old_shapes.keys()):
        raise _err("incompatible_geometry",
                   "existing model tensors do not match the architecture geometry needed for row remap",
                   status=409, reason="incompatible_geometry",
                   missing=sorted(set(new_shapes) - set(old_shapes))[:8],
                   extra=sorted(set(old_shapes) - set(new_shapes))[:8])
    new_tensors = build_tensors(resolved, config, new_shapes)
    old_piece_to_id: dict[str, int] = {}
    for idx, piece in enumerate(old_pieces):
        if isinstance(piece, str):
            old_piece_to_id.setdefault(piece, idx)
    old_V = int(old_resolved.get("vocab_size") or 0)
    row_stats: list[dict[str, Any]] = []
    total_copied = 0
    total_initialized = 0
    preserved_non_vocab = 0
    for tname, new_shape in new_shapes.items():
        if tname not in old_tensors:
            raise _err("incompatible_geometry", f"existing model is missing tensor {tname}",
                       status=409, reason="incompatible_geometry", tensor=tname)
        old_t = old_tensors[tname].detach().to("cpu", torch.float32)
        old_shape = tuple(old_shapes[tname])
        if tuple(old_t.shape) != old_shape:
            raise _err("incompatible_geometry", f"existing tensor {tname} shape no longer matches its builder metadata",
                       status=409, reason="incompatible_geometry", tensor=tname,
                       expected_shape=list(old_shape), actual_shape=list(old_t.shape))
        is_vocab_row = tname in _VOCAB_ROW_NAMES or (len(old_shape) >= 2 and old_shape[0] == old_V
                                                     and old_shape[1:] == new_shape[1:]
                                                     and old_shape != new_shape) or (
            tname in _VOCAB_ROW_NAMES and old_shape == new_shape)
        if is_vocab_row:
            if len(new_shape) < 2 or new_shape[1:] != old_shape[1:]:
                raise _err("incompatible_geometry", f"vocabulary tensor {tname} hidden geometry changed",
                           status=409, reason="incompatible_geometry", tensor=tname,
                           old_shape=list(old_shape), new_shape=list(new_shape))
            out = new_tensors[tname].clone()
            copied = 0
            init_count = 0
            limit_new = min(int(new_shape[0]), int(effective_vocab))
            for new_id in range(limit_new):
                piece = new_id_to_piece.get(new_id)
                old_id = old_piece_to_id.get(piece) if piece is not None else None
                if old_id is not None and int(old_id) < int(old_shape[0]):
                    out[new_id] = old_t[old_id]
                    copied += 1
                else:
                    init_count += 1
            # Any rows beyond tokenizer effective vocab stay deterministically initialized.
            init_count += max(0, int(new_shape[0]) - limit_new)
            new_tensors[tname] = out
            total_copied += copied
            total_initialized += init_count
            row_stats.append({
                "tensor": tname, "old_vocab_rows": int(old_shape[0]), "new_vocab_rows": int(new_shape[0]),
                "copied_rows": int(copied), "initialized_rows": int(init_count),
            })
        else:
            if new_shape != old_shape:
                raise _err("incompatible_geometry",
                           f"non-vocabulary tensor {tname} shape changed; row remap cannot preserve these weights",
                           status=409, reason="incompatible_geometry", tensor=tname,
                           old_shape=list(old_shape), new_shape=list(new_shape))
            new_tensors[tname] = old_t.clone()
            preserved_non_vocab += 1
    dist = distribution_report(new_tensors, resolved)
    remap_info = {
        "weights_policy": "row_remap",
        "source_model_id": old_model_id,
        "source_tokenizer_fingerprint": old_tokenizer_fp,
        "target_tokenizer_fingerprint": binding.get("fingerprint"),
        "copied_rows": int(total_copied),
        "initialized_rows": int(total_initialized),
        "preserved_non_vocab_tensors": int(preserved_non_vocab),
        "row_map": row_stats,
        "labels": {
            "rows": "copied rows match token pieces by identity; unmatched/new token rows use deterministic seeded initialization",
            "geometry": "all non-vocabulary tensor shapes and names must match the existing model; otherwise remap is rejected before saving",
        },
    }
    extra_prov = {
        "vocab_binding": copy.deepcopy(binding),
        "weights_policy": "row_remap",
        "remapped_from": copy.deepcopy(remap_info),
        "labels": {
            "vocab": "bound trained vocabulary via explicit row remap from the active built model; still untrained",
            "weights": "existing non-vocabulary tensors and matching vocabulary rows were preserved; new token rows were freshly initialized",
        },
    }
    saved = store.save_checkpoint(
        name=resolved["name"], spec=spec, resolved=resolved, config=config,
        tokenizer=tokenizer, tensors=new_tensors, distributions=dist, preset="custom",
        extra_provenance=extra_prov,
    )
    return {
        "ok": True,
        "schema": BUILDER_SCHEMA,
        "version": BUILDER_VERSION,
        "created": True,
        "model_id": saved["model_id"],
        "saved": saved,
        "preview": preview,
        "distributions": dist,
        "config": config,
        "tokenizer_summary": preview["tokenizer_preview"],
        "spec": spec,
        "resolved": resolved,
        "vocab_binding": copy.deepcopy(binding),
        "weights_policy": "row_remap",
        "row_remap": copy.deepcopy(remap_info),
        "warnings": res.get("warnings") or [],
        "labels": {
            "training": "untrained: existing model weights with row remap, no training performed",
            "determinism": "matching rows are deterministic copies; new rows use the builder seed initializer",
            "storage": "owner-private durable workspace store; current model is preserved if validation, saving or activation fails",
            "vocab": "bound trained vocabulary through explicit row remap; incompatible geometry was rejected rather than silently reshaped",
        },
    }


def create_edited_snapshot(store: BuiltModelStore, model: Any, model_id: str, *,
                           name: str | None = None) -> dict[str, Any]:
    """Save the active built model's current in-memory weights as a new checkpoint.

    Existing saved checkpoints stay immutable.  The new checkpoint keeps the same
    config/tokenizer and is validated through the registry adapter before becoming
    visible; the live edits become reloadable/exportable without losing the original.
    """
    model_id = store.validate_id(model_id)
    meta = store._read_meta(model_id)
    if meta is None:
        raise _err("corrupt_built_model", "built checkpoint provenance metadata is missing or invalid",
                   status=409, reason="corrupt_built_model", model_id=model_id)
    files = store.read_files(model_id)
    try:
        config = json.loads(files["config.json"].decode("utf-8"))
        tokenizer = json.loads(files["tokenizer.json"].decode("utf-8"))
    except Exception:
        raise _err("corrupt_built_model", "stored config/tokenizer is not valid JSON", status=409, reason="corrupt_built_model")
    spec = copy.deepcopy(meta.get("spec")) if isinstance(meta.get("spec"), Mapping) else {}
    resolved = copy.deepcopy(meta.get("resolved")) if isinstance(meta.get("resolved"), Mapping) else {}
    if not spec or not resolved:
        raise _err("corrupt_built_model", "built checkpoint is missing its stored builder spec", status=409, reason="corrupt_built_model")
    W = getattr(model, "W", None)
    if not isinstance(W, Mapping) or not W:
        raise _err("invalid_state", "active model has no live weights to snapshot", status=409, reason="no_live_weights")
    tensors = {str(k): v.detach().to("cpu", torch.float32).contiguous().clone() for k, v in W.items()}
    shapes = _tensor_shapes(
        resolved["family"], resolved["vocab_size"], resolved["max_position_embeddings"],
        resolved["layer_count"], resolved["hidden_size"], resolved["num_attention_heads"],
        resolved["num_key_value_heads"], resolved["head_dim"], resolved["intermediate_size"],
        bool(resolved["tie_word_embeddings"]), bool(resolved["attention_bias"]),
        moe=resolved.get("moe"), cross=resolved.get("cross"), ssm=resolved.get("ssm"),
    )
    if set(tensors.keys()) != set(shapes.keys()):
        raise _err("invalid_state", "active weight tensor set no longer matches the built config shapes",
                   status=409, reason="weight_shape_mismatch")
    for k, shp in shapes.items():
        if tuple(tensors[k].shape) != tuple(shp):
            raise _err("invalid_state", f"active tensor {k} shape changed and cannot be snapshotted",
                       status=409, reason="weight_shape_mismatch", tensor=k)
    dist = distribution_report(tensors, resolved)
    base_name = str(name or meta.get("name") or "tiny-model")
    if len(base_name) > 38:
        base_name = base_name[:38].rstrip(" ._-")
    out_name = (base_name + "-edited") if not base_name.endswith("-edited") else base_name
    if not _NAME_RE.match(out_name):
        out_name = "tiny-model-edited"
    modified = sorted(str(x) for x in (getattr(model, "modified", set()) or set()))
    is_trained = _is_scratch_trained_meta(meta)
    trained_meta = None
    if is_trained and isinstance(meta.get("scratch_training"), Mapping):
        trained_meta = {**copy.deepcopy(dict(meta["scratch_training"])), "edited": True}
    snap_extra: dict[str, Any] = {
        "snapshot_of": model_id,
        "edited_tensors": modified,
        "live_edit_snapshot": True,
        "labels": {
            "snapshot": "immutable new checkpoint saved from live edited weights; the original saved checkpoint is unchanged",
            **(
                {}
                if trained_meta is not None
                else {"training": "untrained: randomly initialized from scratch; snapshot includes workspace weight edits, still no training performed"}
            ),
        },
    }
    for keep_key in ("vocab_binding", "weights_policy", "remapped_from"):
        if isinstance(meta.get(keep_key), Mapping):
            snap_extra[keep_key] = copy.deepcopy(meta.get(keep_key))
    saved = store.save_checkpoint(
        name=out_name, spec=spec, resolved=resolved, config=config, tokenizer=tokenizer,
        tensors=tensors, distributions=dist, preset=str(meta.get("preset") or "custom"),
        extra_provenance=snap_extra, trained=trained_meta,
    )
    return {
        "saved": saved,
        "distributions": dist,
        "edited_tensors": modified,
        "snapshot_of": model_id,
    }
