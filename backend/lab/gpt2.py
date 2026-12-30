"""Ticket 33 · local GPT-2-style decoder adapter.

Supported checkpoint subset (offline, local files only)
-------------------------------------------------------
* config.json: ``model_type == "gpt2"`` (``architectures`` may be
  ``["GPT2LMHeadModel"]``).  Canonical GPT-2 geometry fields are
  ``n_embd``, ``n_head``, ``n_layer``, ``n_positions``, ``n_inner``,
  ``vocab_size``, ``activation_function`` (``gelu_new`` or ``gelu``),
  ``layer_norm_epsilon``, ``resid_pdrop``/``embd_pdrop``/``attn_pdrop`` and
  ``tie_word_embeddings=true`` (or omitted).  The Llama-style aliases
  ``hidden_size``, ``num_attention_heads``, ``num_hidden_layers``,
  ``intermediate_size``, ``max_position_embeddings``, ``hidden_act`` and
  ``rms_norm_eps`` are accepted only as aliases for the same geometry; if both
  spellings are present they must agree.
* tokenizer.json: the existing validated local byte-level BPE tokenizer.  If
  the tokenizer has no chat delimiters it gets a plain GPT-2 continuation
  template (no injected system prompt).
* safetensors (single ``model.safetensors`` or a validated shard index):
  native GPT-2 parameter names with either the ``transformer.`` prefix or no
  prefix::

      [transformer.]wte.weight            [V, d]
      [transformer.]wpe.weight            [P, d]
      [transformer.]h.{i}.ln_1.weight     [d]      (LayerNorm gain)
      [transformer.]h.{i}.ln_1.bias       [d]      (LayerNorm bias)
      [transformer.]h.{i}.attn.c_attn.weight [d, 3d]  Conv1D [in, out]
      [transformer.]h.{i}.attn.c_attn.bias   [3d]     concatenated q | k | v
      [transformer.]h.{i}.attn.c_proj.weight [d, d]   Conv1D [in, out]
      [transformer.]h.{i}.attn.c_proj.bias   [d]
      [transformer.]h.{i}.ln_2.weight/bias   [d]
      [transformer.]h.{i}.mlp.c_fc.weight    [d, ff]  Conv1D [in, out]
      [transformer.]h.{i}.mlp.c_fc.bias      [ff]
      [transformer.]h.{i}.mlp.c_proj.weight  [ff, d]  Conv1D [in, out]
      [transformer.]h.{i}.mlp.c_proj.bias    [d]
      [transformer.]ln_f.weight/bias         [d]

  The LM head is tied to ``wte.weight``; an explicit ``lm_head.weight`` in a
  tied checkpoint is rejected (``tied_head_conflict``).  Conv1D weights use the
  HuggingFace GPT-2 orientation ``[in, out]`` (``y = x @ W + b``); a
  transposed ``[out, in]`` tensor for non-square projections is rejected with a
  ``shape_mismatch`` diagnostic plus a ``transposed_weight`` detail.
* Deterministic inference: GPT-2's configured dropout probabilities are
  validated and recorded, but the debugger runs the model in evaluation mode
  so dropout is the identity and consumes no RNG.  Training dropout is not
  exposed.

Explicitly unsupported flags (rejected with a field-level diagnostic)
---------------------------------------------------------------------
``scale_attn_by_inverse_layer_idx=true``, ``reorder_and_upcast_attn=true``,
``scale_attn_weights=false``, ``add_cross_attention=true``,
``is_decoder=false``, ``tie_word_embeddings=false``, non-empty
``pruned_heads``, ``position_embedding_type`` other than ``absolute``,
``rope_scaling``/``rotary_pct``/``rope_theta`` semantics, GQA
(``num_key_value_heads != n_head``), non-LayerNorm norms, non-GELU
activations, ``attention_bias=false``/``mlp_bias=false`` (GPT-2 always has
these biases), and unknown model types/architectures.  Other known benign
metadata keys (initializer_range, torch_dtype, transformers_version,
use_cache, output_attentions, output_hidden_states, attn_implementation,
_name_or_path, ...) are ignored.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .events import EventEmitter, dtype_name, tensor_metrics
from .memory import model_weights
from .model import ACTIVATIONS, ForwardOut, Model, apply_dropout_state, effective_dropout_prob, make_dropout_state, no_hook
from .runner import ForwardStep

GPT2_ADAPTER_ID = "gpt2-local"
GPT2_FAMILY = "gpt2"
GPT2_ACTIVATIONS = ("gelu_new", "gelu")
GPT2_POSITION_SCHEME = "learned_absolute_table"
GPT2_ROPE_REASON = (
    "GPT-2 uses learned absolute position embeddings (wpe[position]); RoPE base, "
    "frequency scaling and enable/disable controls are disabled for this model."
)
GPT2_GATE_REASON = (
    "GPT-2 has a plain MLP (c_fc -> GELU -> c_proj); there is no gate projection "
    "or gated MLP formula for this model."
)
SUPPORTED_CONFIG_SUBSET = [
    "model_type=gpt2", "architectures=[GPT2LMHeadModel]",
    "n_embd / hidden_size", "n_head / num_attention_heads",
    "n_layer / num_hidden_layers", "n_positions / max_position_embeddings",
    "n_inner / intermediate_size (default 4*n_embd)",
    "vocab_size", "activation_function in {gelu_new, gelu}",
    "layer_norm_epsilon", "resid_pdrop", "embd_pdrop", "attn_pdrop",
    "tie_word_embeddings=true", "bos/eos/pad_token_id",
]
UNSUPPORTED_FLAGS = {
    "scale_attn_by_inverse_layer_idx": "only standard 1/sqrt(d_head) scaling is implemented",
    "reorder_and_upcast_attn": "attention ordering/upcast policy is not implemented",
    "scale_attn_weights": "false is unsupported; GPT-2 attention scores are scaled by 1/sqrt(d_head)",
    "add_cross_attention": "encoder-decoder/cross-attention GPT-2 is not implemented",
    "is_decoder": "false is unsupported; this adapter is a causal decoder",
    "tie_word_embeddings": "false is unsupported; GPT-2 tied LM head only",
    "pruned_heads": "non-empty pruned_heads is unsupported",
    "position_embedding_type": "only absolute learned position embeddings are supported",
    "rope_scaling": "rotary position policies do not apply to learned absolute positions",
    "num_key_value_heads": "GQA/MQA is unsupported; GPT-2 uses ordinary MHA (Hkv=H)",
    "attention_bias": "false is unsupported; GPT-2 projections have stored biases",
    "mlp_bias": "false is unsupported; GPT-2 MLP projections have stored biases",
    "norm_type": "only LayerNorm is supported",
}


class PositionTableError(ValueError):
    """Learned position table overflow / non-integer / negative lookup error."""

    def __init__(self, reason: str, message: str, *, positions: Any = None, table_size: int | None = None, **details: Any):
        super().__init__(message)
        self.code = "position_table_error"
        self.reason = str(reason)
        self.message = str(message)
        self.details = {"reason": self.reason, "positions": positions, "table_size": table_size, **details}


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    # GPT-2's gelu_new (tanh approximation)
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


ACTIVATIONS.setdefault("gelu_new", _gelu_new)
ACTIVATIONS.setdefault("gelu_pytorch_tanh", _gelu_new)


def _first_present(cfg: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    for n in names:
        if n in cfg and cfg.get(n) is not None:
            return cfg.get(n)
    return None


def parse_gpt2_config(cfg: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate the supported GPT-2 config subset; returns (normalized, reasons)."""
    reasons: list[dict[str, Any]] = []

    def fail(code: str, message: str, **detail: Any) -> None:
        reasons.append({"code": code, "message": message, "detail": detail})

    if not isinstance(cfg, Mapping):
        fail("invalid_config", "config.json must contain a JSON object")
        return None, reasons
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or model_type.strip().lower() != "gpt2":
        fail("unsupported_family", f"model_type {model_type!r} is not supported by the GPT-2 adapter", model_type=model_type, adapter_id=GPT2_ADAPTER_ID)
        return None, reasons
    if cfg.get("is_llama_config") is True:
        fail("unsupported_family", "config declares is_llama_config=true; not a GPT-2 checkpoint", adapter_id=GPT2_ADAPTER_ID)
        return None, reasons
    canonical_gpt2_keys = ("n_embd", "n_head", "n_layer", "n_positions", "n_ctx")
    llama_markers = any(k in cfg for k in ("is_llama_config", "rope_theta", "attention_bias", "mlp_bias"))
    if not any(k in cfg for k in canonical_gpt2_keys) and llama_markers:
        fail("unsupported_family",
             "config uses Llama/SmolLM fields instead of canonical GPT-2 geometry (n_embd, n_head, n_layer, n_positions); not a supported GPT-2 checkpoint",
             adapter_id=GPT2_ADAPTER_ID, fields=[k for k in ("is_llama_config", "rope_theta", "attention_bias", "mlp_bias") if k in cfg])
        return None, reasons
    archs = cfg.get("architectures")
    if archs is not None:
        if not isinstance(archs, list) or not all(isinstance(a, str) for a in archs) or "GPT2LMHeadModel" not in archs:
            fail("unsupported_family", f"architectures {archs!r} are not supported by the GPT-2 adapter", architectures=archs, adapter_id=GPT2_ADAPTER_ID)
            return None, reasons

    # Geometry (canonical GPT-2 names plus documented aliases).
    def geo(primary: str, aliases: tuple[str, ...], minimum: int = 1, default: int | None = None) -> int | None:
        raw_primary = cfg.get(primary)
        raw_alias = _first_present(cfg, aliases)
        vals: list[int] = []
        for key, raw in ((primary, raw_primary), (aliases[0] if aliases else primary, raw_alias)):
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
                fail("invalid_config", f"config field {key!r} must be an integer >= {minimum}", field=key, value=raw)
                return None
            vals.append(int(raw))
        if vals and len(set(vals)) > 1:
            fail("invalid_config", f"conflicting {primary} and {aliases[0]} values: {vals}", field=primary, values=vals)
            return None
        if vals:
            return vals[0]
        if default is not None:
            return int(default)
        fail("invalid_config", f"config field {primary!r} (or {aliases[0] if aliases else primary!r}) is required", field=primary)
        return None

    d = geo("n_embd", ("hidden_size",))
    H = geo("n_head", ("num_attention_heads",))
    L = geo("n_layer", ("num_hidden_layers",))
    P = geo("n_positions", ("max_position_embeddings", "n_ctx"))
    V = geo("vocab_size", ())
    ff_raw = cfg.get("n_inner")
    ff_alias = cfg.get("intermediate_size")
    ff: int | None = None
    if ff_raw is not None or ff_alias is not None:
        vals = []
        for key, raw in (("n_inner", ff_raw), ("intermediate_size", ff_alias)):
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                fail("invalid_config", f"config field {key!r} must be a positive integer", field=key, value=raw)
                return None, reasons
            vals.append(int(raw))
        if len(set(vals)) > 1:
            fail("invalid_config", f"conflicting n_inner/intermediate_size values: {vals}", field="n_inner", values=vals)
            return None, reasons
        ff = vals[0]
    if ff is None and d is not None:
        ff = 4 * int(d)
    if d is None or H is None or L is None or P is None or V is None or ff is None:
        return None, reasons
    if d % H != 0:
        fail("invalid_config", "hidden size (n_embd) must be divisible by n_head", field="n_head", hidden_size=d, n_head=H)
    if P > 1_048_576:
        fail("context_unsupported", "n_positions exceeds the local finite-context limit", field="n_positions", n_positions=P, limit=1_048_576)
    n_kv = cfg.get("num_key_value_heads")
    if n_kv is not None:
        if isinstance(n_kv, bool) or not isinstance(n_kv, int) or n_kv != H:
            fail("unsupported_config", "GPT-2 uses ordinary multi-head attention (num_key_value_heads must equal n_head)", field="num_key_value_heads", value=n_kv, n_head=H)
    if cfg.get("hidden_size") is not None and cfg.get("n_embd") is not None and int(cfg["hidden_size"]) != int(cfg["n_embd"]):
        fail("invalid_config", "hidden_size and n_embd disagree", field="n_embd")

    act_raw = _first_present(cfg, ("activation_function", "hidden_act")) or "gelu_new"
    if not isinstance(act_raw, str):
        fail("invalid_config", "activation_function must be a string", field="activation_function", value=act_raw)
        act_norm = "gelu_new"
    else:
        act_norm = act_raw.strip().lower()
        if act_norm == "gelu_pytorch_tanh":
            act_norm = "gelu_new"
        if act_norm not in GPT2_ACTIVATIONS:
            fail("unsupported_activation", f"activation_function {act_raw!r} is not supported by the GPT-2 adapter", field="activation_function", value=act_raw, supported=list(GPT2_ACTIVATIONS))
    eps_raw = _first_present(cfg, ("layer_norm_epsilon", "rms_norm_eps"))
    eps = 1e-5 if eps_raw is None else eps_raw
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) <= 0:
        fail("invalid_config", "layer_norm_epsilon must be a finite positive number", field="layer_norm_epsilon", value=eps_raw)
        eps = 1e-5
    dropouts: dict[str, float] = {}
    for key in ("resid_pdrop", "embd_pdrop", "attn_pdrop"):
        raw = cfg.get(key, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) < 0.0 or float(raw) > 1.0:
            fail("invalid_config", f"{key} must be a finite probability in [0, 1]", field=key, value=raw)
            raw = 0.0
        dropouts[key] = float(raw)
    tied = cfg.get("tie_word_embeddings", True)
    if not isinstance(tied, bool):
        fail("invalid_config", "tie_word_embeddings must be a boolean", field="tie_word_embeddings")
        tied = True
    elif tied is False:
        fail("unsupported_config", "GPT-2 adapter supports the tied LM head only (tie_word_embeddings must be true)", field="tie_word_embeddings", value=False)

    # Explicitly unsupported semantics-changing flags.
    if cfg.get("scale_attn_by_inverse_layer_idx") not in (None, False):
        fail("unsupported_config", "scale_attn_by_inverse_layer_idx=true is not supported", field="scale_attn_by_inverse_layer_idx")
    if cfg.get("reorder_and_upcast_attn") not in (None, False):
        fail("unsupported_config", "reorder_and_upcast_attn=true is not supported", field="reorder_and_upcast_attn")
    if cfg.get("scale_attn_weights") not in (None, True):
        fail("unsupported_config", "scale_attn_weights=false is not supported", field="scale_attn_weights")
    if cfg.get("add_cross_attention") not in (None, False):
        fail("unsupported_config", "add_cross_attention=true is not supported", field="add_cross_attention")
    if cfg.get("is_decoder") not in (None, True):
        fail("unsupported_config", "is_decoder=false is not supported; GPT-2 adapter is a causal decoder", field="is_decoder")
    pruned = cfg.get("pruned_heads")
    if pruned not in (None, {}, []):
        fail("unsupported_config", "pruned_heads is not supported", field="pruned_heads")
    pos_type = cfg.get("position_embedding_type")
    if pos_type not in (None, "absolute"):
        fail("unsupported_config", f"position_embedding_type {pos_type!r} is not supported (only absolute learned positions)", field="position_embedding_type", value=pos_type)
    for key in ("rope_scaling", "rotary_pct", "rotary_emb_base", "rope_theta"):
        if cfg.get(key) not in (None, {}, False):
            fail("unsupported_config", f"{key} is not applicable to GPT-2 learned absolute positions", field=key, value=cfg.get(key))
    norm_type = cfg.get("norm_type")
    if norm_type is not None and str(norm_type).strip().lower().replace("-", "_") not in ("layernorm", "layer_norm", "ln"):
        fail("unsupported_config", f"norm_type {norm_type!r} is not supported; GPT-2 uses LayerNorm", field="norm_type", value=norm_type)
    if cfg.get("attention_bias") not in (None, True):
        fail("unsupported_config", "attention_bias=false is not supported; GPT-2 projections have stored biases", field="attention_bias")
    if cfg.get("mlp_bias") not in (None, True):
        fail("unsupported_config", "mlp_bias=false is not supported; GPT-2 MLP projections have stored biases", field="mlp_bias")

    if cfg.get("glassbox_moe") is not None:
        fail("unsupported_config", "glassbox_moe is not supported by the GPT-2 adapter; use a rotary family or disable the MoE block",
             field="glassbox_moe", value=cfg.get("glassbox_moe"))
    special_ids: dict[str, list[int]] = {}
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        raw = cfg.get(key)
        vals: list[int] = []
        if raw is not None:
            items = raw if isinstance(raw, list) else [raw]
            for item in items:
                if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                    fail("invalid_config", f"{key} must be a non-negative integer or list of them", field=key, value=raw)
                    vals = []
                    break
                vals.append(int(item))
        special_ids[key.split("_")[0]] = vals

    if reasons:
        # Return partial geometry for diagnostics but mark incompatible.
        return None, reasons
    summary = {
        "model_type": "gpt2",
        "architectures": archs or ["GPT2LMHeadModel"],
        "hidden_size": int(d),
        "num_attention_heads": int(H),
        "num_key_value_heads": int(H),
        "num_hidden_layers": int(L),
        "intermediate_size": int(ff),
        "vocab_size": int(V),
        "max_position_embeddings": int(P),
        "hidden_act": act_norm,
        "activation_function": act_raw if isinstance(act_raw, str) else "gelu_new",
        "rms_norm_eps": float(eps),
        "layer_norm_epsilon": float(eps),
        "tie_word_embeddings": True,
        "norm_type": "layernorm",
        "position_scheme": GPT2_POSITION_SCHEME,
        "n_embd": int(d),
        "n_head": int(H),
        "n_layer": int(L),
        "n_positions": int(P),
        "n_inner": int(ff),
        "vocab_size": int(V),
        "resid_pdrop": dropouts["resid_pdrop"],
        "embd_pdrop": dropouts["embd_pdrop"],
        "attn_pdrop": dropouts["attn_pdrop"],
        "dropout_policy": "eval_disabled",
        "fused_qkv": True,
        "qkv_layout": {
            "weight_key": "attn.c_attn.weight",
            "bias_key": "attn.c_attn.bias",
            "weight_shape": [int(d), int(3 * d)],
            "bias_shape": [int(3 * d)],
            "orientation": "conv1d_in_out",
            "slice_order": ["q", "k", "v"],
            "slices": {"q": [0, int(d)], "k": [int(d), int(2 * d)], "v": [int(2 * d), int(3 * d)]},
        },
        "special_token_ids": special_ids,
        "eos_token_ids": special_ids.get("eos", []),
        "supported_config_subset": list(SUPPORTED_CONFIG_SUBSET),
        "unsupported_flags": dict(UNSUPPORTED_FLAGS),
    }
    return summary, reasons


def _expected_gpt2_shapes(cfg: Mapping[str, Any], prefix: str) -> dict[str, tuple[int, ...]]:
    d = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    ff = int(cfg["intermediate_size"])
    V = int(cfg["vocab_size"])
    P = int(cfg["max_position_embeddings"])
    shapes: dict[str, tuple[int, ...]] = {
        f"{prefix}wte.weight": (V, d),
        f"{prefix}wpe.weight": (P, d),
        f"{prefix}ln_f.weight": (d,),
        f"{prefix}ln_f.bias": (d,),
    }
    for i in range(L):
        p = f"{prefix}h.{i}."
        shapes[p + "ln_1.weight"] = (d,)
        shapes[p + "ln_1.bias"] = (d,)
        shapes[p + "ln_2.weight"] = (d,)
        shapes[p + "ln_2.bias"] = (d,)
        shapes[p + "attn.c_attn.weight"] = (d, 3 * d)
        shapes[p + "attn.c_attn.bias"] = (3 * d,)
        shapes[p + "attn.c_proj.weight"] = (d, d)
        shapes[p + "attn.c_proj.bias"] = (d,)
        shapes[p + "mlp.c_fc.weight"] = (d, ff)
        shapes[p + "mlp.c_fc.bias"] = (ff,)
        shapes[p + "mlp.c_proj.weight"] = (ff, d)
        shapes[p + "mlp.c_proj.bias"] = (d,)
    return shapes


def _transposed_hint(name: str, actual: Sequence[int], expected: Sequence[int]) -> bool:
    if len(actual) == 2 and len(expected) == 2 and tuple(actual) == (expected[1], expected[0]) and tuple(actual) != tuple(expected):
        return name.endswith(("attn.c_attn.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"))
    return False


class GPT2Adapter:
    """Local adapter contract implementation for GPT-2-style checkpoints."""

    adapter_id = GPT2_ADAPTER_ID
    family = GPT2_FAMILY
    model_types = ("gpt2",)
    architectures = ("GPT2LMHeadModel",)

    def __init__(self):
        from . import registry as R
        self._r = R

    def _validate_config(self, raw_cfg: bytes, limits: Mapping[str, int]):
        R = self._r
        reasons: list[dict[str, Any]] = []
        try:
            cfg = R._parse_safe_json(raw_cfg.decode("utf-8"))
        except Exception as exc:
            R._record_failure(reasons, "invalid_config", f"config.json is not valid finite JSON: {type(exc).__name__}")
            return None, reasons
        if not isinstance(cfg, dict):
            R._record_failure(reasons, "invalid_config", "config.json must contain a JSON object")
            return None, reasons
        summary, creasons = parse_gpt2_config(cfg)
        reasons.extend(creasons)
        return summary, reasons

    def _validate_tokenizer(self, raw_tok: bytes, cfg_summary: Mapping[str, Any] | None,
                            limits: Mapping[str, int]):
        R = self._r
        helper = R.SmolLMAdapter()
        summary, reasons = helper._validate_tokenizer(raw_tok, cfg_summary, limits)
        # GPT-2 does not require <|im_end|>; if config omitted eos ids pick <|endoftext|>.
        if summary is not None and cfg_summary is not None:
            try:
                raw = R._parse_safe_json(raw_tok.decode("utf-8"))
                added = raw.get("added_tokens") or []
                if not (cfg_summary.get("eos_token_ids") or []):
                    endof = next((int(t["id"]) for t in added if isinstance(t, dict) and t.get("content") == "<|endoftext|>"), None)
                    if endof is not None:
                        summary["eos_id"] = int(endof)
            except Exception:
                pass
        # Verify byte-level BPE compatibility (reject non-byte-level decoders/pretokenizers).
        try:
            raw = R._parse_safe_json(raw_tok.decode("utf-8"))
            model = raw.get("model") if isinstance(raw, dict) else None
            if isinstance(model, dict) and model.get("type") == "BPE":
                pre = raw.get("pre_tokenizer")
                dec = raw.get("decoder")

                def _has_byte_level(obj: Any) -> bool:
                    if not isinstance(obj, dict):
                        return False
                    if obj.get("type") == "ByteLevel":
                        return True
                    if obj.get("type") == "Sequence":
                        return any(_has_byte_level(x) for x in (obj.get("pretokenizers") or obj.get("decoders") or []))
                    return False

                pre_type = pre.get("type") if isinstance(pre, dict) else None
                dec_type = dec.get("type") if isinstance(dec, dict) else None
                if pre is not None and not _has_byte_level(pre):
                    R._record_failure(reasons, "unsupported_tokenizer", f"pre_tokenizer {pre_type!r} is not GPT-2 byte-level compatible", field="pre_tokenizer", value=pre_type)
                if dec is not None and not _has_byte_level(dec):
                    R._record_failure(reasons, "unsupported_tokenizer", f"decoder {dec_type!r} is not GPT-2 byte-level compatible", field="decoder", value=dec_type)
        except Exception:
            pass
        return summary, reasons

    def _inspect_weights(self, path: Path, cfg: Mapping[str, Any], limits: Mapping[str, int]):
        R = self._r
        reasons: list[dict[str, Any]] = []
        plan: dict[str, Any] = {"shards": [], "tensors": {}, "format": None}
        helper = R.SmolLMAdapter()
        index_path = path / "model.safetensors.index.json"
        single_path = path / "model.safetensors"
        shard_paths: list[str] = []
        mapped: dict[str, str] | None = None
        index_meta: dict[str, Any] | None = None
        if index_path.exists() or index_path.is_symlink():
            try:
                raw_idx, index_meta = R._file_meta(index_path, max_bytes=int(limits["max_index_bytes"]), label="model.safetensors.index.json")
                idx = R._parse_safe_json(raw_idx.decode("utf-8"))
                if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict) or not idx["weight_map"]:
                    raise ValueError("weight_map")
                mapped = {}
                for tensor, shard in idx["weight_map"].items():
                    if not isinstance(tensor, str) or not tensor:
                        raise ValueError("tensor name")
                    if not isinstance(shard, str) or not R._SHARD_RE.match(shard) or ".." in shard or "/" in shard or "\\" in shard:
                        raise R._err("unsafe_path", f"shard name {shard!r} is not a safe local filename", reason="unsafe_path", shard=shard)
                    mapped[tensor] = shard
                shard_paths = sorted(set(mapped.values()))
                plan["format"] = "safetensors-sharded"
                index_meta["format"] = "safetensors-sharded"
                index_meta["shards"] = shard_paths
            except R.RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
                return None, reasons, plan
            except Exception as exc:
                R._record_failure(reasons, "invalid_shard_index", f"model.safetensors.index.json is invalid: {type(exc).__name__}")
                return None, reasons, plan
        elif single_path.exists() or single_path.is_symlink():
            shard_paths = ["model.safetensors"]
            plan["format"] = "safetensors"
        else:
            R._record_failure(reasons, "missing_weights", "checkpoint has no model.safetensors or shard index",
                              expected=["model.safetensors", "model.safetensors.index.json"])
            return None, reasons, plan

        headers: dict[str, tuple[dict[str, Any], bytes, str, int]] = {}
        for shard_name in shard_paths:
            sp = path / shard_name
            try:
                if sp.is_symlink():
                    raise R._err("unsafe_path", f"shard {shard_name} must not be a symlink", reason="unsafe_path", shard=shard_name)
                if not sp.is_file():
                    raise R._err("missing_shard", f"indexed shard {shard_name} is missing", reason="missing_shard", shard=shard_name)
                st_size = int(sp.stat().st_size)
                if st_size > int(limits["max_shard_bytes"]):
                    raise R._err("oversized", f"shard {shard_name} is {st_size} bytes; limit is {limits['max_shard_bytes']}",
                                 status=413, reason="allocation_limit", shard=shard_name, bytes=st_size, max_shard_bytes=int(limits["max_shard_bytes"]))
                tensors, header_raw, size = helper._read_safetensors_header(sp, limits)
                headers[shard_name] = (tensors, header_raw, hashlib.sha256(header_raw).hexdigest(), size)
                plan["shards"].append({"name": shard_name, "bytes": size, "sha256_header": headers[shard_name][2]})
            except R.RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            except Exception as exc:
                R._record_failure(reasons, "invalid_safetensors", f"could not inspect {shard_name}: {type(exc).__name__}", shard=shard_name)
        total_file_bytes = sum(int(s["bytes"]) for s in plan["shards"])
        if total_file_bytes > int(limits["max_total_bytes"]):
            R._record_failure(reasons, "allocation_limit", f"checkpoint shards total {total_file_bytes} bytes; limit is {limits['max_total_bytes']}",
                              total_bytes=total_file_bytes, max_total_bytes=int(limits["max_total_bytes"]))
        if reasons:
            return None, reasons, plan

        # Determine key set and prefix.
        if mapped is not None:
            all_names = list(mapped.keys())
        else:
            all_names = list(headers["model.safetensors"][0].keys())
        gpt2_markers = [n for n in all_names if n.endswith(("wte.weight", "wpe.weight")) or ".h." in n or n.startswith("h.") or "ln_f." in n]
        if not gpt2_markers:
            R._record_failure(reasons, "unsupported_family",
                              "checkpoint tensor layout is not GPT-2 (expected wte/wpe/h.*/ln_f names with optional transformer. prefix)",
                              adapter_id=self.adapter_id, sample_keys=sorted(all_names)[:8])
            return None, reasons, plan
        prefixed = any(n.startswith("transformer.") for n in all_names if n.endswith(("wte.weight", "wpe.weight", "ln_f.weight")) or ".h." in n)
        unprefixed = any(n.startswith(("wte.weight", "wpe.weight", "ln_f.weight", "h.")) for n in all_names)
        if prefixed and unprefixed:
            R._record_failure(reasons, "unexpected_keys", "checkpoint mixes prefixed and unprefixed GPT-2 tensor names")
            return None, reasons, plan
        prefix = "transformer." if prefixed else ""
        expected = _expected_gpt2_shapes(cfg, prefix)
        expected_params = sum(math.prod(int(x) for x in shape) for shape in expected.values())
        if expected_params > int(limits["max_params"]):
            R._record_failure(reasons, "allocation_limit", f"config requires {expected_params} parameters; limit is {limits['max_params']}",
                              expected_params=expected_params, max_params=int(limits["max_params"]))
        if expected_params * 4 > int(limits["max_alloc_bytes"]):
            R._record_failure(reasons, "allocation_limit", f"config requires at least {expected_params * 4} compute bytes; limit is {limits['max_alloc_bytes']}",
                              expected_compute_bytes=expected_params * 4, max_alloc_bytes=int(limits["max_alloc_bytes"]))

        tensor_entries: dict[str, tuple[str, dict[str, Any]]] = {}
        if mapped is not None:
            missing = sorted(set(expected) - set(mapped))
            extra = sorted(set(mapped) - set(expected))
            if "lm_head.weight" in extra:
                R._record_failure(reasons, "tied_head_conflict", "GPT-2 tied LM head checkpoint includes lm_head.weight", tensor="lm_head.weight")
                extra = [x for x in extra if x != "lm_head.weight"]
            if missing:
                R._record_failure(reasons, "missing_weights", f"shard index is missing {len(missing)} required tensor(s)",
                                  missing=missing[:8], missing_count=len(missing))
            if extra:
                R._record_failure(reasons, "unexpected_keys", f"shard index has {len(extra)} unexpected tensor(s)",
                                  keys=extra[:8], count=len(extra))
            by_shard: dict[str, set[str]] = {}
            for name, shard in mapped.items():
                by_shard.setdefault(shard, set()).add(name)
            for shard_name, keys in by_shard.items():
                tensors = headers[shard_name][0]
                miss_here = sorted(keys - set(tensors.keys()))
                extra_here = sorted(set(tensors.keys()) - keys)
                if miss_here:
                    R._record_failure(reasons, "missing_tensor", f"shard {shard_name} is missing mapped tensor(s)", shard=shard_name, tensors=miss_here[:8])
                if extra_here:
                    R._record_failure(reasons, "unexpected_keys", f"shard {shard_name} contains unmapped tensor(s)", shard=shard_name, tensors=extra_here[:8])
            for name, shard in mapped.items():
                if shard in headers and name in headers[shard][0]:
                    tensor_entries[name] = (shard, headers[shard][0][name])
        else:
            shard_name = "model.safetensors"
            tensors = headers[shard_name][0]
            actual_keys = set(tensors.keys())
            missing = sorted(set(expected) - actual_keys)
            extra = sorted(actual_keys - set(expected))
            if "lm_head.weight" in extra:
                R._record_failure(reasons, "tied_head_conflict", "GPT-2 tied LM head checkpoint includes lm_head.weight", tensor="lm_head.weight")
                extra = [x for x in extra if x != "lm_head.weight"]
            if missing:
                R._record_failure(reasons, "missing_weights", f"checkpoint is missing {len(missing)} required tensor(s)",
                                  missing=missing[:8], missing_count=len(missing))
            if extra:
                R._record_failure(reasons, "unexpected_keys", f"checkpoint has {len(extra)} unexpected tensor(s)",
                                  keys=extra[:8], count=len(extra))
            for name in set(expected) & actual_keys:
                tensor_entries[name] = (shard_name, tensors[name])

        params = storage_bytes = compute_bytes = 0
        dtypes: set[str] = set()
        for name, exp_shape in expected.items():
            if name not in tensor_entries:
                continue
            shard_name, entry = tensor_entries[name]
            shape = tuple(int(x) for x in entry["shape"])
            if shape != tuple(exp_shape):
                detail: dict[str, Any] = {"tensor": name, "actual_shape": list(shape), "expected_shape": list(exp_shape), "shard": shard_name}
                if _transposed_hint(name, shape, exp_shape):
                    detail["transposed_weight"] = True
                    detail["orientation"] = "GPT-2 Conv1D weights use [in, out] orientation (y = x @ W + b); [out, in] is transposed"
                R._record_failure(reasons, "shape_mismatch",
                                  f"tensor {name} has shape {list(shape)} but GPT-2 config requires {list(exp_shape)}" +
                                  (" (looks transposed: expected Conv1D [in, out])" if detail.get("transposed_weight") else ""),
                                  **detail)
                if detail.get("transposed_weight"):
                    R._record_failure(reasons, "transposed_weight",
                                      f"tensor {name} appears transposed relative to GPT-2 Conv1D [in, out] orientation",
                                      tensor=name, actual_shape=list(shape), expected_shape=list(exp_shape))
                continue
            dtype = str(entry["dtype"])
            dtypes.add(dtype)
            numel = int(entry["numel"])
            params += numel
            storage_bytes += numel * R._DTYPE_SIZES[dtype]
            compute_bytes += numel * 4
            plan["tensors"][name] = {"shard": shard_name, "dtype": dtype, "shape": list(shape), "offsets": entry["offsets"]}
        if params > int(limits["max_params"]):
            R._record_failure(reasons, "allocation_limit", f"checkpoint has {params} parameters; limit is {limits['max_params']}",
                              params=params, max_params=int(limits["max_params"]))
        estimated_alloc = int(storage_bytes + compute_bytes)
        if estimated_alloc > int(limits["max_alloc_bytes"]):
            R._record_failure(reasons, "allocation_limit", f"estimated model allocation {estimated_alloc} bytes exceeds limit {limits['max_alloc_bytes']}",
                              estimated_allocation_bytes=estimated_alloc, max_alloc_bytes=int(limits["max_alloc_bytes"]))
        summary = {
            "format": plan["format"],
            "shards": [s["name"] for s in plan["shards"]],
            "shard_count": len(plan["shards"]),
            "tensor_count": len(tensor_entries),
            "params": int(params),
            "dtypes": sorted(dtypes),
            "storage_bytes": int(storage_bytes),
            "compute_bytes": int(compute_bytes),
            "total_file_bytes": int(total_file_bytes),
            "estimated_allocation_bytes": int(estimated_alloc),
            "tied_embeddings": True,
            "prefix": prefix,
            "orientation": "conv1d_in_out",
            "fused_qkv": True,
        }
        plan["index"] = index_meta
        plan["config_summary"] = dict(cfg)
        plan["prefix"] = prefix
        plan["expected_shapes"] = {k: list(v) for k, v in expected.items()}
        return summary, reasons, plan

    def _capabilities(self, cfg: Mapping[str, Any], tok: Mapping[str, Any], *, compatible: bool) -> dict[str, Any]:
        R = self._r
        caps = R._capabilities(cfg, tok, compatible=compatible)
        caps["configuration"] = {
            "supported": bool(cfg and not any(False for _ in [])),
            "detail": "local GPT-2 JSON config subset (offline; no remote config or executable hooks)",
            "fields": list(SUPPORTED_CONFIG_SUBSET),
            "supported_config_subset": list(SUPPORTED_CONFIG_SUBSET),
            "unsupported_flags": dict(UNSUPPORTED_FLAGS),
            "position_scheme": GPT2_POSITION_SCHEME,
            "norm_kind": "layernorm",
            "activation": cfg.get("hidden_act"),
        }
        caps["shapes"] = {
            "supported": bool(cfg),
            "detail": "GPT-2 Conv1D [in, out] weights checked against safetensors headers; fused c_attn [d, 3d] sliced q|k|v; ordinary MHA (Hkv=H)",
            "hidden_size": cfg.get("hidden_size"), "intermediate_size": cfg.get("intermediate_size"),
            "layers": cfg.get("num_hidden_layers"), "heads": cfg.get("num_attention_heads"),
            "kv_heads": cfg.get("num_key_value_heads"), "vocab_size": cfg.get("vocab_size"),
            "context": cfg.get("max_position_embeddings"),
            "orientation": "conv1d_in_out", "fused_qkv": True,
        }
        caps["weights"] = {
            "supported": bool(cfg),
            "detail": "local safetensors only; native GPT-2 keys (optional transformer. prefix); tied LM head (lm_head.weight rejected); originals are read-only",
            "format": "safetensors",
            "tied_embeddings": True,
            "allowed_dtypes": list(R._DTYPE_SIZES.keys()),
            "fused_qkv": True,
            "qkv_layout": cfg.get("qkv_layout"),
            "position_table_key": "wpe.weight",
            "orientation": "conv1d_in_out",
        }
        caps["graph_operations"] = {
            "supported": bool(cfg),
            "detail": "hookable GPT-2 graph: token embed + learned position lookup -> pre-LayerNorm (gain+bias) -> fused QKV -> ordinary causal MHA -> output proj -> pre-LayerNorm -> plain GELU MLP (c_fc/c_proj) -> final LayerNorm -> tied LM head; no RoPE or gate",
            "hookable": True,
            "differences": [
                "embed (token) followed by position_embed lookup and embed_add",
                "fused qkv_proj operation followed by q_proj/k_proj/v_proj slice operations",
                "no position_setup/rope_q/rope_k operations",
                "LayerNorm mean subtraction + bias on input_norm/post_attention_norm/final_norm",
                "plain MLP: up_proj -> gate_activation (GELU) -> mlp_product (no gate) -> down_proj",
                "tied logits use wte.weight directly",
            ],
        }
        caps["cache"] = {
            "supported": bool(cfg),
            "detail": "authoritative ordinary multi-head KV cache in Python (H=Hkv, no GQA sharing); rebuilt on model swap",
            "kind": "ordinary_multi_head_kv",
        }
        caps["edits"] = {
            "supported": bool(cfg),
            "detail": "workspace-scoped weight/activation/knob edits; fused QKV slice edits use tensor names with [q]/[k]/[v] selectors (or slice param); original checkpoint files are never modified",
            "fused_slice_edits": True,
            "fused_slice_syntax": "<tensor>[q|k|v]",
        }
        caps["gradients"] = {
            "supported": bool(cfg),
            "detail": "PyTorch autograd through the from-scratch GPT-2 forward pass, bounded by live memory limits",
        }
        caps["modality"] = {
            "supported": bool(cfg),
            "detail": "text-only causal decoder; no image/audio/tool paths",
            "modalities": ["text"],
        }
        caps["stop_policy"] = {
            "supported": bool(cfg),
            "detail": "EOS token IDs from validated local config/tokenizer plus session stop flag/stop strings; finite learned position context",
            "eos_ids": sorted(set(int(x) for x in (cfg.get("eos_token_ids") or []))) if cfg else [],
            "eos_id": tok.get("eos_id") if tok else None,
        }
        caps["tokenizer"] = {
            "supported": bool(tok),
            "detail": "local byte-level BPE tokenizer.json; plain GPT-2 continuation template when chat delimiters are absent",
            "vocab_size": tok.get("effective_vocab_size") if tok else None,
            "special_tokens": tok.get("special_tokens") if tok else None,
            "merges": tok.get("merges") if tok else None,
        }
        caps["position_encoding"] = {
            "supported": bool(cfg),
            "scheme": GPT2_POSITION_SCHEME,
            "detail": "scheme learned_absolute_table: token embedding wte[id] + learned position embedding wpe[position]; positions must be integers in [0, n_positions); finite context; RoPE is not used",
            "table_key": "wpe.weight",
            "table_rows": cfg.get("n_positions") if cfg else None,
        }
        caps["debugger"] = {
            "supported": bool(cfg),
            "detail": "equivalent debugger event boundaries with explicit GPT-2 differences; position-table lookup, fused QKV slice edits and LayerNorm bias inspection are available",
            "differences": [
                "position_embed/embed_add events replace position_setup and rope_q/rope_k",
                "qkv_proj emits the fused projection; q_proj/k_proj/v_proj are slice views",
                "norm events include mean subtraction and stored bias",
                "plain MLP has no gate_proj; gate controls are disabled",
                "RoPE controls are disabled",
            ],
        }
        caps["rope"] = {
            "supported": False,
            "reason": "learned_absolute_positions",
            "detail": GPT2_ROPE_REASON,
            "controls_disabled": ["rope_theta", "rope_scale", "use_rope", "rope_policy"],
        }
        caps["gate"] = {
            "supported": False,
            "reason": "plain_mlp_no_gate",
            "detail": GPT2_GATE_REASON,
            "controls_disabled": ["gate_proj", "gated_formula", "gate_anchor"],
        }
        if not compatible:
            for key in ("position_encoding", "debugger", "rope", "gate"):
                if key in caps:
                    caps[key]["compatible_with_checkpoint"] = False
        return caps

    def inspect(self, path: Path, *, limits: Mapping[str, Any] | None = None,
                model_id: str | None = None) -> dict[str, Any]:
        R = self._r
        path = Path(path)
        lim = dict(R.limits_from_env())
        if limits:
            lim.update({str(k): int(v) for k, v in limits.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        reasons: list[dict[str, Any]] = []
        name = model_id or path.name
        cfg_summary: dict[str, Any] | None = None
        tok_summary: dict[str, Any] | None = None
        weights_summary: dict[str, Any] | None = None
        plan: dict[str, Any] = {}
        digest = hashlib.sha256()
        if path.is_symlink() or not path.is_dir():
            R._record_failure(reasons, "unsafe_path", "model path must be a real local directory", reason="unsafe_path")
        cfg_path = path / "config.json"
        try:
            raw_cfg, cfg_meta = R._file_meta(cfg_path, max_bytes=int(lim["max_config_bytes"]), label="config.json")
            digest.update(raw_cfg)
            cfg_summary, cfg_reasons = self._validate_config(raw_cfg, lim)
            reasons.extend(cfg_reasons)
        except R.RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            cfg_summary = None
        tok_path = path / "tokenizer.json"
        try:
            raw_tok, tok_meta = R._file_meta(tok_path, max_bytes=int(lim["max_tokenizer_bytes"]), label="tokenizer.json")
            digest.update(raw_tok)
            tok_summary, tok_reasons = self._validate_tokenizer(raw_tok, cfg_summary, lim)
            reasons.extend(tok_reasons)
        except R.RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            tok_summary = None
        if cfg_summary is not None and all(k in cfg_summary for k in (
            "hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size",
            "vocab_size", "max_position_embeddings",
        )):
            weights_summary, weight_reasons, plan = self._inspect_weights(path, cfg_summary, lim)
            reasons.extend(weight_reasons)
        else:
            plan = {}
        seen: set[tuple[str, str]] = set()
        uniq_reasons = []
        for reason in reasons:
            key = (str(reason.get("code")), str(reason.get("message")))
            if key not in seen:
                seen.add(key)
                uniq_reasons.append(reason)
        if weights_summary is not None:
            for sh in plan.get("shards") or []:
                digest.update(str(sh.get("name")).encode("utf-8"))
                digest.update(str(sh.get("bytes")).encode("utf-8"))
                digest.update(str(sh.get("sha256_header")).encode("utf-8"))
        if plan.get("index"):
            digest.update(str(plan["index"].get("sha256") or "").encode("utf-8"))
        compatible = bool(cfg_summary is not None and tok_summary is not None and weights_summary is not None and not uniq_reasons)
        caps = self._capabilities(cfg_summary or {}, tok_summary or {}, compatible=compatible)
        out = {
            "ok": True,
            "compatible": compatible,
            "loadable": compatible,
            "schema": R.REGISTRY_SCHEMA,
            "version": R.REGISTRY_VERSION,
            "id": name,
            "name": path.name,
            "family": GPT2_FAMILY,
            "adapter_id": self.adapter_id,
            "format": (weights_summary or {}).get("format"),
            "config": cfg_summary or {},
            "tokenizer": tok_summary or {},
            "weights": weights_summary or {},
            "estimate": {
                "params": int((weights_summary or {}).get("params") or 0),
                "storage_bytes": int((weights_summary or {}).get("storage_bytes") or 0),
                "compute_bytes": int((weights_summary or {}).get("compute_bytes") or 0),
                "estimated_allocation_bytes": int((weights_summary or {}).get("estimated_allocation_bytes") or 0),
                "limits": lim,
                "within_limits": not any(r.get("code") == "allocation_limit" for r in uniq_reasons),
            },
            "capabilities": caps,
            "reasons": uniq_reasons,
            "fingerprint": "sha256:" + digest.hexdigest()[:24],
            "offline": True,
            "config_policy": {
                "supported_subset": list(SUPPORTED_CONFIG_SUBSET),
                "unsupported_flags": dict(UNSUPPORTED_FLAGS),
                "dropout_policy": "inference runs in eval mode; configured dropout probabilities are validated and recorded but not applied",
            },
            "labels": {
                "source": "local GPT-2 checkpoint metadata inspected before tensor/tokenizer allocation",
                "compatibility": "green only when GPT-2 config subset, byte-level tokenizer, safetensors/shard(s), keys, Conv1D shapes/orientation, dtypes, tied head, special IDs, finite context and memory limits all validate",
                "values": "authoritative model logits and hooks are computed in Python after load; metadata shown here is derived from local files",
                "orientation": "GPT-2 Conv1D weights use [in, out] layout; transposed [out, in] non-square tensors are rejected",
            },
        }
        if model_id is not None:
            out["id"] = model_id
        out["_plan"] = plan
        return out

    @staticmethod
    def _public(info: Mapping[str, Any]) -> dict[str, Any]:
        return {k: copy.deepcopy(v) for k, v in info.items() if not str(k).startswith("_")}

    def load(self, path: Path, *, inspection: Mapping[str, Any] | None = None,
             cancel_event: Any = None) -> tuple[Any, Any, dict[str, Any]]:
        R = self._r
        if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
            raise R._err("cancelled", "model load was cancelled before it started", status=409, reason="swap_cancelled")
        path = Path(path)
        info = dict(inspection) if inspection is not None else self.inspect(path)
        if not info.get("compatible"):
            reasons = list(info.get("reasons") or [])
            first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint is incompatible"}
            raise R._err("incompatible_model", f"cannot load {info.get('id') or path.name}: {first['message']}",
                         status=409, reason=str(first.get("code") or "incompatible_model"),
                         reasons=reasons, model_id=info.get("id"))
        plan = info.get("_plan") if isinstance(info.get("_plan"), dict) else {}
        if not plan.get("format"):
            info = self.inspect(path)
            if not info.get("compatible"):
                raise R._err("incompatible_model", "checkpoint is not compatible", status=409,
                             reason="incompatible_model", reasons=info.get("reasons") or [])
            plan = info.get("_plan") or {}
        shard_names = list((info.get("weights") or {}).get("shards") or [])
        tensors: dict[str, torch.Tensor] = {}
        try:
            for shard_name in shard_names:
                if cancel_event is not None and cancel_event.is_set():
                    raise R._err("cancelled", "model load was cancelled while reading shards", status=409, reason="swap_cancelled")
                sp = path / shard_name
                if sp.is_symlink() or not sp.is_file():
                    raise R._err("missing_shard", f"shard {shard_name} disappeared before load", status=409, reason="missing_shard", shard=shard_name)
                part = load_file(str(sp), device="cpu")
                for key, tensor in part.items():
                    if key in tensors:
                        raise R._err("conflicting_shards", f"tensor {key} appears in multiple shards", status=409, reason="conflicting_shards", tensor=key)
                    tensors[key] = tensor
                del part
            expected = {str(k) for k in (plan.get("tensors") or {}).keys()}
            if not expected:
                expected = set(_expected_gpt2_shapes(info["config"], str(plan.get("prefix") or "")).keys())
            if set(tensors.keys()) != expected:
                missing = sorted(expected - set(tensors.keys()))
                extra = sorted(set(tensors.keys()) - expected)
                raise R._err("incompatible_model", "loaded shards do not match validated tensor set", status=409,
                             reason="conflicting_shards", missing=missing[:8], extra=extra[:8])
            for name, spec in (plan.get("tensors") or {}).items():
                t = tensors[name]
                if list(t.shape) != list(spec.get("shape") or []):
                    raise R._err("incompatible_model", f"loaded tensor {name} shape drifted after validation", status=409,
                                 reason="shape_mismatch", tensor=name)
            if cancel_event is not None and cancel_event.is_set():
                raise R._err("cancelled", "model load was cancelled before construction", status=409, reason="swap_cancelled")
            model = GPT2Model(path, state_dict=tensors, model_info=self._public(info))
            from .tokenizer import Tok
            tok = Tok(path)
            model.model_id = info.get("id")
            model.adapter_id = self.adapter_id
            model.model_fingerprint = info.get("fingerprint")
            if cancel_event is not None and cancel_event.is_set():
                raise R._err("cancelled", "model load was cancelled before activation", status=409, reason="swap_cancelled")
            return model, tok, self._public(info)
        except R.RegistryError:
            tensors.clear()
            raise
        except Exception as exc:
            tensors.clear()
            raise R._err("load_failed", f"could not load local GPT-2 checkpoint: {type(exc).__name__}: {exc}",
                         status=409, reason="load_failed", model_id=info.get("id"))


class GPT2Model(Model):
    """From-scratch GPT-2-style decoder satisfying ModelInterface.

    Weights stay in their native GPT-2 tensor names (with the checkpoint's
    optional ``transformer.`` prefix) so the weights inspector and fused QKV
    slice edits address real stored tensors.  Helper methods expose canonical
    views for the debugger modules without copying or synthesizing weights.
    """

    def __init__(self, path: str | Path, *, state_dict: Mapping[str, torch.Tensor] | None = None,
                 model_info: Mapping[str, Any] | None = None):
        path = Path(path)
        self.path = path
        self.name = path.name
        self.cfg_raw = json.loads((path / "config.json").read_text())
        cfg_summary, reasons = parse_gpt2_config(self.cfg_raw)
        if cfg_summary is None:
            first = reasons[0] if reasons else {"code": "invalid_config", "message": "invalid GPT-2 config"}
            raise ValueError(f"unsupported GPT-2 config: {first['message']}")
        self.cfg = dict(cfg_summary)
        self.cfg["n_ctx"] = self.cfg["n_positions"]
        c = self.cfg
        self.d = int(c["hidden_size"])
        self.H = int(c["num_attention_heads"])
        self.Hkv = self.H
        self.dh = self.d // self.H
        self.L = int(c["num_hidden_layers"])
        self.ff = int(c["intermediate_size"])
        self.V = int(c["vocab_size"])
        self.P = int(c["max_position_embeddings"])
        self.tied = True
        self.adapter_id = str((model_info or {}).get("adapter_id") or GPT2_ADAPTER_ID)
        self.family = str((model_info or {}).get("family") or GPT2_FAMILY)
        self.model_id = (model_info or {}).get("id")
        self.model_fingerprint = (model_info or {}).get("fingerprint")
        self.position_scheme = GPT2_POSITION_SCHEME
        self.supports_rope = False
        self.supports_gate = False
        self.fused_qkv = True
        self.family_label = "GPT-2 (learned absolute positions, LayerNorm, fused QKV, plain GELU MLP)"

        if state_dict is None:
            sd: dict[str, torch.Tensor] = {}
            single = path / "model.safetensors"
            if single.is_file():
                sd = load_file(str(single), device="cpu")
            else:
                idx_path = path / "model.safetensors.index.json"
                if not idx_path.is_file():
                    raise FileNotFoundError(f"no local safetensors weights in {path}")
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                for shard in sorted(set((idx.get("weight_map") or {}).values())):
                    if not isinstance(shard, str) or "/" in shard or "\\" in shard or ".." in shard:
                        raise ValueError("unsafe shard filename in local checkpoint index")
                    part = load_file(str(path / shard), device="cpu")
                    for k, v in part.items():
                        if k in sd:
                            raise ValueError(f"duplicate tensor {k} across shards")
                        sd[k] = v
        else:
            sd = dict(state_dict)
        if not sd:
            raise ValueError("GPT-2 checkpoint has no tensors")
        names = set(sd.keys())
        prefixed = any(n.startswith("transformer.") for n in names)
        unprefixed = any(n.startswith(("wte.weight", "wpe.weight", "h.", "ln_f.")) for n in names)
        if prefixed and unprefixed:
            raise ValueError("GPT-2 checkpoint mixes prefixed and unprefixed tensor names")
        self.prefix = "transformer." if prefixed else ""
        expected = _expected_gpt2_shapes(self.cfg, self.prefix)
        missing = sorted(set(expected) - names)
        extra = sorted(names - set(expected))
        if "lm_head.weight" in extra:
            raise ValueError("tied_head_conflict: GPT-2 tied LM head checkpoint includes lm_head.weight")
        if missing or extra:
            raise ValueError(f"GPT-2 tensor set mismatch: missing={missing[:6]} extra={extra[:6]}")
        for key, shape in expected.items():
            actual = tuple(int(x) for x in sd[key].shape)
            if actual != tuple(shape):
                hint = " (looks transposed: expected Conv1D [in, out])" if _transposed_hint(key, actual, shape) else ""
                raise ValueError(f"tensor {key} has shape {list(actual)} but GPT-2 requires {list(shape)}{hint}")
        # original: as stored, never edited. W: the live float32 weights. Untouched parts of both are shared between
        # workspaces, and any write, from anywhere, gives this model its own copy of what it changes.
        self.original, self.W, self.weights_shared = model_weights(sd)
        self.modified: set[str] = set()
        self.norm_eps_overrides: dict[str, float] = {}
        self.version = 0
        act = str(self.cfg.get("hidden_act") or "gelu_new")
        if act not in ACTIVATIONS:
            act = "gelu_new"
        self.default_knobs = dict(
            rms_eps=float(self.cfg.get("rms_norm_eps", 1e-5)),
            attn_scale=1.0,
            act_fn=act,
            final_norm=True,
            layer_norms=True,
            causal=True,
            layer_order=None,
            graph=None,
            unembed_scale=1.0,
            embed_scale=1.0,
        )
        self.knobs = dict(self.default_knobs)

    # ---- native key helpers -------------------------------------------------
    def embed_weight_key(self) -> str:
        return f"{self.prefix}wte.weight"

    def position_weight_key(self) -> str:
        return f"{self.prefix}wpe.weight"

    def unembed_weight_key(self, W: Mapping[str, torch.Tensor] | None = None) -> str:
        W = self.W if W is None else W
        return "lm_head.weight" if "lm_head.weight" in W else self.embed_weight_key()

    def final_norm_weight_key(self) -> str:
        return f"{self.prefix}ln_f.weight"

    def final_norm_bias_key(self) -> str:
        return f"{self.prefix}ln_f.bias"

    def _layer_base(self, layer: int) -> str:
        return f"{self.prefix}h.{int(layer)}."

    def layer_param_keys(self, layer: int) -> list[str]:
        p = self._layer_base(layer)
        return [p + n for n in (
            "ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias",
            "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias",
            "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias",
        )]

    def layer_tensor_shapes(self, layer: int) -> dict[str, list[int]]:
        W = self.W
        return {k: list(W[k].shape) for k in self.layer_param_keys(layer) if k in W}

    def norm_gain_key(self, layer: int | None, part: str) -> str:
        if layer is None:
            return self.final_norm_weight_key()
        p = self._layer_base(int(layer))
        if part in ("input_layernorm", "pre", "ln_1"):
            return p + "ln_1.weight"
        if part in ("post_attention_layernorm", "mid", "ln_2"):
            return p + "ln_2.weight"
        if part in ("norm", "final", "ln_f"):
            return self.final_norm_weight_key()
        return p + part

    def norm_bias_key(self, layer: int | None, part: str) -> str:
        if layer is None:
            return self.final_norm_bias_key()
        p = self._layer_base(int(layer))
        if part in ("input_layernorm", "pre", "ln_1"):
            return p + "ln_1.bias"
        if part in ("post_attention_layernorm", "mid", "ln_2"):
            return p + "ln_2.bias"
        if part in ("norm", "final", "ln_f"):
            return self.final_norm_bias_key()
        return p + part + ".bias"

    def norm_bias(self, layer: int | None, part: str, W: Mapping | None = None):
        W = self.W if W is None else W
        return W.get(self.norm_bias_key(layer, part))

    def norm_kind(self) -> str:
        return "layernorm"

    def projection_spec(self, layer: int, projection: str, W: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any] | None:
        """Canonical [out, in] view and stored metadata for a GPT-2 linear map."""
        W = self.W if W is None else W
        d, ff, V = self.d, self.ff, self.V
        p = self._layer_base(int(layer)) if layer is not None and int(layer) >= 0 else ""
        if projection == "q_proj":
            key = p + "attn.c_attn.weight"
            bkey = p + "attn.c_attn.bias"
            w = W[key]
            sl = (0, d)
            return {
                "projection": projection, "weight_key": key, "bias_key": bkey,
                "weight_view": w[:, sl[0]:sl[1]].transpose(0, 1),
                "bias_view": W[bkey][sl[0]:sl[1]] if bkey in W else None,
                "stored_shape": list(w.shape), "stored_axes": ["in", "out"],
                "orientation": "conv1d_in_out", "fused": True,
                "slice": {"name": "q", "axis": "out", "range": list(sl)},
                "output_dim": d, "input_dim": d,
                "formula": "q = (X @ c_attn.weight + c_attn.bias)[..., 0:d]",
            }
        if projection in ("k_proj", "v_proj"):
            key = p + "attn.c_attn.weight"
            bkey = p + "attn.c_attn.bias"
            w = W[key]
            sl = (d, 2 * d) if projection == "k_proj" else (2 * d, 3 * d)
            nm = "k" if projection == "k_proj" else "v"
            return {
                "projection": projection, "weight_key": key, "bias_key": bkey,
                "weight_view": w[:, sl[0]:sl[1]].transpose(0, 1),
                "bias_view": W[bkey][sl[0]:sl[1]] if bkey in W else None,
                "stored_shape": list(w.shape), "stored_axes": ["in", "out"],
                "orientation": "conv1d_in_out", "fused": True,
                "slice": {"name": nm, "axis": "out", "range": list(sl)},
                "output_dim": d, "input_dim": d,
                "formula": f"{nm} = (X @ c_attn.weight + c_attn.bias)[..., {sl[0]}:{sl[1]}]",
            }
        if projection == "o_proj":
            key = p + "attn.c_proj.weight"
            bkey = p + "attn.c_proj.bias"
            w = W[key]
            return {
                "projection": projection, "weight_key": key, "bias_key": bkey,
                "weight_view": w.transpose(0, 1),
                "bias_view": W[bkey] if bkey in W else None,
                "stored_shape": list(w.shape), "stored_axes": ["in", "out"],
                "orientation": "conv1d_in_out", "fused": False, "slice": None,
                "output_dim": d, "input_dim": d,
                "formula": "attn_out = z.reshape(token, H*d_head) @ c_proj.weight + c_proj.bias",
            }
        if projection == "up_proj":
            key = p + "mlp.c_fc.weight"
            bkey = p + "mlp.c_fc.bias"
            w = W[key]
            return {
                "projection": projection, "weight_key": key, "bias_key": bkey,
                "weight_view": w.transpose(0, 1),
                "bias_view": W[bkey] if bkey in W else None,
                "stored_shape": list(w.shape), "stored_axes": ["in", "out"],
                "orientation": "conv1d_in_out", "fused": False, "slice": None,
                "output_dim": ff, "input_dim": d,
                "formula": "up = X @ c_fc.weight + c_fc.bias; activation = GELU(up); no gate projection",
            }
        if projection == "down_proj":
            key = p + "mlp.c_proj.weight"
            bkey = p + "mlp.c_proj.bias"
            w = W[key]
            return {
                "projection": projection, "weight_key": key, "bias_key": bkey,
                "weight_view": w.transpose(0, 1),
                "bias_view": W[bkey] if bkey in W else None,
                "stored_shape": list(w.shape), "stored_axes": ["in", "out"],
                "orientation": "conv1d_in_out", "fused": False, "slice": None,
                "output_dim": d, "input_dim": ff,
                "formula": "mlp_out = act @ c_proj.weight + c_proj.bias",
            }
        if projection == "logits":
            key = self.unembed_weight_key(W)
            w = W[key]
            return {
                "projection": projection, "weight_key": key, "bias_key": None,
                "weight_view": w,
                "bias_view": None,
                "stored_shape": list(w.shape), "stored_axes": ["vocab", "hidden"],
                "orientation": "row_out_tied" if key == self.embed_weight_key() else "row_out_isolated_copy",
                "fused": False, "slice": None,
                "output_dim": V, "input_dim": d,
                "formula": "logits = hf @ wte.weight.T * unembed_scale (tied LM head, no bias)",
            }
        if projection == "gate_proj":
            return None
        return None

    def projection_weight_key(self, layer: int, projection: str) -> str | None:
        spec = self.projection_spec(layer, projection)
        return None if spec is None else spec["weight_key"]

    def projection_bias_key(self, layer: int, projection: str) -> str | None:
        spec = self.projection_spec(layer, projection)
        return None if spec is None else spec.get("bias_key")

    def layer_weight_key(self, layer: int, canonical_part: str) -> str | None:
        p = self._layer_base(int(layer))
        mapping = {
            "input_layernorm": "ln_1.weight",
            "post_attention_layernorm": "ln_2.weight",
            "self_attn.q_proj": "attn.c_attn.weight",
            "self_attn.k_proj": "attn.c_attn.weight",
            "self_attn.v_proj": "attn.c_attn.weight",
            "self_attn.o_proj": "attn.c_proj.weight",
            "mlp.up_proj": "mlp.c_fc.weight",
            "mlp.down_proj": "mlp.c_proj.weight",
            "mlp.gate_proj": None,
        }
        suffix = mapping.get(canonical_part)
        return p + suffix if suffix else None

    def layer_bias_key(self, layer: int, canonical_part: str) -> str | None:
        p = self._layer_base(int(layer))
        mapping = {
            "input_layernorm": "ln_1.bias",
            "post_attention_layernorm": "ln_2.bias",
            "self_attn.q_proj": "attn.c_attn.bias",
            "self_attn.k_proj": "attn.c_attn.bias",
            "self_attn.v_proj": "attn.c_attn.bias",
            "self_attn.o_proj": "attn.c_proj.bias",
            "mlp.up_proj": "mlp.c_fc.bias",
            "mlp.down_proj": "mlp.c_proj.bias",
            "mlp.gate_proj": None,
        }
        suffix = mapping.get(canonical_part)
        return p + suffix if suffix else None

    def fused_slice_aliases(self) -> dict[str, list[str]]:
        out = {}
        for i in range(self.L):
            p = self._layer_base(i)
            for part in ("attn.c_attn.weight", "attn.c_attn.bias"):
                base = p + part
                out[base] = [f"{base}[{s}]" for s in ("q", "k", "v")]
        return out

    # ---- canonical views for legacy helpers/analysis ------------------------
    def lw(self, i: int, part: str) -> torch.Tensor:
        if part in ("input_layernorm", "post_attention_layernorm"):
            return self.W[self.layer_weight_key(i, part)]
        if part == "self_attn.q_proj":
            return self.projection_spec(i, "q_proj")["weight_view"]
        if part == "self_attn.k_proj":
            return self.projection_spec(i, "k_proj")["weight_view"]
        if part == "self_attn.v_proj":
            return self.projection_spec(i, "v_proj")["weight_view"]
        if part == "self_attn.o_proj":
            return self.projection_spec(i, "o_proj")["weight_view"]
        if part == "mlp.up_proj":
            return self.projection_spec(i, "up_proj")["weight_view"]
        if part == "mlp.down_proj":
            return self.projection_spec(i, "down_proj")["weight_view"]
        if part == "mlp.gate_proj":
            raise KeyError("GPT-2 has no gate_proj")
        raise KeyError(part)

    @property
    def E(self) -> torch.Tensor:
        return self.W[self.embed_weight_key()]

    @property
    def U(self) -> torch.Tensor:
        return self.E

    @property
    def norm_w(self) -> torch.Tensor:
        return self.W[self.final_norm_weight_key()]

    def norm_bias_final(self):
        return self.W.get(self.final_norm_bias_key())

    def final_logits(self, h: torch.Tensor) -> torch.Tensor:
        bias = self.W.get(self.final_norm_bias_key())
        eps = float(getattr(self, "norm_eps_overrides", {}).get("final", self.knobs["rms_eps"])) if getattr(self, "norm_eps_overrides", None) else self.knobs["rms_eps"]
        hf = self.norm_forward(h, self.norm_w, bias, kind="layernorm", eps=eps, enabled=self.knobs["final_norm"])
        return (hf @ self.U.T) * self.knobs["unembed_scale"]

    def _validate_learned_positions(self, pos: torch.Tensor, *, allow_context: bool = False) -> torch.Tensor:
        if not isinstance(pos, torch.Tensor):
            pos = torch.tensor(pos, dtype=torch.float32)
        pos_cpu = pos.detach().to("cpu")
        if pos_cpu.ndim == 0:
            pos_cpu = pos_cpu.reshape(1)
        vals = pos_cpu.float().reshape(-1)
        if vals.numel() and not bool(torch.isfinite(vals).all().item()):
            raise PositionTableError("nonfinite_position", "learned position table lookup requires finite integer positions",
                                     positions=vals.tolist(), table_size=self.P)
        rounded = torch.round(vals)
        if vals.numel() and bool(((vals - rounded).abs() > 1e-6).any().item()):
            bad = [float(v) for v, ok in zip(vals.tolist(), ((vals - rounded).abs() <= 1e-6).tolist()) if not ok]
            raise PositionTableError("position_not_integer",
                                     f"GPT-2 learned position table requires integer positions; got {bad[:8]}",
                                     positions=bad[:8], table_size=self.P)
        idx = rounded.long()
        if idx.numel():
            lo = int(idx.min().item())
            hi = int(idx.max().item())
            if lo < 0:
                raise PositionTableError("position_table_underflow",
                                         f"position {lo} is outside the learned position table [0, {self.P})",
                                         positions=[lo], table_size=self.P)
            if hi >= self.P:
                raise PositionTableError("position_table_overflow",
                                         f"position {hi} exceeds the GPT-2 learned position table context limit {self.P} (valid positions 0..{self.P - 1})",
                                         positions=[hi], table_size=self.P, max_position_embeddings=self.P)
        return idx

    def validate_positions_for_context(self, ctx: list[dict], pos_offset: int = 0) -> None:
        if not ctx:
            return
        vals = []
        for i, t in enumerate(ctx):
            p = t.get("pos")
            vals.append(float(p) if p is not None else float(i + int(pos_offset)))
        self._validate_learned_positions(torch.tensor(vals, dtype=torch.float32))

    # ---- forward pass --------------------------------------------------------
    def _forward_sequence(
        self,
        ids: torch.Tensor,
        pos: torch.Tensor,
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
        step_addresses: bool = True,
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
    ):
        if backward_capture is not None:
            raise ValueError("backward capture is not supported for GPT-2 models")
        W = weights or self.W
        kn = dict(self.knobs)
        if knobs:
            kn.update(knobs)
        _drop_state = make_dropout_state(bool(training), effective_dropout_prob(self.cfg, dropout_prob), dropout_seed, dropout_capture) if training else None
        B, T = ids.shape
        if ids.numel():
            lo_id = int(ids.min().item())
            hi_id = int(ids.max().item())
            if lo_id < 0 or hi_id >= int(self.V):
                raise ValueError(f"token ids must be in [0, {int(self.V)}); got range [{lo_id}, {hi_id}]")
        pos_idx = self._validate_learned_positions(pos)
        if not isinstance(pos, torch.Tensor):
            pos = torch.tensor(pos, dtype=torch.float32)
        pos_values = [float(p) for p in pos.detach().to("cpu").float().reshape(-1).tolist()]
        H, Hkv, dh = self.H, self.Hkv, self.dh
        plan = self.graph_plan(kn)
        order = [int(p["source"]) for p in plan]
        has_mask_override = any(str(p.get("mask", "inherit")) != "inherit" for p in plan)
        for p in plan:
            if str(p.get("rope", "inherit")) != "inherit" or p.get("rope_theta") is not None or p.get("rope_scale") is not None:
                raise ValueError(GPT2_ROPE_REASON)
        act_fn = ACTIVATIONS.get(str(kn.get("act_fn") or "gelu_new"), ACTIVATIONS["gelu_new"])
        ln = kn["layer_norms"]
        emitter = EventEmitter(self, ids, pos, event_sink, event_ctx) if (event_sink is not None or step_addresses or step_metrics) else None
        stepped = bool(step_addresses)
        step_index = 0

        def wkey(i, name):
            return f"{self.prefix}h.{int(i)}.{name}"

        def lw_norm(i, which):
            return W[wkey(i, f"{which}.weight")], W.get(wkey(i, f"{which}.bias"))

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
                "operation": str(operation), "slot": int(slot), "source_layer": int(source_layer),
                "occurrence": int(occurrence), "timing": str(timing), "axes": tuple(str(a) for a in axes),
                "shape": tuple(int(n) for n in tensor.shape), "dtype": dtype_name(tensor),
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

        def make_step(operation, tensor, axes, *, slot, source_layer, occurrence, address, row_tokens=None, edit_meta=None, input_parents=()):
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
                        {"slot": int(slot), "source_layer": int(source_layer), "occurrence": int(occurrence),
                         "axes": tuple(str(a) for a in axes), "shape": tuple(int(n) for n in tensor.shape),
                         "token_uids": tuple(uids), "metrics": metrics},
                    )
                    if isinstance(probed, dict) and probed:
                        rank_probes = probed
                except Exception:
                    rank_probes = None
            return ForwardStep(
                index=step_index, operation=str(operation), slot=int(slot), source_layer=int(source_layer),
                occurrence=int(occurrence), address=address, dtype=dtype_name(tensor),
                axes=tuple(str(a) for a in axes), shape=tuple(int(n) for n in tensor.shape),
                input_parents=tuple(str(p) for p in input_parents if p), token_uids=tuple(uids),
                metrics=metrics, rank_probes=rank_probes, edit=copy.deepcopy(edit_meta) if edit_meta else None,
            )

        def op(operation, tensor, axes, *, slot=-1, source_layer=-1, occurrence=0, input_parents=(), row_tokens=None, details=None):
            tensor, edit_meta = apply_value_edit(
                operation, tensor, axes, slot=slot, source_layer=source_layer, occurrence=occurrence,
                timing="after", row_tokens=row_tokens,
            )
            event_details = details
            if edit_meta:
                event_details = {**dict(details or {}), "edit": copy.deepcopy(edit_meta)}
            addr = None
            if emitter is not None:
                if emitter.active:
                    addr = emitter.emit(
                        operation, tensor, axes, slot=slot, source_layer=source_layer, occurrence=occurrence,
                        input_parents=input_parents, row_tokens=row_tokens, details=event_details,
                    )
                elif stepped:
                    addr = emitter.address(
                        operation, tensor, axes, slot=slot, source_layer=source_layer, occurrence=occurrence,
                        row_tokens=row_tokens,
                    )
            step = make_step(
                operation, tensor, axes, slot=slot, source_layer=source_layer, occurrence=occurrence, address=addr,
                row_tokens=row_tokens, edit_meta=edit_meta or None, input_parents=input_parents,
            ) if stepped else None
            return tensor, addr, step

        def hooked(name, li, x, slot, axes, input_parents, occurrence, source_layer=None, details=None, row_tokens=None):
            sl = li if source_layer is None else source_layer
            addr = None
            x, pre_edit = apply_value_edit(name, x, axes, slot=slot, source_layer=sl, occurrence=occurrence, timing="before", row_tokens=row_tokens)
            if pre_edit:
                details = {**dict(details or {}), "edit_before_hook": copy.deepcopy(pre_edit)}
            if emitter is not None and emitter.active:
                before = emitter.info(x, "pre_intervention")
                y = hook(name, li, x, slot)
                y, post_edit = apply_value_edit(name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence, timing="after", row_tokens=row_tokens)
                if post_edit:
                    details = {**dict(details or {}), "edit_after_hook": copy.deepcopy(post_edit)}
                take = getattr(hook, "take_provenance", None)
                prov = take() if callable(take) else None
                after = emitter.info(y, "post_intervention")
                addr = emitter.emit(
                    name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence, input_parents=input_parents,
                    details=details,
                    intervention={"before": before, "after": after, "changed": before["fingerprint"] != after["fingerprint"],
                                  "applied": (prov or {}).get("applied", []), "hook": name},
                )
            else:
                y = hook(name, li, x, slot)
                y, post_edit = apply_value_edit(name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence, timing="after", row_tokens=row_tokens)
                if post_edit:
                    details = {**dict(details or {}), "edit_after_hook": copy.deepcopy(post_edit)}
                if emitter is not None and stepped:
                    addr = emitter.address(name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence)
            step = make_step(
                name, y, axes, slot=slot, source_layer=sl, occurrence=occurrence, address=addr,
                row_tokens=row_tokens, edit_meta=merge_edit_meta(pre_edit, post_edit), input_parents=input_parents,
            ) if stepped else None
            return y, addr, step

        def linear_input(operation, x, li_i, slot_i, occurrence, axes, row_tokens=None):
            if input_edit is None or not callable(input_edit):
                return x
            info = {
                "operation": str(operation), "slot": int(slot_i), "source_layer": int(li_i),
                "occurrence": int(occurrence), "timing": "before", "axes": tuple(str(a) for a in axes),
                "shape": tuple(int(n) for n in x.shape), "dtype": dtype_name(x),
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

        def conv1d_out(operation, x, li_i, weight_name, bias_name, slot_i, occurrence, *, scale=1.0, row_tokens=None):
            key = wkey(li_i, weight_name)
            y = x @ W[key]
            bkey = wkey(li_i, bias_name)
            bias = W.get(bkey)
            if bias is not None:
                y = y + bias
            if float(scale) != 1.0:
                y = y * float(scale)
            return y

        embed_leaf = None
        a_last = None
        embed_key = self.embed_weight_key()
        pos_key = self.position_weight_key()
        if h0 is None:
            h = W[embed_key][ids]
            if grad_embeds:
                h = h.detach().requires_grad_(True)
                embed_leaf = h
            embed_scale = float(kn.get("embed_scale", 1.0))
            if embed_scale != 1.0:
                h = h * embed_scale
            h, a_last, _st = hooked(
                "embed", -1, h, -1, ["batch", "token", "hidden"], [], 0, source_layer=-1,
                details={"grad_embeds": bool(grad_embeds), "embedding_scale": embed_scale,
                         "token_embedding_key": embed_key, "position_embedding_added_next": True,
                         "position_scheme": GPT2_POSITION_SCHEME},
            )
            if stepped:
                yield _st
            p = W[pos_key][pos_idx].unsqueeze(0).expand(B, T, self.d)
            p, a_pos, _st = op(
                "position_embed", p, ["batch", "token", "hidden"],
                details={"position_table_key": pos_key, "positions": pos_values,
                         "position_scheme": GPT2_POSITION_SCHEME, "table_rows": int(self.P),
                         "lookup": "wpe[position]", "additive": True},
            )
            if stepped:
                yield _st
            h = h + p
            h, a_embed_add, _st = op(
                "embed_add", h, ["batch", "token", "hidden"],
                input_parents=[a_last, a_pos],
                details={"formula": "token_embedding + learned_position_embedding", "position_scheme": GPT2_POSITION_SCHEME},
            )
            if stepped:
                yield _st
            if _drop_state is not None and _drop_state.get("prob", 0.0) > 0.0:
                h = apply_dropout_state(h, "embed_dropout", -1, _drop_state)
                a_embed_add = None
            a_last = a_embed_add
        else:
            h = h0

        S = past_k[0].shape[1] if past_k else 0

        def make_allow(causal_flag: bool) -> torch.Tensor:
            a = torch.ones(B, T, S + T, dtype=torch.bool)
            if S and past_visible is not None:
                a[:, :, :S] &= past_visible[None, None, :]
            if causal_flag:
                a[:, :, S:] &= torch.tril(torch.ones(T, T, dtype=torch.bool))
            if key_visible is not None:
                kv_ = key_visible if key_visible.dim() == 2 else key_visible[None].expand(B, -1)
                a[:, :, S:] &= kv_[:, None, :]
            a[:, :, S:] |= torch.eye(T, dtype=torch.bool)[None]
            return a

        allow = make_allow(bool(kn["causal"]))
        neg_mask = ~allow[:, None]
        if not has_mask_override:
            neg_mask, _a_ms, _st = op(
                "mask_setup", neg_mask, ["batch", "head_broadcast", "query", "key"],
                details={"causal": bool(kn["causal"]), "past_len": int(S),
                         "has_past_visible": past_visible is not None,
                         "has_key_visible": key_visible is not None},
            )
            if stepped:
                yield _st
        scale = kn["attn_scale"] / math.sqrt(dh)
        new_k, new_v = [], []
        rep = 1
        qkv_key = None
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
            if has_mask_override:
                slot_allow = make_allow(slot_causal)
                slot_neg_mask = ~slot_allow[:, None]
                slot_neg_mask, _a_ms, _st = op(
                    "mask_setup", slot_neg_mask, ["batch", "head_broadcast", "query", "key"],
                    slot=slot, source_layer=li, occurrence=occ,
                    details={"causal": bool(slot_causal), "past_len": int(S),
                             "has_past_visible": past_visible is not None,
                             "has_key_visible": key_visible is not None,
                             "policy": slot_mask_policy},
                )
                if stepped:
                    yield _st
            else:
                slot_neg_mask = neg_mask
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
                "resid_pre", li, h, slot, ["batch", "token", "hidden"], [a_last], occ,
                details={"slot": slot, "layer_order_len": len(order), "position_scheme": GPT2_POSITION_SCHEME},
            )
            if stepped:
                yield _st
            a_last = a_rpre
            eps_pre = eps_for("pre", slot, li)
            w1, b1 = lw_norm(li, "ln_1")
            x = self.norm_forward(h, w1, b1, kind="layernorm", eps=eps_pre, enabled=slot_in_norm)
            if slot_in_norm:
                x, a_x, _st = op(
                    "input_norm", x, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                    input_parents=[a_rpre],
                    details={"eps": eps_pre, "kind": "layernorm", "mean_subtraction": True,
                             "gain_key": wkey(li, "ln_1.weight"), "bias_key": wkey(li, "ln_1.bias"),
                             "bias_present": b1 is not None},
                )
                if stepped:
                    yield _st
                a_x_in = a_x
            else:
                a_x_in = a_rpre

            qkv_key = wkey(li, "attn.c_attn.weight")
            qkv_bias_key = wkey(li, "attn.c_attn.bias")
            qkv_w = W[qkv_key]
            qkv_b = W.get(qkv_bias_key)
            x_in_qkv = linear_input("qkv_proj", x, li, slot, occ, ["batch", "token", "hidden"])
            qkv_proj = x_in_qkv @ qkv_w
            if qkv_b is not None:
                qkv_proj = qkv_proj + qkv_b
            qkv_proj, a_qkvp, _st = op(
                "qkv_proj", qkv_proj, ["batch", "token", "fused_qkv"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_x_in],
                details={"fused": True, "weight_key": qkv_key, "bias_key": qkv_bias_key if qkv_b is not None else None,
                         "stored_shape": list(qkv_w.shape), "orientation": "conv1d_in_out",
                         "formula": "Y = X @ c_attn.weight + c_attn.bias",
                         "slice_layout": {"q": [0, self.d], "k": [self.d, 2 * self.d], "v": [2 * self.d, 3 * self.d]},
                         "slice_order": ["q", "k", "v"], "bias_present": qkv_b is not None},
            )
            if stepped:
                yield _st
            # q slice
            q_proj = qkv_proj[..., : self.d]
            q_proj, a_qp, _st = op(
                "q_proj", q_proj, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_qkvp],
                details={"fused_source": "qkv_proj", "fused_weight_key": qkv_key, "slice": "q",
                         "slice_range": [0, self.d], "orientation": "conv1d_in_out", "fused": True,
                         "formula": "q = (X @ c_attn.weight + c_attn.bias)[..., 0:d]"},
            )
            if stepped:
                yield _st
            q = q_proj.view(B, T, H, dh)
            q, a_qs, _st = op(
                "q_reshape", q, ["batch", "token", "head", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_qp],
            )
            if stepped:
                yield _st
            # No RoPE: hook q directly after the reshape (explicit GPT-2 difference).
            q, a_q, _st = hooked("q", li, q, slot, ["batch", "token", "head", "d_head"], [a_qs], occ,
                                 details={"position_encoding": "none_on_q", "position_scheme": GPT2_POSITION_SCHEME})
            if stepped:
                yield _st
            # k slice
            k_proj = qkv_proj[..., self.d: 2 * self.d]
            k_proj, a_kp, _st = op(
                "k_proj", k_proj, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_qkvp],
                details={"fused_source": "qkv_proj", "fused_weight_key": qkv_key, "slice": "k",
                         "slice_range": [self.d, 2 * self.d], "orientation": "conv1d_in_out", "fused": True,
                         "formula": "k = (X @ c_attn.weight + c_attn.bias)[..., d:2d]"},
            )
            if stepped:
                yield _st
            k = k_proj.view(B, T, Hkv, dh)
            k, a_ks, _st = op(
                "k_reshape", k, ["batch", "token", "kv_head", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_kp],
            )
            if stepped:
                yield _st
            k, a_k, _st = hooked("k", li, k, slot, ["batch", "token", "kv_head", "d_head"], [a_ks], occ,
                                 details={"position_encoding": "none_on_k", "position_scheme": GPT2_POSITION_SCHEME})
            if stepped:
                yield _st
            # v slice
            v_proj = qkv_proj[..., 2 * self.d: 3 * self.d]
            v_proj, a_vp, _st = op(
                "v_proj", v_proj, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_qkvp],
                details={"fused_source": "qkv_proj", "fused_weight_key": qkv_key, "slice": "v",
                         "slice_range": [2 * self.d, 3 * self.d], "orientation": "conv1d_in_out", "fused": True,
                         "formula": "v = (X @ c_attn.weight + c_attn.bias)[..., 2d:3d]"},
            )
            if stepped:
                yield _st
            v = v_proj.view(B, T, Hkv, dh)
            v, a_vs, _st = op(
                "v_reshape", v, ["batch", "token", "kv_head", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_vp],
            )
            if stepped:
                yield _st
            v, a_v, _st = hooked("v", li, v, slot, ["batch", "token", "kv_head", "d_head"], [a_vs], occ)
            if stepped:
                yield _st
            new_k.append(k)
            new_v.append(v)
            k, a_wk, _st = op(
                "cache_write_k", k, ["batch", "token", "kv_head", "d_head"], slot=slot, source_layer=li,
                occurrence=occ, input_parents=[a_k], details={"staged": "kv_cache"},
            )
            if stepped:
                yield _st
            v, a_wv, _st = op(
                "cache_write_v", v, ["batch", "token", "kv_head", "d_head"], slot=slot, source_layer=li,
                occurrence=occ, input_parents=[a_v], details={"staged": "kv_cache"},
            )
            if stepped:
                yield _st
            new_k[-1] = k
            new_v[-1] = v
            Kt = k.permute(0, 2, 1, 3)
            Kt, a_kt, _st = op(
                "k_permute", Kt, ["batch", "kv_head", "token", "d_head"], slot=slot, source_layer=li,
                occurrence=occ, input_parents=[a_k],
            )
            if stepped:
                yield _st
            Vt = v.permute(0, 2, 1, 3)
            Vt, a_vt, _st = op(
                "v_permute", Vt, ["batch", "kv_head", "token", "d_head"], slot=slot, source_layer=li,
                occurrence=occ, input_parents=[a_v],
            )
            if stepped:
                yield _st
            if S:
                Kt = torch.cat([past_k[slot][None].expand(B, -1, -1, -1), Kt], 2)
                Kt, a_kt, _st = op(
                    "cache_read_k", Kt, ["batch", "kv_head", "key", "d_head"], slot=slot, source_layer=li,
                    occurrence=occ, input_parents=[a_kt], details={"past_len": int(S)},
                )
                if stepped:
                    yield _st
                Vt = torch.cat([past_v[slot][None].expand(B, -1, -1, -1), Vt], 2)
                Vt, a_vt, _st = op(
                    "cache_read_v", Vt, ["batch", "kv_head", "key", "d_head"], slot=slot, source_layer=li,
                    occurrence=occ, input_parents=[a_vt], details={"past_len": int(S)},
                )
                if stepped:
                    yield _st
            Ke = Kt.repeat_interleave(rep, dim=1)
            Ke, a_ke, _st = op(
                "kv_expand_k", Ke, ["batch", "head", "key", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_kt],
                details={"kv_heads": Hkv, "query_heads": H, "group_size": 1, "shared_kv": False,
                         "note": "ordinary multi-head attention (GPT-2); each query head has its own K head"},
            )
            if stepped:
                yield _st
            Ve = Vt.repeat_interleave(rep, dim=1)
            Ve, a_ve, _st = op(
                "kv_expand_v", Ve, ["batch", "head", "key", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_vt],
                details={"kv_heads": Hkv, "query_heads": H, "group_size": 1, "shared_kv": False,
                         "note": "ordinary multi-head attention (GPT-2); each query head has its own V head"},
            )
            if stepped:
                yield _st
            scores = torch.einsum("bthd,bhsd->bhts", q, Ke) * scale
            scores, a_scores, _st = hooked(
                "scores", li, scores, slot, ["batch", "head", "query", "key"], [a_q, a_ke], occ,
                details={"scale": float(scale)},
            )
            if stepped:
                yield _st
            scores = scores.masked_fill(slot_neg_mask, float("-inf"))
            scores, a_masked, _st = op(
                "mask_apply", scores, ["batch", "head", "query", "key"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_scores],
            )
            if stepped:
                yield _st
            pattern = torch.nan_to_num(torch.softmax(scores, -1), nan=0.0)
            pattern, a_soft, _st = op(
                "softmax", pattern, ["batch", "head", "query", "key"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_masked],
            )
            if stepped:
                yield _st
            pattern, a_pattern, _st = hooked(
                "pattern", li, pattern, slot, ["batch", "head", "query", "key"], [a_soft], occ,
            )
            if stepped:
                yield _st
            z = torch.einsum("bhts,bhsd->bthd", pattern, Ve)
            z, a_vm, _st = op(
                "value_mix", z, ["batch", "token", "head", "d_head"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_pattern, a_ve],
            )
            if stepped:
                yield _st
            z, a_z, _st = hooked(
                "z", li, z, slot, ["batch", "token", "head", "d_head"], [a_vm], occ,
            )
            if stepped:
                yield _st
            o_in = linear_input("o_proj", z.reshape(B, T, H * dh), li, slot, occ, ["batch", "token", "hidden"])
            o_key = wkey(li, "attn.c_proj.weight")
            o_bkey = wkey(li, "attn.c_proj.bias")
            attn_proj = o_in @ W[o_key]
            if o_bkey in W:
                attn_proj = attn_proj + W[o_bkey]
            attn_proj, a_op, _st = op(
                "o_proj", attn_proj, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_z],
                details={"weight_key": o_key, "bias_key": o_bkey if o_bkey in W else None,
                         "orientation": "conv1d_in_out", "formula": "attn_out = z.reshape @ c_proj.weight + c_proj.bias"},
            )
            if stepped:
                yield _st
            attn_out, a_attn, _st = hooked(
                "attn_out", li, attn_proj, slot, ["batch", "token", "hidden"], [a_op], occ,
            )
            if stepped:
                yield _st
            attn_eff = apply_dropout_state(attn_out, "attn_resid_dropout", li, _drop_state)
            if slot_attn_scale == 1.0:
                h = h + attn_eff
            else:
                h = h + attn_eff * slot_attn_scale
            h, a_add, _st = op(
                "attn_add", h, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_rpre, a_attn],
                details=(None if slot_attn_scale == 1.0 else {"attn_scale": float(slot_attn_scale)}),
            )
            if stepped:
                yield _st
            h, a_mid, _st = hooked(
                "resid_mid", li, h, slot, ["batch", "token", "hidden"], [a_add], occ,
            )
            if stepped:
                yield _st
            eps_mid = eps_for("mid", slot, li)
            w2, b2 = lw_norm(li, "ln_2")
            x2 = self.norm_forward(h, w2, b2, kind="layernorm", eps=eps_mid, enabled=slot_post_norm)
            if slot_post_norm:
                x2, a_x2, _st = op(
                    "post_attention_norm", x2, ["batch", "token", "hidden"], slot=slot, source_layer=li,
                    occurrence=occ, input_parents=[a_mid],
                    details={"eps": eps_mid, "kind": "layernorm", "mean_subtraction": True,
                             "gain_key": wkey(li, "ln_2.weight"), "bias_key": wkey(li, "ln_2.bias"),
                             "bias_present": b2 is not None},
                )
                if stepped:
                    yield _st
                a_x2_in = a_x2
            else:
                a_x2_in = a_mid
            # GPT-2 plain MLP: c_fc -> GELU -> c_proj (no gate projection/product).
            up_key = wkey(li, "mlp.c_fc.weight")
            up_bkey = wkey(li, "mlp.c_fc.bias")
            up_in = linear_input("up_proj", x2, li, slot, occ, ["batch", "token", "hidden"])
            up = up_in @ W[up_key]
            if up_bkey in W:
                up = up + W[up_bkey]
            up, a_up, _st = op(
                "up_proj", up, ["batch", "token", "ff"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_x2_in],
                details={"weight_key": up_key, "bias_key": up_bkey if up_bkey in W else None,
                         "orientation": "conv1d_in_out", "formula": "plain: X @ c_fc.weight + c_fc.bias",
                         "gate_present": False},
            )
            if stepped:
                yield _st
            gate_act = slot_act_fn(up)
            gate_act, a_gact, _st = op(
                "gate_activation", gate_act, ["batch", "token", "ff"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_up],
                details={"activation": str(slot_act_name), "formula": "plain",
                         "input_source": "up_proj", "gate_present": False,
                         "note": "GPT-2 plain MLP: activation(c_fc(x)); no gate product"},
            )
            if stepped:
                yield _st
            act = gate_act
            act, a_prod, _st = op(
                "mlp_product", act, ["batch", "token", "ff"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_gact],
                details={"formula": "plain", "gate_present": False,
                         "note": "identity product: activation(up_proj); no gate factor"},
            )
            if stepped:
                yield _st
            act, a_act, _st = hooked(
                "act", li, act, slot, ["batch", "token", "ff"], [a_prod], occ,
            )
            if stepped:
                yield _st
            down_key = wkey(li, "mlp.c_proj.weight")
            down_bkey = wkey(li, "mlp.c_proj.bias")
            down_in = linear_input("down_proj", act, li, slot, occ, ["batch", "token", "ff"])
            mlp_proj = down_in @ W[down_key]
            if down_bkey in W:
                mlp_proj = mlp_proj + W[down_bkey]
            mlp_proj, a_down, _st = op(
                "down_proj", mlp_proj, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_act],
                details={"weight_key": down_key, "bias_key": down_bkey if down_bkey in W else None,
                         "orientation": "conv1d_in_out", "formula": "mlp_out = act @ c_proj.weight + c_proj.bias"},
            )
            if stepped:
                yield _st
            mlp_out, a_mlp, _st = hooked(
                "mlp_out", li, mlp_proj, slot, ["batch", "token", "hidden"], [a_down], occ,
            )
            if stepped:
                yield _st
            mlp_eff = apply_dropout_state(mlp_out, "mlp_resid_dropout", li, _drop_state)
            if slot_mlp_scale == 1.0:
                h = h + mlp_eff
            else:
                h = h + mlp_eff * slot_mlp_scale
            h, a_madd, _st = op(
                "mlp_add", h, ["batch", "token", "hidden"], slot=slot, source_layer=li, occurrence=occ,
                input_parents=[a_mid, a_mlp],
                details=(None if slot_mlp_scale == 1.0 else {"mlp_scale": float(slot_mlp_scale)}),
            )
            if stepped:
                yield _st
            h, a_post, _st = hooked(
                "resid_post", li, h, slot, ["batch", "token", "hidden"], [a_madd], occ,
            )
            if stepped:
                yield _st
            a_last = a_post

        eps_final = eps_for("final", -1, -1)
        wf = W[self.final_norm_weight_key()]
        bf = W.get(self.final_norm_bias_key())
        hf = self.norm_forward(h, wf, bf, kind="layernorm", eps=eps_final, enabled=kn["final_norm"])
        if kn["final_norm"]:
            hf, a_fn, _st = op(
                "final_norm", hf, ["batch", "token", "hidden"], input_parents=[a_last],
                details={"eps": eps_final, "kind": "layernorm", "mean_subtraction": True,
                         "gain_key": self.final_norm_weight_key(),
                         "bias_key": self.final_norm_bias_key() if bf is not None else None,
                         "bias_present": bf is not None},
            )
            if stepped:
                yield _st
            a_hf_in = a_fn
        else:
            a_hf_in = a_last
        hf, a_final, _st = hooked(
            "final", -1, hf, -1, ["batch", "token", "hidden"], [a_hf_in], 0,
            source_layer=-1, details={"final_norm": bool(kn["final_norm"]), "kind": "layernorm"},
        )
        if stepped:
            yield _st
        Ukey = self.unembed_weight_key(W)
        U = W[Ukey]

        def logits_input(operation, x, row_tokens=None):
            axes = ["batch", "token", "hidden"] if x.dim() >= 3 else ["batch", "hidden"]
            return linear_input(operation, x, -1, -1, 0, axes, row_tokens=row_tokens)

        def logits_out(operation, x, row_tokens=None):
            x_in = logits_input(operation, x, row_tokens=row_tokens)
            return (x_in @ U.T) * kn["unembed_scale"]

        out = None
        if logits == "last":
            out = logits_out("logits", hf[:, -1], row_tokens=[T - 1])
            out, _, _st = op(
                "logits", out, ["batch", "vocab"], input_parents=[a_final], row_tokens=[T - 1],
                details={"mode": "last", "unembed_scale": float(kn["unembed_scale"]), "tied": Ukey == self.embed_weight_key(),
                         "unembedding_key": Ukey, "bias_present": False,
                         "formula": "logits = hf @ wte.weight.T * unembed_scale"},
            )
            if stepped:
                yield _st
        elif logits == "all":
            out = logits_out("logits", hf)
            out, _, _st = op(
                "logits", out, ["batch", "token", "vocab"], input_parents=[a_final],
                details={"mode": "all", "unembed_scale": float(kn["unembed_scale"]), "tied": Ukey == self.embed_weight_key(),
                         "unembedding_key": Ukey, "bias_present": False,
                         "formula": "logits = hf @ wte.weight.T * unembed_scale"},
            )
            if stepped:
                yield _st
        return ForwardOut(out, h, hf, new_k, new_v, embed_leaf)

    # ---- introspection / contract -------------------------------------------
    def architecture(self) -> dict:
        d, H, Hkv, dh, ff, L, V = self.d, self.H, self.Hkv, self.dh, self.ff, self.L, self.V
        # GPT-2: c_attn [d,3d] + c_proj [d,d] + c_fc [d,ff] + c_proj [ff,d] + 4 LayerNorm gain+bias
        attn = d * (3 * d) + 3 * d + d * d + d
        mlp = d * ff + ff + ff * d + d
        norms = 4 * d
        per_layer = attn + mlp + norms
        embed = V * d
        pos = self.P * d
        return dict(
            name=self.name, family=self.family, adapter_id=self.adapter_id,
            d_model=d, n_heads=H, n_kv_heads=Hkv, d_head=dh, d_ff=ff, n_layers=L, vocab=V,
            tied_embeddings=True,
            norm_kind="layernorm", norm_placement="pre",
            position_scheme=GPT2_POSITION_SCHEME,
            position_table_rows=self.P, position_table_key=self.position_weight_key(),
            supports_rope=False, supports_gate=False,
            rope_disabled_reason=GPT2_ROPE_REASON,
            gate_disabled_reason=GPT2_GATE_REASON,
            activation=str(self.cfg.get("hidden_act") or "gelu_new"),
            activation_function=str(self.cfg.get("activation_function") or "gelu_new"),
            mlp_formula="plain",
            fused_qkv=True,
            qkv_layout=self.cfg.get("qkv_layout"),
            dropout_policy="eval_disabled",
            configured_dropout={"resid_pdrop": self.cfg.get("resid_pdrop"), "embd_pdrop": self.cfg.get("embd_pdrop"), "attn_pdrop": self.cfg.get("attn_pdrop")},
            params=dict(
                embedding=embed, position_embedding=pos, attention_per_layer=attn, mlp_per_layer=mlp,
                norms_per_layer=norms, per_layer=per_layer, all_layers=per_layer * L,
                final_norm=2 * d, total=self.param_count(),
            ),
            flops_per_token=2 * (per_layer * L + V * d),
            kv_bytes_per_token_fp32=2 * L * Hkv * dh * 4,
            kv_bytes_per_token_if_mha=2 * L * H * dh * 4,
            max_position_embeddings=self.P,
            rope_theta=None,
            hidden_act=str(self.cfg.get("hidden_act") or "gelu_new"),
            norm_type="layernorm",
            context_limit=self.P,
            sample_tensor=(f"{self._layer_base(0)}attn.c_attn.weight" if f"{self._layer_base(0)}attn.c_attn.weight" in self.W else next(iter(self.W), None)),
        )

    def interface_contract(self) -> dict[str, Any]:
        base = {
            "configuration": {
                "family": self.family,
                "adapter_id": self.adapter_id,
                "model_type": "gpt2",
                "context": self.P,
                "position_scheme": GPT2_POSITION_SCHEME,
                "norm_kind": "layernorm",
                "activation": self.cfg.get("hidden_act"),
                "supported_config_subset": list(SUPPORTED_CONFIG_SUBSET),
                "unsupported_flags": dict(UNSUPPORTED_FLAGS),
                "dropout_policy": "eval_disabled",
            },
            "shapes": {"d_model": self.d, "heads": self.H, "kv_heads": self.Hkv, "head_dim": self.dh,
                       "layers": self.L, "ff": self.ff, "vocab": self.V,
                       "position_table_rows": self.P, "fused_qkv": True,
                       "qkv_layout": self.cfg.get("qkv_layout")},
            "weights": {"tensor_count": len(self.W), "params": self.param_count(),
                        "tied_embeddings": True, "compute_dtype": "float32",
                        "originals_preserved_in_memory": True,
                        "orientation": "conv1d_in_out", "prefix": self.prefix,
                        "fused_qkv": True, "fused_slice_aliases": self.fused_slice_aliases()},
            "graph_operations": {
                "hookable": True, "layer_plan": self.graph_plan(),
                "operations": ["embed", "position_embed", "embed_add", "attn_norm", "qkv_proj",
                               "q_proj", "k_proj", "v_proj", "scores", "pattern", "value_mix",
                               "o_proj", "mlp_norm", "up_proj", "gate_activation", "mlp_product",
                               "down_proj", "final_norm", "logits"],
                "differences": [
                    "learned position lookup (position_embed) replaces position_setup/rope_q/rope_k",
                    "fused qkv_proj emits q_proj/k_proj/v_proj slice operations",
                    "LayerNorm mean subtraction and bias in norm events",
                    "plain GELU MLP without gate_proj",
                ],
            },
            "cache": {"kind": "ordinary_multi_head_kv", "layers": self.L, "kv_heads": self.Hkv,
                      "head_dim": self.dh, "bytes_per_token_fp32": 2 * self.L * self.Hkv * self.dh * 4,
                      "context_limit": self.P},
            "edits": {"workspace_scoped": True, "weight_edits": True,
                      "knob_overrides": list(self.default_knobs),
                      "interventions": True,
                      "fused_slice_edits": True,
                      "fused_slice_syntax": "<tensor>[q|k|v]"},
            "gradients": {"autograd": True, "trainable": sorted(self.W)},
            "modality": {"supported": ["text"], "detail": "text-only causal decoder"},
            "stop_policy": {"eos_token_ids": [int(x) for x in (self.cfg.get("eos_token_ids") or [])],
                            "session_stop_flag": True, "stop_strings": True,
                            "max_positions": self.P},
            "position_encoding": {
                "supported": True, "scheme": GPT2_POSITION_SCHEME,
                "table_key": self.position_weight_key(), "table_rows": self.P,
                "lookup": "wte[token_id] + wpe[position]",
                "rope": {"supported": False, "reason": "learned_absolute_positions", "detail": GPT2_ROPE_REASON},
            },
            "unsupported_controls": {
                "rope": {"supported": False, "reason": "learned_absolute_positions", "detail": GPT2_ROPE_REASON,
                         "controls": ["rope_theta", "rope_scale", "use_rope", "rope_policy"]},
                "gate": {"supported": False, "reason": "plain_mlp_no_gate", "detail": GPT2_GATE_REASON,
                         "controls": ["gate_proj", "gated_formula", "gate_anchor"]},
            },
        }
        return base
