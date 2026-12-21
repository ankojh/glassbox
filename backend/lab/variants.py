"""Ticket 34 · explicit rotary decoder variants and long-context policies.

Three local, offline profiles are supported and selected by ``model_type`` in
``config.json`` (never by a filename):

* ``llama``   -- Llama-like, bias-free projections, optional tied head, full
                 RoPE causal attention, linear position scaling, SmolLM ChatML
                 or plain continuation tokenizer template;
* ``qwen2``   -- Qwen2-style biased q/k/v projections (o/gate/up/down bias-free),
                 optional grouped-query attention, tied or untied LM head,
                 optional sliding window only below ``max_window_layers``,
                 linear position scaling and Qwen2 ChatML template;
* ``mistral`` -- Mistral-style bias-free projections, optional local sliding
                 window on every layer, linear position scaling and Mistral
                 instruct template.

Unknown semantics-changing fields are rejected with a field-level diagnostic.
The actual mask/RoPE/norm math stays in :class:`lab.model.Model`; this module
only validates local checkpoint metadata and shapes before load.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

from . import moe as MOEMOD
from . import registry as R

VARIANT_SCHEMA = "glassbox.v2.rotary-variants"
VARIANT_VERSION = 1
PROFILES = ("llama", "qwen2", "mistral")

_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "llama": {
        "profile": "llama_like",
        "family": "llama",
        "adapter_id": "llama-like-local",
        "architecture": "LlamaForCausalLM",
        "tie_default": True,
        "rope_theta_default": 10000.0,
        "biases": {
            "q_proj": False, "k_proj": False, "v_proj": False, "o_proj": False,
            "gate_proj": False, "up_proj": False, "down_proj": False,
        },
        "supports_sliding_window": False,
        "local_mask_default": "global",
        "tokenizer_template": "smollm_chat",
        "tokenizer_templates": ["smollm_chat", "plain_continuation"],
        "description": "Llama-like full-attention rotary decoder",
    },
    "qwen2": {
        "profile": "qwen2_biased",
        "family": "qwen2",
        "adapter_id": "qwen2-local",
        "architecture": "Qwen2ForCausalLM",
        "tie_default": False,
        "rope_theta_default": 1000000.0,
        "biases": {
            "q_proj": True, "k_proj": True, "v_proj": True, "o_proj": False,
            "gate_proj": False, "up_proj": False, "down_proj": False,
        },
        "supports_sliding_window": True,
        "local_mask_default": "qwen2_use_sliding_window_below_max_window_layers",
        "tokenizer_template": "qwen2_chat",
        "tokenizer_templates": ["qwen2_chat", "plain_continuation"],
        "description": "Qwen2-style biased q/k/v, RMSNorm, gated SiLU MLP, GQA and optional windowed layers",
    },
    "mistral": {
        "profile": "mistral_sliding_window",
        "family": "mistral",
        "adapter_id": "mistral-local",
        "architecture": "MistralForCausalLM",
        "tie_default": False,
        "rope_theta_default": 10000.0,
        "biases": {
            "q_proj": False, "k_proj": False, "v_proj": False, "o_proj": False,
            "gate_proj": False, "up_proj": False, "down_proj": False,
        },
        "supports_sliding_window": True,
        "local_mask_default": "sliding_window_all_layers",
        "tokenizer_template": "mistral_instruct",
        "tokenizer_templates": ["mistral_instruct", "plain_continuation"],
        "description": "Mistral-style sliding-window rotary decoder (all layers local when sliding_window is set)",
    },
}

_ALLOWED_KEYS = {
    "_name_or_path", "model_type", "architectures", "vocab_size", "hidden_size",
    "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "max_position_embeddings", "hidden_act",
    "rms_norm_eps", "rope_theta", "rope_scaling", "rope_interleaved",
    "partial_rotary_factor", "rotary_pct", "partial_rotary_dim", "rotary_dim",
    "attention_bias", "mlp_bias", "tie_word_embeddings", "attention_dropout",
    "sliding_window", "use_sliding_window", "max_window_layers",
    "bos_token_id", "eos_token_id", "pad_token_id", "pretraining_tp",
    "num_local_experts", "num_experts", "is_llama_config", "initializer_range",
    "torch_dtype", "transformers_version", "transformers.js_config",
    "use_cache", "output_attentions", "output_hidden_states", "return_dict",
    "use_return_dict", "layer_norm_epsilon", "norm_type", "normalization",
    "model_revision", "name_or_path", "quantization_config", "glassbox_moe",
}
_UNSUPPORTED_KNOWN = {
    "rope_interleaved": "interleaved RoPE adjacency pairs are not implemented; Model uses rotate_half split halves",
    "partial_rotary_factor": "partial rotary embeddings are not implemented; all head dimensions rotate",
    "rotary_pct": "partial rotary embeddings are not implemented; all head dimensions rotate",
    "partial_rotary_dim": "partial rotary embeddings are not implemented; all head dimensions rotate",
    "rotary_dim": "partial rotary embeddings are not implemented; all head dimensions rotate",
    "num_local_experts": "mixture-of-experts checkpoints are not supported by the rotary decoder profiles",
    "num_experts": "mixture-of-experts checkpoints are not supported by the rotary decoder profiles",
    "quantization_config": "quantized checkpoints are not supported; weights must be local F32/F16/BF16 safetensors",
}

_ACTIVATIONS = ("silu", "gelu", "relu", "sigmoid", "tanh", "identity")


def _profile_spec(profile: str) -> dict[str, Any]:
    if profile not in _PROFILE_SPECS:
        raise ValueError(f"unknown rotary variant profile {profile!r}")
    return _PROFILE_SPECS[profile]


def _finite_positive(val: Any) -> bool:
    return (not isinstance(val, bool) and isinstance(val, (int, float))
            and math.isfinite(float(val)) and float(val) > 0)


def _safe_int(val: Any, minimum: int = 1) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        return None
    return int(val)


def _special_ids(cfg: Mapping[str, Any], reasons: list[dict[str, Any]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        raw = cfg.get(key)
        vals: list[int] = []
        if raw is None:
            out[key.split("_")[0]] = vals
            continue
        items = raw if isinstance(raw, list) else [raw]
        ok = True
        for item in items:
            v = _safe_int(item, 0)
            if v is None:
                ok = False
                break
            vals.append(v)
        if not ok:
            reasons.append({
                "code": "invalid_config",
                "message": f"{key} must be a non-negative integer or list of them",
                "detail": {"field": key, "value": raw},
            })
            out[key.split("_")[0]] = []
        else:
            out[key.split("_")[0]] = vals
    return out


def _parse_rope_scaling(cfg: Mapping[str, Any], reasons: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, float]:
    raw = cfg.get("rope_scaling")
    if raw in (None, False, {}):
        return None, 1.0
    if not isinstance(raw, Mapping):
        reasons.append({
            "code": "unsupported_rope_scaling",
            "message": "rope_scaling must be null or a linear scaling object {'type'|'rope_type':'linear','factor':f}",
            "detail": {"field": "rope_scaling", "requested": copy.deepcopy(raw), "supported": ["linear"]},
        })
        return None, 1.0
    allowed = {"type", "rope_type", "factor"}
    for k in sorted(raw.keys()):
        if str(k) not in allowed:
            reasons.append({
                "code": "unsupported_config",
                "message": f"rope_scaling.{k} is not supported by the rotary variants adapter",
                "detail": {"field": f"rope_scaling.{k}", "value": copy.deepcopy(raw.get(k))},
            })
    kind = raw.get("rope_type", raw.get("type"))
    if not isinstance(kind, str) or kind.strip().lower() != "linear":
        reasons.append({
            "code": "unsupported_rope_scaling",
            "message": (
                f"rope_scaling type {kind!r} is not supported; only linear position scaling "
                "(positions divided by factor) is implemented"
            ),
            "detail": {
                "field": "rope_scaling", "requested": copy.deepcopy(raw), "type": kind,
                "supported": ["linear"],
            },
        })
        return None, 1.0
    factor = raw.get("factor")
    if not _finite_positive(factor):
        reasons.append({
            "code": "invalid_config",
            "message": "rope_scaling.factor must be a finite positive number",
            "detail": {"field": "rope_scaling.factor", "value": factor},
        })
        return None, 1.0
    return {"type": "linear", "rope_type": "linear", "factor": float(factor)}, float(factor)


def _parse_layer_windows(profile: str, cfg: Mapping[str, Any], L: int,
                         reasons: list[dict[str, Any]]) -> tuple[list[int | None], dict[str, Any]]:
    spec = _profile_spec(profile)
    sliding = cfg.get("sliding_window")
    use_sw = cfg.get("use_sliding_window")
    max_wl = cfg.get("max_window_layers")
    if sliding is not None:
        if isinstance(sliding, bool) or not isinstance(sliding, int) or sliding < 1:
            reasons.append({
                "code": "invalid_config", "message": "sliding_window must be null or a positive integer",
                "detail": {"field": "sliding_window", "value": sliding},
            })
            sliding = None
        if sliding is not None and sliding > 1_048_576:
            reasons.append({
                "code": "context_unsupported", "message": "sliding_window exceeds the local context limit",
                "detail": {"field": "sliding_window", "value": sliding, "limit": 1_048_576},
            })
            sliding = None
    if use_sw is not None and not isinstance(use_sw, bool):
        reasons.append({
            "code": "invalid_config", "message": "use_sliding_window must be a boolean",
            "detail": {"field": "use_sliding_window", "value": use_sw},
        })
        use_sw = None
    if max_wl is not None:
        if isinstance(max_wl, bool) or not isinstance(max_wl, int) or max_wl < 0:
            reasons.append({
                "code": "invalid_config", "message": "max_window_layers must be a non-negative integer",
                "detail": {"field": "max_window_layers", "value": max_wl},
            })
            max_wl = None
        elif max_wl > L:
            reasons.append({
                "code": "invalid_config", "message": f"max_window_layers {max_wl} cannot exceed num_hidden_layers {L}",
                "detail": {"field": "max_window_layers", "value": max_wl, "num_hidden_layers": L},
            })
            max_wl = None

    if profile == "llama":
        if sliding is not None:
            reasons.append({
                "code": "unsupported_config",
                "message": "Llama-like profile is full attention; sliding_window is only supported by Qwen2/Mistral profiles",
                "detail": {"field": "sliding_window", "value": sliding},
            })
        if use_sw is True:
            reasons.append({
                "code": "unsupported_config",
                "message": "use_sliding_window=true is not supported by the Llama-like full-attention profile",
                "detail": {"field": "use_sliding_window", "value": True},
            })
        if max_wl is not None:
            reasons.append({
                "code": "unsupported_config",
                "message": "max_window_layers is not applicable to the Llama-like full-attention profile",
                "detail": {"field": "max_window_layers", "value": max_wl},
            })
        return [None] * L, {
            "kind": "global", "sliding_window": None, "use_sliding_window": False,
            "max_window_layers": None, "local_layers": [], "global_layers": list(range(L)),
            "local_mask_rule": "none: full causal attention on every layer",
        }

    if profile == "qwen2":
        if use_sw is True:
            if sliding is None:
                reasons.append({
                    "code": "invalid_config",
                    "message": "use_sliding_window=true requires a positive sliding_window",
                    "detail": {"field": "sliding_window", "value": None, "use_sliding_window": True},
                })
                return [None] * L, {
                    "kind": "global", "sliding_window": None, "use_sliding_window": True,
                    "max_window_layers": max_wl, "local_layers": [], "global_layers": list(range(L)),
                    "local_mask_rule": "invalid sliding window configuration",
                }
            max_windows = L if max_wl is None else int(max_wl)
            windows = [int(sliding) if i < max_windows else None for i in range(L)]
        else:
            max_windows = 0
            windows = [None] * L
        local_layers = [i for i, w in enumerate(windows) if w is not None]
        global_layers = [i for i, w in enumerate(windows) if w is None]
        kind = "global" if not local_layers else ("local_all" if not global_layers else "mixed")
        return windows, {
            "kind": kind,
            "configured_sliding_window": sliding,
            "sliding_window": int(sliding) if (use_sw and sliding is not None) else None,
            "use_sliding_window": bool(use_sw),
            "max_window_layers": max_wl, "effective_max_window_layers": max_windows if use_sw else 0,
            "local_layers": local_layers, "global_layers": global_layers,
            "local_mask_rule": (
                f"layers < {max_windows} attend only to key_pos >= query_pos - {int(sliding) - 1} and key_pos <= query_pos; "
                "layers >= max_window_layers are global"
                if use_sw and sliding is not None
                else "full causal attention: use_sliding_window is not enabled"
            ),
        }

    # mistral
    if max_wl is not None:
        reasons.append({
            "code": "unsupported_config",
            "message": "max_window_layers is not a Mistral-style field; use Qwen2 profile for per-layer window layers",
            "detail": {"field": "max_window_layers", "value": max_wl},
        })
    enabled = use_sw is not False and sliding is not None
    if use_sw is True and sliding is None:
        reasons.append({
            "code": "invalid_config",
            "message": "use_sliding_window=true requires a positive sliding_window",
            "detail": {"field": "sliding_window", "value": None, "use_sliding_window": True},
        })
        enabled = False
    if sliding is not None and (use_sw is None or use_sw is True) and enabled:
        windows = [int(sliding)] * L
        local_layers = list(range(L))
        global_layers: list[int] = []
        kind = "local_all"
        rule = f"all layers attend only to key_pos >= query_pos - {int(sliding) - 1} and key_pos <= query_pos ({int(sliding)} keys including self)"
    else:
        windows = [None] * L
        local_layers = []
        global_layers = list(range(L))
        kind = "global"
        rule = "full causal attention: sliding_window is null or disabled"
    return windows, {
        "kind": kind, "sliding_window": int(sliding) if enabled else None,
        "configured_sliding_window": sliding,
        "use_sliding_window": bool(enabled),
        "max_window_layers": None, "local_layers": local_layers, "global_layers": global_layers,
        "local_mask_rule": rule,
    }


def parse_variant_config(cfg: Mapping[str, Any], profile: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate one explicit rotary profile config with field-level diagnostics."""
    spec = _profile_spec(profile)
    reasons: list[dict[str, Any]] = []
    if not isinstance(cfg, Mapping):
        reasons.append({"code": "invalid_config", "message": "config.json must contain a JSON object", "detail": {}})
        return None, reasons
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or model_type.strip().lower() != profile:
        reasons.append({
            "code": "unsupported_family",
            "message": f"model_type {model_type!r} is not supported by the {spec['profile']} adapter (expected {profile!r})",
            "detail": {"field": "model_type", "value": model_type, "expected": profile, "adapter_id": spec["adapter_id"]},
        })
    # Unknown semantic keys are rejected, never silently ignored.
    for key in sorted(cfg.keys(), key=lambda x: str(x)):
        k = str(key)
        if k not in _ALLOWED_KEYS:
            reasons.append({
                "code": "unsupported_config",
                "message": f"config field {k!r} is not supported by the {spec['profile']} profile",
                "detail": {"field": k, "value": copy.deepcopy(cfg.get(key))},
            })
        elif k in _UNSUPPORTED_KNOWN:
            val = cfg.get(key)
            if val not in (None, False, 0, 1.0, 1):
                reasons.append({
                    "code": "unsupported_config",
                    "message": f"config field {k!r} is not supported: {_UNSUPPORTED_KNOWN[k]}",
                    "detail": {"field": k, "value": copy.deepcopy(val)},
                })
            elif k == "rope_interleaved" and val is True:
                reasons.append({
                    "code": "unsupported_config",
                    "message": f"config field 'rope_interleaved' is not supported: {_UNSUPPORTED_KNOWN[k]}",
                    "detail": {"field": k, "value": True},
                })
        elif k == "quantization_config":
            if cfg.get(key) is not None:
                reasons.append({
                    "code": "unsupported_config",
                    "message": f"config field {k!r} is not supported: {_UNSUPPORTED_KNOWN[k]}",
                    "detail": {"field": k, "value": copy.deepcopy(cfg.get(key))},
                })

    if spec.get("architecture"):
        archs = cfg.get("architectures")
        if archs is not None:
            if (not isinstance(archs, list) or not all(isinstance(a, str) for a in archs)
                    or any(a != spec["architecture"] for a in archs)):
                reasons.append({
                    "code": "unsupported_family",
                    "message": f"architectures {archs!r} are not supported by the {spec['profile']} profile (expected [{spec['architecture']!r}])",
                    "detail": {"field": "architectures", "value": archs, "expected": spec["architecture"]},
                })
    if cfg.get("is_llama_config") is not None:
        if profile == "llama":
            if cfg.get("is_llama_config") is not True:
                reasons.append({
                    "code": "invalid_config", "message": "is_llama_config must be true for the Llama-like profile when present",
                    "detail": {"field": "is_llama_config", "value": cfg.get("is_llama_config")},
                })
        elif cfg.get("is_llama_config") is True:
            reasons.append({
                "code": "unsupported_family", "message": "is_llama_config=true conflicts with this non-Llama profile",
                "detail": {"field": "is_llama_config", "value": True},
            })

    def req_int(field: str, minimum: int = 1) -> int | None:
        val = _safe_int(cfg.get(field), minimum)
        if val is None:
            reasons.append({
                "code": "invalid_config", "message": f"config field {field!r} must be an integer >= {minimum}",
                "detail": {"field": field, "value": cfg.get(field)},
            })
        return val

    d = req_int("hidden_size")
    H = req_int("num_attention_heads")
    L = req_int("num_hidden_layers")
    ff = req_int("intermediate_size")
    V = req_int("vocab_size")
    P = req_int("max_position_embeddings")
    n_kv_raw = cfg.get("num_key_value_heads")
    Hkv = H if n_kv_raw is None else req_int("num_key_value_heads")
    if d is not None and H is not None and d % H:
        reasons.append({
            "code": "invalid_config", "message": "hidden_size must be divisible by num_attention_heads",
            "detail": {"field": "num_attention_heads", "hidden_size": d, "num_attention_heads": H},
        })
    if H is not None and Hkv is not None:
        if Hkv > H or H % Hkv:
            reasons.append({
                "code": "invalid_config", "message": "num_key_value_heads must divide num_attention_heads",
                "detail": {"field": "num_key_value_heads", "num_attention_heads": H, "num_key_value_heads": Hkv},
            })
    if cfg.get("head_dim") is not None:
        hd = _safe_int(cfg.get("head_dim"), 1)
        if hd is None or (d is not None and H is not None and hd != d // H):
            reasons.append({
                "code": "unsupported_config",
                "message": "explicit head_dim is only supported when it equals hidden_size / num_attention_heads",
                "detail": {"field": "head_dim", "value": cfg.get("head_dim"), "derived": (d // H if d and H else None)},
            })
    if P is not None and P > 1_048_576:
        reasons.append({
            "code": "context_unsupported", "message": "max_position_embeddings exceeds the local context limit",
            "detail": {"field": "max_position_embeddings", "value": P, "limit": 1_048_576},
        })

    act_raw = cfg.get("hidden_act", "silu")
    if not isinstance(act_raw, str) or act_raw.strip().lower() not in _ACTIVATIONS:
        reasons.append({
            "code": "unsupported_activation",
            "message": f"hidden_act {act_raw!r} is not supported by the rotary profiles",
            "detail": {"field": "hidden_act", "value": act_raw, "supported": list(_ACTIVATIONS)},
        })
        act = "silu"
    else:
        act = act_raw.strip().lower()

    eps_raw = cfg.get("rms_norm_eps", 1e-5)
    if not _finite_positive(eps_raw):
        reasons.append({
            "code": "invalid_config", "message": "rms_norm_eps must be a finite positive number",
            "detail": {"field": "rms_norm_eps", "value": eps_raw},
        })
        eps = 1e-5
    else:
        eps = float(eps_raw)

    theta_raw = cfg.get("rope_theta")
    if theta_raw is None:
        theta = float(spec["rope_theta_default"])
    elif not _finite_positive(theta_raw):
        reasons.append({
            "code": "invalid_config", "message": "rope_theta must be a finite positive number",
            "detail": {"field": "rope_theta", "value": theta_raw},
        })
        theta = float(spec["rope_theta_default"])
    else:
        theta = float(theta_raw)
    rope_scaling, rope_scale = _parse_rope_scaling(cfg, reasons)

    # Projection biases: profile fixes semantics; explicit conflicting flags are rejected.
    biases = dict(spec["biases"])
    att_b = cfg.get("attention_bias")
    if att_b is not None and not isinstance(att_b, bool):
        reasons.append({
            "code": "invalid_config", "message": "attention_bias must be a boolean",
            "detail": {"field": "attention_bias", "value": att_b},
        })
    elif profile == "qwen2":
        if att_b is False:
            reasons.append({
                "code": "unsupported_config",
                "message": "Qwen2-style biased projection requires q/k/v projection biases; attention_bias=false is unsupported",
                "detail": {"field": "attention_bias", "value": False, "profile": spec["profile"]},
            })
    elif att_b is True:
        reasons.append({
            "code": "unsupported_config",
            "message": f"{spec['profile']} profile has bias-free projections; attention_bias=true is unsupported (use the Qwen2 profile for q/k/v biases)",
            "detail": {"field": "attention_bias", "value": True, "profile": spec["profile"]},
        })
    mlp_b = cfg.get("mlp_bias")
    if mlp_b is not None and not isinstance(mlp_b, bool):
        reasons.append({
            "code": "invalid_config", "message": "mlp_bias must be a boolean",
            "detail": {"field": "mlp_bias", "value": mlp_b},
        })
    elif mlp_b is True:
        reasons.append({
            "code": "unsupported_config",
            "message": "all supported rotary profiles have bias-free MLP projections; mlp_bias=true is unsupported",
            "detail": {"field": "mlp_bias", "value": True},
        })

    tied_raw = cfg.get("tie_word_embeddings", spec["tie_default"])
    if not isinstance(tied_raw, bool):
        reasons.append({
            "code": "invalid_config", "message": "tie_word_embeddings must be a boolean",
            "detail": {"field": "tie_word_embeddings", "value": tied_raw},
        })
        tied = bool(spec["tie_default"])
        tie_source = "profile_default_after_invalid"
    else:
        tied = bool(tied_raw)
        tie_source = "config" if "tie_word_embeddings" in cfg else "profile_default"
    tie_policy = "tied" if tied else "untied"

    dropout = {}
    for key in ("attention_dropout",):
        raw = cfg.get(key, 0.0)
        if not (not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(float(raw)) and 0.0 <= float(raw) <= 1.0):
            reasons.append({
                "code": "invalid_config", "message": f"{key} must be a finite probability in [0, 1]",
                "detail": {"field": key, "value": raw},
            })
            raw = 0.0
        dropout[key] = float(raw)
    if cfg.get("pretraining_tp") not in (None, 1):
        reasons.append({
            "code": "unsupported_config", "message": "pretraining_tp other than 1 is not supported",
            "detail": {"field": "pretraining_tp", "value": cfg.get("pretraining_tp")},
        })
    special_ids = _special_ids(cfg, reasons)

    layer_windows: list[int | None] = [None] * (int(L) if L else 0)
    window_policy: dict[str, Any] = {
        "kind": "unavailable", "local_layers": [], "global_layers": [],
        "local_mask_rule": "config geometry invalid",
    }
    if L is not None:
        layer_windows, window_policy = _parse_layer_windows(profile, cfg, int(L), reasons)

    if any(r.get("code") in ("invalid_config", "unsupported_family", "context_unsupported") for r in reasons) and (
        None in (d, H, Hkv, L, ff, V, P)
    ):
        return None, reasons
    if None in (d, H, Hkv, L, ff, V, P):
        return None, reasons

    tokenizer_templates = list(spec["tokenizer_templates"])
    if profile == "mistral":
        # A ChatML tokenizer installed in a local Mistral-compatible fixture can
        # still be bound to the Qwen2 ChatML renderer; reported explicitly.
        tokenizer_templates.append("qwen2_chat")
    moe_cfg: dict[str, Any] | None = None
    if cfg.get("glassbox_moe") is not None:
        moe_cfg, moe_errors = MOEMOD.validate_moe_config(
            cfg.get("glassbox_moe"), hidden_size=int(d), num_layers=int(L),
        )
        for err in moe_errors:
            fld = str(err.get("field") or "glassbox_moe")
            reasons.append({
                "code": str(err.get("code") or "invalid_config"),
                "message": str(err.get("message") or "invalid glassbox_moe config"),
                "detail": {"field": fld, **(copy.deepcopy(err.get("detail") or {}))},
            })
        if moe_errors:
            return None, reasons
    variant = {
        "schema": VARIANT_SCHEMA, "version": VARIANT_VERSION,
        "profile": spec["profile"], "model_type": profile,
        "description": spec["description"],
        "biases": biases,
        "bias_keys": {
            "q_proj": True if biases["q_proj"] else False,
            "k_proj": True if biases["k_proj"] else False,
            "v_proj": True if biases["v_proj"] else False,
            "o_proj": False, "gate_proj": False, "up_proj": False, "down_proj": False,
        },
        "bias_policy": (
            "biased_qkv_projections" if profile == "qwen2" else "bias_free_projections"
        ),
        "tie_word_embeddings": tied,
        "tie_policy": tie_policy,
        "tie_source": tie_source,
        "local_mask": window_policy,
        "layer_windows": list(layer_windows),
        "moe": copy.deepcopy(moe_cfg),
        "position_scaling": {
            "scheme": "rope", "rope_theta": theta,
            "rope_scaling": copy.deepcopy(rope_scaling),
            "rope_scale": rope_scale,
            "convention": "rotate_half_split_halves",
            "rule": "positions are absolute; angle = (position / rope_scale) * theta^(-2i/d_head)",
            "effective_context_limit": (
                int(math.floor(P * rope_scale)) if P is not None else None
            ),
            "trained_max_position_embeddings": P,
        },
        "tokenizer_template": {
            "preferred": spec["tokenizer_template"],
            "supported": tokenizer_templates,
            "selection": "derived from installed byte-level-BPE added/special tokens; see tokenizer.template_kind",
        },
        "norm_kind": "rmsnorm",
        "activation": act,
        "dropout_policy": "eval_disabled",
        "gqa": {"query_heads": H, "kv_heads": Hkv, "group_size": H // Hkv if Hkv else None},
        "positions": "absolute integers preserved across chunked prefill and cache eviction; RoPE angles are not wrapped",
        "reject_unknown": True,
    }
    summary = {
        "model_type": profile,
        "architectures": cfg.get("architectures") or [spec["architecture"]],
        "profile": profile,
        "variant_profile": spec["profile"],
        "description": spec["description"],
        "hidden_size": int(d),
        "num_attention_heads": int(H),
        "num_key_value_heads": int(Hkv),
        "num_hidden_layers": int(L),
        "intermediate_size": int(ff),
        "vocab_size": int(V),
        "max_position_embeddings": int(P),
        "hidden_act": act,
        "rms_norm_eps": eps,
        "rope_theta": theta,
        "rope_scaling": copy.deepcopy(rope_scaling),
        "rope_scale": rope_scale,
        "position_scheme": "rope",
        "tie_word_embeddings": tied,
        "tie_policy": tie_policy,
        "tie_source": tie_source,
        "projection_biases": biases,
        "attention_bias": any(biases[k] for k in ("q_proj", "k_proj", "v_proj", "o_proj")),
        "mlp_bias": False,
        "attention_dropout": dropout["attention_dropout"],
        "dropout_policy": "eval_disabled",
        "sliding_window": window_policy.get("configured_sliding_window", cfg.get("sliding_window")),
        "use_sliding_window": window_policy.get("use_sliding_window", False),
        "max_window_layers": window_policy.get("max_window_layers"),
        "layer_windows": list(layer_windows),
        "window_policy": window_policy,
        "moe": copy.deepcopy(moe_cfg),
        "glassbox_moe": copy.deepcopy(moe_cfg),
        "variant": variant,
        "tokenizer_template": copy.deepcopy(variant["tokenizer_template"]),
        "special_token_ids": special_ids,
        "eos_token_ids": special_ids.get("eos", []),
        "supported_config_subset": [
            f"model_type={profile}", f"architectures__contains={spec['architecture']}",
            "hidden_size", "num_attention_heads", "num_key_value_heads (GQA)",
            "num_hidden_layers", "intermediate_size", "vocab_size",
            "max_position_embeddings", f"hidden_act in {list(_ACTIVATIONS)}",
            "rms_norm_eps", "rope_theta", "rope_scaling=null|linear(factor)",
            "projection biases: " + json.dumps(biases, sort_keys=True),
            f"tie_word_embeddings boolean (profile default {spec['tie_default']})",
            "bos/eos/pad_token_id", "sliding_window/use_sliding_window/max_window_layers (profile rules)",
            "attention_dropout (eval mode; recorded only)",
            "glassbox_moe (builder sparse expert block: router + expert MLPs, optional shared expert)",
            "tokenizer templates: " + ", ".join(tokenizer_templates),
        ],
        "unsupported_flags": {
            "rope_interleaved": "rotate_half split-halves convention only",
            "partial_rotary_factor / rotary_pct / partial_rotary_dim / rotary_dim": "full-head rotation only",
            "non-linear rope_scaling types": "only linear factor is applied as positions / factor",
            "attention_bias=true (non-Qwen2)": "use Qwen2 profile for q/k/v biases",
            "mlp_bias=true": "all rotary profiles are bias-free MLP",
            "external mixture-of-experts configs (num_local_experts/num_experts)": "not supported; only explicit builder glassbox_moe block is supported",
            "quantized checkpoints": "not supported",
            "unknown config fields": "rejected with field-level diagnostics",
        },
        "context_policy": {
            "position_scheme": "rope", "absolute_positions_preserved": True,
            "local_mask_rule": window_policy.get("local_mask_rule"),
            "window_includes_self": True,
            "window_size_is_key_count": True,
            "effective_context_limit": variant["position_scaling"]["effective_context_limit"],
        },
    }
    return summary, reasons


def _tokenizer_template_kind(profile: str, special_contents: set[str],
                             reasons: list[dict[str, Any]]) -> str | None:
    has_chatml = "<|im_start|>" in special_contents and "<|im_end|>" in special_contents
    partial_chatml = ("<|im_start|>" in special_contents) != ("<|im_end|>" in special_contents)
    has_mistral = "<s>" in special_contents and "</s>" in special_contents
    partial_mistral = ("<s>" in special_contents) != ("</s>" in special_contents)
    if partial_chatml:
        missing = "<|im_end|>" if "<|im_start|>" in special_contents else "<|im_start|>"
        reasons.append({
            "code": "unsupported_tokenizer_template",
            "message": f"tokenizer has only one ChatML delimiter (missing {missing}); both <|im_start|> and <|im_end|> are required",
            "detail": {"field": "tokenizer.json:added_tokens", "profile": profile, "missing": missing},
        })
        return None
    if partial_mistral:
        missing = "</s>" if "<s>" in special_contents else "<s>"
        reasons.append({
            "code": "unsupported_tokenizer_template",
            "message": f"tokenizer has only one Mistral delimiter (missing {missing}); both <s> and </s> are required",
            "detail": {"field": "tokenizer.json:added_tokens", "profile": profile, "missing": missing},
        })
        return None
    if profile == "llama":
        return "smollm_chat" if has_chatml else "plain_continuation"
    if profile == "qwen2":
        return "qwen2_chat" if has_chatml else "plain_continuation"
    # mistral
    if has_mistral:
        return "mistral_instruct"
    if has_chatml:
        return "qwen2_chat"
    return "plain_continuation"


def _expected_variant_shapes(cfg: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    d = int(cfg["hidden_size"])
    H = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    dh = d // H
    L = int(cfg["num_hidden_layers"])
    ff = int(cfg["intermediate_size"])
    V = int(cfg["vocab_size"])
    tied = bool(cfg.get("tie_word_embeddings", True))
    biases = cfg.get("projection_biases") or {}
    moe = cfg.get("moe") if isinstance(cfg.get("moe"), Mapping) else None
    if moe is None and isinstance(cfg.get("glassbox_moe"), Mapping):
        moe = cfg.get("glassbox_moe")
    moe_layers = set(int(x) for x in moe.get("layers", [])) if isinstance(moe, Mapping) else set()
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (V, d),
        "model.norm.weight": (d,),
    }
    if not tied:
        shapes["lm_head.weight"] = (V, d)
    for i in range(L):
        p = f"model.layers.{i}."
        shapes[p + "input_layernorm.weight"] = (d,)
        shapes[p + "post_attention_layernorm.weight"] = (d,)
        for name, proj, out_dim, in_dim in (
            ("self_attn.q_proj", "q_proj", H * dh, d),
            ("self_attn.k_proj", "k_proj", Hkv * dh, d),
            ("self_attn.v_proj", "v_proj", Hkv * dh, d),
            ("self_attn.o_proj", "o_proj", H * dh, d),
        ):
            shapes[p + name + ".weight"] = (out_dim, in_dim)
            if biases.get(proj):
                shapes[p + name + ".bias"] = (out_dim,)
        if isinstance(moe, Mapping) and i in moe_layers:
            shapes.update(MOEMOD.moe_tensor_shapes(moe, i, d))
        else:
            for name, proj, out_dim, in_dim in (
                ("mlp.gate_proj", "gate_proj", ff, d),
                ("mlp.up_proj", "up_proj", ff, d),
                ("mlp.down_proj", "down_proj", d, ff),
            ):
                shapes[p + name + ".weight"] = (out_dim, in_dim)
                if biases.get(proj):
                    shapes[p + name + ".bias"] = (out_dim,)
    return shapes


class RotaryVariantsAdapter(R.SmolLMAdapter):
    """AdapterContract implementation for the three explicit rotary profiles."""

    def __init__(self, profile: str):
        spec = _profile_spec(profile)
        self.profile = profile
        self.adapter_id = spec["adapter_id"]
        self.family = spec["family"]
        self.model_types = (profile,)
        self.architectures = (spec["architecture"],)

    def _validate_config(self, raw_cfg: bytes, limits: Mapping[str, int]):
        reasons: list[dict[str, Any]] = []
        try:
            cfg = R._parse_safe_json(raw_cfg.decode("utf-8"))
        except Exception as exc:
            R._record_failure(reasons, "invalid_config", f"config.json is not valid finite JSON: {type(exc).__name__}")
            return None, reasons
        if not isinstance(cfg, dict):
            R._record_failure(reasons, "invalid_config", "config.json must contain a JSON object")
            return None, reasons
        return parse_variant_config(cfg, self.profile)

    def _validate_tokenizer(self, raw_tok: bytes, cfg_summary: Mapping[str, Any] | None,
                            limits: Mapping[str, int]):
        summary, reasons = R.SmolLMAdapter()._validate_tokenizer(raw_tok, cfg_summary, limits)
        if summary is None:
            return summary, reasons
        try:
            raw = R._parse_safe_json(raw_tok.decode("utf-8"))
            added = raw.get("added_tokens") if isinstance(raw, dict) else []
            contents = {str(t.get("content")) for t in (added or []) if isinstance(t, Mapping)}
        except Exception:
            contents = set()
        kind = _tokenizer_template_kind(self.profile, contents, reasons)
        if kind is not None:
            summary["template_kind"] = kind
            summary["template_profile"] = self.profile
            if isinstance(cfg_summary, dict):
                tmap = cfg_summary.get("tokenizer_template")
                if not isinstance(tmap, dict):
                    tmap = {}
                tmap = dict(tmap)
                tmap["selected"] = kind
                tmap["installed_delimiters"] = sorted(contents & {"<|im_start|>", "<|im_end|>", "<s>", "</s>", "<|endoftext|>"})
                cfg_summary["tokenizer_template"] = tmap
            # Keep EOS consistent with the selected template when config omitted it.
            if kind == "mistral_instruct" and not (cfg_summary or {}).get("eos_token_ids"):
                eos_id = summary.get("eos_id")
                if eos_id is not None:
                    summary["eos_id"] = int(eos_id)
        return summary, reasons

    def _expected_shapes(self, cfg: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
        return _expected_variant_shapes(cfg)

    def _capabilities(self, cfg: Mapping[str, Any], tok: Mapping[str, Any], *, compatible: bool) -> dict[str, Any]:
        spec = _profile_spec(self.profile)
        if not isinstance(cfg, Mapping):
            cfg = {}
        caps = R._capabilities(cfg, tok, compatible=compatible)
        variant = copy.deepcopy(cfg.get("variant") or {})
        biases = cfg.get("projection_biases") or spec["biases"]
        windows = list(cfg.get("layer_windows") or [None] * int(cfg.get("num_hidden_layers", 0) or 0))
        local_layers = [i for i, w in enumerate(windows) if w is not None]
        global_layers = [i for i, w in enumerate(windows) if w is None]
        template_kind = tok.get("template_kind") if isinstance(tok, Mapping) else None
        caps["configuration"] = {
            "supported": bool(cfg),
            "detail": f"local validated {spec['profile']} JSON config (offline; no remote config or executable hooks)",
            "profile": self.profile,
            "variant_profile": spec["profile"],
            "adapter_id": self.adapter_id,
            "fields": list(cfg.get("supported_config_subset") or []),
            "supported_config_subset": list(cfg.get("supported_config_subset") or []),
            "unsupported_flags": copy.deepcopy(cfg.get("unsupported_flags") or {}),
            "projection_biases": copy.deepcopy(biases),
            "bias_policy": variant.get("bias_policy") or ("biased_qkv_projections" if self.profile == "qwen2" else "bias_free_projections"),
            "tie_policy": cfg.get("tie_policy"),
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "local_mask": copy.deepcopy(cfg.get("window_policy") or {}),
            "layer_windows": windows,
            "position_scaling": copy.deepcopy(variant.get("position_scaling") or {
                "scheme": "rope", "rope_theta": cfg.get("rope_theta"),
                "rope_scaling": copy.deepcopy(cfg.get("rope_scaling")),
                "rope_scale": cfg.get("rope_scale", 1.0),
            }),
            "tokenizer_template": {
                **(copy.deepcopy(cfg.get("tokenizer_template") or {})),
                "selected": template_kind,
            },
            "norm_kind": "rmsnorm",
            "activation": cfg.get("hidden_act"),
            "position_scheme": "rope",
            "variant": variant,
        }
        caps["shapes"] = {
            "supported": bool(cfg),
            "detail": (
                f"derived {spec['profile']} weight shapes checked against safetensors headers; "
                + ("q/k/v projections have stored biases (o/gate/up/down bias-free); " if self.profile == "qwen2" else "all projections bias-free; ")
                + f"GQA {cfg.get('num_attention_heads')}Q/{cfg.get('num_key_value_heads')}KV"
            ),
            "hidden_size": cfg.get("hidden_size"), "intermediate_size": cfg.get("intermediate_size"),
            "layers": cfg.get("num_hidden_layers"), "heads": cfg.get("num_attention_heads"),
            "kv_heads": cfg.get("num_key_value_heads"), "vocab_size": cfg.get("vocab_size"),
            "context": cfg.get("max_position_embeddings"),
            "projection_biases": copy.deepcopy(biases),
            "head_dim": (int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])) if cfg else None,
        }
        caps["weights"] = {
            "supported": bool(cfg),
            "detail": (
                "local safetensors or indexed shards only; originals are read-only; "
                + f"{cfg.get('tie_policy', 'tied')} LM head; "
                + ("q/k/v biases required, o/gate/up/down bias-free" if self.profile == "qwen2" else "bias-free projections")
            ),
            "format": "safetensors",
            "tied_embeddings": bool(cfg.get("tie_word_embeddings", False)),
            "tie_policy": cfg.get("tie_policy"),
            "allowed_dtypes": list(R._DTYPE_SIZES.keys()),
            "projection_biases": copy.deepcopy(biases),
            "orientation": "linear_out_in",
        }
        caps["graph_operations"] = {
            "supported": bool(cfg),
            "detail": (
                "hookable rotary decoder graph: token embed -> pre-RMSNorm -> q/k/v projections"
                + (" with q/k/v stored biases" if self.profile == "qwen2" else " (bias-free)")
                + " -> RoPE (rotate_half, absolute positions) -> grouped/ordinary causal attention with per-layer local/global mask -> o_proj -> pre-RMSNorm -> gated SwiGLU MLP -> final RMSNorm -> "
                + (f"{cfg.get('tie_policy')} LM head"
                   )
            ),
            "hookable": True,
            "layer_plan": None,
        }
        caps["cache"] = {
            "supported": bool(cfg),
            "detail": (
                "authoritative grouped-query KV cache in Python; absolute positions retained; "
                "per-layer local windows mask old keys and bounded cache eviction removes oldest absolute positions"
            ),
            "kind": "grouped_query_kv",
            "local_layers": local_layers, "global_layers": global_layers,
            "layer_windows": windows,
        }
        caps["tokenizer"] = {
            "supported": bool(tok),
            "detail": (
                f"local byte-level BPE tokenizer.json; template {template_kind or 'plain_continuation'} "
                f"selected for {spec['profile']} from installed delimiters"
            ),
            "vocab_size": tok.get("effective_vocab_size") if tok else None,
            "special_tokens": tok.get("special_tokens") if tok else None,
            "merges": tok.get("merges") if tok else None,
            "template_kind": template_kind,
            "template": copy.deepcopy(tok.get("template")) if tok else None,
        }
        caps["position_encoding"] = {
            "supported": bool(cfg),
            "scheme": "rope",
            "detail": (
                "scheme rope: absolute positions scaled by rope_scale then rotated with rope_theta; "
                "rotate_half split-halves non-interleaved convention; local layers mask keys outside the sliding window"
            ),
            "rope_theta": cfg.get("rope_theta"),
            "rope_scale": cfg.get("rope_scale", 1.0),
            "rope_scaling": copy.deepcopy(cfg.get("rope_scaling")),
            "sliding_window": cfg.get("sliding_window") if (cfg.get("window_policy") or {}).get("kind") != "global" else None,
            "layer_windows": windows,
            "local_layers": local_layers, "global_layers": global_layers,
            "local_mask_rule": (cfg.get("window_policy") or {}).get("local_mask_rule"),
            "absolute_positions_preserved": True,
        }
        caps["long_context"] = {
            "supported": bool(cfg),
            "detail": "context ruler, editable per-layer windows, chunked prefill and bounded cache eviction with absolute positions",
            "layer_windows": windows,
            "local_layers": local_layers, "global_layers": global_layers,
            "sliding_window_rule": "window W = W keys including the query: key_pos in [query_pos - (W-1), query_pos]",
            "cache_eviction": "oldest absolute positions evicted when bounded cache_window is set",
            "position_scaling": copy.deepcopy(variant.get("position_scaling") or {}),
            "tokenizer_template": template_kind,
        }
        caps["rope"] = {
            "supported": True,
            "reason": None,
            "detail": "RoPE enabled on q and k with configured theta, linear position scaling factor and per-layer local/global masks",
            "controls_enabled": ["rope_theta", "rope_scale", "use_rope", "layer_windows"],
        }
        caps["gate"] = {
            "supported": True,
            "reason": None,
            "detail": "gated SwiGLU MLP: gate_proj -> activation -> product with up_proj -> down_proj",
            "controls_enabled": ["gate_proj", "gated_formula", "activation"],
        }
        caps["debugger"] = {
            "supported": bool(cfg),
            "detail": "equivalent debugger event boundaries for rotary decoders with local/global window mask events",
            "differences": [
                "Qwen2 q/k/v projections emit stored bias terms in projection specs and matmul inspection" if self.profile == "qwen2" else "bias-free projection terms",
                "local layers emit per-layer mask_setup details with layer_window and local_sliding_window rule",
                "absolute position values are passed to RoPE unchanged; linear scaling divides positions by rope_scale",
            ],
        }
        caps["moe"] = {
            "supported": True,
            "enabled": bool(cfg.get("moe")),
            "detail": (
                "explicit builder sparse mixture-of-experts block replaces the dense MLP in selected layers; "
                "router logits, deterministic top-k, optional renormalization, capacity/overflow policy and optional shared branch are implemented in Python"
                if cfg.get("moe") else
                "no glassbox_moe block in this checkpoint; dense MLP path is preserved and external MoE configs remain rejected"
            ),
            "config": copy.deepcopy(cfg.get("moe")),
            "supported_overflow_policies": list(MOEMOD.MOE_OVERFLOW_POLICIES),
            "external_moe_fields": "num_local_experts/num_experts are rejected",
        }
        if not compatible:
            for key in ("position_encoding", "long_context", "debugger", "rope", "gate", "moe"):
                if key in caps:
                    caps[key]["compatible_with_checkpoint"] = False
        return caps

    def load(self, path: Path, *, inspection: Mapping[str, Any] | None = None,
             cancel_event: Any = None) -> tuple[Any, Any, dict[str, Any]]:
        model, tok, public = super().load(path, inspection=inspection, cancel_event=cancel_event)
        kind = (public.get("tokenizer") or {}).get("template_kind")
        if kind:
            tok.apply_template_profile(str(kind))
        return model, tok, public


def adapter_for_model_type(model_type: str | None) -> RotaryVariantsAdapter | None:
    key = str(model_type or "").strip().lower()
    if key in PROFILES:
        return RotaryVariantsAdapter(key)
    return None
