"""Ticket 37 · tiny bidirectional encoders, encoder-decoders and cross-attention.

All authoritative math lives here in Python/PyTorch:

* ``encoder``          -- a bidirectional source stack with a masked-token head.
* ``encoder_decoder``  -- a bidirectional source encoder feeding a causal target
  decoder whose layers contain separate causal self-attention and rectangular
  cross-attention (decoder queries -> encoder memory keys/values).

The two architectures keep distinct source/target token spaces (embeddings and
output heads), masks, position axes, shifted targets and cache objects.  The
web workbench only renders these Python results bound to model/state revisions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import moe as MOEMOD
from . import registry as R
from .model import apply_dropout_state
from .events import EventEmitter, dtype_name, tensor_metrics
from .runner import ForwardContinuation, ForwardStep

CROSS_SCHEMA = "glassbox.v2.cross"
CROSS_VERSION = 1
CROSS_CONFIG_KEY = "glassbox_cross"
CROSS_CONFIG_VERSION = 1
CROSS_ARCH_MODES = ("decoder", "encoder", "encoder_decoder")
CROSS_MODEL_TYPES = {
    "glassbox_encoder": "encoder",
    "glassbox_encoder_decoder": "encoder_decoder",
}
CROSS_ARCHITECTURES = {
    "encoder": "GlassboxEncoder",
    "encoder_decoder": "GlassboxEncoderDecoder",
}
CROSS_MAX_TOKENS = 256
CROSS_MAX_TARGET_TOKENS = 128
CROSS_MAX_GEN_TOKENS = 8
CROSS_MAX_PAD = 32
CROSS_TOL = 1e-4

CROSS_CONFIG_KEYS = {
    "version", "arch_mode", "encoder_layers", "decoder_layers",
    "source_vocab_size", "target_vocab_size",
    "source_max_position_embeddings", "target_max_position_embeddings",
    "source_embedding", "source_output_head", "target_embedding", "target_output_head",
    "tie_source_embeddings", "tie_target_embeddings", "shifted_targets",
    "mask_token_id", "source_attention", "target_attention",
    "cross_attention_layers", "decoupled_caches",
}
CROSS_ALLOWED_CONFIG_KEYS = {
    "_name_or_path", "model_type", "architectures", "vocab_size", "hidden_size",
    "intermediate_size", "num_hidden_layers", "decoder_num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings",
    "hidden_act", "rms_norm_eps", "rope_theta", "rope_scaling", "attention_bias",
    "mlp_bias", "tie_word_embeddings", "attention_dropout", "norm_type", "norm_placement",
    "position_scheme", "eos_token_id", "bos_token_id", "pad_token_id", "torch_dtype",
    "use_cache", "pretraining_tp", "initializer_range", "tokenizer_template",
    "glassbox_family", CROSS_CONFIG_KEY,
}
_ACTIVATIONS = {
    "silu": F.silu, "gelu": F.gelu, "relu": F.relu, "sigmoid": torch.sigmoid,
    "tanh": torch.tanh, "identity": lambda x: x,
}
_ALLOWED_ACTIVATIONS = tuple(_ACTIVATIONS.keys())


class CrossError(Exception):
    """Structured encoder/encoder-decoder validation or workbench failure."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> CrossError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return CrossError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _record(reasons: list[dict[str, Any]], code: str, message: str, **detail: Any) -> None:
    reasons.append({"code": str(code), "message": str(message), "detail": detail})


def _public(info: Mapping[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in info.items() if not str(k).startswith("_")}


def _json_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _tensor_digest(t: torch.Tensor | None) -> str | None:
    if t is None:
        return None
    x = t.detach().to("cpu", torch.float32).contiguous()
    h = hashlib.sha256()
    h.update(json.dumps(list(x.shape)).encode("utf-8"))
    h.update(x.numpy().tobytes())
    return "sha256:" + h.hexdigest()[:24]


def _config_special_ids(cfg: Mapping[str, Any], reasons: list[dict[str, Any]]) -> dict[str, list[int]]:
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
            if not _is_int(item) or int(item) < 0:
                ok = False
                break
            vals.append(int(item))
        if not ok:
            _record(reasons, "invalid_config", f"{key} must be a non-negative integer or list of them",
                    field=key, value=raw)
            out[key.split("_")[0]] = []
        else:
            out[key.split("_")[0]] = vals
    return out


def parse_cross_config(cfg: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Strictly validate a ``glassbox_encoder`` / ``glassbox_encoder_decoder`` config."""
    reasons: list[dict[str, Any]] = []
    if not isinstance(cfg, Mapping):
        _record(reasons, "invalid_config", "config.json must contain a JSON object")
        return None, reasons
    for key in sorted(str(k) for k in cfg.keys()):
        if key not in CROSS_ALLOWED_CONFIG_KEYS:
            _record(reasons, "unsupported_config", f"unsupported cross-model config field {key!r}",
                    field=key, allowed=sorted(CROSS_ALLOWED_CONFIG_KEYS))
    mtype = str(cfg.get("model_type") or "").strip().lower()
    if mtype not in CROSS_MODEL_TYPES:
        _record(reasons, "unsupported_family",
                f"model_type {cfg.get('model_type')!r} is not a glassbox cross model type",
                model_type=cfg.get("model_type"), supported=list(CROSS_MODEL_TYPES))
        return {"config": {"model_type": cfg.get("model_type")}}, reasons
    arch_mode = CROSS_MODEL_TYPES[mtype]
    expected_arch = CROSS_ARCHITECTURES[arch_mode]
    archs = cfg.get("architectures")
    if archs is not None and (not isinstance(archs, list) or expected_arch not in archs):
        _record(reasons, "unsupported_family", f"architectures must include {expected_arch!r}",
                architectures=archs, expected=expected_arch)

    def pos_int(key: str, minimum: int = 1) -> int | None:
        v = cfg.get(key)
        if not _is_int(v) or int(v) < minimum:
            _record(reasons, "invalid_config", f"config field {key!r} must be an integer >= {minimum}",
                    field=key, value=v)
            return None
        return int(v)

    d = pos_int("hidden_size")
    H = pos_int("num_attention_heads")
    Hkv = cfg.get("num_key_value_heads", H)
    if not _is_int(Hkv) or int(Hkv) < 1:
        _record(reasons, "invalid_config", "num_key_value_heads must be a positive integer",
                field="num_key_value_heads", value=Hkv)
        Hkv = None
    else:
        Hkv = int(Hkv)
    Le = pos_int("num_hidden_layers")
    Ld_cfg = cfg.get("decoder_num_hidden_layers", 0)
    if not _is_int(Ld_cfg) or int(Ld_cfg) < 0:
        _record(reasons, "invalid_config", "decoder_num_hidden_layers must be a non-negative integer",
                field="decoder_num_hidden_layers", value=Ld_cfg)
        Ld_cfg = 0
    Ld = int(Ld_cfg)
    ff = pos_int("intermediate_size")
    V = pos_int("vocab_size")
    P = pos_int("max_position_embeddings")
    if d is not None and H is not None:
        if H > 512 or d % H != 0:
            _record(reasons, "invalid_config", "hidden_size must be divisible by num_attention_heads",
                    hidden_size=d, num_attention_heads=H)
        dh = d // H if d % H == 0 else None
    else:
        dh = None
    if dh is not None and dh % 2 != 0:
        _record(reasons, "invalid_rotary_width", "rotary head dimension must be even", head_dim=dh)
    if H is not None and Hkv is not None:
        if Hkv > H or H % Hkv != 0:
            _record(reasons, "invalid_config", "num_attention_heads must be divisible by num_key_value_heads",
                    num_attention_heads=H, num_key_value_heads=Hkv)
    if "head_dim" in cfg and dh is not None and cfg.get("head_dim") != dh:
        _record(reasons, "invalid_config", "head_dim must equal hidden_size / num_attention_heads",
                value=cfg.get("head_dim"), derived=dh)
    act = cfg.get("hidden_act", "silu")
    if not isinstance(act, str) or act not in _ALLOWED_ACTIVATIONS:
        _record(reasons, "unsupported_activation", f"hidden_act {act!r} is not supported",
                value=act, supported=list(_ALLOWED_ACTIVATIONS))
    norm_type = cfg.get("norm_type", "rmsnorm")
    if norm_type != "rmsnorm":
        _record(reasons, "unsupported_config", "cross models support rmsnorm only", norm_type=norm_type)
    norm_placement = cfg.get("norm_placement", "pre")
    if norm_placement != "pre":
        _record(reasons, "unsupported_config", "cross models support pre-norm placement only",
                norm_placement=norm_placement)
    eps = cfg.get("rms_norm_eps", 1e-5)
    if not _finite(eps) or float(eps) <= 0 or float(eps) > 1:
        _record(reasons, "invalid_config", "rms_norm_eps must be a finite number in (0, 1]", value=eps)
        eps = 1e-5
    theta = cfg.get("rope_theta", 10000.0)
    if not _finite(theta) or float(theta) <= 0:
        _record(reasons, "invalid_config", "rope_theta must be a finite positive number", value=theta)
        theta = 10000.0
    rope_scaling = copy.deepcopy(cfg.get("rope_scaling")) if isinstance(cfg.get("rope_scaling"), Mapping) else None
    rope_scale = 1.0
    if rope_scaling is not None:
        rt = str(rope_scaling.get("type", rope_scaling.get("rope_type", ""))).lower()
        fac = rope_scaling.get("factor", 1.0)
        if rt != "linear" or not _finite(fac) or float(fac) <= 0:
            _record(reasons, "unsupported_config", "rope_scaling must be linear with a positive factor",
                    value=cfg.get("rope_scaling"))
            rope_scaling = None
        else:
            rope_scale = float(fac)
    if cfg.get("attention_bias") not in (None, True, False):
        _record(reasons, "invalid_config", "attention_bias must be a boolean", value=cfg.get("attention_bias"))
    att_b = bool(cfg.get("attention_bias", False))
    if cfg.get("mlp_bias") not in (None, False):
        _record(reasons, "unsupported_config", "cross models are bias-free in the MLP", value=cfg.get("mlp_bias"))
    tied = cfg.get("tie_word_embeddings", True)
    if not isinstance(tied, bool):
        _record(reasons, "invalid_config", "tie_word_embeddings must be a boolean", value=tied)
        tied = True
    if cfg.get("sliding_window") not in (None, 0):
        _record(reasons, "unsupported_config", "cross models use full bidirectional/rectangular attention; "
                "sliding_window is not supported", value=cfg.get("sliding_window"))
    if cfg.get("use_cache") not in (None, True):
        _record(reasons, "unsupported_config", "use_cache must be true or omitted", value=cfg.get("use_cache"))

    special_ids = _config_special_ids(cfg, reasons)
    for key in ("eos_token_ids",):
        for tid in special_ids.get("eos", []):
            if not _is_int(tid) or tid < 0 or tid >= int(V or 0):
                _record(reasons, "invalid_special_id", f"config eos_token_id {tid} is outside vocab_size {V}",
                        id=tid, vocab_size=V)

    raw_cross = cfg.get(CROSS_CONFIG_KEY)
    cross: dict[str, Any] | None = None
    if not isinstance(raw_cross, Mapping):
        _record(reasons, "invalid_config", f"{CROSS_CONFIG_KEY} must be a JSON object")
    else:
        for key in sorted(str(k) for k in raw_cross.keys()):
            if key not in CROSS_CONFIG_KEYS:
                _record(reasons, "unsupported_config",
                        f"unsupported {CROSS_CONFIG_KEY} field {key!r}", field=f"{CROSS_CONFIG_KEY}.{key}",
                        allowed=sorted(CROSS_CONFIG_KEYS))
        ver = raw_cross.get("version", CROSS_CONFIG_VERSION)
        if not _is_int(ver) or int(ver) != CROSS_CONFIG_VERSION:
            _record(reasons, "unsupported_config", f"{CROSS_CONFIG_KEY}.version must be {CROSS_CONFIG_VERSION}",
                    field=f"{CROSS_CONFIG_KEY}.version", value=ver)
        mode = raw_cross.get("arch_mode")
        if mode != arch_mode:
            _record(reasons, "invalid_config",
                    f"{CROSS_CONFIG_KEY}.arch_mode must match model_type ({arch_mode})",
                    field=f"{CROSS_CONFIG_KEY}.arch_mode", value=mode, expected=arch_mode)
            mode = arch_mode
        enc_layers = raw_cross.get("encoder_layers")
        if not _is_int(enc_layers) or enc_layers != Le:
            _record(reasons, "invalid_config",
                    f"{CROSS_CONFIG_KEY}.encoder_layers must equal num_hidden_layers ({Le})",
                    field=f"{CROSS_CONFIG_KEY}.encoder_layers", value=enc_layers, expected=Le)
        dec_layers = raw_cross.get("decoder_layers")
        if not _is_int(dec_layers) or dec_layers != Ld:
            _record(reasons, "invalid_config",
                    f"{CROSS_CONFIG_KEY}.decoder_layers must equal decoder_num_hidden_layers ({Ld})",
                    field=f"{CROSS_CONFIG_KEY}.decoder_layers", value=dec_layers, expected=Ld)
        if (arch_mode == "encoder") != (Ld == 0):
            _record(reasons, "invalid_config",
                    "decoder_num_hidden_layers must be 0 for encoder-only and >=1 for encoder_decoder",
                    decoder_layers=Ld, arch_mode=arch_mode)
        sv = raw_cross.get("source_vocab_size")
        if not _is_int(sv) or int(sv) < 1 or (V is not None and int(sv) > V):
            _record(reasons, "invalid_config", "source_vocab_size must be in [1, vocab_size]",
                    field=f"{CROSS_CONFIG_KEY}.source_vocab_size", value=sv, vocab_size=V)
            sv = None
        else:
            sv = int(sv)
        tv = raw_cross.get("target_vocab_size")
        if arch_mode == "encoder_decoder":
            if not _is_int(tv) or int(tv) < 1 or (V is not None and int(tv) > V):
                _record(reasons, "invalid_config", "target_vocab_size must be in [1, vocab_size]",
                        field=f"{CROSS_CONFIG_KEY}.target_vocab_size", value=tv, vocab_size=V)
                tv = None
            else:
                tv = int(tv)
        else:
            if not _is_int(tv) or int(tv) != 0:
                _record(reasons, "invalid_config", "target_vocab_size must be 0 for encoder-only",
                        field=f"{CROSS_CONFIG_KEY}.target_vocab_size", value=tv)
            tv = 0
        smax = raw_cross.get("source_max_position_embeddings")
        if not _is_int(smax) or smax != P or int(smax) < 1:
            _record(reasons, "invalid_config",
                    "source_max_position_embeddings must equal max_position_embeddings",
                    field=f"{CROSS_CONFIG_KEY}.source_max_position_embeddings", value=smax, expected=P)
        tmax = raw_cross.get("target_max_position_embeddings")
        expected_tmax = P if arch_mode == "encoder_decoder" else 0
        if not _is_int(tmax) or tmax != expected_tmax:
            _record(reasons, "invalid_config",
                    f"target_max_position_embeddings must be {expected_tmax} for {arch_mode}",
                    field=f"{CROSS_CONFIG_KEY}.target_max_position_embeddings", value=tmax, expected=expected_tmax)
        if raw_cross.get("source_embedding") != "encoder.embed_tokens.weight":
            _record(reasons, "invalid_config", "source_embedding must name encoder.embed_tokens.weight",
                    field=f"{CROSS_CONFIG_KEY}.source_embedding", value=raw_cross.get("source_embedding"))
        exp_src_head = "encoder.embed_tokens.weight" if bool(raw_cross.get("tie_source_embeddings")) else "encoder.lm_head.weight"
        if raw_cross.get("source_output_head") != exp_src_head:
            _record(reasons, "invalid_config", f"source_output_head must be {exp_src_head!r}",
                    field=f"{CROSS_CONFIG_KEY}.source_output_head", value=raw_cross.get("source_output_head"),
                    expected=exp_src_head)
        if not isinstance(raw_cross.get("tie_source_embeddings"), bool):
            _record(reasons, "invalid_config", "tie_source_embeddings must be a boolean",
                    field=f"{CROSS_CONFIG_KEY}.tie_source_embeddings")
        if arch_mode == "encoder_decoder":
            if raw_cross.get("target_embedding") != "decoder.embed_tokens.weight":
                _record(reasons, "invalid_config", "target_embedding must name decoder.embed_tokens.weight",
                        field=f"{CROSS_CONFIG_KEY}.target_embedding", value=raw_cross.get("target_embedding"))
            exp_tgt_head = "decoder.embed_tokens.weight" if bool(raw_cross.get("tie_target_embeddings")) else "decoder.lm_head.weight"
            if raw_cross.get("target_output_head") != exp_tgt_head:
                _record(reasons, "invalid_config", f"target_output_head must be {exp_tgt_head!r}",
                        field=f"{CROSS_CONFIG_KEY}.target_output_head", value=raw_cross.get("target_output_head"),
                        expected=exp_tgt_head)
            if not isinstance(raw_cross.get("tie_target_embeddings"), bool):
                _record(reasons, "invalid_config", "tie_target_embeddings must be a boolean",
                        field=f"{CROSS_CONFIG_KEY}.tie_target_embeddings")
            if raw_cross.get("shifted_targets") is not True:
                _record(reasons, "invalid_config", "shifted_targets must be true for encoder_decoder",
                        field=f"{CROSS_CONFIG_KEY}.shifted_targets", value=raw_cross.get("shifted_targets"))
            if raw_cross.get("target_attention") != "causal":
                _record(reasons, "invalid_config", "target_attention must be causal for decoder",
                        field=f"{CROSS_CONFIG_KEY}.target_attention", value=raw_cross.get("target_attention"))
            if raw_cross.get("cross_attention_layers") != Ld:
                _record(reasons, "invalid_config", "cross_attention_layers must equal decoder_layers",
                        field=f"{CROSS_CONFIG_KEY}.cross_attention_layers", value=raw_cross.get("cross_attention_layers"))
        else:
            if raw_cross.get("target_embedding") is not None or raw_cross.get("target_output_head") is not None:
                _record(reasons, "invalid_config", "encoder-only target embedding/head must be null",
                        field=f"{CROSS_CONFIG_KEY}.target_embedding")
            if raw_cross.get("shifted_targets") is not False:
                _record(reasons, "invalid_config", "shifted_targets must be false for encoder-only",
                        field=f"{CROSS_CONFIG_KEY}.shifted_targets")
            if raw_cross.get("target_attention") is not None:
                _record(reasons, "invalid_config", "target_attention must be null for encoder-only",
                        field=f"{CROSS_CONFIG_KEY}.target_attention")
            if raw_cross.get("cross_attention_layers") != 0:
                _record(reasons, "invalid_config", "cross_attention_layers must be 0 for encoder-only",
                        field=f"{CROSS_CONFIG_KEY}.cross_attention_layers")
        if raw_cross.get("source_attention") != "bidirectional":
            _record(reasons, "invalid_config", "source_attention must be bidirectional",
                    field=f"{CROSS_CONFIG_KEY}.source_attention", value=raw_cross.get("source_attention"))
        if raw_cross.get("decoupled_caches") is not True:
            _record(reasons, "invalid_config", "decoupled_caches must be true",
                    field=f"{CROSS_CONFIG_KEY}.decoupled_caches", value=raw_cross.get("decoupled_caches"))
        mask_id = raw_cross.get("mask_token_id")
        hi_vocab = min(sv or V or 0, tv or sv or V or 0) if arch_mode == "encoder_decoder" else (sv or V or 0)
        if not _is_int(mask_id) or int(mask_id) < 0 or int(mask_id) >= int(hi_vocab or 0):
            _record(reasons, "invalid_config", "mask_token_id must be inside the source/target vocabularies",
                    field=f"{CROSS_CONFIG_KEY}.mask_token_id", value=mask_id, vocab_limit=hi_vocab)
            mask_id = 0
        cross = {
            "version": CROSS_CONFIG_VERSION,
            "arch_mode": arch_mode,
            "encoder_layers": int(Le or 0),
            "decoder_layers": int(Ld),
            "source_vocab_size": int(sv or 0),
            "target_vocab_size": int(tv or 0),
            "source_max_position_embeddings": int(P or 0),
            "target_max_position_embeddings": int(expected_tmax or 0),
            "source_embedding": "encoder.embed_tokens.weight",
            "source_output_head": exp_src_head,
            "target_embedding": "decoder.embed_tokens.weight" if arch_mode == "encoder_decoder" else None,
            "target_output_head": exp_tgt_head if arch_mode == "encoder_decoder" else None,
            "tie_source_embeddings": bool(raw_cross.get("tie_source_embeddings")),
            "tie_target_embeddings": bool(raw_cross.get("tie_target_embeddings")) if arch_mode == "encoder_decoder" else False,
            "shifted_targets": arch_mode == "encoder_decoder",
            "mask_token_id": int(mask_id or 0),
            "source_attention": "bidirectional",
            "target_attention": "causal" if arch_mode == "encoder_decoder" else None,
            "cross_attention_layers": int(Ld) if arch_mode == "encoder_decoder" else 0,
            "decoupled_caches": True,
        }

    if reasons:
        return {"config": {"model_type": cfg.get("model_type")}}, reasons

    summary = {
        "model_type": mtype,
        "architectures": archs or [expected_arch],
        "hidden_size": int(d),
        "num_attention_heads": int(H),
        "num_key_value_heads": int(Hkv),
        "head_dim": int(d // H),
        "num_hidden_layers": int(Le),
        "decoder_num_hidden_layers": int(Ld),
        "intermediate_size": int(ff),
        "vocab_size": int(V),
        "max_position_embeddings": int(P),
        "hidden_act": str(act),
        "rms_norm_eps": float(eps),
        "rope_theta": float(theta),
        "rope_scaling": rope_scaling,
        "rope_scale": float(rope_scale),
        "tie_word_embeddings": bool(tied),
        "attention_bias": bool(att_b),
        "mlp_bias": False,
        "norm_type": "rmsnorm",
        "norm_placement": "pre",
        "position_scheme": "rope",
        "glassbox_family": str(cfg.get("glassbox_family") or "llama"),
        "tokenizer_template": str(cfg.get("tokenizer_template") or "plain_continuation"),
        "arch_mode": arch_mode,
        "cross": cross,
        "special_token_ids": special_ids,
        "eos_token_ids": special_ids.get("eos", []),
        "variant": {
            "profile": f"cross_{arch_mode}",
            "arch_mode": arch_mode,
            "source_token_space": "separate_embedding_and_head",
            "target_token_space": "separate_embedding_and_head" if arch_mode == "encoder_decoder" else None,
            "shifted_targets": arch_mode == "encoder_decoder",
            "biases": {"q_proj": bool(att_b), "k_proj": bool(att_b), "v_proj": bool(att_b),
                       "o_proj": False, "gate_proj": False, "up_proj": False, "down_proj": False},
        },
    }
    return summary, []


def expected_shapes(cfg_summary: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Exact stored tensor inventory from a validated cross config summary."""
    c = cfg_summary
    d = int(c["hidden_size"]); H = int(c["num_attention_heads"]); Hkv = int(c["num_key_value_heads"])
    dh = int(c["head_dim"]); ff = int(c["intermediate_size"])
    Le = int(c["num_hidden_layers"]); Ld = int(c.get("decoder_num_hidden_layers", 0))
    cross = c.get("cross") or {}
    Vs = int(cross.get("source_vocab_size", c["vocab_size"]))
    Vt = int(cross.get("target_vocab_size", 0))
    tied_s = bool(cross.get("tie_source_embeddings", c.get("tie_word_embeddings", True)))
    tied_t = bool(cross.get("tie_target_embeddings", False))
    att_b = bool(c.get("attention_bias", False))
    shapes: dict[str, tuple[int, ...]] = {}
    shapes["encoder.embed_tokens.weight"] = (Vs, d)
    if not tied_s:
        shapes["encoder.lm_head.weight"] = (Vs, d)
    shapes["encoder.norm.weight"] = (d,)
    for i in range(Le):
        p = f"encoder.layers.{i}."
        shapes[p + "input_layernorm.weight"] = (d,)
        shapes[p + "post_attention_layernorm.weight"] = (d,)
        shapes[p + "self_attn.q_proj.weight"] = (H * dh, d)
        shapes[p + "self_attn.k_proj.weight"] = (Hkv * dh, d)
        shapes[p + "self_attn.v_proj.weight"] = (Hkv * dh, d)
        shapes[p + "self_attn.o_proj.weight"] = (d, H * dh)
        if att_b:
            shapes[p + "self_attn.q_proj.bias"] = (H * dh,)
            shapes[p + "self_attn.k_proj.bias"] = (Hkv * dh,)
            shapes[p + "self_attn.v_proj.bias"] = (Hkv * dh,)
        shapes[p + "mlp.gate_proj.weight"] = (ff, d)
        shapes[p + "mlp.up_proj.weight"] = (ff, d)
        shapes[p + "mlp.down_proj.weight"] = (d, ff)
    if Ld > 0 and Vt > 0:
        shapes["decoder.embed_tokens.weight"] = (Vt, d)
        if not tied_t:
            shapes["decoder.lm_head.weight"] = (Vt, d)
        shapes["decoder.norm.weight"] = (d,)
        for j in range(Ld):
            p = f"decoder.layers.{j}."
            shapes[p + "self_attn_layernorm.weight"] = (d,)
            shapes[p + "cross_attn_layernorm.weight"] = (d,)
            shapes[p + "mlp_layernorm.weight"] = (d,)
            for scope in ("self_attn", "cross_attn"):
                shapes[p + scope + ".q_proj.weight"] = (H * dh, d)
                shapes[p + scope + ".k_proj.weight"] = (Hkv * dh, d)
                shapes[p + scope + ".v_proj.weight"] = (Hkv * dh, d)
                shapes[p + scope + ".o_proj.weight"] = (d, H * dh)
                if att_b:
                    shapes[p + scope + ".q_proj.bias"] = (H * dh,)
                    shapes[p + scope + ".k_proj.bias"] = (Hkv * dh,)
                    shapes[p + scope + ".v_proj.bias"] = (Hkv * dh,)
            shapes[p + "mlp.gate_proj.weight"] = (ff, d)
            shapes[p + "mlp.up_proj.weight"] = (ff, d)
            shapes[p + "mlp.down_proj.weight"] = (d, ff)
    return shapes


def tensor_init_order(cross: Mapping[str, Any]) -> list[str]:
    c = cross or {}
    Le = int(c.get("encoder_layers", 0)); Ld = int(c.get("decoder_layers", 0))
    order = ["encoder.embed_tokens.weight"]
    if not bool(c.get("tie_source_embeddings", True)):
        order.append("encoder.lm_head.weight")
    for i in range(Le):
        p = f"encoder.layers.{i}."
        order += [p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
                  p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                  p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                  p + "self_attn.q_proj.bias", p + "self_attn.k_proj.bias", p + "self_attn.v_proj.bias",
                  p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"]
    order.append("encoder.norm.weight")
    if Ld > 0:
        order.append("decoder.embed_tokens.weight")
        if not bool(c.get("tie_target_embeddings", False)):
            order.append("decoder.lm_head.weight")
        for j in range(Ld):
            p = f"decoder.layers.{j}."
            for scope in ("self_attn", "cross_attn"):
                order += [p + scope + "_layernorm.weight",
                          p + scope + ".q_proj.weight", p + scope + ".k_proj.weight",
                          p + scope + ".v_proj.weight", p + scope + ".o_proj.weight",
                          p + scope + ".q_proj.bias", p + scope + ".k_proj.bias", p + scope + ".v_proj.bias"]
            order += [p + "mlp_layernorm.weight", p + "mlp.gate_proj.weight",
                      p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"]
        order.append("decoder.norm.weight")
    return order


# ---------------------------------------------------------------- adapter
class CrossAdapter:
    """Local registry adapter for glassbox encoder and encoder-decoder checkpoints."""
    adapter_id = "glassbox-cross-local"
    family = "cross_rotary"
    model_types = tuple(CROSS_MODEL_TYPES.keys())

    def __init__(self):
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
        return parse_cross_config(cfg)

    def _validate_tokenizer(self, raw_tok: bytes, cfg_summary: Mapping[str, Any] | None,
                            limits: Mapping[str, int]):
        R = self._r
        summary, reasons = R.SmolLMAdapter()._validate_tokenizer(raw_tok, cfg_summary, limits)
        if summary is not None and cfg_summary is not None:
            try:
                raw = R._parse_safe_json(raw_tok.decode("utf-8"))
                vocab = set((raw.get("model") or {}).get("vocab", {}).keys()) | {
                    str(t.get("content")) for t in (raw.get("added_tokens") or [])
                    if isinstance(t, Mapping)
                }
                # cross check uses the same byte-level vocabulary; both token spaces
                # must be able to encode every tokenizer piece.
                cross = cfg_summary.get("cross") or {}
                for label, key in (("source_vocab_size", "source_vocab_size"),
                                   ("target_vocab_size", "target_vocab_size")):
                    limit = int(cross.get(key) or 0)
                    if limit and summary.get("effective_vocab_size", 0) > limit:
                        R._record_failure(reasons, "vocab_mismatch",
                                          f"tokenizer effective vocabulary {summary.get('effective_vocab_size')} "
                                          f"exceeds {label} {limit}", field=key, tokenizer_vocab=summary.get("effective_vocab_size"),
                                          model_vocab=limit)
                # Tokenizer has the configured template special tokens and mask id.
                specials = summary.get("special_tokens") or []
                mask_id = int(cross.get("mask_token_id", -1))
                if mask_id >= int(summary.get("effective_vocab_size", 0)):
                    R._record_failure(reasons, "invalid_special_id",
                                      f"mask_token_id {mask_id} is outside tokenizer vocabulary [0, {summary.get('effective_vocab_size')})",
                                      field="mask_token_id", id=mask_id)
                else:
                    try:
                        raw_tok_obj = R._parse_safe_json(raw_tok.decode("utf-8"))
                        present = mask_id in set(
                            int(t.get("id")) for t in (raw_tok_obj.get("added_tokens") or [])
                            if isinstance(t, Mapping) and _is_int(t.get("id"))
                        ) or any(isinstance(t.get("id"), int) and int(t.get("id")) == mask_id
                                 for t in (raw_tok_obj.get("added_tokens") or []) if isinstance(t, Mapping))
                        if not present:
                            # Mask may also be a base-vocab token (e.g. a byte) when configured explicitly.
                            pass
                    except Exception:
                        pass
                for key in ("eos_token_ids",):
                    for tid in cfg_summary.get(key) or []:
                        if int(tid) not in set(int(x) for x in specials):
                            R._record_failure(reasons, "invalid_special_id",
                                              f"config eos_token_id {tid} is not a special token marker",
                                              field="eos_token_id", id=int(tid))
                if "tokenizer_template" in (cfg_summary or {}):
                    summary["template_kind"] = cfg_summary.get("tokenizer_template")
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
                raw_idx, index_meta = R._file_meta(index_path, max_bytes=int(limits["max_index_bytes"]),
                                                   label="model.safetensors.index.json")
                idx = R._parse_safe_json(raw_idx.decode("utf-8"))
                if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict) or not idx["weight_map"]:
                    raise ValueError("weight_map")
                mapped = {}
                for tensor, shard in idx["weight_map"].items():
                    if not isinstance(tensor, str) or not tensor:
                        raise ValueError("tensor name")
                    if not isinstance(shard, str) or not R._SHARD_RE.match(shard) or ".." in shard or "/" in shard or "\\" in shard:
                        raise R._err("unsafe_path", f"shard name {shard!r} is not a safe local filename",
                                     reason="unsafe_path", shard=shard)
                    mapped[tensor] = shard
                shard_paths = sorted(set(mapped.values()))
                plan["format"] = "safetensors-sharded"
            except R.RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
                return None, reasons, plan
            except Exception as exc:
                R._record_failure(reasons, "invalid_shard_index",
                                  f"model.safetensors.index.json is invalid: {type(exc).__name__}")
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
                    raise R._err("unsafe_path", f"shard {shard_name} must not be a symlink",
                                 reason="unsafe_path", shard=shard_name)
                if not sp.is_file():
                    raise R._err("missing_shard", f"indexed shard {shard_name} is missing",
                                 reason="missing_shard", shard=shard_name)
                size = int(sp.stat().st_size)
                if size > int(limits["max_shard_bytes"]):
                    raise R._err("oversized", f"shard {shard_name} is {size} bytes; limit is {limits['max_shard_bytes']}",
                                 status=413, reason="allocation_limit", shard=shard_name, bytes=size,
                                 max_shard_bytes=int(limits["max_shard_bytes"]))
                tensors, header_raw, size = helper._read_safetensors_header(sp, limits)
                headers[shard_name] = (tensors, header_raw, hashlib.sha256(header_raw).hexdigest(), size)
                plan["shards"].append({"name": shard_name, "bytes": size, "sha256_header": headers[shard_name][2]})
            except R.RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            except Exception as exc:
                R._record_failure(reasons, "invalid_safetensors",
                                  f"could not inspect {shard_name}: {type(exc).__name__}", shard=shard_name)
        total_file_bytes = sum(int(s["bytes"]) for s in plan["shards"])
        if total_file_bytes > int(limits["max_total_bytes"]):
            R._record_failure(reasons, "allocation_limit",
                              f"checkpoint shards total {total_file_bytes} bytes; limit is {limits['max_total_bytes']}",
                              total_bytes=total_file_bytes, max_total_bytes=int(limits["max_total_bytes"]))
        if reasons:
            return None, reasons, plan
        expected = expected_shapes(cfg)
        tensor_entries: dict[str, tuple[str, dict[str, Any]]] = {}
        if mapped is not None:
            expected_keys = set(expected.keys()); mapped_keys = set(mapped.keys())
            missing = sorted(expected_keys - mapped_keys); extra = sorted(mapped_keys - expected_keys)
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
                    R._record_failure(reasons, "missing_tensor", f"shard {shard_name} is missing mapped tensor(s)",
                                      shard=shard_name, tensors=miss_here[:8])
                if extra_here:
                    R._record_failure(reasons, "unexpected_keys", f"shard {shard_name} contains unmapped tensor(s)",
                                      shard=shard_name, tensors=extra_here[:8])
            for name, shard in mapped.items():
                if shard in headers and name in headers[shard][0]:
                    tensor_entries[name] = (shard, headers[shard][0][name])
        else:
            shard_name = "model.safetensors"; tensors = headers[shard_name][0]
            actual = set(tensors.keys()); expected_keys = set(expected.keys())
            missing = sorted(expected_keys - actual); extra = sorted(actual - expected_keys)
            if missing:
                R._record_failure(reasons, "missing_weights", f"checkpoint is missing {len(missing)} required tensor(s)",
                                  missing=missing[:8], missing_count=len(missing))
            if extra:
                R._record_failure(reasons, "unexpected_keys", f"checkpoint has {len(extra)} unexpected tensor(s)",
                                  keys=extra[:8], count=len(extra))
            for name in expected_keys & actual:
                tensor_entries[name] = (shard_name, tensors[name])
        params = 0; storage_bytes = 0; compute_bytes = 0; dtypes: set[str] = set()
        for name, exp_shape in expected.items():
            if name not in tensor_entries:
                continue
            shard_name, entry = tensor_entries[name]
            shape = tuple(int(x) for x in entry["shape"])
            if shape != tuple(exp_shape):
                R._record_failure(reasons, "shape_mismatch",
                                  f"tensor {name} has shape {list(shape)} but config requires {list(exp_shape)}",
                                  tensor=name, actual_shape=list(shape), expected_shape=list(exp_shape), shard=shard_name)
                continue
            dtype = str(entry["dtype"])
            if dtype not in R._DTYPE_SIZES:
                R._record_failure(reasons, "unsupported_dtype", f"tensor {name} has unsupported dtype {dtype!r}", tensor=name)
                continue
            dtypes.add(dtype); numel = int(entry["numel"])
            params += numel
            storage_bytes += numel * R._DTYPE_SIZES[dtype]
            compute_bytes += numel * 4
            plan["tensors"][name] = {"shard": shard_name, "dtype": dtype, "shape": list(shape), "offsets": entry["offsets"]}
        if params > int(limits["max_params"]):
            R._record_failure(reasons, "allocation_limit",
                              f"checkpoint has {params} parameters; limit is {limits['max_params']}",
                              params=params, max_params=int(limits["max_params"]))
        estimated = int(storage_bytes + compute_bytes)
        if estimated > int(limits["max_alloc_bytes"]):
            R._record_failure(reasons, "allocation_limit",
                              f"estimated model allocation {estimated} bytes exceeds limit {limits['max_alloc_bytes']}",
                              estimated_allocation_bytes=estimated, max_alloc_bytes=int(limits["max_alloc_bytes"]))
        summary = {
            "format": plan["format"], "shards": [s["name"] for s in plan["shards"]],
            "shard_count": len(plan["shards"]), "tensor_count": len(tensor_entries),
            "params": int(params), "dtypes": sorted(dtypes), "storage_bytes": int(storage_bytes),
            "compute_bytes": int(compute_bytes), "total_file_bytes": int(total_file_bytes),
            "estimated_allocation_bytes": int(estimated),
            "tied_embeddings": bool(cfg.get("tie_word_embeddings", True)),
            "separate_source_target_embeddings": (cfg.get("cross") or {}).get("arch_mode") == "encoder_decoder",
        }
        plan["index"] = index_meta
        plan["config_summary"] = dict(cfg)
        return summary, reasons, plan

    def _capabilities(self, cfg: Mapping[str, Any], tok: Mapping[str, Any], *, compatible: bool) -> dict[str, Any]:
        c = cfg or {}
        cross = c.get("cross") or {}
        mode = cross.get("arch_mode") or c.get("arch_mode") or "encoder"
        caps = R._capabilities(c, tok, compatible=compatible)
        d = c.get("hidden_size"); H = c.get("num_attention_heads"); Hkv = c.get("num_key_value_heads")
        dh = c.get("head_dim"); Le = c.get("num_hidden_layers"); Ld = c.get("decoder_num_hidden_layers", 0)
        ff = c.get("intermediate_size"); P = c.get("max_position_embeddings")
        caps["configuration"] = {
            "supported": bool(c and not compatible is None),
            "detail": f"local validated glassbox cross config ({mode}); offline, no remote config or executable hooks",
            "fields": sorted(c.keys()), "arch_mode": mode,
            "source_token_space": "separate embedding/head" if mode in ("encoder", "encoder_decoder") else None,
            "target_token_space": "separate embedding/head" if mode == "encoder_decoder" else None,
            "source_vocab_size": cross.get("source_vocab_size"),
            "target_vocab_size": cross.get("target_vocab_size"),
            "encoder_layers": cross.get("encoder_layers"),
            "decoder_layers": cross.get("decoder_layers"),
            "mask_token_id": cross.get("mask_token_id"),
            "shifted_targets": bool(cross.get("shifted_targets")),
            "tie_policy": "tied per side" if c.get("tie_word_embeddings") else "untied explicit heads",
            "projection_biases": {"q_proj": bool(c.get("attention_bias")), "k_proj": bool(c.get("attention_bias")),
                                  "v_proj": bool(c.get("attention_bias")), "o_proj": False,
                                  "gate_proj": False, "up_proj": False, "down_proj": False},
            "norm_kind": "rmsnorm", "activation": c.get("hidden_act"),
            "position_scheme": "rope", "variant": copy.deepcopy(c.get("variant")),
            "cross": copy.deepcopy(cross),
        }
        caps["shapes"] = {
            "supported": bool(c), "detail": f"{Le} encoder + {Ld} decoder layers; rectangular cross-attention in decoder",
            "hidden_size": d, "intermediate_size": ff, "layers": Le, "encoder_layers": Le,
            "decoder_layers": Ld, "heads": H, "kv_heads": Hkv, "head_dim": dh,
            "vocab_size": c.get("vocab_size"), "source_vocab_size": cross.get("source_vocab_size"),
            "target_vocab_size": cross.get("target_vocab_size"), "context": P,
        }
        caps["weights"] = {
            "supported": bool(c), "format": "safetensors", "tied_embeddings": bool(c.get("tie_word_embeddings")),
            "allowed_dtypes": list(R._DTYPE_SIZES.keys()),
            "detail": "local safetensors; separate encoder/decoder embeddings and output heads; originals are read-only",
        }
        caps["graph_operations"] = {
            "supported": bool(c), "hookable": True, "layer_plan": None,
            "detail": "hookable cross graph: encoder bidirectional self-attention -> encoder memory -> decoder causal self-attention -> rectangular cross-attention (Q from decoder, K/V from source) -> MLP -> separate output heads",
            "operations": ["encoder_embed", "encoder_self_attention", "encoder_norm", "encoder_memory_cache",
                           "decoder_embed", "decoder_self_attention", "decoder_cross_attention", "decoder_mlp",
                           "decoder_norm", "decoder_logits"],
        }
        caps["cache"] = {
            "supported": bool(c), "kind": "separate_source_cross_target_caches",
            "detail": "separate source memory/cross KV cache and causal target self-attention KV cache; source changes invalidate source/cross and dependent target decoder cache entries",
            "source_cache": "bidirectional encoder memory + encoder KV", "cross_cache": "per-decoder-layer source K/V",
            "target_cache": "per-decoder-layer causal self-attention K/V",
            "layers": Le + Ld, "encoder_layers": Le, "decoder_layers": Ld,
            "kv_heads": Hkv, "head_dim": dh,
        }
        caps["edits"] = {
            "supported": bool(c), "workspace_scoped": True, "weight_edits": True, "knob_overrides": True,
            "interventions": True,
            "detail": "source span masking, cross-attention scale/head ablation, workspace weight edits and snapshot reload",
        }
        caps["gradients"] = {
            "supported": bool(c), "autograd": True, "trainable": "all stored tensors",
            "detail": "PyTorch autograd through bidirectional encoder and cross-attention decoder (masked selections are non-differentiable)",
        }
        caps["modality"] = {"supported": bool(c), "detail": "text-only source-target transducer", "modalities": ["text"]}
        caps["stop_policy"] = {
            "supported": bool(c), "eos_ids": list(c.get("eos_token_ids") or []),
            "eos_id": tok.get("eos_id") if tok else None,
            "generation": mode == "encoder_decoder",
            "detail": "target EOS/length stop for encoder-decoder generation; encoder-only has no causal generation action",
        }
        caps["tokenizer"] = {
            "supported": bool(tok), "vocab_size": tok.get("effective_vocab_size") if tok else None,
            "special_tokens": tok.get("special_tokens") if tok else None,
            "merges": tok.get("merges") if tok else None,
            "detail": "byte-level BPE tokenizer used to encode source and target token spaces",
        }
        caps["position_encoding"] = {
            "supported": bool(c), "scheme": "rope",
            "detail": "separate source and target position axes; both axes use RoPE rotate_half with the configured theta",
            "rope_theta": c.get("rope_theta"), "rope_scale": c.get("rope_scale", 1.0),
            "source_max_positions": cross.get("source_max_position_embeddings"),
            "target_max_positions": cross.get("target_max_position_embeddings"),
        }
        caps["debugger"] = {
            "supported": bool(c),
            "detail": "stepped cross execution events: encoder bidirectional ops, decoder self/cross attention ops, residual branches, logits",
            "differences": ["encoder self-attention is bidirectional", "cross-attention matrix is rectangular [Tt, Ts]",
                            "separate source/cross/target caches"],
        }
        caps["rope"] = {"supported": True, "reason": None,
                        "detail": "RoPE on encoder and decoder self-attention q/k; cross-attention Q/K use content projections without RoPE",
                        "controls_enabled": ["rope_theta", "rope_scale", "use_rope"]}
        caps["gate"] = {"supported": True, "reason": None,
                        "detail": "gated SwiGLU MLP in both encoder and decoder stacks",
                        "controls_enabled": ["gate_proj", "gated_formula", "activation"]}
        caps["moe"] = {"supported": False, "reason": "cross_arch_no_moe",
                       "detail": "mixture-of-experts is intentionally not combined with cross encoder/decoder modes"}
        caps["cross"] = {
            "supported": bool(c), "arch_mode": mode,
            "bidirectional_source": True,
            "causal_target": mode == "encoder_decoder",
            "supports_generation": mode == "encoder_decoder",
            "supports_teacher_forcing": mode == "encoder_decoder",
            "supports_causal_generation": mode == "encoder_decoder",
            "supports_masked_token_loss": True,
            "supports_cross_attention": mode == "encoder_decoder",
            "separate_source_target_spaces": mode == "encoder_decoder",
            "shifted_targets": mode == "encoder_decoder",
            "disabled_actions": ([] if mode == "encoder_decoder" else
                                 ["generate", "causal_target_decode", "teacher_forcing", "causal_generation"]),
            "source_attention": "bidirectional",
            "target_attention": "causal" if mode == "encoder_decoder" else None,
            "config": copy.deepcopy(cross),
        }
        if not compatible:
            for key in ("position_encoding", "debugger", "rope", "gate", "cross"):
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
        try:
            raw_cfg, _ = R._file_meta(path / "config.json", max_bytes=int(lim["max_config_bytes"]), label="config.json")
            digest.update(raw_cfg)
            cfg_summary, cfg_reasons = self._validate_config(raw_cfg, lim)
            reasons.extend(cfg_reasons)
        except R.RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            cfg_summary = None
        try:
            raw_tok, _ = R._file_meta(path / "tokenizer.json", max_bytes=int(lim["max_tokenizer_bytes"]), label="tokenizer.json")
            digest.update(raw_tok)
            tok_summary, tok_reasons = self._validate_tokenizer(raw_tok, cfg_summary, lim)
            reasons.extend(tok_reasons)
        except R.RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            tok_summary = None
        if cfg_summary is not None and all(k in cfg_summary for k in ("hidden_size", "num_hidden_layers", "cross")):
            weights_summary, w_reasons, plan = self._inspect_weights(path, cfg_summary, lim)
            reasons.extend(w_reasons)
        else:
            plan = {}
        seen: set[tuple[str, str]] = set(); uniq: list[dict[str, Any]] = []
        for reason in reasons:
            key = (str(reason.get("code")), str(reason.get("message")))
            if key not in seen:
                seen.add(key); uniq.append(reason)
        if weights_summary is not None:
            for sh in plan.get("shards") or []:
                digest.update(str(sh.get("name")).encode("utf-8"))
                digest.update(str(sh.get("bytes")).encode("utf-8"))
                digest.update(str(sh.get("sha256_header")).encode("utf-8"))
        if plan.get("index"):
            digest.update(str(plan["index"].get("sha256") or "").encode("utf-8"))
        compatible = bool(cfg_summary is not None and tok_summary is not None and weights_summary is not None and not uniq)
        caps = self._capabilities(cfg_summary or {}, tok_summary or {}, compatible=compatible)
        out = {
            "ok": True, "compatible": compatible, "loadable": compatible,
            "schema": R.REGISTRY_SCHEMA, "version": R.REGISTRY_VERSION,
            "id": name, "name": (cfg_summary or {}).get("name") or path.name,
            "family": (cfg_summary or {}).get("glassbox_family") or self.family,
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
                "within_limits": not any(r.get("code") == "allocation_limit" for r in uniq),
            },
            "capabilities": caps, "reasons": uniq,
            "fingerprint": "sha256:" + digest.hexdigest()[:24],
            "offline": True,
            "labels": {
                "source": "local glassbox encoder/encoder-decoder metadata inspected before allocation",
                "compatibility": "green only when cross config, tokenizer, tensor shapes, dtypes, source/target spaces, special IDs and memory limits validate",
                "values": "authoritative forward passes and cross-attention are computed in Python after load",
            },
        }
        if isinstance(cfg_summary, dict) and isinstance(cfg_summary.get("variant"), dict):
            out["variant"] = copy.deepcopy(cfg_summary["variant"])
        if "arch_mode" in (cfg_summary or {}):
            out["arch_mode"] = cfg_summary["arch_mode"]
        out["_plan"] = plan
        return out

    @staticmethod
    def _public(info: Mapping[str, Any]) -> dict[str, Any]:
        return _public(info)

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
                    raise R._err("missing_shard", f"shard {shard_name} disappeared before load", status=409,
                                 reason="missing_shard", shard=shard_name)
                part = load_file(str(sp), device="cpu")
                for key, tensor in part.items():
                    if key in tensors:
                        raise R._err("conflicting_shards", f"tensor {key} appears in multiple shards", status=409,
                                     reason="conflicting_shards", tensor=key)
                    tensors[key] = tensor
                del part
            expected = {str(k) for k in (plan.get("tensors") or {}).keys()}
            if not expected:
                expected = set(expected_shapes(info["config"]).keys())
            if set(tensors.keys()) != expected:
                missing = sorted(expected - set(tensors.keys()))
                extra = sorted(set(tensors.keys()) - expected)
                raise R._err("incompatible_model", "loaded shards do not match validated tensor set", status=409,
                             reason="conflicting_shards", missing=missing[:8], extra=extra[:8])
            for name, spec in (plan.get("tensors") or {}).items():
                if list(tensors[name].shape) != list(spec.get("shape") or []):
                    raise R._err("incompatible_model", f"loaded tensor {name} shape drifted after validation",
                                 status=409, reason="shape_mismatch", tensor=name)
            if cancel_event is not None and cancel_event.is_set():
                raise R._err("cancelled", "model load was cancelled before construction", status=409, reason="swap_cancelled")
            model = CrossModel(path, state_dict=tensors, model_info=self._public(info))
            from .tokenizer import Tok
            tok = Tok(path)
            kind = (info.get("config") or {}).get("tokenizer_template")
            if isinstance(kind, str) and kind in ("plain_continuation", "smollm_chat", "qwen2_chat", "mistral_instruct"):
                try:
                    tok.apply_template_profile(kind)
                except Exception:
                    pass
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
            raise R._err("load_failed", f"could not load local cross checkpoint: {type(exc).__name__}: {exc}",
                         status=409, reason="load_failed", model_id=info.get("id"))


# ---------------------------------------------------------------- results
@dataclass
class EncoderResult:
    h: torch.Tensor
    hf: torch.Tensor
    logits: torch.Tensor
    patterns: list[torch.Tensor]
    q_layers: list[torch.Tensor]
    k_layers: list[torch.Tensor]  # pre-repeat [B, T, Hkv, dh]
    v_layers: list[torch.Tensor]
    z_layers: list[torch.Tensor]
    resid_pre: list[torch.Tensor]
    resid_post: list[torch.Tensor]
    attn_out: list[torch.Tensor]
    mlp_out: list[torch.Tensor]
    act: list[torch.Tensor]
    mask: torch.Tensor
    positions: torch.Tensor
    visible: torch.Tensor


@dataclass
class DecoderResult:
    h: torch.Tensor
    hf: torch.Tensor
    logits: torch.Tensor
    self_patterns: list[torch.Tensor]  # [B,H,T,S]
    cross_patterns: list[torch.Tensor]  # [B,H,T,Ts]
    self_q_layers: list[torch.Tensor]
    self_k_layers: list[torch.Tensor]  # full self cache [B,Hkv,S,dh]
    self_v_layers: list[torch.Tensor]
    cross_q_layers: list[torch.Tensor]
    cross_k_layers: list[torch.Tensor]  # [B,Hkv,Ts,dh]
    cross_v_layers: list[torch.Tensor]
    cross_z_layers: list[torch.Tensor]
    resid_pre: list[torch.Tensor]
    resid_after_self: list[torch.Tensor]
    resid_after_cross: list[torch.Tensor]
    resid_post: list[torch.Tensor]
    attn_out: list[torch.Tensor]
    cross_out: list[torch.Tensor]
    mlp_out: list[torch.Tensor]
    positions: torch.Tensor


@dataclass
class CrossResult:
    encoder: EncoderResult
    decoder: DecoderResult | None = None


# ---------------------------------------------------------------- model
class CrossModel:
    """From-scratch bidirectional encoder / encoder-decoder with hookable ops."""

    def __init__(self, path: str | Path, *, state_dict: Mapping[str, torch.Tensor] | None = None,
                 model_info: Mapping[str, Any] | None = None):
        path = Path(path)
        self.path = path
        self.name = path.name
        raw_cfg = json.loads((path / "config.json").read_text())
        summary, reasons = parse_cross_config(raw_cfg)
        if summary is None or reasons:
            msg = reasons[0]["message"] if reasons else "invalid cross config"
            raise ValueError(f"unsupported cross config: {msg}")
        self.cfg = copy.deepcopy(raw_cfg)
        self.cfg_summary = summary
        cross = summary["cross"]
        self.cross = copy.deepcopy(cross)
        self.arch_mode = str(cross["arch_mode"])
        self.family = str(summary.get("glassbox_family") or "llama")
        self.d = int(summary["hidden_size"])
        self.H = int(summary["num_attention_heads"])
        self.Hkv = int(summary["num_key_value_heads"])
        self.dh = int(summary["head_dim"])
        self.L = int(summary["num_hidden_layers"])
        self.decoder_L = int(summary.get("decoder_num_hidden_layers", 0))
        self.ff = int(summary["intermediate_size"])
        self.V = int(summary["vocab_size"])
        self.Vs = int(cross["source_vocab_size"])
        self.Vt = int(cross["target_vocab_size"])
        self.P = int(summary["max_position_embeddings"])
        self.SourceP = int(cross.get("source_max_position_embeddings") or self.P)
        self.TargetP = int(cross.get("target_max_position_embeddings") or 0)
        self.tied_source = bool(cross.get("tie_source_embeddings"))
        self.tied_target = bool(cross.get("tie_target_embeddings"))
        self.tied = bool(self.tied_source and (self.decoder_L == 0 or self.tied_target))
        self.att_b = bool(summary.get("attention_bias"))
        self.mask_token_id = int(cross.get("mask_token_id", 0))
        self.position_scheme = "rope"
        self.supports_rope = True
        self.supports_gate = True
        self.fused_qkv = False
        self.adapter_id = str((model_info or {}).get("adapter_id") or "glassbox-cross-local")
        self.model_id = (model_info or {}).get("id")
        self.model_fingerprint = (model_info or {}).get("fingerprint")
        self.moe_cfg = None
        self.moe_layers: set[int] = set()
        self.variant_config = copy.deepcopy(summary.get("variant") or {})
        self.variant_profile = f"cross_{self.arch_mode}"
        self.tokenizer_template = summary.get("tokenizer_template")
        self.rope_scaling = copy.deepcopy(summary.get("rope_scaling"))
        self.rope_scale_default = float(summary.get("rope_scale", 1.0) or 1.0)
        max_pos = self.P
        self.position_context_limit = max_pos
        self.effective_position_limit = int(math.floor(max_pos * self.rope_scale_default))
        self.enforce_position_policy = True
        self.prompt_truncation_policy = "reject"
        self.supports_causal_generation = self.arch_mode == "encoder_decoder"
        self.requires_source = True
        self.default_window_sizes = [None] * self.L
        self.default_knobs = dict(
            rope_theta=float(summary.get("rope_theta", 10000.0)),
            rope_scale=self.rope_scale_default,
            use_rope=True,
            rms_eps=float(summary.get("rms_norm_eps", 1e-5)),
            attn_scale=1.0,
            act_fn=str(summary.get("hidden_act", "silu")),
            final_norm=True,
            layer_norms=True,
            causal=(self.arch_mode == "encoder_decoder"),
            layer_order=None,
            graph=None,
            unembed_scale=1.0,
            embed_scale=1.0,
        )
        self.knobs = copy.deepcopy(self.default_knobs)
        if state_dict is None:
            single = path / "model.safetensors"
            sd: dict[str, torch.Tensor]
            if single.is_file():
                sd = load_file(str(single), device="cpu")
            else:
                idx_path = path / "model.safetensors.index.json"
                if not idx_path.is_file():
                    raise FileNotFoundError(f"no local safetensors weights in {path}")
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                sd = {}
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
        expected = expected_shapes(summary)
        if set(sd.keys()) != set(expected.keys()):
            missing = sorted(set(expected) - set(sd))
            extra = sorted(set(sd) - set(expected))
            raise ValueError(f"cross checkpoint tensor inventory mismatch missing={missing[:4]} extra={extra[:4]}")
        for k, shape in expected.items():
            if tuple(sd[k].shape) != tuple(shape):
                raise ValueError(f"tensor {k} shape {tuple(sd[k].shape)} != expected {tuple(shape)}")
        self.original = {k: v.clone() for k, v in sd.items()}
        self.W = {k: v.float().contiguous() for k, v in sd.items()}
        self.modified: set[str] = set()
        self.norm_eps_overrides: dict[str, float] = {}
        self.version = 0
        self.workspace_id = None
        self.model_revision = None

    # ------------------------------------------------------------- helpers
    def _knobs(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        kn = dict(self.default_knobs)
        kn.update({k: v for k, v in (self.knobs or {}).items() if k in kn})
        if overrides:
            kn.update({k: v for k, v in dict(overrides).items() if k in kn})
        return kn

    def knobs_signature(self) -> str:
        kn = self._knobs()
        return _json_digest({k: kn[k] for k in ("rope_theta", "rope_scale", "use_rope", "rms_eps",
                                                "attn_scale", "act_fn", "final_norm", "layer_norms",
                                                "embed_scale", "unembed_scale")})

    def param_count(self) -> int:
        return sum(int(v.numel()) for v in self.W.values())

    def norm_kind(self) -> str:
        return "rmsnorm"

    @property
    def E(self) -> torch.Tensor:
        return self.W["encoder.embed_tokens.weight"]

    @property
    def U(self) -> torch.Tensor:
        return self.W.get("encoder.lm_head.weight", self.W["encoder.embed_tokens.weight"])

    @property
    def norm_w(self) -> torch.Tensor:
        return self.W["encoder.norm.weight"]

    def lw(self, i: int, part: str) -> torch.Tensor:
        return self.W[f"encoder.layers.{i}.{part}.weight"]

    def graph_plan(self, knobs: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        kn = self._knobs(knobs)
        plan = []
        for i in range(self.L):
            plan.append({
                "slot": i, "slot_id": f"enc-{i}", "source": i, "occurrence": 0,
                "mask": "noncausal", "bypass": False, "attn_scale": float(kn["attn_scale"]),
                "mlp_scale": 1.0, "activation": "inherit", "input_norm": True, "post_norm": True,
                "rope": "on" if kn["use_rope"] else "off",
                "rope_theta": float(kn["rope_theta"]), "rope_scale": float(kn["rope_scale"]),
            })
        return plan

    def order(self, knobs: Mapping[str, Any] | None = None) -> list[int]:
        return [int(p["source"]) for p in self.graph_plan(knobs)]

    def _norm(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def norm_forward(self, x, w, bias=None, *, kind=None, eps=None, enabled=True):
        if not enabled:
            return x
        return self._norm(x, w, float(self.knobs["rms_eps"] if eps is None else eps))

    def _rope_tables(self, positions: torch.Tensor, kn: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        dh = self.dh
        inv = 1.0 / (float(kn["rope_theta"]) ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
        pos = torch.as_tensor(positions, dtype=torch.float32).reshape(-1)
        ang = (pos[:, None] / float(kn["rope_scale"])) * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], -1)
        sin = torch.cat([ang.sin(), ang.sin()], -1)
        return cos, sin

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], -1)
        return x * cos[None, :, None, :] + rot * sin[None, :, None, :]

    def _linear(self, x: torch.Tensor, prefix: str, W: Mapping[str, torch.Tensor],
                bias_key: str | None = None) -> torch.Tensor:
        y = x @ W[prefix + ".weight"].T
        bk = bias_key or (prefix + ".bias")
        if self.att_b and bk in W:
            y = y + W[bk]
        return y

    def _head_visible(self, visible: Any, B: int, T: int) -> torch.Tensor:
        if visible is None:
            return torch.ones(B, T, dtype=torch.bool)
        t = torch.as_tensor(visible, dtype=torch.bool)
        if t.ndim == 1:
            if t.numel() != T:
                raise ValueError(f"visibility mask length {t.numel()} != token length {T}")
            return t[None, :].expand(B, T).clone()
        if t.ndim == 2 and tuple(t.shape) == (B, T):
            return t.clone()
        raise ValueError(f"visibility mask shape {tuple(t.shape)} != ({B}, {T})")

    def _positions(self, raw: Any, T: int, limit: int, label: str, device=None) -> torch.Tensor:
        if raw is None:
            pos = torch.arange(T, dtype=torch.float32)
        else:
            if torch.is_tensor(raw):
                pos = raw.detach().to("cpu", torch.float32).reshape(-1)
            else:
                pos = torch.tensor([float(x) for x in raw], dtype=torch.float32)
            if pos.numel() != T:
                raise ValueError(f"{label} positions length {pos.numel()} != token length {T}")
            if not bool(torch.isfinite(pos).all()) or bool((pos < 0).any()):
                raise ValueError(f"{label} positions must be finite and non-negative")
        if T and float(pos.max()) >= max(1, int(limit)) and limit > 0:
            raise ValueError(f"{label} position {float(pos.max()):g} exceeds configured limit {int(limit)}")
        return pos

    def _emit_boundary(self, emitter: EventEmitter | None, step_addresses: bool,
                       step_state: dict[str, int], operation: str, tensor: torch.Tensor,
                       axes: Sequence[str], *, slot: int = -1, source_layer: int = -1,
                       occurrence: int = 0, input_parents: Sequence[str | None] = (),
                       details: Mapping[str, Any] | None = None,
                       event_sink: Any = None, token_uids: Sequence[int] = ()) -> ForwardStep | None:
        addr = None
        if emitter is not None:
            if event_sink is not None:
                addr = emitter.emit(operation, tensor, axes, slot=slot, source_layer=source_layer,
                                    occurrence=occurrence, input_parents=input_parents,
                                    details=details)
            elif step_addresses:
                addr = emitter.address(operation, tensor, axes, slot=slot, source_layer=source_layer,
                                       occurrence=occurrence)
        if not step_addresses:
            return None
        step_state["index"] = int(step_state.get("index", 0)) + 1
        return ForwardStep(
            index=step_state["index"], operation=operation, slot=int(slot),
            source_layer=int(source_layer), occurrence=int(occurrence), address=addr,
            dtype=dtype_name(tensor), axes=tuple(str(a) for a in axes),
            shape=tuple(int(n) for n in tensor.shape),
            input_parents=tuple(str(p) for p in input_parents if p),
            token_uids=tuple(int(u) for u in token_uids),
            metrics=tensor_metrics(tensor, axes) if step_state.get("metrics") else None,
        )

    # ------------------------------------------------------------- encoder
    def _encode_gen(self, source_ids: torch.Tensor, source_visible: Any = None,
                    source_positions: Any = None, *, knobs: Mapping[str, Any] | None = None,
                    weights: Mapping[str, torch.Tensor] | None = None,
                    collect: bool = True, step_addresses: bool = False,
                    step_state: dict[str, Any] | None = None,
                    event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                    token_uids: Sequence[int] | None = None,
                    source_causal: bool = False,
                    _dropout_state: Mapping[str, Any] | None = None):
        W = weights or self.W
        kn = self._knobs(knobs)
        B, Ts = int(source_ids.shape[0]), int(source_ids.shape[1])
        if source_ids.numel():
            lo, hi = int(source_ids.min().item()), int(source_ids.max().item())
            if lo < 0 or hi >= self.Vs:
                raise ValueError(f"source token ids must be in [0, {self.Vs}); got [{lo}, {hi}]")
        if Ts > CROSS_MAX_TOKENS:
            raise ValueError(f"source length {Ts} exceeds limit {CROSS_MAX_TOKENS}")
        visible = self._head_visible(source_visible, B, Ts)
        pos = self._positions(source_positions, Ts, self.SourceP, "source")
        if torch.is_tensor(source_visible) and source_visible.device != source_ids.device:
            visible = visible.to(source_ids.device)
        step_state = step_state if step_state is not None else {"index": 0}
        emitter = EventEmitter(self, source_ids, pos, event_sink, event_ctx) if (event_sink is not None or step_addresses) else None
        op = lambda operation, tensor, axes, **kw: self._emit_boundary(  # noqa: E731
            emitter, step_addresses, step_state, operation, tensor, axes, event_sink=event_sink,
            token_uids=(list(token_uids) if token_uids is not None else ()), **kw)
        d, H, Hkv, dh, Le = self.d, self.H, self.Hkv, self.dh, self.L
        eps = float(kn["rms_eps"])
        act_fn = _ACTIVATIONS.get(str(kn["act_fn"]), F.silu)
        scale = float(kn["attn_scale"]) / math.sqrt(dh)
        layer_norms = bool(kn["layer_norms"])
        embed_scale = float(kn["embed_scale"])
        unembed_scale = float(kn["unembed_scale"])
        h = W["encoder.embed_tokens.weight"][source_ids] * embed_scale
        st = op("encoder_embed", h, ["batch", "source_token", "hidden"], source_layer=-1,
                details={"embedding": "encoder.embed_tokens.weight", "embed_scale": embed_scale,
                         "source_vocab_size": self.Vs})
        if st is not None:
            yield st
        patterns: list[torch.Tensor] = []
        q_layers: list[torch.Tensor] = []
        k_layers: list[torch.Tensor] = []
        v_layers: list[torch.Tensor] = []
        z_layers: list[torch.Tensor] = []
        resid_pre: list[torch.Tensor] = []
        resid_post: list[torch.Tensor] = []
        attn_out_list: list[torch.Tensor] = []
        mlp_out_list: list[torch.Tensor] = []
        act_list: list[torch.Tensor] = []
        if source_causal:
            _causal = torch.tril(torch.ones(Ts, Ts, dtype=torch.bool))
            _allow = visible[:, None, :] & visible[:, :, None] & _causal[None, :, :]
            neg_mask = (~_allow)[:, None, :, :]  # [B,1,Ts,Ts]
        else:
            neg_mask = (~visible)[:, None, None, :]  # [B,1,1,Ts]
        for li in range(Le):
            p = f"encoder.layers.{li}."
            x = self._norm(h, W[p + "input_layernorm.weight"], eps) if layer_norms else h
            st = op("encoder_input_norm", x, ["batch", "source_token", "hidden"], slot=li, source_layer=li,
                    details={"eps": eps, "enabled": layer_norms})
            if st is not None:
                yield st
            q = W[p + "self_attn.q_proj.weight"] @ torch.eye(1, dtype=x.dtype, device=x.device) if False else None
            q = self._linear(x, p + "self_attn.q_proj", W).view(B, Ts, H, dh)
            st = op("encoder_q_proj", q, ["batch", "source_token", "head", "d_head"], slot=li, source_layer=li)
            if st is not None:
                yield st
            k = self._linear(x, p + "self_attn.k_proj", W).view(B, Ts, Hkv, dh)
            st = op("encoder_k_proj", k, ["batch", "source_token", "kv_head", "d_head"], slot=li, source_layer=li)
            if st is not None:
                yield st
            v = self._linear(x, p + "self_attn.v_proj", W).view(B, Ts, Hkv, dh)
            st = op("encoder_v_proj", v, ["batch", "source_token", "kv_head", "d_head"], slot=li, source_layer=li)
            if st is not None:
                yield st
            if bool(kn["use_rope"]):
                cos, sin = self._rope_tables(pos, kn)
                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)
                st = op("encoder_rope", k, ["batch", "source_token", "kv_head", "d_head"], slot=li,
                        source_layer=li, details={"axis": "source_positions", "rope_theta": float(kn["rope_theta"]),
                                                  "rope_scale": float(kn["rope_scale"])})
                if st is not None:
                    yield st
            rep = H // Hkv
            Kerr = k.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1)  # [B,H,Ts,dh]
            Verr = v.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1)
            scores = torch.einsum("bthd,bhsd->bhts", q, Kerr) * scale
            st = op("encoder_scores", scores, ["batch", "head", "query", "key"], slot=li, source_layer=li,
                    details={"mask": "bidirectional", "shape_kind": "square", "attn_scale": scale,
                             "future_visible": True})
            if st is not None:
                yield st
            masked = scores.masked_fill(neg_mask, float("-inf"))
            st = op("encoder_mask_apply", masked, ["batch", "head", "query", "key"], slot=li, source_layer=li,
                    details={"mask": "bidirectional_key_visibility", "visible_keys_per_row": visible.sum(-1).tolist()})
            if st is not None:
                yield st
            pattern = torch.nan_to_num(torch.softmax(masked, -1), nan=0.0)
            st = op("encoder_softmax", pattern, ["batch", "head", "query", "key"], slot=li, source_layer=li)
            if st is not None:
                yield st
            z = torch.einsum("bhts,bhsd->bthd", pattern, Verr)
            st = op("encoder_value_mix", z, ["batch", "source_token", "head", "d_head"], slot=li, source_layer=li)
            if st is not None:
                yield st
            attn = self._linear(z.reshape(B, Ts, H * dh), p + "self_attn.o_proj", W)
            st = op("encoder_o_proj", attn, ["batch", "source_token", "hidden"], slot=li, source_layer=li)
            if st is not None:
                yield st
            attn = apply_dropout_state(attn, "encoder_attn_resid_dropout", li, _dropout_state)
            h = h + attn
            st = op("encoder_attn_add", h, ["batch", "source_token", "hidden"], slot=li, source_layer=li,
                    details={"residual_branch": "encoder_attention"})
            if st is not None:
                yield st
            x2 = self._norm(h, W[p + "post_attention_layernorm.weight"], eps) if layer_norms else h
            st = op("encoder_post_attention_norm", x2, ["batch", "source_token", "hidden"], slot=li, source_layer=li)
            if st is not None:
                yield st
            gate = self._linear(x2, p + "mlp.gate_proj", W)
            up = self._linear(x2, p + "mlp.up_proj", W)
            act = act_fn(gate) * up
            st = op("encoder_mlp_activation", act, ["batch", "source_token", "hidden_ff"], slot=li, source_layer=li,
                    details={"activation": str(kn["act_fn"]), "formula": "gated"})
            if st is not None:
                yield st
            mlp = self._linear(act, p + "mlp.down_proj", W)
            st = op("encoder_mlp_down", mlp, ["batch", "source_token", "hidden"], slot=li, source_layer=li)
            if st is not None:
                yield st
            mlp = apply_dropout_state(mlp, "encoder_mlp_resid_dropout", li, _dropout_state)
            h = h + mlp
            st = op("encoder_mlp_add", h, ["batch", "source_token", "hidden"], slot=li, source_layer=li,
                    details={"residual_branch": "encoder_mlp"})
            if st is not None:
                yield st
            if collect:
                patterns.append(pattern.detach().clone()); q_layers.append(q.detach().clone())
                k_layers.append(k.detach().clone()); v_layers.append(v.detach().clone())
                z_layers.append(z.detach().clone()); resid_pre.append((h - attn - mlp).detach().clone())
                resid_post.append(h.detach().clone()); attn_out_list.append(attn.detach().clone())
                mlp_out_list.append(mlp.detach().clone()); act_list.append(act.detach().clone())
        hf = self._norm(h, W["encoder.norm.weight"], eps) if bool(kn["final_norm"]) else h
        st = op("encoder_final_norm", hf, ["batch", "source_token", "hidden"], source_layer=-1,
                details={"final_norm": bool(kn["final_norm"]), "eps": eps})
        if st is not None:
            yield st
        head_w = W.get("encoder.lm_head.weight", W["encoder.embed_tokens.weight"])
        logits = (hf @ head_w.T) * unembed_scale
        st = op("encoder_logits", logits, ["batch", "source_token", "source_vocab"], source_layer=-1,
                details={"head": "encoder.lm_head.weight" if "encoder.lm_head.weight" in W else "encoder.embed_tokens.weight (tied)",
                         "source_vocab_size": self.Vs, "unembed_scale": unembed_scale})
        if st is not None:
            yield st
        return EncoderResult(
            h=h, hf=hf, logits=logits, patterns=patterns, q_layers=q_layers, k_layers=k_layers,
            v_layers=v_layers, z_layers=z_layers, resid_pre=resid_pre, resid_post=resid_post,
            attn_out=attn_out_list, mlp_out=mlp_out_list, act=act_list,
            mask=visible, positions=pos, visible=visible,
        )

    def forward_encode(self, source_ids: torch.Tensor, source_visible: Any = None,
                       source_positions: Any = None, **kwargs) -> EncoderResult:
        gen = self._encode_gen(source_ids, source_visible, source_positions, **kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    # ------------------------------------------------------------- cross KV
    def compute_cross_kv(self, encoder_hf: torch.Tensor, weights: Mapping[str, torch.Tensor] | None = None,
                         cross_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None):
        W = weights or self.W
        B, Ts, _ = encoder_hf.shape
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for j in range(self.decoder_L):
            if cross_kv is not None and j < len(cross_kv):
                out.append(cross_kv[j]); continue
            p = f"decoder.layers.{j}.cross_attn"
            k = self._linear(encoder_hf, p + ".k_proj", W).view(B, Ts, self.Hkv, self.dh).permute(0, 2, 1, 3)
            v = self._linear(encoder_hf, p + ".v_proj", W).view(B, Ts, self.Hkv, self.dh).permute(0, 2, 1, 3)
            out.append((k.contiguous(), v.contiguous()))
        return out

    # ------------------------------------------------------------- decoder
    def _decode_gen(self, target_ids: torch.Tensor, encoder_hf: torch.Tensor, source_visible: Any,
                    target_visible: Any = None, target_positions: Any = None,
                    past_self_k: Sequence[torch.Tensor] | None = None,
                    past_self_v: Sequence[torch.Tensor] | None = None,
                    past_positions: Any = None, past_visible: Any = None,
                    cross_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
                    *, cross_scale: float = 1.0, cross_head_mask: Sequence[bool] | None = None,
                    knobs: Mapping[str, Any] | None = None,
                    weights: Mapping[str, torch.Tensor] | None = None,
                    collect: bool = True, step_addresses: bool = False,
                    step_state: dict[str, Any] | None = None,
                    event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                    token_uids: Sequence[int] | None = None,
                    cross_causal: bool = False,
                    source_positions: Any = None,
                    _dropout_state: Mapping[str, Any] | None = None):
        if self.arch_mode != "encoder_decoder" or self.decoder_L <= 0:
            raise ValueError("this cross model has no causal target decoder")
        W = weights or self.W
        kn = self._knobs(knobs)
        B, Tt = int(target_ids.shape[0]), int(target_ids.shape[1])
        if target_ids.numel():
            lo, hi = int(target_ids.min().item()), int(target_ids.max().item())
            if lo < 0 or hi >= self.Vt:
                raise ValueError(f"target token ids must be in [0, {self.Vt}); got [{lo}, {hi}]")
        Ts = int(encoder_hf.shape[1])
        if Tt > CROSS_MAX_TARGET_TOKENS:
            raise ValueError(f"target length {Tt} exceeds limit {CROSS_MAX_TARGET_TOKENS}")
        tvis = self._head_visible(target_visible, B, Tt)
        tpos = self._positions(target_positions, Tt, self.TargetP, "target")
        source_vis = self._head_visible(source_visible, B, Ts)
        cross_scale = float(cross_scale)
        if not math.isfinite(cross_scale) or cross_scale < 0 or cross_scale > 16:
            raise ValueError("cross_scale must be a finite number in [0, 16]")
        head_mask_t = torch.ones(self.H, dtype=torch.float32)
        if cross_head_mask is not None:
            hm = list(cross_head_mask)
            if len(hm) != self.H:
                raise ValueError(f"cross_head_mask must have {self.H} booleans")
            head_mask_t = torch.tensor([1.0 if bool(x) else 0.0 for x in hm], dtype=torch.float32)
        step_state = step_state if step_state is not None else {"index": 0}
        emitter = EventEmitter(self, target_ids, tpos, event_sink, event_ctx) if (event_sink is not None or step_addresses) else None
        op = lambda operation, tensor, axes, **kw: self._emit_boundary(  # noqa: E731
            emitter, step_addresses, step_state, operation, tensor, axes, event_sink=event_sink,
            token_uids=(list(token_uids) if token_uids is not None else ()), **kw)
        d, H, Hkv, dh, Ld = self.d, self.H, self.Hkv, self.dh, self.decoder_L
        eps = float(kn["rms_eps"]); act_fn = _ACTIVATIONS.get(str(kn["act_fn"]), F.silu)
        scale = float(kn["attn_scale"]) / math.sqrt(dh)
        layer_norms = bool(kn["layer_norms"])
        embed_scale = float(kn["embed_scale"]); unembed_scale = float(kn["unembed_scale"])
        past_len = int(past_self_k[0].shape[2]) if past_self_k else 0
        if past_self_k is not None and (past_self_v is None or len(past_self_k) != Ld or len(past_self_v) != Ld):
            raise ValueError("past_self K/V must supply one tensor per decoder layer")
        if past_len:
            ppos = self._positions(past_positions, past_len, self.TargetP, "past target")
            pvis = self._head_visible(past_visible, B, past_len)
            key_positions = torch.cat([ppos, tpos], dim=0)
            key_visible = torch.cat([pvis, tvis], dim=1)
        else:
            key_positions = tpos
            key_visible = tvis
        allow_self = (key_positions[None, :] <= tpos[:, None])[None, :, :] & key_visible[:, None, :]
        neg_self = ~allow_self[:, None, :, :]  # [B,1,T,S_tot]
        cross_kv_list = self.compute_cross_kv(encoder_hf, weights=W, cross_kv=list(cross_kv) if cross_kv is not None else None)
        if cross_causal:
            _spos = self._positions(source_positions, Ts, self.SourceP, "source") if source_positions is not None else torch.arange(Ts, dtype=torch.float32)
            _callow = source_vis[:, None, :] & (tpos[None, :, None] >= _spos[None, None, :])
            cross_neg = (~_callow)[:, None, :, :]  # [B,1,Tt,Ts]
        else:
            cross_neg = (~source_vis)[:, None, None, :]  # [B,1,1,Ts]
        h = W["decoder.embed_tokens.weight"][target_ids] * embed_scale
        st = op("decoder_embed", h, ["batch", "target_token", "hidden"], source_layer=-1,
                details={"embedding": "decoder.embed_tokens.weight", "embed_scale": embed_scale,
                         "target_vocab_size": self.Vt, "target_position_axis": True})
        if st is not None:
            yield st
        self_patterns: list[torch.Tensor] = []
        cross_patterns: list[torch.Tensor] = []
        self_q_layers: list[torch.Tensor] = []
        self_k_layers: list[torch.Tensor] = []
        self_v_layers: list[torch.Tensor] = []
        cross_q_layers: list[torch.Tensor] = []
        cross_k_layers: list[torch.Tensor] = []
        cross_v_layers: list[torch.Tensor] = []
        cross_z_layers: list[torch.Tensor] = []
        resid_pre: list[torch.Tensor] = []
        resid_after_self: list[torch.Tensor] = []
        resid_after_cross: list[torch.Tensor] = []
        resid_post: list[torch.Tensor] = []
        attn_out_list: list[torch.Tensor] = []
        cross_out_list: list[torch.Tensor] = []
        mlp_out_list: list[torch.Tensor] = []
        for j in range(Ld):
            p = f"decoder.layers.{j}."
            h0 = h.detach().clone() if collect else h
            x = self._norm(h, W[p + "self_attn_layernorm.weight"], eps) if layer_norms else h
            st = op("decoder_self_norm", x, ["batch", "target_token", "hidden"], slot=200 + j, source_layer=j,
                    details={"stream": "decoder", "branch": "self_attention"})
            if st is not None:
                yield st
            q = self._linear(x, p + "self_attn.q_proj", W).view(B, Tt, H, dh)
            k = self._linear(x, p + "self_attn.k_proj", W).view(B, Tt, Hkv, dh)
            v = self._linear(x, p + "self_attn.v_proj", W).view(B, Tt, Hkv, dh)
            if bool(kn["use_rope"]):
                cos, sin = self._rope_tables(tpos, kn)
                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)
            st = op("decoder_self_qkv", k, ["batch", "target_token", "kv_head", "d_head"], slot=200 + j,
                    source_layer=j, details={"mask": "causal", "axis": "target_positions",
                                             "separate_position_axis": True})
            if st is not None:
                yield st
            k_t = k.permute(0, 2, 1, 3)  # [B,Hkv,Tt,dh]
            v_t = v.permute(0, 2, 1, 3)
            if past_len:
                k_full = torch.cat([past_self_k[j], k_t], dim=2)
                v_full = torch.cat([past_self_v[j], v_t], dim=2)
            else:
                k_full, v_full = k_t, v_t
            st = op("decoder_self_cache", k_full, ["batch", "kv_head", "past_and_current", "d_head"],
                    slot=200 + j, source_layer=j,
                    details={"cache": "target_self_kv", "past_len": past_len, "total_len": past_len + Tt,
                             "separate_from_source_cache": True})
            if st is not None:
                yield st
            rep = H // Hkv
            Kerr = k_full.repeat_interleave(rep, dim=1)
            Verr = v_full.repeat_interleave(rep, dim=1)
            scores = torch.einsum("bthd,bhsd->bhts", q, Kerr) * scale
            st = op("decoder_self_scores", scores, ["batch", "head", "query", "key"], slot=200 + j,
                    source_layer=j, details={"mask": "causal", "past_len": past_len, "queries": Tt,
                                             "keys": past_len + Tt})
            if st is not None:
                yield st
            masked = scores.masked_fill(neg_self, float("-inf"))
            st = op("decoder_self_mask_apply", masked, ["batch", "head", "query", "key"], slot=200 + j,
                    source_layer=j, details={"mask": "causal", "future_visible": False,
                                             "past_len": past_len})
            if st is not None:
                yield st
            pattern = torch.nan_to_num(torch.softmax(masked, -1), nan=0.0)
            st = op("decoder_self_softmax", pattern, ["batch", "head", "query", "key"], slot=200 + j,
                    source_layer=j)
            if st is not None:
                yield st
            z = torch.einsum("bhts,bhsd->bthd", pattern, Verr)
            st = op("decoder_self_value_mix", z, ["batch", "target_token", "head", "d_head"], slot=200 + j,
                    source_layer=j)
            if st is not None:
                yield st
            attn = self._linear(z.reshape(B, Tt, H * dh), p + "self_attn.o_proj", W)
            st = op("decoder_self_o_proj", attn, ["batch", "target_token", "hidden"], slot=200 + j,
                    source_layer=j)
            if st is not None:
                yield st
            attn = apply_dropout_state(attn, "decoder_self_attn_dropout", j, _dropout_state)
            h = h + attn
            mid_self = h.detach().clone() if collect else h
            st = op("decoder_self_add", h, ["batch", "target_token", "hidden"], slot=200 + j, source_layer=j,
                    details={"residual_branch": "decoder_self_attention"})
            if st is not None:
                yield st

            # ---- cross-attention: Q from decoder, K/V from source memory ----
            xc = self._norm(h, W[p + "cross_attn_layernorm.weight"], eps) if layer_norms else h
            st = op("decoder_cross_norm", xc, ["batch", "target_token", "hidden"], slot=300 + j, source_layer=j,
                    details={"stream": "decoder", "branch": "cross_attention", "cache": "source_kv_from_encoder_memory"})
            if st is not None:
                yield st
            qc = self._linear(xc, p + "cross_attn.q_proj", W).view(B, Tt, H, dh)
            st = op("decoder_cross_q", qc, ["batch", "target_token", "head", "d_head"], slot=300 + j,
                    source_layer=j, details={"role": "cross_query_from_decoder", "rectangular": True})
            if st is not None:
                yield st
            kc_cached, vc_cached = cross_kv_list[j]
            st = op("decoder_cross_kv_read", kc_cached, ["batch", "kv_head", "source_token", "d_head"],
                    slot=300 + j, source_layer=j,
                    details={"role": "cross_key_value_from_source_memory", "separate_cross_cache": True,
                             "source_tokens": Ts})
            if st is not None:
                yield st
            Kc = kc_cached.repeat_interleave(rep, dim=1)
            Vc = vc_cached.repeat_interleave(rep, dim=1)
            cscores = torch.einsum("bthd,bhsd->bhts", qc, Kc) * scale
            st = op("decoder_cross_scores", cscores, ["batch", "head", "target_query", "source_key"],
                    slot=300 + j, source_layer=j,
                    details={"shape_kind": "rectangular", "queries": Tt, "source_keys": Ts,
                             "q_axis": "target_position", "kv_axis": "source_memory"})
            if st is not None:
                yield st
            cmasked = cscores.masked_fill(cross_neg, float("-inf"))
            st = op("decoder_cross_mask_apply", cmasked, ["batch", "head", "target_query", "source_key"],
                    slot=300 + j, source_layer=j,
                    details={"mask": "source_visibility", "masked_keys": (~source_vis).sum(-1).tolist()})
            if st is not None:
                yield st
            cpattern = torch.nan_to_num(torch.softmax(cmasked, -1), nan=0.0)
            st = op("decoder_cross_softmax", cpattern, ["batch", "head", "target_query", "source_key"],
                    slot=300 + j, source_layer=j)
            if st is not None:
                yield st
            zc = torch.einsum("bhts,bhsd->bthd", cpattern, Vc)
            if cross_head_mask is not None:
                zc = zc * head_mask_t.to(zc.dtype)[None, None, :, None]
            st = op("decoder_cross_value_mix", zc, ["batch", "target_token", "head", "d_head"],
                    slot=300 + j, source_layer=j,
                    details={"cross_scale": cross_scale, "enabled_heads": head_mask_t.tolist(),
                             "head_mask_applied": cross_head_mask is not None})
            if st is not None:
                yield st
            cross_raw = self._linear(zc.reshape(B, Tt, H * dh), p + "cross_attn.o_proj", W)
            cross_contrib = cross_raw * cross_scale
            st = op("decoder_cross_o_proj", cross_contrib, ["batch", "target_token", "hidden"],
                    slot=300 + j, source_layer=j,
                    details={"cross_scale": cross_scale, "branch": "decoder_cross_attention"})
            if st is not None:
                yield st
            cross_contrib = apply_dropout_state(cross_contrib, "decoder_cross_attn_dropout", j, _dropout_state)
            h = h + cross_contrib
            after_cross = h.detach().clone() if collect else h
            st = op("decoder_cross_add", h, ["batch", "target_token", "hidden"], slot=300 + j, source_layer=j,
                    details={"residual_branch": "decoder_cross_attention", "cross_scale": cross_scale})
            if st is not None:
                yield st

            x2 = self._norm(h, W[p + "mlp_layernorm.weight"], eps) if layer_norms else h
            st = op("decoder_mlp_norm", x2, ["batch", "target_token", "hidden"], slot=400 + j, source_layer=j)
            if st is not None:
                yield st
            gate = self._linear(x2, p + "mlp.gate_proj", W)
            up = self._linear(x2, p + "mlp.up_proj", W)
            act = act_fn(gate) * up
            st = op("decoder_mlp_activation", act, ["batch", "target_token", "hidden_ff"],
                    slot=400 + j, source_layer=j, details={"activation": str(kn["act_fn"])})
            if st is not None:
                yield st
            mlp = self._linear(act, p + "mlp.down_proj", W)
            st = op("decoder_mlp_down", mlp, ["batch", "target_token", "hidden"], slot=400 + j, source_layer=j)
            if st is not None:
                yield st
            mlp = apply_dropout_state(mlp, "decoder_mlp_resid_dropout", j, _dropout_state)
            h = h + mlp
            st = op("decoder_mlp_add", h, ["batch", "target_token", "hidden"], slot=400 + j, source_layer=j,
                    details={"residual_branch": "decoder_mlp"})
            if st is not None:
                yield st
            self_k_layers.append(k_full.detach().clone())
            self_v_layers.append(v_full.detach().clone())
            if collect:
                self_patterns.append(pattern.detach().clone()); cross_patterns.append(cpattern.detach().clone())
                self_q_layers.append(q.detach().clone())
                cross_q_layers.append(qc.detach().clone())
                cross_k_layers.append(kc_cached.detach().clone()); cross_v_layers.append(vc_cached.detach().clone())
                cross_z_layers.append(zc.detach().clone()); resid_pre.append(h0)
                resid_after_self.append(mid_self); resid_after_cross.append(after_cross)
                resid_post.append(h.detach().clone()); attn_out_list.append(attn.detach().clone())
                cross_out_list.append(cross_contrib.detach().clone()); mlp_out_list.append(mlp.detach().clone())
        hf = self._norm(h, W["decoder.norm.weight"], eps) if bool(kn["final_norm"]) else h
        st = op("decoder_final_norm", hf, ["batch", "target_token", "hidden"], source_layer=-1,
                details={"stream": "decoder", "eps": eps})
        if st is not None:
            yield st
        head_w = W.get("decoder.lm_head.weight", W["decoder.embed_tokens.weight"])
        logits = (hf @ head_w.T) * unembed_scale
        st = op("decoder_logits", logits, ["batch", "target_token", "target_vocab"], source_layer=-1,
                details={"head": "decoder.lm_head.weight" if "decoder.lm_head.weight" in W else "decoder.embed_tokens.weight (tied)",
                         "target_vocab_size": self.Vt, "unembed_scale": unembed_scale,
                         "shifted_targets": True})
        if st is not None:
            yield st
        return DecoderResult(
            h=h, hf=hf, logits=logits, self_patterns=self_patterns, cross_patterns=cross_patterns,
            self_q_layers=self_q_layers, self_k_layers=self_k_layers, self_v_layers=self_v_layers,
            cross_q_layers=cross_q_layers, cross_k_layers=cross_k_layers, cross_v_layers=cross_v_layers,
            cross_z_layers=cross_z_layers, resid_pre=resid_pre, resid_after_self=resid_after_self,
            resid_after_cross=resid_after_cross, resid_post=resid_post, attn_out=attn_out_list,
            cross_out=cross_out_list, mlp_out=mlp_out_list, positions=tpos,
        )

    def forward_decode(self, target_ids: torch.Tensor, encoder_hf: torch.Tensor, source_visible: Any,
                       target_visible: Any = None, target_positions: Any = None,
                       past_self_k: Sequence[torch.Tensor] | None = None,
                       past_self_v: Sequence[torch.Tensor] | None = None,
                       past_positions: Any = None, past_visible: Any = None,
                       cross_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None, **kwargs) -> DecoderResult:
        gen = self._decode_gen(target_ids, encoder_hf, source_visible, target_visible, target_positions,
                               past_self_k=past_self_k, past_self_v=past_self_v,
                               past_positions=past_positions, past_visible=past_visible,
                               cross_kv=cross_kv, **kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    def decode_one(self, token_id: int, position: float, *, encoder_hf: torch.Tensor,
                   source_visible: torch.Tensor, cross_kv: Sequence[tuple[torch.Tensor, torch.Tensor]],
                   past_self_k: Sequence[torch.Tensor] | None = None,
                   past_self_v: Sequence[torch.Tensor] | None = None,
                   past_positions: Any = None, past_visible: Any = None,
                   visible: bool = True, cross_scale: float = 1.0,
                   cross_head_mask: Sequence[bool] | None = None,
                   knobs: Mapping[str, Any] | None = None, collect: bool = False) -> DecoderResult:
        ids = torch.tensor([[int(token_id)]], dtype=torch.long)
        return self.forward_decode(
            ids, encoder_hf, source_visible, target_visible=[[bool(visible)]],
            target_positions=[float(position)], past_self_k=past_self_k, past_self_v=past_self_v,
            past_positions=past_positions, past_visible=past_visible, cross_kv=cross_kv,
            cross_scale=cross_scale, cross_head_mask=cross_head_mask, knobs=knobs, collect=collect,
        )

    # ------------------------------------------------------------- combined
    def _cross_gen(self, source_ids: torch.Tensor, *, source_visible: Any = None,
                   source_positions: Any = None, target_ids: torch.Tensor | None = None,
                   target_visible: Any = None, target_positions: Any = None,
                   target_past_k: Sequence[torch.Tensor] | None = None,
                   target_past_v: Sequence[torch.Tensor] | None = None,
                   target_past_positions: Any = None, target_past_visible: Any = None,
                   cross_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
                   cross_scale: float = 1.0, cross_head_mask: Sequence[bool] | None = None,
                   knobs: Mapping[str, Any] | None = None, weights: Mapping[str, torch.Tensor] | None = None,
                   collect: bool = True, step_addresses: bool = False,
                   step_state: dict[str, Any] | None = None,
                   event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                   source_token_uids: Sequence[int] | None = None,
                   target_token_uids: Sequence[int] | None = None,
                   source_causal: bool = False, cross_causal: bool = False,
                   _dropout_state: Mapping[str, Any] | None = None):
        step_state = step_state if step_state is not None else {"index": 0}
        ctx_enc = dict(event_ctx or {}); ctx_enc["phase"] = "encoder"
        enc = yield from self._encode_gen(
            source_ids, source_visible, source_positions, knobs=knobs, weights=weights,
            collect=collect, step_addresses=step_addresses, step_state=step_state,
            event_sink=event_sink, event_ctx=ctx_enc if event_sink is not None else None,
            token_uids=source_token_uids, source_causal=source_causal, _dropout_state=_dropout_state,
        )
        dec = None
        if target_ids is not None:
            vis = self._head_visible(source_visible, int(source_ids.shape[0]), int(source_ids.shape[1]))
            ctx_dec = dict(event_ctx or {}); ctx_dec["phase"] = "decoder"
            dec = yield from self._decode_gen(
                target_ids, enc.hf, vis, target_visible, target_positions,
                past_self_k=target_past_k, past_self_v=target_past_v,
                past_positions=target_past_positions, past_visible=target_past_visible,
                cross_kv=cross_kv, cross_scale=cross_scale, cross_head_mask=cross_head_mask,
                knobs=knobs, weights=weights, collect=collect, step_addresses=step_addresses,
                step_state=step_state, event_sink=event_sink,
                event_ctx=ctx_dec if event_sink is not None else None, token_uids=target_token_uids,
                cross_causal=cross_causal, source_positions=source_positions,
                _dropout_state=_dropout_state,
            )
        return CrossResult(encoder=enc, decoder=dec)

    def forward_cross(self, source_ids: torch.Tensor, *, source_visible: Any = None,
                      source_positions: Any = None, target_ids: torch.Tensor | None = None,
                      target_visible: Any = None, target_positions: Any = None,
                      target_past_k: Sequence[torch.Tensor] | None = None,
                      target_past_v: Sequence[torch.Tensor] | None = None,
                      target_past_positions: Any = None, target_past_visible: Any = None,
                      cross_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
                      cross_scale: float = 1.0, cross_head_mask: Sequence[bool] | None = None,
                      knobs: Mapping[str, Any] | None = None,
                      weights: Mapping[str, torch.Tensor] | None = None,
                      collect: bool = True, event_sink: Any = None,
                      event_ctx: Mapping[str, Any] | None = None,
                      source_causal: bool = False, cross_causal: bool = False,
                      _dropout_state: Mapping[str, Any] | None = None) -> CrossResult:
        gen = self._cross_gen(
            source_ids, source_visible=source_visible, source_positions=source_positions,
            target_ids=target_ids, target_visible=target_visible, target_positions=target_positions,
            target_past_k=target_past_k, target_past_v=target_past_v,
            target_past_positions=target_past_positions, target_past_visible=target_past_visible,
            cross_kv=cross_kv, cross_scale=cross_scale, cross_head_mask=cross_head_mask,
            knobs=knobs, weights=weights, collect=collect, event_sink=event_sink, event_ctx=event_ctx,
            source_causal=source_causal, cross_causal=cross_causal, _dropout_state=_dropout_state,
        )
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    def start_cross_forward(self, source_ids: torch.Tensor, **kwargs) -> ForwardContinuation:
        step_state = kwargs.pop("step_state", {"index": 0, "metrics": bool(kwargs.pop("step_metrics", False))})
        kwargs["step_addresses"] = True
        kwargs["step_state"] = step_state
        gen = self._cross_gen(source_ids, **kwargs)
        return ForwardContinuation(gen, meta={"mode": "cross", "arch_mode": self.arch_mode})

    # Compatibility surface for shared registries/inspectors (legacy generation is gated).
    def forward(self, ids: torch.Tensor, pos: torch.Tensor, *, source_ids: torch.Tensor | None = None,
                source_visible: Any = None, source_positions: Any = None,
                target_visible: Any = None, target_positions: Any = None,
                logits: str = "all", grad_embeds: bool = False, knobs: Mapping[str, Any] | None = None,
                event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                weights: Mapping[str, torch.Tensor] | None = None, **kwargs):
        from .model import ForwardOut
        if self.arch_mode == "encoder_decoder" and source_ids is not None:
            src = source_ids
            sp = source_positions
            sv = source_visible
            tgt = ids
            res = self.forward_cross(src, source_visible=sv, source_positions=sp, target_ids=tgt,
                                     target_visible=target_visible, target_positions=target_positions or pos,
                                     knobs=knobs, event_sink=event_sink, event_ctx=event_ctx, weights=weights)
            out = res.decoder
            return ForwardOut(out.logits[:, -1] if logits == "last" else out.logits, out.h, out.hf,
                              [t[0] if isinstance(t, tuple) else t for t in out.self_k_layers],
                              [t[1] if isinstance(t, tuple) else t for t in out.self_v_layers])
        src_ids = ids if source_ids is None else source_ids
        sv = source_visible if source_ids is not None else kwargs.get("key_visible")
        sp = source_positions if source_positions is not None else pos
        enc = self.forward_encode(src_ids, sv, sp, knobs=knobs, weights=weights,
                                  event_sink=event_sink, event_ctx=event_ctx,
                                  collect=False)
        lg = enc.logits[:, -1] if logits == "last" else (None if logits == "none" else enc.logits)
        return ForwardOut(lg, enc.h, enc.hf,
                          [k.permute(0, 2, 1, 3) for k in enc.k_layers],
                          [v.permute(0, 2, 1, 3) for v in enc.v_layers])

    def _forward_sequence(self, ids: torch.Tensor, pos: torch.Tensor, **kwargs):
        if self.arch_mode == "encoder_decoder" and kwargs.get("source_ids") is not None:
            source_ids = kwargs.pop("source_ids")
            step_addresses = kwargs.pop("step_addresses", True)
            step_state = {"index": 0, "metrics": bool(kwargs.pop("step_metrics", False))}
            res = yield from self._cross_gen(
                source_ids, target_ids=ids, source_positions=kwargs.get("source_positions"),
                source_visible=kwargs.get("source_visible"), target_visible=kwargs.get("key_visible"),
                target_positions=pos, cross_scale=kwargs.get("cross_scale", 1.0),
                cross_head_mask=kwargs.get("cross_head_mask"), knobs=kwargs.get("knobs"),
                weights=kwargs.get("weights"), collect=False, step_addresses=step_addresses,
                step_state=step_state, event_sink=kwargs.get("event_sink"), event_ctx=kwargs.get("event_ctx"),
            )
            from .model import ForwardOut
            out = res.decoder
            return ForwardOut(out.logits, out.h, out.hf, out.self_k_layers, out.self_v_layers)
        src_ids = kwargs.pop("source_ids", None) or ids
        step_state = {"index": 0, "metrics": bool(kwargs.pop("step_metrics", False))}
        step_addresses = kwargs.pop("step_addresses", True)
        res = yield from self._encode_gen(
            src_ids, kwargs.get("source_visible", kwargs.get("key_visible")),
            kwargs.get("source_positions", pos), knobs=kwargs.get("knobs"), weights=kwargs.get("weights"),
            collect=False, step_addresses=step_addresses, step_state=step_state,
            event_sink=kwargs.get("event_sink"), event_ctx=kwargs.get("event_ctx"),
        )
        from .model import ForwardOut
        return ForwardOut(res.logits, res.h, res.hf,
                          [k.permute(0, 2, 1, 3) for k in res.k_layers],
                          [v.permute(0, 2, 1, 3) for v in res.v_layers])

    def start_forward(self, ids: torch.Tensor, pos: torch.Tensor, **kwargs) -> ForwardContinuation:
        kwargs.setdefault("step_addresses", True)
        gen = self._forward_sequence(ids, pos, **kwargs)
        return ForwardContinuation(gen, meta={"mode": "forward"})

    def final_logits(self, h: torch.Tensor) -> torch.Tensor:
        hf = self.norm_forward(h, self.W["encoder.norm.weight"], eps=self.knobs["rms_eps"],
                               enabled=self.knobs["final_norm"])
        return (hf @ self.U.T) * float(self.knobs.get("unembed_scale", 1.0))

    def validate_positions_for_context(self, ctx: list[dict], pos_offset: int = 0) -> None:
        return None

    def interface_contract(self) -> dict[str, Any]:
        return {
            "configuration": {
                "family": self.family, "model_type": self.cfg.get("model_type"),
                "profile": self.variant_profile, "arch_mode": self.arch_mode,
                "source_vocab_size": self.Vs, "target_vocab_size": self.Vt,
                "source_attention": "bidirectional",
                "target_attention": "causal" if self.arch_mode == "encoder_decoder" else None,
                "cross_attention_layers": self.decoder_L if self.arch_mode == "encoder_decoder" else 0,
                "shifted_targets": self.arch_mode == "encoder_decoder",
                "position_scheme": "rope", "supports_rope": True, "supports_gate": True,
                "encoder_layers": self.L, "decoder_layers": self.decoder_L,
                "layer_max_positions": {"source": self.SourceP, "target": self.TargetP},
            },
            "shapes": {
                "d_model": self.d, "heads": self.H, "kv_heads": self.Hkv, "head_dim": self.dh,
                "layers": self.L, "decoder_layers": self.decoder_L, "ff": self.ff,
                "source_vocab": self.Vs, "target_vocab": self.Vt,
            },
            "weights": {"tensor_count": len(self.W), "params": self.param_count(),
                        "tied_source_embeddings": self.tied_source,
                        "tied_target_embeddings": self.tied_target,
                        "separate_source_target_spaces": self.arch_mode == "encoder_decoder"},
            "graph_operations": {
                "hookable": True, "layer_plan": self.graph_plan(),
                "operations": ["encoder_embed", "encoder_self_attention", "encoder_norm", "encoder_logits"]
                + (["decoder_embed", "decoder_self_attention", "decoder_cross_attention",
                    "decoder_mlp", "decoder_norm", "decoder_logits"] if self.decoder_L else []),
            },
            "cache": {
                "kind": "separate_source_cross_target_caches",
                "source": "bidirectional encoder memory + encoder self KV",
                "cross": "per-decoder-layer source K/V for cross-attention",
                "target": "causal decoder self-attention KV",
                "separate": True, "encoder_layers": self.L, "decoder_layers": self.decoder_L,
            },
            "edits": {"workspace_scoped": True, "weight_edits": True, "interventions": True,
                      "source_span_mask": True, "cross_attention_scale": True,
                      "cross_head_ablation": True},
            "gradients": {"autograd": True, "trainable": sorted(self.W)},
            "modality": {"supported": ["text"], "detail": "text-only source->target cross transformer"},
            "stop_policy": {
                "eos_token_ids": list(self.cfg_summary.get("eos_token_ids") or []),
                "generation": self.arch_mode == "encoder_decoder",
                "disabled_actions": [] if self.arch_mode == "encoder_decoder" else
                ["generate", "causal_target_decode", "teacher_forcing", "causal_generation"],
            },
            "cross": {
                "enabled": True, "arch_mode": self.arch_mode,
                "source_attention": "bidirectional",
                "target_attention": "causal" if self.arch_mode == "encoder_decoder" else None,
                "supports_generation": self.arch_mode == "encoder_decoder",
                "supports_masked_token_loss": True,
                "config": copy.deepcopy(self.cross),
            },
            "moe": {"enabled": False, "reason": "cross_arch_no_moe"},
        }

    def architecture(self) -> dict:
        d, H, Hkv, dh, ff, L, Ld, V = self.d, self.H, self.Hkv, self.dh, self.ff, self.L, self.decoder_L, self.V

        def sum_prefix(prefix: str) -> int:
            return sum(int(v.numel()) for k, v in self.W.items() if k.startswith(prefix))

        enc_attn = sum(sum_prefix(f"encoder.layers.{i}.self_attn.") for i in range(L))
        enc_mlp = sum(sum_prefix(f"encoder.layers.{i}.mlp.") for i in range(L))
        enc_norms = sum(sum_prefix(f"encoder.layers.{i}.") - sum_prefix(f"encoder.layers.{i}.self_attn.") - sum_prefix(f"encoder.layers.{i}.mlp.") for i in range(L))
        dec_self = sum(sum_prefix(f"decoder.layers.{j}.self_attn.") for j in range(Ld))
        dec_cross = sum(sum_prefix(f"decoder.layers.{j}.cross_attn.") for j in range(Ld))
        dec_mlp = sum(sum_prefix(f"decoder.layers.{j}.mlp.") for j in range(Ld))
        dec_norms = sum(sum_prefix(f"decoder.layers.{j}.") - sum_prefix(f"decoder.layers.{j}.self_attn.") - sum_prefix(f"decoder.layers.{j}.cross_attn.") - sum_prefix(f"decoder.layers.{j}.mlp.") for j in range(Ld))
        embed = sum_prefix("encoder.embed_tokens.")
        head = sum_prefix("encoder.lm_head.")
        target_embed = sum_prefix("decoder.embed_tokens.")
        target_head = sum_prefix("decoder.lm_head.")
        final_norm = sum_prefix("encoder.norm.") + sum_prefix("decoder.norm.")
        total = self.param_count()
        total_layers = L + Ld
        per_layer_attn = (enc_attn + dec_self + dec_cross) // max(1, total_layers)
        per_layer_mlp = (enc_mlp + dec_mlp) // max(1, total_layers)
        per_layer_norms = (enc_norms + dec_norms) // max(1, total_layers)
        kv_bytes = 2 * L * Hkv * dh * 4
        target_kv_bytes = 2 * Ld * Hkv * dh * 4
        cross_kv_bytes = 2 * Ld * Hkv * dh * 4
        return dict(
            name=self.name, family=self.family, model_type=self.cfg.get("model_type"),
            adapter_id=self.adapter_id, profile=self.variant_profile, variant=copy.deepcopy(self.variant_config),
            d_model=d, n_heads=H, n_kv_heads=Hkv, d_head=dh, d_ff=ff,
            n_layers=total_layers, n_encoder_layers=L, n_decoder_layers=Ld, vocab=min(self.Vs, self.Vt or self.Vs),
            source_vocab_size=self.Vs, target_vocab_size=self.Vt,
            tied_embeddings=self.tied, tie_policy="tied per side" if self.tied else "untied source/target",
            tie_policy_detail={"source": "tied" if self.tied_source else "untied",
                               "target": ("tied" if self.tied_target else "untied") if Ld else None},
            position_scheme="rope", supports_rope=True, supports_gate=True,
            norm_kind="rmsnorm", norm_placement="pre", dropout_policy="eval_disabled",
            activation=str(self.knobs.get("act_fn", "silu")),
            layer_windows=[None] * L, tokenizer_template=self.tokenizer_template,
            effective_context_limit=self.effective_position_limit,
            params=dict(
                embedding=embed, unembedding=head + target_embed + target_head,
                source_embedding=embed, source_output_head=head,
                target_embedding=target_embed, target_output_head=target_head,
                encoder_attention=enc_attn, decoder_self_attention=dec_self,
                decoder_cross_attention=dec_cross,
                attention_per_layer=per_layer_attn, mlp_per_layer=per_layer_mlp,
                mlp=enc_mlp + dec_mlp, norms_per_layer=per_layer_norms,
                per_layer=per_layer_attn + per_layer_mlp + per_layer_norms,
                all_layers=enc_attn + enc_mlp + enc_norms + dec_self + dec_cross + dec_mlp + dec_norms,
                final_norm=final_norm, total=total,
            ),
            moe={"enabled": False, "resident": total, "active": total},
            flops_per_token=2 * (total - embed - head - target_embed - target_head),
            kv_bytes_per_token_fp32=kv_bytes + target_kv_bytes + cross_kv_bytes,
            kv_bytes_per_token_if_mha=2 * total_layers * H * dh * 4,
            kv_breakdown={"encoder_self_bytes": kv_bytes, "cross_source_kv_bytes": cross_kv_bytes,
                          "decoder_self_bytes": target_kv_bytes, "separate_caches": True},
            max_position_embeddings=self.P, rope_theta=self.knobs.get("rope_theta"),
            sample_tensor="encoder.layers.0.self_attn.q_proj.weight",
            cross={"enabled": True, "arch_mode": self.arch_mode,
                   "source_attention": "bidirectional",
                   "target_attention": "causal" if Ld else None,
                   "enc_layers": L, "dec_layers": Ld,
                   "source_vocab_size": self.Vs, "target_vocab_size": self.Vt,
                   "shifted_targets": Ld > 0, "mask_token_id": self.mask_token_id,
                   "supports_generation": self.arch_mode == "encoder_decoder",
                   "position_axes": {"source": "source_positions [0..Ts-1]", "target": "target_positions [0..Tt-1]" if Ld else None},
                   "source_output_head": "encoder.lm_head.weight" if not self.tied_source else "encoder.embed_tokens.weight (tied)",
                   "target_output_head": (("decoder.lm_head.weight" if not self.tied_target else "decoder.embed_tokens.weight (tied)") if Ld else None),
                   "cache_kinds": ["source_encoder_memory", "cross_source_kv" if Ld else None, "target_self_kv" if Ld else None],
                   "config": copy.deepcopy(self.cross)},
        )


# ---------------------------------------------------------------- engine helpers
def _tok_info(tok: Any, tid: int) -> dict[str, Any]:
    try:
        return {"id": int(tid), "text": tok.text(int(tid)), "piece": tok.piece(int(tid)),
                "special": tok.piece(int(tid)) in getattr(tok, "special", {})}
    except Exception:
        return {"id": int(tid), "text": str(tid), "piece": str(tid), "special": False}


def _softmax_np(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.detach().float(), dim=-1)


def _top_tokens(tok: Any, logits_row: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    p = _softmax_np(logits_row)
    kk = min(k, int(p.numel()))
    vals, idx = torch.topk(p, kk)
    out = []
    for val, tid in zip(vals.tolist(), idx.tolist()):
        info = _tok_info(tok, int(tid))
        out.append({"id": info["id"], "text": info["text"], "piece": info["piece"], "p": float(val)})
    return out


def _nll_per_position(logits: torch.Tensor, labels: Sequence[int] | torch.Tensor) -> torch.Tensor:
    # logits [B, T, V]; labels length T (same batch=1 in workbench)
    lf = logits.float()
    lab = torch.as_tensor(labels, dtype=torch.long)
    if lab.ndim == 1:
        lab = lab[None, :].expand(lf.shape[0], -1)
    logp = torch.log_softmax(lf, -1)
    nll = -logp.gather(-1, lab.clamp(min=0)[..., None]).squeeze(-1)
    valid = (lab >= 0) & (lab < lf.shape[-1])
    return torch.where(valid, nll, torch.full_like(nll, float("nan")))


def _loss_payload(tok: Any, logits: torch.Tensor, labels: Sequence[int], selected: Sequence[bool],
                  *, kind: str, selection_mode: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    nll = _nll_per_position(logits, labels)[0]  # [T]
    lab = [int(x) for x in labels]
    T = len(lab)
    sel = [bool(x) for x in selected]
    for i in range(T):
        if i >= len(sel) or not sel[i] or lab[i] < 0 or not math.isfinite(float(nll[i])):
            if i < len(sel):
                sel[i] = False
    sel_idx = [i for i in range(T) if i < len(sel) and sel[i]]
    per = []
    for i in range(T):
        top = _top_tokens(tok, logits[0, i], 5) if i < logits.shape[1] else []
        target = _tok_info(tok, lab[i]) if 0 <= lab[i] < 10_000_000 else {"id": lab[i], "text": "", "piece": "", "special": False}
        per.append({
            "position": i,
            "selected": bool(i < len(sel) and sel[i]),
            "loss": float(nll[i]) if math.isfinite(float(nll[i])) else None,
            "target_id": lab[i],
            "target_text": target["text"],
            "predicted": top[0] if top else None,
            "top": top,
        })
    vals = [float(nll[i]) for i in sel_idx]
    mean = (sum(vals) / len(vals)) if vals else None
    all_vals = [float(nll[i]) for i in range(T) if math.isfinite(float(nll[i]))]
    out = {
        "kind": kind,
        "selection": {
            "mode": selection_mode,
            "selected_positions": sel_idx,
            "selected_count": len(sel_idx),
            "total_positions": T,
            "excluded_positions": [i for i in range(T) if i not in set(sel_idx)],
            "uses_only_selected_positions": True,
            "note": "mean is computed only from selected positions; unselected positions contribute zero weight and are shown for comparison",
        },
        "per_position": per,
        "mean": mean,
        "sum": sum(vals) if vals else None,
        "count": len(vals),
        "all_position_mean": (sum(all_vals) / len(all_vals)) if all_vals else None,
        "formula": f"{kind} mean = sum(loss at selected positions) / count; selected positions {sel_idx}",
        "labels": {
            "selected": "positions included in the masked loss",
            "derived": "loss= -log softmax(logits)[target] computed in Python (nats)",
        },
    }
    if extra:
        for k, v in extra.items():
            out[k] = copy.deepcopy(v)
    return out


class CrossEngine:
    """Per-workspace cross workbench: caches, interventions, stepping and results."""

    def __init__(self, model: CrossModel, tok: Any):
        self.model = model
        self.tok = tok
        self.lock = threading.RLock()
        self.source_cache: dict[str, Any] | None = None
        self.cross_cache: dict[str, Any] | None = None
        self.target_cache: dict[str, Any] | None = None
        self.interventions: dict[str, Any] = self._default_interventions()
        self.source_stats = {"hits": 0, "misses": 0, "invalidations": 0, "last_invalidated_reason": None}
        self.cross_stats = {"hits": 0, "misses": 0, "invalidations": 0, "last_invalidated_reason": None}
        self.target_stats = {"hits": 0, "misses": 0, "invalidations": 0, "last_invalidated_reason": None,
                             "self_kv_reused": 0, "logit_recomputes": 0}
        self.continuation: ForwardContinuation | None = None
        self.continuation_meta: dict[str, Any] | None = None
        self.step_trace: list[dict[str, Any]] = []
        self.step_status = "idle"
        self.step_result_summary: dict[str, Any] | None = None
        self.step_started_at: float | None = None
        self.last_result: dict[str, Any] | None = None

    @staticmethod
    def _default_interventions() -> dict[str, Any]:
        return {
            "source_span": None,
            "source_hidden_positions": [],
            "cross_scale": 1.0,
            "cross_head_mask": None,
        }

    def weights_key(self) -> str:
        return f"{self.model.version}:{self.model.knobs_signature()}"

    def close(self) -> None:
        with self.lock:
            self.cancel_step("workspace_closed")

    # ------------------------------------------------------------ interventions
    def _parse_cross_head_mask(self, raw: Any) -> list[bool] | None:
        if raw is None:
            return None
        H = self.model.H
        if isinstance(raw, str):
            s = raw.strip()
            if s == "" or s.lower() == "none":
                return None
            parts = [p.strip() for p in s.split(",") if p.strip()]
            disabled = set()
            for p in parts:
                if not p.isdigit():
                    raise _err("invalid_request", "disabled_cross_heads must be a comma-separated list of head indices",
                               field="disabled_cross_heads", value=raw)
                disabled.add(int(p))
            if any(h < 0 or h >= H for h in disabled):
                raise _err("invalid_request", f"head index out of range [0, {H})", field="disabled_cross_heads", value=raw)
            return [h not in disabled for h in range(H)]
        if isinstance(raw, list):
            if len(raw) == H and all(isinstance(x, bool) for x in raw):
                return [bool(x) for x in raw]
            if all(_is_int(x) for x in raw):
                disabled = set(int(x) for x in raw)
                if any(h < 0 or h >= H for h in disabled):
                    raise _err("invalid_request", f"head index out of range [0, {H})",
                               field="disabled_cross_heads", value=raw)
                return [h not in disabled for h in range(H)]
        raise _err("invalid_request",
                   "cross_head_mask must be a list of booleans (enabled) or disabled head indices; alias disabled_cross_heads",
                   field="cross_head_mask", value=raw)

    def _parse_interventions(self, body: Mapping[str, Any], *, use_base: bool = False) -> dict[str, Any]:
        if use_base:
            out = self._default_interventions()
        else:
            out = copy.deepcopy(self.interventions)
        changed_fields: list[str] = []
        source_span = body.get("source_span", body.get("source_mask_span"))
        if "source_span" in body or "source_mask_span" in body or use_base:
            if source_span is None:
                span = None
            else:
                if (not isinstance(source_span, (list, tuple)) or len(source_span) != 2
                        or not all(_is_int(x) for x in source_span) or any(int(x) < 0 for x in source_span)
                        or int(source_span[0]) > int(source_span[1])):
                    if not use_base:
                        raise _err("invalid_request", "source_span must be null or [start, end] non-negative integers with start <= end",
                                   field="source_span", value=source_span)
                    span = None
                else:
                    span = [int(source_span[0]), int(source_span[1])] if int(source_span[0]) < int(source_span[1]) else None
            if out.get("source_span") != span:
                changed_fields.append("source_span")
            out["source_span"] = span
        hidden = body.get("source_hidden_positions")
        if "source_hidden_positions" in body or use_base:
            if hidden is None:
                hid = []
            elif isinstance(hidden, list) and all(_is_int(x) and int(x) >= 0 for x in hidden):
                hid = sorted(set(int(x) for x in hidden))
            elif use_base:
                hid = []
            else:
                raise _err("invalid_request", "source_hidden_positions must be a list of non-negative integers",
                           field="source_hidden_positions", value=hidden)
            if out.get("source_hidden_positions") != hid:
                changed_fields.append("source_hidden_positions")
            out["source_hidden_positions"] = hid
        if "cross_scale" in body or use_base:
            raw = body.get("cross_scale")
            if raw is None:
                scale = 1.0 if use_base else float(out.get("cross_scale", 1.0))
            elif not _finite(raw) or float(raw) < 0 or float(raw) > 16:
                if use_base:
                    scale = 1.0
                else:
                    raise _err("invalid_request", "cross_scale must be a finite number in [0, 16]",
                               field="cross_scale", value=raw)
            else:
                scale = float(raw)
            if abs(float(out.get("cross_scale", 1.0)) - scale) > 1e-12:
                changed_fields.append("cross_scale")
            out["cross_scale"] = scale
        hm_key = "cross_head_mask" if "cross_head_mask" in body else ("disabled_cross_heads" if "disabled_cross_heads" in body else None)
        if hm_key is not None or use_base:
            if use_base:
                mask = None
            elif hm_key is not None:
                mask = self._parse_cross_head_mask(body.get(hm_key))
            else:
                mask = out.get("cross_head_mask")
            if out.get("cross_head_mask") != mask:
                changed_fields.append("cross_head_mask")
            out["cross_head_mask"] = mask
        if use_base:
            changed_fields = []
        return {"value": out, "changed_fields": changed_fields}

    def applied_interventions_public(self) -> dict[str, Any]:
        iv = copy.deepcopy(self.interventions)
        hm = iv.get("cross_head_mask")
        enabled = [True] * self.model.H if hm is None else [bool(x) for x in hm]
        disabled = [i for i, x in enumerate(enabled) if not x]
        return {
            "source_span": iv.get("source_span"),
            "source_hidden_positions": iv.get("source_hidden_positions") or [],
            "cross_scale": float(iv.get("cross_scale", 1.0)),
            "cross_head_mask": hm,
            "enabled_heads": enabled,
            "disabled_heads": disabled,
            "identity": (iv.get("source_span") is None and not (iv.get("source_hidden_positions") or [])
                         and abs(float(iv.get("cross_scale", 1.0)) - 1.0) < 1e-12 and hm is None),
            "binding": "applied intervention state is scoped to this workspace and invalidated on model swap",
        }

    def apply_interventions(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_interventions(body, use_base=False)
            before = copy.deepcopy(self.interventions)
            self.interventions = parsed["value"]
            changed = self.interventions != before
            if changed:
                self.cancel_step("intervention_applied")
            return {
                "interventions": self.applied_interventions_public(),
                "applied_fields": parsed["changed_fields"] if changed else [],
                "changed": bool(changed),
            }

    def reset_interventions(self) -> dict[str, Any]:
        with self.lock:
            before = copy.deepcopy(self.interventions)
            self.interventions = self._default_interventions()
            changed = before != self.interventions
            if changed:
                self.cancel_step("interventions_reset")
            return {"interventions": self.applied_interventions_public(), "changed": bool(changed)}

    # ------------------------------------------------------------ cache helpers
    def _source_key(self, ids: list[int], visible: list[bool], positions: list[float]) -> str:
        return _json_digest({"kind": "source", "weights": self.weights_key(), "arch": self.model.arch_mode,
                             "ids": ids, "visible": visible, "positions": positions})

    def _cross_key(self, source_key: str) -> str:
        return _json_digest({"kind": "cross_kv", "source": source_key, "weights": self.weights_key(),
                             "layers": self.model.decoder_L})

    def _ensure_source(self, ids: torch.Tensor, visible: torch.Tensor, positions: torch.Tensor,
                       *, use_cache: bool = True, force_recompute: bool = False) -> tuple[EncoderResult, dict[str, Any]]:
        ids_l = [[int(x) for x in ids[0].tolist()]]
        vis_l = [[bool(x) for x in visible[0].tolist()]]
        pos_l = [float(x) for x in positions.tolist()]
        key = self._source_key(ids_l[0], vis_l[0], pos_l)
        flags = {"hit": False, "invalidated": False, "key": key, "reason": None,
                 "had_cache": self.source_cache is not None}
        if (use_cache and not force_recompute and self.source_cache is not None
                and self.source_cache.get("key") == key and self.source_cache.get("weights") == self.weights_key()):
            self.source_stats["hits"] += 1
            flags["hit"] = True
            return self.source_cache["result"], flags
        if self.source_cache is not None and self.source_cache.get("key") != key:
            self.source_stats["invalidations"] += 1
            reason = ("source_ids_changed" if self.source_cache.get("ids") != ids_l[0] else
                      ("source_mask_or_padding_changed" if self.source_cache.get("visible") != vis_l[0] else
                       ("source_positions_changed" if self.source_cache.get("positions") != pos_l else "weights_or_knobs_changed")))
            self.source_stats["last_invalidated_reason"] = reason
            flags["invalidated"] = True
            flags["reason"] = reason
        if not flags["hit"]:
            self.source_stats["misses"] += 1
        with torch.no_grad():
            res = self.model.forward_encode(ids, visible, positions, collect=True)
        self.source_cache = {
            "key": key, "weights": self.weights_key(), "ids": ids_l[0], "visible": vis_l[0],
            "positions": pos_l, "result": res, "written_at": time.time(),
        }
        return res, flags

    def _ensure_cross(self, source_res: EncoderResult, source_flags: Mapping[str, Any],
                      source_key: str, *, use_cache: bool = True) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        if self.model.decoder_L <= 0:
            return [], {"hit": False, "invalidated": False, "key": None, "reason": None, "had_cache": False,
                        "reason_unavailable": "encoder_only"}
        key = self._cross_key(str(source_flags.get("key") or source_key))
        flags = {"hit": False, "invalidated": False, "key": key, "reason": None,
                 "had_cache": self.cross_cache is not None}
        if (use_cache and self.cross_cache is not None and self.cross_cache.get("key") == key
                and self.cross_cache.get("weights") == self.weights_key()):
            self.cross_stats["hits"] += 1
            flags["hit"] = True
            return self.cross_cache["kv"], flags
        if self.cross_cache is not None and self.cross_cache.get("key") != key:
            self.cross_stats["invalidations"] += 1
            reason = "source_changed" if not source_flags.get("hit") else "weights_or_knobs_changed"
            self.cross_stats["last_invalidated_reason"] = reason
            flags["invalidated"] = True
            flags["reason"] = reason
        if flags["invalidated"] and self.target_cache is not None:
            # Cross-attention output feeds later decoder layers, so cached
            # decoder self K/V and logits computed under the old source are
            # dependent on cross attention and must be discarded too. The
            # cache objects/counters stay separate (target-only edits never
            # touch source/cross caches).
            self._invalidate_target_cache("source_changed" if not source_flags.get("hit") else "weights_or_knobs_changed")
        if not flags["hit"]:
            self.cross_stats["misses"] += 1
        with torch.no_grad():
            kv = self.model.compute_cross_kv(source_res.hf)
        self.cross_cache = {"key": key, "source_key": source_key, "weights": self.weights_key(), "kv": kv,
                            "written_at": time.time()}
        return kv, flags

    def _source_cache_bytes(self) -> int:
        if self.source_cache is None:
            return 0
        r: EncoderResult = self.source_cache["result"]
        return (int(r.h.numel() * 4) + int(r.hf.numel() * 4)
                + sum(int(k[0].numel() * 4 + k[1].numel() * 4) for k in [] )
                + sum(int(k.numel() * 4) + int(v.numel() * 4) for k, v in zip(r.k_layers, r.v_layers))
                + int(r.logits.numel() * 4))

    def _cross_cache_bytes(self) -> int:
        if self.cross_cache is None:
            return 0
        return sum(int(k.numel() * 4) + int(v.numel() * 4) for k, v in self.cross_cache["kv"])

    def _target_cache_bytes(self) -> int:
        if self.target_cache is None:
            return 0
        return sum(int(k.numel() * 4) + int(v.numel() * 4)
                   for k, v in zip(self.target_cache.get("k", []), self.target_cache.get("v", [])))

    def cache_summary(self, *, source_flags: Mapping[str, Any] | None = None,
                      cross_flags: Mapping[str, Any] | None = None,
                      target_flags: Mapping[str, Any] | None = None) -> dict[str, Any]:
        sf = source_flags or {}; cf = cross_flags or {}; tf = target_flags or {}
        sc = self.source_cache; cc = self.cross_cache; tc = self.target_cache
        return {
            "separate": True,
            "separate_kinds": ["source_encoder_memory", "cross_source_kv", "target_self_kv"],
            "source": {
                "kind": "encoder_memory_and_self_kv",
                "present": sc is not None,
                "key": sc.get("key") if sc else None,
                "keys": list(sc.get("ids") or []) if sc else [],
                "visible": list(sc.get("visible") or []) if sc else [],
                "positions": list(sc.get("positions") or []) if sc else [],
                "layers": self.model.L,
                "tokens": len(sc.get("ids") or []) if sc else 0,
                "bytes": self._source_cache_bytes(),
                "hits": self.source_stats["hits"], "misses": self.source_stats["misses"],
                "invalidations": self.source_stats["invalidations"],
                "last_invalidated_reason": self.source_stats["last_invalidated_reason"],
                "hit_this_call": bool(sf.get("hit")),
                "invalidated_this_call": bool(sf.get("invalidated")),
                "invalidation_reason_this_call": sf.get("reason"),
                "note": "bidirectional encoder memory + encoder KV; invalidated when source ids, source visibility/mask, source positions or weights change",
            },
            "cross": {
                "kind": "cross_attention_source_kv",
                "present": cc is not None,
                "available": self.model.decoder_L > 0,
                "key": cc.get("key") if cc else None,
                "source_key": cc.get("source_key") if cc else None,
                "decoder_layers": self.model.decoder_L,
                "kv_heads": self.model.Hkv,
                "source_tokens": len(sc.get("ids") or []) if sc else 0,
                "bytes": self._cross_cache_bytes(),
                "hits": self.cross_stats["hits"], "misses": self.cross_stats["misses"],
                "invalidations": self.cross_stats["invalidations"],
                "last_invalidated_reason": self.cross_stats["last_invalidated_reason"],
                "hit_this_call": bool(cf.get("hit")),
                "invalidated_this_call": bool(cf.get("invalidated")),
                "invalidation_reason_this_call": cf.get("reason"),
                "note": "separate per-decoder-layer K/V projections of source memory; invalidated by source changes without clearing target self cache",
            },
            "target": {
                "kind": "decoder_causal_self_kv",
                "present": tc is not None,
                "available": self.model.decoder_L > 0,
                "prefix_tokens": len(tc.get("ids") or []) if tc else 0,
                "ids": list(tc.get("ids") or []) if tc else [],
                "visible": list(tc.get("visible") or []) if tc else [],
                "positions": list(tc.get("positions") or []) if tc else [],
                "decoder_layers": self.model.decoder_L,
                "bytes": self._target_cache_bytes(),
                "hits": self.target_stats["hits"], "misses": self.target_stats["misses"],
                "invalidations": self.target_stats["invalidations"],
                "self_kv_reused": self.target_stats["self_kv_reused"],
                "logit_recomputes": self.target_stats["logit_recomputes"],
                "last_invalidated_reason": self.target_stats["last_invalidated_reason"],
                "hit_this_call": bool(tf.get("hit")),
                "reused_tokens_this_call": int(tf.get("reused_tokens", 0)),
                "computed_tokens_this_call": int(tf.get("computed_tokens", 0)),
                "invalidated_this_call": bool(tf.get("invalidated")),
                "invalidation_reason_this_call": tf.get("reason"),
                "note": "decoder causal self-attention K/V cache only; separate from source/cross caches and invalidated on target prefix, weight or source changes (later decoder layers consume cross-attention output)",
            },
        }

    def clear_caches(self, reason: str = "user_clear") -> dict[str, Any]:
        with self.lock:
            had = self.source_cache is not None or self.cross_cache is not None or self.target_cache is not None
            if had:
                self.source_stats["invalidations"] += 1
                self.cross_stats["invalidations"] += 1
                if self.model.decoder_L:
                    self.target_stats["invalidations"] += 1
                self.source_stats["last_invalidated_reason"] = reason
                self.cross_stats["last_invalidated_reason"] = reason
                self.target_stats["last_invalidated_reason"] = reason
            self.source_cache = None; self.cross_cache = None; self.target_cache = None
            self.cancel_step("caches_cleared")
            return {"cleared": bool(had), "reason": reason, "caches": self.cache_summary()}

    # ------------------------------------------------------------ request parse
    def _tokenize_ids(self, body: Mapping[str, Any], text_key: str, ids_key: str, vocab: int,
                      label: str, *, required: bool = False) -> tuple[list[int] | None, str]:
        raw_ids = body.get(ids_key)
        text = body.get(text_key)
        if raw_ids is not None:
            if not isinstance(raw_ids, list) or not all(_is_int(x) for x in raw_ids):
                raise _err("invalid_request", f"{ids_key} must be a list of integers", field=ids_key, value=raw_ids)
            ids = [int(x) for x in raw_ids]
            if any(x < 0 or x >= vocab for x in ids):
                raise _err("invalid_request", f"{ids_key} entries must be in [0, {vocab}) for the {label} token space",
                           field=ids_key, value=raw_ids, vocab_size=vocab)
            if not ids and required:
                raise _err("invalid_request", f"{label} input cannot be empty", field=ids_key, reason="empty_input")
            return ids, str(text) if isinstance(text, str) else self.tok.decode(ids)
        if isinstance(text, str):
            ids = [int(x) for x in self.tok.encode(text)]
            if len(ids) == 0 and required:
                raise _err("invalid_request", f"{label} text encodes to zero tokens", field=text_key, reason="empty_input")
            if len(ids) == 0 and raw_ids is None and text == "":
                return [], ""
            if any(x < 0 or x >= vocab for x in ids):
                raise _err("invalid_request", f"{label} text produced token ids outside [0, {vocab})",
                           field=text_key, reason="token_out_of_vocab")
            return ids, text
        if required:
            raise _err("invalid_request", f"{label} input requires {text_key} or {ids_key}",
                       reason="missing_input", field=text_key)
        return None, ""

    def _parse_common(self, body: Mapping[str, Any], *, require_target: bool = False) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object")
        if (self.model.arch_mode == "encoder_decoder" and "target" in body
                and "target_text" not in body and "target_ids" not in body):
            # convenience aliases
            body = {**body, "target_text": body["target"]}
        if "text" in body and "source_text" not in body and "source_ids" not in body:
            body = {**body, "source_text": body["text"]}
        if "query" in body and "target_query" not in body:
            body = {**body, "target_query": body["query"]}
        if "disabled_heads" in body and "disabled_cross_heads" not in body:
            body = {**body, "disabled_cross_heads": body["disabled_heads"]}
        source_req = True
        src_ids, src_text = self._tokenize_ids(body, "source_text", "source_ids", self.model.Vs, "source",
                                               required=source_req)
        assert src_ids is not None
        src_ids = list(src_ids)
        if len(src_ids) > CROSS_MAX_TOKENS:
            raise _err("invalid_request", f"source length {len(src_ids)} exceeds workbench limit {CROSS_MAX_TOKENS}",
                       field="source_text", reason="too_long", max_tokens=CROSS_MAX_TOKENS)
        pad_id = self.model.cfg.get("pad_token_id")
        if not _is_int(pad_id) or int(pad_id) < 0 or int(pad_id) >= max(self.model.Vs, self.model.Vt or 1):
            pad_id = getattr(self.tok, "eos_id", 0)
        pad_id = int(pad_id)
        pad_tokens = body.get("source_pad_tokens", body.get("pad_tokens", 0)) or 0
        if not _is_int(pad_tokens) or pad_tokens < 0 or pad_tokens > CROSS_MAX_PAD:
            raise _err("invalid_request", f"source_pad_tokens must be an integer in [0, {CROSS_MAX_PAD}]",
                       field="source_pad_tokens", value=pad_tokens)
        pad_tokens = int(pad_tokens)
        if pad_tokens:
            src_ids = src_ids + [pad_id] * pad_tokens
        Ts = len(src_ids)
        pad_mask = [False] * Ts
        if pad_tokens:
            for i in range(Ts - pad_tokens, Ts):
                pad_mask[i] = True
        raw_pad_pos = body.get("source_pad_positions")
        if raw_pad_pos is not None:
            if not isinstance(raw_pad_pos, list) or not all(_is_int(x) and 0 <= int(x) < Ts for x in raw_pad_pos):
                raise _err("invalid_request", f"source_pad_positions must be indices in [0, {Ts})",
                           field="source_pad_positions", value=raw_pad_pos)
            for x in raw_pad_pos:
                pad_mask[int(x)] = True
        src_positions = body.get("source_positions")
        if src_positions is not None:
            if (not isinstance(src_positions, list) or len(src_positions) != Ts
                    or not all(_finite(x) and float(x) >= 0 for x in src_positions)):
                raise _err("invalid_request", f"source_positions must have {Ts} finite non-negative numbers",
                           field="source_positions")
            src_pos_list = [float(x) for x in src_positions]
        else:
            src_pos_list = [float(i) for i in range(Ts)]
        # MLM corruption positions
        mask_pos = body.get("mask_positions", [])
        if mask_pos is None:
            mask_pos = []
        if not isinstance(mask_pos, list) or not all(_is_int(x) and 0 <= int(x) < Ts for x in mask_pos):
            raise _err("invalid_request", f"mask_positions must be indices in [0, {Ts})",
                       field="mask_positions", value=mask_pos)
        mask_pos = sorted(set(int(x) for x in mask_pos))
        input_ids = list(src_ids)
        mask_tid = self.model.mask_token_id
        if mask_tid < 0 or mask_tid >= self.model.Vs:
            mask_tid = pad_id % max(1, self.model.Vs)
        for i in mask_pos:
            input_ids[i] = int(mask_tid)

        target: dict[str, Any] | None = None
        target_ids = None
        if self.model.arch_mode == "encoder_decoder":
            explicit_in = body.get("target_input_ids")
            explicit_lab = body.get("target_labels")
            raw_tids = body.get("target_ids")
            ttext = body.get("target_text")
            if "target" in body and "target_text" not in body and "target_ids" not in body:
                ttext = body.get("target")
            if explicit_in is not None or explicit_lab is not None:
                if explicit_in is None or explicit_lab is None:
                    raise _err("invalid_request", "target_input_ids and target_labels must be provided together",
                               field="target_input_ids")
                t_in, _ = self._tokenize_ids({"target_input_ids": explicit_in}, "target_text", "target_input_ids",
                                            self.model.Vt, "target", required=True)
                t_lab, _ = self._tokenize_ids({"target_labels": explicit_lab}, "target_text", "target_labels",
                                             self.model.Vt, "target", required=True)
                assert t_in is not None and t_lab is not None
                if len(t_in) != len(t_lab):
                    raise _err("invalid_request", "target_input_ids and target_labels must have equal length",
                               input_length=len(t_in), label_length=len(t_lab))
                if len(t_in) > CROSS_MAX_TARGET_TOKENS:
                    raise _err("invalid_request", f"target length exceeds limit {CROSS_MAX_TARGET_TOKENS}",
                               reason="too_long", max_tokens=CROSS_MAX_TARGET_TOKENS)
                target_ids = None
                t_in_ids, t_lab_ids = list(t_in), list(t_lab)
                t_text = str(ttext) if isinstance(ttext, str) else ""
            else:
                if raw_tids is not None:
                    full, t_text = self._tokenize_ids(body, "target_text", "target_ids", self.model.Vt, "target",
                                                      required=False)
                    assert full is not None
                elif isinstance(ttext, str) and ttext != "":
                    full, t_text = self._tokenize_ids(body, "target_text", "target_ids", self.model.Vt, "target",
                                                      required=False)
                    assert full is not None
                else:
                    full, t_text = None, ""
                if full is None:
                    target_ids = []
                    after_shift = None
                else:
                    target_ids = list(full)
                    if len(target_ids) > CROSS_MAX_TARGET_TOKENS + 1:
                        raise _err("invalid_request", f"target length exceeds limit {CROSS_MAX_TARGET_TOKENS}",
                                   reason="too_long", max_tokens=CROSS_MAX_TARGET_TOKENS)
                    after_shift = target_ids
                if require_target and (after_shift is None or len(after_shift) < 2):
                    raise _err("invalid_request",
                               "encoder-decoder teacher forcing needs a target sequence of at least 2 tokens (inputs=target[:-1], labels=target[1:])",
                               field="target_text", reason="target_too_short", token_count=len(after_shift or []))
                if after_shift is not None and len(after_shift) >= 2:
                    t_in_ids = target_ids[:-1]
                    t_lab_ids = target_ids[1:]
                else:
                    t_in_ids, t_lab_ids = [], []
            if t_in_ids:
                Tt = len(t_in_ids)
                t_pad = body.get("target_pad_positions", [])
                if t_pad is None:
                    t_pad = []
                if not isinstance(t_pad, list) or not all(_is_int(x) and 0 <= int(x) < Tt for x in t_pad):
                    raise _err("invalid_request", f"target_pad_positions must be indices in [0, {Tt})",
                               field="target_pad_positions", value=t_pad)
                t_pad_mask = [False] * Tt
                for x in t_pad:
                    t_pad_mask[int(x)] = True
                t_vis = body.get("target_visible")
                if t_vis is not None:
                    if not isinstance(t_vis, list) or len(t_vis) != Tt or not all(isinstance(x, bool) for x in t_vis):
                        raise _err("invalid_request", f"target_visible must be {Tt} booleans", field="target_visible")
                    t_visible = [bool(x) and not t_pad_mask[i] for i, x in enumerate(t_vis)]
                else:
                    t_visible = [not x for x in t_pad_mask]
                tpos = body.get("target_positions")
                if tpos is not None:
                    if (not isinstance(tpos, list) or len(tpos) != Tt
                            or not all(_finite(x) and float(x) >= 0 for x in tpos)):
                        raise _err("invalid_request", f"target_positions must have {Tt} finite non-negative numbers",
                                   field="target_positions")
                    t_pos_list = [float(x) for x in tpos]
                else:
                    t_pos_list = [float(i) for i in range(Tt)]
                target = {
                    "input_ids": list(t_in_ids), "labels": list(t_lab_ids),
                    "full_ids": list(after_shift) if after_shift is not None else None,
                    "text": t_text, "visible": t_visible, "pad_mask": t_pad_mask,
                    "positions": t_pos_list, "shifted": explicit_in is None,
                }
            else:
                target = {"input_ids": [], "labels": [], "full_ids": target_ids or [], "text": t_text,
                          "visible": [], "pad_mask": [], "positions": [], "shifted": explicit_in is None}

        # loss selection fields
        loss_selection = body.get("loss_selection", body.get("loss_mode", "auto"))
        if not isinstance(loss_selection, str) or loss_selection not in ("auto", "masked", "all", "span", "selected"):
            raise _err("invalid_request", "loss_selection must be auto, masked, all, span or selected",
                       field="loss_selection", value=loss_selection)
        loss_positions = body.get("loss_positions")
        if loss_positions is not None and (not isinstance(loss_positions, list) or not all(_is_int(x) for x in loss_positions)):
            raise _err("invalid_request", "loss_positions must be a list of integers", field="loss_positions",
                       value=loss_positions)
        loss_positions = None if loss_positions is None else [int(x) for x in loss_positions]
        loss_span = body.get("loss_span")
        if loss_span is not None:
            if (not isinstance(loss_span, (list, tuple)) or len(loss_span) != 2
                    or not all(_is_int(x) and int(x) >= 0 for x in loss_span) or int(loss_span[0]) > int(loss_span[1])):
                raise _err("invalid_request", "loss_span must be [start, end] non-negative integers with start <= end",
                           field="loss_span", value=loss_span)
            loss_span = [int(loss_span[0]), int(loss_span[1])]
        loss_mask = body.get("loss_mask")
        if loss_mask is not None and (not isinstance(loss_mask, list) or not all(isinstance(x, bool) for x in loss_mask)):
            raise _err("invalid_request", "loss_mask must be a list of booleans", field="loss_mask")
        if isinstance(loss_mask, list):
            loss_mask = [bool(x) for x in loss_mask]

        # intervention parsing from body (with optional use_applied fallback)
        use_applied = body.get("use_applied_interventions")
        if use_applied is None:
            use_applied = not any(k in body for k in (
                "source_span", "source_mask_span", "source_hidden_positions",
                "cross_scale", "cross_head_mask", "disabled_cross_heads", "disabled_heads",
            ))
        if use_applied and not any(k in body for k in (
            "source_span", "source_mask_span", "source_hidden_positions",
            "cross_scale", "cross_head_mask", "disabled_cross_heads", "disabled_heads",
        )):
            iv = copy.deepcopy(self.interventions)
        else:
            base_for_parse = copy.deepcopy(self.interventions)
            # Start from identity unless fields explicitly omitted should inherit applied.
            # Explicit workbench drafts send all intervention fields; for partial drafts
            # keep existing applied values for unspecified fields.
            parsed = self._parse_interventions({**{k: base_for_parse.get(k) for k in ()}, **dict(body)}, use_base=False)
            iv = parsed["value"]
        span = iv.get("source_span")
        hidden_pos = list(iv.get("source_hidden_positions") or [])
        hidden_mask = [False] * Ts
        if span is not None:
            a, b = int(span[0]), int(span[1])
            if a > Ts or b > Ts:
                raise _err("invalid_request", f"source_span {span} is outside source length {Ts}",
                           field="source_span", value=span, source_tokens=Ts)
            for i in range(a, min(b, Ts)):
                hidden_mask[i] = True
        for x in hidden_pos:
            if int(x) >= Ts:
                raise _err("invalid_request", f"source_hidden_positions entry {x} is outside source length {Ts}",
                           field="source_hidden_positions", value=hidden_pos, source_tokens=Ts)
            hidden_mask[int(x)] = True
        visible = [not pad_mask[i] and not hidden_mask[i] for i in range(Ts)]
        if not any(visible):
            raise _err("invalid_request", "source visibility mask hides every source token; leave at least one visible token",
                       field="source_span", reason="no_visible_source")
        ids_t = torch.tensor([input_ids], dtype=torch.long)
        vis_t = torch.tensor([visible], dtype=torch.bool)
        pos_t = torch.tensor(src_pos_list, dtype=torch.float32)
        # target query
        target_query = body.get("target_query", body.get("query_position"))
        Tt = len(target["input_ids"]) if target else 0
        if target is not None and Tt > 0:
            if target_query is None:
                target_query = Tt - 1
            if not _is_int(target_query) or int(target_query) < 0 or int(target_query) >= Tt:
                raise _err("invalid_request", f"target_query must be an integer in [0, {Tt})",
                           field="target_query", value=target_query, target_tokens=Tt)
            target_query = int(target_query)
        else:
            target_query = None
        attn_layer = body.get("attn_layer", 0)
        attn_head = body.get("attn_head", 0)
        cross_layer = body.get("cross_layer", attn_layer)
        self_layer = body.get("self_layer", attn_layer)
        for name, val, hi in (("attn_layer", attn_layer, max(1, self.model.decoder_L or self.model.L)),
                              ("self_layer", self_layer, max(1, self.model.decoder_L or self.model.L)),
                              ("cross_layer", cross_layer, max(1, self.model.decoder_L or 1)),
                              ("attn_head", attn_head, self.model.H)):
            if not _is_int(val) or int(val) < 0:
                raise _err("invalid_request", f"{name} must be a non-negative integer", field=name, value=val)
        if int(attn_head) >= self.model.H:
            raise _err("invalid_request", f"attn_head must be in [0, {self.model.H})", field="attn_head", value=attn_head)
        if int(self_layer) >= max(1, self.model.decoder_L):
            raise _err("invalid_request", f"self_layer must be in [0, {max(1, self.model.decoder_L)})",
                       field="self_layer", value=self_layer)
        if int(cross_layer) >= max(1, self.model.decoder_L):
            raise _err("invalid_request", f"cross_layer must be in [0, {max(1, self.model.decoder_L)})",
                       field="cross_layer", value=cross_layer)
        return {
            "source_text": src_text, "source_ids": src_ids, "source_input_ids": input_ids,
            "source_pad_mask": pad_mask, "source_pad_positions": [i for i, x in enumerate(pad_mask) if x],
            "source_hidden_mask": hidden_mask,
            "source_hidden_positions": [i for i, x in enumerate(hidden_mask) if x],
            "source_visible": visible, "source_positions": src_pos_list,
            "source_ids_t": ids_t, "source_visible_t": vis_t, "source_positions_t": pos_t,
            "mask_positions": mask_pos, "mask_token_id": mask_tid, "pad_token_id": pad_id,
            "target": target, "target_query": target_query,
            "loss_selection": loss_selection, "loss_positions": loss_positions,
            "loss_span": loss_span, "loss_mask": loss_mask,
            "interventions": iv, "interventions_public": self._interventions_public(iv),
            "attn_layer": int(attn_layer), "attn_head": int(attn_head),
            "self_layer": int(self_layer), "cross_layer": int(cross_layer),
            "weights_key": self.weights_key(),
        }

    def _interventions_public(self, iv: Mapping[str, Any]) -> dict[str, Any]:
        hm = iv.get("cross_head_mask")
        enabled = [True] * self.model.H if hm is None else [bool(x) for x in hm]
        return {
            "source_span": copy.deepcopy(iv.get("source_span")),
            "source_hidden_positions": list(iv.get("source_hidden_positions") or []),
            "cross_scale": float(iv.get("cross_scale", 1.0)),
            "cross_head_mask": copy.deepcopy(hm),
            "enabled_heads": enabled,
            "disabled_heads": [i for i, x in enumerate(enabled) if not x],
            "cross_attention_available": self.model.decoder_L > 0,
            "identity": (iv.get("source_span") is None
                         and not (iv.get("source_hidden_positions") or [])
                         and abs(float(iv.get("cross_scale", 1.0)) - 1.0) < 1e-12 and hm is None),
        }

    def _selected_loss(self, parsed: Mapping[str, Any], *, kind: str) -> tuple[list[bool], str]:
        if kind == "encoder":
            T = len(parsed["source_input_ids"]); pad = parsed["source_pad_mask"]
            mask_positions = list(parsed["mask_positions"])
            mode = str(parsed["loss_selection"])
            if parsed["loss_positions"] is not None:
                selected_set = set(x for x in parsed["loss_positions"] if 0 <= x < T)
                mode = "selected"
            elif mode == "selected":
                raise _err("invalid_request", "loss_selection=selected requires loss_positions",
                           field="loss_positions", reason="missing_loss_positions")
            elif mode == "span":
                span = parsed["loss_span"]
                if span is None:
                    raise _err("invalid_request", "loss_selection=span requires loss_span",
                               field="loss_span", reason="missing_loss_span")
                selected_set = set(range(min(T, int(span[0])), min(T, int(span[1]))))
            elif mode == "all":
                selected_set = set(range(T))
            elif mode == "masked":
                if parsed["loss_mask"] is not None:
                    selected_set = {i for i, v in enumerate(parsed["loss_mask"][:T]) if v}
                elif mask_positions:
                    selected_set = set(mask_positions)
                else:
                    selected_set = set()
            else:  # auto
                if parsed["loss_mask"] is not None:
                    selected_set = {i for i, v in enumerate(parsed["loss_mask"][:T]) if v}
                elif mask_positions:
                    selected_set = set(mask_positions)
                elif parsed["loss_span"] is not None:
                    selected_set = set(range(min(T, int(parsed["loss_span"][0])), min(T, int(parsed["loss_span"][1]))))
                else:
                    selected_set = set(range(T))
            selected = [i in selected_set and not bool(pad[i]) for i in range(T)]
            return selected, mode
        # decoder target loss over shifted label positions
        target = parsed["target"] or {"input_ids": [], "pad_mask": []}
        T = len(target.get("input_ids") or []); pad = target.get("pad_mask") or [False] * T
        mode = str(parsed["loss_selection"])
        if parsed["loss_positions"] is not None:
            selected_set = set(x for x in parsed["loss_positions"] if 0 <= x < T)
            mode = "selected"
        elif parsed["loss_mask"] is not None:
            selected_set = {i for i, v in enumerate(parsed["loss_mask"][:T]) if v}
            if mode == "auto":
                mode = "masked"
        elif mode == "selected":
            raise _err("invalid_request", "loss_selection=selected requires loss_positions",
                       field="loss_positions", reason="missing_loss_positions")
        elif mode == "span":
            span = parsed["loss_span"]
            if span is None:
                raise _err("invalid_request", "loss_selection=span requires loss_span",
                           field="loss_span", reason="missing_loss_span")
            selected_set = set(range(min(T, int(span[0])), min(T, int(span[1]))))
        elif mode == "masked":
            if parsed["loss_positions"] is not None:
                selected_set = set(x for x in parsed["loss_positions"] if 0 <= x < T)
            elif parsed["loss_mask"] is not None:
                selected_set = {i for i, v in enumerate(parsed["loss_mask"][:T]) if v}
            elif parsed["mask_positions"]:
                selected_set = set(x for x in parsed["mask_positions"] if 0 <= x < T)
            else:
                selected_set = {i for i in range(T) if not pad[i]}
        elif mode == "all":
            selected_set = set(range(T))
        else:  # auto
            if parsed["loss_positions"] is not None:
                selected_set = set(x for x in parsed["loss_positions"] if 0 <= x < T)
            elif parsed["loss_span"] is not None:
                selected_set = set(range(min(T, int(parsed["loss_span"][0])), min(T, int(parsed["loss_span"][1]))))
            elif parsed["mask_positions"]:
                # When MLM mask positions were given but no target selection, default all
                # shifted target positions; encoder masked loss is still reported separately.
                selected_set = set(range(T))
            else:
                selected_set = set(range(T))
        selected = [i in selected_set and not bool(pad[i]) for i in range(T)]
        return selected, mode

    # ------------------------------------------------------------- run / inspect
    def _run_forward(self, parsed: Mapping[str, Any], iv: Mapping[str, Any], *,
                     use_source_cache: bool = True, use_cross_cache: bool = True,
                     cross_kv_override: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
                     force_source_recompute: bool = False,
                     collect_target: bool = True) -> dict[str, Any]:
        src_res, src_flags = self._ensure_source(
            parsed["source_ids_t"], parsed["source_visible_t"], parsed["source_positions_t"],
            use_cache=use_source_cache, force_recompute=force_source_recompute,
        )
        cross_flags = {"hit": False, "invalidated": False, "key": None, "reason": None, "had_cache": False}
        kv = cross_kv_override
        if self.model.decoder_L:
            if kv is None:
                kv, cross_flags = self._ensure_cross(src_res, src_flags, str(src_flags["key"]),
                                                     use_cache=use_cross_cache)
        dec = None
        if self.model.decoder_L and parsed["target"] is not None and len(parsed["target"]["input_ids"]) > 0:
            t = parsed["target"]
            ids_t = torch.tensor([t["input_ids"]], dtype=torch.long)
            vis_t = torch.tensor([t["visible"]], dtype=torch.bool)
            pos_t = torch.tensor(t["positions"], dtype=torch.float32)
            with torch.no_grad():
                dec = self.model.forward_decode(
                    ids_t, src_res.hf, parsed["source_visible_t"], target_visible=vis_t,
                    target_positions=pos_t, cross_kv=kv,
                    cross_scale=float(iv.get("cross_scale", 1.0)),
                    cross_head_mask=iv.get("cross_head_mask"), collect=True,
                )
        return {"source": src_res, "decoder": dec, "source_flags": src_flags,
                "cross_flags": cross_flags, "cross_kv": kv}

    def _source_payload(self, parsed: Mapping[str, Any], enc: EncoderResult, *,
                        attn_layer: int, attn_head: int, loss_info: dict[str, Any] | None = None) -> dict[str, Any]:
        tok = self.tok
        Ts = len(parsed["source_ids"])
        layer = min(max(0, attn_layer), max(0, self.model.L - 1))
        head = min(max(0, attn_head), self.model.H - 1)
        tokens = []
        for i in range(Ts):
            orig = _tok_info(tok, parsed["source_ids"][i])
            inp = _tok_info(tok, parsed["source_input_ids"][i])
            tokens.append({
                "index": i, "id": parsed["source_ids"][i], "input_id": parsed["source_input_ids"][i],
                "text": orig["text"], "piece": orig["piece"], "special": orig["special"],
                "input_text": inp["text"], "pad": bool(parsed["source_pad_mask"][i]),
                "hidden_span": bool(parsed["source_hidden_mask"][i]),
                "visible": bool(parsed["source_visible"][i]),
                "masked_input": i in set(parsed["mask_positions"]),
                "position": parsed["source_positions"][i],
            })
        pattern = enc.patterns[layer][0, head].detach().cpu() if enc.patterns else torch.zeros(0, 0)
        pat_disp = pattern[:64, :64]
        memory_norms = enc.hf[0].detach().float().norm(dim=-1).cpu().tolist()
        layer_norms = [r[0].detach().float().norm(dim=-1).cpu().tolist() for r in enc.resid_post]
        attn_norms = [a[0].detach().float().norm(dim=-1).cpu().tolist() for a in enc.attn_out]
        mlp_norms = [m[0].detach().float().norm(dim=-1).cpu().tolist() for m in enc.mlp_out]
        top_logits = []
        for i in range(Ts):
            top_logits.append({
                "position": i, "top": _top_tokens(tok, enc.logits[0, i], 5),
                "target": _tok_info(tok, parsed["source_ids"][i]),
                "masked_input": i in set(parsed["mask_positions"]),
            })
        return {
            "text": parsed["source_text"], "ids": list(parsed["source_ids"]),
            "input_ids": list(parsed["source_input_ids"]),
            "positions": list(parsed["source_positions"]),
            "visible": list(parsed["source_visible"]),
            "pad_mask": list(parsed["source_pad_mask"]),
            "hidden_mask": list(parsed["source_hidden_mask"]),
            "masked_positions": list(parsed["mask_positions"]),
            "mask_token_id": int(parsed["mask_token_id"]),
            "pad_token_id": int(parsed["pad_token_id"]),
            "vocab_size": self.model.Vs,
            "attention_type": "bidirectional",
            "tokens": tokens,
            "tokens_truncated": Ts > 64,
            "self_attention": {
                "layer": layer, "head": head, "layers": self.model.L, "heads": self.model.H,
                "matrix": pat_disp.detach().float().tolist(),
                "shape": [int(pattern.shape[0]), int(pattern.shape[1])],
                "displayed_shape": [int(pat_disp.shape[0]), int(pat_disp.shape[1])],
                "truncated": bool(pattern.shape[0] > 64 or pattern.shape[1] > 64),
                "mask": "bidirectional over visible source tokens (no causal future mask)",
                "row_sums": pattern.sum(-1).tolist(),
                "future_visible": True,
            },
            "memory": {
                "shape": list(enc.hf.shape),
                "norms": memory_norms,
                "layer_resid_norms": layer_norms,
                "layer_attn_norms": attn_norms,
                "layer_mlp_norms": mlp_norms,
                "layers": self.model.L,
                "head": "encoder.lm_head.weight" if "encoder.lm_head.weight" in self.model.W else "encoder.embed_tokens.weight (tied)",
                "top": top_logits,
                "digest": _tensor_digest(enc.hf),
            },
            "loss": loss_info,
            "labels": {
                "memory": "derived from Python encoder final hidden state; column heights are norms",
                "attention": "authoritative Python bidirectional self-attention pattern for selected layer/head",
            },
        }

    def _target_payload(self, parsed: Mapping[str, Any], dec: DecoderResult | None, *,
                        self_layer: int, cross_layer: int, attn_head: int,
                        loss_info: dict[str, Any] | None) -> dict[str, Any] | None:
        target = parsed["target"]
        if target is None:
            return None
        tok = self.tok
        Tt = len(target["input_ids"]); Ts = len(parsed["source_ids"])
        if Tt == 0:
            return {"exists": False, "tokens": [], "text": target.get("text") or "",
                    "note": "no target tokens", "vocab_size": self.model.Vt,
                    "causal_target": True}
        assert dec is not None
        self_l = min(max(0, self_layer), max(0, self.model.decoder_L - 1))
        cross_l = min(max(0, cross_layer), max(0, self.model.decoder_L - 1))
        head = min(max(0, attn_head), self.model.H - 1)
        tokens = []
        for i in range(Tt):
            inp = _tok_info(tok, target["input_ids"][i])
            lab = _tok_info(tok, target["labels"][i])
            tokens.append({
                "index": i, "id": target["input_ids"][i], "label_id": target["labels"][i],
                "text": inp["text"], "piece": inp["piece"], "special": inp["special"],
                "label_text": lab["text"], "label_piece": lab["piece"],
                "pad": bool(target["pad_mask"][i]), "visible": bool(target["visible"][i]),
                "position": target["positions"][i],
            })
        self_pat = dec.self_patterns[self_l][0, head].detach().cpu()
        cross_pat = dec.cross_patterns[cross_l][0, head].detach().cpu()
        self_disp = self_pat[:48, :48]
        cross_disp = cross_pat[:48, :48]
        q = parsed["target_query"]
        if q is None:
            q = Tt - 1
        q = min(max(0, q), Tt - 1)
        cross_by_layer = []
        for j in range(self.model.decoder_L):
            pats = dec.cross_patterns[j][0].detach().float().cpu()  # [H,Tt,Ts]
            masked_keys = [k for k in range(Ts) if not parsed["source_visible"][k]]
            cross_by_layer.append({
                "layer": j,
                "query": q,
                "heads": [[round(float(v), 7) for v in pats[h, q, :min(Ts, 64)].tolist()]
                          for h in range(self.model.H)],
                "head_norms": [float(pats[h, q, :].norm()) for h in range(self.model.H)],
                "row_sum": [float(pats[h, q, :].sum()) for h in range(self.model.H)],
                "masked_keys": masked_keys,
                "q_norm": float(dec.cross_q_layers[j][0, q].detach().float().norm()),
                "k_norms": [float(dec.cross_k_layers[j][0, :, k].detach().float().norm()) for k in range(Ts)],
                "v_norms": [float(dec.cross_v_layers[j][0, :, k].detach().float().norm()) for k in range(Ts)],
                "q_per_head": [float(dec.cross_q_layers[j][0, q, h].detach().float().norm()) for h in range(self.model.H)],
                "k_per_key_head": [[float(dec.cross_k_layers[j][0, hkv, k].detach().float().norm())
                                    for k in range(Ts)] for hkv in range(self.model.Hkv)],
                "v_per_key_head": [[float(dec.cross_v_layers[j][0, hkv, k].detach().float().norm())
                                    for k in range(Ts)] for hkv in range(self.model.Hkv)],
            })
        top_logits = []
        for i in range(Tt):
            top_logits.append({
                "position": i, "target_position_for_shift": i + 1,
                "input": _tok_info(tok, target["input_ids"][i]),
                "label": _tok_info(tok, target["labels"][i]),
                "top": _top_tokens(tok, dec.logits[0, i], 5),
                "loss": float(_nll_per_position(dec.logits[:, i:i + 1], [target["labels"][i]])[0, 0])
                if 0 <= target["labels"][i] < self.model.Vt else None,
            })
        return {
            "exists": True, "text": target.get("text") or "",
            "input_ids": list(target["input_ids"]), "labels": list(target["labels"]),
            "full_ids": list(target.get("full_ids") or []),
            "shifted": bool(target.get("shifted")),
            "shift_rule": "decoder_input_ids = target[:-1]; labels = target[1:] (teacher forcing)" if target.get("shifted") else "explicit target_input_ids/target_labels",
            "vocab_size": self.model.Vt, "positions": list(target["positions"]),
            "pad_mask": list(target["pad_mask"]), "visible": list(target["visible"]),
            "tokens": tokens, "tokens_truncated": Tt > 48,
            "query_position": q,
            "causal_target": True,
            "self_attention": {
                "layer": self_l, "head": head, "layers": self.model.decoder_L, "heads": self.model.H,
                "matrix": self_disp.detach().float().tolist(),
                "shape": [int(self_pat.shape[0]), int(self_pat.shape[1])],
                "displayed_shape": [int(self_disp.shape[0]), int(self_disp.shape[1])],
                "truncated": bool(self_pat.shape[0] > 48 or self_pat.shape[1] > 48),
                "mask": "causal target keys <= query position and target visibility",
                "row_sums": self_pat.sum(-1).tolist(), "future_visible": False,
            },
            "cross_attention": {
                "layer": cross_l, "head": head, "layers": self.model.decoder_L, "heads": self.model.H,
                "matrix": cross_disp.detach().float().tolist(),
                "shape": [int(cross_pat.shape[0]), int(cross_pat.shape[1])],
                "displayed_shape": [int(cross_disp.shape[0]), int(cross_disp.shape[1])],
                "truncated": bool(cross_pat.shape[0] > 48 or cross_pat.shape[1] > 48),
                "mask": "rectangular [target queries, source keys]; hidden/pad source keys masked",
                "shape_kind": "rectangular", "future_visible": True,
                "row_sums": cross_pat.sum(-1).tolist(),
                "by_layer": cross_by_layer,
                "query": q,
                "selected": cross_pat[q].detach().float().tolist() if q < cross_pat.shape[0] else [],
                "q_source": "decoder hidden state -> cross_attn.q_proj",
                "k_v_source": "encoder memory -> per-decoder-layer cross_attn.k_proj/v_proj (separate cache)",
            },
            "logits_top": top_logits,
            "loss": loss_info,
            "residual_norms": {
                "after_self": [r[0].detach().float().norm(dim=-1).cpu().tolist() for r in dec.resid_after_self],
                "after_cross": [r[0].detach().float().norm(dim=-1).cpu().tolist() for r in dec.resid_after_cross],
                "post": [r[0].detach().float().norm(dim=-1).cpu().tolist() for r in dec.resid_post],
            },
            "labels_note": {
                "cross": "authoritative Python rectangular cross-attention (Q from decoder, K/V from source memory)",
                "self": "authoritative Python causal target self-attention",
                "shifted": "teacher forcing shifts targets by one token",
            },
        }

    def _loss_bundle(self, parsed: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        enc: EncoderResult = result["source"]
        dec: DecoderResult | None = result["decoder"]
        trainable_enc_labels = list(parsed["source_ids"])
        enc_selected, enc_mode = self._selected_loss(parsed, kind="encoder")
        enc_loss = _loss_payload(self.tok, enc.logits, trainable_enc_labels, enc_selected,
                                 kind="encoder_masked_token", selection_mode=enc_mode,
                                 extra={"labels_name": "original source token ids (before <mask> corruption)",
                                        "masked_input_positions": list(parsed["mask_positions"]),
                                        "mask_token_id": int(parsed["mask_token_id"])})
        main_loss = enc_loss
        encdec_target_loss = None
        if self.model.arch_mode == "encoder_decoder" and parsed["target"] is not None and len(parsed["target"]["input_ids"]) > 0:
            assert dec is not None
            t_sel, t_mode = self._selected_loss(parsed, kind="target")
            encdec_target_loss = _loss_payload(
                self.tok, dec.logits, parsed["target"]["labels"], t_sel,
                kind="target_shifted_teacher_forced", selection_mode=t_mode,
                extra={"shift_rule": "labels = target_ids[1:]; decoder inputs = target_ids[:-1]",
                       "target_pad_positions": [i for i, x in enumerate(parsed["target"]["pad_mask"]) if x]})
            main_loss = encdec_target_loss
        return main_loss, (enc_loss if main_loss is not enc_loss else None)

    def _result_from_forward(self, parsed: Mapping[str, Any], result: Mapping[str, Any],
                             *, source_flags: Mapping[str, Any], cross_flags: Mapping[str, Any],
                             target_flags: Mapping[str, Any] | None = None) -> dict[str, Any]:
        main_loss, extra_enc_loss = self._loss_bundle(parsed, result)
        enc: EncoderResult = result["source"]
        dec: DecoderResult | None = result["decoder"]
        iv_pub = self._interventions_public(parsed["interventions"])
        source_payload = self._source_payload(
            parsed, enc, attn_layer=parsed["self_layer"] if self.model.arch_mode == "encoder" else parsed["attn_layer"],
            attn_head=parsed["attn_head"],
            loss_info=extra_enc_loss if self.model.arch_mode == "encoder_decoder" else main_loss,
        )
        target_payload = self._target_payload(
            parsed, dec, self_layer=parsed["self_layer"], cross_layer=parsed["cross_layer"],
            attn_head=parsed["attn_head"], loss_info=main_loss if self.model.arch_mode == "encoder_decoder" else None,
        )
        # memory bridge / graph coordinates for the 3D view
        graph = {
            "arch_mode": self.model.arch_mode,
            "encoder_layers": self.model.L, "decoder_layers": self.model.decoder_L,
            "source_tokens": len(parsed["source_ids"]),
            "target_tokens": len(parsed["target"]["input_ids"]) if parsed["target"] else 0,
            "cross_attention_available": self.model.decoder_L > 0,
            "intervention": iv_pub,
            "caches": self.cache_summary(source_flags=source_flags, cross_flags=cross_flags, target_flags=target_flags),
            "source_memory_norms": source_payload["memory"]["norms"],
            "source_visible": list(parsed["source_visible"]),
            "target_query": parsed["target_query"],
            "residual_norms": target_payload.get("residual_norms") if target_payload else None,
            "cross_by_layer": target_payload.get("cross_attention", {}).get("by_layer") if target_payload else None,
            "selected_layer": parsed["cross_layer"], "selected_head": parsed["attn_head"],
            "separate_branches": ["encoder_residual", "decoder_self_residual", "decoder_cross_residual", "decoder_mlp_residual"],
        }
        return {
            "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
            "available": True, "mode": self.model.arch_mode,
            "interventions": iv_pub,
            "source": source_payload,
            "target": target_payload,
            "loss": main_loss,
            "encoder_loss": extra_enc_loss,
            "losses": {
                "encoder_masked": extra_enc_loss if self.model.arch_mode == "encoder_decoder" else main_loss,
                "target_shifted": main_loss if self.model.arch_mode == "encoder_decoder" else None,
                "main_kind": "target_shifted_teacher_forced" if self.model.arch_mode == "encoder_decoder" and dec is not None else "encoder_masked_token",
            },
            "caches": self.cache_summary(source_flags=source_flags, cross_flags=cross_flags, target_flags=target_flags),
            "graph": graph,
            "loss_selection": {
                "requested": parsed["loss_selection"],
                "positions": parsed["loss_positions"],
                "span": parsed["loss_span"],
                "mask_positions": parsed["mask_positions"],
                "selected_positions": main_loss["selection"]["selected_positions"],
                "selected_count": main_loss["selection"]["selected_count"],
                "uses_only_selected_positions": True,
            },
            "labels": {
                "source": "authoritative Python cross-attention/encoder calculations",
                "target": "teacher-forced shifted target logits computed in Python" if self.model.arch_mode == "encoder_decoder" else "encoder-only: no decoder, target prompt or causal generation",
                "loss": "masked loss uses only selected positions; loss = mean NLL in nats",
                "derived": "norm summaries, row sums and displayed matrices are derived from Python tensors",
                "caches": "source, cross-KV and target-self caches are separate Python stores; source edits invalidate source/cross (and dependent target decoder cache); target-only edits invalidate target cache only",
                "untrained": "active model may be randomly initialized and untrained; outputs and gradients are real math, not useful language",
            },
        }

    def inspect(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body, require_target=False)
            with torch.no_grad():
                res = self._run_forward(parsed, parsed["interventions"])
            out = self._result_from_forward(parsed, res, source_flags=res["source_flags"],
                                            cross_flags=res["cross_flags"])
            self.last_result = {"mode": out["mode"], "hash": _json_digest({"src": parsed["source_ids"],
                                                                           "loss": out["loss"]["mean"]})}
            return out

    def compare(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body, require_target=False)
            base_iv = self._default_interventions()
            edit_iv = copy.deepcopy(parsed["interventions"])
            edited_parsed = {**parsed, "interventions": edit_iv}
            with torch.no_grad():
                base_res = self._run_forward({**parsed, "interventions": base_iv}, base_iv)
            base_out = self._result_from_forward({**parsed, "interventions": base_iv}, base_res,
                                                 source_flags=base_res["source_flags"],
                                                 cross_flags=base_res["cross_flags"])
            with torch.no_grad():
                edit_res = self._run_forward(edited_parsed, edit_iv)
            edit_out = self._result_from_forward(edited_parsed, edit_res,
                                                 source_flags=edit_res["source_flags"],
                                                 cross_flags=edit_res["cross_flags"])
            b_enc: EncoderResult = base_res["source"]; e_enc: EncoderResult = edit_res["source"]
            b_dec: DecoderResult | None = base_res["decoder"]; e_dec: DecoderResult | None = edit_res["decoder"]
            comparison: dict[str, Any] = {
                "baseline_interventions": self._interventions_public(base_iv),
                "intervention": self._interventions_public(edit_iv),
                "changed": bool(edit_iv != base_iv),
                "loss": {
                    "baseline": base_out["loss"]["mean"], "intervention": edit_out["loss"]["mean"],
                    "delta": (None if (base_out["loss"]["mean"] is None or edit_out["loss"]["mean"] is None)
                              else float(edit_out["loss"]["mean"]) - float(base_out["loss"]["mean"])),
                    "selected_positions": base_out["loss"]["selection"]["selected_positions"],
                },
                "source_logits_max_abs_diff": float((b_enc.logits - e_enc.logits).abs().max()) if b_enc.logits.numel() else 0.0,
                "encoder_memory_max_abs_diff": float((b_enc.hf - e_enc.hf).abs().max()) if b_enc.hf.numel() else 0.0,
                "why_encoder_memory_changed": ("source span hidden from bidirectional encoder keys" if
                                               (edit_iv.get("source_span") is not None or (edit_iv.get("source_hidden_positions") or []))
                                               else "source intervention did not change encoder visibility"),
            }
            if b_dec is not None and e_dec is not None:
                diff = (b_dec.logits - e_dec.logits).abs()
                comparison["target"] = {
                    "logits_max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
                    "logits_mean_abs_diff": float(diff.mean()) if diff.numel() else 0.0,
                    "per_position_max_abs_diff": [float(v) for v in diff.amax(dim=-1).reshape(-1).tolist()],
                    "cross_pattern": self._pattern_diff(b_dec, e_dec, parsed["cross_layer"], parsed["attn_head"]),
                    "self_pattern_max_abs_diff": float((b_dec.self_patterns[parsed["self_layer"]]
                                                        - e_dec.self_patterns[parsed["self_layer"]]).abs().max())
                    if b_dec.self_patterns else 0.0,
                    "source_kv_unchanged_under_output_intervention": bool(
                        edit_iv.get("source_span") is None and not (edit_iv.get("source_hidden_positions") or [])
                        and abs(float(edit_iv.get("cross_scale", 1.0)) - 1.0) >= 0.0
                        and torch.allclose(b_dec.cross_k_layers[0], e_dec.cross_k_layers[0])),
                }
                comparison["predictions"] = self._prediction_diff(b_dec, e_dec, parsed["target"])
            if base_out["target"] and edit_out["target"]:
                comparison["token_changes"] = self._token_changes(base_out, edit_out)
            revision_stamp = {
                "model_revision": getattr(self, "_model_revision", None),
                "state_revision": getattr(self, "_state_revision", None),
                "compute_revision": getattr(self, "_compute_revision", None),
                "model_version": self.model.version,
            }
            return {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "baseline": base_out, "intervention": edit_out,
                "comparison": comparison,
                "revision": revision_stamp,
                "labels": {
                    "compare": "baseline and intervention are both real Python forward passes; deltas are derived",
                    "intervention": "source span masking, cross-attention output scaling and cross head ablation are applied at real model boundaries",
                },
            }

    @staticmethod
    def _pattern_diff(a: DecoderResult, b: DecoderResult, layer: int, head: int) -> dict[str, Any]:
        if not a.cross_patterns:
            return {"available": False}
        pa = a.cross_patterns[layer][0, head].detach().float()
        pb = b.cross_patterns[layer][0, head].detach().float()
        d = (pa - pb).abs()
        return {
            "available": True, "layer": int(layer), "head": int(head),
            "max_abs_diff": float(d.max()) if d.numel() else 0.0,
            "mean_abs_diff": float(d.mean()) if d.numel() else 0.0,
            "baseline_layer_max": float((a.cross_patterns[layer] - b.cross_patterns[layer]).abs().max()),
        }

    @staticmethod
    def _prediction_diff(a: DecoderResult, b: DecoderResult, target: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if not target or not target.get("input_ids"):
            return []
        pa = a.logits.argmax(-1)[0].tolist(); pb = b.logits.argmax(-1)[0].tolist()
        return [{"position": i, "baseline_argmax": int(x), "intervention_argmax": int(y), "changed": int(x) != int(y)}
                for i, (x, y) in enumerate(zip(pa, pb))]

    @staticmethod
    def _token_changes(base_out: Mapping[str, Any], edit_out: Mapping[str, Any]) -> list[dict[str, Any]]:
        bt = ((base_out.get("target") or {}).get("logits_top") or [])
        et = ((edit_out.get("target") or {}).get("logits_top") or [])
        out = []
        for i, (b, e) in enumerate(zip(bt, et)):
            btop = (b.get("top") or [{}])[0]; etop = (e.get("top") or [{}])[0]
            if btop.get("id") != etop.get("id"):
                out.append({"position": i, "baseline_id": btop.get("id"), "baseline_text": btop.get("text"),
                            "intervention_id": etop.get("id"), "intervention_text": etop.get("text")})
        return out

    # ------------------------------------------------------------- target cache
    def _ensure_target_cache(self) -> dict[str, Any]:
        if self.target_cache is None:
            self.target_cache = {
                "weights": self.weights_key(), "ids": [], "visible": [], "positions": [],
                "k": [None] * self.model.decoder_L, "v": [None] * self.model.decoder_L,
                "logits": None, "logits_ctx": None, "ctx": None,
            }
        elif self.target_cache.get("weights") != self.weights_key():
            self.target_cache = {
                "weights": self.weights_key(), "ids": [], "visible": [], "positions": [],
                "k": [None] * self.model.decoder_L, "v": [None] * self.model.decoder_L,
                "logits": None, "logits_ctx": None, "ctx": None,
            }
            self.target_stats["invalidations"] += 1
            self.target_stats["last_invalidated_reason"] = "weights_or_knobs_changed"
        return self.target_cache

    def _invalidate_target_cache(self, reason: str) -> None:
        if self.target_cache is not None:
            self.target_stats["invalidations"] += 1
            self.target_stats["last_invalidated_reason"] = reason
        self.target_cache = None

    def _decode_cached(self, target_ids: list[int], target_visible: list[bool],
                       target_positions: list[float], *, enc_res: EncoderResult,
                       cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
                       source_key: str, cross_scale: float, cross_head_mask: Any,
                       ctx_key: str | None = None) -> tuple[torch.Tensor, dict[str, Any], DecoderResult | None]:
        """Incrementally decode target tokens with self K/V cache + external cross KV cache."""
        assert self.model.decoder_L > 0
        Tt = len(target_ids)
        if Tt == 0:
            raise _err("invalid_request", "target sequence cannot be empty", reason="empty_target")
        if Tt > CROSS_MAX_TARGET_TOKENS:
            raise _err("invalid_request", f"target length exceeds limit {CROSS_MAX_TARGET_TOKENS}",
                       reason="too_long", max_tokens=CROSS_MAX_TARGET_TOKENS)
        tc = self._ensure_target_cache()
        logits_ctx = _json_digest({"source_key": source_key, "cross_scale": float(cross_scale),
                                   "head_mask": cross_head_mask, "weights": self.weights_key()})
        if ctx_key is not None:
            logits_ctx = _json_digest({"ctx": ctx_key, **json.loads(logits_ctx.split(":", 1)[0])}) if False else logits_ctx
        flags: dict[str, Any] = {"hit": False, "invalidated": False, "reason": None,
                                 "reused_tokens": 0, "computed_tokens": 0, "logit_recomputes": 0}
        # common prefix against cached target self-attn cache
        old_ids = list(tc["ids"]); old_vis = list(tc["visible"]); old_pos = list(tc["positions"])
        old_len = len(old_ids)
        common = 0
        while (common < old_len and common < Tt and old_ids[common] == int(target_ids[common])
               and bool(old_vis[common]) == bool(target_visible[common])
               and abs(float(old_pos[common]) - float(target_positions[common])) < 1e-6):
            common += 1
        if common < old_len:
            # truncate cached K/V to the common prefix
            for j in range(self.model.decoder_L):
                if tc["k"][j] is not None:
                    tc["k"][j] = tc["k"][j][:, :, :common, :].contiguous() if common else None
                    tc["v"][j] = tc["v"][j][:, :, :common, :].contiguous() if common else None
            tc["ids"] = old_ids[:common]; tc["visible"] = old_vis[:common]; tc["positions"] = old_pos[:common]
            tc["logits"] = None; tc["logits_ctx"] = None
            self.target_stats["invalidations"] += 1
            self.target_stats["last_invalidated_reason"] = "target_prefix_changed"
            flags["invalidated"] = True; flags["reason"] = "target_prefix_changed"
        # Full hit fast path: every token cached and logits context matches
        if common == Tt == len(tc["ids"]) and tc.get("logits") is not None and tc.get("logits_ctx") == logits_ctx:
            self.target_stats["hits"] += Tt
            flags["hit"] = True; flags["reused_tokens"] = Tt; flags["computed_tokens"] = 0
            return tc["logits"], flags, None
        # Determine whether existing prefix logits can be reused (same ctx)
        prefix_logits_ok = bool(common > 0 and tc.get("logits") is not None
                                and tc.get("logits_ctx") == logits_ctx
                                and tc["logits"].shape[1] >= common)
        logits_rows: list[torch.Tensor] = []
        last_dec: DecoderResult | None = None
        if common == Tt:
            # All self K/V cached, but logits context changed (or missing): recompute logits
            # using cached self K/V slices without modifying cached K/V.
            prev_full_k = [k.clone() if k is not None else None for k in tc["k"]]
            prev_full_v = [v.clone() if v is not None else None for v in tc["v"]]
            for i in range(Tt):
                past_k = [k[:, :, :i, :].contiguous() if i > 0 else None for k in prev_full_k]
                past_v = [v[:, :, :i, :].contiguous() if i > 0 else None for v in prev_full_v]
                with torch.no_grad():
                    d = self.model.decode_one(
                        int(target_ids[i]), float(target_positions[i]), encoder_hf=enc_res.hf,
                        source_visible=enc_res.visible, cross_kv=cross_kv,
                        past_self_k=past_k if i > 0 else None, past_self_v=past_v if i > 0 else None,
                        past_positions=target_positions[:i] if i > 0 else None,
                        past_visible=target_visible[:i] if i > 0 else None,
                        visible=bool(target_visible[i]), cross_scale=cross_scale,
                        cross_head_mask=cross_head_mask, collect=False,
                    )
                logits_rows.append(d.logits[:, -1:, :].clone()); last_dec = d
            self.target_stats["hits"] += Tt
            self.target_stats["self_kv_reused"] += Tt
            self.target_stats["logit_recomputes"] += Tt
            flags["hit"] = True; flags["reason"] = "logits_recomputed_for_new_cross_context"
            flags["reused_tokens"] = Tt; flags["computed_tokens"] = 0; flags["logit_recomputes"] = Tt
            logits = torch.cat(logits_rows, dim=1)
            tc["logits"] = logits; tc["logits_ctx"] = logits_ctx
            return logits, flags, last_dec
        # Recompute existing prefix logits if ctx changed; use cached self K/V slices
        prefix_len_to_recompute = min(common, len(tc["ids"]))
        if prefix_len_to_recompute > 0:
            if prefix_logits_ok:
                cached_logits = tc["logits"][:, :prefix_len_to_recompute, :].clone()
                logits_rows.extend([cached_logits[:, i:i + 1, :] for i in range(prefix_len_to_recompute)])
                self.target_stats["hits"] += prefix_len_to_recompute
                flags["reused_tokens"] = prefix_len_to_recompute
            else:
                for i in range(prefix_len_to_recompute):
                    past_k = [k[:, :, :i, :].contiguous() if i > 0 and k is not None else None for k in tc["k"]]
                    past_v = [v[:, :, :i, :].contiguous() if i > 0 and v is not None else None for v in tc["v"]]
                    with torch.no_grad():
                        d = self.model.decode_one(
                            int(target_ids[i]), float(target_positions[i]), encoder_hf=enc_res.hf,
                            source_visible=enc_res.visible, cross_kv=cross_kv,
                            past_self_k=past_k if i > 0 else None, past_self_v=past_v if i > 0 else None,
                            past_positions=target_positions[:i] if i > 0 else None,
                            past_visible=target_visible[:i] if i > 0 else None,
                            visible=bool(target_visible[i]), cross_scale=cross_scale,
                            cross_head_mask=cross_head_mask, collect=False,
                        )
                    logits_rows.append(d.logits[:, -1:, :].clone()); last_dec = d
                self.target_stats["self_kv_reused"] += prefix_len_to_recompute
                self.target_stats["logit_recomputes"] += prefix_len_to_recompute
                flags["reused_tokens"] = prefix_len_to_recompute
                flags["logit_recomputes"] = prefix_len_to_recompute
                if prefix_len_to_recompute:
                    self.target_stats["hits"] += prefix_len_to_recompute
        # Compute new suffix tokens while extending self K/V cache
        for i in range(common, Tt):
            past_k = [tc["k"][j] if i > 0 else None for j in range(self.model.decoder_L)]
            past_v = [tc["v"][j] if i > 0 else None for j in range(self.model.decoder_L)]
            with torch.no_grad():
                d = self.model.decode_one(
                    int(target_ids[i]), float(target_positions[i]), encoder_hf=enc_res.hf,
                    source_visible=enc_res.visible, cross_kv=cross_kv,
                    past_self_k=past_k if i > 0 else None, past_self_v=past_v if i > 0 else None,
                    past_positions=target_positions[:i] if i > 0 else None,
                    past_visible=target_visible[:i] if i > 0 else None,
                    visible=bool(target_visible[i]), cross_scale=cross_scale,
                    cross_head_mask=cross_head_mask, collect=False,
                )
            logits_rows.append(d.logits[:, -1:, :].clone()); last_dec = d
            for j in range(self.model.decoder_L):
                tc["k"][j] = d.self_k_layers[j]
                tc["v"][j] = d.self_v_layers[j]
            tc["ids"].append(int(target_ids[i]))
            tc["visible"].append(bool(target_visible[i]))
            tc["positions"].append(float(target_positions[i]))
            self.target_stats["misses"] += 1
            flags["computed_tokens"] += 1
        logits = torch.cat(logits_rows, dim=1)
        tc["logits"] = logits; tc["logits_ctx"] = logits_ctx
        return logits, flags, last_dec

    # ------------------------------------------------------------- parity
    def parity(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            test_change = bool(body.get("test_source_change") or body.get("invalidate_source_test")
                               or body.get("test_mask_change"))
            parsed = self._parse_common(body, require_target=(self.model.arch_mode == "encoder_decoder"))
            if self.model.arch_mode == "encoder":
                with torch.no_grad():
                    cached_parsed = {**parsed}
                    # cached path ensure source cache; fresh recompute bypasses cache
                    src_res, sf = self._ensure_source(parsed["source_ids_t"], parsed["source_visible_t"],
                                                       parsed["source_positions_t"], use_cache=True)
                    fresh = self.model.forward_encode(parsed["source_ids_t"], parsed["source_visible_t"],
                                                      parsed["source_positions_t"], collect=False)
                diff = float((src_res.logits - fresh.logits).abs().max()) if fresh.logits.numel() else 0.0
                mem_diff = float((src_res.hf - fresh.hf).abs().max()) if fresh.hf.numel() else 0.0
                out = {
                    "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION, "mode": "encoder",
                    "kind": "encoder_source_cache",
                    "matched": diff <= CROSS_TOL and mem_diff <= CROSS_TOL,
                    "max_abs_diff": diff, "memory_max_abs_diff": mem_diff, "tolerance": CROSS_TOL,
                    "caches": self.cache_summary(source_flags=sf),
                    "labels": {"parity": "cached encoder memory/logits compared with fresh uncached pass in Python"},
                }
                if test_change:
                    changed = list(parsed["source_input_ids"])
                    changed[-1] = (changed[-1] + 1) % self.model.Vs
                    if changed == parsed["source_input_ids"]:
                        changed[0] = (changed[0] + 1) % self.model.Vs
                    vis = torch.tensor([parsed["source_visible"]], dtype=torch.bool)
                    pos = torch.tensor(parsed["source_positions"], dtype=torch.float32)
                    new_src, nsf = self._ensure_source(torch.tensor([changed]), vis, pos, use_cache=True)
                    fresh2 = self.model.forward_encode(torch.tensor([changed]), vis, pos, collect=False)
                    d2 = float((new_src.logits - fresh2.logits).abs().max())
                    out["invalidation_test"] = {
                        "changed_source_ids": changed,
                        "source_cache_hit": bool(nsf["hit"]),
                        "source_invalidated": bool(nsf["invalidated"]),
                        "invalidation_reason": nsf.get("reason"),
                        "max_abs_diff": d2, "matched": d2 <= CROSS_TOL,
                        "caches": self.cache_summary(source_flags=nsf),
                    }
                return out
            target = parsed["target"]
            if target is None or len(target["input_ids"]) == 0:
                raise _err("invalid_request", "parity requires target_text/target_ids for encoder-decoder",
                           reason="target_required", field="target_text")
            t_ids = list(target["input_ids"]); t_vis = list(target["visible"]); t_pos = list(target["positions"])
            ids_t = torch.tensor([t_ids], dtype=torch.long)
            vis_t = torch.tensor([t_vis], dtype=torch.bool); pos_t = torch.tensor(t_pos, dtype=torch.float32)
            # fresh uncached path: encoder forward bypassing cache + decode full no target cache
            with torch.no_grad():
                fresh_enc = self.model.forward_encode(parsed["source_ids_t"], parsed["source_visible_t"],
                                                      parsed["source_positions_t"], collect=False)
                fresh_kv = self.model.compute_cross_kv(fresh_enc.hf)
                fresh_dec = self.model.forward_decode(
                    ids_t, fresh_enc.hf, parsed["source_visible_t"], target_visible=vis_t,
                    target_positions=pos_t, cross_kv=fresh_kv,
                    cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                    cross_head_mask=parsed["interventions"].get("cross_head_mask"), collect=False,
                )
            # cached path: source/cross cache + incremental target self cache
            enc_res, sf = self._ensure_source(parsed["source_ids_t"], parsed["source_visible_t"],
                                              parsed["source_positions_t"], use_cache=True)
            kv, cf = self._ensure_cross(enc_res, sf, str(sf["key"]), use_cache=True)
            logits_cached, tf, _ = self._decode_cached(
                t_ids, t_vis, t_pos, enc_res=enc_res, cross_kv=kv, source_key=str(cf["key"]),
                cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                cross_head_mask=parsed["interventions"].get("cross_head_mask"),
            )
            diff = (fresh_dec.logits - logits_cached).abs()
            max_diff = float(diff.max()) if diff.numel() else 0.0
            enc_mem_diff = float((fresh_enc.hf - enc_res.hf).abs().max()) if fresh_enc.hf.numel() else 0.0
            out: dict[str, Any] = {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION, "mode": self.model.arch_mode,
                "kind": "cached_target_decoder",
                "matched": bool(max_diff <= CROSS_TOL and enc_mem_diff <= CROSS_TOL),
                "max_abs_diff": max_diff, "tolerance": CROSS_TOL,
                "per_position_max_abs_diff": [float(v) for v in diff.amax(dim=-1).reshape(-1).tolist()],
                "encoder_memory_max_abs_diff": enc_mem_diff,
                "target_tokens": len(t_ids),
                "target_flags": tf,
                "caches": self.cache_summary(source_flags=sf, cross_flags=cf, target_flags=tf),
                "target_shift_rule": "parity decodes target input tokens with target self K/V cache and precomputed cross-KV cache; compared with fresh full teacher-forced decoder",
                "labels": {"parity": "cached incremental path and fresh uncached Python forward compared on the same target tokens"},
            }
            if test_change:
                changed = list(parsed["source_input_ids"])
                # change a visible source token id in place so source length stays constant
                vis = parsed["source_visible"]
                idx = next((i for i in range(len(changed) - 1, -1, -1) if vis[i]), len(changed) - 1)
                old_id = changed[idx]
                changed[idx] = (changed[idx] + 1) % self.model.Vs
                if changed[idx] == old_id:
                    changed[idx] = (changed[idx] + 2) % self.model.Vs
                changed_ids_t = torch.tensor([changed], dtype=torch.long)
                had_target_cache = self.target_cache is not None
                target_inv_before = int(self.target_stats["invalidations"])
                with torch.no_grad():
                    fresh_enc2 = self.model.forward_encode(changed_ids_t, parsed["source_visible_t"],
                                                           parsed["source_positions_t"], collect=False)
                    fresh_kv2 = self.model.compute_cross_kv(fresh_enc2.hf)
                    fresh_dec2 = self.model.forward_decode(
                        ids_t, fresh_enc2.hf, parsed["source_visible_t"], target_visible=vis_t,
                        target_positions=pos_t, cross_kv=fresh_kv2,
                        cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                        cross_head_mask=parsed["interventions"].get("cross_head_mask"), collect=False,
                    )
                enc_res2, sf2 = self._ensure_source(changed_ids_t, parsed["source_visible_t"],
                                                    parsed["source_positions_t"], use_cache=True)
                kv2, cf2 = self._ensure_cross(enc_res2, sf2, str(sf2["key"]), use_cache=True)
                cached2, tf2, _ = self._decode_cached(
                    t_ids, t_vis, t_pos, enc_res=enc_res2, cross_kv=kv2, source_key=str(cf2["key"]),
                    cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                    cross_head_mask=parsed["interventions"].get("cross_head_mask"),
                )
                diff2 = float((fresh_dec2.logits - cached2).abs().max()) if cached2.numel() else 0.0
                out["invalidation_test"] = {
                    "changed_source_ids": changed, "changed_index": idx, "old_source_id": old_id,
                    "new_source_id": changed[idx],
                    "source_cache_hit": bool(sf2["hit"]),
                    "source_invalidated": bool(sf2["invalidated"]),
                    "source_invalidation_reason": sf2.get("reason"),
                    "cross_cache_hit": bool(cf2["hit"]),
                    "cross_cache_invalidated": bool(cf2["invalidated"]),
                    "cross_invalidation_reason": cf2.get("reason"),
                    "target_self_cache_present": bool(self.target_cache is not None),
                    "target_self_cache_before_source_edit": bool(had_target_cache),
                    "target_cache_invalidated_by_source_edit": bool(int(self.target_stats["invalidations"]) > target_inv_before),
                    "target_invalidation_reason": self.target_stats.get("last_invalidated_reason"),
                    "target_self_kv_reused": bool(tf2.get("reused_tokens", 0) > 0),
                    "target_reused_tokens": int(tf2.get("reused_tokens", 0)),
                    "max_abs_diff": diff2,
                    "matched": bool(diff2 <= CROSS_TOL),
                    "caches": self.cache_summary(source_flags=sf2, cross_flags=cf2, target_flags=tf2),
                    "note": "changing source ids invalidates source memory and cross-KV cache; because later decoder layers consume cross-attention output, dependent target self-cache entries are also discarded; the recomputed cached path matches a fresh forward pass",
                }
            return out

    # ------------------------------------------------------------- generate
    def generate(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.model.arch_mode != "encoder_decoder":
            raise _err("unsupported_action",
                       "encoder-only models are bidirectional and do not support causal generation",
                       status=409, reason="causal_generation_disabled",
                       mode=self.model.arch_mode, disabled_actions=["generate", "causal_target_decode",
                                                                     "teacher_forcing", "causal_generation"])
        with self.lock:
            aliases = {}
            if "prompt_text" in body and "target_text" not in body and "target_ids" not in body:
                aliases["target_text"] = body.get("prompt_text")
            if "prompt_ids" in body and "target_ids" not in body:
                aliases["target_ids"] = body.get("prompt_ids")
            parsed = self._parse_common({**dict(body), **aliases}, require_target=False)
            max_new = body.get("max_new_tokens", body.get("max_tokens", 1))
            if not _is_int(max_new) or int(max_new) < 1 or int(max_new) > CROSS_MAX_GEN_TOKENS:
                raise _err("invalid_request", f"max_new_tokens must be an integer in [1, {CROSS_MAX_GEN_TOKENS}]",
                           field="max_new_tokens", value=max_new)
            max_new = int(max_new)
            enc_res, sf = self._ensure_source(parsed["source_ids_t"], parsed["source_visible_t"],
                                              parsed["source_positions_t"], use_cache=True)
            kv, cf = self._ensure_cross(enc_res, sf, str(sf["key"]), use_cache=True)
            tok = self.tok
            start_id = self.model.cfg.get("bos_token_id")
            if not _is_int(start_id) or int(start_id) < 0 or int(start_id) >= self.model.Vt:
                eos_ids = self.model.cfg_summary.get("eos_token_ids") or []
                start_id = int(eos_ids[0]) if eos_ids and 0 <= int(eos_ids[0]) < self.model.Vt else 0
            target = parsed["target"]
            prompt_ids: list[int] = []
            prompt_text = ""
            if isinstance(aliases.get("target_ids"), list):
                prompt_ids = [int(x) for x in aliases["target_ids"]]
                prompt_text = tok.decode(prompt_ids)
            elif target is not None and target.get("full_ids"):
                prompt_ids = list(target["full_ids"])
                prompt_text = target.get("text") or tok.decode(prompt_ids)
            elif isinstance(aliases.get("target_text"), str) and aliases.get("target_text"):
                prompt_ids = [int(x) for x in tok.encode(aliases["target_text"])]
                prompt_text = str(aliases.get("target_text"))
            if not prompt_ids:
                prompt_ids = [int(start_id)]
            used_start_token = (len(prompt_ids) == 1 and prompt_ids[0] == int(start_id)
                                and not (target and target.get("full_ids")))
            if any(x < 0 or x >= self.model.Vt for x in prompt_ids):
                raise _err("invalid_request", "prompt token ids are outside the target vocabulary",
                           field="target_ids", reason="token_out_of_vocab", vocab_size=self.model.Vt)
            if len(prompt_ids) + max_new > CROSS_MAX_TARGET_TOKENS:
                raise _err("invalid_request", "prompt plus generation exceeds target workbench limit",
                           reason="too_long", max_tokens=CROSS_MAX_TARGET_TOKENS)
            ids = list(prompt_ids)
            vis = [True] * len(ids); pos = [float(i) for i in range(len(ids))]
            generated: list[dict[str, Any]] = []
            steps: list[dict[str, Any]] = []
            stop_reason = "max_tokens"
            eos_ids = set(int(x) for x in (self.model.cfg_summary.get("eos_token_ids") or []))
            logits_cached, tf, _ = self._decode_cached(
                ids, vis, pos, enc_res=enc_res, cross_kv=kv, source_key=str(cf["key"]),
                cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                cross_head_mask=parsed["interventions"].get("cross_head_mask"),
            )
            for gen_i in range(max_new):
                last_logits = logits_cached[0, -1].detach().float()
                probs = torch.softmax(last_logits, -1)
                tid = int(torch.argmax(last_logits).item())
                info = _tok_info(tok, tid)
                generated.append({"id": tid, "text": info["text"], "piece": info["piece"],
                                  "p": float(probs[tid]), "step": gen_i})
                steps.append({
                    "step": gen_i, "input_length": len(ids), "chosen_id": tid,
                    "chosen_text": info["text"], "greedy": True,
                    "top": _top_tokens(tok, last_logits, 4),
                })
                ids.append(tid); vis.append(True); pos.append(float(len(ids) - 1))
                if tid in eos_ids:
                    stop_reason = "eos"
                    break
                if gen_i + 1 < max_new:
                    logits_cached, tf, _ = self._decode_cached(
                        ids, vis, pos, enc_res=enc_res, cross_kv=kv, source_key=str(cf["key"]),
                        cross_scale=float(parsed["interventions"].get("cross_scale", 1.0)),
                        cross_head_mask=parsed["interventions"].get("cross_head_mask"),
                    )
            return {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION, "mode": self.model.arch_mode,
                "generation": True,
                "prompt_ids": list(prompt_ids), "prompt_text": prompt_text,
                "used_decoder_start_token": bool(used_start_token),
                "decoder_start_token_id": int(start_id),
                "generated_ids": [g["id"] for g in generated],
                "generated_tokens": generated,
                "output_ids": list(ids),
                "output_text": tok.decode(ids),
                "generated_text": tok.decode([g["id"] for g in generated]),
                "stop_reason": stop_reason,
                "greedy": True,
                "steps": steps,
                "caches": self.cache_summary(source_flags=sf, cross_flags=cf, target_flags=tf),
                "labels": {
                    "generation": "manual greedy argmax next-token decoding in Python; no sampling randomness and no automatic continuation",
                    "untrained": "untrained model outputs are not useful language",
                },
            }

    # ------------------------------------------------------------- stepping
    def _step_public_meta(self, step: ForwardStep) -> dict[str, Any]:
        return {
            "index": int(step.index), "operation": step.operation, "slot": int(step.slot),
            "source_layer": int(step.source_layer), "occurrence": int(step.occurrence),
            "address": step.address, "dtype": step.dtype, "axes": list(step.axes),
            "shape": list(step.shape), "input_parents": list(step.input_parents),
            "token_uids": list(step.token_uids), "metrics": copy.deepcopy(step.metrics),
            "phase": ("encoder" if step.operation.startswith("encoder") else
                      ("decoder_cross" if step.operation.startswith("decoder_cross") else "decoder")),
        }

    def start_step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body, require_target=False)
            if self.continuation is not None:
                self.continuation.abort()
                self.continuation = None
            iv = parsed["interventions"]
            target = parsed["target"]
            t_ids = None; t_vis = None; t_pos = None
            if self.model.decoder_L and target and target.get("input_ids"):
                t_ids = torch.tensor([target["input_ids"]], dtype=torch.long)
                t_vis = torch.tensor([target["visible"]], dtype=torch.bool)
                t_pos = torch.tensor(target["positions"], dtype=torch.float32)
            gen_kwargs = dict(
                source_visible=parsed["source_visible_t"], source_positions=parsed["source_positions_t"],
                target_ids=t_ids, target_visible=t_vis, target_positions=t_pos,
                cross_scale=float(iv.get("cross_scale", 1.0)), cross_head_mask=iv.get("cross_head_mask"),
                collect=True, step_metrics=bool(body.get("step_metrics", False)),
            )
            cont = self.model.start_cross_forward(parsed["source_ids_t"], **gen_kwargs)
            self.continuation = cont
            self.continuation_meta = {
                "started_at": time.time(), "weights_key": self.weights_key(),
                "model_revision": getattr(self, "_model_revision", None),
                "state_revision": getattr(self, "_state_revision", None),
                "source_ids": parsed["source_ids"], "target_input_ids": target["input_ids"] if target else [],
                "interventions": self._interventions_public(iv), "steps": 0,
                "phase": "ready",
            }
            self.step_trace = []
            self.step_status = "ready"
            self.step_result_summary = None
            self._step_parsed = parsed
            return {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
                "action": "start", "status": self.step_status, "done": False,
                "mode": self.model.arch_mode, "current": None, "steps": 0, "trace": [],
                "message": "cross stepping continuation prepared; next step executes the first real operation",
                "labels": {"stepping": "real Python generator paused at operation boundaries; no autoplay"},
            }

    def _step_result_summary(self, result: CrossResult, parsed: Mapping[str, Any] | None = None) -> dict[str, Any]:
        enc = result.encoder
        dec = result.decoder
        summary = {
            "encoder_h_shape": list(enc.h.shape), "encoder_hf_shape": list(enc.hf.shape),
            "encoder_logits_shape": list(enc.logits.shape),
            "encoder_memory_digest": _tensor_digest(enc.hf),
            "encoder_logits_digest": _tensor_digest(enc.logits),
            "encoder_layers_executed": self.model.L,
            "decoder_executed": dec is not None,
        }
        if dec is not None:
            summary.update({
                "decoder_logits_shape": list(dec.logits.shape),
                "decoder_logits_digest": _tensor_digest(dec.logits),
                "decoder_layers_executed": self.model.decoder_L,
                "cross_attention_shape": [int(dec.cross_patterns[0].shape[2]), int(dec.cross_patterns[0].shape[3])]
                if dec.cross_patterns else None,
            })
        if parsed is not None:
            target = parsed["target"]
            if self.model.arch_mode == "encoder" or (target is not None and target.get("input_ids")):
                try:
                    res_map = {"source": enc, "decoder": dec}
                    main_loss, _ = self._loss_bundle(parsed, res_map)
                    summary["loss"] = main_loss.get("mean")
                    summary["selected_positions"] = main_loss["selection"]["selected_positions"]
                except Exception:
                    pass
        return summary

    def step_next(self, parsed_for_summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            if self.continuation is None:
                raise _err("invalid_state", "no active cross stepping continuation; start stepping first",
                           status=409, reason="no_active_stepping")
            if self.step_status == "complete":
                return {"ok": True, "action": "next", "status": "complete", "done": True,
                        "result": copy.deepcopy(self.step_result_summary), "current": None,
                        "steps": len(self.step_trace), "trace": copy.deepcopy(self.step_trace[-8:])}
            try:
                st = self.continuation.step()
            except Exception as exc:
                self.step_status = "failed"
                self.continuation = None
                raise _err("stepping_failed", f"cross stepping failed: {type(exc).__name__}: {exc}",
                           status=500, reason="stepping_failed")
            if st is None:
                result: CrossResult = self.continuation.result
                self.step_status = "complete"
                self.continuation = None
                parsed_used = parsed_for_summary if parsed_for_summary is not None else getattr(self, "_step_parsed", None)
                self.step_result_summary = self._step_result_summary(result, parsed_used)
                if self.continuation_meta is not None:
                    self.continuation_meta["phase"] = "complete"
                return {
                    "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
                    "action": "next", "status": "complete", "done": True,
                    "current": None, "steps": len(self.step_trace),
                    "trace": copy.deepcopy(self.step_trace[-8:]),
                    "result": copy.deepcopy(self.step_result_summary),
                }
            meta = self._step_public_meta(st)
            self.step_trace.append(meta)
            if self.continuation_meta is not None:
                self.continuation_meta["steps"] = len(self.step_trace)
                self.continuation_meta["phase"] = "stepping"
            return {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
                "action": "next", "status": "paused", "done": False,
                "current": meta, "steps": len(self.step_trace),
                "trace": copy.deepcopy(self.step_trace[-8:]),
                "labels": {"stepping": "one real operation executed; next step resumes the paused Python generator"},
            }

    def cancel_step(self, reason: str = "cancelled") -> dict[str, Any]:
        with self.lock:
            had = self.continuation is not None
            if self.continuation is not None:
                try:
                    self.continuation.abort()
                except Exception:
                    pass
                self.continuation = None
            self.step_status = "idle" if not had else "cancelled"
            if self.continuation_meta is not None:
                self.continuation_meta["phase"] = self.step_status
            return {"ok": True, "action": "cancel", "status": self.step_status, "done": False,
                    "cancelled": bool(had), "reason": reason, "steps": len(self.step_trace),
                    "trace": copy.deepcopy(self.step_trace[-8:])}

    def finish_step(self) -> dict[str, Any]:
        with self.lock:
            if self.continuation is None:
                if self.step_status == "complete":
                    return {"ok": True, "action": "finish", "status": "complete", "done": True,
                            "result": copy.deepcopy(self.step_result_summary),
                            "steps": len(self.step_trace), "trace": copy.deepcopy(self.step_trace[-8:])}
                raise _err("invalid_state", "no active cross stepping continuation",
                           status=409, reason="no_active_stepping")
            try:
                while self.step_status != "complete":
                    out = self.step_next()
                    if out.get("done"):
                        out["action"] = "finish"
                        return out
            finally:
                if self.continuation is not None and self.continuation.status != "paused":
                    self.continuation = None
            return {"ok": True, "action": "finish", "status": self.step_status, "done": True,
                    "result": copy.deepcopy(self.step_result_summary),
                    "steps": len(self.step_trace), "trace": copy.deepcopy(self.step_trace[-8:])}

    def step_state_public(self) -> dict[str, Any]:
        return {
            "status": self.step_status,
            "active": self.continuation is not None,
            "steps": len(self.step_trace),
            "current": copy.deepcopy(self.step_trace[-1]) if self.step_trace else None,
            "trace": copy.deepcopy(self.step_trace[-12:]),
            "result": copy.deepcopy(self.step_result_summary),
            "meta": copy.deepcopy(self.continuation_meta),
            "labels": {"stepping": "real Python operation boundaries, manual single-step only"},
        }

    # ------------------------------------------------------------- state snapshot
    def state_payload(self) -> dict[str, Any]:
        with self.lock:
            caps = {
                "arch_mode": self.model.arch_mode,
                "source_attention": "bidirectional",
                "target_attention": "causal" if self.model.decoder_L else None,
                "supports_generation": self.model.arch_mode == "encoder_decoder",
                "supports_cross_attention": self.model.decoder_L > 0,
                "supports_masked_token_loss": True,
                "supports_teacher_forcing": self.model.arch_mode == "encoder_decoder",
                "disabled_actions": ([] if self.model.arch_mode == "encoder_decoder" else
                                     ["generate", "causal_target_decode", "teacher_forcing", "causal_generation"]),
                "source_vocab_size": self.model.Vs, "target_vocab_size": self.model.Vt,
                "encoder_layers": self.model.L, "decoder_layers": self.model.decoder_L,
                "heads": self.model.H, "kv_heads": self.model.Hkv,
                "mask_token_id": self.model.mask_token_id,
                "pad_token_id": (self.model.cfg.get("pad_token_id") if _is_int(self.model.cfg.get("pad_token_id"))
                                 else getattr(self.tok, "eos_id", 0)),
                "decoder_start_token_id": (self.model.cfg.get("bos_token_id")
                                           if _is_int(self.model.cfg.get("bos_token_id"))
                                           else (self.model.cfg_summary.get("eos_token_ids") or [0])[0]),
                "position_axes": {"source": "source_positions", "target": "target_positions" if self.model.decoder_L else None},
                "shifted_targets": self.model.decoder_L > 0,
                "separate_token_spaces": self.model.arch_mode == "encoder_decoder",
                "source_output_head": "encoder.lm_head.weight" if "encoder.lm_head.weight" in self.model.W else "encoder.embed_tokens.weight (tied)",
                "target_output_head": (("decoder.lm_head.weight" if "decoder.lm_head.weight" in self.model.W
                                        else "decoder.embed_tokens.weight (tied)") if self.model.decoder_L else None),
                "request_fields": {
                    "common": ["source_text", "source_ids", "source_pad_tokens", "source_pad_positions",
                               "source_span", "source_hidden_positions", "mask_positions",
                               "loss_selection", "loss_positions", "loss_span", "loss_mask",
                               "cross_scale", "cross_head_mask", "disabled_cross_heads",
                               "attn_layer", "attn_head", "self_layer", "cross_layer", "target_query",
                               "expected_model_revision", "expected_state_revision"],
                    "encoder_decoder": ["target_text", "target_ids", "target_input_ids", "target_labels",
                                        "target_pad_positions", "target_positions", "target_visible"],
                    "generate": ["source_text", "target_text", "target_ids", "max_new_tokens"],
                    "step": ["action", "source_text", "target_text", "source_span", "cross_scale",
                             "disabled_cross_heads", "mask_positions", "loss_selection", "loss_positions"],
                },
                "loss_selectors": ["auto", "masked", "all", "span", "selected"],
            }
            return {
                "ok": True, "schema": CROSS_SCHEMA, "version": CROSS_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "capabilities": caps,
                "interventions": self.applied_interventions_public(),
                "caches": self.cache_summary(),
                "stepping": self.step_state_public(),
                "model_version": int(self.model.version),
                "weights_key": self.weights_key(),
                "labels": {
                    "source": "authoritative Python bidirectional encoder / cross-attention math",
                    "caches": "source, cross-KV and target-self caches are separate stores in this workspace",
                    "untrained": "active model may be untrained; outputs are real math, not useful language",
                    **({"untrained": "active model is randomly initialized and untrained; outputs are real math, not useful language"}
                       if False else {}),
                },
            }


def parity_like_tolerance() -> float:
    return CROSS_TOL
