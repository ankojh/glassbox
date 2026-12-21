"""Ticket 38 · selective recurrent state-space block and hybrid attention stacks.

All authoritative math lives here in Python/PyTorch.  The tiny block is a
documented selective state-space layer (Mamba-style, zero-order-hold decay with
Euler input discretisation)::

    x_t   = RMSNorm(h_t)
    [u_raw_t, z_t] = x_t W_in^T                    (W_in rows: [0:d_in) u, [d_in:2d_in) gate)
    c_t   = b_conv + sum_{k=0}^{K-1} w_conv[c,k] * u_raw_{t-k},  u_raw_{<0} = 0
    dt_t  = decay_scale * clamp(softplus(c_t W_dt^T + b_dt), dt_min, dt_max)
    B_t   = c_t W_B^T,   C_t = c_t W_C^T
    A     = -softplus(A_log) < 0
    A_bar_t = exp(dt_t * A),   B_bar_t = dt_t * B_t
    s_t   = A_bar_t * s_{t-1} + B_bar_t * c_t,     s_{-1} = 0
    y_t   = sum_n C_t[n] * s_t[:, n] + D * c_t
    out_t = (y_t * silu(z_t)) W_out^T,   h_{t+1} = h_t + out_t

The recurrent state ``s_t`` and causal convolution buffer are constant-size per
layer and independent of sequence length; they are kept distinct from the KV
cache of any attention layers in a hybrid stack.  The web workbench only
renders Python results bound to model/state revisions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import registry as R
from .events import EventEmitter, dtype_name, tensor_metrics
from .runner import ForwardContinuation, ForwardStep

STATE_SCHEMA = "glassbox.v2.state"
STATE_VERSION = 1
STATE_CONFIG_KEY = "glassbox_ssm"
STATE_CONFIG_VERSION = 1
STATE_ARCH_MODES = ("ssm", "hybrid")
STATE_MODEL_TYPES = {"glassbox_ssm": "ssm", "glassbox_hybrid": "hybrid"}
STATE_ARCHITECTURES = {"ssm": "GlassboxSsmLM", "hybrid": "GlassboxHybridLM"}
STATE_MAX_TOKENS = 64
STATE_MAX_CHANNELS = 16
STATE_MAX_STATE_DIM = 16
STATE_MAX_INNER = 256
STATE_MAX_CONV_KERNEL = 16
STATE_TOL = 1e-4
STATE_DT_MIN = 1e-5
STATE_DT_MAX_LIMIT = 4.0
STATE_DECAY_MIN = 0.05
STATE_DECAY_MAX = 4.0
STATE_MAX_EDITS = 64

STATE_CONFIG_KEYS = {
    "version", "arch_mode", "layers", "attention_layers",
    "state_dim", "expand", "inner_size", "conv_kernel",
    "dt_min", "dt_max", "recurrence", "skip", "gate",
    "embedding", "output_head",
}
STATE_ALLOWED_CONFIG_KEYS = {
    "_name_or_path", "model_type", "architectures", "vocab_size", "hidden_size",
    "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "max_position_embeddings", "hidden_act",
    "rms_norm_eps", "rope_theta", "rope_scaling", "attention_bias", "mlp_bias",
    "tie_word_embeddings", "attention_dropout", "norm_type", "norm_placement",
    "position_scheme", "eos_token_id", "bos_token_id", "pad_token_id", "torch_dtype",
    "use_cache", "pretraining_tp", "initializer_range", "tokenizer_template",
    "glassbox_family", STATE_CONFIG_KEY,
}
_ACTIVATIONS = {
    "silu": F.silu, "gelu": F.gelu, "relu": F.relu, "sigmoid": torch.sigmoid,
    "tanh": torch.tanh, "identity": lambda x: x,
}
_ALLOWED_ACTIVATIONS = tuple(_ACTIVATIONS.keys())
_ROTARY_FAMILIES = ("llama", "qwen2", "mistral")


class StateError(Exception):
    """Structured recurrent state-space validation or workbench failure."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> StateError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return StateError(code, message, status=status, details=d)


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


def _tok_info(tok: Any, tid: int) -> dict[str, Any]:
    info = tok.info(tid) if hasattr(tok, "info") else {"id": tid, "text": str(tid), "piece": str(tid)}
    return {
        "id": int(tid),
        "text": str(info.get("text", "")),
        "piece": str(info.get("piece", "")),
        "special": bool(info.get("special", False)),
    }


def _top_tokens(tok: Any, logits_row: torch.Tensor, k: int = 4) -> list[dict[str, Any]]:
    row = logits_row.detach().float()
    probs = torch.softmax(row, -1)
    vals, ids = torch.topk(row, min(int(k), int(row.numel())))
    out = []
    for v, i in zip(vals.tolist(), ids.tolist()):
        info = _tok_info(tok, int(i))
        out.append({"id": int(i), "text": info["text"], "piece": info["piece"],
                    "logit": float(v), "p": float(probs[int(i)])})
    return out


# ---------------------------------------------------------------- config parse
def parse_state_config(cfg: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Strictly validate a ``glassbox_ssm`` / ``glassbox_hybrid`` config."""
    reasons: list[dict[str, Any]] = []
    if not isinstance(cfg, Mapping):
        _record(reasons, "invalid_config", "config.json must contain a JSON object")
        return None, reasons
    for key in sorted(str(k) for k in cfg.keys()):
        if key not in STATE_ALLOWED_CONFIG_KEYS:
            _record(reasons, "unsupported_config", f"unsupported state-space config field {key!r}",
                    field=key, allowed=sorted(STATE_ALLOWED_CONFIG_KEYS))
    mtype = str(cfg.get("model_type") or "").strip().lower()
    if mtype not in STATE_MODEL_TYPES:
        _record(reasons, "unsupported_family",
                f"model_type {cfg.get('model_type')!r} is not a glassbox state-space model type",
                model_type=cfg.get("model_type"), supported=list(STATE_MODEL_TYPES))
        return {"config": {"model_type": cfg.get("model_type")}}, reasons
    arch_mode = STATE_MODEL_TYPES[mtype]
    expected_arch = STATE_ARCHITECTURES[arch_mode]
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
    L = pos_int("num_hidden_layers")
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
    if H is not None and Hkv is not None and (Hkv > H or H % Hkv != 0):
        _record(reasons, "invalid_config", "num_attention_heads must be divisible by num_key_value_heads",
                num_attention_heads=H, num_key_value_heads=Hkv)
    if "head_dim" in cfg and dh is not None and cfg.get("head_dim") != dh:
        _record(reasons, "invalid_config", "head_dim must equal hidden_size / num_attention_heads",
                value=cfg.get("head_dim"), derived=dh)
    act = cfg.get("hidden_act", "silu")
    if not isinstance(act, str) or act not in _ALLOWED_ACTIVATIONS:
        _record(reasons, "unsupported_activation", f"hidden_act {act!r} is not supported",
                value=act, supported=list(_ALLOWED_ACTIVATIONS))
    if cfg.get("norm_type", "rmsnorm") != "rmsnorm":
        _record(reasons, "unsupported_config", "state-space models support rmsnorm only",
                norm_type=cfg.get("norm_type"))
    if cfg.get("norm_placement", "pre") != "pre":
        _record(reasons, "unsupported_config", "state-space models support pre-norm placement only",
                norm_placement=cfg.get("norm_placement"))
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
        _record(reasons, "unsupported_config", "state-space models are bias-free in the MLP", value=cfg.get("mlp_bias"))
    tied = cfg.get("tie_word_embeddings", True)
    if not isinstance(tied, bool):
        _record(reasons, "invalid_config", "tie_word_embeddings must be a boolean", value=tied)
        tied = True
    if cfg.get("sliding_window") not in (None, 0):
        _record(reasons, "unsupported_config", "state-space models do not support sliding_window",
                value=cfg.get("sliding_window"))
    if cfg.get("use_cache") not in (None, True):
        _record(reasons, "unsupported_config", "use_cache must be true or omitted", value=cfg.get("use_cache"))
    family = str(cfg.get("glassbox_family") or "llama")
    if family not in _ROTARY_FAMILIES:
        _record(reasons, "unsupported_family", "state-space models require a rotary family (llama, qwen2 or mistral)",
                glassbox_family=family, supported=list(_ROTARY_FAMILIES))
    special_ids = _config_special_ids(cfg, reasons)
    for tid in special_ids.get("eos", []):
        if V is not None and (tid < 0 or tid >= V):
            _record(reasons, "invalid_special_id", f"config eos_token_id {tid} is outside vocab_size {V}",
                    id=tid, vocab_size=V)

    raw_ssm = cfg.get(STATE_CONFIG_KEY)
    ssm: dict[str, Any] | None = None
    if not isinstance(raw_ssm, Mapping):
        _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY} must be a JSON object")
    else:
        for key in sorted(str(k) for k in raw_ssm.keys()):
            if key not in STATE_CONFIG_KEYS:
                _record(reasons, "unsupported_config",
                        f"unsupported {STATE_CONFIG_KEY} field {key!r}", field=f"{STATE_CONFIG_KEY}.{key}",
                        allowed=sorted(STATE_CONFIG_KEYS))
        ver = raw_ssm.get("version", STATE_CONFIG_VERSION)
        if not _is_int(ver) or int(ver) != STATE_CONFIG_VERSION:
            _record(reasons, "unsupported_config", f"{STATE_CONFIG_KEY}.version must be {STATE_CONFIG_VERSION}",
                    field=f"{STATE_CONFIG_KEY}.version", value=ver)
        mode = raw_ssm.get("arch_mode")
        if mode != arch_mode:
            _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY}.arch_mode must match model_type ({arch_mode})",
                    field=f"{STATE_CONFIG_KEY}.arch_mode", value=mode, expected=arch_mode)
            mode = arch_mode
        L_eff = int(L) if isinstance(L, int) and L > 0 else 0
        layers_raw = raw_ssm.get("layers")
        layers: list[int] = []
        if (not isinstance(layers_raw, list) or not layers_raw
                or any(not _is_int(x) or int(x) < 0 or (L_eff and int(x) >= L_eff) for x in layers_raw)
                or len(set(int(x) for x in layers_raw)) != len(layers_raw)):
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.layers must be a non-empty list of unique layer indices in [0, {L_eff})",
                    field=f"{STATE_CONFIG_KEY}.layers", value=layers_raw, num_layers=L_eff)
        else:
            layers = sorted(int(x) for x in layers_raw)
        expected_attn = [i for i in range(L_eff) if i not in set(layers)]
        attn_raw = raw_ssm.get("attention_layers")
        if attn_raw is not None:
            if (not isinstance(attn_raw, list) or any(not _is_int(x) for x in attn_raw)
                    or sorted(int(x) for x in attn_raw) != expected_attn):
                _record(reasons, "invalid_config",
                        f"{STATE_CONFIG_KEY}.attention_layers must be the complement {expected_attn} of layers",
                        field=f"{STATE_CONFIG_KEY}.attention_layers", value=attn_raw, expected=expected_attn)
        if arch_mode == "ssm" and layers != list(range(L_eff)):
            _record(reasons, "invalid_config", "arch_mode=ssm requires every layer to be an SSM layer",
                    field=f"{STATE_CONFIG_KEY}.layers", value=layers, expected=list(range(L_eff)))
        if arch_mode == "hybrid":
            if not layers:
                _record(reasons, "invalid_config", "arch_mode=hybrid requires at least one SSM layer",
                        field=f"{STATE_CONFIG_KEY}.layers", value=layers)
            if not expected_attn:
                _record(reasons, "invalid_config",
                        "arch_mode=hybrid requires at least one attention layer; use arch_mode=ssm for all SSM layers",
                        field=f"{STATE_CONFIG_KEY}.layers", value=layers, num_layers=L_eff)
        N = raw_ssm.get("state_dim")
        if not _is_int(N) or not (1 <= int(N) <= STATE_MAX_STATE_DIM):
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.state_dim must be an integer in [1, {STATE_MAX_STATE_DIM}]",
                    field=f"{STATE_CONFIG_KEY}.state_dim", value=N)
            N = None
        else:
            N = int(N)
        exp_raw = raw_ssm.get("expand")
        D_in: int | None = None
        if not _finite(exp_raw) or float(exp_raw) <= 0 or float(exp_raw) > 16:
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.expand must be a finite number in (0, 16]",
                    field=f"{STATE_CONFIG_KEY}.expand", value=exp_raw)
        elif d is not None:
            prod = float(d) * float(exp_raw)
            if abs(prod - round(prod)) > 1e-6 or round(prod) < 1:
                _record(reasons, "invalid_config",
                        f"hidden_size × expand = {prod:g} must be a positive integer inner size",
                        field=f"{STATE_CONFIG_KEY}.expand", value=exp_raw, hidden_size=d, derived=prod)
            else:
                D_in = int(round(prod))
                if D_in > STATE_MAX_INNER:
                    _record(reasons, "value_out_of_range",
                            f"derived inner_size {D_in} exceeds limit {STATE_MAX_INNER}",
                            field=f"{STATE_CONFIG_KEY}.expand", derived=D_in, maximum=STATE_MAX_INNER)
                    D_in = None
        inner_raw = raw_ssm.get("inner_size")
        if D_in is not None and (not _is_int(inner_raw) or int(inner_raw) != D_in):
            _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY}.inner_size must equal hidden_size × expand = {D_in}",
                    field=f"{STATE_CONFIG_KEY}.inner_size", value=inner_raw, expected=D_in)
        if D_in is None and _is_int(inner_raw) and int(inner_raw) > 0:
            D_in = int(inner_raw)
        K = raw_ssm.get("conv_kernel")
        if not _is_int(K) or not (1 <= int(K) <= STATE_MAX_CONV_KERNEL):
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.conv_kernel must be an integer in [1, {STATE_MAX_CONV_KERNEL}]",
                    field=f"{STATE_CONFIG_KEY}.conv_kernel", value=K)
            K = None
        else:
            K = int(K)
        dt_min = raw_ssm.get("dt_min")
        dt_max = raw_ssm.get("dt_max")
        dt_min_ok = _finite(dt_min) and STATE_DT_MIN <= float(dt_min) <= 1.0
        dt_max_ok = _finite(dt_max) and STATE_DT_MIN < float(dt_max) <= STATE_DT_MAX_LIMIT
        if not dt_min_ok:
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.dt_min must be a finite number in [{STATE_DT_MIN}, 1]",
                    field=f"{STATE_CONFIG_KEY}.dt_min", value=dt_min)
        if not dt_max_ok:
            _record(reasons, "invalid_config",
                    f"{STATE_CONFIG_KEY}.dt_max must be a finite number in ({STATE_DT_MIN}, {STATE_DT_MAX_LIMIT}]",
                    field=f"{STATE_CONFIG_KEY}.dt_max", value=dt_max)
        if dt_min_ok and dt_max_ok and float(dt_max) <= float(dt_min):
            _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY}.dt_max must be greater than dt_min",
                    field=f"{STATE_CONFIG_KEY}.dt_max", value=dt_max, dt_min=dt_min)
        if raw_ssm.get("recurrence") != "selective_zoh":
            _record(reasons, "unsupported_config", f"{STATE_CONFIG_KEY}.recurrence must be 'selective_zoh'",
                    field=f"{STATE_CONFIG_KEY}.recurrence", value=raw_ssm.get("recurrence"))
        if raw_ssm.get("skip") != "D":
            _record(reasons, "unsupported_config", f"{STATE_CONFIG_KEY}.skip must be 'D'",
                    field=f"{STATE_CONFIG_KEY}.skip", value=raw_ssm.get("skip"))
        if raw_ssm.get("gate") != "silu":
            _record(reasons, "unsupported_config", f"{STATE_CONFIG_KEY}.gate must be 'silu'",
                    field=f"{STATE_CONFIG_KEY}.gate", value=raw_ssm.get("gate"))
        if raw_ssm.get("embedding") not in (None, "model.embed_tokens.weight"):
            _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY}.embedding must name model.embed_tokens.weight",
                    field=f"{STATE_CONFIG_KEY}.embedding", value=raw_ssm.get("embedding"))
        exp_head = "model.embed_tokens.weight" if tied else "lm_head.weight"
        if raw_ssm.get("output_head") not in (None, exp_head):
            _record(reasons, "invalid_config", f"{STATE_CONFIG_KEY}.output_head must be {exp_head!r}",
                    field=f"{STATE_CONFIG_KEY}.output_head", value=raw_ssm.get("output_head"), expected=exp_head)
        ssm = {
            "version": STATE_CONFIG_VERSION,
            "arch_mode": arch_mode,
            "layers": layers,
            "attention_layers": expected_attn,
            "state_dim": int(N or 0),
            "expand": float(exp_raw) if _finite(exp_raw) else 0.0,
            "inner_size": int(D_in or 0),
            "conv_kernel": int(K or 0),
            "dt_min": float(dt_min) if _finite(dt_min) else 0.0,
            "dt_max": float(dt_max) if _finite(dt_max) else 0.0,
            "recurrence": "selective_zoh",
            "skip": "D",
            "gate": "silu",
            "embedding": "model.embed_tokens.weight",
            "output_head": exp_head,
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
        "num_hidden_layers": int(L),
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
        "glassbox_family": family,
        "tokenizer_template": str(cfg.get("tokenizer_template") or "plain_continuation"),
        "arch_mode": arch_mode,
        "ssm": ssm,
        "special_token_ids": special_ids,
        "eos_token_ids": special_ids.get("eos", []),
        "variant": {
            "profile": f"state_{arch_mode}",
            "arch_mode": arch_mode,
            "ssm_layers": list(ssm["layers"]),
            "attention_layers": list(ssm["attention_layers"]),
            "recurrence": "selective_zoh",
            "biases": {"q_proj": bool(att_b), "k_proj": bool(att_b), "v_proj": bool(att_b),
                       "o_proj": False, "gate_proj": False, "up_proj": False, "down_proj": False},
        },
    }
    return summary, []


def expected_shapes(cfg_summary: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Exact stored tensor inventory from a validated state-space config summary."""
    c = cfg_summary
    d = int(c["hidden_size"]); H = int(c["num_attention_heads"]); Hkv = int(c["num_key_value_heads"])
    dh = int(c["head_dim"]); ff = int(c["intermediate_size"])
    L = int(c["num_hidden_layers"]); V = int(c["vocab_size"])
    ssm = c.get("ssm") or {}
    D_in = int(ssm.get("inner_size", 0)); N = int(ssm.get("state_dim", 0)); K = int(ssm.get("conv_kernel", 0))
    ssm_layers = set(int(x) for x in ssm.get("layers", []))
    tied = bool(c.get("tie_word_embeddings", True))
    att_b = bool(c.get("attention_bias", False))
    shapes: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (V, d)}
    if not tied:
        shapes["lm_head.weight"] = (V, d)
    shapes["model.norm.weight"] = (d,)
    for i in range(L):
        p = f"model.layers.{i}."
        shapes[p + "input_layernorm.weight"] = (d,)
        if i in ssm_layers:
            shapes[p + "ssm.in_proj.weight"] = (2 * D_in, d)
            shapes[p + "ssm.conv1d.weight"] = (D_in, 1, K)
            shapes[p + "ssm.conv1d.bias"] = (D_in,)
            shapes[p + "ssm.dt_proj.weight"] = (D_in, D_in)
            shapes[p + "ssm.dt_proj.bias"] = (D_in,)
            shapes[p + "ssm.B_proj.weight"] = (N, D_in)
            shapes[p + "ssm.C_proj.weight"] = (N, D_in)
            shapes[p + "ssm.A_log"] = (D_in, N)
            shapes[p + "ssm.D"] = (D_in,)
            shapes[p + "ssm.out_proj.weight"] = (d, D_in)
        else:
            shapes[p + "self_attn.q_proj.weight"] = (H * dh, d)
            shapes[p + "self_attn.k_proj.weight"] = (Hkv * dh, d)
            shapes[p + "self_attn.v_proj.weight"] = (Hkv * dh, d)
            shapes[p + "self_attn.o_proj.weight"] = (d, H * dh)
            if att_b:
                shapes[p + "self_attn.q_proj.bias"] = (H * dh,)
                shapes[p + "self_attn.k_proj.bias"] = (Hkv * dh,)
                shapes[p + "self_attn.v_proj.bias"] = (Hkv * dh,)
            shapes[p + "post_attention_layernorm.weight"] = (d,)
            shapes[p + "mlp.gate_proj.weight"] = (ff, d)
            shapes[p + "mlp.up_proj.weight"] = (ff, d)
            shapes[p + "mlp.down_proj.weight"] = (d, ff)
    return shapes


def tensor_init_order(ssm: Mapping[str, Any], *, layer_count: int, tied: bool, att_b: bool) -> list[str]:
    c = ssm or {}
    ssm_layers = set(int(x) for x in c.get("layers", []))
    order = ["model.embed_tokens.weight"]
    if not tied:
        order.append("lm_head.weight")
    for i in range(int(layer_count)):
        p = f"model.layers.{i}."
        order.append(p + "input_layernorm.weight")
        if i in ssm_layers:
            order += [p + "ssm.in_proj.weight", p + "ssm.conv1d.weight", p + "ssm.conv1d.bias",
                      p + "ssm.dt_proj.weight", p + "ssm.dt_proj.bias",
                      p + "ssm.B_proj.weight", p + "ssm.C_proj.weight",
                      p + "ssm.A_log", p + "ssm.D", p + "ssm.out_proj.weight"]
        else:
            order += [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                      p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight"]
            if att_b:
                order += [p + "self_attn.q_proj.bias", p + "self_attn.k_proj.bias", p + "self_attn.v_proj.bias"]
            order += [p + "post_attention_layernorm.weight",
                      p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"]
    order.append("model.norm.weight")
    return order


def init_a_log(shape: Sequence[int], ssm: Mapping[str, Any]) -> torch.Tensor:
    """Stable negative diagonal decay: A = -softplus(A_log) = -linspace(0.1, 2.0, N)."""
    D_in, N = int(shape[0]), int(shape[1])
    if N <= 1:
        targets = torch.full((N,), 0.5, dtype=torch.float32)
    else:
        targets = torch.linspace(0.1, 2.0, N, dtype=torch.float32)
    a_log = torch.log(torch.expm1(targets))
    return a_log[None, :].expand(D_in, N).contiguous().clone()


def init_dt_bias(shape: Sequence[int], ssm: Mapping[str, Any]) -> torch.Tensor:
    dt_min = float(ssm.get("dt_min", 1e-3))
    dt_max = float(ssm.get("dt_max", 0.5))
    target = min(max(0.1, dt_min), max(dt_min, dt_max))
    target = max(target, 1e-6)
    val = math.log(math.expm1(target))
    return torch.full(tuple(int(x) for x in shape), float(val), dtype=torch.float32)


# ---------------------------------------------------------------- recurrence math
def selective_scan_sequential(
    u: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
    B: torch.Tensor, C: torch.Tensor, D: torch.Tensor,
    *, initial_state: torch.Tensor | None = None,
    state_edits: Mapping[int, Sequence[tuple[int, int, float]]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token-by-token selective recurrence.

    Shapes: u, dt [B,T,d_in]; A [d_in,N]; B, C [B,T,N]; D [d_in].
    Returns (y [B,T,d_in], states [B,T,d_in,N], final_state [B,d_in,N]).
    """
    Bsz, T, Din = u.shape
    N = int(A.shape[1])
    s = (torch.zeros(Bsz, Din, N, dtype=u.dtype, device=u.device)
         if initial_state is None else initial_state)
    ys: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for t in range(T):
        dt_t = dt[:, t, :, None]                  # [B,D,1]
        a_bar = torch.exp(dt_t * A[None, :, :])   # [B,D,N]
        b_bar = dt_t * B[:, t, None, :]            # [B,D,N]
        s = a_bar * s + b_bar * u[:, t, :, None]
        if state_edits and t in state_edits:
            s = s.clone()
            for (ch, st, val) in state_edits[t]:
                s[:, int(ch), int(st)] = float(val)
        states.append(s)
        y_t = (s * C[:, t, None, :]).sum(-1) + D[None, :] * u[:, t, :]
        ys.append(y_t)
    y = torch.stack(ys, dim=1) if ys else torch.zeros(Bsz, 0, Din, dtype=u.dtype, device=u.device)
    st = torch.stack(states, dim=1) if states else torch.zeros(Bsz, 0, Din, N, dtype=u.dtype, device=u.device)
    return y, st, s


def selective_scan_chunked(
    u: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
    B: torch.Tensor, C: torch.Tensor, D: torch.Tensor,
    *, initial_state: torch.Tensor | None = None,
    chunk_size: int = 4,
    state_edits: Mapping[int, Sequence[tuple[int, int, float]]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked vectorised form of the same recurrence (prefix-product scan).

    Segments are split around per-token state edits so gradients and outputs
    still match the sequential scan; within a segment the chunk formula
    ``s_t = a_cum_t * (s0 + cumsum(x_i / a_cum_i))`` is evaluated in parallel.
    """
    Bsz, T, Din = u.shape
    N = int(A.shape[1])
    cs = max(1, int(chunk_size))
    s_prev = (torch.zeros(Bsz, Din, N, dtype=u.dtype, device=u.device)
              if initial_state is None else initial_state)
    edits = state_edits or {}
    edit_positions = sorted(int(k) for k in edits.keys() if 0 <= int(k) < T)
    y_parts: list[torch.Tensor] = []
    st_parts: list[torch.Tensor] = []
    pos = 0

    def run_segment(start: int, end: int, state_in: torch.Tensor):
        ys: list[torch.Tensor] = []
        sts: list[torch.Tensor] = []
        s = state_in
        for c0 in range(start, end, cs):
            c1 = min(end, c0 + cs)
            uc = u[:, c0:c1]
            dtc = dt[:, c0:c1]
            Bc = B[:, c0:c1]
            Cc = C[:, c0:c1]
            log_a = dtc[..., None] * A[None, None, :, :]          # [B,Lc,D,N]
            cum_log_a = torch.cumsum(log_a, dim=1)
            a_cum = torch.exp(cum_log_a)
            x = dtc[..., None] * Bc[:, :, None, :] * uc[..., None]  # [B,Lc,D,N]
            inv_cum = torch.exp(-cum_log_a)
            acc = torch.cumsum(x * inv_cum, dim=1)
            stc = a_cum * (s[:, None, :, :] + acc)
            s = stc[:, -1]
            yc = (stc * Cc[:, :, None, :]).sum(-1) + D[None, None, :] * uc
            ys.append(yc)
            sts.append(stc)
        return (
            (torch.cat(ys, dim=1) if ys else u[:, :0]),
            (torch.cat(sts, dim=1) if sts else u.new_zeros(Bsz, 0, Din, N)),
            s,
        )

    for ep in edit_positions:
        if ep > pos:
            ys, sts, s_prev = run_segment(pos, ep, s_prev)
            y_parts.append(ys); st_parts.append(sts)
            pos = ep
        # single edited token: sequential update, then absolute cell overrides
        dt_t = dt[:, pos, :, None]
        a_bar = torch.exp(dt_t * A[None, :, :])
        b_bar = dt_t * B[:, pos, None, :]
        s_tok = a_bar * s_prev + b_bar * u[:, pos, :, None]
        s_tok = s_tok.clone()
        for (ch, st, val) in edits.get(pos, []):
            s_tok[:, int(ch), int(st)] = float(val)
        y_tok = (s_tok * C[:, pos, None, :]).sum(-1) + D[None, :] * u[:, pos, :]
        y_parts.append(y_tok[:, None, :])
        st_parts.append(s_tok[:, None, :, :])
        s_prev = s_tok
        pos = ep + 1
    if pos < T:
        ys, sts, s_prev = run_segment(pos, T, s_prev)
        y_parts.append(ys); st_parts.append(sts)
    y = torch.cat(y_parts, dim=1) if y_parts else u.new_zeros(Bsz, 0, Din)
    states = torch.cat(st_parts, dim=1) if st_parts else u.new_zeros(Bsz, 0, Din, N)
    return y, states, s_prev


def hand_fixture_check() -> dict[str, Any]:
    """Hand-computed first two updates for a scalar fixture (d_in=1, N=1, K=1).

    Fixture: A=-1, dt=[ln 2, ln 2], B=[1, 1], C=[1, 1], D=0.5, u=[1, 2].
    Hand values: a_bar=0.5; s0=ln2; y0=ln2+0.5; s1=2.5 ln2; y1=2.5 ln2+1.
    """
    ln2 = math.log(2.0)
    u = torch.tensor([[[1.0], [2.0]]], dtype=torch.float32)
    dt = torch.tensor([[[ln2], [ln2]]], dtype=torch.float32)
    A = torch.tensor([[-1.0]], dtype=torch.float32)
    B = torch.tensor([[[1.0], [1.0]]], dtype=torch.float32)
    C = torch.tensor([[[1.0], [1.0]]], dtype=torch.float32)
    D = torch.tensor([0.5], dtype=torch.float32)
    y, states, _final = selective_scan_sequential(u, dt, A, B, C, D)
    yc, states_c, _ = selective_scan_chunked(u, dt, A, B, C, D, chunk_size=1)
    manual_s = [ln2, 2.5 * ln2]
    manual_y = [ln2 + 0.5, 2.5 * ln2 + 1.0]
    s_diff = max(abs(float(states[0, t, 0, 0]) - manual_s[t]) for t in range(2))
    y_diff = max(abs(float(y[0, t, 0]) - manual_y[t]) for t in range(2))
    chunk_diff = max(float((y - yc).abs().max()), float((states - states_c).abs().max()))
    return {
        "kind": "scalar_hand_fixture",
        "fixture": {"d_in": 1, "state_dim": 1, "A": -1.0, "dt": [ln2, ln2],
                    "B": [1.0, 1.0], "C": [1.0, 1.0], "D": 0.5, "u": [1.0, 2.0]},
        "manual_states": manual_s,
        "manual_outputs": manual_y,
        "scan_states": [float(states[0, t, 0, 0]) for t in range(2)],
        "scan_outputs": [float(y[0, t, 0]) for t in range(2)],
        "max_state_diff": float(s_diff),
        "max_output_diff": float(y_diff),
        "chunked_max_diff": float(chunk_diff),
        "matched": bool(s_diff <= 1e-6 and y_diff <= 1e-6 and chunk_diff <= 1e-6),
        "tolerance": 1e-6,
    }


# ---------------------------------------------------------------- documentation
def recurrence_doc(ssm: Mapping[str, Any]) -> dict[str, Any]:
    c = ssm or {}
    Din = int(c.get("inner_size", 0)); N = int(c.get("state_dim", 0)); K = int(c.get("conv_kernel", 0))
    return {
        "name": "selective recurrent state-space block (selective_zoh)",
        "recurrence": "selective_zoh",
        "discretization": "zero-order-hold decay A_bar = exp(dt * A); Euler input B_bar = dt * B",
        "equations": [
            "x_t = RMSNorm(h_t)  (pre-norm gain input_layernorm.weight)",
            "[u_raw_t, z_t] = x_t @ W_in^T   with W_in shape [2*d_in, d]; rows [0:d_in) = u_raw, rows [d_in:2*d_in) = gate pre-activation z",
            "c_t = b_conv + sum_{k=0}^{K-1} w_conv[channel, k] * u_raw_{t-k},  u_raw_{<0} = 0; buffer stores the last K-1 inputs per channel",
            "dt_t = decay_scale * clamp(softplus(c_t @ W_dt^T + b_dt), dt_min, dt_max)  (input-dependent time step per channel)",
            "B_t = c_t @ W_B^T  [B,T,N]   and   C_t = c_t @ W_C^T  [B,T,N]   (input-dependent coefficients)",
            "A = -softplus(A_log) < 0  [d_in,N]  (learned diagonal decay; always negative and finite)",
            "A_bar_t = exp(dt_t[:,None] * A)  [B,T,d_in,N]   and   B_bar_t = dt_t[:,None] * B_t[:,None,:]",
            "s_t = A_bar_t * s_{t-1} + B_bar_t * c_t[:,:,None],  s_{-1} = 0  (or edited state cells)",
            "y_t = sum_n C_t[n] * s_t[:,:,n] + D * c_t   (D is the learned per-channel skip connection)",
            "g_t = silu(z_t); out_t = (y_t * g_t) @ W_out^T; h_{t+1} = h_t + out_t",
        ],
        "shapes": {
            "d_model": "d", "d_inner": Din, "state_dim": N, "conv_kernel": K,
            "u_raw": ["B", "T", Din], "z": ["B", "T", Din], "c": ["B", "T", Din],
            "dt": ["B", "T", Din], "B": ["B", "T", N], "C": ["B", "T", N],
            "A": [Din, N], "A_bar": ["B", "T", Din, N], "state": ["B", Din, N],
            "conv_buffer": ["B", Din, max(0, K - 1)], "y": ["B", "T", Din],
            "out": ["B", "T", "d"],
        },
        "stability": {
            "A_negative": True, "A_definition": "-softplus(A_log)",
            "dt_bounds": [float(c.get("dt_min", 0)), float(c.get("dt_max", 0))],
            "decay_scale_bounds": [STATE_DECAY_MIN, STATE_DECAY_MAX],
            "guarantee": "for finite A_log and dt > 0, 0 < A_bar = exp(dt * A) < 1, so the linear recurrence is contractive and states remain finite",
        },
        "gate": "silu(z_t)", "skip": "D * c_t",
        "parameter_inventory_note": "every tensor listed under parameter_inventory is stored F32 and trainable via PyTorch autograd",
    }


def parameter_inventory(ssm: Mapping[str, Any], *, hidden_size: int, heads: int, kv_heads: int,
                        head_dim: int, ff: int, vocab: int, tied: bool, att_b: bool,
                        layer_count: int) -> dict[str, Any]:
    """Trainable parameter inventory with shapes and roles for every stored tensor."""
    cfg_summary = {
        "hidden_size": hidden_size, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "head_dim": head_dim, "intermediate_size": ff, "vocab_size": vocab,
        "num_hidden_layers": layer_count, "tie_word_embeddings": tied,
        "attention_bias": att_b, "ssm": dict(ssm or {}),
    }
    shapes = expected_shapes(cfg_summary)
    ssm_layers = set(int(x) for x in (ssm or {}).get("layers", []))
    roles = {
        "model.embed_tokens.weight": "token embedding lookup",
        "lm_head.weight": "untied output projection to vocab logits",
        "model.norm.weight": "final RMSNorm gain",
        "input_layernorm.weight": "pre-block RMSNorm gain",
        "ssm.in_proj.weight": "learned input projection [u_raw; gate pre-activation z]",
        "ssm.conv1d.weight": "causal depthwise convolution kernel",
        "ssm.conv1d.bias": "causal depthwise convolution bias",
        "ssm.dt_proj.weight": "input-dependent time step projection",
        "ssm.dt_proj.bias": "input-dependent time step bias (inverse-softplus init)",
        "ssm.B_proj.weight": "input-dependent state input coefficient B",
        "ssm.C_proj.weight": "input-dependent state output coefficient C",
        "ssm.A_log": "learned diagonal decay parameter; A = -softplus(A_log)",
        "ssm.D": "learned per-channel skip connection",
        "ssm.out_proj.weight": "output projection after SiLU gate",
        "self_attn.q_proj.weight": "attention query projection",
        "self_attn.k_proj.weight": "attention key projection",
        "self_attn.v_proj.weight": "attention value projection",
        "self_attn.o_proj.weight": "attention output projection",
        "self_attn.q_proj.bias": "attention query bias",
        "self_attn.k_proj.bias": "attention key bias",
        "self_attn.v_proj.bias": "attention value bias",
        "post_attention_layernorm.weight": "post-attention pre-MLP RMSNorm gain",
        "mlp.gate_proj.weight": "gated MLP gate projection",
        "mlp.up_proj.weight": "gated MLP up projection",
        "mlp.down_proj.weight": "gated MLP down projection",
    }
    entries: list[dict[str, Any]] = []
    for name, shape in shapes.items():
        layer = None; block = "global"
        if name.startswith("model.layers."):
            parts = name.split(".")
            layer = int(parts[2])
            tail = ".".join(parts[3:])
            block = "ssm" if layer in ssm_layers else "attention"
            role = roles.get(tail, roles.get(name, "trainable parameter"))
        else:
            role = roles.get(name, "trainable parameter")
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                block = "embedding_head"
            elif name == "model.norm.weight":
                block = "final_norm"
        numel = int(math.prod(shape))
        entries.append({
            "name": name, "shape": list(shape), "params": numel, "layer": layer,
            "block": block, "role": role, "trainable": True, "dtype": "F32",
        })
    total = sum(int(e["params"]) for e in entries)
    ssm_params = sum(int(e["params"]) for e in entries if e["block"] == "ssm")
    attention_params = sum(int(e["params"]) for e in entries if e["block"] == "attention")
    return {
        "total_params": int(total), "trainable_params": int(total),
        "ssm_params": int(ssm_params), "attention_layer_params": int(attention_params),
        "tensor_count": len(entries), "tensors": entries,
        "by_block": {
            "ssm": int(ssm_params), "attention_layers": int(attention_params),
            "embedding_head": int(sum(int(e["params"]) for e in entries if e["block"] == "embedding_head")),
            "final_norm": int(sum(int(e["params"]) for e in entries if e["block"] == "final_norm")),
        },
        "note": "all tensors are trainable; SSM layer tensors are executed by the selective recurrence and attention-layer tensors by causal attention + MLP",
    }


def memory_comparison(ssm: Mapping[str, Any], *, Hkv: int, dh: int, P: int, B: int = 1) -> dict[str, Any]:
    c = ssm or {}
    Din = int(c.get("inner_size", 0)); N = int(c.get("state_dim", 0)); K = int(c.get("conv_kernel", 0))
    ssm_layers = list(int(x) for x in c.get("layers", []))
    attn_layers = list(int(x) for x in c.get("attention_layers", []))
    state_bytes_per_layer = 4 * B * Din * N
    conv_bytes_per_layer = 4 * B * Din * max(0, K - 1)
    recurrent_per_layer = state_bytes_per_layer + conv_bytes_per_layer
    recurrent_total = len(ssm_layers) * recurrent_per_layer
    kv_per_token = 2 * len(attn_layers) * int(Hkv) * int(dh) * 4
    points = sorted(set([1, min(4, max(1, P)), min(16, max(1, P)), max(1, P)]))
    growth = [
        {
            "tokens": int(t),
            "recurrent_bytes_fp32": int(recurrent_total),
            "kv_bytes_fp32": int(t * kv_per_token),
            "total_bytes_fp32": int(recurrent_total + t * kv_per_token),
        }
        for t in points
    ]
    return {
        "batch": int(B),
        "ssm_layers": ssm_layers,
        "attention_layers": attn_layers,
        "recurrent": {
            "kind": "selective_recurrent_state_plus_causal_conv_buffer",
            "state_shape_per_layer": [Din, N],
            "conv_buffer_shape_per_layer": [Din, max(0, K - 1)],
            "state_bytes_per_layer_fp32": int(state_bytes_per_layer),
            "conv_buffer_bytes_per_layer_fp32": int(conv_bytes_per_layer),
            "bytes_per_layer_fp32": int(recurrent_per_layer),
            "bytes_total_fp32": int(recurrent_total),
            "independent_of_sequence_length": True,
            "editable": ["decay_scale", "layer_decay_scales", "state_edits"],
        },
        "kv": {
            "kind": "attention_layers_kv_cache",
            "layers": attn_layers,
            "bytes_per_token_fp32": int(kv_per_token),
            "bytes_at_context_fp32": int(kv_per_token * max(1, P)),
            "grows_with_sequence_length": True,
            "note": ("pure selective state-space stack: no attention layers and no KV cache (0 B/token)" if not attn_layers else
                     f"only attention layers {attn_layers} use KV ({kv_per_token} B/token); SSM layers never write KV"),
        },
        "growth": growth,
        "distinct_from_kv": True,
        "note": "recurrent state + conv buffer is fixed-size per SSM layer regardless of token count; KV cache exists only for attention layers and grows linearly with tokens",
    }


def capabilities_from_summary(summary: Mapping[str, Any], tok: Mapping[str, Any] | None = None,
                              *, compatible: bool = True) -> dict[str, Any]:
    c = summary or {}
    ssm = c.get("ssm") or {}
    tok = tok or {}
    mode = c.get("arch_mode") or ssm.get("arch_mode") or "ssm"
    d = c.get("hidden_size"); H = c.get("num_attention_heads"); Hkv = c.get("num_key_value_heads")
    dh = c.get("head_dim"); L = c.get("num_hidden_layers"); ff = c.get("intermediate_size")
    V = c.get("vocab_size"); P = c.get("max_position_embeddings")
    Din = ssm.get("inner_size"); N = ssm.get("state_dim"); K = ssm.get("conv_kernel")
    ssm_layers = list(ssm.get("layers") or [])
    attn_layers = list(ssm.get("attention_layers") or [])
    has_attn = bool(attn_layers)
    mem = memory_comparison(ssm, Hkv=int(Hkv or 1), dh=int(dh or 1), P=int(P or 1)) if ssm else None
    kv_per_token = 2 * len(attn_layers) * int(Hkv or 1) * int(dh or 1) * 4
    unavailable_attention = [] if has_attn else [
        "attention_patterns", "kv_cache", "attention_head_ablation", "kv_cache_edit", "cross_attention",
    ]
    base = R._capabilities(c, tok, compatible=compatible)
    base["configuration"] = {
        "supported": bool(c),
        "detail": f"local validated glassbox selective state-space config ({mode}); offline, no remote config or executable hooks",
        "fields": sorted(c.keys()), "arch_mode": mode,
        "ssm_layers": ssm_layers, "attention_layers": attn_layers,
        "state_dim": N, "inner_size": Din, "conv_kernel": K,
        "dt_min": ssm.get("dt_min"), "dt_max": ssm.get("dt_max"),
        "recurrence": ssm.get("recurrence"), "skip": ssm.get("skip"), "gate": ssm.get("gate"),
        "tie_policy": "tied embedding/head" if c.get("tie_word_embeddings") else "untied explicit head",
        "norm_kind": "rmsnorm", "activation": c.get("hidden_act"), "position_scheme": "rope",
        "ssm": copy.deepcopy(ssm),
    }
    base["shapes"] = {
        "supported": bool(c),
        "detail": f"{L} layers: {len(ssm_layers)} selective SSM layer(s) {ssm_layers} + {len(attn_layers)} attention layer(s) {attn_layers}",
        "hidden_size": d, "intermediate_size": ff, "layers": L,
        "ssm_layers": ssm_layers, "attention_layers": attn_layers,
        "heads": H, "kv_heads": Hkv, "head_dim": dh, "vocab_size": V, "context": P,
        "inner_size": Din, "state_dim": N, "conv_kernel": K,
    }
    base["weights"] = {
        "supported": bool(c), "format": "safetensors",
        "tied_embeddings": bool(c.get("tie_word_embeddings")),
        "allowed_dtypes": list(R._DTYPE_SIZES.keys()),
        "detail": "local safetensors; SSM layers store in_proj/conv1d/dt_proj/B_proj/C_proj/A_log/D/out_proj; originals are read-only",
    }
    base["graph_operations"] = {
        "supported": bool(c), "hookable": True,
        "detail": "causal LM stack mixing selective recurrent SSM layers (norm -> in_proj -> causal conv -> dt/B/C -> discretize -> state update -> skip/gate -> out_proj) with optional causal attention + MLP layers",
        "operations": ["embed"] + (["ssm_input_norm", "ssm_in_proj", "ssm_conv1d", "ssm_dt_softplus",
                                    "ssm_B_proj", "ssm_C_proj", "ssm_discretize", "ssm_state_update",
                                    "ssm_output", "ssm_gate", "ssm_out_proj", "ssm_add"] if ssm_layers else [])
        + (["attn_input_norm", "q_proj", "k_proj", "v_proj", "rope", "scores", "pattern", "value_mix",
            "o_proj", "attn_add", "mlp_norm", "mlp_gate", "mlp_up", "mlp_activation", "mlp_down", "mlp_add"] if has_attn else [])
        + ["final_norm", "logits"],
    }
    base["cache"] = {
        "supported": bool(c),
        "kind": "distinct_recurrent_memory_and_optional_attention_kv",
        "detail": "recurrent state + conv buffer per SSM layer is fixed-size and independent of sequence length; KV cache exists only for attention layers (none in pure SSM)",
        "recurrent_memory": mem["recurrent"] if mem else None,
        "kv_cache": mem["kv"] if mem else None,
        "distinct": True,
        "recurrent_bytes_fp32": int(mem["recurrent"]["bytes_total_fp32"]) if mem else 0,
        "kv_bytes_per_token_fp32": int(kv_per_token),
        "attention_layers": attn_layers,
        "ssm_layers": ssm_layers,
    }
    base["edits"] = {
        "supported": bool(c), "workspace_scoped": True, "weight_edits": True, "knob_overrides": True,
        "interventions": True, "decay_scale": True, "layer_decay_scales": True, "state_edits": True,
        "detail": "editable per-layer decay scale and recurrent state cell overrides; apply/reset/compare route through /api/state/*",
    }
    base["gradients"] = {
        "supported": bool(c), "autograd": True, "trainable": "all stored tensors",
        "detail": "PyTorch autograd through the selective recurrence, chunked scan, causal convolution and optional attention layers; routed via /api/state/gradients",
    }
    base["modality"] = {"supported": bool(c), "detail": "text-only causal language model", "modalities": ["text"]}
    base["stop_policy"] = {
        "supported": bool(c), "eos_ids": list(c.get("eos_token_ids") or []),
        "eos_id": tok.get("eos_id") if tok else None,
        "detail": "causal LM vocabulary; legacy generation/control endpoints are disabled for state models and routed through explicit recurrent memory endpoints",
    }
    base["tokenizer"] = {
        "supported": bool(tok), "vocab_size": tok.get("effective_vocab_size") if tok else None,
        "special_tokens": tok.get("special_tokens") if tok else None,
        "merges": tok.get("merges") if tok else None,
        "detail": "byte-level BPE tokenizer",
    }
    base["position_encoding"] = {
        "supported": bool(c), "scheme": "rope",
        "detail": "attention layers use RoPE on q/k; SSM layers are position-aware through the causal convolution buffer and recurrence",
        "rope_theta": c.get("rope_theta"), "rope_scale": c.get("rope_scale", 1.0),
        "max_positions": P,
    }
    base["rope"] = {"supported": True, "reason": None,
                    "detail": "RoPE controls apply only to attention layers in hybrid stacks; SSM layers ignore RoPE",
                    "controls_enabled": ["rope_theta", "rope_scale", "use_rope"]}
    base["gate"] = {"supported": True, "reason": None,
                    "detail": "SSM layers gate the state output with SiLU(z); hybrid attention layers have gated SwiGLU MLP",
                    "controls_enabled": ["gate_proj", "gated_formula", "activation"]}
    base["moe"] = {"supported": False, "reason": "state_arch_no_moe",
                   "detail": "mixture-of-experts is not combined with state-space or hybrid modes"}
    base["recurrent_memory"] = {
        "supported": True, "kind": "selective_recurrent_state_plus_causal_conv_buffer",
        "detail": "per-SSM-layer fixed-size recurrent state [B, d_inner, state_dim] and causal conv buffer [B, d_inner, K-1]; independent of sequence length; distinct from KV",
        "ssm_layers": ssm_layers, "state_dim": N, "inner_size": Din, "conv_kernel": K,
        "bytes_total_fp32": int(mem["recurrent"]["bytes_total_fp32"]) if mem else 0,
        "bytes_per_layer_fp32": int(mem["recurrent"]["bytes_per_layer_fp32"]) if mem else 0,
        "distinct_from_kv": True, "editable": ["decay_scale", "layer_decay_scales", "state_edits"],
        "memory_comparison": mem,
    }
    base["attention"] = {
        "supported": has_attn, "layers": attn_layers, "ssm_layers": ssm_layers,
        "detail": ("hybrid stack: causal attention patterns and KV exist only in attention layers; SSM layers have no attention" if has_attn
                   else "pure selective state-space stack: no attention layers; attention tools are unavailable"),
        "available_tools": (["attention_patterns", "kv_cache"] if has_attn else []),
        "unavailable_tools": unavailable_attention + (["cross_attention"] if has_attn else []),
        "unavailable": ([] if has_attn else ["attention_patterns", "kv_cache", "attention_head_ablation", "kv_cache_edit", "cross_attention"]),
    }
    base["kv_cache"] = {
        "supported": has_attn, "available": has_attn, "layers": attn_layers,
        "bytes_per_token_fp32": int(kv_per_token),
        "detail": ("KV cache exists only for attention layers; SSM recurrent memory is a separate fixed-size store" if has_attn
                   else "no attention layers: KV cache is unavailable (0 B/token); recurrent memory is fixed-size and distinct"),
    }
    base["stepping"] = {
        "supported": True, "routed_via": "recurrent_memory.stepping", "endpoint": "/api/state/step",
        "detail": "manual operation-boundary stepping of the real Python generator (embed, SSM conv/dt/state-update/gate, optional attention, final norm, logits); no autoplay",
    }
    base["gradients"]["routed_via"] = "recurrent_memory.gradients"
    base["gradients"]["endpoint"] = "/api/state/gradients"
    base["replay"] = {
        "supported": True, "routed_via": "recurrent_memory.replay", "endpoint": "/api/state/replay",
        "detail": "deterministic replay from zero initial recurrent state with cached-vs-fresh comparison and recurrent memory digest",
    }
    base["checkpoint"] = {
        "supported": True, "routed_via": "recurrent_memory.checkpoint", "endpoint": "/api/state/checkpoint",
        "detail": "snapshot active live weights (including workspace edits) into the owner-private BuiltModelStore; loadable via builder reload/swap",
    }
    base["ssm"] = {
        "supported": bool(c), "arch_mode": mode, "ssm_layers": ssm_layers,
        "attention_layers": attn_layers, "state_dim": N, "inner_size": Din,
        "conv_kernel": K, "dt_min": ssm.get("dt_min"), "dt_max": ssm.get("dt_max"),
        "recurrence": copy.deepcopy(ssm),
        "supports_recurrent_memory": True, "supports_attention_layers": has_attn,
        "supports_decay_edit": True, "supports_state_edit": True,
        "supports_stepping": True, "supports_gradients": True, "supports_replay": True,
        "supports_checkpoint": True,
        "unavailable_attention_tools": unavailable_attention,
    }
    base["arch_mode"] = mode
    base["ssm_layers"] = ssm_layers
    base["attention_layers"] = attn_layers
    base["state_dim"] = N
    base["inner_size"] = Din
    base["conv_kernel"] = K
    base["dt_min"] = ssm.get("dt_min")
    base["dt_max"] = ssm.get("dt_max")
    if not compatible:
        for key in ("position_encoding", "rope", "gate", "ssm", "recurrent_memory", "attention",
                    "kv_cache", "stepping", "gradients", "replay", "checkpoint"):
            if key in base:
                base[key]["compatible_with_checkpoint"] = False
    return base


# ---------------------------------------------------------------- adapter
class StateAdapter:
    """Local registry adapter for glassbox SSM and hybrid checkpoints."""
    adapter_id = "glassbox-state-local"
    family = "state_recurrent"
    model_types = tuple(STATE_MODEL_TYPES.keys())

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
        return parse_state_config(cfg)

    def _validate_tokenizer(self, raw_tok: bytes, cfg_summary: Mapping[str, Any] | None,
                            limits: Mapping[str, int]):
        R = self._r
        summary, reasons = R.SmolLMAdapter()._validate_tokenizer(raw_tok, cfg_summary, limits)
        if summary is not None and cfg_summary is not None:
            try:
                specials = summary.get("special_tokens") or []
                for tid in cfg_summary.get("eos_token_ids") or []:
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
        ssm = cfg.get("ssm") or {}
        summary = {
            "format": plan["format"], "shards": [s["name"] for s in plan["shards"]],
            "shard_count": len(plan["shards"]), "tensor_count": len(tensor_entries),
            "params": int(params), "dtypes": sorted(dtypes), "storage_bytes": int(storage_bytes),
            "compute_bytes": int(compute_bytes), "total_file_bytes": int(total_file_bytes),
            "estimated_allocation_bytes": int(estimated),
            "tied_embeddings": bool(cfg.get("tie_word_embeddings", True)),
            "ssm_layers": list(ssm.get("layers") or []),
            "attention_layers": list(ssm.get("attention_layers") or []),
        }
        plan["index"] = index_meta
        plan["config_summary"] = dict(cfg)
        return summary, reasons, plan

    def _capabilities(self, cfg: Mapping[str, Any], tok: Mapping[str, Any], *, compatible: bool) -> dict[str, Any]:
        return capabilities_from_summary(cfg or {}, tok or {}, compatible=compatible)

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
        if cfg_summary is not None and all(k in cfg_summary for k in ("hidden_size", "num_hidden_layers", "ssm")):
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
                "source": "local glassbox selective state-space metadata inspected before allocation",
                "compatibility": "green only when state config, tokenizer, tensor shapes, dtypes, special IDs and memory limits validate",
                "values": "authoritative forward passes, recurrence, decay edits and gradients are computed in Python after load",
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
            model = StateModel(path, state_dict=tensors, model_info=self._public(info))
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
            raise R._err("load_failed", f"could not load local state-space checkpoint: {type(exc).__name__}: {exc}",
                         status=409, reason="load_failed", model_id=info.get("id"))


# ---------------------------------------------------------------- model
@dataclass
class SsmCapture:
    layer: int
    states: torch.Tensor
    final_state: torch.Tensor
    conv_buffer: torch.Tensor
    conv_out: torch.Tensor
    u_raw: torch.Tensor
    gate_pre: torch.Tensor
    gate: torch.Tensor
    dt: torch.Tensor
    a_bar: torch.Tensor
    b_t: torch.Tensor
    c_t: torch.Tensor
    A: torch.Tensor
    D: torch.Tensor
    y: torch.Tensor
    out: torch.Tensor
    in_proj: torch.Tensor


@dataclass
class AttnCapture:
    layer: int
    pattern: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    z: torch.Tensor
    attn_out: torch.Tensor
    mlp_out: torch.Tensor
    resid_post: torch.Tensor


@dataclass
class StateResult:
    logits: torch.Tensor
    h: torch.Tensor
    hf: torch.Tensor
    ssm: list[SsmCapture]
    attn: list[AttnCapture]
    positions: torch.Tensor
    mask: torch.Tensor

    def final_states(self) -> dict[int, torch.Tensor]:
        return {c.layer: c.final_state for c in self.ssm}


class StateModel:
    """From-scratch selective state-space / hybrid causal language model."""

    def __init__(self, path: str | Path, *, state_dict: Mapping[str, torch.Tensor] | None = None,
                 model_info: Mapping[str, Any] | None = None):
        path = Path(path)
        self.path = path
        self.name = path.name
        raw_cfg = json.loads((path / "config.json").read_text())
        summary, reasons = parse_state_config(raw_cfg)
        if summary is None or reasons:
            msg = reasons[0]["message"] if reasons else "invalid state-space config"
            raise ValueError(f"unsupported state-space config: {msg}")
        self.cfg = copy.deepcopy(raw_cfg)
        self.cfg_summary = summary
        ssm = summary["ssm"]
        self.ssm = copy.deepcopy(ssm)
        self.arch_mode = str(ssm["arch_mode"])
        self.family = str(summary.get("glassbox_family") or "llama")
        self.d = int(summary["hidden_size"])
        self.H = int(summary["num_attention_heads"])
        self.Hkv = int(summary["num_key_value_heads"])
        self.dh = int(summary["head_dim"])
        self.L = int(summary["num_hidden_layers"])
        self.ff = int(summary["intermediate_size"])
        self.V = int(summary["vocab_size"])
        self.P = int(summary["max_position_embeddings"])
        self.tied = bool(summary.get("tie_word_embeddings", True))
        self.att_b = bool(summary.get("attention_bias", False))
        self.ssm_layers: list[int] = [int(x) for x in ssm.get("layers", [])]
        self.attention_layers: list[int] = [int(x) for x in ssm.get("attention_layers", [])]
        self.state_dim = int(ssm["state_dim"])
        self.inner_size = int(ssm["inner_size"])
        self.conv_kernel = int(ssm["conv_kernel"])
        self.dt_min = float(ssm["dt_min"])
        self.dt_max = float(ssm["dt_max"])
        self.position_scheme = "rope"
        self.supports_rope = True
        self.supports_gate = True
        self.fused_qkv = False
        self.adapter_id = str((model_info or {}).get("adapter_id") or "glassbox-state-local")
        self.model_id = (model_info or {}).get("id")
        self.model_fingerprint = (model_info or {}).get("fingerprint")
        self.moe_cfg = None
        self.moe_layers: set[int] = set()
        self.variant_config = copy.deepcopy(summary.get("variant") or {})
        self.variant_profile = f"state_{self.arch_mode}"
        self.tokenizer_template = summary.get("tokenizer_template")
        self.rope_scaling = copy.deepcopy(summary.get("rope_scaling"))
        self.rope_scale_default = float(summary.get("rope_scale", 1.0) or 1.0)
        self.position_context_limit = self.P
        self.effective_position_limit = int(math.floor(self.P * self.rope_scale_default))
        self.enforce_position_policy = True
        self.prompt_truncation_policy = "reject"
        self.supports_causal_generation = True
        self.requires_source = False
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
            causal=True,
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
            raise ValueError(f"state checkpoint tensor inventory mismatch missing={missing[:4]} extra={extra[:4]}")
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
        return self.W["model.embed_tokens.weight"]

    @property
    def U(self) -> torch.Tensor:
        return self.W.get("lm_head.weight", self.W["model.embed_tokens.weight"])

    @property
    def norm_w(self) -> torch.Tensor:
        return self.W["model.norm.weight"]

    def lw(self, i: int, part: str) -> torch.Tensor:
        return self.W[f"model.layers.{i}.{part}.weight"]

    def graph_plan(self, knobs: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        kn = self._knobs(knobs)
        plan = []
        for i in range(self.L):
            kind = "ssm" if i in set(self.ssm_layers) else "attention"
            plan.append({
                "slot": i, "slot_id": f"layer-{i}", "source": i, "occurrence": 0,
                "kind": kind, "mask": "causal" if kind == "attention" else "recurrent_causal",
                "bypass": False, "attn_scale": float(kn["attn_scale"]),
                "mlp_scale": 1.0, "activation": "inherit", "input_norm": True, "post_norm": True,
                "rope": "on" if (kind == "attention" and kn["use_rope"]) else "off",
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

    def _positions(self, raw: Any, T: int, limit: int, label: str) -> torch.Tensor:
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

    # ------------------------------------------------------------- layer helpers
    def _ssm_forward_gen(self, h: torch.Tensor, li: int, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
                         *, decay_scale: float = 1.0,
                         state_edits: Mapping[int, Sequence[tuple[int, int, float]]] | None = None,
                         scan: str = "sequential", chunk_size: int = 4, op=None):
        """Execute one selective SSM layer, yielding at each real operation boundary."""
        Bsz, T, _ = h.shape
        d = self.d
        Din, N, K = self.inner_size, self.state_dim, self.conv_kernel
        p = f"model.layers.{li}."
        eps = float(kn["rms_eps"])
        layer_norms = bool(kn["layer_norms"])
        x = self._norm(h, W[p + "input_layernorm.weight"], eps) if layer_norms else h
        if op is not None:
            yield from op("ssm_input_norm", x, ["batch", "token", "hidden"], li,
                          details={"eps": eps, "enabled": layer_norms, "kind": "ssm"})
        W_in = W[p + "ssm.in_proj.weight"]
        in_proj = x @ W_in.T
        if op is not None:
            yield from op("ssm_in_proj", in_proj, ["batch", "token", "inner2"], li,
                          details={"shape": [2 * Din, d], "split": "rows [0:d_inner) = u_raw, [d_inner:2*d_inner) = gate pre-activation z"})
        u_raw = in_proj[..., :Din]
        z = in_proj[..., Din:]
        conv_w = W[p + "ssm.conv1d.weight"]
        conv_b = W[p + "ssm.conv1d.bias"]
        if K > 1:
            left = F.pad(u_raw.transpose(1, 2), (K - 1, 0))
            conv_out = F.conv1d(left, conv_w, conv_b, groups=Din)[:, :, :T].transpose(1, 2)
            conv_buffer = left[:, :, T:].contiguous()
        else:
            conv_out = u_raw * conv_w[:, 0, 0][None, None, :] + conv_b[None, None, :]
            conv_buffer = u_raw.new_zeros(Bsz, Din, 0)
        if op is not None:
            yield from op("ssm_conv1d", conv_out, ["batch", "token", "inner"], li,
                          details={"kernel": K, "causal_left_padding": K - 1, "conv_buffer_shape": [Bsz, Din, max(0, K - 1)]})
        dt_pre = conv_out @ W[p + "ssm.dt_proj.weight"].T + W[p + "ssm.dt_proj.bias"]
        dt = torch.clamp(F.softplus(dt_pre), min=self.dt_min, max=self.dt_max) * float(decay_scale)
        if op is not None:
            yield from op("ssm_dt_softplus", dt, ["batch", "token", "inner"], li,
                          details={"dt_min": self.dt_min, "dt_max": self.dt_max, "decay_scale": float(decay_scale),
                                   "formula": "decay_scale * clamp(softplus(conv @ W_dt^T + b_dt), dt_min, dt_max)"})
        b_t = conv_out @ W[p + "ssm.B_proj.weight"].T
        if op is not None:
            yield from op("ssm_B_proj", b_t, ["batch", "token", "state"], li,
                          details={"formula": "B_t = c_t @ W_B^T", "state_dim": N})
        c_t = conv_out @ W[p + "ssm.C_proj.weight"].T
        if op is not None:
            yield from op("ssm_C_proj", c_t, ["batch", "token", "state"], li,
                          details={"formula": "C_t = c_t @ W_C^T", "state_dim": N})
        A = -F.softplus(W[p + "ssm.A_log"])
        a_bar = torch.exp(dt[..., None] * A[None, None, :, :])
        if op is not None:
            yield from op("ssm_discretize", a_bar, ["batch", "token", "inner", "state"], li,
                          details={"A": "-softplus(A_log)", "A_bar": "exp(dt * A)", "B_bar": "dt * B"})
        D = W[p + "ssm.D"]
        if scan == "chunked":
            y, states, final_state = selective_scan_chunked(
                conv_out, dt, A, b_t, c_t, D, chunk_size=chunk_size, state_edits=state_edits,
            )
        else:
            y, states, final_state = selective_scan_sequential(
                conv_out, dt, A, b_t, c_t, D, state_edits=state_edits,
            )
        if op is not None:
            yield from op("ssm_state_update", states, ["batch", "token", "inner", "state"], li,
                          details={"state_shape": [Bsz, Din, N], "recurrent_memory_bytes_fp32": int(4 * (Din * N + Din * max(0, K - 1))),
                                   "final_state_shape": [Bsz, Din, N], "scan": scan, "chunk_size": int(chunk_size)})
        if op is not None:
            yield from op("ssm_output", y, ["batch", "token", "inner"], li,
                          details={"formula": "y_t = sum_n C_t[n] * s_t[:,n] + D * c_t", "skip": "D"})
        gate = F.silu(z)
        if op is not None:
            yield from op("ssm_gate", gate, ["batch", "token", "inner"], li,
                          details={"formula": "gate = silu(z_t)", "gate_pre_shape": [Bsz, T, Din]})
        y_gated = y * gate
        out = y_gated @ W[p + "ssm.out_proj.weight"].T
        if op is not None:
            yield from op("ssm_out_proj", out, ["batch", "token", "hidden"], li,
                          details={"weight": "ssm.out_proj.weight"})
        h_new = h + out
        if op is not None:
            yield from op("ssm_add", h_new, ["batch", "token", "hidden"], li,
                          details={"residual_branch": "ssm_recurrent"})
        cap = SsmCapture(
            layer=li, states=states, final_state=final_state, conv_buffer=conv_buffer,
            conv_out=conv_out, u_raw=u_raw, gate_pre=z, gate=gate, dt=dt, a_bar=a_bar,
            b_t=b_t, c_t=c_t, A=A, D=D, y=y, out=out, in_proj=in_proj,
        )
        return h_new, cap

    def _ssm_forward(self, h: torch.Tensor, li: int, W: Mapping[str, torch.Tensor], kn: Mapping[str, Any],
                     **kwargs) -> tuple[torch.Tensor, SsmCapture]:
        gen = self._ssm_forward_gen(h, li, W, kn, **kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    def _attn_forward_gen(self, h: torch.Tensor, li: int, pos: torch.Tensor, W: Mapping[str, torch.Tensor],
                          kn: Mapping[str, Any], op=None):
        Bsz, T, _ = h.shape
        d, H, Hkv, dh = self.d, self.H, self.Hkv, self.dh
        p = f"model.layers.{li}."
        eps = float(kn["rms_eps"])
        act_fn = _ACTIVATIONS.get(str(kn["act_fn"]), F.silu)
        layer_norms = bool(kn["layer_norms"])
        scale = float(kn["attn_scale"]) / math.sqrt(dh)
        x = self._norm(h, W[p + "input_layernorm.weight"], eps) if layer_norms else h
        if op is not None:
            yield from op("attn_input_norm", x, ["batch", "token", "hidden"], li, details={"eps": eps, "enabled": layer_norms, "kind": "attention"})
        q = self._linear(x, p + "self_attn.q_proj", W).view(Bsz, T, H, dh)
        if op is not None:
            yield from op("q_proj", q, ["batch", "token", "head", "d_head"], li)
        k = self._linear(x, p + "self_attn.k_proj", W).view(Bsz, T, Hkv, dh)
        if op is not None:
            yield from op("k_proj", k, ["batch", "token", "kv_head", "d_head"], li)
        v = self._linear(x, p + "self_attn.v_proj", W).view(Bsz, T, Hkv, dh)
        if op is not None:
            yield from op("v_proj", v, ["batch", "token", "kv_head", "d_head"], li)
        if bool(kn["use_rope"]):
            cos, sin = self._rope_tables(pos, kn)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            if op is not None:
                yield from op("rope", k, ["batch", "token", "kv_head", "d_head"], li,
                              details={"rope_theta": float(kn["rope_theta"]), "rope_scale": float(kn["rope_scale"])})
        rep = H // Hkv
        Kerr = k.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1)
        Verr = v.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1)
        scores = torch.einsum("bthd,bhsd->bhts", q, Kerr) * scale
        if op is not None:
            yield from op("scores", scores, ["batch", "head", "query", "key"], li,
                          details={"mask": "causal", "attn_scale": scale})
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        masked = scores.masked_fill(causal[None, None, :, :], float("-inf"))
        pattern = torch.softmax(masked, -1)
        if op is not None:
            yield from op("pattern", pattern, ["batch", "head", "query", "key"], li, details={"mask": "causal"})
        z = torch.einsum("bhts,bhsd->bthd", pattern, Verr)
        if op is not None:
            yield from op("value_mix", z, ["batch", "token", "head", "d_head"], li)
        attn = self._linear(z.reshape(Bsz, T, H * dh), p + "self_attn.o_proj", W)
        if op is not None:
            yield from op("o_proj", attn, ["batch", "token", "hidden"], li)
        h = h + attn
        if op is not None:
            yield from op("attn_add", h, ["batch", "token", "hidden"], li, details={"residual_branch": "attention"})
        x2 = self._norm(h, W[p + "post_attention_layernorm.weight"], eps) if layer_norms else h
        if op is not None:
            yield from op("mlp_norm", x2, ["batch", "token", "hidden"], li)
        gate = self._linear(x2, p + "mlp.gate_proj", W)
        if op is not None:
            yield from op("mlp_gate", gate, ["batch", "token", "hidden_ff"], li)
        up = self._linear(x2, p + "mlp.up_proj", W)
        if op is not None:
            yield from op("mlp_up", up, ["batch", "token", "hidden_ff"], li)
        act = act_fn(gate) * up
        if op is not None:
            yield from op("mlp_activation", act, ["batch", "token", "hidden_ff"], li, details={"activation": str(kn["act_fn"]), "formula": "gated"})
        mlp = self._linear(act, p + "mlp.down_proj", W)
        if op is not None:
            yield from op("mlp_down", mlp, ["batch", "token", "hidden"], li)
        h = h + mlp
        if op is not None:
            yield from op("mlp_add", h, ["batch", "token", "hidden"], li, details={"residual_branch": "mlp"})
        cap = AttnCapture(layer=li, pattern=pattern, q=q, k=k, v=v, z=z, attn_out=attn,
                          mlp_out=mlp, resid_post=h)
        return h, cap

    def _attn_forward(self, h: torch.Tensor, li: int, pos: torch.Tensor, W: Mapping[str, torch.Tensor],
                      kn: Mapping[str, Any], **kwargs) -> tuple[torch.Tensor, AttnCapture]:
        gen = self._attn_forward_gen(h, li, pos, W, kn, **kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    # ------------------------------------------------------------- forward
    def _forward_gen(self, ids: torch.Tensor, positions: Any = None, *, knobs: Mapping[str, Any] | None = None,
                     weights: Mapping[str, torch.Tensor] | None = None,
                     collect: bool = True, step_addresses: bool = False,
                     step_state: dict[str, Any] | None = None,
                     event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                     token_uids: Sequence[int] | None = None,
                     decay_scales: Mapping[int, float] | None = None,
                     state_edits: Sequence[Mapping[str, Any]] | None = None,
                     scan: str = "sequential", chunk_size: int = 4,
                     step_metrics: bool = False):
        W = weights or self.W
        kn = self._knobs(knobs)
        Bsz, T = int(ids.shape[0]), int(ids.shape[1])
        if ids.numel():
            lo, hi = int(ids.min().item()), int(ids.max().item())
            if lo < 0 or hi >= self.V:
                raise ValueError(f"token ids must be in [0, {self.V}); got [{lo}, {hi}]")
        pos = self._positions(positions, T, self.P, "token")
        step_state = step_state if step_state is not None else {"index": 0, "metrics": bool(step_metrics)}
        if step_metrics:
            step_state["metrics"] = True
        emitter = EventEmitter(self, ids, pos, event_sink, event_ctx) if (event_sink is not None or step_addresses) else None

        def op(operation: str, tensor: torch.Tensor, axes: Sequence[str], layer: int = -1, **kw) -> list[ForwardStep]:
            st = self._emit_boundary(
                emitter, step_addresses, step_state, operation, tensor, axes,
                slot=int(kw.pop("slot", layer)), source_layer=int(kw.pop("source_layer", layer)),
                occurrence=int(kw.pop("occurrence", 0)), input_parents=kw.pop("input_parents", ()),
                details=kw.pop("details", None), event_sink=event_sink,
                token_uids=(list(token_uids) if token_uids is not None else ()),
            )
            return [st] if st is not None else []

        eps = float(kn["rms_eps"])
        embed_scale = float(kn["embed_scale"])
        unembed_scale = float(kn["unembed_scale"])
        h = W["model.embed_tokens.weight"][ids] * embed_scale
        yield from op("embed", h, ["batch", "token", "hidden"], -1,
                      details={"embedding": "model.embed_tokens.weight", "embed_scale": embed_scale})
        ssm_caps: list[SsmCapture] = []
        attn_caps: list[AttnCapture] = []
        scales = {int(k): float(v) for k, v in (decay_scales or {}).items()}
        edits_all = list(state_edits or [])
        for li in range(self.L):
            if li in self.ssm_layers:
                layer_edits: dict[int, list[tuple[int, int, float]]] = {}
                for e in edits_all:
                    if int(e.get("layer", -1)) != li:
                        continue
                    layer_edits.setdefault(int(e["token"]), []).append(
                        (int(e["channel"]), int(e["state"]), float(e["value"])))
                scale = float(scales.get(li, 1.0))
                h, cap = yield from self._ssm_forward_gen(
                    h, li, W, kn, decay_scale=scale, state_edits=layer_edits or None,
                    scan=scan, chunk_size=chunk_size, op=op,
                )
                if collect:
                    ssm_caps.append(cap)
            else:
                h, cap = yield from self._attn_forward_gen(h, li, pos, W, kn, op=op)
                if collect:
                    attn_caps.append(cap)
        hf = self._norm(h, W["model.norm.weight"], eps) if bool(kn["final_norm"]) else h
        yield from op("final_norm", hf, ["batch", "token", "hidden"], -1,
                      details={"final_norm": bool(kn["final_norm"]), "eps": eps})
        head_w = W.get("lm_head.weight", W["model.embed_tokens.weight"])
        logits = (hf @ head_w.T) * unembed_scale
        yield from op("logits", logits, ["batch", "token", "vocab"], -1,
                      details={"head": "lm_head.weight" if "lm_head.weight" in W else "model.embed_tokens.weight (tied)",
                               "vocab_size": self.V, "unembed_scale": unembed_scale})
        return StateResult(logits=logits, h=h, hf=hf, ssm=ssm_caps, attn=attn_caps,
                           positions=pos, mask=torch.ones(Bsz, T, dtype=torch.bool))

    def forward_state(self, ids: torch.Tensor, positions: Any = None, **kwargs) -> StateResult:
        gen = self._forward_gen(ids, positions, **kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()

    def start_state_forward(self, ids: torch.Tensor, positions: Any = None, **kwargs) -> ForwardContinuation:
        step_state = kwargs.pop("step_state", {"index": 0, "metrics": bool(kwargs.pop("step_metrics", False))})
        kwargs["step_addresses"] = True
        kwargs["step_state"] = step_state
        gen = self._forward_gen(ids, positions, **kwargs)
        return ForwardContinuation(gen, meta={"mode": "state", "arch_mode": self.arch_mode})

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, *, logits: str = "all",
                grad_embeds: bool = False, knobs: Mapping[str, Any] | None = None,
                event_sink: Any = None, event_ctx: Mapping[str, Any] | None = None,
                weights: Mapping[str, torch.Tensor] | None = None, **kwargs):
        from .model import ForwardOut
        res = self.forward_state(ids, pos, knobs=knobs, weights=weights, collect=False,
                                 event_sink=event_sink, event_ctx=event_ctx)
        lg = res.logits[:, -1] if logits == "last" else (None if logits == "none" else res.logits)
        return ForwardOut(lg, res.h, res.hf, [], [])

    def _forward_sequence(self, ids: torch.Tensor, pos: torch.Tensor, **kwargs):
        step_state = {"index": 0, "metrics": bool(kwargs.pop("step_metrics", False))}
        step_addresses = kwargs.pop("step_addresses", True)
        res = yield from self._forward_gen(
            ids, pos, knobs=kwargs.get("knobs"), weights=kwargs.get("weights"), collect=False,
            step_addresses=step_addresses, step_state=step_state, event_sink=kwargs.get("event_sink"),
            event_ctx=kwargs.get("event_ctx"),
        )
        from .model import ForwardOut
        return ForwardOut(res.logits, res.h, res.hf, [], [])

    def start_forward(self, ids: torch.Tensor, pos: torch.Tensor, **kwargs) -> ForwardContinuation:
        kwargs.setdefault("step_addresses", True)
        gen = self._forward_sequence(ids, pos, **kwargs)
        return ForwardContinuation(gen, meta={"mode": "forward"})

    def final_logits(self, h: torch.Tensor) -> torch.Tensor:
        hf = self.norm_forward(h, self.W["model.norm.weight"], eps=self.knobs["rms_eps"],
                               enabled=self.knobs["final_norm"])
        return (hf @ self.U.T) * float(self.knobs.get("unembed_scale", 1.0))

    def validate_positions_for_context(self, ctx: list[dict], pos_offset: int = 0) -> None:
        return None

    def capabilities(self) -> dict[str, Any]:
        return capabilities_from_summary(self.cfg_summary, {
            "effective_vocab_size": self.V, "eos_id": (self.cfg_summary.get("eos_token_ids") or [None])[0],
        })

    def interface_contract(self) -> dict[str, Any]:
        return {
            "configuration": {
                "family": self.family, "model_type": self.cfg.get("model_type"),
                "profile": self.variant_profile, "arch_mode": self.arch_mode,
                "ssm_layers": list(self.ssm_layers), "attention_layers": list(self.attention_layers),
                "state_dim": self.state_dim, "inner_size": self.inner_size, "conv_kernel": self.conv_kernel,
                "dt_min": self.dt_min, "dt_max": self.dt_max, "recurrence": "selective_zoh",
                "position_scheme": "rope", "supports_rope": True, "supports_gate": True,
                "layer_max_positions": self.P,
            },
            "shapes": {
                "d_model": self.d, "heads": self.H, "kv_heads": self.Hkv, "head_dim": self.dh,
                "layers": self.L, "ff": self.ff, "vocab": self.V,
                "inner_size": self.inner_size, "state_dim": self.state_dim, "conv_kernel": self.conv_kernel,
            },
            "weights": {"tensor_count": len(self.W), "params": self.param_count(),
                        "tied_embeddings": self.tied, "compute_dtype": "float32"},
            "graph_operations": {
                "hookable": True, "layer_plan": self.graph_plan(),
                "operations": ["embed", "ssm_input_norm", "ssm_in_proj", "ssm_conv1d", "ssm_dt_softplus",
                               "ssm_B_proj", "ssm_C_proj", "ssm_discretize", "ssm_state_update",
                               "ssm_output", "ssm_gate", "ssm_out_proj", "ssm_add",
                               "attn_input_norm", "q_proj", "k_proj", "v_proj", "rope", "scores",
                               "pattern", "value_mix", "o_proj", "attn_add", "mlp_norm", "mlp_gate",
                               "mlp_up", "mlp_activation", "mlp_down", "mlp_add", "final_norm", "logits"],
            },
            "cache": {
                "kind": "distinct_recurrent_memory_and_optional_attention_kv",
                "recurrent": memory_comparison(self.ssm, Hkv=self.Hkv, dh=self.dh, P=self.P)["recurrent"],
                "kv": memory_comparison(self.ssm, Hkv=self.Hkv, dh=self.dh, P=self.P)["kv"],
                "distinct": True,
            },
            "edits": {"workspace_scoped": True, "weight_edits": True, "interventions": True,
                      "decay_scale": True, "layer_decay_scales": True, "state_edits": True},
            "gradients": {"autograd": True, "trainable": sorted(self.W)},
            "modality": {"supported": ["text"], "detail": "text-only causal state-space language model"},
            "stop_policy": {"eos_token_ids": list(self.cfg_summary.get("eos_token_ids") or []),
                            "legacy_generation_disabled": True,
                            "valid_endpoints": ["/api/state/inspect", "/api/state/step", "/api/state/replay"]},
            "ssm": {"enabled": True, "arch_mode": self.arch_mode, "layers": list(self.ssm_layers),
                    "attention_layers": list(self.attention_layers),
                    "recurrent_memory": True, "supports_decay_edit": True, "supports_state_edit": True,
                    "supports_stepping": True, "supports_gradients": True, "supports_replay": True,
                    "supports_checkpoint": True,
                    "unavailable_attention_tools": self.capabilities()["attention"]["unavailable_tools"],
                    "config": copy.deepcopy(self.ssm)},
            "moe": {"enabled": False, "reason": "state_arch_no_moe"},
        }

    def architecture(self) -> dict:
        d, H, Hkv, dh, ff, L, V = self.d, self.H, self.Hkv, self.dh, self.ff, self.L, self.V
        ssm = self.ssm
        caps = self.capabilities()
        inv = parameter_inventory(
            ssm, hidden_size=d, heads=H, kv_heads=Hkv, head_dim=dh, ff=ff, vocab=V,
            tied=self.tied, att_b=self.att_b, layer_count=L,
        )
        mem = memory_comparison(ssm, Hkv=Hkv, dh=dh, P=self.P)
        ssm_params = int(inv["by_block"]["ssm"])
        attn_params = int(inv["by_block"]["attention_layers"])
        embed = int(sum(int(v.numel()) for k, v in self.W.items() if k == "model.embed_tokens.weight"))
        head = int(sum(int(v.numel()) for k, v in self.W.items() if k == "lm_head.weight"))
        final_norm = int(self.W["model.norm.weight"].numel())
        per_layer = max(1, L)
        kv_per_token = 2 * len(self.attention_layers) * Hkv * dh * 4
        return dict(
            name=self.name, family=self.family, model_type=self.cfg.get("model_type"),
            adapter_id=self.adapter_id, profile=self.variant_profile, variant=copy.deepcopy(self.variant_config),
            d_model=d, n_heads=H, n_kv_heads=Hkv, d_head=dh, d_ff=ff,
            n_layers=L, vocab=V,
            tied_embeddings=self.tied, tie_policy="tied embedding/head" if self.tied else "untied embedding/head",
            position_scheme="rope", supports_rope=True, supports_gate=True,
            norm_kind="rmsnorm", norm_placement="pre", dropout_policy="eval_disabled",
            activation=str(self.knobs.get("act_fn", "silu")),
            layer_windows=[None] * L, tokenizer_template=self.tokenizer_template,
            effective_context_limit=self.effective_position_limit,
            params=dict(
                embedding=embed, unembedding=head,
                attention_per_layer=attn_params // max(1, len(self.attention_layers)) if self.attention_layers else 0,
                mlp_per_layer=0, norms_per_layer=0,
                ssm_per_layer=ssm_params // max(1, len(self.ssm_layers)) if self.ssm_layers else 0,
                recurrent_params=ssm_params, attention_params=attn_params,
                all_layers=ssm_params + attn_params,
                final_norm=final_norm, total=self.param_count(),
            ),
            moe={"enabled": False, "resident": self.param_count(), "active": self.param_count()},
            flops_per_token=2 * (self.param_count() - embed - head),
            kv_bytes_per_token_fp32=kv_per_token,
            kv_bytes_per_token_if_mha=2 * len(self.attention_layers) * H * dh * 4,
            kv_breakdown={
                "attention_layers": list(self.attention_layers),
                "kv_bytes_per_token_fp32": int(kv_per_token),
                "recurrent_bytes_fp32": int(mem["recurrent"]["bytes_total_fp32"]),
                "distinct_recurrent_memory": True,
                "separate_caches": True,
            },
            max_position_embeddings=self.P, rope_theta=self.knobs.get("rope_theta"),
            sample_tensor=(f"model.layers.{self.ssm_layers[0]}.ssm.in_proj.weight" if self.ssm_layers else next(iter(self.W), None)),
            state={
                "enabled": True, "arch_mode": self.arch_mode,
                "ssm_layers": list(self.ssm_layers), "attention_layers": list(self.attention_layers),
                "recurrent_layers": list(self.ssm_layers),
                "ssm_layer_count": len(self.ssm_layers), "attention_layer_count": len(self.attention_layers),
                "state_dim": self.state_dim, "inner_size": self.inner_size,
                "conv_kernel": self.conv_kernel, "dt_min": self.dt_min, "dt_max": self.dt_max,
                "recurrence": recurrence_doc(ssm),
                "parameter_inventory": inv,
                "memory_comparison": mem,
                "capabilities": caps,
                "attention_tools": {
                    "supported": bool(self.attention_layers),
                    "layers": list(self.attention_layers),
                    "unavailable_tools": list(caps["attention"]["unavailable_tools"]),
                },
                "unavailable_attention_tools": list(caps["attention"]["unavailable_tools"]),
                "config": copy.deepcopy(ssm),
            },
        )


# ---------------------------------------------------------------- engine
class StateEngine:
    """Per-workspace recurrent-memory workbench: inspect, edits, compare, parity, step, gradients, replay."""

    def __init__(self, model: StateModel, tok: Any):
        self.model = model
        self.tok = tok
        self.lock = threading.RLock()
        self.recurrent_cache: dict[str, Any] | None = None
        self.cache_stats = {"hits": 0, "misses": 0, "invalidations": 0, "last_invalidated_reason": None}
        self.interventions: dict[str, Any] = self._default_interventions()
        self.continuation: ForwardContinuation | None = None
        self.continuation_meta: dict[str, Any] | None = None
        self.step_trace: list[dict[str, Any]] = []
        self.step_status = "idle"
        self.step_result_summary: dict[str, Any] | None = None
        self.last_result: dict[str, Any] | None = None

    @staticmethod
    def _default_interventions() -> dict[str, Any]:
        return {"decay_scale": 1.0, "layer_decay_scales": {}, "state_edits": []}

    def weights_key(self) -> str:
        return f"{self.model.version}:{self.model.knobs_signature()}"

    def close(self) -> None:
        with self.lock:
            self.cancel_step("workspace_closed")

    # ------------------------------------------------------------ interventions
    def _parse_interventions(self, body: Mapping[str, Any], *, base: Mapping[str, Any] | None = None,
                             T: int | None = None) -> dict[str, Any]:
        out = copy.deepcopy(dict(base if base is not None else self._default_interventions()))
        changed: list[str] = []
        if "decay_scale" in body:
            raw = body.get("decay_scale")
            if raw is None:
                val = 1.0
            elif not _finite(raw) or not (STATE_DECAY_MIN <= float(raw) <= STATE_DECAY_MAX):
                raise _err("invalid_request",
                           f"decay_scale must be a finite number in [{STATE_DECAY_MIN}, {STATE_DECAY_MAX}]",
                           field="decay_scale", value=raw)
            else:
                val = float(raw)
            if abs(float(out.get("decay_scale", 1.0)) - val) > 1e-12:
                changed.append("decay_scale")
            out["decay_scale"] = val
        if "layer_decay_scales" in body:
            raw = body.get("layer_decay_scales")
            scales: dict[str, float] = {}
            if raw is not None:
                if not isinstance(raw, Mapping):
                    raise _err("invalid_request", "layer_decay_scales must be an object mapping layer index to scale",
                               field="layer_decay_scales", value=raw)
                for k, v in raw.items():
                    try:
                        li = int(str(k))
                    except Exception:
                        raise _err("invalid_request", "layer_decay_scales keys must be SSM layer indices",
                                   field="layer_decay_scales", value=raw)
                    if li not in self.model.ssm_layers:
                        raise _err("invalid_request",
                                   f"layer_decay_scales layer {li} is not an SSM layer {self.model.ssm_layers}",
                                   field="layer_decay_scales", layer=li, ssm_layers=self.model.ssm_layers)
                    if not _finite(v) or not (STATE_DECAY_MIN <= float(v) <= STATE_DECAY_MAX):
                        raise _err("invalid_request",
                                   f"layer_decay_scales[{li}] must be a finite number in [{STATE_DECAY_MIN}, {STATE_DECAY_MAX}]",
                                   field="layer_decay_scales", layer=li, value=v)
                    scales[str(li)] = float(v)
            if out.get("layer_decay_scales", {}) != scales:
                changed.append("layer_decay_scales")
            out["layer_decay_scales"] = scales
        if "state_edits" in body:
            raw = body.get("state_edits")
            edits: list[dict[str, Any]] = []
            if raw is not None:
                if not isinstance(raw, list):
                    raise _err("invalid_request", "state_edits must be a list of {layer,token,channel,state,value} objects",
                               field="state_edits", value=raw)
                if len(raw) > STATE_MAX_EDITS:
                    raise _err("invalid_request", f"state_edits accepts at most {STATE_MAX_EDITS} entries",
                               field="state_edits", count=len(raw))
                by_key: dict[tuple[int, int, int, int], dict[str, Any]] = {}
                for idx, e in enumerate(raw):
                    if not isinstance(e, Mapping):
                        raise _err("invalid_request", f"state_edits[{idx}] must be an object",
                                   field="state_edits", index=idx)
                    for key in ("layer", "token", "channel", "state", "value"):
                        if key not in e:
                            raise _err("invalid_request", f"state_edits[{idx}] is missing {key!r}",
                                       field="state_edits", index=idx, missing=key)
                    li, to, ch, st = e.get("layer"), e.get("token"), e.get("channel"), e.get("state")
                    if not _is_int(li) or int(li) not in self.model.ssm_layers:
                        raise _err("invalid_request",
                                   f"state_edits[{idx}].layer must be an SSM layer in {self.model.ssm_layers}",
                                   field="state_edits", index=idx, layer=li, ssm_layers=self.model.ssm_layers)
                    if not _is_int(to) or int(to) < 0 or int(to) >= STATE_MAX_TOKENS or (T is not None and int(to) >= T):
                        raise _err("invalid_request",
                                   f"state_edits[{idx}].token must be an integer in [0, {T if T is not None else STATE_MAX_TOKENS})",
                                   field="state_edits", index=idx, token=to, token_count=T)
                    if not _is_int(ch) or not (0 <= int(ch) < self.model.inner_size):
                        raise _err("invalid_request",
                                   f"state_edits[{idx}].channel must be in [0, {self.model.inner_size})",
                                   field="state_edits", index=idx, channel=ch, inner_size=self.model.inner_size)
                    if not _is_int(st) or not (0 <= int(st) < self.model.state_dim):
                        raise _err("invalid_request",
                                   f"state_edits[{idx}].state must be in [0, {self.model.state_dim})",
                                   field="state_edits", index=idx, state=st, state_dim=self.model.state_dim)
                    val = e.get("value")
                    if not _finite(val) or abs(float(val)) > 1000.0:
                        raise _err("invalid_request",
                                   f"state_edits[{idx}].value must be a finite number in [-1000, 1000]",
                                   field="state_edits", index=idx, value=val)
                    entry = {"layer": int(li), "token": int(to), "channel": int(ch),
                             "state": int(st), "value": float(val)}
                    by_key[(entry["layer"], entry["token"], entry["channel"], entry["state"])] = entry
                edits = [by_key[k] for k in sorted(by_key.keys())]
            if out.get("state_edits", []) != edits:
                changed.append("state_edits")
            out["state_edits"] = edits
        return {"value": out, "changed_fields": changed}

    def _decay_scales_map(self, iv: Mapping[str, Any]) -> dict[int, float]:
        base = float(iv.get("decay_scale", 1.0))
        out = {int(li): base for li in self.model.ssm_layers}
        for k, v in (iv.get("layer_decay_scales") or {}).items():
            out[int(k)] = float(v)
        return out

    def applied_interventions_public(self) -> dict[str, Any]:
        iv = copy.deepcopy(self.interventions)
        scales = self._decay_scales_map(iv)
        return {
            "decay_scale": float(iv.get("decay_scale", 1.0)),
            "layer_decay_scales": {str(k): float(v) for k, v in sorted(scales.items())},
            "state_edits": copy.deepcopy(iv.get("state_edits") or []),
            "identity": (abs(float(iv.get("decay_scale", 1.0)) - 1.0) < 1e-12
                         and not (iv.get("layer_decay_scales") or {})
                         and not (iv.get("state_edits") or [])),
            "binding": "applied recurrent-memory intervention state is scoped to this workspace and invalidated on model swap",
        }

    def apply_interventions(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            before = copy.deepcopy(self.interventions)
            parsed = self._parse_interventions(body, base=before)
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

    # ------------------------------------------------------------ request parse
    def _parse_common(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "state request body must be a JSON object")
        ids_raw = body.get("ids", body.get("token_ids"))
        text = body.get("text")
        if ids_raw is not None:
            if (not isinstance(ids_raw, list) or not all(_is_int(x) for x in ids_raw)):
                raise _err("invalid_request", "ids must be a list of integer token ids", field="ids", value=ids_raw)
            ids = [int(x) for x in ids_raw]
            if not ids:
                raise _err("invalid_request", "ids must contain at least one token", field="ids")
            if any(x < 0 or x >= self.model.V for x in ids):
                raise _err("invalid_request", f"token ids must be in [0, {self.model.V})", field="ids")
            text = self.tok.decode(ids)
        else:
            if not isinstance(text, str):
                raise _err("invalid_request", "provide text or ids", field="text", value=text)
            ids = [int(x) for x in self.tok.encode(text)]
            if not ids:
                raise _err("invalid_request", "text encodes to zero tokens; provide non-empty text", field="text")
        T = len(ids)
        if T > STATE_MAX_TOKENS:
            raise _err("invalid_request", f"sequence length {T} exceeds workbench limit {STATE_MAX_TOKENS}",
                       field="text", reason="too_long", max_tokens=STATE_MAX_TOKENS, token_count=T)
        labels: list[int] | None = None
        labels_text = body.get("labels_text")
        labels_raw = body.get("labels")
        if labels_raw is not None:
            if (not isinstance(labels_raw, list) or len(labels_raw) != T
                    or not all(_is_int(x) and 0 <= int(x) < self.model.V for x in labels_raw)):
                raise _err("invalid_request", f"labels must be {T} token ids in [0, {self.model.V})",
                           field="labels", token_count=T)
            labels = [int(x) for x in labels_raw]
        elif isinstance(labels_text, str) and labels_text != "":
            labels = [int(x) for x in self.tok.encode(labels_text)]
            if len(labels) != T:
                raise _err("invalid_request", f"labels_text encodes to {len(labels)} tokens but input has {T}",
                           field="labels_text", token_count=T, label_count=len(labels))
        loss_positions = body.get("loss_positions")
        if loss_positions is not None:
            if not isinstance(loss_positions, list) or not all(_is_int(x) and int(x) >= 0 for x in loss_positions):
                raise _err("invalid_request", "loss_positions must be a list of non-negative integers",
                           field="loss_positions", value=loss_positions)
            loss_positions = sorted(set(int(x) for x in loss_positions))
        iv_fields = ("decay_scale", "layer_decay_scales", "state_edits")
        has_fields = any(k in body for k in iv_fields)
        if has_fields:
            iv = self._parse_interventions(body, base=self._default_interventions(), T=T)["value"]
        else:
            iv = copy.deepcopy(self.interventions)
            # validate applied edits against this sequence length (token range)
            if iv.get("state_edits"):
                iv = self._parse_interventions({"state_edits": iv["state_edits"]}, base=iv, T=T)["value"]
        # channels selection
        channels_raw = body.get("channels")
        if channels_raw is not None:
            if (not isinstance(channels_raw, list) or not channels_raw
                    or not all(_is_int(x) and 0 <= int(x) < self.model.inner_size for x in channels_raw)):
                raise _err("invalid_request", f"channels must be a non-empty list of channel indices in [0, {self.model.inner_size})",
                           field="channels", value=channels_raw)
            channels = sorted(set(int(x) for x in channels_raw))
            if len(channels) > STATE_MAX_CHANNELS:
                raise _err("invalid_request", f"at most {STATE_MAX_CHANNELS} channels can be returned",
                           field="channels", maximum=STATE_MAX_CHANNELS)
        else:
            max_ch = body.get("max_channels", 8)
            if not _is_int(max_ch) or not (1 <= int(max_ch) <= STATE_MAX_CHANNELS):
                raise _err("invalid_request", f"max_channels must be an integer in [1, {STATE_MAX_CHANNELS}]",
                           field="max_channels", value=max_ch)
            channels = list(range(min(self.model.inner_size, int(max_ch))))
        inspect_layer = body.get("inspect_layer", self.model.ssm_layers[0])
        if not _is_int(inspect_layer) or int(inspect_layer) not in self.model.ssm_layers:
            raise _err("invalid_request", f"inspect_layer must be an SSM layer in {self.model.ssm_layers}",
                       field="inspect_layer", value=inspect_layer, ssm_layers=self.model.ssm_layers)
        inspect_layer = int(inspect_layer)
        inspect_token = body.get("inspect_token", T - 1)
        if not _is_int(inspect_token) or not (0 <= int(inspect_token) < T):
            raise _err("invalid_request", f"inspect_token must be an integer in [0, {T})",
                       field="inspect_token", value=inspect_token, token_count=T)
        inspect_token = int(inspect_token)
        inspect_channel = body.get("inspect_channel", 0)
        if not _is_int(inspect_channel) or not (0 <= int(inspect_channel) < self.model.inner_size):
            raise _err("invalid_request", f"inspect_channel must be in [0, {self.model.inner_size})",
                       field="inspect_channel", value=inspect_channel)
        inspect_channel = int(inspect_channel)
        attn_layer_raw = body.get("attn_layer")
        if self.model.attention_layers:
            attn_layer = self.model.attention_layers[0] if attn_layer_raw is None else attn_layer_raw
            if not _is_int(attn_layer) or int(attn_layer) not in self.model.attention_layers:
                raise _err("invalid_request", f"attn_layer must be an attention layer in {self.model.attention_layers}",
                           field="attn_layer", value=attn_layer_raw, attention_layers=self.model.attention_layers)
            attn_layer = int(attn_layer)
        else:
            if attn_layer_raw is not None:
                raise _err("unsupported_action",
                           "attention tools are unavailable for a pure selective state-space stack (no attention layers)",
                           status=409, reason="attention_tools_unavailable", field="attn_layer",
                           unavailable_tools=["attention_patterns", "kv_cache", "attention_head_ablation", "cross_attention"])
            attn_layer = None
        attn_head = body.get("attn_head", 0)
        if not _is_int(attn_head) or not (0 <= int(attn_head) < self.model.H):
            raise _err("invalid_request", f"attn_head must be in [0, {self.model.H})", field="attn_head", value=attn_head)
        attn_head = int(attn_head)
        chunk_size = body.get("chunk_size", 4)
        if not _is_int(chunk_size) or not (1 <= int(chunk_size) <= 16):
            raise _err("invalid_request", "chunk_size must be an integer in [1, 16]", field="chunk_size", value=chunk_size)
        scan = body.get("scan", "sequential")
        if scan not in ("sequential", "chunked"):
            raise _err("invalid_request", "scan must be sequential or chunked", field="scan", value=scan)
        return {
            "ids": ids, "text": text if isinstance(text, str) else self.tok.decode(ids),
            "token_count": T, "labels": labels, "loss_positions": loss_positions,
            "interventions": iv, "decay_scales": self._decay_scales_map(iv),
            "state_edits": list(iv.get("state_edits") or []),
            "channels": channels, "inspect_layer": inspect_layer,
            "inspect_token": inspect_token, "inspect_channel": inspect_channel,
            "attn_layer": attn_layer, "attn_head": attn_head,
            "chunk_size": int(chunk_size), "scan": scan,
        }

    # ------------------------------------------------------------ forward/cache
    def _cache_key(self, parsed: Mapping[str, Any], iv: Mapping[str, Any], scan: str, chunk_size: int) -> str:
        return _json_digest({
            "kind": "state_recurrent", "ids": parsed["ids"], "weights": self.weights_key(),
            "interventions": iv, "scan": scan, "chunk_size": int(chunk_size),
        })

    def _cache_bytes(self) -> int:
        if self.recurrent_cache is None:
            return 0
        mem = memory_comparison(self.model.ssm, Hkv=self.model.Hkv, dh=self.model.dh, P=self.model.P)
        return int(mem["recurrent"]["bytes_total_fp32"])

    def _ensure_result(self, parsed: Mapping[str, Any], *, iv: Mapping[str, Any] | None = None,
                       use_cache: bool = True, force: bool = False, collect: bool = True,
                       scan: str | None = None, chunk_size: int | None = None) -> tuple[StateResult, dict[str, Any]]:
        iv = parsed["interventions"] if iv is None else iv
        scan = parsed["scan"] if scan is None else scan
        chunk_size = parsed["chunk_size"] if chunk_size is None else chunk_size
        key = self._cache_key(parsed, iv, scan, chunk_size)
        flags = {"hit": False, "invalidated": False, "key": key, "reason": None,
                 "had_cache": self.recurrent_cache is not None, "routed_via": "recurrent_memory"}
        if (use_cache and not force and self.recurrent_cache is not None
                and self.recurrent_cache.get("key") == key
                and self.recurrent_cache.get("weights") == self.weights_key()):
            self.cache_stats["hits"] += 1
            flags["hit"] = True
            return self.recurrent_cache["result"], flags
        if self.recurrent_cache is not None and self.recurrent_cache.get("key") != key:
            self.cache_stats["invalidations"] += 1
            if self.recurrent_cache.get("ids") != parsed["ids"]:
                reason = "tokens_changed"
            elif self.recurrent_cache.get("weights") != self.weights_key():
                reason = "weights_or_knobs_changed"
            elif self.recurrent_cache.get("interventions") != iv:
                reason = "interventions_changed"
            else:
                reason = "scan_mode_changed"
            self.cache_stats["last_invalidated_reason"] = reason
            flags["invalidated"] = True
            flags["reason"] = reason
        if not flags["hit"]:
            self.cache_stats["misses"] += 1
        ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
        scales = self._decay_scales_map(iv)
        with torch.no_grad():
            res = self.model.forward_state(
                ids_t, None, collect=collect, decay_scales=scales,
                state_edits=list(iv.get("state_edits") or []), scan=scan, chunk_size=chunk_size,
            )
        self.recurrent_cache = {
            "key": key, "weights": self.weights_key(), "ids": list(parsed["ids"]),
            "interventions": copy.deepcopy(dict(iv)), "result": res,
            "tokens": len(parsed["ids"]), "written_at": time.time(),
        }
        return res, flags

    def cache_summary(self, flags: Mapping[str, Any] | None = None) -> dict[str, Any]:
        fl = flags or {}
        mem = memory_comparison(self.model.ssm, Hkv=self.model.Hkv, dh=self.model.dh, P=self.model.P)
        rc = self.recurrent_cache
        tokens = int(rc.get("tokens") or 0) if rc else 0
        kv_per_tok = int(mem["kv"]["bytes_per_token_fp32"])
        return {
            "distinct": True,
            "recurrent": {
                "kind": "selective_recurrent_state_plus_causal_conv_buffer",
                "present": rc is not None,
                "key": rc.get("key") if rc else None,
                "tokens": tokens,
                "ssm_layers": list(self.model.ssm_layers),
                "state_shape_per_layer": [self.model.inner_size, self.model.state_dim],
                "conv_buffer_shape_per_layer": [self.model.inner_size, max(0, self.model.conv_kernel - 1)],
                "bytes": self._cache_bytes(),
                "bytes_per_layer": int(mem["recurrent"]["bytes_per_layer_fp32"]),
                "independent_of_sequence_length": True,
                "hits": self.cache_stats["hits"], "misses": self.cache_stats["misses"],
                "invalidations": self.cache_stats["invalidations"],
                "last_invalidated_reason": self.cache_stats["last_invalidated_reason"],
                "hit_this_call": bool(fl.get("hit")),
                "invalidated_this_call": bool(fl.get("invalidated")),
                "invalidation_reason_this_call": fl.get("reason"),
                "note": "fixed-size recurrent state + causal conv buffer per SSM layer; independent of token count and kept distinct from attention KV",
            },
            "kv": {
                "kind": "attention_layers_kv_cache" if self.model.attention_layers else "not_applicable_no_attention_layers",
                "available": bool(self.model.attention_layers),
                "layers": list(self.model.attention_layers),
                "bytes_per_token_fp32": kv_per_tok,
                "bytes_at_cached_tokens_fp32": int(tokens * kv_per_tok),
                "grows_with_sequence_length": True,
                "present": False,
                "note": ("no attention layers: KV cache is unavailable (0 B/token); only fixed-size recurrent memory exists" if not self.model.attention_layers else
                         "attention layers use KV cache (grows linearly with tokens); SSM layers use the separate fixed-size recurrent memory"),
            },
        }

    def clear_caches(self, reason: str = "user_clear") -> dict[str, Any]:
        with self.lock:
            had = self.recurrent_cache is not None
            if had:
                self.cache_stats["invalidations"] += 1
                self.cache_stats["last_invalidated_reason"] = reason
            self.recurrent_cache = None
            self.cancel_step("caches_cleared")
            return {"cleared": bool(had), "reason": reason, "caches": self.cache_summary(),
                    "routed_via": "recurrent_memory.clear"}

    # ------------------------------------------------------------ loss / payload
    def _loss_bundle(self, parsed: Mapping[str, Any], logits: torch.Tensor) -> tuple[dict[str, Any] | None, list[int] | None]:
        T = int(parsed["token_count"])
        labels = parsed.get("labels")
        if labels is not None:
            targets = list(labels)
            logits_use = logits[0]
            input_ids = list(parsed["ids"])
            mode = "explicit_labels"
        else:
            if T < 2:
                return None, None
            targets = list(parsed["ids"][1:])
            logits_use = logits[0, :-1]
            input_ids = list(parsed["ids"][:-1])
            mode = "next_token_shift"
        n_pos = len(targets)
        if n_pos <= 0:
            return None, None
        sel = parsed.get("loss_positions")
        if sel is not None:
            bad = [x for x in sel if x >= n_pos]
            if bad:
                raise _err("invalid_request", f"loss_positions entries {bad} are outside [0, {n_pos})",
                           field="loss_positions", value=sel, positions=n_pos)
            selected_set = set(int(x) for x in sel)
            if not selected_set:
                raise _err("invalid_request", "loss_positions must select at least one position",
                           field="loss_positions", value=sel)
        else:
            selected_set = set(range(n_pos))
        losses = F.cross_entropy(logits_use.float(), torch.tensor(targets, dtype=torch.long), reduction="none")
        per_pos: list[dict[str, Any]] = []
        for i in range(n_pos):
            loss_val = float(losses[i].detach())
            top = _top_tokens(self.tok, logits_use[i], 3)
            per_pos.append({
                "position": i, "selected": i in selected_set, "loss": loss_val,
                "input_id": int(input_ids[i]), "input_text": _tok_info(self.tok, int(input_ids[i]))["text"],
                "target_id": int(targets[i]), "target_text": _tok_info(self.tok, int(targets[i]))["text"],
                "predicted": top[0] if top else None, "top": top,
            })
        sel_losses = [float(losses[i].detach()) for i in sorted(selected_set)]
        total = float(sum(sel_losses))
        mean = total / max(1, len(sel_losses))
        loss_obj = {
            "available": True, "mode": mode,
            "mean": float(mean), "sum": float(total), "count": len(sel_losses),
            "all_position_mean": float(losses.detach().mean()) if n_pos else None,
            "per_position": per_pos,
            "selection": {
                "mode": "selected_positions" if sel is not None else "all_positions",
                "selected_positions": sorted(selected_set),
                "selected_count": len(selected_set),
                "total_positions": n_pos,
                "uses_only_selected_positions": True,
            },
            "formula": "mean NLL over selected positions only: -(1/|S|) * sum_{t in S} log softmax(logits_t)[target_t]",
            "labels": {
                "loss": "computed in Python/PyTorch from authoritative logits",
                "selection": "only selected positions contribute to mean/sum; excluded positions are shown for reference",
                "derived": "token text, top predictions and losses are derived from the Python forward pass",
            },
        }
        return loss_obj, targets

    def _result_payload(self, parsed: Mapping[str, Any], res: StateResult, iv: Mapping[str, Any],
                        *, flags: Mapping[str, Any] | None = None, loss: dict[str, Any] | None = None) -> dict[str, Any]:
        model = self.model
        tok = self.tok
        ids = list(parsed["ids"])
        T = len(ids)
        tokens = []
        for i, tid in enumerate(ids):
            info = _tok_info(tok, tid)
            tokens.append({"index": i, "id": int(tid), "text": info["text"], "piece": info["piece"],
                           "special": info["special"], "position": float(res.positions[i])})
        logits = res.logits.detach().float()
        top_positions = []
        for i in range(T):
            top_positions.append({"position": i, "top": _top_tokens(tok, logits[0, i], 4)})
        loss_obj = loss
        if loss_obj is None:
            loss_obj, _targets = self._loss_bundle(parsed, res.logits)
        Din, N, K = model.inner_size, model.state_dim, model.conv_kernel
        channel_indices = list(parsed["channels"])
        ssm_layers_out = []
        single_update = None
        edits = list(iv.get("state_edits") or [])
        for cap in res.ssm:
            li = cap.layer
            states = cap.states[0].detach().float()       # [T,Din,N]
            a_bar = cap.a_bar[0].detach().float()
            dt = cap.dt[0].detach().float()
            gate = cap.gate[0].detach().float()
            y = cap.y[0].detach().float()
            conv_out = cap.conv_out[0].detach().float()
            # selected channels [T,C,N]
            states_sel = states[:, channel_indices, :].tolist()
            state_norm = states[:, channel_indices, :].norm(dim=-1).tolist()
            decay_mean = a_bar[:, channel_indices, :].mean(dim=-1).tolist()
            dt_sel = dt[:, channel_indices].tolist()
            gate_sel = gate[:, channel_indices].tolist()
            y_sel = y[:, channel_indices].tolist()
            final_state_sel = states[-1, channel_indices, :].tolist()
            conv_buffer_sel = cap.conv_buffer[0].detach().float()[channel_indices, :].tolist()
            layer_entry = {
                "layer": int(li), "ssm_index": model.ssm_layers.index(li),
                "state_dim": int(N), "inner_size": int(Din), "conv_kernel": int(K),
                "channels": channel_indices, "channels_total": int(Din),
                "channel_selection": "selected channels (derived subset for display)" if len(channel_indices) < Din else "all channels",
                "states": states_sel, "state_norm": state_norm, "decay_mean": decay_mean,
                "dt": dt_sel, "gate": gate_sel, "output": y_sel,
                "final_state": final_state_sel,
                "final_state_norm": states[-1].norm(dim=-1).detach().float()[channel_indices].tolist(),
                "final_state_digest": _tensor_digest(cap.final_state),
                "conv_buffer": conv_buffer_sel,
                "conv_buffer_shape": [int(cap.conv_buffer.shape[1]), int(cap.conv_buffer.shape[2])],
                "conv_out": conv_out[:, channel_indices].tolist(),
                "A_negative": bool((cap.A < 0).all()) and bool(torch.isfinite(cap.A).all()),
                "recurrent_memory_bytes_fp32": int(4 * (Din * N + Din * max(0, K - 1))),
                "labels": {
                    "states": "authoritative Python recurrence states [time][channel][state_dim] for selected channels",
                    "decay": "derived mean over state dims of A_bar = exp(dt * A) per channel/time",
                },
            }
            ssm_layers_out.append(layer_entry)
            if li == parsed["inspect_layer"]:
                t = int(parsed["inspect_token"]); ch = int(parsed["inspect_channel"])
                prev = torch.zeros(N, dtype=torch.float32) if t == 0 else states[t - 1, ch, :].detach().float()
                a_t = a_bar[t, ch, :].detach().float()
                b_t = cap.b_t[0, t].detach().float()
                c_t = cap.c_t[0, t].detach().float()
                dt_t = dt[t, ch].detach().float()
                u_t = conv_out[t, ch].detach().float()
                new_s = states[t, ch, :].detach().float()
                y_t = y[t, ch].detach().float()
                gate_pre_t = cap.gate_pre[0, t, ch].detach().float()
                gate_t = gate[t, ch].detach().float()
                D_ch = cap.D[ch].detach().float()
                b_bar = dt_t * b_t
                input_term = b_bar * u_t
                decay_term = a_t * prev
                applied = [e for e in edits if int(e["layer"]) == li and int(e["token"]) == t and int(e["channel"]) == ch]
                single_update = {
                    "layer": int(li), "token": int(t), "channel": int(ch),
                    "channel_label": f"L{li}·t{t}·ch{ch}",
                    "input_token": tokens[t] if t < len(tokens) else None,
                    "u_conv": float(u_t), "u_raw": float(cap.u_raw[0, t, ch].detach().float()),
                    "dt": float(dt_t), "dt_min": model.dt_min, "dt_max": model.dt_max,
                    "decay_scale": float(iv.get("layer_decay_scales", {}).get(str(li), iv.get("decay_scale", 1.0))),
                    "A": cap.A[ch].detach().float().tolist(),
                    "A_bar": a_t.tolist(),
                    "B_t": b_t.tolist(), "C_t": c_t.tolist(),
                    "B_bar": b_bar.tolist(),
                    "prev_state": prev.tolist(),
                    "decay_term": decay_term.tolist(),
                    "input_term": input_term.tolist(),
                    "computed_state": (decay_term + input_term).tolist(),
                    "new_state": new_s.tolist(),
                    "state_edits_applied": applied,
                    "edited": bool(applied),
                    "y": float(y_t), "skip_D": float(D_ch), "skip_term": float(D_ch * u_t),
                    "gate_pre": float(gate_pre_t), "gate_silu": float(gate_t),
                    "gated_output": float(y_t * gate_t),
                    "out_channel_norm": float(cap.out[0, t].detach().float().norm()),
                    "formula": "new_state = A_bar * prev_state + (dt * B_t) * u_conv, then cell edits; y = sum(C_t * new_state) + D * u_conv; gated = y * silu(gate_pre)",
                    "labels": {"source": "authoritative Python update tensors for one layer/token/channel", "edits": "applied state cell overrides are shown explicitly"},
                }
        attention_out: dict[str, Any]
        if res.attn:
            layer = int(parsed["attn_layer"])
            head = int(parsed["attn_head"])
            cap = next((c for c in res.attn if c.layer == layer), res.attn[0])
            pat = cap.pattern[0, head].detach().float()
            attention_out = {
                "available": True, "layer": int(cap.layer), "head": head,
                "layers": list(model.attention_layers), "heads": int(model.H),
                "matrix": pat.tolist(), "shape": [int(pat.shape[0]), int(pat.shape[1])],
                "future_visible": False, "mask": "causal: upper triangle hidden (query position < key position masked)",
                "q_norm": cap.q[0, :, head, :].detach().float().norm(dim=-1).tolist(),
                "k_norm": cap.k[0, :, 0, :].detach().float().norm(dim=-1).tolist(),
                "v_norm": cap.v[0, :, 0, :].detach().float().norm(dim=-1).tolist(),
                "resid_post_norm": cap.resid_post[0].detach().float().norm(dim=-1).tolist(),
                "note": "attention exists only in attention layers of this hybrid stack; SSM layers have no attention matrix or KV cache",
                "unavailable_tools": ["cross_attention", "attention_on_ssm_layers"],
            }
        else:
            caps = model.capabilities()
            attention_out = {
                "available": False, "reason": "no_attention_layers",
                "layers": [], "heads": 0,
                "unavailable_tools": list(caps["attention"]["unavailable_tools"]),
                "detail": "pure selective state-space stack: attention patterns, KV cache and attention head ablation are unavailable; use recurrent memory state/decay inspection instead",
            }
        mem = memory_comparison(model.ssm, Hkv=model.Hkv, dh=model.dh, P=model.P)
        mem["at_sequence_length"] = {
            "tokens": int(T), "recurrent_bytes_fp32": int(mem["recurrent"]["bytes_total_fp32"]),
            "kv_bytes_fp32": int(T * mem["kv"]["bytes_per_token_fp32"]),
            "total_bytes_fp32": int(mem["recurrent"]["bytes_total_fp32"] + T * mem["kv"]["bytes_per_token_fp32"]),
        }
        final_states = {}
        for cap in res.ssm:
            final_states[str(cap.layer)] = {
                "shape": list(cap.final_state.shape), "digest": _tensor_digest(cap.final_state),
                "norm": float(cap.final_state.detach().float().norm()),
            }
        return {
            "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
            "available": True, "mode": model.arch_mode,
            "text": parsed["text"], "ids": ids, "tokens": tokens,
            "token_count": T, "vocab_size": int(model.V),
            "logits": {
                "shape": list(logits.shape), "digest": _tensor_digest(res.logits),
                "per_position": top_positions,
                "last_top": _top_tokens(tok, logits[0, -1], 5),
            },
            "ssm_layers": ssm_layers_out,
            "single_update": single_update,
            "attention": attention_out,
            "attention_tools_available": bool(model.attention_layers),
            "unavailable_attention_tools": list(model.capabilities()["attention"]["unavailable_tools"]),
            "memory": mem,
            "recurrent_memory": {
                "distinct_from_kv": True,
                "ssm_layers": list(model.ssm_layers),
                "bytes_total_fp32": int(mem["recurrent"]["bytes_total_fp32"]),
                "final_states": final_states,
            },
            "loss": loss_obj,
            "interventions": {
                "decay_scale": float(iv.get("decay_scale", 1.0)),
                "layer_decay_scales": {str(k): float(v) for k, v in sorted(self._decay_scales_map(iv).items())},
                "state_edits": copy.deepcopy(list(iv.get("state_edits") or [])),
                "identity": (abs(float(iv.get("decay_scale", 1.0)) - 1.0) < 1e-12
                             and not (iv.get("layer_decay_scales") or {}) and not (iv.get("state_edits") or [])),
            },
            "caches": self.cache_summary(flags),
            "recurrent_cache_flags": copy.deepcopy(dict(flags or {})),
            "routed_via": "recurrent_memory.inspect",
            "labels": {
                "source": "authoritative Python selective state-space recurrence, optional attention and logits",
                "states": "per-channel state x time x layer values are exact Python tensors for the selected channels; channel subset is labelled",
                "derived": "norms, decay means, losses, top tokens and memory comparisons are derived from authoritative tensors",
                "recurrent_vs_kv": "recurrent state + conv buffer is fixed-size and independent of sequence length; attention KV cache (if any) is separate and grows with tokens",
                "untrained": "active model may be untrained; outputs are real math, not useful language",
            },
        }

    def inspect(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            res, flags = self._ensure_result(parsed)
            out = self._result_payload(parsed, res, parsed["interventions"], flags=flags)
            self.last_result = out
            return out

    def compare(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            base_iv = self._default_interventions()
            edit_iv = copy.deepcopy(parsed["interventions"])
            ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
            with torch.no_grad():
                base_res = self.model.forward_state(
                    ids_t, None, collect=True, decay_scales=self._decay_scales_map(base_iv),
                    state_edits=[], scan="sequential", chunk_size=parsed["chunk_size"],
                )
                edit_res = self.model.forward_state(
                    ids_t, None, collect=True, decay_scales=self._decay_scales_map(edit_iv),
                    state_edits=list(edit_iv.get("state_edits") or []),
                    scan="sequential", chunk_size=parsed["chunk_size"],
                )
            base_out = self._result_payload(parsed, base_res, base_iv)
            edit_out = self._result_payload(parsed, edit_res, edit_iv)
            logits_diff = (base_res.logits - edit_res.logits).abs()
            b_loss = base_out["loss"]["mean"] if base_out.get("loss") else None
            e_loss = edit_out["loss"]["mean"] if edit_out.get("loss") else None
            state_deltas = []
            for bc, ec in zip(base_res.ssm, edit_res.ssm):
                traj_diff = (bc.states - ec.states).abs()
                fs_diff = (bc.final_state - ec.final_state).abs()
                state_deltas.append({
                    "layer": int(bc.layer),
                    "final_state_max_abs_diff": float(fs_diff.max()) if fs_diff.numel() else 0.0,
                    "final_state_mean_abs_diff": float(fs_diff.mean()) if fs_diff.numel() else 0.0,
                    "trajectory_max_abs_diff": float(traj_diff.max()) if traj_diff.numel() else 0.0,
                    "trajectory_mean_abs_diff": float(traj_diff.mean()) if traj_diff.numel() else 0.0,
                    "baseline_final_digest": _tensor_digest(bc.final_state),
                    "intervention_final_digest": _tensor_digest(ec.final_state),
                })
            token_changes = []
            for i in range(parsed["token_count"]):
                b_id = int(base_res.logits[0, i].argmax())
                e_id = int(edit_res.logits[0, i].argmax())
                if b_id != e_id:
                    token_changes.append({
                        "position": i,
                        "baseline_id": b_id, "baseline_text": _tok_info(self.tok, b_id)["text"],
                        "intervention_id": e_id, "intervention_text": _tok_info(self.tok, e_id)["text"],
                    })
            attention_diff = None
            if base_res.attn and edit_res.attn:
                layer = int(parsed["attn_layer"]); head = int(parsed["attn_head"])
                bc = next((c for c in base_res.attn if c.layer == layer), base_res.attn[0])
                ec = next((c for c in edit_res.attn if c.layer == layer), edit_res.attn[0])
                attention_diff = {
                    "available": True, "layer": int(bc.layer), "head": head,
                    "pattern_max_abs_diff": float((bc.pattern - ec.pattern).abs().max()),
                }
            comparison = {
                "baseline_interventions": self._interventions_public(base_iv),
                "intervention": self._interventions_public(edit_iv),
                "changed": bool(base_iv != edit_iv),
                "loss": {"baseline": b_loss, "intervention": e_loss,
                         "delta": (None if (b_loss is None or e_loss is None) else float(e_loss) - float(b_loss)),
                         "selected_positions": (base_out.get("loss") or {}).get("selection", {}).get("selected_positions")},
                "logits_max_abs_diff": float(logits_diff.max()) if logits_diff.numel() else 0.0,
                "logits_mean_abs_diff": float(logits_diff.mean()) if logits_diff.numel() else 0.0,
                "per_position_max_abs_diff": [float(v) for v in logits_diff.amax(dim=-1).reshape(-1).tolist()],
                "state_deltas": state_deltas,
                "attention_pattern": attention_diff,
                "token_changes": token_changes,
                "memory": base_out["memory"],
                "recurrent_memory_distinct_from_kv": True,
                "why_state_changed": (
                    "decay_scale / layer_decay_scales changes A_bar = exp(dt * A) and therefore state retention" if
                    (abs(float(edit_iv.get("decay_scale", 1.0)) - 1.0) >= 1e-12 or edit_iv.get("layer_decay_scales"))
                    else ("state_edits override specific recurrent state cells after the token update" if edit_iv.get("state_edits") else "intervention is identity")
                ),
            }
            revision_stamp = {
                "model_revision": getattr(self, "_model_revision", None),
                "state_revision": getattr(self, "_state_revision", None),
                "compute_revision": getattr(self, "_compute_revision", None),
                "model_version": self.model.version,
            }
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "baseline": base_out, "intervention": edit_out,
                "comparison": comparison, "revision": revision_stamp,
                "routed_via": "recurrent_memory.compare",
                "labels": {
                    "compare": "baseline and intervention are both real Python forward passes; deltas are derived",
                    "intervention": "decay_scale / layer_decay_scales and state cell edits are applied at real recurrent update boundaries",
                },
            }

    def _interventions_public(self, iv: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "decay_scale": float(iv.get("decay_scale", 1.0)),
            "layer_decay_scales": {str(k): float(v) for k, v in sorted(self._decay_scales_map(iv).items())},
            "state_edits": copy.deepcopy(list(iv.get("state_edits") or [])),
            "identity": (abs(float(iv.get("decay_scale", 1.0)) - 1.0) < 1e-12
                         and not (iv.get("layer_decay_scales") or {}) and not (iv.get("state_edits") or [])),
        }

    # ------------------------------------------------------------ gradients/parity/replay
    def _loss_tensor(self, parsed: Mapping[str, Any], logits: torch.Tensor) -> torch.Tensor:
        labels = parsed.get("labels")
        if labels is not None:
            targets = list(labels); logits_use = logits[0]
        else:
            if parsed["token_count"] < 2:
                raise _err("invalid_request", "gradients require at least 2 tokens (next-token target) or explicit labels",
                           reason="sequence_too_short", field="text")
            targets = list(parsed["ids"][1:]); logits_use = logits[0, :-1]
        n_pos = len(targets)
        sel = parsed.get("loss_positions")
        if sel is not None:
            bad = [x for x in sel if x >= n_pos]
            if bad:
                raise _err("invalid_request", f"loss_positions entries {bad} are outside [0, {n_pos})",
                           field="loss_positions", value=sel, positions=n_pos)
            if not sel:
                raise _err("invalid_request", "loss_positions must select at least one position", field="loss_positions")
            idx = torch.tensor([int(x) for x in sel], dtype=torch.long)
        else:
            idx = torch.arange(n_pos, dtype=torch.long)
        losses = F.cross_entropy(logits_use.float(), torch.tensor(targets, dtype=torch.long), reduction="none")
        return losses.index_select(0, idx).mean()

    def gradients(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            if parsed["labels"] is None and parsed["token_count"] < 2:
                raise _err("invalid_request", "gradients require at least 2 tokens (next-token target) or explicit labels",
                           reason="sequence_too_short", field="text")
            Wg = {k: v.detach().clone().requires_grad_(True) for k, v in self.model.W.items()}
            ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
            res = self.model.forward_state(
                ids_t, None, weights=Wg, collect=False,
                decay_scales=parsed["decay_scales"], state_edits=parsed["state_edits"],
                scan="sequential", chunk_size=parsed["chunk_size"],
            )
            loss = self._loss_tensor(parsed, res.logits)
            names = list(Wg.keys())
            grads = torch.autograd.grad(loss, [Wg[k] for k in names], allow_unused=True)
            params_out = []
            total_sq = 0.0
            all_finite = True
            for name, g in zip(names, grads):
                t = Wg[name]
                if g is None:
                    gv = torch.zeros_like(t)
                    present = False
                else:
                    gv = g.detach().float()
                    present = True
                finite = bool(torch.isfinite(gv).all())
                all_finite = all_finite and finite
                norm = float(gv.norm())
                total_sq += norm * norm
                params_out.append({
                    "name": name, "shape": list(t.shape), "params": int(t.numel()),
                    "grad_present": present, "finite": finite,
                    "grad_norm": norm,
                    "grad_max_abs": float(gv.abs().max()) if gv.numel() else 0.0,
                    "grad_mean_abs": float(gv.abs().mean()) if gv.numel() else 0.0,
                    "nonzero": bool(norm > 0.0),
                })
            weights_finite = all(bool(torch.isfinite(v).all()) for v in self.model.W.values())
            A_info = []
            for li in self.model.ssm_layers:
                A = -F.softplus(self.model.W[f"model.layers.{li}.ssm.A_log"])
                A_info.append({"layer": li, "finite": bool(torch.isfinite(A).all()),
                               "negative": bool((A < 0).all()), "min": float(A.min()), "max": float(A.max())})
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "routed_via": "recurrent_memory.gradients",
                "loss": float(loss.detach()),
                "loss_mode": ("explicit_labels" if parsed["labels"] is not None else "next_token_shift"),
                "total_grad_norm": float(math.sqrt(max(0.0, total_sq))),
                "all_finite": bool(all_finite and weights_finite),
                "weights_finite": bool(weights_finite),
                "parameter_count": int(sum(p["params"] for p in params_out)),
                "parameter_count_nonzero_grad": int(sum(1 for p in params_out if p["nonzero"])),
                "parameters": params_out,
                "stable_range_checks": {
                    "A_finite_negative": A_info,
                    "dt_min": self.model.dt_min, "dt_max": self.model.dt_max,
                    "decay_scale": float(parsed["interventions"].get("decay_scale", 1.0)),
                    "A_definition": "A = -softplus(A_log) < 0 for all finite A_log",
                },
                "sequence": {"ids": parsed["ids"], "token_count": parsed["token_count"],
                             "selected_positions": (parsed.get("loss_positions") if parsed.get("loss_positions") is not None
                                                    else list(range(len(parsed["ids"]) - 1 if parsed["labels"] is None else len(parsed["ids"]))))},
                "labels": {
                    "gradients": "real PyTorch autograd through the Python selective recurrence and optional attention layers on cloned weights; live weights are not modified",
                    "finite": "all parameter gradients and weights are checked for finiteness",
                    "untrained": "gradients are real math on randomly initialized weights, not evidence of language capability",
                },
            }

    def parity(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            if parsed["labels"] is None and parsed["token_count"] < 2:
                raise _err("invalid_request", "parity requires at least 2 tokens or explicit labels",
                           reason="sequence_too_short", field="text")
            ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
            chunk_size = int(parsed["chunk_size"])
            iv = parsed["interventions"]
            scales = parsed["decay_scales"]
            edits = parsed["state_edits"]
            W_seq = {k: v.detach().clone().requires_grad_(True) for k, v in self.model.W.items()}
            res_seq = self.model.forward_state(
                ids_t, None, weights=W_seq, collect=False, decay_scales=scales,
                state_edits=edits, scan="sequential", chunk_size=chunk_size,
            )
            loss_seq = self._loss_tensor(parsed, res_seq.logits)
            names = list(W_seq.keys())
            grads_seq = torch.autograd.grad(loss_seq, [W_seq[k] for k in names], allow_unused=True)
            W_chunk = {k: v.detach().clone().requires_grad_(True) for k, v in self.model.W.items()}
            res_chunk = self.model.forward_state(
                ids_t, None, weights=W_chunk, collect=False, decay_scales=scales,
                state_edits=edits, scan="chunked", chunk_size=chunk_size,
            )
            loss_chunk = self._loss_tensor(parsed, res_chunk.logits)
            grads_chunk = torch.autograd.grad(loss_chunk, [W_chunk[k] for k in names], allow_unused=True)
            logits_diff = float((res_seq.logits.detach() - res_chunk.logits.detach()).abs().max()) if res_seq.logits.numel() else 0.0
            loss_diff = abs(float(loss_seq.detach()) - float(loss_chunk.detach()))
            grad_diffs = []
            max_grad_diff = 0.0
            max_grad_ref = 0.0
            gradients_finite = True
            for name, gs, gc in zip(names, grads_seq, grads_chunk):
                gsv = torch.zeros_like(W_seq[name]) if gs is None else gs.detach().float()
                gcv = torch.zeros_like(W_chunk[name]) if gc is None else gc.detach().float()
                if not (bool(torch.isfinite(gsv).all()) and bool(torch.isfinite(gcv).all())):
                    gradients_finite = False
                d = float((gsv - gcv).abs().max()) if gsv.numel() else 0.0
                ref = float(gsv.abs().max()) if gsv.numel() else 0.0
                if d > 1e-9:
                    grad_diffs.append({"name": name, "max_abs_diff": d, "ref_max_abs": ref})
                max_grad_diff = max(max_grad_diff, d)
                max_grad_ref = max(max_grad_ref, ref)
            grad_diffs.sort(key=lambda x: x["max_abs_diff"], reverse=True)
            relative_grad_diff = max_grad_diff / max(1e-12, max_grad_ref)
            # reset independence and branch isolation (no_grad, fresh zero initial state)
            with torch.no_grad():
                a1 = self.model.forward_state(ids_t, None, collect=False, decay_scales=scales,
                                              state_edits=edits, scan="sequential")
                a2 = self.model.forward_state(ids_t, None, collect=False, decay_scales=scales,
                                              state_edits=edits, scan="sequential")
                other_ids = [(int(x) + 1) % self.model.V for x in reversed(parsed["ids"])]
                other_t = torch.tensor([other_ids], dtype=torch.long)
                _other = self.model.forward_state(other_t, None, collect=False, decay_scales=scales,
                                                  state_edits=[], scan="sequential")
                a3 = self.model.forward_state(ids_t, None, collect=False, decay_scales=scales,
                                              state_edits=edits, scan="sequential")
            reset_logits_diff = float((a1.logits - a2.logits).abs().max()) if a1.logits.numel() else 0.0
            reset_state_diff = max([float((x.final_state - y.final_state).abs().max())
                                    for x, y in zip(a1.ssm, a2.ssm)] or [0.0])
            branch_logits_diff = float((a1.logits - a3.logits).abs().max()) if a1.logits.numel() else 0.0
            branch_state_diff = max([float((x.final_state - y.final_state).abs().max())
                                     for x, y in zip(a1.ssm, a3.ssm)] or [0.0])
            hand = hand_fixture_check()
            tol = STATE_TOL
            checks = {
                "sequential_chunked_logits": bool(logits_diff <= tol),
                "sequential_chunked_loss": bool(loss_diff <= tol),
                "sequential_chunked_gradients": bool(gradients_finite and max_grad_diff <= max(tol, 1e-4)),
                "reset_independence": bool(reset_logits_diff <= tol and reset_state_diff <= tol),
                "branch_isolation": bool(branch_logits_diff <= tol and branch_state_diff <= tol),
                "hand_fixture": bool(hand["matched"]),
                "finite": bool(gradients_finite and math.isfinite(logits_diff) and math.isfinite(max_grad_diff)),
            }
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "kind": "sequential_vs_chunked_recurrence_and_gradients",
                "matched": bool(all(checks.values())),
                "checks": checks,
                "tolerance": tol,
                "max_abs_diff": float(logits_diff),
                "loss_diff": float(loss_diff),
                "grad_max_abs_diff": float(max_grad_diff),
                "grad_relative_diff": float(relative_grad_diff),
                "gradients_finite": bool(gradients_finite),
                "worst_gradient_diffs": grad_diffs[:8],
                "chunk_size": chunk_size,
                "loss": {"sequential": float(loss_seq.detach()), "chunked": float(loss_chunk.detach())},
                "reset_independence": {
                    "logits_max_abs_diff": reset_logits_diff, "state_max_abs_diff": reset_state_diff,
                    "matched": bool(reset_logits_diff <= tol and reset_state_diff <= tol),
                    "note": "two independent forward passes from zero initial state produce identical outputs/states; no residual state leaks across runs",
                },
                "branch_isolation": {
                    "logits_max_abs_diff": branch_logits_diff, "state_max_abs_diff": branch_state_diff,
                    "matched": bool(branch_logits_diff <= tol and branch_state_diff <= tol),
                    "other_ids": other_ids,
                    "note": "running a different branch between two passes does not change the target branch outputs or recurrent states",
                },
                "hand_fixture": hand,
                "recurrent_memory": memory_comparison(self.model.ssm, Hkv=self.model.Hkv, dh=self.model.dh, P=self.model.P)["recurrent"],
                "routed_via": "recurrent_memory.parity",
                "labels": {
                    "parity": "chunked vectorised prefix scan compared with sequential recurrence on identical cloned weights; outputs, loss and autograd gradients compared in Python",
                    "reset": "reset independence and branch isolation verified by independent forward passes from zero state",
                    "hand": "scalar fixture first two updates hand-computed and compared with both scans",
                },
            }

    def replay(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            iv = parsed["interventions"]
            key = self._cache_key(parsed, iv, "sequential", parsed["chunk_size"])
            prior_cache_present = self.recurrent_cache is not None
            prior_hit = bool(prior_cache_present and self.recurrent_cache.get("key") == key
                             and self.recurrent_cache.get("weights") == self.weights_key())
            res_a, flags_a = self._ensure_result(parsed, use_cache=False, force=True, collect=True, scan="sequential")
            ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
            with torch.no_grad():
                res_b = self.model.forward_state(
                    ids_t, None, collect=True, decay_scales=parsed["decay_scales"],
                    state_edits=parsed["state_edits"], scan="sequential", chunk_size=parsed["chunk_size"],
                )
            logits_diff = float((res_a.logits - res_b.logits).abs().max()) if res_a.logits.numel() else 0.0
            state_diffs = [float((a.final_state - b.final_state).abs().max()) for a, b in zip(res_a.ssm, res_b.ssm)]
            traj_diffs = [float((a.states - b.states).abs().max()) for a, b in zip(res_a.ssm, res_b.ssm)]
            max_state_diff = max(state_diffs or [0.0])
            max_traj_diff = max(traj_diffs or [0.0])
            loss_a, _ = self._loss_bundle(parsed, res_a.logits)
            mem = memory_comparison(self.model.ssm, Hkv=self.model.Hkv, dh=self.model.dh, P=self.model.P)
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "available": True, "mode": self.model.arch_mode,
                "routed_via": "recurrent_memory.replay",
                "matched": bool(logits_diff <= STATE_TOL and max_state_diff <= STATE_TOL and max_traj_diff <= STATE_TOL),
                "tolerance": STATE_TOL,
                "max_abs_diff": logits_diff,
                "state_max_abs_diff": max_state_diff,
                "trajectory_max_abs_diff": max_traj_diff,
                "logits_digest": _tensor_digest(res_a.logits),
                "replay_logits_digest": _tensor_digest(res_b.logits),
                "final_state_digest": _tensor_digest(res_a.ssm[0].final_state) if res_a.ssm else None,
                "replay_final_state_digest": _tensor_digest(res_b.ssm[0].final_state) if res_b.ssm else None,
                "final_state_digests": {str(c.layer): _tensor_digest(c.final_state) for c in res_a.ssm},
                "ids": parsed["ids"], "token_count": parsed["token_count"],
                "loss": loss_a,
                "recurrent_memory": {
                    "distinct_from_kv": True,
                    "bytes_total_fp32": int(mem["recurrent"]["bytes_total_fp32"]),
                    "state_shape_per_layer": [self.model.inner_size, self.model.state_dim],
                    "conv_buffer_shape_per_layer": [self.model.inner_size, max(0, self.model.conv_kernel - 1)],
                    "independent_of_sequence_length": True,
                },
                "cache": {
                    "prior_cache_present": prior_cache_present,
                    "prior_cache_hit": prior_hit,
                    "flags": flags_a,
                    "caches": self.cache_summary(flags_a),
                },
                "interventions": self._interventions_public(iv),
                "labels": {
                    "replay": "deterministic replay from zero initial recurrent state; fresh pass compared with a second independent pass and digests checked",
                    "cache": "recurrent cache stores final states per layer keyed by tokens/weights/interventions; it never stores a token-length-dependent KV for SSM layers",
                },
            }

    # ------------------------------------------------------------ stepping
    def _step_public_meta(self, step: ForwardStep) -> dict[str, Any]:
        if step.operation.startswith("ssm"):
            phase = "ssm"
        elif step.operation in ("embed", "final_norm", "logits"):
            phase = "model"
        else:
            phase = "attention"
        return {
            "index": int(step.index), "operation": step.operation, "slot": int(step.slot),
            "source_layer": int(step.source_layer), "occurrence": int(step.occurrence),
            "address": step.address, "dtype": step.dtype, "axes": list(step.axes),
            "shape": list(step.shape), "input_parents": list(step.input_parents),
            "token_uids": list(step.token_uids), "metrics": copy.deepcopy(step.metrics),
            "phase": phase,
        }

    def start_step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            parsed = self._parse_common(body)
            if self.continuation is not None:
                try:
                    self.continuation.abort()
                except Exception:
                    pass
                self.continuation = None
            ids_t = torch.tensor([parsed["ids"]], dtype=torch.long)
            cont = self.model.start_state_forward(
                ids_t, None, collect=True, decay_scales=parsed["decay_scales"],
                state_edits=parsed["state_edits"], scan=parsed["scan"],
                chunk_size=parsed["chunk_size"], step_metrics=bool(body.get("step_metrics", False)),
            )
            self.continuation = cont
            self.continuation_meta = {
                "started_at": time.time(), "weights_key": self.weights_key(),
                "model_revision": getattr(self, "_model_revision", None),
                "state_revision": getattr(self, "_state_revision", None),
                "ids": list(parsed["ids"]), "token_count": parsed["token_count"],
                "interventions": self._interventions_public(parsed["interventions"]),
                "steps": 0, "phase": "ready",
            }
            self.step_trace = []
            self.step_status = "ready"
            self.step_result_summary = None
            self._step_parsed = parsed
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "action": "start", "status": self.step_status, "done": False,
                "mode": self.model.arch_mode, "current": None, "steps": 0, "trace": [],
                "routed_via": "recurrent_memory.stepping",
                "message": "recurrent state-space stepping continuation prepared; next step executes the first real operation",
                "labels": {"stepping": "real Python generator paused at operation boundaries; no autoplay"},
            }

    def _step_result_summary(self, result: StateResult, parsed: Mapping[str, Any] | None = None) -> dict[str, Any]:
        summary = {
            "logits_shape": list(result.logits.shape),
            "logits_digest": _tensor_digest(result.logits),
            "layers_executed": self.model.L,
            "ssm_layers_executed": list(self.model.ssm_layers),
            "attention_layers_executed": list(self.model.attention_layers),
            "ssm_layer_count": len(result.ssm),
            "attention_layer_count": len(result.attn),
            "final_state_digests": {str(c.layer): _tensor_digest(c.final_state) for c in result.ssm},
            "final_state_shapes": {str(c.layer): list(c.final_state.shape) for c in result.ssm},
            "conv_buffer_shapes": {str(c.layer): list(c.conv_buffer.shape) for c in result.ssm},
            "recurrent_memory_bytes_fp32": int(memory_comparison(self.model.ssm, Hkv=self.model.Hkv, dh=self.model.dh, P=self.model.P)["recurrent"]["bytes_total_fp32"]),
        }
        if parsed is not None:
            try:
                loss_obj, _ = self._loss_bundle(parsed, result.logits)
                summary["loss"] = loss_obj.get("mean") if loss_obj else None
                summary["selected_positions"] = loss_obj["selection"]["selected_positions"] if loss_obj else []
            except Exception:
                pass
        return summary

    def step_next(self) -> dict[str, Any]:
        with self.lock:
            if self.continuation is None:
                raise _err("invalid_state", "no active state stepping continuation; start stepping first",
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
                raise _err("stepping_failed", f"state stepping failed: {type(exc).__name__}: {exc}",
                           status=500, reason="stepping_failed")
            if st is None:
                result: StateResult = self.continuation.result
                self.step_status = "complete"
                self.continuation = None
                parsed_used = getattr(self, "_step_parsed", None)
                self.step_result_summary = self._step_result_summary(result, parsed_used)
                if self.continuation_meta is not None:
                    self.continuation_meta["phase"] = "complete"
                return {
                    "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                    "action": "next", "status": "complete", "done": True,
                    "current": None, "steps": len(self.step_trace),
                    "trace": copy.deepcopy(self.step_trace[-8:]),
                    "result": copy.deepcopy(self.step_result_summary),
                    "routed_via": "recurrent_memory.stepping",
                }
            meta = self._step_public_meta(st)
            self.step_trace.append(meta)
            if self.continuation_meta is not None:
                self.continuation_meta["steps"] = len(self.step_trace)
                self.continuation_meta["phase"] = "stepping"
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "action": "next", "status": "paused", "done": False,
                "current": meta, "steps": len(self.step_trace),
                "trace": copy.deepcopy(self.step_trace[-8:]),
                "routed_via": "recurrent_memory.stepping",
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
                raise _err("invalid_state", "no active state stepping continuation",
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

    # ------------------------------------------------------------ state payload
    def state_payload(self) -> dict[str, Any]:
        with self.lock:
            model = self.model
            caps = model.capabilities()
            inv = parameter_inventory(
                model.ssm, hidden_size=model.d, heads=model.H, kv_heads=model.Hkv,
                head_dim=model.dh, ff=model.ff, vocab=model.V, tied=model.tied,
                att_b=model.att_b, layer_count=model.L,
            )
            mem = memory_comparison(model.ssm, Hkv=model.Hkv, dh=model.dh, P=model.P)
            return {
                "ok": True, "schema": STATE_SCHEMA, "version": STATE_VERSION,
                "available": True, "mode": model.arch_mode,
                "capabilities": caps,
                "recurrent_memory": caps["recurrent_memory"],
                "attention": caps["attention"],
                "kv_cache": caps["kv_cache"],
                "stepping_capability": caps["stepping"],
                "gradients_capability": caps["gradients"],
                "replay_capability": caps["replay"],
                "checkpoint_capability": caps["checkpoint"],
                "recurrence": recurrence_doc(model.ssm),
                "parameter_inventory": inv,
                "memory_comparison": mem,
                "interventions": self.applied_interventions_public(),
                "caches": self.cache_summary(),
                "stepping": self.step_state_public(),
                "model_version": int(model.version),
                "weights_key": self.weights_key(),
                "request_fields": {
                    "common": ["text", "ids", "token_ids", "labels", "labels_text", "loss_positions",
                               "channels", "max_channels", "inspect_layer", "inspect_token", "inspect_channel",
                               "attn_layer", "attn_head", "decay_scale", "layer_decay_scales", "state_edits",
                               "chunk_size", "scan", "expected_model_revision", "expected_state_revision"],
                    "step": ["action", "text", "ids", "decay_scale", "layer_decay_scales", "state_edits", "step_metrics"],
                    "checkpoint": ["name", "expected_model_revision", "expected_state_revision"],
                },
                "unavailable_attention_tools": list(caps["attention"]["unavailable_tools"]),
                "labels": {
                    "source": "authoritative Python selective state-space / hybrid forward math",
                    "recurrent_memory": "fixed-size per-SSM-layer recurrent state + conv buffer; independent of sequence length and distinct from attention KV",
                    "capabilities": "stepping, gradients, checkpoint and replay are routed through explicit recurrent_memory capabilities; unavailable attention tools are listed and rejected",
                    "untrained": "active model may be untrained; outputs and gradients are real math, not useful language",
                },
            }
