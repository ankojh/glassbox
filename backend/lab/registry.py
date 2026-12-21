"""Local, offline, inspect-before-load model registry (ticket 32).

The registry only reads local checkpoint files below configured model roots.
It validates configuration, tokenizer, safetensors headers (including shard
indexes), shapes, dtype, tie rules, context limits and estimated memory
*before* calling any tensor allocation or tokenizer constructor.  Nothing in
this module performs network I/O, executes checkpoint code, loads pickle files
or writes to checkpoint directories.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any, Mapping

import torch

REGISTRY_SCHEMA = "glassbox.v2.model-registry"
REGISTRY_VERSION = 1

ADAPTER_ID = "smollm-llama"
FAMILY = "llama"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHARD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.safetensors$")
_SAFE_FILES = ("config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json")
_DTYPE_SIZES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
}
_ALLOWED_ACTIVATIONS = ("silu", "gelu", "relu", "sigmoid", "tanh", "identity")
_CAP_KINDS = (
    "configuration", "shapes", "weights", "graph_operations", "cache",
    "edits", "gradients", "modality", "stop_policy", "tokenizer",
)


class RegistryError(Exception):
    """Structured inspect/load/swap failure that never mutates active state."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = dict(details)
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> RegistryError:
    return RegistryError(code, message, status=status, reason=reason, **details)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return int(default)
    try:
        value = int(str(raw).strip())
    except Exception:
        return int(default)
    return max(int(minimum), value)


def limits_from_env() -> dict[str, int]:
    """Bounded local resource limits; configuration is operator-controlled."""
    return {
        "max_alloc_bytes": _env_int("LAB_MODEL_MAX_ALLOC_BYTES", 2 * 1024 * 1024 * 1024),
        "max_params": _env_int("LAB_MODEL_MAX_PARAMS", 500_000_000),
        "max_shard_bytes": _env_int("LAB_MODEL_MAX_SHARD_BYTES", 2 * 1024 * 1024 * 1024),
        "max_total_bytes": _env_int("LAB_MODEL_MAX_TOTAL_BYTES", 2 * 1024 * 1024 * 1024),
        "max_config_bytes": _env_int("LAB_MAX_CONFIG_BYTES", 1024 * 1024),
        "max_tokenizer_bytes": _env_int("LAB_MAX_TOKENIZER_BYTES", 64 * 1024 * 1024),
        "max_index_bytes": _env_int("LAB_MAX_INDEX_BYTES", 16 * 1024 * 1024),
        "max_header_bytes": _env_int("LAB_MAX_SAFETENSORS_HEADER_BYTES", 64 * 1024 * 1024),
    }


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _parse_safe_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)


def _file_meta(path: Path, *, max_bytes: int, label: str) -> tuple[bytes, dict[str, Any]]:
    """Read a bounded regular non-symlink file and describe it safely."""
    if path.is_symlink():
        raise _err("unsafe_path", f"{label} must not be a symlink", reason="unsafe_path", file=label)
    if not path.is_file():
        raise _err("missing_file", f"{label} is missing", reason=f"missing_{label}", file=label)
    st = path.stat()
    size = int(st.st_size)
    if size > max_bytes:
        raise _err("oversized", f"{label} is {size} bytes; limit is {max_bytes}",
                   status=413, reason="file_too_large", file=label, bytes=size, max_bytes=max_bytes)
    try:
        raw = path.read_bytes()
    except Exception as exc:
        raise _err("read_failed", f"could not read {label}: {type(exc).__name__}", reason="read_failed", file=label)
    if len(raw) != size:
        raise _err("read_failed", f"{label} changed while reading", reason="read_failed", file=label)
    return raw, {
        "name": path.name, "size": size,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _safe_int(value: Any, *, minimum: int = 0) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < minimum:
        return None
    return int(value)


def _record_failure(reasons: list[dict[str, Any]], code: str, message: str, **detail: Any) -> None:
    reasons.append({"code": str(code), "message": str(message), "detail": detail})


def _capabilities(config_summary: Mapping[str, Any] | None = None, tokenizer_summary: Mapping[str, Any] | None = None,
                  *, compatible: bool = True) -> dict[str, Any]:
    """Explicit capability matrix shown in the picker and bound to this revision."""
    c = config_summary or {}
    t = tokenizer_summary or {}
    eos = sorted(set(int(x) for x in (c.get("eos_token_ids") or []))) if c.get("eos_token_ids") else []
    d = {
        "configuration": {
            "supported": True,
            "detail": "local JSON config (no remote config, trust_remote_code or executable hooks)",
            "fields": ["model_type", "hidden_size", "num_attention_heads", "num_key_value_heads",
                       "num_hidden_layers", "intermediate_size", "vocab_size", "max_position_embeddings"],
        },
        "shapes": {
            "supported": True,
            "detail": "derived Llama/SmolLM weight shapes checked against safetensors headers",
            "hidden_size": c.get("hidden_size"), "intermediate_size": c.get("intermediate_size"),
            "layers": c.get("num_hidden_layers"), "heads": c.get("num_attention_heads"),
            "kv_heads": c.get("num_key_value_heads"), "vocab_size": c.get("vocab_size"),
            "context": c.get("max_position_embeddings"),
        },
        "weights": {
            "supported": True,
            "detail": "local safetensors or indexed shards only; originals are read-only",
            "format": "safetensors",
            "tied_embeddings": c.get("tie_word_embeddings"),
            "allowed_dtypes": list(_DTYPE_SIZES.keys()),
        },
        "graph_operations": {
            "supported": True,
            "detail": "hookable residual/attention/MLP graph with NW/LE/RW layer plans; edits remain workspace-scoped",
        },
        "cache": {
            "supported": True,
            "detail": "authoritative grouped-query KV cache in Python; rebuilt on model swap",
        },
        "edits": {
            "supported": True,
            "detail": "workspace-scoped weight/activation/knob edits; original checkpoint files are never modified",
        },
        "gradients": {
            "supported": True,
            "detail": "PyTorch autograd through the from-scratch forward pass, bounded by live memory limits",
        },
        "modality": {
            "supported": True,
            "detail": "text-only causal language model; no image/audio/tool compressor paths",
            "modalities": ["text"],
        },
        "stop_policy": {
            "supported": True,
            "detail": "EOS token IDs from validated local config/tokenizer plus session stop flag/stop strings",
            "eos_ids": eos,
            "eos_id": t.get("eos_id"),
        },
        "tokenizer": {
            "supported": True,
            "detail": "local byte-level BPE tokenizer.json; no remote tokenizer or tokenizer code",
            "vocab_size": t.get("effective_vocab_size"),
            "special_tokens": t.get("special_tokens"),
            "merges": t.get("merges"),
        },
    }
    if not compatible:
        for key in _CAP_KINDS:
            if key in d:
                d[key]["compatible_with_checkpoint"] = False
    return d


class SmolLMAdapter:
    """First local adapter: existing Llama/SmolLM2 decoder implementation."""

    adapter_id = ADAPTER_ID
    family = FAMILY
    model_types = ("llama",)
    architectures = ("LlamaForCausalLM",)

    def _validate_config(self, raw_cfg: bytes, limits: Mapping[str, int]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        reasons: list[dict[str, Any]] = []
        try:
            cfg = _parse_safe_json(raw_cfg.decode("utf-8"))
        except Exception as exc:
            _record_failure(reasons, "invalid_config", f"config.json is not valid finite JSON: {type(exc).__name__}")
            return None, reasons
        if not isinstance(cfg, dict):
            _record_failure(reasons, "invalid_config", "config.json must contain a JSON object")
            return None, reasons
        model_type = cfg.get("model_type")
        archs = cfg.get("architectures")
        is_llama = cfg.get("is_llama_config")
        family_ok = True
        if not isinstance(model_type, str) or model_type.strip().lower() not in self.model_types:
            family_ok = False
            _record_failure(reasons, "unsupported_family",
                            f"model_type {model_type!r} is not supported by the local SmolLM/Llama adapter",
                            model_type=model_type, adapter_id=self.adapter_id)
        if archs is not None:
            if not isinstance(archs, list) or not all(isinstance(a, str) for a in archs) or not any(a in self.architectures for a in archs):
                family_ok = False
                _record_failure(reasons, "unsupported_family",
                                f"architectures {archs!r} are not supported by the SmolLM/Llama adapter",
                                architectures=archs, adapter_id=self.adapter_id)
        if is_llama is not None and is_llama is not True:
            family_ok = False
            _record_failure(reasons, "unsupported_family", "config declares is_llama_config=false", adapter_id=self.adapter_id)
        if not family_ok:
            return {"config": {k: cfg.get(k) for k in ("model_type", "architectures", "hidden_size", "num_hidden_layers")}}, reasons

        required_pos = {
            "hidden_size": 1, "num_attention_heads": 1, "num_hidden_layers": 1,
            "intermediate_size": 1, "vocab_size": 1, "max_position_embeddings": 1,
        }
        core_ok = True
        parsed: dict[str, int] = {}
        for key, minimum in required_pos.items():
            val = _safe_int(cfg.get(key), minimum=minimum)
            if val is None:
                core_ok = False
                _record_failure(reasons, "invalid_config", f"config field {key!r} must be a positive integer",
                                field=key, value=cfg.get(key))
            else:
                parsed[key] = val
        n_heads = _safe_int(cfg.get("num_attention_heads"), minimum=1)
        n_kv = _safe_int(cfg.get("num_key_value_heads", cfg.get("num_attention_heads")), minimum=1)
        if n_kv is None:
            core_ok = False
            _record_failure(reasons, "invalid_config", "num_key_value_heads must be a positive integer")
        elif n_heads is not None and n_kv > n_heads:
            core_ok = False
            _record_failure(reasons, "invalid_config", "num_key_value_heads cannot exceed num_attention_heads")
        if "hidden_size" in parsed and n_heads and parsed["hidden_size"] % n_heads != 0:
            core_ok = False
            _record_failure(reasons, "invalid_config", "hidden_size must be divisible by num_attention_heads")
        if n_heads and n_kv and n_heads % n_kv != 0:
            core_ok = False
            _record_failure(reasons, "invalid_config", "num_attention_heads must be divisible by num_key_value_heads")
        if core_ok:
            parsed["num_key_value_heads"] = int(n_kv or n_heads or 1)
        if "max_position_embeddings" in parsed and parsed["max_position_embeddings"] > 1_048_576:
            core_ok = False
            _record_failure(reasons, "context_unsupported", "max_position_embeddings exceeds the local context limit",
                            max_position_embeddings=parsed["max_position_embeddings"], limit=1_048_576)

        if cfg.get("attention_bias") not in (None, False):
            _record_failure(reasons, "unsupported_config", "attention_bias is not supported by this adapter")
        if cfg.get("mlp_bias") not in (None, False):
            _record_failure(reasons, "unsupported_config", "mlp_bias is not supported by this adapter")
        if cfg.get("rope_interleaved") not in (None, False):
            _record_failure(reasons, "unsupported_config", "rope_interleaved is not supported by this adapter")
        if cfg.get("rope_scaling") not in (None, False):
            _record_failure(reasons, "unsupported_config", "rope_scaling is not supported by this adapter")
        if cfg.get("num_local_experts") not in (None, 0) or cfg.get("num_experts") not in (None, 0):
            _record_failure(reasons, "unsupported_config", "mixture-of-experts configs are not supported by this adapter")
        if "pretraining_tp" in cfg and cfg.get("pretraining_tp") not in (None, 1):
            _record_failure(reasons, "unsupported_config", "pretraining_tp other than 1 is not supported")
        act = cfg.get("hidden_act", "silu")
        if not isinstance(act, str) or act.strip().lower() not in _ALLOWED_ACTIVATIONS:
            _record_failure(reasons, "unsupported_activation", f"hidden_act {act!r} is not supported",
                            supported=list(_ALLOWED_ACTIVATIONS))
        tied = cfg.get("tie_word_embeddings", True)
        if not isinstance(tied, bool):
            _record_failure(reasons, "invalid_config", "tie_word_embeddings must be a boolean")
        eps = cfg.get("rms_norm_eps", 1e-5)
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) <= 0:
            _record_failure(reasons, "invalid_config", "rms_norm_eps must be a finite positive number")
        theta = cfg.get("rope_theta", 10000.0)
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(float(theta)) or float(theta) <= 0:
            _record_failure(reasons, "invalid_config", "rope_theta must be a finite positive number")
        special_ids = self._config_special_ids(cfg, reasons)
        if not core_ok:
            return {"config": {k: cfg.get(k) for k in ("model_type", "architectures", "hidden_size",
                                                        "num_hidden_layers", "num_attention_heads",
                                                        "num_key_value_heads", "intermediate_size",
                                                        "vocab_size", "max_position_embeddings")},
                               "special_token_ids": special_ids}, reasons
        summary = {
            "model_type": model_type,
            "architectures": archs,
            "hidden_size": parsed["hidden_size"],
            "num_attention_heads": parsed["num_attention_heads"],
            "num_key_value_heads": parsed["num_key_value_heads"],
            "num_hidden_layers": parsed["num_hidden_layers"],
            "intermediate_size": parsed["intermediate_size"],
            "vocab_size": parsed["vocab_size"],
            "max_position_embeddings": parsed["max_position_embeddings"],
            "hidden_act": act,
            "rms_norm_eps": float(eps),
            "rope_theta": float(theta),
            "tie_word_embeddings": bool(tied),
            "special_token_ids": special_ids,
            "eos_token_ids": special_ids.get("eos", []),
        }
        return summary, reasons

    @staticmethod
    def _config_special_ids(cfg: Mapping[str, Any], reasons: list[dict[str, Any]] | None = None) -> dict[str, list[int]]:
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
                v = _safe_int(item, minimum=0)
                if v is None:
                    ok = False
                    break
                vals.append(v)
            if not ok:
                if reasons is not None:
                    _record_failure(reasons, "invalid_config", f"{key} must be a non-negative integer or list of them",
                                    field=key, value=raw)
                out[key.split("_")[0]] = []
            else:
                out[key.split("_")[0]] = vals
        return out

    def _validate_tokenizer(self, raw_tok: bytes, cfg_summary: Mapping[str, Any] | None,
                            limits: Mapping[str, int]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        reasons: list[dict[str, Any]] = []
        try:
            raw = _parse_safe_json(raw_tok.decode("utf-8"))
        except Exception as exc:
            _record_failure(reasons, "invalid_tokenizer", f"tokenizer.json is not valid finite JSON: {type(exc).__name__}")
            return None, reasons
        if not isinstance(raw, dict):
            _record_failure(reasons, "invalid_tokenizer", "tokenizer.json must contain a JSON object")
            return None, reasons
        model = raw.get("model")
        if not isinstance(model, dict):
            _record_failure(reasons, "invalid_tokenizer", "tokenizer.json has no model object")
            return None, reasons
        mtype = model.get("type")
        if mtype != "BPE":
            _record_failure(reasons, "unsupported_tokenizer", f"tokenizer model type {mtype!r} is not byte-level BPE",
                            model_type=mtype)
        vocab = model.get("vocab")
        merges = model.get("merges")
        if not isinstance(vocab, dict) or not vocab:
            _record_failure(reasons, "invalid_tokenizer", "tokenizer vocabulary must be a non-empty object")
            vocab = {}
        if not isinstance(merges, list):
            _record_failure(reasons, "invalid_tokenizer", "tokenizer merges must be a list")
            merges = []
        if len(merges) > 1_000_000:
            _record_failure(reasons, "invalid_tokenizer", "tokenizer has too many merge rules", merges=len(merges))
        merge_ok = True
        for idx, merge in enumerate(merges if len(merges) <= 1_000_000 else []):
            if isinstance(merge, str):
                parts = merge.split(" ")
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    merge_ok = False
                    break
            elif isinstance(merge, list) and len(merge) == 2 and all(isinstance(x, str) and x for x in merge):
                continue
            else:
                merge_ok = False
                break
        if not merge_ok:
            _record_failure(reasons, "invalid_tokenizer", "tokenizer merge rule is malformed")
        seen_ids: dict[int, str] = {}
        for piece, tid in vocab.items():
            if not isinstance(piece, str):
                _record_failure(reasons, "invalid_tokenizer", "tokenizer vocabulary has a non-string token")
                break
            v = _safe_int(tid, minimum=0)
            if v is None:
                _record_failure(reasons, "invalid_tokenizer", "tokenizer vocabulary id must be a non-negative integer",
                                token=piece[:40])
                break
            if v in seen_ids:
                _record_failure(reasons, "invalid_tokenizer", f"tokenizer vocabulary reuses id {v}",
                                id=v, tokens=[seen_ids[v][:40], piece[:40]])
                break
            seen_ids[v] = piece
        added = raw.get("added_tokens", [])
        if not isinstance(added, list):
            _record_failure(reasons, "invalid_tokenizer", "added_tokens must be a list")
            added = []
        added_entries: list[dict[str, Any]] = []
        added_by_id: dict[int, str] = {}
        added_contents: set[str] = set()
        for idx, item in enumerate(added):
            if not isinstance(item, dict):
                _record_failure(reasons, "invalid_tokenizer", "added_tokens entries must be objects", index=idx)
                break
            tid = _safe_int(item.get("id"), minimum=0)
            content = item.get("content")
            if tid is None or not isinstance(content, str) or not content:
                _record_failure(reasons, "invalid_tokenizer", "added token needs an integer id and non-empty content", index=idx)
                break
            if tid in added_by_id:
                _record_failure(reasons, "invalid_tokenizer", f"added_tokens reuses id {tid}", id=tid)
                break
            if content in added_contents:
                _record_failure(reasons, "invalid_tokenizer", f"added_tokens reuses content {content!r}", content=content[:80])
                break
            added_by_id[tid] = content
            added_contents.add(content)
            added_entries.append({"id": tid, "content": content, "special": bool(item.get("special", False))})
        # Effective tokenizer IDs cover frozen vocabulary plus added tokens.
        all_ids = set(seen_ids.keys()) | set(added_by_id.keys())
        effective_vocab = (max(all_ids) + 1) if all_ids else 0
        cfg_vocab = None
        if isinstance(cfg_summary, Mapping):
            cfg_vocab = _safe_int(cfg_summary.get("vocab_size"), minimum=1)
        if cfg_vocab is not None:
            if effective_vocab > cfg_vocab or any(i >= cfg_vocab for i in all_ids):
                _record_failure(reasons, "vocab_mismatch",
                                f"tokenizer uses token ids up to {max(all_ids, default=-1)} but model vocab_size is {cfg_vocab}",
                                tokenizer_vocab=effective_vocab, model_vocab=cfg_vocab)
        special_ids = []
        eos_id = None
        for spec in added_entries:
            if spec["special"]:
                special_ids.append(int(spec["id"]))
        special_set = set(special_ids)
        if isinstance(cfg_summary, Mapping):
            declared = cfg_summary.get("special_token_ids") or {}
            for key in ("bos", "eos", "pad"):
                for sid in declared.get(key, []) or []:
                    if sid not in all_ids:
                        _record_failure(reasons, "invalid_special_id",
                                        f"config {key}_token_id {sid} is not present in the tokenizer vocabulary",
                                        field=f"{key}_token_id", id=sid)
                    if key == "eos" and eos_id is None:
                        eos_id = int(sid)
                    # A declared special control token should be marked special when added.
                    if sid in added_by_id and sid not in special_set:
                        _record_failure(reasons, "invalid_special_id",
                                        f"config {key}_token_id {sid} is not marked special in tokenizer.json",
                                        field=f"{key}_token_id", id=sid)
        if eos_id is None:
            # Tok uses <|im_end|> or id 2 fallback; require it to be valid.
            im_end = next((spec["id"] for spec in added_entries if spec["content"] == "<|im_end|>"), None)
            eos_id = int(im_end if im_end is not None else 2)
            if eos_id not in all_ids:
                _record_failure(reasons, "invalid_special_id", "tokenizer has no valid EOS token id", eos_id=eos_id)
        if effective_vocab <= 0:
            _record_failure(reasons, "invalid_tokenizer", "tokenizer has no usable vocabulary")
        if not reasons and not any(spec.get("content") == "<|im_end|>" for spec in added_entries):
            # SmolLM's chat template uses <|im_end|>; a compatible fixture must keep it.
            if cfg_summary is not None and (cfg_summary.get("eos_token_ids") or []):
                pass
        summary = {
            "format": raw.get("version"),
            "type": mtype,
            "vocab_entries": len(vocab),
            "added_tokens": len(added_entries),
            "merges": len(merges),
            "effective_vocab_size": int(effective_vocab),
            "special_tokens": sorted(special_set),
            "eos_id": int(eos_id) if eos_id is not None else None,
            "sha256": hashlib.sha256(raw_tok).hexdigest(),
        }
        return summary, reasons

    def _expected_shapes(self, cfg: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
        d = int(cfg["hidden_size"])
        H = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        dh = d // H
        L = int(cfg["num_hidden_layers"])
        ff = int(cfg["intermediate_size"])
        V = int(cfg["vocab_size"])
        tied = bool(cfg.get("tie_word_embeddings", True))
        shapes: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (V, d),
            "model.norm.weight": (d,),
        }
        for i in range(L):
            p = f"model.layers.{i}."
            shapes[p + "input_layernorm.weight"] = (d,)
            shapes[p + "post_attention_layernorm.weight"] = (d,)
            shapes[p + "self_attn.q_proj.weight"] = (H * dh, d)
            shapes[p + "self_attn.k_proj.weight"] = (Hkv * dh, d)
            shapes[p + "self_attn.v_proj.weight"] = (Hkv * dh, d)
            shapes[p + "self_attn.o_proj.weight"] = (d, H * dh)
            shapes[p + "mlp.gate_proj.weight"] = (ff, d)
            shapes[p + "mlp.up_proj.weight"] = (ff, d)
            shapes[p + "mlp.down_proj.weight"] = (d, ff)
        if not tied:
            shapes["lm_head.weight"] = (V, d)
        return shapes

    def _read_safetensors_header(self, path: Path, limits: Mapping[str, int]) -> tuple[dict[str, Any], bytes, int]:
        if path.is_symlink():
            raise _err("unsafe_path", f"weights file {path.name} must not be a symlink", reason="unsafe_path", file=path.name)
        if not path.is_file():
            raise _err("missing_weights", f"weights file {path.name} is missing", reason="missing_shard", shard=path.name)
        size = int(path.stat().st_size)
        if size < 8:
            raise _err("invalid_safetensors", f"{path.name} is too small to be a safetensors file", reason="invalid_header", file=path.name)
        max_header = int(limits["max_header_bytes"])
        with path.open("rb") as fh:
            head = fh.read(8)
            if len(head) != 8:
                raise _err("invalid_safetensors", f"{path.name} has a truncated header length", reason="invalid_header", file=path.name)
            hlen = struct.unpack("<Q", head)[0]
            if hlen < 2 or hlen > max_header or 8 + hlen > size:
                raise _err("invalid_safetensors", f"{path.name} has an invalid safetensors header length",
                           reason="invalid_header", file=path.name, header_bytes=hlen)
            raw = fh.read(int(hlen))
        try:
            header = _parse_safe_json(raw.decode("utf-8"))
        except Exception as exc:
            raise _err("invalid_safetensors", f"{path.name} header is not valid JSON: {type(exc).__name__}",
                       reason="invalid_header", file=path.name)
        if not isinstance(header, dict):
            raise _err("invalid_safetensors", f"{path.name} header must be a JSON object", reason="invalid_header", file=path.name)
        data_len = size - 8 - int(hlen)
        meta = header.get("__metadata__")
        if meta is not None and not isinstance(meta, dict):
            raise _err("invalid_safetensors", f"{path.name} metadata must be an object", reason="invalid_header", file=path.name)
        tensors: dict[str, dict[str, Any]] = {}
        intervals: list[tuple[int, int, str]] = []
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(key, str) or not isinstance(entry, dict):
                raise _err("invalid_safetensors", f"{path.name} contains an invalid tensor entry", reason="invalid_header", file=path.name)
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if dtype not in _DTYPE_SIZES:
                raise _err("unsupported_dtype", f"{path.name}: tensor {key} uses unsupported dtype {dtype!r}",
                           reason="unsupported_dtype", file=path.name, tensor=key, dtype=dtype,
                           supported=list(_DTYPE_SIZES.keys()))
            if not isinstance(shape, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape):
                raise _err("invalid_safetensors", f"{path.name}: tensor {key} has an invalid shape", reason="invalid_header", file=path.name, tensor=key)
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in offsets)
                    or offsets[0] > offsets[1] or offsets[1] > data_len):
                raise _err("invalid_safetensors", f"{path.name}: tensor {key} has out-of-bounds data offsets",
                           reason="invalid_header", file=path.name, tensor=key)
            numel = 1
            for dim in shape:
                numel *= int(dim)
            if offsets[1] - offsets[0] != numel * _DTYPE_SIZES[dtype]:
                raise _err("invalid_safetensors", f"{path.name}: tensor {key} byte size disagrees with dtype/shape",
                           reason="invalid_header", file=path.name, tensor=key)
            intervals.append((int(offsets[0]), int(offsets[1]), key))
            tensors[key] = {"dtype": dtype, "shape": [int(x) for x in shape], "numel": int(numel),
                            "offsets": [int(offsets[0]), int(offsets[1])], "bytes": int(offsets[1] - offsets[0])}
        intervals.sort()
        prev = 0
        for a, b, key in intervals:
            if a < prev:
                raise _err("invalid_safetensors", f"{path.name}: tensor {key} overlaps another tensor's data",
                           reason="invalid_header", file=path.name, tensor=key)
            prev = b
        max_end = max((b for _, b, _ in intervals), default=0)
        if max_end != data_len:
            raise _err("invalid_safetensors", f"{path.name}: file is truncated or has trailing data",
                       reason="partial_file", file=path.name, expected_bytes=data_len, tensor_bytes=max_end)
        return tensors, raw, size

    def _validate_weights(self, path: Path, cfg_summary: Mapping[str, Any], limits: Mapping[str, int]
                          ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
        reasons: list[dict[str, Any]] = []
        plan: dict[str, Any] = {"shards": [], "tensors": {}, "format": None}
        expected = self._expected_shapes(cfg_summary)
        expected_params = sum(math.prod(int(x) for x in shape) for shape in expected.values())
        if expected_params > int(limits["max_params"]):
            _record_failure(reasons, "allocation_limit",
                            f"config requires {expected_params} parameters; limit is {limits['max_params']}",
                            expected_params=expected_params, max_params=int(limits["max_params"]))
        if expected_params * 4 > int(limits["max_alloc_bytes"]):
            _record_failure(reasons, "allocation_limit",
                            f"config requires at least {expected_params * 4} compute bytes; limit is {limits['max_alloc_bytes']}",
                            expected_compute_bytes=expected_params * 4, max_alloc_bytes=int(limits["max_alloc_bytes"]))
        index_path = path / "model.safetensors.index.json"
        single_path = path / "model.safetensors"
        shard_paths: list[Path] = []
        mapped: dict[str, str] | None = None
        index_meta: dict[str, Any] | None = None
        if index_path.exists() or index_path.is_symlink():
            try:
                raw_idx, index_meta = _file_meta(index_path, max_bytes=int(limits["max_index_bytes"]), label="model.safetensors.index.json")
                if index_meta["size"] > int(limits["max_index_bytes"]):
                    raise _err("oversized", "shard index is too large", status=413, reason="file_too_large")
                idx = _parse_safe_json(raw_idx.decode("utf-8"))
                if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict) or not idx["weight_map"]:
                    raise ValueError("weight_map")
                wm = idx["weight_map"]
                mapped = {}
                for tensor, shard in wm.items():
                    if not isinstance(tensor, str) or not tensor:
                        raise ValueError("tensor name")
                    if not isinstance(shard, str) or not _SHARD_RE.match(shard) or ".." in shard or "/" in shard or "\\" in shard:
                        raise _err("unsafe_path", f"shard name {shard!r} is not a safe local filename",
                                   reason="unsafe_path", shard=shard)
                    mapped[tensor] = shard
                index_meta["format"] = "safetensors-sharded"
                index_meta["shards"] = sorted(set(mapped.values()))
                index_meta["sha256"] = index_meta["sha256"]
                shard_paths = sorted(set(mapped.values()))
                plan["format"] = "safetensors-sharded"
            except RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
                return None, reasons, plan
            except Exception as exc:
                _record_failure(reasons, "invalid_shard_index", f"model.safetensors.index.json is invalid: {type(exc).__name__}")
                return None, reasons, plan
        elif single_path.exists() or single_path.is_symlink():
            shard_paths = ["model.safetensors"]
            plan["format"] = "safetensors"
        else:
            _record_failure(reasons, "missing_weights", "checkpoint has no model.safetensors or shard index",
                            expected=["model.safetensors", "model.safetensors.index.json"])
            return None, reasons, plan

        headers: dict[str, tuple[dict[str, Any], bytes, str, int]] = {}
        for shard_name in shard_paths:
            sp = path / shard_name
            try:
                if sp.is_symlink():
                    raise _err("unsafe_path", f"shard {shard_name} must not be a symlink", reason="unsafe_path", shard=shard_name)
                if not sp.is_file():
                    raise _err("missing_shard", f"indexed shard {shard_name} is missing", reason="missing_shard", shard=shard_name)
                st_size = int(sp.stat().st_size)
                if st_size > int(limits["max_shard_bytes"]):
                    raise _err("oversized", f"shard {shard_name} is {st_size} bytes; limit is {limits['max_shard_bytes']}",
                               status=413, reason="allocation_limit", shard=shard_name, bytes=st_size,
                               max_shard_bytes=int(limits["max_shard_bytes"]))
                tensors, header_raw, size = self._read_safetensors_header(sp, limits)
                headers[shard_name] = (tensors, header_raw, hashlib.sha256(header_raw).hexdigest(), size)
                plan["shards"].append({"name": shard_name, "bytes": size, "sha256_header": headers[shard_name][2]})
            except RegistryError as exc:
                reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            except Exception as exc:
                _record_failure(reasons, "invalid_safetensors", f"could not inspect {shard_name}: {type(exc).__name__}",
                                shard=shard_name)
        total_file_bytes = sum(int(plan_shard["bytes"]) for plan_shard in plan["shards"])
        if total_file_bytes > int(limits["max_total_bytes"]):
            _record_failure(reasons, "allocation_limit",
                            f"checkpoint shards total {total_file_bytes} bytes; limit is {limits['max_total_bytes']}",
                            total_bytes=total_file_bytes, max_total_bytes=int(limits["max_total_bytes"]))
        if reasons:
            return None, reasons, plan

        tensor_entries: dict[str, tuple[str, dict[str, Any]]] = {}
        if mapped is not None:
            expected_keys = set(expected.keys())
            mapped_keys = set(mapped.keys())
            missing = sorted(expected_keys - mapped_keys)
            extra = sorted(mapped_keys - expected_keys)
            if missing:
                _record_failure(reasons, "missing_weights", f"shard index is missing {len(missing)} required tensor(s)",
                                missing=missing[:8], missing_count=len(missing))
            if extra:
                if "lm_head.weight" in extra and bool(cfg_summary.get("tie_word_embeddings", True)):
                    _record_failure(reasons, "tied_head_conflict",
                                    "tie_word_embeddings=true but shard index includes lm_head.weight",
                                    tensor="lm_head.weight")
                    extra = [x for x in extra if x != "lm_head.weight"]
                if extra:
                    _record_failure(reasons, "unexpected_keys", f"shard index has {len(extra)} unexpected tensor(s)",
                                    keys=extra[:8], count=len(extra))
            # Every shard must contain exactly the tensors mapped to it.
            by_shard: dict[str, set[str]] = {}
            for name, shard in mapped.items():
                by_shard.setdefault(shard, set()).add(name)
            for shard_name, keys in by_shard.items():
                tensors = headers[shard_name][0]
                missing_here = sorted(keys - set(tensors.keys()))
                extra_here = sorted(set(tensors.keys()) - keys)
                if missing_here:
                    _record_failure(reasons, "missing_tensor",
                                    f"shard {shard_name} is missing mapped tensor(s)", shard=shard_name,
                                    tensors=missing_here[:8])
                if extra_here:
                    _record_failure(reasons, "unexpected_keys",
                                    f"shard {shard_name} contains unmapped tensor(s)", shard=shard_name,
                                    tensors=extra_here[:8])
            for name, shard in mapped.items():
                if shard in headers and name in headers[shard][0]:
                    tensor_entries[name] = (shard, headers[shard][0][name])
        else:
            shard_name = "model.safetensors"
            tensors = headers[shard_name][0]
            expected_keys = set(expected.keys())
            actual_keys = set(tensors.keys())
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            if bool(cfg_summary.get("tie_word_embeddings", True)) and "lm_head.weight" in actual_keys:
                _record_failure(reasons, "tied_head_conflict",
                                "tie_word_embeddings=true but checkpoint includes lm_head.weight",
                                tensor="lm_head.weight")
                extra = [x for x in extra if x != "lm_head.weight"]
            if missing:
                _record_failure(reasons, "missing_weights", f"checkpoint is missing {len(missing)} required tensor(s)",
                                missing=missing[:8], missing_count=len(missing))
            if extra:
                _record_failure(reasons, "unexpected_keys", f"checkpoint has {len(extra)} unexpected tensor(s)",
                                keys=extra[:8], count=len(extra))
            for name in expected_keys & actual_keys:
                tensor_entries[name] = (shard_name, tensors[name])

        params = 0
        storage_bytes = 0
        compute_bytes = 0
        dtypes: set[str] = set()
        for name, exp_shape in expected.items():
            if name not in tensor_entries:
                continue
            shard_name, entry = tensor_entries[name]
            shape = tuple(int(x) for x in entry["shape"])
            if shape != tuple(exp_shape):
                _record_failure(reasons, "shape_mismatch",
                                f"tensor {name} has shape {list(shape)} but config requires {list(exp_shape)}",
                                tensor=name, actual_shape=list(shape), expected_shape=list(exp_shape), shard=shard_name)
                continue
            dtype = str(entry["dtype"])
            dtypes.add(dtype)
            numel = int(entry["numel"])
            params += numel
            storage_bytes += numel * _DTYPE_SIZES[dtype]
            compute_bytes += numel * 4
            plan["tensors"][name] = {"shard": shard_name, "dtype": dtype, "shape": list(shape), "offsets": entry["offsets"]}
        if params > int(limits["max_params"]):
            _record_failure(reasons, "allocation_limit",
                            f"checkpoint has {params} parameters; limit is {limits['max_params']}",
                            params=params, max_params=int(limits["max_params"]))
        estimated_alloc = int(storage_bytes + compute_bytes)
        if estimated_alloc > int(limits["max_alloc_bytes"]):
            _record_failure(reasons, "allocation_limit",
                            f"estimated model allocation {estimated_alloc} bytes exceeds limit {limits['max_alloc_bytes']}",
                            estimated_allocation_bytes=estimated_alloc,
                            max_alloc_bytes=int(limits["max_alloc_bytes"]))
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
            "tied_embeddings": bool(cfg_summary.get("tie_word_embeddings", True)),
        }
        plan["index"] = index_meta
        plan["config_summary"] = dict(cfg_summary)
        return summary, reasons, plan

    def _capabilities(self, cfg_summary: Mapping[str, Any] | None = None,
                      tokenizer_summary: Mapping[str, Any] | None = None,
                      *, compatible: bool = True) -> dict[str, Any]:
        return _capabilities(cfg_summary, tokenizer_summary, compatible=compatible)

    def inspect(self, path: Path, *, limits: Mapping[str, Any] | None = None,
                model_id: str | None = None) -> dict[str, Any]:
        path = Path(path)
        lim = dict(limits_from_env())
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
            _record_failure(reasons, "unsafe_path", "model path must be a real local directory", reason="unsafe_path")
        cfg_path = path / "config.json"
        try:
            raw_cfg, cfg_meta = _file_meta(cfg_path, max_bytes=int(lim["max_config_bytes"]), label="config.json")
            digest.update(raw_cfg)
            cfg_summary, cfg_reasons = self._validate_config(raw_cfg, lim)
            reasons.extend(cfg_reasons)
        except RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            cfg_summary = None
        tok_path = path / "tokenizer.json"
        try:
            raw_tok, tok_meta = _file_meta(tok_path, max_bytes=int(lim["max_tokenizer_bytes"]), label="tokenizer.json")
            digest.update(raw_tok)
            tok_summary, tok_reasons = self._validate_tokenizer(raw_tok, cfg_summary, lim)
            reasons.extend(tok_reasons)
        except RegistryError as exc:
            reasons.append({"code": exc.code, "message": exc.message, "detail": dict(exc.details)})
            tok_summary = None
        # Weight inspection only makes sense when the core config shape fields exist.
        if cfg_summary is not None and all(k in cfg_summary for k in (
            "hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers",
            "intermediate_size", "vocab_size", "max_position_embeddings", "tie_word_embeddings",
        )):
            weights_summary, weight_reasons, plan = self._validate_weights(path, cfg_summary, lim)
            reasons.extend(weight_reasons)
        else:
            plan = {}
        # Deduplicate reasons while preserving order (e.g. same missing shard reported once).
        seen_reason: set[tuple[str, str]] = set()
        uniq_reasons = []
        for reason in reasons:
            key = (str(reason.get("code")), str(reason.get("message")))
            if key not in seen_reason:
                seen_reason.add(key)
                uniq_reasons.append(reason)
        if weights_summary is not None:
            for sh in plan.get("shards") or []:
                digest.update(str(sh.get("name")).encode("utf-8"))
                digest.update(str(sh.get("bytes")).encode("utf-8"))
                digest.update(str(sh.get("sha256_header")).encode("utf-8"))
        if plan.get("index"):
            digest.update(str(plan["index"].get("sha256") or "").encode("utf-8"))
        compatible = bool(cfg_summary is not None and tok_summary is not None and weights_summary is not None
                          and not uniq_reasons)
        caps = self._capabilities(cfg_summary, tok_summary, compatible=compatible)
        out = {
            "ok": True,
            "compatible": compatible,
            "loadable": compatible,
            "schema": REGISTRY_SCHEMA,
            "version": REGISTRY_VERSION,
            "id": name,
            "name": cfg_summary.get("name") if isinstance(cfg_summary, dict) and cfg_summary.get("name") else path.name,
            "family": getattr(self, "family", FAMILY),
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
            "labels": {
                "source": "local checkpoint metadata inspected before tensor/tokenizer allocation",
                "compatibility": "green only when config, tokenizer, shard(s), keys, shapes, dtypes, tie rules, special IDs, context and memory limits all validate",
                "values": "authoritative model logits and hooks are computed in Python after load; metadata shown here is derived from local files",
            },
        }
        if model_id is not None:
            out["id"] = model_id
        if isinstance(cfg_summary, dict) and isinstance(cfg_summary.get("variant"), dict):
            out["variant"] = copy.deepcopy(cfg_summary["variant"])
        out["_plan"] = plan  # private; stripped by LocalModelRegistry public wrapper
        return out

    @staticmethod
    def _public(info: Mapping[str, Any]) -> dict[str, Any]:
        return {k: copy.deepcopy(v) for k, v in info.items() if not str(k).startswith("_")}

    def load(self, path: Path, *, inspection: Mapping[str, Any] | None = None,
             cancel_event: Any = None) -> tuple[Any, Any, dict[str, Any]]:
        """Validate (again), then allocate a fresh Model/Tok pair atomically."""
        if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
            raise _err("cancelled", "model load was cancelled before it started", status=409, reason="swap_cancelled")
        path = Path(path)
        info = dict(inspection) if inspection is not None else self.inspect(path)
        if not info.get("compatible"):
            reasons = list(info.get("reasons") or [])
            first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint is incompatible"}
            raise _err("incompatible_model", f"cannot load {info.get('id') or path.name}: {first['message']}",
                       status=409, reason=str(first.get("code") or "incompatible_model"),
                       reasons=reasons, model_id=info.get("id"))
        plan = info.get("_plan") if isinstance(info.get("_plan"), dict) else {}
        if not plan.get("format"):
            # Inspection supplied by caller may not carry the private plan; re-inspect.
            info = self.inspect(path)
            if not info.get("compatible"):
                raise _err("incompatible_model", "checkpoint is not compatible", status=409,
                           reason="incompatible_model", reasons=info.get("reasons") or [])
            plan = info.get("_plan") or {}
        shard_names = list((info.get("weights") or {}).get("shards") or [])
        try:
            from safetensors.torch import load_file
        except Exception as exc:  # pragma: no cover - dependency present in lab env
            raise _err("load_failed", f"safetensors loader unavailable: {type(exc).__name__}", status=500,
                       reason="load_failed")
        tensors: dict[str, torch.Tensor] = {}
        try:
            for shard_name in shard_names:
                if cancel_event is not None and cancel_event.is_set():
                    raise _err("cancelled", "model load was cancelled while reading shards", status=409,
                               reason="swap_cancelled")
                sp = path / shard_name
                if sp.is_symlink() or not sp.is_file():
                    raise _err("missing_shard", f"shard {shard_name} disappeared before load", status=409,
                               reason="missing_shard", shard=shard_name)
                part = load_file(str(sp), device="cpu")
                for key, tensor in part.items():
                    if key in tensors:
                        raise _err("conflicting_shards", f"tensor {key} appears in multiple shards", status=409,
                                   reason="conflicting_shards", tensor=key)
                    tensors[key] = tensor
                del part
            expected = {str(k) for k in (plan.get("tensors") or {}).keys()}
            if not expected:
                expected = {str(k) for k in self._expected_shapes(info["config"]).keys()}
            if set(tensors.keys()) != expected:
                missing = sorted(expected - set(tensors.keys()))
                extra = sorted(set(tensors.keys()) - expected)
                raise _err("incompatible_model", "loaded shards do not match validated tensor set", status=409,
                           reason="conflicting_shards", missing=missing[:8], extra=extra[:8])
            for name, spec in (plan.get("tensors") or {}).items():
                t = tensors[name]
                if list(t.shape) != list(spec.get("shape") or []):
                    raise _err("incompatible_model", f"loaded tensor {name} shape drifted after validation", status=409,
                               reason="shape_mismatch", tensor=name)
            if cancel_event is not None and cancel_event.is_set():
                raise _err("cancelled", "model load was cancelled before construction", status=409,
                           reason="swap_cancelled")
            from .model import Model
            from .tokenizer import Tok
            model = Model(path, state_dict=tensors, model_info=self._public(info))
            tok = Tok(path)
            model.model_id = info.get("id")
            model.adapter_id = self.adapter_id
            model.model_fingerprint = info.get("fingerprint")
            if cancel_event is not None and cancel_event.is_set():
                raise _err("cancelled", "model load was cancelled before activation", status=409,
                           reason="swap_cancelled")
            return model, tok, self._public(info)
        except RegistryError:
            tensors.clear()
            raise
        except Exception as exc:
            tensors.clear()
            raise _err("load_failed", f"could not load local checkpoint: {type(exc).__name__}: {exc}",
                       status=409, reason="load_failed", model_id=info.get("id"))


class LocalModelRegistry:
    """Catalog of inspectable local checkpoints below configured roots."""

    offline = True

    def __init__(self, *, roots: list[str | Path] | None = None, default_model_dir: str | Path | None = None,
                 adapter: SmolLMAdapter | None = None):
        self._explicit_adapter = adapter
        self.adapter = adapter or SmolLMAdapter()
        self._gpt2_adapter = None
        self._cross_adapter = None
        self._state_adapter = None
        raw_roots: list[Path] = []
        if roots is not None:
            raw_roots.extend(Path(r) for r in roots)
        else:
            env_roots = os.environ.get("LAB_MODEL_ROOTS")
            if env_roots:
                raw_roots.extend(Path(x) for x in env_roots.split(os.pathsep) if x.strip())
            raw_roots.append(Path(__file__).resolve().parent.parent.parent / "models")
            if default_model_dir is not None:
                raw_roots.append(Path(default_model_dir).parent)
        if default_model_dir is not None:
            dm = Path(default_model_dir).parent
            if dm not in raw_roots:
                raw_roots.append(dm)
        self.roots: list[Path] = []
        seen: set[str] = set()
        for r in raw_roots:
            try:
                key = str(r.resolve())
            except Exception:
                key = str(r)
            if key not in seen:
                seen.add(key)
                self.roots.append(r)
        self.default_model_dir = Path(default_model_dir).resolve() if default_model_dir is not None else None
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}

    def _root_entries(self) -> list[tuple[Path, str, Path]]:
        """Return (root, model_id, directory) for safe immediate child dirs."""
        out: list[tuple[Path, str, Path]] = []
        used: set[str] = set()
        for root in self.roots:
            try:
                if root.is_symlink() or not root.is_dir():
                    continue
                root_r = root.resolve()
                children = sorted(root.iterdir(), key=lambda p: p.name)
            except Exception:
                continue
            for child in children:
                try:
                    if child.is_symlink() or not child.is_dir():
                        continue
                    name = child.name
                    if not _SAFE_ID_RE.match(name) or name in (".", ".."):
                        continue
                    child_r = child.resolve()
                    if child_r.parent != root_r:
                        continue
                    if not any((child_r / f).exists() or (child_r / f).is_symlink() for f in _SAFE_FILES):
                        continue
                    model_id = name
                    if model_id in used:
                        idx = 2
                        while f"{name}-{idx}" in used:
                            idx += 1
                        model_id = f"{name}-{idx}"
                    used.add(model_id)
                    out.append((root, model_id, child))
                except Exception:
                    continue
        return out

    def _entry(self, model_id: str) -> tuple[Path, Path] | None:
        if not isinstance(model_id, str) or not _SAFE_ID_RE.match(model_id) or ".." in model_id:
            return None
        for root, cid, child in self._root_entries():
            if cid == model_id:
                return root, child
        return None

    def _cache_key(self, path: Path) -> tuple[Any, ...]:
        items: list[Any] = []
        for name in _SAFE_FILES:
            p = path / name
            try:
                if p.is_symlink():
                    items.append((name, "symlink"))
                elif p.exists():
                    st = p.stat()
                    items.append((name, int(st.st_size), int(st.st_mtime_ns)))
                else:
                    items.append((name, None))
            except Exception:
                items.append((name, "error"))
        # shards referenced by index
        try:
            idx = path / "model.safetensors.index.json"
            if idx.is_file() and not idx.is_symlink():
                obj = _parse_safe_json(idx.read_text(encoding="utf-8"))
                for shard in sorted(set((obj.get("weight_map") or {}).values())):
                    if isinstance(shard, str) and _SHARD_RE.match(shard):
                        p = path / shard
                        if p.is_file() and not p.is_symlink():
                            st = p.stat()
                            items.append((shard, int(st.st_size), int(st.st_mtime_ns)))
        except Exception:
            pass
        return tuple(items)

    def _adapter_for_path(self, path: Path):
        """Select the local adapter from the validated config's model_type (never from filenames)."""
        if self._explicit_adapter is not None:
            return self._explicit_adapter
        try:
            p = Path(path) / "config.json"
            if p.is_file() and not p.is_symlink() and p.stat().st_size <= 1024 * 1024:
                cfg = _parse_safe_json(p.read_text(encoding="utf-8"))
                model_type = str(cfg.get("model_type") or "").strip().lower() if isinstance(cfg, dict) else ""
                if model_type == "gpt2":
                    if self._gpt2_adapter is None:
                        from .gpt2 import GPT2Adapter
                        self._gpt2_adapter = GPT2Adapter()
                    return self._gpt2_adapter
                if model_type in ("llama", "qwen2", "mistral"):
                    # Rotary profiles are dispatched explicitly by validated
                    # model_type; llama-like configs go through the explicit
                    # profile adapter as well so unknown semantics are rejected.
                    from .variants import RotaryVariantsAdapter
                    return RotaryVariantsAdapter(model_type)
                if model_type in ("glassbox_encoder", "glassbox_encoder_decoder"):
                    if self._cross_adapter is None:
                        from .cross import CrossAdapter
                        self._cross_adapter = CrossAdapter()
                    return self._cross_adapter
                if model_type in ("glassbox_ssm", "glassbox_hybrid"):
                    if self._state_adapter is None:
                        from .state import StateAdapter
                        self._state_adapter = StateAdapter()
                    return self._state_adapter
        except Exception:
            pass
        return self.adapter

    def inspect_path(self, path: str | Path, *, model_id: str | None = None,
                     limits: Mapping[str, Any] | None = None) -> dict[str, Any]:
        p = Path(path)
        adapter = self._adapter_for_path(p)
        info = adapter.inspect(p, limits=limits, model_id=model_id or p.name)
        # never expose absolute filesystem paths
        public = adapter._public(info)
        public["id"] = model_id or public.get("id") or p.name
        return public

    def inspect_id(self, model_id: str, *, limits: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        found = self._entry(model_id)
        if found is None:
            return None
        _root, child = found
        adapter = self._adapter_for_path(child)
        effective_limits = dict(limits) if limits is not None else limits_from_env()
        cache_key = self._cache_key(child) + (json.dumps(effective_limits, sort_keys=True), getattr(adapter, "adapter_id", ""))
        with self._lock:
            cached = self._cache.get(str(child))
            if cached is not None and cached[0] == cache_key:
                out = copy.deepcopy(cached[1])
                out["id"] = model_id
                return out
        info = adapter.inspect(child, limits=limits, model_id=model_id)
        public = adapter._public(info)
        with self._lock:
            self._cache[str(child)] = (cache_key, copy.deepcopy(public))
        return public

    def list_models(self, *, limits: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for root, model_id, child in self._root_entries():
            info = self.inspect_id(model_id, limits=limits)
            if info is None:
                continue
            info["active_candidate"] = bool(self.default_model_dir is not None and child.resolve() == self.default_model_dir)
            out.append(info)
        out.sort(key=lambda x: (not x.get("compatible", False), not x.get("active_candidate", False), str(x.get("name") or x.get("id"))))
        return out

    def id_for_path(self, path: str | Path) -> str | None:
        try:
            pr = Path(path).resolve()
        except Exception:
            return None
        for root, cid, child in self._root_entries():
            try:
                if child.resolve() == pr:
                    return cid
            except Exception:
                continue
        return None

    def load_by_id(self, model_id: str, *, cancel_event: Any = None,
                   limits: Mapping[str, Any] | None = None) -> tuple[Any, Any, dict[str, Any]]:
        if not isinstance(model_id, str) or not _SAFE_ID_RE.match(model_id) or ".." in model_id or "/" in model_id or "\\" in model_id:
            raise _err("invalid_request", "model id is not a safe local catalog id", status=400,
                       reason="invalid_model_id")
        found = self._entry(model_id)
        if found is None:
            raise _err("not_found", f"local model {model_id!r} is not in the configured model roots",
                       status=404, reason="unknown_model", model_id=model_id)
        _root, child = found
        if cancel_event is not None and cancel_event.is_set():
            raise _err("cancelled", "model load was cancelled", status=409, reason="swap_cancelled")
        adapter = self._adapter_for_path(child)
        info = adapter.inspect(child, limits=limits, model_id=model_id)
        if not info.get("compatible"):
            reasons = list(info.get("reasons") or [])
            first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint is incompatible"}
            raise _err("incompatible_model", f"cannot load {model_id}: {first['message']}", status=409,
                       reason=str(first.get("code") or "incompatible_model"), reasons=reasons, model_id=model_id)
        return adapter.load(child, inspection=info, cancel_event=cancel_event)

    def load_path(self, path: str | Path, *, model_id: str | None = None,
                  cancel_event: Any = None, limits: Mapping[str, Any] | None = None) -> tuple[Any, Any, dict[str, Any]]:
        p = Path(path)
        mid = model_id or self.id_for_path(p) or p.name
        adapter = self._adapter_for_path(p)
        info = adapter.inspect(p, limits=limits, model_id=mid)
        if not info.get("compatible"):
            reasons = list(info.get("reasons") or [])
            first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint is incompatible"}
            raise _err("incompatible_model", f"cannot load {mid}: {first['message']}", status=409,
                       reason=str(first.get("code") or "incompatible_model"), reasons=reasons, model_id=mid)
        return adapter.load(p, inspection=info, cancel_event=cancel_event)

    def default_id(self) -> str | None:
        if self.default_model_dir is None:
            return None
        for _root, cid, child in self._root_entries():
            try:
                if child.resolve() == self.default_model_dir:
                    return cid
            except Exception:
                continue
        return None
