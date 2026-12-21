"""Ticket 39 · compare two local models on the same input.

The comparison runner loads **one local model at a time** through the existing
registry / owner-private builder path, runs authoritative Python forward passes
and greedy generation, releases the model, then repeats for the second model.
No live workspace session, cache, weights, revision or active model is mutated.

All scores, hidden-representation summaries, token offsets and byte-prefix
alignment are computed here in Python/PyTorch.  The browser only renders these
results bound to the captured workspace/model revisions.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import cross as CROSSMOD
from . import history as H
from . import runner as R
from . import state as STATEMOD
from . import workspace as WSMOD

COMPARE_SCHEMA = "glassbox.v2.compare"
COMPARE_VERSION = 1
COMPARE_RUN_SCHEMA = "glassbox.v2.compare-run"
COMPARE_RUN_VERSION = 1

MAX_INPUT_TOKENS = 256
MAX_NEW_TOKENS = 32
MAX_MESSAGES = 64
MAX_INPUT_CHARS = 65536
DEFAULT_MEMORY_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_MAX_RECORDS = 64
DEFAULT_MAX_RECORD_BYTES = 8 * 1024 * 1024

_RUN_ID_RE = re.compile(r"^cmp-[0-9a-f]{12}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ALLOWED_METHODS = ("linear_cka", "cosine_pooled", "raw_difference", "none")
_ALLOWED_SYNC = ("semantic_boundary", "normalized_depth")

_OP_DESCRIPTIONS = {
    "token_embedding": "lookup each token id in the embedding table",
    "final_rmsnorm": "final RMSNorm before the output head",
    "final_layernorm": "final LayerNorm (gain + bias) before the output head",
    "output_head": "project normalized hidden state to vocabulary logits",
    "tied_output_head": "output head shares the embedding matrix",
    "untied_output_head": "separate output-head matrix",
    "rope_position_encoding": "rotary position encoding applied to q/k",
    "learned_absolute_position_table": "add a learned wpe[position] vector to each token embedding",
    "causal_self_attention": "causal self-attention mask (token sees itself and earlier tokens)",
    "bidirectional_self_attention": "bidirectional encoder self-attention (sees past and future)",
    "grouped_query_attention": "fewer KV heads than query heads (GQA/MQA sharing)",
    "multi_head_attention": "ordinary one KV head per query head",
    "sliding_window_attention": "local attention window on some layers",
    "fused_qkv_conv1d": "single fused Conv1D q|k|v projection",
    "projection_bias": "stored additive bias on q/k/v and/or MLP projections",
    "attention_bias": "stored additive bias on attention projections",
    "mlp_bias": "stored additive bias on MLP projections",
    "gate_proj": "gated MLP gate projection (SwiGLU-style)",
    "plain_gelu_mlp": "plain c_fc -> GELU -> c_proj MLP without a gate",
    "rmsnorm": "pre-RMSNorm, no bias",
    "layer_norm": "pre-LayerNorm with stored gain and bias",
    "residual_add": "add each block output back into the residual stream",
    "sparse_moe_routing": "top-k expert router with capacity/overflow policy",
    "expert_mlp": "routed expert MLP(s)",
    "shared_expert": "always-active shared expert branch",
    "ssm_input_projection": "learned input projection to channels + gate",
    "ssm_causal_conv1d": "causal depthwise convolution with learned conv buffer",
    "ssm_dt_softplus": "input-dependent time step Δ from softplus",
    "ssm_discretization": "A_bar = exp(Δ·A), B_bar = Δ·B zero-order-hold",
    "ssm_state_update": "selective recurrence s_t = A_bar·s_{t-1} + B_bar·c_t",
    "ssm_skip_gate": "skip D·c and SiLU gate on state output",
    "ssm_out_projection": "output projection back into hidden stream",
    "fixed_size_recurrent_memory": "per-SSM-layer fixed-size state + conv buffer, independent of sequence length",
    "growing_kv_cache": "per-attention-layer key/value cache grows with token count",
    "no_attention_layers_no_kv_cache": "pure SSM stack has no attention layers and no KV cache",
    "hybrid_attention_ssm_layers": "mix of causal attention and selective state-space layers",
    "cross_attention_rectangular": "target decoder Q attends source encoder K/V with rectangular [Tt, Ts] pattern",
    "cross_encoder_memory": "separate source encoder residual memory consumed by cross-attention",
    "cross_source_kv_cache": "separate source K/V cache for cross-attention",
    "shifted_targets": "decoder inputs and labels are shifted by one position",
    "separate_source_target_token_spaces": "independent source and target vocabularies / embeddings / heads",
    "causal_target_generation": "manual greedy target decoding conditioned on source memory",
    "no_causal_generation": "encoder-only bidirectional model; causal generation is unsupported",
    "position_axis_source": "source encoder positions reset at 0",
    "position_axis_target": "target decoder positions reset at 0",
}


class CompareError(Exception):
    """Structured compare validation / execution failure (no partial mutations)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> CompareError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return CompareError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return float(v) if math.isfinite(v) else None
    return v


def _jsonable(obj: Any) -> Any:
    """Convert tuples and non-finite floats into strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return str(obj)


def _json_digest(payload: Any) -> str:
    raw = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                     allow_nan=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _tensor_digest(t: torch.Tensor | None) -> str | None:
    if t is None:
        return None
    x = t.detach().to("cpu", torch.float32).contiguous()
    h = hashlib.sha256()
    h.update(json.dumps(list(x.shape)).encode("utf-8"))
    h.update(x.numpy().tobytes())
    return "sha256:" + h.hexdigest()[:24]


def default_memory_budget() -> int:
    raw = os.environ.get("LAB_COMPARE_MEMORY_BUDGET_BYTES")
    if raw is None or str(raw).strip() == "":
        return int(DEFAULT_MEMORY_BUDGET_BYTES)
    try:
        val = int(str(raw).strip())
    except Exception:
        return int(DEFAULT_MEMORY_BUDGET_BYTES)
    return max(1, val)


def _validate_model_id(raw: Any, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise _err("invalid_request", f"{field} is required and must be a local model id", field=field, value=raw)
    mid = raw.strip()
    if not _MODEL_ID_RE.match(mid) or ".." in mid or "/" in mid or "\\" in mid:
        raise _err("invalid_request", f"{field} is not a safe local model id", field=field, value=raw)
    return mid


def _safe_text_from_options(body: Mapping[str, Any]) -> tuple[str | None, list[dict[str, Any]] | None, str]:
    """Resolve raw text or chat messages from the request body/input block."""
    src: dict[str, Any] = dict(body)
    if isinstance(body.get("input"), Mapping):
        inp = body["input"]
        allowed_input = {"text", "raw", "prompt", "messages", "mode", "input_mode", "template_aware",
                         "target_text", "target", "exclude_template_bytes", "template_bytes_excluded"}
        unknown_in = sorted(str(k) for k in inp.keys() if str(k) not in allowed_input)
        if unknown_in:
            raise _err("invalid_request", f"unknown input field(s): {', '.join(unknown_in)}", field="input",
                       fields=unknown_in, allowed=sorted(allowed_input))
        for k, v in inp.items():
            if k not in src:
                src[k] = v
    raw_val = None
    for key in ("raw", "text", "prompt"):
        if key in src and src[key] is not None:
            raw_val = src[key]
            break
    if raw_val is not None and not isinstance(raw_val, str):
        raise _err("invalid_request", "raw/text/prompt input must be a string", field="text", value_type=type(raw_val).__name__)
    messages_raw = src.get("messages")
    messages: list[dict[str, Any]] | None = None
    if messages_raw is not None:
        if not isinstance(messages_raw, list) or not messages_raw:
            raise _err("invalid_request", "messages must be a non-empty list of {role, content} objects", field="messages")
        if len(messages_raw) > MAX_MESSAGES:
            raise _err("invalid_request", f"messages accepts at most {MAX_MESSAGES} entries", field="messages",
                       count=len(messages_raw))
        total_chars = 0
        messages = []
        for i, m in enumerate(messages_raw):
            if not isinstance(m, Mapping):
                raise _err("invalid_request", f"messages[{i}] must be an object", field="messages", index=i)
            role = m.get("role")
            content = m.get("content")
            if not isinstance(role, str) or not role.strip() or len(role) > 32 or _CTRL_RE.search(role):
                raise _err("invalid_request", f"messages[{i}].role must be a short non-empty string",
                           field="messages", index=i)
            if not isinstance(content, str):
                raise _err("invalid_request", f"messages[{i}].content must be a string", field="messages", index=i)
            total_chars += len(content)
            messages.append({"role": role.strip(), "content": content})
        if total_chars > MAX_INPUT_CHARS:
            raise _err("invalid_request", f"message content exceeds {MAX_INPUT_CHARS} characters", field="messages")
    mode_raw = src.get("input_mode", src.get("mode"))
    if mode_raw is not None:
        if not isinstance(mode_raw, str):
            raise _err("invalid_request", "mode/input_mode must be 'raw' or 'chat'", field="mode", value=mode_raw)
        mval = mode_raw.strip().lower()
        if mval in ("raw", "plain"):
            mode = "raw"
        elif mval in ("chat", "template", "template_aware", "template-aware"):
            mode = "chat"
        else:
            raise _err("invalid_request", "mode/input_mode must be 'raw' or 'chat'", field="mode", value=mode_raw)
    elif "template_aware" in src and src.get("template_aware") is not None:
        ta = src.get("template_aware")
        if not isinstance(ta, bool):
            raise _err("invalid_request", "template_aware must be a boolean", field="template_aware", value=ta)
        mode = "chat" if ta else "raw"
    elif messages is not None:
        mode = "chat"
    else:
        mode = "raw"
    if mode == "raw":
        if raw_val is None:
            if messages is not None:
                raw_val = "\n".join(m["content"] for m in messages)
            else:
                raise _err("invalid_request", "provide text/raw/prompt or messages", reason="missing_input")
        if len(raw_val) > MAX_INPUT_CHARS:
            raise _err("invalid_request", f"input text exceeds {MAX_INPUT_CHARS} characters", field="text")
        if raw_val == "":
            raise _err("invalid_request", "input text is empty", field="text", reason="empty_input")
        return raw_val, None, "raw"
    # chat / template-aware
    if messages is None:
        if raw_val is not None:
            if raw_val == "":
                raise _err("invalid_request", "input text is empty", field="text", reason="empty_input")
            messages = [{"role": "user", "content": raw_val}]
        else:
            raise _err("invalid_request", "chat/template-aware input requires messages", field="messages",
                       reason="missing_messages")
    if not any(m["content"] for m in messages):
        raise _err("invalid_request", "chat input contains no content", field="messages", reason="empty_input")
    return raw_val, messages, "chat"


def parse_compare_request(body: Any) -> dict[str, Any]:
    """Validate a compare/run request and normalize aliases into explicit options."""
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "compare request body must be a JSON object", reason="invalid_request")
    allowed = {
        "model_a", "model_b", "left_model", "right_model", "a", "b", "models", "name",
        "text", "raw", "prompt", "messages", "mode", "input_mode", "template_aware", "input",
        "target_text", "target",
        "exclude_template_bytes", "template_bytes_excluded", "template_bytes_in_denominator",
        "max_new_tokens", "generate_max_tokens", "max_tokens", "stop_strings",
        "synchronize_by", "sync_mode", "sync_by",
        "hidden_method", "representation_method", "compare_hidden",
        "memory_budget_bytes", "budget_bytes", "memory_budget",
        "depth_tolerance",
        "token_id_diff", "compare_token_ids", "include_token_id_differences", "token_id_difference",
        "expected_model_revision",
    }
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown compare request field(s): {', '.join(unknown)}",
                   fields=unknown, allowed=sorted(allowed))

    model_a_raw = body.get("model_a", body.get("left_model", body.get("a")))
    model_b_raw = body.get("model_b", body.get("right_model", body.get("b")))
    if isinstance(body.get("models"), list):
        arr = body["models"]
        if len(arr) != 2:
            raise _err("invalid_request", "models must contain exactly two model ids [model_a, model_b]",
                       field="models", count=len(arr))
        if model_a_raw is None:
            model_a_raw = arr[0]
        if model_b_raw is None:
            model_b_raw = arr[1]
    model_a = _validate_model_id(model_a_raw, "model_a")
    model_b = _validate_model_id(model_b_raw, "model_b")

    name_raw = body.get("name", "Model comparison")
    if name_raw is None:
        name_raw = "Model comparison"
    if not isinstance(name_raw, str) or not name_raw.strip() or len(name_raw) > 120 or _CTRL_RE.search(name_raw):
        raise _err("invalid_request", "name must be a short single-line string (<=120 chars)", field="name", value=name_raw)
    name = name_raw.strip()

    raw_text, messages, mode = _safe_text_from_options(body)
    target_text_raw = body.get("target_text", body.get("target"))
    if isinstance(body.get("input"), Mapping):
        if "target_text" in body["input"]:
            target_text_raw = body["input"]["target_text"]
        elif target_text_raw is None and "target" in body["input"]:
            target_text_raw = body["input"]["target"]
    if target_text_raw is not None:
        if not isinstance(target_text_raw, str):
            raise _err("invalid_request", "target_text/target must be a string",
                       field="target_text", value_type=type(target_text_raw).__name__)
        if len(target_text_raw) > MAX_INPUT_CHARS:
            raise _err("invalid_request", f"target_text exceeds {MAX_INPUT_CHARS} characters", field="target_text")
    target_text = target_text_raw

    exclude_template = False
    if "template_bytes_in_denominator" in body and body.get("template_bytes_in_denominator") is not None:
        tbd = body.get("template_bytes_in_denominator")
        if not isinstance(tbd, bool):
            raise _err("invalid_request", "template_bytes_in_denominator must be a boolean",
                       field="template_bytes_in_denominator", value=tbd)
        exclude_template = not tbd
    for key in ("exclude_template_bytes", "template_bytes_excluded"):
        if key in body and body.get(key) is not None:
            val = body.get(key)
            if not isinstance(val, bool):
                raise _err("invalid_request", f"{key} must be a boolean", field=key, value=val)
            exclude_template = bool(val)
    if isinstance(body.get("input"), Mapping) and "exclude_template_bytes" in body["input"]:
        val = body["input"]["exclude_template_bytes"]
        if not isinstance(val, bool):
            raise _err("invalid_request", "input.exclude_template_bytes must be a boolean",
                       field="input.exclude_template_bytes", value=val)
        exclude_template = bool(val)

    max_new_raw = body.get("max_new_tokens", body.get("generate_max_tokens", body.get("max_tokens", 8)))
    if not _is_int(max_new_raw) or not (0 <= int(max_new_raw) <= MAX_NEW_TOKENS):
        raise _err("invalid_request", f"max_new_tokens must be an integer in [0, {MAX_NEW_TOKENS}]",
                   field="max_new_tokens", value=max_new_raw)
    max_new_tokens = int(max_new_raw)

    stop_strings_raw = body.get("stop_strings", [])
    if isinstance(stop_strings_raw, str):
        stop_strings_raw = [x for x in stop_strings_raw.split("\n")]
    if not isinstance(stop_strings_raw, list) or len(stop_strings_raw) > 16 or not all(
            isinstance(x, str) and len(x) <= 128 for x in stop_strings_raw):
        raise _err("invalid_request", "stop_strings must be a list of at most 16 strings (<=128 chars each)",
                   field="stop_strings", value=stop_strings_raw)
    stop_strings = [x for x in stop_strings_raw if x != ""]

    sync_raw = body.get("synchronize_by", body.get("sync_mode", body.get("sync_by", "semantic_boundary")))
    if not isinstance(sync_raw, str):
        raise _err("invalid_request", "synchronize_by must be 'semantic_boundary' or 'normalized_depth'",
                   field="synchronize_by", value=sync_raw)
    sval = sync_raw.strip().lower()
    if sval in ("semantic", "semantic_boundary", "boundary", "source", "span"):
        sync_by = "semantic_boundary"
    elif sval in ("normalized_depth", "normalised_depth", "depth", "layer", "layers"):
        sync_by = "normalized_depth"
    else:
        raise _err("invalid_request", "synchronize_by must be 'semantic_boundary' or 'normalized_depth'",
                   field="synchronize_by", value=sync_raw,
                   supported=list(_ALLOWED_SYNC))

    hidden_raw = body.get("hidden_method", body.get("representation_method"))
    if "compare_hidden" in body and body.get("compare_hidden") is not None:
        ch = body.get("compare_hidden")
        if not isinstance(ch, bool):
            raise _err("invalid_request", "compare_hidden must be a boolean", field="compare_hidden", value=ch)
        if not ch and hidden_raw is None:
            hidden_raw = "none"
    if hidden_raw is None:
        hidden_raw = "linear_cka"
    if not isinstance(hidden_raw, str):
        raise _err("invalid_request", "hidden_method must be a string", field="hidden_method", value=hidden_raw)
    hval = hidden_raw.strip().lower().replace("-", "_")
    if hval in ("cka", "linear_cka"):
        hidden_method = "linear_cka"
    elif hval in ("cosine", "cosine_pooled", "cosine_similarity"):
        hidden_method = "cosine_pooled"
    elif hval in ("raw", "raw_difference", "subtract", "vector_difference"):
        hidden_method = "raw_difference"
    elif hval in ("none", "off", "disabled"):
        hidden_method = "none"
    else:
        raise _err("invalid_request", "hidden_method is not a supported declared comparison method",
                   field="hidden_method", value=hidden_raw, supported=list(_ALLOWED_METHODS))

    budget_raw = body.get("memory_budget_bytes", body.get("budget_bytes", body.get("memory_budget")))
    if budget_raw is None:
        memory_budget = default_memory_budget()
    else:
        if not _is_int(budget_raw) or int(budget_raw) < 1:
            raise _err("invalid_request", "memory_budget_bytes must be a positive integer",
                       field="memory_budget_bytes", value=budget_raw)
        memory_budget = int(budget_raw)

    tol_raw = body.get("depth_tolerance", 0.25)
    if isinstance(tol_raw, bool) or not isinstance(tol_raw, (int, float)) or not math.isfinite(float(tol_raw)) \
            or not (0.0 <= float(tol_raw) <= 1.0):
        raise _err("invalid_request", "depth_tolerance must be a finite number in [0, 1]",
                   field="depth_tolerance", value=tol_raw)
    depth_tolerance = float(tol_raw)

    token_id_diff_requested = False
    for key in ("token_id_diff", "compare_token_ids", "include_token_id_differences", "token_id_difference"):
        if key in body and body.get(key) is not None:
            val = body.get(key)
            if isinstance(val, bool):
                flag = bool(val)
            elif isinstance(val, str):
                flag = val.strip().lower() not in ("", "false", "0", "off", "none", "no")
            else:
                raise _err("invalid_request", f"{key} must be a boolean", field=key, value=val)
            token_id_diff_requested = token_id_diff_requested or flag

    expected_rev = body.get("expected_model_revision")
    if expected_rev is not None:
        if not _is_int(expected_rev) or int(expected_rev) < 0:
            raise _err("invalid_request", "expected_model_revision must be a non-negative integer or null",
                       field="expected_model_revision", value=expected_rev)
        expected_rev = int(expected_rev)

    return {
        "model_a": model_a,
        "model_b": model_b,
        "name": name,
        "mode": mode,
        "raw_text": raw_text,
        "messages": messages,
        "target_text": target_text,
        "exclude_template_bytes": exclude_template,
        "max_new_tokens": max_new_tokens,
        "stop_strings": stop_strings,
        "synchronize_by": sync_by,
        "hidden_method": hidden_method,
        "memory_budget_bytes": memory_budget,
        "depth_tolerance": depth_tolerance,
        "token_id_diff_requested": token_id_diff_requested,
        "expected_model_revision": expected_rev,
    }


# --------------------------------------------------------------- tokenizer tools
def _safe_decode(tok: Any, ids: Sequence[int]) -> str:
    try:
        return str(tok.decode([int(x) for x in ids]))
    except Exception:
        return "".join(_token_info(tok, int(x))["text"] for x in ids)


def _token_info(tok: Any, tid: int) -> dict[str, Any]:
    try:
        info = tok.info(int(tid))
        if isinstance(info, Mapping):
            return {"id": int(tid), "text": str(info.get("text", "")), "piece": str(info.get("piece", "")),
                    "special": bool(info.get("special", False))}
    except Exception:
        pass
    try:
        text = str(tok.text(int(tid)))
        piece = str(tok.piece(int(tid))) if hasattr(tok, "piece") else text
        special = piece in dict(getattr(tok, "special", {}) or {}) or text in dict(getattr(tok, "special", {}) or {})
        return {"id": int(tid), "text": text, "piece": piece, "special": bool(special)}
    except Exception:
        return {"id": int(tid), "text": str(tid), "piece": str(tid), "special": False}


def vocab_signature(tok: Any) -> str:
    """Exact vocabulary/encoding signature independent of chat template selection."""
    payload: dict[str, Any] = {
        "size": int(getattr(tok, "size", 0) or 0),
        "class": f"{type(tok).__module__}.{type(tok).__name__}",
    }
    vocab = getattr(tok, "vocab", None)
    if isinstance(vocab, Mapping):
        payload["vocab"] = [[str(k), int(v)] for k, v in sorted(vocab.items(), key=lambda kv: str(kv[0]))]
    else:
        payload["vocab_fallback"] = [_token_info(tok, i) for i in range(int(payload["size"]))]
    merges = getattr(tok, "merges", None)
    if isinstance(merges, (list, tuple)):
        payload["merges"] = [list(m) if isinstance(m, (list, tuple)) else list(m.split(" ")) for m in merges]
    special = getattr(tok, "special", None)
    if isinstance(special, Mapping):
        payload["special"] = [[str(k), int(v)] for k, v in sorted(special.items(), key=lambda kv: str(kv[0]))]
    model_cfg = getattr(tok, "model_config", None)
    if isinstance(model_cfg, Mapping):
        payload["model_config"] = {str(k): copy.deepcopy(v) for k, v in sorted(model_cfg.items())}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def tokenizer_metadata(tok: Any) -> dict[str, Any]:
    size = int(getattr(tok, "size", 0) or 0)
    merges = getattr(tok, "merges", None)
    n_merges = int(getattr(tok, "n_merges", len(merges) if isinstance(merges, (list, tuple)) else 0) or 0)
    special = dict(getattr(tok, "special", {}) or {})
    eos_id = getattr(tok, "eos_id", None)
    eos_text = None
    if eos_id is not None:
        try:
            eos_text = _token_info(tok, int(eos_id))["piece"]
        except Exception:
            eos_text = None
    tmpl = dict(getattr(tok, "template", {}) or {})
    kind = "byte_level_bpe_merges" if n_merges > 0 else "byte_level_bpe_zero_merges"
    return {
        "size": size,
        "vocab_size": size,
        "merges": n_merges,
        "tokenizer_kind": kind,
        "byte_level_bpe": True,
        "special_token_count": len(special),
        "special_tokens": {str(k): int(v) for k, v in sorted(special.items(), key=lambda kv: str(kv[0]))},
        "eos_id": int(eos_id) if eos_id is not None else None,
        "eos_text": eos_text,
        "template_kind": str(getattr(tok, "template_kind", "smollm_chat")),
        "template": tmpl,
        "vocab_signature": vocab_signature(tok),
        "tokenizer_fingerprint": H.tokenizer_fingerprint(tok),
        "labels": {
            "local_ids": "token IDs are vocabulary-local and are never subtracted across distinct vocabularies",
            "kind": "derived from local tokenizer.json (merges count selects merge-tokenizer vs byte-only tokenizer label)",
        },
    }


def _preflight_tokenizer_signature(info: Mapping[str, Any]) -> dict[str, Any]:
    tok = info.get("tokenizer") if isinstance(info.get("tokenizer"), Mapping) else {}
    return {
        "vocab_size": tok.get("effective_vocab_size"),
        "merges": tok.get("merges"),
        "special_tokens": tok.get("special_tokens"),
    }


# --------------------------------------------------------------- model / architecture metadata
def _estimate_bytes(info: Mapping[str, Any]) -> int:
    est = info.get("estimate") if isinstance(info.get("estimate"), Mapping) else {}
    for key in ("estimated_allocation_bytes", "compute_bytes", "storage_bytes"):
        val = est.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0:
            return int(val)
    params = (info.get("weights") or {}).get("params") or est.get("params") or 0
    return int(params) * 8 if isinstance(params, (int, float)) else 0


def _weight_fingerprint(model: Any, info: Mapping[str, Any]) -> str | None:
    prov = info.get("builder") or info.get("provenance")
    if isinstance(prov, Mapping) and isinstance(prov.get("weight_digest"), str) and prov.get("weight_digest"):
        return str(prov["weight_digest"])
    try:
        # Content fingerprint over the preserved original tensors (typically bf16/f16),
        # avoiding a full f32 copy hash on large local checkpoints.
        h = hashlib.sha256()
        cfg_raw = json.dumps(getattr(model, "cfg", {}) or {}, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, default=str).encode("utf-8")
        h.update(cfg_raw)
        src = getattr(model, "original", None)
        if not isinstance(src, Mapping) or not src:
            src = getattr(model, "W", None)
        if isinstance(src, Mapping) and src:
            for name in sorted(src.keys()):
                t = src[name]
                if not torch.is_tensor(t):
                    continue
                tc = t.detach().to("cpu").contiguous()
                h.update(str(name).encode("utf-8"))
                h.update(str(tuple(tc.shape)).encode("utf-8"))
                h.update(str(tc.dtype).encode("utf-8"))
                try:
                    raw = tc.reshape(-1).view(torch.uint8).numpy().tobytes()
                except Exception:
                    raw = tc.float().reshape(-1).numpy().tobytes()
                h.update(raw)
            return "sha256:" + h.hexdigest()[:24]
        return H.model_fingerprint(model)
    except Exception:
        try:
            return H.model_fingerprint(model)
        except Exception:
            fp = info.get("fingerprint")
            return str(fp) if isinstance(fp, str) else None


def _is_cross_model(model: Any, info: Mapping[str, Any]) -> bool:
    if isinstance(model, CROSSMOD.CrossModel):
        return True
    mt = str((info.get("config") or {}).get("model_type") or "")
    return mt in ("glassbox_encoder", "glassbox_encoder_decoder")


def _is_state_model(model: Any, info: Mapping[str, Any]) -> bool:
    if isinstance(model, STATEMOD.StateModel):
        return True
    mt = str((info.get("config") or {}).get("model_type") or "")
    return mt in ("glassbox_ssm", "glassbox_hybrid")


def _model_is_untrained(info: Mapping[str, Any]) -> bool:
    if bool(info.get("untrained")):
        return True
    for key in ("builder", "provenance"):
        sub = info.get(key)
        if isinstance(sub, Mapping) and bool(sub.get("untrained")):
            return True
    return False


def _context_limit(arch: Mapping[str, Any], info: Mapping[str, Any], *, cross_mode: bool = False) -> int | None:
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    if cross_mode:
        c = cfg.get("glassbox_cross") if isinstance(cfg.get("glassbox_cross"), Mapping) else {}
        for key in ("source_max_position_embeddings", "max_position_embeddings"):
            val = c.get(key) if key in c else cfg.get(key)
            if _is_int(val) and int(val) > 0:
                return int(val)
        val = arch.get("max_position_embeddings")
        return int(val) if _is_int(val) and int(val) > 0 else None
    for key in ("effective_context_limit", "max_position_embeddings"):
        val = arch.get(key)
        if _is_int(val) and int(val) > 0:
            return int(val)
    val = cfg.get("max_position_embeddings")
    return int(val) if _is_int(val) and int(val) > 0 else None


def _layer_ops_for_transformer(arch: Mapping[str, Any], info: Mapping[str, Any], layer_index: int,
                                *, kind: str) -> list[str]:
    ops: list[str] = []
    family = str(arch.get("family") or info.get("family") or "")
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    norm_kind = str(arch.get("norm_kind") or cfg.get("norm_type") or ("layernorm" if family == "gpt2" else "rmsnorm"))
    ops.append("layer_norm" if norm_kind == "layernorm" else "rmsnorm")
    if norm_kind == "layernorm":
        ops.append("residual_add")
    position_scheme = str(arch.get("position_scheme") or cfg.get("position_scheme") or "rope")
    if position_scheme == "learned_absolute_table":
        ops.extend(["fused_qkv_conv1d", "causal_self_attention", "attention_bias", "plain_gelu_mlp", "mlp_bias"])
    else:
        ops.append("causal_self_attention")
        if bool(arch.get("supports_rope", True)):
            ops.append("rope_position_encoding")
        if int(arch.get("n_kv_heads") or arch.get("n_heads") or 0) < int(arch.get("n_heads") or 0):
            ops.append("grouped_query_attention")
        else:
            ops.append("multi_head_attention")
        biases = arch.get("projection_biases") or cfg.get("projection_biases") or {}
        if isinstance(biases, Mapping) and any(bool(v) for v in biases.values()):
            ops.append("projection_bias")
            if family == "qwen2":
                ops.append("attention_bias")
        activation = str(arch.get("activation") or cfg.get("hidden_act") or "silu")
        if bool(arch.get("supports_gate", True)):
            ops.append("gate_proj")
            if activation == "silu":
                ops.append("swiglu_mlp")
            else:
                ops.append(f"gated_{activation}_mlp")
        else:
            ops.append("plain_gelu_mlp")
    windows = arch.get("layer_windows") or cfg.get("layer_windows") or []
    if isinstance(windows, (list, tuple)) and layer_index < len(windows) and windows[layer_index] is not None:
        ops.append("sliding_window_attention")
    if kind == "attention+moe":
        ops.extend(["sparse_moe_routing", "expert_mlp"])
        moe = arch.get("moe") if isinstance(arch.get("moe"), Mapping) else {}
        cfg_moe = cfg.get("glassbox_moe") if isinstance(cfg.get("glassbox_moe"), Mapping) else {}
        if bool(moe.get("shared_expert") or cfg_moe.get("shared_expert")):
            ops.append("shared_expert")
    ops.append("residual_add")
    return list(dict.fromkeys(ops))


def _build_layers(model: Any, tok: Any, arch: Mapping[str, Any], info: Mapping[str, Any]) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    is_cross = _is_cross_model(model, info)
    is_state = _is_state_model(model, info)
    if is_cross:
        cross_info = arch.get("cross") if isinstance(arch.get("cross"), Mapping) else {}
        enc_layers = int(arch.get("n_encoder_layers") or arch.get("n_layers") or 0)
        dec_layers = int(arch.get("n_decoder_layers") or 0)
        for i in range(enc_layers):
            ops = ["bidirectional_self_attention", "rmsnorm", "rope_position_encoding", "mlp", "residual_add"]
            biases = arch.get("projection_biases") or cfg.get("projection_biases") or {}
            if isinstance(biases, Mapping) and any(bool(v) for v in biases.values()):
                ops.append("projection_bias")
            if bool(arch.get("supports_gate", True)):
                ops.append("gate_proj")
            layers.append({
                "layer_id": f"encoder.{i}", "stream": "encoder", "local_index": i, "kind": "bidirectional_attention_mlp",
                "operations": ops,
                "detail": {"attention": "bidirectional", "positions": "source_positions [0..Ts-1]"},
            })
        for j in range(dec_layers):
            ops = ["causal_self_attention", "cross_attention_rectangular", "cross_encoder_memory",
                   "cross_source_kv_cache", "rmsnorm", "rope_position_encoding", "mlp", "residual_add"]
            if bool(arch.get("supports_gate", True)):
                ops.append("gate_proj")
            layers.append({
                "layer_id": f"decoder.{j}", "stream": "decoder", "local_index": j,
                "kind": "causal_self_cross_attention_mlp", "operations": ops,
                "detail": {"attention": "causal self + rectangular cross Q(target)->K/V(source)",
                           "positions": "target_positions [0..Tt-1]"},
            })
        if not layers:
            layers.append({
                "layer_id": "encoder.0", "stream": "encoder", "local_index": 0, "kind": "encoder",
                "operations": ["bidirectional_self_attention"], "detail": {"artificial": True,
                           "note": "architecture summary reported zero layers; placeholder only"},
            })
        return _assign_depths(layers)
    if is_state:
        state_info = arch.get("state") if isinstance(arch.get("state"), Mapping) else {}
        ssm_layers = set(int(x) for x in (state_info.get("ssm_layers") or getattr(model, "ssm_layers", []) or []))
        attn_layers = set(int(x) for x in (state_info.get("attention_layers") or getattr(model, "attention_layers", []) or []))
        n_layers = int(arch.get("n_layers") or getattr(model, "L", 0) or 0)
        for i in range(n_layers):
            if i in ssm_layers or (i not in attn_layers and not attn_layers and i in ssm_layers):
                ops = ["rmsnorm", "ssm_input_projection", "ssm_causal_conv1d", "ssm_dt_softplus",
                       "ssm_discretization", "ssm_state_update", "ssm_skip_gate", "ssm_out_projection", "residual_add"]
                layers.append({
                    "layer_id": f"layer.{i}", "stream": "model", "local_index": i, "kind": "selective_ssm",
                    "operations": ops,
                    "detail": {"state_dim": state_info.get("state_dim") or getattr(model, "state_dim", None),
                               "inner_size": state_info.get("inner_size") or getattr(model, "inner_size", None),
                               "conv_kernel": state_info.get("conv_kernel") or getattr(model, "conv_kernel", None),
                               "memory": "fixed recurrent state + conv buffer"},
                })
            else:
                ops = ["rmsnorm", "causal_self_attention", "rope_position_encoding"]
                if int(arch.get("n_kv_heads") or arch.get("n_heads") or 0) < int(arch.get("n_heads") or 0):
                    ops.append("grouped_query_attention")
                if bool(arch.get("supports_gate", True)):
                    ops.append("gate_proj")
                ops.extend(["mlp", "residual_add"])
                layers.append({
                    "layer_id": f"layer.{i}", "stream": "model", "local_index": i, "kind": "causal_attention_mlp",
                    "operations": ops,
                    "detail": {"attention": "causal self-attention", "kv_memory": "grows with tokens"},
                })
        if not layers:
            for i in range(int(getattr(model, "L", 0) or 0)):
                layers.append({"layer_id": f"layer.{i}", "stream": "model", "local_index": i,
                               "kind": "selective_ssm", "operations": ["ssm_state_update"],
                               "detail": {"note": "state architecture summary"}})
        return _assign_depths(layers)
    # standard transformer decoder (llama/qwen2/mistral/gpt2/moe)
    n_layers = int(arch.get("n_layers") or getattr(model, "L", 0) or 0)
    moe_cfg = cfg.get("glassbox_moe") if isinstance(cfg.get("glassbox_moe"), Mapping) else None
    moe_layers: set[int] = set()
    if isinstance(moe_cfg, Mapping) and moe_cfg.get("layers"):
        try:
            moe_layers = {int(x) for x in moe_cfg.get("layers") or []}
        except Exception:
            moe_layers = set()
    for i in range(n_layers):
        kind = "attention+moe" if i in moe_layers else "attention+mlp"
        layers.append({
            "layer_id": f"layer.{i}", "stream": "model", "local_index": i, "kind": kind,
            "operations": _layer_ops_for_transformer(arch, info, i, kind=kind),
            "detail": {"layer": i, "heads": arch.get("n_heads"), "kv_heads": arch.get("n_kv_heads")},
        })
    if not layers:
        layers.append({
            "layer_id": "layer.0", "stream": "model", "local_index": 0, "kind": "decoder",
            "operations": ["causal_self_attention"], "detail": {"note": "model architecture reported zero layers"},
        })
    return _assign_depths(layers)


def _assign_depths(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(layers)
    for i, layer in enumerate(layers):
        depth = 0.0 if n <= 1 else float(i) / float(n - 1)
        layer["global_index"] = i
        layer["depth"] = round(depth, 6)
        layer["depth_label"] = f"{depth:.3f}"
    return layers


def _global_operations(model: Any, arch: Mapping[str, Any], info: Mapping[str, Any],
                       layers: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    ops: dict[str, str] = {}
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    family = str(arch.get("family") or info.get("family") or "")
    norm_kind = str(arch.get("norm_kind") or cfg.get("norm_type") or ("layernorm" if family == "gpt2" else "rmsnorm"))
    ops["token_embedding"] = "gather embedding rows for input token IDs"
    ops["final_layernorm" if norm_kind == "layernorm" else "final_rmsnorm"] = "final normalization before unembedding"
    ops["output_head"] = "project normalized hidden states to vocabulary logits"
    ops["tied_output_head" if bool(arch.get("tied_embeddings", True)) else "untied_output_head"] = (
        "output head shares the embedding matrix" if bool(arch.get("tied_embeddings", True))
        else "separate output-head matrix"
    )
    position_scheme = str(arch.get("position_scheme") or cfg.get("position_scheme") or "rope")
    if position_scheme == "learned_absolute_table":
        ops["learned_absolute_position_table"] = _OP_DESCRIPTIONS["learned_absolute_position_table"]
    else:
        ops["rope_position_encoding"] = _OP_DESCRIPTIONS["rope_position_encoding"]
    if int(arch.get("n_kv_heads") or arch.get("n_heads") or 0) < int(arch.get("n_heads") or 0):
        ops["grouped_query_attention"] = _OP_DESCRIPTIONS["grouped_query_attention"]
    else:
        ops["multi_head_attention"] = _OP_DESCRIPTIONS["multi_head_attention"]
    windows = arch.get("layer_windows") or cfg.get("layer_windows") or []
    if isinstance(windows, (list, tuple)) and any(w is not None for w in windows):
        ops["sliding_window_attention"] = _OP_DESCRIPTIONS["sliding_window_attention"]
    activation = str(arch.get("activation") or cfg.get("hidden_act") or "silu")
    if bool(arch.get("supports_gate", True)):
        ops["gate_proj"] = _OP_DESCRIPTIONS["gate_proj"]
        ops["swiglu_mlp" if activation == "silu" else f"gated_{activation}_mlp"] = f"gated {activation} MLP"
    else:
        ops["plain_gelu_mlp"] = _OP_DESCRIPTIONS["plain_gelu_mlp"]
    if family == "gpt2":
        ops["fused_qkv_conv1d"] = _OP_DESCRIPTIONS["fused_qkv_conv1d"]
        ops["layer_norm"] = _OP_DESCRIPTIONS["layer_norm"]
    montage = arch.get("moe") if isinstance(arch.get("moe"), Mapping) else {}
    if bool(montage.get("enabled")):
        ops["sparse_moe_routing"] = _OP_DESCRIPTIONS["sparse_moe_routing"]
        ops["expert_mlp"] = _OP_DESCRIPTIONS["expert_mlp"]
    is_cross = _is_cross_model(model, info)
    cross_info = arch.get("cross") if isinstance(arch.get("cross"), Mapping) else {}
    if is_cross:
        arch_mode = str(cross_info.get("arch_mode") or getattr(model, "arch_mode", "encoder"))
        ops["bidirectional_self_attention"] = _OP_DESCRIPTIONS["bidirectional_self_attention"]
        ops["position_axis_source"] = _OP_DESCRIPTIONS["position_axis_source"]
        if arch_mode == "encoder_decoder":
            ops["causal_self_attention"] = _OP_DESCRIPTIONS["causal_self_attention"]
            ops["cross_attention_rectangular"] = _OP_DESCRIPTIONS["cross_attention_rectangular"]
            ops["cross_encoder_memory"] = _OP_DESCRIPTIONS["cross_encoder_memory"]
            ops["cross_source_kv_cache"] = _OP_DESCRIPTIONS["cross_source_kv_cache"]
            ops["shifted_targets"] = _OP_DESCRIPTIONS["shifted_targets"]
            ops["separate_source_target_token_spaces"] = _OP_DESCRIPTIONS["separate_source_target_token_spaces"]
            ops["causal_target_generation"] = _OP_DESCRIPTIONS["causal_target_generation"]
            ops["position_axis_target"] = _OP_DESCRIPTIONS["position_axis_target"]
            ops["growing_kv_cache"] = "target self-attention KV grows with target length; source/cross caches separate"
        else:
            ops["no_causal_generation"] = _OP_DESCRIPTIONS["no_causal_generation"]
            ops["output_head"] = "masked-token source output head (same source token space)"
    is_state = _is_state_model(model, info)
    state_info = arch.get("state") if isinstance(arch.get("state"), Mapping) else {}
    if is_state:
        arch_mode = str(state_info.get("arch_mode") or getattr(model, "arch_mode", "ssm"))
        for op in ("ssm_state_update", "ssm_discretization", "ssm_causal_conv1d", "fixed_size_recurrent_memory"):
            ops[op] = _OP_DESCRIPTIONS[op]
        attn_layers = list(state_info.get("attention_layers") or getattr(model, "attention_layers", []) or [])
        if attn_layers:
            ops["causal_self_attention"] = _OP_DESCRIPTIONS["causal_self_attention"]
            ops["growing_kv_cache"] = "attention layers keep a KV cache that grows with tokens (separate from recurrent state)"
            ops["hybrid_attention_ssm_layers"] = _OP_DESCRIPTIONS["hybrid_attention_ssm_layers"]
        else:
            ops["no_attention_layers_no_kv_cache"] = _OP_DESCRIPTIONS["no_attention_layers_no_kv_cache"]
        _ = arch_mode
    return ops


def _architecture_summary(model: Any, tok: Any, info: Mapping[str, Any], model_id: str,
                          weight_fp: str | None) -> dict[str, Any]:
    arch: dict[str, Any] = {}
    try:
        raw_arch = model.architecture()
        if isinstance(raw_arch, Mapping):
            arch = copy.deepcopy(dict(raw_arch))
    except Exception:
        arch = {"name": getattr(model, "name", model_id), "family": getattr(model, "family", None)}
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    family = str(arch.get("family") or info.get("family") or cfg.get("model_type") or "unknown")
    model_type = str(arch.get("model_type") or cfg.get("model_type") or family)
    is_cross = _is_cross_model(model, info)
    is_state = _is_state_model(model, info)
    arch_mode = getattr(model, "arch_mode", None)
    if not isinstance(arch_mode, str):
        arch_mode = "decoder"
    params_obj = arch.get("params") if isinstance(arch.get("params"), Mapping) else {}
    params_total = params_obj.get("total")
    if not _is_int(params_total):
        est = info.get("estimate") if isinstance(info.get("estimate"), Mapping) else {}
        params_total = est.get("params") or ((info.get("weights") or {}).get("params"))
    if not _is_int(params_total):
        try:
            params_total = model.param_count()
        except Exception:
            params_total = 0
    layers = _build_layers(model, tok, arch, info)
    global_ops = _global_operations(model, arch, info, layers)
    # collect distinct layer operations into the global op inventory too
    for layer in layers:
        for op in layer.get("operations") or []:
            global_ops.setdefault(str(op), _OP_DESCRIPTIONS.get(str(op), "per-layer operation"))
    tok_meta = tokenizer_metadata(tok)
    est = copy.deepcopy(dict(info.get("estimate") or {}))
    estimated_bytes = _estimate_bytes(info)
    kv_break = copy.deepcopy(arch.get("kv_breakdown") or {})
    if is_state:
        state_info = arch.get("state") if isinstance(arch.get("state"), Mapping) else {}
        mem_cmp = state_info.get("memory_comparison") if isinstance(state_info.get("memory_comparison"), Mapping) else {}
        recurrent_fixed = (mem_cmp.get("recurrent") or {}).get("bytes_total_fp32") if isinstance(mem_cmp.get("recurrent"), Mapping) else None
    else:
        state_info = {}
        mem_cmp = {}
        recurrent_fixed = None
    cross_info = arch.get("cross") if isinstance(arch.get("cross"), Mapping) else {}
    if not is_cross:
        cross_info = {}
    n_layers = len(layers)
    width = arch.get("d_model", cfg.get("hidden_size"))
    heads = arch.get("n_heads", cfg.get("num_attention_heads"))
    kv_heads = arch.get("n_kv_heads", cfg.get("num_key_value_heads"))
    vocab_size = arch.get("vocab", arch.get("vocab_size", cfg.get("vocab_size")))
    context_limit = _context_limit(arch, info, cross_mode=is_cross)
    untrained = _model_is_untrained(info)
    engine_caps: dict[str, Any] = {
        "model_kind": "cross" if is_cross else ("state" if is_state else ("gpt2" if family == "gpt2" else "transformer_decoder")),
        "arch_mode": arch_mode,
        "scoring_driver": "CrossModel.forward_encode" if is_cross else "Model/StateModel.forward(logits='all')",
        "generation_driver": ("CrossEngine.generate" if (is_cross and arch_mode == "encoder_decoder")
                              else ("unsupported_encoder_only" if is_cross else "greedy_python_forward_loop")),
        "supports_causal_generation": not (is_cross and arch_mode == "encoder"),
        "supports_teacher_forcing": True,
    }
    if is_cross:
        engine_caps.update({
            "reused_capabilities": ["37 CrossEngine.generate", "separate source/target token spaces",
                                    "bidirectional source encoder", "rectangular cross attention", "separate caches"],
            "cross": {
                "arch_mode": arch_mode,
                "source_attention": "bidirectional",
                "target_attention": "causal" if int(cross_info.get("dec_layers") or 0) > 0 else None,
                "supports_generation": arch_mode == "encoder_decoder",
                "supports_teacher_forcing": arch_mode == "encoder_decoder",
                "supports_cross_attention": int(cross_info.get("dec_layers") or 0) > 0,
                "separate_token_spaces": arch_mode == "encoder_decoder",
                "source_vocab_size": cross_info.get("source_vocab_size") or getattr(model, "Vs", None),
                "target_vocab_size": cross_info.get("target_vocab_size") or getattr(model, "Vt", None),
                "encoder_layers": cross_info.get("enc_layers"),
                "decoder_layers": cross_info.get("dec_layers"),
                "mask_token_id": cross_info.get("mask_token_id", getattr(model, "mask_token_id", None)),
                "shifted_targets": bool(cross_info.get("shifted_targets")),
                "position_axes": copy.deepcopy(cross_info.get("position_axes")),
                "caches": copy.deepcopy(cross_info.get("cache_kinds") or ["source_encoder_memory", "cross_source_kv", "target_self_kv"]),
            },
        })
    if is_state:
        attn_layers = list(state_info.get("attention_layers") or getattr(model, "attention_layers", []) or [])
        ssm_layers = list(state_info.get("ssm_layers") or getattr(model, "ssm_layers", []) or [])
        caps_raw = state_info.get("capabilities") if isinstance(state_info.get("capabilities"), Mapping) else {}
        engine_caps.update({
            "reused_capabilities": ["38 StateEngine capabilities", "fixed-size recurrent state + conv buffer",
                                    "distinct recurrent memory vs attention KV", "unavailable attention tools"],
            "state": {
                "arch_mode": arch_mode,
                "ssm_layers": ssm_layers,
                "attention_layers": attn_layers,
                "state_dim": state_info.get("state_dim"),
                "inner_size": state_info.get("inner_size"),
                "conv_kernel": state_info.get("conv_kernel"),
                "dt_min": state_info.get("dt_min"),
                "dt_max": state_info.get("dt_max"),
                "recurrent_memory_bytes_fp32": int(recurrent_fixed) if isinstance(recurrent_fixed, (int, float)) else None,
                "kv_bytes_per_token_fp32": int(arch.get("kv_bytes_per_token_fp32") or 0),
                "recurrent_independent_of_sequence_length": True,
                "distinct_from_kv": True,
                "unavailable_attention_tools": copy.deepcopy(state_info.get("unavailable_attention_tools")
                                                             or (caps_raw.get("attention") or {}).get("unavailable_tools") or []),
                "supports_generation": True,
            },
        })
    return {
        "id": model_id,
        "name": info.get("name") or getattr(model, "name", None) or model_id,
        "family": family,
        "model_type": model_type,
        "adapter_id": info.get("adapter_id") or getattr(model, "adapter_id", None),
        "profile": info.get("profile") or arch.get("profile") or getattr(model, "variant_profile", None),
        "arch_mode": arch_mode,
        "source": "workspace_builder" if (info.get("source") == "workspace_builder" or info.get("built")) else (info.get("source") or "local_registry"),
        "built": bool(info.get("built")),
        "untrained": untrained,
        "trained": not untrained,
        "training_status": "untrained" if untrained else "pretrained_or_unknown",
        "fingerprint": info.get("fingerprint"),
        "weight_fingerprint": weight_fp,
        "tokenizer_fingerprint": tok_meta["tokenizer_fingerprint"],
        "vocab_signature": tok_meta["vocab_signature"],
        "params": int(params_total or 0),
        "width": width,
        "layers": n_layers,
        "declared_layers": arch.get("n_layers"),
        "encoder_layers": arch.get("n_encoder_layers") if is_cross else None,
        "decoder_layers": arch.get("n_decoder_layers") if is_cross else None,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": arch.get("d_head"),
        "ff": arch.get("d_ff"),
        "vocab_size": vocab_size,
        "context_limit": context_limit,
        "position_scheme": arch.get("position_scheme") or cfg.get("position_scheme"),
        "norm_kind": arch.get("norm_kind"),
        "activation": arch.get("activation"),
        "supports_rope": arch.get("supports_rope"),
        "supports_gate": arch.get("supports_gate"),
        "tie_policy": arch.get("tie_policy"),
        "projection_biases": copy.deepcopy(arch.get("projection_biases")),
        "layer_windows": copy.deepcopy(arch.get("layer_windows")),
        "moe": copy.deepcopy(arch.get("moe")),
        "flops_per_token": arch.get("flops_per_token"),
        "kv_bytes_per_token_fp32": arch.get("kv_bytes_per_token_fp32"),
        "kv_breakdown": kv_break,
        "tokenizer": tok_meta,
        "memory": {
            "registry_estimate": est,
            "estimated_allocation_bytes": int(estimated_bytes),
            "storage_bytes": est.get("storage_bytes"),
            "compute_bytes": est.get("compute_bytes"),
            "params": int(params_total or 0),
            "derived_loaded_inference_bytes_estimate": int((params_total or 0) * 8),
            "kv_bytes_per_token_fp32": arch.get("kv_bytes_per_token_fp32"),
            "recurrent_memory_bytes_fp32": int(recurrent_fixed) if isinstance(recurrent_fixed, (int, float)) else None,
            "recurrent_memory_comparison": copy.deepcopy(mem_cmp) if mem_cmp else None,
            "labels": {
                "source": "registry inspection estimate before allocation; loaded-inference estimate is derived (8 bytes/parameter) and not a live RSS measurement",
                "memory_kind": "estimated allocation bytes; comparison runner loads models sequentially one at a time",
            },
        },
        "layers_detail": layers,
        "operations": [{"operation": k, "detail": v} for k, v in sorted(global_ops.items())],
        "operation_map": {k: v for k, v in sorted(global_ops.items())},
        "engine_capabilities": engine_caps,
        "labels": {
            "identity": "metadata derived from inspected local checkpoint + Python architecture()",
            "untrained": "built-from-scratch random weights; real math, not useful language" if untrained
                         else "local checkpoint; provenance beyond local metadata is not claimed",
            "token_ids": "token IDs are vocabulary-local; never subtract IDs across different vocabularies",
        },
    }


# --------------------------------------------------------------- scoring / generation
def _compose_spec(opts: Mapping[str, Any]) -> dict[str, Any]:
    if opts["mode"] == "chat":
        return {"mode": "chat", "messages": copy.deepcopy(opts["messages"]), "raw": "", "template": None}
    return {"mode": "raw", "messages": [], "raw": str(opts["raw_text"] or ""), "template": None}


def _eos_policy(model: Any, tok: Any, info: Mapping[str, Any]) -> list[int]:
    cfg = info.get("config") if isinstance(info.get("config"), Mapping) else {}
    raw_vals: list[Any] = []
    if "eos_id" in dir(tok):
        raw_vals.append(getattr(tok, "eos_id"))
    cfg_summary = getattr(model, "cfg_summary", None)
    if isinstance(cfg_summary, Mapping):
        raw_vals.append(cfg_summary.get("eos_token_id"))
    raw_vals.append(cfg.get("eos_token_id"))
    for key in ("eos_token_ids",):
        v = cfg.get(key)
        if isinstance(v, list):
            raw_vals.extend(v)
        elif v is not None:
            raw_vals.append(v)
    size = int(getattr(tok, "size", 0) or 0)
    out: list[int] = []
    for v in raw_vals:
        if isinstance(v, list):
            items = v
        else:
            items = [v]
        for item in items:
            if _is_int(item) and 0 <= int(item) < (size or 1):
                if int(item) not in out:
                    out.append(int(item))
    if not out and size > 0:
        out.append(0)
    return sorted(out)


def _model_forward(model: Any, ids_t: torch.Tensor, pos_t: torch.Tensor, *, logits: str) -> Any:
    """Call the shared Model.forward surface; tolerate legacy adapter signatures."""
    try:
        return model.forward(ids_t, pos_t, logits=logits)
    except TypeError as exc:
        # GPT2Model overrides _forward_sequence without the newer MoE-only kwarg.
        if "moe_capture" not in str(exc) or not hasattr(model, "_forward_sequence"):
            raise
        gen = model._forward_sequence(ids_t, pos_t, logits=logits, step_addresses=False)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
        finally:
            gen.close()


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _char_byte_prefix(text: str) -> list[int]:
    out = [0]
    total = 0
    for ch in text:
        total += len(ch.encode("utf-8"))
        out.append(total)
    return out


def _merge_char_intervals(intervals: Sequence[Sequence[int]]) -> list[list[int]]:
    vals = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    out: list[list[int]] = []
    for a, b in vals:
        if not out or a > out[-1][1]:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def _complement_intervals(intervals: Sequence[Sequence[int]], total: int) -> list[list[int]]:
    merged = _merge_char_intervals(intervals)
    out: list[list[int]] = []
    cur = 0
    for a, b in merged:
        if a > cur:
            out.append([cur, min(a, total)])
        cur = max(cur, b)
    if cur < total:
        out.append([cur, total])
    return [[a, b] for a, b in out if b > a]


def _subtract_intervals(base: Sequence[Sequence[int]], remove: Sequence[Sequence[int]]) -> list[list[int]]:
    base_m = _merge_char_intervals(base)
    rem_m = _merge_char_intervals(remove)
    out: list[list[int]] = []
    for a, b in base_m:
        cur = a
        for ra, rb in rem_m:
            if rb <= cur:
                continue
            if ra >= b:
                break
            if ra > cur:
                out.append([cur, min(ra, b)])
            cur = max(cur, rb)
            if cur >= b:
                break
        if cur < b:
            out.append([cur, b])
    return [[x, y] for x, y in out if y > x]


def _intervals_bytes(intervals: Sequence[Sequence[int]], prefix: Sequence[int]) -> int:
    return sum(int(prefix[int(b)]) - int(prefix[int(a)]) for a, b in intervals)


def _byte_intervals(intervals: Sequence[Sequence[int]], prefix: Sequence[int]) -> list[list[int]]:
    merged = _merge_char_intervals(intervals)
    return [[int(prefix[int(a)]), int(prefix[int(b)])] for a, b in merged]


def _span_preview(text: str, a: int, b: int, limit: int = 160) -> tuple[str, bool]:
    val = text[a:b]
    if len(val) <= limit:
        return val, False
    return val[:limit] + "…", True


def _token_mixed_template_content(tok_meta: Mapping[str, Any]) -> bool:
    segs = tok_meta.get("segments") or []
    has_t = any(bool(s.get("template")) for s in segs if isinstance(s, Mapping))
    has_c = any(not bool(s.get("template")) for s in segs if isinstance(s, Mapping))
    reasons = set(tok_meta.get("ambiguous_reasons") or [])
    return bool((has_t and has_c) or "crosses_template_boundary" in reasons)


def _token_rendered_span(tok_meta: Mapping[str, Any], text_len: int) -> tuple[int, int] | None:
    raw = tok_meta.get("rendered_span")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raw = tok_meta.get("offsets")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    try:
        a, b = int(raw[0]), int(raw[1])
    except Exception:
        return None
    if a < 0 or b < a or b > text_len:
        return None
    return (a, b)


def _span_spans_entries(intervals: Sequence[Sequence[int]], text: str, prefix: Sequence[int], *,
                        reason: str, extra: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b in intervals:
        prev, trunc = _span_preview(text, int(a), int(b))
        entry = {
            "rendered_span": [int(a), int(b)],
            "text": prev,
            "text_truncated": bool(trunc),
            "utf8_bytes": int(prefix[int(b)] - prefix[int(a)]),
            "reason": reason,
        }
        if extra:
            entry.update(copy.deepcopy(dict(extra)))
        out.append(entry)
    return out


def _teacher_forced_bundle(tok: Any, enc: Mapping[str, Any], rendered_text: str,
                           segments: Sequence[Mapping[str, Any]], logits: torch.Tensor | None,
                           *, scoring_mode: str, predictive_likelihood: bool, scoring_domain: str,
                           objective_kind: str, force_unavailable_reason: str | None = None) -> dict[str, Any]:
    """Compute teacher-forced/first-token scores with actual scored UTF-8 byte coverage.

    Denominators are the union of UTF-8 byte intervals covered by scored target
    tokens in the scoring text.  Unscored spans (for example causal token 0) are
    reported explicitly; overlapping byte-fallback/emoji token spans are merged
    once.  Content-only scoring requires unambiguous template/content boundaries
    and maps scored content tokens to canonical source spans/bytes; mixed boundary
    tokens make content/template splits unavailable instead of misleading.
    """
    ids = [int(x) for x in enc["ids"]]
    T = len(ids)
    tokens = list(enc.get("tokens") or [])
    prefix = _char_byte_prefix(rendered_text)
    text_len = len(rendered_text)
    rendered_bytes = int(prefix[-1]) if prefix else 0
    seg_template: list[Mapping[str, Any]] = [s for s in segments if s.get("template")]
    seg_content: list[Mapping[str, Any]] = [s for s in segments if not s.get("template")]

    def _seg_char_intervals(segs: Sequence[Mapping[str, Any]]) -> list[list[int]]:
        vals: list[tuple[int, int]] = []
        for seg in segs:
            try:
                a, b = int(seg.get("start")), int(seg.get("end"))
            except Exception:
                continue
            if 0 <= a < b <= text_len:
                vals.append((a, b))
        return _merge_char_intervals(vals)

    template_char = _seg_char_intervals(seg_template)
    content_char = _seg_char_intervals(seg_content)
    if template_char or content_char:
        template_only_bytes = _intervals_bytes(template_char, prefix)
        content_bytes = _intervals_bytes(content_char, prefix)
    else:
        template_only_bytes = sum(len(str(seg.get("text", "")).encode("utf-8")) for seg in seg_template)
        content_bytes = sum(len(str(seg.get("text", "")).encode("utf-8")) for seg in seg_content)
    if not segments:
        content_char = [[0, text_len]] if text_len > 0 else []
        content_bytes = rendered_bytes

    pairs: list[tuple[int, int]] = []
    if scoring_mode in ("causal_next_token", "encoder_decoder_shifted_target"):
        pairs = [(j - 1, j) for j in range(1, T)]
    elif scoring_mode == "bidirectional_unmasked_reconstruction":
        pairs = [(j, j) for j in range(T)]
    else:
        pairs = []
    loss_by_target: dict[int, float | None] = {}
    per_position: list[dict[str, Any]] = []
    score_failure_reason: str | None = None
    if force_unavailable_reason is None and pairs:
        if logits is None:
            score_failure_reason = "missing_scoring_logits"
        elif 0 <= max(p[0] for p in pairs) < int(logits.shape[0]):
            row_indices = [p[0] for p in pairs]
            logits_rows = logits[row_indices].detach().float()
            log_probs = torch.log_softmax(logits_rows, dim=-1)
            target_ids = [ids[p[1]] for p in pairs]
            nll_t = -log_probs.gather(-1, torch.tensor(target_ids, dtype=torch.long)[:, None]).squeeze(-1)
            probs = torch.softmax(logits_rows, dim=-1)
            topk = min(3, int(logits_rows.shape[-1]))
            if topk > 0:
                top_vals, top_ids = torch.topk(probs, topk, dim=-1)
            else:
                top_vals = torch.empty((len(pairs), 0))
                top_ids = torch.empty((len(pairs), 0), dtype=torch.long)
            for idx, ((logit_i, target_i), loss_val) in enumerate(zip(pairs, nll_t.detach().tolist())):
                tok_meta = tokens[target_i]
                is_template = bool(tok_meta.get("template"))
                loss_f = float(loss_val) if math.isfinite(float(loss_val)) else None
                loss_by_target[target_i] = loss_f
                targets_info = []
                for p_val, p_id in zip(top_vals[idx].detach().tolist(), top_ids[idx].detach().tolist()):
                    ti = _token_info(tok, int(p_id))
                    targets_info.append({"id": int(p_id), "text": ti["text"], "piece": ti["piece"], "p": float(p_val)})
                ti_target = _token_info(tok, int(ids[target_i]))
                per_position.append({
                    "position": int(target_i),
                    "logit_position": int(logit_i),
                    "source_token_index": int(target_i),
                    "input_index": int(target_i - 1) if scoring_mode in ("causal_next_token", "encoder_decoder_shifted_target") else int(target_i),
                    "target_id": int(ids[target_i]),
                    "target_text": ti_target["text"],
                    "target_piece": ti_target["piece"],
                    "loss": loss_f,
                    "source": tok_meta.get("source"),
                    "source_text": tok_meta.get("source_text"),
                    "source_span": copy.deepcopy(tok_meta.get("source_span")),
                    "rendered_span": copy.deepcopy(tok_meta.get("rendered_span") or tok_meta.get("offsets")),
                    "template": is_template,
                    "selected_content": not is_template,
                    "top": targets_info,
                    "predicted": targets_info[0] if targets_info else None,
                })
        else:
            score_failure_reason = "logits_rows_mismatch"

    mixed_indices = [i for i, t in enumerate(tokens) if _token_mixed_template_content(t)]
    pair_target_indices = [p[1] for p in pairs]
    ln2 = math.log(2.0)

    def _unavailable_metric(kind: str, reason: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = {
            "objective_metric": kind,
            "available": False,
            "reason": reason,
            "nats": None,
            "bits": None,
            "token_count": 0,
            "mean_nats_per_token": None,
            "denominator_bytes": 0,
            "bits_per_byte": None,
            "scored_utf8_bytes": None,
            "unscored_rendered_utf8_bytes": rendered_bytes,
            "unscored_content_utf8_bytes": None,
            "unscored_spans": [],
            "unscored_content_spans": [],
            "excluded_template_spans": [],
            "coverage": None,
            "denominator_basis": f"unavailable: {reason}",
            "scope": "unavailable",
            "scoring_mode": scoring_mode,
            "objective_kind": objective_kind,
            "predictive_likelihood": bool(predictive_likelihood),
            "scoring_domain": scoring_domain,
            "scoring_token_ids": [int(x) for x in ids],
        }
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def _metric(kind: str) -> dict[str, Any]:
        if force_unavailable_reason is not None:
            return _unavailable_metric(kind, force_unavailable_reason)
        if score_failure_reason is not None:
            return _unavailable_metric(kind, score_failure_reason)
        if kind == "full_rendered":
            target_indices = list(pair_target_indices)
        elif kind == "content_only":
            target_indices = [i for i in pair_target_indices if not bool(tokens[i].get("template"))]
        else:
            target_indices = [i for i in pair_target_indices if bool(tokens[i].get("template"))]

        if kind in ("content_only", "template_only") and mixed_indices:
            return _unavailable_metric(
                kind, "ambiguous_mixed_template_content_boundary",
                {"mixed_template_content_token_indices": list(mixed_indices)},
            )

        # Validate scored token offsets.  Zero-width scored tokens cannot define
        # byte coverage; an unscored explicit BOS token (token 0) is harmless.
        spans_by_index: dict[int, tuple[int, int]] = {}
        bad_offsets: list[int] = []
        for i in target_indices:
            span = _token_rendered_span(tokens[i], text_len)
            if span is None or span[0] == span[1]:
                bad_offsets.append(int(i))
            else:
                spans_by_index[i] = span
        if bad_offsets:
            return _unavailable_metric(
                kind, "ambiguous_target_token_offsets",
                {"ambiguous_target_token_indices": bad_offsets},
            )
        nonfinite = [i for i in target_indices if loss_by_target.get(i) is None]
        if nonfinite:
            return _unavailable_metric(
                kind, "non_finite_loss",
                {"nonfinite_target_token_indices": nonfinite},
            )
        if kind == "content_only":
            # Ambiguous source/template mappings cannot be assigned to content bytes.
            for i in target_indices:
                tk = tokens[i]
                if bool(tk.get("template")):
                    return _unavailable_metric(kind, "ambiguous_content_source_spans",
                                               {"ambiguous_token_index": int(i)})
                reasons = set(tk.get("ambiguous_reasons") or [])
                if reasons & {"ambiguous_source_span", "overlaps_multiple_segments", "crosses_template_boundary", "template_source_ambiguous"}:
                    return _unavailable_metric(kind, "ambiguous_content_source_spans",
                                               {"ambiguous_token_index": int(i),
                                                "ambiguous_reasons": sorted(reasons)})

        scored_char = _merge_char_intervals([spans_by_index[i] for i in target_indices])
        scored_byte_intervals = _byte_intervals(scored_char, prefix)
        scored_bytes = _intervals_bytes(scored_char, prefix)
        unscored_rendered_char = _complement_intervals(scored_char, text_len)
        unscored_rendered_bytes = max(0, rendered_bytes - scored_bytes)
        unscored_rendered_entries = _span_spans_entries(
            unscored_rendered_char, rendered_text, prefix,
            reason="not_a_scored_target_token" if kind == "full_rendered" else "excluded_from_denominator",
        )

        source_coverage: list[dict[str, Any]] | None = None
        source_coverage_signature: str | None = None
        source_scored_bytes: int | None = None
        unscored_content_spans: list[dict[str, Any]] = []
        excluded_template_spans: list[dict[str, Any]] = []
        unscored_content_bytes: int | None = None
        if kind == "content_only":
            # Map content tokens back to canonical source segment spans; overlapping
            # byte-fallback/emoji token spans are unioned per source segment.
            source_seg_map: dict[tuple[str, Any], str] = {}
            for seg in seg_content:
                key = (str(seg.get("source")), seg.get("message_index"))
                source_seg_map[key] = str(seg.get("text", ""))
            cov_by_key: dict[tuple[str, Any], list[tuple[int, int]]] = {}
            src_bad: list[int] = []
            for i in target_indices:
                tk = tokens[i]
                key = (str(tk.get("source")), tk.get("message_index"))
                if key not in source_seg_map:
                    src_bad.append(int(i))
                    continue
                src_text = source_seg_map[key]
                sspan = tk.get("source_span")
                if not isinstance(sspan, (list, tuple)) or len(sspan) < 2:
                    src_bad.append(int(i))
                    continue
                try:
                    sa, sb = int(sspan[0]), int(sspan[1])
                except Exception:
                    src_bad.append(int(i))
                    continue
                if sa < 0 or sb <= sa or sb > len(src_text):
                    src_bad.append(int(i))
                    continue
                cov_by_key.setdefault(key, []).append((sa, sb))
            if src_bad:
                return _unavailable_metric(kind, "ambiguous_content_source_spans",
                                           {"ambiguous_target_token_indices": src_bad})
            source_coverage = []
            total_src_bytes = 0
            for key in sorted(cov_by_key.keys(), key=lambda kv: (str(kv[0]), str(kv[1]))):
                src_text = source_seg_map[key]
                merged_src = _merge_char_intervals(cov_by_key[key])
                src_prefix = _char_byte_prefix(src_text)
                src_bytes = _intervals_bytes(merged_src, src_prefix)
                total_src_bytes += src_bytes
                source_coverage.append({
                    "source": key[0],
                    "message_index": key[1],
                    "char_intervals": merged_src,
                    "utf8_bytes": int(src_bytes),
                    "source_utf8_bytes": int(src_prefix[-1]) if src_prefix else 0,
                    "text_sha256": _sha256_text(src_text),
                })
            source_scored_bytes = int(total_src_bytes)
            source_coverage_signature = _json_digest(source_coverage)
            if source_scored_bytes != scored_bytes:
                return _unavailable_metric(
                    kind, "rendered_source_byte_coverage_mismatch",
                    {"rendered_scored_utf8_bytes": int(scored_bytes),
                     "source_scored_utf8_bytes": int(source_scored_bytes)},
                )
            unscored_content_char = _subtract_intervals(content_char, scored_char)
            unscored_content_bytes = _intervals_bytes(unscored_content_char, prefix)
            if scored_bytes + int(unscored_content_bytes) != content_bytes:
                return _unavailable_metric(
                    kind, "content_byte_coverage_accounting_mismatch",
                    {"scored_content_utf8_bytes": int(scored_bytes),
                     "unscored_content_utf8_bytes": int(unscored_content_bytes),
                     "content_utf8_bytes": int(content_bytes)},
                )
            unscored_content_spans = _span_spans_entries(
                unscored_content_char, rendered_text, prefix, reason="unscored_content_bytes",
            )
            for seg in seg_template:
                try:
                    a, b = int(seg.get("start")), int(seg.get("end"))
                except Exception:
                    continue
                if 0 <= a < b <= text_len:
                    prev, trunc = _span_preview(rendered_text, a, b)
                    excluded_template_spans.append({
                        "rendered_span": [a, b], "text": prev, "text_truncated": bool(trunc),
                        "utf8_bytes": int(prefix[b] - prefix[a]),
                        "kind": seg.get("kind"), "role": seg.get("role"),
                        "source": seg.get("source"), "message_index": seg.get("message_index"),
                        "reason": "template_only_excluded",
                    })

        coverage: dict[str, Any] = {
            "objective_metric": kind,
            "scoring_domain": scoring_domain,
            "target_token_indices": [int(i) for i in target_indices],
            "target_token_count": len(target_indices),
            "rendered_text_sha256": _sha256_text(rendered_text),
            "rendered_utf8_bytes": int(rendered_bytes),
            "scored_rendered_char_intervals": scored_char,
            "scored_rendered_byte_intervals": scored_byte_intervals,
            "scored_utf8_bytes": int(scored_bytes),
            "unscored_rendered_char_intervals": unscored_rendered_char,
            "unscored_rendered_utf8_bytes": int(unscored_rendered_bytes),
            "unscored_rendered_spans": unscored_rendered_entries,
            "source_coverage": source_coverage,
            "source_scored_utf8_bytes": source_scored_bytes,
            "source_coverage_signature": source_coverage_signature,
            "coverage_method": "union of scored target token rendered character spans converted to exact UTF-8 byte intervals; overlapping byte-fallback/emoji token spans counted once",
        }
        coverage["rendered_scored_share"] = (
            float(scored_bytes) / float(rendered_bytes) if rendered_bytes > 0 else None
        )

        if not target_indices:
            nats = bits = mean = bpb = None
            available = False
            reason = "no_scored_targets"
            denominator_bytes = 0
            token_count = 0
        elif scored_bytes <= 0:
            nats = bits = mean = bpb = None
            available = False
            reason = "zero_scored_byte_denominator"
            denominator_bytes = 0
            token_count = len(target_indices)
        else:
            vals = [float(loss_by_target[i]) for i in target_indices]
            nats_f = float(sum(vals))
            bits_f = nats_f / ln2
            nats = _jnum(nats_f)
            bits = _jnum(bits_f)
            mean = _jnum(nats_f / len(vals))
            bpb = _jnum(bits_f / float(scored_bytes))
            available = True
            reason = None
            denominator_bytes = int(scored_bytes)
            token_count = len(vals)

        if kind == "full_rendered":
            unscored_spans = list(unscored_rendered_entries)
            unscored_content_out = None
            excluded_template_out: list[dict[str, Any]] = []
            unscored_content_bytes_out = None
        elif kind == "content_only":
            unscored_spans = unscored_content_spans + excluded_template_spans
            unscored_content_out = unscored_content_spans
            excluded_template_out = excluded_template_spans
            unscored_content_bytes_out = unscored_content_bytes
        else:
            unscored_spans = list(unscored_rendered_entries)
            unscored_content_out = None
            excluded_template_out = []
            unscored_content_bytes_out = None

        scored_tokens = [
            {"index": int(i), "id": int(ids[i]), "piece": _token_info(tok, int(ids[i]))["piece"]}
            for i in target_indices
        ]
        unscored_token_indices = [
            int(i) for i in range(T) if i in pair_target_indices and i not in set(target_indices)
        ]
        unscored_tokens = [
            {"index": int(i), "id": int(ids[i]), "piece": tokens[i].get("piece"),
             "rendered_span": copy.deepcopy(tokens[i].get("rendered_span") or tokens[i].get("offsets")),
             "source": tokens[i].get("source"), "template": bool(tokens[i].get("template")),
             "reason": "not_selected_for_objective"}
            for i in unscored_token_indices
        ]
        if kind in ("full_rendered", "content_only") and pairs and scoring_mode in ("causal_next_token", "encoder_decoder_shifted_target"):
            # Causal/shifted tokens before the first scored target are unscored by the objective.
            for i in range(0, min(T, pair_target_indices[0] if pair_target_indices else T)):
                if i not in set(pair_target_indices):
                    unscored_tokens.insert(0, {
                        "index": int(i), "id": int(ids[i]), "piece": tokens[i].get("piece"),
                        "rendered_span": copy.deepcopy(tokens[i].get("rendered_span") or tokens[i].get("offsets")),
                        "source": tokens[i].get("source"), "template": bool(tokens[i].get("template")),
                        "reason": "causal_unscored_prefix_token",
                    })
        return {
            "objective_metric": kind,
            "available": bool(available),
            "reason": reason,
            "nats": nats,
            "bits": bits,
            "token_count": int(token_count),
            "mean_nats_per_token": mean,
            "denominator_bytes": int(denominator_bytes),
            "scored_utf8_bytes": int(scored_bytes) if coverage else None,
            "bits_per_byte": bpb,
            "unscored_rendered_utf8_bytes": int(unscored_rendered_bytes),
            "unscored_content_utf8_bytes": unscored_content_bytes_out,
            "unscored_spans": unscored_spans,
            "unscored_content_spans": unscored_content_out or [],
            "excluded_template_spans": excluded_template_out,
            "scored_target_tokens": scored_tokens,
            "unscored_target_tokens": unscored_tokens,
            "template_only_utf8_bytes": int(template_only_bytes),
            "content_utf8_bytes": int(content_bytes),
            "rendered_utf8_bytes": int(rendered_bytes),
            "coverage": coverage,
            "denominator_basis": (
                "UTF-8 bytes actually covered by scored target tokens (union of rendered token spans; template-only and unscored spans excluded)"
                if kind == "content_only" else
                "UTF-8 bytes actually covered by scored target tokens (union of rendered token spans; unscored spans such as causal token 0 excluded)"
            ),
            "scope": (
                "predicted positions whose target token is non-template content and whose template/content boundary is unambiguous"
                if kind == "content_only" else
                ("all scored target positions" if kind == "full_rendered" else "scored target positions whose target token is template-only")
            ),
            "scoring_mode": scoring_mode,
            "objective_kind": objective_kind,
            "predictive_likelihood": bool(predictive_likelihood),
            "scoring_domain": scoring_domain,
            "scoring_token_ids": [int(x) for x in ids],
        }

    full = _metric("full_rendered")
    content = _metric("content_only")
    template = _metric("template_only")
    return {
        "per_position": per_position,
        "full_rendered": full,
        "content_only": content,
        "template_only": template,
        "byte_accounting": {
            "rendered_utf8_bytes": int(rendered_bytes),
            "template_only_utf8_bytes": int(template_only_bytes),
            "content_utf8_bytes": int(content_bytes),
            "accounting": "rendered_utf8_bytes = template_only_utf8_bytes + content_utf8_bytes (rendered segment lengths); each objective denominator uses only its actual scored target UTF-8 byte coverage and reports unscored spans",
            "coverage_method": "union of scored target token rendered character spans converted to exact UTF-8 byte intervals; overlapping/duplicate byte-fallback and emoji piece spans counted once; causal/shifted token 0 unscored unless explicitly covered by a scored target",
            "source": "UTF-8 encoding lengths of rendered segments and scored target token intervals computed in Python",
            "mixed_template_content_boundary_token_indices": list(mixed_indices),
        },
        "scoring_mode": scoring_mode,
        "objective_kind": objective_kind,
        "predictive_likelihood": bool(predictive_likelihood),
        "scoring_domain": scoring_domain,
        "scoring_token_ids": [int(x) for x in ids],
        "force_unavailable_reason": force_unavailable_reason,
        "formula": (
            "causal next-token teacher forcing: sum_{t>=1} -ln softmax(logits[t-1])[x_t]; "
            "denominator = union of UTF-8 bytes covered by scored target tokens (unscored spans excluded); bits_per_byte = (nats / ln 2) / scored_utf8_bytes"
            if scoring_mode == "causal_next_token" else
            ("encoder-decoder shifted target teacher forcing: decoder_input_ids=target[:-1], labels=target[1:]; "
             "sum_{i>=0} -ln softmax(decoder_logits[i])[target[i+1]]; denominator = union of UTF-8 bytes covered by scored target tokens (unscored token 0 excluded); bits_per_byte = (nats / ln 2) / scored_utf8_bytes"
             if scoring_mode == "encoder_decoder_shifted_target" else
             ("bidirectional unmasked same-position reconstruction: sum_{t>=0} -ln softmax(encoder_logits[t])[x_t]; "
              "NOT predictive likelihood; score per scored UTF-8 byte reported descriptively; comparable BPB withheld"
              if scoring_mode == "bidirectional_unmasked_reconstruction" else
              "unavailable: encoder-decoder shifted target scoring requires supplied target text"))
        ),
        "ln2": ln2,
    }


def _select_score(bundle: Mapping[str, Any], *, exclude_template_bytes: bool) -> dict[str, Any]:
    full = bundle["full_rendered"]
    content = bundle["content_only"]
    acc = bundle["byte_accounting"]
    scoring_mode = str(bundle.get("scoring_mode") or "")
    objective_kind = str(bundle.get("objective_kind") or "")
    predictive = bool(bundle.get("predictive_likelihood"))
    scoring_domain = str(bundle.get("scoring_domain") or "")
    if exclude_template_bytes:
        selected = copy.deepcopy(content)
        mode = "content_only_excluding_template_bytes"
        basis = "UTF-8 bytes actually covered by scored content target tokens only (template-only bytes and unscored content spans excluded); rendered/source scored spans must match for cross-model comparability"
        excluded_template_bytes = int(acc["template_only_utf8_bytes"])
    else:
        selected = copy.deepcopy(full)
        mode = "full_rendered_including_template"
        basis = "UTF-8 bytes actually covered by scored target tokens only (unscored spans such as causal token 0 excluded; rendered scored spans must match for cross-model comparability)"
        excluded_template_bytes = 0
    selected_available = bool(selected.get("available"))
    scored_bytes = selected.get("scored_utf8_bytes")
    if not selected_available or scored_bytes is None:
        scored_bytes_out: int | None = 0 if selected.get("reason") == "no_scored_targets" else None
    else:
        scored_bytes_out = int(scored_bytes)
    denominator = {
        "mode": mode if selected_available or selected.get("reason") != "no_scored_targets" else mode,
        "available": bool(selected_available),
        "reason": selected.get("reason"),
        "bytes": int(scored_bytes_out) if scored_bytes_out is not None else 0,
        "scored_utf8_bytes": scored_bytes_out,
        "rendered_utf8_bytes": int(acc["rendered_utf8_bytes"]),
        "template_only_utf8_bytes": int(acc["template_only_utf8_bytes"]),
        "content_utf8_bytes": int(acc["content_utf8_bytes"]),
        "excluded_template_bytes": int(excluded_template_bytes),
        "unscored_rendered_utf8_bytes": selected.get("unscored_rendered_utf8_bytes"),
        "unscored_content_utf8_bytes": selected.get("unscored_content_utf8_bytes"),
        "excludes_template_only_bytes": bool(exclude_template_bytes),
        "includes_template_bytes": not bool(exclude_template_bytes),
        "basis": basis if selected_available else f"unavailable: {selected.get('reason')}",
        "scoring_mode": scoring_mode,
        "objective_kind": objective_kind,
        "predictive_likelihood": predictive,
        "scoring_domain": scoring_domain,
        "coverage_method": acc.get("coverage_method"),
    }
    if selected_available and scored_bytes_out is not None:
        denominator["accounting"] = (
            f"rendered {int(acc['rendered_utf8_bytes'])} B = template-only {int(acc['template_only_utf8_bytes'])} B + content {int(acc['content_utf8_bytes'])} B (segment lengths); "
            f"this denominator = {int(scored_bytes_out)} scored target bytes; unscored rendered bytes = {selected.get('unscored_rendered_utf8_bytes')}"
        )
    selected["available"] = bool(selected_available)
    selected["reason"] = selected.get("reason")
    selected["denominator"] = denominator
    selected["exclude_template_bytes"] = bool(exclude_template_bytes)
    selected["scoring_mode"] = scoring_mode
    selected["objective_kind"] = objective_kind
    selected["predictive_likelihood"] = predictive
    selected["scoring_domain"] = scoring_domain
    selected["scoring_token_ids"] = copy.deepcopy(bundle.get("scoring_token_ids") or [])
    selected["force_unavailable_reason"] = bundle.get("force_unavailable_reason")
    selected["formula"] = bundle["formula"]
    selected["score_label"] = (
        "unmasked_bidirectional_reconstruction_score_per_scored_byte_not_predictive_likelihood"
        if scoring_mode == "bidirectional_unmasked_reconstruction" else
        ("predictive_likelihood_bits_per_byte" if predictive and scoring_mode in ("causal_next_token", "encoder_decoder_shifted_target")
         else "unavailable")
    )
    selected["comparable_bits_per_byte_eligible"] = bool(
        selected_available and predictive and scoring_mode in ("causal_next_token", "encoder_decoder_shifted_target")
    )
    selected["full_rendered"] = copy.deepcopy(full)
    selected["content_only"] = copy.deepcopy(content)
    selected["template_only"] = copy.deepcopy(bundle["template_only"])
    selected["per_position"] = copy.deepcopy(bundle.get("per_position") or [])
    selected["byte_accounting"] = copy.deepcopy(acc)
    selected["unscored_spans"] = copy.deepcopy(selected.get("unscored_spans") or [])
    selected["scored_target_tokens"] = copy.deepcopy(selected.get("scored_target_tokens") or [])
    selected["unscored_target_tokens"] = copy.deepcopy(selected.get("unscored_target_tokens") or [])
    selected["coverage"] = copy.deepcopy(selected.get("coverage"))
    selected["labels"] = {
        "score": (
            "unmasked bidirectional same-position reconstruction score, NOT a predictive likelihood; comparable BPB is withheld"
            if scoring_mode == "bidirectional_unmasked_reconstruction" else
            ("authoritative Python/PyTorch encoder-decoder shifted-target teacher-forced cross-entropy conditioned on source memory"
             if scoring_mode == "encoder_decoder_shifted_target" else
             ("unavailable: " + str(selected.get("reason") or "no scoring") if not selected_available else
              "authoritative Python/PyTorch causal next-token teacher-forced cross-entropy"))
        ),
        "denominator": "actual scored UTF-8 byte coverage (union of scored target token spans); unscored spans reported explicitly; no double-counting of overlapping byte-fallback/emoji pieces",
        "derived": "bits, bits_per_byte, mean and comparisons are derived arithmetic from authoritative losses; zero scored targets yield BPB null, never zero",
        "comparability": "only matched scoring objective + matched scored spans/coverage + predictive likelihood can produce comparable bits-per-byte",
    }
    return selected


def _generate_causal(model: Any, tok: Any, info: Mapping[str, Any], arch_summary: Mapping[str, Any],
                     prompt_ids: Sequence[int], max_new: int, stop_strings: Sequence[str], context_limit: int | None,
                     eos_ids: Sequence[int]) -> dict[str, Any]:
    if max_new <= 0:
        return {"available": False, "reason": "disabled_by_request", "generated_ids": [], "text": "",
                "generated_tokens": [], "stop_reason": None}
    T = len(prompt_ids)
    effective_max = int(max_new)
    cap_reason = None
    if context_limit is not None:
        rem = int(context_limit) - T
        if rem <= 0:
            return {"available": False, "reason": "context_limit_exhausted", "generated_ids": [], "text": "",
                    "generated_tokens": [], "stop_reason": None, "context_limit": context_limit, "prompt_tokens": T}
        if rem < effective_max:
            effective_max = rem
            cap_reason = "context_limit"
    ids = [int(x) for x in prompt_ids]
    generated_ids: list[int] = []
    generated_tokens: list[dict[str, Any]] = []
    generated_text = ""
    stop_reason: str | None = None
    last_stop_check: dict[str, Any] | None = None
    eos_set = set(int(x) for x in eos_ids)
    with torch.no_grad():
        for step in range(effective_max):
            ids_t = torch.tensor([ids], dtype=torch.long)
            pos_t = torch.arange(len(ids), dtype=torch.long)
            out = _model_forward(model, ids_t, pos_t, logits="last")
            row = out.logits.reshape(-1).detach().float()
            probs = torch.softmax(row, dim=-1)
            tid = int(torch.argmax(row).item())
            p = float(probs[tid].item()) if row.numel() else None
            dec = R.decode_appended_token(tok, tid, generated_ids, generated_text)
            ti = _token_info(tok, tid)
            generated_ids.append(tid)
            generated_text = str(dec.get("decoded_text") or generated_text)
            generated_tokens.append({
                "step": step, "id": tid, "piece": ti["piece"], "text": ti["text"], "p": _jnum(p),
                "new_text": dec.get("new_text", ti["text"]),
                "decoded_so_far": generated_text,
                "decode_boundary_shift": bool(dec.get("decode_boundary_shift")),
                "ambiguous_bytes": bool(dec.get("ambiguous_bytes")),
            })
            ids.append(tid)
            matched_stop = next((s for s in stop_strings if s and s in generated_text), None)
            is_eos = tid in eos_set
            is_last = step + 1 >= effective_max
            if is_eos:
                stop_reason = "eos"
            elif matched_stop is not None:
                stop_reason = "stop_string"
            elif is_last:
                if cap_reason == "context_limit" and T + len(generated_ids) >= int(context_limit or 0):
                    stop_reason = "context_limit"
                else:
                    stop_reason = "length"
            last_stop_check = {
                "eos": is_eos, "eos_ids": sorted(eos_set), "ignore_eos": False,
                "stop_string": matched_stop, "stop_strings": list(stop_strings),
                "length": bool(len(generated_ids) >= effective_max),
                "max_tokens": int(effective_max), "requested_max_tokens": int(max_new),
                "context_limit": bool(context_limit is not None and T + len(generated_ids) >= int(context_limit)),
                "max_positions": context_limit, "position": T + len(generated_ids) - 1,
                "token_id": tid, "output_count": len(generated_ids),
                "output_text": generated_text, "value_kind": "metadata",
            }
            if stop_reason is not None:
                break
    return {
        "available": True,
        "reason": None,
        "driver": "greedy_python_forward_loop",
        "method": "greedy argmax next-token decoding on the model's own rendered prompt; deterministic (no sampling)",
        "generated_ids": generated_ids,
        "text": generated_text,
        "generated_tokens": generated_tokens,
        "stop_reason": stop_reason,
        "stop_check": last_stop_check,
        "requested_max_new_tokens": int(max_new),
        "effective_max_new_tokens": int(effective_max),
        "architecture_generation_limit": None,
        "context_limit": context_limit,
        "prompt_token_count": T,
        "cap_applied": bool(cap_reason),
        "stop_strings_supported": True,
        "labels": {
            "generation": "authoritative Python greedy argmax decoding; sampled randomness is not used",
            "stop": "stop reason evaluated by Python from EOS ids, stop strings, requested length and context limit",
        },
    }


def _generate_cross_encdec(model: Any, tok: Any, info: Mapping[str, Any], rendered_text: str,
                           max_new: int, stop_strings: Sequence[str], context_limit: int | None,
                           eos_ids: Sequence[int]) -> dict[str, Any]:
    if max_new <= 0:
        return {"available": False, "reason": "disabled_by_request", "generated_ids": [], "text": "",
                "generated_tokens": [], "stop_reason": None}
    effective_max = min(int(max_new), int(CROSSMOD.CROSS_MAX_GEN_TOKENS))
    engine = CROSSMOD.CrossEngine(model, tok)
    try:
        g = engine.generate({"source_text": rendered_text, "max_new_tokens": int(effective_max)})
    finally:
        try:
            engine.close()
        except Exception:
            pass
    generated_ids = [int(x) for x in (g.get("generated_ids") or [])]
    generated_text = ""
    generated_tokens: list[dict[str, Any]] = []
    for i, tid in enumerate(generated_ids):
        dec = R.decode_appended_token(tok, tid, generated_ids[:i], generated_text)
        ti = _token_info(tok, tid)
        generated_text = str(dec.get("decoded_text") or generated_text)
        generated_tokens.append({
            "step": i, "id": tid, "piece": ti["piece"], "text": ti["text"], "p": None,
            "new_text": dec.get("new_text", ti["text"]),
            "decoded_so_far": generated_text,
            "decode_boundary_shift": bool(dec.get("decode_boundary_shift")),
            "ambiguous_bytes": bool(dec.get("ambiguous_bytes")),
        })
    raw_reason = str(g.get("stop_reason") or "")
    reason_map = {"max_tokens": "length", "length": "length", "eos": "eos"}
    stop_reason = reason_map.get(raw_reason, raw_reason or ("length" if len(generated_ids) >= effective_max else None))
    if effective_max < int(max_new) and stop_reason == "length" and len(generated_ids) >= effective_max:
        # The cross engine cap is an architecture-only generation limit.
        stop_reason = "length"
    return {
        "available": True,
        "reason": None,
        "driver": "CrossEngine.generate",
        "method": "manual greedy argmax target decoding conditioned on source encoder memory via CrossEngine",
        "generated_ids": generated_ids,
        "text": generated_text,
        "generated_tokens": generated_tokens,
        "stop_reason": stop_reason,
        "stop_reason_raw": raw_reason,
        "stop_check": {
            "eos": stop_reason == "eos", "eos_ids": sorted(int(x) for x in eos_ids),
            "length": stop_reason == "length", "max_tokens": int(effective_max),
            "requested_max_tokens": int(max_new), "context_limit": context_limit,
            "position": len(generated_ids), "output_count": len(generated_ids),
            "output_text": generated_text, "value_kind": "metadata",
        },
        "requested_max_new_tokens": int(max_new),
        "effective_max_new_tokens": int(effective_max),
        "architecture_generation_limit": int(CROSSMOD.CROSS_MAX_GEN_TOKENS),
        "context_limit": context_limit,
        "prompt_token_count": len(tok.encode(rendered_text)),
        "cap_applied": bool(effective_max < int(max_new)),
        "stop_strings_supported": False,
        "unsupported_features": ["stop_strings"] if stop_strings else [],
        "labels": {
            "generation": "authoritative Python manual greedy decoding via CrossEngine.generate; stop_strings are unsupported by the cross engine and were not silently applied",
            "architecture_limit": f"encoder-decoder cross workbench caps generation at {CROSSMOD.CROSS_MAX_GEN_TOKENS} target tokens",
        },
    }


def _convert_loader_error(exc: BaseException, model_id: str) -> CompareError:
    if isinstance(exc, CompareError):
        return exc
    code = str(getattr(exc, "code", None) or "load_failed")
    message = str(getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}")
    status = int(getattr(exc, "status", 409) or 409)
    details = copy.deepcopy(dict(getattr(exc, "details", {}) or {}))
    details.setdefault("model_id", model_id)
    return CompareError(code, message, status=status, details=details)


def _execute_side(side: str, model_id: str, opts: Mapping[str, Any], loader: Any, order: int,
                  model_meta: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    t_start = time.perf_counter()
    model = None
    tok = None
    loaded_info: dict[str, Any] = {}
    gen_engine: Any = None
    try:
        load_start = time.perf_counter()
        try:
            result = loader(model_id)
            if not isinstance(result, tuple) or len(result) != 3:
                raise CompareError("load_failed", f"model loader returned an invalid result for {model_id}", status=500,
                                   details={"reason": "load_failed", "model_id": model_id})
            model, tok, loaded_info_raw = result
            loaded_info = dict(loaded_info_raw) if isinstance(loaded_info_raw, Mapping) else {}
        except CompareError:
            raise
        except Exception as exc:
            raise _convert_loader_error(exc, model_id)
        load_ms = (time.perf_counter() - load_start) * 1000.0
        if model is None or tok is None:
            raise CompareError("load_failed", f"loader returned no model/tokenizer for {model_id}", status=500,
                               details={"reason": "load_failed", "model_id": model_id})
        # Re-check the memory budget against the loaded inspection metadata.
        actual_estimate = _estimate_bytes(loaded_info)
        budget = int(opts["memory_budget_bytes"])
        if actual_estimate > budget:
            raise _err("allocation_limit",
                       f"model {model_id} estimated allocation {actual_estimate} bytes exceeds compare memory budget {budget}",
                       status=413, reason="memory_budget_exceeded", side=side, model_id=model_id,
                       estimated_allocation_bytes=int(actual_estimate), memory_budget_bytes=budget)

        weight_fp = _weight_fingerprint(model, loaded_info) or (model_meta.get("weight_fingerprint") if model_meta else None)
        arch_summary = _architecture_summary(model, tok, loaded_info, model_id, weight_fp)
        # Merge identity metadata from the inspection callback if loader omitted builder metadata.
        if model_meta and model_meta.get("untrained") and not arch_summary.get("untrained"):
            arch_summary["untrained"] = True
            arch_summary["trained"] = False
            arch_summary["training_status"] = "untrained"
            arch_summary["source"] = model_meta.get("source") or arch_summary.get("source")
        vocab_sig = arch_summary["vocab_signature"]
        is_cross = _is_cross_model(model, loaded_info)
        is_state = _is_state_model(model, loaded_info)
        cross_mode = str(getattr(model, "arch_mode", "")) if is_cross else ""
        target_text = opts.get("target_text")
        target_supplied = isinstance(target_text, str)
        scoring_unavailable_reason: str | None = None
        if is_cross and cross_mode == "encoder":
            scoring_mode = "bidirectional_unmasked_reconstruction"
            objective_kind = "unmasked_bidirectional_reconstruction"
            predictive_likelihood = False
            scoring_domain = "source_prompt"
        elif is_cross and cross_mode == "encoder_decoder":
            if target_supplied and str(target_text) != "":
                scoring_mode = "encoder_decoder_shifted_target"
                objective_kind = "encoder_decoder_shifted_target"
                predictive_likelihood = True
                scoring_domain = "target_sequence"
            else:
                scoring_mode = "encoder_decoder_unavailable_no_target"
                objective_kind = "unavailable"
                predictive_likelihood = False
                scoring_domain = "unavailable"
                scoring_unavailable_reason = (
                    "encoder_decoder_shifted_target_scoring_requires_nonempty_target_text"
                    if target_supplied else "encoder_decoder_shifted_target_scoring_unavailable_without_target_text"
                )
        else:
            scoring_mode = "causal_next_token"
            objective_kind = "causal_next_token"
            predictive_likelihood = True
            scoring_domain = "source_prompt"
        use_target_scoring = bool(is_cross and cross_mode == "encoder_decoder" and scoring_mode == "encoder_decoder_shifted_target")
        context_limit = arch_summary.get("context_limit")
        context_limit = int(context_limit) if _is_int(context_limit) and int(context_limit) > 0 else None

        prep_start = time.perf_counter()
        composed = _compose_spec(opts)
        try:
            rendered = R.render_prompt_spec(tok, composed)
            encoding = R.build_prompt_encoding(tok, rendered)
        except Exception as exc:
            raise _err("invalid_request", f"could not render/encode input for {model_id}: {type(exc).__name__}: {exc}",
                       status=400, reason="input_encoding_failed", side=side, model_id=model_id)
        rendered_text = str(rendered.get("rendered_text", ""))
        segments = copy.deepcopy(list(rendered.get("segments") or []))
        ids = [int(x) for x in encoding.get("ids") or []]
        T = len(ids)
        if T <= 0:
            raise _err("invalid_request", f"input encodes to zero tokens for model {model_id}",
                       status=400, reason="empty_input", side=side, model_id=model_id, mode=opts["mode"])
        if T > MAX_INPUT_TOKENS:
            raise _err("invalid_request",
                       f"input encodes to {T} tokens for model {model_id}; compare limit is {MAX_INPUT_TOKENS}",
                       status=400, reason="input_too_long", side=side, model_id=model_id,
                       token_count=T, max_tokens=MAX_INPUT_TOKENS)
        if context_limit is not None and T > context_limit:
            raise _err("invalid_request",
                       f"input encodes to {T} tokens for model {model_id}, exceeding its context limit {context_limit}",
                       status=400, reason="context_limit_exceeded", side=side, model_id=model_id,
                       token_count=T, context_limit=context_limit)
        tokens_public = copy.deepcopy(list(encoding.get("tokens") or []))
        source_units = copy.deepcopy(list(encoding.get("source_units") or []))
        rendered_public = {
            "text": rendered_text,
            "mode": rendered.get("mode", opts["mode"]),
            "segments": segments,
            "source_segments": copy.deepcopy(rendered.get("segments") or []),
            "template_spans": copy.deepcopy(rendered.get("template_spans") or []),
            "used_template": copy.deepcopy(rendered.get("used_template")),
            "template": copy.deepcopy(rendered.get("template")),
            "template_kind": getattr(tok, "template_kind", "smollm_chat"),
            "default_system_applied": bool(rendered.get("default_system_applied", False)),
            "template_mismatch": bool(rendered.get("template_mismatch", False)),
            "mapping_approximate": bool(rendered.get("mapping_approximate", False)),
            "encoder": encoding.get("encoder"),
            "ids": list(ids),
            "token_count": T,
            "tokens": tokens_public,
            "source_units": source_units,
            "ambiguous_token_indices": copy.deepcopy(list(encoding.get("ambiguous_tokens") or [])),
            "ambiguous_byte_token_indices": copy.deepcopy(list(encoding.get("ambiguous_byte_tokens") or [])),
            "ambiguous_template_token_indices": copy.deepcopy(list(encoding.get("ambiguous_template_tokens") or [])),
            "utf8_bytes": len(rendered_text.encode("utf-8")),
            "template_only_utf8_bytes": sum(len(str(s.get("text", "")).encode("utf-8")) for s in segments if s.get("template")),
            "role_boundaries": [
                {"kind": s.get("kind"), "template": bool(s.get("template")), "role": s.get("role"),
                 "source": s.get("source"), "message_index": s.get("message_index"),
                 "start": s.get("start"), "end": s.get("end"), "text": s.get("text"),
                 "utf8_bytes": len(str(s.get("text", "")).encode("utf-8"))}
                for s in segments
            ],
            "labels": {
                "source": "rendered with the model's own validated tokenizer template (chat mode) or raw text (raw mode)",
                "offsets": "character offsets into rendered text and mapped source spans from Python tokenizer offsets",
                "ids": "token IDs are vocabulary-local; ids are never subtracted across distinct vocabularies",
                "template_mismatch": "true if defensive chat segment render disagreed with authoritative render_chat output" if rendered.get("template_mismatch") else "false",
            },
        }
        target_encoding: dict[str, Any] | None = None
        target_score_text = ""
        target_score_segments: list[dict[str, Any]] = []
        target_ids: list[int] = []
        if use_target_scoring:
            try:
                target_rendered = R.render_prompt_spec(
                    tok, {"mode": "raw", "raw": str(target_text), "messages": [], "template": None})
                target_encoding = R.build_prompt_encoding(tok, target_rendered)
                target_ids = [int(x) for x in target_encoding.get("ids") or []]
                target_score_text = str(target_rendered.get("rendered_text", target_text))
                target_score_segments = copy.deepcopy(list(target_rendered.get("segments") or []))
            except Exception as exc:
                raise _err("invalid_request",
                           f"could not encode target_text for {model_id}: {type(exc).__name__}: {exc}",
                           status=400, reason="target_encoding_failed", side=side, model_id=model_id)
            if len(target_ids) > MAX_INPUT_TOKENS or len(target_ids) > int(CROSSMOD.CROSS_MAX_TARGET_TOKENS) + 1:
                raise _err("invalid_request",
                           f"target_text encodes to {len(target_ids)} tokens for model {model_id}; compare target limit is "
                           f"{min(MAX_INPUT_TOKENS, int(CROSSMOD.CROSS_MAX_TARGET_TOKENS) + 1)}",
                           status=400, reason="input_too_long", field="target_text", side=side, model_id=model_id,
                           token_count=len(target_ids), max_tokens=min(MAX_INPUT_TOKENS, int(CROSSMOD.CROSS_MAX_TARGET_TOKENS) + 1))
            if context_limit is not None and len(target_ids) > context_limit:
                raise _err("invalid_request",
                           f"target_text encodes to {len(target_ids)} tokens for model {model_id}, exceeding its context limit {context_limit}",
                           status=400, reason="context_limit_exceeded", field="target_text", side=side, model_id=model_id,
                           token_count=len(target_ids), context_limit=context_limit)
        prep_ms = (time.perf_counter() - prep_start) * 1000.0

        # Forward pass (authoritative Python/PyTorch) + hidden capture.
        fwd_start = time.perf_counter()
        score_encoding = encoding
        score_text = rendered_text
        score_segments = segments
        score_logits: torch.Tensor | None = None
        score_unavailable_reason = scoring_unavailable_reason
        if use_target_scoring and target_encoding is not None and len(target_ids) <= 1:
            score_encoding = target_encoding
            score_text = target_score_text
            score_segments = target_score_segments
            if len(target_ids) == 0:
                score_unavailable_reason = "target_text_encodes_to_zero_tokens"
        with torch.no_grad():
            if is_cross:
                enc_result = model.forward_encode(torch.tensor([ids], dtype=torch.long), collect=False)
                source_logits = enc_result.logits[0].detach().float()
                hidden_full = enc_result.hf[0].detach().float()
                dec_result = None
                if scoring_mode == "bidirectional_unmasked_reconstruction":
                    score_logits = source_logits
                    forward_backend = "CrossModel.forward_encode"
                elif use_target_scoring and len(target_ids) >= 2:
                    cross_kv = model.compute_cross_kv(enc_result.hf)
                    dec_result = model.forward_decode(
                        torch.tensor([target_ids[:-1]], dtype=torch.long), enc_result.hf, None,
                        cross_kv=cross_kv, collect=False,
                    )
                    score_logits = dec_result.logits[0].detach().float()
                    score_encoding = target_encoding or encoding
                    score_text = target_score_text
                    score_segments = target_score_segments
                    forward_backend = "CrossModel.forward_encode+forward_decode(shifted_target)"
                else:
                    score_logits = None
                    forward_backend = "CrossModel.forward_encode (scoring unavailable or target too short)"
            else:
                ids_t = torch.tensor([ids], dtype=torch.long)
                pos_t = torch.arange(T, dtype=torch.long)
                out = _model_forward(model, ids_t, pos_t, logits="all")
                logits_full = out.logits[0].detach().float()
                score_logits = logits_full
                hidden_full = out.hf[0].detach().float()
                forward_backend = "StateModel.forward(logits='all')" if is_state else "Model.forward(logits='all')"
        forward_ms = (time.perf_counter() - fwd_start) * 1000.0
        if hidden_full.ndim != 2 or (score_logits is not None and score_logits.ndim != 2):
            raise CompareError("comparison_failed", f"unexpected forward output shapes for {model_id}",
                               status=500, details={"reason": "unexpected_forward_shape",
                                                     "logits_shape": list(score_logits.shape) if score_logits is not None else None,
                                                     "hidden_shape": list(hidden_full.shape)})
        hidden_dim = int(hidden_full.shape[-1])
        hidden_digest = _tensor_digest(hidden_full)

        score_start = time.perf_counter()
        score_bundle = _teacher_forced_bundle(
            tok, score_encoding, score_text, score_segments, score_logits,
            scoring_mode=scoring_mode, predictive_likelihood=predictive_likelihood,
            scoring_domain=scoring_domain, objective_kind=objective_kind,
            force_unavailable_reason=score_unavailable_reason,
        )
        score_ms = (time.perf_counter() - score_start) * 1000.0
        teacher = _select_score(score_bundle, exclude_template_bytes=bool(opts["exclude_template_bytes"]))

        # Pool final hidden states per source unit while the tensor is still resident.
        pool_start = time.perf_counter()
        internal_units: list[dict[str, Any]] = []
        public_unit_norms: list[dict[str, Any]] = []
        for unit in source_units:
            idxs = [int(i) for i in (unit.get("token_indices") or []) if 0 <= int(i) < T]
            vec: torch.Tensor | None = None
            if idxs:
                vec = hidden_full[idxs].mean(dim=0).detach().to("cpu", torch.float32).contiguous()
            key = (str(unit.get("source")), unit.get("message_index"),
                   int((unit.get("source_span") or [0, 0])[0]), int((unit.get("source_span") or [0, 0])[1]),
                   str(unit.get("text", "")))
            internal_units.append({
                "key": key,
                "vector": vec,
                "source": unit.get("source"),
                "message_index": unit.get("message_index"),
                "source_span": copy.deepcopy(unit.get("source_span")),
                "rendered_span": copy.deepcopy(unit.get("rendered_span")),
                "text": unit.get("text"),
                "kind": unit.get("kind"),
                "token_indices": idxs,
            })
            public_unit_norms.append({
                "source": unit.get("source"), "source_span": copy.deepcopy(unit.get("source_span")),
                "text": unit.get("text"), "kind": unit.get("kind"),
                "token_indices": idxs, "available": vec is not None,
                "norm": _jnum(float(vec.norm().item())) if vec is not None else None,
            })
        pool_ms = (time.perf_counter() - pool_start) * 1000.0
        representation = {
            "stream": "encoder_final_norm_residual_stream" if is_cross else "decoder_final_norm_residual_stream",
            "layer": "encoder final_norm (source stack)" if is_cross else "final_norm (after all stack layers)",
            "dimension": hidden_dim,
            "token_count": T,
            "pooled_units": len(source_units),
            "available_pooled_units": sum(1 for u in public_unit_norms if u["available"]),
            "pooling": "mean final-norm hidden vector over token indices overlapping each source unit span",
            "hidden_digest": hidden_digest,
            "unit_norms": public_unit_norms,
            "labels": {
                "hidden": "authoritative Python final-norm hidden states; per-unit pooled vectors are derived means",
                "basis": "hidden states live in model-specific learned bases; only declared similarity or identical-checkpoint raw difference is allowed",
            },
        }

        # Derive memory metadata for this run.
        run_memory = copy.deepcopy(arch_summary["memory"])
        run_memory["budget_bytes"] = int(opts["memory_budget_bytes"])
        run_memory["within_budget"] = bool(run_memory["estimated_allocation_bytes"] <= int(opts["memory_budget_bytes"]))
        run_memory["sequential_order"] = int(order)
        run_memory["max_resident_models"] = 1
        run_memory["released_after_run"] = True

        # Stop policy metadata + greedy generation.
        eos_ids = _eos_policy(model, tok, loaded_info)
        eos_texts = [{"id": int(i), "text": _token_info(tok, int(i))["text"],
                      "piece": _token_info(tok, int(i))["piece"]} for i in eos_ids]
        stop_rules = {
            "eos_ids": list(eos_ids),
            "eos_texts": eos_texts,
            "eos_ids_vocabulary_local": True,
            "template_kind": rendered_public["template_kind"],
            "generation_prompt": bool((getattr(tok, "template", {}) or {}).get("generation_prompt")),
            "stop_strings": list(opts["stop_strings"]),
            "stop_strings_supported": not (is_cross and cross_mode == "encoder_decoder"),
            "requested_max_new_tokens": int(opts["max_new_tokens"]),
            "architecture_generation_limit": int(CROSSMOD.CROSS_MAX_GEN_TOKENS)
            if (is_cross and cross_mode == "encoder_decoder") else None,
            "context_limit": context_limit,
            "prompt_token_count": T,
            "generation_available": not (is_cross and cross_mode == "encoder") and int(opts["max_new_tokens"]) > 0,
            "generation_unavailable_reason": (
                "architecture_encoder_only" if (is_cross and cross_mode == "encoder")
                else ("disabled_by_request" if int(opts["max_new_tokens"]) <= 0 else None)
            ),
            "labels": {
                "stop": "per-model stop rules are tokenizer/architecture local; EOS ids are not subtracted across vocabularies",
            },
        }
        gen_start = time.perf_counter()
        if int(opts["max_new_tokens"]) <= 0:
            generation = {"available": False, "reason": "disabled_by_request", "generated_ids": [], "text": "",
                          "generated_tokens": [], "stop_reason": None, "stop_strings_supported": True}
        elif is_cross and cross_mode == "encoder":
            generation = {
                "available": False, "reason": "architecture_encoder_only",
                "detail": "encoder-only mode is bidirectional masked-token encoding and has no causal generation capability",
                "generated_ids": [], "text": "", "generated_tokens": [], "stop_reason": None,
                "stop_strings_supported": False, "unsupported_features": ["causal_generation", "stop_strings"] if opts["stop_strings"] else ["causal_generation"],
                "labels": {"architecture": "causal generation disabled for encoder-only model (CrossEngine capability)"},
            }
        elif is_cross and cross_mode == "encoder_decoder":
            generation = _generate_cross_encdec(model, tok, loaded_info, rendered_text,
                                                int(opts["max_new_tokens"]), opts["stop_strings"],
                                                context_limit, eos_ids)
        else:
            generation = _generate_causal(model, tok, loaded_info, arch_summary, ids,
                                          int(opts["max_new_tokens"]), opts["stop_strings"],
                                          context_limit, eos_ids)
        generation_ms = (time.perf_counter() - gen_start) * 1000.0
        if generation.get("available"):
            gen_ids = [int(x) for x in generation.get("generated_ids") or []]
            gen_text = str(generation.get("text") or "")
            gen_bytes = gen_text.encode("utf-8")
            if "stop_strings_supported" not in generation:
                generation["stop_strings_supported"] = bool(stop_rules["stop_strings_supported"])
            gen_tokens_per_sec = (len(gen_ids) / (generation_ms / 1000.0)) if generation_ms > 0 else None
            gen_bytes_per_sec = (len(gen_bytes) / (generation_ms / 1000.0)) if generation_ms > 0 else None
            generation["generated_token_count"] = len(gen_ids)
            generation["generated_utf8_bytes"] = len(gen_bytes)
            generation["utf8_bytes_hex"] = gen_bytes.hex() if len(gen_bytes) <= 512 else None
            generation["timing"] = {
                "generation_ms": _jnum(generation_ms),
                "tokens_per_second": _jnum(gen_tokens_per_sec),
                "bytes_per_second": _jnum(gen_bytes_per_sec),
                "tokens_per_second_basis": "generated token count divided by greedy generation wall time",
                "bytes_per_second_basis": "UTF-8 bytes of decoded generated text divided by greedy generation wall time; separate unit from tokens/s",
            }
        else:
            generation["generated_token_count"] = 0
            generation["generated_utf8_bytes"] = 0
            generation["timing"] = {"generation_ms": _jnum(generation_ms), "tokens_per_second": None,
                                    "bytes_per_second": None,
                                    "tokens_per_second_basis": "unavailable when generation is not available",
                                    "bytes_per_second_basis": "unavailable when generation is not available"}
        stop_rules["stop_reason"] = generation.get("stop_reason")
        stop_rules["effective_max_new_tokens"] = generation.get("effective_max_new_tokens")
        stop_rules["cap_applied"] = bool(generation.get("cap_applied"))
        stop_rules["stop_check"] = copy.deepcopy(generation.get("stop_check"))
        stop_rules["driver"] = generation.get("driver")
        stop_rules["unsupported_features"] = copy.deepcopy(generation.get("unsupported_features") or [])

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timing = {
            "load_ms": _jnum(load_ms),
            "preprocess_ms": _jnum(prep_ms),
            "forward_ms": _jnum(forward_ms),
            "scoring_ms": _jnum(score_ms),
            "hidden_pooling_ms": _jnum(pool_ms),
            "generation_ms": _jnum(generation_ms),
            "total_ms": _jnum(total_ms),
            "tokens_per_second": generation["timing"]["tokens_per_second"],
            "bytes_per_second": generation["timing"]["bytes_per_second"],
            "generated_tokens": int(generation.get("generated_token_count") or 0),
            "generated_utf8_bytes": int(generation.get("generated_utf8_bytes") or 0),
            "definitions": {
                "measured": "wall-clock timings measured in Python around load, preprocessing, forward, generation and total run",
                "tokens_per_second": "generated token count / generation wall seconds (separate from bytes/s)",
                "bytes_per_second": "UTF-8 bytes of decoded generated text / generation wall seconds (separate from tokens/s)",
                "total": "includes load, tokenization/rendering, forward scoring, hidden pooling and greedy generation",
            },
        }

        run_payload: dict[str, Any] = {
            "side": side,
            "load_order": int(order),
            "model_id": model_id,
            "identity": copy.deepcopy({k: arch_summary[k] for k in (
                "id", "name", "family", "model_type", "adapter_id", "profile", "arch_mode", "source",
                "built", "untrained", "trained", "training_status", "fingerprint", "weight_fingerprint",
                "tokenizer_fingerprint", "vocab_signature", "params", "width", "layers",
                "declared_layers", "encoder_layers", "decoder_layers", "heads", "kv_heads",
                "head_dim", "ff", "vocab_size", "context_limit", "position_scheme", "norm_kind",
                "activation", "supports_rope", "supports_gate", "tie_policy", "projection_biases",
                "layer_windows", "moe", "flops_per_token", "kv_bytes_per_token_fp32", "kv_breakdown",
                "tokenizer",
            )}),
            "architecture": copy.deepcopy(arch_summary),
            "rendered": rendered_public,
            "teacher_forced": teacher,
            "representation": representation,
            "generation": generation,
            "stop_rules": stop_rules,
            "memory": run_memory,
            "timing": timing,
            "scoring_mode": scoring_mode,
            "objective_kind": objective_kind,
            "predictive_likelihood": bool(predictive_likelihood),
            "scoring_domain": scoring_domain,
            "forward_backend": forward_backend,
            "target": ({
                "provided": True,
                "text": target_text,
                "token_count": len(target_ids) if target_encoding is not None else 0,
                "used_for_scoring": bool(use_target_scoring),
                "mode": "encoder_decoder_shifted_target" if use_target_scoring else "ignored_or_unavailable",
            } if target_supplied else {"provided": False, "used_for_scoring": False}),
            "labels": {
                "authoritative": "logits, teacher-forced losses, hidden states and greedy tokens are computed in Python/PyTorch",
                "derived": "bits, bits_per_byte, pooled vectors, timing and memory estimates are derived arithmetic/metadata",
                "revision_binding": "run result is bound to the captured workspace model_revision and checkpoint/tokenizer fingerprints",
                "sequential": f"model {model_id} was loaded alone as sequential step {order} under the compare memory budget",
                "scoring": (
                    "unmasked bidirectional same-position reconstruction score only; not a predictive likelihood; comparable BPB withheld"
                    if scoring_mode == "bidirectional_unmasked_reconstruction" else
                    ("encoder-decoder actual shifted target scoring (decoder inputs=target[:-1], labels=target[1:]) when target_text supplied"
                     if scoring_mode == "encoder_decoder_shifted_target" else
                     ("unavailable: " + str(score_unavailable_reason or scoring_mode)
                      if scoring_mode == "encoder_decoder_unavailable_no_target" else
                      "causal next-token teacher-forced score over actual scored target UTF-8 coverage"))
                ),
            },
        }
        internal = {
            "unit_vectors": internal_units,
            "dim": hidden_dim,
            "stream": representation["stream"],
            "layer": representation["layer"],
            "hidden_digest": hidden_digest,
        }
        # Drop large tensors before returning; the caller releases model/tokenizer next.
        logits_full = hidden_full = out = score_logits = source_logits = dec_result = enc_result = None
        return run_payload, internal
    finally:
        if gen_engine is not None:
            try:
                gen_engine.close()
            except Exception:
                pass
        # Explicitly release the model/tokenizer references owned by this execution.
        try:
            model = None
            tok = None
            loaded_info = {}
        except Exception:
            pass


# --------------------------------------------------------------- comparisons
def _compare_hidden(method: str, run_a: Mapping[str, Any], run_b: Mapping[str, Any],
                    int_a: Mapping[str, Any], int_b: Mapping[str, Any]) -> dict[str, Any]:
    dim_a = int(int_a.get("dim") or 0)
    dim_b = int(int_b.get("dim") or 0)
    stream_a = int_a.get("stream")
    stream_b = int_b.get("stream")
    same_weights = (run_a["identity"].get("weight_fingerprint") is not None
                    and run_a["identity"].get("weight_fingerprint") == run_b["identity"].get("weight_fingerprint"))
    base: dict[str, Any] = {
        "requested_method": method,
        "streams": {"a": stream_a, "b": stream_b},
        "layers": {"a": int_a.get("layer"), "b": int_b.get("layer")},
        "dimensions": {"a": dim_a, "b": dim_b},
        "same_checkpoint_weights": bool(same_weights),
        "declared_basis": None,
        "available": False,
        "reason": None,
        "metrics": {},
        "per_unit": [],
        "labels": {
            "similarity_only": "cross-model hidden representations are compared only by a declared similarity method (linear CKA / pooled cosine); raw vector subtraction is rejected unless both runs are the same checkpoint weights, stream and width",
            "basis": "learned hidden bases are model-specific; no claim is made that vectors share an origin or coordinate meaning",
            "derived": "per-unit pooled vectors are means over token positions overlapping each source unit span; metrics are derived from authoritative hidden states",
        },
    }
    if method == "none":
        base["reason"] = "disabled_by_request"
        return base
    if method == "raw_difference":
        if not (same_weights and dim_a == dim_b and stream_a == stream_b):
            raise _err(
                "incompatible_basis",
                "raw hidden-vector subtraction is rejected unless both runs use the same checkpoint weights, hidden stream and width; choose linear CKA or pooled cosine similarity",
                status=400, reason="incompatible_hidden_basis", method=method,
                same_checkpoint_weights=bool(same_weights), dimensions={"a": dim_a, "b": dim_b},
                streams={"a": stream_a, "b": stream_b},
                allowed_similarity_methods=["linear_cka", "cosine_pooled"],
            )
        base["declared_basis"] = ("identical checkpoint weights + stream + width (same final-norm hidden basis); "
                                  "raw elementwise difference is meaningful only here")
    elif method == "cosine_pooled":
        if dim_a != dim_b:
            raise _err(
                "incompatible_basis",
                "pooled cosine similarity requires equal hidden widths; use linear CKA for different widths",
                status=400, reason="incompatible_hidden_dimensions", method=method,
                dimensions={"a": dim_a, "b": dim_b}, allowed_similarity_methods=["linear_cka"],
            )
        base["declared_basis"] = ("pooled cosine similarity over source-unit mean final-norm hidden vectors; "
                                  "declared similarity method, not raw vector equality")
    elif method == "linear_cka":
        base["declared_basis"] = ("linear CKA (centered Gram-matrix similarity) over source-unit mean-pooled final-norm "
                                  "hidden states; works across widths and is invariant to orthogonal transforms and isotropic scaling")
    else:
        raise _err("invalid_request", f"unsupported hidden comparison method {method!r}", field="hidden_method",
                   value=method, supported=list(_ALLOWED_METHODS))

    map_b = {u["key"]: u for u in int_b.get("unit_vectors") or []}
    keys_a = {u["key"] for u in int_a.get("unit_vectors") or []}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unmatched_a = 0
    unmatched_b = 0
    missing_vectors = 0
    for ua in int_a.get("unit_vectors") or []:
        ub = map_b.get(ua["key"])
        if ub is None:
            unmatched_a += 1
            continue
        if ua.get("vector") is None or ub.get("vector") is None:
            missing_vectors += 1
            continue
        pairs.append((ua, ub))
    unmatched_b = sum(1 for key in map_b if key not in keys_a)
    base["aligned_units"] = len(pairs)
    base["unmatched_units"] = {"a": unmatched_a, "b": unmatched_b}
    base["units_without_hidden_vector"] = missing_vectors
    if not pairs:
        base["reason"] = "no_aligned_units_with_hidden_vectors"
        return base
    n = len(pairs)
    if method == "linear_cka" and n < 2:
        base["reason"] = "insufficient_aligned_units"
        base["required_min_units"] = 2
        return base

    per_unit: list[dict[str, Any]] = []
    if method == "linear_cka":
        X = torch.stack([ua["vector"].double() for ua, _ in pairs], dim=0)
        Y = torch.stack([ub["vector"].double() for _, ub in pairs], dim=0)
        Xc = X - X.mean(dim=0, keepdim=True)
        Yc = Y - Y.mean(dim=0, keepdim=True)
        xy = Xc.T @ Yc
        xx = Xc.T @ Xc
        yy = Yc.T @ Yc
        num = float((xy * xy).sum().item())
        den = float(torch.linalg.norm(xx, ord="fro").item() * torch.linalg.norm(yy, ord="fro").item())
        cka = (num / den) if den > 1e-18 else None
        if cka is not None:
            if abs(cka - 1.0) <= 1e-9:
                cka = 1.0
            elif abs(cka) <= 1e-12:
                cka = 0.0
        base["available"] = cka is not None
        if cka is None:
            base["reason"] = "degenerate_constant_representations"
        base["metrics"] = {
            "linear_cka": _jnum(cka),
            "numerator_hsic": _jnum(num),
            "denominator_frobenius": _jnum(den),
            "aligned_units": n,
        }
        n_units = n
    elif method == "cosine_pooled":
        cosines: list[float] = []
        for ua, ub in pairs:
            va = ua["vector"].double()
            vb = ub["vector"].double()
            na = float(va.norm().item())
            nb = float(vb.norm().item())
            cos = float((va * vb).sum().item() / (na * nb)) if na > 1e-18 and nb > 1e-18 else None
            if cos is not None:
                if abs(cos - 1.0) <= 1e-9:
                    cos = 1.0
                elif abs(cos) <= 1e-12:
                    cos = 0.0
                cosines.append(cos)
            per_unit.append({
                "source": ua.get("source"), "message_index": ua.get("message_index"),
                "source_span": copy.deepcopy(ua.get("source_span")), "text": ua.get("text"),
                "kind": ua.get("kind"), "a_norm": _jnum(na), "b_norm": _jnum(nb),
                "cosine": _jnum(cos),
            })
        base["available"] = bool(cosines)
        if not cosines:
            base["reason"] = "zero_norm_vectors"
        base["metrics"] = {
            "mean_cosine": _jnum(float(sum(cosines)) / len(cosines)) if cosines else None,
            "min_cosine": _jnum(min(cosines)) if cosines else None,
            "max_cosine": _jnum(max(cosines)) if cosines else None,
            "aligned_units": n,
            "nonzero_vectors": len(cosines),
        }
        n_units = n
    else:  # raw_difference (validated identical checkpoint basis)
        max_abs = 0.0
        max_l2 = 0.0
        for ua, ub in pairs:
            va = ua["vector"].double()
            vb = ub["vector"].double()
            diff = va - vb
            ma = float(diff.abs().max().item()) if diff.numel() else 0.0
            l2 = float(diff.norm().item())
            max_abs = max(max_abs, ma)
            max_l2 = max(max_l2, l2)
            na = float(va.norm().item())
            nb = float(vb.norm().item())
            per_unit.append({
                "source": ua.get("source"), "message_index": ua.get("message_index"),
                "source_span": copy.deepcopy(ua.get("source_span")), "text": ua.get("text"),
                "kind": ua.get("kind"), "a_norm": _jnum(na), "b_norm": _jnum(nb),
                "max_abs_diff": _jnum(ma), "l2_diff": _jnum(l2), "vector_equal": bool(ma == 0.0),
            })
        base["available"] = True
        base["metrics"] = {
            "pooled_max_abs_diff": _jnum(max_abs),
            "pooled_max_l2_diff": _jnum(max_l2),
            "aligned_units": n,
            "all_unit_vectors_equal": bool(max_abs == 0.0),
        }
        n_units = n
    base["per_unit"] = per_unit[:max(1, min(n_units, 128))]
    base["per_unit_truncated"] = bool(len(per_unit) > len(base["per_unit"]))
    return base


def _semantic_alignment(run_a: Mapping[str, Any], run_b: Mapping[str, Any]) -> dict[str, Any]:
    units_a = run_a["rendered"].get("source_units") or []
    units_b = run_b["rendered"].get("source_units") or []
    tokens_a = run_a["rendered"].get("tokens") or []
    tokens_b = run_b["rendered"].get("tokens") or []

    def _unit_key(u: Mapping[str, Any]) -> tuple[Any, ...]:
        span = u.get("source_span") or [0, 0]
        return (str(u.get("source")), u.get("message_index"), int(span[0]), int(span[1]), str(u.get("text", "")))

    map_a: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for u in units_a:
        key = _unit_key(u)
        if key not in map_a:
            map_a[key] = u
            order.append(key)
    map_b: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for u in units_b:
        key = _unit_key(u)
        if key not in map_b:
            map_b[key] = u
        if key not in map_a and key not in order:
            order.append(key)

    def _unit_tokens(tokens: Sequence[Mapping[str, Any]], unit: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if unit is None:
            return []
        out = []
        for idx in unit.get("token_indices") or []:
            if 0 <= int(idx) < len(tokens):
                t = tokens[int(idx)]
                out.append({
                    "index": int(t.get("index", idx)), "id": int(t.get("id")), "piece": t.get("piece"),
                    "text": t.get("text"), "offsets": copy.deepcopy(t.get("offsets")),
                    "source_span": copy.deepcopy(t.get("source_span")), "template": bool(t.get("template")),
                })
        return out

    rows: list[dict[str, Any]] = []
    unmatched_units_a: list[dict[str, Any]] = []
    unmatched_units_b: list[dict[str, Any]] = []
    for i, key in enumerate(order):
        ua = map_a.get(key)
        ub = map_b.get(key)
        ua_tokens = _unit_tokens(tokens_a, ua)
        ub_tokens = _unit_tokens(tokens_b, ub)
        text = str((ua or ub or {}).get("text", ""))
        source = (ua or ub or {}).get("source")
        span = copy.deepcopy((ua or ub or {}).get("source_span"))
        kind = (ua or ub or {}).get("kind")
        matched = bool(ua is not None and ub is not None and ua_tokens and ub_tokens)
        row = {
            "index": i, "kind": kind, "text": text, "utf8_bytes": len(text.encode("utf-8")),
            "source": source, "message_index": (ua or ub or {}).get("message_index"), "source_span": span,
            "a": {"present": ua is not None, "token_count": len(ua_tokens), "tokens": ua_tokens},
            "b": {"present": ub is not None, "token_count": len(ub_tokens), "tokens": ub_tokens},
            "matched": matched,
            "unmatched_a": not bool(ua_tokens), "unmatched_b": not bool(ub_tokens),
        }
        rows.append(row)
        if not bool(ua_tokens):
            unmatched_units_a.append({"index": i, "source": source, "source_span": span, "text": text, "reason": "no_token_mapping_a"})
        if not bool(ub_tokens):
            unmatched_units_b.append({"index": i, "source": source, "source_span": span, "text": text, "reason": "no_token_mapping_b"})

    # Role / template boundary mapping and unmatched rendered segments.
    def _seg_sig(s: Mapping[str, Any]) -> tuple[Any, ...]:
        return (str(s.get("kind")), bool(s.get("template")), s.get("role"), s.get("source"),
                str(s.get("text", "")))

    segs_a = run_a["rendered"].get("segments") or []
    segs_b = run_b["rendered"].get("segments") or []
    counts_a: dict[tuple[Any, ...], int] = {}
    counts_b: dict[tuple[Any, ...], int] = {}
    for s in segs_a:
        counts_a[_seg_sig(s)] = counts_a.get(_seg_sig(s), 0) + 1
    for s in segs_b:
        counts_b[_seg_sig(s)] = counts_b.get(_seg_sig(s), 0) + 1
    rem_b = dict(counts_b)
    unmatched_segments_a: list[dict[str, Any]] = []
    matched_segments_a: list[dict[str, Any]] = []
    for s in segs_a:
        sig = _seg_sig(s)
        entry = {
            "kind": s.get("kind"), "template": bool(s.get("template")), "role": s.get("role"),
            "source": s.get("source"), "message_index": s.get("message_index"),
            "start": s.get("start"), "end": s.get("end"), "text": s.get("text"),
            "utf8_bytes": len(str(s.get("text", "")).encode("utf-8")),
        }
        if rem_b.get(sig, 0) > 0:
            rem_b[sig] -= 1
            matched_segments_a.append(entry)
        else:
            unmatched_segments_a.append({**entry, "side": "a", "reason": "template_or_role_segment_not_in_b"})
    rem_a = dict(counts_a)
    unmatched_segments_b: list[dict[str, Any]] = []
    matched_segments_b: list[dict[str, Any]] = []
    for s in segs_b:
        sig = _seg_sig(s)
        entry = {
            "kind": s.get("kind"), "template": bool(s.get("template")), "role": s.get("role"),
            "source": s.get("source"), "message_index": s.get("message_index"),
            "start": s.get("start"), "end": s.get("end"), "text": s.get("text"),
            "utf8_bytes": len(str(s.get("text", "")).encode("utf-8")),
        }
        if rem_a.get(sig, 0) > 0:
            rem_a[sig] -= 1
            matched_segments_b.append(entry)
        else:
            unmatched_segments_b.append({**entry, "side": "b", "reason": "template_or_role_segment_not_in_a"})

    # Per-source-message content boundary mapping.
    message_rows: list[dict[str, Any]] = []
    messages_info: dict[int, dict[str, Any]] = {}
    for tokens in (tokens_a, tokens_b):
        for t in tokens:
            mi = t.get("message_index")
            if mi is None:
                continue
            if int(mi) not in messages_info:
                messages_info[int(mi)] = {"role": None, "sources": set()}
            messages_info[int(mi)]["role"] = messages_info[int(mi)]["role"] or t.get("role")
            messages_info[int(mi)]["sources"].add(t.get("source"))
    for t in tokens_a + tokens_b:
        if t.get("source") and str(t.get("source")).startswith("message:"):
            try:
                mi = int(str(t["source"]).split(":", 1)[1])
            except Exception:
                continue
            messages_info.setdefault(mi, {"role": None, "sources": set()})
    # Derive message boundaries from segment tables rather than token coverage.
    msg_indices = sorted({int(s.get("message_index")) for s in segs_a + segs_b if s.get("message_index") is not None})
    for mi in msg_indices:
        def _msg_view(segs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            content = [s for s in segs if not s.get("template") and s.get("message_index") == mi]
            injected = [s for s in segs if s.get("kind") == "template_injected" and s.get("message_index") == mi]
            cstart = min((int(s.get("start")) for s in content), default=None)
            cend = max((int(s.get("end")) for s in content), default=None)
            role = next((s.get("role") for s in segs if s.get("role") is not None and s.get("message_index") == mi), None)
            return {
                "role": role,
                "content_spans": [[int(s.get("start")), int(s.get("end"))] for s in content],
                "content_text": "".join(str(s.get("text", "")) for s in content),
                "content_start": cstart, "content_end": cend,
                "content_utf8_bytes": sum(len(str(s.get("text", "")).encode("utf-8")) for s in content),
                "injected_template_spans": [[int(s.get("start")), int(s.get("end"))] for s in injected],
            }
        va = _msg_view(segs_a)
        vb = _msg_view(segs_b)
        message_rows.append({
            "message_index": mi,
            "role": va.get("role") or vb.get("role"),
            "a": va, "b": vb,
            "same_content_text": va.get("content_text") == vb.get("content_text"),
            "same_content_bytes": va.get("content_utf8_bytes") == vb.get("content_utf8_bytes"),
            "content_start_matches": va.get("content_start") == vb.get("content_start"),
            "content_end_matches": va.get("content_end") == vb.get("content_end"),
        })
    injected_system = {
        "a": [copy.deepcopy(s) for s in segs_a if s.get("kind") == "template_injected"],
        "b": [copy.deepcopy(s) for s in segs_b if s.get("kind") == "template_injected"],
    }
    unmatched_lines = [
        *({"side": "a", "kind": "template_or_role_segment", "text": u["text"], "span": [u["start"], u["end"]],
           "role": u.get("role"), "source": u.get("source"), "reason": u.get("reason"),
           "utf8_bytes": u.get("utf8_bytes")} for u in unmatched_segments_a),
        *({"side": "b", "kind": "template_or_role_segment", "text": u["text"], "span": [u["start"], u["end"]],
           "role": u.get("role"), "source": u.get("source"), "reason": u.get("reason"),
           "utf8_bytes": u.get("utf8_bytes")} for u in unmatched_segments_b),
        *({"side": "a", "kind": "source_unit", "text": u["text"], "span": u["source_span"],
           "source": u.get("source"), "reason": u.get("reason")} for u in unmatched_units_a),
        *({"side": "b", "kind": "source_unit", "text": u["text"], "span": u["source_span"],
           "source": u.get("source"), "reason": u.get("reason")} for u in unmatched_units_b),
    ]
    return {
        "mode": "semantic_boundary",
        "source_units": rows,
        "unit_count": len(rows),
        "matched_units": sum(1 for r in rows if r["matched"]),
        "unmatched_units_a": unmatched_units_a,
        "unmatched_units_b": unmatched_units_b,
        "content_byte_alignment": {
            "a_content_utf8_bytes": run_a["teacher_forced"]["byte_accounting"]["content_utf8_bytes"],
            "b_content_utf8_bytes": run_b["teacher_forced"]["byte_accounting"]["content_utf8_bytes"],
            "same_content_bytes": run_a["teacher_forced"]["byte_accounting"]["content_utf8_bytes"]
            == run_b["teacher_forced"]["byte_accounting"]["content_utf8_bytes"],
            "a_rendered_utf8_bytes": run_a["teacher_forced"]["byte_accounting"]["rendered_utf8_bytes"],
            "b_rendered_utf8_bytes": run_b["teacher_forced"]["byte_accounting"]["rendered_utf8_bytes"],
        },
        "role_boundaries": {
            "a": run_a["rendered"].get("role_boundaries") or [],
            "b": run_b["rendered"].get("role_boundaries") or [],
            "messages": message_rows,
            "injected_system": injected_system,
            "matched_segments_a": matched_segments_a,
            "matched_segments_b": matched_segments_b,
            "unmatched_segments_a": unmatched_segments_a,
            "unmatched_segments_b": unmatched_segments_b,
        },
        "unmatched_spans": unmatched_lines,
        "unmatched_count": len(unmatched_lines),
        "mapping_statement": "source character spans (words/whitespace/emoji) map to each model's own token indices; rendered role/template segments are compared by kind/role/source/text; token IDs are never subtracted across vocabularies",
    }


def _depth_alignment(run_a: Mapping[str, Any], run_b: Mapping[str, Any], *, tolerance: float) -> dict[str, Any]:
    arch_a = run_a["architecture"]
    arch_b = run_b["architecture"]
    layers_a = arch_a.get("layers_detail") or []
    layers_b = arch_b.get("layers_detail") or []
    mapping: list[dict[str, Any]] = []
    matched_b_indices: set[int] = set()
    unmatched_a: list[int] = []
    for la in layers_a:
        da = float(la.get("depth") or 0.0)
        best_j = None
        best_delta = None
        for lb in layers_b:
            db = float(lb.get("depth") or 0.0)
            delta = abs(db - da)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_j = int(lb.get("global_index", 0))
        lb = next((x for x in layers_b if int(x.get("global_index", 0)) == best_j), None)
        delta = float(best_delta) if best_delta is not None else None
        matched = bool(lb is not None and delta is not None and delta <= tolerance + 1e-12)
        if matched and best_j is not None:
            matched_b_indices.add(best_j)
        else:
            unmatched_a.append(int(la.get("global_index", 0)))
        ops_a = set(la.get("operations") or [])
        ops_b = set(lb.get("operations") or []) if lb is not None else set()
        mapping.append({
            "a_layer": int(la.get("global_index", 0)),
            "a_layer_id": la.get("layer_id"), "a_depth": la.get("depth"), "a_depth_label": la.get("depth_label"),
            "a_stream": la.get("stream"), "a_kind": la.get("kind"), "a_operations": list(la.get("operations") or []),
            "b_layer": best_j,
            "b_layer_id": lb.get("layer_id") if lb is not None else None,
            "b_depth": lb.get("depth") if lb is not None else None,
            "b_depth_label": lb.get("depth_label") if lb is not None else None,
            "b_stream": lb.get("stream") if lb is not None else None,
            "b_kind": lb.get("kind") if lb is not None else None,
            "b_operations": list(lb.get("operations") or []),
            "depth_delta": _jnum(delta),
            "matched_within_tolerance": matched,
            "a_only_operations": sorted(ops_a - ops_b),
            "b_only_operations": sorted(ops_b - ops_a),
            "shared_operations": sorted(ops_a & ops_b),
        })
    unmatched_b = [int(lb.get("global_index", 0)) for lb in layers_b if int(lb.get("global_index", 0)) not in matched_b_indices]
    # Architecture-only operation inventory across the whole models.
    ops_a = dict(arch_a.get("operation_map") or {})
    ops_b = dict(arch_b.get("operation_map") or {})
    all_ops = sorted(set(ops_a) | set(ops_b))
    op_rows = []
    only_rows = []
    for op in all_ops:
        in_a = op in ops_a
        in_b = op in ops_b
        row = {
            "operation": op,
            "in_a": in_a,
            "in_b": in_b,
            "a_only": bool(in_a and not in_b),
            "b_only": bool(in_b and not in_a),
            "shared": bool(in_a and in_b),
            "detail_a": ops_a.get(op),
            "detail_b": ops_b.get(op),
            "description": _OP_DESCRIPTIONS.get(op, ops_a.get(op) or ops_b.get(op) or "architecture operation"),
        }
        op_rows.append(row)
        if in_a != in_b:
            only_rows.append(row)
    field_rows = []
    for field in ("family", "model_type", "arch_mode", "width", "declared_layers", "heads", "kv_heads",
                  "head_dim", "ff", "params", "vocab_size", "context_limit", "position_scheme", "norm_kind",
                  "activation", "tie_policy", "supports_rope", "supports_gate", "tokenizer"):
        va = arch_a.get(field)
        vb = arch_b.get(field)
        if field == "tokenizer":
            va = (arch_a.get("tokenizer") or {}).get("tokenizer_kind")
            vb = (arch_b.get("tokenizer") or {}).get("tokenizer_kind")
        field_rows.append({"field": field, "a": copy.deepcopy(va), "b": copy.deepcopy(vb),
                           "same": _jsonable(va) == _jsonable(vb)})
    return {
        "mode": "normalized_depth",
        "tolerance": float(tolerance),
        "a": {"layers": copy.deepcopy(layers_a), "layer_count": len(layers_a),
              "layer_ids": [l.get("layer_id") for l in layers_a]},
        "b": {"layers": copy.deepcopy(layers_b), "layer_count": len(layers_b),
              "layer_ids": [l.get("layer_id") for l in layers_b]},
        "mapping": mapping,
        "matched_pairs": sum(1 for r in mapping if r["matched_within_tolerance"]),
        "unmatched_layers_a": unmatched_a,
        "unmatched_layers_b": unmatched_b,
        "architecture_only_operations": only_rows,
        "shared_operation_count": sum(1 for r in op_rows if r["shared"]),
        "operation_inventory": op_rows,
        "architecture_fields": field_rows,
        "mapping_statement": "layers are synchronized by normalized depth i/(L-1) with explicit tolerance; layer operations present in only one architecture are listed as architecture-only operations",
    }


def _generated_prefix_alignment(run_a: Mapping[str, Any], run_b: Mapping[str, Any]) -> dict[str, Any]:
    ga = run_a.get("generation") or {}
    gb = run_b.get("generation") or {}
    if not ga.get("available") or not gb.get("available"):
        return {
            "available": False,
            "reason": "generation_unavailable_for_one_or_both_models",
            "a_available": bool(ga.get("available")), "b_available": bool(gb.get("available")),
            "a_reason": ga.get("reason"), "b_reason": gb.get("reason"),
            "identical": None,
            "labels": {"prefix": "generated UTF-8 byte-prefix alignment requires greedy generation on both sides"},
        }
    ba = str(ga.get("text") or "").encode("utf-8")
    bb = str(gb.get("text") or "").encode("utf-8")
    n = 0
    lim = min(len(ba), len(bb))
    while n < lim and ba[n] == bb[n]:
        n += 1
    common = ba[:n]
    identical = ba == bb
    return {
        "available": True,
        "identical": bool(identical),
        "common_prefix_bytes": int(n),
        "first_divergence_byte": None if identical else int(n),
        "common_text": common.decode("utf-8", errors="replace"),
        "common_hex": common.hex() if len(common) <= 256 else None,
        "a_total_bytes": len(ba),
        "b_total_bytes": len(bb),
        "a_remaining_bytes": len(ba) - n,
        "b_remaining_bytes": len(bb) - n,
        "a_next_text": ba[n:n + 24].decode("utf-8", errors="replace"),
        "b_next_text": bb[n:n + 24].decode("utf-8", errors="replace"),
        "a_next_hex": ba[n:n + 24].hex(),
        "b_next_hex": bb[n:n + 24].hex(),
        "alignment": "longest common UTF-8 byte prefix of the two greedy decoded generated texts",
        "labels": {"prefix": "authoritative decoded generated text compared byte-by-byte in Python"},
    }


def _stop_rules_comparison(run_a: Mapping[str, Any], run_b: Mapping[str, Any],
                           same_vocab: bool) -> dict[str, Any]:
    sa = run_a.get("stop_rules") or {}
    sb = run_b.get("stop_rules") or {}
    fields = ("eos_texts", "template_kind", "generation_prompt", "stop_strings", "stop_strings_supported",
              "requested_max_new_tokens", "effective_max_new_tokens", "architecture_generation_limit",
              "context_limit", "stop_reason", "cap_applied", "unsupported_features", "driver",
              "generation_available", "generation_unavailable_reason")
    diffs = []
    for field in fields:
        va = sa.get(field)
        vb = sb.get(field)
        if _jsonable(va) != _jsonable(vb):
            diffs.append({"field": field, "a": copy.deepcopy(va), "b": copy.deepcopy(vb)})
    return {
        "same_stop_rules": not diffs,
        "differences": diffs,
        "a": copy.deepcopy(sa),
        "b": copy.deepcopy(sb),
        "eos_id_comparison": {
            "compared_by_id_subtraction": False,
            "same_vocabulary": bool(same_vocab),
            "a_eos_ids": copy.deepcopy(sa.get("eos_ids")),
            "b_eos_ids": copy.deepcopy(sb.get("eos_ids")),
            "note": ("same tokenizer vocabulary: EOS ids are directly comparable"
                     if same_vocab else
                     "cross-vocabulary IDs are vocabulary-local and are never subtracted; compare EOS token texts/policy instead"),
        },
        "labels": {
            "stop_rules": "per-model stop rules reported explicitly; differences include architecture-only generation limits and unsupported stop strings",
        },
    }


def _scored_coverage_match(metric_a: Mapping[str, Any], metric_b: Mapping[str, Any], *,
                           mode_a: Any, mode_b: Any) -> tuple[bool, str]:
    ca = metric_a.get("coverage") if isinstance(metric_a.get("coverage"), Mapping) else None
    cb = metric_b.get("coverage") if isinstance(metric_b.get("coverage"), Mapping) else None
    if not ca or not cb:
        return False, "missing_scored_coverage"
    if mode_a != mode_b:
        return False, "denominator_objective_modes_differ"
    if mode_a == "content_only_excluding_template_bytes":
        sa = ca.get("source_coverage_signature")
        sb = cb.get("source_coverage_signature")
        ok = bool(sa is not None and sa == sb
                  and ca.get("scored_utf8_bytes") == cb.get("scored_utf8_bytes"))
        return ok, (
            "matched canonical content source spans + scored UTF-8 bytes"
            if ok else "different canonical content source spans or scored UTF-8 bytes"
        )
    ta = ca.get("rendered_text_sha256")
    tb = cb.get("rendered_text_sha256")
    ia = ca.get("scored_rendered_byte_intervals")
    ib = cb.get("scored_rendered_byte_intervals")
    ok = bool(ta is not None and ta == tb and ia == ib)
    return ok, (
        "matched scoring text digest + exact scored rendered UTF-8 byte intervals"
        if ok else "different scoring text or scored rendered UTF-8 byte intervals"
    )


def _semantic_comparability(run_a: Mapping[str, Any], run_b: Mapping[str, Any], opts: Mapping[str, Any],
                            prefix: Mapping[str, Any], stop_cmp: Mapping[str, Any]) -> dict[str, Any]:
    same_vocab = run_a["identity"]["vocab_signature"] == run_b["identity"]["vocab_signature"]
    same_weights = (run_a["identity"].get("weight_fingerprint") is not None
                    and run_a["identity"].get("weight_fingerprint") == run_b["identity"].get("weight_fingerprint"))
    same_rendered_text = run_a["rendered"]["text"] == run_b["rendered"]["text"]
    ids_a = run_a["rendered"].get("ids") or []
    ids_b = run_b["rendered"].get("ids") or []
    same_tokenization = bool(same_vocab and ids_a == ids_b)
    same_scoring_mode = run_a["scoring_mode"] == run_b["scoring_mode"]
    ta = run_a["teacher_forced"]
    tb = run_b["teacher_forced"]
    denom_a = ta.get("denominator") or {}
    denom_b = tb.get("denominator") or {}
    denom_bytes_match = denom_a.get("bytes") == denom_b.get("bytes")
    denom_mode_match = denom_a.get("mode") == denom_b.get("mode")
    available_a = bool(ta.get("available"))
    available_b = bool(tb.get("available"))
    predictive_a = ta.get("predictive_likelihood") is True
    predictive_b = tb.get("predictive_likelihood") is True
    same_scoring_objective = bool(
        same_scoring_mode
        and ta.get("scoring_mode") == tb.get("scoring_mode")
        and ta.get("objective_kind") == tb.get("objective_kind")
        and ta.get("scoring_domain") == tb.get("scoring_domain")
    )
    spans_match, spans_match_basis = _scored_coverage_match(
        ta, tb, mode_a=denom_a.get("mode"), mode_b=denom_b.get("mode"),
    )
    ca = ta.get("coverage") if isinstance(ta.get("coverage"), Mapping) else None
    cb = tb.get("coverage") if isinstance(tb.get("coverage"), Mapping) else None
    scoring_text_match = bool(
        ca and cb and ca.get("rendered_text_sha256") is not None
        and ca.get("rendered_text_sha256") == cb.get("rendered_text_sha256")
    )
    bpb_a = ta.get("bits_per_byte") if available_a else None
    bpb_b = tb.get("bits_per_byte") if available_b else None
    withheld: list[str] = []
    if not (available_a and available_b):
        withheld.append(
            "selected score unavailable (" +
            "; ".join(
                f"{side}: {ta.get('reason') or 'unavailable'}" if side == "a" else f"{side}: {tb.get('reason') or 'unavailable'}"
                for side in ("a", "b")
            ) + ")"
        )
    if not (predictive_a and predictive_b):
        if ta.get("scoring_mode") == "bidirectional_unmasked_reconstruction" or tb.get("scoring_mode") == "bidirectional_unmasked_reconstruction":
            withheld.append("bidirectional unmasked same-position reconstruction is not predictive likelihood")
        elif ta.get("objective_kind") == "unavailable" or tb.get("objective_kind") == "unavailable":
            withheld.append("teacher-forced target scoring unavailable (encoder-decoder requires target_text for shifted-target scoring)")
        else:
            withheld.append("scoring objective is not a predictive likelihood")
    if not same_scoring_objective:
        withheld.append("scoring objective/mode differs")
    if not spans_match:
        withheld.append("scored spans/coverage do not match between models (equal byte counts alone are insufficient)")
    if not denom_bytes_match:
        withheld.append("selected scored byte denominators differ")
    if not denom_mode_match:
        withheld.append("selected denominator objective modes differ")
    if bpb_a is None or bpb_b is None:
        withheld.append("bits_per_byte is null (unavailable rather than zero)")
    bpb_comparable = bool(
        available_a and available_b and predictive_a and predictive_b
        and same_scoring_objective and spans_match and denom_bytes_match and denom_mode_match
        and bpb_a is not None and bpb_b is not None and not withheld
    )
    if bpb_comparable:
        withheld = []
    strict_same_condition = bool(
        same_rendered_text and available_a and available_b and predictive_a and predictive_b
        and same_scoring_objective and spans_match and denom_bytes_match and denom_mode_match
    )
    cross_tokenizer = not same_vocab
    warnings: list[str] = []
    if not same_scoring_objective:
        warnings.append("scoring objective/mode differs; bits-per-byte values are not directly comparable")
    if ta.get("scoring_mode") == "bidirectional_unmasked_reconstruction" or tb.get("scoring_mode") == "bidirectional_unmasked_reconstruction":
        warnings.append("bidirectional unmasked same-position reconstruction is not predictive likelihood; comparable BPB is withheld")
    if ta.get("objective_kind") == "unavailable" or tb.get("objective_kind") == "unavailable":
        warnings.append("encoder-decoder shifted-target teacher-forced scoring is unavailable without supplied target text")
    if not (available_a and available_b):
        missing_reasons = [
            f"{side} {m.get('reason') or 'unavailable'}"
            for side, m in (("A", ta), ("B", tb)) if not m.get("available")
        ]
        warnings.append("selected score unavailable: " + "; ".join(missing_reasons))
    if not spans_match:
        warnings.append("scored spans/coverage do not match between models (equal byte counts alone are insufficient); comparable BPB is withheld")
    if not denom_bytes_match:
        warnings.append("selected scored byte denominators differ (scored coverage differs); BPB comparison is withheld")
    if not denom_mode_match:
        warnings.append("selected denominator objective modes differ")
    if cross_tokenizer:
        warnings.append("different tokenizer vocabularies: token IDs and per-token losses are vocabulary-local; compare by source spans/units and shared scored UTF-8 coverage")
    if not same_rendered_text:
        warnings.append("rendered source prompt templates differ; content-only/conditional scores still use each model's own template context")
    if not prefix.get("available", False):
        warnings.append("greedy generation is unavailable for at least one model; byte-prefix alignment is unsupported")
    elif not prefix.get("identical"):
        warnings.append("generated greedily decoded byte prefixes differ")
    if not stop_cmp.get("same_stop_rules"):
        warnings.append("stop rules differ between models (see stop rules differences)")
    if same_weights and same_vocab and same_rendered_text:
        warnings = [w for w in warnings if "different tokenizer" not in w]
    return {
        "same_model_id": bool(opts["model_a"] == opts["model_b"]),
        "same_checkpoint_weights": bool(same_weights),
        "same_tokenizer_vocabulary": bool(same_vocab),
        "cross_tokenizer": bool(cross_tokenizer),
        "same_rendered_text": bool(same_rendered_text),
        "same_rendered_tokenization": bool(same_tokenization),
        "same_scoring_mode": bool(same_scoring_mode),
        "same_scoring_objective": bool(same_scoring_objective),
        "exclude_template_bytes": bool(opts["exclude_template_bytes"]),
        "selected_objective": {
            "a": {"scoring_mode": ta.get("scoring_mode"), "objective_kind": ta.get("objective_kind"),
                  "scoring_domain": ta.get("scoring_domain")},
            "b": {"scoring_mode": tb.get("scoring_mode"), "objective_kind": tb.get("objective_kind"),
                  "scoring_domain": tb.get("scoring_domain")},
        },
        "selected_predictive_likelihood": {"a": predictive_a, "b": predictive_b,
                                           "both_predictive": bool(predictive_a and predictive_b)},
        "selected_available": {"a": available_a, "b": available_b, "both": bool(available_a and available_b)},
        "selected_reason": {"a": ta.get("reason"), "b": tb.get("reason")},
        "selected_denominator_bytes_match": bool(denom_bytes_match),
        "selected_denominator_mode_match": bool(denom_mode_match),
        "selected_denominator_bytes": {"a": denom_a.get("bytes"), "b": denom_b.get("bytes")},
        "selected_scored_spans_match": bool(spans_match),
        "selected_scored_spans_match_reason": spans_match_basis,
        "selected_scoring_text_digest_match": bool(scoring_text_match),
        "selected_scored_utf8_bytes": {"a": denom_a.get("scored_utf8_bytes"),
                                       "b": denom_b.get("scored_utf8_bytes")},
        "bits_per_byte_comparable": bool(bpb_comparable),
        "comparable_bpb_withheld_reason": ("; ".join(withheld) if withheld and not bpb_comparable else None),
        "strict_same_condition": bool(strict_same_condition),
        "token_ids": {
            "subtracted": False,
            "same_vocabulary_signature": bool(same_vocab),
            "comparable": bool(same_vocab),
            "ids_equal": bool(ids_a == ids_b) if same_vocab else None,
            "token_counts": {"a": len(ids_a), "b": len(ids_b)},
            "reason": (
                "same vocabulary: token IDs are comparable (reported without subtraction)"
                if same_vocab else
                "cross_vocabulary_id_subtraction_rejected: distinct tokenizer vocabularies; IDs are vocabulary-local and are never subtracted"
            ),
        },
        "warnings": warnings,
        "labels": {
            "semantic_comparability": "requires matched scoring objective, actual scored spans/coverage and predictive likelihood; equal byte counts or matching denominators alone are insufficient",
            "ranking": "no absolute ranking across incomparable tasks or checkpoints is produced; deltas are descriptive arithmetic",
            "rejected_id_subtraction": "cross-vocabulary token-ID subtraction is rejected explicitly, never silently computed",
            "withheld_bpb": "bidirectional unmasked reconstruction and unavailable encoder-decoder scoring never produce comparable BPB",
        },
    }



def _differences_summary(run_a: Mapping[str, Any], run_b: Mapping[str, Any], opts: Mapping[str, Any],
                         prefix: Mapping[str, Any], hidden: Mapping[str, Any],
                         semantic: Mapping[str, Any], stop_cmp: Mapping[str, Any],
                         int_a: Mapping[str, Any], int_b: Mapping[str, Any]) -> dict[str, Any]:
    same_vocab = semantic["same_tokenizer_vocabulary"]
    same_scoring = semantic["same_scoring_mode"]
    ta = run_a["teacher_forced"]
    tb = run_b["teacher_forced"]
    ids_a = run_a["rendered"].get("ids") or []
    ids_b = run_b["rendered"].get("ids") or []
    score_ids_a = ta.get("scoring_token_ids") or []
    score_ids_b = tb.get("scoring_token_ids") or []
    loss_diff = None
    loss_diff_reason = None
    if not (ta.get("available") and tb.get("available")):
        loss_diff_reason = "selected_score_unavailable"
    elif same_vocab and same_scoring and score_ids_a == score_ids_b \
            and ta.get("objective_kind") == tb.get("objective_kind") \
            and ta.get("scoring_domain") == tb.get("scoring_domain"):
        pa = ta.get("per_position") or []
        pb = tb.get("per_position") or []
        if len(pa) == len(pb):
            vals = []
            ok = True
            for a, b in zip(pa, pb):
                la = a.get("loss")
                lb = b.get("loss")
                if la is None or lb is None:
                    ok = False
                    break
                vals.append(abs(float(la) - float(lb)))
            if ok:
                loss_diff = max(vals) if vals else 0.0
            else:
                loss_diff_reason = "non_finite_loss"
        else:
            loss_diff_reason = "position_count_mismatch"
    else:
        loss_diff_reason = "different_tokenization_or_scoring_mode"

    raw_pooled_diff = None
    raw_pooled_reason = None
    same_weights = semantic["same_checkpoint_weights"]
    if same_weights and int_a.get("dim") == int_b.get("dim") and int_a.get("stream") == int_b.get("stream"):
        map_b = {u["key"]: u for u in int_b.get("unit_vectors") or []}
        vals = []
        ok = True
        for ua in int_a.get("unit_vectors") or []:
            ub = map_b.get(ua["key"])
            if ub is None or ua.get("vector") is None or ub.get("vector") is None:
                ok = False
                break
            diff = (ua["vector"] - ub["vector"]).abs()
            vals.append(float(diff.max().item()) if diff.numel() else 0.0)
        if ok:
            raw_pooled_diff = max(vals) if vals else 0.0
        else:
            raw_pooled_reason = "unaligned_or_missing_unit_vectors"
    else:
        raw_pooled_reason = "different_checkpoint_weights_stream_or_width"

    bpb_delta = None
    if semantic["bits_per_byte_comparable"] and ta.get("bits_per_byte") is not None and tb.get("bits_per_byte") is not None:
        bpb_delta = float(tb["bits_per_byte"]) - float(ta["bits_per_byte"])
    nats_delta = None
    if same_scoring and ta.get("full_rendered", {}).get("nats") is not None and tb.get("full_rendered", {}).get("nats") is not None \
            and run_a["rendered"]["text"] == run_b["rendered"]["text"]:
        nats_delta = float(tb["full_rendered"]["nats"]) - float(ta["full_rendered"]["nats"])

    reported_zero_checks: dict[str, Any] = {
        "generated_prefix_identical": prefix.get("identical") if prefix.get("available") else None,
        "teacher_forced_loss_max_abs_diff": loss_diff,
        "raw_hidden_pooled_max_abs_diff": raw_pooled_diff,
        "hidden_digest_equal": (run_a["representation"].get("hidden_digest") == run_b["representation"].get("hidden_digest"))
        if same_weights and run_a["rendered"]["ids"] == run_b["rendered"]["ids"] else None,
        "rendered_ids_equal": (ids_a == ids_b) if same_vocab else None,
        "same_rendered_text": semantic["same_rendered_text"],
        "same_scoring_objective": bool(semantic.get("same_scoring_objective")),
        "same_stop_rules": bool(stop_cmp.get("same_stop_rules")),
    }
    present = [v for v in reported_zero_checks.values() if v is not None]

    def _zero_or_true(v: Any) -> bool:
        if isinstance(v, bool):
            return v is True
        return isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) == 0.0

    structural_same = bool(same_weights and same_vocab and semantic["same_scoring_mode"]
                           and semantic["same_rendered_text"])
    all_zero = bool(present and structural_same and all(_zero_or_true(v) for v in present))
    return {
        "same_model_id": bool(opts["model_a"] == opts["model_b"]),
        "same_checkpoint_weights": bool(same_weights),
        "same_tokenizer_vocabulary": bool(same_vocab),
        "generated_byte_prefix": copy.deepcopy(prefix),
        "teacher_forced_loss_max_abs_diff": _jnum(loss_diff),
        "teacher_forced_loss_diff_reason": loss_diff_reason,
        "raw_hidden_pooled_max_abs_diff": _jnum(raw_pooled_diff),
        "raw_hidden_pooled_diff_reason": raw_pooled_reason,
        "bits_per_byte_b_minus_a": _jnum(bpb_delta),
        "full_rendered_nats_b_minus_a": _jnum(nats_delta),
        "full_rendered_nats_comparable": bool(same_scoring and run_a["rendered"]["text"] == run_b["rendered"]["text"]),
        "zero_differences": {
            "self_comparison": bool(opts["model_a"] == opts["model_b"] and same_weights),
            "checks": reported_zero_checks,
            "all_reported_differences_zero": bool(all_zero),
            "timing_and_memory_excluded_from_difference_checks": True,
            "labels": {"zero": "difference checks exclude wall-clock timing, memory estimates and derived throughput"},
        },
        "hidden_comparison_method": hidden.get("requested_method"),
        "labels": {
            "derived": "deltas are derived arithmetic from authoritative Python scores; no absolute ranking across incomparable tasks",
            "basis": "cross-model hidden differences are never reported as raw vector subtraction unless the declared identical-checkpoint basis is valid",
        },
    }


def _execution_summary(run_a: Mapping[str, Any], run_b: Mapping[str, Any], opts: Mapping[str, Any],
                       total_ms: float) -> dict[str, Any]:
    est_a = int((run_a.get("memory") or {}).get("estimated_allocation_bytes") or 0)
    est_b = int((run_b.get("memory") or {}).get("estimated_allocation_bytes") or 0)
    budget = int(opts["memory_budget_bytes"])
    return {
        "sequential": True,
        "max_resident_models": 1,
        "loaded_models_released_between_runs": True,
        "load_order": ["a", "b"],
        "memory_budget_bytes": budget,
        "estimated_model_bytes": {"a": est_a, "b": est_b},
        "peak_estimated_additional_model_bytes": max(est_a, est_b),
        "sum_if_loaded_together_bytes": est_a + est_b,
        "within_budget": bool(est_a <= budget and est_b <= budget),
        "total_comparison_wall_ms": _jnum(total_ms),
        "per_side": {
            "a": copy.deepcopy(run_a.get("timing")),
            "b": copy.deepcopy(run_b.get("timing")),
        },
        "labels": {
            "memory": "estimated bytes from local registry inspection metadata; models were loaded one at a time and released before the next load; not a live RSS measurement",
            "timing": "measured Python wall-clock durations; tokens/s and bytes/s are separate throughput units",
        },
    }


def _describe_model_meta(info: Mapping[str, Any], model_id: str) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "name": info.get("name") or model_id,
        "family": info.get("family"),
        "compatible": bool(info.get("compatible", True)),
        "untrained": _model_is_untrained(info),
        "source": "workspace_builder" if (info.get("built") or info.get("source") == "workspace_builder") else (info.get("source") or "local_registry"),
        "fingerprint": info.get("fingerprint"),
        "params": int((info.get("estimate") or {}).get("params") or (info.get("weights") or {}).get("params") or 0),
        "estimated_allocation_bytes": _estimate_bytes(info),
        "tokenizer_summary": _preflight_tokenizer_signature(info),
    }


def run_comparison(body: Any, *, inspector: Any, loader: Any, workspace_id: str | None = None,
                   active_model_revision: int | None = None, active_model_id: str | None = None,
                   active_state_revision: int | None = None) -> dict[str, Any]:
    """Run two local models sequentially and return the complete comparison payload."""
    opts = parse_compare_request(body)
    model_a = opts["model_a"]
    model_b = opts["model_b"]
    t_all = time.perf_counter()

    infos: dict[str, dict[str, Any]] = {}
    for side, mid in (("a", model_a), ("b", model_b)):
        try:
            info = inspector(mid)
        except CompareError:
            raise
        except Exception as exc:
            raise _convert_loader_error(exc, mid)
        if not info:
            raise _err("not_found", f"local model {mid!r} is not available in this workspace or configured model roots",
                       status=404, reason="unknown_model", side=side, model_id=mid)
        if info.get("compatible") is False:
            reasons = copy.deepcopy(list(info.get("reasons") or []))
            first = reasons[0] if reasons else {"code": "incompatible_model", "message": "checkpoint is incompatible"}
            raise _err("incompatible_model", f"cannot compare incompatible model {mid}: {first.get('message')}",
                       status=409, reason=str(first.get("code") or "incompatible_model"),
                       side=side, model_id=mid, reasons=reasons)
        infos[side] = dict(info)

    budget = int(opts["memory_budget_bytes"])
    meta_a = _describe_model_meta(infos["a"], model_a)
    meta_b = _describe_model_meta(infos["b"], model_b)
    for side, meta in (("a", meta_a), ("b", meta_b)):
        est = int(meta.get("estimated_allocation_bytes") or 0)
        if est > budget:
            raise _err("allocation_limit",
                       f"model {meta['model_id']} estimated allocation {est} bytes exceeds compare memory budget {budget}; it was not loaded",
                       status=413, reason="memory_budget_exceeded", side=side, model_id=meta["model_id"],
                       estimated_allocation_bytes=est, memory_budget_bytes=budget,
                       sequential_policy="two models run sequentially with one resident at a time; budget is checked per model before loading")

    # Early rejection of explicit cross-vocabulary ID subtraction before loading models.
    if opts["token_id_diff_requested"]:
        sig_a = _preflight_tokenizer_signature(infos["a"])
        sig_b = _preflight_tokenizer_signature(infos["b"])
        if sig_a != sig_b:
            raise _err("invalid_request", "cross-vocabulary token-ID subtraction is rejected; token IDs are vocabulary-local",
                       status=400, reason="cross_vocabulary_id_subtraction",
                       models={"a": model_a, "b": model_b},
                       tokenizer_summary={"a": sig_a, "b": sig_b},
                       note="compare models by source spans, rendered role boundaries, UTF-8 byte denominators and declared similarity methods instead")

    # Sequential execution: load/run/release A, then load/run/release B.
    run_a, int_a = _execute_side("a", model_a, opts, loader, 1, meta_a)
    gc.collect()
    run_b, int_b = _execute_side("b", model_b, opts, loader, 2, meta_b)
    gc.collect()

    same_vocab = run_a["identity"]["vocab_signature"] == run_b["identity"]["vocab_signature"]
    if opts["token_id_diff_requested"] and not same_vocab:
        raise _err("invalid_request", "cross-vocabulary token-ID subtraction is rejected; token IDs are vocabulary-local",
                   status=400, reason="cross_vocabulary_id_subtraction",
                   models={"a": model_a, "b": model_b},
                   tokenizer={"a": run_a["identity"]["tokenizer"], "b": run_b["identity"]["tokenizer"]},
                   note="token IDs are vocabulary-local and were never subtracted")

    # Raw view: canonical source content segments independent of each model's template.
    if opts["mode"] == "chat":
        content_text = "\n".join(m["content"] for m in opts["messages"] or [])
        raw_view = {
            "mode": "chat",
            "raw_text": opts["raw_text"],
            "messages": copy.deepcopy(opts["messages"]),
            "source_segments": [
                {"source": f"message:{i}", "role": m["role"], "message_index": i,
                 "start": 0, "end": len(m["content"]), "text": m["content"],
                 "utf8_bytes": len(m["content"].encode("utf-8"))}
                for i, m in enumerate(opts["messages"] or [])
            ],
            "content_text": content_text,
            "content_utf8_bytes": sum(len(m["content"].encode("utf-8")) for m in opts["messages"] or []),
            "labels": {"raw_view": "original user/source content before any model chat template is applied"},
        }
    else:
        raw_text = str(opts["raw_text"] or "")
        raw_view = {
            "mode": "raw",
            "raw_text": raw_text,
            "messages": None,
            "source_segments": [
                {"source": "raw", "role": "raw", "message_index": None, "start": 0,
                 "end": len(raw_text), "text": raw_text, "utf8_bytes": len(raw_text.encode("utf-8"))}
            ] if raw_text else [],
            "content_text": raw_text,
            "content_utf8_bytes": len(raw_text.encode("utf-8")),
            "labels": {"raw_view": "unmodified source text; no chat template was applied"},
        }

    template_aware_view = {
        "a": {
            "rendered_text": run_a["rendered"]["text"],
            "template_kind": run_a["rendered"]["template_kind"],
            "segments": copy.deepcopy(run_a["rendered"]["segments"]),
            "template_spans": copy.deepcopy(run_a["rendered"]["template_spans"]),
            "role_boundaries": copy.deepcopy(run_a["rendered"]["role_boundaries"]),
            "rendered_utf8_bytes": run_a["rendered"]["utf8_bytes"],
            "template_only_utf8_bytes": run_a["rendered"]["template_only_utf8_bytes"],
            "default_system_applied": run_a["rendered"]["default_system_applied"],
            "template_mismatch": run_a["rendered"]["template_mismatch"],
        },
        "b": {
            "rendered_text": run_b["rendered"]["text"],
            "template_kind": run_b["rendered"]["template_kind"],
            "segments": copy.deepcopy(run_b["rendered"]["segments"]),
            "template_spans": copy.deepcopy(run_b["rendered"]["template_spans"]),
            "role_boundaries": copy.deepcopy(run_b["rendered"]["role_boundaries"]),
            "rendered_utf8_bytes": run_b["rendered"]["utf8_bytes"],
            "template_only_utf8_bytes": run_b["rendered"]["template_only_utf8_bytes"],
            "default_system_applied": run_b["rendered"]["default_system_applied"],
            "template_mismatch": run_b["rendered"]["template_mismatch"],
        },
        "same_rendered_text": run_a["rendered"]["text"] == run_b["rendered"]["text"],
        "labels": {"template_view": "each model renders the same source with its own validated chat template"},
    }

    semantic_align = _semantic_alignment(run_a, run_b)
    depth_align = _depth_alignment(run_a, run_b, tolerance=float(opts["depth_tolerance"]))
    prefix = _generated_prefix_alignment(run_a, run_b)
    stop_cmp = _stop_rules_comparison(run_a, run_b, same_vocab)
    hidden_cmp = _compare_hidden(opts["hidden_method"], run_a, run_b, int_a, int_b)
    semantic = _semantic_comparability(run_a, run_b, opts, prefix, stop_cmp)
    differences = _differences_summary(run_a, run_b, opts, prefix, hidden_cmp, semantic, stop_cmp, int_a, int_b)
    total_ms = (time.perf_counter() - t_all) * 1000.0
    execution = _execution_summary(run_a, run_b, opts, total_ms)
    active_rev = int(active_model_revision) if _is_int(active_model_revision) else None
    payload: dict[str, Any] = {
        "ok": True,
        "schema": COMPARE_SCHEMA,
        "version": COMPARE_VERSION,
        "run_id": None,
        "created_at": time.time(),
        "name": opts["name"],
        "workspace_id": workspace_id,
        "model_revision": active_rev,
        "binding": {
            "workspace_id": workspace_id,
            "model_revision": active_rev,
            "active_model_id": active_model_id,
            "state_revision": int(active_state_revision) if _is_int(active_state_revision) else None,
            "compare_is_read_only": True,
            "mutates_live_session": False,
            "mutates_live_weights": False,
            "swaps_active_model": False,
            "live_state_preserved": True,
            "captured_model_fingerprints": {
                "a": run_a["identity"].get("weight_fingerprint"),
                "b": run_b["identity"].get("weight_fingerprint"),
            },
            "labels": {
                "binding": "result is bound to the workspace model_revision, active model id and both checkpoint fingerprints captured at run time",
                "preservation": "comparison loads fresh models sequentially and releases them; the live workspace model/session/cache/revision is untouched",
            },
        },
        "options": {
            "mode": opts["mode"],
            "exclude_template_bytes": bool(opts["exclude_template_bytes"]),
            "max_new_tokens": int(opts["max_new_tokens"]),
            "stop_strings": list(opts["stop_strings"]),
            "synchronize_by": opts["synchronize_by"],
            "hidden_method": opts["hidden_method"],
            "memory_budget_bytes": int(opts["memory_budget_bytes"]),
            "depth_tolerance": float(opts["depth_tolerance"]),
            "token_id_diff_requested": bool(opts["token_id_diff_requested"]),
            "models": {"a": model_a, "b": model_b},
            "raw_text": opts["raw_text"],
            "messages": copy.deepcopy(opts["messages"]),
            "target_text": opts.get("target_text"),
        },
        "models": {"a": meta_a, "b": meta_b},
        "runs": {"a": run_a, "b": run_b},
        "views": {"raw": raw_view, "template_aware": template_aware_view},
        "alignment": {
            "primary": opts["synchronize_by"],
            "semantic_boundary": semantic_align,
            "normalized_depth": depth_align,
        },
        "generated_prefix": prefix,
        "stop_rules_comparison": stop_cmp,
        "hidden_comparison": hidden_cmp,
        "semantic_comparability": semantic,
        "differences": differences,
        "execution": execution,
        "saved": None,
        "reopenable": True,
        "labels": {
            "authoritative": "all logits, teacher-forced losses, hidden states, token offsets and greedy generated tokens are calculated in Python/PyTorch",
            "derived": "bits-per-byte, timing, memory estimates, pooled vectors, alignment maps and differences are derived arithmetic/metadata; sampled randomness is not used",
            "sequential": "two models were loaded and released sequentially; at most one comparison model was resident at a time under the memory budget",
            "state_preservation": "live workspace model, session, cache, weights, interventions and revisions were not mutated",
            "semantic_comparability": "cross-tokenizer and cross-architecture comparisons distinguish shared byte denominators, scoring semantics, template/rendering context and declared hidden similarity",
            "token_ids": "token IDs are vocabulary-local; cross-vocabulary ID subtraction is rejected, never silently computed",
            "ranking": "absolute ranking across incomparable tasks or checkpoints is out of scope; only descriptive differences are reported",
            "reopen": "the comparison payload is owner-private and can be reopened with both model runs serving as independent run records",
        },
    }
    payload = _jsonable(payload)
    payload["digest"] = _json_digest({k: v for k, v in payload.items() if k not in ("digest",)})
    return payload


# --------------------------------------------------------------- owner-private run store
class CompareRunStore:
    """Owner-private persisted comparison records (both runs kept reopenable)."""

    def __init__(self, workspace_dir: str | Path, *, max_records: int | None = None,
                 max_record_bytes: int | None = None):
        self.workspace_dir = Path(workspace_dir)
        env_records = os.environ.get("LAB_MAX_COMPARE_RUNS")
        env_bytes = os.environ.get("LAB_MAX_COMPARE_RECORD_BYTES")
        if max_records is None:
            try:
                max_records = int(env_records) if env_records else DEFAULT_MAX_RECORDS
            except Exception:
                max_records = DEFAULT_MAX_RECORDS
        if max_record_bytes is None:
            try:
                max_record_bytes = int(env_bytes) if env_bytes else DEFAULT_MAX_RECORD_BYTES
            except Exception:
                max_record_bytes = DEFAULT_MAX_RECORD_BYTES
        self.max_records = max(1, int(max_records))
        self.max_record_bytes = max(1024, int(max_record_bytes))
        self.root = self.workspace_dir / "compare"
        self.runs_dir = self.root / "runs"
        self._lock = threading.RLock()

    def _check_dir(self, *, create: bool) -> Path:
        for p in (self.root, self.runs_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "compare run storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                os.chmod(self.root, 0o700)
                self.runs_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(self.runs_dir, 0o700)
            except Exception as exc:
                raise _err("write_failed", f"could not create compare run store: {type(exc).__name__}",
                           status=500, reason="compare_store_failed")
        if not self.runs_dir.is_dir():
            return self.runs_dir
        try:
            root_r = self.workspace_dir.resolve()
            runs_r = self.runs_dir.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve compare run storage", status=409, reason="unsafe_path")
        if runs_r != root_r and root_r not in runs_r.parents:
            raise _err("unsafe_path", "compare run storage escaped the workspace directory", status=409, reason="unsafe_path")
        return self.runs_dir

    def _path(self, run_id: Any) -> Path:
        if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
            raise _err("invalid_request", "invalid compare run id", field="run_id", reason="invalid_run_id")
        return self.runs_dir / f"{run_id}.json"

    def _validate_record(self, record: Any) -> dict[str, Any]:
        if not isinstance(record, Mapping) or record.get("schema") != COMPARE_RUN_SCHEMA \
                or int(record.get("version", 0) or 0) != COMPARE_RUN_VERSION:
            raise _err("corrupt_record", "stored comparison record has an unsupported schema/version",
                       status=409, reason="corrupt_record")
        if not isinstance(record.get("comparison"), Mapping):
            raise _err("corrupt_record", "stored comparison record has no comparison payload",
                       status=409, reason="corrupt_record")
        comp = record["comparison"]
        if comp.get("schema") != COMPARE_SCHEMA or int(comp.get("version", 0) or 0) != COMPARE_VERSION:
            raise _err("corrupt_record", "stored comparison payload schema/version is invalid",
                       status=409, reason="corrupt_record")
        runs = comp.get("runs")
        if not isinstance(runs, Mapping) or not isinstance(runs.get("a"), Mapping) or not isinstance(runs.get("b"), Mapping):
            raise _err("corrupt_record", "stored comparison record is missing one of the two model runs",
                       status=409, reason="corrupt_record", missing_run=True)
        stored_digest = comp.get("digest")
        if isinstance(stored_digest, str) and stored_digest.startswith("sha256:"):
            check = _json_digest({k: v for k, v in comp.items() if k != "digest"})
            if check != stored_digest:
                raise _err("corrupt_record", "stored comparison digest verification failed",
                           status=409, reason="corrupt_record", digest_mismatch=True)
        return dict(record)

    def _load_file(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        if path.is_symlink():
            raise _err("unsafe_path", "comparison record must not be a symlink", status=409, reason="unsafe_path")
        if not path.is_file():
            raise _err("not_found", "comparison run was not found in this workspace", status=404,
                       reason="unknown_run", run_id=run_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except Exception:
            raise _err("not_found", "comparison run could not be read", status=404, reason="unknown_run", run_id=run_id)
        if len(raw.encode("utf-8")) > self.max_record_bytes:
            raise _err("oversized", "stored comparison record exceeds the byte budget", status=413, reason="record_too_large")
        try:
            record = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception:
            raise _err("corrupt_record", "stored comparison record is not valid JSON", status=409,
                       reason="corrupt_record", run_id=run_id)
        rec = self._validate_record(record)
        if rec.get("id") != run_id:
            raise _err("corrupt_record", "stored comparison record id mismatch", status=409,
                       reason="corrupt_record", run_id=run_id)
        return rec

    def _summary(self, record: Mapping[str, Any], *, reopened: Mapping[str, Any] | None = None) -> dict[str, Any]:
        comp = record.get("comparison") or {}
        runs = comp.get("runs") or {}
        out = {
            "ok": True,
            "schema": COMPARE_RUN_SCHEMA,
            "version": COMPARE_RUN_VERSION,
            "id": record.get("id"),
            "run_id": record.get("id"),
            "name": record.get("name", ""),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "model_revision": (comp.get("binding") or {}).get("model_revision"),
            "active_model_id": (comp.get("binding") or {}).get("active_model_id"),
            "models": {
                "a": (comp.get("models") or {}).get("a"),
                "b": (comp.get("models") or {}).get("b"),
            },
            "run_summaries": {
                side: {
                    "model_id": (runs.get(side) or {}).get("model_id"),
                    "identity": copy.deepcopy((runs.get(side) or {}).get("identity")),
                    "scoring_mode": (runs.get(side) or {}).get("scoring_mode"),
                    "teacher_forced": {
                        "nats": ((runs.get(side) or {}).get("teacher_forced") or {}).get("nats"),
                        "bits_per_byte": ((runs.get(side) or {}).get("teacher_forced") or {}).get("bits_per_byte"),
                        "denominator": copy.deepcopy(((runs.get(side) or {}).get("teacher_forced") or {}).get("denominator")),
                    },
                    "stop_reason": ((runs.get(side) or {}).get("stop_rules") or {}).get("stop_reason"),
                } for side in ("a", "b")
            },
            "reopen_supported": True,
            "prompt_included_in_listing": False,
            "privacy": {
                "listing": "list summaries omit prompt text, generated text and full per-token tables; the record is owner-private mode 0600",
            },
        }
        if reopened is not None:
            out["reopened"] = copy.deepcopy(dict(reopened))
        return out

    def _write_atomic(self, run_id: str, record: Mapping[str, Any]) -> None:
        self._check_dir(create=True)
        target = self._path(run_id)
        if target.exists() or target.is_symlink():
            raise _err("conflict", "comparison run id already exists", status=409, reason="run_exists", run_id=run_id)
        data = json.dumps(_jsonable(record), ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(data) > self.max_record_bytes:
            raise _err("oversized", f"comparison record is {len(data)} bytes; limit is {self.max_record_bytes}",
                       status=413, reason="record_too_large", bytes=len(data), max_bytes=self.max_record_bytes)
        try:
            WSMOD._atomic_write(target, data, mode=0o600)
        except Exception as exc:
            raise _err("write_failed", f"could not write comparison record: {type(exc).__name__}",
                       status=500, reason="compare_store_failed")

    def _ids(self) -> list[str]:
        if not self.runs_dir.is_dir() or self.runs_dir.is_symlink():
            return []
        out = []
        try:
            for p in sorted(self.runs_dir.iterdir()):
                if p.is_symlink() or not p.is_file() or p.suffix != ".json":
                    continue
                if _RUN_ID_RE.match(p.stem):
                    out.append(p.stem)
        except Exception:
            return []
        return out

    def list_runs(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for rid in self._ids():
                try:
                    rec = self._load_file(rid)
                except CompareError:
                    continue
                items.append(self._summary(rec))
            items.sort(key=lambda r: float(r.get("created_at") or 0), reverse=True)
            return {
                "ok": True,
                "schema": COMPARE_RUN_SCHEMA,
                "version": COMPARE_RUN_VERSION,
                "runs": items,
                "count": len(items),
                "labels": {
                    "reopen": "every saved comparison keeps both model runs and the full comparison payload in this owner-private workspace store",
                    "prompt_privacy": "list summaries omit prompt and generated text; reopening by the same owner returns the saved result",
                },
            }

    def save_comparison(self, comparison: Mapping[str, Any], *, name: str | None = None,
                        run_id: str | None = None) -> dict[str, Any]:
        if not isinstance(comparison, Mapping):
            raise _err("invalid_request", "comparison payload must be an object", field="comparison")
        comp = copy.deepcopy(dict(comparison))
        if comp.get("schema") != COMPARE_SCHEMA or int(comp.get("version", 0) or 0) != COMPARE_VERSION:
            raise _err("invalid_request", "comparison payload schema/version is invalid", field="comparison")
        runs = comp.get("runs")
        if not isinstance(runs, Mapping) or not isinstance(runs.get("a"), Mapping) or not isinstance(runs.get("b"), Mapping):
            raise _err("invalid_request", "comparison payload must include both model runs", field="comparison")
        rid = run_id
        if rid is None:
            existing = set(self._ids())
            cand = f"cmp-{secrets.token_hex(6)}"
            while cand in existing:
                cand = f"cmp-{secrets.token_hex(6)}"
            rid = cand
        else:
            self._path(rid)
        nm = name if isinstance(name, str) and name.strip() else str(comp.get("name") or "Model comparison")
        nm = nm.strip()[:120]
        if _CTRL_RE.search(nm):
            raise _err("invalid_request", "name contains control characters", field="name")
        now = time.time()
        comp["run_id"] = rid
        comp["name"] = nm
        comp["digest"] = _json_digest({k: v for k, v in comp.items() if k != "digest"})
        record = {
            "schema": COMPARE_RUN_SCHEMA,
            "version": COMPARE_RUN_VERSION,
            "id": rid,
            "name": nm,
            "created_at": now,
            "updated_at": now,
            "binding": copy.deepcopy(comp.get("binding")),
            "models": copy.deepcopy(comp.get("models")),
            "options": copy.deepcopy(comp.get("options")),
            "comparison": comp,
            "digests": {"comparison": comp["digest"]},
            "run_count": 2,
        }
        with self._lock:
            if len(self._ids()) >= self.max_records:
                raise _err("oversized", f"local comparison run limit reached ({self.max_records})",
                           status=413, reason="run_limit", max_records=self.max_records)
            self._write_atomic(rid, record)
            summary = self._summary(self._load_file(rid))
            summary["saved"] = True
            summary["runs_kept"] = ["a", "b"]
            return summary

    def reopen_run(self, run_id: Any, *, current_model_revision: int | None = None,
                   current_active_model_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            record = self._load_file(str(run_id) if isinstance(run_id, str) else "")
            comp = copy.deepcopy(dict(record["comparison"]))
            comp["run_id"] = record["id"]
            comp["name"] = record.get("name", "")
            captured_rev = (comp.get("binding") or {}).get("model_revision")
            stale = (current_model_revision is not None and captured_rev is not None
                     and int(current_model_revision) != int(captured_rev))
            captured_active = (comp.get("binding") or {}).get("active_model_id")
            if current_active_model_id is not None and captured_active is not None \
                    and str(current_active_model_id) != str(captured_active):
                stale = True
            reopened = {
                "run_id": record["id"],
                "supported": True,
                "read_only": True,
                "both_runs_restored": True,
                "runs_restored": ["a", "b"],
                "digest_verified": True,
                "captured_model_revision": captured_rev,
                "captured_active_model_id": captured_active,
                "current_model_revision": current_model_revision,
                "current_active_model_id": current_active_model_id,
                "stale_relative_to_current_workspace": bool(stale),
                "prompt_included": True,
                "live_model_loaded": False,
                "live_state_mutated": False,
                "verification": "both saved model runs (a and b) and the full comparison payload were restored from the owner-private workspace store and digest-verified; no live model swap or session mutation is performed",
                "labels": {
                    "stale": "stale only means the saved workspace model revision/active model differs from the current workspace; captured model fingerprints remain bound to each saved run",
                    "reopen": "each run is reopened from saved authoritative Python results, not recomputed against the live model",
                },
            }
            return {
                "ok": True,
                "schema": COMPARE_RUN_SCHEMA,
                "version": COMPARE_RUN_VERSION,
                "run_id": record["id"],
                "record": self._summary(record),
                "comparison": comp,
                "reopened": reopened,
            }

    def delete_run(self, run_id: Any) -> dict[str, Any]:
        with self._lock:
            path = self._path(run_id)
            if path.is_symlink():
                raise _err("unsafe_path", "refusing to delete a symlinked comparison record", reason="unsafe_path")
            if not path.is_file():
                raise _err("not_found", "comparison run was not found in this workspace", status=404,
                           reason="unknown_run", run_id=run_id)
            path.unlink()
            return {"ok": True, "deleted": True, "run_id": run_id,
                    "schema": COMPARE_RUN_SCHEMA, "version": COMPARE_RUN_VERSION}
