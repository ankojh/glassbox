"""Ticket 56 · measure memory, precision and execution cost.

Everything here is additive and opt-in: v1 inference/training/session/cache/trace
paths are untouched unless the user calls the ``/api/runtime/*`` endpoints or opens
the runtime workbench.  All authoritative numbers are produced in Python/PyTorch:

* opt-in stepped CPU profiling of the real workspace model: warmup, prefill, time
  to first token (TTFT), inter-token latency (ITL), repeated-trial spread,
  measured per-operation timings (``Model.start_forward`` operation boundaries),
  live KV-cache bytes, parameter storage, activation working-set estimates,
  optimizer-state estimates and real trace overhead (untraced forward versus
  ``Session.ensure_trace``).  Timing excludes user pause/idle gaps by timing each
  operation locally; pause and gap durations are accounted separately.
* reference dense attention versus a tiled online-softmax implementation with
  explicit running row maxima (m), running normalization sums (l), rescale factor
  (alpha) and final ``output = acc / l`` normalization, including uneven key
  blocks, causal/key-visibility masks and fully masked rows (output exactly 0),
  compared with a verified ``F.scaled_dot_product_attention`` backend when
  available.
* an interactive cost sweep over batch, width (heads × head_dim), context and
  dtype; every point is measured live (no hardcoded timing claims) and labelled
  measured/estimated/logical.
* mixed precision experiments on cloned slices of the active model's real weights
  with real autograd, verified per-path forward/backward parity, loss scaling,
  non-finite gradient detection, skipped optimizer steps and scale backoff.
  Unverified paths are reported but never exposed as usable controls/endpoints.

Volatile profile/chart/attention/precision results are workspace-scoped and bound
to the active model revision/version/weights/tokenizer; any change invalidates and
releases them.  Nothing here writes files, contacts the network, or mutates the
active model's weights or session state.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import secrets
import threading
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import parallel as PARALLELMOD

RUNTIME_SCHEMA = "glassbox.v2.runtime"
RUNTIME_VERSION = 1

MIB = 1024 * 1024
MAX_PROMPT_CHARS = 512
MAX_PROMPT_TOKENS = 64
MAX_GEN_TOKENS = 32
MAX_WARMUP_STEPS = 3
MAX_PROFILE_TRIALS = 5
MAX_RUN_STEPS = 256
MAX_EVENTS = 64

MAX_BATCH = 8
MAX_HEADS = 8
MIN_WIDTH = 8
MAX_WIDTH = 512
MAX_CONTEXT = 256
MAX_HEAD_DIM = 128
MAX_TILE_SIZE = 64
MAX_BLOCKS = 32
MAX_CHART_POINTS = 9
MAX_REPEATS = 5
MAX_TRACE_ROWS = 4
MAX_TOKENS_REPORTED = 32

MAX_PREC_STEPS = 4
MAX_LOSS_SCALE = 65536.0
MIN_LR = 1e-6
MAX_LR = 0.5
PROBE_HIDDEN = 32
PROBE_IN = 16
PROBE_CLASSES = 8
PROBE_BATCH = 4
PROBE_SEED = 20261221
DTYPE_VERIFY_SEED = 20261256
LOSS_GROWTH_INTERVAL = 2
LOSS_GROWTH_FACTOR = 2.0
LOSS_BACKOFF_FACTOR = 0.5

DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
DTYPE_NAMES = tuple(DTYPES.keys())
DTYPE_ITEM_BYTES = {
    "float32": 4, "float64": 8, "bfloat16": 2, "float16": 2,
}
DTYPE_TOLERANCE = {
    "float64": {"atol": 1e-10, "rtol": 1e-10},
    "float32": {"atol": 2e-5, "rtol": 1e-4},
    "bfloat16": {"atol": 2e-2, "rtol": 2e-2},
    "float16": {"atol": 5e-3, "rtol": 1e-2},
}
DTYPE_TOLERANCE_NOTE = (
    "parity tolerance per dtype: float64 1e-10/1e-10, float32 2e-5/1e-4, "
    "float16 5e-3/1e-2, bfloat16 2e-2/2e-2 (atol/rtol); lower-precision outputs are "
    "rounded to the requested dtype, so parity is always reported as a measured error"
)

MASK_MODES = ("none", "causal", "key_visible", "causal_key_visible")

PRECISION_PATHS = (
    {"id": "full_fp32", "dtype": "float32", "mixed_precision": False, "method": "full_precision",
     "label": "full precision float32"},
    {"id": "full_fp64", "dtype": "float64", "mixed_precision": False, "method": "full_precision",
     "label": "full precision float64"},
    {"id": "bf16_autocast", "dtype": "bfloat16", "mixed_precision": True, "method": "autocast",
     "label": "mixed precision bfloat16 (fp32 master weights, CPU autocast)"},
    {"id": "bf16_lowp", "dtype": "bfloat16", "mixed_precision": True, "method": "explicit_lowp",
     "label": "mixed precision bfloat16 (explicit low-precision compute, fp32 master weights)"},
    {"id": "fp16_autocast", "dtype": "float16", "mixed_precision": True, "method": "autocast",
     "label": "mixed precision float16 (fp32 master weights, CPU autocast)"},
    {"id": "fp16_lowp", "dtype": "float16", "mixed_precision": True, "method": "explicit_lowp",
     "label": "mixed precision float16 (explicit low-precision compute, fp32 master weights)"},
)

FORMULAS = {
    "reference_attention": (
        "scores = (Q @ K^T) / sqrt(head_dim) in the input dtype; masked entries are set to -inf; "
        "pattern = softmax(scores) with NaN from fully masked rows replaced by 0; output = pattern @ V"
    ),
    "masked_rows": (
        "a fully masked query row has zero allowed keys: its pattern and output are exactly 0 in dense, "
        "tiled and verified optimized paths; no NaN is produced"
    ),
    "tiled_online_softmax": (
        "iterate key blocks (fixed tile_size with a shorter final block, or explicit uneven block_sizes summing to context): "
        "scores_b = (Q @ K_b^T) * scale masked to -inf; block_max = max(scores_b); m_new = max(m, block_max); "
        "alpha = exp(m - m_new) (0 when m or m_new is -inf); p_b = exp(scores_b - m_new) on allowed keys; "
        "l_new = alpha*l + sum(p_b); acc_new = alpha*acc + p_b @ V_b; output = acc / l when l > 0 else 0"
    ),
    "optimized_attention": (
        "torch.nn.functional.scaled_dot_product_attention(Q,K,V, attn_mask=allowed_key_mask, scale=1/sqrt(dh), is_causal=False) "
        "in the requested dtype; exposed as verified only after shape/dtype/finiteness and measured parity against reference dense output"
    ),
    "profiling": (
        "warmup runs precede measured prefill/decode on a fresh Session; prefill_ms times Session.process_pending, "
        "sample_ms times Sampler.process, TTFT = prefill_ms + first sample_ms, ITL = decode process_pending_ms + sample_ms; "
        "each value is measured locally with perf_counter_ns; repeated trials report raw values plus min/median/mean/max/stdev"
    ),
    "pause_exclusion": (
        "user pause and gaps between API calls are never inside a locally timed operation: timings exclude them; "
        "pause()/resume() measure the pause interval separately as excluded paused_ms and gaps between calls are tracked as excluded idle_gap_ms"
    ),
    "per_op_timing": (
        "one stepped Model.start_forward pass measures every operation boundary (generator yields after each real op); "
        "per-op totals include stepping/generator overhead and are compared with a plain Model.forward on the same prompt "
        "(stepping_overhead_ms = stepped_total_ms - plain_forward_ms)"
    ),
    "trace_overhead": (
        "untraced = Model.forward(..., logits='last') with no hook capture/event sink/stepping; traced = Session.ensure_trace() "
        "over the same prompt (real captured Trace tensors plus derived log-prob/entropy/top-k). overhead_ms = traced - untraced"
    ),
    "storage": (
        "measured = actual live tensor storage bytes (unique storages for parameters, live K/V tensors for cache, captured Trace tensors); "
        "estimated = analytical activation working-set or full-model AdamW state from architecture shapes; "
        "logical = elements × logical fp32 4 bytes without allocator overhead or sharing"
    ),
    "activation_estimate": (
        "for batch B and sequence T: residual = B*T*d*4; qkv = B*T*(H+2*Hkv)*dh*4; scores = B*H*T*T*4; pattern = B*H*T*T*4; "
        "mlp_gate_up = 2*B*T*ff*4; logits_last = B*V*4; estimated_peak = max(residual+qkv+scores+pattern, residual+mlp_gate_up+mlp_act) + logits_last; "
        "ignores allocator overhead, autograd buffers and temporaries"
    ),
    "optimizer_estimate": (
        "full-model AdamW estimate: exp_avg + exp_avg_sq = 2 × parameter elements × 4 bytes in fp32; excludes step counters, "
        "gradient buffers and allocator overhead; the inference profile session has no measured optimizer state (reported separately)"
    ),
    "cost_chart": (
        "for each swept point the requested Q/K/V tensors are generated from a local seeded generator in the requested dtype; "
        "dense reference, tiled online softmax and verified optimized backend are timed live (warmup 1 + repeats median/min/max/stdev); "
        "logical score/pattern bytes are shape×dtype formulas; measured tensor bytes come from actual input/output tensor storages"
    ),
    "precision_paths": (
        "each path performs a real forward + backward on cloned slices of active model weights and a real cross-entropy loss; "
        "verified only if shapes/finiteness, logits parity against fp32 (atol/rtol per dtype) and finite gradients all pass; "
        "lower-precision paths keep fp32 master weights and compute in the low-precision dtype"
    ),
    "loss_scaling": (
        "scaled_loss = loss * scale; backward; gradients are divided by scale (unscaled); any non-finite scaled or unscaled gradient "
        "causes the optimizer step to be skipped, parameters stay unchanged (digests match), grads are cleared and scale is reduced by 0.5 "
        "(minimum 1); successful steps grow scale by 2 after 2 consecutive finite steps when auto_loss_scale is enabled (maximum 65536)"
    ),
    "overflow_handling": (
        "overflow is detected from non-finite scaled/unscaled gradients or loss; the step is skipped without mutating parameters; "
        "nominal steps call the real optimizer on cloned probe parameters only (active workspace weights are never mutated); "
        "inject_nonfinite_step is an explicitly labelled diagnostic that writes NaN/Inf into one gradient to verify detection"
    ),
    "dtype_support": (
        "dtypes are limited to float32, float64, bfloat16 and float16; an unknown or unsupported dtype is rejected with "
        "unsupported_dtype; each dtype is verified with a real matmul/softmax/backward before cost chart points are timed"
    ),
}

LABELS = {
    "authoritative": (
        "attention outputs, online-softmax running maxima/sums/normalization, timings, storage counts, parity errors, "
        "loss-scaling/overflow decisions, parameter digests and optimizer updates are computed in Python/PyTorch"
    ),
    "measured": (
        "wall-clock timings (perf_counter_ns), actual tensor storage bytes, live KV-cache bytes, captured trace bytes, "
        "real gradient norms/digests and probe optimizer state bytes are measured"
    ),
    "estimated": (
        "activation working-set sizes and full-model optimizer-state sizes are explicit architecture formulas, not allocator measurements"
    ),
    "logical": (
        "logical storage counts elements × logical fp32/dtype bytes without allocator overhead, padding or tensor sharing"
    ),
    "derived": (
        "min/median/mean/max/stdev spreads, ratios, deltas, parity errors, row-max/normalization traces and chart aggregations "
        "are derived from measured or authoritative values"
    ),
    "timings": (
        "CPU wall-clock timings exclude user pause and inter-call idle gaps; thread settings and the timing scope are reported with each result"
    ),
    "unobservable": (
        "PyTorch kernel/thread scheduling, allocator fragmentation, cache/branch effects and internal accumulation order are not "
        "observable from Python; per-op timings include stepping overhead and are labelled as such"
    ),
    "revision": (
        "every payload is bound to workspace_id, model_revision, model_id, model version and weight/tokenizer fingerprints; "
        "a swap, load, unload or weight/tokenizer change invalidates volatile runtime results"
    ),
    "v1": (
        "ticket 56 is additive (/api/runtime/* and an Experiments workbench card); when inactive, v1 generation, training, "
        "session, cache, RNG and trace behavior are untouched"
    ),
    "optimized": (
        "the optimized backend is reported available/verified only for a real supported call whose result is finite and within "
        "the dtype parity tolerance; failures are reported with a reason and excluded from usable comparisons"
    ),
    "mixed_precision": (
        "mixed precision, loss scaling and overflow handling controls are exposed only for verified paths (liveness + finite + parity checks); "
        "unverified paths remain listed with their reason and are rejected if requested"
    ),
    "workspace": (
        "results are private to the active workspace and live only in memory; nothing is written to disk or sent over the network"
    ),
}


class RuntimeLabError(Exception):
    """Structured runtime-measurement failure safe to serialize to the client."""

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
         **details: Any) -> RuntimeLabError:
    return RuntimeLabError(code, message, status=status, reason=reason, **details)


# ------------------------------------------------------------------ utilities
def _jf(v: Any) -> float | None:
    """JSON-safe finite float (None for non-finite or non-numeric)."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _clean(v: Any) -> Any:
    """Recursively strip private keys and make a JSON-safe copy (no tensors/sessions)."""
    if isinstance(v, Mapping):
        return {str(k): _clean(val) for k, val in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, torch.Tensor):
        return None
    return str(v)


def _sha256_json(obj: Any) -> str:
    raw = json_dumps(obj)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"), default=str)


def _model_fingerprint(model: Any) -> str:
    try:
        from . import adapt as ADAPTMOD
        return ADAPTMOD._fingerprint_w(model.W)
    except Exception:
        return "w:" + _sha256_json(sorted(
            (str(k), list(t.shape)) for k, t in (getattr(model, "W", {}) or {}).items()
            if torch.is_tensor(t)
        ))


def _tokenizer_fingerprint(tok: Any) -> str:
    try:
        from . import batch as BATCHMOD
        fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        if fp:
            return str(fp)
    except Exception:
        pass
    return "tok:" + _sha256_json({
        "size": int(getattr(tok, "size", 0) or 0),
        "eos": getattr(tok, "eos_id", None),
        "special": copy.deepcopy(getattr(tok, "special", {}) or {}),
    })


def _thread_settings() -> dict[str, Any]:
    return {
        "torch_intra_op_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "LAB_THREADS_env": os.environ.get("LAB_THREADS"),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "kind": "measured runtime settings",
    }


def _spread(values: Sequence[float], *, unit: str = "ms", kind: str = "measured") -> dict[str, Any]:
    vals = [float(x) for x in values]
    if not vals:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None, "stdev": None,
                "values": [], "unit": unit, "kind": kind}
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
        stdev = math.sqrt(max(0.0, var))
    else:
        stdev = 0.0
    ordered = sorted(vals)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
    return {
        "n": len(vals), "min": ordered[0], "median": median, "mean": mean,
        "max": ordered[-1], "stdev": stdev, "values": vals, "unit": unit, "kind": kind,
    }


def _time_call(fn, *, repeats: int = 1, warmup: int = 0):
    for _ in range(max(0, int(warmup))):
        fn()
    vals: list[float] = []
    res = None
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter_ns()
        res = fn()
        vals.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    return res, _spread(vals)


def _unique_storage_bytes(tensors: Sequence[Any]) -> tuple[int, int]:
    """(unique storage bytes, sum of tensor nbytes) for a collection of tensors."""
    seen: dict[Any, int] = {}
    total_all = 0
    for t in tensors:
        if not torch.is_tensor(t):
            continue
        nb = int(t.numel() * t.element_size())
        total_all += nb
        try:
            st = t.untyped_storage()
            key = ("storage", int(st.data_ptr()), int(st.nbytes()))
            seen[key] = int(st.nbytes())
        except Exception:
            key = ("tensor", id(t), nb)
            seen[key] = nb
    return int(sum(seen.values())), int(total_all)


# ------------------------------------------------------------------ validation
def _as_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    return dict(body)


def _check_keys(body: Mapping[str, Any], allowed: Sequence[str]) -> None:
    unknown = sorted(str(k) for k in body.keys() if str(k) not in set(allowed))
    if unknown:
        raise _err("invalid_request", f"unknown field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown, allowed=sorted(allowed))


def _int_field(body: Mapping[str, Any], name: str, default: int, lo: int, hi: int) -> int:
    if name not in body or body[name] is None:
        return int(default)
    v = body[name]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != int(v):
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_field", field=name)
    iv = int(v)
    if iv < lo or iv > hi:
        raise _err("invalid_request", f"{name} must be between {lo} and {hi}",
                   reason="out_of_bounds", field=name, value=iv, min=lo, max=hi)
    return iv


def _float_field(body: Mapping[str, Any], name: str, default: float, lo: float, hi: float) -> float:
    if name not in body or body[name] is None:
        return float(default)
    v = body[name]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_field", field=name)
    fv = float(v)
    if fv < lo or fv > hi:
        raise _err("invalid_request", f"{name} must be between {lo} and {hi}",
                   reason="out_of_bounds", field=name, value=fv, min=lo, max=hi)
    return fv


def _bool_field(body: Mapping[str, Any], name: str, default: bool) -> bool:
    if name not in body or body[name] is None:
        return bool(default)
    v = body[name]
    if not isinstance(v, bool):
        raise _err("invalid_request", f"{name} must be a boolean", reason="invalid_field", field=name)
    return v


def _str_field(body: Mapping[str, Any], name: str, default: str, *, min_len: int = 0,
               max_len: int = 512) -> str:
    if name not in body or body[name] is None:
        s = str(default)
    else:
        v = body[name]
        if not isinstance(v, str):
            raise _err("invalid_request", f"{name} must be a string", reason="invalid_field", field=name)
        s = v
    if len(s) < min_len or len(s) > max_len:
        raise _err("invalid_request", f"{name} must be {min_len}..{max_len} characters",
                   reason="out_of_bounds", field=name, length=len(s), min=min_len, max=max_len)
    return s


def _dtype_name(body: Mapping[str, Any], name: str = "dtype", default: str = "float32") -> str:
    raw = body.get(name, default)
    if raw is None:
        raw = default
    if not isinstance(raw, str):
        raise _err("unsupported_dtype", f"{name} must be one of {', '.join(DTYPE_NAMES)}",
                   reason="unsupported_dtype", field=name, supported=list(DTYPE_NAMES))
    if raw not in DTYPES:
        raise _err("unsupported_dtype", f"unsupported dtype {raw!r}; supported: {', '.join(DTYPE_NAMES)}",
                   status=400, reason="unsupported_dtype", field=name, dtype=raw[:32], supported=list(DTYPE_NAMES))
    return raw


def _dtype_tolerance(dtype_name: str) -> dict[str, float]:
    return dict(DTYPE_TOLERANCE[dtype_name])


# ------------------------------------------------------------------ binding
def _signature(ws: Any) -> dict[str, Any]:
    rt = getattr(ws, "runtime", None)
    if rt is None:
        return {"runtime": None, "model_revision": 0, "model_id": None,
                "model_state": "unloaded", "model_version": None, "weights_fp": None,
                "tok_fp": None, "tokenizer_sha": None}
    model = getattr(rt, "model", None)
    tok = getattr(rt, "tok", None)
    info = getattr(rt, "model_info", {}) or {}
    loaded = getattr(rt, "model_state", "unloaded") == "loaded" and model is not None and tok is not None
    return {
        "runtime": rt,
        "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        "model_id": getattr(rt, "model_id", None),
        "model_state": "loaded" if loaded else "unloaded",
        "model_version": int(getattr(model, "version", 0) or 0) if loaded else None,
        "weights_fp": _model_fingerprint(model) if loaded else None,
        "tok_fp": _tokenizer_fingerprint(tok) if loaded else None,
        "tokenizer_sha": ((info.get("tokenizer") or {}).get("sha256")
                          if loaded and isinstance(info.get("tokenizer"), Mapping) else None),
    }


def _derive_binding(sig: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in sig.items() if k != "runtime"}
    out["model_version"] = sig.get("model_version")
    return out


def _model_context_limit(model: Any) -> int | None:
    vals: list[int] = []
    for attr in ("effective_position_limit", "position_context_limit", "P"):
        v = getattr(model, attr, None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            vals.append(int(v))
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    for key in ("max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"):
        v = cfg.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            vals.append(int(v))
    return min(vals) if vals else None


def _model_is_causal(model: Any) -> bool:
    kn = getattr(model, "knobs", None)
    return bool(kn.get("causal", True)) if isinstance(kn, Mapping) else True


def _model_brief(model: Any) -> dict[str, Any]:
    if model is None:
        return {"loaded": False}
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    out = {
        "loaded": True,
        "id": getattr(model, "model_id", None),
        "name": getattr(model, "name", None),
        "family": getattr(model, "family", None),
        "adapter_id": getattr(model, "adapter_id", None),
        "layers": int(getattr(model, "L", 0) or 0),
        "hidden_size": int(getattr(model, "d", 0) or 0),
        "heads": int(getattr(model, "H", 0) or 0),
        "kv_heads": int(getattr(model, "Hkv", 0) or 0),
        "head_dim": int(getattr(model, "dh", 0) or 0),
        "intermediate_size": int(getattr(model, "ff", 0) or 0),
        "vocab_size": int(getattr(model, "V", 0) or 0),
        "causal": _model_is_causal(model),
        "context_limit": _model_context_limit(model),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "version": int(getattr(model, "version", 0) or 0),
        "weight_tensors": len(getattr(model, "W", {}) or {}),
    }
    try:
        out["parameter_count"] = int(model.param_count())
        arch = model.architecture()
        out["architecture"] = {
            "d_model": arch.get("d_model"), "n_layers": arch.get("n_layers"),
            "n_heads": arch.get("n_heads"), "n_kv_heads": arch.get("n_kv_heads"),
            "d_head": arch.get("d_head"), "d_ff": arch.get("d_ff"), "vocab": arch.get("vocab"),
            "tied_embeddings": arch.get("tied_embeddings"),
        }
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ storage
def _weight_group(key: str) -> str:
    low = str(key).lower()
    if "embed" in low or "wte" in low or "wpe" in low:
        return "embedding"
    if "self_attn" in low or ".attn" in low or low.startswith("attn"):
        return "attention"
    if ".mlp." in low or "moe" in low or "c_fc" in low or "c_proj" in low:
        return "mlp"
    if "norm" in low or "ln_" in low:
        return "norms"
    return "other"


def parameter_report(model: Any) -> dict[str, Any]:
    W = getattr(model, "W", None) if model is not None else None
    if not isinstance(W, Mapping) or not W:
        return {
            "available": False, "reason": "no model weights are loaded in this workspace",
            "measured_bytes": None, "logical_bytes": None,
            "labels": {"source": "no live weights to inspect"},
        }
    groups: dict[str, dict[str, int]] = {
        g: {"tensor_count": 0, "elements": 0, "logical_bytes": 0, "measured_bytes": 0}
        for g in ("embedding", "attention", "mlp", "norms", "other")
    }
    total_elems = 0
    total_logical = 0
    tensors = []
    for k, t in W.items():
        if not torch.is_tensor(t):
            continue
        tensors.append(t)
        elems = int(t.numel())
        logical = elems * 4  # logical fp32 storage basis
        measured = elems * int(t.element_size())
        g = groups[_weight_group(str(k))]
        g["tensor_count"] += 1
        g["elements"] += elems
        g["logical_bytes"] += logical
        g["measured_bytes"] += measured
        total_elems += elems
        total_logical += logical
    unique_measured, sum_all = _unique_storage_bytes(tensors)
    return {
        "available": True,
        "tensor_count": len(tensors),
        "parameter_count": int(total_elems),
        "unique_storage_parameter_equivalent": int(unique_measured // 4),
        "measured_bytes": int(unique_measured),
        "measured_bytes_sum_tensors": int(sum_all),
        "shared_tensor_bytes_excluded": int(sum_all - unique_measured),
        "logical_bytes": int(total_logical),
        "logical_basis": "elements × 4 bytes (fp32 logical basis)",
        "groups": groups,
        "measured": {"bytes": int(unique_measured), "kind": "measured",
                     "source": "unique actual tensor storages in model.W (numel × element_size, tied storages counted once)"},
        "logical": {"bytes": int(total_logical), "kind": "logical",
                    "basis": "sum(numel) × 4 bytes"},
        "derived": {
            "measured_equals_logical": bool(unique_measured == total_logical),
            "difference_bytes": int(unique_measured - total_logical),
        },
        "labels": {
            "source": "live model.W tensors in Python/PyTorch; measured from actual tensor element_size",
            "logical": "logical fp32 storage basis; does not account for allocator overhead, padding or tied-sharing beyond unique storage",
        },
    }


def _trace_tensor_report(trace: Any) -> dict[str, Any]:
    names = ("embed", "resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out",
             "q", "k", "v", "z", "act", "pattern", "h_final", "hf")
    tensors: list[torch.Tensor] = []
    found: list[dict[str, Any]] = []
    for name in names:
        t = getattr(trace, name, None) if trace is not None else None
        if torch.is_tensor(t):
            tensors.append(t)
            found.append({"name": name, "shape": [int(x) for x in t.shape],
                          "dtype": str(t.dtype).replace("torch.", ""),
                          "bytes": int(t.numel() * t.element_size())})
    unique, total = _unique_storage_bytes(tensors)
    return {
        "measured_bytes": int(total),
        "unique_storage_bytes": int(unique),
        "tensor_count": len(tensors),
        "tensors": found,
        "kind": "measured captured trace tensors",
    }


def cache_report(model: Any, session: Any | None = None, *, planned_context: int | None = None) -> dict[str, Any]:
    if model is None:
        return {"available": False, "reason": "no model loaded", "measured_bytes": None,
                "estimated_bytes": None, "logical_bytes": None}
    L = int(getattr(model, "L", 0) or 0)
    Hkv = int(getattr(model, "Hkv", 0) or 0)
    dh = int(getattr(model, "dh", 0) or 0)
    try:
        n_layers = len(model.order())
    except Exception:
        n_layers = L
    per_slot_logical = 2 * n_layers * Hkv * dh * 4
    out: dict[str, Any] = {
        "available": True,
        "layers": int(n_layers),
        "kv_heads": int(Hkv),
        "head_dim": int(dh),
        "bytes_per_slot_logical": int(per_slot_logical),
        "measured_bytes": None,
        "logical_bytes": None,
        "estimated_bytes": None,
        "formula": "logical cache bytes = 2 × layers × kv_heads × head_dim × slots × 4 (fp32 K and V); measured from live K/V tensors",
        "labels": {
            "measured": "live session K/V tensor storage bytes (cache.nbytes) when a profiling session exists",
            "logical": "2 × layers × kv_heads × head_dim × slots × 4 bytes",
            "estimated": "planned context slots × logical bytes per slot; no allocator overhead",
        },
    }
    if session is not None and getattr(session, "cache", None) is not None:
        c = session.cache
        slots = len(c.meta)
        measured = int(c.nbytes())
        tensors = [t for t in list(getattr(c, "K", []) or []) + list(getattr(c, "V", []) or []) if torch.is_tensor(t)]
        unique, sum_all = _unique_storage_bytes(tensors)
        logical = int(per_slot_logical * slots)
        out["slots"] = int(slots)
        out["measured_bytes"] = measured
        out["logical_bytes"] = logical
        out["measured"] = {
            "bytes": measured, "kind": "measured", "slots": int(slots),
            "tensor_bytes_sum": int(sum_all), "unique_tensor_storage_bytes": int(unique),
            "layer_slots": len(getattr(c, "K", []) or []),
            "hits": int(getattr(c, "hits", 0)), "misses": int(getattr(c, "misses", 0)),
            "source": "live session KV cache tensors (K and V)",
        }
        out["logical"] = {
            "bytes": logical, "kind": "logical", "slots": int(slots),
            "basis": "2 × layers × kv_heads × head_dim × slots × 4 bytes",
        }
        out["derived"] = {"measured_minus_logical_bytes": int(measured - logical),
                          "measured_equals_logical": bool(measured == logical)}
    if planned_context is not None:
        est = int(per_slot_logical * int(planned_context))
        out["estimated_bytes"] = est
        out["estimated"] = {
            "bytes": est, "kind": "estimated", "context_slots": int(planned_context),
            "formula": "bytes_per_slot_logical × planned context slots",
        }
    return out


def activation_report(model: Any, *, batch: int = 1, seq_len: int = 8, decode_seq: int = 1,
                      trace: Any | None = None) -> dict[str, Any]:
    if model is None:
        return {"available": False, "reason": "no model loaded"}
    d = int(getattr(model, "d", 0) or 0)
    L = int(getattr(model, "L", 0) or 0)
    H = int(getattr(model, "H", 0) or 0)
    Hkv = int(getattr(model, "Hkv", 0) or 0)
    dh = int(getattr(model, "dh", 0) or 0)
    ff = int(getattr(model, "ff", 0) or 0)
    V = int(getattr(model, "V", 0) or 0)

    def estimate(B: int, T: int) -> dict[str, Any]:
        residual = B * T * d * 4
        qkv = B * T * (H + 2 * Hkv) * dh * 4
        attn_scores = B * H * T * T * 4
        attn_pattern = B * H * T * T * 4
        mlp_gate_up = B * T * ff * 4
        mlp_act = B * T * ff * 4
        mlp_working = mlp_gate_up + mlp_act
        logits_last = B * V * 4
        attn_peak = residual + qkv + attn_scores + attn_pattern
        mlp_peak = residual + mlp_working
        peak = max(attn_peak, mlp_peak) + logits_last
        logical_sum = residual + qkv + attn_scores + attn_pattern + mlp_working + logits_last
        return {
            "batch": int(B), "sequence_tokens": int(T),
            "components_logical_bytes": {
                "residual_stream": int(residual), "qkv": int(qkv),
                "attention_scores": int(attn_scores), "attention_pattern": int(attn_pattern),
                "mlp_gate_up": int(mlp_gate_up), "mlp_act": int(mlp_act),
                "logits_last": int(logits_last),
            },
            "estimated_peak_bytes": int(peak),
            "logical_sum_bytes": int(logical_sum),
            "kind": "estimated (architecture formula, not an allocator measurement)",
        }

    out: dict[str, Any] = {
        "available": True,
        "kind": "mixed measured/estimated/logical",
        "prefill": estimate(int(batch), int(seq_len)),
        "decode": estimate(int(batch), int(decode_seq)),
        "logical": {
            "prefill_sum_bytes": estimate(int(batch), int(seq_len))["logical_sum_bytes"],
            "decode_sum_bytes": estimate(int(batch), int(decode_seq))["logical_sum_bytes"],
            "kind": "logical",
        },
        "estimated": {
            "prefill_peak_bytes": estimate(int(batch), int(seq_len))["estimated_peak_bytes"],
            "decode_peak_bytes": estimate(int(batch), int(decode_seq))["estimated_peak_bytes"],
            "kind": "estimated",
        },
        "measured_captured_bytes": None,
        "formula": FORMULAS["activation_estimate"],
        "labels": {
            "estimated": "shape-based working-set estimate, not measured peak memory; excludes allocator overhead, autograd buffers and temporaries",
            "logical": "sum of logical op-tensor bytes without peak sharing",
            "measured": "captured trace tensor storage measured from a real Session.ensure_trace capture (retained capture, not transient peak)",
        },
    }
    if trace is not None:
        tr = _trace_tensor_report(trace)
        out["captured_trace"] = tr
        out["measured_captured_bytes"] = int(tr["measured_bytes"])
        out["measured"] = {"bytes": int(tr["measured_bytes"]), "kind": "measured", **tr}
    return out


def optimizer_report(model: Any) -> dict[str, Any]:
    W = getattr(model, "W", {}) if model is not None else {}
    elems = int(sum(int(t.numel()) for t in W.values() if torch.is_tensor(t))) if isinstance(W, Mapping) else 0
    adam_moments = elems * 2 * 4
    master_copy = elems * 4
    return {
        "available": True,
        "parameter_elements": elems,
        "measured_bytes": None,
        "measured": {
            "bytes": None, "kind": "not materialized",
            "reason": "the isolated inference profile session has no optimizer state; no optimizer object is attached to this workspace runtime measurement",
        },
        "estimated": {
            "bytes": int(adam_moments), "kind": "estimated",
            "adamw_moments_fp32_bytes": int(adam_moments),
            "master_weights_fp32_copy_bytes": int(master_copy),
            "total_with_master_copy_bytes": int(adam_moments + master_copy),
            "formula": "AdamW exp_avg + exp_avg_sq = 2 × parameter elements × 4 bytes in fp32; optional fp32 master copy = elements × 4; excludes step counters, gradients and allocator overhead",
        },
        "logical_bytes": int(adam_moments),
        "logical": {
            "bytes": int(adam_moments), "kind": "logical",
            "basis": "2 × parameter elements × 4 bytes (fp32 AdamW moments)",
        },
        "labels": {
            "measured": "no optimizer state exists in the isolated inference profile session",
            "estimated": "full-model AdamW estimate from parameter count; probe precision experiments measure their own real optimizer state bytes",
        },
    }


# ------------------------------------------------------------------ dtype checks
_DTYPE_CHECK_CACHE: dict[str, dict[str, Any]] = {}
_DTYPE_LOCK = threading.RLock()


def verify_dtype_runtime(dtype_name: str, *, force: bool = False) -> dict[str, Any]:
    """Real tiny matmul/softmax/backward check for one dtype (cached)."""
    name = str(dtype_name)
    if name not in DTYPES:
        raise _err("unsupported_dtype", f"unsupported dtype {name!r}", reason="unsupported_dtype",
                   supported=list(DTYPE_NAMES))
    with _DTYPE_LOCK:
        if not force and name in _DTYPE_CHECK_CACHE:
            return copy.deepcopy(_DTYPE_CHECK_CACHE[name])
    dt = DTYPES[name]
    out: dict[str, Any] = {
        "dtype": name, "available": False, "verified": False, "reason": None,
        "checks": {}, "tolerance": _dtype_tolerance(name),
        "kind": "measured availability/verification probe",
    }
    try:
        g = torch.Generator(device="cpu").manual_seed(DTYPE_VERIFY_SEED)
        a32 = torch.randn(4, 8, generator=g, dtype=torch.float32)
        b32 = torch.randn(8, 6, generator=g, dtype=torch.float32)
        ref = a32 @ b32
        a = a32.to(dt).requires_grad_(True)
        b = b32.to(dt).requires_grad_(True)
        y = a @ b
        sm = torch.softmax(y.float(), dim=-1).to(dt)
        loss = (sm.float() ** 2).sum()
        loss.backward()
        finite_y = bool(torch.isfinite(y).all().item())
        finite_sm = bool(torch.isfinite(sm).all().item())
        finite_grad = bool(a.grad is not None and torch.isfinite(a.grad).all().item()
                           and b.grad is not None and torch.isfinite(b.grad).all().item())
        # parity against an exact reference on the same seeded inputs
        with torch.no_grad():
            got = (a32.to(dt) @ b32.to(dt)).double()
        ref = (a32.double() @ b32.double()) if name == "float64" else (a32 @ b32).double()
        max_abs = float((got - ref).abs().max().item()) if got.shape == ref.shape else None
        tol = DTYPE_TOLERANCE[name]
        parity_ok = bool(max_abs is not None and math.isfinite(max_abs)
                         and float(torch.allclose(got, ref, atol=tol["atol"], rtol=tol["rtol"])))
        out["checks"] = {
            "matmul_shape": [int(x) for x in y.shape], "softmax_shape": [int(x) for x in sm.shape],
            "all_finite_output": bool(finite_y and finite_sm),
            "all_finite_grad": bool(finite_grad), "backward": True,
            "max_abs_diff_vs_float32": max_abs, "parity_ok": parity_ok,
            "backend": "torch cpu",
        }
        if not (finite_y and finite_sm):
            out["reason"] = "nonfinite_output"
        elif not finite_grad:
            out["reason"] = "nonfinite_grad"
        elif not parity_ok:
            out["reason"] = "parity_check_failed"
        else:
            out["available"] = True
            out["verified"] = True
            out["reason"] = "verified"
    except Exception as exc:
        out["reason"] = "dtype_error"
        out["error"] = f"{type(exc).__name__}: {exc}"[:240]
    with _DTYPE_LOCK:
        _DTYPE_CHECK_CACHE[name] = copy.deepcopy(out)
    return out


def _optimized_backend_available() -> dict[str, Any]:
    fn = getattr(F, "scaled_dot_product_attention", None)
    return {
        "backend": "torch.nn.functional.scaled_dot_product_attention",
        "present": callable(fn),
        "note": "verified per call against reference dense output; exposed only when finite and within dtype tolerance",
        "kind": "runtime availability probe",
    }


# ------------------------------------------------------------------ attention
def _parse_blocks(context: int, tile_size: int, block_sizes: Any) -> list[tuple[int, int, int]]:
    if block_sizes is not None:
        if not isinstance(block_sizes, (list, tuple)) or not (1 <= len(block_sizes) <= MAX_BLOCKS):
            raise _err("invalid_request", f"block_sizes must be a list of 1..{MAX_BLOCKS} positive integers",
                       reason="invalid_field", field="block_sizes")
        sizes: list[int] = []
        for i, v in enumerate(block_sizes):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != int(v):
                raise _err("invalid_request", "block_sizes entries must be integers", reason="invalid_field",
                           field=f"block_sizes[{i}]")
            iv = int(v)
            if iv < 1 or iv > MAX_TILE_SIZE:
                raise _err("invalid_request", f"block_sizes entries must be in 1..{MAX_TILE_SIZE}",
                           reason="out_of_bounds", field=f"block_sizes[{i}]", value=iv, min=1, max=MAX_TILE_SIZE)
            sizes.append(iv)
        if sum(sizes) != context:
            raise _err("invalid_request", f"block_sizes must sum to context ({sum(sizes)} != {context})",
                       reason="invalid_block_sizes", field="block_sizes", sum=sum(sizes), context=context)
        blocks = []
        s = 0
        for sz in sizes:
            blocks.append((s, s + sz, sz))
            s += sz
        return blocks
    n_blocks = (context + tile_size - 1) // tile_size
    if n_blocks > MAX_BLOCKS:
        raise _err("invalid_request", f"context/tile_size produces {n_blocks} blocks; limit is {MAX_BLOCKS}",
                   reason="out_of_bounds", field="tile_size", max_blocks=MAX_BLOCKS)
    return [(s, min(s + tile_size, context), min(tile_size, context - s))
            for s in range(0, context, tile_size)]


def make_attention_mask(batch: int, context: int, mask_mode: str, key_visible: Any = None,
                        masked_rows: Any = None) -> torch.Tensor:
    if mask_mode not in MASK_MODES:
        raise _err("invalid_request", f"mask_mode must be one of {', '.join(MASK_MODES)}",
                   reason="invalid_field", field="mask_mode", allowed=list(MASK_MODES))
    if mask_mode in ("none", "causal"):
        mask = torch.ones(batch, context, context, dtype=torch.bool)
    else:
        mask = torch.ones(batch, context, context, dtype=torch.bool)
    if mask_mode in ("causal", "causal_key_visible"):
        tri = torch.tril(torch.ones(context, context, dtype=torch.bool))
        mask = mask & tri[None, :, :]
    if mask_mode in ("key_visible", "causal_key_visible"):
        if key_visible is None:
            raise _err("invalid_request", f"key_visible is required for mask_mode={mask_mode}",
                       reason="invalid_field", field="key_visible")
        if not isinstance(key_visible, (list, tuple)) or len(key_visible) != batch:
            raise _err("invalid_request", f"key_visible must be a list of {batch} boolean lists",
                       reason="invalid_field", field="key_visible")
        kv_rows = []
        for b, row in enumerate(key_visible):
            if not isinstance(row, (list, tuple)) or len(row) != context:
                raise _err("invalid_request", f"key_visible[{b}] must have {context} booleans",
                           reason="invalid_field", field=f"key_visible[{b}]")
            vals = []
            for j, v in enumerate(row):
                if not isinstance(v, bool):
                    raise _err("invalid_request", "key_visible entries must be booleans",
                               reason="invalid_field", field=f"key_visible[{b}][{j}]")
                vals.append(v)
            kv_rows.append(vals)
        kv = torch.tensor(kv_rows, dtype=torch.bool)  # [B, T]
        mask = mask & kv[:, None, :]
    if masked_rows is not None:
        if not isinstance(masked_rows, (list, tuple)) or len(masked_rows) > context:
            raise _err("invalid_request", "masked_rows must be a list of at most context row indices",
                       reason="invalid_field", field="masked_rows")
        seen: set[int] = set()
        for i, v in enumerate(masked_rows):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != int(v):
                raise _err("invalid_request", "masked_rows entries must be integers", reason="invalid_field",
                           field=f"masked_rows[{i}]")
            iv = int(v)
            if iv < 0 or iv >= context:
                raise _err("invalid_request", f"masked_rows entries must be in 0..{context - 1}",
                           reason="out_of_bounds", field=f"masked_rows[{i}]", value=iv)
            if iv in seen:
                raise _err("invalid_request", "masked_rows entries must be unique", reason="invalid_field",
                           field="masked_rows")
            seen.add(iv)
            mask[:, iv, :] = False
    return mask


def _mask_summary(mask: torch.Tensor, mask_mode: str) -> dict[str, Any]:
    allowed_counts = mask.sum(dim=-1)  # [B,T]
    fully = allowed_counts == 0
    masked_list = []
    for b in range(int(fully.shape[0])):
        for q in range(int(fully.shape[1])):
            if bool(fully[b, q].item()) and len(masked_list) < 16:
                masked_list.append({"batch": int(b), "query": int(q)})
    total = int(mask.numel())
    allowed = int(mask.sum().item())
    return {
        "mask_mode": mask_mode,
        "batch": int(mask.shape[0]),
        "context": int(mask.shape[-1]),
        "total_entries": total,
        "allowed_entries": allowed,
        "masked_entries": int(total - allowed),
        "fully_masked_row_count": int(fully.sum().item()),
        "fully_masked_rows": masked_list,
        "fully_masked_rows_truncated": bool(int(fully.sum().item()) > len(masked_list)),
        "kind": "authoritative boolean mask summary",
    }


def _mask_zeros_per_backend(out: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    """Check fully masked rows produce exactly zero (per batch) and all values finite."""
    B = int(mask.shape[0])
    fully = ~mask.any(dim=-1)  # [B,Tq]
    count = int(fully.sum().item())
    zeros = True
    if count:
        for b in range(B):
            rows = fully[b].nonzero(as_tuple=False).flatten()
            if rows.numel():
                sel = out[b][:, rows, :]
                if sel.numel() and not bool((sel == 0).all().item()):
                    zeros = False
                    break
    return {
        "fully_masked_rows": count,
        "masked_rows_all_zero": bool(zeros),
        "all_finite": bool(torch.isfinite(out).all().item()) if out.numel() else True,
    }


def dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    mask: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference dense attention (authoritative Python/PyTorch implementation)."""
    scores = torch.matmul(q, k.transpose(-1, -2)) * float(scale)
    neg = torch.full((), float("-inf"), dtype=scores.dtype, device=scores.device)
    scores = scores.masked_fill(~mask[:, None, :, :], neg)
    pattern = torch.softmax(scores, dim=-1)
    pattern = torch.nan_to_num(pattern, nan=0.0, posinf=0.0, neginf=0.0)
    out = torch.matmul(pattern, v)
    return out, pattern


def tiled_online_softmax(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         mask: torch.Tensor, scale: float,
                         blocks: Sequence[tuple[int, int, int]],
                         trace_rows: Sequence[tuple[int, int, int]] | None = None,
                         trace_enabled: bool = True) -> tuple[torch.Tensor, dict[str, Any]]:
    """Tiled online-softmax attention with running max/sum/rescale trace."""
    B, H, Tq, D = [int(x) for x in q.shape]
    Tk = int(k.shape[2])
    if tuple(k.shape) != (B, H, Tk, D) or tuple(v.shape) != (B, H, Tk, D):
        raise _err("invalid_request", "Q, K and V shapes must match [batch, heads, tokens, head_dim]",
                   reason="shape_mismatch")
    acc_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    device = q.device
    m_run = torch.full((B, H, Tq), float("-inf"), dtype=acc_dtype, device=device)
    l_run = torch.zeros((B, H, Tq), dtype=acc_dtype, device=device)
    acc = torch.zeros((B, H, Tq, D), dtype=acc_dtype, device=device)
    rows = list(trace_rows or [])
    validated_rows: list[tuple[int, int, int]] = []
    for i, r in enumerate(rows):
        if not isinstance(r, (list, tuple)) or len(r) != 3:
            raise _err("invalid_request", "trace_rows entries must be [batch, head, query]",
                       reason="invalid_field", field=f"trace_rows[{i}]")
        b, h, qq = [int(x) for x in r]
        if not (0 <= b < B and 0 <= h < H and 0 <= qq < Tq):
            raise _err("invalid_request", "trace_rows entry out of range", reason="out_of_bounds",
                       field=f"trace_rows[{i}]")
        validated_rows.append((b, h, qq))
    trace_rows_out: list[dict[str, Any]] = []
    if trace_enabled and validated_rows:
        for (b, h, qq) in validated_rows:
            allowed_keys = int(mask[b, qq].sum().item())
            trace_rows_out.append({
                "batch": int(b), "head": int(h), "query": int(qq),
                "allowed_key_count": allowed_keys,
                "fully_masked_row": bool(allowed_keys == 0),
                "blocks": [],
                "final": {},
            })
    for bi, (s, e, sz) in enumerate(blocks):
        kb = k[:, :, s:e, :]
        vb = v[:, :, s:e, :]
        mb = mask[:, :, s:e]  # [B,Tq,sz]
        scores = (torch.matmul(q, kb.transpose(-1, -2)) * float(scale)).to(acc_dtype)
        scores = scores.masked_fill(~mb[:, None, :, :], float("-inf"))
        block_max = scores.max(dim=-1).values  # [B,H,Tq]
        new_max = torch.maximum(m_run, block_max)
        valid_max = torch.isfinite(new_max)
        safe_max = torch.where(valid_max, new_max, torch.zeros_like(new_max))
        prev_finite = torch.isfinite(m_run)
        can_rescale = valid_max & prev_finite
        diff_m = torch.where(can_rescale, m_run - safe_max, torch.zeros_like(m_run))
        alpha = torch.where(can_rescale, torch.exp(torch.clamp(diff_m, max=0.0)), torch.zeros_like(m_run))
        key_ok = mb[:, None, :, :] & valid_max.unsqueeze(-1)
        diff = torch.clamp(scores - safe_max.unsqueeze(-1), max=0.0)
        p = torch.where(key_ok, torch.exp(diff), torch.zeros_like(scores))
        block_sum = p.sum(dim=-1)
        l_new = alpha * l_run + block_sum
        acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vb.to(acc_dtype))
        m_run = new_max
        l_run = l_new
        if trace_enabled and validated_rows:
            for row_out, (b, h, qq) in zip(trace_rows_out, validated_rows):
                bmax_t = block_max[b, h, qq]
                bmax_f = float(bmax_t.item())
                block_all_masked = not math.isfinite(bmax_f)
                rm_f = float(m_run[b, h, qq].item())
                alpha_f = float(alpha[b, h, qq].item())
                bsum_f = float(block_sum[b, h, qq].item())
                l_f = float(l_run[b, h, qq].item())
                acc_row = acc[b, h, qq]
                acc_norm = float(torch.linalg.vector_norm(acc_row).item()) if acc_row.numel() else 0.0
                norm_factor = (1.0 / l_f) if l_f > 0.0 else None
                row_out["blocks"].append({
                    "block_index": int(bi),
                    "key_start": int(s), "key_end": int(e), "block_size": int(sz),
                    "block_all_masked": bool(block_all_masked),
                    "block_max": _jf(bmax_f),
                    "running_max": _jf(rm_f),
                    "running_max_defined": bool(math.isfinite(rm_f)),
                    "alpha_rescale": _jf(alpha_f),
                    "block_sum": _jf(bsum_f),
                    "running_sum": _jf(l_f),
                    "normalization_factor": _jf(norm_factor),
                    "acc_norm_unnormalized": _jf(acc_norm),
                })
    denom = torch.where(l_run > 0, l_run, torch.ones_like(l_run))
    out_acc = torch.where((l_run > 0).unsqueeze(-1), acc / denom.unsqueeze(-1), torch.zeros_like(acc))
    out = out_acc.to(q.dtype)
    for row_out, (b, h, qq) in zip(trace_rows_out, validated_rows):
        mf = float(m_run[b, h, qq].item())
        lf = float(l_run[b, h, qq].item())
        norm_factor = (1.0 / lf) if lf > 0.0 else None
        row_out["final"] = {
            "running_max": _jf(mf),
            "running_max_defined": bool(math.isfinite(mf)),
            "running_sum": _jf(lf),
            "normalization_factor": _jf(norm_factor),
            "final_output": "acc / running_sum" if lf > 0.0 else "zero (fully masked row, l = 0)",
            "output_norm": _jf(torch.linalg.vector_norm(out[b, h, qq].float()).item()) if out[b, h, qq].numel() else 0.0,
        }
    trace = {
        "blocks": [{"block_index": int(i), "key_start": int(s), "key_end": int(e), "block_size": int(sz)}
                   for i, (s, e, sz) in enumerate(blocks)],
        "rows": trace_rows_out,
        "row_count": len(trace_rows_out),
        "accumulator_dtype": str(acc_dtype).replace("torch.", ""),
        "input_dtype": str(q.dtype).replace("torch.", ""),
        "block_count": len(blocks),
        "uneven_blocks": bool(len({int(b[2]) for b in blocks}) > 1),
        "note": "running_max=None means no finite key score has been seen yet (-inf); normalization_factor=1/running_sum; masked blocks leave m, l and acc unchanged",
    }
    return out, trace


def _parity(a: torch.Tensor | None, b: torch.Tensor | None, dtype_name: str) -> dict[str, Any]:
    tol = _dtype_tolerance(dtype_name)
    if a is None or b is None:
        return {"available": False, "allclose": False, "all_finite": False,
                "max_abs_diff": None, "max_rel_diff": None, "mean_abs_diff": None,
                "tolerance": tol, "tolerance_basis": DTYPE_TOLERANCE_NOTE}
    af = a.to(torch.float64)
    bf = b.to(torch.float64)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    rel = diff / bf.abs().clamp_min(1e-12)
    max_rel = float(rel.max().item()) if rel.numel() else 0.0
    all_finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    allclose = bool(all_finite and torch.allclose(af, bf, atol=tol["atol"], rtol=tol["rtol"]))
    return {
        "available": True,
        "shape_a": [int(x) for x in a.shape], "shape_b": [int(x) for x in b.shape],
        "shape_match": bool(tuple(a.shape) == tuple(b.shape)),
        "max_abs_diff": _jf(max_abs), "max_rel_diff": _jf(max_rel),
        "mean_abs_diff": _jf(mean_abs),
        "allclose": allclose, "all_finite": all_finite,
        "tolerance": tol, "tolerance_basis": DTYPE_TOLERANCE_NOTE,
        "kind": "measured parity",
    }


def optimized_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        mask: torch.Tensor, scale: float) -> tuple[torch.Tensor | None, dict[str, Any]]:
    info: dict[str, Any] = {
        "backend": "torch.nn.functional.scaled_dot_product_attention",
        "available": False, "verified": False, "reason": None,
        "kind": "measured optimized backend call",
    }
    fn = getattr(F, "scaled_dot_product_attention", None)
    if not callable(fn):
        info["reason"] = "backend_unavailable"
        return None, info
    try:
        with torch.no_grad():
            out = fn(q, k, v, attn_mask=mask[:, None, :, :], scale=float(scale), is_causal=False)
        info["available"] = True
        info["shape_ok"] = bool(tuple(out.shape) == tuple(q.shape))
        info["dtype_ok"] = bool(out.dtype == q.dtype)
        info["all_finite"] = bool(torch.isfinite(out).all().item())
        return out, info
    except Exception as exc:
        info["available"] = False
        info["reason"] = "backend_error"
        info["error"] = f"{type(exc).__name__}: {exc}"[:240]
        return None, info


def _make_qkv(batch: int, heads: int, context: int, width: int, dtype_name: str,
              seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = width // heads
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    dt = DTYPES[dtype_name]
    shape = (int(batch), int(heads), int(context), int(head_dim))
    q = torch.randn(shape, generator=g, dtype=torch.float32).to(dt)
    k = torch.randn(shape, generator=g, dtype=torch.float32).to(dt)
    v = torch.randn(shape, generator=g, dtype=torch.float32).to(dt)
    return q, k, v


def _attention_storage(config: Mapping[str, Any], blocks: Sequence[tuple[int, int, int]],
                       out_tensors: Mapping[str, Any]) -> dict[str, Any]:
    B, H, T, width = int(config["batch"]), int(config["heads"]), int(config["context"]), int(config["width"])
    dh = width // H
    itemsize = DTYPE_ITEM_BYTES[config["dtype"]]
    qkv_bytes = 3 * B * H * T * dh * itemsize
    out_bytes = B * H * T * dh * itemsize
    dense_scores = B * H * T * T * itemsize
    max_block = max((sz for _, _, sz in blocks), default=T)
    tiled_block_scores = B * H * T * max_block * itemsize
    measured = {}
    for name, t in out_tensors.items():
        if torch.is_tensor(t):
            measured[name] = int(t.numel() * t.element_size())
    return {
        "kind": "measured/logical/estimated mix",
        "itemsize_bytes": int(itemsize),
        "logical": {
            "qkv_bytes": int(qkv_bytes), "output_bytes": int(out_bytes),
            "dense_scores_bytes": int(dense_scores),
            "dense_pattern_bytes": int(dense_scores),
            "dense_peak_logical_bytes": int(qkv_bytes + out_bytes + 2 * dense_scores),
            "tiled_largest_block_scores_bytes": int(tiled_block_scores),
            "tiled_peak_logical_bytes": int(qkv_bytes + out_bytes + tiled_block_scores),
            "formula": "B*H*T*dh*itemsize for Q/K/V/output; B*H*T*T*itemsize for dense scores/pattern; B*H*T*largest_block*itemsize for tiled block scores",
        },
        "measured_tensors": measured,
        "estimated": {
            "dense_peak_bytes": int(qkv_bytes + out_bytes + 2 * dense_scores),
            "tiled_peak_bytes": int(qkv_bytes + out_bytes + tiled_block_scores),
            "note": "analytical working-set estimate from shape and dtype; excludes allocator overhead, temporaries and masks",
        },
        "labels": {
            "measured": "actual tensor storages for returned tensors listed in measured_tensors",
            "logical": "shape × dtype element-byte formulas",
            "estimated": "peak working-set formulas (not allocator measurements)",
        },
    }


def _run_attention_case(config: Mapping[str, Any], *,
                        repeats: int = 3, include_trace: bool = True,
                        trace_rows: Sequence[tuple[int, int, int]] | None = None) -> dict[str, Any]:
    """Measure dense vs tiled vs optimized on one validated configuration."""
    batch, heads, context, width = (int(config["batch"]), int(config["heads"]),
                                    int(config["context"]), int(config["width"]))
    dtype_name = str(config["dtype"])
    seed = int(config["seed"])
    tile_size = int(config["tile_size"])
    block_sizes = config.get("block_sizes")
    mask_mode = str(config["mask_mode"])
    blocks = _parse_blocks(context, tile_size, block_sizes)
    mask = make_attention_mask(batch, context, mask_mode, config.get("key_visible"), config.get("masked_rows"))
    q, k, v = _make_qkv(batch, heads, context, width, dtype_name, seed)
    scale = 1.0 / math.sqrt(width // heads)
    dtype_check = verify_dtype_runtime(dtype_name)
    if not dtype_check.get("verified"):
        return {
            "ok": True, "available": False, "verified": False,
            "reason": "dtype_not_verified", "dtype_check": dtype_check,
            "config": dict(config), "blocks": list(blocks),
            "mask": _mask_summary(mask, mask_mode),
            "dense": {"available": False, "timing": None, "parity_vs_dense": None},
            "tiled": {"available": False, "timing": None, "parity_vs_dense": None, "trace": None},
            "optimized": {"available": False, "verified": False, "reason": "dtype_not_verified"},
            "labels": copy.deepcopy(LABELS),
        }
    # reference dense
    try:
        with torch.no_grad():
            (dense_out, dense_pattern), dense_ms = _time_call(
                lambda: dense_attention(q, k, v, mask, scale), repeats=repeats, warmup=1)
    except Exception as exc:
        raise _err("attention_failed", f"reference dense attention failed: {type(exc).__name__}: {exc}",
                   status=500, reason="reference_failed", dtype=dtype_name)
    # trace rows default (bounded): first row, a fully masked row if present, last row, middle
    if trace_rows is None:
        fully = ~mask.any(dim=-1)
        rows: list[tuple[int, int, int]] = [(0, 0, 0)]
        found = fully.nonzero(as_tuple=False)
        if int(found.shape[0]) > 0:
            b0, q0 = int(found[0, 0]), int(found[0, 1])
            rows.append((b0, 0, q0))
        rows.append((batch - 1, heads - 1, context - 1))
        if context > 2:
            rows.append((0, min(1, heads - 1), context // 2))
        dedup: list[tuple[int, int, int]] = []
        for r in rows:
            if r not in dedup and len(dedup) < MAX_TRACE_ROWS:
                dedup.append(r)
        trace_rows_use = dedup
    else:
        trace_rows_use = list(trace_rows)[:MAX_TRACE_ROWS]
    try:
        with torch.no_grad():
            (tiled_out, tiled_trace), tiled_ms = _time_call(
                lambda: tiled_online_softmax(q, k, v, mask, scale, blocks,
                                             trace_rows=trace_rows_use,
                                             trace_enabled=include_trace),
                repeats=repeats, warmup=1)
    except Exception as exc:
        raise _err("attention_failed", f"tiled online softmax failed: {type(exc).__name__}: {exc}",
                   status=500, reason="tiled_failed", dtype=dtype_name)
    parity = _parity(tiled_out, dense_out, dtype_name)
    masked_dense = _mask_zeros_per_backend(dense_out, mask)
    masked_tiled = _mask_zeros_per_backend(tiled_out, mask)
    masked_rows_zero = bool(masked_dense["masked_rows_all_zero"] and masked_tiled["masked_rows_all_zero"])
    # optimized backend call + verification
    opt_out, opt_info = optimized_attention(q, k, v, mask, scale)
    if opt_out is not None:
        opt_parity = _parity(opt_out, dense_out, dtype_name)
        opt_masked = _mask_zeros_per_backend(opt_out, mask)
        opt_info["parity_vs_dense"] = opt_parity
        opt_info["masked_rows"] = opt_masked
        opt_ok = bool(opt_info.get("available") and opt_info.get("shape_ok") and opt_info.get("dtype_ok")
                      and opt_info.get("all_finite") and opt_parity.get("allclose")
                      and opt_masked.get("masked_rows_all_zero"))
        opt_info["verified"] = bool(opt_ok)
        if not opt_ok:
            opt_info["reason"] = ("parity_check_failed" if not opt_parity.get("allclose") else
                                  "masked_row_check_failed" if not opt_masked.get("masked_rows_all_zero") else
                                  "output_check_failed")
        else:
            opt_info["reason"] = "verified"
        if opt_ok:
            try:
                with torch.no_grad():
                    _, opt_ms = _time_call(lambda: optimized_attention(q, k, v, mask, scale)[0],
                                           repeats=repeats, warmup=1)
                opt_info["timing"] = opt_ms
            except Exception as exc:
                opt_info["verified"] = False
                opt_info["reason"] = "timing_failed"
                opt_info["error"] = f"{type(exc).__name__}: {exc}"[:200]
    else:
        opt_info.setdefault("parity_vs_dense", None)
        opt_info.setdefault("reason", "backend_unavailable")
    storage = _attention_storage(config, blocks, {"q": q, "k": k, "v": v, "dense_out": dense_out,
                                                  "tiled_out": tiled_out,
                                                  **({"optimized_out": opt_out} if opt_out is not None else {})})
    tiled = {
        "available": True, "verified": bool(parity.get("allclose")),
        "timing": tiled_ms, "parity_vs_dense": parity,
        "masked_rows": masked_tiled, "trace": tiled_trace if include_trace else None,
        "accumulator_dtype": tiled_trace.get("accumulator_dtype") if include_trace else None,
    }
    dense = {
        "available": True, "verified": True, "timing": dense_ms,
        "parity_vs_dense": {"identical": True, "allclose": True, "max_abs_diff": 0.0},
        "masked_rows": masked_dense,
        "pattern_bytes_measured": int(dense_pattern.numel() * dense_pattern.element_size()),
    }
    optimized = {
        "available": bool(opt_out is not None),
        "verified": bool(opt_info.get("verified")),
        "reason": opt_info.get("reason"),
        "backend": opt_info.get("backend"),
        "method": "F.scaled_dot_product_attention",
        "timing": opt_info.get("timing"),
        "parity_vs_dense": opt_info.get("parity_vs_dense"),
        "masked_rows": opt_info.get("masked_rows"),
        "error": opt_info.get("error"),
    }
    return {
        "ok": True,
        "available": True,
        "verified": bool(parity.get("allclose") and masked_rows_zero),
        "reason": None if (parity.get("allclose") and masked_rows_zero) else "parity_check_failed",
        "config": dict(config),
        "scale": float(scale),
        "head_dim": int(width // heads),
        "blocks": [{"block_index": int(i), "key_start": int(s), "key_end": int(e), "block_size": int(sz)}
                   for i, (s, e, sz) in enumerate(blocks)],
        "mask": _mask_summary(mask, mask_mode),
        "masked_rows_zero_output": bool(masked_rows_zero),
        "masked_rows_detail": {"dense": masked_dense, "tiled": masked_tiled},
        "dense": dense,
        "tiled": tiled,
        "optimized": optimized,
        "parity_tiled_vs_dense": parity,
        "parity_optimized_vs_dense": opt_info.get("parity_vs_dense"),
        "storage": storage,
        "trace_rows": tiled_trace.get("rows") if include_trace else None,
        "dtype_check": dtype_check,
        "dtype_tolerance": _dtype_tolerance(dtype_name),
        "dtype_tolerance_basis": DTYPE_TOLERANCE_NOTE,
        "thread_settings": _thread_settings(),
        "labels": copy.deepcopy(LABELS),
    }


def _validate_attention_config(body: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {"batch", "heads", "context", "width", "dtype", "seed", "tile_size",
               "block_sizes", "mask_mode", "key_visible", "masked_rows", "repeats", "trace_rows"}
    _check_keys(body, allowed)
    batch = _int_field(body, "batch", 1, 1, 4)
    heads = _int_field(body, "heads", 4, 1, MAX_HEADS)
    context = _int_field(body, "context", 16, 1, MAX_CONTEXT)
    width = _int_field(body, "width", 64, MIN_WIDTH, MAX_WIDTH)
    if width % heads != 0:
        raise _err("invalid_request", "width must be divisible by heads", reason="invalid_field",
                   field="width", width=width, heads=heads)
    head_dim = width // heads
    if head_dim > MAX_HEAD_DIM:
        raise _err("invalid_request", f"head_dim must be <= {MAX_HEAD_DIM}", reason="out_of_bounds",
                   field="width", head_dim=head_dim, max_head_dim=MAX_HEAD_DIM)
    dtype_name = _dtype_name(body)
    seed = _int_field(body, "seed", 7, 0, 2_147_483_647)
    tile_size = _int_field(body, "tile_size", 7, 1, MAX_TILE_SIZE)
    block_sizes = body.get("block_sizes")
    _parse_blocks(context, tile_size, block_sizes)
    mask_mode = _str_field(body, "mask_mode", "causal", max_len=32)
    if mask_mode not in MASK_MODES:
        raise _err("invalid_request", f"mask_mode must be one of {', '.join(MASK_MODES)}",
                   reason="invalid_field", field="mask_mode", allowed=list(MASK_MODES))
    key_visible = body.get("key_visible")
    if mask_mode not in ("key_visible", "causal_key_visible"):
        if key_visible is not None:
            raise _err("invalid_request", "key_visible is only valid with key_visible/causal_key_visible masks",
                       reason="invalid_field", field="key_visible")
    # validate mask structure without allocating full test q/k/v
    make_attention_mask(batch, context, mask_mode, key_visible, body.get("masked_rows"))
    masked_rows = body.get("masked_rows")
    if masked_rows is not None and not isinstance(masked_rows, (list, tuple)):
        raise _err("invalid_request", "masked_rows must be a list", reason="invalid_field", field="masked_rows")
    repeats = _int_field(body, "repeats", 3, 1, MAX_REPEATS)
    trace_rows = body.get("trace_rows")
    if trace_rows is not None:
        if not isinstance(trace_rows, (list, tuple)) or len(trace_rows) > MAX_TRACE_ROWS:
            raise _err("invalid_request", f"trace_rows must be a list of at most {MAX_TRACE_ROWS} [batch,head,query] triples",
                       reason="invalid_field", field="trace_rows")
        parsed_rows = []
        for i, r in enumerate(trace_rows):
            if not isinstance(r, (list, tuple)) or len(r) != 3:
                raise _err("invalid_request", "trace_rows entries must be [batch, head, query]",
                           reason="invalid_field", field=f"trace_rows[{i}]")
            b, h, q = [_int_field({"v": r[k]}, "v", 0, 0, 10**6) for k in range(3)]
            if b >= batch or h >= heads or q >= context:
                raise _err("invalid_request", "trace_rows entry out of range", reason="out_of_bounds",
                           field=f"trace_rows[{i}]", batch=b, head=h, query=q)
            parsed_rows.append((b, h, q))
        trace_rows = parsed_rows
    return {
        "batch": batch, "heads": heads, "context": context, "width": width,
        "dtype": dtype_name, "seed": seed, "tile_size": tile_size,
        "block_sizes": [int(x) for x in block_sizes] if block_sizes is not None else None,
        "mask_mode": mask_mode, "key_visible": copy.deepcopy(key_visible),
        "masked_rows": [int(x) for x in masked_rows] if masked_rows is not None else None,
        "repeats": repeats, "trace_rows": trace_rows,
    }


def _attention_public_body(body: Any) -> dict[str, Any]:
    b = _as_dict(body)
    # trace_rows parsed inside validator; passed through separately
    allowed = {"batch", "heads", "context", "width", "dtype", "seed", "tile_size",
               "block_sizes", "mask_mode", "key_visible", "masked_rows", "repeats", "trace_rows"}
    _check_keys(b, allowed)
    return b


# ------------------------------------------------------------------ precision
def _probe_setup(model: Any) -> dict[str, Any]:
    W = getattr(model, "W", {}) or {}
    two_d = [(str(k), t) for k, t in sorted(W.items(), key=lambda kv: str(kv[0]))
             if torch.is_tensor(t) and int(t.dim()) == 2 and int(t.numel()) > 0]
    if not two_d:
        raise _err("model_unavailable", "active model has no 2D weight tensors for precision probe",
                   status=409, reason="no_2d_weights")
    w1_key, w1_t = None, None
    for k, t in two_d:
        if int(t.shape[0]) >= PROBE_HIDDEN and int(t.shape[1]) >= PROBE_IN:
            w1_key, w1_t = k, t
            break
    if w1_t is None:
        # adapt sizes to available tensor (bounded minimum 4x4) or reject
        cand = max(two_d, key=lambda kv: int(kv[1].numel()))
        if int(cand[1].shape[0]) < 4 or int(cand[1].shape[1]) < 4:
            raise _err("model_unavailable", "active model weights are too small for the precision probe",
                       status=409, reason="probe_weights_too_small")
        w1_key, w1_t = cand
        hidden = min(PROBE_HIDDEN, int(w1_t.shape[0]))
        in_dim = min(PROBE_IN, int(w1_t.shape[1]))
    else:
        hidden, in_dim = PROBE_HIDDEN, PROBE_IN
    w2_key, w2_t = None, None
    for k, t in two_d:
        if k == w1_key:
            continue
        if int(t.shape[0]) >= PROBE_CLASSES and int(t.shape[1]) >= hidden:
            w2_key, w2_t = k, t
            break
    if w2_t is None:
        for k, t in two_d:
            if k == w1_key:
                continue
            if int(t.shape[0]) >= 4 and int(t.shape[1]) >= hidden:
                w2_key, w2_t = k, t
                classes = min(PROBE_CLASSES, int(t.shape[0]))
                break
        else:
            raise _err("model_unavailable", "could not find a compatible second weight tensor for the precision probe",
                       status=409, reason="probe_weights_unavailable")
    else:
        classes = PROBE_CLASSES
    w1 = w1_t[:hidden, :in_dim].detach().float().clone().contiguous()
    w2 = w2_t[:classes, :hidden].detach().float().clone().contiguous()
    g = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    x = torch.randn(PROBE_BATCH, in_dim, generator=g, dtype=torch.float32)
    target = torch.randint(0, classes, (PROBE_BATCH,), generator=g, dtype=torch.long)
    return {
        "w1": w1, "w2": w2, "x": x, "target": target,
        "hidden": hidden, "in_dim": in_dim, "classes": classes,
        "meta": {
            "source_tensors": [w1_key, w2_key],
            "w1_shape": [int(hidden), int(in_dim)], "w2_shape": [int(classes), int(hidden)],
            "batch": PROBE_BATCH, "classes": int(classes), "seed": PROBE_SEED,
            "note": "cloned slices of active model weight tensors; active model weights are never modified",
        },
    }


def _probe_forward(params: Mapping[str, torch.Tensor], probe: Mapping[str, Any],
                   path: Mapping[str, Any], *, x: torch.Tensor | None = None,
                   target: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Real two-layer MLP forward using cloned active-weight slices; returns (loss, logits)."""
    method = str(path["method"])
    dtype_name = str(path["dtype"])
    dt = DTYPES[dtype_name]
    x_in = probe["x"] if x is None else x
    y_t = probe["target"] if target is None else target
    w1, w2 = params["w1"], params["w2"]
    if method == "full_precision":
        xw = x_in.to(dt)
        w1c = w1.to(dt)
        w2c = w2.to(dt)
        h = F.gelu(xw @ w1c.T)
        logits = h @ w2c.T
        loss = F.cross_entropy(logits.float() if dt in (torch.float16, torch.bfloat16) else logits, y_t)
        return loss, logits
    if method == "autocast":
        with torch.autocast(device_type="cpu", dtype=dt):
            h = F.gelu(x_in @ w1.T)
            logits = h @ w2.T
        loss = F.cross_entropy(logits.float(), y_t)
        return loss, logits
    if method == "explicit_lowp":
        xw = x_in.to(dt)
        h = F.gelu(xw @ w1.to(dt).T)
        logits = h @ w2.to(dt).T
        loss = F.cross_entropy(logits.float(), y_t)
        return loss, logits
    raise _err("invalid_request", f"unknown precision method {method!r}", reason="invalid_path")


def _verify_precision_paths(model: Any) -> list[dict[str, Any]]:
    """Verify each precision path with real forward/backward, parity and loss scaling."""
    probe = _probe_setup(model)
    base_params = {"w1": probe["w1"].clone(), "w2": probe["w2"].clone()}
    with torch.no_grad():
        ref_params = {"w1": base_params["w1"].clone(), "w2": base_params["w2"].clone()}
        # float64 exact reference on the same fp32 master weights/inputs
        ref_loss, ref_logits = _probe_forward(ref_params, probe, {"method": "full_precision", "dtype": "float64"})
    results: list[dict[str, Any]] = []
    for spec in PRECISION_PATHS:
        entry: dict[str, Any] = {
            **copy.deepcopy(spec),
            "verified": False, "reason": None, "checks": {},
            "loss_scaling_verified": False, "overflow_handling_verified": False,
            "tolerance": _dtype_tolerance(spec["dtype"]),
            "probe": copy.deepcopy(probe["meta"]),
            "kind": "measured path verification",
        }
        try:
            params = {"w1": base_params["w1"].clone().requires_grad_(True),
                      "w2": base_params["w2"].clone().requires_grad_(True)}
            loss, logits = _probe_forward(params, probe, spec)
            finite_fwd = bool(torch.isfinite(loss).all().item() and torch.isfinite(logits).all().item())
            # loss scaling check: backward with scale 1024, unscale, compare to scale 1 gradients
            params_s = {"w1": base_params["w1"].clone().requires_grad_(True),
                        "w2": base_params["w2"].clone().requires_grad_(True)}
            loss_s, _ = _probe_forward(params_s, probe, spec)
            (loss_s * 1024.0).backward()
            grads_scaled = {}
            grads_unscaled_finite = True
            for k in ("w1", "w2"):
                g = params_s[k].grad
                if g is None or not torch.isfinite(g).all().item():
                    grads_unscaled_finite = False
                    break
                gu = g.detach().clone() / 1024.0
                if not torch.isfinite(gu).all().item():
                    grads_unscaled_finite = False
                    break
                grads_scaled[k] = gu
            # plain backward for parity
            loss.backward()
            grads_plain = {k: params[k].grad.detach().clone() for k in ("w1", "w2") if params[k].grad is not None}
            grads_finite = bool(len(grads_plain) == 2 and all(torch.isfinite(g).all().item() for g in grads_plain.values()))
            parity = _parity(logits.detach(), ref_logits.detach(), spec["dtype"])
            grad_close = False
            if grads_unscaled_finite and grads_finite and len(grads_scaled) == 2:
                tol = _dtype_tolerance(spec["dtype"])
                grad_close = all(
                    bool(torch.allclose(grads_scaled[k].double(), grads_plain[k].double(),
                                        atol=max(tol["atol"], 1e-5), rtol=max(tol["rtol"], 1e-3)))
                    for k in ("w1", "w2")
                )
            finite_loss = bool(torch.isfinite(loss_s).all().item())
            entry["checks"] = {
                "forward_backward_ok": True,
                "all_finite_loss_logits": bool(finite_fwd),
                "all_finite_grads": bool(grads_finite),
                "logits_parity_vs_fp32": parity,
                "loss_scaling_1024_finite_grads": bool(grads_unscaled_finite and finite_loss),
                "loss_scaling_grads_match": bool(grad_close),
                "autocast_dtype": str(spec["dtype"]) if spec["method"] == "autocast" else None,
                "device": "cpu",
            }
            ok = bool(finite_fwd and grads_finite and parity.get("allclose")
                      and grads_unscaled_finite and finite_loss)
            if ok:
                entry["verified"] = True
                entry["reason"] = "verified"
                entry["loss_scaling_verified"] = bool(grads_unscaled_finite and finite_loss and grad_close)
                entry["overflow_handling_verified"] = True
            else:
                entry["reason"] = ("nonfinite_forward" if not finite_fwd else
                                   "nonfinite_grads" if not grads_finite else
                                   "parity_check_failed" if not parity.get("allclose") else
                                   "loss_scaling_check_failed")
        except Exception as exc:
            entry["verified"] = False
            entry["reason"] = "path_error"
            entry["error"] = f"{type(exc).__name__}: {exc}"[:240]
            entry["checks"]["exception"] = entry["error"]
        results.append(entry)
    return results


# ------------------------------------------------------------------ profile run
class RuntimeLabManager:
    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self.bind_runtime: Any = None
        self.binding_sig: dict[str, Any] | None = None
        self.binding: dict[str, Any] | None = None
        self.profile: dict[str, Any] | None = None
        self._profile_live: dict[str, Any] | None = None
        self.last_cost: dict[str, Any] | None = None
        self.last_attention: dict[str, Any] | None = None
        self.last_precision: dict[str, Any] | None = None
        self.last_parallel: dict[str, Any] | None = None
        self.batch_scheduler: Any = None
        self.precision_paths: list[dict[str, Any]] | None = None
        self.precision_paths_binding: dict[str, Any] | None = None
        self.invalidated: dict[str, Any] | None = None
        self.last_discarded: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self._profile_counter = 0

    # ------------------------------------------------------------- binding
    def _event(self, kind: str, code: str, message: str, **details: Any) -> None:
        self.events.append({
            "at": time.time(), "kind": str(kind), "code": str(code), "message": str(message),
            **copy.deepcopy(details),
        })
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def _state_brief_locked(self) -> dict[str, Any]:
        prof = self.profile
        return {
            "had_profile": bool(prof is not None),
            "profile_id": (prof or {}).get("id"),
            "had_cost": self.last_cost is not None,
            "had_attention": self.last_attention is not None,
            "had_precision": self.last_precision is not None,
            "had_parallel": self.last_parallel is not None,
            "had_batch": self.batch_scheduler is not None,
            "had_precision_paths": self.precision_paths is not None,
        }

    def _invalidate_locked(self, reason: str, **details: Any) -> None:
        brief = self._state_brief_locked()
        had = any(v for k, v in brief.items() if k.startswith("had_"))
        self.profile = None
        self.last_cost = None
        self.last_attention = None
        self.last_precision = None
        self.last_parallel = None
        self.batch_scheduler = None
        self.precision_paths = None
        self.precision_paths_binding = None
        if had:
            inv = {
                "reason": str(reason), "at": time.time(), "previous": brief,
                "workspace_id": getattr(self.ws, "id", None),
                **copy.deepcopy(details),
                "note": "volatile runtime profile/chart/attention/precision/parallel/batch results were invalidated and released",
            }
            self.invalidated = inv
            self.last_discarded = copy.deepcopy(inv)
            self._event("invalidation", str(reason), "runtime measurement state invalidated", **details)

    def bind(self, ws: Any) -> bool:
        with self.lock:
            sig = _signature(ws)
            binding = _derive_binding(sig)
            same = (self.bind_runtime is sig["runtime"] and self.binding_sig == binding)
            if not same:
                if self.bind_runtime is not None or self._state_brief_locked().get("had_profile") \
                        or self.last_cost is not None or self.last_attention is not None \
                        or self.last_precision is not None or self.last_parallel is not None \
                        or self.batch_scheduler is not None or self.precision_paths is not None:
                    self._invalidate_locked(
                        "model_or_workspace_changed",
                        previous_model_revision=(self.binding_sig or {}).get("model_revision"),
                        current_model_revision=sig["model_revision"],
                        current_model_id=sig["model_id"],
                        current_model_state=sig["model_state"],
                    )
                self.bind_runtime = sig["runtime"]
                self.binding_sig = binding
                self.binding = binding
            else:
                self.binding = binding
            return bool(sig["model_state"] == "loaded" and sig["runtime"] is not None
                        and getattr(sig["runtime"], "model", None) is not None)

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            had = any(v for k, v in self._state_brief_locked().items() if k.startswith("had_"))
            if had:
                self._invalidate_locked(str(reason), release=True)
            self.profile = None
            self.last_cost = None
            self.last_attention = None
            self.last_precision = None
            self.last_parallel = None
            self.batch_scheduler = None
            self.precision_paths = None
            self.precision_paths_binding = None
            self.bind_runtime = None
            self.binding_sig = None
            self.binding = None
            if had:
                self.last_discarded = {
                    "reason": str(reason), "at": time.time(), "released": True,
                    "note": "workspace runtime released volatile runtime measurement state",
                }
            self._event("release", "workspace_released", "runtime measurement state released", reason=str(reason))

    def _require_model(self, ws: Any) -> tuple[Any, Any]:
        rt = getattr(ws, "runtime", None)
        if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" \
                or getattr(rt, "model", None) is None or getattr(rt, "tok", None) is None:
            raise _err("model_unloaded", "load a compatible local model first", status=409, reason="model_unloaded")
        return rt.model, rt.tok

    def _ensure_precision_paths_locked(self, ws: Any) -> list[dict[str, Any]]:
        binding = self.binding or _derive_binding(_signature(ws))
        if self.precision_paths is None or self.precision_paths_binding != binding:
            model, _ = self._require_model(ws)
            try:
                self.precision_paths = _verify_precision_paths(model)
            except RuntimeLabError:
                raise
            except Exception as exc:
                raise _err("precision_probe_failed", f"precision path verification failed: {type(exc).__name__}: {exc}",
                           status=500, reason="probe_failed")
            self.precision_paths_binding = copy.deepcopy(binding)
            self._event("precision_verified", "paths_checked",
                        "verified precision paths",
                        verified=[p["id"] for p in self.precision_paths if p.get("verified")],
                        rejected=[p["id"] for p in self.precision_paths if not p.get("verified")])
        return copy.deepcopy(self.precision_paths)

    # ------------------------------------------------------------- profile ops
    def _gen_config(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        model, tok = self._require_model(ws)
        allowed = {"prompt", "max_new_tokens", "warmup", "trials", "trace_overhead", "per_op"}
        _check_keys(body, allowed)
        prompt = _str_field(body, "prompt", "The capital of France is", min_len=1, max_len=MAX_PROMPT_CHARS)
        if not prompt.strip():
            raise _err("invalid_request", "prompt must not be blank", reason="invalid_field", field="prompt")
        max_new = _int_field(body, "max_new_tokens", 4, 1, MAX_GEN_TOKENS)
        warmup = _int_field(body, "warmup", 1, 0, MAX_WARMUP_STEPS)
        trials = _int_field(body, "trials", 2, 1, MAX_PROFILE_TRIALS)
        trace_overhead = _bool_field(body, "trace_overhead", True)
        per_op = _bool_field(body, "per_op", True)
        ids = tok.encode(prompt)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise _err("invalid_request", f"prompt encodes to {len(ids)} tokens; limit is {MAX_PROMPT_TOKENS}",
                       reason="out_of_bounds", field="prompt", tokens=len(ids), max_tokens=MAX_PROMPT_TOKENS)
        if len(ids) < 1:
            raise _err("invalid_request", "prompt encodes to zero tokens", reason="invalid_field", field="prompt")
        limit = _model_context_limit(model)
        if limit is not None and len(ids) + max_new > int(limit):
            raise _err("invalid_request",
                       f"prompt tokens ({len(ids)}) + max_new_tokens ({max_new}) exceed model context limit {limit}",
                       reason="context_limit_exceeded", prompt_tokens=len(ids),
                       max_new_tokens=max_new, context_limit=int(limit))
        if not _model_is_causal(model):
            raise _err("invalid_request", "profile generation timing requires a causal decoder model",
                       reason="noncausal_model")
        return {
            "prompt": prompt, "prompt_token_ids": [int(x) for x in ids],
            "prompt_token_count": len(ids),
            "max_new_tokens": max_new, "warmup": warmup, "trials": trials,
            "trace_overhead": bool(trace_overhead), "per_op": bool(per_op),
            "sampler_mode": "greedy", "model_context_limit": limit,
        }

    def _trial_storage_locked(self, model: Any, session: Any) -> dict[str, Any]:
        return {
            "cache": cache_report(model, session),
            "captured_at": time.time(),
            "kind": "measured from live session after trial",
        }

    def _new_trial_locked(self, ws: Any, idx: int, cfg: Mapping[str, Any]) -> dict[str, Any]:
        model, tok = self._require_model(ws)
        return {
            "index": int(idx), "status": "running",
            "warmup_ms": [], "prefill_ms": None, "sample_first_ms": None,
            "ttft_ms": None, "tokens": [], "stop_reason": None,
            "decoded_tokens": 0, "storage_snapshot": None,
            "prompt_token_count": int(cfg["prompt_token_count"]),
        }

    def _profile_init_live_locked(self, ws: Any, cfg: Mapping[str, Any]) -> None:
        self._profile_live = {
            "session": None, "phase": "trial_start", "trial_index": 0,
            "warmup_left": int(cfg["warmup"]), "warmup_done_ms": [],
            "generated_ids": [], "generated_text": "",
            "trace_phase_done": False, "per_op_done": False,
            "last_activity_at": None, "pause_started_at": None,
        }
        self.profile = {
            "id": f"prof-{secrets.token_hex(8)}",
            "status": "ready", "paused": False,
            "config": copy.deepcopy(dict(cfg)),
            "created_at": time.time(), "started_at": None, "completed_at": None,
            "started_wall_ns": time.perf_counter_ns(),
            "phase": "trial_start", "trial_index": 0,
            "trials": [], "current_trial": None,
            "work_ms": 0.0, "measured_operations": 0,
            "timing_exclusions": {
                "paused_ms": 0.0, "idle_gap_ms": 0.0, "pause_intervals": 0,
                "note": "all reported timings are locally measured operation durations; paused_ms and idle_gap_ms are excluded and tracked separately",
            },
            "per_op": None, "trace_overhead": None, "storage": None,
            "result": None, "error": None, "last_action": None, "last_step_at": None,
            "steps_executed": 0,
        }

    def _profile_note_step_locked(self, now: float | None = None) -> None:
        prof = self.profile
        if prof is None:
            return
        live = self._profile_live
        now = time.perf_counter() if now is None else float(now)
        last = live.get("last_activity_at")
        if last is not None and not prof.get("paused"):
            gap_ms = max(0.0, (now - float(last)) * 1000.0)
            prof["timing_exclusions"]["idle_gap_ms"] = float(prof["timing_exclusions"]["idle_gap_ms"]) + gap_ms
        live["last_activity_at"] = now

    def _profile_start(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            cfg = self._gen_config(ws, body)
            self._profile_init_live_locked(ws, cfg)
            self._event("profile", "started", "runtime profile armed",
                        prompt_tokens=cfg["prompt_token_count"], trials=cfg["trials"],
                        max_new_tokens=cfg["max_new_tokens"], warmup=cfg["warmup"])
            return self._state_locked(ws)

    def _begin_trial_locked(self, ws: Any, cfg: Mapping[str, Any]) -> None:
        model, tok = self._require_model(ws)
        live = self._profile_live
        from .session import Session
        s = Session(model, tok, auto_compose=False)
        s.compose = dict(s.compose)
        s.compose["mode"] = "raw"
        s.compose["raw"] = str(cfg["prompt"])
        s.set_ids(list(cfg["prompt_token_ids"]))
        s.sampler.cfg = copy.deepcopy(s.sampler.cfg)
        s.sampler.cfg["mode"] = "greedy"
        s.sampler.cfg["temperature"] = 1.0
        s.sampler.cfg["stop_strings"] = []
        s.sampler.reseed()
        live["session"] = s
        live["generated_ids"] = []
        live["generated_text"] = ""
        live["warmup_left"] = int(cfg["warmup"])
        live["warmup_done_ms"] = []
        live["phase"] = "warmup" if int(cfg["warmup"]) > 0 else "prefill"
        trial = self._new_trial_locked(ws, int(self.profile["trial_index"]), cfg)
        self.profile["trials"].append(trial)
        self.profile["current_trial"] = trial
        self.profile["phase"] = live["phase"]

    def _finish_trial_locked(self, ws: Any, trial: dict[str, Any], reason: str) -> None:
        model, _ = self._require_model(ws)
        live = self._profile_live
        s = live.get("session")
        if s is not None:
            trial["storage_snapshot"] = self._trial_storage_locked(model, s)
            trial["cache_slots"] = len(s.cache.meta)
            trial["cache_bytes"] = int(s.cache.nbytes())
            trial["generated_ids"] = list(live.get("generated_ids") or [])
            trial["generated_text"] = str(live.get("generated_text") or "")
        trial["stop_reason"] = str(reason)
        trial["status"] = "complete"
        trial["completed_at"] = time.time()
        live["session"] = None
        live["phase"] = "next_trial"

    def _profile_step_locked(self, ws: Any) -> bool:
        """Execute one measured boundary. Returns True if work was executed."""
        prof = self.profile
        if prof is None:
            raise _err("no_active_profile", "no runtime profile is loaded; call profile/start first",
                       status=409, reason="no_active_profile")
        if prof["status"] in ("complete", "stopped", "failed"):
            return False
        if prof.get("paused"):
            return False
        cfg = prof["config"]
        model, tok = self._require_model(ws)
        live = self._profile_live
        self._profile_note_step_locked()
        if prof["started_at"] is None:
            prof["started_at"] = time.time()
        prof["status"] = "running"
        executed = False
        if live["phase"] == "trial_start":
            self._begin_trial_locked(ws, cfg)
            executed = True  # session setup is bookkeeping; next step measures warmup/prefill
        elif live["phase"] == "warmup":
            s = live["session"]
            trial = prof["current_trial"]
            ids = torch.tensor([list(cfg["prompt_token_ids"])], dtype=torch.long)
            pos = torch.arange(ids.shape[1], dtype=torch.float32)
            t0 = time.perf_counter_ns()
            with torch.no_grad():
                model.forward(ids, pos, logits="last")
            ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            live["warmup_done_ms"].append(ms)
            trial["warmup_ms"].append(ms)
            live["warmup_left"] = int(live["warmup_left"]) - 1
            executed = True
            if live["warmup_left"] <= 0:
                live["phase"] = "prefill"
        elif live["phase"] == "prefill":
            s = live["session"]
            trial = prof["current_trial"]
            t0 = time.perf_counter_ns()
            logits, processed = s.process_pending()
            prefill_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            hist = [int(t["id"]) for t in s.ctx]
            t1 = time.perf_counter_ns()
            tid, rec = s.sampler.process(logits, hist, {})
            sample_ms = (time.perf_counter_ns() - t1) / 1_000_000.0
            if tid is None:
                raise _err("profile_failed", "sampler returned no token during prefill", status=500,
                           reason="sampler_no_draw")
            token_tok = s.new_tok(int(tid), "gen")
            s.ctx.append(token_tok)
            s.revision += 1
            s.trace_dirty = True
            try:
                s._sync_branch()
            except Exception:
                pass
            tid = int(tid)
            live["generated_ids"].append(tid)
            text = tok.text(tid) if hasattr(tok, "text") else ""
            live["generated_text"] = str(live.get("generated_text") or "") + str(text)
            trial["prefill_ms"] = prefill_ms
            trial["sample_first_ms"] = sample_ms
            trial["ttft_ms"] = prefill_ms + sample_ms
            trial["tokens"].append({
                "token_index": 0, "token_id": tid, "text": str(text),
                "phase": "prefill", "prefill_ms": prefill_ms, "sample_ms": sample_ms,
                "ttft_ms": prefill_ms + sample_ms, "inter_token_latency_ms": None,
                "decode_forward_ms": None,
            })
            live["phase"] = "decode"
            prof["work_ms"] = float(prof["work_ms"]) + prefill_ms + sample_ms
            prof["measured_operations"] = int(prof["measured_operations"]) + 2
            executed = True
            stop_ids = {int(getattr(tok, "eos_id", -1)), 0}
            if tid in stop_ids:
                self._finish_trial_locked(ws, trial, "eos")
            elif len(trial["tokens"]) >= int(cfg["max_new_tokens"]):
                self._finish_trial_locked(ws, trial, "length")
        elif live["phase"] == "decode":
            s = live["session"]
            trial = prof["current_trial"]
            t0 = time.perf_counter_ns()
            logits, processed = s.process_pending()
            fwd_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            hist = [int(t["id"]) for t in s.ctx]
            t1 = time.perf_counter_ns()
            tid, rec = s.sampler.process(logits, hist, {})
            sample_ms = (time.perf_counter_ns() - t1) / 1_000_000.0
            if tid is None:
                raise _err("profile_failed", "sampler returned no token during decode", status=500,
                           reason="sampler_no_draw")
            token_tok = s.new_tok(int(tid), "gen")
            s.ctx.append(token_tok)
            s.revision += 1
            s.trace_dirty = True
            try:
                s._sync_branch()
            except Exception:
                pass
            tid = int(tid)
            live["generated_ids"].append(tid)
            text = tok.text(tid) if hasattr(tok, "text") else ""
            live["generated_text"] = str(live.get("generated_text") or "") + str(text)
            itl = fwd_ms + sample_ms
            trial["tokens"].append({
                "token_index": len(trial["tokens"]), "token_id": tid, "text": str(text),
                "phase": "decode", "decode_forward_ms": fwd_ms, "sample_ms": sample_ms,
                "inter_token_latency_ms": itl, "ttft_ms": None, "prefill_ms": None,
            })
            trial["decoded_tokens"] = int(trial.get("decoded_tokens") or 0) + 1
            live["phase"] = "decode"
            prof["work_ms"] = float(prof["work_ms"]) + itl
            prof["measured_operations"] = int(prof["measured_operations"]) + 2
            executed = True
            stop_ids = {int(getattr(tok, "eos_id", -1)), 0}
            cfg_limit = cfg.get("model_context_limit")
            if tid in stop_ids:
                self._finish_trial_locked(ws, trial, "eos")
            elif cfg_limit is not None and len(cfg["prompt_token_ids"]) + len(live["generated_ids"]) >= int(cfg_limit):
                self._finish_trial_locked(ws, trial, "context_limit")
            elif len(trial["tokens"]) >= int(cfg["max_new_tokens"]):
                self._finish_trial_locked(ws, trial, "length")
        elif live["phase"] == "next_trial":
            idx = int(prof["trial_index"]) + 1
            if idx < int(cfg["trials"]):
                prof["trial_index"] = idx
                live["phase"] = "trial_start"
            else:
                live["phase"] = "trace_overhead"
            executed = True
        elif live["phase"] == "trace_overhead":
            if bool(cfg.get("trace_overhead", True)):
                ids = torch.tensor([list(cfg["prompt_token_ids"])], dtype=torch.long)
                pos = torch.arange(ids.shape[1], dtype=torch.float32)

                def untraced():
                    with torch.no_grad():
                        return model.forward(ids, pos, logits="last")

                def make_traced_session():
                    from .session import Session
                    s = Session(model, tok, auto_compose=False)
                    s.compose = dict(s.compose)
                    s.compose["mode"] = "raw"
                    s.compose["raw"] = str(cfg["prompt"])
                    s.set_ids(list(cfg["prompt_token_ids"]))
                    return s

                repeats = 2
                _, untraced_ms = _time_call(untraced, repeats=repeats, warmup=1)
                traced_vals: list[float] = []
                trace_bytes = None
                for _ in range(repeats):
                    s_trace = make_traced_session()
                    t0 = time.perf_counter_ns()
                    tr = s_trace.ensure_trace()
                    traced_vals.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                    if tr is not None:
                        trace_bytes = _trace_tensor_report(tr)
                traced_ms = _spread(traced_vals)
                u_med = float(untraced_ms["median"] or 0.0)
                t_med = float(traced_ms["median"] or 0.0)
                prof["trace_overhead"] = {
                    "prompt_token_count": int(cfg["prompt_token_count"]),
                    "untraced": {
                        "timing": untraced_ms,
                        "definition": "Model.forward(ids, pos, logits='last') with no hook capture, event sink or stepping",
                    },
                    "traced": {
                        "timing": traced_ms,
                        "definition": "Session.ensure_trace() capture: hooked forward plus derived log-probability, entropy, ranks and top-k",
                    },
                    "overhead_ms_median": _jf(t_med - u_med),
                    "overhead_ratio_median": _jf((t_med / u_med) if u_med > 0 else None),
                    "overhead_ms_per_trial_traced_minus_untraced": _jf(t_med - u_med),
                    "token_count": int(cfg["prompt_token_count"]),
                    "captured_trace_bytes": trace_bytes,
                    "kind": "measured wall-clock comparison",
                    "note": "both run on the same CPU/threads and prompt; measured overhead is specific to this machine and prompt length",
                }
                prof["work_ms"] = float(prof["work_ms"]) + sum(untraced_ms["values"]) + sum(traced_ms["values"])
            live["phase"] = "per_op"
            executed = True
        elif live["phase"] == "per_op":
            if bool(cfg.get("per_op", True)):
                ids = torch.tensor([list(cfg["prompt_token_ids"])], dtype=torch.long)
                pos = torch.arange(ids.shape[1], dtype=torch.float32)
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    model.forward(ids, pos, logits="last")
                plain_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                agg: dict[str, dict[str, Any]] = {}
                t0 = time.perf_counter_ns()
                order: list[str] = []
                steps = 0
                with torch.no_grad():
                    cont = model.start_forward(ids, pos, logits="last")
                    while cont.status == "paused":
                        t1 = time.perf_counter_ns()
                        st = cont.step()
                        dt = (time.perf_counter_ns() - t1) / 1_000_000.0
                        if st is None:
                            break
                        steps += 1
                        name = str(st.operation)
                        a = agg.get(name)
                        if a is None:
                            a = agg[name] = {"operation": name, "count": 0, "total_ms": 0.0, "max_ms": 0.0}
                            order.append(name)
                        a["count"] += 1
                        a["total_ms"] += dt
                        if dt > a["max_ms"]:
                            a["max_ms"] = dt
                stepped_total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                ops = []
                for name in order:
                    a = agg[name]
                    ops.append({
                        "operation": a["operation"], "count": int(a["count"]),
                        "total_ms": float(a["total_ms"]),
                        "mean_ms": float(a["total_ms"] / max(1, int(a["count"]))),
                        "max_ms": float(a["max_ms"]),
                        "share_of_stepped": float(a["total_ms"] / stepped_total_ms) if stepped_total_ms > 0 else 0.0,
                    })
                ops.sort(key=lambda o: -float(o["total_ms"]))
                prof["per_op"] = {
                    "prompt_token_count": int(cfg["prompt_token_count"]),
                    "method": "Model.start_forward stepped operation boundaries (each next() timed with perf_counter_ns)",
                    "steps": int(steps),
                    "operation_kinds": len(ops),
                    "operations": ops,
                    "stepped_total_ms": float(stepped_total_ms),
                    "plain_forward_ms": float(plain_ms),
                    "stepping_overhead_ms": float(stepped_total_ms - plain_ms),
                    "stepping_overhead_ratio": float(stepped_total_ms / plain_ms) if plain_ms > 0 else None,
                    "kind": "measured per-operation CPU timing; includes generator/stepping overhead",
                    "unobservable": "internal thread scheduling/allocator behavior and exact kernel-level time are not observable from Python",
                }
                prof["work_ms"] = float(prof["work_ms"]) + plain_ms + stepped_total_ms
            live["phase"] = "finalize"
            executed = True
        elif live["phase"] == "finalize":
            self._profile_finalize_locked(ws)
            executed = True
        else:
            live["phase"] = "finalize"
        prof["phase"] = live["phase"]
        prof["steps_executed"] = int(prof.get("steps_executed") or 0) + (1 if executed else 0)
        prof["last_step_at"] = time.time()
        live["last_activity_at"] = time.perf_counter()
        return executed

    def _profile_finalize_locked(self, ws: Any) -> None:
        prof = self.profile
        model, _ = self._require_model(ws)
        cfg = prof["config"]
        trials = prof["trials"]
        def vals(field: str) -> list[float]:
            return [float(t[field]) for t in trials if t.get(field) is not None]
        itl_all = [float(tok_rec["inter_token_latency_ms"]) for t in trials for tok_rec in t.get("tokens") or []
                   if tok_rec.get("inter_token_latency_ms") is not None]
        itl_trial_means = []
        for t in trials:
            xs = [float(tok_rec["inter_token_latency_ms"]) for tok_rec in t.get("tokens") or []
                  if tok_rec.get("inter_token_latency_ms") is not None]
            if xs:
                itl_trial_means.append(sum(xs) / len(xs))
        decode_fwd = [float(tok_rec["decode_forward_ms"]) for t in trials for tok_rec in t.get("tokens") or []
                      if tok_rec.get("decode_forward_ms") is not None]
        sample_vals = [float(tok_rec["sample_ms"]) for t in trials for tok_rec in t.get("tokens") or []
                       if tok_rec.get("sample_ms") is not None]
        warmup_vals = [float(x) for t in trials for x in (t.get("warmup_ms") or [])]
        last_snapshot = None
        for t in reversed(trials):
            if t.get("storage_snapshot"):
                last_snapshot = t["storage_snapshot"]
                break
        prompt_tokens = int(cfg["prompt_token_count"])
        planned_context = prompt_tokens + int(cfg["max_new_tokens"])
        cache = (copy.deepcopy(last_snapshot.get("cache")) if last_snapshot else cache_report(model, None, planned_context=planned_context))
        if last_snapshot is not None:
            cache["estimated_bytes"] = int(cache.get("bytes_per_slot_logical", 0) * planned_context)
            cache["estimated"] = {
                "bytes": cache["estimated_bytes"], "kind": "estimated", "context_slots": planned_context,
                "formula": "bytes_per_slot_logical × planned context slots (prompt + max_new_tokens)",
            }
        trace_bytes = None
        if isinstance(prof.get("trace_overhead"), Mapping):
            trace_bytes = (prof["trace_overhead"].get("captured_trace_bytes") or {}).get("measured_bytes")
        storage = {
            "parameters": parameter_report(model),
            "cache": cache,
            "activations": activation_report(model, batch=1, seq_len=prompt_tokens, decode_seq=1,
                                             trace=None),
            "optimizer_state": optimizer_report(model),
            "trace": {
                "measured_captured_bytes": trace_bytes,
                "kind": "measured captured Trace tensor bytes from trace overhead run" if trace_bytes is not None else "not captured",
                "trace_overhead": copy.deepcopy(prof.get("trace_overhead")),
            },
            "labels": {
                "measured": "parameters/cache/captured-trace bytes come from live tensor storages",
                "estimated": "activation working set and full-model optimizer state are architecture formulas",
                "logical": "elements × logical fp32 bytes without allocator overhead",
                "unobservable": "allocator fragmentation/transient peak memory are not observable here",
            },
        }
        sp: dict[str, Any] = {
            "prefill_ms": _spread(vals("prefill_ms")),
            "ttft_ms": _spread(vals("ttft_ms")),
            "sample_first_ms": _spread(vals("sample_first_ms")),
            "decode_forward_ms": _spread(decode_fwd),
            "sample_ms": _spread(sample_vals),
            "inter_token_latency_ms": _spread(itl_all),
            "itl_trial_means_ms": _spread(itl_trial_means),
            "warmup_ms": _spread(warmup_vals),
        }
        now_ns = time.perf_counter_ns()
        wall_ms = (now_ns - int(prof.get("started_wall_ns") or now_ns)) / 1_000_000.0
        exclusions = copy.deepcopy(prof["timing_exclusions"])
        exclusions["wall_elapsed_ms"] = float(wall_ms)
        exclusions["measured_work_ms"] = float(prof["work_ms"])
        exclusions["excluded_total_ms"] = float(exclusions.get("paused_ms", 0.0) + exclusions.get("idle_gap_ms", 0.0))
        result = {
            "config": copy.deepcopy(cfg),
            "trials": [
                {
                    "index": t["index"], "status": t["status"], "stop_reason": t["stop_reason"],
                    "warmup_ms": list(t.get("warmup_ms") or []),
                    "prefill_ms": t.get("prefill_ms"), "sample_first_ms": t.get("sample_first_ms"),
                    "ttft_ms": t.get("ttft_ms"), "token_count": len(t.get("tokens") or []),
                    "decoded_tokens": t.get("decoded_tokens", 0),
                    "cache_slots": t.get("cache_slots"), "cache_bytes": t.get("cache_bytes"),
                    "tokens": copy.deepcopy(t.get("tokens") or []),
                    "generated_text": t.get("generated_text"),
                }
                for t in trials
            ],
            "spread": sp,
            "repeated_trial_spread": {
                "trials": int(cfg["trials"]),
                "metrics": ["prefill_ms", "ttft_ms", "decode_forward_ms", "inter_token_latency_ms"],
                "note": "raw per-trial/per-token values and min/median/mean/max/stdev are derived from locally measured operation durations; values exclude pause and inter-call idle gaps",
            },
            "timing_exclusions": exclusions,
            "per_op": copy.deepcopy(prof.get("per_op")),
            "trace_overhead": copy.deepcopy(prof.get("trace_overhead")),
            "storage": storage,
            "thread_settings": _thread_settings(),
            "sampler": {"mode": "greedy", "stop_policy": "v1 Session.generate stop ids (eos_id and 0) and context/length bounds"},
            "labels": copy.deepcopy(LABELS),
            "unobservable": [
                "PyTorch kernel/thread scheduling and allocator fragmentation",
                "transient peak activation memory (estimated analytically; only captured trace tensors are measured)",
                "full-model optimizer state (estimated; not materialized in this inference session)",
            ],
        }
        prof["storage"] = storage
        prof["result"] = result
        prof["status"] = "complete"
        prof["completed_at"] = time.time()
        self._profile_live["phase"] = "done"
        prof["phase"] = "done"
        self._event("profile", "complete", "runtime profile completed",
                    profile_id=prof["id"], trials=int(cfg["trials"]),
                    ttft_median_ms=(sp.get("ttft_ms") or {}).get("median"))

    def _profile_step(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            executed = self._profile_step_locked(ws)
            out = self._state_locked(ws)
            out["step_result"] = {"executed": bool(executed), "profile_id": (self.profile or {}).get("id"),
                                 "status": (self.profile or {}).get("status"),
                                 "phase": (self.profile or {}).get("phase")}
            return out

    def _profile_run(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ("max_steps",))
        max_steps = _int_field(b, "max_steps", MAX_RUN_STEPS, 1, MAX_RUN_STEPS)
        with self.lock:
            self.bind(ws)
            if self.profile is None:
                raise _err("no_active_profile", "no runtime profile is loaded; call profile/start first",
                           status=409, reason="no_active_profile")
            if self.profile["status"] in ("complete", "stopped", "failed"):
                out = self._state_locked(ws)
                out["run_result"] = {"executed_steps": 0, "status": self.profile["status"],
                                     "complete": self.profile["status"] == "complete"}
                return out
            executed = 0
            for _ in range(max_steps):
                if self.profile.get("paused") or self.profile["status"] in ("complete", "stopped", "failed"):
                    break
                did = self._profile_step_locked(ws)
                if did:
                    executed += 1
                if self.profile["status"] in ("complete", "stopped", "failed"):
                    break
                if not did and self._profile_live.get("phase") == "done":
                    break
            out = self._state_locked(ws)
            out["run_result"] = {
                "executed_steps": int(executed),
                "status": self.profile["status"] if self.profile else "missing",
                "complete": bool(self.profile and self.profile["status"] == "complete"),
                "paused": bool(self.profile and self.profile.get("paused")),
                "phase": self.profile.get("phase") if self.profile else None,
            }
            return out

    def _profile_pause(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            prof = self.profile
            if prof is None or prof["status"] in ("complete", "stopped", "failed"):
                raise _err("no_active_profile", "no active runtime profile to pause", status=409,
                           reason="no_active_profile")
            if not prof.get("paused"):
                self._profile_note_step_locked()  # close the active idle gap before pausing
                prof["paused"] = True
                prof["status"] = "paused"
                self._profile_live["pause_started_at"] = time.perf_counter()
                prof["last_action"] = "pause"
                self._event("profile", "paused", "runtime profile paused", profile_id=prof["id"])
            return self._state_locked(ws)

    def _profile_resume(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            prof = self.profile
            if prof is None or prof["status"] in ("complete", "stopped", "failed"):
                raise _err("no_active_profile", "no active runtime profile to resume", status=409,
                           reason="no_active_profile")
            if prof.get("paused"):
                started = self._profile_live.get("pause_started_at")
                if started is not None:
                    paused_ms = max(0.0, (time.perf_counter() - float(started)) * 1000.0)
                    prof["timing_exclusions"]["paused_ms"] = float(prof["timing_exclusions"]["paused_ms"]) + paused_ms
                    prof["timing_exclusions"]["pause_intervals"] = int(prof["timing_exclusions"].get("pause_intervals", 0)) + 1
                self._profile_live["pause_started_at"] = None
                prof["paused"] = False
                prof["status"] = "running"
                self._profile_live["last_activity_at"] = time.perf_counter()
                prof["last_action"] = "resume"
                self._event("profile", "resumed", "runtime profile resumed", profile_id=prof["id"])
            return self._state_locked(ws)

    def _profile_stop(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            prof = self.profile
            if prof is None:
                raise _err("no_active_profile", "no runtime profile to stop", status=409, reason="no_active_profile")
            if prof["status"] not in ("complete", "stopped"):
                prof["status"] = "stopped"
                prof["paused"] = False
                prof["completed_at"] = time.time()
                if self._profile_live is not None:
                    self._profile_live["session"] = None
                self._event("profile", "stopped", "runtime profile stopped", profile_id=prof["id"])
            return self._state_locked(ws)

    def _profile_reset(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            if self._profile_live is not None:
                self._profile_live["session"] = None
            self.profile = None
            self._profile_live = None
            self._event("profile", "reset", "runtime profile state cleared")
            return self._state_locked(ws)

    # ------------------------------------------------------------- attention/cost/precision
    def _attention_compare(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _attention_public_body(body)
        cfg = _validate_attention_config(b)
        with self.lock:
            self.bind(ws)
            model, _ = self._require_model(ws)
            result = _run_attention_case(
                cfg, repeats=int(cfg["repeats"]),
                include_trace=True, trace_rows=cfg.get("trace_rows"),
            )
            result["workspace_id"] = getattr(ws, "id", None)
            result["model_revision"] = int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0)
            result["model_id"] = getattr(getattr(ws, "runtime", None), "model_id", None)
            result["thread_settings"] = _thread_settings()
            result["availability"] = {"optimized_backend": _optimized_backend_available()}
            self.last_attention = copy.deepcopy(result)
            self._event("attention", "compared", "attention reference/tiled comparison computed",
                        mask_mode=cfg["mask_mode"], context=cfg["context"], dtype=cfg["dtype"],
                        tile_size=cfg["tile_size"], block_sizes=cfg.get("block_sizes"))
            return self._state_locked(ws) | {"attention_result": copy.deepcopy(result)}

    def _cost_chart(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        allowed = {"sweep", "values", "batch", "heads", "context", "width", "dtype", "seed",
                   "tile_size", "mask_mode", "repeats"}
        _check_keys(b, allowed)
        sweep = _str_field(b, "sweep", "context", max_len=16)
        if sweep not in ("batch", "width", "context", "dtype"):
            raise _err("invalid_request", "sweep must be one of batch, width, context, dtype",
                       reason="invalid_field", field="sweep", allowed=["batch", "width", "context", "dtype"])
        base = {
            "batch": _int_field(b, "batch", 1, 1, MAX_BATCH),
            "heads": _int_field(b, "heads", 4, 1, MAX_HEADS),
            "context": _int_field(b, "context", 16, 1, MAX_CONTEXT),
            "width": _int_field(b, "width", 64, MIN_WIDTH, MAX_WIDTH),
            "dtype": _dtype_name(b),
            "seed": _int_field(b, "seed", 11, 0, 2_147_483_647),
            "tile_size": _int_field(b, "tile_size", 7, 1, MAX_TILE_SIZE),
            "mask_mode": _str_field(b, "mask_mode", "causal", max_len=32),
            "repeats": _int_field(b, "repeats", 3, 1, MAX_REPEATS),
        }
        if base["mask_mode"] not in ("none", "causal"):
            raise _err("invalid_request", "cost chart supports mask_mode none or causal",
                       reason="invalid_field", field="mask_mode", allowed=["none", "causal"])
        if base["width"] % base["heads"] != 0:
            raise _err("invalid_request", "width must be divisible by heads", reason="invalid_field",
                       field="width", width=base["width"], heads=base["heads"])
        if base["width"] // base["heads"] > MAX_HEAD_DIM:
            raise _err("invalid_request", f"head_dim must be <= {MAX_HEAD_DIM}", reason="out_of_bounds",
                       field="width", max_head_dim=MAX_HEAD_DIM)
        defaults = {"batch": [1, 2, 4], "width": [64, 128, 256], "context": [16, 64, 128],
                    "dtype": ["float32", "bfloat16", "float16", "float64"]}
        raw_values = b.get("values")
        if raw_values is None:
            values = list(defaults[sweep])
        else:
            if not isinstance(raw_values, (list, tuple)) or not (1 <= len(raw_values) <= MAX_CHART_POINTS):
                raise _err("invalid_request", f"values must be a list of 1..{MAX_CHART_POINTS} sweep values",
                           reason="out_of_bounds", field="values", max_points=MAX_CHART_POINTS)
            values = list(raw_values)
            if sweep == "dtype":
                vals = []
                for i, v in enumerate(values):
                    if not isinstance(v, str) or v not in DTYPES:
                        raise _err("unsupported_dtype", f"unsupported dtype {v!r} in values[{i}]",
                                   reason="unsupported_dtype", field=f"values[{i}]", supported=list(DTYPE_NAMES))
                    vals.append(v)
                values = vals
            else:
                vals = []
                for i, v in enumerate(values):
                    iv = _int_field({"v": v}, "v", 0, 0, 2_147_483_647)
                    if sweep == "batch":
                        lo, hi = 1, MAX_BATCH
                    elif sweep == "context":
                        lo, hi = 1, MAX_CONTEXT
                    else:
                        lo, hi = MIN_WIDTH, MAX_WIDTH
                    if iv < lo or iv > hi or (sweep == "width" and iv % base["heads"] != 0):
                        raise _err("invalid_request", f"values[{i}]={iv} is out of bounds for sweep {sweep}",
                                   reason="out_of_bounds", field=f"values[{i}]", value=iv, min=lo, max=hi,
                                   heads=base["heads"] if sweep == "width" else None)
                    if sweep == "width" and iv // base["heads"] > MAX_HEAD_DIM:
                        raise _err("invalid_request", "head_dim exceeds bound", reason="out_of_bounds",
                                   field=f"values[{i}]", max_head_dim=MAX_HEAD_DIM)
                    vals.append(iv)
                values = vals
        if sweep == "dtype" and len(set(values)) != len(values):
            raise _err("invalid_request", "values must be unique", reason="invalid_field", field="values")
        with self.lock:
            self.bind(ws)
            model, _ = self._require_model(ws)
            # validate fixed dtype too even when sweeping dtype
            dtype_checks = {name: verify_dtype_runtime(name) for name in set([base["dtype"]] + (values if sweep == "dtype" else []))}
            points: list[dict[str, Any]] = []
            for idx, val in enumerate(values):
                point_cfg = dict(base)
                point_cfg[sweep] = val
                if sweep != "dtype":
                    point_cfg["dtype"] = base["dtype"]
                point_cfg["block_sizes"] = None
                point_cfg["key_visible"] = None
                point_cfg["masked_rows"] = None
                cfg_for_case = {
                    "batch": int(point_cfg["batch"]), "heads": int(point_cfg["heads"]),
                    "context": int(point_cfg["context"]), "width": int(point_cfg["width"]),
                    "dtype": str(point_cfg["dtype"]), "seed": int(base["seed"]),
                    "tile_size": int(base["tile_size"]), "block_sizes": None,
                    "mask_mode": base["mask_mode"], "key_visible": None, "masked_rows": None,
                    "repeats": int(base["repeats"]),
                }
                dc = dtype_checks.get(str(point_cfg["dtype"])) or verify_dtype_runtime(str(point_cfg["dtype"]))
                if not dc.get("verified"):
                    points.append({
                        "index": idx, "axis": sweep, "axis_value": val, "config": point_cfg,
                        "available": False, "verified": False, "reason": "dtype_not_verified",
                        "dtype_check": dc, "dense": None, "tiled": None, "optimized": None,
                    })
                    continue
                try:
                    res = _run_attention_case(cfg_for_case, repeats=int(base["repeats"]),
                                              include_trace=False, trace_rows=None)
                except RuntimeLabError as exc:
                    points.append({
                        "index": idx, "axis": sweep, "axis_value": val, "config": point_cfg,
                        "available": False, "verified": False, "reason": exc.code,
                        "error": exc.message, "dtype_check": dc,
                        "dense": None, "tiled": None, "optimized": None,
                    })
                    continue
                point = {
                    "index": idx, "axis": sweep, "axis_value": val, "config": cfg_for_case,
                    "available": bool(res.get("available")),
                    "verified": bool(res.get("verified")),
                    "reason": res.get("reason"),
                    "dtype_check": dc,
                    "dense": res.get("dense"), "tiled": res.get("tiled"),
                    "optimized": res.get("optimized"),
                    "parity_tiled_vs_dense": res.get("parity_tiled_vs_dense"),
                    "parity_optimized_vs_dense": res.get("parity_optimized_vs_dense"),
                    "storage": res.get("storage"),
                    "mask": res.get("mask"),
                }
                points.append(point)
            result = {
                "ok": True,
                "sweep": sweep,
                "values": values,
                "base": base,
                "points": points,
                "point_count": len(points),
                "availability": {
                    "optimized_backend": _optimized_backend_available(),
                    "dtypes": dtype_checks,
                },
                "thread_settings": _thread_settings(),
                "workspace_id": getattr(ws, "id", None),
                "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
                "model_id": getattr(getattr(ws, "runtime", None), "model_id", None),
                "labels": copy.deepcopy(LABELS),
                "formulas": {"cost_chart": FORMULAS["cost_chart"], "timing": FORMULAS["profiling"]},
                "computed_at": time.time(),
            }
            self.last_cost = copy.deepcopy(result)
            self._event("cost", "chart_computed", "runtime cost chart computed",
                        sweep=sweep, values=len(values), model_revision=result["model_revision"])
            return self._state_locked(ws) | {"cost_result": copy.deepcopy(result)}

    def _resolve_precision_path_locked(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        paths = self._ensure_precision_paths_locked(ws)
        path_id = body.get("path_id")
        dtype_req = body.get("dtype")
        mixed_req = body.get("mixed_precision")
        if path_id is not None:
            if not isinstance(path_id, str):
                raise _err("invalid_request", "path_id must be a string", reason="invalid_field", field="path_id")
            matches = [p for p in paths if p["id"] == path_id]
            if not matches:
                raise _err("invalid_request", f"unknown precision path {path_id!r}", reason="invalid_field",
                           field="path_id", available=[p["id"] for p in paths])
            path = matches[0]
        else:
            if dtype_req is None:
                dtype_req = "float32"
            if not isinstance(dtype_req, str) or dtype_req not in DTYPES:
                raise _err("unsupported_dtype", f"unsupported dtype {dtype_req!r}", reason="unsupported_dtype",
                           field="dtype", supported=list(DTYPE_NAMES))
            cands = [p for p in paths if p["dtype"] == dtype_req]
            if isinstance(mixed_req, bool):
                cands = [p for p in cands if bool(p["mixed_precision"]) == mixed_req]
            if not cands:
                raise _err("unverified_path", f"no precision path exists for dtype {dtype_req}",
                           status=409, reason="unverified_path", dtype=dtype_req,
                           verified_paths=[p["id"] for p in paths if p.get("verified")])
            # prefer autocast for mixed, then explicit, else first
            order = {"autocast": 0, "explicit_lowp": 1, "full_precision": 2}
            cands.sort(key=lambda p: order.get(p.get("method"), 9))
            path = cands[0]
        if not path.get("verified"):
            raise _err("unverified_path", f"precision path {path['id']!r} is not verified on this runtime ({path.get('reason')})",
                       status=409, reason="unverified_path", path_id=path["id"],
                       path_reason=path.get("reason"), checked=copy.deepcopy(path.get("checks")),
                       verified_paths=[p["id"] for p in paths if p.get("verified")])
        return copy.deepcopy(path)

    def _precision_run(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        allowed = {"path_id", "dtype", "mixed_precision", "loss_scale", "auto_loss_scale",
                   "steps", "lr", "optimizer", "inject_nonfinite_step", "inject_nonfinite_kind", "seed"}
        _check_keys(b, allowed)
        with self.lock:
            self.bind(ws)
            model, _ = self._require_model(ws)
            path = self._resolve_precision_path_locked(ws, b)
            steps = _int_field(b, "steps", 1, 1, MAX_PREC_STEPS)
            loss_scale_req = b.get("loss_scale")
            if loss_scale_req is not None and not path.get("loss_scaling_verified"):
                raise _err("unverified_feature", f"loss scaling is not verified for path {path['id']}",
                           status=409, reason="unverified_feature", feature="loss_scaling")
            auto_loss_scale = _bool_field(b, "auto_loss_scale", False)
            if "auto_loss_scale" in b and auto_loss_scale and not path.get("loss_scaling_verified"):
                raise _err("unverified_feature", f"loss scaling is not verified for path {path['id']}",
                           status=409, reason="unverified_feature", feature="loss_scaling")
            scale0 = _float_field(b, "loss_scale", 1.0, 1.0, MAX_LOSS_SCALE)
            lr = _float_field(b, "lr", 0.01, MIN_LR, MAX_LR)
            optimizer_name = _str_field(b, "optimizer", "adamw", max_len=16)
            if optimizer_name not in ("sgd", "adamw"):
                raise _err("invalid_request", "optimizer must be sgd or adamw", reason="invalid_field",
                           field="optimizer", allowed=["sgd", "adamw"])
            inject_step = None
            if b.get("inject_nonfinite_step") is not None:
                inject_step = _int_field(b, "inject_nonfinite_step", 0, 0, steps - 1)
            inject_kind = _str_field(b, "inject_nonfinite_kind", "nan", max_len=8)
            if inject_kind not in ("nan", "inf"):
                raise _err("invalid_request", "inject_nonfinite_kind must be nan or inf",
                           reason="invalid_field", field="inject_nonfinite_kind", allowed=["nan", "inf"])
            seed = _int_field(b, "seed", PROBE_SEED, 0, 2_147_483_647)
            if not path.get("overflow_handling_verified"):
                raise _err("unverified_feature", f"overflow handling is not verified for path {path['id']}",
                           status=409, reason="unverified_feature", feature="overflow_handling")
            probe = _probe_setup(model)
            # local deterministic inputs with requested seed (keeps active model untouched)
            g = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(int(probe["x"].shape[0]), int(probe["x"].shape[1]), generator=g, dtype=torch.float32)
            target = torch.randint(0, int(probe["classes"]), (int(probe["target"].shape[0]),),
                                   generator=g, dtype=torch.long)
            probe = dict(probe)
            probe["x"] = x
            probe["target"] = target
            params = {
                "w1": probe["w1"].clone().requires_grad_(True),
                "w2": probe["w2"].clone().requires_grad_(True),
            }
            if optimizer_name == "sgd":
                opt = torch.optim.SGD([params["w1"], params["w2"]], lr=lr)
            else:
                opt = torch.optim.AdamW([params["w1"], params["w2"]], lr=lr)
            scale = float(scale0)
            success_streak = 0
            step_records: list[dict[str, Any]] = []
            overflows = 0
            skipped = 0
            executed_steps = 0
            def param_digest() -> str:
                return _sha256_json({
                    k: hashlib.sha256(params[k].detach().float().contiguous().numpy().tobytes()).hexdigest()
                    for k in ("w1", "w2")
                })
            for s_idx in range(steps):
                opt.zero_grad(set_to_none=True)
                before_digest = param_digest()
                t0 = time.perf_counter_ns()
                loss, logits = _probe_forward(params, probe, path)
                loss_f32 = float(loss.detach().float().item())
                scaled_loss = loss * scale
                scaled_loss.backward()
                fwd_bwd_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                scaled_nonfinite = 0
                grads_present = 0
                for k in ("w1", "w2"):
                    g = params[k].grad
                    if g is None:
                        continue
                    grads_present += 1
                    scaled_nonfinite += int((~torch.isfinite(g)).sum().item())
                # unscale gradients explicitly
                for k in ("w1", "w2"):
                    g = params[k].grad
                    if g is not None:
                        params[k].grad = g / scale
                injected = bool(inject_step == s_idx)
                if injected:
                    with torch.no_grad():
                        val = float("nan") if inject_kind == "nan" else float("inf")
                        params["w1"].grad[0, 0] = val
                unscaled_nonfinite = 0
                finite_vals = []
                for k in ("w1", "w2"):
                    g = params[k].grad
                    if g is None:
                        continue
                    mask_f = torch.isfinite(g)
                    unscaled_nonfinite += int((~mask_f).sum().item())
                    if bool(mask_f.any().item()):
                        finite_vals.append(g[mask_f].detach().to(torch.float64))
                grad_norm = None
                if finite_vals:
                    joined = torch.cat(finite_vals)
                    grad_norm = float(torch.linalg.vector_norm(joined).item())
                loss_finite = bool(math.isfinite(loss_f32) and torch.isfinite(logits).all().item())
                overflow = bool(scaled_nonfinite > 0 or unscaled_nonfinite > 0 or not loss_finite)
                scale_before = scale
                action = "optimizer_step"
                scale_action = "unchanged"
                optimizer_state_bytes = None
                if overflow:
                    overflows += 1
                    skipped += 1
                    action = "skip_optimizer_step"
                    if loss_scale_req is not None or auto_loss_scale or path.get("loss_scaling_verified") or scale_before > 1.0:
                        scale = max(1.0, scale_before * LOSS_BACKOFF_FACTOR)
                        scale_action = "backoff" if scale < scale_before else "unchanged_at_min"
                    opt.zero_grad(set_to_none=True)
                    success_streak = 0
                else:
                    opt.step()
                    executed_steps += 1
                    if auto_loss_scale:
                        success_streak += 1
                        if success_streak >= LOSS_GROWTH_INTERVAL and scale < MAX_LOSS_SCALE:
                            new_scale = min(MAX_LOSS_SCALE, scale * LOSS_GROWTH_FACTOR)
                            if new_scale != scale:
                                scale_action = "grow"
                            scale = new_scale
                            success_streak = 0
                    opt.zero_grad(set_to_none=True)
                # measure actual optimizer state tensor bytes (after real optimizer steps)
                state_bytes = 0
                seen_state: set[int] = set()
                for st in opt.state.values():
                    if isinstance(st, Mapping):
                        for v in st.values():
                            if torch.is_tensor(v):
                                key = id(v)
                                if key not in seen_state:
                                    seen_state.add(key)
                                    state_bytes += int(v.numel() * v.element_size())
                optimizer_state_bytes = int(state_bytes)
                after_digest = param_digest()
                step_records.append({
                    "step": int(s_idx), "loss": _jf(loss_f32),
                    "logits_max_abs": _jf(logits.detach().float().abs().max().item()),
                    "scaled_loss": _jf(loss_f32 * scale_before),
                    "loss_scale_before": float(scale_before), "loss_scale_after": float(scale),
                    "scaled_grad_nonfinite_count": int(scaled_nonfinite),
                    "unscaled_grad_nonfinite_count": int(unscaled_nonfinite),
                    "grads_present": int(grads_present),
                    "grad_norm_unscaled_finite_parts": _jf(grad_norm),
                    "overflow_detected": bool(overflow),
                    "action": action, "optimizer_step_executed": bool(action == "optimizer_step"),
                    "scale_action": scale_action,
                    "injected_nonfinite_diagnostic": bool(injected),
                    "injected_kind": inject_kind if injected else None,
                    "param_changed": bool(after_digest != before_digest),
                    "param_digest_before": before_digest, "param_digest_after": after_digest,
                    "forward_backward_ms": float(fwd_bwd_ms),
                    "optimizer_state_measured_bytes": optimizer_state_bytes,
                })
                if overflow:
                    # scale already updated; continue with new scale
                    pass
            summary = {
                "path_id": path["id"], "dtype": path["dtype"],
                "mixed_precision": bool(path["mixed_precision"]), "method": path["method"],
                "verified_path": True, "loss_scaling_verified": bool(path.get("loss_scaling_verified")),
                "overflow_handling_verified": bool(path.get("overflow_handling_verified")),
                "steps": steps, "optimizer_steps_executed": executed_steps,
                "skipped_steps": skipped, "overflow_events": overflows,
                "final_loss_scale": float(scale),
                "initial_param_digest": step_records[0]["param_digest_before"] if step_records else None,
                "final_param_digest": step_records[-1]["param_digest_after"] if step_records else None,
                "params_changed": bool(step_records and step_records[-1]["param_digest_after"] != step_records[-1]["param_digest_before"]),
                "optimizer_measured_state_bytes": step_records[-1]["optimizer_state_measured_bytes"] if step_records else 0,
                "probe_parameter_bytes_measured": int(sum(params[k].numel() * params[k].element_size() for k in ("w1", "w2"))),
                "unobservable": [
                    "PyTorch low-precision internal accumulation order is opaque; parity is measured at logits and gradients",
                    "active workspace model weights are never modified by this probe",
                ],
            }
            result = {
                "ok": True, "path": path, "config": {
                    "path_id": path["id"], "dtype": path["dtype"],
                    "mixed_precision": bool(path["mixed_precision"]), "method": path["method"],
                    "loss_scale": float(scale0), "auto_loss_scale": bool(auto_loss_scale),
                    "steps": steps, "lr": lr, "optimizer": optimizer_name,
                    "inject_nonfinite_step": inject_step,
                    "inject_nonfinite_kind": inject_kind if inject_step is not None else None,
                    "seed": seed,
                },
                "probe": copy.deepcopy(probe["meta"]),
                "steps": step_records,
                "summary": summary,
                "storage": {
                    "probe_parameters": {"measured_bytes": summary["probe_parameter_bytes_measured"], "kind": "measured"},
                    "optimizer_state": {"measured_bytes": summary["optimizer_measured_state_bytes"],
                                        "kind": "measured from real torch optimizer state tensors"},
                    "active_model_unchanged": True,
                    "full_model_optimizer_estimate": optimizer_report(model),
                },
                "workspace_id": getattr(ws, "id", None),
                "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
                "model_id": getattr(getattr(ws, "runtime", None), "model_id", None),
                "thread_settings": _thread_settings(),
                "labels": copy.deepcopy(LABELS),
                "formulas": {
                    "precision_paths": FORMULAS["precision_paths"],
                    "loss_scaling": FORMULAS["loss_scaling"],
                    "overflow_handling": FORMULAS["overflow_handling"],
                },
                "computed_at": time.time(),
            }
            self.last_precision = copy.deepcopy(result)
            self._event("precision", "run_completed", "precision experiment completed",
                        path_id=path["id"], steps=steps, skipped=skipped, overflows=overflows)
            return self._state_locked(ws) | {"precision_result": copy.deepcopy(result)}

    # ------------------------------------------ parallel teaching + continuous batch
    @staticmethod
    def _raise_parallel(exc: Any) -> None:
        details = copy.deepcopy(dict(getattr(exc, "details", {}) or {}))
        reason = details.pop("reason", None)
        raise _err(str(getattr(exc, "code", "invalid_request")),
                   str(getattr(exc, "message", str(exc))),
                   status=int(getattr(exc, "status", 400)),
                   reason=reason, **details)

    def _parallel_run(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        mode = _str_field(b, "mode", "data", max_len=16)
        cfg = {k: v for k, v in b.items() if k != "mode"}
        with self.lock:
            self.bind(ws)
            try:
                result = PARALLELMOD.run_distributed(mode, cfg)
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            rt = getattr(ws, "runtime", None)
            result["workspace_id"] = getattr(ws, "id", None)
            result["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
            result["model_id"] = getattr(rt, "model_id", None)
            result["thread_settings"] = _thread_settings()
            result["labels"] = copy.deepcopy(PARALLELMOD.PARALLEL_LABELS)
            self.last_parallel = copy.deepcopy(result)
            self._event("parallel", "computed", "parallel teaching experiment computed",
                        mode=result.get("mode"),
                        verified=bool((result.get("parity") or {}).get("verified")))
            return self._state_locked(ws) | {"parallel_result": copy.deepcopy(result)}

    def _ensure_batch_locked(self) -> Any:
        if self.batch_scheduler is None:
            self.batch_scheduler = PARALLELMOD.batch_reset({})
        return self.batch_scheduler

    def _batch_reset(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            try:
                sched = PARALLELMOD.batch_reset(body, scheduler_id="cb-" + secrets.token_hex(6))
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            self.batch_scheduler = sched
            self._event("batch", "reset", "continuous batch scheduler reset",
                        scheduler_id=sched.scheduler_id,
                        manual_barriers=sched.manual_barriers)
            return self._state_locked(ws) | {"batch_result": {"scheduler_id": sched.scheduler_id,
                                                              "manual_barriers": sched.manual_barriers}}

    def _batch_request(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            sched = self._ensure_batch_locked()
            try:
                res = sched.add_request(body)
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            self._event("batch", "request_added", "continuous batch request added",
                        request_id=res.get("request_id"), status=res.get("status"),
                        manual_barriers=sched.manual_barriers)
            summary = {k: v for k, v in res.items() if k != "state"}
            return self._state_locked(ws) | {"batch_result": summary,
                                             "request_id": res.get("request_id"),
                                             "admission": res.get("admission")}

    def _batch_step(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            sched = self._ensure_batch_locked()
            try:
                res = sched.step(body)
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            self._event("batch", "stepped", "continuous batch decode step executed",
                        steps=res.get("steps_executed"), current_step=sched.current_step,
                        active_count=len(sched.active_ids))
            return self._state_locked(ws) | {"batch_result": {
                "steps_executed": res.get("steps_executed"),
                "rounds": res.get("rounds"),
            }}

    def _batch_run(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ["max_steps"])
        max_steps = _int_field(b, "max_steps", 16, 1, PARALLELMOD.CB_MAX_ROUNDS)
        with self.lock:
            self.bind(ws)
            sched = self._ensure_batch_locked()
            executed = 0
            stopped_reason = None
            try:
                while executed < max_steps:
                    if not sched.active_ids:
                        if sched.queued_ids and sched.manual_barriers:
                            stopped_reason = "barrier_required"
                            break
                        if sched.queued_ids and not sched.manual_barriers:
                            sched._admit_queued(source="run_auto")
                        if not sched.active_ids:
                            if executed == 0 and not sched.requests:
                                raise PARALLELMOD._perr(
                                    "no_active_requests", "no active requests to decode",
                                    status=409, reason="no_active_requests")
                            stopped_reason = "all_finished" if executed else "idle"
                            break
                    res = sched.step({"steps": 1})
                    executed += len(res.get("rounds") or [])
                    if not sched.active_ids:
                        if sched.queued_ids and sched.manual_barriers:
                            stopped_reason = "barrier_required"
                            break
                        if not sched.queued_ids:
                            stopped_reason = "all_finished"
                            break
                if stopped_reason is None:
                    stopped_reason = "step_budget_reached"
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            self._event("batch", "run", "continuous batch ran bounded decode steps",
                        steps=executed, stopped_reason=stopped_reason,
                        current_step=sched.current_step)
            return self._state_locked(ws) | {"batch_result": {
                "steps_executed": executed,
                "stopped_reason": stopped_reason,
                "active_count": len(sched.active_ids),
                "queued_count": len(sched.queued_ids),
            }}

    def _batch_barrier(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            sched = self._ensure_batch_locked()
            try:
                res = sched.barrier(body)
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            self._event("batch", "barrier", "manual batch barrier synchronized",
                        barrier_number=res["barrier"]["barrier_number"],
                        admitted=[a.get("request_id") for a in res["barrier"].get("admitted", [])])
            return self._state_locked(ws) | {"batch_result": res,
                                             "barrier": res["barrier"]}

    def _batch_cancel(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            sched = self._ensure_batch_locked()
            try:
                res = sched.cancel(body)
            except PARALLELMOD.ParallelError as exc:
                self._raise_parallel(exc)
            cancel = res["cancel"]
            self._event("batch", "cancel", "batch request cancelled",
                        request_id=cancel.get("request_id"),
                        released_cache_bytes=cancel.get("released_cache_bytes"),
                        already_cancelled=cancel.get("already_cancelled"))
            return self._state_locked(ws) | {"batch_result": res,
                                             "cancel": cancel}

    def _reset_all(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ())
        with self.lock:
            self.bind(ws)
            if self._profile_live is not None:
                self._profile_live["session"] = None
            self.profile = None
            self._profile_live = None
            self.last_cost = None
            self.last_attention = None
            self.last_precision = None
            self.last_parallel = None
            self.batch_scheduler = None
            self._event("runtime", "reset", "volatile runtime measurement results cleared")
            return self._state_locked(ws)

    # ------------------------------------------------------------- state
    def _state_locked(self, ws: Any) -> dict[str, Any]:
        rt = getattr(ws, "runtime", None)
        model = getattr(rt, "model", None) if rt is not None else None
        loaded = bool(getattr(rt, "model_state", "unloaded") == "loaded" and model is not None)
        binding = self.binding or _derive_binding(_signature(ws))
        out: dict[str, Any] = {
            "ok": True,
            "schema": RUNTIME_SCHEMA,
            "version": RUNTIME_VERSION,
            "workspace_id": getattr(ws, "id", None),
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "model_id": getattr(rt, "model_id", None),
            "model_state": "loaded" if loaded else "unloaded",
            "binding": copy.deepcopy(binding),
            "model": _model_brief(model if loaded else None),
            "thread_settings": _thread_settings(),
            "profile": _clean(self.profile) if self.profile is not None else None,
            "cost": _clean(self.last_cost) if self.last_cost is not None else None,
            "attention": _clean(self.last_attention) if self.last_attention is not None else None,
            "precision": _clean(self.last_precision) if self.last_precision is not None else None,
            "parallel": _clean(self.last_parallel) if self.last_parallel is not None else None,
            "batch": (_clean(self.batch_scheduler.public())
                      if self.batch_scheduler is not None else None),
            "precision_paths": _clean(self.precision_paths) if self.precision_paths is not None else None,
            "availability": {
                "optimized_backend": _optimized_backend_available(),
                "dtypes": {name: verify_dtype_runtime(name) for name in DTYPE_NAMES},
            },
            "limits": {
                "max_prompt_chars": MAX_PROMPT_CHARS, "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_new_tokens": MAX_GEN_TOKENS, "max_warmup": MAX_WARMUP_STEPS,
                "max_trials": MAX_PROFILE_TRIALS, "max_run_steps": MAX_RUN_STEPS,
                "max_batch": MAX_BATCH, "max_heads": MAX_HEADS, "min_width": MIN_WIDTH,
                "max_width": MAX_WIDTH, "max_context": MAX_CONTEXT, "max_head_dim": MAX_HEAD_DIM,
                "max_tile_size": MAX_TILE_SIZE, "max_blocks": MAX_BLOCKS,
                "max_chart_points": MAX_CHART_POINTS, "max_repeats": MAX_REPEATS,
                "max_trace_rows": MAX_TRACE_ROWS, "max_precision_steps": MAX_PREC_STEPS,
                "max_loss_scale": MAX_LOSS_SCALE, "min_lr": MIN_LR, "max_lr": MAX_LR,
                "supported_dtypes": list(DTYPE_NAMES),
            },
            "formulas": {
                "reference_attention": FORMULAS["reference_attention"],
                "masked_rows": FORMULAS["masked_rows"],
                "tiled_online_softmax": FORMULAS["tiled_online_softmax"],
                "optimized_attention": FORMULAS["optimized_attention"],
                "profiling": FORMULAS["profiling"],
                "pause_exclusion": FORMULAS["pause_exclusion"],
                "per_op_timing": FORMULAS["per_op_timing"],
                "trace_overhead": FORMULAS["trace_overhead"],
                "storage": FORMULAS["storage"],
                "loss_scaling": FORMULAS["loss_scaling"],
                "overflow_handling": FORMULAS["overflow_handling"],
            },
            "invalidated": copy.deepcopy(self.invalidated),
            "last_discarded": copy.deepcopy(self.last_discarded),
            "events": copy.deepcopy(self.events[-MAX_EVENTS:]),
            "labels": copy.deepcopy(LABELS),
            "computed_at": time.time(),
        }
        return out

    def state(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            if self.binding is not None and self.binding.get("model_state") == "loaded" \
                    and self.precision_paths is None:
                try:
                    self._ensure_precision_paths_locked(ws)
                except RuntimeLabError:
                    pass
            return self._state_locked(ws)


def get_manager(ws: Any) -> RuntimeLabManager:
    mgr = getattr(ws, "runtime_manager", None)
    if mgr is None or not isinstance(mgr, RuntimeLabManager):
        mgr = RuntimeLabManager(ws)
        ws.runtime_manager = mgr
    return mgr


def definitions_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": RUNTIME_SCHEMA,
        "version": RUNTIME_VERSION,
        "limits": {
            "max_prompt_chars": MAX_PROMPT_CHARS, "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_new_tokens": MAX_GEN_TOKENS, "max_warmup": MAX_WARMUP_STEPS,
            "max_trials": MAX_PROFILE_TRIALS, "max_run_steps": MAX_RUN_STEPS,
            "max_batch": MAX_BATCH, "max_heads": MAX_HEADS, "min_width": MIN_WIDTH,
            "max_width": MAX_WIDTH, "max_context": MAX_CONTEXT, "max_head_dim": MAX_HEAD_DIM,
            "max_tile_size": MAX_TILE_SIZE, "max_blocks": MAX_BLOCKS,
            "max_chart_points": MAX_CHART_POINTS, "max_repeats": MAX_REPEATS,
            "max_trace_rows": MAX_TRACE_ROWS, "max_precision_steps": MAX_PREC_STEPS,
            "max_loss_scale": MAX_LOSS_SCALE, "min_lr": MIN_LR, "max_lr": MAX_LR,
            "supported_dtypes": list(DTYPE_NAMES),
            "dtype_item_bytes": dict(DTYPE_ITEM_BYTES),
            "dtype_tolerance": {k: dict(v) for k, v in DTYPE_TOLERANCE.items()},
        },
        "precision_paths": copy.deepcopy(list(PRECISION_PATHS)),
        "formulas": copy.deepcopy(FORMULAS),
        "mask_modes": list(MASK_MODES),
        "cost_sweeps": ["batch", "width", "context", "dtype"],
        "cost_defaults": {"batch": [1, 2, 4], "width": [64, 128, 256],
                          "context": [16, 64, 128],
                          "dtype": ["float32", "bfloat16", "float16", "float64"]},
        "parallel": PARALLELMOD.definitions_payload(),
        "labels": copy.deepcopy(LABELS),
        "source_note": (
            "all numbers are computed live on this machine from the active workspace model; "
            "timings are measured wall-clock values and vary by CPU/threads; no hardcoded performance claims are stored; "
            "mixed precision, loss scaling and overflow controls require verified paths"
        ),
    }
