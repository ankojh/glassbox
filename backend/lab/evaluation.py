"""Ticket 48 · held-out evaluation, paired checkpoint comparison and failure drilldown.

Everything numerical in this module is authoritative Python/PyTorch:

* Checkpoints are read exclusively through ``CheckpointStore.load_snapshot``
  (validated manifest, checksums, config, tokenizer and safetensors) into a
  private temporary directory and shadow model.  Live workspace weights, the
  active session, training jobs, optimizer state, batch plans and RNG state are
  never mutated.
* Held-out rows come exclusively from ``CorpusStore.evaluation_rows``.  Train
  rows are read with ``CorpusStore.train_rows`` only for an explicitly labelled
  train/validation fit-gap diagnostic; they are never presented as held-out.
* Per-token teacher-forced losses, top-k targets, logits and probabilities are
  produced by ticket 43's ``LossEngine`` on the shadow model.  Exact scored
  UTF-8 byte denominators reuse ticket 39's byte-interval coverage semantics
  (union of scored target token rendered character spans converted to UTF-8
  bytes, overlaps counted once).
* Sampling for completion displays uses an isolated local torch.Generator or
  deterministic argmax; no global RNG, optimizer step, sampler or dataset order
  is consumed.  Derived values (bytes, bits/byte, calibration, bootstrap CIs,
  token strings) are computed from those authoritative rows and labelled.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from . import batch as BATCHMOD
from . import checkpoint as CHECKPOINTMOD
from . import compare as CMP
from . import corpus as CORPUSMOD
from . import cross as CROSSMOD
from . import loss as LOSSMOD
from . import state as STATEMOD
from . import workspace as WSMOD
from .gpt2 import GPT2Model
from .model import Model
from .tokenizer import Tok

EVAL_SCHEMA = "glassbox.v2.eval"
EVAL_VERSION = 1
EVAL_RUN_SCHEMA = "glassbox.v2.eval-run"
EVAL_RUN_VERSION = 1
EVAL_DEFINITIONS_SCHEMA = "glassbox.v2.eval-definitions"
EVAL_DEFINITIONS_VERSION = 1

RUN_ID_RE = re.compile(r"^ev-[0-9a-f]{12}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

MAX_EVAL_EXAMPLES = 32
MAX_CUSTOM_PROMPTS = 16
MAX_PROMPT_CHARS = 2000
MAX_CALIBRATION_BINS = 20
MAX_TOP_K = 50
MAX_WORST = 25
MAX_SAMPLES = 8
MAX_GEN_TOKENS = 32
MAX_GEN_CONTEXT = 512
MAX_STOP_STRINGS = 8
MAX_STOP_CHARS = 32
MAX_RUNS = 64
MAX_RUN_BYTES = 32 * 1024 * 1024
MAX_FINAL_TEST_LOG = 200
MAX_BOOTSTRAP = 1000
MIN_BOOTSTRAP = 10
MAX_ABLATION_POSITIONS = 24
MAX_PROBE_LENGTHS = 8

EVAL_CONFIG_KEYS = (
    "sequence_length", "stride", "truncation", "add_bos", "add_eos",
    "bos_id", "eos_id", "pad_id", "padding_side", "chat_loss",
)
DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "sequence_length": 32,
    "stride": None,
    "truncation": False,
    "add_bos": False,
    "add_eos": True,
    "chat_loss": "all",
    "padding_side": "right",
}
DEFAULT_WEIGHTING = "token"
DEFAULT_CALIBRATION_BINS = 10
DEFAULT_TOP_K = [1, 3, 5]
DEFAULT_MAX_EXAMPLES = 8
DEFAULT_WORST_POSITIONS = 10
DEFAULT_SAMPLE_CONFIG: dict[str, Any] = {
    "max_prompts": 2,
    "max_new_tokens": 8,
    "temperature": 0.0,
    "seed": 42,
    "stop_strings": [],
    "stop_on_eos": True,
}
ALLOWED_ABLATIONS = ("unigram_context", "uniform_logits")
DEFAULT_PROBE_LENGTHS = [1, 2, 4, 8, 16]

_SAMPLE_KEYS = set(DEFAULT_SAMPLE_CONFIG)
_RUN_KEYS = {
    "checkpoint_id", "dataset_id", "expected_revision", "split", "confirm_final_test",
    "config", "max_examples", "weighting", "calibration_bins", "top_k",
    "worst_positions", "include_samples", "sample_config", "custom_prompts",
    "ablations", "probes", "include_train_gap", "prompt_truncation",
}
_COMPARE_KEYS = {
    "checkpoint_ids", "dataset_id", "expected_revision", "split", "confirm_final_test",
    "config", "max_examples", "weighting", "calibration_bins", "top_k",
    "worst_positions", "include_samples", "sample_config", "ablations", "probes",
    "include_train_gap", "bootstrap_resamples", "uncertainty_seed", "prompt_truncation",
}
_DRILLDOWN_KEYS = {
    "checkpoint_id", "dataset_id", "expected_revision", "split", "confirm_final_test",
    "config", "max_examples", "example_index", "position",
}

LABELS = {
    "authoritative": "teacher-forced logits, per-token NLL, top-k ranks, probabilities, calibration bins, byte coverage, paired deltas, bootstrap intervals and context probes are computed in Python/PyTorch",
    "isolated": "evaluation loads checkpoints into a private temporary shadow model via CheckpointStore.load_snapshot; live weights, active session, optimizer state, batch sampler/cursor and global RNG are never modified",
    "derived": "token text/pieces, perplexity, bits per byte, calibration error, confusion counts, example summaries, worst-position ordering and confidence intervals are derived arithmetic from authoritative rows",
    "sampled": "completion continuations are deterministic argmax or isolated seeded local-generator samples; they are examples, never evidence of general capability",
    "validation_vs_test": "validation runs may guide tuning; test is a final held-out split that requires explicit confirmation and is recorded in the workspace final-test ledger",
    "binding": "every result is bound to checkpoint id, weights digest, dataset revision, evaluation_rows fingerprint, config and workspace/model revisions; displayed values must be checked against these bindings",
}


class EvalError(Exception):
    """Structured evaluation failure (never includes private row/prompt text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details))
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> EvalError:
    return EvalError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _safe_json_load(raw: str, *, what: str) -> Any:
    try:
        return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
    except Exception:
        raise _err("corrupt_eval_data", f"{what} is not valid JSON", status=409, reason="corrupt_eval_data") from None


def _json_sanitize(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return _json_sanitize(obj.detach().to("cpu", torch.float64).tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _check_body(body: Any, allowed: set[str], *, required: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown, allowed=sorted(allowed))
    missing = sorted(k for k in (required or set()) if k not in body or body.get(k) is None)
    if missing:
        raise _err("invalid_request", f"missing required field(s): {', '.join(missing)}",
                   reason="missing_field", fields=missing)
    return dict(body)


# ------------------------------------------------------------------ metric definitions
def metric_definitions() -> dict[str, Any]:
    """Exportable, complete definitions for every evaluation metric and rule."""
    return {
        "ok": True,
        "schema": EVAL_DEFINITIONS_SCHEMA,
        "version": EVAL_DEFINITIONS_VERSION,
        "definitions": {
            "teacher_forcing": {
                "rule": "causal next-token teacher forcing: logits at target position p predict the actual next token at p+1; labels are shifted inside each isolated document/window; padding, document boundaries, final segment position and role masks are never scored",
                "formula": "NLL_i = logsumexp(z_i) - z_i[target_i], computed in float64 with stable max-shifted logsumexp",
                "isolated_windows": "each evaluation window is forwarded as its own segment with positions reset to 0; no cross-document or cross-window attention occurs",
            },
            "stride": {
                "rule": "stride defaults to sequence_length (non-overlapping windows) unless explicitly set (1..sequence_length); with stride < sequence_length adjacent windows overlap and repeated target tokens are scored once per window; within one window repeated byte spans are unioned once",
                "truncation": "truncation=false keeps every full window and a shorter final window; truncation=true keeps only the first sequence_length tokens of a row and reports dropped_tokens; dropped tokens never enter any denominator",
            },
            "bos_eos": {
                "rule": "add_bos adds bos_id (explicit or tokenizer default) at the start of each row; add_eos appends eos_id at the end; both interact with shifted labels like any other token (a scored BOS/EOS contributes NLL to token/perplexity denominators but has no rendered UTF-8 span and is excluded from byte-coverage spans with explicit zero_span_target_tokens accounting)",
                "pad": "padding fills the fixed window shape only; padding and padding targets are never forwarded for scoring; padding_side=right by default",
            },
            "denominators": {
                "token_weight": "default token weighting: every included finite target token has weight 1.0",
                "sampling_weight": "optional weighting=sampling_weight multiplies each target token by its corpus row sampling_weight; weights are finite non-negative and reported as effective_count=sum(w_i)",
                "weighted_reduction": "mean_NLL = sum_i(w_i * NLL_i) / sum_i(w_i); numerator=sum_i(w_i*NLL_i); denominator/effective_count=sum_i(w_i); empty denominator -> null, never NaN",
                "perplexity": "exp(mean_NLL) with overflow/underflow guard (null when undefined)",
                "bits_per_byte": "pooled bits_per_byte = (sum_i NLL_i / ln 2) / scored_utf8_bytes over scored target tokens with non-empty rendered spans (unweighted, matching ticket 39 byte coverage); zero scored bytes -> null with reason",
                "bytes_coverage": "scored_utf8_bytes = UTF-8 byte length of the union of scored target tokens' rendered character spans within each window (ticket 39 semantics: overlapping/byte-fallback spans counted once; unscored rendered bytes reported separately); content_only intersects scored spans with chat content segments and is unavailable when a token mixes template/content boundaries; template_only bytes are excluded from content_only denominators",
            },
            "exact_match": {
                "token": "token exact match = top-1 accuracy: argmax token id equals target id; ties resolve to the lowest token id consistently for exact match, top-k rank and calibration",
                "sequence": "sequence exact match = fraction of evaluated windows with at least one scored token for which every scored target token is the top-1 argmax",
            },
            "top_k": {
                "rule": "top-k accuracy counts a target as correct when its deterministic rank <= k; rank = 1 + count(logit_j > logit_target) + count(logit_j == logit_target and j < target_id); top-k = weighted correct weight / total weight; k bounded to 1..50",
            },
            "calibration": {
                "rule": "equal-width confidence bins over [0,1] (bin i = [i/n,(i+1)/n), last bin includes 1.0) using top-1 predicted probability as confidence and top-1 correctness as outcome; weighted by token weights",
                "formula": "ECE = sum_b (W_b / W) * |accuracy_b - mean_confidence_b|; MCE = max_b |accuracy_b - mean_confidence_b|; empty bins are reported with null means",
            },
            "confusion": {
                "rule": "counts pair (target token id, top-1 predicted token id) over included scored tokens; per-target accuracy = correct / count; bounded top-N output for display",
            },
            "completion_sampling": {
                "stop_rules": "on each generated token: EOS (tokenizer EOS id plus standard chat/end special ids) stops immediately when stop_on_eos=true; otherwise the earliest matching custom stop string in decoded completion stops (completion_text truncates before the matched stop string); otherwise generation stops at requested max_new_tokens or when the bounded context is exhausted",
                "sampling": "temperature=0 uses deterministic argmax with no randomness; temperature>0 samples with an isolated per-prompt torch.Generator seeded from sample_config.seed and never touches the global torch RNG; used seeds/temperatures/stop reasons are reported and all continuations are labelled sampled or greedy",
                "prompt_truncation": "generation context is bounded to min(model position limit, 512) tokens; prompt_truncation=reject marks a prompt unavailable when it exceeds the bound or leaves no room; prompt_truncation=left keeps the most recent tokens that leave room up to max_new_tokens (at least one prompt token) and reports dropped prompt tokens; teacher-forced prompt scoring uses the same window config as dataset evaluation",
            },
            "comparison": {
                "paired": "checkpoints are compared only when tokenizer fingerprint, evaluated example fingerprint (row ids/window tokens/labels) and evaluation_rows fingerprint match; paired example deltas = candidate mean NLL minus baseline mean NLL for each aligned window (negative = improvement)",
                "uncertainty": "deterministic paired bootstrap over aligned windows using an isolated random.Random(seed) (no global RNG): percentile 95% CI, paired standard error and improved/regressed/tied counts; token-level worst deltas are also reported",
                "train_validation_gap": "diagnostic only: train split is read through CorpusStore.train_rows with the same window config and bounded example cap; gap = validation mean NLL - train mean NLL (positive means validation is harder than train); never used as held-out evidence and never fed back into training",
            },
            "validation_vs_test": {
                "validation": "split=validation reads held-out validation rows via CorpusStore.evaluation_rows; suitable for tuning and model selection",
                "test": "split=test requires confirm_final_test=true, is labelled explicit final test, and every successful final-test evaluation is appended to this workspace's owner-private final-test ledger; test rows are never mixed with validation implicitly",
                "train": "split=train is a fit diagnostic only (labelled not held-out) and exists for train/validation gap inspection",
            },
            "ablations_and_probes": {
                "unigram_context": "deterministic ablation: selected scored positions are re-forwarded with only the immediate previous input token (context length 1, positions reset to 0) and compared with their full-window NLL; no RNG",
                "uniform_logits": "analytic baseline: NLL=ln(vocab_size) per scored token; delta = model mean NLL - ln(V) (negative is better than uniform)",
                "context_retention": "fixed deterministic subset of scored positions with sufficient context is re-forwarded with suffix contexts of lengths K (positions reset to 0); reports mean NLL per K, delta vs full window and normalized retention (nll_1 - nll_K)/(nll_1 - nll_full) when denominator differs",
                "position_buckets": "full-window NLL grouped by target local position (available input context length) as a derived display of how prediction changes with context within a window",
            },
        },
        "labels": copy.deepcopy(LABELS),
    }


# ------------------------------------------------------------------ request validation helpers
def _resolve_eval_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "config must be an object of evaluation window settings",
                   reason="invalid_config", field="config")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in EVAL_CONFIG_KEYS)
    if unknown:
        raise _err("invalid_request", f"unknown evaluation config field(s): {', '.join(unknown)}",
                   reason="invalid_config", field="config", allowed=list(EVAL_CONFIG_KEYS))
    merged = copy.deepcopy(DEFAULT_EVAL_CONFIG)
    for k, v in raw.items():
        merged[str(k)] = copy.deepcopy(v)
    L = merged.get("sequence_length")
    if not _is_int(L) or int(L) < 2 or int(L) > BATCHMOD.MAX_SEQ_LEN:
        raise _err("invalid_request", f"sequence_length must be an integer in [2, {BATCHMOD.MAX_SEQ_LEN}]",
                   reason="invalid_config", field="sequence_length", value=L)
    stride = merged.get("stride")
    if stride is not None:
        if not _is_int(stride) or int(stride) < 1 or int(stride) > int(L):
            raise _err("invalid_request", "stride must be an integer in [1, sequence_length] or null",
                       reason="invalid_config", field="stride", value=stride)
    for key in ("truncation", "add_bos", "add_eos"):
        if not isinstance(merged.get(key), bool):
            raise _err("invalid_request", f"{key} must be a boolean", reason="invalid_config", field=key)
    if merged.get("padding_side") not in ("left", "right"):
        raise _err("invalid_request", "padding_side must be left or right", reason="invalid_config",
                   field="padding_side")
    if merged.get("chat_loss") not in BATCHMOD.CHAT_LOSS_MODES:
        raise _err("invalid_request", f"chat_loss must be one of {list(BATCHMOD.CHAT_LOSS_MODES)}",
                   reason="invalid_config", field="chat_loss")
    # Keep only LossEngine window keys; microbatch_size/sampler/seed are inert for evaluation.
    return merged


def _resolve_sample_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "sample_config must be an object", reason="invalid_request", field="sample_config")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in _SAMPLE_KEYS)
    if unknown:
        raise _err("invalid_request", f"unknown sample_config field(s): {', '.join(unknown)}",
                   reason="invalid_request", field="sample_config", allowed=sorted(_SAMPLE_KEYS))
    merged = copy.deepcopy(DEFAULT_SAMPLE_CONFIG)
    for k, v in raw.items():
        merged[str(k)] = copy.deepcopy(v)
    mp = merged.get("max_prompts")
    if not _is_int(mp) or mp < 1 or mp > 4:
        raise _err("invalid_request", "sample_config.max_prompts must be an integer in [1, 4]",
                   reason="invalid_request", field="sample_config.max_prompts")
    mn = merged.get("max_new_tokens")
    if not _is_int(mn) or mn < 1 or mn > MAX_GEN_TOKENS:
        raise _err("invalid_request", f"sample_config.max_new_tokens must be an integer in [1, {MAX_GEN_TOKENS}]",
                   reason="invalid_request", field="sample_config.max_new_tokens")
    temp = merged.get("temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(float(temp)) or float(temp) < 0.0 or float(temp) > 2.0:
        raise _err("invalid_request", "sample_config.temperature must be a finite number in [0, 2]",
                   reason="invalid_request", field="sample_config.temperature")
    seed = merged.get("seed")
    if not _is_int(seed) or seed < 0 or seed > (1 << 63) - 1:
        raise _err("invalid_request", "sample_config.seed must be an integer in [0, 2^63-1]",
                   reason="invalid_request", field="sample_config.seed")
    if not isinstance(merged.get("stop_on_eos"), bool):
        raise _err("invalid_request", "sample_config.stop_on_eos must be a boolean",
                   reason="invalid_request", field="sample_config.stop_on_eos")
    stops = merged.get("stop_strings")
    if stops is None:
        stops = []
    if not isinstance(stops, list) or len(stops) > MAX_STOP_STRINGS:
        raise _err("invalid_request", f"sample_config.stop_strings must be a list of at most {MAX_STOP_STRINGS} strings",
                   reason="invalid_request", field="sample_config.stop_strings")
    clean_stops: list[str] = []
    for s in stops:
        if not isinstance(s, str) or not s or len(s) > MAX_STOP_CHARS or _CTRL_RE.search(s):
            raise _err("invalid_request", f"each stop string must be 1..{MAX_STOP_CHARS} printable characters",
                       reason="invalid_request", field="sample_config.stop_strings")
        if s not in clean_stops:
            clean_stops.append(s)
    merged["stop_strings"] = clean_stops
    merged["max_prompts"] = int(mp)
    merged["max_new_tokens"] = int(mn)
    merged["temperature"] = float(temp)
    merged["seed"] = int(seed)
    return merged


def _parse_metric_options(body: Mapping[str, Any], *, default_samples: bool) -> dict[str, Any]:
    max_examples = body.get("max_examples", DEFAULT_MAX_EXAMPLES)
    if not _is_int(max_examples) or max_examples < 1 or max_examples > MAX_EVAL_EXAMPLES:
        raise _err("invalid_request", f"max_examples must be an integer in [1, {MAX_EVAL_EXAMPLES}]",
                   reason="invalid_max_examples", field="max_examples")
    weighting = body.get("weighting", DEFAULT_WEIGHTING)
    if weighting not in ("token", "sampling_weight"):
        raise _err("invalid_request", "weighting must be 'token' or 'sampling_weight'",
                   reason="invalid_weighting", field="weighting")
    bins = body.get("calibration_bins", DEFAULT_CALIBRATION_BINS)
    if not _is_int(bins) or bins < 2 or bins > MAX_CALIBRATION_BINS:
        raise _err("invalid_request", f"calibration_bins must be an integer in [2, {MAX_CALIBRATION_BINS}]",
                   reason="invalid_calibration_bins", field="calibration_bins")
    top_k_raw = body.get("top_k", DEFAULT_TOP_K)
    if not isinstance(top_k_raw, list) or not top_k_raw or len(top_k_raw) > 12:
        raise _err("invalid_request", "top_k must be a short non-empty list of integers",
                   reason="invalid_top_k", field="top_k")
    top_k: list[int] = []
    for k in top_k_raw:
        if not _is_int(k) or k < 1 or k > MAX_TOP_K:
            raise _err("invalid_request", f"each top_k entry must be an integer in [1, {MAX_TOP_K}]",
                       reason="invalid_top_k", field="top_k")
        if int(k) not in top_k:
            top_k.append(int(k))
    top_k.sort()
    if 1 not in top_k:
        top_k = [1] + top_k
    worst = body.get("worst_positions", DEFAULT_WORST_POSITIONS)
    if not _is_int(worst) or worst < 1 or worst > MAX_WORST:
        raise _err("invalid_request", f"worst_positions must be an integer in [1, {MAX_WORST}]",
                   reason="invalid_worst_positions", field="worst_positions")
    include_samples = body.get("include_samples", default_samples)
    if not isinstance(include_samples, bool):
        raise _err("invalid_request", "include_samples must be a boolean", reason="invalid_request",
                   field="include_samples")
    sample_config = _resolve_sample_config(body.get("sample_config"))
    ablations_raw = body.get("ablations", [])
    if ablations_raw is None:
        ablations_raw = []
    if not isinstance(ablations_raw, list):
        raise _err("invalid_request", "ablations must be a list", reason="invalid_request", field="ablations")
    ablations: list[str] = []
    for name in ablations_raw:
        if not isinstance(name, str) or name not in ALLOWED_ABLATIONS:
            raise _err("invalid_request", f"ablations must contain only {list(ALLOWED_ABLATIONS)}",
                       reason="unsupported_ablation", field="ablations")
        if name not in ablations:
            ablations.append(name)
    probes_raw = body.get("probes", {})
    if probes_raw is None:
        probes_raw = {}
    if not isinstance(probes_raw, Mapping):
        raise _err("invalid_request", "probes must be an object", reason="invalid_request", field="probes")
    unknown_probe = sorted(k for k in probes_raw.keys() if k not in ("context_lengths", "max_positions"))
    if unknown_probe:
        raise _err("invalid_request", f"unknown probes field(s): {', '.join(unknown_probe)}",
                   reason="invalid_request", field="probes")
    lens_raw = probes_raw.get("context_lengths", DEFAULT_PROBE_LENGTHS)
    if not isinstance(lens_raw, list) or len(lens_raw) > MAX_PROBE_LENGTHS:
        raise _err("invalid_request", f"probes.context_lengths must be a list of at most {MAX_PROBE_LENGTHS} integers",
                   reason="invalid_request", field="probes.context_lengths")
    lengths: list[int] = []
    for k in lens_raw:
        if not _is_int(k) or k < 1 or k > BATCHMOD.MAX_SEQ_LEN:
            raise _err("invalid_request", "each probe context length must be an integer in [1, sequence_length max 512]",
                       reason="invalid_request", field="probes.context_lengths")
        if int(k) not in lengths:
            lengths.append(int(k))
    lengths.sort()
    max_positions = probes_raw.get("max_positions", 8)
    if not _is_int(max_positions) or max_positions < 1 or max_positions > MAX_ABLATION_POSITIONS:
        raise _err("invalid_request", f"probes.max_positions must be an integer in [1, {MAX_ABLATION_POSITIONS}]",
                   reason="invalid_request", field="probes.max_positions")
    prompt_truncation = body.get("prompt_truncation", "reject")
    if prompt_truncation not in ("reject", "left"):
        raise _err("invalid_request", "prompt_truncation must be 'reject' or 'left'",
                   reason="invalid_prompt_truncation", field="prompt_truncation")
    return {
        "max_examples": int(max_examples),
        "weighting": weighting,
        "calibration_bins": int(bins),
        "top_k": top_k,
        "worst_positions": int(worst),
        "include_samples": bool(include_samples),
        "sample_config": sample_config,
        "ablations": ablations,
        "probes": {"context_lengths": lengths, "max_positions": int(max_positions)},
        "prompt_truncation": prompt_truncation,
    }


def _parse_custom_prompts(raw: Any) -> list[dict[str, Any]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise _err("invalid_request", "custom_prompts must be a list", reason="invalid_request", field="custom_prompts")
    if len(raw) > MAX_CUSTOM_PROMPTS:
        raise _err("invalid_request", f"custom_prompts is bounded to {MAX_CUSTOM_PROMPTS} prompts",
                   reason="too_many_prompts", field="custom_prompts")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            text, expected = item, None
        elif isinstance(item, Mapping):
            unknown = sorted(str(k) for k in item.keys() if str(k) not in ("text", "expected"))
            if unknown:
                raise _err("invalid_request", f"custom prompt {i} has unknown field(s): {', '.join(unknown)}",
                           reason="invalid_request", field="custom_prompts")
            text = item.get("text")
            expected = item.get("expected")
        else:
            raise _err("invalid_request", "each custom prompt must be a string or {text, expected}",
                       reason="invalid_request", field="custom_prompts")
        if not isinstance(text, str) or not text or len(text) > MAX_PROMPT_CHARS or _CTRL_RE.search(text):
            raise _err("invalid_request", f"custom prompt {i} must be 1..{MAX_PROMPT_CHARS} characters of text",
                       reason="invalid_prompt", field="custom_prompts")
        if expected is not None:
            if not isinstance(expected, str) or len(expected) > MAX_PROMPT_CHARS or _CTRL_RE.search(expected):
                raise _err("invalid_request", f"custom prompt {i} expected must be a bounded string",
                           reason="invalid_prompt", field="custom_prompts")
        out.append({"index": i, "text": text, "expected": expected})
    return out if out else []


def _parse_split_request(body: Mapping[str, Any]) -> dict[str, Any]:
    split = body.get("split", "validation")
    if split not in ("validation", "test", "train"):
        raise _err("invalid_request", "split must be validation, test or train (train is a fit diagnostic only)",
                   reason="invalid_split", field="split")
    confirm = body.get("confirm_final_test", False)
    if not isinstance(confirm, bool):
        raise _err("invalid_request", "confirm_final_test must be a boolean",
                   reason="invalid_request", field="confirm_final_test")
    if split == "test" and confirm is not True:
        raise _err("final_test_confirmation_required",
                   "split=test is an explicit final test; set confirm_final_test=true to run it",
                   status=409, reason="final_test_confirmation_required", split="test")
    dataset_id = body.get("dataset_id")
    if dataset_id is not None and (not isinstance(dataset_id, str) or not dataset_id.strip()
                                   or len(dataset_id) > 160):
        raise _err("invalid_request", "dataset_id must be a non-empty string", reason="invalid_request",
                   field="dataset_id")
    expected_revision = body.get("expected_revision")
    if expected_revision is not None and (not _is_int(expected_revision) or int(expected_revision) < 0):
        raise _err("invalid_request", "expected_revision must be a non-negative integer",
                   reason="invalid_request", field="expected_revision")
    return {
        "split": split,
        "confirm_final_test": bool(confirm),
        "dataset_id": dataset_id,
        "expected_revision": (int(expected_revision) if expected_revision is not None else None),
    }


# ------------------------------------------------------------------ evaluation run store
_STORE_LOCKS: dict[str, threading.RLock] = {}
_STORE_LOCKS_GUARD = threading.Lock()


def _store_lock(root: Path) -> threading.RLock:
    key = str(root)
    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STORE_LOCKS[key] = lock
        return lock


class EvalStore:
    """Owner-private bounded evaluation run history and final-test ledger."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "eval"
        self.runs_dir = self.root / "runs"
        self.ledger_path = self.root / "final_tests.json"
        self._lock = _store_lock(self.root)

    def _check_root(self, *, create: bool) -> Path:
        for p in (self.root, self.runs_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "evaluation storage must not be a symlink", status=409, reason="unsafe_path")
        if create:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                os.chmod(self.root, 0o700)
                self.runs_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(self.runs_dir, 0o700)
            except Exception:
                raise _err("write_failed", "could not create evaluation storage", status=500,
                           reason="eval_store_failed") from None
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve() if self.root.exists() else ws_r / "eval"
        except Exception:
            raise _err("unsafe_path", "cannot resolve evaluation storage", status=409, reason="unsafe_path")
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "evaluation storage escaped the workspace directory", status=409,
                       reason="unsafe_path")
        return self.root

    def _validate_run_id(self, run_id: Any) -> str:
        if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
            raise _err("invalid_request", "invalid evaluation run id", reason="invalid_run_id")
        return run_id

    def _path(self, run_id: str) -> Path:
        return self.runs_dir / f"{self._validate_run_id(run_id)}.json"

    def _summary(self, record: Mapping[str, Any]) -> dict[str, Any]:
        result = record.get("result") if isinstance(record.get("result"), Mapping) else {}
        metrics = result.get("metrics") if isinstance(result.get("metrics"), Mapping) else {}
        subj = result.get("subject") if isinstance(result.get("subject"), Mapping) else {}
        split = result.get("split") if isinstance(result.get("split"), Mapping) else {}
        cps = []
        if record.get("record_type") == "comparison":
            cps = [str(c.get("checkpoint_id")) for c in result.get("checkpoints") or [] if isinstance(c, Mapping)]
        elif subj.get("checkpoint_id"):
            cps = [str(subj.get("checkpoint_id"))]
        return {
            "run_id": record.get("run_id"),
            "record_type": record.get("record_type"),
            "created_at": record.get("created_at"),
            "available": bool(result.get("available", False)),
            "reason": result.get("reason"),
            "split": split.get("name"),
            "explicit_final_test": bool(split.get("explicit_final_test", False)),
            "dataset_id": (result.get("dataset") or {}).get("dataset_id"),
            "dataset_revision": (result.get("dataset") or {}).get("dataset_revision"),
            "checkpoint_ids": cps,
            "checkpoint_name": subj.get("name"),
            "nll_mean": metrics.get("nll_mean"),
            "perplexity": metrics.get("perplexity"),
            "bits_per_byte": (result.get("bytes") or {}).get("bits_per_byte") if isinstance(result.get("bytes"), Mapping) else None,
            "top1_accuracy": ((metrics.get("top_k_accuracy") or {}).get("1") if isinstance(metrics.get("top_k_accuracy"), Mapping) else None),
        }

    def save_run(self, record_type: str, result: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._check_root(create=True)
            run_id = None
            for _ in range(20):
                cand = f"ev-{secrets.token_hex(6)}"
                if not (self.runs_dir / f"{cand}.json").exists():
                    run_id = cand
                    break
            if run_id is None:
                raise _err("write_failed", "could not allocate evaluation run id", status=500, reason="write_failed")
            record = {
                "schema": EVAL_RUN_SCHEMA,
                "version": EVAL_RUN_VERSION,
                "run_id": run_id,
                "record_type": str(record_type),
                "created_at": time.time(),
                "result": _json_sanitize(copy.deepcopy(dict(result))),
            }
            raw = json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(raw) > MAX_RUN_BYTES:
                raise _err("too_large", "evaluation result exceeds stored run size bound", status=413,
                           reason="eval_run_too_large")
            WSMOD._atomic_write(self._path(run_id), raw, mode=0o600)
            self._prune()
            return {"run_id": run_id, "summary": self._summary(record)}

    def _prune(self) -> None:
        try:
            files = sorted([p for p in self.runs_dir.iterdir()
                            if p.is_file() and not p.is_symlink() and p.name.endswith(".json")],
                           key=lambda p: (p.stat().st_mtime_ns, p.name))
        except Exception:
            return
        for p in files[:-MAX_RUNS] if len(files) > MAX_RUNS else []:
            try:
                p.unlink()
            except Exception:
                pass

    def list_runs(self) -> dict[str, Any]:
        with self._lock:
            try:
                self._check_root(create=False)
            except EvalError:
                return {"ok": True, "runs": [], "count": 0}
            runs: list[dict[str, Any]] = []
            if self.runs_dir.is_dir() and not self.runs_dir.is_symlink():
                for p in self.runs_dir.iterdir():
                    if p.is_symlink() or not p.is_file() or not p.name.endswith(".json"):
                        continue
                    try:
                        if p.stat().st_size > MAX_RUN_BYTES:
                            continue
                        rec = _safe_json_load(p.read_text(encoding="utf-8"), what="evaluation run")
                        if not isinstance(rec, dict) or rec.get("schema") != EVAL_RUN_SCHEMA \
                                or int(rec.get("version", 0) or 0) != EVAL_RUN_VERSION \
                                or rec.get("run_id") != p.name[:-5]:
                            continue
                        runs.append(self._summary(rec))
                    except Exception:
                        continue
            runs.sort(key=lambda r: float(r.get("created_at") or 0.0), reverse=True)
            return {"ok": True, "schema": EVAL_RUN_SCHEMA, "version": EVAL_RUN_VERSION,
                    "runs": runs, "count": len(runs)}

    def get_run(self, run_id: Any) -> dict[str, Any]:
        rid = self._validate_run_id(run_id)
        with self._lock:
            self._check_root(create=False)
            p = self._path(rid)
            if p.is_symlink() or not p.is_file():
                raise _err("not_found", "evaluation run was not found in this workspace", status=404,
                           reason="unknown_eval_run", run_id=rid)
            if p.stat().st_size > MAX_RUN_BYTES:
                raise _err("too_large", "evaluation run exceeds size bound", status=413, reason="eval_run_too_large")
            rec = _safe_json_load(p.read_text(encoding="utf-8"), what="evaluation run")
            if not isinstance(rec, dict) or rec.get("schema") != EVAL_RUN_SCHEMA \
                    or int(rec.get("version", 0) or 0) != EVAL_RUN_VERSION or rec.get("run_id") != rid:
                raise _err("corrupt_eval_data", "evaluation run failed schema validation", status=409,
                           reason="corrupt_eval_data")
            return {"ok": True, "schema": EVAL_RUN_SCHEMA, "version": EVAL_RUN_VERSION,
                    "run": rec, "labels": copy.deepcopy(LABELS)}

    def delete_run(self, run_id: Any) -> dict[str, Any]:
        rid = self._validate_run_id(run_id)
        with self._lock:
            self._check_root(create=False)
            p = self._path(rid)
            if p.is_symlink() or not p.is_file():
                raise _err("not_found", "evaluation run was not found in this workspace", status=404,
                           reason="unknown_eval_run", run_id=rid)
            p.unlink()
            return {"ok": True, "deleted": rid}

    def _load_ledger(self) -> list[dict[str, Any]]:
        try:
            self._check_root(create=False)
        except EvalError:
            return []
        p = self.ledger_path
        if p.is_symlink() or not p.is_file():
            return []
        try:
            if p.stat().st_size > 4 * 1024 * 1024:
                return []
            obj = _safe_json_load(p.read_text(encoding="utf-8"), what="final-test ledger")
        except Exception:
            return []
        entries = obj.get("entries") if isinstance(obj, dict) else None
        return list(entries) if isinstance(entries, list) else []

    def record_final_test(self, *, run_id: str | None, checkpoint_ids: Sequence[str],
                          dataset: Mapping[str, Any], split: str, summary: Mapping[str, Any],
                          record_type: str = "evaluation") -> dict[str, Any]:
        with self._lock:
            self._check_root(create=True)
            entries = self._load_ledger()
            entry = {
                "at": time.time(),
                "run_id": run_id,
                "record_type": record_type,
                "checkpoint_ids": [str(x) for x in checkpoint_ids],
                "dataset_id": dataset.get("dataset_id"),
                "dataset_revision": dataset.get("dataset_revision"),
                "dataset_fingerprint": dataset.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": dataset.get("evaluation_rows_fingerprint"),
                "split": split,
                "confirmed": True,
                "summary": _json_sanitize(copy.deepcopy(dict(summary))),
            }
            entries.append(entry)
            if len(entries) > MAX_FINAL_TEST_LOG:
                entries = entries[-MAX_FINAL_TEST_LOG:]
            raw = json.dumps({"schema": EVAL_RUN_SCHEMA, "version": EVAL_RUN_VERSION,
                              "entries": entries}, ensure_ascii=True, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
            WSMOD._atomic_write(self.ledger_path, raw, mode=0o600)
            return entry

    def list_final_tests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._load_ledger())


# ------------------------------------------------------------------ checkpoint shadow model
def _model_class_for_config(cfg: Mapping[str, Any]) -> tuple[Any, str]:
    mtype = str(cfg.get("model_type") or "").strip().lower()
    if mtype in ("glassbox_encoder", "glassbox_encoder_decoder") or CROSSMOD.CROSS_CONFIG_KEY in cfg:
        return CROSSMOD.CrossModel, "cross"
    if mtype in ("glassbox_ssm", "glassbox_hybrid") or STATEMOD.STATE_CONFIG_KEY in cfg:
        return STATEMOD.StateModel, "state"
    if mtype == "gpt2":
        return GPT2Model, "gpt2"
    return Model, "decoder"


@contextlib.contextmanager
def open_checkpoint_subject(workspace_dir: Path, store: CHECKPOINTMOD.CheckpointStore,
                            checkpoint_id: Any):
    """Load a validated snapshot into a private shadow model/tokenizer pair."""
    cid = store.validate_id(checkpoint_id)
    bundle = store.load_snapshot(cid)
    manifest = bundle["manifest"]
    cfg = bundle["config"]
    tmp_root = None
    try:
        try:
            tmp_root = tempfile.mkdtemp(prefix=".eval-", dir=str(workspace_dir))
            os.chmod(tmp_root, 0o700)
        except Exception:
            raise _err("write_failed", "could not create private evaluation scratch directory",
                       status=500, reason="eval_scratch_failed") from None
        tmp = Path(tmp_root)
        (tmp / "config.json").write_bytes(bundle["config_bytes"])
        (tmp / "tokenizer.json").write_bytes(bundle["tokenizer_bytes"])
        for name, raw in (bundle.get("aux_files") or {}).items():
            if name in CHECKPOINTMOD.OPTIONAL_FILES and isinstance(raw, (bytes, bytearray)):
                (tmp / name).write_bytes(bytes(raw))
        cls, cls_kind = _model_class_for_config(cfg)
        model_info = {
            "id": cid,
            "adapter_id": (manifest.get("model") or {}).get("adapter_id"),
            "family": (manifest.get("model") or {}).get("family"),
            "fingerprint": (manifest.get("model") or {}).get("weights_digest"),
        }
        try:
            model = cls(tmp, state_dict=bundle["model_tensors"], model_info=model_info)
        except Exception as exc:
            raise _err("model_load_failed", f"checkpoint {cid} could not be instantiated: {type(exc).__name__}",
                       status=409, reason="model_load_failed", checkpoint_id=cid) from None
        try:
            tok = Tok(tmp)
        except Exception as exc:
            raise _err("tokenizer_load_failed", f"checkpoint {cid} tokenizer could not be loaded: {type(exc).__name__}",
                       status=409, reason="tokenizer_load_failed", checkpoint_id=cid) from None
        template_note = None
        template_kind = cfg.get("tokenizer_template")
        if isinstance(template_kind, str) and template_kind:
            try:
                tok.apply_template_profile(template_kind)
                template_note = "applied config tokenizer_template"
            except Exception:
                template_note = "kept tokenizer default template (config template could not be applied)"
        try:
            model.model_id = cid
            model.model_fingerprint = (manifest.get("model") or {}).get("weights_digest")
        except Exception:
            pass
        tok_fp, tok_trained = BATCHMOD._active_tokenizer_fingerprint(tok)
        manifest_tok_fp = (manifest.get("model") or {}).get("tokenizer_fingerprint")
        weights_digest = (manifest.get("model") or {}).get("weights_digest")
        try:
            live_digest = CMP._weight_fingerprint(model, {"weights": {"format": "safetensors"}})
        except Exception:
            live_digest = None
        state = bundle.get("state") if isinstance(bundle.get("state"), Mapping) else {}
        job_progress = (state.get("job") or {}).get("progress") if isinstance(state.get("job"), Mapping) else {}
        manifest_metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), Mapping) else {}
        corpus_meta = manifest.get("corpus") if isinstance(manifest.get("corpus"), Mapping) else {}
        local_training = copy.deepcopy((manifest.get("model") or {}).get("local_training"))
        subject = {
            "kind": "checkpoint",
            "checkpoint_id": cid,
            "name": manifest.get("name"),
            "step": manifest_metrics.get("updates_completed", (job_progress or {}).get("updates_completed")),
            "optimizer_step": manifest_metrics.get("optimizer_step", (job_progress or {}).get("scheduler_step")),
            "created_at": manifest.get("created_at"),
            "weights_digest": weights_digest,
            "live_weight_fingerprint": live_digest,
            "config_digest": (manifest.get("model") or {}).get("config_digest"),
            "adapter_id": (manifest.get("model") or {}).get("adapter_id"),
            "family": getattr(model, "family", (manifest.get("model") or {}).get("family")),
            "architecture_class": cls_kind,
            "model_class": type(model).__name__,
            "param_count": int(sum(int(t.numel()) for t in model.W.values())),
            "tokenizer_fingerprint": tok_fp,
            "tokenizer_trained_codec": bool(tok_trained),
            "tokenizer_template_kind": getattr(tok, "template_kind", None),
            "tokenizer_template_note": template_note,
            "tokenizer_matches_manifest": (str(tok_fp) == str(manifest_tok_fp)) if manifest_tok_fp is not None else None,
            "manifest_checkpoint_schema": manifest.get("schema"),
            "manifest_checkpoint_version": manifest.get("version"),
            "manifest_boundary": (manifest.get("source") or {}).get("boundary"),
            "local_training": local_training,
            "checkpoint_corpus": {
                "dataset_id": corpus_meta.get("dataset_id"),
                "dataset_revision": corpus_meta.get("dataset_revision"),
                "dataset_fingerprint": corpus_meta.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": corpus_meta.get("evaluation_rows_fingerprint"),
            },
            "state_present": bool(state),
        }
        yield {
            "bundle": bundle,
            "manifest": manifest,
            "config": cfg,
            "model": model,
            "tok": tok,
            "subject": subject,
            "scratch_dir": tmp,
        }
    finally:
        if tmp_root:
            try:
                shutil.rmtree(tmp_root, ignore_errors=True)
            except Exception:
                pass


# ------------------------------------------------------------------ window metadata + byte coverage
def _safe_decode(tok: Any, ids: Sequence[int]) -> str:
    try:
        return str(tok.decode([int(x) for x in ids]))
    except Exception:
        return ""


def _build_window_meta(tok: Any, cfg: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                       max_examples: int) -> tuple[list[dict[str, Any]], bool]:
    builder = BATCHMOD._BatchBuilder(tok, cfg, rows)
    out: list[dict[str, Any]] = []
    limited = False
    sorted_rows = sorted(rows, key=lambda r: (str(r.get("split")), str(r.get("row_id"))))
    for row in sorted_rows:
        rid = str(row.get("row_id"))
        if len(out) >= max_examples:
            try:
                enc0 = builder._encode_row(rid)
                ws0, _ = builder._windows(enc0)
                if ws0:
                    limited = True
            except Exception:
                pass
            if limited:
                break
            continue
        try:
            enc = builder._encode_row(rid)
            windows, dropped = builder._windows(enc)
        except Exception as exc:
            raise _err("evaluation_encoding_error", f"failed to encode evaluation row: {type(exc).__name__}",
                       status=409, reason="evaluation_encoding_error") from None
        text = str(enc.get("rendered_text") or "")
        off = tok.encode_with_offsets(text)
        off_ids = [int(x) for x in (off.get("ids") or [])]
        off_spans = list(off.get("offsets") or [])
        add_bos = bool(cfg.get("add_bos"))
        span_table: list[dict[str, Any]] = []
        for t in enc["tokens"]:
            if str(t.get("kind")) in ("bos", "eos"):
                span_table.append({"kind": "special", "span": None})
                continue
            ci = int(t.get("stream_index", -1)) - (1 if add_bos else 0)
            tid = int(t["id"])
            if 0 <= ci < len(off_ids) and off_ids[ci] == tid and ci < len(off_spans):
                try:
                    a, b = int(off_spans[ci][0]), int(off_spans[ci][1])
                except Exception:
                    a, b = -1, -1
                if 0 <= a <= b <= len(text):
                    span_table.append({"kind": "span" if b > a else "zero", "span": [a, b] if b > a else None})
                    continue
            span_table.append({"kind": "invalid", "span": None})
        for wi, window in enumerate(windows):
            if len(out) >= max_examples:
                limited = True
                break
            last = wi == len(windows) - 1
            win_tokens = [copy.deepcopy(dict(t)) for t in window]
            win_spans = []
            for t in win_tokens:
                si = int(t.get("stream_index", -1))
                win_spans.append(copy.deepcopy(span_table[si]) if 0 <= si < len(span_table)
                                 else {"kind": "invalid", "span": None})
            out.append({
                "row_id": rid,
                "row_split": str(row.get("split")),
                "sampling_weight": float(row.get("sampling_weight", 1.0)),
                "content_hash": row.get("content_hash"),
                "window_index": wi,
                "window_count": len(windows),
                "tokens": win_tokens,
                "window_spans": win_spans,
                "dropped_tokens": int(dropped) if last else 0,
                "rendered_text": text,
                "rendered_sha256": _sha256_text(text),
                "chat_segments": copy.deepcopy(enc.get("chat_segments") or []),
                "is_chat": bool(enc.get("is_chat")),
                "source_kind": enc.get("kind"),
                "add_bos": add_bos,
                "add_eos": bool(cfg.get("add_eos")),
            })
        if len(out) >= max_examples:
            # Check if more windows exist in remaining rows.
            idx = sorted_rows.index(row)
            for row2 in sorted_rows[idx + 1:]:
                try:
                    enc2 = builder._encode_row(str(row2.get("row_id")))
                    ws2, _ = builder._windows(enc2)
                except Exception:
                    ws2 = []
                if ws2:
                    limited = True
                    break
            break
    return out, limited


def aggregate_records(records: Sequence[Mapping[str, Any]], *,
                      calibration_bins: int = DEFAULT_CALIBRATION_BINS,
                      top_k: Sequence[int] = tuple(DEFAULT_TOP_K)) -> dict[str, Any]:
    """Pure weighted metric aggregation used by evaluation and verification checks.

    Each record must contain finite ``nll``, non-negative finite ``weight``,
    ``label``, ``pred``, ``rank`` (1-based with lowest-id tie break) and
    ``confidence`` (top-1 probability in [0, 1]).
    """
    ks = sorted(set(int(k) for k in top_k) | {1})
    total_w = 0.0
    nats = 0.0
    token_count = 0
    skipped = 0
    topk_weight: dict[int, float] = {k: 0.0 for k in ks}
    topk_correct_w: dict[int, float] = {k: 0.0 for k in ks}
    topk_correct_count: dict[int, int] = {k: 0 for k in ks}
    exact_correct_w = 0.0
    exact_correct_count = 0
    bin_w = [0.0] * int(calibration_bins)
    bin_conf = [0.0] * int(calibration_bins)
    bin_correct_w = [0.0] * int(calibration_bins)
    bin_count = [0] * int(calibration_bins)
    bin_correct_count = [0] * int(calibration_bins)
    pairs: dict[tuple[int, int], dict[str, Any]] = {}
    targets: dict[int, dict[str, Any]] = {}
    examples: dict[int, dict[str, Any]] = {}
    for r in records:
        w = _finite_float(r.get("weight", 1.0))
        nll = _finite_float(r.get("nll"))
        if w is None or w <= 0.0 or nll is None:
            skipped += 1
            continue
        try:
            label = int(r["label"])
            pred = int(r["pred"])
            rank = int(r["rank"])
            conf = float(r["confidence"])
        except Exception:
            skipped += 1
            continue
        if not math.isfinite(conf):
            skipped += 1
            continue
        conf = min(1.0, max(0.0, conf))
        total_w += w
        token_count += 1
        nats += w * nll
        correct = (rank <= 1)
        if correct:
            exact_correct_w += w
            exact_correct_count += 1
        for k in ks:
            topk_weight[k] += w
            if rank <= k:
                topk_correct_w[k] += w
                topk_correct_count[k] += 1
        bi = min(int(calibration_bins) - 1, max(0, int(conf * int(calibration_bins))))
        bin_w[bi] += w
        bin_conf[bi] += w * conf
        bin_count[bi] += 1
        if correct:
            bin_correct_w[bi] += w
            bin_correct_count[bi] += 1
        key = (label, pred)
        ent = pairs.get(key)
        if ent is None:
            ent = {"label": label, "pred": pred, "count": 0, "weight": 0.0}
            pairs[key] = ent
        ent["count"] += 1
        ent["weight"] += w
        tent = targets.get(label)
        if tent is None:
            tent = {"label": label, "count": 0, "weight": 0.0, "correct_count": 0, "correct_weight": 0.0, "nats": 0.0}
            targets[label] = tent
        tent["count"] += 1
        tent["weight"] += w
        tent["nats"] += w * nll
        if correct:
            tent["correct_count"] += 1
            tent["correct_weight"] += w
        exk = int(r.get("example", 0))
        ex = examples.get(exk)
        if ex is None:
            ex = {"weight": 0.0, "nats": 0.0, "tokens": 0, "correct": 0, "all_correct": True}
            examples[exk] = ex
        ex["weight"] += w
        ex["nats"] += w * nll
        ex["tokens"] += 1
        if correct:
            ex["correct"] += 1
        else:
            ex["all_correct"] = False
    nll_mean = (nats / total_w) if total_w > 0.0 else None
    perplexity = None
    perplexity_overflow = False
    if nll_mean is not None:
        if nll_mean > 709.0:
            perplexity_overflow = True
        elif nll_mean < -745.0:
            perplexity = 0.0
        else:
            try:
                val = math.exp(nll_mean)
                if math.isfinite(val):
                    perplexity = val
                else:
                    perplexity_overflow = True
            except OverflowError:
                perplexity_overflow = True
    topk_acc = {}
    for k in ks:
        topk_acc[str(k)] = (topk_correct_w[k] / total_w) if total_w > 0.0 else None
    seq_examples = list(examples.values())
    seq_exact = (sum(1 for e in seq_examples if e["all_correct"]) / len(seq_examples)) if seq_examples else None
    cal_bins = []
    ece = 0.0
    mce = 0.0
    ece_available = total_w > 0.0
    for i in range(int(calibration_bins)):
        lo = i / int(calibration_bins)
        hi = (i + 1) / int(calibration_bins)
        w_i = bin_w[i]
        if w_i > 0.0:
            mean_conf = bin_conf[i] / w_i
            acc = bin_correct_w[i] / w_i
            gap = acc - mean_conf
            ece += (w_i / total_w) * abs(gap)
            mce = max(mce, abs(gap))
            cal_bins.append({
                "index": i, "lo": lo, "hi": hi, "upper_inclusive": i == int(calibration_bins) - 1,
                "count": bin_count[i], "weight": w_i, "correct_count": bin_correct_count[i],
                "correct_weight": bin_correct_w[i], "mean_confidence": mean_conf,
                "accuracy": acc, "gap": gap, "empty": False,
            })
        else:
            cal_bins.append({
                "index": i, "lo": lo, "hi": hi, "upper_inclusive": i == int(calibration_bins) - 1,
                "count": 0, "weight": 0.0, "correct_count": 0, "correct_weight": 0.0,
                "mean_confidence": None, "accuracy": None, "gap": None, "empty": True,
            })
    return {
        "token_count": token_count,
        "skipped_count": skipped,
        "effective_count": total_w,
        "weight_sum": total_w,
        "nats": nats,
        "nll_mean": nll_mean,
        "perplexity": perplexity,
        "perplexity_overflow": bool(perplexity_overflow),
        "exact_match": {
            "token_accuracy": (exact_correct_w / total_w) if total_w > 0.0 else None,
            "correct_count": exact_correct_count,
            "correct_weight": exact_correct_w,
            "weight_sum": total_w,
            "token_count": token_count,
            "sequence_exact_match": seq_exact,
            "sequence_correct_examples": sum(1 for e in seq_examples if e["all_correct"]),
            "sequence_example_count": len(seq_examples),
        },
        "top_k": {
            "ks": ks,
            "accuracy": topk_acc,
            "correct_tokens": {str(k): topk_correct_count[k] for k in ks},
            "correct_weight": {str(k): topk_correct_w[k] for k in ks},
            "weight_sum": total_w,
            "token_count": token_count,
        },
        "top_k_accuracy": topk_acc,
        "calibration": {
            "bins": int(calibration_bins),
            "available": bool(ece_available),
            "ece": ece if ece_available else None,
            "mce": mce if ece_available else None,
            "weight_sum": total_w,
            "bin_edges": [i / int(calibration_bins) for i in range(int(calibration_bins) + 1)],
            "bins_detail": cal_bins,
            "formula": "ECE = sum_b (W_b/W)*|accuracy_b - mean_confidence_b|",
        },
        "confusion": {
            "pairs": [
                {"label": k[0], "pred": k[1], "count": v["count"], "weight": v["weight"]}
                for k, v in sorted(pairs.items(), key=lambda kv: (-kv[1]["count"], kv[0][0], kv[0][1]))[:40]
            ],
            "by_target": [
                {
                    "label": v["label"], "count": v["count"], "weight": v["weight"],
                    "correct_count": v["correct_count"], "correct_weight": v["correct_weight"],
                    "accuracy": (v["correct_count"] / v["count"]) if v["count"] else None,
                    "mean_nll": (v["nats"] / v["weight"]) if v["weight"] > 0 else None,
                }
                for v in sorted(targets.values(), key=lambda x: (-x["count"], x["label"]))[:25]
            ],
        },
        "examples_basic": {
            str(k): {
                "weight": v["weight"], "nats": v["nats"], "tokens": v["tokens"],
                "mean_nll": (v["nats"] / v["weight"]) if v["weight"] > 0 else None,
                "accuracy": (v["correct"] / v["tokens"]) if v["tokens"] else None,
                "sequence_exact_match": bool(v["all_correct"]),
            } for k, v in sorted(examples.items())
        },
    }


def _byte_coverage(tok: Any, window_meta: Sequence[Mapping[str, Any]],
                   records_by_example: Sequence[Sequence[Mapping[str, Any]]],
                   objective: str) -> dict[str, Any]:
    ln2 = math.log(2.0)
    base = {
        "available": False,
        "reason": None,
        "bits_per_byte": None,
        "nats_scored": None,
        "bits_scored": None,
        "scored_utf8_bytes": None,
        "rendered_utf8_bytes": None,
        "unscored_rendered_utf8_bytes": None,
        "template_only_utf8_bytes": None,
        "content_utf8_bytes": None,
        "scored_token_count": 0,
        "zero_span_target_tokens": 0,
        "invalid_span_target_tokens": 0,
        "coverage_method": "union of scored target token rendered character spans converted to exact UTF-8 byte intervals; overlapping spans counted once (ticket 39 semantics)",
        "content_only": {
            "available": False, "reason": None, "bits_per_byte": None, "nats_scored": None,
            "bits_scored": None, "scored_utf8_bytes": None, "scored_token_count": 0,
            "excluded_template_bytes": 0,
        },
        "per_example": [],
    }
    if objective != "causal":
        base["reason"] = "byte_coverage_requires_causal_shifted_targets"
        return base
    total_nats = 0.0
    total_spans_bytes = 0
    total_rendered = 0
    total_template = 0
    total_content = 0
    total_zero = 0
    total_invalid = 0
    total_scored_tokens = 0
    content_nats = 0.0
    content_bytes = 0
    content_tokens = 0
    content_unavailable_reason = None
    per_example = []
    for ei, wm in enumerate(window_meta):
        text = str(wm.get("rendered_text") or "")
        prefix = CMP._char_byte_prefix(text)
        text_len = len(text)
        rendered_bytes = int(prefix[-1]) if prefix else 0
        spans: list[list[int]] = []
        span_nlls: list[float] = []
        nats = 0.0
        zero = 0
        invalid = 0
        scored_tokens = 0
        for rec in records_by_example[ei] if ei < len(records_by_example) else []:
            if rec.get("nll") is None or rec.get("included") is False:
                continue
            pos_id = int(rec.get("position_id", -1))
            ti = pos_id + 1
            win_spans = wm.get("window_spans") or []
            if ti < 0 or ti >= len(win_spans):
                invalid += 1
                continue
            info = win_spans[ti]
            kind = str(info.get("kind"))
            if kind == "span":
                sp = info.get("span")
                if not isinstance(sp, (list, tuple)) or len(sp) < 2:
                    invalid += 1
                    continue
                a, b = int(sp[0]), int(sp[1])
                if not (0 <= a < b <= text_len):
                    invalid += 1
                    continue
                spans.append([a, b])
                span_nlls.append(float(rec["nll"]))
                nats += float(rec["nll"])
                scored_tokens += 1
            elif kind == "zero" or kind == "special":
                zero += 1
            else:
                invalid += 1
        merged = CMP._merge_char_intervals(spans)
        byte_intervals = CMP._byte_intervals(merged, prefix)
        scored_bytes = CMP._intervals_bytes(merged, prefix)
        bits = nats / ln2
        bpb = (bits / float(scored_bytes)) if scored_bytes > 0 else None
        segs = list(wm.get("chat_segments") or [])
        if segs:
            content_iv = CMP._merge_char_intervals(
                [[int(s.get("char_start", 0)), int(s.get("char_end", 0))] for s in segs
                 if isinstance(s, Mapping) and str(s.get("kind")) == "content"]
            )
            template_iv = CMP._merge_char_intervals(
                [[int(s.get("char_start", 0)), int(s.get("char_end", 0))] for s in segs
                 if isinstance(s, Mapping) and str(s.get("kind")) != "content"]
            )
        else:
            content_iv = [[0, text_len]] if text_len > 0 else []
            template_iv = []
        content_bytes_e = CMP._intervals_bytes(content_iv, prefix)
        template_bytes_e = CMP._intervals_bytes(template_iv, prefix)
        mixed = False
        content_spans: list[list[int]] = []
        content_nats_e = 0.0
        content_tokens_e = 0
        score_spans = CMP._merge_char_intervals(spans)
        for (a, b) in spans:
            in_c = any(ca <= a and b <= cb for ca, cb in content_iv)
            in_t = any(ta <= a and b <= tb for ta, tb in template_iv)
            if not in_c and not in_t:
                mixed = True
                break
        if not mixed:
            for (a, b), nll_i in zip(spans, span_nlls):
                if any(ca <= a and b <= cb for ca, cb in content_iv):
                    content_spans.append([a, b])
                    content_nats_e += nll_i
                    content_tokens_e += 1
        if mixed:
            content_part = {
                "available": False, "reason": "ambiguous_mixed_template_content_boundary",
                "bits_per_byte": None, "nats_scored": None, "bits_scored": None,
                "scored_utf8_bytes": None, "scored_token_count": 0,
                "excluded_template_bytes": int(template_bytes_e),
                "content_utf8_bytes": int(content_bytes_e),
                "template_only_utf8_bytes": int(template_bytes_e),
            }
            if content_unavailable_reason is None:
                content_unavailable_reason = "ambiguous_mixed_template_content_boundary"
        else:
            c_merged = CMP._merge_char_intervals(content_spans)
            c_bytes = CMP._intervals_bytes(c_merged, prefix)
            c_bits = content_nats_e / ln2
            content_part = {
                "available": bool(c_bytes > 0),
                "reason": None if c_bytes > 0 else "zero_scored_byte_denominator",
                "bits_per_byte": (c_bits / float(c_bytes)) if c_bytes > 0 else None,
                "nats_scored": content_nats_e,
                "bits_scored": c_bits,
                "scored_utf8_bytes": int(c_bytes),
                "scored_token_count": content_tokens_e,
                "excluded_template_bytes": int(template_bytes_e),
                "content_utf8_bytes": int(content_bytes_e),
                "template_only_utf8_bytes": int(template_bytes_e),
            }
        per_example.append({
            "example_index": ei,
            "row_id": wm.get("row_id"),
            "window_index": wm.get("window_index"),
            "rendered_utf8_bytes": int(rendered_bytes),
            "scored_utf8_bytes": int(scored_bytes),
            "scored_rendered_byte_intervals": byte_intervals,
            "unscored_rendered_utf8_bytes": int(max(0, rendered_bytes - scored_bytes)),
            "template_only_utf8_bytes": int(template_bytes_e),
            "content_utf8_bytes": int(content_bytes_e),
            "scored_token_count": scored_tokens,
            "zero_span_target_tokens": zero,
            "invalid_span_target_tokens": invalid,
            "nats_scored": nats,
            "bits_scored": bits,
            "bits_per_byte": bpb,
            "content_only": content_part,
        })
        total_nats += nats
        total_spans_bytes += scored_bytes
        total_rendered += rendered_bytes
        total_template += template_bytes_e
        total_content += content_bytes_e
        total_zero += zero
        total_invalid += invalid
        total_scored_tokens += scored_tokens
        if not mixed and not content_unavailable_reason:
            content_nats += content_nats_e
            content_bytes += int(content_part["scored_utf8_bytes"] or 0)
            content_tokens += content_tokens_e
    total_bits = total_nats / ln2
    out = copy.deepcopy(base)
    out.update({
        "nats_scored": total_nats,
        "bits_scored": total_bits,
        "scored_utf8_bytes": int(total_spans_bytes),
        "rendered_utf8_bytes": int(total_rendered),
        "unscored_rendered_utf8_bytes": int(max(0, total_rendered - total_spans_bytes)),
        "template_only_utf8_bytes": int(total_template),
        "content_utf8_bytes": int(total_content),
        "scored_token_count": int(total_scored_tokens),
        "zero_span_target_tokens": int(total_zero),
        "invalid_span_target_tokens": int(total_invalid),
        "per_example": per_example,
        "accounting": {
            "rendered_utf8_bytes": int(total_rendered),
            "template_only_utf8_bytes": int(total_template),
            "content_utf8_bytes": int(total_content),
            "scored_utf8_bytes": int(total_spans_bytes),
            "unscored_rendered_utf8_bytes": int(max(0, total_rendered - total_spans_bytes)),
            "zero_span_target_tokens": int(total_zero),
            "invalid_span_target_tokens": int(total_invalid),
            "note": "rendered/text bytes are per evaluated window's full transformed row text; overlapping stride windows are each accounted independently; union inside each window is counted once",
        },
    })
    if total_invalid > 0:
        out["available"] = False
        out["reason"] = "ambiguous_target_token_offsets"
    elif total_scored_tokens <= 0:
        out["available"] = False
        out["reason"] = "no_scored_target_tokens"
    elif total_spans_bytes <= 0:
        out["available"] = False
        out["reason"] = "zero_scored_byte_denominator"
    else:
        out["available"] = True
        out["reason"] = None
        out["bits_per_byte"] = total_bits / float(total_spans_bytes)
    content = copy.deepcopy(base["content_only"])
    content.update({
        "excluded_template_bytes": int(total_template),
        "content_utf8_bytes": int(total_content),
        "template_only_utf8_bytes": int(total_template),
    })
    if content_unavailable_reason is not None:
        content["available"] = False
        content["reason"] = content_unavailable_reason
    elif content_bytes > 0:
        content["available"] = True
        content["reason"] = None
        content["nats_scored"] = content_nats
        content["bits_scored"] = content_nats / ln2
        content["scored_utf8_bytes"] = int(content_bytes)
        content["scored_token_count"] = int(content_tokens)
        content["bits_per_byte"] = (content_nats / ln2) / float(content_bytes)
    else:
        content["available"] = False
        content["reason"] = "zero_scored_byte_denominator"
    out["content_only"] = content
    return out


# ------------------------------------------------------------------ records / public payload helpers
def _build_records(out: Mapping[str, Any], window_meta: Sequence[Mapping[str, Any]], tok: Any,
                   weighting: str) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]], dict[str, int]]:
    records_by_example: list[list[dict[str, Any]]] = []
    ignored_counts: dict[str, int] = {}
    total_positions = 0
    included_invalid = 0
    examples_out = list(out.get("examples") or [])
    for e, ex in enumerate(examples_out):
        wm = window_meta[e] if e < len(window_meta) else {}
        samp_w = float(wm.get("sampling_weight", 1.0)) if weighting == "sampling_weight" else 1.0
        if not math.isfinite(samp_w) or samp_w < 0.0:
            samp_w = 0.0
        ex_records: list[dict[str, Any]] = []
        for row in ex.get("tokens") or []:
            total_positions += 1
            ignored_reason = str(row.get("ignored_reason") or "none")
            if not row.get("included"):
                ignored_counts[ignored_reason] = ignored_counts.get(ignored_reason, 0) + 1
                continue
            label = row.get("label")
            nll = _finite_float(row.get("nll"))
            top = row.get("top_prediction") if isinstance(row.get("top_prediction"), Mapping) else {}
            rank = row.get("target_rank")
            conf = _finite_float(top.get("prob"))
            pred = top.get("id")
            if nll is None or label is None or rank is None or conf is None or pred is None:
                included_invalid += 1
                continue
            base_w = _finite_float(row.get("weight", 1.0))
            if base_w is None or base_w < 0.0:
                base_w = 0.0
            weight = float(base_w) * float(samp_w)
            rec = {
                "example": int(e),
                "position": int(row.get("position", 0)),
                "position_id": int(row.get("position_id", 0)),
                "row_id": wm.get("row_id"),
                "window_index": wm.get("window_index"),
                "role": row.get("role"),
                "input_id": row.get("input_id"),
                "input_text": row.get("input_text"),
                "input_piece": row.get("input_piece"),
                "label": int(label),
                "label_text": row.get("label_text"),
                "label_piece": row.get("label_piece"),
                "nll": float(nll),
                "smoothed_nll": _finite_float(row.get("smoothed_nll")),
                "target_probability": _finite_float(row.get("target_probability")),
                "rank": int(rank),
                "pred": int(pred),
                "pred_text": top.get("text"),
                "pred_piece": top.get("piece"),
                "confidence": float(conf),
                "weight": float(weight),
                "included": True,
            }
            ex_records.append(rec)
        records_by_example.append(ex_records)
    ignored_counts["included_nonfinite_or_unranked"] = included_invalid
    ignored_counts["total_positions"] = total_positions
    ignored_counts["included_scored"] = int(sum(len(r) for r in records_by_example))
    return records_by_example, [], ignored_counts


def _order_buckets(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    bucket_defs = [
        ("1-2", 1, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9-16", 9, 16),
        ("17-32", 17, 32), ("33-64", 33, 64), ("65+", 65, None),
    ]
    acc = {label: {"count": 0, "weight": 0.0, "nats": 0.0} for label, _, _ in bucket_defs}
    for rec in records:
        ctx = int(rec.get("position_id", 0)) + 1
        label = "65+"
        for name, lo, hi in bucket_defs:
            if ctx >= lo and (hi is None or ctx <= hi):
                label = name
                break
        ent = acc[label]
        ent["count"] += 1
        ent["weight"] += float(rec["weight"])
        ent["nats"] += float(rec["weight"]) * float(rec["nll"])
    out = []
    for label, lo, hi in bucket_defs:
        ent = acc[label]
        out.append({
            "bucket": label, "context_length_min": lo, "context_length_max": hi,
            "token_count": ent["count"], "weight": ent["weight"],
            "mean_nll": (ent["nats"] / ent["weight"]) if ent["weight"] > 0 else None,
        })
    return out


def _worst_positions(records: Sequence[Mapping[str, Any]], window_meta: Sequence[Mapping[str, Any]],
                     tok: Any, limit: int) -> list[dict[str, Any]]:
    ranked = sorted(records, key=lambda r: (-float(r["nll"]), int(r["example"]), int(r["position"])))
    out = []
    for rec in ranked[:limit]:
        e = int(rec["example"])
        wm = window_meta[e] if e < len(window_meta) else {}
        win_tokens = wm.get("tokens") or []
        pos_id = int(rec.get("position_id", 0))
        ctx_ids = [int(t["id"]) for t in win_tokens[:pos_id + 1]][-16:]
        ctx_text = _safe_decode(tok, ctx_ids)
        if len(ctx_text) > 160:
            ctx_text = ctx_text[-160:]
        out.append({
            "example_index": e,
            "position": int(rec["position"]),
            "local_position": pos_id,
            "row_id": rec.get("row_id"),
            "window_index": rec.get("window_index"),
            "role": rec.get("role"),
            "input_id": rec.get("input_id"),
            "input_text": rec.get("input_text"),
            "input_piece": rec.get("input_piece"),
            "label_id": rec.get("label"),
            "label_text": rec.get("label_text"),
            "label_piece": rec.get("label_piece"),
            "nll": rec.get("nll"),
            "target_probability": rec.get("target_probability"),
            "target_rank": rec.get("rank"),
            "top_id": rec.get("pred"),
            "top_text": rec.get("pred_text"),
            "top_piece": rec.get("pred_piece"),
            "top_probability": rec.get("confidence"),
            "weight": rec.get("weight"),
            "context_ids": ctx_ids,
            "context_preview": ctx_text,
            "context_preview_truncated": len(ctx_text) >= 160,
        })
    return out


def _examples_summary(records_by_example: Sequence[Sequence[Mapping[str, Any]]],
                      window_meta: Sequence[Mapping[str, Any]],
                      coverage: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    cov_by_ex = {}
    if isinstance(coverage, Mapping):
        for x in coverage.get("per_example") or []:
            if isinstance(x, Mapping):
                cov_by_ex[int(x.get("example_index", -1))] = x
    out = []
    for e, recs in enumerate(records_by_example):
        wm = window_meta[e] if e < len(window_meta) else {}
        weight = sum(float(r["weight"]) for r in recs)
        nats = sum(float(r["weight"]) * float(r["nll"]) for r in recs)
        mean = (nats / weight) if weight > 0 else None
        correct = sum(1 for r in recs if int(r["rank"]) <= 1)
        worst = max(recs, key=lambda r: float(r["nll"])) if recs else None
        cov = cov_by_ex.get(e)
        out.append({
            "example_index": e,
            "row_id": wm.get("row_id"),
            "window_index": wm.get("window_index"),
            "window_count": wm.get("window_count"),
            "split": wm.get("row_split"),
            "sampling_weight": wm.get("sampling_weight"),
            "token_count": len(recs),
            "effective_weight": weight,
            "sum_weighted_nll": nats,
            "mean_nll": mean,
            "top1_accuracy": (correct / len(recs)) if recs else None,
            "sequence_exact_match": bool(recs and all(int(r["rank"]) <= 1 for r in recs)),
            "worst_position": int(worst["position"]) if worst else None,
            "worst_local_position": int(worst["position_id"]) if worst else None,
            "worst_nll": float(worst["nll"]) if worst else None,
            "dropped_tokens": wm.get("dropped_tokens"),
            "scored_utf8_bytes": (cov or {}).get("scored_utf8_bytes"),
            "bits_per_byte": (cov or {}).get("bits_per_byte"),
        })
    return out


# ------------------------------------------------------------------ context probes / ablations
def _context_probe_forward(model: Any, ids: Sequence[int], target_id: int) -> float | None:
    if not ids:
        return None
    try:
        with torch.no_grad():
            ids_t = torch.tensor([list(int(x) for x in ids)], dtype=torch.long)
            pos_t = torch.arange(len(ids), dtype=torch.float32)
            out = CMP._model_forward(model, ids_t, pos_t, logits="last")
            row = out.logits.reshape(-1).detach().to(torch.float64)
            if not bool(torch.isfinite(row).all().item()):
                return None
            lse = torch.logsumexp(row, dim=-1)
            val = float((lse - row[int(target_id)]).item())
            return val if math.isfinite(val) else None
    except Exception:
        return None


def _run_probes_and_ablations(*, model: Any, window_meta: Sequence[Mapping[str, Any]],
                              records: Sequence[Mapping[str, Any]], objective: str,
                              ablations: Sequence[str], probe_cfg: Mapping[str, Any],
                              metrics: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"ablations": [], "probes": {"available": False, "reason": None}}
    uniform_entry = None
    if "uniform_logits" in ablations or True:
        # Analytic uniform baseline is always reported as a labelled deterministic ablation.
        V = int(getattr(model, "V", 0) or 0)
        if V > 1:
            uniform_nll = math.log(float(V))
            nll_mean = metrics.get("nll_mean")
            uniform_entry = {
                "name": "uniform_logits",
                "kind": "analytic_baseline",
                "description": "constant uniform distribution over V tokens: NLL = ln(V) per scored token; no model forward",
                "vocab_size": V,
                "mean_nll": uniform_nll,
                "model_minus_uniform_nll": (float(nll_mean) - uniform_nll) if nll_mean is not None else None,
                "delta_nll_vs_full": (uniform_nll - float(nll_mean)) if nll_mean is not None else None,
                "deterministic": True,
            }
    ablation_reqs = [a for a in ablations if a != "uniform_logits"]
    need_context = bool(ablation_reqs) or bool(probe_cfg.get("context_lengths"))
    if objective != "causal":
        for name in ablations:
            if name == "uniform_logits" and uniform_entry:
                out["ablations"].append(uniform_entry)
            else:
                out["ablations"].append({"name": name, "available": False, "reason": "ablations_require_causal_model"})
        out["probes"] = {"available": False, "reason": "context_probes_require_causal_model",
                         "context_lengths": [], "max_positions": probe_cfg.get("max_positions")}
        return out
    if not need_context:
        if "uniform_logits" in ablations and uniform_entry:
            out["ablations"].append(uniform_entry)
        out["probes"] = {"available": False, "reason": "probes_not_requested",
                         "context_lengths": [], "max_positions": probe_cfg.get("max_positions")}
        return out
    lengths = list(probe_cfg.get("context_lengths") or [])
    need_k1 = "unigram_context" in ablation_reqs
    all_lengths = sorted(set(lengths) | ({1} if need_k1 else set()))
    if not all_lengths:
        out["probes"] = {"available": False, "reason": "probes_not_requested", "context_lengths": [], "max_positions": probe_cfg.get("max_positions")}
        if "uniform_logits" in ablations and uniform_entry:
            out["ablations"].append(uniform_entry)
        return out
    max_k = max(all_lengths)
    candidates = []
    for rec in records:
        e = int(rec["example"])
        pos_id = int(rec.get("position_id", 0))
        ctx_len = pos_id + 1
        if ctx_len >= max_k and e < len(window_meta):
            candidates.append((e, pos_id, rec))
    if not candidates:
        reason = "insufficient_context_length"
        out["probes"] = {"available": False, "reason": reason,
                         "required_min_context": max_k, "eligible_positions": 0,
                         "context_lengths": all_lengths, "max_positions": probe_cfg.get("max_positions")}
        for name in ablations:
            if name == "uniform_logits" and uniform_entry:
                out["ablations"].append(uniform_entry)
            else:
                out["ablations"].append({
                    "name": name, "available": False, "reason": reason,
                    "required_min_context": max_k, "eligible_positions": 0,
                })
        return out
    # deterministic evenly spaced subset
    cap = int(probe_cfg.get("max_positions", 8))
    if len(candidates) > cap:
        if cap == 1:
            picked = [candidates[len(candidates) // 2]]
        else:
            idxs = sorted(set(int(round(i * (len(candidates) - 1) / (cap - 1))) for i in range(cap)))
            picked = [candidates[i] for i in idxs[:cap]]
    else:
        picked = candidates
    full_nlls = [float(r["nll"]) for _, _, r in picked]
    mean_full = sum(full_nlls) / len(full_nlls)
    per_k: dict[int, list[float]] = {k: [] for k in all_lengths}
    failures = 0
    for e, pos_id, rec in picked:
        wm = window_meta[e]
        win_tokens = wm.get("tokens") or []
        ctx_ids = [int(t["id"]) for t in win_tokens[:pos_id + 1]]
        target_id = int(rec["label"])
        for k in all_lengths:
            suffix = ctx_ids[-k:]
            val = _context_probe_forward(model, suffix, target_id)
            if val is None:
                failures += 1
            else:
                per_k[k].append(val)
    mean_by_k: dict[int, float | None] = {}
    count_by_k: dict[int, int] = {}
    for k in all_lengths:
        vals = per_k[k]
        count_by_k[k] = len(vals)
        mean_by_k[k] = (sum(vals) / len(vals)) if vals else None
    nll_1 = mean_by_k.get(1)
    denom_gain = (nll_1 - mean_full) if (nll_1 is not None) else None
    table = []
    for k in all_lengths:
        mean_k = mean_by_k[k]
        retention = None
        if mean_k is not None and denom_gain is not None and abs(denom_gain) > 1e-15:
            retention = (nll_1 - mean_k) / denom_gain
        table.append({
            "context_length": k,
            "count": count_by_k[k],
            "mean_nll": mean_k,
            "delta_vs_full_nll": (mean_k - mean_full) if mean_k is not None else None,
            "retention_fraction": retention,
        })
    out["probes"] = {
        "available": bool(any(mean_by_k.get(k) is not None for k in all_lengths)),
        "reason": None if any(mean_by_k.get(k) is not None for k in all_lengths) else "probe_forwards_failed",
        "method": "suffix-context re-forward of a fixed deterministic subset of scored positions with positions reset to 0; no RNG",
        "selected_positions": len(picked),
        "eligible_positions": len(candidates),
        "max_positions": cap,
        "full_window_mean_nll": mean_full,
        "context_lengths": all_lengths,
        "table": table,
        "forward_failures": failures,
        "notes": "delta = probe_nll - full_window_nll (positive means less context worse); retention_fraction = (nll_1 - nll_K)/(nll_1 - nll_full), null if denominator is zero",
    }
    for name in ablations:
        if name == "uniform_logits":
            if uniform_entry:
                out["ablations"].append(uniform_entry)
        elif name == "unigram_context":
            mean_1 = mean_by_k.get(1)
            out["ablations"].append({
                "name": "unigram_context",
                "kind": "deterministic_context_ablation",
                "description": "keep only the immediate previous input token (context length 1) for selected scored positions; positions reset to 0",
                "available": bool(mean_1 is not None),
                "reason": None if mean_1 is not None else "probe_forwards_failed",
                "context_length": 1,
                "count": count_by_k.get(1, 0),
                "mean_nll": mean_1,
                "full_window_mean_nll": mean_full,
                "delta_nll_vs_full": (mean_1 - mean_full) if mean_1 is not None else None,
                "deterministic": True,
            })
        else:
            out["ablations"].append({"name": name, "available": False, "reason": "unsupported_ablation"})
    return out


# ------------------------------------------------------------------ completion sampling
def _eos_ids(tok: Any) -> list[int]:
    ids: set[int] = set()
    eos = getattr(tok, "eos_id", None)
    if _is_int(eos):
        ids.add(int(eos))
    special = getattr(tok, "special", {}) or {}
    for name in ("</s>", "<|endoftext|>", "<|im_end|>"):
        tid = special.get(name)
        if _is_int(tid):
            ids.add(int(tid))
    return sorted(ids)


def _generation_context_limit(model: Any) -> int:
    limit = None
    for attr in ("effective_position_limit", "position_context_limit", "P"):
        val = getattr(model, attr, None)
        if _is_int(val) and int(val) > 0:
            limit = int(val)
            break
    if limit is None:
        limit = MAX_GEN_CONTEXT
    return max(2, min(int(limit), MAX_GEN_CONTEXT))


def _generate_one(*, model: Any, tok: Any, prompt_ids: Sequence[int], max_new_tokens: int,
                  temperature: float, seed: int, stop_strings: Sequence[str], stop_on_eos: bool,
                  context_limit: int, prompt_truncation: str) -> dict[str, Any]:
    ids = [int(x) for x in prompt_ids]
    requested = int(max_new_tokens)
    out_base = {
        "available": False,
        "reason": None,
        "context_limit": int(context_limit),
        "requested_max_new_tokens": requested,
        "effective_max_new_tokens": 0,
        "temperature": float(temperature),
        "seed": int(seed),
        "sampled": bool(float(temperature) > 0.0),
        "method": ("seeded local-generator categorical sampling" if float(temperature) > 0.0 else "deterministic greedy argmax"),
        "prompt_token_count": len(ids),
        "prompt_truncated_tokens": 0,
        "prompt_truncation": prompt_truncation,
        "prompt_ids": list(ids),
        "generated_ids": [],
        "generated_tokens": [],
        "generated_text": "",
        "output_text": "",
        "text_before_stop": "",
        "stop_reason": None,
        "matched_stop": None,
        "match_index": None,
        "stop_strings": list(stop_strings),
        "stop_on_eos": bool(stop_on_eos),
        "stop_eos_ids": _eos_ids(tok),
        "labels": {
            "authoritative": "next-token logits are from the shadow checkpoint model in eval mode",
            "sampled": "generated continuations are deterministic argmax or isolated seeded samples, not evidence of general capability",
            "rng": "temperature>0 uses a local torch.Generator only; global torch RNG is never consumed",
        },
    }
    if not ids:
        out_base["reason"] = "empty_prompt"
        return out_base
    truncated = 0
    if prompt_truncation == "left":
        keep = max(1, context_limit - requested)
        if len(ids) > keep:
            truncated = len(ids) - keep
            ids = ids[-keep:]
    elif len(ids) > context_limit:
        out_base["reason"] = "context_limit_exceeded"
        out_base["prompt_token_count"] = len(ids)
        return out_base
    effective_max = min(requested, max(0, context_limit - len(ids)))
    if effective_max <= 0:
        out_base["reason"] = "context_limit_exhausted"
        out_base["prompt_token_count"] = len(ids)
        out_base["prompt_truncated_tokens"] = truncated
        out_base["prompt_ids"] = list(ids)
        return out_base
    if truncated:
        out_base["prompt_token_count"] = len(ids) + truncated
        out_base["prompt_truncated_tokens"] = truncated
        out_base["prompt_ids"] = list(ids)
    gen = None
    if float(temperature) > 0.004:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) & ((1 << 63) - 1))
    current = list(ids)
    generated_ids: list[int] = []
    generated_tokens: list[dict[str, Any]] = []
    generated_text = ""
    stop_reason = None
    matched_stop = None
    match_index = None
    eos_set = set(_eos_ids(tok)) if stop_on_eos else set()
    try:
        with torch.no_grad():
            for step in range(effective_max):
                ids_t = torch.tensor([current], dtype=torch.long)
                pos_t = torch.arange(len(current), dtype=torch.float32)
                fwd = CMP._model_forward(model, ids_t, pos_t, logits="last")
                row = fwd.logits.reshape(-1).detach().to(torch.float64)
                if not bool(torch.isfinite(row).all().item()):
                    stop_reason = "nonfinite_logits"
                    break
                if gen is None:
                    tid = int(torch.argmax(row).item())
                    p = float(torch.softmax(row, dim=-1)[tid].item())
                else:
                    probs = torch.softmax(row / float(temperature), dim=-1)
                    if not bool(torch.isfinite(probs).all().item()):
                        stop_reason = "nonfinite_probabilities"
                        break
                    tid = int(torch.multinomial(probs, 1, generator=gen).item())
                    p = float(probs[tid].item())
                info = LOSSMOD.token_text(tok, tid)
                generated_ids.append(tid)
                generated_tokens.append({
                    "step": step, "id": tid, "text": info.get("text"),
                    "piece": info.get("piece"), "special": info.get("special"),
                    "probability": p if math.isfinite(p) else None,
                    "sampled": bool(gen is not None),
                })
                current.append(tid)
                generated_text = _safe_decode(tok, generated_ids)
                is_eos = tid in eos_set
                found = None
                if stop_strings:
                    hits = [(generated_text.find(s), s) for s in stop_strings if s and s in generated_text]
                    if hits:
                        found = min(hits, key=lambda kv: (kv[0], -len(kv[1])))
                if is_eos:
                    stop_reason = "eos"
                elif found is not None:
                    stop_reason = "stop_string"
                    matched_stop = found[1]
                    match_index = int(found[0])
                elif len(current) >= context_limit:
                    stop_reason = "context_limit"
                elif step + 1 >= effective_max:
                    stop_reason = "max_new_tokens"
                if stop_reason is not None:
                    break
    except Exception as exc:
        out_base["reason"] = f"generation_failed:{type(exc).__name__}"
        out_base["prompt_ids"] = list(ids)
        out_base["effective_max_new_tokens"] = effective_max
        return out_base
    text_before = generated_text
    output_ids = list(generated_ids)
    if stop_reason == "stop_string" and match_index is not None:
        text_before = generated_text[:match_index]
        output_text = text_before
    elif stop_reason == "eos":
        output_ids = generated_ids[:-1] if generated_ids else []
        output_text = _safe_decode(tok, output_ids)
        text_before = output_text
    else:
        output_text = generated_text
    out_base.update({
        "available": stop_reason not in ("nonfinite_logits", "nonfinite_probabilities", "generation_failed"),
        "reason": None,
        "effective_max_new_tokens": effective_max,
        "prompt_ids": list(ids),
        "generated_ids": generated_ids,
        "generated_tokens": generated_tokens,
        "generated_text": generated_text,
        "output_text": output_text,
        "text_before_stop": text_before,
        "stop_reason": stop_reason or "max_new_tokens",
        "matched_stop": matched_stop,
        "match_index": match_index,
        "context_limit_reached": bool(stop_reason == "context_limit"),
    })
    return out_base


def _sample_dataset_completions(*, model: Any, tok: Any, objective: str,
                                window_meta: Sequence[Mapping[str, Any]],
                                sample_cfg: Mapping[str, Any]) -> dict[str, Any]:
    if objective != "causal":
        return {"available": False, "reason": "generation_requires_causal_model", "samples": []}
    context_limit = _generation_context_limit(model)
    seen_rows: set[tuple[Any, Any]] = set()
    samples: list[dict[str, Any]] = []
    max_prompts = int(sample_cfg.get("max_prompts", 2))
    for wm in window_meta:
        key = (wm.get("row_id"), wm.get("window_index"))
        if key in seen_rows:
            continue
        seen_rows.add(key)
        tokens = wm.get("tokens") or []
        ids = [int(t["id"]) for t in tokens]
        if not ids:
            continue
        prompt_len = min(len(ids), 16)
        if len(ids) > 1:
            prompt_len = min(prompt_len, len(ids) - 1)
        prompt_ids = ids[:prompt_len]
        ref_ids = ids[prompt_len:prompt_len + int(sample_cfg.get("max_new_tokens", 8))]
        seed = (int(sample_cfg.get("seed", 42)) + len(samples) * 1000003) & ((1 << 63) - 1)
        gen = _generate_one(
            model=model, tok=tok, prompt_ids=prompt_ids,
            max_new_tokens=int(sample_cfg.get("max_new_tokens", 8)),
            temperature=float(sample_cfg.get("temperature", 0.0)), seed=seed,
            stop_strings=list(sample_cfg.get("stop_strings") or []),
            stop_on_eos=bool(sample_cfg.get("stop_on_eos", True)),
            context_limit=context_limit, prompt_truncation="reject",
        )
        item = {
            "index": len(samples),
            "source": "held-out evaluation window prefix",
            "row_id": wm.get("row_id"),
            "window_index": wm.get("window_index"),
            "prompt_text": _safe_decode(tok, prompt_ids),
            "prompt_ids": prompt_ids,
            "reference_ids": ref_ids,
            "reference_text": _safe_decode(tok, ref_ids),
            "reference_exact_match": (gen.get("output_text") == _safe_decode(tok, ref_ids)) if gen.get("available") else None,
            "value_kind": "sampled" if float(sample_cfg.get("temperature", 0.0)) > 0.0 else "greedy",
            "seed_used": seed,
            **gen,
        }
        samples.append(item)
        if len(samples) >= max_prompts:
            break
    return {
        "available": bool(samples),
        "reason": None if samples else "no_evaluation_windows",
        "method": "fixed-prefix completion samples from evaluated windows; decoded text and reference continuation are derived, generations are deterministic argmax or seeded local samples",
        "sample_config": copy.deepcopy(dict(sample_cfg)),
        "context_limit": context_limit,
        "samples": samples,
        "count": len(samples),
    }


# ------------------------------------------------------------------ evaluation core
def _fetch_split_rows(corpus_store: CORPUSMOD.CorpusStore, *, dataset_id: str,
                      expected_revision: int | None, split: str) -> dict[str, Any]:
    req: dict[str, Any] = {}
    if expected_revision is not None:
        req["expected_revision"] = int(expected_revision)
    try:
        if split in ("validation", "test"):
            ev = corpus_store.evaluation_rows(dataset_id, req)
            rows_all = list(ev.get("rows") or [])
            rows = [{**copy.deepcopy(r), "split": str(r.get("split"))} for r in rows_all
                    if str(r.get("split")) == split]
            if not rows:
                return {
                    "available": False, "reason": "empty_evaluation_split", "split": split,
                    "split_counts": copy.deepcopy(ev.get("split_counts")),
                    "dataset_id": ev.get("dataset_id"), "dataset_revision": ev.get("dataset_revision"),
                    "dataset_fingerprint": ev.get("dataset_fingerprint"),
                    "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
                    "rows_read": len(rows_all), "rows": [],
                }
            return {
                "available": True, "split": split, "rows": rows,
                "split_counts": copy.deepcopy(ev.get("split_counts")),
                "dataset_id": ev.get("dataset_id"), "dataset_revision": int(ev.get("dataset_revision", 0)),
                "dataset_fingerprint": ev.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
                "rows_read": len(rows_all),
                "source": "CorpusStore.evaluation_rows",
                "uses": "CorpusStore.evaluation_rows only (validation/test rows; never train rows)",
                "note": "held-out evaluation is deterministic, read-only, uses no BatchStore sampler/generator state and advances no training RNG",
            }
        tr = corpus_store.train_rows(dataset_id, req)
        raw_rows = list(tr.get("rows") or [])
        rows = [{**copy.deepcopy(r), "split": "train"} for r in raw_rows]
        if not rows:
            return {"available": False, "reason": "empty_train_split", "split": "train",
                    "split_counts": None, "dataset_id": tr.get("dataset_id"),
                    "dataset_revision": tr.get("dataset_revision"),
                    "dataset_fingerprint": tr.get("dataset_fingerprint"),
                    "evaluation_rows_fingerprint": tr.get("train_rows_fingerprint"),
                    "rows_read": 0, "rows": []}
        excl = tr.get("excluded_from_train") or {}
        split_counts = {
            "train": int(tr.get("count", len(rows))),
            "validation": int(excl.get("validation_rows", 0) or 0),
            "test": int(excl.get("test_rows", 0) or 0),
        }
        return {
            "available": True, "split": "train", "rows": rows, "split_counts": split_counts,
            "dataset_id": tr.get("dataset_id"), "dataset_revision": int(tr.get("dataset_revision", 0)),
            "dataset_fingerprint": tr.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": tr.get("train_rows_fingerprint"),
            "rows_read": len(raw_rows),
            "source": "CorpusStore.train_rows",
            "uses": "fit diagnostic only: training rows, NOT held-out; used only for train/validation gap inspection",
            "note": "train diagnostic rows are read-only and never used as held-out evaluation evidence",
        }
    except CORPUSMOD.CorpusError as exc:
        reason = str((exc.details or {}).get("reason") or exc.code)
        if reason in ("split_missing", "empty_split", "empty_validation_rows", "empty_test_rows",
                      "empty_train_split", "split_incomplete"):
            return {
                "available": False, "reason": reason, "split": split,
                "split_counts": copy.deepcopy((exc.details or {}).get("split_counts")),
                "dataset_id": dataset_id, "dataset_revision": expected_revision,
                "dataset_fingerprint": None, "evaluation_rows_fingerprint": None,
                "rows_read": 0, "rows": [], "corpus_code": exc.code,
            }
        raise _err("corpus_error", exc.message, status=exc.status, reason=reason,
                   corpus_code=exc.code, **{k: v for k, v in (exc.details or {}).items() if k != "reason"}) from None


def _loss_engine_for(subject: Mapping[str, Any], *, corpus_store: Any, vocab_store: Any,
                     batch_store: Any) -> LOSSMOD.LossEngine:
    return LOSSMOD.LossEngine(
        model=subject["model"], tok=subject["tok"], model_revision=0,
        model_id=subject["subject"].get("checkpoint_id"),
        model_info={"adapter_id": subject["subject"].get("adapter_id"),
                    "family": subject["subject"].get("family"),
                    "builder": {"vocab_binding": None}},
        corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
        state_revision=0,
    )


def _wrap_loss_error(exc: LOSSMOD.LossError) -> EvalError:
    details = copy.deepcopy(dict(exc.details or {}))
    reason = str(details.pop("reason", None) or exc.code)
    return _err("loss_error", exc.message, status=exc.status, reason=reason,
                loss_code=exc.code, **details)


def _evaluate_rows_with_engine(*, engine: LOSSMOD.LossEngine, subject: Mapping[str, Any],
                               tok: Any, rows: Sequence[Mapping[str, Any]], split: str,
                               cfg_req: Mapping[str, Any], metric_opts: Mapping[str, Any],
                               dataset_meta: Mapping[str, Any], input_mode: str) -> dict[str, Any]:
    """Score one row set with LossEngine and compute all suite metrics."""
    loss_body: dict[str, Any] = {
        "config": {**copy.deepcopy(dict(cfg_req)), "microbatch_size": 1},
        "objective": "auto", "mode": "eval", "smoothing": 0.0,
        "max_examples": int(metric_opts["max_examples"]),
    }
    if input_mode == "dataset" and split in ("validation", "test"):
        try:
            out = engine.evaluate({
                "dataset_id": dataset_meta["dataset_id"],
                "expected_revision": dataset_meta.get("expected_revision"),
                "split": split,
                "config": loss_body["config"], "objective": "auto", "mode": "eval",
                "smoothing": 0.0, "max_examples": loss_body["max_examples"],
            })
        except LOSSMOD.LossError as exc:
            raise _wrap_loss_error(exc) from None
    else:
        try:
            out = engine.evaluate_rows(
                loss_body, rows,
                dataset_id=str(dataset_meta["dataset_id"]),
                dataset_revision=int(dataset_meta.get("dataset_revision") or 0),
                dataset_fingerprint=dataset_meta.get("dataset_fingerprint"),
                evaluation_rows_fingerprint=dataset_meta.get("evaluation_rows_fingerprint"),
                split=str(dataset_meta.get("split") or split),
                split_counts=dataset_meta.get("split_counts"),
                source=str(dataset_meta.get("source") or "custom_rows"),
                uses=dataset_meta.get("uses"), note=dataset_meta.get("note"),
            )
        except LOSSMOD.LossError as exc:
            raise _wrap_loss_error(exc) from None
    ev = out.get("evaluation") or {}
    resolved_cfg = copy.deepcopy(ev.get("config") or {})
    objective = str((out.get("objective") or {}).get("mode") or "causal")
    window_meta, limited = _build_window_meta(tok, resolved_cfg, rows, int(metric_opts["max_examples"]))
    records_by_example, _, ignored_counts = _build_records(out, window_meta, tok, metric_opts["weighting"])
    records = [r for ex in records_by_example for r in ex]
    metrics = aggregate_records(records, calibration_bins=metric_opts["calibration_bins"],
                                top_k=metric_opts["top_k"])
    coverage = _byte_coverage(tok, window_meta, records_by_example, objective)
    coverage["limited_subset"] = bool(limited)
    reduction = out.get("reduction") or {}
    examples_summary = _examples_summary(records_by_example, window_meta, coverage)
    worst = _worst_positions(records, window_meta, tok, metric_opts["worst_positions"])
    # example fingerprint for paired comparison alignment
    fp_examples = [
        {
            "row_id": wm.get("row_id"), "window_index": wm.get("window_index"),
            "token_ids": [int(t["id"]) for t in wm.get("tokens") or []],
            "dropped_tokens": wm.get("dropped_tokens"),
        } for wm in window_meta
    ]
    examples_fingerprint = _sha256_json({
        "objective": objective,
        "tokenizer_fingerprint": (out.get("binding") or {}).get("tokenizer_fingerprint"),
        "config": resolved_cfg,
        "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
        "examples": fp_examples,
    })
    # normalization of confusion entries with token text
    confusion = metrics.get("confusion") or {}
    vocab_cache: dict[int, dict[str, Any]] = {}

    def _tok_info(tid: int) -> dict[str, Any]:
        cache_hit = vocab_cache.get(int(tid))
        if cache_hit is None:
            cache_hit = LOSSMOD.token_text(tok, int(tid))
            vocab_cache[int(tid)] = cache_hit
        return cache_hit

    for pair in confusion.get("pairs") or []:
        li = _tok_info(int(pair["label"]))
        pi = _tok_info(int(pair["pred"]))
        pair["label_text"] = li.get("text")
        pair["label_piece"] = li.get("piece")
        pair["pred_text"] = pi.get("text")
        pair["pred_piece"] = pi.get("piece")
    for item in confusion.get("by_target") or []:
        li = _tok_info(int(item["label"]))
        item["label_text"] = li.get("text")
        item["label_piece"] = li.get("piece")
    # LossEngine's own reduction should agree with unweighted token aggregation
    engine_agreement = None
    if metric_opts["weighting"] == "token" and metrics["nll_mean"] is not None:
        eng_main = _finite_float(reduction.get("main_loss"))
        if eng_main is not None:
            engine_agreement = {
                "loss_engine_main_loss": eng_main,
                "reduced_nll_mean": metrics["nll_mean"],
                "abs_delta": abs(eng_main - metrics["nll_mean"]),
                "consistent": bool(abs(eng_main - metrics["nll_mean"]) <= 1e-9 * max(1.0, abs(eng_main))),
            }
    return {
        "out": out,
        "objective": objective,
        "resolved_config": resolved_cfg,
        "config_derivation": copy.deepcopy(ev.get("config_derivation") or {}),
        "window_meta": window_meta,
        "limited_subset": bool(limited),
        "records_by_example": records_by_example,
        "records": records,
        "metrics": metrics,
        "coverage": coverage,
        "examples_summary": examples_summary,
        "worst_positions": worst,
        "examples_fingerprint": examples_fingerprint,
        "ignored_counts": ignored_counts,
        "loss_engine_reduction": copy.deepcopy(reduction),
        "engine_agreement": engine_agreement,
        "dataset_meta": copy.deepcopy(dict(dataset_meta)),
        "rows_count": len(rows),
    }


def _unavailable_result(*, subject_public: Mapping[str, Any], split: str, dataset_meta: Mapping[str, Any],
                        metric_opts: Mapping[str, Any], cfg_req: Mapping[str, Any],
                        reason: str, split_counts: Any = None, rows_read: int = 0,
                        extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "ok": True,
        "schema": EVAL_SCHEMA,
        "version": EVAL_VERSION,
        "available": False,
        "reason": reason,
        "subject": _json_sanitize(copy.deepcopy(dict(subject_public))),
        "split": {
            "name": split,
            "explicit_final_test": split == "test",
            "final_test_confirmed": split == "test",
            "heldout": split in ("validation", "test"),
            "validation_tuning_allowed": split == "validation",
            "purpose": ("explicit final test" if split == "test" else
                        ("validation tuning/selection" if split == "validation" else "train fit diagnostic (not held-out)")),
        },
        "dataset": {
            "dataset_id": dataset_meta.get("dataset_id"),
            "dataset_revision": dataset_meta.get("dataset_revision"),
            "dataset_fingerprint": dataset_meta.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": dataset_meta.get("evaluation_rows_fingerprint"),
            "split_counts": copy.deepcopy(split_counts if split_counts is not None else dataset_meta.get("split_counts")),
            "rows_read": int(rows_read),
            "windows_evaluated": 0,
            "limited_subset": False,
        },
        "config": _json_sanitize({**dict(DEFAULT_EVAL_CONFIG), **copy.deepcopy(dict(cfg_req)),
                                  "objective": "auto", "mode": "eval", "smoothing": 0.0,
                                  "weighting": metric_opts.get("weighting"),
                                  "calibration_bins": metric_opts.get("calibration_bins"),
                                  "top_k": metric_opts.get("top_k"), "max_examples": metric_opts.get("max_examples")}),
        "metrics": None,
        "bytes": None,
        "calibration": None,
        "confusion": None,
        "examples": [],
        "worst_positions": [],
        "samples": None,
        "prompt_set": None,
        "ablations": [],
        "probes": {"available": False, "reason": reason},
        "labels": copy.deepcopy(LABELS),
        **(copy.deepcopy(dict(extra)) if extra else {}),
    }


def _evaluate_prompt_set(*, engine: LOSSMOD.LossEngine, subject: Mapping[str, Any], tok: Any,
                         prompts: Sequence[Mapping[str, Any]], metric_opts: Mapping[str, Any],
                         cfg_req: Mapping[str, Any], model: Any) -> dict[str, Any]:
    rows = []
    for p in prompts:
        idx = int(p["index"])
        rows.append({
            "row_id": f"prompt-{idx:02d}",
            "id": f"prompt-{idx:02d}",
            "split": "custom",
            "kind": "document",
            "text": str(p["text"]),
            "structured": {},
            "content_hash": _sha256_text(str(p["text"])),
            "source_id": "custom_prompt_set",
            "sampling_weight": 1.0,
            "prompt_index": idx,
            "expected": p.get("expected"),
        })
    fp = _sha256_json({"prompts": [{"text": p["text"], "expected": p.get("expected")} for p in prompts]})
    prompt_metrics_opts = copy.deepcopy(dict(metric_opts))
    prompt_metrics_opts["max_examples"] = min(MAX_EVAL_EXAMPLES, max(int(metric_opts["max_examples"]), len(rows)))
    dataset_meta = {
        "dataset_id": "custom_prompts",
        "dataset_revision": 0,
        "dataset_fingerprint": fp,
        "evaluation_rows_fingerprint": fp,
        "split": "custom",
        "split_counts": {"custom": len(rows)},
        "source": "owner-supplied custom bounded prompt set",
        "uses": "custom bounded prompt set teacher-forced scoring; not a held-out corpus split",
        "note": "prompt text is owner-supplied; prompt tokens use the same window/BOS/EOS/truncation rules as dataset evaluation; no RNG is consumed",
    }
    try:
        scored = _evaluate_rows_with_engine(
            engine=engine, subject=subject, tok=tok, rows=rows, split="custom",
            cfg_req=cfg_req, metric_opts=prompt_metrics_opts, dataset_meta=dataset_meta,
            input_mode="custom",
        )
    except EvalError as exc:
        return {
            "available": False, "reason": exc.details.get("reason") or exc.code,
            "error_message": exc.message, "prompts": [
                {"index": int(p["index"]), "text_preview": str(p["text"])[:120], "expected": p.get("expected")}
                for p in prompts
            ], "completions": [],
        }
    out = scored["out"]
    objective = scored["objective"]
    completion_cfg = copy.deepcopy(dict(metric_opts["sample_config"]))
    completions = []
    context_limit = _generation_context_limit(model)
    exact_candidates = 0
    exact_correct = 0
    for p in prompts:
        idx = int(p["index"])
        text = str(p["text"])
        enc = tok.encode_with_offsets(text)
        pids = [int(x) for x in enc.get("ids") or []]
        seed = (int(completion_cfg.get("seed", 42)) + idx * 1000003) & ((1 << 63) - 1)
        if objective != "causal":
            gen = {"available": False, "reason": "generation_requires_causal_model", "sampled": False,
                   "temperature": float(completion_cfg.get("temperature", 0.0)), "seed": seed}
        elif not metric_opts.get("include_samples"):
            gen = {"available": False, "reason": "samples_disabled_by_request", "sampled": False}
        else:
            gen = _generate_one(
                model=model, tok=tok, prompt_ids=pids,
                max_new_tokens=int(completion_cfg.get("max_new_tokens", 8)),
                temperature=float(completion_cfg.get("temperature", 0.0)), seed=seed,
                stop_strings=list(completion_cfg.get("stop_strings") or []),
                stop_on_eos=bool(completion_cfg.get("stop_on_eos", True)),
                context_limit=context_limit, prompt_truncation=metric_opts.get("prompt_truncation", "reject"),
            )
        expected = p.get("expected")
        if expected is not None:
            exact_candidates += 1
            ok = bool(gen.get("available") and gen.get("output_text") == expected)
            if ok:
                exact_correct += 1
            gen["exact_match_expected"] = ok
        else:
            gen["exact_match_expected"] = None
        completions.append({
            "index": idx,
            "prompt_text": text,
            "expected": expected,
            "prompt_ids_for_generation": pids,
            "value_kind": "sampled" if float(completion_cfg.get("temperature", 0.0)) > 0.0 else "greedy",
            "seed_used": seed,
            **gen,
        })
    return {
        "available": True,
        "source": "custom bounded prompt set",
        "prompt_count": len(prompts),
        "prompts_used_in_scoring": scored["rows_count"],
        "examples_evaluated": len(scored["window_meta"]),
        "limited_subset": scored["limited_subset"],
        "config": scored["resolved_config"],
        "metrics": scored["metrics"],
        "bytes": scored["coverage"],
        "examples": scored["examples_summary"],
        "worst_positions": scored["worst_positions"],
        "completions": completions,
        "exact_match": {
            "available": exact_candidates > 0,
            "checked": exact_candidates,
            "correct": exact_correct,
            "accuracy": (exact_correct / exact_candidates) if exact_candidates else None,
            "definition": "exact string equality between completion output_text (EOS/trailing stop marker excluded per stop rules) and prompt expected; raw string, no normalization",
            "completion_texts": "output_text excludes a matched stop string and a trailing EOS token; generated_text keeps the raw decoded generated tokens",
        },
        "labels": {
            "scoring": "teacher-forced prompt token scoring via LossEngine and the same window config",
            "completions": "generated completions are deterministic argmax or isolated seeded local samples, never evidence of general capability",
        },
    }


def _subject_public(subject_ctx: Mapping[str, Any], *, workspace_id: str | None = None,
                    active_revision: int | None = None) -> dict[str, Any]:
    subj = copy.deepcopy(subject_ctx["subject"])
    if workspace_id is not None:
        subj["workspace_id"] = workspace_id
    if active_revision is not None:
        subj["live_model_revision_at_start"] = int(active_revision)
    return subj


def _evaluate_subject(*, subject_ctx: Mapping[str, Any], workspace_dir: Path,
                      store: CHECKPOINTMOD.CheckpointStore, corpus_store: Any, vocab_store: Any,
                      batch_store: Any, req: Mapping[str, Any], metric_opts: Mapping[str, Any],
                      split_req: Mapping[str, Any], custom_prompts: list[dict[str, Any]] | None,
                      include_train_gap: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one opened checkpoint subject. Returns (public_result, internal)."""
    subj_pub = _subject_public(subject_ctx)
    tok = subject_ctx["tok"]
    model = subject_ctx["model"]
    split = split_req["split"]
    dataset_id = split_req["dataset_id"]
    expected_revision = split_req["expected_revision"]
    if dataset_id is None:
        dataset_id = (subj_pub.get("checkpoint_corpus") or {}).get("dataset_id")
        if dataset_id is None:
            raise _err("invalid_request", "dataset_id is required (checkpoint has no stored corpus dataset id)",
                       reason="missing_field", field="dataset_id")
        if expected_revision is None:
            rev = (subj_pub.get("checkpoint_corpus") or {}).get("dataset_revision")
            if _is_int(rev) and int(rev) >= 0:
                expected_revision = int(rev)
    if expected_revision is None and dataset_id == (subj_pub.get("checkpoint_corpus") or {}).get("dataset_id"):
        rev = (subj_pub.get("checkpoint_corpus") or {}).get("dataset_revision")
        if _is_int(rev) and int(rev) >= 0:
            expected_revision = int(rev)
    fetched = _fetch_split_rows(corpus_store, dataset_id=str(dataset_id),
                                expected_revision=expected_revision, split=split)
    dataset_meta = {
        "dataset_id": fetched.get("dataset_id") or dataset_id,
        "dataset_revision": fetched.get("dataset_revision", expected_revision),
        "dataset_fingerprint": fetched.get("dataset_fingerprint"),
        "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
        "split_counts": fetched.get("split_counts"),
        "expected_revision": expected_revision,
    }
    if not fetched.get("available"):
        res = _unavailable_result(
            subject_public=subj_pub, split=split, dataset_meta=dataset_meta,
            metric_opts=metric_opts, cfg_req=req["config"],
            reason=str(fetched.get("reason") or "empty_evaluation_split"),
            split_counts=fetched.get("split_counts"), rows_read=int(fetched.get("rows_read") or 0),
        )
        res["dataset"]["rows_read"] = int(fetched.get("rows_read") or 0)
        return res, {"subject": subj_pub, "records": [], "window_meta": [], "available": False}
    rows = fetched["rows"]
    engine = _loss_engine_for(subject_ctx, corpus_store=corpus_store, vocab_store=vocab_store,
                              batch_store=batch_store)
    scored = _evaluate_rows_with_engine(
        engine=engine, subject=subject_ctx, tok=tok, rows=rows, split=split,
        cfg_req=req["config"], metric_opts=metric_opts,
        dataset_meta={**dataset_meta, "source": fetched.get("source"),
                      "uses": fetched.get("uses"), "note": fetched.get("note")},
        input_mode="dataset",
    )
    objective = scored["objective"]
    metrics = scored["metrics"]
    coverage = scored["coverage"]
    reduction = scored["loss_engine_reduction"]
    # canonicalize nll denominator note when nonfinite/invalid tokens exist
    metrics["token_nll"] = {
        "mean": metrics.get("nll_mean"),
        "nats": metrics.get("nats"),
        "denominator": metrics.get("effective_count"),
        "token_count": metrics.get("token_count"),
        "weighting": metric_opts["weighting"],
        "formula": "sum_i(w_i * NLL_i) / sum_i(w_i)",
        "perplexity": metrics.get("perplexity"),
        "perplexity_overflow": metrics.get("perplexity_overflow"),
        "loss_engine_main_loss": reduction.get("main_loss"),
        "loss_engine_total_loss": reduction.get("total_loss"),
        "loss_engine_denominator": reduction.get("denominator"),
        "agreement_with_loss_engine": scored["engine_agreement"],
    }
    # probes / ablations use full-window records
    probe_res = _run_probes_and_ablations(
        model=model, window_meta=scored["window_meta"], records=scored["records"],
        objective=objective, ablations=metric_opts["ablations"],
        probe_cfg=metric_opts["probes"], metrics=metrics,
    )
    samples = None
    if metric_opts.get("include_samples"):
        samples = _sample_dataset_completions(
            model=model, tok=tok, objective=objective,
            window_meta=scored["window_meta"], sample_cfg=metric_opts["sample_config"],
        )
    prompt_res = None
    if custom_prompts is not None:
        prompt_res = _evaluate_prompt_set(
            engine=engine, subject=subject_ctx, tok=tok, prompts=custom_prompts,
            metric_opts=metric_opts, cfg_req=req["config"], model=model,
        )
    res = {
        "ok": True,
        "schema": EVAL_SCHEMA,
        "version": EVAL_VERSION,
        "available": True,
        "reason": None,
        "subject": subj_pub,
        "split": {
            "name": split,
            "explicit_final_test": split == "test",
            "final_test_confirmed": bool(split_req.get("confirm_final_test")) if split == "test" else False,
            "heldout": split in ("validation", "test"),
            "validation_tuning_allowed": split == "validation",
            "purpose": ("explicit final test" if split == "test" else
                        ("validation tuning/selection" if split == "validation" else "train fit diagnostic (not held-out)")),
            "label": ("EXPLICIT FINAL TEST — recorded in workspace final-test ledger" if split == "test" else
                      ("validation held-out split (may guide tuning/selection)" if split == "validation" else
                       "train split fit diagnostic (NOT held-out; gap inspection only)")),
        },
        "dataset": {
            "dataset_id": dataset_meta.get("dataset_id"),
            "dataset_revision": int(dataset_meta.get("dataset_revision") or 0),
            "dataset_fingerprint": dataset_meta.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": dataset_meta.get("evaluation_rows_fingerprint"),
            "split_counts": copy.deepcopy(fetched.get("split_counts")),
            "rows_read": int(fetched.get("rows_read") or 0),
            "rows_total": int(fetched.get("rows_read") or 0),
            "rows_used": len(rows),
            "windows_evaluated": len(scored["window_meta"]),
            "limited_subset": bool(scored["limited_subset"]),
            "source": fetched.get("source"),
            "uses": fetched.get("uses"),
            "note": fetched.get("note"),
        },
        "config": {
            **copy.deepcopy(scored["resolved_config"]),
            "config_derivation": copy.deepcopy(scored["config_derivation"]),
            "objective": objective,
            "mode": "eval",
            "smoothing": 0.0,
            "max_examples": int(metric_opts["max_examples"]),
            "weighting": metric_opts["weighting"],
            "calibration_bins": int(metric_opts["calibration_bins"]),
            "top_k": list(metric_opts["top_k"]),
            "show": {"worst_positions": int(metric_opts["worst_positions"])},
        },
        "metrics": _json_sanitize(metrics),
        "calibration": _json_sanitize(metrics["calibration"]),
        "confusion": _json_sanitize(metrics["confusion"]),
        "top_k_accuracy": _json_sanitize(metrics["top_k_accuracy"]),
        "exact_match": _json_sanitize(metrics["exact_match"]),
        "bytes": _json_sanitize(coverage),
        "examples": _json_sanitize(scored["examples_summary"]),
        "worst_positions": _json_sanitize(scored["worst_positions"]),
        "worst_examples": _json_sanitize(sorted(
            [e for e in scored["examples_summary"] if e.get("mean_nll") is not None],
            key=lambda e: (-float(e["mean_nll"]), int(e["example_index"])))[:5]),
        "position_buckets": _order_buckets(scored["records"]),
        "token_accounting": _json_sanitize(scored["ignored_counts"]),
        "ablations": _json_sanitize(probe_res["ablations"]),
        "probes": _json_sanitize(probe_res["probes"]),
        "samples": _json_sanitize(samples) if samples is not None else None,
        "prompt_set": _json_sanitize(prompt_res) if prompt_res is not None else None,
        "examples_fingerprint": scored["examples_fingerprint"],
        "labels": copy.deepcopy(LABELS),
    }
    internal = {
        "subject": subj_pub,
        "available": True,
        "objective": objective,
        "resolved_config": scored["resolved_config"],
        "window_meta": scored["window_meta"],
        "records": scored["records"],
        "records_by_example": scored["records_by_example"],
        "examples_summary": scored["examples_summary"],
        "examples_fingerprint": scored["examples_fingerprint"],
        "metrics": metrics,
        "coverage": coverage,
        "dataset": res["dataset"],
        "split": res["split"],
        "train_gap": None,
    }
    if include_train_gap and split == "validation":
        tr = _fetch_split_rows(corpus_store, dataset_id=str(dataset_id),
                               expected_revision=expected_revision, split="train")
        if not tr.get("available"):
            internal["train_gap"] = {"available": False, "reason": tr.get("reason"),
                                     "split": "train", "not_heldout": True}
        else:
            tr_meta = {
                "dataset_id": tr.get("dataset_id"), "dataset_revision": tr.get("dataset_revision"),
                "dataset_fingerprint": tr.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": tr.get("evaluation_rows_fingerprint"),
                "split_counts": tr.get("split_counts"), "expected_revision": expected_revision,
                "split": "train",
            }
            try:
                tr_scored = _evaluate_rows_with_engine(
                    engine=engine, subject=subject_ctx, tok=tok, rows=tr["rows"], split="train",
                    cfg_req=req["config"], metric_opts={**metric_opts, "include_samples": False},
                    dataset_meta={**tr_meta, "source": tr.get("source"),
                                  "uses": tr.get("uses"), "note": tr.get("note")},
                    input_mode="rows",
                )
                tr_m = tr_scored["metrics"]
                tr_nll = _finite_float(tr_m.get("nll_mean"))
                val_nll = _finite_float(metrics.get("nll_mean"))
                gap = (val_nll - tr_nll) if (val_nll is not None and tr_nll is not None) else None
                internal["train_gap"] = {
                    "available": bool(tr_nll is not None),
                    "reason": None if tr_nll is not None else "train_nonfinite_loss",
                    "split": "train",
                    "not_heldout": True,
                    "windows_evaluated": len(tr_scored["window_meta"]),
                    "limited_subset": bool(tr_scored["limited_subset"]),
                    "train_nll_mean": tr_nll,
                    "validation_nll_mean": val_nll,
                    "gap_nll_validation_minus_train": gap,
                    "train_top1_accuracy": (tr_m.get("top_k_accuracy") or {}).get("1"),
                    "validation_top1_accuracy": (metrics.get("top_k_accuracy") or {}).get("1"),
                    "gap_accuracy_validation_minus_train": (
                        ((metrics.get("top_k_accuracy") or {}).get("1") - (tr_m.get("top_k_accuracy") or {}).get("1"))
                        if ((metrics.get("top_k_accuracy") or {}).get("1") is not None
                            and (tr_m.get("top_k_accuracy") or {}).get("1") is not None) else None
                    ),
                    "train_token_count": tr_m.get("token_count"),
                    "validation_token_count": metrics.get("token_count"),
                    "definition": "gap = validation mean NLL - train mean NLL (positive: validation harder than train); train split is a fit diagnostic only, never held-out evidence",
                }
            except EvalError as exc:
                internal["train_gap"] = {
                    "available": False, "reason": exc.details.get("reason") or exc.code,
                    "split": "train", "not_heldout": True,
                }
    return res, internal


def run_evaluation(body: Any, *, workspace_dir: str | Path,
                   store: CHECKPOINTMOD.CheckpointStore, corpus_store: Any, vocab_store: Any,
                   batch_store: Any, eval_store: EvalStore, workspace_id: str | None = None,
                   active_model_revision: int | None = None) -> dict[str, Any]:
    body = _check_body(body, _RUN_KEYS, required={"checkpoint_id"})
    metric_opts = _parse_metric_options(body, default_samples=True)
    split_req = _parse_split_request(body)
    custom_prompts = _parse_custom_prompts(body.get("custom_prompts")) if "custom_prompts" in body else None
    include_gap = body.get("include_train_gap", False)
    if not isinstance(include_gap, bool):
        raise _err("invalid_request", "include_train_gap must be a boolean", reason="invalid_request")
    checkpoint_id = store.validate_id(body.get("checkpoint_id"))
    rng_before = torch.get_rng_state().clone()
    with open_checkpoint_subject(Path(workspace_dir), store, checkpoint_id) as ctx:
        res, internal = _evaluate_subject(
            subject_ctx=ctx, workspace_dir=Path(workspace_dir), store=store,
            corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
            req={"config": _resolve_eval_config(body.get("config"))},
            metric_opts=metric_opts, split_req=split_req, custom_prompts=custom_prompts,
            include_train_gap=include_gap,
        )
        if workspace_id is not None:
            res["subject"]["workspace_id"] = workspace_id
        if active_model_revision is not None:
            res["subject"]["live_model_revision_at_start"] = int(active_model_revision)
        if res.get("available") and internal.get("train_gap") is not None:
            res["train_validation_gap"] = _json_sanitize(internal["train_gap"])
        rng_after = torch.get_rng_state()
        rng_unchanged = bool(torch.equal(rng_before, rng_after))
        res["state_safety"] = {
            "rng_unchanged": rng_unchanged,
            "training_rng_untouched": rng_unchanged,
            "live_weights_mutated": False,
            "optimizer_mutated": False,
            "dataset_order_mutated": False,
            "checkpoint_store_mutated": False,
            "shadow_model_used": True,
            "note": "evaluation loaded the snapshot into a temporary shadow model; live model weights/revision, jobs, optimizer, batch sampler and global torch RNG were not modified",
        }
        res.setdefault("labels", copy.deepcopy(LABELS))
        res["labels"]["rng_proof"] = "torch global RNG byte state compared before/after evaluation"
    # Persist run (only available or unavailable results with binding; bounded store)
    saved = eval_store.save_run("evaluation", res)
    run_id = saved["run_id"]
    res["run_id"] = run_id
    res["created_at"] = time.time()
    if res.get("available") and split_req["split"] == "test":
        entry = eval_store.record_final_test(
            run_id=run_id, checkpoint_ids=[checkpoint_id],
            dataset=res.get("dataset") or {}, split="test",
            summary={
                "nll_mean": (res.get("metrics") or {}).get("nll_mean"),
                "top1_accuracy": ((res.get("metrics") or {}).get("top_k_accuracy") or {}).get("1"),
                "bits_per_byte": (res.get("bytes") or {}).get("bits_per_byte"),
                "windows_evaluated": (res.get("dataset") or {}).get("windows_evaluated"),
            },
            record_type="evaluation",
        )
        res["final_test_record"] = entry
    # store updated record? saved copy won't include run_id but get_run can regenerate; update file with run_id? Save again would duplicate.
    try:
        p = eval_store._path(run_id)
        with eval_store._lock:
            stored = _safe_json_load(p.read_text(encoding="utf-8"), what="evaluation run")
            stored["result"]["run_id"] = run_id
            stored["result"]["created_at"] = res["created_at"]
            if res.get("final_test_record"):
                stored["result"]["final_test_record"] = res["final_test_record"]
            raw = json.dumps(stored, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(raw) <= MAX_RUN_BYTES:
                WSMOD._atomic_write(p, raw, mode=0o600)
    except Exception:
        pass
    return res


# ------------------------------------------------------------------ paired checkpoint comparison
def _paired_bootstrap(deltas: Sequence[float], *, resamples: int, seed: int) -> dict[str, Any]:
    n = len(deltas)
    if n == 0:
        return {"available": False, "reason": "no_paired_examples", "count": 0,
                "mean_delta": None, "median_delta": None, "standard_error": None,
                "ci95_lower": None, "ci95_upper": None, "resamples": int(resamples), "seed": int(seed),
                "improved": 0, "regressed": 0, "tied": 0}
    mean_d = sum(deltas) / n
    sorted_d = sorted(deltas)
    if n % 2:
        median = sorted_d[n // 2]
    else:
        median = 0.5 * (sorted_d[n // 2 - 1] + sorted_d[n // 2])
    if n > 1:
        var = sum((x - mean_d) ** 2 for x in deltas) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = None
    rng = random.Random(int(seed))  # isolated local RNG; never touches global RNG/state
    means = []
    for _ in range(int(resamples)):
        s = 0.0
        for _i in range(n):
            s += deltas[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(0, int(math.floor(0.025 * len(means))))]
    hi = means[min(len(means) - 1, int(math.ceil(0.975 * len(means))) - 1)]
    tol = 1e-12
    improved = sum(1 for x in deltas if x < -tol)
    regressed = sum(1 for x in deltas if x > tol)
    tied = n - improved - regressed
    return {
        "available": True,
        "reason": None,
        "count": n,
        "mean_delta": mean_d,
        "median_delta": median,
        "standard_error": se,
        "ci95_lower": lo,
        "ci95_upper": hi,
        "resamples": int(resamples),
        "seed": int(seed),
        "improved_examples": improved,
        "regressed_examples": regressed,
        "tied_examples": tied,
        "method": "deterministic paired bootstrap over aligned example windows using isolated random.Random(seed)",
    }


def compare_checkpoints(body: Any, *, workspace_dir: str | Path,
                        store: CHECKPOINTMOD.CheckpointStore, corpus_store: Any, vocab_store: Any,
                        batch_store: Any, eval_store: EvalStore, workspace_id: str | None = None,
                        active_model_revision: int | None = None) -> dict[str, Any]:
    body = _check_body(body, _COMPARE_KEYS, required={"checkpoint_ids"})
    raw_ids = body.get("checkpoint_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) < 2 or len(raw_ids) > 4:
        raise _err("invalid_request", "checkpoint_ids must contain 2 to 4 checkpoint ids",
                   reason="invalid_checkpoint_ids", field="checkpoint_ids")
    checkpoint_ids: list[str] = []
    for raw in raw_ids:
        cid = store.validate_id(raw)
        if cid in checkpoint_ids:
            raise _err("invalid_request", "checkpoint_ids must be unique", reason="duplicate_checkpoint_id",
                       field="checkpoint_ids")
        checkpoint_ids.append(cid)
    metric_opts = _parse_metric_options(body, default_samples=False)
    split_req = _parse_split_request(body)
    include_gap = body.get("include_train_gap", True)
    if not isinstance(include_gap, bool):
        raise _err("invalid_request", "include_train_gap must be a boolean", reason="invalid_request")
    resamples = body.get("bootstrap_resamples", 200)
    if not _is_int(resamples) or resamples < MIN_BOOTSTRAP or resamples > MAX_BOOTSTRAP:
        raise _err("invalid_request", f"bootstrap_resamples must be an integer in [{MIN_BOOTSTRAP}, {MAX_BOOTSTRAP}]",
                   reason="invalid_bootstrap_resamples", field="bootstrap_resamples")
    unc_seed = body.get("uncertainty_seed", 42)
    if not _is_int(unc_seed) or unc_seed < 0 or unc_seed > (1 << 63) - 1:
        raise _err("invalid_request", "uncertainty_seed must be a non-negative integer",
                   reason="invalid_uncertainty_seed", field="uncertainty_seed")
    cfg_req = _resolve_eval_config(body.get("config"))
    rng_before = torch.get_rng_state().clone()
    per_cp: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for cid in checkpoint_ids:
        with open_checkpoint_subject(Path(workspace_dir), store, cid) as ctx:
            res, internal = _evaluate_subject(
                subject_ctx=ctx, workspace_dir=Path(workspace_dir), store=store,
                corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
                req={"config": cfg_req}, metric_opts=metric_opts, split_req=split_req,
                custom_prompts=None, include_train_gap=include_gap,
            )
            per_cp.append((res, internal))
    rng_after = torch.get_rng_state()
    rng_unchanged = bool(torch.equal(rng_before, rng_after))
    base_res, base_int = per_cp[0]
    base_public = {
        "ok": True, "schema": EVAL_SCHEMA, "version": EVAL_VERSION,
        "workspace_id": workspace_id,
        "model_revision": active_model_revision,
        "available": False,
        "reason": None,
        "split": base_res.get("split"),
        "dataset": base_res.get("dataset"),
        "config": base_res.get("config"),
        "checkpoints": [r.get("subject") for r, _ in per_cp],
        "baseline_checkpoint_id": checkpoint_ids[0],
        "pairs": [],
        "train_validation_gap": None,
        "state_safety": {
            "rng_unchanged": rng_unchanged, "training_rng_untouched": rng_unchanged,
            "live_weights_mutated": False, "optimizer_mutated": False,
            "dataset_order_mutated": False, "shadow_model_used": True,
        },
        "labels": copy.deepcopy(LABELS),
    }
    if not base_res.get("available"):
        base_public["reason"] = base_res.get("reason") or "evaluation_unavailable"
        saved = eval_store.save_run("comparison", base_public)
        base_public["run_id"] = saved["run_id"]
        base_public["compare_id"] = saved["run_id"]
        return base_public
    for res, _ in per_cp[1:]:
        if not res.get("available"):
            raise _err("evaluation_unavailable", "a candidate checkpoint could not be evaluated on the split",
                       status=409, reason=str(res.get("reason") or "evaluation_unavailable"),
                       checkpoint_id=(res.get("subject") or {}).get("checkpoint_id"))
    # alignment checks
    base_fp = base_res.get("examples_fingerprint")
    base_tok = (base_res.get("subject") or {}).get("tokenizer_fingerprint")
    for res, _ in per_cp[1:]:
        if (res.get("examples_fingerprint") != base_fp
                or (res.get("subject") or {}).get("tokenizer_fingerprint") != base_tok):
            raise _err("incomparable_examples",
                       "checkpoints do not align on the same tokenized examples/tokenizer; paired comparison is refused",
                       status=409, reason="example_alignment_mismatch",
                       baseline_checkpoint_id=checkpoint_ids[0],
                       checkpoint_id=(res.get("subject") or {}).get("checkpoint_id"),
                       baseline_examples_fingerprint=base_fp,
                       candidate_examples_fingerprint=res.get("examples_fingerprint"),
                       baseline_tokenizer_fingerprint=base_tok,
                       candidate_tokenizer_fingerprint=(res.get("subject") or {}).get("tokenizer_fingerprint"))
    base_metrics = base_int["metrics"]
    base_records = {(int(r["example"]), int(r["position"])): r for r in base_int["records"]}
    pairs = []
    for cand_res, cand_int in per_cp[1:]:
        cid = (cand_res.get("subject") or {}).get("checkpoint_id")
        c_metrics = cand_int["metrics"]
        c_records = {(int(r["example"]), int(r["position"])): r for r in cand_int["records"]}
        # paired example deltas
        ex_deltas = []
        ex_rows = []
        for e in sorted(set(int(x["example_index"]) for x in base_int["examples_summary"])
                        | set(int(x["example_index"]) for x in cand_int["examples_summary"])):
            bm = (base_metrics.get("examples_basic") or {}).get(str(e), {}).get("mean_nll")
            cm = (c_metrics.get("examples_basic") or {}).get(str(e), {}).get("mean_nll")
            if bm is None or cm is None:
                continue
            d = float(cm) - float(bm)
            ex_deltas.append(d)
            ex_row = next((x for x in base_int["examples_summary"] if int(x["example_index"]) == e), {})
            ex_rows.append({
                "example_index": e, "row_id": ex_row.get("row_id"),
                "window_index": ex_row.get("window_index"),
                "baseline_mean_nll": float(bm), "candidate_mean_nll": float(cm),
                "delta_nll_candidate_minus_baseline": d,
                "baseline_token_count": ex_row.get("token_count"),
                "candidate_token_count": next((x.get("token_count") for x in cand_int["examples_summary"]
                                              if int(x["example_index"]) == e), None),
            })
        uncertainty = _paired_bootstrap(ex_deltas, resamples=int(resamples), seed=int(unc_seed))
        # paired token positions
        base_keys = set(base_records.keys())
        cand_keys = set(c_records.keys())
        if base_keys != cand_keys:
            raise _err("incomparable_examples",
                       "checkpoints produced different scored token positions; paired comparison is refused",
                       status=409, reason="scored_position_alignment_mismatch",
                       checkpoint_id=cid,
                       missing_positions=len(base_keys - cand_keys),
                       extra_positions=len(cand_keys - base_keys))
        token_deltas = []
        position_rows = []
        for key in sorted(base_keys):
            br = base_records[key]
            cr = c_records[key]
            if int(br["label"]) != int(cr["label"]):
                raise _err("incomparable_examples",
                           "checkpoints disagree on scored target ids; paired comparison is refused",
                           status=409, reason="target_alignment_mismatch", checkpoint_id=cid)
            d = float(cr["nll"]) - float(br["nll"])
            token_deltas.append(d)
            position_rows.append({
                "example_index": int(key[0]),
                "position": int(key[1]),
                "local_position": int(br.get("position_id", 0)),
                "row_id": br.get("row_id"),
                "window_index": br.get("window_index"),
                "label_id": br.get("label"),
                "label_text": br.get("label_text"),
                "input_id": br.get("input_id"),
                "input_text": br.get("input_text"),
                "baseline_nll": float(br["nll"]),
                "candidate_nll": float(cr["nll"]),
                "delta_nll_candidate_minus_baseline": d,
                "baseline_rank": br.get("rank"),
                "candidate_rank": cr.get("rank"),
                "baseline_probability": br.get("target_probability"),
                "candidate_probability": cr.get("target_probability"),
                "weight": float(br.get("weight", 1.0)),
            })
        position_rows.sort(key=lambda x: (-x["delta_nll_candidate_minus_baseline"],
                                          x["example_index"], x["position"]))
        worst_positions = position_rows[: int(metric_opts["worst_positions"])]
        best_positions = sorted(position_rows, key=lambda x: (x["delta_nll_candidate_minus_baseline"],
                                                               x["example_index"], x["position"]))[: int(metric_opts["worst_positions"])]
        token_mean_delta = (sum(token_deltas) / len(token_deltas)) if token_deltas else None
        def _delta(a: Any, b: Any) -> float | None:
            if a is None or b is None:
                return None
            fa, fb = _finite_float(a), _finite_float(b)
            if fa is None or fb is None:
                return None
            return fb - fa
        deltas = {
            "nll_mean": _delta(base_metrics.get("nll_mean"), c_metrics.get("nll_mean")),
            "perplexity": _delta(base_metrics.get("perplexity"), c_metrics.get("perplexity")),
            "bits_per_byte": _delta((base_res.get("bytes") or {}).get("bits_per_byte"),
                                    (cand_res.get("bytes") or {}).get("bits_per_byte")),
            "bits_per_byte_content_only": _delta(
                ((base_res.get("bytes") or {}).get("content_only") or {}).get("bits_per_byte"),
                ((cand_res.get("bytes") or {}).get("content_only") or {}).get("bits_per_byte")),
            "top1_accuracy": _delta((base_metrics.get("top_k_accuracy") or {}).get("1"),
                                    (c_metrics.get("top_k_accuracy") or {}).get("1")),
            "top_k_accuracy": {
                str(k): _delta((base_metrics.get("top_k_accuracy") or {}).get(str(k)),
                               (c_metrics.get("top_k_accuracy") or {}).get(str(k)))
                for k in base_metrics.get("top_k", {}).get("ks", [])
            },
            "calibration_ece": _delta((base_metrics.get("calibration") or {}).get("ece"),
                                      (c_metrics.get("calibration") or {}).get("ece")),
            "calibration_mce": _delta((base_metrics.get("calibration") or {}).get("mce"),
                                      (c_metrics.get("calibration") or {}).get("mce")),
            "sequence_exact_match": _delta((base_metrics.get("exact_match") or {}).get("sequence_exact_match"),
                                           (c_metrics.get("exact_match") or {}).get("sequence_exact_match")),
        }
        pairs.append({
            "baseline_checkpoint_id": checkpoint_ids[0],
            "candidate_checkpoint_id": cid,
            "baseline_subject": base_res.get("subject"),
            "candidate_subject": cand_res.get("subject"),
            "deltas": deltas,
            "delta_definition": "candidate minus baseline; for NLL/perplexity/BPB/ECE negative = better; for accuracy/sequence match positive = better",
            "paired": {
                "example_count": len(ex_deltas),
                "token_count": len(token_deltas),
                "mean_example_delta_nll": (sum(ex_deltas) / len(ex_deltas)) if ex_deltas else None,
                "mean_token_delta_nll": token_mean_delta,
                "examples": ex_rows,
            },
            "uncertainty": uncertainty,
            "worst_regressions": worst_positions,
            "best_improvements": best_positions,
            "metrics": {"baseline": _json_sanitize(base_metrics), "candidate": _json_sanitize(c_metrics)},
        })
    # train/validation gap summary
    gap_available = False
    gap_rows = []
    for res, intr in per_cp:
        tg = intr.get("train_gap")
        if tg is None:
            if split_req["split"] == "validation" and include_gap:
                tg = {"available": False, "reason": "not_computed"}
            else:
                tg = {"available": False,
                      "reason": "train_validation_gap_requires_validation_split_and_include_train_gap",
                      "split": "train", "not_heldout": True}
        row = {
            "checkpoint_id": (res.get("subject") or {}).get("checkpoint_id"),
            "name": (res.get("subject") or {}).get("name"),
            "validation_nll_mean": (res.get("metrics") or {}).get("nll_mean"),
            "heldout_split": split_req["split"],
            **(tg if isinstance(tg, Mapping) else {"available": False}),
        }
        gap_rows.append(row)
        gap_available = gap_available or bool(row.get("available"))
    base_public.update({
        "available": True,
        "reason": None,
        "checkpoints": [r.get("subject") for r, _ in per_cp],
        "evaluation_run_summaries": [
            {"checkpoint_id": (r.get("subject") or {}).get("checkpoint_id"),
             "metrics": _json_sanitize(i.get("metrics")),
             "bytes": _json_sanitize(r.get("bytes")),
             "dataset": r.get("dataset"),
             "worst_positions": r.get("worst_positions")}
            for r, i in per_cp
        ],
        "pairs": pairs,
        "train_validation_gap": {
            "available": bool(gap_available),
            "reason": None if gap_available else "train_gap_unavailable_or_not_requested",
            "split": split_req["split"],
            "not_heldout": True,
            "rows": gap_rows,
            "definition": "gap = validation mean NLL - train mean NLL (positive: validation harder than train); train split rows are read-only fit diagnostics, never held-out evidence",
        },
        "aligned_examples_fingerprint": base_fp,
        "alignment": {
            "tokenizer_fingerprint": base_tok,
            "evaluation_rows_fingerprint": (base_res.get("dataset") or {}).get("evaluation_rows_fingerprint"),
            "paired_examples": len(base_records) > 0,
            "same_examples": True,
        },
        "dataset": base_res.get("dataset"),
        "config": base_res.get("config"),
        "split": base_res.get("split"),
        "examples": {
            str(k[0]): {"row_id": v.get("row_id"), "window_index": v.get("window_index")}
            for k, v in list(base_records.items())[:1]
        },
    })
    if workspace_id is not None:
        base_public["workspace_id"] = workspace_id
    base_public["model_revision"] = active_model_revision
    base_public["calibration_bins_note"] = "calibration_comparison uses the same bins/config for all checkpoints"
    saved = eval_store.save_run("comparison", base_public)
    base_public["run_id"] = saved["run_id"]
    base_public["compare_id"] = saved["run_id"]
    base_public["created_at"] = time.time()
    if split_req["split"] == "test":
        entry = eval_store.record_final_test(
            run_id=saved["run_id"], checkpoint_ids=checkpoint_ids,
            dataset=base_res.get("dataset") or {}, split="test",
            summary={"nll_mean": base_metrics.get("nll_mean"),
                     "pairs": [{"candidate": p["candidate_checkpoint_id"],
                                "nll_delta": p["deltas"].get("nll_mean")} for p in pairs]},
            record_type="comparison",
        )
        base_public["final_test_record"] = entry
    try:
        p = eval_store._path(saved["run_id"])
        with eval_store._lock:
            stored = _safe_json_load(p.read_text(encoding="utf-8"), what="comparison run")
            stored["result"]["run_id"] = saved["run_id"]
            stored["result"]["created_at"] = base_public["created_at"]
            if base_public.get("final_test_record"):
                stored["result"]["final_test_record"] = base_public["final_test_record"]
            raw = json.dumps(stored, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(raw) <= MAX_RUN_BYTES:
                WSMOD._atomic_write(p, raw, mode=0o600)
    except Exception:
        pass
    return base_public


# ------------------------------------------------------------------ debug drilldown
def drilldown_request(body: Any, *, workspace_dir: str | Path,
                      store: CHECKPOINTMOD.CheckpointStore, corpus_store: Any, vocab_store: Any,
                      batch_store: Any, workspace_id: str | None = None,
                      active_model_revision: int | None = None) -> dict[str, Any]:
    body = _check_body(body, _DRILLDOWN_KEYS, required={"checkpoint_id", "example_index", "position"})
    split_req = _parse_split_request(body)
    example_index = body.get("example_index")
    position = body.get("position")
    if not _is_int(example_index) or example_index < 0 or example_index >= MAX_EVAL_EXAMPLES:
        raise _err("invalid_request", f"example_index must be an integer in [0, {MAX_EVAL_EXAMPLES - 1}]",
                   reason="invalid_example_index", field="example_index")
    if not _is_int(position) or position < 0 or position >= BATCHMOD.MAX_SEQ_LEN:
        raise _err("invalid_request", "position must be a non-negative integer batch position",
                   reason="invalid_position", field="position")
    max_examples = body.get("max_examples", DEFAULT_MAX_EXAMPLES)
    if not _is_int(max_examples) or max_examples < 1 or max_examples > MAX_EVAL_EXAMPLES:
        raise _err("invalid_request", f"max_examples must be an integer in [1, {MAX_EVAL_EXAMPLES}]",
                   reason="invalid_max_examples", field="max_examples")
    cfg_req = _resolve_eval_config(body.get("config"))
    checkpoint_id = store.validate_id(body.get("checkpoint_id"))
    rng_before = torch.get_rng_state().clone()
    with open_checkpoint_subject(Path(workspace_dir), store, checkpoint_id) as ctx:
        subj_pub = _subject_public(ctx, workspace_id=workspace_id, active_revision=active_model_revision)
        tok = ctx["tok"]
        split = split_req["split"]
        dataset_id = split_req["dataset_id"] or (subj_pub.get("checkpoint_corpus") or {}).get("dataset_id")
        expected_revision = split_req["expected_revision"]
        if expected_revision is None and dataset_id == (subj_pub.get("checkpoint_corpus") or {}).get("dataset_id"):
            rev = (subj_pub.get("checkpoint_corpus") or {}).get("dataset_revision")
            if _is_int(rev):
                expected_revision = int(rev)
        if dataset_id is None:
            raise _err("invalid_request", "dataset_id is required", reason="missing_field", field="dataset_id")
        fetched = _fetch_split_rows(corpus_store, dataset_id=str(dataset_id),
                                    expected_revision=expected_revision, split=split)
        if not fetched.get("available"):
            raise _err("evaluation_unavailable", "evaluation split has no rows for drilldown", status=409,
                       reason=str(fetched.get("reason") or "empty_evaluation_split"),
                       split=split, split_counts=fetched.get("split_counts"))
        rows = fetched["rows"]
        engine = _loss_engine_for(ctx, corpus_store=corpus_store, vocab_store=vocab_store,
                                  batch_store=batch_store)
        loss_body: dict[str, Any] = {
            "config": {**cfg_req, "microbatch_size": 1},
            "objective": "auto", "mode": "eval", "smoothing": 0.0,
            "max_examples": int(max_examples),
            "selected": {"example": int(example_index), "position": int(position)},
        }
        if split == "train":
            tr_meta = {
                "dataset_id": fetched.get("dataset_id"), "dataset_revision": fetched.get("dataset_revision"),
                "dataset_fingerprint": fetched.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
                "split_counts": fetched.get("split_counts"),
                "source": fetched.get("source"), "uses": fetched.get("uses"), "note": fetched.get("note"),
            }
            try:
                out = engine.evaluate_rows(loss_body, rows, dataset_id=str(dataset_id),
                                           dataset_revision=int(fetched.get("dataset_revision") or 0),
                                           dataset_fingerprint=fetched.get("dataset_fingerprint"),
                                           evaluation_rows_fingerprint=fetched.get("evaluation_rows_fingerprint"),
                                           split="train", split_counts=fetched.get("split_counts"),
                                           source=str(fetched.get("source")),
                                           uses=fetched.get("uses"), note=fetched.get("note"))
            except LOSSMOD.LossError as exc:
                raise _wrap_loss_error(exc) from None
        else:
            try:
                out = engine.evaluate({
                    "dataset_id": str(dataset_id), "expected_revision": expected_revision,
                    "split": split, "config": loss_body["config"], "objective": "auto",
                    "mode": "eval", "smoothing": 0.0, "max_examples": int(max_examples),
                    "selected": loss_body["selected"],
                })
            except LOSSMOD.LossError as exc:
                raise _wrap_loss_error(exc) from None
        ev = out.get("evaluation") or {}
        resolved_cfg = copy.deepcopy(ev.get("config") or {})
        objective = str((out.get("objective") or {}).get("mode") or "causal")
        window_meta, _limited = _build_window_meta(tok, resolved_cfg, rows, int(max_examples))
        if example_index >= len(window_meta):
            raise _err("invalid_request", f"example_index {example_index} is out of range for {len(window_meta)} evaluated window(s)",
                       reason="invalid_example_index", example_index=int(example_index),
                       windows_evaluated=len(window_meta))
        wm = window_meta[int(example_index)]
        ex_out = (out.get("examples") or [])[int(example_index)] if int(example_index) < len(out.get("examples") or []) else {}
        batch_row = None
        for r in ex_out.get("tokens") or []:
            if int(r.get("position", -1)) == int(position):
                batch_row = r
                break
        if batch_row is None:
            raise _err("invalid_request", "selected position does not exist in the evaluated window",
                       reason="invalid_position", example_index=int(example_index), position=int(position))
        selected = copy.deepcopy(out.get("selected") or {})
        if selected.get("available") is False or selected.get("example") != int(example_index) \
                or selected.get("position") != int(position):
            raise _err("selection_unavailable", "selected position is not an included scored token",
                       status=409, reason="selected_not_scored", selected=selected)
        # bytes for the selected target token
        target_idx = int(batch_row.get("position_id", 0)) + 1
        tok_span_info = (wm.get("window_spans") or [])[target_idx] if target_idx < len(wm.get("window_spans") or []) else {"kind": "invalid"}
        text = str(wm.get("rendered_text") or "")
        prefix = CMP._char_byte_prefix(text)
        span_bytes = None
        if objective == "causal" and tok_span_info.get("kind") == "span":
            sp = tok_span_info.get("span")
            span_bytes = CMP._intervals_bytes([sp], prefix)
        win_tokens = wm.get("tokens") or []
        pos_id = int(batch_row.get("position_id", 0))
        ctx_tokens = []
        for idx, t in enumerate(win_tokens[:pos_id + 1][-12:]):
            ctx_tokens.append({
                "id": int(t["id"]),
                "text": LOSSMOD.token_text(tok, int(t["id"])).get("text"),
                "piece": LOSSMOD.token_text(tok, int(t["id"])).get("piece"),
                "role": t.get("role"),
                "kind": t.get("kind"),
            })
        rng_after = torch.get_rng_state()
        context_ids_all = [int(t["id"]) for t in win_tokens[:pos_id + 1]]
        context_text = _safe_decode(tok, context_ids_all)
        if len(context_text) > 2000:
            context_text = context_text[-2000:]
        detail = {
            "ok": True,
            "schema": EVAL_SCHEMA,
            "version": EVAL_VERSION,
            "available": True,
            "subject": subj_pub,
            "position": {
                "example_index": int(example_index),
                "position": int(position),
                "local_position": pos_id,
                "row_id": wm.get("row_id"),
                "window_index": wm.get("window_index"),
                "window_count": wm.get("window_count"),
                "role": batch_row.get("role"),
                "input_id": batch_row.get("input_id"),
                "input_text": batch_row.get("input_text"),
                "input_piece": batch_row.get("input_piece"),
                "label_id": batch_row.get("label"),
                "label_text": batch_row.get("label_text"),
                "label_piece": batch_row.get("label_piece"),
                "nll": batch_row.get("nll"),
                "target_probability": batch_row.get("target_probability"),
                "target_rank": batch_row.get("target_rank"),
                "top_prediction": copy.deepcopy(batch_row.get("top_prediction")),
                "weight": batch_row.get("weight"),
                "context_tokens": ctx_tokens,
                "context_text": context_text,
                "context_text_truncated": len(context_ids_all) > 0 and len(context_text) >= 2000,
                "window_token_count": len(win_tokens),
                "context_token_limit": 12,
                "scored_byte_span": tok_span_info.get("span"),
                "scored_utf8_bytes": span_bytes,
            },
            "selected": _json_sanitize(selected),
            "window_tokens": [
                {
                    "index": idx, "id": int(t["id"]),
                    "text": LOSSMOD.token_text(tok, int(t["id"])).get("text"),
                    "piece": LOSSMOD.token_text(tok, int(t["id"])).get("piece"),
                    "role": t.get("role"), "kind": t.get("kind"),
                    "stream_index": t.get("stream_index"),
                    "is_target": idx == target_idx,
                }
                for idx, t in enumerate(win_tokens[:64])
            ],
            "config": {**resolved_cfg, "objective": objective, "mode": "eval", "smoothing": 0.0},
            "dataset": {
                "dataset_id": fetched.get("dataset_id"),
                "dataset_revision": fetched.get("dataset_revision"),
                "dataset_fingerprint": fetched.get("dataset_fingerprint"),
                "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
                "split": split,
            },
            "split": {"name": split, "explicit_final_test": split == "test",
                      "heldout": split in ("validation", "test")},
            "state_safety": {
                "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
                "live_weights_mutated": False, "optimizer_mutated": False,
                "dataset_order_mutated": False, "shadow_model_used": True,
            },
            "labels": {
                **copy.deepcopy(LABELS),
                "drilldown": "exact Python forward for one held-out/evaluation position using the saved checkpoint snapshot in a private shadow model; no live state or RNG was changed",
            },
        }
        return detail


# ------------------------------------------------------------------ state payload helper
def eval_state_payload(*, workspace_dir: str | Path, store: CHECKPOINTMOD.CheckpointStore,
                       corpus_store: Any, eval_store: EvalStore) -> dict[str, Any]:
    try:
        cstate = corpus_store.state()
        datasets = [
            {
                "id": d.get("id"), "name": d.get("name"), "revision": d.get("revision"),
                "split_ready": bool(d.get("split_ready")), "split_stale": bool(d.get("split_stale")),
                "split_counts": copy.deepcopy(d.get("split_counts")),
                "row_count": d.get("row_count"), "included_rows": d.get("included_rows"),
                "fingerprint": d.get("fingerprint"),
            } for d in (cstate.get("datasets") or [])
        ]
    except Exception:
        datasets = []
    try:
        cp = store.list_state()
        checkpoints = [
            {
                "checkpoint_id": c.get("checkpoint_id"), "name": c.get("name"),
                "valid": bool(c.get("valid", False)), "created_at": c.get("created_at"),
                "step": c.get("step"), "optimizer_step": c.get("optimizer_step"),
                "size_bytes": c.get("size_bytes"),
                "selection_loss": c.get("selection_loss"), "selection_metric": c.get("selection_metric"),
                "boundary": c.get("boundary"),
                "dataset_id": (c.get("corpus") or {}).get("dataset_id"),
                "dataset_revision": (c.get("corpus") or {}).get("dataset_revision"),
                "evaluation_rows_fingerprint": (c.get("corpus") or {}).get("evaluation_rows_fingerprint"),
                "weights_digest": (c.get("model") or {}).get("weights_digest"),
                "tokenizer_fingerprint": (c.get("model") or {}).get("tokenizer_fingerprint"),
                "is_latest": bool(c.get("is_latest")), "is_best": bool(c.get("is_best")),
                "error": copy.deepcopy(c.get("error")),
            } for c in (cp.get("checkpoints") or [])
        ]
    except Exception:
        checkpoints = []
    runs = eval_store.list_runs()
    final_tests = eval_store.list_final_tests()
    return {
        "ok": True,
        "schema": EVAL_SCHEMA,
        "version": EVAL_VERSION,
        "datasets": datasets,
        "checkpoints": checkpoints,
        "runs": runs.get("runs") or [],
        "runs_count": runs.get("count", 0),
        "final_tests": final_tests,
        "defaults": {
            "config": copy.deepcopy(DEFAULT_EVAL_CONFIG),
            "max_examples": DEFAULT_MAX_EXAMPLES,
            "max_eval_examples": MAX_EVAL_EXAMPLES,
            "weighting": DEFAULT_WEIGHTING,
            "calibration_bins": DEFAULT_CALIBRATION_BINS,
            "top_k": list(DEFAULT_TOP_K),
            "worst_positions": DEFAULT_WORST_POSITIONS,
            "sample_config": copy.deepcopy(DEFAULT_SAMPLE_CONFIG),
            "ablations": list(ALLOWED_ABLATIONS),
            "probes": {"context_lengths": list(DEFAULT_PROBE_LENGTHS), "max_positions": 8},
            "max_custom_prompts": MAX_CUSTOM_PROMPTS,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_bootstrap": MAX_BOOTSTRAP,
        },
        "definitions": metric_definitions()["definitions"],
        "labels": copy.deepcopy(LABELS),
    }
