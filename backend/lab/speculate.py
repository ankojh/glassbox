"""Ticket 52 · Step through speculative decoding.

Authoritative numerical work lives in Python/PyTorch:

* a bounded draft block is proposed token-by-token by an independent draft
  model (sampled or greedy policy), then verified in one target forward pass;
* greedy agreement accepts a draft token iff the target argmax matches it;
  stochastic acceptance uses ``min(1, p(x) / q(x))`` with an independent target
  RNG stream, and rejection samples a correction token from the normalized
  positive residual ``max(0, p - q) / sum(max(0, p - q))``;
* a fully accepted block emits one bonus token from the target distribution at
  the position after the block;
* draft and target keep independent KV caches and independent torch generators;
  rejected suffix tokens are discarded from both caches by an explicit rollback
  and the correction token is appended through the normal forward path;
* tokenizer stop tokens (actual tokenizer eos_id, plus token 0 only when it is
  the tokenizer eos_id/special token) short-circuit through the shared ticket-19/flow
  ``evaluate_stop_decision`` policy with strict tokenizer EOS semantics; max_tokens and context limits are enforced
  before any forward would exceed them;
* the engine is manually stepped one phase/decision at a time (phase controls
  follow ticket 29's isolated stepped-job boundaries): nothing runs while paused
  between calls.  A bounded run stops at decision boundaries on cancellation.

Only categorical policies (greedy argmax or temperature softmax over the full
vocabulary) are supported.  History-dependent penalties, probability filters,
stateful/random samplers, logit biases and stop strings are rejected with an
explicit ``prohibited_sampler_combination`` reason: the exact speculative
sampling proof requires two normalized distributions ``p`` and ``q`` over the
same vocabulary with independent draws, and each listed stage would either
change the support/mass or require shared adaptive/random state that breaks
the draft/target independence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from . import adapt as ADAPTMOD
from . import batch as BATCHMOD
from . import evaluation as EVALMOD
from .model import Model
from .runner import evaluate_stop_decision, tokenizer_stop_ids
from .sampler import entropy_bits, rng_digest, select_from_cdf

SPECULATE_SCHEMA = "glassbox.v2.speculate"
SPECULATE_VERSION = 1

MAX_BLOCK_SIZE = 16
DEFAULT_BLOCK_SIZE = 4
MAX_TOKENS = 64
DEFAULT_MAX_TOKENS = 16
MAX_PROMPT_TOKENS = 128
MAX_PROMPT_CHARS = 4000
MAX_ROUNDS_HISTORY = 24
MAX_STEPS_HISTORY = 96
MAX_TOP_K_DISPLAY = 8
MAX_FORCE_REJECT = MAX_BLOCK_SIZE - 1
DEFAULT_DRAFT_SEED = 42
DEFAULT_TARGET_SEED = 1337
MAX_TEMPERATURE = 10.0
MIN_TEMPERATURE = 0.05
MIB = 1024 * 1024
DEFAULT_RESIDENT_BYTES = 3 * 1024 * MIB

LABELS = {
    "authoritative": (
        "draft/target logits, policy probabilities, acceptance ratios, positive-residual "
        "normalization, correction/bonus token choices, cache contents and parity checks are "
        "computed in Python/PyTorch from the loaded local models"
    ),
    "derived": (
        "acceptance rate, rollback totals, cache byte counts, top-k lists, omitted-tail mass, "
        "entropies, token text and memory estimates are derived from authoritative values"
    ),
    "sampled": (
        "draft tokens, stochastic accept/reject results, residual corrections and bonus tokens "
        "are sampled with independent local torch.Generator streams; uniform draws and intervals "
        "are recorded per decision"
    ),
    "measured": (
        "timings are measured wall-clock milliseconds around actual Python/PyTorch calls; user "
        "pause time between API requests is excluded; CPU timings on the current host are not "
        "a guaranteed speedup claim"
    ),
    "phase": (
        "the engine is paused between API calls and advances one phase or one verification "
        "decision per Step; nothing proposes, forwards, draws or commits while paused"
    ),
    "isolated": (
        "speculative caches and RNG streams are separate from the live session, its sampler, "
        "v1 generation, edits and model-revision-scoped state; a model/revision/weight change "
        "invalidates and releases the engine and loaded draft"
    ),
    "privacy": (
        "prompt and generated text shown here live only in this workspace's volatile state; "
        "no persistent file is written by speculative decoding"
    ),
    "v1": (
        "speculative decoding is additive (/api/speculate/* and the Sampling workbench card); "
        "v1 generation, /api/train and all earlier feature routes/state remain untouched"
    ),
}

PROHIBITED_SAMPLER_FIELDS = (
    "top_k", "top_p", "min_p", "typical_p", "repetition_penalty", "frequency_penalty",
    "presence_penalty", "no_repeat_ngram", "xtc_threshold", "xtc_probability",
    "mirostat_tau", "mirostat_eta", "penalty_window", "order", "logit_bias",
    "stop_strings", "bad_words",
)
# Neutral/default values for stages that are identity transforms when disabled.
_NEUTRAL_STAGE_VALUES = {
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "typical_p": 1.0,
    "repetition_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "no_repeat_ngram": 0,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.1,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "penalty_window": 64,
}
_DEFAULT_STAGE_ORDER = [
    "bias", "repetition", "frequency", "no_repeat_ngram", "temperature", "top_k",
    "top_p", "min_p", "typical", "xtc",
]

PROHIBITED_COMBINATIONS = [
    {
        "fields": ["top_k", "top_p", "min_p", "typical_p"],
        "code": "probability_filters",
        "reason": (
            "probability filters change the support/mass independently at each prefix; this "
            "workbench keeps p and q as full-vocabulary categorical distributions so the "
            "min(1,p/q) identity and positive-residual correction are exact over one shared support"
        ),
    },
    {
        "fields": ["repetition_penalty", "frequency_penalty", "presence_penalty", "penalty_window", "no_repeat_ngram"],
        "code": "history_penalties",
        "reason": (
            "penalties depend on recent token history and would need identical history-dependent "
            "transforms on both draft and target; they are disabled here and labelled unsupported"
        ),
    },
    {
        "fields": ["xtc_threshold", "xtc_probability", "mirostat_tau", "mirostat_eta", "mode=mirostat"],
        "code": "stateful_or_random_samplers",
        "reason": (
            "XTC consumes extra random draws and mirostat carries adaptive state (mu); with "
            "independent draft/target RNG streams and caches those stages cannot share the state "
            "required for an exact residual distribution"
        ),
    },
    {
        "fields": ["logit_bias", "interventions"],
        "code": "modified_logits",
        "reason": (
            "live session interventions and logit biases are not applied to the isolated draft "
            "and target models; speculative requests run on frozen workspace weights only"
        ),
    },
    {
        "fields": ["stop_strings", "custom order"],
        "code": "decoding_policy_mismatch",
        "reason": (
            "speculative decoding stops on actual tokenizer stop tokens (eos_id plus special token 0 only), max_tokens and the shared "
            "context limit via the ticket-19 stop decision; text stop strings depend on decoded "
            "boundaries and custom sampler orders can skip temperature or add stages"
        ),
    },
    {
        "fields": ["mismatched tokenizer", "different vocab_size", "different eos_id", "non-causal model"],
        "code": "model_incompatibility",
        "reason": (
            "draft and target must be causal local decoders with the same tokenizer "
            "fingerprint, vocabulary size and EOS id so p(x) and q(x) index the same token space"
        ),
    },
]


class SpeculateError(Exception):
    """Structured speculative decoding error."""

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
         **details: Any) -> SpeculateError:
    return SpeculateError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _int_value(v: Any, field: str, default: int | None, lo: int, hi: int) -> int:
    if v is None:
        if default is None:
            raise _err("invalid_request", f"{field} is required", reason="missing_field", field=field)
        return int(default)
    if not _is_int(v) or int(v) < lo or int(v) > hi:
        raise _err("invalid_request", f"{field} must be an integer in [{lo}, {hi}]",
                   reason="invalid_field", field=field, min=lo, max=hi)
    return int(v)


def _bool_value(v: Any, field: str, default: bool) -> bool:
    if v is None:
        return bool(default)
    if not isinstance(v, bool):
        raise _err("invalid_request", f"{field} must be a boolean", reason="invalid_field", field=field)
    return bool(v)


def _finite_float(v: Any, field: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_field", field=field)
    f = float(v)
    if not math.isfinite(f) or f < lo or f > hi:
        raise _err("invalid_request", f"{field} must be a finite number in [{lo}, {hi}]",
                   reason="out_of_range", field=field, min=lo, max=hi)
    return f


def resident_limit_bytes() -> int:
    raw = os.environ.get("LAB_SPEC_MAX_TOTAL_BYTES")
    if raw is not None and str(raw).strip():
        try:
            v = int(str(raw).strip())
            if v > 0:
                return v
        except Exception:
            pass
    return int(DEFAULT_RESIDENT_BYTES)


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


def _tok_text(tok: Any, tid: int) -> str:
    try:
        t = tok.text(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    try:
        p = tok.piece(int(tid))
        if isinstance(p, str):
            return p
    except Exception:
        pass
    return str(int(tid))


def _decode_ids(tok: Any, ids: Sequence[int]) -> str:
    try:
        out = tok.decode([int(x) for x in ids])
        if isinstance(out, str):
            return out
    except Exception:
        pass
    return "".join(_tok_text(tok, int(x)) for x in ids)


def _model_size(model: Any) -> dict[str, Any]:
    try:
        _, groups, _ = ADAPTMOD._canonical_groups(model)
        # canonical groups are unique tensors; count all once
        params = int(sum(int(g.get("numel") or 0) for g in groups))
        tensors = len(groups)
    except Exception:
        seen = set()
        params = 0
        for t in (getattr(model, "W", {}) or {}).values():
            ptr = int(t.untyped_storage().data_ptr())
            if ptr in seen:
                continue
            seen.add(ptr)
            params += int(t.numel())
        tensors = len(seen)
    return {
        "params": int(params), "float32_bytes": int(params * 4), "tensors": int(tensors),
        "vocab_size": int(getattr(model, "V", 0) or 0),
        "hidden_size": int(getattr(model, "d", 0) or 0),
        "layers": int(getattr(model, "L", 0) or 0),
        "model_class": type(model).__name__,
        "family": getattr(model, "family", None),
        "label": "unique canonical parameter count; float32 bytes = params * 4 (derived)",
    }


def _live_tensor_bytes(model: Any) -> int:
    seen: set[int] = set()
    total = 0
    for attr in ("W", "original"):
        for t in (getattr(model, attr, {}) or {}).values():
            try:
                if not isinstance(t, torch.Tensor):
                    continue
                ptr = int(t.untyped_storage().data_ptr())
                if ptr in seen:
                    continue
                seen.add(ptr)
                total += int(t.numel() * t.element_size())
            except Exception:
                continue
    return int(total)


def _model_estimate_bytes(model: Any, info: Mapping[str, Any] | None) -> int:
    est = ((info or {}).get("estimate") or {}).get("estimated_allocation_bytes") if isinstance(info, Mapping) else None
    if isinstance(est, (int, float)) and not isinstance(est, bool) and float(est) > 0:
        return int(est)
    live = _live_tensor_bytes(model)
    if live > 0:
        return int(live)
    sz = _model_size(model)
    return int(sz["float32_bytes"])


def _entry_estimate_bytes(entry: Mapping[str, Any]) -> int:
    est = ((entry.get("estimate") or {}).get("estimated_allocation_bytes"))
    if isinstance(est, (int, float)) and not isinstance(est, bool) and float(est) > 0:
        return int(est)
    weights = entry.get("weights") if isinstance(entry.get("weights"), Mapping) else {}
    try:
        total = int(weights.get("storage_bytes") or 0) + int(weights.get("compute_bytes") or 0)
        if total > 0:
            return int(total)
        params = int(weights.get("params") or 0)
        if params > 0:
            return int(params * 4)
    except Exception:
        pass
    return 0


def _model_context_limit(model: Any) -> int | None:
    vals: list[int] = []
    for attr in ("effective_position_limit", "position_context_limit", "P"):
        v = getattr(model, attr, None)
        if _is_int(v) and int(v) > 0:
            vals.append(int(v))
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    v = cfg.get("max_position_embeddings")
    if _is_int(v) and int(v) > 0:
        vals.append(int(v))
    return min(vals) if vals else None


def _check_pair_compat(target_model: Any, target_tok: Any, draft_model: Any, draft_tok: Any) -> dict[str, Any]:
    reasons: list[dict[str, Any]] = []
    for role, model in (("target", target_model), ("draft", draft_model)):
        if not isinstance(model, Model):
            reasons.append({
                "code": "unsupported_architecture",
                "message": f"{role} model class {type(model).__name__} is not a causal local decoder",
                "role": role, "model_class": type(model).__name__,
            })
            continue
        if str(getattr(model, "arch_mode", "decoder") or "decoder") != "decoder":
            reasons.append({
                "code": "unsupported_architecture",
                "message": f"{role} model arch_mode {getattr(model, 'arch_mode', None)!r} is not a causal decoder",
                "role": role,
            })
        if not callable(getattr(model, "forward", None)):
            reasons.append({"code": "unsupported_architecture", "message": f"{role} model has no forward method", "role": role})
    tfp = BATCHMOD._active_tokenizer_fingerprint(target_tok)[0]
    dfp = BATCHMOD._active_tokenizer_fingerprint(draft_tok)[0]
    if tfp is None or dfp is None or str(tfp) != str(dfp):
        reasons.append({
            "code": "tokenizer_mismatch",
            "message": "draft and target tokenizers do not share the same fingerprint",
            "target_tokenizer_fingerprint": tfp, "draft_tokenizer_fingerprint": dfp,
        })
    tv = int(getattr(target_model, "V", 0) or 0)
    dv = int(getattr(draft_model, "V", 0) or 0)
    if tv <= 0 or dv <= 0 or tv != dv:
        reasons.append({
            "code": "vocab_size_mismatch",
            "message": f"draft vocab_size {dv} does not match target vocab_size {tv}",
            "target_vocab_size": tv, "draft_vocab_size": dv,
        })
    ts = int(getattr(target_tok, "size", 0) or 0)
    ds = int(getattr(draft_tok, "size", 0) or 0)
    if ts <= 0 or ds <= 0 or ts != ds:
        reasons.append({
            "code": "tokenizer_size_mismatch",
            "message": f"draft tokenizer size {ds} does not match target tokenizer size {ts}",
            "target_tokenizer_size": ts, "draft_tokenizer_size": ds,
        })
    te = int(getattr(target_tok, "eos_id", -1) if getattr(target_tok, "eos_id", None) is not None else -1)
    de = int(getattr(draft_tok, "eos_id", -1) if getattr(draft_tok, "eos_id", None) is not None else -1)
    if te < 0 or de < 0 or te != de:
        reasons.append({
            "code": "eos_mismatch",
            "message": f"draft eos_id {de} does not match target eos_id {te}",
            "target_eos_id": te, "draft_eos_id": de,
        })
    return {
        "compatible": not reasons,
        "reasons": reasons,
        "target_tokenizer_fingerprint": tfp,
        "draft_tokenizer_fingerprint": dfp,
        "target_vocab_size": tv,
        "draft_vocab_size": dv,
        "target_tokenizer_size": ts,
        "draft_tokenizer_size": ds,
        "target_eos_id": te,
        "draft_eos_id": de,
        "label": "derived compatibility check over Python tokenizer fingerprints and model metadata",
    }


def _entry_compat(entry: Mapping[str, Any], target_summary: Mapping[str, Any], target_tok: Any) -> dict[str, Any]:
    reasons: list[dict[str, Any]] = []
    cfg = entry.get("config") if isinstance(entry.get("config"), Mapping) else {}
    tok_sum = entry.get("tokenizer") if isinstance(entry.get("tokenizer"), Mapping) else {}
    if entry.get("compatible") is False or entry.get("loadable") is False:
        er = list(entry.get("reasons") or [])
        first = er[0] if er and isinstance(er[0], Mapping) else {"code": "incompatible_model", "message": "checkpoint inspection failed"}
        reasons.append({
            "code": str(first.get("code") or "incompatible_model"),
            "message": str(first.get("message") or "checkpoint is not compatible with the local registry"),
        })
    mtype = str(cfg.get("model_type") or "").strip().lower()
    if mtype and mtype not in ("llama", "qwen2", "mistral", "gpt2"):
        reasons.append({
            "code": "unsupported_architecture",
            "message": f"model_type {mtype!r} is not a supported causal local decoder",
            "model_type": mtype,
        })
    if not cfg:
        reasons.append({"code": "missing_config", "message": "checkpoint config summary is unavailable"})
    cv = cfg.get("vocab_size")
    tv = int(target_summary.get("vocab_size") or 0)
    vocab_match = bool(_is_int(cv) and int(cv) == tv and tv > 0)
    if not vocab_match:
        reasons.append({
            "code": "vocab_size_mismatch",
            "message": f"draft vocab_size {cv!r} does not match target vocab_size {tv}",
            "target_vocab_size": tv, "draft_vocab_size": cv,
        })
    tsha = str((target_summary.get("tokenizer") or {}).get("sha256") or "")
    csha = str(tok_sum.get("sha256") or "")
    tok_match = bool(tsha and csha and tsha == csha)
    if not tok_match:
        tsfp = target_summary.get("tokenizer_fingerprint")
        # Trained codec tokenizer files still carry raw tokenizer.json sha256; if unavailable
        # the loaded-engine check remains authoritative.
        reasons.append({
            "code": "tokenizer_mismatch",
            "message": "draft tokenizer.json does not match the active target tokenizer",
            "target_tokenizer_sha256": tsha or None, "draft_tokenizer_sha256": csha or None,
            "target_tokenizer_fingerprint": tsfp,
        })
    teos = int(getattr(target_tok, "eos_id", -1) if getattr(target_tok, "eos_id", None) is not None else -1)
    ceos = tok_sum.get("eos_id")
    if not _is_int(ceos):
        eos_list = cfg.get("eos_token_ids") if isinstance(cfg, Mapping) else None
        ceos = int(eos_list[0]) if isinstance(eos_list, list) and eos_list and _is_int(eos_list[0]) else None
    eos_match = bool(_is_int(ceos) and int(ceos) == teos and teos >= 0)
    if not eos_match:
        reasons.append({
            "code": "eos_mismatch",
            "message": f"draft eos_id {ceos!r} does not match target eos_id {teos}",
            "target_eos_id": teos, "draft_eos_id": ceos,
        })
    return {
        "compatible": not reasons,
        "reasons": reasons,
        "vocab_match": vocab_match,
        "tokenizer_match": tok_match,
        "eos_match": eos_match,
        "target_vocab_size": tv,
        "draft_vocab_size": cv if _is_int(cv) else None,
        "target_tokenizer_sha256": tsha or None,
        "draft_tokenizer_sha256": csha or None,
        "target_eos_id": teos,
        "draft_eos_id": ceos if _is_int(ceos) else None,
        "label": "derived inspect-before-load compatibility for a draft candidate; loaded pair is checked again",
    }


# ------------------------------------------------------------------ math helpers
def _rand_u(gen: torch.Generator) -> float:
    return float(torch.rand((), generator=gen, dtype=torch.float32).item())


def policy_probs(logits: torch.Tensor, policy: Mapping[str, Any]) -> torch.Tensor:
    """Authoritative policy distribution over the full shared vocabulary.

    Greedy is the one-hot distribution at argmax (lowest id on exact ties);
    stochastic is temperature softmax.  Both are normalized over all V tokens.
    """
    z = logits.detach().to("cpu", torch.float32).flatten()
    if z.numel() == 0:
        raise _err("failed", "empty logits vector", status=409, reason="empty_logits")
    if not bool(torch.isfinite(z).all().item()):
        raise _err("failed", "model produced non-finite next-token logits", status=409, reason="nonfinite_logits")
    if str(policy.get("mode")) == "greedy":
        out = torch.zeros_like(z)
        out[int(torch.argmax(z).item())] = 1.0
        return out
    t = float(policy.get("temperature", 1.0))
    return torch.softmax(z / t, dim=-1)


def model_softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    z = logits.detach().to("cpu", torch.float32).flatten()
    if not bool(torch.isfinite(z).all().item()):
        raise _err("failed", "model produced non-finite next-token logits", status=409, reason="nonfinite_logits")
    return torch.softmax(z, dim=-1)


def _top_entries(probs: torch.Tensor, tok: Any, k: int = MAX_TOP_K_DISPLAY) -> tuple[list[dict[str, Any]], float]:
    p = probs.detach().to("cpu", torch.float32).flatten()
    if bool(torch.isnan(p).any().item()):
        raise _err("failed", "probability distribution contains NaN", status=409, reason="nan_probabilities")
    vals, idx = torch.sort(p, descending=True, stable=True)
    kk = min(int(k), int(vals.numel()))
    rows: list[dict[str, Any]] = []
    shown = 0.0
    for j in range(kk):
        prob = float(vals[j].item())
        if prob <= 0.0 and rows:
            break
        tid = int(idx[j].item())
        rows.append({
            "token_id": tid, "text": _tok_text(tok, tid), "prob": prob,
            "rank": j + 1, "rank_zero_based": j,
        })
        shown += prob
    omitted = max(0.0, 1.0 - shown)
    return rows, float(omitted)


def _dist_record(probs: torch.Tensor, tok: Any, *, k: int = MAX_TOP_K_DISPLAY) -> dict[str, Any]:
    rows, omitted = _top_entries(probs, tok, k)
    p = probs.detach().to("cpu", torch.float32).flatten()
    try:
        ent = float(entropy_bits(p))
    except Exception:
        ent = None
    return {
        "top": rows,
        "top_k": int(k),
        "omitted_tail": _jnum(omitted),
        "mass": _jnum(float(p.sum().item())),
        "entropy_bits": _jnum(ent),
        "label": "derived top-k from authoritative normalized full-vocabulary distribution",
    }


def draw_from_distribution(probs: torch.Tensor, gen: torch.Generator) -> tuple[int, dict[str, Any]]:
    """Draw one token with the ticket-19 CDF rule (descending sort, searchsorted)."""
    u = _rand_u(gen)
    chosen, info = select_from_cdf(probs.detach().to("cpu", torch.float32), u)
    return int(chosen), {
        "u": float(u),
        "chosen_id": int(chosen),
        "chosen_prob": float(probs.detach().to("cpu", torch.float32)[int(chosen)].item()),
        "rank": int(info.get("rank", 0)),
        "rank_one_based": int(info.get("rank_one_based", 0)),
        "interval": [float(x) for x in (info.get("interval") or [0.0, 0.0])],
        "threshold": float(info.get("threshold", 0.0)),
        "normalizer": float(info.get("normalizer", 1.0)),
        "cdf_size": int(info.get("cdf_size", int(probs.numel()))),
        "selection_rule": str(info.get("selection_rule") or "descending probability, cumulative sum, searchsorted(u * total_mass)"),
        "label": "sampled with local torch.Generator",
    }


def proposal_step(
    raw_logits: torch.Tensor,
    policy: Mapping[str, Any],
    gen: torch.Generator,
) -> dict[str, Any]:
    """One proposal draw from the draft policy distribution.

    Returns a dict with token, policy probabilities and draw metadata.  Greedy
    uses argmax and consumes no RNG.
    """
    probs = policy_probs(raw_logits, policy)
    if str(policy.get("mode")) == "greedy":
        chosen = int(torch.argmax(raw_logits.detach().to("cpu", torch.float32).flatten()).item())
        return {
            "token_id": chosen,
            "probs": probs,
            "draw": {
                "greedy": True,
                "chosen_id": chosen,
                "chosen_prob": 1.0,
                "rule": "argmax; lowest token id breaks exact ties",
                "label": "deterministic; no RNG consumed",
            },
        }
    chosen, info = draw_from_distribution(probs, gen)
    info["greedy"] = False
    return {"token_id": int(chosen), "probs": probs, "draw": info}


def residual_probs(target_probs: torch.Tensor, draft_probs: torch.Tensor) -> dict[str, Any]:
    """Normalized positive residual max(0, p - q) / sum(max(0, p - q))."""
    p = target_probs.detach().to("cpu", torch.float32).flatten()
    q = draft_probs.detach().to("cpu", torch.float32).flatten()
    if p.shape != q.shape:
        raise _err("failed", "target and draft distributions have different shapes", status=409, reason="shape_mismatch")
    res = torch.clamp(p - q, min=0.0)
    mass = float(res.sum().item())
    if mass > 0.0 and math.isfinite(mass):
        norm = res / mass
        return {
            "positive": res, "normalized": norm, "positive_mass": _jnum(mass),
            "source": "positive_residual", "fallback": False,
            "formula": "r(v) = max(0, p(v) - q(v)) / sum_u max(0, p(u) - q(u))",
        }
    # p == q pointwise (e.g. a forced rejection with identical policies) or
    # floating underflow; the target distribution itself is the documented fallback.
    m = float(p.sum().item())
    norm = (p / m) if m > 0 else p
    return {
        "positive": res, "normalized": norm, "positive_mass": _jnum(mass),
        "source": "fallback_target_distribution", "fallback": True,
        "formula": "positive residual mass is zero; fall back to the normalized target policy distribution",
    }


def decision_step(
    p_raw_logits: torch.Tensor,
    p_policy_probs: torch.Tensor,
    q_policy_probs: torch.Tensor,
    draft_token: int,
    target_policy: Mapping[str, Any],
    target_gen: torch.Generator,
    *,
    force_reject: bool = False,
) -> dict[str, Any]:
    """Authoritative acceptance/rejection and residual correction for one prefix.

    The target RNG stream consumes one uniform for stochastic acceptance and,
    only after rejection, one uniform for residual/correction sampling (greedy
    target consumes no RNG).  A forced rejection is labelled and still restores
    the target's correction token/residual distribution.
    """
    z = p_raw_logits.detach().to("cpu", torch.float32).flatten()
    if not bool(torch.isfinite(z).all().item()):
        raise _err("failed", "model produced non-finite target logits", status=409, reason="nonfinite_logits")
    argmax_id = int(torch.argmax(z).item())
    p = p_policy_probs.detach().to("cpu", torch.float32).flatten()
    q = q_policy_probs.detach().to("cpu", torch.float32).flatten()
    if p.shape != q.shape:
        raise _err("failed", "target and draft policy distributions have different shapes", status=409, reason="shape_mismatch")
    x = int(draft_token)
    p_x = float(p[x].item()) if 0 <= x < int(p.numel()) else 0.0
    q_x = float(q[x].item()) if 0 <= x < int(q.numel()) else 0.0
    mode = str(target_policy.get("mode"))
    if mode == "greedy":
        ratio = 1.0 if x == argmax_id else 0.0
        u: float | None = None
        accepted_before_force = bool(x == argmax_id)
        rule = "greedy agreement: accept iff draft token == argmax(target logits), lowest id on exact ties"
    else:
        ratio = 0.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
        ratio = max(0.0, min(1.0, float(ratio)))
        u = _rand_u(target_gen)
        accepted_before_force = bool(u < ratio)
        rule = "stochastic acceptance: accept iff u < min(1, p(x)/q(x))"
    accepted = bool(accepted_before_force and not force_reject)
    out: dict[str, Any] = {
        "accepted": accepted,
        "accepted_before_force": bool(accepted_before_force),
        "forced_reject": bool(force_reject),
        "ratio": _jnum(ratio),
        "draft_prob": _jnum(q_x),
        "target_prob": _jnum(p_x),
        "uniform": _jnum(u),
        "target_argmax_id": int(argmax_id),
        "target_policy_mode": mode,
        "rule": rule,
        "correction_id": None,
        "residual": None,
    }
    if not accepted:
        res = residual_probs(p, q)
        norm = res["normalized"]
        if mode == "greedy":
            correction = int(argmax_id)
            draw = {
                "greedy": True,
                "chosen_id": int(correction),
                "chosen_prob": 1.0,
                "rule": "target greedy correction = argmax(target logits)",
                "label": "deterministic; no RNG consumed for correction",
            }
            res_source = "greedy_target" if not res["fallback"] else "fallback_target_distribution"
        else:
            correction, draw = draw_from_distribution(norm, target_gen)
            draw["greedy"] = False
            res_source = res["source"]
        residual_public = {
            "source": res_source,
            "fallback": bool(res["fallback"]),
            "positive_mass": res["positive_mass"],
            "formula": res["formula"],
            "chosen_id": int(correction),
            "chosen_text": None,
            "draw": draw,
        }
        out["correction_id"] = int(correction)
        out["residual"] = residual_public
        out["_residual_norm"] = norm
        out["_residual_positive"] = res["positive"]
    return out


def bonus_step(
    raw_logits: torch.Tensor,
    target_policy: Mapping[str, Any],
    target_gen: torch.Generator,
) -> dict[str, Any]:
    probs = policy_probs(raw_logits, target_policy)
    if str(target_policy.get("mode")) == "greedy":
        chosen = int(torch.argmax(raw_logits.detach().to("cpu", torch.float32).flatten()).item())
        return {
            "token_id": chosen, "probs": probs,
            "draw": {
                "greedy": True, "chosen_id": chosen, "chosen_prob": 1.0,
                "rule": "argmax; lowest token id breaks exact ties",
                "label": "deterministic; no RNG consumed",
            },
        }
    chosen, info = draw_from_distribution(probs, target_gen)
    info["greedy"] = False
    return {"token_id": int(chosen), "probs": probs, "draw": info}


# ------------------------------------------------------------------ validation
_ALLOWED_POLICY_KEYS = {"mode", "temperature", "seed", *PROHIBITED_SAMPLER_FIELDS}


def _parse_policy(raw: Any, *, default_seed: int, field_name: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    elif isinstance(raw, str):
        raw = {"mode": raw}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", f"{field_name} must be an object or mode string",
                   reason="invalid_policy", field=field_name)

    def fail_prohibited(fields: list[str], detail: str) -> None:
        raise _err(
            "prohibited_sampler_combination",
            f"{field_name}: {detail}; speculative decoding supports only greedy argmax or full-vocabulary temperature softmax so p and q are normalized categorical distributions over the same support",
            status=400, reason="prohibited_sampler_combination", field=field_name,
            fields=fields, policy=field_name,
        )

    unknown = sorted(str(k) for k in raw.keys() if str(k) not in _ALLOWED_POLICY_KEYS)
    if unknown:
        raise _err("invalid_request", f"unknown {field_name} field(s): {', '.join(unknown)}",
                   reason="unknown_field", field=field_name, fields=unknown)
    raw = {str(k): v for k, v in raw.items()}
    mode_raw = raw.get("mode")
    mode = "greedy" if mode_raw is None else str(mode_raw).strip().lower()
    if mode == "mirostat":
        fail_prohibited(["mode"], "mirostat is a stateful adaptive sampler (mu)")
    if mode not in ("greedy", "sample"):
        fail_prohibited(["mode"], f"mode {mode_raw!r} is not greedy or sample")

    violations: list[str] = []
    for key in PROHIBITED_SAMPLER_FIELDS:
        if key not in raw:
            continue
        val = raw[key]
        if key == "order":
            if not isinstance(val, (list, tuple)) or list(val) != list(_DEFAULT_STAGE_ORDER):
                violations.append(key)
            continue
        if key == "xtc_threshold":
            # only an active XTC probability changes the distribution, but a
            # non-default threshold is still a sampler-stage configuration.
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != float(_NEUTRAL_STAGE_VALUES[key]):
                violations.append(key)
            continue
        if key == "stop_strings":
            if val not in (None, "", [], ()):
                violations.append(key)
            continue
        if key == "logit_bias":
            if val not in (None, {}, []):
                violations.append(key)
            continue
        if key == "bad_words":
            if val not in (None, "", [], ()):
                violations.append(key)
            continue
        neutral = _NEUTRAL_STAGE_VALUES.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            violations.append(key)
        elif float(val) != float(neutral):
            violations.append(key)
    if violations:
        # Provide a readable explanation per offending stage.
        detail = "sampler stage(s) " + ", ".join(sorted(set(violations))) + " are not neutral; use only greedy or temperature softmax"
        fail_prohibited(sorted(set(violations)), detail)

    if mode == "greedy":
        temp = 1.0
        temp_note = "temperature is not used in greedy mode"
    else:
        temp_raw = raw.get("temperature", 1.0)
        if isinstance(temp_raw, bool) or not isinstance(temp_raw, (int, float)):
            raise _err("invalid_request", f"{field_name}.temperature must be a finite number",
                       reason="invalid_field", field=f"{field_name}.temperature")
        temp = float(temp_raw)
        if not math.isfinite(temp):
            raise _err("invalid_request", f"{field_name}.temperature must be finite",
                       reason="invalid_field", field=f"{field_name}.temperature")
        if temp <= 0.0:
            fail_prohibited(["temperature"], "temperature <= 0 is the deterministic greedy limit; select greedy mode explicitly")
        if temp < MIN_TEMPERATURE or temp > MAX_TEMPERATURE:
            raise _err("invalid_request", f"{field_name}.temperature must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]",
                       reason="out_of_range", field=f"{field_name}.temperature", min=MIN_TEMPERATURE, max=MAX_TEMPERATURE)
        temp_note = "softmax(logits / temperature) over the full vocabulary"
    seed_raw = raw.get("seed", default_seed)
    if not _is_int(seed_raw) or not (-(2 ** 63) <= int(seed_raw) <= 2 ** 63 - 1):
        raise _err("invalid_request", f"{field_name}.seed must be a 64-bit integer",
                   reason="invalid_field", field=f"{field_name}.seed")
    return {
        "mode": mode,
        "temperature": float(temp),
        "seed": int(seed_raw),
        "temperature_note": temp_note,
        "prohibited_fields": [],
    }


_ALLOWED_CONFIG_KEYS = {
    "block_size", "max_tokens", "draft_policy", "target_policy",
    "draft_mode", "draft_temperature", "draft_seed",
    "target_mode", "target_temperature", "target_seed",
    "force_reject_at", "ignore_eos", "parity_check",
    "draft_model_id", "prompt", "prompt_ids",
    *PROHIBITED_SAMPLER_FIELDS,
}


def parse_config(body: Mapping[str, Any], tok: Any, V: int) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    raw = dict(body)
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise _err("invalid_request", f"unknown field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown)
    # Top-level sampler-stage fields are prohibited unless neutral, and are
    # reported as prohibited combinations rather than silently ignored.
    top_stage = {k: v for k, v in raw.items() if k in PROHIBITED_SAMPLER_FIELDS}
    if top_stage:
        base = {}
        base.update({k: v for k, v in top_stage.items()})
        _parse_policy(base, default_seed=DEFAULT_DRAFT_SEED, field_name="request")
    block_size = _int_value(raw.get("block_size"), "block_size", DEFAULT_BLOCK_SIZE, 1, MAX_BLOCK_SIZE)
    max_tokens = _int_value(raw.get("max_tokens"), "max_tokens", DEFAULT_MAX_TOKENS, 1, MAX_TOKENS)
    force_raw = raw.get("force_reject_at")
    force_reject_at: int | None
    if force_raw is None:
        force_reject_at = None
    else:
        force_reject_at = _int_value(force_raw, "force_reject_at", None, 0, block_size - 1)
    ignore_eos = _bool_value(raw.get("ignore_eos"), "ignore_eos", False)
    parity_check = _bool_value(raw.get("parity_check"), "parity_check", True)

    def merged_policy(nested_key: str, prefix: str, default_seed: int) -> dict[str, Any]:
        raw_pol: Any = raw.get(nested_key)
        if raw_pol is None:
            raw_pol = {}
        if isinstance(raw_pol, str):
            raw_pol = {"mode": raw_pol}
        if not isinstance(raw_pol, Mapping):
            raise _err("invalid_request", f"{nested_key} must be an object or mode string",
                       reason="invalid_policy", field=nested_key)
        merged = {str(k): v for k, v in raw_pol.items()}
        for suffix in ("mode", "temperature", "seed"):
            key = f"{prefix}_{suffix}"
            if key in raw and raw[key] is not None:
                merged[suffix] = raw[key]
        return _parse_policy(merged, default_seed=default_seed, field_name=nested_key)

    draft_policy = merged_policy("draft_policy", "draft", DEFAULT_DRAFT_SEED)
    target_policy = merged_policy("target_policy", "target", DEFAULT_TARGET_SEED)
    cfg = {
        "block_size": int(block_size),
        "max_tokens": int(max_tokens),
        "draft_policy": draft_policy,
        "target_policy": target_policy,
        "force_reject_at": force_reject_at,
        "ignore_eos": bool(ignore_eos),
        "parity_check": bool(parity_check),
    }
    return cfg


def parse_prompt(body: Mapping[str, Any], tok: Any, V: int) -> dict[str, Any]:
    has_text = body.get("prompt") is not None
    has_ids = body.get("prompt_ids") is not None
    if has_text and has_ids:
        raise _err("invalid_request", "provide either prompt or prompt_ids, not both",
                   reason="ambiguous_prompt")
    if has_ids:
        raw_ids = body.get("prompt_ids")
        if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
            raise _err("invalid_request", "prompt_ids must be a non-empty list of token ids",
                       reason="empty_prompt")
        if len(raw_ids) > MAX_PROMPT_TOKENS:
            raise _err("oversized", f"prompt_ids has {len(raw_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                       status=413, reason="prompt_too_long", max_tokens=MAX_PROMPT_TOKENS)
        ids: list[int] = []
        for i, x in enumerate(raw_ids):
            if not _is_int(x):
                raise _err("invalid_request", f"prompt_ids[{i}] must be an integer",
                           reason="invalid_prompt_ids", field="prompt_ids", index=i)
            tid = int(x)
            if tid < 0 or tid >= V:
                raise _err("invalid_request", f"prompt_ids[{i}]={tid} is outside vocabulary [0, {V})",
                           reason="token_out_of_vocab", token_id=tid, vocab_size=V)
            ids.append(tid)
        return {"source": "prompt_ids", "ids": ids, "text": _decode_ids(tok, ids), "chars": None}
    if not has_text:
        raise _err("invalid_request", "a non-empty prompt or prompt_ids is required",
                   reason="missing_prompt")
    text = body.get("prompt")
    if not isinstance(text, str) or not text.strip():
        raise _err("invalid_request", "prompt must be a non-empty string", reason="empty_prompt")
    if len(text) > MAX_PROMPT_CHARS:
        raise _err("oversized", f"prompt is too long ({len(text)} > {MAX_PROMPT_CHARS} chars)",
                   status=413, reason="prompt_too_long", max_chars=MAX_PROMPT_CHARS)
    try:
        ids = [int(x) for x in tok.encode(text)]
    except Exception as exc:
        raise _err("invalid_request", f"prompt could not be tokenized: {type(exc).__name__}: {exc}",
                   reason="tokenizer_failed")
    if not ids:
        raise _err("invalid_request", "prompt tokenized to zero tokens", reason="empty_tokenization")
    if len(ids) > MAX_PROMPT_TOKENS:
        raise _err("oversized", f"prompt tokenizes to {len(ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                   status=413, reason="prompt_too_long", max_tokens=MAX_PROMPT_TOKENS)
    for tid in ids:
        if tid < 0 or tid >= V:
            raise _err("invalid_request", f"prompt token id {tid} outside vocabulary [0, {V})",
                       reason="token_out_of_vocab", token_id=tid, vocab_size=V)
    return {"source": "prompt", "ids": ids, "text": text, "chars": len(text)}


# ------------------------------------------------------------------ cache helper
class _SpecCache:
    """Independent K/V cache for one model with explicit suffix rollback."""

    def __init__(self, model: Any, name: str):
        self.name = str(name)
        self.L = int(getattr(model, "L", 0) or 0)
        self.Hkv = int(getattr(model, "Hkv", 1) or 1)
        self.dh = int(getattr(model, "dh", 1) or 1)
        self.K = [torch.zeros(self.Hkv, 0, self.dh, dtype=torch.float32) for _ in range(self.L)]
        self.V = [torch.zeros(self.Hkv, 0, self.dh, dtype=torch.float32) for _ in range(self.L)]
        self.ids: list[int] = []
        self.positions: list[float] = []
        self.version = 0
        self._digest_cache: str | None = None

    def slots(self) -> int:
        return len(self.ids)

    def append(self, new_k: Sequence[torch.Tensor], new_v: Sequence[torch.Tensor],
               ids: Sequence[int], positions: Sequence[float]) -> None:
        if len(new_k) != self.L or len(new_v) != self.L:
            raise _err("failed", f"{self.name} forward returned {len(new_k)} layer caches, expected {self.L}",
                       status=500, reason="cache_shape_mismatch")
        for s in range(self.L):
            k = new_k[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2).contiguous()
            v = new_v[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2).contiguous()
            if int(k.shape[1]) != len(ids):
                raise _err("failed", f"{self.name} cache append length mismatch", status=500, reason="cache_shape_mismatch")
            self.K[s] = torch.cat([self.K[s], k], dim=1)
            self.V[s] = torch.cat([self.V[s], v], dim=1)
        self.ids.extend(int(x) for x in ids)
        self.positions.extend(float(x) for x in positions)
        self.version += 1
        self._digest_cache = None

    def truncate(self, n_keep: int) -> int:
        n = max(0, int(n_keep))
        if n >= len(self.ids):
            return 0
        removed = len(self.ids) - n
        self.ids = self.ids[:n]
        self.positions = self.positions[:n]
        for s in range(self.L):
            self.K[s] = self.K[s][:, :n, :].contiguous()
            self.V[s] = self.V[s][:, :n, :].contiguous()
        self.version += 1
        self._digest_cache = None
        return int(removed)

    def nbytes(self) -> int:
        return int(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(self.K, self.V)))

    def digest(self) -> str:
        if self._digest_cache is not None:
            return self._digest_cache
        h = hashlib.sha256()
        h.update(json.dumps(self.ids, separators=(",", ":")).encode("utf-8"))
        h.update(json.dumps([float(x) for x in self.positions], separators=(",", ":")).encode("utf-8"))
        for k in self.K:
            h.update(k.detach().to("cpu").contiguous().numpy().tobytes())
        for v in self.V:
            h.update(v.detach().to("cpu").contiguous().numpy().tobytes())
        self._digest_cache = "cache-" + h.hexdigest()[:20]
        return self._digest_cache

    def summary(self, committed_tokens: int) -> dict[str, Any]:
        slots = self.slots()
        return {
            "slots": int(slots),
            "committed_tokens": int(committed_tokens),
            "staged_slots": int(max(0, slots - int(committed_tokens))),
            "bytes": int(self.nbytes()),
            "version": int(self.version),
            "digest": self.digest(),
            "layers": int(self.L),
            "kv_heads": int(self.Hkv),
            "head_dim": int(self.dh),
            "label": "independent K/V cache; digest covers cached token ids, positions and tensors",
        }


def _cache_forward(
    model: Any,
    cache: _SpecCache,
    ids: Sequence[int],
    *,
    logits: str = "last",
) -> torch.Tensor:
    """Run one authoritative forward and append its K/V to ``cache``.

    Returns ``[V]`` next-token logits when ``logits='last'`` and ``[T, V]``
    next-token logits when ``logits='all'`` (row t predicts the token after the
    t-th input token).
    """
    ids = [int(x) for x in ids]
    if not ids:
        raise _err("failed", "empty forward input", status=500, reason="empty_forward")
    slots = cache.slots()
    if slots > 0:
        past_k = cache.K
        past_v = cache.V
        past_visible = torch.ones(slots, dtype=torch.bool)
        past_positions = torch.tensor([float(x) for x in cache.positions], dtype=torch.float32)
    else:
        past_k = past_v = past_visible = past_positions = None
    positions = [float(slots + i) for i in range(len(ids))]
    id_t = torch.tensor([ids], dtype=torch.long)
    pos_t = torch.tensor(positions, dtype=torch.float32)
    key_visible = torch.ones(len(ids), dtype=torch.bool)
    with torch.no_grad():
        out = model.forward(
            id_t, pos_t,
            past_k=past_k, past_v=past_v, past_visible=past_visible,
            past_positions=past_positions, key_visible=key_visible, logits=logits,
        )
        logits_t = out.logits.detach().to("cpu", torch.float32)
        if logits == "all":
            if logits_t.dim() == 2:
                logits_t = logits_t.unsqueeze(1)
            if logits_t.dim() != 3 or int(logits_t.shape[0]) != 1 or int(logits_t.shape[1]) != len(ids):
                raise _err("failed", f"unexpected logits shape {tuple(logits_t.shape)} for all-token forward",
                           status=500, reason="logits_shape_mismatch")
            result = logits_t[0].clone()
        else:
            if logits_t.dim() == 3:
                logits_t = logits_t[:, -1, :]
            if logits_t.dim() == 1:
                logits_t = logits_t.unsqueeze(0)
            if logits_t.dim() != 2 or int(logits_t.shape[0]) != 1:
                raise _err("failed", f"unexpected logits shape {tuple(logits_t.shape)} for last-token forward",
                           status=500, reason="logits_shape_mismatch")
            result = logits_t[0].clone()
        cache.append(out.new_k, out.new_v, ids, positions)
        return result


# ------------------------------------------------------------------ engine
class SpeculationEngine:
    """One isolated, manually stepped speculative decoding engine."""

    def __init__(
        self,
        target_model: Any,
        target_tok: Any,
        draft_model: Any,
        draft_tok: Any,
        *,
        prompt: Mapping[str, Any],
        config: Mapping[str, Any],
        binding: Mapping[str, Any] | None = None,
        engine_id: str | None = None,
    ):
        self.lock = threading.RLock()
        self.engine_id = engine_id or f"spec-{uuid.uuid4().hex[:12]}"
        self.target_model = target_model
        self.target_tok = target_tok
        self.draft_model = draft_model
        self.draft_tok = draft_tok
        self.tok = target_tok
        self.prompt = copy.deepcopy(dict(prompt))
        self.prompt_ids = [int(x) for x in prompt["ids"]]
        self.prompt_text = str(prompt.get("text", ""))
        self.prompt_source = str(prompt.get("source", "prompt"))
        self.config = copy.deepcopy(dict(config))
        self.draft_policy = copy.deepcopy(dict(config["draft_policy"]))
        self.target_policy = copy.deepcopy(dict(config["target_policy"]))
        self.binding = copy.deepcopy(dict(binding or {}))
        self.V = int(getattr(target_model, "V", 0) or 0)
        self.draft_gen = torch.Generator().manual_seed(int(self.draft_policy["seed"]))
        self.target_gen = torch.Generator().manual_seed(int(self.target_policy["seed"]))
        tl = _model_context_limit(target_model)
        dl = _model_context_limit(draft_model)
        limits = [x for x in (tl, dl) if _is_int(x) and int(x) > 0]
        self.max_positions: int | None = min(int(x) for x in limits) if limits else None
        if self.max_positions is not None and len(self.prompt_ids) >= self.max_positions:
            raise _err(
                "context_limit_exceeded",
                f"prompt has {len(self.prompt_ids)} token(s) but the shared model context limit is {self.max_positions}; at least one position is needed for a generated token",
                status=409, reason="prompt_exceeds_context", prompt_tokens=len(self.prompt_ids),
                max_positions=self.max_positions,
            )
        self.ignore_eos = bool(self.config.get("ignore_eos"))
        stop_ids: set[int] = set()
        if not self.ignore_eos:
            stop_ids = {int(x) for x in tokenizer_stop_ids(target_tok) if 0 <= int(x) < self.V}
        self.stop_ids = stop_ids
        self.target_cache = _SpecCache(target_model, "target")
        self.draft_cache = _SpecCache(draft_model, "draft")
        self._next_target_logits: torch.Tensor | None = None
        self._next_draft_logits: torch.Tensor | None = None
        self.phase = "prompt"
        self.completed = False
        self.stop_reason: str | None = None
        self.cancel_requested = False
        self.last_run: dict[str, Any] | None = None
        self.last_decision: dict[str, Any] | None = None
        self.last_parity: dict[str, Any] | None = None
        self.output_ids: list[int] = []
        self.output_records: list[dict[str, Any]] = []
        self.rounds: list[dict[str, Any]] = []
        self.step_history: list[dict[str, Any]] = []
        self.rounds_started = 0
        self._round: dict[str, Any] | None = None
        self._q_policy_dists: list[torch.Tensor] | None = None
        self._draft_after_logits: list[torch.Tensor] | None = None
        self._p_raws: list[torch.Tensor] | None = None
        self._p_policy_dists: list[torch.Tensor] | None = None
        self._decision_index = 0
        self._staged_block_len = 0
        self.metrics: dict[str, Any] = {
            "steps": 0,
            "proposed_draft_tokens": 0,
            "accepted_draft_tokens": 0,
            "rejected_positions": 0,
            "decided_positions": 0,
            "bonus_tokens": 0,
            "correction_tokens": 0,
            "emitted_tokens": 0,
            "rollback_count": 0,
            "rollback_tokens_discarded": 0,
            "target_forward_calls": 0,
            "target_forward_tokens": 0,
            "draft_forward_calls": 0,
            "draft_forward_tokens": 0,
            "target_forward_ms": 0.0,
            "draft_forward_ms": 0.0,
            "decision_ms": 0.0,
            "rollback_ms": 0.0,
            "append_ms": 0.0,
            "parity_check_ms": 0.0,
            "parity_checks": 0,
            "parity_failures": 0,
            "draft_draws": 0,
            "acceptance_draws": 0,
            "residual_draws": 0,
            "bonus_draws": 0,
            "rounds_started": 0,
            "rounds_completed": 0,
            "total_step_ms": 0.0,
            "token_source_counts": {},
        }

    # --------------------------------------------------------------- forwards
    def _forward(self, which: str, ids: Sequence[int], *, logits: str = "last",
                 parity: bool = False) -> tuple[torch.Tensor, float]:
        model = self.target_model if which == "target" else self.draft_model
        cache = self.target_cache if which == "target" else self.draft_cache
        t0 = time.perf_counter()
        try:
            out = _cache_forward(model, cache, ids, logits=logits)
        except SpeculateError:
            raise
        except Exception as exc:
            raise _err("forward_failed", f"{which} forward failed: {type(exc).__name__}: {exc}",
                       status=409, reason="forward_failed", model_role=which) from None
        ms = (time.perf_counter() - t0) * 1000.0
        if not parity:
            m = self.metrics
            if which == "target":
                m["target_forward_calls"] += 1
                m["target_forward_tokens"] += len(ids)
                m["target_forward_ms"] += ms
            else:
                m["draft_forward_calls"] += 1
                m["draft_forward_tokens"] += len(ids)
                m["draft_forward_ms"] += ms
        return out, ms

    # ------------------------------------------------------------- utilities
    def _committed_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    def _next_position(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    def _record_step(self, phase: str, op: str, ms: float, *, round_index: int | None = None,
                     detail: Mapping[str, Any] | None = None) -> None:
        self.metrics["steps"] += 1
        self.metrics["total_step_ms"] += float(ms)
        entry = {
            "step": int(self.metrics["steps"]),
            "phase": str(phase),
            "op": str(op),
            "round": round_index,
            "measured_ms": _jnum(float(ms)),
            "at": time.time(),
            "detail": copy.deepcopy(dict(detail or {})),
        }
        self.step_history.append(entry)
        if len(self.step_history) > MAX_STEPS_HISTORY:
            self.step_history = self.step_history[-MAX_STEPS_HISTORY:]

    def _decoded_output(self) -> str:
        return _decode_ids(self.tok, self.output_ids)

    def _prefix_tail(self, extra_ids: Sequence[int] | None = None, max_tokens: int = 6) -> tuple[list[int], str]:
        full = self.prompt_ids + self.output_ids + [int(x) for x in (extra_ids or [])]
        tail = full[-max_tokens:]
        return tail, _decode_ids(self.tok, tail)

    def _dist_public(self, probs: torch.Tensor) -> dict[str, Any]:
        return _dist_record(probs, self.tok)

    def _model_top_public(self, raw_logits: torch.Tensor) -> dict[str, Any]:
        probs = model_softmax_probs(raw_logits)
        return _dist_record(probs, self.tok)

    def _emit(self, tid: int, source: str, *, round_index: int, decision_index: int | None = None) -> dict[str, Any]:
        tid = int(tid)
        rec = {
            "index": len(self.output_ids),
            "token_id": tid,
            "text": _tok_text(self.tok, tid),
            "source": str(source),
            "round": int(round_index),
            "decision_index": decision_index,
            "label": "sampled/decided token appended to the speculative output (not committed to the live session)",
        }
        self.output_ids.append(tid)
        self.output_records.append(rec)
        self.metrics["emitted_tokens"] = len(self.output_ids)
        counts = self.metrics["token_source_counts"]
        counts[str(source)] = int(counts.get(str(source), 0) + 1)
        return rec

    def _evaluate_stop_after_emit(self, tid: int) -> tuple[str | None, dict[str, Any]]:
        cfg = {"ignore_eos": self.ignore_eos, "stop_strings": []}
        position = len(self.prompt_ids) + len(self.output_ids) - 1
        reason, checks = evaluate_stop_decision(
            self.tok, int(tid), cfg,
            output_tokens=[{"text": r["text"]} for r in self.output_records],
            output_text=self._decoded_output(),
            generated_count=len(self.output_ids),
            max_tokens=int(self.config["max_tokens"]),
            position=float(position),
            max_positions=self.max_positions,
            strict_tokenizer_eos=True,
        )
        if reason is None and self.max_positions is not None and self._next_position() >= self.max_positions:
            reason = "context_limit"
            checks = dict(checks)
            checks["context_limit"] = True
            checks["next_position_reaches_limit"] = True
            checks["next_position"] = self._next_position()
            checks["max_positions"] = self.max_positions
        checks["label"] = "authoritative stop check reusing runner.evaluate_stop_decision(strict_tokenizer_eos=True) plus next-position context bound"
        return reason, checks

    def _truncate_caches(self, keep_len: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        before = {"target": self.target_cache.slots(), "draft": self.draft_cache.slots()}
        removed_target_ids = list(self.target_cache.ids[keep_len:])
        removed_draft_ids = list(self.draft_cache.ids[keep_len:])
        t_removed = self.target_cache.truncate(keep_len)
        d_removed = self.draft_cache.truncate(keep_len)
        ms = (time.perf_counter() - t0) * 1000.0
        self.metrics["rollback_ms"] += ms
        removed_ids = removed_draft_ids if d_removed else removed_target_ids
        return {
            "keep_slots": int(keep_len),
            "slots_before": before,
            "slots_after": {"target": self.target_cache.slots(), "draft": self.draft_cache.slots()},
            "target_removed": int(t_removed),
            "draft_removed": int(d_removed),
            "removed_tokens": [
                {"token_id": int(t), "text": _tok_text(self.tok, int(t))} for t in removed_ids
            ],
            "removed_count": int(max(t_removed, d_removed)),
            "measured_ms": _jnum(ms),
            "label": "explicit suffix rollback from both independent caches",
        }

    def _finish(self, reason: str) -> None:
        self.completed = True
        self.stop_reason = str(reason)
        self.phase = "complete"
        self._staged_block_len = 0

    def _finalize_round(self, status: str) -> None:
        rnd = self._round
        if rnd is None:
            return
        rnd["status"] = str(status)
        rnd["completed"] = True
        rnd["completed_step"] = int(self.metrics["steps"]) + 1
        self.rounds.append(copy.deepcopy(rnd))
        if len(self.rounds) > MAX_ROUNDS_HISTORY:
            self.rounds = self.rounds[-MAX_ROUNDS_HISTORY:]
        self.metrics["rounds_completed"] += 1
        self._round = None
        self._q_policy_dists = None
        self._draft_after_logits = None
        self._p_raws = None
        self._p_policy_dists = None
        self._decision_index = 0
        self._staged_block_len = 0

    # ------------------------------------------------------------ parity check
    def _check_cache_parity(self) -> dict[str, Any]:
        if self._staged_block_len > 0:
            raise _err("staged_block", "cache parity requires committed caches without a staged draft suffix",
                       status=409, reason="staged_block")
        committed_ids = self.prompt_ids + self.output_ids
        committed_tokens = len(committed_ids)
        if committed_tokens <= 0:
            raise _err("empty_cache", "no committed prompt tokens to check", status=409, reason="empty_cache")
        t_target0 = time.perf_counter()
        try:
            with torch.no_grad():
                id_t = torch.tensor([committed_ids], dtype=torch.long)
                pos_t = torch.tensor([float(i) for i in range(committed_tokens)], dtype=torch.float32)
                kv_t = torch.ones(committed_tokens, dtype=torch.bool)
                fresh_t = self.target_model.forward(id_t, pos_t, key_visible=kv_t, logits="last")
                fresh_d = self.draft_model.forward(id_t, pos_t, key_visible=kv_t, logits="last")
        except Exception as exc:
            raise _err("parity_failed", f"fresh recompute failed: {type(exc).__name__}: {exc}",
                       status=409, reason="parity_recompute_failed") from None
        logits_t = fresh_t.logits.detach().to("cpu", torch.float32)
        if logits_t.dim() == 3:
            logits_t = logits_t[:, -1, :]
        logits_t = logits_t[0]
        logits_d = fresh_d.logits.detach().to("cpu", torch.float32)
        if logits_d.dim() == 3:
            logits_d = logits_d[:, -1, :]
        logits_d = logits_d[0]

        def logits_diff(a: torch.Tensor | None, b: torch.Tensor) -> float | None:
            if a is None:
                return None
            if tuple(a.shape) != tuple(b.shape):
                return None
            return float((a.detach().to("cpu", torch.float32) - b).abs().max().item())

        t_logit_diff = logits_diff(self._next_target_logits, logits_t)
        d_logit_diff = logits_diff(self._next_draft_logits, logits_d)

        def cache_diff(cache: _SpecCache, fresh: Any) -> float:
            max_diff = 0.0
            ok_shape = True
            for s in range(cache.L):
                fk = fresh.new_k[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2)
                fv = fresh.new_v[s][0].detach().to("cpu", torch.float32).permute(1, 0, 2)
                if tuple(fk.shape) != tuple(cache.K[s].shape) or tuple(fv.shape) != tuple(cache.V[s].shape):
                    ok_shape = False
                    max_diff = float("inf")
                    break
                if fk.numel():
                    max_diff = max(max_diff, float((cache.K[s] - fk).abs().max().item()))
                if fv.numel():
                    max_diff = max(max_diff, float((cache.V[s] - fv).abs().max().item()))
            return max_diff if ok_shape else float("inf")

        t_cache_diff = cache_diff(self.target_cache, fresh_t)
        d_cache_diff = cache_diff(self.draft_cache, fresh_d)
        ids_ok = (
            list(self.target_cache.ids) == list(committed_ids)
            and list(self.draft_cache.ids) == list(committed_ids)
        )
        tol = 1e-4
        ok = bool(
            ids_ok
            and t_logit_diff is not None and d_logit_diff is not None
            and t_logit_diff <= tol and d_logit_diff <= tol
            and t_cache_diff <= tol and d_cache_diff <= tol
        )
        ms = (time.perf_counter() - t_target0) * 1000.0
        self.metrics["parity_checks"] += 1
        self.metrics["parity_check_ms"] += ms
        if not ok:
            self.metrics["parity_failures"] += 1
        out = {
            "ok": ok,
            "tolerance": tol,
            "committed_tokens": int(committed_tokens),
            "target_logit_max_abs_diff": _jnum(t_logit_diff),
            "draft_logit_max_abs_diff": _jnum(d_logit_diff),
            "target_cache_max_abs_diff": _jnum(t_cache_diff),
            "draft_cache_max_abs_diff": _jnum(d_cache_diff),
            "token_ids_match": bool(ids_ok),
            "target_cache_slots": int(self.target_cache.slots()),
            "draft_cache_slots": int(self.draft_cache.slots()),
            "target_cache_digest": self.target_cache.digest(),
            "draft_cache_digest": self.draft_cache.digest(),
            "measured_ms": _jnum(ms),
            "at_step": int(self.metrics["steps"]),
            "label": "fresh full recompute over prompt+emitted tokens compared with incremental caches and stored next-token logits (Python/PyTorch authoritative)",
        }
        self.last_parity = copy.deepcopy(out)
        return out

    def check_parity(self) -> dict[str, Any]:
        with self.lock:
            if self.phase == "prompt":
                raise _err("empty_cache", "prefill the prompt before checking cache parity", status=409, reason="empty_cache")
            return self._check_cache_parity()

    # ----------------------------------------------------------------- steps
    def _step_prefill(self) -> dict[str, Any]:
        out, ms = self._forward("target", self.prompt_ids, logits="last")
        self._next_target_logits = out.detach().to("cpu", torch.float32).clone()
        dout, dms = self._forward("draft", self.prompt_ids, logits="last")
        self._next_draft_logits = dout.detach().to("cpu", torch.float32).clone()
        self.phase = "propose"
        return {
            "op": "prefill", "detail": {
                "prompt_tokens": len(self.prompt_ids),
                "target_forward_ms": _jnum(ms), "draft_forward_ms": _jnum(dms),
                "target_cache_slots": self.target_cache.slots(),
                "draft_cache_slots": self.draft_cache.slots(),
            },
        }

    def _step_propose(self) -> dict[str, Any]:
        if self._staged_block_len > 0 or self._round is not None:
            raise _err("internal_state", "previous round is still unfinished", status=500, reason="round_pending")
        remaining = int(self.config["max_tokens"]) - len(self.output_ids)
        if remaining <= 0:
            self._finish("length")
            return {"op": "stop_length", "detail": {"max_tokens": int(self.config["max_tokens"])}}
        next_pos = self._next_position()
        if self.max_positions is not None and next_pos >= self.max_positions:
            self._finish("context_limit")
            return {"op": "stop_context_limit", "detail": {"next_position": next_pos, "max_positions": self.max_positions}}
        block_limit = min(int(self.config["block_size"]), remaining)
        if self.max_positions is not None:
            block_limit = min(block_limit, max(1, self.max_positions - next_pos))
        # If positions remaining is zero we already stopped above; block_limit >= 1.
        self.rounds_started += 1
        rnd_index = self.rounds_started
        self.metrics["rounds_started"] = self.rounds_started
        rnd: dict[str, Any] = {
            "round_index": int(rnd_index),
            "block_limit": int(block_limit),
            "block_len": 0,
            "status": "drafting",
            "started_step": int(self.metrics["steps"]) + 1,
            "prefix_length": int(next_pos),
            "prefix_tail_ids": [],
            "prefix_tail_text": "",
            "proposals": [],
            "decisions": [],
            "bonus": None,
            "rollback": None,
            "parity": None,
            "verify": None,
            "finished": False,
        }
        self._round = rnd
        self._q_policy_dists = []
        self._draft_after_logits = []
        self._p_raws = None
        self._p_policy_dists = None
        self._decision_index = 0
        pending_tokens: list[int] = []
        proposal_records: list[dict[str, Any]] = []
        for j in range(block_limit):
            if self._next_draft_logits is None:
                raise _err("internal_state", "draft next-token logits are unavailable", status=500, reason="missing_draft_logits")
            raw = self._next_draft_logits
            prop = proposal_step(raw, self.draft_policy, self.draft_gen)
            x = int(prop["token_id"])
            q_probs = prop["probs"]
            draw = prop["draw"]
            if not draw.get("greedy"):
                self.metrics["draft_draws"] += 1
            q_rec = self._dist_public(q_probs)
            prefix_tail_ids, prefix_tail_text = self._prefix_tail(pending_tokens, 6)
            rec: dict[str, Any] = {
                "index": int(j),
                "prefix_length": int(next_pos + j),
                "prefix_tail_ids": prefix_tail_ids,
                "prefix_tail_text": prefix_tail_text,
                "draft_token_id": x,
                "draft_token_text": _tok_text(self.tok, x),
                "draft_policy_mode": str(self.draft_policy["mode"]),
                "q_prob": _jnum(float(q_probs[x].item())),
                "q_policy": {**q_rec, "label_role": "proposal distribution q used in acceptance ratio"},
                "draft_draw": copy.deepcopy(draw),
                "draft_raw_argmax_id": int(torch.argmax(raw.detach().to("cpu", torch.float32)).item()),
                "target": None,
                "decision": None,
            }
            if str(self.draft_policy["mode"]) == "greedy":
                rec["q_model_softmax"] = {
                    **self._model_top_public(raw),
                    "label_role": "derived softmax over draft logits (greedy policy only uses argmax)",
                }
            proposal_records.append(rec)
            rnd["proposals"].append(rec)
            self._q_policy_dists.append(q_probs.detach().to("cpu", torch.float32).clone())
            pending_tokens.append(x)
            # Forward the proposed token immediately so the draft cache holds
            # the whole proposed block (and next draft logits for the next slot).
            dlogits, dms = self._forward("draft", [x], logits="last")
            self._next_draft_logits = dlogits.detach().to("cpu", torch.float32).clone()
            self._draft_after_logits.append(self._next_draft_logits.clone())
            stop_early = x in self.stop_ids
            if stop_early:
                break
        rnd["block_len"] = len(pending_tokens)
        rnd["status"] = "drafted"
        self.metrics["proposed_draft_tokens"] += len(pending_tokens)
        self._staged_block_len = len(pending_tokens)
        self.phase = "verify"
        return {
            "op": "propose", "round": rnd_index, "detail": {
                "block_len": len(pending_tokens),
                "block_limit": block_limit,
                "draft_tokens": [int(x) for x in pending_tokens],
                "draft_cache_slots": self.draft_cache.slots(),
            },
        }

    def _step_verify(self) -> dict[str, Any]:
        rnd = self._round
        if rnd is None or self._q_policy_dists is None:
            raise _err("internal_state", "nothing is waiting for target verification", status=500, reason="no_round")
        draft_tokens = [int(p["draft_token_id"]) for p in rnd["proposals"]]
        k = len(draft_tokens)
        if k == 0:
            raise _err("internal_state", "empty draft block cannot be verified", status=500, reason="empty_block")
        if self._next_target_logits is None:
            raise _err("internal_state", "target next-token logits are unavailable", status=500, reason="missing_target_logits")
        t0 = time.perf_counter()
        logits_all, tms = self._forward("target", draft_tokens, logits="all")
        # logits_all[t] predicts the token after draft_tokens[t] (p_1..p_K).
        if int(logits_all.shape[0]) != k:
            raise _err("failed", "target verification returned unexpected token count", status=500, reason="logits_shape_mismatch")
        p_raws: list[torch.Tensor] = [self._next_target_logits.detach().to("cpu", torch.float32).clone()]
        for i in range(k):
            p_raws.append(logits_all[i].detach().to("cpu", torch.float32).clone())
        p_policies = [policy_probs(p_raws[i], self.target_policy) for i in range(k + 1)]
        self._p_raws = p_raws
        self._p_policy_dists = p_policies
        for i, prop in enumerate(rnd["proposals"]):
            p_policy = p_policies[i]
            p_raw = p_raws[i]
            x = int(prop["draft_token_id"])
            q_policy = self._q_policy_dists[i]
            p_prob = float(p_policy[x].item())
            q_prob = float(q_policy[x].item())
            if str(self.target_policy["mode"]) == "greedy":
                ratio = 1.0 if int(torch.argmax(p_raw)) == x else 0.0
            else:
                ratio = 0.0 if q_prob <= 0.0 else min(1.0, p_prob / q_prob)
            target_rec: dict[str, Any] = {
                "target_policy_mode": str(self.target_policy["mode"]),
                "target_argmax_id": int(torch.argmax(p_raw).item()),
                "target_argmax_text": _tok_text(self.tok, int(torch.argmax(p_raw).item())),
                "p_prob": _jnum(p_prob),
                "acceptance_ratio": _jnum(float(ratio)),
                "p_policy": {
                    **self._dist_public(p_policy),
                    "label_role": "target verification distribution p used in acceptance ratio",
                },
            }
            if str(self.target_policy["mode"]) == "greedy":
                target_rec["p_model_softmax"] = {
                    **self._model_top_public(p_raw),
                    "label_role": "derived softmax over target logits (greedy policy only uses argmax)",
                }
            prop["target"] = target_rec
        rnd["verify"] = {
            "target_forward_ms": _jnum(tms),
            "target_forward_tokens": int(k),
            "verified_prefixes": int(k + 1),
            "target_cache_slots": int(self.target_cache.slots()),
            "target_cache_staged_slots": int(max(0, self.target_cache.slots() - self._committed_tokens())),
            "measured_step_ms": _jnum((time.perf_counter() - t0) * 1000.0),
            "label_roles": "p_i for i=0..K-1 verify draft token i; p_K is the bonus distribution after a fully accepted block",
        }
        rnd["status"] = "verified"
        self._decision_index = 0
        self.phase = "decide"
        return {
            "op": "verify", "round": int(rnd["round_index"]), "detail": {
                "verified_tokens": int(k),
                "target_forward_tokens": int(k),
                "target_forward_ms": _jnum(tms),
                "target_cache_slots": int(self.target_cache.slots()),
                "staged_slots": int(max(0, self.target_cache.slots() - self._committed_tokens())),
            },
        }

    def _attach_round_parity(self, *, decision: dict[str, Any] | None = None,
                            round_rec: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not bool(self.config.get("parity_check")):
            return None
        parity = self._check_cache_parity()
        if decision is not None:
            rb = decision.get("rollback") if isinstance(decision.get("rollback"), dict) else None
            if rb is not None:
                rb["parity"] = copy.deepcopy(parity)
            decision["cache_parity"] = copy.deepcopy(parity)
        if round_rec is not None:
            round_rec["parity"] = copy.deepcopy(parity)
        return parity

    def _step_decide(self) -> dict[str, Any]:
        rnd = self._round
        if rnd is None or self._q_policy_dists is None or self._p_raws is None or self._p_policy_dists is None:
            raise _err("internal_state", "no verified draft block is awaiting a decision", status=500, reason="no_round")
        t0 = time.perf_counter()
        i = int(self._decision_index)
        k = len(rnd["proposals"])
        if i < 0 or i >= k:
            raise _err("internal_state", "decision index is outside the verified block", status=500, reason="invalid_decision_index")
        prop = rnd["proposals"][i]
        x = int(prop["draft_token_id"])
        q_policy = self._q_policy_dists[i]
        p_raw = self._p_raws[i]
        p_policy = self._p_policy_dists[i]
        force = bool(self.config.get("force_reject_at") is not None and int(self.config["force_reject_at"]) == i)
        dec = decision_step(
            p_raw, p_policy, q_policy, x, self.target_policy, self.target_gen,
            force_reject=force,
        )
        if dec.get("uniform") is not None:
            self.metrics["acceptance_draws"] += 1
        self.metrics["decided_positions"] += 1
        t_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics["decision_ms"] += t_ms
        accepted = bool(dec["accepted"])
        round_index = int(rnd["round_index"])
        decision_rec: dict[str, Any] = {
            "index": int(i),
            "round": round_index,
            "prefix_length": int(prop["prefix_length"]),
            "draft_token_id": x,
            "draft_token_text": _tok_text(self.tok, x),
            "accepted": accepted,
            "kind": None,
            "forced_reject": bool(dec["forced_reject"]),
            "accepted_before_force": bool(dec["accepted_before_force"]),
            "target_policy_mode": dec["target_policy_mode"],
            "ratio": dec["ratio"],
            "acceptance_probability": dec["ratio"],
            "uniform": dec["uniform"],
            "draft_q_prob": dec["draft_prob"],
            "target_p_prob": dec["target_prob"],
            "target_argmax_id": dec["target_argmax_id"],
            "target_argmax_text": _tok_text(self.tok, int(dec["target_argmax_id"])),
            "rule": dec["rule"],
            "emitted": None,
            "correction": None,
            "residual": None,
            "rollback": None,
            "cache_parity": None,
            "stop_reason": None,
            "stop_checks": None,
            "measured_ms": None,
        }

        def finish_decision_rec() -> None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            decision_rec["measured_ms"] = _jnum(total_ms)
            prop["decision"] = decision_rec
            rnd["decisions"].append(decision_rec)
            self.last_decision = copy.deepcopy(decision_rec)

        if accepted:
            decision_rec["kind"] = "accept_greedy" if dec["target_policy_mode"] == "greedy" else "accept_stochastic"
            self.metrics["accepted_draft_tokens"] += 1
            emitted = self._emit(x, "accepted_draft", round_index=round_index, decision_index=i)
            decision_rec["emitted"] = copy.deepcopy(emitted)
            stop_reason, stop_checks = self._evaluate_stop_after_emit(x)
            decision_rec["stop_reason"] = stop_reason
            decision_rec["stop_checks"] = copy.deepcopy(stop_checks)
            if stop_reason is not None:
                # Keep only committed output tokens (including the accepted EOS);
                # discard any staged suffix tokens beyond this decision.
                keep_len = self._committed_tokens()
                rb = self._truncate_caches(keep_len)
                self._staged_block_len = 0
                if self._p_raws is not None and i + 1 < len(self._p_raws):
                    self._next_target_logits = self._p_raws[i + 1].detach().to("cpu", torch.float32).clone()
                if self._draft_after_logits is not None and i < len(self._draft_after_logits):
                    self._next_draft_logits = self._draft_after_logits[i].detach().to("cpu", torch.float32).clone()
                decision_rec["rollback"] = copy.deepcopy(rb)
                if rb["removed_count"] > 0:
                    self.metrics["rollback_count"] += 1
                    self.metrics["rollback_tokens_discarded"] += int(rb["removed_count"])
                    rnd["rollback"] = copy.deepcopy(rb)
                self._finish(stop_reason)
                rnd["status"] = "stopped_" + str(stop_reason)
                self._attach_round_parity(decision=decision_rec, round_rec=rnd)
                rnd["finished"] = True
                finish_decision_rec()
                self._finalize_round("stopped_" + str(stop_reason))
            else:
                self._decision_index = i + 1
                if self._decision_index >= k:
                    rnd["status"] = "ready_for_bonus"
                    self.phase = "bonus"
                else:
                    rnd["status"] = "deciding"
                    # remain at a decision boundary: paused until the next Step
                self._staged_block_len = max(0, self.target_cache.slots() - self._committed_tokens())
                finish_decision_rec()
            return {
                "op": "decide_accept" + ("_greedy" if dec["target_policy_mode"] == "greedy" else ""),
                "round": round_index,
                "detail": {
                    "decision_index": i,
                    "accepted": True, "emitted_token_id": x,
                    "next_phase": self.phase, "stop_reason": self.stop_reason,
                    "ratio": _jnum(dec["ratio"]), "uniform": _jnum(dec["uniform"]),
                },
            }

        # Rejection: build residual correction from p and q.
        self.metrics["rejected_positions"] += 1
        res = dec["residual"]
        correction_id = int(dec["correction_id"])
        residual_norm = dec["_residual_norm"]
        residual_public = {
            "source": res["source"],
            "fallback": bool(res["fallback"]),
            "positive_mass": res["positive_mass"],
            "formula": res["formula"],
            "chosen_id": correction_id,
            "chosen_text": _tok_text(self.tok, correction_id),
            "draw": copy.deepcopy(res["draw"]),
            "distribution": {
                **self._dist_public(residual_norm),
                "label_role": "normalized positive residual distribution for the correction token",
            },
        }
        if not res["draw"].get("greedy"):
            self.metrics["residual_draws"] += 1
        decision_rec["kind"] = "reject_forced" if dec["forced_reject"] else (
            "reject_greedy_target" if dec["target_policy_mode"] == "greedy" else "reject_residual"
        )
        decision_rec["residual"] = copy.deepcopy(residual_public)
        # Truncate both caches back to the accepted prefix (draft tokens 0..i-1).
        keep_prefix_len = len(self.prompt_ids) + len(self.output_ids)  # output before correction + accepted i currently? output already includes i accepted from earlier decisions; currently output length = out_before + i. So keep_prefix_len == L_before + i.
        rb = self._truncate_caches(keep_prefix_len)
        if rb["removed_count"] > 0:
            self.metrics["rollback_count"] += 1
            self.metrics["rollback_tokens_discarded"] += int(rb["removed_count"])
        decision_rec["rollback"] = copy.deepcopy(rb)
        rnd["rollback"] = copy.deepcopy(rb)
        # Emit correction token and append it to both caches through real forwards.
        emitted = self._emit(correction_id, "greedy_correction" if dec["target_policy_mode"] == "greedy" else "residual_correction",
                             round_index=round_index, decision_index=i)
        decision_rec["emitted"] = copy.deepcopy(emitted)
        decision_rec["correction"] = {
            "token_id": correction_id, "text": _tok_text(self.tok, correction_id),
            "source": "greedy_target" if dec["target_policy_mode"] == "greedy" else "positive_residual_sampling",
        }
        self.metrics["correction_tokens"] += 1
        append_t0 = time.perf_counter()
        try:
            t_logits, t_ms = self._forward("target", [correction_id], logits="last")
            d_logits, d_ms = self._forward("draft", [correction_id], logits="last")
        except SpeculateError:
            self._staged_block_len = max(0, max(self.target_cache.slots(), self.draft_cache.slots()) - keep_prefix_len)
            raise
        append_ms = (time.perf_counter() - append_t0) * 1000.0
        self.metrics["append_ms"] += append_ms
        self._next_target_logits = t_logits.detach().to("cpu", torch.float32).clone()
        self._next_draft_logits = d_logits.detach().to("cpu", torch.float32).clone()
        decision_rec["correction"]["append_ms"] = _jnum(append_ms)
        decision_rec["correction"]["target_append_ms"] = _jnum(t_ms)
        decision_rec["correction"]["draft_append_ms"] = _jnum(d_ms)
        stop_reason, stop_checks = self._evaluate_stop_after_emit(correction_id)
        decision_rec["stop_reason"] = stop_reason
        decision_rec["stop_checks"] = copy.deepcopy(stop_checks)
        self._staged_block_len = 0
        if stop_reason is not None:
            self._finish(stop_reason)
            rnd["status"] = "stopped_" + str(stop_reason)
        else:
            rnd["status"] = "rejected"
            self.phase = "propose"
        self._attach_round_parity(decision=decision_rec, round_rec=rnd)
        rnd["finished"] = True
        finish_decision_rec()
        self._finalize_round(rnd["status"])
        return {
            "op": "decide_reject", "round": round_index, "detail": {
                "decision_index": i,
                "accepted": False, "forced": bool(dec["forced_reject"]),
                "draft_token_id": x, "correction_token_id": correction_id,
                "correction_source": residual_public["source"],
                "rollback_tokens": int(rb["removed_count"]),
                "stop_reason": stop_reason,
                "next_phase": self.phase,
            },
        }

    def _step_bonus(self) -> dict[str, Any]:
        rnd = self._round
        if rnd is None or self._p_raws is None or self._p_policy_dists is None:
            raise _err("internal_state", "no fully accepted block is waiting for its bonus token", status=500, reason="no_round")
        k = len(rnd["proposals"])
        bonus_raw = self._p_raws[k]
        bonus_probs = self._p_policy_dists[k]
        t0 = time.perf_counter()
        b = bonus_step(bonus_raw, self.target_policy, self.target_gen)
        bonus_id = int(b["token_id"])
        draw = b["draw"]
        if not draw.get("greedy"):
            self.metrics["bonus_draws"] += 1
        round_index = int(rnd["round_index"])
        emitted = self._emit(bonus_id, "bonus", round_index=round_index, decision_index=k)
        bonus_rec: dict[str, Any] = {
            "token_id": bonus_id,
            "text": _tok_text(self.tok, bonus_id),
            "source": "bonus",
            "policy_mode": str(self.target_policy["mode"]),
            "prob": _jnum(float(bonus_probs[bonus_id].item())),
            "distribution": {
                **self._dist_public(bonus_probs),
                "label_role": "target distribution p_K after the fully accepted draft block (bonus token source)",
            },
            "draw": copy.deepcopy(draw),
            "emitted": copy.deepcopy(emitted),
            "append_ms": None,
            "stop_reason": None,
            "stop_checks": None,
            "cache_parity": None,
            "measured_ms": None,
        }
        self.metrics["bonus_tokens"] += 1
        append_t0 = time.perf_counter()
        t_logits, t_ms = self._forward("target", [bonus_id], logits="last")
        d_logits, d_ms = self._forward("draft", [bonus_id], logits="last")
        append_ms = (time.perf_counter() - append_t0) * 1000.0
        self.metrics["append_ms"] += append_ms
        self._next_target_logits = t_logits.detach().to("cpu", torch.float32).clone()
        self._next_draft_logits = d_logits.detach().to("cpu", torch.float32).clone()
        bonus_rec["append_ms"] = _jnum(append_ms)
        bonus_rec["target_append_ms"] = _jnum(t_ms)
        bonus_rec["draft_append_ms"] = _jnum(d_ms)
        stop_reason, stop_checks = self._evaluate_stop_after_emit(bonus_id)
        bonus_rec["stop_reason"] = stop_reason
        bonus_rec["stop_checks"] = copy.deepcopy(stop_checks)
        rnd["bonus"] = bonus_rec
        self._staged_block_len = 0
        if stop_reason is not None:
            self._finish(stop_reason)
            rnd["status"] = "stopped_" + str(stop_reason)
        else:
            rnd["status"] = "accepted_full"
            self.phase = "propose"
        parity = self._attach_round_parity(round_rec=rnd)
        if parity is not None:
            bonus_rec["cache_parity"] = copy.deepcopy(parity)
        bonus_rec["measured_ms"] = _jnum((time.perf_counter() - t0) * 1000.0)
        rnd["finished"] = True
        self._finalize_round(rnd["status"])
        return {
            "op": "bonus", "round": round_index, "detail": {
                "bonus_token_id": bonus_id, "draw": copy.deepcopy(draw),
                "stop_reason": stop_reason, "next_phase": self.phase,
            },
        }

    def step(self, *, cancel_event: Any = None) -> dict[str, Any]:
        with self.lock:
            if self.completed:
                return {"no_op": True, "state": self.public_state()}
            if cancel_event is not None and cancel_event.is_set():
                self.cancel_requested = True
                return {"cancelled": True, "no_op": True, "state": self.public_state()}
            phase = self.phase
            t0 = time.perf_counter()
            if phase == "prompt":
                res = self._step_prefill()
            elif phase == "propose":
                res = self._step_propose()
            elif phase == "verify":
                res = self._step_verify()
            elif phase == "decide":
                res = self._step_decide()
            elif phase == "bonus":
                res = self._step_bonus()
            else:
                raise _err("internal_state", f"engine is in unknown phase {phase!r}", status=500, reason="invalid_phase")
            wall_ms = (time.perf_counter() - t0) * 1000.0
            res.setdefault("detail", {})
            res["detail"]["wall_ms"] = _jnum(wall_ms)
            self._record_step(phase, res.get("op", phase), wall_ms, round_index=res.get("round"), detail=res.get("detail"))
            return {"no_op": False, **res, "state": self.public_state()}

    # -------------------------------------------------------------- public state
    def _derived_metrics(self) -> dict[str, Any]:
        m = self.metrics
        proposed = int(m["proposed_draft_tokens"])
        accepted = int(m["accepted_draft_tokens"])
        decided = int(m["decided_positions"])
        accepted_rate = (float(accepted) / float(proposed)) if proposed > 0 else None
        decision_rate = (float(accepted) / float(decided)) if decided > 0 else None
        target_draws = int(m["acceptance_draws"]) + int(m["residual_draws"]) + int(m["bonus_draws"])
        return {
            "steps": int(m["steps"]),
            "rounds_started": int(m["rounds_started"]),
            "rounds_completed": int(m["rounds_completed"]),
            "proposed_draft_tokens": proposed,
            "accepted_draft_tokens": accepted,
            "rejected_positions": int(m["rejected_positions"]),
            "decided_positions": decided,
            "bonus_tokens": int(m["bonus_tokens"]),
            "correction_tokens": int(m["correction_tokens"]),
            "emitted_tokens": int(m["emitted_tokens"]),
            "rollback_count": int(m["rollback_count"]),
            "rollback_tokens_discarded": int(m["rollback_tokens_discarded"]),
            "acceptance_rate": _jnum(accepted_rate),
            "acceptance_rate_definition": "accepted_draft_tokens / proposed_draft_tokens (accepted tokens before the first rejection count as accepted)",
            "decision_acceptance_rate": _jnum(decision_rate),
            "decision_acceptance_rate_definition": "accepted_draft_tokens / decided_positions evaluated",
            "draft_draws": int(m["draft_draws"]),
            "target_draws": target_draws,
            "acceptance_draws": int(m["acceptance_draws"]),
            "residual_draws": int(m["residual_draws"]),
            "bonus_draws": int(m["bonus_draws"]),
            "target_forward_calls": int(m["target_forward_calls"]),
            "target_forward_tokens": int(m["target_forward_tokens"]),
            "draft_forward_calls": int(m["draft_forward_calls"]),
            "draft_forward_tokens": int(m["draft_forward_tokens"]),
            "target_forward_ms": _jnum(float(m["target_forward_ms"])),
            "draft_forward_ms": _jnum(float(m["draft_forward_ms"])),
            "decision_ms": _jnum(float(m["decision_ms"])),
            "rollback_ms": _jnum(float(m["rollback_ms"])),
            "append_ms": _jnum(float(m["append_ms"])),
            "parity_check_ms": _jnum(float(m["parity_check_ms"])),
            "parity_checks": int(m["parity_checks"]),
            "parity_failures": int(m["parity_failures"]),
            "total_step_ms": _jnum(float(m["total_step_ms"])),
            "total_forward_ms": _jnum(float(m["target_forward_ms"]) + float(m["draft_forward_ms"])),
            "token_source_counts": copy.deepcopy(m["token_source_counts"]),
            "measured": True,
            "label": "measured wall-clock ms around Python/PyTorch calls; derived rates and rollback totals from authoritative events",
        }

    def public_state(self) -> dict[str, Any]:
        with self.lock:
            committed = self._committed_tokens()
            next_phase_desc = {
                "prompt": "prefill prompt caches for target and draft",
                "propose": "propose a bounded draft block from the draft model",
                "verify": "verify the draft block with one target forward pass",
                "decide": f"decide draft position {self._decision_index} (accept or correct + rollback)",
                "bonus": "sample/choose the bonus token after full block acceptance",
                "complete": "run complete (reset or start a new engine to continue)",
            }.get(self.phase, self.phase)
            m = self._derived_metrics()
            state = {
                "engine_id": self.engine_id,
                "phase": self.phase,
                "next_step_description": next_phase_desc,
                "at_decision": bool(self.phase == "decide"),
                "paused": True,
                "completed": bool(self.completed),
                "stop_reason": self.stop_reason,
                "config": copy.deepcopy(self.config),
                "prompt": {
                    "source": self.prompt_source,
                    "text": self.prompt_text,
                    "ids": list(self.prompt_ids),
                    "count": len(self.prompt_ids),
                    "prefix_id": _sha256_json({"ids": self.prompt_ids})[:26],
                },
                "output": {
                    "token_ids": list(self.output_ids),
                    "tokens": copy.deepcopy(self.output_records),
                    "count": len(self.output_ids),
                    "text": self._decoded_output(),
                    "decoded_text": self._decoded_output(),
                },
                "next_position": self._next_position(),
                "max_positions": self.max_positions,
                "stop_ids": sorted(int(x) for x in self.stop_ids),
                "binding": copy.deepcopy(self.binding),
                "metrics": m,
                "streams": {
                    "draft": {
                        "seed": int(self.draft_policy["seed"]),
                        "digest": rng_digest(self.draft_gen),
                        "draws": int(self.metrics["draft_draws"]),
                        "policy": copy.deepcopy(self.draft_policy),
                    },
                    "target": {
                        "seed": int(self.target_policy["seed"]),
                        "digest": rng_digest(self.target_gen),
                        "draws": int(self.metrics["acceptance_draws"]) + int(self.metrics["residual_draws"]) + int(self.metrics["bonus_draws"]),
                        "policy": copy.deepcopy(self.target_policy),
                    },
                    "independent": True,
                    "distinct_seeds": bool(int(self.draft_policy["seed"]) != int(self.target_policy["seed"])),
                    "label": "two separate torch.Generator objects with independent states; draft stream is used only for draft proposals, target stream only for acceptance/residual/bonus draws",
                },
                "cache": {
                    "target": self.target_cache.summary(committed),
                    "draft": self.draft_cache.summary(committed),
                    "independent": True,
                    "committed_tokens": int(committed),
                    "staged_block_len": int(self._staged_block_len),
                    "staged_slots_target": int(max(0, self.target_cache.slots() - committed)),
                    "staged_slots_draft": int(max(0, self.draft_cache.slots() - committed)),
                    "label": "target and draft caches are separate objects; staged slots are verified/proposed draft tokens not yet committed and are discarded on rejection",
                },
                "current_round": copy.deepcopy(self._round) if self._round is not None else None,
                "rounds": copy.deepcopy(self.rounds),
                "last_decision": copy.deepcopy(self.last_decision),
                "last_parity": copy.deepcopy(self.last_parity),
                "history": copy.deepcopy(self.step_history[-MAX_STEPS_HISTORY:]),
                "cancellation": {
                    "requested": bool(self.cancel_requested),
                    "last_run": copy.deepcopy(self.last_run),
                },
            }
            return state


# ------------------------------------------------------------------ manager
class SpeculateManager:
    """Workspace-scoped speculative state bound to one live model revision."""

    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self._run_lock = threading.RLock()
        self.bind_runtime: Any = None
        self.model_revision: int | None = None
        self.model_id: str | None = None
        self.model_version: int | None = None
        self.target_fp: str | None = None
        self.tok_fp: str | None = None
        self.config_digest: str | None = None
        self.target_estimate_bytes: int = 0
        self.draft_model_id: str | None = None
        self.draft_model: Any = None
        self.draft_tok: Any = None
        self.draft_info: dict[str, Any] | None = None
        self.draft_fp: str | None = None
        self.draft_source: str | None = None
        self.draft_estimate_bytes: int | None = None
        self.draft_live_bytes: int | None = None
        self.draft_loaded_at: float | None = None
        self.engine: SpeculationEngine | None = None
        self.last_discarded: dict[str, Any] | None = None
        self.running = False
        self.run_event: threading.Event | None = None

    # -------------------------------------------------------------- binding
    def _target_signature(self, ws: Any) -> dict[str, Any] | None:
        rt = getattr(ws, "runtime", None)
        if rt is None or getattr(rt, "model_state", "unloaded") != "loaded":
            return None
        model = getattr(rt, "model", None)
        tok = getattr(rt, "tok", None)
        if model is None or tok is None:
            return None
        try:
            fp = ADAPTMOD._fingerprint_w(model.W)
            cfg_digest = ADAPTMOD._config_digest(model)
            tok_fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        except Exception:
            return None
        return {
            "runtime": rt,
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "model_id": getattr(rt, "model_id", None),
            "model_version": int(getattr(model, "version", 0) or 0),
            "target_fp": fp,
            "tok_fp": tok_fp,
            "config_digest": cfg_digest,
            "target_estimate_bytes": _model_estimate_bytes(model, getattr(rt, "model_info", None)),
        }

    def _release_draft(self) -> None:
        self.draft_model_id = None
        self.draft_model = None
        self.draft_tok = None
        self.draft_info = None
        self.draft_fp = None
        self.draft_source = None
        self.draft_estimate_bytes = None
        self.draft_live_bytes = None
        self.draft_loaded_at = None

    def bind(self, ws: Any) -> bool:
        """Refresh model fingerprint binding; release stale engine/draft on change."""
        with self.lock:
            sig = self._target_signature(ws)
            if sig is None:
                changed = any(x is not None for x in (
                    self.engine, self.draft_model_id, self.bind_runtime, self.model_revision,
                ))
                if changed:
                    self.last_discarded = {
                        "reason": "model_unloaded",
                        "at": time.time(),
                        "engine_discarded": self.engine is not None,
                        "draft_unloaded": self.draft_model is not None,
                        "previous_model_revision": self.model_revision,
                        "previous_model_id": self.model_id,
                    }
                self.engine = None
                self._release_draft()
                self.bind_runtime = None
                self.model_revision = None
                self.model_id = None
                self.model_version = None
                self.target_fp = None
                self.tok_fp = None
                self.config_digest = None
                self.target_estimate_bytes = 0
                return False
            same = (
                self.bind_runtime is sig["runtime"]
                and self.model_revision == sig["model_revision"]
                and self.model_id == sig["model_id"]
                and self.model_version == sig["model_version"]
                and self.target_fp == sig["target_fp"]
                and self.tok_fp == sig["tok_fp"]
                and self.config_digest == sig["config_digest"]
            )
            if not same:
                if self.engine is not None or self.draft_model_id is not None:
                    self.last_discarded = {
                        "reason": "target_revision_or_weights_changed",
                        "at": time.time(),
                        "engine_discarded": self.engine is not None,
                        "draft_unloaded": self.draft_model is not None,
                        "previous_model_revision": self.model_revision,
                        "previous_model_id": self.model_id,
                        "previous_model_version": self.model_version,
                        "current_model_revision": sig["model_revision"],
                        "current_model_id": sig["model_id"],
                        "current_model_version": sig["model_version"],
                        "note": "speculative engine and draft model were released; results are bound to the current revision",
                    }
                self.engine = None
                self._release_draft()
                self.bind_runtime = sig["runtime"]
                self.model_revision = sig["model_revision"]
                self.model_id = sig["model_id"]
                self.model_version = sig["model_version"]
                self.target_fp = sig["target_fp"]
                self.tok_fp = sig["tok_fp"]
                self.config_digest = sig["config_digest"]
                self.target_estimate_bytes = int(sig["target_estimate_bytes"])
            else:
                self.target_estimate_bytes = int(sig["target_estimate_bytes"])
            return True

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            ev = self.run_event
            if ev is not None:
                ev.set()
            self.engine = None
            self._release_draft()
            self.bind_runtime = None
            self.model_revision = None
            self.last_discarded = {
                "reason": str(reason), "at": time.time(),
                "engine_discarded": True, "draft_unloaded": True,
                "note": "workspace runtime released volatile speculative caches, engine and draft model",
            }

    def _require_loaded(self, ws: Any) -> tuple[Any, Any]:
        rt = getattr(ws, "runtime", None)
        if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" or getattr(rt, "model", None) is None:
            raise _err("model_unloaded", "load a compatible local model first", status=409, reason="model_unloaded")
        return rt.model, rt.tok

    # ------------------------------------------------------------- draft load
    def _clone_active_model(self, model: Any, tok: Any) -> Any:
        path = getattr(model, "path", None)
        if path is None or not (Path(path) / "config.json").is_file():
            raise _err("draft_load_failed", "active target has no local checkpoint directory to clone",
                       status=409, reason="clone_active_failed")
        try:
            cfg_eff = copy.deepcopy(getattr(model, "cfg", {}) or json.loads((Path(path) / "config.json").read_text()))
            cls, _kind = EVALMOD._model_class_for_config(cfg_eff)
            sd = {str(k): v.detach().to("cpu").clone() for k, v in (model.W or {}).items()}
            info = {
                "id": getattr(model, "model_id", None),
                "adapter_id": getattr(model, "adapter_id", None),
                "family": getattr(model, "family", None),
                "fingerprint": getattr(model, "model_fingerprint", None),
                "config": copy.deepcopy(cfg_eff),
            }
            clone = cls(Path(path), state_dict=sd, model_info=info)
            try:
                clone.knobs = copy.deepcopy(getattr(model, "knobs", {}) or clone.knobs)
                clone.norm_eps_overrides = copy.deepcopy(getattr(model, "norm_eps_overrides", {}) or {})
            except Exception:
                pass
            return clone
        except SpeculateError:
            raise
        except Exception as exc:
            raise _err("draft_load_failed", f"could not clone active target as draft: {type(exc).__name__}: {exc}",
                       status=409, reason="clone_active_failed") from None

    def _candidate_entry(self, catalog: Sequence[Mapping[str, Any]], model_id: str) -> dict[str, Any] | None:
        for entry in catalog:
            if str(entry.get("id")) == str(model_id):
                return dict(entry)
        return None

    def ensure_draft(
        self,
        ws: Any,
        *,
        model_id: Any,
        catalog: Sequence[Mapping[str, Any]],
        loader: Callable[[str], tuple[Any, Any, dict[str, Any]]],
        target_tok: Any,
    ) -> dict[str, Any]:
        if not isinstance(model_id, str) or not model_id or len(model_id) > 128 or "/" in model_id or "\\" in model_id or ".." in model_id:
            raise _err("invalid_request", "draft_model_id must be a catalog model id",
                       reason="invalid_model_id", field="draft_model_id")
        if self.draft_model_id == model_id and self.draft_model is not None and self.draft_tok is not None:
            return self.draft_info or {}
        target_model, _tok = self._require_loaded(ws)
        entry = self._candidate_entry(catalog, model_id)
        if entry is None:
            raise _err("not_found", f"draft model {model_id!r} is not in this workspace's local catalog",
                       status=404, reason="unknown_model", model_id=model_id)
        compat = _entry_compat(entry, self._target_summary(ws), target_tok)
        is_active = bool(model_id == str(self.model_id))
        if is_active:
            compat = {**compat, "compatible": True, "reasons": [],
                      "label": "active target selected as draft: clones current live target weights into an independent model/cache/RNG"}
        if not compat.get("compatible"):
            raise _err("incompatible_draft", f"draft model {model_id!r} is not compatible with the active target",
                       status=409, reason=str((compat.get("reasons") or [{"code": "incompatible_draft"}])[0].get("code")),
                       model_id=model_id, compatibility=compat)
        limit = resident_limit_bytes()
        target_est = int(self.target_estimate_bytes or _model_estimate_bytes(target_model, getattr(ws.runtime, "model_info", None)))
        draft_est = _entry_estimate_bytes(entry) if not is_active else target_est
        if draft_est <= 0:
            draft_est = int(_model_size(target_model)["float32_bytes"]) if is_active else 0
        projected = target_est + draft_est
        if projected > limit:
            raise _err(
                "memory_limit",
                f"loading draft {model_id!r} would require estimated {projected} bytes (target {target_est} + draft {draft_est}), exceeding the workspace speculative limit {limit} bytes",
                status=409, reason="memory_limit", target_estimated_bytes=int(target_est),
                draft_estimated_bytes=int(draft_est), total_estimated_bytes=int(projected),
                limit_bytes=int(limit), limit_env="LAB_SPEC_MAX_TOTAL_BYTES",
                note="no draft model was loaded; lower the model sizes or raise the limit explicitly",
            )
        # Release the previous draft before allocating the new one to respect the
        # memory intent of the limit.
        if self.draft_model is not None and self.draft_model_id != model_id:
            self._release_draft()
        t0 = time.perf_counter()
        if is_active:
            draft_model = self._clone_active_model(target_model, target_tok)
            draft_tok = target_tok
            draft_info = copy.deepcopy(getattr(ws.runtime, "model_info", {}) or {})
            draft_source = "active_target_clone"
        else:
            try:
                draft_model, draft_tok, draft_info = loader(model_id)
            except SpeculateError:
                raise
            except Exception as exc:
                status = int(getattr(exc, "status", 409) or 409)
                details = getattr(exc, "details", None)
                reason = None
                if isinstance(details, Mapping) and details.get("reason") is not None:
                    reason = str(details.get("reason"))
                elif getattr(exc, "code", None) is not None:
                    reason = str(getattr(exc, "code"))
                raise _err(
                    "draft_load_failed",
                    f"could not load draft model {model_id!r}: {type(exc).__name__}: {getattr(exc, 'message', None) or exc}",
                    status=status, reason=reason or "draft_load_failed", model_id=model_id,
                ) from None
            draft_source = str((draft_info or {}).get("source") or "local_catalog")
        try:
            pair = _check_pair_compat(target_model, target_tok, draft_model, draft_tok)
            if not pair["compatible"]:
                first = (pair.get("reasons") or [{"code": "incompatible_draft", "message": "incompatible draft"}])[0]
                raise _err("incompatible_draft",
                           f"loaded draft {model_id!r} is not compatible with the active target: {first.get('message')}",
                           status=409, reason=str(first.get("code") or "incompatible_draft"),
                           model_id=model_id, compatibility=pair)
            actual_live = _live_tensor_bytes(draft_model)
            actual_est = target_est + max(int(draft_est), int(_model_estimate_bytes(draft_model, draft_info)))
            if actual_est > limit:
                raise _err(
                    "memory_limit",
                    f"loaded draft estimate {actual_est} bytes exceeds the speculative limit {limit}",
                    status=409, reason="memory_limit", target_estimated_bytes=int(target_est),
                    draft_estimated_bytes=int(max(int(draft_est), int(_model_estimate_bytes(draft_model, draft_info)))),
                    total_estimated_bytes=int(actual_est), limit_bytes=int(limit),
                    limit_env="LAB_SPEC_MAX_TOTAL_BYTES",
                )
            self.draft_model_id = str(model_id)
            self.draft_model = draft_model
            self.draft_tok = draft_tok
            self.draft_info = copy.deepcopy(dict(draft_info or {}))
            self.draft_fp = ADAPTMOD._fingerprint_w(draft_model.W)
            self.draft_source = draft_source
            self.draft_estimate_bytes = int(max(int(draft_est), int(_model_estimate_bytes(draft_model, draft_info))))
            self.draft_live_bytes = int(actual_live)
            self.draft_loaded_at = time.time()
        except Exception:
            # avoid retaining a partially checked draft
            if self.draft_model_id != model_id:
                draft_model = None
                draft_tok = None
            raise
        return {
            "model_id": self.draft_model_id,
            "source": self.draft_source,
            "load_ms": _jnum((time.perf_counter() - t0) * 1000.0),
            "estimate_bytes": int(self.draft_estimate_bytes),
            "live_tensor_bytes": int(self.draft_live_bytes),
        }

    def _target_summary(self, ws: Any) -> dict[str, Any]:
        model, tok = self._require_loaded(ws)
        rt = ws.runtime
        info = getattr(rt, "model_info", {}) or {}
        size = _model_size(model)
        return {
            "model_id": getattr(rt, "model_id", None),
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "model_version": int(getattr(model, "version", 0) or 0),
            "family": getattr(model, "family", None),
            "model_class": type(model).__name__,
            "layers": int(size["layers"]),
            "hidden_size": int(size["hidden_size"]),
            "vocab_size": int(size["vocab_size"]),
            "params": int(size["params"]),
            "tokenizer_fingerprint": self.tok_fp or BATCHMOD._active_tokenizer_fingerprint(tok)[0],
            "tokenizer": {
                "sha256": ((info.get("tokenizer") or {}).get("sha256") if isinstance(info.get("tokenizer"), Mapping) else None),
                "size": int(getattr(tok, "size", 0) or 0),
                "eos_id": int(getattr(tok, "eos_id", -1) if getattr(tok, "eos_id", None) is not None else -1),
                "special": copy.deepcopy(getattr(tok, "special", {}) or {}),
                "template_kind": getattr(tok, "template_kind", None),
            },
            "weights_fingerprint": self.target_fp,
            "estimated_allocation_bytes": int(self.target_estimate_bytes or _model_estimate_bytes(model, info)),
            "live_tensor_bytes": int(_live_tensor_bytes(model)),
            "context_limit": _model_context_limit(model),
            "source": str(info.get("source") or "local_catalog") if isinstance(info, Mapping) else "local_catalog",
        }

    def _annotate_catalog(self, ws: Any, catalog: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        model, tok = self._require_loaded(ws)
        target_summary = self._target_summary(ws)
        limit = resident_limit_bytes()
        target_est = int(target_summary["estimated_allocation_bytes"])
        out: list[dict[str, Any]] = []
        seen: set[str] = set()

        def one(entry: Mapping[str, Any], *, active_missing: bool = False) -> dict[str, Any]:
            mid = str(entry.get("id"))
            active = bool(mid == str(target_summary["model_id"]))
            compat = _entry_compat(entry, target_summary, tok)
            if active:
                compat = {**compat, "compatible": True, "reasons": [],
                          "label": "active target selected as draft: clones the live target weights into an independent model/cache/RNG"}
            est = int(_entry_estimate_bytes(entry)) if not active else target_est
            return {
                "id": mid,
                "name": str(entry.get("name") or mid),
                "source": str(entry.get("source") or ("active_model" if active else "local_catalog")),
                "is_active_target": active,
                "will_clone_active": active,
                "compatible": bool(compat.get("compatible")),
                "reasons": copy.deepcopy(compat.get("reasons") or []),
                "vocab_match": compat.get("vocab_match"),
                "tokenizer_match": compat.get("tokenizer_match"),
                "eos_match": compat.get("eos_match"),
                "vocab_size": (entry.get("config") or {}).get("vocab_size") if isinstance(entry.get("config"), Mapping) else None,
                "family": entry.get("family"),
                "model_class": compat.get("model_class"),
                "params": int((entry.get("weights") or {}).get("params") or (entry.get("estimate") or {}).get("params") or 0),
                "estimated_allocation_bytes": est,
                "projected_total_estimated_bytes": int(target_est + est),
                "would_exceed_memory_limit": bool(target_est + est > limit),
                "selected": bool(mid == self.draft_model_id),
                "loaded": bool(mid == self.draft_model_id and self.draft_model is not None),
                "label": (
                    "clones current live target weights including workspace edits; still an independent draft cache and RNG"
                    if active else "loaded from the workspace catalog (registry, built model, adaptation copy or ticket-51 export)"
                ),
            }

        for entry in catalog:
            if not isinstance(entry, Mapping) or entry.get("id") is None:
                continue
            mid = str(entry.get("id"))
            if mid in seen:
                continue
            seen.add(mid)
            out.append(one(entry))
        if str(target_summary["model_id"]) not in seen and target_summary["model_id"] is not None:
            out.insert(0, one({
                "id": target_summary["model_id"], "name": target_summary["model_id"],
                "source": "active_model", "compatible": True, "config": {"vocab_size": target_summary["vocab_size"]},
                "tokenizer": {"sha256": target_summary["tokenizer"].get("sha256"), "eos_id": target_summary["tokenizer"].get("eos_id")},
                "weights": {"params": target_summary["params"]},
                "estimate": {"estimated_allocation_bytes": target_summary["estimated_allocation_bytes"]},
            }, active_missing=True))
        out.sort(key=lambda e: (not e["is_active_target"], not e["compatible"], e["name"]))
        return out

    def _memory_summary(self, ws: Any) -> dict[str, Any]:
        limit = resident_limit_bytes()
        target_est = int(self.target_estimate_bytes)
        draft_est = int(self.draft_estimate_bytes) if self.draft_model_id else None
        total = target_est + (draft_est or 0)
        return {
            "limit_bytes": int(limit),
            "limit_mib": _jnum(limit / MIB),
            "limit_env": "LAB_SPEC_MAX_TOTAL_BYTES",
            "target_estimated_bytes": target_est,
            "draft_estimated_bytes": draft_est,
            "total_estimated_bytes": int(total),
            "within_limit": bool(total <= limit),
            "draft_live_tensor_bytes": int(self.draft_live_bytes) if self.draft_live_bytes is not None else None,
            "precision": "estimated_allocation_bytes derived from inspect-before-load metadata (weight storage + fp32 compute estimate); not physical RSS",
            "label": "memory limit is checked before loading a draft; active target memory is not freed or modified",
        }

    # --------------------------------------------------------------- actions
    def _require_engine(self) -> SpeculationEngine:
        if self.engine is None:
            raise _err("no_engine", "start a speculative decoding engine first", status=409, reason="no_engine")
        return self.engine

    def start(self, ws: Any, body: Mapping[str, Any], *, catalog: Sequence[Mapping[str, Any]],
              loader: Callable[[str], tuple[Any, Any, dict[str, Any]]]) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                if self.running:
                    raise _err("busy", "a speculative run is already in progress in this workspace", status=409, reason="speculation_busy")
                self.bind(ws)
                model, tok = self._require_loaded(ws)
                if not isinstance(body, Mapping):
                    raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
                config = parse_config(body, tok, int(getattr(model, "V", 0) or 0))
                prompt = parse_prompt(body, tok, int(getattr(model, "V", 0) or 0))
                target_limit = _model_context_limit(model)
                if target_limit is not None and len(prompt["ids"]) >= target_limit:
                    raise _err(
                        "context_limit_exceeded",
                        f"prompt has {len(prompt['ids'])} token(s) but the target context limit is {target_limit}; at least one position is needed for a generated token",
                        status=409, reason="prompt_exceeds_context", prompt_tokens=len(prompt["ids"]),
                        max_positions=target_limit,
                    )
                draft_id = body.get("draft_model_id")
                if draft_id is None or not isinstance(draft_id, str) or not draft_id.strip():
                    raise _err("invalid_request", "draft_model_id is required", reason="missing_field", field="draft_model_id")
                draft_id = draft_id.strip()
                draft_meta = self.ensure_draft(ws, model_id=draft_id, catalog=catalog, loader=loader, target_tok=tok)
                pair = _check_pair_compat(model, tok, self.draft_model, self.draft_tok)
                if not pair["compatible"]:
                    raise _err("incompatible_draft", "draft/target pair failed loaded compatibility check",
                               status=409, reason="incompatible_draft", compatibility=pair)
                binding = {
                    "workspace_id": getattr(ws, "id", None),
                    "model_revision": int(ws.runtime.model_revision),
                    "model_id": getattr(ws.runtime, "model_id", None),
                    "model_version": int(getattr(model, "version", 0) or 0),
                    "target_weights_fingerprint": self.target_fp,
                    "draft_model_id": draft_id,
                    "draft_weights_fingerprint": self.draft_fp,
                    "draft_source": self.draft_source,
                    "tokenizer_fingerprint": self.tok_fp,
                    "config_digest": self.config_digest,
                    "compatibility": pair,
                }
                engine = SpeculationEngine(
                    model, tok, self.draft_model, self.draft_tok,
                    prompt=prompt, config=config, binding=binding,
                )
                self.engine = engine
                self.last_discarded = None
                state = engine.public_state()
                state["draft_load"] = draft_meta
                return state

    def step(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                if self.running:
                    raise _err("busy", "a speculative run is already in progress in this workspace", status=409, reason="speculation_busy")
                self.bind(ws)
                eng = self._require_engine()
                eng.cancel_requested = False
                res = eng.step()
                st = res.get("state") or eng.public_state()
                st["step_result"] = {k: v for k, v in res.items() if k != "state"}
                return st

    def run(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = body if isinstance(body, Mapping) else {}
        max_steps = _int_value(body.get("max_steps"), "max_steps", 64, 1, 512)
        with ws.model_lock:
            with self.lock:
                if self.running:
                    raise _err("busy", "a speculative run is already in progress in this workspace", status=409, reason="speculation_busy")
                self.bind(ws)
                eng = self._require_engine()
                with self._run_lock:
                    if self.running:
                        raise _err("busy", "a speculative run is already in progress in this workspace", status=409, reason="speculation_busy")
                    ev = threading.Event()
                    self.run_event = ev
                    self.running = True
                eng.cancel_requested = False
            steps = 0
            cancelled = False
            t0 = time.perf_counter()
            err: Exception | None = None
            try:
                while steps < max_steps and not eng.completed:
                    if ev.is_set():
                        cancelled = True
                        break
                    eng.step(cancel_event=ev)
                    steps += 1
                    if ev.is_set():
                        cancelled = True
                        break
                if ev.is_set():
                    cancelled = True
            except Exception as exc:
                err = exc
            finally:
                ms = (time.perf_counter() - t0) * 1000.0
                with eng.lock:
                    eng.cancel_requested = bool(cancelled)
                    eng.last_run = {
                        "steps": int(steps),
                        "max_steps": int(max_steps),
                        "cancelled": bool(cancelled),
                        "completed": bool(eng.completed),
                        "stop_reason": eng.stop_reason,
                        "phase": eng.phase,
                        "measured_ms": _jnum(ms),
                        "finished_at": time.time(),
                    }
                with self._run_lock:
                    self.run_event = None
                    self.running = False
            if err is not None:
                raise err
            with self.lock:
                st = eng.public_state()
                st["run"] = {
                    "steps": int(steps),
                    "max_steps": int(max_steps),
                    "cancelled": bool(cancelled),
                    "completed": bool(eng.completed),
                    "stop_reason": eng.stop_reason,
                    "phase": eng.phase,
                    "measured_ms": _jnum(ms),
                }
                return st

    def request_cancel(self) -> dict[str, Any]:
        with self._run_lock:
            ev = self.run_event
            running = bool(self.running)
            if running and ev is not None:
                ev.set()
                return {
                    "cancelled": True, "running": True,
                    "note": "cancel requested; the bounded run stops at the next phase/decision boundary without committing further tokens",
                }
            return {
                "cancelled": False, "running": False,
                "note": "no bounded run is in progress; manual stepping is already paused at every decision",
            }

    def reset(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = body if isinstance(body, Mapping) else {}
        unload_draft = bool(body.get("unload_draft", False))
        if "unload_draft" in body and not isinstance(body.get("unload_draft"), bool):
            raise _err("invalid_request", "unload_draft must be a boolean", reason="invalid_field", field="unload_draft")
        with ws.model_lock:
            with self.lock:
                if self.running:
                    raise _err("busy", "cancel the active bounded run before resetting", status=409, reason="speculation_busy")
                was = self.engine is not None
                self.engine = None
                if unload_draft:
                    self._release_draft()
                return {"reset": True, "engine_cleared": bool(was), "draft_unloaded": bool(unload_draft)}

    def parity(self, ws: Any) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                if self.running:
                    raise _err("busy", "wait for or cancel the bounded run before checking parity", status=409, reason="speculation_busy")
                self.bind(ws)
                eng = self._require_engine()
                out = eng.check_parity()
                return {"parity": out, "engine": eng.public_state()}

    # ------------------------------------------------------------ state payload
    def state(self, ws: Any, *, catalog: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        with ws.model_lock:
            with self.lock:
                self.bind(ws)
                limit = resident_limit_bytes()
                limits = {
                    "max_block_size": MAX_BLOCK_SIZE, "default_block_size": DEFAULT_BLOCK_SIZE,
                    "max_tokens": MAX_TOKENS, "default_max_tokens": DEFAULT_MAX_TOKENS,
                    "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_prompt_chars": MAX_PROMPT_CHARS,
                    "max_top_k_display": MAX_TOP_K_DISPLAY,
                    "max_temperature": MAX_TEMPERATURE, "min_temperature": MIN_TEMPERATURE,
                    "max_rounds_history": MAX_ROUNDS_HISTORY, "max_steps_history": MAX_STEPS_HISTORY,
                    "max_force_reject": MAX_FORCE_REJECT,
                    "resident_bytes_limit": int(limit),
                    "resident_mib_limit": _jnum(limit / MIB),
                    "resident_limit_env": "LAB_SPEC_MAX_TOTAL_BYTES",
                    "default_draft_seed": DEFAULT_DRAFT_SEED, "default_target_seed": DEFAULT_TARGET_SEED,
                }
                base: dict[str, Any] = {
                    "ok": True,
                    "schema": SPECULATE_SCHEMA,
                    "version": SPECULATE_VERSION,
                    "workspace_id": getattr(ws, "id", None),
                    "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
                    "limits": copy.deepcopy(limits),
                    "definitions_url": "/api/speculate/definitions",
                    "prohibited_combinations": copy.deepcopy(PROHIBITED_COMBINATIONS),
                    "labels": copy.deepcopy(LABELS),
                    "last_discarded": copy.deepcopy(self.last_discarded),
                }
                rt = getattr(ws, "runtime", None)
                if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" or getattr(rt, "model", None) is None:
                    base.update({
                        "available": False, "reason": "model_unloaded",
                        "target": None, "catalog": [], "memory": None, "draft": None,
                        "engine": None, "draft_load": None,
                    })
                    return base
                try:
                    target = self._target_summary(ws)
                    annotated = self._annotate_catalog(ws, catalog or [])
                except SpeculateError as exc:
                    base.update({
                        "available": False, "reason": exc.details.get("reason") or exc.code,
                        "message": exc.message, "target": None, "catalog": [], "memory": None,
                        "draft": None, "engine": None,
                    })
                    return base
                engine_state = self.engine.public_state() if self.engine is not None else None
                draft = None
                if self.draft_model_id is not None:
                    try:
                        dsz = _model_size(self.draft_model)
                    except Exception:
                        dsz = {"params": 0, "float32_bytes": 0}
                    draft = {
                        "model_id": self.draft_model_id,
                        "source": self.draft_source,
                        "loaded": bool(self.draft_model is not None),
                        "loaded_at": self.draft_loaded_at,
                        "params": int(dsz.get("params") or 0),
                        "estimated_allocation_bytes": self.draft_estimate_bytes,
                        "live_tensor_bytes": self.draft_live_bytes,
                        "weights_fingerprint": self.draft_fp,
                        "tokenizer_fingerprint": (
                            BATCHMOD._active_tokenizer_fingerprint(self.draft_tok)[0] if self.draft_tok is not None else None
                        ),
                        "model_class": type(self.draft_model).__name__ if self.draft_model is not None else None,
                        "family": getattr(self.draft_model, "family", None) if self.draft_model is not None else None,
                        "label": "draft model is held only in this workspace runtime and released on swap/expiry or draft unload",
                    }
                base.update({
                    "available": True,
                    "reason": None,
                    "target": target,
                    "catalog": annotated,
                    "memory": self._memory_summary(ws),
                    "draft": draft,
                    "engine": engine_state,
                    "draft_load": None,
                    "cancellation": {
                        "running": bool(self.running),
                    },
                })
                return base


def definitions_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": SPECULATE_SCHEMA,
        "version": SPECULATE_VERSION,
        "definitions": {
            "draft_block": {
                "formula": "at each round, propose up to block_size draft tokens sequentially; q_i = policy_draft(logits_draft_i) over the shared vocabulary; stop proposing at the first draft stop token (actual tokenizer stop ids: eos_id plus special token 0 only, unless ignore_eos)",
                "bounds": f"1 <= block_size <= {MAX_BLOCK_SIZE}; max_tokens <= {MAX_TOKENS}; prompt tokens <= {MAX_PROMPT_TOKENS}",
                "label": "sampled draft proposals with recorded q distributions and uniform draws",
            },
            "greedy_verification": {
                "formula": "accept draft token x_i iff x_i == argmax(target_logits_i) (lowest token id on exact ties); first disagreement emits the target argmax as a correction token, discards the remaining draft suffix and continues",
                "full_acceptance": "if all K draft tokens agree, emit one bonus token from the target policy at the position after the block",
            },
            "stochastic_verification": {
                "acceptance": "accept draft token x~q with probability min(1, p(x)/q(x)); draw u ~ Uniform[0,1) from the independent target stream and accept iff u < min(1, p(x)/q(x))",
                "rejection_residual": "on rejection emit a correction token sampled from r(v) = max(0, p(v) - q(v)) / sum_u max(0, p(u) - q(u)); if the residual mass is zero (possible only with a forced rejection or exact equality) use the normalized target distribution p and label the fallback",
                "bonus": "after all K draft tokens are accepted, emit one bonus token sampled from p_K (the target distribution after the last draft token); no bonus if the K-th accepted token already reached max_tokens/context/EOS",
                "policies": "p and q are either one-hot greedy (argmax) or temperature softmax over the full shared vocabulary; greedy target consumes no RNG; stochastic target consumes one uniform for acceptance, one for residual correction after rejection, and one for a stochastic bonus token",
            },
            "distributions": {
                "p": "target policy distribution at prefix prompt+output+accepted_draft_prefix (p_i verifies draft token i; p_K is the bonus source)",
                "q": "draft policy distribution at the same prefix used to propose token i",
                "display": "each prefix shows the proposal q top-k + omitted tail, the target p top-k + omitted tail, and (for greedy policies) the derived full-logit softmax top-k; rejections also show the residual positive mass and normalized residual top-k",
                "label": "top-k lists, omitted tails and entropies are derived from authoritative full-vocabulary distributions computed in Python",
            },
            "caches": {
                "separation": "target and draft each own a KV cache object, token/position lists and generator; neither shares tensors or RNG state with the live session or with each other",
                "verification": "the draft block is appended to the draft cache token-by-token and to the target cache in one batched verification forward pass; p_i is read from target logits (p_0 from the committed last-token logits and p_1..p_K from the verification forward)",
                "rollback": "on rejection both caches truncate to the accepted prefix (discarding the rejected token and remaining suffix), then the correction token is appended to both caches through real forwards; full acceptance appends the bonus token to both caches; EOS stop discards any unaccepted staged suffix",
                "parity": "after rollbacks/bonus (and on demand) a fresh full recompute over prompt+emitted tokens compares next-token logits and all K/V tensors with the incremental caches within tolerance 1e-4",
            },
            "stopping": {
                "eos": "stop tokens are the actual tokenizer stop ids: eos_id plus token 0 only when 0 is the tokenizer eos_id or a special token (ordinary token 0 is not EOS), unless ignore_eos=true; EOS short-circuits at the first accepted/emitted stop token, no bonus token is emitted after it",
                "length_context": "max_tokens is enforced exactly; a block is capped to remaining tokens; context limit is the minimum of draft/target model positional limits and checked before proposing/forwarding",
            },
            "policies_prohibited": {
                "supported": "per-side mode greedy|sample, sample temperature in [0.05, 10], independent integer seeds (defaults draft=42, target=1337)",
                "prohibited": copy.deepcopy(PROHIBITED_COMBINATIONS),
                "why": "speculative decoding's exactness identity uses normalized categorical p and q on one shared token space with independent randomness; probability filters change support/mass, history/stateful/random samplers require shared adaptive/random state, logit biases/interventions are live-session state, and stop strings/custom orders complicate deterministic stop equivalence",
            },
            "rng": {
                "streams": "draft and target use separate torch.Generator objects seeded from draft_policy.seed and target_policy.seed; draws are uniform float32 values via torch.rand on that generator",
                "cdf_rule": "categorical selection reuses ticket-19 select_from_cdf: sort descending, cumulative sum, searchsorted(u * total_mass), clamp to last index; interval/threshold/rank are recorded",
                "digests": "state exposes the ticket-19 rng_digest of each generator (metadata digest only, not the state itself)",
            },
            "memory": {
                "estimate": "each candidate carries inspect-before-load estimated_allocation_bytes (storage + fp32 compute estimate); target estimate + draft estimate must be <= LAB_SPEC_MAX_TOTAL_BYTES (default 3 GiB) before loading",
                "enforcement": "memory limit is checked before allocating the draft; a failed check loads nothing and leaves the active target untouched; draft model is released on model swap, workspace expiry, binding change or explicit unload_draft reset",
                "label": "estimates are derived metadata, not physical RSS; actual live tensor bytes for loaded draft are reported separately",
            },
            "models": {
                "sources": "draft candidates come from the workspace's inspect-before-load catalog: local registry roots, owner-private builder checkpoints, adaptation merged copies and ticket-51 standalone distillation exports; selecting the active target id clones its current live weights",
                "compatibility": "both must be causal local decoders (Model subclasses; encoder/encoder-decoder/state-space models are rejected), same tokenizer fingerprint, vocab size, tokenizer size and EOS id; loaded pair is rechecked",
                "isolation": "results are bound to model_revision, model version, tokenizer fingerprint and target/draft weight fingerprints; any change discards the engine and unloads the draft",
            },
            "controls": {
                "phase": "manual stepping: prompt -> propose -> verify -> decide (one draft position per Step) -> bonus -> propose...; engine is paused between API calls and advances nothing while paused",
                "run_cancel": "a bounded /run loops decisions/phases while holding the workspace model lock; /cancel sets a threading.Event handled only at phase/decision boundaries, so the run stops without corrupting caches or partially committing a decision",
                "rollback_demo": "force_reject_at forces one rejection at a chosen draft position to demonstrate rollback/parity (labelled forced; does not claim natural sampling)",
                "reset": "reset clears the engine; unload_draft=true also releases the loaded draft model; matching ticket-29 stepped/isolated job boundary conventions",
            },
            "experiment": {
                "tiny_categorical_check": "the pure core (policy_probs, proposal_step, decision_step, residual_probs, bonus_step) can be simulated repeatedly on a tiny categorical distribution; the empirical emitted distribution matches the target p within the stated multinomial/chi-square statistical error",
                "limitations": "no guaranteed speedups; timings are measured on this CPU host and include Python overhead; draft/target are separate model copies; only token EOS stops; no probability filters/penalties/stateful samplers; decode text boundaries can shift for byte-level BPE pieces",
            },
            "sampler_reuse": {
                "ticket19": "CDF draw helper select_from_cdf, entropy_bits and rng_digest from backend/lab/sampler.py; stop decision reuses runner.evaluate_stop_decision; prohibited fields mirror ticket-19 sampler stage names",
                "ticket29": "phase/step/run/cancel boundary controls reuse the stepped isolated-job conventions and cache rollback patterns",
                "ticket51": "draft candidates include standalone distill student exports resolved by the shared workspace loader",
                "registry": "catalog entries and compatibility metadata reuse the local inspect-before-load registry adapters and workspace model resolver",
            },
        },
        "prohibited_combinations": copy.deepcopy(PROHIBITED_COMBINATIONS),
        "limits": {
            "max_block_size": MAX_BLOCK_SIZE, "default_block_size": DEFAULT_BLOCK_SIZE,
            "max_tokens": MAX_TOKENS, "default_max_tokens": DEFAULT_MAX_TOKENS,
            "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_top_k_display": MAX_TOP_K_DISPLAY,
            "max_temperature": MAX_TEMPERATURE, "min_temperature": MIN_TEMPERATURE,
            "resident_bytes_limit": int(resident_limit_bytes()),
        },
        "labels": copy.deepcopy(LABELS),
    }


def get_manager(ws: Any) -> SpeculateManager:
    mgr = getattr(ws, "speculate_manager", None)
    if mgr is None or not isinstance(mgr, SpeculateManager):
        mgr = SpeculateManager(ws)
        ws.speculate_manager = mgr
    return mgr
