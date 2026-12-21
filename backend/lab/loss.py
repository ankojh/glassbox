"""Ticket 43 · Authoritative scalar training-loss tracing and recomputation.

All numerical work lives here in Python/PyTorch.  The module consumes the
non-consuming preview from ticket 42's ``BatchStore`` (``input_ids``, already
shifted ``labels`` with ``-100`` ignore, ``loss_mask``, ``visible_keys`` /
``attention_mask``, positions, segments, roles, supervised count and effective
token budget) and never advances stored sampler/generator state.

Objectives are adapted to the bound architecture:

* ``causal``          -- decoder / causal Transformer (standard next-token
                         supervision on the batch's shifted labels).
* ``masked``          -- encoder-only masked-token supervision.  Every
                         supervised target position ``p = t + 1`` from the
                         causal batch becomes a masked source position
                         (``mask_token_id``) whose MLM label is the original
                         shifted target token.  Bidirectional document attention
                         is computed per isolated segment.
* ``encoder_decoder`` -- teacher-forced target decoder over the shifted
                         stream.  For a single token stream source and decoder
                         input are the segment prefix ``tokens[:-1]`` and the
                         target labels are the batch's already-shifted labels;
                         source attention and cross-attention are causal inside
                         each document segment so no future label can leak.

Every example's document segments are forwarded independently (true document
isolation, position resets, no padding / forbidden cross-document attention).
All returned numbers are finite-checked and overflow-safe; empty batches use
an explicit null-loss policy instead of NaN.

The differentiable helpers (:func:`token_objective_terms`,
:func:`compute_loss_bundle`) are the reusable Python path for ticket 44.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import batch as BATCHMOD
from . import corpus as CORPUSMOD
from . import vocab as VOCABMOD
from .cross import CrossModel
from .gpt2 import GPT2Model
from .model import Model
from .state import StateModel

LOSS_SCHEMA = "glassbox.v2.loss"
LOSS_VERSION = 1
IGNORE_INDEX = BATCHMOD.IGNORE_INDEX
OBJECTIVES = ("causal", "masked", "encoder_decoder")
MODES = ("train", "eval")
PERPLEXITY_LOG_LIMIT = math.log(float(torch.finfo(torch.float64).max))  # ~709.78
MAX_DISPLAY_ROWS = 512


class LossError(Exception):
    """Structured loss-workbench failure (never contains private raw text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> LossError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return LossError(code, message, status=status, details=d)


def _check_body(body: Any, allowed: set[str], *, required: set[str] | None = None) -> dict[str, Any]:
    if body is None:
        body = {}
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown, allowed=sorted(allowed))
    if required:
        missing = sorted(k for k in required if k not in body or body.get(k) is None)
        if missing:
            raise _err("invalid_request", f"missing required field(s): {', '.join(missing)}",
                       reason="missing_field", fields=missing)
    return {str(k): v for k, v in body.items()}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _f(v: Any) -> float | None:
    """Finite float conversion; non-finite values become None (never JSON NaN/Inf)."""
    if torch.is_tensor(v):
        v = v.detach().to("cpu", torch.float64).item()
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _raw_float_label(v: Any) -> str | None:
    if torch.is_tensor(v):
        v = v.detach().to("cpu", torch.float64).item()
    try:
        x = float(v)
    except Exception:
        return None
    if math.isfinite(x):
        return None
    if math.isnan(x):
        return "nan"
    return "inf" if x > 0 else "-inf"


def _fmt_num(v: Any, digits: int = 6) -> str:
    if torch.is_tensor(v):
        v = v.detach().to("cpu", torch.float64).item()
    try:
        x = float(v)
    except Exception:
        return str(v)
    if not math.isfinite(x):
        if math.isnan(x):
            return "nan"
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e7 or (ax < 1e-4):
        return f"{x:.{max(2, digits - 4)}e}"
    return f"{x:.{digits}g}"


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert tensors and non-finite floats into JSON-safe values."""
    if torch.is_tensor(obj):
        return _json_sanitize(obj.detach().to("cpu", torch.float64).tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def token_text(tok: Any, tid: Any) -> dict[str, Any]:
    try:
        i = int(tid)
    except Exception:
        return {"id": None, "piece": "", "text": "", "special": False}
    out: dict[str, Any] = {"id": i, "piece": "", "text": "", "special": False}
    try:
        out["piece"] = str(tok.piece(i))
    except Exception:
        out["piece"] = str(i)
    try:
        out["text"] = str(tok.text(i))
    except Exception:
        out["text"] = out["piece"]
    try:
        out["special"] = out["piece"] in (getattr(tok, "special", {}) or {}) or out["text"] in (getattr(tok, "special", {}) or {})
    except Exception:
        pass
    return out


def token_terms(logits: torch.Tensor, target_ids: torch.Tensor | Sequence[int],
                smoothing: float = 0.0) -> dict[str, torch.Tensor]:
    """Stable per-token NLL / smoothed NLL terms from logits rows.

    ``logits`` has shape ``[..., V]``; ``target_ids`` broadcasts to ``logits.shape[:-1]``.
    All arithmetic is performed in float64 so extreme finite logits remain stable.
    No reduction denominator is applied here.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.dim() < 2:
        raise ValueError("logits must have a trailing vocabulary dimension")
    eps = float(smoothing)
    if not math.isfinite(eps) or eps < 0.0 or eps >= 1.0:
        raise ValueError("smoothing must be a finite number in [0, 1)")
    lf = logits.to(torch.float64)
    tgt = torch.as_tensor(target_ids, dtype=torch.long, device=logits.device)
    if tgt.shape != lf.shape[:-1]:
        tgt = tgt.expand(lf.shape[:-1])
    V = int(lf.shape[-1])
    lse = torch.logsumexp(lf, dim=-1)
    tgt_safe = tgt.clamp(min=0, max=max(0, V - 1))
    target_logit = lf.gather(-1, tgt_safe.unsqueeze(-1)).squeeze(-1)
    nll = lse - target_logit
    if eps > 0.0:
        mean_logit = lf.mean(dim=-1)
        uniform_nll = lse - mean_logit
        smoothed = (1.0 - eps) * nll + eps * uniform_nll
        # mathematically identical to label smoothing:
        # -(1-eps) log p_y - eps * (1/V) sum_j log p_j
    else:
        uniform_nll = None
        smoothed = nll
    return {
        "logsumexp": lse,
        "target_logit": target_logit,
        "nll": nll,
        "smoothed_nll": smoothed,
        "uniform_nll": uniform_nll,
    }


def token_objective_terms(logits: torch.Tensor, labels: torch.Tensor | Sequence[int],
                          *, weights: torch.Tensor | Sequence[float] | None = None,
                          loss_mask: torch.Tensor | Sequence[bool | int] | None = None,
                          smoothing: float = 0.0) -> dict[str, Any]:
    """Differentiable weighted masked reduction (reusable by ticket 44).

    ``labels`` uses ``-100`` (or any negative value) as ignore.  ``weights``
    defaults to 1.0 for included positions.  Returns the weighted mean loss
    ``sum(w_i * smoothed_nll_i) / sum(w_i)`` plus the raw terms, denominator
    and active counts.  If the denominator is zero ``main_loss`` is ``None``
    (empty-batch policy; no NaN emitted).
    """
    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits)
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
    else:
        labels = labels.to(device=logits.device, dtype=torch.long)
    if labels.shape != logits.shape[:-1]:
        raise ValueError(f"labels shape {tuple(labels.shape)} != logits leading shape {tuple(logits.shape[:-1])}")
    V = int(logits.shape[-1])
    valid = labels.ne(IGNORE_INDEX) & labels.ge(0) & labels.lt(V)
    if loss_mask is not None:
        lm = torch.as_tensor(loss_mask, dtype=torch.bool, device=logits.device)
        if lm.shape != labels.shape:
            lm = lm.expand(labels.shape)
        valid = valid & lm
    if weights is None:
        w = valid.to(torch.float64)
    else:
        w = torch.as_tensor(weights, dtype=torch.float64, device=logits.device)
        if w.shape != labels.shape:
            w = w.expand(labels.shape)
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError("weights must be finite and non-negative")
        w = torch.where(valid, w, torch.zeros_like(w))
    terms = token_terms(logits, labels.clamp(min=0, max=max(0, V - 1)), smoothing)
    smoothed = terms["smoothed_nll"]
    contribution = w * smoothed
    denominator = w.sum()
    active_count = int((w > 0).sum().item()) if w.numel() else 0
    effective_count = float(denominator.detach().item()) if w.numel() else 0.0
    use_nll = torch.where(w > 0, smoothed, torch.zeros_like(smoothed))
    if active_count <= 0 or effective_count <= 0.0:
        main_loss = None
    else:
        main_loss = (w * use_nll).sum() / denominator
    return {
        "logsumexp": terms["logsumexp"],
        "target_logit": terms["target_logit"],
        "nll": terms["nll"],
        "smoothed_nll": smoothed,
        "weights": w,
        "valid": valid,
        "contribution": torch.where(valid, contribution, torch.zeros_like(contribution)),
        "denominator": denominator,
        "effective_count": effective_count,
        "active_count": active_count,
        "main_loss": main_loss,
        "smoothing": float(smoothing),
    }


def _row_trace(logits_row: torch.Tensor, target_id: int, weight: float, denominator: float,
               smoothing: float, tok: Any) -> dict[str, Any]:
    """Explain one target token: stable logsumexp, target, NLL, smoothing, weight."""
    row = logits_row.detach().to("cpu", torch.float64).reshape(-1)
    V = int(row.numel())
    eps = float(smoothing)
    all_finite = bool(torch.isfinite(row).all().item())
    warnings: list[dict[str, Any]] = []
    if not all_finite:
        warnings.append({"code": "nonfinite_logits", "severity": "error",
                         "message": "selected logits row contains a non-finite value; trace values are marked unavailable"})
    if target_id is None or not (0 <= int(target_id) < V):
        return {
            "available": False, "reason": "target_not_valid", "vocab_size": V,
            "warnings": warnings, "steps": [], "all_finite": all_finite,
        }
    tid = int(target_id)
    # Work with a safe copy for statistics; preserve raw target logit if finite.
    raw_target = row[tid] if row.numel() else torch.tensor(float("nan"))
    if all_finite:
        m, m_idx = torch.max(row, dim=0)
        shifted = torch.exp(row - m)
        sum_exp = shifted.sum()
        lse = m + torch.log(sum_exp)
        target_logit = row[tid]
        nll = lse - target_logit
        mean_logit = row.mean()
        uniform_nll = lse - mean_logit
        smoothed_nll = (1.0 - eps) * nll + eps * uniform_nll if eps > 0.0 else nll
        probs = torch.softmax(row, dim=-1)
        prob = probs[tid]
        log_prob = target_logit - lse
        entropy = float((-(probs * torch.log(probs.clamp_min(1e-300))).sum()).item())
        grad = probs.clone()
        grad[tid] -= 1.0
        if eps > 0.0:
            grad = (1.0 - eps) * grad + eps * (probs - 1.0 / V)
        contrib = float(weight) * float(smoothed_nll.item())
        V_idx = torch.arange(V, dtype=torch.long)
        target_rank = int(1 + (row > target_logit).sum().item()
                          + ((row == target_logit) & (V_idx < tid)).sum().item())
        target_probability = float(torch.exp(target_logit - lse).item())
        k = min(5, V)
        topv, topi = torch.topk(row, k)
        top_rows = []
        for val, idx in zip(topv.tolist(), topi.tolist()):
            info = token_text(tok, int(idx))
            top_rows.append({
                "id": int(idx), "piece": info["piece"], "text": info["text"],
                "logit": _f(val), "prob": _f(torch.exp(row[int(idx)] - lse)), "special": info["special"],
            })
        # Gradient entries (derivative of weighted mean contribution wrt logit)
        g_scaled = grad * (float(weight) / denominator) if denominator > 0 else grad * 0.0
        absg = g_scaled.abs()
        kg = min(5, V)
        gv, gi = torch.topk(absg, kg)
        grad_rows = []
        for _, idx in zip(gv.tolist(), gi.tolist()):
            info = token_text(tok, int(idx))
            grad_rows.append({
                "id": int(idx), "piece": info["piece"], "text": info["text"],
                "dlogit": _f(g_scaled[int(idx)]), "prob": _f(probs[int(idx)]),
                "is_target": int(idx) == tid,
            })
        contrib_mean = contrib / denominator if denominator > 0 else None
        trace = {
            "available": True,
            "vocab_size": V,
            "all_finite": True,
            "target": {"id": tid, **{k2: v2 for k2, v2 in token_text(tok, tid).items() if k2 != "id"}},
            "logits": {
                "max": _f(m), "max_token_id": int(m_idx), "max_token": token_text(tok, int(m_idx)).get("text"),
                "min": _f(row.min()), "mean": _f(mean_logit),
                "target_logit": _f(target_logit),
            },
            "stable_logsumexp": {
                "max": _f(m),
                "shifted_exp_sum": _f(sum_exp),
                "logsumexp": _f(lse),
                "formula": "logsumexp(z) = m + ln(Σ_j exp(z_j − m)), m = max_j z_j",
                "shifted_example": {
                    "max_token_id": int(m_idx),
                    "values": [
                        {"id": tid, "z_minus_m": _f(row[tid] - m), "exp_shifted": _f(shifted[tid])}
                    ],
                },
            },
            "target_logit": _f(target_logit),
            "target_logprob": _f(log_prob),
            "target_probability": _f(prob),
            "target_probability_direct": _f(target_probability),
            "target_rank": int(target_rank),
            "nll": _f(nll),
            "smoothing": {
                "epsilon": eps,
                "uniform_nll": _f(uniform_nll),
                "smoothed_nll": _f(smoothed_nll),
                "formula": "ℓ_smooth = (1 − ε)·NLL + ε·(logsumexp − mean_j z_j)",
            },
            "smoothed_nll": _f(smoothed_nll),
            "weight": _f(weight),
            "weighted_contribution": _f(contrib),
            "contribution_to_mean": _f(contrib_mean),
            "denominator": _f(denominator),
            "entropy": _f(entropy),
            "top_logits": top_rows,
            "logit_gradient": {
                "formula": "∂L/∂z_j = w_i/Σw · ((1−ε)(p_j − 1[j=target]) + ε(p_j − 1/V))",
                "top": grad_rows,
            },
            "steps": [
                {"step": "logits", "label": "Selected logits row", "formula": "z ∈ R^V",
                 "value": {"V": V, "max": _f(m), "max_token_id": int(m_idx), "target_id": tid},
                 "display": f"max {_fmt_num(m)} at id {int(m_idx)}; target id {tid}"},
                {"step": "row_max", "label": "Row maximum", "formula": "m = max_j z_j",
                 "value": _f(m), "display": _fmt_num(m)},
                {"step": "shifted_exp", "label": "Shifted exponentials", "formula": "Σ_j exp(z_j − m)",
                 "value": _f(sum_exp), "display": _fmt_num(sum_exp)},
                {"step": "logsumexp", "label": "Stable logsumexp", "formula": "m + ln Σ_j exp(z_j − m)",
                 "value": _f(lse), "display": _fmt_num(lse)},
                {"step": "target", "label": "Selected target logit", "formula": "z_target",
                 "value": _f(target_logit), "display": f"{_fmt_num(target_logit)} (id {tid})"},
                {"step": "nll", "label": "Negative log likelihood", "formula": "logsumexp − z_target",
                 "value": _f(nll), "display": _fmt_num(nll)},
                {"step": "smoothing", "label": "Smoothing component" if eps > 0 else "Smoothing off",
                 "formula": "(1 − ε)·NLL + ε·(logsumexp − mean z)",
                 "value": _f(smoothed_nll),
                 "display": f"ε={eps:g} → {_fmt_num(smoothed_nll)}" + (f" (uniform NLL {_fmt_num(uniform_nll)})" if eps > 0 else "")},
                {"step": "weight", "label": "Token weight", "formula": "w_i", "value": _f(weight),
                 "display": _fmt_num(weight)},
                {"step": "contribution", "label": "Weighted contribution", "formula": "w_i · ℓ_i",
                 "value": _f(contrib), "display": _fmt_num(contrib)},
                {"step": "denominator", "label": "Denominator / effective count", "formula": "Σ w_i over included tokens",
                 "value": _f(denominator), "display": _fmt_num(denominator)},
                {"step": "reduction", "label": "Main loss", "formula": "Σ w_i ℓ_i / Σ w_i",
                 "value": _f(contrib_mean), "display": _fmt_num(contrib_mean)},
            ],
            "warnings": warnings,
            "labels": {
                "authoritative": "logits, stable logsumexp, target logit, NLL, smoothing and gradient formula are computed in Python/PyTorch",
                "derived": "token text/piece, top logits and entropy are derived read-only views of the computed logits",
            },
        }
        return trace
    # non-finite fallback
    return {
        "available": True, "all_finite": False, "vocab_size": V,
        "target": {"id": tid, **{k2: v2 for k2, v2 in token_text(tok, tid).items() if k2 != "id"}},
        "target_logit": _f(raw_target),
        "target_logit_raw": _raw_float_label(raw_target),
        "nll": None, "smoothed_nll": None, "weight": _f(weight),
        "warnings": warnings, "steps": [],
        "labels": {"authoritative": "non-finite logits: values are marked unavailable; no fabricated finite loss is shown"},
    }


def _row_tokens(tok: Any, ids: Sequence[int]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for tid in ids:
        try:
            i = int(tid)
        except Exception:
            continue
        if i < 0 or str(i) in out:
            continue
        info = token_text(tok, i)
        out[str(i)] = {"piece": info["piece"], "text": info["text"]}
    return out


def _active_tokenizer_binding(tok: Any, active: Mapping[str, Any] | None) -> dict[str, Any]:
    fp, trained = BATCHMOD._active_tokenizer_fingerprint(tok)
    special = {str(k): int(v) for k, v in (getattr(tok, "special", {}) or {}).items()}
    bos, eos = BATCHMOD._default_special_ids(tok, special)
    info = active.get("model_info") if isinstance(active, Mapping) and isinstance(active.get("model_info"), Mapping) else {}
    builder = info.get("builder") if isinstance(info.get("builder"), Mapping) else None
    vb = builder.get("vocab_binding") if isinstance(builder, Mapping) and isinstance(builder.get("vocab_binding"), Mapping) else None
    return {
        "source": "active",
        "fingerprint": fp,
        "fingerprint_kind": "trained_codec" if trained else "raw_structural",
        "trained_codec": bool(trained),
        "tokenizer_size": int(getattr(tok, "size", 0) or 0),
        "template_kind": getattr(tok, "template_kind", None),
        "special_ids": special,
        "default_bos_id": bos,
        "default_eos_id": eos,
        "vocab_binding_fingerprint": vb.get("fingerprint") if isinstance(vb, Mapping) else None,
        "matches_builder_vocab_binding": bool(vb is not None and vb.get("fingerprint") == fp) if isinstance(vb, Mapping) else None,
    }


def _model_descriptor(model: Any, tok: Any, active: Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(model, CrossModel):
        arch_mode = str(getattr(model, "arch_mode", "encoder"))
        if arch_mode == "encoder":
            objective = "masked"
            target_vocab = int(getattr(model, "Vs", getattr(model, "V", 0)))
            source_vocab = int(getattr(model, "Vs", getattr(model, "V", 0)))
            architecture = "glassbox_encoder"
        else:
            objective = "encoder_decoder"
            target_vocab = int(getattr(model, "Vt", getattr(model, "V", 0)))
            source_vocab = int(getattr(model, "Vs", getattr(model, "V", 0)))
            architecture = "glassbox_encoder_decoder"
        family = str(getattr(model, "family", ""))
        dropout_supported = True
        mask_token_id = int(getattr(model, "mask_token_id", 0))
        moe = False
    elif isinstance(model, StateModel):
        arch_mode = str(getattr(model, "arch_mode", "ssm"))
        objective = "causal"
        target_vocab = int(getattr(model, "V", 0))
        source_vocab = target_vocab
        architecture = f"glassbox_{arch_mode}"
        family = str(getattr(model, "family", ""))
        dropout_supported = False
        mask_token_id = None
        moe = bool(getattr(model, "moe_cfg", None))
    elif isinstance(model, GPT2Model):
        arch_mode = "decoder"
        objective = "causal"
        target_vocab = int(getattr(model, "V", 0))
        source_vocab = target_vocab
        architecture = "gpt2"
        family = str(getattr(model, "family", "gpt2"))
        dropout_supported = True
        mask_token_id = None
        moe = False
    elif isinstance(model, Model):
        arch_mode = "decoder"
        objective = "causal"
        target_vocab = int(getattr(model, "V", 0))
        source_vocab = target_vocab
        architecture = "glassbox_decoder"
        family = str(getattr(model, "family", ""))
        dropout_supported = True
        mask_token_id = None
        moe = bool(getattr(model, "moe_cfg", None))
    else:
        raise _err("unsupported_model", f"active model type {type(model).__name__} is not supported for loss tracing",
                   status=409, reason="unsupported_model", model_type=type(model).__name__)
    return {
        "model_id": (active or {}).get("model_id") if isinstance(active, Mapping) else None,
        "model_revision": int((active or {}).get("model_revision") or 0) if isinstance(active, Mapping) else 0,
        "model_fingerprint": getattr(model, "model_fingerprint", None),
        "architecture": architecture,
        "family": family,
        "arch_mode": arch_mode,
        "objective": objective,
        "supported_objectives": [objective],
        "target_vocab_size": target_vocab,
        "source_vocab_size": source_vocab,
        "vocab_size": target_vocab,
        "dropout_supported": bool(dropout_supported),
        "mask_token_id": mask_token_id,
        "moe": bool(moe),
        "tokenizer_fingerprint": BATCHMOD._active_tokenizer_fingerprint(tok)[0],
        "tokenizer_size": int(getattr(tok, "size", 0) or 0),
    }


@contextlib.contextmanager
def _temp_requires_grad(model: Any):
    saved: list[tuple[torch.Tensor, bool, torch.Tensor | None]] = []
    seen: set[int] = set()
    try:
        for p in (getattr(model, "W", {}) or {}).values():
            if isinstance(p, torch.Tensor) and id(p) not in seen:
                seen.add(id(p))
                saved.append((p, bool(p.requires_grad), p.grad))
                if not p.requires_grad:
                    p.requires_grad_(True)
        yield
    finally:
        for p, was, prev_grad in saved:
            try:
                if p.requires_grad != was:
                    p.requires_grad_(was)
                if prev_grad is None:
                    if p.grad is not None:
                        p.grad = None
                else:
                    p.grad = prev_grad
            except Exception:
                pass


class LossEngine:
    """Stateless per-request loss workbench over the bound active model and stores."""

    def __init__(self, *, model: Any, tok: Any, model_revision: int, model_id: str | None,
                 model_info: Mapping[str, Any] | None,
                 corpus_store: CORPUSMOD.CorpusStore, vocab_store: VOCABMOD.VocabStore,
                 batch_store: BATCHMOD.BatchStore, state_revision: int = 0):
        if model is None or tok is None:
            raise _err("model_unloaded", "load a model and tokenizer before tracing loss", status=409,
                       reason="model_unloaded")
        self.model = model
        self.tok = tok
        self.corpus_store = corpus_store
        self.vocab_store = vocab_store
        self.batch_store = batch_store
        active = {
            "tok": tok, "model_id": model_id, "model_revision": int(model_revision),
            "model_vocab_size": int(getattr(model, "V", 0) or 0), "model_info": dict(model_info or {}),
        }
        self.active = active
        self.state_revision = int(state_revision or 0)
        self.tok_binding = _active_tokenizer_binding(tok, active)
        self.model_desc = _model_descriptor(model, tok, active)
        self.model_desc["model_id"] = model_id
        self.model_desc["model_revision"] = int(model_revision)

    # ------------------------------------------------------------------ state
    def state(self) -> dict[str, Any]:
        bstate = self.batch_store.state(self.active, self.vocab_store)
        tok_fp = self.tok_binding.get("fingerprint")
        plans = []
        for p in bstate.get("plans") or []:
            plans.append({
                **copy.deepcopy(p),
                "tokenizer_matches_active": p.get("tokenizer_fingerprint") == tok_fp
                if p.get("tokenizer_fingerprint") is not None else None,
            })
        return {
            "ok": True,
            "schema": LOSS_SCHEMA,
            "version": LOSS_VERSION,
            "model": copy.deepcopy(self.model_desc),
            "tokenizer": copy.deepcopy(self.tok_binding),
            "plans": plans,
            "objectives": {
                "supported": list(self.model_desc.get("supported_objectives") or []),
                "default": self.model_desc.get("objective"),
                "modes": list(MODES),
                "empty_batch_policy": "if no included target token has positive weight, main loss is null (no update) and warnings explain why; NaN is never emitted",
                "labels": {
                    "causal": "decoder next-token cross-entropy on shifted labels from the batch preview",
                    "masked": "encoder-only masked-token supervision: supervised shifted targets become masked source positions with their original token as MLM label",
                    "encoder_decoder": "teacher-forced shifted target decoder over the segment prefix; causal source/cross masks inside each isolated document prevent future target leakage",
                },
            },
            "compatibility": {
                "model_tokenizer_compatible": bool(
                    int(self.tok_binding.get("tokenizer_size") or 0) <= min(
                        [v for v in (int(self.model_desc.get("source_vocab_size") or 0),
                                     int(self.model_desc.get("target_vocab_size") or 0)) if v > 0] or [0]
                    )
                ),
                "model_revision": int(self.model_desc.get("model_revision") or 0),
                "tokenizer_fingerprint": self.tok_binding.get("fingerprint"),
                "objective": self.model_desc.get("objective"),
                "note": "trace/evaluate also require the plan tokenizer fingerprint to equal the active tokenizer and all token ids/labels to fit the bound source/target vocabularies",
            },
            "dropout": {
                "supported": bool(self.model_desc.get("dropout_supported")),
                "policy": "eval mode is disabled dropout and consumes no RNG; train mode uses a local seeded generator and exposes masks/counts without touching global torch RNG or batch plan generators",
            },
            "binding": {
                "model_revision": int(self.model_desc.get("model_revision") or 0),
                "state_revision": int(self.state_revision),
                "tokenizer_fingerprint": tok_fp,
                "model_fingerprint": self.model_desc.get("model_fingerprint"),
            },
            "limits": {
                "max_examples": 32,
                "max_sequence_length": BATCHMOD.MAX_SEQ_LEN,
                "perplexity_log_limit": _f(PERPLEXITY_LOG_LIMIT),
            },
            "labels": {
                "authoritative": "loss calculations, stable logsumexp, gradients, masks and objective adaptation are computed in Python/PyTorch",
                "non_consuming": "loss trace uses BatchStore.view_plan (deep-copied preview) and evaluation_rows; it never advances batch sampler/generator state or mutates model weights",
            },
        }

    # --------------------------------------------------------------- validation
    def _resolve_objective(self, raw: Any) -> str:
        if raw is None or raw == "" or raw == "auto":
            return str(self.model_desc["objective"])
        if not isinstance(raw, str) or raw not in OBJECTIVES:
            raise _err("invalid_request", f"objective must be auto or one of {list(OBJECTIVES)}",
                       reason="invalid_objective", field="objective", value=raw)
        supported = self.model_desc.get("supported_objectives") or []
        if raw not in supported:
            raise _err("objective_incompatible",
                       f"objective {raw!r} is incompatible with active model architecture {self.model_desc.get('architecture')!r} (supported: {supported})",
                       status=409, reason="objective_incompatible", objective=raw,
                       model_architecture=self.model_desc.get("architecture"),
                       supported_objectives=supported)
        return raw

    def _validate_model_tokenizer(self) -> None:
        tok_size = int(self.tok_binding.get("tokenizer_size") or 0)
        src_v = int(self.model_desc.get("source_vocab_size") or 0)
        tgt_v = int(self.model_desc.get("target_vocab_size") or 0)
        limit = min(v for v in (src_v, tgt_v) if v > 0) if (src_v > 0 and tgt_v > 0) else max(src_v, tgt_v)
        if limit > 0 and tok_size > limit:
            raise _err("model_tokenizer_mismatch",
                       f"active tokenizer size {tok_size} exceeds model vocabulary size {limit}",
                       status=409, reason="tokenizer_vocab_exceeds_model",
                       tokenizer_size=tok_size, model_vocab_size=limit,
                       source_vocab_size=src_v, target_vocab_size=tgt_v)

    def _validate_binding(self, expected_model_revision: Any) -> None:
        self._validate_model_tokenizer()
        if expected_model_revision is not None:
            if not _is_int(expected_model_revision) or expected_model_revision < 0:
                raise _err("invalid_request", "expected_model_revision must be a non-negative integer",
                           reason="invalid_model_revision", field="expected_model_revision")
            if int(expected_model_revision) != int(self.model_desc.get("model_revision") or 0):
                raise _err("model_revision_changed",
                           f"loss trace was bound to model revision {expected_model_revision} but active revision is {self.model_desc.get('model_revision')}",
                           status=409, reason="model_revision_changed",
                           expected_model_revision=int(expected_model_revision),
                           current_model_revision=int(self.model_desc.get("model_revision") or 0))

    def _load_plan_preview(self, plan_id: Any, expected_revision: Any, expected_binding_fp: Any) -> dict[str, Any]:
        if not isinstance(plan_id, str) or not plan_id.strip():
            raise _err("invalid_request", "plan_id must be a non-empty batch plan id",
                       reason="missing_field", field="plan_id")
        try:
            plan = self.batch_store.view_plan(plan_id, self.corpus_store, self.vocab_store, self.active)
        except BATCHMOD.BatchError as exc:
            raise _err("batch_error", exc.message, status=exc.status,
                       reason=(exc.details or {}).get("reason") or exc.code,
                       batch_error_code=exc.code, batch_details=copy.deepcopy(exc.details or {})) from None
        if expected_revision is not None:
            if not _is_int(expected_revision) or expected_revision < 0:
                raise _err("invalid_request", "expected_plan_revision must be a non-negative integer",
                           reason="invalid_request", field="expected_plan_revision")
            if int(plan.get("revision", 0)) != int(expected_revision):
                raise _err("plan_revision_changed",
                           f"plan revision changed: expected {expected_revision}, current {plan.get('revision')}",
                           status=409, reason="plan_revision_changed",
                           expected_plan_revision=int(expected_revision), current_plan_revision=int(plan.get("revision", 0)))
        if expected_binding_fp is not None:
            if not isinstance(expected_binding_fp, str) or not expected_binding_fp:
                raise _err("invalid_request", "expected_binding_fingerprint must be a non-empty string",
                           reason="invalid_request", field="expected_binding_fingerprint")
            if str(expected_binding_fp) != str(plan.get("binding_fingerprint")):
                raise _err("binding_fingerprint_changed",
                           "batch plan binding fingerprint changed since it was displayed",
                           status=409, reason="binding_fingerprint_changed",
                           expected_binding_fingerprint=str(expected_binding_fp),
                           current_binding_fingerprint=plan.get("binding_fingerprint"))
        if plan.get("stale") or not plan.get("preview"):
            raise _err("stale", "batch plan is stale and cannot be used for loss tracing; create a fresh plan",
                       status=409, reason="plan_stale", stale_reasons=copy.deepcopy(plan.get("stale_reasons") or []))
        # Validate exact tokenizer / model compatibility.
        plan_tok_fp = ((plan.get("binding") or {}).get("tokenizer") or {}).get("fingerprint")
        active_tok_fp = self.tok_binding.get("fingerprint")
        if plan_tok_fp is None or active_tok_fp is None or str(plan_tok_fp) != str(active_tok_fp):
            raise _err("tokenizer_model_mismatch",
                       "batch plan tokenizer does not match the active model tokenizer; recreate the plan against the active tokenizer",
                       status=409, reason="tokenizer_model_mismatch",
                       plan_tokenizer_fingerprint=plan_tok_fp,
                       active_tokenizer_fingerprint=active_tok_fp,
                       plan_tokenizer_source=((plan.get("binding") or {}).get("tokenizer") or {}).get("source"))
        return plan

    # --------------------------------------------------------------- validation of edits
    def _parse_edits(self, body: Mapping[str, Any], objective: str, B: int, L: int,
                     ex_meta: Sequence[Mapping[str, Any]], target_vocab: int) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], float], list[dict[str, Any]]]:
        label_edits: dict[tuple[int, int], int] = {}
        weight_edits: dict[tuple[int, int], float] = {}
        applied: list[dict[str, Any]] = []
        raw_labels = body.get("label_edits")
        raw_weights = body.get("weight_edits")
        # also accept nested edits copy: {"labels": ..., "weights": ...}
        edits_nested = body.get("edits")
        if edits_nested is not None:
            if not isinstance(edits_nested, Mapping):
                raise _err("invalid_request", "edits must be an object with labels/weights lists or maps",
                           reason="invalid_edits")
            for k in edits_nested.keys():
                if str(k) not in ("labels", "weights"):
                    raise _err("invalid_request", "edits only accepts labels and weights",
                               reason="invalid_edits", field=f"edits.{k}")
            if raw_labels is None:
                raw_labels = edits_nested.get("labels")
            if raw_weights is None:
                raw_weights = edits_nested.get("weights")

        def _iter_edit(raw: Any, kind: str):
            if raw is None:
                return
            if isinstance(raw, Mapping):
                for k, v in raw.items():
                    ks = str(k)
                    parts = ks.replace(",", ":").split(":")
                    if len(parts) != 2 or not all(p.strip().lstrip("-").isdigit() for p in parts):
                        raise _err("invalid_request", f"{kind} map keys must be 'example:position'",
                                   reason="invalid_edits", field=kind, key=ks)
                    yield int(parts[0]), int(parts[1]), v
                return
            if isinstance(raw, list):
                for idx, item in enumerate(raw):
                    if not isinstance(item, Mapping):
                        raise _err("invalid_request", f"{kind} entries must be objects with example/position/value",
                                   reason="invalid_edits", field=kind, index=idx)
                    ex = item.get("example", item.get("example_index"))
                    pos = item.get("position", item.get("pos"))
                    val = item.get("value", item.get("label") if kind == "label_edits" else item.get("weight"))
                    if not _is_int(ex) or not _is_int(pos):
                        raise _err("invalid_request", f"{kind}[{idx}] requires integer example and position",
                                   reason="invalid_edits", field=kind, index=idx)
                    yield int(ex), int(pos), val
                return
            raise _err("invalid_request", f"{kind} must be a list or object map", reason="invalid_edits", field=kind)

        def _check_locus(ex: int, pos: int, kind: str) -> dict[str, Any]:
            if ex < 0 or ex >= B:
                raise _err("invalid_request", f"{kind} example index {ex} outside [0, {B})",
                           reason="invalid_edits", field=kind, example=ex)
            if pos < 0 or pos >= L:
                raise _err("invalid_request", f"{kind} position {pos} outside [0, {L})",
                           reason="invalid_edits", field=kind, example=ex, position=pos)
            meta = ex_meta[ex]
            if meta["segment_ids"][pos] < 0:
                raise _err("invalid_request", "cannot edit a padding position",
                           reason="edit_padding_forbidden", field=kind, example=ex, position=pos)
            if objective == "encoder_decoder":
                # last position of each segment has no decoder logits
                if meta.get("no_logit_positions") and pos in meta["no_logit_positions"]:
                    raise _err("invalid_request", "encoder_decoder has no decoder logits at the final position of a segment",
                               reason="edit_no_logit_position", field=kind, example=ex, position=pos)
            return meta

        for ex, pos, val in _iter_edit(raw_labels, "label_edits"):
            _check_locus(ex, pos, "label_edits")
            if not _is_int(val):
                raise _err("invalid_request", "label edits must be integers (-100 ignores, or a valid token id)",
                           reason="invalid_edit_label", example=ex, position=pos, value=val)
            if int(val) != IGNORE_INDEX and not (0 <= int(val) < target_vocab):
                raise _err("invalid_request", f"edited label {val} outside [0, {target_vocab}) or -100 ignore",
                           reason="invalid_edit_label", example=ex, position=pos, value=int(val),
                           target_vocab_size=target_vocab)
            label_edits[(ex, pos)] = int(val)
        for ex, pos, val in _iter_edit(raw_weights, "weight_edits"):
            _check_locus(ex, pos, "weight_edits")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise _err("invalid_request", "weight edits must be finite non-negative numbers",
                           reason="invalid_edit_weight", example=ex, position=pos, value=val)
            w = float(val)
            if not math.isfinite(w) or w < 0.0 or w > 1e9:
                raise _err("invalid_request", "weight edits must be finite numbers in [0, 1e9]",
                           reason="invalid_edit_weight", example=ex, position=pos, value=val)
            weight_edits[(ex, pos)] = w
        for (ex, pos), v in sorted(label_edits.items()):
            applied.append({"kind": "label", "example": ex, "position": pos, "value": v})
        for (ex, pos), v in sorted(weight_edits.items()):
            applied.append({"kind": "weight", "example": ex, "position": pos, "value": v})
        return label_edits, weight_edits, applied

    # --------------------------------------------------------------- objective specs
    def _prepare_examples(self, batch: Mapping[str, Any], objective: str,
                          label_edits: Mapping[tuple[int, int], int],
                          weight_edits: Mapping[tuple[int, int], float],
                          target_vocab: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        examples = list(batch.get("examples") or [])
        input_ids_all = list(batch.get("input_ids") or [])
        labels_all = list(batch.get("labels") or [])
        loss_mask_all = list(batch.get("loss_mask") or [])
        if not examples or not input_ids_all:
            raise _err("empty_batch", "batch preview has no examples", status=409, reason="empty_batch")
        B = len(input_ids_all)
        L = len(input_ids_all[0]) if input_ids_all else 0
        if B != len(examples) or L < 2:
            raise _err("corrupt_batch", "batch preview arrays are inconsistent", status=409, reason="corrupt_batch")
        ex_meta: list[dict[str, Any]] = []
        for e in range(B):
            ex = examples[e]
            ids = [int(v) for v in input_ids_all[e]]
            lbs = [int(v) for v in labels_all[e]]
            lm = [int(v) for v in loss_mask_all[e]]
            if len(ids) != L or len(lbs) != L or len(lm) != L:
                raise _err("corrupt_batch", "batch rows must share one sequence length", status=409, reason="corrupt_batch")
            seg_ids = [int(v) for v in (ex.get("segment_ids") or [-1] * L)]
            pos_ids = [int(v) for v in (ex.get("position_ids") or [0] * L)]
            roles = list(ex.get("roles") or ["padding"] * L)
            ignored = list(ex.get("ignored_reasons") or ["none"] * L)
            if not (len(seg_ids) == len(pos_ids) == len(roles) == len(ignored) == L):
                raise _err("corrupt_batch", "example metadata lengths disagree", status=409, reason="corrupt_batch")
            no_logit = set()
            if objective == "encoder_decoder":
                # last token of every segment has no decoder target
                for q in range(L):
                    if seg_ids[q] >= 0 and (q + 1 >= L or seg_ids[q + 1] != seg_ids[q]):
                        no_logit.add(q)
            ex_meta.append({
                "index": e, "input_ids": ids, "labels": lbs, "loss_mask": lm,
                "segment_ids": seg_ids, "position_ids": pos_ids, "roles": roles,
                "ignored_reasons": ignored, "no_logit_positions": no_logit,
                "source_row_ids": list(ex.get("source_row_ids") or [None] * L),
                "visible_keys": list(ex.get("visible_keys") or [0] * L),
                "attention_mask": list(ex.get("attention_mask") or [0] * L),
                "example": ex,
                "segments": list(ex.get("segments") or []),
            })

        prepared: list[dict[str, Any]] = []
        applied: list[dict[str, Any]] = []
        for meta in ex_meta:
            e = meta["index"]
            L_ = L
            ids = list(meta["input_ids"])
            labels = [IGNORE_INDEX] * L_
            base_mask = [False] * L_
            model_input = list(ids)
            masked_positions: set[int] = set()
            if objective == "causal":
                for p in range(L_):
                    if meta["loss_mask"][p] == 1 and meta["labels"][p] != IGNORE_INDEX and meta["segment_ids"][p] >= 0:
                        labels[p] = int(meta["labels"][p])
                        base_mask[p] = True
            elif objective == "masked":
                mask_id = int(self.model_desc.get("mask_token_id") or 0)
                for p in range(L_):
                    if meta["loss_mask"][p] == 1 and meta["labels"][p] != IGNORE_INDEX:
                        tgt_pos = p + 1
                        # batch labels are shifted: labels[p] is the token at p+1
                        if tgt_pos >= L_ or meta["segment_ids"][p] < 0 or meta["segment_ids"][tgt_pos] != meta["segment_ids"][p]:
                            continue
                        if int(meta["labels"][p]) == int(meta["input_ids"][tgt_pos]):
                            labels[tgt_pos] = int(meta["labels"][p])
                            base_mask[tgt_pos] = True
                            model_input[tgt_pos] = mask_id
                            masked_positions.add(tgt_pos)
            else:  # encoder_decoder
                for p in range(L_):
                    if p in meta["no_logit_positions"] or meta["segment_ids"][p] < 0:
                        continue
                    if meta["loss_mask"][p] == 1 and meta["labels"][p] != IGNORE_INDEX:
                        labels[p] = int(meta["labels"][p])
                        base_mask[p] = True
            base_labels = list(labels)
            base_weights = [1.0 if base_mask[p] else 0.0 for p in range(L_)]
            included = list(base_mask)
            weights = list(base_weights)
            # apply label edits on the in-memory copy
            for p in range(L_):
                key = (e, p)
                if key not in label_edits:
                    continue
                new_labels = int(label_edits[key])
                old_label = labels[p]
                old_base = base_labels[p]
                old_included = included[p]
                if objective == "masked":
                    if new_labels == IGNORE_INDEX:
                        labels[p] = IGNORE_INDEX
                        included[p] = False
                        base_mask[p] = False
                        weights[p] = 0.0
                    else:
                        model_input[p] = int(self.model_desc.get("mask_token_id") or 0)
                        masked_positions.add(p)
                        labels[p] = new_labels
                        included[p] = True
                        base_mask[p] = True
                        if old_base == IGNORE_INDEX:
                            weights[p] = 1.0
                        elif weights[p] == 0.0:
                            weights[p] = 1.0
                else:
                    if new_labels == IGNORE_INDEX:
                        labels[p] = IGNORE_INDEX
                        included[p] = False
                        base_mask[p] = False
                        weights[p] = 0.0
                    else:
                        labels[p] = new_labels
                        included[p] = True
                        base_mask[p] = True
                        if weights[p] == 0.0:
                            weights[p] = 1.0
                applied.append({
                    "kind": "label", "example": e, "position": p,
                    "old_label": old_base if objective != "masked" else old_label,
                    "old_base_label": old_base,
                    "new_label": new_labels,
                    "old_included": bool(old_included),
                    "new_included": bool(included[p]),
                })
            # apply weight edits (never enable a position by itself)
            for p in range(L_):
                key = (e, p)
                if key not in weight_edits:
                    continue
                w = float(weight_edits[key])
                old_w = weights[p] if included[p] and labels[p] != IGNORE_INDEX else 0.0
                if included[p] and labels[p] != IGNORE_INDEX:
                    weights[p] = w
                applied.append({
                    "kind": "weight", "example": e, "position": p,
                    "old_weight": old_w, "new_weight": w,
                    "included": bool(included[p] and labels[p] != IGNORE_INDEX),
                })
            # effective inclusion: included and valid label and weight > 0
            for p in range(L_):
                if (not included[p]) or labels[p] == IGNORE_INDEX or labels[p] < 0 or labels[p] >= target_vocab:
                    weights[p] = 0.0
                    included[p] = False
            if objective == "masked":
                mask_id = int(self.model_desc.get("mask_token_id") or 0)
                if mask_id < 0 or mask_id >= int(self.model_desc.get("source_vocab_size") or 0):
                    raise _err("model_tokenizer_mismatch", "encoder mask token id is outside the source vocabulary",
                               status=409, reason="mask_token_out_of_vocab", mask_token_id=mask_id,
                               source_vocab_size=self.model_desc.get("source_vocab_size"))
            prep = {
                "index": e,
                "inputs": model_input,
                "labels": labels,
                "base_labels": base_labels,
                "included": included,
                "base_mask": list(base_mask),
                "weights": weights,
                "base_weights": base_weights,
                "segment_ids": meta["segment_ids"],
                "position_ids": meta["position_ids"],
                "roles": meta["roles"],
                "ignored_reasons": meta["ignored_reasons"],
                "no_logit_positions": meta["no_logit_positions"],
                "source_row_ids": meta["source_row_ids"],
                "visible_keys": meta["visible_keys"],
                "masked_positions": sorted(masked_positions),
                "meta": meta,
            }
            prepared.append(prep)
        return prepared, [m["meta"] for m in prepared], applied

    # --------------------------------------------------------------- model forwards
    def _forward_segment(self, prep: dict[str, Any], objective: str, seg_positions: list[int],
                         *, use_grad: bool, training: bool, dropout_prob: float | None,
                         dropout_seed: int, dropout_capture: list | None,
                         forward_index: int, moe_capture: list | None,
                         backward_capture: Any = None) -> dict[str, Any]:
        ids = prep["inputs"]
        pos_ids = prep["position_ids"]
        p0, p1 = seg_positions[0], seg_positions[-1] + 1
        seg_tokens = [int(ids[p]) for p in range(p0, p1)]
        seg_pos = [float(pos_ids[p]) for p in range(p0, p1)]
        src_vocab = int(self.model_desc.get("source_vocab_size") or 0)
        for tid in seg_tokens:
            if tid < 0 or tid >= src_vocab:
                raise _err("model_tokenizer_mismatch",
                           f"input token id {tid} is outside model vocabulary [0, {src_vocab})",
                           status=409, reason="token_out_of_vocab", token_id=tid, vocab_size=src_vocab)
        seed_i = (int(dropout_seed) + int(forward_index) * 1000003) & ((1 << 63) - 1)
        if objective == "causal":
            logits_positions = list(range(p0, p1))
            x = torch.tensor([seg_tokens], dtype=torch.long, device="cpu")
            pos_t = torch.tensor(seg_pos, dtype=torch.float32, device="cpu")
            if isinstance(self.model, StateModel):
                out = self.model.forward(x, pos_t, logits="all")
            else:
                kw: dict[str, Any] = {}
                if isinstance(self.model, Model):  # includes GPT2Model
                    kw.update(training=bool(training), dropout_prob=dropout_prob,
                              dropout_seed=seed_i, dropout_capture=dropout_capture)
                if moe_capture is not None and isinstance(self.model, Model):
                    kw["moe_capture"] = moe_capture
                if backward_capture is not None:
                    kw["backward_capture"] = backward_capture
                out = self.model.forward(x, pos_t, logits="all", **kw)
            logits = out.logits[0]  # [n, V]
        elif objective == "masked":
            logits_positions = list(range(p0, p1))
            if not isinstance(self.model, CrossModel):
                raise _err("objective_incompatible", "masked objective requires an encoder-only cross model",
                           status=409, reason="objective_incompatible")
            x = torch.tensor([seg_tokens], dtype=torch.long, device="cpu")
            pos_t = torch.tensor(seg_pos, dtype=torch.float32, device="cpu")
            vis = torch.ones((1, len(seg_tokens)), dtype=torch.bool)
            kw = {}
            if training and dropout_prob and float(dropout_prob) > 0:
                kw["_dropout_state"] = {"training": True, "prob": float(dropout_prob), "seed": seed_i,
                                        "stream": 0, "capture": dropout_capture}
            enc = self.model.forward_encode(
                x, source_visible=vis, source_positions=pos_t, collect=False, **kw,
            )
            logits = enc.logits[0]
        else:  # encoder_decoder
            if len(seg_tokens) < 2:
                return {"p0": p0, "p1": p1, "logits": None, "logits_positions": [], "finite": True, "warnings": []}
            tgt_tokens = seg_tokens[:-1]
            tgt_pos = seg_pos[:-1]
            logits_positions = list(range(p0, p1 - 1))
            if not isinstance(self.model, CrossModel):
                raise _err("objective_incompatible", "encoder_decoder objective requires an encoder-decoder cross model",
                           status=409, reason="objective_incompatible")
            x = torch.tensor([tgt_tokens], dtype=torch.long, device="cpu")
            pos_t = torch.tensor(tgt_pos, dtype=torch.float32, device="cpu")
            vis = torch.ones((1, len(tgt_tokens)), dtype=torch.bool)
            kw = {}
            if training and dropout_prob and float(dropout_prob) > 0:
                kw["_dropout_state"] = {"training": True, "prob": float(dropout_prob), "seed": seed_i,
                                        "stream": 0, "capture": dropout_capture}
            res = self.model.forward_cross(
                x, source_visible=vis, source_positions=pos_t,
                target_ids=x, target_visible=vis, target_positions=pos_t,
                source_causal=True, cross_causal=True, collect=False, **kw,
            )
            logits = res.decoder.logits[0]
        warnings: list[dict[str, Any]] = []
        finite = bool(torch.isfinite(logits).all().item())
        if not finite:
            warnings.append({"code": "nonfinite_logits", "severity": "error",
                             "message": f"non-finite logits encountered in example {prep['index']} positions {p0}..{p1 - 1}"})
        return {"p0": p0, "p1": p1, "logits_positions": logits_positions,
                "logits": logits, "finite": finite, "warnings": warnings}

    # --------------------------------------------------------------- execute trace
    def _execute_trace(self, *, batch: Mapping[str, Any], plan_meta: Mapping[str, Any],
                       objective: str, mode: str, smoothing: float,
                       label_edits: Mapping[tuple[int, int], int],
                       weight_edits: Mapping[tuple[int, int], float],
                       selected_req: Any, include_gradients: bool,
                       gradient_tensors: Any, include_gradient_values: bool,
                       dropout_prob: float | None, dropout_seed: int,
                       binding_kind: str, source_extra: Mapping[str, Any] | None = None,
                       plan_obj: Any = None, return_raw: bool = False,
                       backward_capture: Any = None) -> dict[str, Any]:
        target_vocab = int(self.model_desc.get("target_vocab_size") or 0)
        raw_segments: list[dict[str, Any]] = []
        prepared, ex_meta, applied_edits = self._prepare_examples(batch, objective, label_edits, weight_edits, target_vocab)
        B = len(prepared)
        L = len(prepared[0]["inputs"]) if prepared else 0
        warnings: list[dict[str, Any]] = []
        # validate selected request early
        sel_ex = sel_pos = None
        if selected_req is not None:
            if not isinstance(selected_req, Mapping):
                raise _err("invalid_request", "selected must be an object with example and position",
                           reason="invalid_selected")
            ex = selected_req.get("example", selected_req.get("example_index"))
            pos = selected_req.get("position", selected_req.get("pos"))
            if not _is_int(ex) or not _is_int(pos) or ex < 0 or ex >= B or pos < 0 or pos >= L:
                raise _err("invalid_request", "selected example/position is out of range",
                           reason="invalid_selected", example=ex, position=pos, shape=[B, L])
            if prepared[ex]["segment_ids"][pos] < 0:
                raise _err("invalid_request", "selected position is padding", reason="invalid_selected")
            sel_ex, sel_pos = int(ex), int(pos)
        # token stats containers
        token_rows: list[list[dict[str, Any]]] = []
        for prep in prepared:
            rows = []
            for p in range(L):
                active = bool(prep["included"][p] and prep["labels"][p] != IGNORE_INDEX and prep["weights"][p] > 0.0)
                rows.append({
                    "example": prep["index"], "position": p,
                    "input_id": int(prep["inputs"][p]),
                    "label": int(prep["labels"][p]) if prep["labels"][p] != IGNORE_INDEX else None,
                    "label_raw": int(prep["labels"][p]),
                    "base_label_raw": int(prep["meta"]["labels"][p]),
                    "weight": float(prep["weights"][p]),
                    "base_included": bool(prep["base_mask"][p]),
                    "included": active,
                    "masked_input": p in prep["masked_positions"],
                    "segment_id": int(prep["segment_ids"][p]),
                    "position_id": int(prep["position_ids"][p]),
                    "role": str(prep["roles"][p]),
                    "ignored_reason": str(prep["ignored_reasons"][p]),
                    "nll": None, "smoothed_nll": None, "contribution": None,
                    "weighted_contribution": None,
                    "logsumexp": None, "target_logit": None,
                    "top_prediction": None,
                    "computed": False,
                })
            token_rows.append(rows)
        active_tokens = [(e, p) for e in range(B) for p in range(L) if token_rows[e][p]["included"]]
        active_count = len(active_tokens)
        denominator = float(sum(token_rows[e][p]["weight"] for e, p in active_tokens))
        empty_batch = (active_count == 0) or (denominator <= 0.0)
        selected_auto = False
        if sel_ex is None and active_tokens and not empty_batch:
            sel_ex, sel_pos = active_tokens[0]
            selected_auto = True
        if empty_batch:
            warnings.append({
                "code": "empty_batch_policy", "severity": "warning",
                "message": "no included target token has positive weight: loss is undefined and no update is applied (null instead of NaN)",
                "policy": "null_loss_no_update",
            })
        if active_count and denominator <= 0.0:
            warnings.append({"code": "zero_denominator", "severity": "warning",
                             "message": "all included token weights are zero; weighted mean is undefined under null-loss policy"})
        if mode == "train" and not self.model_desc.get("dropout_supported") and (dropout_prob is None or float(dropout_prob) > 0):
            raise _err("dropout_unsupported", f"train-mode dropout is not supported by active model architecture {self.model_desc.get('architecture')}",
                       status=409, reason="dropout_unsupported")
        use_grad = bool((include_gradients or return_raw) and not empty_batch)
        model_ctx = torch.enable_grad() if use_grad else torch.no_grad()
        start_time = time.time()
        captures: list[dict[str, Any]] = []
        moe_segments: list[dict[str, Any]] = []
        total_num_t = None
        aux_weighted_t = None
        aux_unweighted_t = None
        main_loss_t = None
        selected_detail = None
        any_nonfinite_loss = False
        # count total real input tokens for auxiliary aggregation
        total_real_for_aux = 0
        seg_plan: list[tuple[dict[str, Any], list[int]]] = []
        for prep in prepared:
            # build contiguous runs per segment id >=0
            p = 0
            while p < L:
                if prep["segment_ids"][p] < 0:
                    p += 1
                    continue
                sid = prep["segment_ids"][p]
                start = p
                while p < L and prep["segment_ids"][p] == sid:
                    p += 1
                positions = list(range(start, p))
                # skip if no active token in segment and not selected there
                seg_has_active = any(token_rows[prep["index"]][q]["included"] for q in positions)
                seg_has_sel = sel_ex is not None and sel_ex == prep["index"] and sel_pos in positions
                if not seg_has_active and not seg_has_sel:
                    continue
                if objective != "encoder_decoder":
                    total_real_for_aux += len(positions)
                else:
                    total_real_for_aux += max(0, len(positions) - 1)
                seg_plan.append((prep, positions))
        # If no segments needed but active_count >0 impossible; if empty skip
        with model_ctx:
            if use_grad:
                rg_ctx = _temp_requires_grad(self.model)
            else:
                rg_ctx = contextlib.nullcontext()
            with rg_ctx:
                for fwd_idx, (prep, positions) in enumerate(seg_plan):
                    local_moe: list[Any] = [] if (self.model_desc.get("moe") and isinstance(self.model, Model)) else None
                    seg_drop = captures if (mode == "train" and dropout_prob and float(dropout_prob) > 0) else None
                    if backward_capture is not None:
                        bc_p0, bc_p1 = positions[0], positions[-1] + 1
                        bc_ids = [int(prep["inputs"][q]) for q in range(bc_p0, bc_p1)]
                        backward_capture.begin_forward(
                            forward_index=int(fwd_idx), example_index=int(prep["index"]),
                            objective=objective, mode=mode, positions=[int(q) for q in positions],
                            input_ids=bc_ids, p0=int(bc_p0), p1=int(bc_p1),
                        )
                    try:
                        fw = self._forward_segment(
                            prep, objective, positions, use_grad=use_grad, training=(mode == "train"),
                            dropout_prob=dropout_prob, dropout_seed=dropout_seed,
                            dropout_capture=seg_drop, forward_index=fwd_idx, moe_capture=local_moe,
                            backward_capture=backward_capture,
                        )
                    finally:
                        if backward_capture is not None:
                            backward_capture.end_forward()
                    warnings.extend(fw.get("warnings") or [])
                    logits = fw.get("logits")
                    if logits is None:
                        continue
                    p0 = int(fw["p0"])
                    positions_with_logits = list(fw["logits_positions"])
                    # collect active + selected rows in this segment for vectorized term calculation
                    used_positions: list[int] = []
                    used_labels: list[int] = []
                    used_weights: list[float] = []
                    used_row_refs: list[dict[str, Any]] = []
                    for abs_pos in positions_with_logits:
                        row = token_rows[prep["index"]][abs_pos]
                        if row["included"]:
                            used_positions.append(abs_pos - p0)
                            used_labels.append(int(row["label"]))
                            used_weights.append(float(row["weight"]))
                            used_row_refs.append(row)
                    if used_positions:
                        local_t = torch.tensor(used_positions, dtype=torch.long)
                        rows_t = logits.index_select(0, local_t)  # [N, V]
                        labels_t = torch.tensor(used_labels, dtype=torch.long)
                        weights_t = torch.tensor(used_weights, dtype=torch.float64)
                        terms = token_terms(rows_t, labels_t, smoothing)
                        nll_v = terms["nll"].detach().to("cpu", torch.float64).tolist()
                        smooth_v = terms["smoothed_nll"].detach().to("cpu", torch.float64).tolist()
                        lse_v = terms["logsumexp"].detach().to("cpu", torch.float64).tolist()
                        tlog_v = terms["target_logit"].detach().to("cpu", torch.float64).tolist()
                        # top prediction, target probability and rank per row
                        finite_rows = bool(torch.isfinite(rows_t).all().item())
                        rank_v: list[int] | None = None
                        target_prob_v: list[float | None] | None = None
                        if finite_rows:
                            rows_f64 = rows_t.detach().to("cpu", torch.float64)
                            topvals, topidx = torch.max(rows_f64, dim=-1)
                            lse_t = terms["logsumexp"].detach().to("cpu", torch.float64)
                            target_logits_f = terms["target_logit"].detach().to("cpu", torch.float64)
                            V = int(rows_f64.shape[-1])
                            ar = torch.arange(V, dtype=torch.long)
                            greater = (rows_f64 > target_logits_f[:, None]).sum(dim=-1)
                            equal_lower = ((rows_f64 == target_logits_f[:, None])
                                           & (ar[None, :] < labels_t.to("cpu")[:, None])).sum(dim=-1)
                            ranks = (1 + greater + equal_lower).to(torch.int64).tolist()
                            rank_v = [int(x) for x in ranks]
                            target_prob_v = [float(x) if math.isfinite(float(x)) else None
                                             for x in torch.exp(target_logits_f - lse_t).tolist()]
                        else:
                            topvals = topidx = None
                        for j, row in enumerate(used_row_refs):
                            nll_val = nll_v[j]
                            sm_val = smooth_v[j]
                            lse_val = lse_v[j]
                            tlog_val = tlog_v[j]
                            w = float(row["weight"])
                            contrib = w * sm_val
                            row.update({
                                "computed": True,
                                "nll": _f(nll_val), "smoothed_nll": _f(sm_val),
                                "logsumexp": _f(lse_val), "target_logit": _f(tlog_val),
                                "contribution": _f(sm_val),
                                "weighted_contribution": _f(contrib),
                                "weighted_numerator": _f(contrib),
                                "target_probability": (target_prob_v[j] if target_prob_v is not None else None),
                                "target_rank": (rank_v[j] if rank_v is not None else None),
                            })
                            if topidx is not None:
                                tid_top = int(topidx[j].item())
                                info_top = token_text(self.tok, tid_top)
                                row["top_prediction"] = {
                                    "id": tid_top, "piece": info_top["piece"], "text": info_top["text"],
                                    "prob": _f(torch.exp(topvals[j] - lse_val)) if math.isfinite(lse_val) else None,
                                }
                            if not math.isfinite(sm_val) or not math.isfinite(contrib):
                                any_nonfinite_loss = True
                                warnings.append({"code": "nonfinite_token_loss", "severity": "error",
                                                 "message": f"non-finite loss at example {row['example']} position {row['position']}",
                                                 "example": row["example"], "position": row["position"]})
                        # differentiable reduction tensor for this segment
                        denom_seg = float(sum(used_weights))
                        seg_nll_sum = (weights_t * terms["smoothed_nll"]).sum()
                        if return_raw or backward_capture is not None:
                            raw_segments.append({
                                "forward_index": int(fwd_idx),
                                "example_index": int(prep["index"]),
                                "p0": int(p0),
                                "positions_with_logits": list(positions_with_logits),
                                "used_positions": list(used_positions),
                                "abs_positions": [int(p0 + i) for i in used_positions],
                                "labels": list(used_labels),
                                "weights": list(used_weights),
                                "rows_t": rows_t,
                                "smoothed_nll_t": terms["smoothed_nll"],
                                "seg_sum_t": seg_nll_sum,
                                "weights_t": weights_t,
                                "labels_t": labels_t,
                                "objective": objective,
                                "smoothing": float(smoothing),
                                "denominator": float(denominator),
                            })
                        if use_grad:
                            if total_num_t is None:
                                total_num_t = seg_nll_sum
                            else:
                                total_num_t = total_num_t + seg_nll_sum
                        else:
                            if total_num_t is None:
                                total_num_t = float(seg_nll_sum.detach().item())
                            else:
                                total_num_t = float(total_num_t) + float(seg_nll_sum.detach().item())
                    # selected row trace from this segment
                    if sel_ex is not None and sel_ex == prep["index"] and sel_pos in positions_with_logits:
                        row = token_rows[sel_ex][sel_pos]
                        local_i = sel_pos - p0
                        selected_detail = _row_trace(
                            logits[local_i], row["label"] if row["label"] is not None else (int(prep["labels"][sel_pos]) if prep["labels"][sel_pos] >= 0 else None),
                            float(row["weight"]), denominator if denominator > 0 else 0.0,
                            smoothing, self.tok,
                        )
                        selected_detail.update({
                            "example": sel_ex, "position": sel_pos,
                            "auto_selected": bool(selected_auto),
                            "input_id": int(prep["inputs"][sel_pos]),
                            "input": token_text(self.tok, int(prep["inputs"][sel_pos])),
                            "label": row["label"], "label_raw": int(prep["labels"][sel_pos]),
                            "included": bool(row["included"]),
                            "base_label_raw": int(prep["meta"]["labels"][sel_pos]),
                            "role": row["role"], "segment_id": row["segment_id"],
                            "position_id": row["position_id"],
                            "masked_input": bool(row["masked_input"]),
                            "ignored_reason": row["ignored_reason"],
                        })
                    # MoE auxiliary losses for this isolated forward
                    if local_moe:
                        frac = (len(positions) / total_real_for_aux) if total_real_for_aux > 0 else 0.0
                        for cap in local_moe:
                            aw = cap.get("aux_weighted")
                            au = cap.get("aux_unweighted")
                            if isinstance(aw, torch.Tensor):
                                if use_grad:
                                    term = aw * frac
                                    aux_weighted_t = term if aux_weighted_t is None else aux_weighted_t + term
                                else:
                                    val = float(aw.detach().item()) * frac
                                    aux_weighted_t = val if aux_weighted_t is None else float(aux_weighted_t) + val
                            elif isinstance(aw, (int, float)):
                                val = float(aw) * frac
                                aux_weighted_t = val if aux_weighted_t is None else float(aux_weighted_t) + val
                            if isinstance(au, torch.Tensor):
                                if use_grad:
                                    term_u = au * frac
                                    aux_unweighted_t = term_u if aux_unweighted_t is None else aux_unweighted_t + term_u
                                else:
                                    val = float(au.detach().item()) * frac
                                    aux_unweighted_t = val if aux_unweighted_t is None else float(aux_unweighted_t) + val
                            elif isinstance(au, (int, float)):
                                val = float(au) * frac
                                aux_unweighted_t = val if aux_unweighted_t is None else float(aux_unweighted_t) + val
                            moe_segments.append({
                                "layer": cap.get("layer"), "weight_fraction": _f(frac),
                                "aux_unweighted": _f(cap.get("aux_unweighted")),
                                "aux_weight": _f(cap.get("aux_weight")),
                                "aux_weighted": _f(cap.get("aux_weighted")),
                                "num_experts": cap.get("num_experts"),
                                "counts": copy.deepcopy(cap.get("counts")),
                            })
        # compute loss tensor / reductions
        if use_grad and total_num_t is not None:
            seg_mean_t = total_num_t / denominator
            if aux_weighted_t is not None:
                total_loss_t = seg_mean_t + aux_weighted_t
            else:
                total_loss_t = seg_mean_t
        else:
            seg_mean_t = None
            total_loss_t = None
        if empty_batch or total_num_t is None:
            main_loss = None
            aux_unweighted_val = None
            aux_weighted_val = None
            total_loss = None
        else:
            main_loss_raw = float(total_num_t.detach().item()) / denominator if isinstance(total_num_t, torch.Tensor) else float(total_num_t) / denominator
            main_loss = main_loss_raw
            aux_unweighted_raw = None
            aux_weighted_raw = None
            if isinstance(aux_unweighted_t, torch.Tensor):
                aux_unweighted_raw = float(aux_unweighted_t.detach().item())
            elif aux_unweighted_t is not None:
                aux_unweighted_raw = float(aux_unweighted_t)
            if isinstance(aux_weighted_t, torch.Tensor):
                aux_weighted_raw = float(aux_weighted_t.detach().item())
            elif aux_weighted_t is not None:
                aux_weighted_raw = float(aux_weighted_t)
            aux_unweighted_val = _f(aux_unweighted_raw)
            aux_weighted_val = _f(aux_weighted_raw)
            total_loss_raw = main_loss_raw + (aux_weighted_raw or 0.0)
            total_loss = _f(total_loss_raw)
            if not math.isfinite(main_loss_raw) or not math.isfinite(total_loss_raw):
                any_nonfinite_loss = True
                warnings.append({"code": "nonfinite_total_loss", "severity": "error",
                                 "message": "total loss is non-finite; no update should be applied",
                                 "main_loss_raw": _raw_float_label(main_loss_raw),
                                 "total_loss_raw": _raw_float_label(total_loss_raw)})
                total_loss = None
                main_loss = _f(main_loss_raw)
        # sum contributions for display
        numerator = 0.0
        for e, p in active_tokens:
            val = token_rows[e][p].get("weighted_numerator")
            if val is not None:
                numerator += float(val)
        numerator_f = _f(numerator)
        # perplexity overflow-safe
        perplexity = None
        perplexity_overflow = False
        perplexity_underflow = False
        perplexity_display = "undefined"
        if total_loss is not None:
            if total_loss > PERPLEXITY_LOG_LIMIT:
                perplexity_overflow = True
                perplexity_display = "overflow (>1e308)"
                warnings.append({"code": "perplexity_overflow", "severity": "warning",
                                 "message": "exp(total loss) exceeds float64 range; perplexity shown as overflow instead of Infinity",
                                 "total_loss": total_loss, "log_limit": _f(PERPLEXITY_LOG_LIMIT)})
            elif total_loss < -745.0:
                perplexity = 0.0
                perplexity_underflow = True
                perplexity_display = "underflow (0)"
            else:
                try:
                    val = float(math.exp(total_loss))
                    if math.isfinite(val):
                        perplexity = val
                        perplexity_display = _fmt_num(val, 6)
                    else:
                        perplexity_overflow = True
                        perplexity_display = "overflow (>1e308)"
                except OverflowError:
                    perplexity_overflow = True
                    perplexity_display = "overflow (>1e308)"
        # build examples summary + worst ranking
        examples_out: list[dict[str, Any]] = []
        for e in range(B):
            rows = token_rows[e]
            inc = [r for r in rows if r["included"]]
            if inc:
                num = sum(float(r.get("weighted_numerator") or 0.0) for r in inc)
                den = sum(float(r["weight"]) for r in inc)
                mean = _f(num / den) if den > 0 else None
                worst = max(inc, key=lambda r: float(r.get("smoothed_nll") or -math.inf) if r.get("smoothed_nll") is not None else -math.inf)
                sum_num = _f(num)
            else:
                mean = None
                den = 0.0
                worst = None
                sum_num = None
            examples_out.append({
                "index": e,
                "row_ids": list((batch.get("examples") or [{}])[e].get("row_ids") or []) if e < len(batch.get("examples") or []) else [],
                "role_counts": copy.deepcopy((batch.get("examples") or [{}])[e].get("role_summary") or {}) if e < len(batch.get("examples") or []) else {},
                "included_tokens": len(inc),
                "effective_count": _f(den),
                "mean_loss": mean,
                "sum_weighted_loss": sum_num,
                "worst_position": int(worst["position"]) if worst else None,
                "worst_token_loss": _f(worst.get("smoothed_nll")) if worst else None,
                "batch_supervised_count": int((batch.get("supervised_counts") or [0] * B)[e]) if e < len(batch.get("supervised_counts") or []) else 0,
                "tokens": rows,
            })
        ranked = sorted(
            [ex for ex in examples_out if ex["mean_loss"] is not None],
            key=lambda ex: (-float(ex["mean_loss"]), int(ex["index"])),
        )
        worst_examples = [
            {"index": ex["index"], "row_ids": ex["row_ids"], "mean_loss": ex["mean_loss"],
             "effective_count": ex["effective_count"], "worst_position": ex["worst_position"],
             "worst_token_loss": ex["worst_token_loss"]}
            for ex in ranked[:5]
        ]
        if selected_detail is None:
            selected_detail = {
                "available": False, "reason": "no_selected_token" if not empty_batch else "empty_batch",
                "note": "select a heatmap cell to trace one token" if not empty_batch else "empty batch: no included target token to trace",
                "auto_selected": False,
            }
        # dropout summary
        dropout_sites: list[dict[str, Any]] = []
        if mode == "train" and dropout_prob and float(dropout_prob) > 0:
            # aggregate captures by site/layer/seed? Keep individual forward sites bounded
            for idx, cap in enumerate(captures[:MAX_DISPLAY_ROWS]):
                item = copy.deepcopy(cap)
                item["sequence_forward"] = idx
                dropout_sites.append(_json_sanitize(item))
        dropout_payload = {
            "mode": mode,
            "applied": bool(mode == "train" and dropout_prob is not None and float(dropout_prob) > 0),
            "prob": _f(dropout_prob) if mode == "train" else 0.0,
            "configured_prob": _f(dropout_prob),
            "seed": int(dropout_seed),
            "sites": dropout_sites,
            "mask_note": (
                "train mode applies scalar dropout with a local seeded generator; capture records per-token keep fractions and selected token mask previews"
                if mode == "train" and dropout_prob and float(dropout_prob) > 0
                else "eval mode (or dropout_prob=0) is disabled dropout; no RNG is consumed"
            ),
        }
        # gradients
        gradients_payload = None
        if include_gradients:
            if empty_batch or total_loss_t is None:
                gradients_payload = {
                    "requested": True, "computed": False, "reason": "empty_batch_policy",
                    "note": "no included target token: no gradient is computed and no update is applied",
                }
            else:
                params = getattr(self.model, "W", {}) or {}
                if gradient_tensors is None:
                    names = sorted(params.keys())
                else:
                    if not isinstance(gradient_tensors, list) or not all(isinstance(n, str) for n in gradient_tensors):
                        raise _err("invalid_request", "gradient_tensors must be a list of tensor names",
                                   reason="invalid_gradient_tensors")
                    names = []
                    for n in gradient_tensors:
                        if n not in params:
                            raise _err("invalid_request", f"unknown tensor {n!r}", reason="unknown_tensor", tensor=n)
                        if n not in names:
                            names.append(n)
                try:
                    tensors = [params[n] for n in names]
                    with torch.enable_grad(), _temp_requires_grad(self.model):
                        grads = torch.autograd.grad(total_loss_t, tensors, allow_unused=True) if tensors else ()
                    entries = []
                    total_norm_sq = 0.0
                    all_finite = True
                    total_numel = 0
                    for n, g in zip(names, grads):
                        p = params[n]
                        numel = int(p.numel())
                        total_numel += numel
                        if g is None:
                            entries.append({
                                "name": n, "shape": list(p.shape), "numel": numel,
                                "used": False, "finite": None, "norm": 0.0, "max_abs": 0.0,
                            })
                            continue
                        gd = g.detach().to("cpu", torch.float64)
                        finite = bool(torch.isfinite(gd).all().item())
                        all_finite = all_finite and finite
                        norm = float(torch.linalg.vector_norm(gd).item()) if finite else None
                        max_abs = float(torch.max(torch.abs(gd)).item()) if gd.numel() and finite else (0.0 if gd.numel() == 0 else None)
                        if norm is not None:
                            total_norm_sq += norm * norm
                        entry = {
                            "name": n, "shape": list(p.shape), "numel": numel,
                            "used": True, "finite": finite, "norm": _f(norm), "max_abs": _f(max_abs),
                            "norm_raw": _raw_float_label(norm),
                        }
                        if include_gradient_values and numel <= 2048:
                            entry["value"] = _json_sanitize(gd.tolist())
                        else:
                            entry["value_omitted"] = True
                            entry["value_note"] = "values omitted above 2048 elements" if include_gradient_values else "values not requested"
                        entries.append(entry)
                    total_norm = math.sqrt(total_norm_sq) if all_finite else None
                    gradients_payload = {
                        "requested": True, "computed": True,
                        "tensors": entries,
                        "tensor_count": len(entries),
                        "total_numel": total_numel,
                        "total_norm": _f(total_norm),
                        "all_finite": bool(all_finite),
                        "note": "torch.autograd.grad on the exact differentiable loss; weights, grads and optimizer state are not modified",
                    }
                except Exception as exc:
                    gradients_payload = {
                        "requested": True, "computed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "note": "gradient computation failed; loss trace above is unchanged",
                    }
                    warnings.append({"code": "gradient_failure", "severity": "warning",
                                     "message": f"gradient computation failed: {type(exc).__name__}"})
        # binding + plan metadata
        batch_index = batch.get("batch_index")
        plan_revision = plan_meta.get("plan_revision")
        binding_fp = plan_meta.get("binding_fingerprint")
        binding = {
            "kind": binding_kind,
            "plan_id": plan_meta.get("plan_id"),
            "plan_revision": plan_revision,
            "binding_fingerprint": binding_fp,
            "model_revision": int(self.model_desc.get("model_revision") or 0),
            "model_fingerprint": self.model_desc.get("model_fingerprint"),
            "tokenizer_fingerprint": self.tok_binding.get("fingerprint"),
            "tokenizer_source": self.tok_binding.get("source"),
            "objective": objective,
            "architecture": self.model_desc.get("architecture"),
            "batch_index": batch_index,
            "dataset": copy.deepcopy(plan_obj.get("binding", {}).get("dataset")) if isinstance(plan_obj, Mapping) else copy.deepcopy(plan_meta.get("dataset")),
            "tokenizer": copy.deepcopy(plan_obj.get("binding", {}).get("tokenizer")) if isinstance(plan_obj, Mapping) else copy.deepcopy(plan_meta.get("tokenizer")),
            "labels": {
                "authoritative": "loss, logits statistics, gradients and reductions are computed in Python/PyTorch from the bound batch preview and active model",
                "bound": "displayed values bind plan_id, plan_revision, binding_fingerprint, model_revision and active tokenizer fingerprint",
                "derived": "token strings/pieces, top-logit labels, worst-example ordering and formatted displays are derived read-only views",
            },
        }
        if source_extra:
            binding.update(copy.deepcopy(dict(source_extra)))
        # token text lookup for UI
        ids_for_text: list[int] = []
        for rows in token_rows:
            for r in rows:
                ids_for_text.append(int(r["input_id"]))
                if r["label"] is not None:
                    ids_for_text.append(int(r["label"]))
                if r["base_label_raw"] >= 0:
                    ids_for_text.append(int(r["base_label_raw"]))
        vocab_used = _row_tokens(self.tok, ids_for_text)
        # augment token rows with token info text for display
        for rows in token_rows:
            for r in rows:
                ii = vocab_used.get(str(r["input_id"])) or {}
                r["input_piece"] = ii.get("piece", "")
                r["input_text"] = ii.get("text", "")
                if r["label"] is not None:
                    ti = vocab_used.get(str(r["label"])) or {}
                    r["label_piece"] = ti.get("piece", "")
                    r["label_text"] = ti.get("text", "")
                else:
                    r["label_piece"] = ""
                    r["label_text"] = ""
        total_raw = total_loss
        main_raw = main_loss
        payload = {
            "ok": True,
            "schema": LOSS_SCHEMA,
            "version": LOSS_VERSION,
            "kind": "loss_trace",
            "binding": binding,
            "model": copy.deepcopy(self.model_desc),
            "objective": {
                "mode": objective,
                "arch_mode": self.model_desc.get("arch_mode"),
                "label_rule": {
                    "causal": "logits[t] predicts batch.labels[t] (already shifted next token); mask = batch.loss_mask",
                    "masked": "encoder MLM: every supervised shifted batch target becomes a masked source token at its target position; label = original token",
                    "encoder_decoder": "teacher-forced decoder inputs = segment prefix tokens[:-1]; labels = batch.labels at those positions; source/cross causal masks inside each document prevent target leakage",
                }[objective],
                "document_isolation": "every example segment is forwarded separately with its own position ids; padding is never forwarded and cross-document attention is impossible",
                "mask_semantics": {
                    "included": "batch loss mask / objective mask AND valid label AND positive weight",
                    "label_edit": "edits labels on a copy; a valid edited label enables that real non-padding position (masked objective masks its input)",
                    "weight_edit": "sets token weight on a copy; zero weight excludes token from numerator and denominator",
                    "ignore_index": IGNORE_INDEX,
                },
            },
            "config": {
                "mode": mode,
                "objective": objective,
                "smoothing": float(smoothing),
                "dropout_prob": _f(dropout_prob) if mode == "train" else 0.0,
                "dropout_seed": int(dropout_seed),
                "include_gradients": bool(include_gradients),
            },
            "batch": {
                "plan_id": plan_meta.get("plan_id"),
                "plan_revision": plan_revision,
                "binding_fingerprint": binding_fp,
                "batch_index": batch_index,
                "shape": [B, L],
                "epoch": batch.get("epoch"),
                "batch_in_epoch": batch.get("batch_in_epoch"),
                "partial": bool(batch.get("partial")),
                "ends_epoch": bool(batch.get("ends_epoch")),
                "batch_supervised_count": int(batch.get("supervised_count") or 0),
                "batch_effective_token_budget": batch.get("effective_token_budget"),
                "source": binding_kind,
            },
            "reduction": {
                "numerator": numerator_f,
                "denominator": _f(denominator),
                "effective_count": _f(denominator),
                "active_count": active_count,
                "token_count": active_count,
                "main_loss": _f(main_raw),
                "main_loss_display": _fmt_num(main_raw) if main_raw is not None else "undefined (empty batch)",
                "aux_loss_unweighted": aux_unweighted_val,
                "aux_loss_weighted": aux_weighted_val,
                "total_loss": _f(total_raw),
                "total_loss_display": _fmt_num(total_raw) if total_raw is not None else "undefined (empty batch)",
                "perplexity": _f(perplexity) if perplexity is not None else None,
                "perplexity_display": perplexity_display,
                "perplexity_overflow": bool(perplexity_overflow),
                "perplexity_underflow": bool(perplexity_underflow),
                "formula": "main = Σ_i w_i·ℓ_smooth_i / Σ_i w_i; total = main + Σ_layers aux_weighted; perplexity = exp(total)",
                "stages": [
                    {"stage": "token_sum", "label": "Weighted numerator", "formula": "Σ_i w_i·ℓ_i", "value": numerator_f,
                     "display": _fmt_num(numerator_f) if numerator_f is not None else "undefined"},
                    {"stage": "denominator", "label": "Effective count (denominator)", "formula": "Σ_i w_i", "value": _f(denominator),
                     "display": _fmt_num(denominator)},
                    {"stage": "main", "label": "Main loss", "formula": "numerator / denominator", "value": _f(main_raw),
                     "display": _fmt_num(main_raw) if main_raw is not None else "undefined"},
                    {"stage": "aux", "label": "Auxiliary losses", "formula": "Σ layerseq aux_weighted",
                     "value": aux_weighted_val, "display": _fmt_num(aux_weighted_val) if aux_weighted_val is not None else "none"},
                    {"stage": "total", "label": "Total loss", "formula": "main + aux", "value": _f(total_raw),
                     "display": _fmt_num(total_raw) if total_raw is not None else "undefined"},
                    {"stage": "perplexity", "label": "Perplexity", "formula": "exp(total)", "value": _f(perplexity),
                     "display": perplexity_display},
                ],
                "finite": {
                    "total_loss_finite": bool(total_loss is not None and math.isfinite(float(total_loss)) and not any_nonfinite_loss),
                    "main_loss_finite": bool(main_loss is not None and math.isfinite(float(main_loss)) and not any_nonfinite_loss),
                    "any_nonfinite_token_loss": bool(any_nonfinite_loss),
                },
            },
            "empty_batch": {
                "is_empty": bool(empty_batch),
                "policy": "null_loss_no_update",
                "message": ("No included target token with positive weight: loss is undefined and no update is applied (null shown, never NaN)."
                            if empty_batch else "At least one included target token contributes to the reduction."),
            },
            "finite_warnings": warnings,
            "heatmap": [[
                (token_rows[e][p]["smoothed_nll"] if token_rows[e][p]["included"] and token_rows[e][p]["computed"] else None)
                for p in range(L)
            ] for e in range(B)],
            "weight_map": [[float(token_rows[e][p]["weight"]) for p in range(L)] for e in range(B)],
            "examples": examples_out,
            "worst_examples": worst_examples,
            "selected": _json_sanitize(selected_detail),
            "dropout": dropout_payload,
            "auxiliary": {
                "available": bool(self.model_desc.get("moe")),
                "layers_detected": len(moe_segments),
                "raw_unweighted_sum": aux_unweighted_val,
                "weighted_sum": aux_weighted_val,
                "segments": moe_segments[:128],
                "note": "MoE auxiliary load-balance losses are collected from real forward captures; across isolated document forwards they are aggregated weighted by real token fraction",
            },
            "edits": {
                "applied": applied_edits,
                "copy_only": True,
                "note": "edits are applied to an in-memory copy of labels/weights for this response; stored plan state, preview labels, weights and model weights are unchanged",
            },
            "gradients": gradients_payload,
            "vocab_used": vocab_used,
            "timing": {"seconds": round(time.time() - start_time, 4)},
            "labels": {
                "authoritative": "all losses, stable logsumexp, masks, gradients, auxiliary terms and reductions are computed in Python/PyTorch",
                "derived": "token text/pieces, top predictions, worst-example ordering and formatted numbers are derived displays",
                "non_consuming": "trace uses a deep-copied BatchStore preview; plan cursor/sampler/generator state and model weights are not modified",
            },
        }
        raw_payload = None
        if return_raw:
            raw_payload = {
                "main_loss_tensor": seg_mean_t,
                "total_loss_tensor": total_loss_t,
                "numerator_tensor": total_num_t if isinstance(total_num_t, torch.Tensor) else None,
                "aux_weighted_tensor": aux_weighted_t if isinstance(aux_weighted_t, torch.Tensor) else None,
                "aux_unweighted_tensor": aux_unweighted_t if isinstance(aux_unweighted_t, torch.Tensor) else None,
                "denominator": float(denominator),
                "effective_count": float(denominator),
                "objective": objective,
                "prepared": prepared,
                "token_rows": token_rows,
                "segments": raw_segments,
                "model": self.model,
                "gradients_were_built": bool(use_grad),
            }
        safe = _json_sanitize(payload)
        if raw_payload is not None:
            safe["_raw"] = raw_payload
        return safe

    # ------------------------------------------------------------------ trace
    _TRACE_FIELDS = {
        "plan_id", "expected_plan_revision", "expected_binding_fingerprint",
        "expected_model_revision", "objective", "mode", "dropout_prob",
        "dropout_seed", "smoothing", "selected", "label_edits", "weight_edits",
        "edits", "include_gradients", "gradient_tensors", "include_gradient_values",
        "compare_eval",
    }

    def _parse_trace_args(self, body: Mapping[str, Any], objective: str, plan: Mapping[str, Any]) -> dict[str, Any]:
        B = len((plan.get("preview") or {}).get("input_ids") or [])
        L = len(((plan.get("preview") or {}).get("input_ids") or [[]])[0])
        target_vocab = int(self.model_desc.get("target_vocab_size") or 0)
        mode_raw = body.get("mode", "eval")
        if not isinstance(mode_raw, str) or mode_raw not in MODES:
            raise _err("invalid_request", "mode must be 'train' or 'eval'", reason="invalid_mode", field="mode")
        mode = mode_raw
        smoothing_raw = body.get("smoothing", 0.0)
        if isinstance(smoothing_raw, bool) or not isinstance(smoothing_raw, (int, float)):
            raise _err("invalid_request", "smoothing must be a finite number in [0, 1)", reason="invalid_smoothing")
        smoothing = float(smoothing_raw)
        if not math.isfinite(smoothing) or smoothing < 0.0 or smoothing >= 1.0:
            raise _err("invalid_request", "smoothing must be a finite number in [0, 1)", reason="invalid_smoothing",
                       field="smoothing", value=smoothing_raw)
        seed_raw = body.get("dropout_seed", 0)
        if not _is_int(seed_raw) or seed_raw < 0:
            raise _err("invalid_request", "dropout_seed must be a non-negative integer", reason="invalid_dropout_seed")
        dropout_seed = int(seed_raw)
        dp_raw = body.get("dropout_prob", None)
        dropout_prob: float | None = None
        if dp_raw is not None:
            if isinstance(dp_raw, bool) or not isinstance(dp_raw, (int, float)):
                raise _err("invalid_request", "dropout_prob must be a finite number in [0, 1)", reason="invalid_dropout_prob")
            dp = float(dp_raw)
            if not math.isfinite(dp) or dp < 0.0 or dp >= 1.0:
                raise _err("invalid_request", "dropout_prob must be a finite number in [0, 1)", reason="invalid_dropout_prob")
            dropout_prob = dp
        if mode == "train" and dropout_prob is None:
            # fall back to configured dropout probability if any, else 0
            cfg = getattr(self.model, "cfg", {}) if isinstance(getattr(self.model, "cfg", None), Mapping) else {}
            vals = []
            for k in ("attention_dropout", "resid_pdrop", "embd_pdrop", "dropout"):
                v = cfg.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    vals.append(float(v))
            dropout_prob = max(vals) if vals else 0.0
        if mode == "train" and dropout_prob and float(dropout_prob) > 0 and not self.model_desc.get("dropout_supported"):
            raise _err("dropout_unsupported", f"dropout is not supported by active model architecture {self.model_desc.get('architecture')}",
                       status=409, reason="dropout_unsupported")
        ex_meta = []
        preview = plan.get("preview") or {}
        for e, ex in enumerate(preview.get("examples") or []):
            ex_meta.append({
                "segment_ids": [int(v) for v in (ex.get("segment_ids") or [-1] * L)],
                "no_logit_positions": ({p for p in range(L) if int((ex.get("segment_ids") or [-1] * L)[p]) >= 0 and (p + 1 >= L or int((ex.get("segment_ids") or [-1] * L)[p + 1]) != int((ex.get("segment_ids") or [-1] * L)[p]))} if objective == "encoder_decoder" else set()),
            })
        label_edits, weight_edits, applied = self._parse_edits(body, objective, B, L, ex_meta, target_vocab)
        include_gradients = bool(body.get("include_gradients", False))
        if not isinstance(body.get("include_gradients", False), bool):
            raise _err("invalid_request", "include_gradients must be a boolean", reason="invalid_request")
        include_vals = body.get("include_gradient_values", True)
        if not isinstance(include_vals, bool):
            raise _err("invalid_request", "include_gradient_values must be a boolean", reason="invalid_request")
        compare_eval = body.get("compare_eval", False)
        if not isinstance(compare_eval, bool):
            raise _err("invalid_request", "compare_eval must be a boolean", reason="invalid_request")
        return {
            "mode": mode, "smoothing": smoothing, "dropout_seed": dropout_seed,
            "dropout_prob": dropout_prob, "label_edits": label_edits,
            "weight_edits": weight_edits, "selected": body.get("selected"),
            "include_gradients": include_gradients,
            "gradient_tensors": body.get("gradient_tensors"),
            "include_gradient_values": include_vals, "compare_eval": compare_eval,
        }

    def trace(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = _check_body(body, self._TRACE_FIELDS, required={"plan_id"})
        self._validate_binding(body.get("expected_model_revision"))
        objective = self._resolve_objective(body.get("objective"))
        plan = self._load_plan_preview(body.get("plan_id"), body.get("expected_plan_revision"),
                                       body.get("expected_binding_fingerprint"))
        args = self._parse_trace_args(body, objective, plan)
        plan_meta = {
            "plan_id": plan.get("plan_id"),
            "plan_revision": int(plan.get("revision", 0)),
            "binding_fingerprint": plan.get("binding_fingerprint"),
        }
        out = self._execute_trace(
            batch=plan["preview"], plan_meta=plan_meta, objective=objective,
            mode=args["mode"], smoothing=args["smoothing"],
            label_edits=args["label_edits"], weight_edits=args["weight_edits"],
            selected_req=args["selected"], include_gradients=args["include_gradients"],
            gradient_tensors=args["gradient_tensors"],
            include_gradient_values=args["include_gradient_values"],
            dropout_prob=args["dropout_prob"], dropout_seed=args["dropout_seed"],
            binding_kind="batch", plan_obj=plan,
        )
        if args["compare_eval"] and args["mode"] == "train":
            eval_out = self._execute_trace(
                batch=plan["preview"], plan_meta=plan_meta, objective=objective,
                mode="eval", smoothing=args["smoothing"],
                label_edits=args["label_edits"], weight_edits=args["weight_edits"],
                selected_req=args["selected"], include_gradients=False,
                gradient_tensors=None, include_gradient_values=False,
                dropout_prob=None, dropout_seed=args["dropout_seed"],
                binding_kind="batch", plan_obj=plan,
            )
            tr, er = out["reduction"], eval_out["reduction"]
            diffs = []
            for e in range(len(out["heatmap"])):
                for p in range(len(out["heatmap"][e])):
                    a, b = out["heatmap"][e][p], eval_out["heatmap"][e][p]
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        diffs.append(abs(float(a) - float(b)))
            out["eval_comparison"] = {
                "mode": "eval",
                "total_loss": er["total_loss"],
                "main_loss": er["main_loss"],
                "perplexity": er["perplexity"],
                "total_delta_train_minus_eval": _f((tr["total_loss"] - er["total_loss"]) if tr["total_loss"] is not None and er["total_loss"] is not None else None),
                "max_token_loss_abs_delta": _f(max(diffs)) if diffs else None,
                "dropout_applied_in_eval": False,
                "dropout_applied_in_train": bool(out["dropout"]["applied"]),
                "note": "eval mode disabling dropout; both runs use the same batch preview; no RNG state is advanced",
            }
        return out

    def recompute(self, body: Mapping[str, Any]) -> dict[str, Any]:
        out = self.trace(body)
        out["kind"] = "loss_recompute"
        out["recompute"] = {
            "copy_only": True,
            "edits_applied": len(out.get("edits", {}).get("applied") or []),
            "stored_state_unchanged": True,
            "note": "recomputed from a copy of labels/weights; batch plan revision and state are unchanged",
        }
        return out

    # --------------------------------------------------------------- held-out evaluation
    _EVALUATE_ALLOWED = {
        "dataset_id", "expected_revision", "plan_id", "expected_plan_revision",
        "expected_binding_fingerprint", "expected_model_revision", "config",
        "split", "objective", "mode", "dropout_prob", "dropout_seed", "smoothing",
        "selected", "label_edits", "weight_edits", "edits", "include_gradients",
        "gradient_tensors", "include_gradient_values", "max_examples",
    }

    def evaluate(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = _check_body(body, self._EVALUATE_ALLOWED, required={"dataset_id"})
        self._validate_binding(body.get("expected_model_revision"))
        objective = self._resolve_objective(body.get("objective"))
        dataset_id = body.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise _err("invalid_request", "dataset_id must be a non-empty string", reason="invalid_request")
        plan = None
        plan_meta: dict[str, Any] = {"plan_id": None, "plan_revision": None, "binding_fingerprint": None}
        config_raw = body.get("config")
        if body.get("plan_id") is not None:
            plan = self._load_plan_preview(body.get("plan_id"), body.get("expected_plan_revision"),
                                           body.get("expected_binding_fingerprint"))
            config_raw = copy.deepcopy(plan.get("config") or {})
            plan_meta = {
                "plan_id": plan.get("plan_id"),
                "plan_revision": int(plan.get("revision", 0)),
                "binding_fingerprint": plan.get("binding_fingerprint"),
            }
        # Fetch held-out rows from CorpusStore.evaluation_rows (never train rows)
        eval_req: dict[str, Any] = {}
        if body.get("expected_revision") is not None:
            if not _is_int(body.get("expected_revision")) or int(body["expected_revision"]) < 0:
                raise _err("invalid_request", "expected_revision must be a non-negative integer",
                           reason="invalid_request", field="expected_revision")
            eval_req["expected_revision"] = int(body["expected_revision"])
        try:
            ev = self.corpus_store.evaluation_rows(dataset_id, eval_req)
        except CORPUSMOD.CorpusError as exc:
            raise _err("corpus_error", exc.message, status=exc.status,
                       reason=(exc.details or {}).get("reason") or exc.code,
                       corpus_error_code=exc.code, corpus_details=copy.deepcopy(exc.details or {})) from None
        rows_all = list(ev.get("rows") or [])
        split_filter = body.get("split", "all")
        if split_filter not in ("all", "validation", "test"):
            raise _err("invalid_request", "split must be all, validation or test", reason="invalid_request", field="split")
        rows = [r for r in rows_all if split_filter == "all" or r.get("split") == split_filter]
        if not rows:
            raise _err("empty_evaluation_split", "held-out evaluation split has no rows", status=409,
                       reason="empty_evaluation_split", split=split_filter,
                       split_counts=copy.deepcopy(ev.get("split_counts")))
        return self._evaluate_core(
            body=body, objective=objective, plan=plan, plan_meta=plan_meta,
            config_raw=config_raw, ev=ev, rows=rows, split_filter=split_filter,
        )

    def evaluate_rows(self, body: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *,
                      dataset_id: str, dataset_revision: int = 0, dataset_fingerprint: str | None = None,
                      evaluation_rows_fingerprint: str | None = None, split: str = "custom",
                      split_counts: Mapping[str, Any] | None = None,
                      source: str = "custom_rows", uses: str | None = None,
                      note: str | None = None) -> dict[str, Any]:
        """Evaluate caller-supplied read-only rows (custom prompts / train gap)."""
        allowed = set(self._EVALUATE_ALLOWED) - {"dataset_id", "expected_revision", "split",
                                                  "plan_id", "expected_plan_revision", "expected_binding_fingerprint"}
        body = _check_body(body, allowed)
        self._validate_binding(body.get("expected_model_revision"))
        objective = self._resolve_objective(body.get("objective"))
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise _err("invalid_request", "dataset_id must be a non-empty string", reason="invalid_request")
        rows = list(rows)
        if not rows:
            raise _err("empty_evaluation_split", f"evaluation split {split!r} has no rows", status=409,
                       reason="empty_evaluation_split", split=split,
                       split_counts=copy.deepcopy(dict(split_counts or {})))
        ev = {
            "dataset_id": dataset_id,
            "dataset_revision": int(dataset_revision),
            "dataset_fingerprint": dataset_fingerprint,
            "evaluation_rows_fingerprint": evaluation_rows_fingerprint,
            "split_counts": copy.deepcopy(dict(split_counts or {split: len(rows)})),
            "source": source,
            "uses": uses,
            "note": note,
        }
        plan_meta = {"plan_id": None, "plan_revision": None, "binding_fingerprint": None}
        return self._evaluate_core(
            body=body, objective=objective, plan=None, plan_meta=plan_meta,
            config_raw=body.get("config"), ev=ev, rows=rows, split_filter=split,
        )

    def _evaluate_core(self, *, body: Mapping[str, Any], objective: str, plan: Any,
                       plan_meta: Mapping[str, Any], config_raw: Any, ev: Mapping[str, Any],
                       rows: Sequence[Mapping[str, Any]], split_filter: str) -> dict[str, Any]:
        # Resolve deterministic config (no RNG use)
        tok_binding = BATCHMOD._resolve_tokenizer(self.vocab_store, {"source": "active"}, self.active)[1]
        if config_raw is None:
            config_raw = {"sequence_length": 64, "microbatch_size": 8, "add_eos": True}
        if not isinstance(config_raw, Mapping):
            raise _err("invalid_request", "config must be an object", reason="invalid_config", field="config")
        cfg, derived = BATCHMOD._resolve_config(config_raw, self.tok, tok_binding)
        max_examples = body.get("max_examples", 8)
        if not _is_int(max_examples) or max_examples < 1 or max_examples > 32:
            raise _err("invalid_request", "max_examples must be an integer in [1, 32]", reason="invalid_max_examples")
        max_examples = int(max_examples)
        builder = BATCHMOD._BatchBuilder(self.tok, cfg, rows)
        L = int(cfg["sequence_length"])
        pad_id = int(cfg["pad_id"])
        pad_side = str(cfg["padding_side"])
        raw_examples: list[dict[str, Any]] = []
        for row in sorted(rows, key=lambda r: (str(r.get("split")), str(r.get("row_id")))):
            rid = str(row.get("row_id"))
            try:
                enc = builder._encode_row(rid)
                windows, dropped = builder._windows(enc)
            except Exception as exc:
                raise _err("evaluation_encoding_error", f"failed to encode evaluation row: {type(exc).__name__}",
                           status=409, reason="evaluation_encoding_error") from None
            for wi, window in enumerate(windows):
                if len(raw_examples) >= max_examples:
                    break
                last_window = wi == len(windows) - 1
                raw_examples.append({
                    "kind": "evaluation_window",
                    "segments": [{
                        "row_id": rid, "tokens": window, "window_index": wi,
                        "window_count": len(windows), "piece_index": None, "piece_count": None,
                        "dropped_tokens": int(dropped) if last_window else 0,
                        "is_chat": bool(enc["is_chat"]), "source_kind": enc["kind"],
                        "rendered_text": enc["rendered_text"], "stream_length": enc["stream_length"],
                        "chat_segments": enc["chat_segments"],
                    }],
                    "ends_epoch": False, "closed_by": "evaluation_window",
                })
            if len(raw_examples) >= max_examples:
                break
        if not raw_examples:
            raise _err("empty_evaluation_split", "evaluation rows produced no token windows under the configured sequence length",
                       status=409, reason="empty_evaluation_split")
        vocab_used: dict[int, dict[str, str]] = {}
        examples = [builder._build_example_detail(raw, i, L, pad_id, pad_side, vocab_used)
                    for i, raw in enumerate(raw_examples)]
        supervised_count = int(sum(e["supervised_count"] for e in examples))
        padding_positions = int(sum(e["padding_tokens"] for e in examples))
        total_positions = len(examples) * L
        batch = {
            "batch_index": None,
            "epoch": None,
            "batch_in_epoch": None,
            "partial": False,
            "ends_epoch": False,
            "shape": [len(examples), L],
            "sequence_length": L,
            "input_ids": [e["input_ids"] for e in examples],
            "labels": [e["labels"] for e in examples],
            "loss_mask": [e["loss_mask"] for e in examples],
            "attention_mask": [e["attention_mask"] for e in examples],
            "visible_keys": [e["visible_keys"] for e in examples],
            "position_ids": [e["position_ids"] for e in examples],
            "segment_ids": [e["segment_ids"] for e in examples],
            "roles": [e["roles"] for e in examples],
            "examples": examples,
            "vocab_used": {str(k): v for k, v in sorted(vocab_used.items())},
            "supervised_count": supervised_count,
            "supervised_counts": [e["supervised_count"] for e in examples],
            "total_positions": total_positions,
            "real_positions": int(total_positions - padding_positions),
            "padding_positions": padding_positions,
            "effective_token_budget": supervised_count,
            "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
            "split_counts": copy.deepcopy(ev.get("split_counts")),
            "split_filter": split_filter,
        }
        trace_body = {
            k: v for k, v in body.items()
            if k in self._TRACE_FIELDS and k not in ("plan_id", "expected_plan_revision", "expected_binding_fingerprint")
        }
        trace_body["plan_id"] = plan_meta.get("plan_id") or "evaluation"
        parsed = self._parse_trace_args(trace_body, objective, {"preview": batch})
        source_label = str(ev.get("source") or "CorpusStore.evaluation_rows")
        usage_label = str(ev.get("uses") or "CorpusStore.evaluation_rows only (validation/test rows; never train rows)")
        note_label = str(ev.get("note") or "held-out evaluation is deterministic, read-only, uses no BatchStore sampler/generator state and advances no training RNG")
        eval_binding = {
            "dataset_id": ev.get("dataset_id"),
            "dataset_revision": int(ev.get("dataset_revision", 0)),
            "dataset_fingerprint": ev.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
            "split": split_filter,
            "split_counts": copy.deepcopy(ev.get("split_counts")),
            "rows_read": len(rows),
            "examples_built": len(examples),
            "config_derived": copy.deepcopy(derived),
            "source": source_label,
            "usage": usage_label,
            "note": note_label,
        }
        plan_obj = {
            "binding": {
                "dataset": eval_binding,
                "tokenizer": copy.deepcopy(tok_binding),
            }
        } if plan is None else None
        if plan_obj is None:
            # preserve plan tokenizer binding but expose evaluation rows binding
            plan_obj = copy.deepcopy(plan)
            plan_obj.setdefault("binding", {})
            plan_obj["binding"]["dataset"] = {
                **copy.deepcopy((plan_obj["binding"].get("dataset") or {})),
                "evaluation_source": source_label,
                **eval_binding,
            }
        out = self._execute_trace(
            batch=batch, plan_meta=dict(plan_meta),
            objective=objective, mode=parsed["mode"], smoothing=parsed["smoothing"],
            label_edits=parsed["label_edits"], weight_edits=parsed["weight_edits"],
            selected_req=parsed["selected"], include_gradients=parsed["include_gradients"],
            gradient_tensors=parsed["gradient_tensors"],
            include_gradient_values=parsed["include_gradient_values"],
            dropout_prob=parsed["dropout_prob"], dropout_seed=parsed["dropout_seed"],
            binding_kind="heldout_evaluation", source_extra={"evaluation": eval_binding},
            plan_obj=plan_obj,
        )
        out["kind"] = "loss_heldout_evaluation"
        out["evaluation"] = {
            "dataset_id": ev.get("dataset_id"),
            "dataset_revision": int(ev.get("dataset_revision", 0)),
            "dataset_fingerprint": ev.get("dataset_fingerprint"),
            "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
            "split": split_filter,
            "split_counts": copy.deepcopy(ev.get("split_counts")),
            "rows_read": len(rows),
            "examples": len(examples),
            "config": copy.deepcopy(cfg),
            "config_derivation": copy.deepcopy(derived),
            "training_rng_untouched": True,
            "source": source_label,
            "uses": usage_label,
            "note": note_label,
            "label_counts": {
                "supervised": supervised_count,
                "padding": padding_positions,
                "ignored": int(total_positions - padding_positions - supervised_count),
            },
        }
        return out


# Public reusable helper for ticket 44 (differentiable loss tensor + details).
def compute_loss_bundle(model: Any, tok: Any, batch: Mapping[str, Any], *,
                        objective: str = "auto", mode: str = "eval",
                        smoothing: float = 0.0, dropout_prob: float | None = None,
                        dropout_seed: int = 0, selected: Mapping[str, Any] | None = None,
                        label_edits: Any = None, weight_edits: Any = None,
                        include_gradients: bool = False,
                        gradient_tensors: Sequence[str] | None = None,
                        model_revision: int | None = None, model_id: str | None = None,
                        model_info: Mapping[str, Any] | None = None,
                        corpus_store: Any = None, vocab_store: Any = None,
                        batch_store: Any = None,
                        plan_id: str | None = None, plan_revision: int | None = None,
                        binding_fingerprint: str | None = None,
                        backward_capture: Any = None) -> dict[str, Any]:
    """Reusable Python entry point returning the trace plus raw differentiable handles.

    Ticket 44 can pass the same preview dict consumed by ticket 43 and use
    ``out["_raw"]["total_loss_tensor"]`` / ``out["_raw"]["main_loss_tensor"]``
    for its own backward and optimizer experiments.  The JSON-safe portion of
    the returned dict is the same schema as ``/api/loss/trace``; keys under
    ``_raw`` contain live PyTorch tensors/model handles and are never
    serialized.  No weights, grads or plan state are modified.
    """
    engine = LossEngine(
        model=model, tok=tok,
        model_revision=int(model_revision if model_revision is not None else (getattr(model, "model_revision", 0) or 0)),
        model_id=model_id, model_info=model_info,
        corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
    )
    obj = engine._resolve_objective(objective)
    preview = copy.deepcopy(dict(batch))
    target_vocab = int(engine.model_desc.get("target_vocab_size") or 0)
    edited = {}
    if label_edits is not None:
        edited["label_edits"] = label_edits
    if weight_edits is not None:
        edited["weight_edits"] = weight_edits
    ex_meta = []
    B = len(preview.get("input_ids") or [])
    L = len((preview.get("input_ids") or [[]])[0]) if B else 0
    for e, ex in enumerate(preview.get("examples") or []):
        seg = [int(v) for v in (ex.get("segment_ids") or [-1] * L)]
        no_logit = set()
        if obj == "encoder_decoder":
            for q in range(L):
                if seg[q] >= 0 and (q + 1 >= L or seg[q + 1] != seg[q]):
                    no_logit.add(q)
        ex_meta.append({"segment_ids": seg, "no_logit_positions": no_logit})
    le, we, _ = engine._parse_edits(edited, obj, B, L, ex_meta, target_vocab)
    plan_meta = {
        "plan_id": plan_id if plan_id is not None else batch.get("plan_id"),
        "plan_revision": plan_revision if plan_revision is not None else batch.get("plan_revision"),
        "binding_fingerprint": binding_fingerprint if binding_fingerprint is not None else batch.get("binding_fingerprint"),
        "dataset": None, "tokenizer": None,
    }
    if mode == "train" and dropout_prob is None:
        cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
        vals = [float(cfg[k]) for k in ("attention_dropout", "resid_pdrop", "embd_pdrop", "dropout")
                if isinstance(cfg.get(k), (int, float)) and not isinstance(cfg.get(k), bool) and math.isfinite(float(cfg[k]))]
        dropout_prob = max(vals) if vals else 0.0
    if mode == "train" and dropout_prob and float(dropout_prob) > 0 and not engine.model_desc.get("dropout_supported"):
        raise _err("dropout_unsupported", f"dropout is not supported by active model architecture {engine.model_desc.get('architecture')}",
                   status=409, reason="dropout_unsupported")
    out = engine._execute_trace(
        batch=preview, plan_meta=plan_meta, objective=obj, mode=mode,
        smoothing=float(smoothing), label_edits=le, weight_edits=we,
        selected_req=selected, include_gradients=bool(include_gradients),
        gradient_tensors=list(gradient_tensors) if gradient_tensors is not None else None,
        include_gradient_values=True, dropout_prob=dropout_prob,
        dropout_seed=int(dropout_seed), binding_kind="python_bundle",
        source_extra={"model_bound_direct": True}, plan_obj={"binding": {}},
        return_raw=True, backward_capture=backward_capture,
    )
    return out

__all__ = [
    "LOSS_SCHEMA", "LOSS_VERSION", "LossError", "LossEngine",
    "token_terms", "token_objective_terms", "compute_loss_bundle",
    "token_text",
]
