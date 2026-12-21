"""Ticket 45 · Inspect one real optimizer update (SGD + momentum / AdamW).

Authoritative optimizer math lives in this module (Python/PyTorch CPU tensors).
The inspector reuses ticket 43's ``compute_loss_bundle`` output and ticket 44's
completed reverse-trace buffers (``param_grads`` after gradient edits,
``param_branches`` for use/missing accounting, binding and memory limits).

Key guarantees
--------------
* ``step`` computes and applies one real update to the session's private shadow
  weights / optimizer state, then pauses **before commit**.  Live ``model.W``
  is never modified until an explicit ``commit`` publishes the pending update
  and invalidates caches through ``Session.weights_changed``.
* Gradient edits made in a backward trace are handed off as-is (``param_grads``);
  every microbatch gradient is weighted by its valid-token denominator
  ``Σ w_i`` before summation, so unequal microbatches match the equivalent
  batch gradient.  A used parameter with a zero gradient (e.g. edited to zero)
  is distinct from a missing/frozen parameter (no contribution / not tracked).
* Non-finite gradients, moments, updates or moments edits are rejected
  atomically: session weights, moments, step counter, scheduler, accumulated
  gradients and live weights all remain untouched.
* A skipped update (no non-frozen parameter has a present gradient) leaves the
  global step counter, scheduler and moments unchanged.
"""
from __future__ import annotations

import copy
import fnmatch
import gc
import hashlib
import math
import os
import threading
import time
import uuid
import weakref
from typing import Any, Mapping, Sequence

import torch

from . import backward as BACKMOD
from . import loss as LOSSMOD

OPTIMIZER_SCHEMA = "glassbox.v2.optimizer"
OPTIMIZER_VERSION = 1
OPTIMIZER_STATE_SCHEMA = "glassbox.v2.optimizer.state"
OPTIMIZER_STATE_VERSION = 1

SESSION_TTL_SECONDS = float(os.environ.get("LAB_OPTIMIZER_TTL", "900"))
MAX_SESSIONS = int(os.environ.get("LAB_OPTIMIZER_MAX_SESSIONS", "8"))
MAX_STATE_BYTES = int(os.environ.get("LAB_OPTIMIZER_MAX_STATE_BYTES", str(BACKMOD.MAX_GRAD_BYTES)))
MAX_PREVIEW_VALUES = BACKMOD.MAX_PREVIEW_VALUES
FULL_PREVIEW_LIMIT = BACKMOD.FULL_PREVIEW_LIMIT
MAX_HISTORY = 32
MAX_EDIT_LOG = 128
CLIP_EPS = 1e-6

DEFAULT_CONFIG: dict[str, Any] = {
    "optimizer": "adamw",
    "lr": 1e-3,
    "momentum": 0.9,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0.0,
    "clip_norm": None,
    "accumulation_steps": 1,
    "schedule": {
        "type": "constant",
        "warmup_steps": 0,
        "total_steps": None,
        "min_lr_ratio": 0.0,
    },
    "no_decay": ["*norm*", "*.bias", "*embed*"],
}
CONFIG_FIELDS = set(DEFAULT_CONFIG) | {"max_grad_norm"}
SCHEDULE_FIELDS = {"type", "warmup_steps", "total_steps", "min_lr_ratio"}
GROUP_OVERRIDE_FIELDS = ("lr", "momentum", "betas", "eps", "weight_decay")
GROUP_ALLOWED_FIELDS = {"session_id", "group_id", "create", "name", "frozen", "params"} | set(GROUP_OVERRIDE_FIELDS)
MOMENTS = ("momentum", "exp_avg", "exp_avg_sq")
EDIT_OPERATIONS = ("scale", "add", "set", "zero")

SOURCE_LABELS = {
    "handoff_from_backward": "gradients come from the completed ticket-44 reverse trace's accumulated parameter buffers (session tensors, after any gradient edits)",
    "valid_token_weighting": "each microbatch gradient is multiplied by its loss denominator (Σ positive-weight included target tokens) and divided by the summed denominator",
    "sgd_update": "SGD with momentum is computed in Python/PyTorch from clipped accumulated gradients",
    "adamw_update": "AdamW moments, bias corrections, decoupled decay and normalized direction are computed in Python/PyTorch",
    "precommit_pause": "step mutates only the optimizer session's shadow weights/state and pauses before commit; live model weights are unchanged until commit",
    "derived_summary": "tensor summaries, previews, norms, counts, formulas and warnings are derived displays of computed tensors",
    "edited_gradient": "a backward trace with active gradient edits hands off the edited session buffer; edit ids are recorded",
    "nonfinite_atomic": "non-finite gradients, moments or updates abort without mutating session or live state",
}


class OptimizerError(Exception):
    """Structured optimizer-workbench failure (never contains private text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> OptimizerError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return OptimizerError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def _summary(t: Any) -> dict[str, Any] | None:
    return BACKMOD._tensor_summary(t) if isinstance(t, torch.Tensor) else None


def _compact(s: Any) -> Any:
    """Drop preview arrays from a tensor summary for list payloads."""
    if not isinstance(s, Mapping):
        return copy.deepcopy(s)
    out = copy.deepcopy(dict(s))
    out.pop("values", None)
    out.pop("value_indices", None)
    return out


def _zero_summary(shape: Sequence[int], dtype: str = "torch.float32") -> dict[str, Any]:
    return BACKMOD._zero_summary(shape, dtype)


def _all_finite(*tensors: torch.Tensor | None) -> bool:
    for t in tensors:
        if isinstance(t, torch.Tensor):
            if not bool(torch.isfinite(t).all().item()):
                return False
    return True


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _live_fingerprint(model: Any) -> str:
    return BACKMOD._live_weights_fingerprint(model)


def _layer_of_name(name: str) -> int:
    return BACKMOD._layer_of_name(name)


def _supports_optimizer(model: Any) -> tuple[bool, str | None]:
    if model is None:
        return False, "model_unloaded"
    return BACKMOD._supports_backward(model)


def _trace_binding_problem(trace: Any, model: Any) -> str | None:
    """Reject completed backward traces computed on different live weights."""
    if trace is None or model is None:
        return None
    tv = getattr(trace, "model_version", None)
    cur_v = int(getattr(model, "version", 0) or 0)
    if tv is not None and int(tv) != cur_v:
        return "model_weights_changed"
    fp = getattr(trace, "live_fingerprint_after", None) or getattr(trace, "live_fingerprint", None)
    if fp is not None and str(fp) != _live_fingerprint(model):
        return "model_weights_changed"
    return None


# ---------------------------------------------------------------------------
# Pure, reusable optimizer math (authoritative; used by sessions and ticket 46)
# ---------------------------------------------------------------------------
def schedule_multiplier(schedule: Mapping[str, Any], step: int) -> dict[str, Any]:
    """Exact schedule factor for update number ``step`` (0-based completed steps)."""
    typ = str(schedule.get("type", "constant"))
    warmup = int(schedule.get("warmup_steps", 0) or 0)
    total = schedule.get("total_steps")
    total_i = int(total) if total is not None else None
    min_ratio = float(schedule.get("min_lr_ratio", 0.0) or 0.0)
    t = int(step)
    in_warmup = warmup > 0 and t < warmup
    if in_warmup:
        factor = float(t + 1) / float(warmup)
        decay_factor = 1.0
        progress = 0.0
        formula = f"warmup: (step + 1) / warmup_steps = ({t} + 1) / {warmup}"
    elif typ == "constant":
        decay_factor = 1.0
        factor = 1.0
        progress = 1.0
        formula = "constant decay factor = 1"
    else:
        if total_i is None:
            raise _err("invalid_config", f"schedule {typ!r} requires total_steps", reason="invalid_schedule")
        span = max(1, total_i - warmup)
        progress = min(1.0, max(0.0, float(t - warmup) / float(span)))
        if typ == "linear":
            decay_factor = 1.0 - (1.0 - min_ratio) * progress
            formula = f"linear: 1 - (1 - min_lr_ratio) * clamp((step - warmup)/{span}, 0, 1)"
        elif typ == "cosine":
            decay_factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
            formula = f"cosine: min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(pi * clamp((step - warmup)/{span}, 0, 1)))"
        else:  # validated earlier
            raise _err("invalid_config", f"unsupported schedule {typ!r}", reason="invalid_schedule")
        factor = decay_factor
    return {
        "type": typ,
        "step_used": t,
        "warmup_steps": warmup,
        "total_steps": total_i,
        "min_lr_ratio": min_ratio,
        "warmup_phase": bool(in_warmup),
        "warmup_factor": float((t + 1) / warmup) if in_warmup else 1.0,
        "decay_factor": float(decay_factor),
        "factor": float(factor),
        "progress": float(progress),
        "formula": formula,
        "source": "derived_schedule_formula",
    }


def clip_global_norm(grads: Mapping[str, torch.Tensor], max_norm: float | None) -> dict[str, Any]:
    """Compute global L2 norm over present gradients and the clip coefficient."""
    if not grads:
        norm = 0.0
    else:
        sq = 0.0
        for t in grads.values():
            tf = t.detach().to(torch.float64)
            sq += float((tf * tf).sum().item())
        norm = math.sqrt(sq)
    if not math.isfinite(norm):
        raise _err("nonfinite_gradient", "global gradient norm is non-finite; update aborted atomically",
                   status=409, reason="nonfinite_gradient", global_grad_norm=None)
    if max_norm is None:
        coef = 1.0
        applied = False
    elif norm > float(max_norm):
        coef = float(max_norm) / (norm + CLIP_EPS)
        applied = True
    else:
        coef = 1.0
        applied = False
    if not math.isfinite(coef):
        raise _err("nonfinite_update", "gradient clipping coefficient is non-finite; update aborted atomically",
                   status=409, reason="nonfinite_update", global_grad_norm=norm)
    clipped = {str(k): (v.detach() * coef) for k, v in grads.items()}
    return {
        "global_grad_norm": float(norm),
        "max_norm": None if max_norm is None else float(max_norm),
        "applied": bool(applied),
        "coefficient": float(coef),
        "clipped_grads": clipped,
        "formula": "global_norm = sqrt(Σ ||g_p||²); if max_norm is set and global_norm > max_norm: coef = max_norm / (global_norm + 1e-6), g_clipped = g * coef; else coef = 1",
        "source": "explicit_clip_calculation",
    }


def sgd_update(weight: torch.Tensor, grad: torch.Tensor, *, lr: float,
               momentum: float = 0.0, weight_decay: float = 0.0,
               momentum_buffer: torch.Tensor | None = None) -> dict[str, Any]:
    """One real SGD-with-momentum step (torch.optim.SGD dampening=0 convention).

    Returns new tensors only; inputs are never mutated.  Weight decay is coupled
    to the gradient exactly like torch.optim.SGD: g_eff = g + wd * p.
    """
    p = weight.detach().to(torch.float32)
    g = grad.detach().to(torch.float32)
    wd = float(weight_decay)
    if wd != 0.0:
        g_eff = g + wd * p
        decay_contribution = g_eff - g  # wd * p (coupled, added before momentum)
    else:
        g_eff = g.clone()
        decay_contribution = torch.zeros_like(p)
    if float(momentum) != 0.0:
        if momentum_buffer is None:
            buf = g_eff.clone()
            initialized = True
        else:
            buf = momentum_buffer.detach().to(torch.float32) * float(momentum) + g_eff
            initialized = False
    else:
        buf = None
        initialized = False
    direction = buf if buf is not None else g_eff
    update = -float(lr) * direction
    after = p + update
    return {
        "weight_before": p,
        "weight_after": after,
        "effective_grad": g_eff,
        "momentum_buffer_before": None if momentum_buffer is None else momentum_buffer.detach().to(torch.float32),
        "momentum_buffer_after": buf,
        "momentum_initialized": bool(initialized),
        "direction": direction,
        "normalized_direction": direction,
        "decoupled_decay": None,
        "coupled_decay_contribution": -float(lr) * decay_contribution if wd != 0.0 else None,
        "update": update,
        "scheduled_lr": float(lr),
        "formula": "g_eff = g_clipped + wd * p; if momentum != 0: buf = g_eff (first step) else momentum * buf_prev + g_eff; p_after = p - lr * buf",
        "weight_decay_mode": "coupled",
    }


def adamw_update(weight: torch.Tensor, grad: torch.Tensor, *, lr: float,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
                 weight_decay: float = 0.0,
                 exp_avg: torch.Tensor | None = None,
                 exp_avg_sq: torch.Tensor | None = None,
                 param_step: int = 0) -> dict[str, Any]:
    """One real AdamW step (decoupled weight decay, PyTorch convention).

    Returns new tensors only; inputs are never mutated.
    """
    p = weight.detach().to(torch.float32)
    g = grad.detach().to(torch.float32)
    wd = float(weight_decay)
    lr = float(lr)
    b1 = float(beta1)
    b2 = float(beta2)
    eps_f = float(eps)
    if wd != 0.0:
        after_decay = p * (1.0 - lr * wd)
        decoupled_decay = after_decay - p
    else:
        after_decay = p.clone()
        decoupled_decay = torch.zeros_like(p)
    m_before = None if exp_avg is None else exp_avg.detach().to(torch.float32)
    v_before = None if exp_avg_sq is None else exp_avg_sq.detach().to(torch.float32)
    m = (torch.zeros_like(p) if m_before is None else m_before) * b1 + (1.0 - b1) * g
    v = (torch.zeros_like(p) if v_before is None else v_before) * b2 + (1.0 - b2) * (g * g)
    t = int(param_step) + 1
    bc1 = 1.0 - (b1 ** t)
    bc2 = 1.0 - (b2 ** t)
    if not (bc1 > 0.0 and bc2 > 0.0 and math.isfinite(bc1) and math.isfinite(bc2)):
        raise _err("invalid_config", "bias correction denominator is non-positive or non-finite",
                   reason="invalid_betas")
    bc2_sqrt = math.sqrt(bc2)
    denom = torch.sqrt(v) / bc2_sqrt + eps_f
    m_hat = m / bc1
    direction = m_hat / denom
    update = -lr * direction
    after = after_decay + update
    return {
        "weight_before": p,
        "weight_decay_applied": after_decay,
        "weight_after": after,
        "exp_avg_before": m_before,
        "exp_avg_after": m,
        "exp_avg_sq_before": v_before,
        "exp_avg_sq_after": v,
        "param_step_before": int(param_step),
        "param_step_after": t,
        "bias_correction1": float(bc1),
        "bias_correction2": float(bc2),
        "bias_correction2_sqrt": float(bc2_sqrt),
        "m_hat": m_hat,
        "v_hat": v / bc2,
        "denom": denom,
        "normalized_direction": direction,
        "decoupled_decay": decoupled_decay,
        "update": update,
        "scheduled_lr": lr,
        "formula": "p_decay = p * (1 - lr*wd); m = b1*m_prev + (1-b1)*g; v = b2*v_prev + (1-b2)*g^2; m_hat = m/(1-b1^t); v_hat = v/(1-b2^t); direction = m_hat / (sqrt(v)/sqrt(1-b2^t) + eps); p_after = p_decay - lr * direction",
        "weight_decay_mode": "decoupled",
    }


# ---------------------------------------------------------------------------
# Configuration / parameter-group validation
# ---------------------------------------------------------------------------
def validate_config(raw: Any, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "config must be an object", reason="invalid_config")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in CONFIG_FIELDS)
    if unknown:
        raise _err("invalid_request", f"unknown config field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown, allowed=sorted(CONFIG_FIELDS))
    cur = copy.deepcopy(dict(base if base is not None else DEFAULT_CONFIG))
    patch = dict(raw)
    if "max_grad_norm" in patch:
        if "clip_norm" in patch and patch["clip_norm"] != patch["max_grad_norm"]:
            raise _err("invalid_request", "clip_norm and max_grad_norm disagree", reason="invalid_config",
                       field="clip_norm")
        patch["clip_norm"] = patch.pop("max_grad_norm")
    if "schedule" in patch:
        sch = patch["schedule"]
        if sch is None:
            patch["schedule"] = copy.deepcopy(DEFAULT_CONFIG["schedule"])
        elif not isinstance(sch, Mapping):
            raise _err("invalid_request", "schedule must be an object", reason="invalid_config", field="schedule")
        else:
            unknown_s = sorted(str(k) for k in sch.keys() if str(k) not in SCHEDULE_FIELDS)
            if unknown_s:
                raise _err("invalid_request", f"unknown schedule field(s): {', '.join(unknown_s)}",
                           reason="unknown_field", fields=unknown_s, allowed=sorted(SCHEDULE_FIELDS))
            merged = copy.deepcopy(cur.get("schedule") or DEFAULT_CONFIG["schedule"])
            merged.update(copy.deepcopy(dict(sch)))
            patch["schedule"] = merged
    out = copy.deepcopy(cur)
    out.update(copy.deepcopy(patch))
    # --- normalize & validate
    if out.get("optimizer") not in ("sgd", "adamw"):
        raise _err("invalid_request", "optimizer must be 'sgd' or 'adamw'", reason="invalid_config",
                   field="optimizer", value=out.get("optimizer"))
    out["optimizer"] = str(out["optimizer"])
    lr = _finite_float(out.get("lr"))
    if lr is None or lr <= 0:
        raise _err("invalid_request", "lr must be a finite positive number", reason="invalid_config",
                   field="lr", value=out.get("lr"))
    out["lr"] = lr
    mom = _finite_float(out.get("momentum"))
    if mom is None or mom < 0.0 or mom >= 1.0:
        raise _err("invalid_request", "momentum must be a finite number in [0, 1)", reason="invalid_config",
                   field="momentum", value=out.get("momentum"))
    out["momentum"] = mom
    betas = out.get("betas")
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise _err("invalid_request", "betas must be a two-element list [beta1, beta2]", reason="invalid_config",
                   field="betas", value=betas)
    b1 = _finite_float(betas[0])
    b2 = _finite_float(betas[1])
    if b1 is None or b2 is None or not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise _err("invalid_request", "betas must be finite numbers in [0, 1)", reason="invalid_config",
                   field="betas", value=betas)
    out["betas"] = [float(b1), float(b2)]
    eps = _finite_float(out.get("eps"))
    if eps is None or eps <= 0.0:
        raise _err("invalid_request", "eps must be a finite positive number", reason="invalid_config",
                   field="eps", value=out.get("eps"))
    out["eps"] = eps
    wd = _finite_float(out.get("weight_decay"))
    if wd is None or wd < 0.0:
        raise _err("invalid_request", "weight_decay must be a finite non-negative number", reason="invalid_config",
                   field="weight_decay", value=out.get("weight_decay"))
    out["weight_decay"] = wd
    clip = out.get("clip_norm")
    if clip is not None:
        cf = _finite_float(clip)
        if cf is None or cf <= 0.0:
            raise _err("invalid_request", "clip_norm must be null or a finite positive number",
                       reason="invalid_config", field="clip_norm", value=clip)
        out["clip_norm"] = cf
    acc = out.get("accumulation_steps")
    if not _is_int(acc) or int(acc) < 1:
        raise _err("invalid_request", "accumulation_steps must be an integer >= 1", reason="invalid_config",
                   field="accumulation_steps", value=acc)
    out["accumulation_steps"] = int(acc)
    nd = out.get("no_decay")
    if not isinstance(nd, (list, tuple)) or not all(isinstance(x, str) and x.strip() for x in nd):
        raise _err("invalid_request", "no_decay must be a list of non-empty glob patterns",
                   reason="invalid_config", field="no_decay", value=nd)
    out["no_decay"] = [str(x) for x in nd]
    sch = out.get("schedule")
    if not isinstance(sch, Mapping):
        raise _err("invalid_request", "schedule must be an object", reason="invalid_config", field="schedule")
    stype = sch.get("type")
    if stype not in ("constant", "linear", "cosine"):
        raise _err("invalid_request", "schedule.type must be constant, linear or cosine",
                   reason="invalid_config", field="schedule.type", value=stype)
    warm = sch.get("warmup_steps", 0)
    if not _is_int(warm) or int(warm) < 0:
        raise _err("invalid_request", "schedule.warmup_steps must be a non-negative integer",
                   reason="invalid_config", field="schedule.warmup_steps", value=warm)
    total = sch.get("total_steps")
    if total is not None and (not _is_int(total) or int(total) < 1):
        raise _err("invalid_request", "schedule.total_steps must be null or a positive integer",
                   reason="invalid_config", field="schedule.total_steps", value=total)
    if stype in ("linear", "cosine") and total is None:
        raise _err("invalid_request", f"schedule {stype!r} requires total_steps",
                   reason="invalid_config", field="schedule.total_steps", value=None)
    if total is not None and int(warm) > int(total):
        raise _err("invalid_request", "schedule.warmup_steps must not exceed total_steps",
                   reason="invalid_config", field="schedule.warmup_steps", value=warm)
    mr = _finite_float(sch.get("min_lr_ratio", 0.0))
    if mr is None or mr < 0.0 or mr > 1.0:
        raise _err("invalid_request", "schedule.min_lr_ratio must be a finite number in [0, 1]",
                   reason="invalid_config", field="schedule.min_lr_ratio", value=sch.get("min_lr_ratio"))
    out["schedule"] = {
        "type": str(stype),
        "warmup_steps": int(warm),
        "total_steps": None if total is None else int(total),
        "min_lr_ratio": float(mr),
    }
    # validate child schedule info at step 0
    schedule_multiplier(out["schedule"], 0)
    return out


def _validate_group_override(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field == "lr":
        v = _finite_float(value)
        if v is None or v <= 0:
            raise _err("invalid_request", "group lr must be null or a finite positive number",
                       reason="invalid_config", field="groups.lr", value=value)
        return v
    if field == "momentum":
        v = _finite_float(value)
        if v is None or v < 0 or v >= 1:
            raise _err("invalid_request", "group momentum must be null or a finite number in [0, 1)",
                       reason="invalid_config", field="groups.momentum", value=value)
        return v
    if field == "betas":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise _err("invalid_request", "group betas must be null or [beta1, beta2]",
                       reason="invalid_config", field="groups.betas", value=value)
        b1 = _finite_float(value[0]); b2 = _finite_float(value[1])
        if b1 is None or b2 is None or not (0 <= b1 < 1 and 0 <= b2 < 1):
            raise _err("invalid_request", "group betas must be finite numbers in [0, 1)",
                       reason="invalid_config", field="groups.betas", value=value)
        return [float(b1), float(b2)]
    if field == "eps":
        v = _finite_float(value)
        if v is None or v <= 0:
            raise _err("invalid_request", "group eps must be null or a finite positive number",
                       reason="invalid_config", field="groups.eps", value=value)
        return v
    if field == "weight_decay":
        v = _finite_float(value)
        if v is None or v < 0:
            raise _err("invalid_request", "group weight_decay must be null or a finite non-negative number",
                       reason="invalid_config", field="groups.weight_decay", value=value)
        return v
    raise _err("invalid_request", f"unsupported group override {field!r}", reason="invalid_config")


def _build_model_meta(model: Any) -> dict[str, Any]:
    """Lightweight canonical parameter-group metadata derived from live model.W."""
    storage: dict[Any, list[str]] = {}
    for name in sorted(model.W.keys()):
        storage.setdefault(BACKMOD._storage_key(model.W[name]), []).append(str(name))
    embed_key = model.embed_weight_key()
    unembed_key = model.unembed_weight_key(model.W)
    groups: list[dict[str, Any]] = []
    name_to_canonical: dict[str, str] = {}
    for names in sorted(storage.values(), key=lambda xs: sorted(xs)[0]):
        names = sorted(names)
        primary = embed_key if embed_key in names else names[0]
        t = model.W[primary]
        if "embed" in primary:
            kind = "embedding"
        elif "norm" in primary:
            kind = "norm"
        elif "self_attn" in primary:
            kind = "attention"
        elif ".mlp." in primary or ".moe." in primary:
            kind = "mlp"
        elif "lm_head" in primary:
            kind = "readout"
        else:
            kind = "other"
        group = {
            "canonical": primary,
            "aliases": names,
            "shape": [int(x) for x in t.shape],
            "numel": int(t.numel()),
            "dtype": str(t.dtype),
            "bytes": int(t.numel() * t.element_size()),
            "layer": int(_layer_of_name(primary)),
            "kind": kind,
            "shared_aliases": len(names) > 1,
        }
        groups.append(group)
        for n in names:
            name_to_canonical[n] = primary
    groups.sort(key=lambda g: g["canonical"])
    tied_shared = name_to_canonical.get(embed_key) == name_to_canonical.get(unembed_key)
    tied_canonical = name_to_canonical.get(embed_key) if tied_shared else None
    for g in groups:
        g["tied_shared"] = bool(tied_shared and g["canonical"] == tied_canonical)
        g["shared"] = bool(g["shared_aliases"] or g["tied_shared"])
    return {
        "groups": groups,
        "by_canonical": {g["canonical"]: g for g in groups},
        "name_to_canonical": name_to_canonical,
        "embed_key": embed_key,
        "unembed_key": unembed_key,
        "tied_shared": bool(tied_shared),
        "tied_canonical": tied_canonical,
        "storage_alias_groups": [g["aliases"] for g in groups if len(g["aliases"]) > 1],
    }


def _default_groups(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[str, list[str]] = {"embedding": [], "attention": [], "mlp": [], "other": []}
    for g in meta["groups"]:
        kind = g["kind"]
        if kind in ("embedding", "readout"):
            buckets["embedding"].append(g["canonical"])
        elif kind in ("attention", "mlp"):
            buckets[kind].append(g["canonical"])
        else:
            buckets["other"].append(g["canonical"])
    labels = {
        "embedding": "embedding / readout",
        "attention": "attention",
        "mlp": "MLP",
        "other": "norms / other",
    }
    out = []
    for gid in ("embedding", "attention", "mlp", "other"):
        members = buckets[gid]
        if not members:
            continue
        out.append({
            "group_id": gid, "name": labels[gid], "members": sorted(members),
            "frozen": False,
            "lr": None, "momentum": None, "betas": None, "eps": None, "weight_decay": None,
        })
    if not out:
        out.append({
            "group_id": "other", "name": "all parameters",
            "members": sorted(g["canonical"] for g in meta["groups"]),
            "frozen": False, "lr": None, "momentum": None, "betas": None, "eps": None, "weight_decay": None,
        })
    return out


def _match_no_decay(meta_group: Mapping[str, Any], patterns: Sequence[str]) -> str | None:
    names = list(meta_group.get("aliases") or []) + [str(meta_group.get("canonical"))]
    for pat in patterns or []:
        p = str(pat)
        for n in names:
            if fnmatch.fnmatchcase(str(n), p):
                return p
    return None


def _clone_tensor_map(d: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {str(k): v.detach().clone() for k, v in d.items()}


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class OptimizerSession:
    def __init__(self, session_id: str, *, meta: Mapping[str, Any], config: Mapping[str, Any],
                 groups: Sequence[Mapping[str, Any]], binding: Mapping[str, Any],
                 live_model: Any, live_version: int, live_fingerprint: str,
                 ttl_seconds: float = SESSION_TTL_SECONDS, fork_of: str | None = None):
        self.session_id = str(session_id)
        self.fork_of = fork_of
        self.meta = copy.deepcopy(dict(meta))
        self.by_canonical: dict[str, dict[str, Any]] = self.meta["by_canonical"]
        self.name_to_canonical: dict[str, str] = self.meta["name_to_canonical"]
        self.config = copy.deepcopy(dict(config))
        self.groups = copy.deepcopy([dict(g) for g in groups])
        self.binding = copy.deepcopy(dict(binding))
        self.live_model_ref = weakref.ref(live_model) if live_model is not None else None
        self.live_version = int(live_version)
        self.live_fingerprint = str(live_fingerprint)
        self.ttl_seconds = float(ttl_seconds)
        self.created_at = time.time()
        self.last_used = self.created_at
        self.revision = 1
        self.status = "ready"
        # Private session state (never shared with live model until commit)
        self.state: dict[str, dict[str, torch.Tensor]] = {
            "weights": {},
            "momentum": {},
            "exp_avg": {},
            "exp_avg_sq": {},
        }
        self.param_steps: dict[str, int] = {}
        self.global_step = 0
        # Accumulation: canonical -> {sum (numerator weighted), present, uses, weights}
        self.accum: dict[str, dict[str, Any]] = {}
        self.accum_denominator = 0.0
        self.microbatches: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self.pending_snapshot: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.last_update: dict[str, Any] | None = None
        self.edit_log: list[dict[str, Any]] = []
        self._released = False
        self.cancelled_at: float | None = None
        self.expired_at: float | None = None
        self.release_reason: str | None = None
        self.binding.update({
            "model_version": self.live_version,
            "live_fingerprint": self.live_fingerprint,
        })

    # ------------------------------------------------------------- utilities
    def _touch(self) -> None:
        self.last_used = time.time()

    def _check_alive(self) -> None:
        if self._released or self.status in ("cancelled", "expired", "failed"):
            raise _err("session_closed", f"optimizer session is {self.status}", status=409,
                       reason="session_closed", session_id=self.session_id, state=self.status)

    def _log_edit(self, kind: str, detail: Mapping[str, Any]) -> None:
        self.edit_log.append({"at": time.time(), "revision": self.revision, "kind": kind,
                              "detail": copy.deepcopy(dict(detail))})
        if len(self.edit_log) > MAX_EDIT_LOG:
            self.edit_log = self.edit_log[-MAX_EDIT_LOG:]

    def _group_of(self, can: str) -> dict[str, Any]:
        for g in self.groups:
            if can in g.get("members", []):
                return g
        # defensive: keep an ungrouped bucket so every canonical has a group
        g = {"group_id": "ungrouped", "name": "ungrouped", "members": [can], "frozen": False,
             "lr": None, "momentum": None, "betas": None, "eps": None, "weight_decay": None}
        self.groups.append(g)
        return g

    def _resolved_group(self, can: str) -> dict[str, Any]:
        g = self._group_of(can)
        meta = self.by_canonical[can]
        cfg = self.config
        lr = float(g["lr"]) if g.get("lr") is not None else float(cfg["lr"])
        momentum = float(g["momentum"]) if g.get("momentum") is not None else float(cfg["momentum"])
        betas = list(g["betas"]) if g.get("betas") is not None else list(cfg["betas"])
        eps = float(g["eps"]) if g.get("eps") is not None else float(cfg["eps"])
        wd_base = float(g["weight_decay"]) if g.get("weight_decay") is not None else float(cfg["weight_decay"])
        rule = _match_no_decay(meta, cfg.get("no_decay") or [])
        wd = 0.0 if rule is not None else wd_base
        return {
            "group_id": g["group_id"], "group_name": g.get("name"),
            "frozen": bool(g.get("frozen", False)),
            "lr": lr, "momentum": momentum, "betas": betas, "eps": eps,
            "weight_decay_base": wd_base, "weight_decay": wd,
            "decay_rule": rule, "no_decay": rule is not None,
            "group_overrides": {k: copy.deepcopy(g.get(k)) for k in GROUP_OVERRIDE_FIELDS},
        }

    def _ordered_params(self) -> list[str]:
        return sorted(self.by_canonical.keys())

    def _live_model(self) -> Any:
        if self.live_model_ref is None:
            return None
        return self.live_model_ref()

    def _read_live_weight(self, can: str) -> torch.Tensor | None:
        m = self._live_model()
        if m is None:
            return None
        meta = self.by_canonical.get(can)
        if meta is None:
            return None
        for alias in meta["aliases"]:
            if alias in m.W:
                return m.W[alias]
        return m.W.get(can)

    def _weight_for_update(self, can: str) -> torch.Tensor:
        cached = self.state["weights"].get(can)
        if cached is not None:
            return cached.detach().to(torch.float32)
        live_t = self._read_live_weight(can)
        if live_t is None:
            raise _err("missing_weight", f"parameter {can!r} is not present in the live model",
                       status=409, reason="missing_weight", param=can)
        return live_t.detach().to(torch.float32)

    def _current_weight_summary(self, can: str) -> dict[str, Any] | None:
        t = self.state["weights"].get(can)
        if t is None:
            t = self._read_live_weight(can)
        return _summary(t) if isinstance(t, torch.Tensor) else None

    def _state_bytes(self) -> int:
        total = 0
        for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
            for t in self.state[kind].values():
                total += _tensor_bytes(t)
        for rec in self.accum.values():
            s = rec.get("sum")
            if isinstance(s, torch.Tensor):
                total += _tensor_bytes(s)
        return int(total)

    def _memory_info(self) -> dict[str, Any]:
        return {
            "state_bytes": int(self._state_bytes()),
            "limit_bytes": int(MAX_STATE_BYTES),
            "fits_limit": bool(self._state_bytes() <= MAX_STATE_BYTES),
            "accum_denominator": float(self.accum_denominator),
            "microbatches": len(self.microbatches),
            "note": "private session weights/moments/accumulator gradients only; live model tensors are shared read-only until commit",
        }

    # -------------------------------------------------------------- snapshot
    def _snapshot_runtime(self) -> dict[str, Any]:
        return {
            "state": {kind: _clone_tensor_map(d) for kind, d in self.state.items()},
            "param_steps": copy.deepcopy(self.param_steps),
            "global_step": int(self.global_step),
            "accum": {
                str(k): {
                    **{kk: copy.deepcopy(vv) for kk, vv in rec.items() if kk != "sum"},
                    "sum": rec["sum"].detach().clone() if isinstance(rec.get("sum"), torch.Tensor) else None,
                }
                for k, rec in self.accum.items()
            },
            "accum_denominator": float(self.accum_denominator),
            "microbatches": copy.deepcopy(self.microbatches),
        }

    def _restore_runtime(self, snap: Mapping[str, Any]) -> None:
        self.state = {
            str(kind): _clone_tensor_map(d or {})
            for kind, d in (snap.get("state") or {}).items()
        }
        for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
            self.state.setdefault(kind, {})
        self.param_steps = copy.deepcopy(snap.get("param_steps") or {})
        self.global_step = int(snap.get("global_step", 0))
        acc = {}
        for k, rec in (snap.get("accum") or {}).items():
            nr = dict(rec)
            s = nr.get("sum")
            nr["sum"] = s.detach().clone() if isinstance(s, torch.Tensor) else None
            acc[str(k)] = nr
        self.accum = acc
        self.accum_denominator = float(snap.get("accum_denominator", 0.0))
        self.microbatches = copy.deepcopy(snap.get("microbatches") or [])

    def _clone_for_fork(self, new_id: str) -> "OptimizerSession":
        clone = object.__new__(OptimizerSession)
        clone.session_id = str(new_id)
        clone.fork_of = self.session_id
        clone.meta = copy.deepcopy(self.meta)
        clone.by_canonical = clone.meta["by_canonical"]
        clone.name_to_canonical = clone.meta["name_to_canonical"]
        clone.config = copy.deepcopy(self.config)
        clone.groups = copy.deepcopy(self.groups)
        clone.binding = copy.deepcopy(self.binding)
        clone.live_model_ref = self.live_model_ref
        clone.live_version = int(self.live_version)
        clone.live_fingerprint = str(self.live_fingerprint)
        clone.ttl_seconds = float(self.ttl_seconds)
        clone.created_at = time.time()
        clone.last_used = clone.created_at
        clone.revision = 1
        clone.status = self.status
        clone._restore_runtime(self._snapshot_runtime())
        clone.pending = copy.deepcopy(self.pending)
        clone.pending_snapshot = (
            self._clone_snapshot(self.pending_snapshot) if self.pending_snapshot is not None else None
        )
        clone.history = copy.deepcopy(self.history)
        clone.last_update = copy.deepcopy(self.last_update)
        clone.edit_log = copy.deepcopy(self.edit_log)
        clone._released = self._released
        clone.cancelled_at = None
        clone.expired_at = None
        clone.release_reason = None
        return clone

    @staticmethod
    def _clone_snapshot(snap: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if snap is None:
            return None
        return {
            "state": {kind: _clone_tensor_map(d or {}) for kind, d in (snap.get("state") or {}).items()},
            "param_steps": copy.deepcopy(snap.get("param_steps") or {}),
            "global_step": int(snap.get("global_step", 0)),
            "accum": {
                str(k): {
                    **{kk: copy.deepcopy(vv) for kk, vv in rec.items() if kk != "sum"},
                    "sum": rec["sum"].detach().clone() if isinstance(rec.get("sum"), torch.Tensor) else None,
                }
                for k, rec in (snap.get("accum") or {}).items()
            },
            "accum_denominator": float(snap.get("accum_denominator", 0.0)),
            "microbatches": copy.deepcopy(snap.get("microbatches") or []),
        }

    def _undo_pending_for_fork_edit(self) -> tuple[dict[str, Any], Any, Any] | None:
        """A fork may edit optimizer state even while holding a pending step.

        Returns a backup tuple so the caller can restore the pending proposal if
        the edit fails validation (atomic).
        """
        if self.status != "stepped":
            return None
        if self.fork_of is None:
            raise _err("pending_step",
                       "this session has a pending step before commit; fork it and edit optimizer state in the fork (or commit/discard first)",
                       status=409, reason="pending_step", session_id=self.session_id,
                       hint="POST /api/optimizer/fork then edit the fork")
        backup = (
            self._snapshot_runtime(),
            copy.deepcopy(self.pending),
            self.pending_snapshot,
            self.status,
        )
        if self.pending_snapshot is not None:
            self._restore_runtime(self.pending_snapshot)
        self.pending = None
        self.pending_snapshot = None
        self.status = "ready"
        return backup

    def _restore_fork_edit_backup(self, backup: tuple[dict[str, Any], Any, Any, str] | None) -> None:
        if backup is None:
            return
        snap, pending, pending_snapshot, status = backup
        self._restore_runtime(snap)
        self.pending = pending
        self.pending_snapshot = pending_snapshot
        self.status = status

    # --------------------------------------------------------- gradient handoff
    def handoff_trace(self, trace: Any, *, microbatch_index: int | None = None) -> dict[str, Any]:
        """Validate and atomically absorb one completed backward trace's gradients."""
        self._touch()
        self._check_alive()
        if self.status == "stepped":
            raise _err("pending_step", "commit or discard the pending optimizer step before accumulating another microbatch",
                       status=409, reason="pending_step", session_id=self.session_id)
        if trace is None:
            raise _err("not_found", "unknown backward trace", status=404, reason="trace_not_found")
        t_status = str(getattr(trace, "status", ""))
        if t_status != "completed":
            raise _err("backward_incomplete", f"backward trace {getattr(trace, 'trace_id', '?')} is {t_status}; complete its reverse pass before optimizer handoff",
                       status=409, reason="backward_incomplete", trace_id=getattr(trace, "trace_id", None),
                       trace_status=t_status)
        t_binding = copy.deepcopy(dict(getattr(trace, "binding", {}) or {}))
        if t_binding.get("model_revision") is not None and int(t_binding["model_revision"]) != int(self.binding.get("model_revision", -1)):
            raise _err("stale", "backward trace model_revision does not match optimizer session binding",
                       status=409, reason="binding_mismatch", field="model_revision")
        if t_binding.get("tokenizer_fingerprint") is not None and str(t_binding["tokenizer_fingerprint"]) != str(self.binding.get("tokenizer_fingerprint")):
            raise _err("stale", "backward trace tokenizer does not match optimizer session binding",
                       status=409, reason="binding_mismatch", field="tokenizer_fingerprint")
        loss_out = getattr(trace, "loss_out", {}) or {}
        reduction = loss_out.get("reduction") if isinstance(loss_out, Mapping) else None
        if not isinstance(reduction, Mapping):
            reduction = dict(getattr(trace, "reduction_meta", {}) or {})
        den = _finite_float(reduction.get("denominator"))
        if den is None or den <= 0.0:
            raise _err("empty_batch_policy", "backward trace has no positive valid-token denominator; nothing to accumulate",
                       status=409, reason="empty_batch", denominator=reduction.get("denominator"))
        param_grads = getattr(trace, "param_grads", {}) or {}
        branches = getattr(trace, "param_branches", {}) or {}
        frozen_groups = set(getattr(trace, "frozen_groups", set()) or set())
        edit_stack = copy.deepcopy(list(getattr(trace, "edit_stack", []) or []))
        edits = [
            {"edit_id": e.get("edit_id"), "scope": e.get("scope"), "operation": e.get("operation"),
             "param": e.get("param"), "status": e.get("status"), "value": e.get("value")}
            for e in edit_stack
        ]
        edited = bool(edits)
        trace_id = str(getattr(trace, "trace_id", ""))
        idx = int(microbatch_index) if microbatch_index is not None else (len(self.microbatches) + 1)

        # ---- validate everything on copies before mutating the session
        adds: dict[str, torch.Tensor] = {}
        meta_params: dict[str, dict[str, Any]] = {}
        present_list: list[str] = []
        zero_params: list[str] = []
        missing_params: list[str] = []
        frozen_missing: list[str] = []
        for can in self._ordered_params():
            cm = self.by_canonical[can]
            uses = len(branches.get(can) or []) if isinstance(branches, Mapping) else 0
            grad = param_grads.get(can) if isinstance(param_grads, Mapping) else None
            is_frozen = can in frozen_groups
            present = bool(uses > 0 and isinstance(grad, torch.Tensor) and not is_frozen)
            if present:
                g = grad.detach().to("cpu", torch.float32)
                if list(g.shape) != list(cm["shape"]):
                    raise _err("shape_mismatch", f"gradient shape for {can!r} does not match parameter shape",
                               status=409, reason="shape_mismatch", param=can,
                               gradient_shape=list(g.shape), parameter_shape=list(cm["shape"]))
                if not bool(torch.isfinite(g).all().item()):
                    raise _err("nonfinite_gradient", f"gradient for {can!r} contains non-finite values; handoff aborted atomically",
                               status=409, reason="nonfinite_gradient", param=can, microbatch_index=idx,
                               trace_id=trace_id, session_unchanged=True)
                scaled = g * float(den)
                if not bool(torch.isfinite(scaled).all().item()):
                    raise _err("nonfinite_gradient", f"valid-token weighted gradient for {can!r} overflowed; handoff aborted atomically",
                               status=409, reason="nonfinite_gradient", param=can, microbatch_index=idx,
                               trace_id=trace_id, session_unchanged=True)
                existing = self.accum.get(can, {}).get("sum")
                candidate = (existing.detach().clone() if isinstance(existing, torch.Tensor) else torch.zeros_like(scaled)) + scaled
                if not bool(torch.isfinite(candidate).all().item()):
                    raise _err("nonfinite_gradient", f"accumulated gradient for {can!r} became non-finite; handoff aborted atomically",
                               status=409, reason="nonfinite_gradient", param=can, microbatch_index=idx,
                               trace_id=trace_id, session_unchanged=True)
                adds[can] = scaled
                meta_params[can] = {"uses_total": int(uses), "gradient_l2": float(torch.linalg.vector_norm(g.to(torch.float64)).item()),
                                    "weighted_l2": float(torch.linalg.vector_norm(scaled.to(torch.float64)).item()),
                                    "all_zero": bool(torch.count_nonzero(g).item() == 0)}
                present_list.append(can)
                if meta_params[can]["all_zero"]:
                    zero_params.append(can)
            elif is_frozen:
                frozen_missing.append(can)
                missing_params.append(can)
            else:
                missing_params.append(can)

        # memory limit check (new accumulator buffers)
        new_bytes = sum(self.by_canonical[c]["bytes"] for c in present_list
                        if not isinstance(self.accum.get(c, {}).get("sum"), torch.Tensor))
        projected = self._state_bytes() + new_bytes
        if projected > MAX_STATE_BYTES:
            raise _err("optimizer_memory_limit",
                       f"optimizer session state would need {projected} bytes, above the {MAX_STATE_BYTES} byte limit",
                       status=409, reason="optimizer_memory_limit", estimate_bytes=projected,
                       limit_bytes=MAX_STATE_BYTES, hint="narrow backward param_scope or raise LAB_OPTIMIZER_MAX_STATE_BYTES explicitly")

        # ---- atomic apply
        n = len(self.microbatches) + 1
        mb_record = {
            "microbatch_index": n,
            "trace_id": trace_id,
            "plan_id": t_binding.get("plan_id"),
            "plan_revision": t_binding.get("plan_revision"),
            "binding_fingerprint": t_binding.get("binding_fingerprint"),
            "model_revision": t_binding.get("model_revision", self.binding.get("model_revision")),
            "objective": t_binding.get("objective"),
            "valid_token_weight": float(den),
            "denominator_formula": "Σ_i w_i over included target tokens with positive weight (loss reduction denominator)",
            "gradient_source": "backward.param_grads after edits" if edited else "backward.param_grads",
            "edited": bool(edited),
            "edits": edits,
            "present_params": len(present_list),
            "zero_gradient_params": len(zero_params),
            "missing_params": len(missing_params),
            "frozen_params": len(frozen_missing),
            "present_param_names": list(present_list),
            "zero_param_names": list(zero_params),
            "frozen_param_names": list(frozen_missing),
        }
        for can in present_list:
            rec = self.accum.get(can)
            if rec is None:
                rec = {"sum": torch.zeros(list(self.by_canonical[can]["shape"]), dtype=torch.float32),
                       "present": False, "uses": 0, "contributions": []}
                self.accum[can] = rec
            rec["sum"] = (rec["sum"] + adds[can]).detach().to(torch.float32)
            rec["present"] = True
            rec["uses"] = int(rec.get("uses", 0)) + int(meta_params[can]["uses_total"])
            rec.setdefault("contributions", []).append({
                "microbatch_index": n,
                "trace_id": trace_id,
                "valid_token_weight": float(den),
                "uses": int(meta_params[can]["uses_total"]),
                "gradient_l2": meta_params[can]["gradient_l2"],
                "weighted_l2": meta_params[can]["weighted_l2"],
                "all_zero": meta_params[can]["all_zero"],
                "edited": bool(edited),
            })
        self.accum_denominator = float(self.accum_denominator) + float(den)
        self.microbatches.append(mb_record)
        if self.status == "committed":
            self.status = "ready"
        self.revision += 1
        return {
            "ok": True,
            "handoff": copy.deepcopy(mb_record),
            "microbatch_index": n,
            "accumulation": {
                "microbatches": len(self.microbatches),
                "accumulation_steps_target": int(self.config["accumulation_steps"]),
                "total_valid_tokens": float(self.accum_denominator),
                "formula": "accumulated numerator gradient = Σ_i valid_tokens_i * g_i; reduced raw gradient = numerator / Σ_i valid_tokens_i",
                "ready_to_step": True,
            },
        }

    # ----------------------------------------------------------- accumulation
    def _raw_gradients(self) -> dict[str, torch.Tensor]:
        total = float(self.accum_denominator)
        if total <= 0.0:
            return {}
        out: dict[str, torch.Tensor] = {}
        for can in self._ordered_params():
            rec = self.accum.get(can)
            if not rec or not rec.get("present") or not isinstance(rec.get("sum"), torch.Tensor):
                continue
            g = rec["sum"].detach().to(torch.float32) / total
            if not bool(torch.isfinite(g).all().item()):
                raise _err("nonfinite_gradient", f"reduced gradient for {can!r} is non-finite; update aborted atomically",
                           status=409, reason="nonfinite_gradient", param=can, step_before=self.global_step,
                           step_after=self.global_step, weights_unchanged=True, session_state_unchanged=True)
            out[can] = g
        return out

    # ------------------------------------------------------------------ step
    def step(self) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        if self.status == "stepped":
            raise _err("pending_step", "a step is already pending before commit; commit or discard it first",
                       status=409, reason="pending_step", session_id=self.session_id)
        if self.status not in ("ready", "committed"):
            raise _err("invalid_state", f"cannot step optimizer session in state {self.status}",
                       status=409, reason="invalid_state", state=self.status)
        if not self.microbatches:
            raise _err("no_accumulation", "no microbatch gradients have been handed off yet",
                       status=409, reason="no_accumulation", session_id=self.session_id)
        cfg = self.config
        sched = schedule_multiplier(cfg["schedule"], self.global_step)
        raw_all = self._raw_gradients()
        active: list[str] = []
        frozen_params: list[str] = []
        missing_params: list[str] = []
        zero_params: list[str] = []
        for can in self._ordered_params():
            rg = self._resolved_group(can)
            rec = self.accum.get(can)
            present = bool(rec and rec.get("present"))
            if present:
                if rg["frozen"]:
                    frozen_params.append(can)
                else:
                    active.append(can)
                    if can in raw_all and bool(torch.count_nonzero(raw_all[can]).item() == 0):
                        zero_params.append(can)
            else:
                missing_params.append(can)
        if not active:
            result = self._skipped_result("all_present_parameters_frozen_or_missing", sched,
                                          raw_all, frozen_params, missing_params)
            return {
                "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                "session_id": self.session_id, "status": self.status,
                "skipped": True, "update": result, "session": self.state_payload(include_update=True),
            }

        active_grads = {c: raw_all[c] for c in active if c in raw_all}
        clip = clip_global_norm(active_grads, cfg.get("clip_norm"))
        clipped = clip["clipped_grads"]
        for can, cg in clipped.items():
            if not bool(torch.isfinite(cg).all().item()):
                raise _err("nonfinite_update", f"clipped gradient for {can!r} is non-finite; update aborted atomically",
                           status=409, reason="nonfinite_update", param=can,
                           step_before=self.global_step, step_after=self.global_step,
                           weights_unchanged=True, session_state_unchanged=True)

        # ---- compute candidate tensors on copies; no session mutation yet
        new_weights: dict[str, torch.Tensor] = {}
        new_moments: dict[str, dict[str, torch.Tensor | None]] = {}
        new_param_steps: dict[str, int] = {}
        param_entries: list[dict[str, Any]] = []
        optimizer = cfg["optimizer"]
        versions_before = {"state": None}
        total_before = self._state_bytes()
        projected_added = 0

        for can in self._ordered_params():
            cm = self.by_canonical[can]
            rg = self._resolved_group(can)
            rec = self.accum.get(can)
            present = bool(rec and rec.get("present"))
            weight_before_t = self._current_weight_summary_tensor(can)
            base_entry: dict[str, Any] = {
                "param": can,
                "aliases": list(cm["aliases"]),
                "shape": list(cm["shape"]),
                "numel": int(cm["numel"]),
                "layer": int(cm["layer"]),
                "kind": cm["kind"],
                "shared": bool(cm["shared"]),
                "tied_shared": bool(cm["tied_shared"]),
                "group_id": rg["group_id"],
                "group_name": rg["group_name"],
                "frozen": bool(rg["frozen"]),
                "gradient_status": "missing",
                "updated": False,
            }
            if not present or rg["frozen"] or can not in clipped:
                if not present:
                    reason = "missing_gradient_no_contribution_or_frozen_in_backward"
                    gstatus = "missing"
                elif rg["frozen"]:
                    reason = "frozen_group"
                    gstatus = "frozen"
                else:
                    reason = "missing_gradient"
                    gstatus = "missing"
                entry = {
                    **base_entry,
                    "gradient_status": gstatus,
                    "updated": False,
                    "reason": reason,
                    "weight_before": _summary(weight_before_t),
                    "weight_after": _summary(weight_before_t),
                    "raw_gradient": _summary(raw_all.get(can)) if can in raw_all else None,
                    "clipped_gradient": None,
                    "scheduled_lr": None,
                    "source": "skipped_parameter",
                }
                param_entries.append(entry)
                continue
            raw_g = raw_all[can]
            clipped_g = clipped[can]
            lr_group = float(rg["lr"]) * float(sched["factor"])
            if not math.isfinite(lr_group):
                raise _err("nonfinite_update", f"scheduled learning rate for {can!r} is non-finite; update aborted atomically",
                           status=409, reason="nonfinite_update", param=can,
                           step_before=self.global_step, step_after=self.global_step,
                           weights_unchanged=True, session_state_unchanged=True)
            before_w = self._weight_for_update(can)
            if list(before_w.shape) != list(cm["shape"]):
                raise _err("shape_mismatch", f"cached weight shape for {can!r} differs from parameter shape",
                           status=409, reason="shape_mismatch", param=can)
            added_before = self._weight_was_cached(can)
            if optimizer == "sgd":
                mom_before = self.state["momentum"].get(can)
                # projected bytes for new state buffers
                if not added_before:
                    projected_added += cm["bytes"]
                if float(rg["momentum"]) != 0.0 and mom_before is None:
                    projected_added += cm["bytes"]
                out = sgd_update(
                    before_w, clipped_g, lr=lr_group, momentum=float(rg["momentum"]),
                    weight_decay=float(rg["weight_decay"]), momentum_buffer=mom_before,
                )
                mom_after = out["momentum_buffer_after"]
                check_tensors = [out["weight_after"], out["effective_grad"], out["update"]]
                if mom_after is not None:
                    check_tensors += [out["momentum_buffer_before"], mom_after] if out["momentum_buffer_before"] is not None else [mom_after]
                if out["decoupled_decay"] is not None:
                    check_tensors.append(out["decoupled_decay"])
                if not _all_finite(*check_tensors):
                    raise _err("nonfinite_update", f"SGD update for {can!r} produced non-finite values; update aborted atomically",
                               status=409, reason="nonfinite_update", param=can, optimizer="sgd",
                               step_before=self.global_step, step_after=self.global_step,
                               weights_unchanged=True, session_state_unchanged=True)
                new_weights[can] = out["weight_after"].detach().to(torch.float32)
                if mom_after is not None:
                    new_moments.setdefault(can, {})["momentum"] = mom_after.detach().to(torch.float32)
                else:
                    new_moments.setdefault(can, {})["momentum"] = None
                entry = {
                    **base_entry,
                    "gradient_status": "zero" if bool(torch.count_nonzero(raw_g).item() == 0) else "present",
                    "updated": True,
                    "reason": None,
                    "weight_before": _summary(out["weight_before"]),
                    "weight_after": _summary(out["weight_after"]),
                    "raw_gradient": _summary(raw_g),
                    "clipped_gradient": _summary(clipped_g),
                    "global_grad_norm": clip["global_grad_norm"],
                    "clip": copy.deepcopy({k: v for k, v in clip.items() if k != "clipped_grads"}),
                    "effective_gradient": _summary(out["effective_grad"]),
                    "moments": {
                        "momentum": {
                            "before": _summary(out["momentum_buffer_before"]),
                            "after": _summary(out["momentum_buffer_after"]),
                            "initialized_this_step": bool(out["momentum_initialized"]),
                        },
                    },
                    "bias_correction": None,
                    "normalized_direction": _summary(out["normalized_direction"]),
                    "decoupled_decay": None,
                    "coupled_decay_contribution": _summary(out["coupled_decay_contribution"]),
                    "weight_decay_mode": "coupled",
                    "weight_decay": float(rg["weight_decay"]),
                    "weight_decay_base": float(rg["weight_decay_base"]),
                    "decay_rule": rg["decay_rule"],
                    "no_decay": bool(rg["no_decay"]),
                    "base_lr": float(rg["lr"]),
                    "schedule_factor": float(sched["factor"]),
                    "scheduled_lr": float(lr_group),
                    "update": _summary(out["update"]),
                    "weight_change": _summary((out["weight_after"] - out["weight_before"]).detach()),
                    "param_step_before": None,
                    "param_step_after": None,
                    "formula": out["formula"],
                    "source": "sgd_update",
                }
                param_entries.append(entry)
            else:
                b1, b2 = float(rg["betas"][0]), float(rg["betas"][1])
                m_before = self.state["exp_avg"].get(can)
                v_before = self.state["exp_avg_sq"].get(can)
                if not added_before:
                    projected_added += cm["bytes"]
                if m_before is None:
                    projected_added += cm["bytes"]
                if v_before is None:
                    projected_added += cm["bytes"]
                pstep_before = int(self.param_steps.get(can, 0))
                out = adamw_update(
                    before_w, clipped_g, lr=lr_group, beta1=b1, beta2=b2, eps=float(rg["eps"]),
                    weight_decay=float(rg["weight_decay"]), exp_avg=m_before, exp_avg_sq=v_before,
                    param_step=pstep_before,
                )
                if not _all_finite(
                    out["weight_after"], out["exp_avg_after"], out["exp_avg_sq_after"],
                    out["normalized_direction"], out["update"], out["decoupled_decay"],
                    out["weight_decay_applied"], out["m_hat"], out["v_hat"], out["denom"],
                ):
                    raise _err("nonfinite_update", f"AdamW update for {can!r} produced non-finite values; update aborted atomically",
                               status=409, reason="nonfinite_update", param=can, optimizer="adamw",
                               step_before=self.global_step, step_after=self.global_step,
                               weights_unchanged=True, session_state_unchanged=True)
                new_weights[can] = out["weight_after"].detach().to(torch.float32)
                new_moments.setdefault(can, {})["exp_avg"] = out["exp_avg_after"].detach().to(torch.float32)
                new_moments.setdefault(can, {})["exp_avg_sq"] = out["exp_avg_sq_after"].detach().to(torch.float32)
                new_param_steps[can] = int(out["param_step_after"])
                entry = {
                    **base_entry,
                    "gradient_status": "zero" if bool(torch.count_nonzero(raw_g).item() == 0) else "present",
                    "updated": True,
                    "reason": None,
                    "weight_before": _summary(out["weight_before"]),
                    "weight_after": _summary(out["weight_after"]),
                    "raw_gradient": _summary(raw_g),
                    "clipped_gradient": _summary(clipped_g),
                    "global_grad_norm": clip["global_grad_norm"],
                    "clip": copy.deepcopy({k: v for k, v in clip.items() if k != "clipped_grads"}),
                    "effective_gradient": _summary(clipped_g),
                    "moments": {
                        "exp_avg": {
                            "before": _summary(out["exp_avg_before"]),
                            "after": _summary(out["exp_avg_after"]),
                        },
                        "exp_avg_sq": {
                            "before": _summary(out["exp_avg_sq_before"]),
                            "after": _summary(out["exp_avg_sq_after"]),
                        },
                    },
                    "bias_correction": {
                        "param_step": int(out["param_step_after"]),
                        "beta1": b1, "beta2": b2,
                        "bias_correction1": float(out["bias_correction1"]),
                        "bias_correction2": float(out["bias_correction2"]),
                        "bias_correction2_sqrt": float(out["bias_correction2_sqrt"]),
                        "formula": "bc1 = 1 - beta1^t; bc2 = 1 - beta2^t; m_hat = m / bc1; v_hat = v / bc2; denom = sqrt(v)/sqrt(bc2) + eps",
                    },
                    "normalized_direction": _summary(out["normalized_direction"]),
                    "decoupled_decay": _summary(out["decoupled_decay"]),
                    "weight_decay_applied_intermediate": _summary(out["weight_decay_applied"]),
                    "weight_decay_mode": "decoupled",
                    "weight_decay": float(rg["weight_decay"]),
                    "weight_decay_base": float(rg["weight_decay_base"]),
                    "decay_rule": rg["decay_rule"],
                    "no_decay": bool(rg["no_decay"]),
                    "base_lr": float(rg["lr"]),
                    "schedule_factor": float(sched["factor"]),
                    "scheduled_lr": float(lr_group),
                    "update": _summary(out["update"]),
                    "weight_change": _summary((out["weight_after"] - out["weight_before"]).detach()),
                    "param_step_before": int(out["param_step_before"]),
                    "param_step_after": int(out["param_step_after"]),
                    "formula": out["formula"],
                    "source": "adamw_update",
                }
                param_entries.append(entry)

        projected_total = total_before + projected_added
        if projected_total > MAX_STATE_BYTES:
            raise _err("optimizer_memory_limit",
                       f"optimizer update would need {projected_total} bytes of session state, above the {MAX_STATE_BYTES} byte limit",
                       status=409, reason="optimizer_memory_limit", estimate_bytes=projected_total,
                       limit_bytes=MAX_STATE_BYTES, step_before=self.global_step, step_after=self.global_step,
                       weights_unchanged=True, session_state_unchanged=True)

        # ---- atomic apply to session state (shadow only)
        snap = self._snapshot_runtime()
        self.pending_snapshot = snap
        for can, w in new_weights.items():
            self.state["weights"][can] = w.detach().clone()
        for can, moments in new_moments.items():
            for name, tensor in moments.items():
                if tensor is None:
                    self.state[name].pop(can, None)
                else:
                    self.state[name][can] = tensor.detach().clone()
        for can, pstep in new_param_steps.items():
            self.param_steps[can] = int(pstep)
        step_before = int(self.global_step)
        self.global_step = step_before + 1
        consumed_microbatches = copy.deepcopy(self.microbatches)
        consumed_den = float(self.accum_denominator)
        self.accum = {}
        self.accum_denominator = 0.0
        self.microbatches = []
        self.status = "stepped"
        self.revision += 1
        update_id = "upd-" + uuid.uuid4().hex[:12]
        updates = [p for p in param_entries if p.get("updated")]
        summary = {
            "updated_params": len(updates),
            "frozen_params": len(frozen_params),
            "missing_params": len(missing_params),
            "zero_gradient_updated_params": len(zero_params),
            "total_updated_elements": int(sum(int(p["numel"]) for p in updates)),
            "global_grad_norm": clip["global_grad_norm"],
            "clip_applied": bool(clip["applied"]),
            "weight_change_l2": math.sqrt(sum(
                float(((p.get("weight_change") or {}).get("l2") or 0.0) ** 2) for p in updates
            )),
        }
        update = {
            "ok": True,
            "schema": OPTIMIZER_SCHEMA,
            "version": OPTIMIZER_VERSION,
            "update_id": update_id,
            "session_id": self.session_id,
            "skipped": False,
            "committed": False,
            "optimizer": optimizer,
            "step_before": step_before,
            "step_after": int(self.global_step),
            "global_step": int(self.global_step),
            "scheduler_before": copy.deepcopy(sched),
            "scheduler_after": copy.deepcopy(schedule_multiplier(cfg["schedule"], int(self.global_step))),
            "config": copy.deepcopy(cfg),
            "schedule": copy.deepcopy(sched),
            "clipping": copy.deepcopy({k: v for k, v in clip.items() if k != "clipped_grads"}),
            "reduction": {
                "formula": "raw_gradient = (Σ_i valid_tokens_i * g_i) / (Σ_i valid_tokens_i); valid_tokens_i = loss reduction denominator (Σ included positive-weight target tokens)",
                "reduction_order": [
                    "1. absorb completed backward trace gradients in handoff order",
                    "2. weight each microbatch mean gradient by its valid-token count (denominator)",
                    "3. sum weighted numerators per canonical parameter",
                    "4. divide by total valid-token count to obtain raw gradient",
                    "5. compute global L2 norm and clip active non-frozen gradients",
                    "6. apply optimizer per-group hyperparameters + scheduled lr",
                    "7. expose before/after values and pending proposal (live weights unchanged until commit)",
                ],
                "total_valid_tokens": consumed_den,
                "microbatches": consumed_microbatches,
                "accumulation_steps_configured": int(cfg["accumulation_steps"]),
                "microbatch_count": len(consumed_microbatches),
                "partial_accumulation": bool(len(consumed_microbatches) < int(cfg["accumulation_steps"])),
                "valid_token_weighting": "every microbatch gradient is scaled by its denominator before summation; unequal microbatches match the equivalent single batch",
                "source": "explicit_weighted_accumulation",
            },
            "params": param_entries,
            "summary": summary,
            "labels": {
                "authoritative": "gradient reduction, clipping, SGD/AdamW moments, bias corrections, decoupled decay, scheduled rate and before/after weights are computed in Python/PyTorch",
                "true_execution": "step executes one real optimizer update on private session shadow weights and state; live weights are untouched until commit",
                "derived": "tensor summaries, previews, norms, counts and formatted formulas are derived displays of computed tensors",
                "precommit": "status='stepped': update is pending before commit; commit publishes it to the live model and bumps model.version/cache, discard rolls the session back",
                "non_mutating_live": "live model.W, .grad buffers and global RNG are unchanged by step/fork/edit; only explicit commit writes live weights",
            },
            "source_labels": copy.deepcopy(SOURCE_LABELS),
        }
        self.pending = {"update": copy.deepcopy(update), "updated_params": list(new_weights.keys()),
                        "update_id": update_id}
        self.last_update = copy.deepcopy(update)
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "status": "stepped",
            "skipped": False, "update": update, "session": self.state_payload(include_update=True),
        }

    def _weight_was_cached(self, can: str) -> bool:
        return can in self.state["weights"]

    def _current_weight_summary_tensor(self, can: str) -> torch.Tensor | None:
        t = self.state["weights"].get(can)
        if t is None:
            t = self._read_live_weight(can)
        return t.detach().to(torch.float32) if isinstance(t, torch.Tensor) else None

    def _skipped_result(self, reason: str, sched: Mapping[str, Any], raw_all: Mapping[str, torch.Tensor],
                        frozen_params: Sequence[str], missing_params: Sequence[str]) -> dict[str, Any]:
        entries = []
        for can in self._ordered_params():
            cm = self.by_canonical[can]
            rg = self._resolved_group(can)
            entries.append({
                "param": can, "aliases": list(cm["aliases"]), "shape": list(cm["shape"]),
                "numel": int(cm["numel"]), "group_id": rg["group_id"], "frozen": bool(rg["frozen"]),
                "updated": False,
                "gradient_status": "frozen" if can in frozen_params else "missing",
                "reason": "frozen_group" if can in frozen_params else "missing_gradient_no_contribution_or_frozen_in_backward",
                "raw_gradient": _summary(raw_all.get(can)) if can in raw_all else None,
                "weight_before": _summary(self._current_weight_summary_tensor(can)),
                "weight_after": _summary(self._current_weight_summary_tensor(can)),
                "scheduled_lr": float(rg["lr"]) * float(sched["factor"]),
                "source": "skipped_parameter",
            })
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "update_id": "skip-" + uuid.uuid4().hex[:12],
            "session_id": self.session_id, "skipped": True, "committed": False,
            "skip_reason": reason,
            "skipped_reasons": {
                "frozen_params": len(frozen_params), "missing_params": len(missing_params),
                "note": "no non-frozen parameter has a present (used) gradient; no weight, moment, step counter or scheduler changed",
            },
            "optimizer": self.config["optimizer"],
            "step_before": int(self.global_step), "step_after": int(self.global_step),
            "global_step": int(self.global_step),
            "scheduler_before": copy.deepcopy(dict(sched)),
            "scheduler_after": copy.deepcopy(dict(sched)),
            "scheduler_preserved": True,
            "step_counter_preserved": True,
            "config": copy.deepcopy(self.config),
            "schedule": copy.deepcopy(dict(sched)),
            "params": entries,
            "summary": {"updated_params": 0, "frozen_params": len(frozen_params),
                        "missing_params": len(missing_params), "zero_gradient_updated_params": 0},
            "labels": {
                "authoritative": "skipped update decision is computed in Python from gradient presence and group freeze state",
                "preserved": "step counter, scheduler, moments, weights and accumulated gradients are unchanged by a skipped update",
            },
            "source_labels": copy.deepcopy(SOURCE_LABELS),
        }

    # ---------------------------------------------------------------- commit
    def commit(self, live_model: Any, live_session: Any = None) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        if self.status != "stepped" or not isinstance(self.pending, dict):
            raise _err("no_pending_update", "there is no pending optimizer update to commit",
                       status=409, reason="no_pending_update", session_id=self.session_id, state=self.status)
        if live_model is None:
            raise _err("model_unloaded", "no live model is loaded", status=409, reason="model_unloaded")
        cur_version = int(getattr(live_model, "version", 0) or 0)
        cur_fp = _live_fingerprint(live_model)
        if cur_version != int(self.live_version) or cur_fp != str(self.live_fingerprint):
            raise _err("stale", "live model weights changed since this optimizer session snapshot; commit aborted",
                       status=409, reason="model_weights_changed",
                       bound_model_version=int(self.live_version), current_model_version=cur_version,
                       bound_fingerprint=str(self.live_fingerprint), current_fingerprint=cur_fp)
        updated_params = list(self.pending.get("updated_params") or [])
        # Validate shapes/targets before touching live weights
        plan: list[tuple[str, str, torch.Tensor, torch.Tensor]] = []
        for can in updated_params:
            new_t = self.state["weights"].get(can)
            if not isinstance(new_t, torch.Tensor):
                raise _err("missing_weight", f"pending weight for {can!r} is missing", status=500,
                           reason="missing_weight")
            cm = self.by_canonical[can]
            aliases = list(cm["aliases"])
            found = False
            for alias in aliases:
                live_t = live_model.W.get(alias)
                if live_t is None:
                    continue
                if list(live_t.shape) != list(new_t.shape):
                    raise _err("shape_mismatch", f"live tensor {alias!r} shape differs from pending update",
                               status=409, reason="shape_mismatch", param=can, alias=alias)
                plan.append((can, alias, live_t, new_t))
                found = True
            if not found:
                raise _err("missing_weight", f"no live tensor alias found for {can!r}", status=409,
                           reason="missing_weight", param=can)
        backups = [(alias, live_t.detach().clone()) for _can, alias, live_t, _new_t in plan]
        try:
            for can, alias, live_t, new_t in plan:
                live_t.copy_(new_t.detach().to(dtype=live_t.dtype, device=live_t.device))
            if live_session is not None and hasattr(live_session, "weights_changed"):
                live_session.weights_changed()
            else:
                live_model.version = int(getattr(live_model, "version", 0) or 0) + 1
        except Exception as exc:
            for alias, backup in backups:
                try:
                    live_model.W[alias].copy_(backup)
                except Exception:
                    pass
            raise _err("commit_failed", f"could not publish optimizer update: {type(exc).__name__}: {exc}",
                       status=500, reason="commit_failed") from None
        self.live_version = int(getattr(live_model, "version", 0) or 0)
        self.live_fingerprint = _live_fingerprint(live_model)
        self.binding["model_version"] = self.live_version
        self.binding["live_fingerprint"] = self.live_fingerprint
        result = copy.deepcopy(self.pending.get("update") or {})
        result["committed"] = True
        result["published_to_live_model"] = True
        result["model_version_after"] = self.live_version
        result["live_fingerprint_after"] = self.live_fingerprint
        result["published_params"] = len(updated_params)
        result["labels"] = {
            **copy.deepcopy(result.get("labels") or {}),
            "commit": "commit copied the pending session shadow weights into live model.W once per canonical (tied/shared) parameter group and invalidated caches via Session.weights_changed",
        }
        self.history.append({
            "update_id": result.get("update_id"),
            "step": result.get("step_after"),
            "optimizer": result.get("optimizer"),
            "updated_params": (result.get("summary") or {}).get("updated_params"),
            "published_params": len(updated_params),
            "global_grad_norm": (result.get("clipping") or {}).get("global_grad_norm"),
            "model_version_after": self.live_version,
            "committed_at": time.time(),
        })
        if len(self.history) > MAX_HISTORY:
            self.history = self.history[-MAX_HISTORY:]
        self.last_update = copy.deepcopy(result)
        self.pending = None
        self.pending_snapshot = None
        self.status = "committed"
        self.revision += 1
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "status": "committed",
            "committed": True, "update": result,
            "model_version": self.live_version,
            "live_weights_changed": True,
            "session": self.state_payload(include_update=True),
        }

    def discard(self) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        if self.status != "stepped" or self.pending_snapshot is None:
            raise _err("no_pending_update", "there is no pending optimizer update to discard",
                       status=409, reason="no_pending_update", session_id=self.session_id, state=self.status)
        restored_step = int((self.pending_snapshot or {}).get("global_step", self.global_step))
        self._restore_runtime(self.pending_snapshot)
        self.pending = None
        self.pending_snapshot = None
        self.status = "ready"
        self.revision += 1
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "discarded": True, "status": "ready",
            "restored_step": restored_step, "live_weights_unchanged": True,
            "session": self.state_payload(include_update=True),
        }

    def fork(self, new_id: str) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        clone = self._clone_for_fork(new_id)
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "forked": True, "source_session_id": self.session_id,
            "session": clone.state_payload(include_update=True),
        }

    # ---------------------------------------------------- configuration edits
    def update_config(self, patch: Any) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        new_cfg = validate_config(patch, base=self.config)
        backup = self._undo_pending_for_fork_edit()
        try:
            self.config = new_cfg
            self.revision += 1
            self._log_edit("config", {"config": copy.deepcopy(new_cfg)})
        except Exception:
            self._restore_fork_edit_backup(backup)
            raise
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "config": copy.deepcopy(self.config),
            "session": self.state_payload(include_update=True),
        }

    def update_group(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "group edit body must be an object", reason="invalid_request")
        data = {k: v for k, v in body.items() if k != "session_id"}
        unknown = sorted(str(k) for k in data.keys() if str(k) not in GROUP_ALLOWED_FIELDS)
        if unknown:
            raise _err("invalid_request", f"unknown group field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown, allowed=sorted(GROUP_ALLOWED_FIELDS))
        create_raw = data.get("create", False)
        if not isinstance(create_raw, bool):
            raise _err("invalid_request", "create must be a boolean", reason="invalid_request", field="create")
        create = create_raw
        if create:
            gid = str(data.get("group_id") or ("group-" + uuid.uuid4().hex[:6]))
            if any(g["group_id"] == gid for g in self.groups):
                raise _err("invalid_request", f"group_id {gid!r} already exists", reason="duplicate_group_id",
                           group_id=gid)
        else:
            gid = data.get("group_id")
            if not isinstance(gid, str) or not gid:
                raise _err("invalid_request", "group_id is required", reason="missing_field", field="group_id")
        params_raw = data.get("params")
        members: list[str] | None = None
        if params_raw is not None:
            if not isinstance(params_raw, list) or not all(isinstance(x, str) for x in params_raw):
                raise _err("invalid_request", "params must be a list of stored tensor names",
                           reason="invalid_params", field="params")
            members = []
            for name in params_raw:
                can = self.name_to_canonical.get(name)
                if can is None:
                    raise _err("invalid_request", f"unknown parameter tensor {name!r}", reason="unknown_tensor",
                               tensor=name)
                if can not in members:
                    members.append(can)
        overrides = {}
        for field in GROUP_OVERRIDE_FIELDS:
            if field in data:
                overrides[field] = _validate_group_override(field, data[field])
        name = data.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise _err("invalid_request", "name must be a non-empty string", reason="invalid_group_name")
        frozen = data.get("frozen")
        if frozen is not None and not isinstance(frozen, bool):
            raise _err("invalid_request", "frozen must be a boolean", reason="invalid_group_frozen")
        backup = self._undo_pending_for_fork_edit()
        try:
            if create:
                new_group = {
                    "group_id": gid, "name": name or gid, "members": [], "frozen": bool(frozen) if frozen is not None else False,
                    "lr": None, "momentum": None, "betas": None, "eps": None, "weight_decay": None,
                }
                new_group.update(overrides)
                if members is None:
                    raise _err("invalid_request", "create requires params", reason="missing_field", field="params")
                # remove from old groups, keep every canonical assigned
                for can in members:
                    for g in self.groups:
                        if can in g["members"]:
                            g["members"] = [m for m in g["members"] if m != can]
                    new_group["members"].append(can)
                self.groups = [g for g in self.groups if g["members"]] + [new_group]
                self.revision += 1
                self._log_edit("group_create", {"group": copy.deepcopy(new_group)})
            else:
                target = None
                for g in self.groups:
                    if g["group_id"] == gid:
                        target = g
                        break
                if target is None:
                    raise _err("not_found", f"unknown parameter group {gid!r}", status=404,
                               reason="group_not_found", group_id=gid)
                if name is not None:
                    target["name"] = name
                if frozen is not None:
                    target["frozen"] = bool(frozen)
                target.update(overrides)
                if members is not None:
                    moved_out = [m for m in target["members"] if m not in members]
                    for can in members:
                        if can not in target["members"]:
                            for g in self.groups:
                                if g is not target and can in g["members"]:
                                    g["members"] = [m for m in g["members"] if m != can]
                    target["members"] = list(members)
                    if moved_out:
                        fallback = next((g for g in self.groups if g is not target and g["group_id"] == "other"), None)
                        if fallback is None:
                            fallback = {"group_id": "other", "name": "norms / other", "members": [],
                                        "frozen": False, "lr": None, "momentum": None, "betas": None,
                                        "eps": None, "weight_decay": None}
                            self.groups.append(fallback)
                        for can in moved_out:
                            if can not in fallback["members"]:
                                fallback["members"].append(can)
                self.revision += 1
                self._log_edit("group_update", {"group": copy.deepcopy(target)})
        except Exception:
            self._restore_fork_edit_backup(backup)
            raise
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id,
            "groups": self._groups_public(),
            "session": self.state_payload(include_update=True),
        }

    def reset_moments(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        body = body or {}
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "reset moments body must be an object", reason="invalid_request")
        allowed = {"scope", "group_id", "param"}
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise _err("invalid_request", f"unknown reset field(s): {', '.join(unknown)}", reason="unknown_field",
                       fields=unknown)
        scope = body.get("scope", "all")
        if scope == "all":
            cans = self._ordered_params()
        elif scope == "group":
            gid = body.get("group_id")
            g = next((g for g in self.groups if g["group_id"] == gid), None)
            if g is None:
                raise _err("not_found", f"unknown parameter group {gid!r}", status=404, reason="group_not_found")
            cans = list(g["members"])
        elif scope == "param":
            name = body.get("param")
            can = self.name_to_canonical.get(name) if isinstance(name, str) else None
            if can is None:
                raise _err("invalid_request", f"unknown parameter tensor {name!r}", reason="unknown_tensor")
            cans = [can]
        else:
            raise _err("invalid_request", "scope must be all, group or param", reason="invalid_scope",
                       field="scope")
        backup = self._undo_pending_for_fork_edit()
        try:
            for can in cans:
                for kind in MOMENTS:
                    self.state[kind].pop(can, None)
                self.param_steps.pop(can, None)
            self.revision += 1
            self._log_edit("reset_moments", {"scope": scope, "params": list(cans),
                                             "group_id": body.get("group_id"), "param": body.get("param")})
        except Exception:
            self._restore_fork_edit_backup(backup)
            raise
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "reset": list(cans), "reset_count": len(cans),
            "global_step_preserved": int(self.global_step),
            "session": self.state_payload(include_update=True),
        }

    def edit_moments(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "moment edit body must be an object", reason="invalid_request")
        allowed = {"param", "moment", "operation", "value", "region"}
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise _err("invalid_request", f"unknown moment edit field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown)
        name = body.get("param")
        can = self.name_to_canonical.get(name) if isinstance(name, str) else None
        if can is None:
            raise _err("invalid_request", f"unknown parameter tensor {name!r}", reason="unknown_tensor",
                       field="param")
        moment = body.get("moment")
        if moment not in MOMENTS:
            raise _err("invalid_request", "moment must be momentum, exp_avg or exp_avg_sq",
                       reason="invalid_moment", field="moment")
        operation = body.get("operation")
        if operation not in EDIT_OPERATIONS:
            raise _err("invalid_request", "operation must be scale, add, set or zero",
                       reason="invalid_edit", field="operation")
        val = 0.0
        if operation != "zero":
            fv = _finite_float(body.get("value"))
            if fv is None:
                raise _err("invalid_request", "value must be a finite number (NaN/Inf rejected)",
                           reason="nonfinite_edit_value", field="value")
            val = fv
        elif "value" in body:
            fv = _finite_float(body.get("value"))
            if fv is None:
                raise _err("invalid_request", "value must be finite when provided", reason="nonfinite_edit_value")
            val = fv
        region = body.get("region")
        if region is not None and not isinstance(region, Mapping):
            raise _err("invalid_request", "region must be an object", reason="invalid_region")
        if isinstance(region, Mapping) and str(region.get("kind", "all")) not in ("all", "index", "row", "slice"):
            raise _err("invalid_request", "region.kind must be all, index, row or slice", reason="invalid_region")
        cm = self.by_canonical[can]
        backup = self._undo_pending_for_fork_edit()
        try:
            existing = self.state[moment].get(can)
            created = False
            if not isinstance(existing, torch.Tensor):
                existing = torch.zeros(list(cm["shape"]), dtype=torch.float32)
                created = True
            before = existing.detach().clone()
            try:
                edited = BACKMOD._edit_tensor(existing, operation, float(val),
                                              copy.deepcopy(dict(region)) if isinstance(region, Mapping) else None,
                                              clone=True)
            except BACKMOD.BackwardError as exc:
                raise _err("invalid_region" if "region" in str(exc.code) else "invalid_edit",
                           exc.message, reason=exc.code, **exc.details) from None
            except (RuntimeError, OverflowError, ValueError) as exc_rt:
                raise _err("nonfinite_state_edit",
                           f"moment edit for {can!r} could not be represented in float32 state; rejected atomically",
                           status=409, reason="nonfinite_state_edit", param=can, moment=moment,
                           error=f"{type(exc_rt).__name__}: {exc_rt}", session_state_unchanged=True) from None
            edited = edited.detach().to(torch.float32)
            if not bool(torch.isfinite(edited).all().item()):
                raise _err("nonfinite_state_edit", f"moment edit for {can!r} would produce non-finite state; rejected atomically",
                           status=409, reason="nonfinite_state_edit", param=can, moment=moment,
                           session_state_unchanged=True)
            self.state[moment][can] = edited.detach().clone()
            self.revision += 1
            self._log_edit("edit_moment", {
                "param": can, "moment": moment, "operation": operation, "value": float(val),
                "region": copy.deepcopy(dict(region)) if isinstance(region, Mapping) else None,
                "created": bool(created),
            })
        except Exception:
            self._restore_fork_edit_backup(backup)
            raise
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "param": can, "moment": moment,
            "operation": operation, "value": float(val),
            "region": copy.deepcopy(dict(region)) if isinstance(region, Mapping) else None,
            "created": bool(created),
            "before": _summary(before), "after": _summary(edited),
            "note": "edited private optimizer session moment only; live weights and the other session states were not modified",
            "session": self.state_payload(include_update=True),
        }

    # ----------------------------------------------------------------- cancel
    def cancel(self, reason: str = "user_cancel") -> dict[str, Any]:
        self._touch()
        if self.status in ("cancelled", "expired"):
            return {"ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                    "session_id": self.session_id, "status": self.status, "cancelled": False,
                    "released": True, "reason": reason, "session": self.state_payload()}
        prev = self.status
        self._release_all("cancelled")
        self.status = "cancelled"
        self.cancelled_at = time.time()
        self.release_reason = str(reason)
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "status": "cancelled", "cancelled": True,
            "released": True, "previous_status": prev, "reason": str(reason),
            "live_weights_unchanged": True, "session": self.state_payload(),
        }

    def expire(self, reason: str = "ttl_expired") -> dict[str, Any]:
        if self.status in ("cancelled", "expired"):
            return self.state_payload()
        self._release_all("expired")
        self.status = "expired"
        self.expired_at = time.time()
        self.release_reason = str(reason)
        return self.state_payload()

    def _release_all(self, reason: str) -> None:
        for kind in self.state:
            self.state[kind].clear()
        self.param_steps.clear()
        self.accum.clear()
        self.microbatches = []
        self.accum_denominator = 0.0
        self.pending = None
        self.pending_snapshot = None
        self.history.clear()
        self._released = True
        self.release_reason = str(reason)
        try:
            gc.collect()
        except Exception:
            pass

    def close(self) -> dict[str, Any]:
        self._release_all("closed")
        self.status = "cancelled"
        self.cancelled_at = self.cancelled_at or time.time()
        self.release_reason = "closed"
        return {"ok": True, "closed": True, "released": True, "session_id": self.session_id}

    def __del__(self):  # pragma: no cover - defensive
        try:
            if not self._released:
                self._release_all("deleted")
        except Exception:
            pass

    # -------------------------------------------------------------- payloads
    def _groups_public(self) -> list[dict[str, Any]]:
        out = []
        for g in self.groups:
            resolved = {}
            for can in g["members"]:
                rg = self._resolved_group(can)
                resolved[can] = rg
            any_frozen = bool(g.get("frozen", False))
            out.append({
                "group_id": g["group_id"],
                "name": g.get("name"),
                "members": list(g["members"]),
                "member_count": len(g["members"]),
                "frozen": any_frozen,
                "lr": g.get("lr"), "momentum": g.get("momentum"),
                "betas": copy.deepcopy(g.get("betas")),
                "eps": g.get("eps"), "weight_decay": g.get("weight_decay"),
                "resolved": {
                    "lr": (resolved[g["members"][0]]["lr"] if g["members"] else None),
                    "momentum": (resolved[g["members"][0]]["momentum"] if g["members"] else None),
                    "betas": (resolved[g["members"][0]]["betas"] if g["members"] else None),
                    "eps": (resolved[g["members"][0]]["eps"] if g["members"] else None),
                    "weight_decay_base": (resolved[g["members"][0]]["weight_decay_base"] if g["members"] else None),
                },
                "overrides": {k: copy.deepcopy(g.get(k)) for k in GROUP_OVERRIDE_FIELDS},
                "note": "per-parameter effective weight_decay also applies no_decay glob rules (matched params use 0.0)",
            })
        return out

    def _param_public(self, can: str, *, detailed: bool = False) -> dict[str, Any]:
        cm = self.by_canonical[can]
        rg = self._resolved_group(can)
        rec = self.accum.get(can)
        present = bool(rec and rec.get("present"))
        raw_summary = None
        raw_zero = False
        if present and isinstance(rec.get("sum"), torch.Tensor):
            total = float(self.accum_denominator)
            raw_t = rec["sum"].detach().to(torch.float32) / total if total > 0 else None
            raw_summary = _summary(raw_t) if raw_t is not None else None
            raw_zero = bool(raw_t is not None and torch.count_nonzero(raw_t).item() == 0)
        weight_t = self.state["weights"].get(can)
        if weight_t is None:
            weight_t = self._read_live_weight(can)
        grad_status = "missing"
        if present:
            grad_status = "frozen" if rg["frozen"] else ("zero" if raw_zero else "present")
        elif rg["frozen"]:
            grad_status = "frozen"
        state_moments = {}
        for kind in MOMENTS:
            t = self.state[kind].get(can)
            if isinstance(t, torch.Tensor):
                state_moments[kind] = _summary(t) if detailed else _compact(_summary(t))
            else:
                state_moments[kind] = None
        ws = _summary(weight_t) if isinstance(weight_t, torch.Tensor) else None
        out = {
            "param": can,
            "aliases": list(cm["aliases"]),
            "shape": list(cm["shape"]),
            "numel": int(cm["numel"]),
            "layer": int(cm["layer"]),
            "kind": cm["kind"],
            "shared": bool(cm["shared"]),
            "tied_shared": bool(cm["tied_shared"]),
            "group_id": rg["group_id"],
            "group_name": rg["group_name"],
            "frozen": bool(rg["frozen"]),
            "hyperparams": {
                "lr": rg["lr"], "momentum": rg["momentum"], "betas": rg["betas"],
                "eps": rg["eps"], "weight_decay": rg["weight_decay"],
                "weight_decay_base": rg["weight_decay_base"],
                "decay_rule": rg["decay_rule"], "no_decay": bool(rg["no_decay"]),
            },
            "weight": ws if detailed else _compact(ws),
            "weight_in_session_shadow": can in self.state["weights"],
            "weight_source": (
                "pending step proposal in session shadow (not yet live)" if self.status == "stepped"
                else "session snapshot mirror of live weights"
            ),
            "gradient_status": grad_status,
            "gradient_present": bool(present),
            "gradient_uses": int(rec.get("uses", 0)) if rec else 0,
            "raw_gradient": raw_summary if detailed else _compact(raw_summary),
            "microbatch_contributions": copy.deepcopy(rec.get("contributions") or []) if rec else [],
            "param_step": int(self.param_steps.get(can, 0)),
            "moments": state_moments,
            "note": "gradient_status zero = used parameter with an all-zero gradient buffer; missing/frozen = no contribution buffer (skipped by optimizer)",
        }
        return out

    def param_detail(self, name: Any) -> dict[str, Any]:
        self._touch()
        self._check_alive()
        can = self.name_to_canonical.get(name) if isinstance(name, str) else None
        if can is None:
            raise _err("invalid_request", f"unknown parameter tensor {name!r}", reason="unknown_tensor")
        return {
            "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
            "session_id": self.session_id, "param": self._param_public(can, detailed=True),
            "schedule": copy.deepcopy(schedule_multiplier(self.config["schedule"], self.global_step)),
        }

    def state_payload(self, *, include_update: bool = True) -> dict[str, Any]:
        if self._released and self.status in ("cancelled", "expired"):
            return {
                "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                "session_id": self.session_id, "fork_of": self.fork_of,
                "status": self.status, "released": True,
                "binding": copy.deepcopy(self.binding),
                "config": copy.deepcopy(self.config),
                "groups": self._groups_public() if self.status == "expired" else [],
                "params": [],
                "progress": {"global_step": int(self.global_step), "microbatches": 0},
                "memory": self._memory_info(),
                "note": "optimizer session state, weights, moments and buffers were released",
                "labels": copy.deepcopy(SOURCE_LABELS),
            }
        sched = schedule_multiplier(self.config["schedule"], self.global_step)
        sched_next = schedule_multiplier(self.config["schedule"], self.global_step + (0 if self.status == "stepped" else 1))
        params = [self._param_public(can, detailed=False) for can in self._ordered_params()]
        accum = {
            "microbatches": copy.deepcopy(self.microbatches),
            "microbatch_count": len(self.microbatches),
            "accumulation_steps_configured": int(self.config["accumulation_steps"]),
            "total_valid_tokens": float(self.accum_denominator),
            "formula": "raw_gradient = (Σ_i valid_tokens_i * g_i) / (Σ_i valid_tokens_i)",
            "present_params": sum(1 for r in self.accum.values() if r.get("present")),
            "missing_params": sum(1 for can in self._ordered_params() if not (self.accum.get(can) or {}).get("present")),
            "source": "explicit_weighted_accumulation",
        }
        payload: dict[str, Any] = {
            "ok": True,
            "schema": OPTIMIZER_SCHEMA,
            "version": OPTIMIZER_VERSION,
            "session_id": self.session_id,
            "fork_of": self.fork_of,
            "status": self.status,
            "released": bool(self._released),
            "revision": int(self.revision),
            "binding": copy.deepcopy(self.binding),
            "model_revision": self.binding.get("model_revision"),
            "model_version": int(self.live_version),
            "live_fingerprint": str(self.live_fingerprint),
            "optimizer": self.config["optimizer"],
            "config": copy.deepcopy(self.config),
            "groups": self._groups_public(),
            "params": params,
            "param_count": len(params),
            "progress": {
                "global_step": int(self.global_step),
                "microbatches_accumulated": len(self.microbatches),
                "has_pending_update": bool(self.pending is not None),
                "pending_update_id": (self.pending or {}).get("update_id"),
                "accumulation_steps_configured": int(self.config["accumulation_steps"]),
            },
            "schedule": sched,
            "schedule_next_step_preview": sched_next,
            "accumulation": accum,
            "pending_update": copy.deepcopy(self.pending.get("update")) if (include_update and self.pending) else None,
            "last_update": copy.deepcopy(self.last_update) if include_update else None,
            "history": copy.deepcopy(self.history),
            "edit_log": copy.deepcopy(self.edit_log[-32:]),
            "memory": self._memory_info(),
            "limits": {
                "max_state_bytes": int(MAX_STATE_BYTES),
                "max_sessions": int(MAX_SESSIONS),
                "session_ttl_seconds": float(self.ttl_seconds),
                "max_preview_values": int(MAX_PREVIEW_VALUES),
                "full_preview_limit": int(FULL_PREVIEW_LIMIT),
            },
            "labels": {
                "authoritative": "optimizer moments, step counters, schedules, gradients and shadow weights are computed/stored in Python/PyTorch",
                "precommit": "status='stepped' holds a pending proposal in the session; live model weights remain unchanged until commit",
                "live_weights_unchanged": bool(self.status != "committed" and self.pending is not None),
                "derived": "tensor summaries/previews and counts are derived displays of stored tensors",
                "successor_reuse": "OptimizerSession + sgd_update/adamw_update/clip_global_norm/schedule_multiplier are reusable by later training jobs",
            },
            "source_labels": copy.deepcopy(SOURCE_LABELS),
            "created_at": self.created_at,
            "last_used": self.last_used,
            "cancelled_at": self.cancelled_at,
            "expired_at": self.expired_at,
            "release_reason": self.release_reason,
        }
        return payload


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class OptimizerManager:
    def __init__(self, *, ttl_seconds: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS):
        self.ttl_seconds = float(ttl_seconds)
        self.max_sessions = int(max_sessions)
        self.sessions: dict[str, OptimizerSession] = {}
        self._lock = threading.RLock()

    def _expire_due(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else float(now)
        expired = []
        for sid, sess in list(self.sessions.items()):
            if sess.status in ("cancelled", "expired"):
                continue
            if sess.ttl_seconds > 0 and now - sess.last_used > sess.ttl_seconds:
                sess.expire("ttl_expired")
                expired.append(sid)
        return expired

    def expire_due(self, now: float | None = None) -> list[str]:
        with self._lock:
            return self._expire_due(now)

    def sessions_public(self) -> list[dict[str, Any]]:
        with self._lock:
            self._expire_due()
            return [
                {
                    "session_id": s.session_id, "fork_of": s.fork_of, "status": s.status,
                    "released": bool(s._released), "created_at": s.created_at, "last_used": s.last_used,
                    "binding": copy.deepcopy(s.binding),
                    "progress": {
                        "global_step": int(s.global_step),
                        "microbatches_accumulated": len(s.microbatches),
                        "has_pending_update": bool(s.pending is not None),
                    },
                }
                for s in self.sessions.values()
            ]

    def get(self, session_id: Any, *, touch: bool = True) -> OptimizerSession:
        if not isinstance(session_id, str) or not session_id:
            raise _err("invalid_request", "session_id must be a non-empty string", reason="missing_field",
                       field="session_id")
        with self._lock:
            self._expire_due()
            sess = self.sessions.get(session_id)
            if sess is None:
                raise _err("not_found", f"unknown optimizer session {session_id!r}", status=404,
                           reason="optimizer_session_not_found")
            if touch:
                sess._touch()
            return sess

    def _evict_if_needed(self) -> None:
        active = [s for s in self.sessions.values() if s.status not in ("cancelled", "expired")]
        while len(active) >= max(1, self.max_sessions):
            oldest = min(active, key=lambda s: s.last_used)
            oldest.expire("session_limit_evicted")
            active = [s for s in active if s is not oldest]

    def start(self, body: Mapping[str, Any], *, backward_manager: Any, model: Any, tok: Any,
              model_revision: int, model_id: str | None, model_info: Mapping[str, Any],
              live_session: Any = None, binding_extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._expire_due()
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            allowed = {"trace_id", "config", "name"}
            unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
            if unknown:
                raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                           reason="unknown_field", fields=unknown, allowed=sorted(allowed))
            ok, why = _supports_optimizer(model)
            if not ok or tok is None:
                raise _err("optimizer_unsupported" if model is not None else "model_unloaded",
                           "load a supported dense decoder model and tokenizer before starting an optimizer session",
                           status=409, reason=why or "model_unloaded", architecture=type(model).__name__ if model else None)
            trace_id = body.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id:
                raise _err("invalid_request", "trace_id is required", reason="missing_field", field="trace_id")
            trace = backward_manager.get(trace_id)
            if trace._cleared or trace.status in ("cancelled", "expired", "failed"):
                raise _err("session_closed", f"backward trace is {trace.status}", status=409,
                           reason="session_closed", trace_id=trace_id)
            if trace.status != "completed":
                raise _err("backward_incomplete",
                           f"backward trace {trace_id} is {trace.status}; finish all reverse steps before optimizer handoff",
                           status=409, reason="backward_incomplete", trace_id=trace_id, trace_status=trace.status,
                           progress=copy.deepcopy(trace.state_payload().get("progress")))
            problem = _trace_binding_problem(trace, model)
            if problem is not None:
                raise _err("stale", "backward trace gradients were computed on different live model weights; rerun the forward/backward trace on the current model revision",
                           status=409, reason=problem, trace_id=trace_id,
                           trace_model_version=getattr(trace, "model_version", None),
                           current_model_version=int(getattr(model, "version", 0) or 0))
            cfg = validate_config(body.get("config"), base=DEFAULT_CONFIG)
            meta = _build_model_meta(model)
            groups = _default_groups(meta)
            live_fp = _live_fingerprint(model)
            live_ver = int(getattr(model, "version", 0) or 0)
            sess_id = "opt-" + uuid.uuid4().hex[:16]
            binding = copy.deepcopy(dict(trace.binding))
            tok_fp = binding.get("tokenizer_fingerprint")
            if not tok_fp:
                try:
                    tok_fp = BACKMOD.BATCHMOD._active_tokenizer_fingerprint(tok)[0]
                except Exception:
                    tok_fp = None
            binding.update({
                "model_revision": int(model_revision),
                "model_version": live_ver,
                "live_fingerprint": live_fp,
                "model_id": model_id,
                "tokenizer_fingerprint": tok_fp,
                "source_trace_id": trace_id,
                "optimizer_started_at": time.time(),
            })
            if binding_extra:
                binding.update(copy.deepcopy(dict(binding_extra)))
            sess = OptimizerSession(
                sess_id, meta=meta, config=cfg, groups=groups, binding=binding,
                live_model=model, live_version=live_ver, live_fingerprint=live_fp,
                ttl_seconds=self.ttl_seconds,
            )
            self._evict_if_needed()
            self.sessions[sess_id] = sess
            try:
                handoff = sess.handoff_trace(trace)
            except Exception:
                self.sessions.pop(sess_id, None)
                try:
                    sess._release_all("start_handoff_failed")
                except Exception:
                    pass
                raise
            return {
                "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                "session_id": sess_id, "status": sess.status,
                "handoff": copy.deepcopy(handoff["handoff"]),
                "accumulation": copy.deepcopy(handoff["accumulation"]),
                "session": sess.state_payload(include_update=True),
                "live_weights_changed": False,
            }

    def create_training_session(self, *, model: Any, tok: Any, config: Mapping[str, Any] | None = None,
                                model_revision: int = 0, model_id: str | None = None,
                                binding_extra: Mapping[str, Any] | None = None,
                                groups: Sequence[Mapping[str, Any]] | None = None) -> OptimizerSession:
        """Create a real optimizer session for ticket-46 training jobs.

        Reuses the exact OptimizerSession, config validation, parameter-group
        metadata and shadow-weight/commit semantics of the ticket-45 inspector,
        without requiring a separate backward-inspector trace session.
        """
        with self._lock:
            self._expire_due()
            ok, why = _supports_optimizer(model)
            if not ok or tok is None:
                raise _err("optimizer_unsupported" if model is not None else "model_unloaded",
                           "load a supported dense decoder model and tokenizer before starting a training job",
                           status=409, reason=why or "model_unloaded",
                           architecture=type(model).__name__ if model is not None else None)
            cfg = validate_config(config, base=DEFAULT_CONFIG)
            meta = _build_model_meta(model)
            gs = _default_groups(meta) if groups is None else copy.deepcopy([dict(g) for g in groups])
            live_fp = _live_fingerprint(model)
            live_ver = int(getattr(model, "version", 0) or 0)
            tok_fp = None
            try:
                tok_fp = BACKMOD.BATCHMOD._active_tokenizer_fingerprint(tok)[0]
            except Exception:
                tok_fp = None
            binding = {
                "model_revision": int(model_revision),
                "model_version": live_ver,
                "live_fingerprint": live_fp,
                "model_id": model_id,
                "tokenizer_fingerprint": tok_fp,
                "source": "training_job",
                "optimizer_started_at": time.time(),
            }
            if binding_extra:
                binding.update(copy.deepcopy(dict(binding_extra)))
            sid = "opt-" + uuid.uuid4().hex[:16]
            sess = OptimizerSession(
                sid, meta=meta, config=cfg, groups=gs, binding=binding,
                live_model=model, live_version=live_ver, live_fingerprint=live_fp,
                ttl_seconds=self.ttl_seconds,
            )
            self._evict_if_needed()
            self.sessions[sid] = sess
            return sess

    def handoff(self, body: Mapping[str, Any], *, backward_manager: Any, model: Any, tok: Any) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            allowed = {"session_id", "trace_id"}
            unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
            if unknown:
                raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                           reason="unknown_field", fields=unknown)
            sess = self.get(body.get("session_id"))
            trace_id = body.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id:
                raise _err("invalid_request", "trace_id is required", reason="missing_field", field="trace_id")
            trace = backward_manager.get(trace_id)
            if model is not None:
                problem = _trace_binding_problem(trace, model)
                if problem is not None:
                    raise _err("stale", "backward trace gradients were computed on different live model weights; rerun the backward trace",
                               status=409, reason=problem, trace_id=trace_id,
                               trace_model_version=getattr(trace, "model_version", None),
                               current_model_version=int(getattr(model, "version", 0) or 0))
            out = sess.handoff_trace(trace)
            out["session_id"] = sess.session_id
            out["session"] = sess.state_payload(include_update=True)
            out["live_weights_changed"] = False
            return out

    def step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            unknown = sorted(str(k) for k in body.keys() if str(k) != "session_id")
            if unknown:
                raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                           reason="unknown_field", fields=unknown)
            return self.get(body.get("session_id")).step()

    def commit(self, body: Mapping[str, Any], *, model: Any, live_session: Any = None) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            unknown = sorted(str(k) for k in body.keys() if str(k) != "session_id")
            if unknown:
                raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                           reason="unknown_field", fields=unknown)
            return self.get(body.get("session_id")).commit(model, live_session=live_session)

    def discard(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            return self.get(body.get("session_id")).discard()

    def fork(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"))
            self._evict_if_needed()
            new_id = "opt-" + uuid.uuid4().hex[:16]
            clone = sess._clone_for_fork(new_id)
            self.sessions[new_id] = clone
            return {
                "ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                "forked": True, "source_session_id": sess.session_id, "session_id": new_id,
                "session": clone.state_payload(include_update=True),
            }

    def update_config(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sid = body.get("session_id")
            patch = {k: v for k, v in body.items() if k != "session_id"}
            return self.get(sid).update_config(patch)

    def update_group(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"))
            return sess.update_group(body)

    def reset_moments(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sid = body.get("session_id")
            rest = {k: v for k, v in body.items() if k != "session_id"}
            return self.get(sid).reset_moments(rest)

    def edit_moments(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sid = body.get("session_id")
            rest = {k: v for k, v in body.items() if k != "session_id"}
            return self.get(sid).edit_moments(rest)

    def param_detail(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"))
            return sess.param_detail(body.get("param"))

    def cancel(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"))
            reason = body.get("reason", "user_cancel") if isinstance(body.get("reason", "user_cancel"), str) else "user_cancel"
            return sess.cancel(reason)

    def close(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"), touch=False)
            sid = sess.session_id
            out = sess.close()
            self.sessions.pop(sid, None)
            return out

    def status(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            sess = self.get(body.get("session_id"))
            return {"ok": True, "schema": OPTIMIZER_SCHEMA, "version": OPTIMIZER_VERSION,
                    "session": sess.state_payload(include_update=True)}

    def release_workspace(self, reason: str = "workspace_closed") -> int:
        with self._lock:
            count = 0
            for sess in list(self.sessions.values()):
                if sess.status not in ("cancelled", "expired"):
                    sess.expire(reason)
                    count += 1
                else:
                    try:
                        sess._release_all(reason)
                    except Exception:
                        pass
            self.sessions.clear()
            return count


def environment_state(*, model: Any, tok: Any, model_revision: int, model_id: str | None,
                      model_info: Mapping[str, Any] | None, backward_manager: Any = None,
                      optimizer_manager: OptimizerManager | None = None) -> dict[str, Any]:
    """State/capability payload for the Training optimizer workbench."""
    base: dict[str, Any] = {
        "ok": True,
        "schema": OPTIMIZER_SCHEMA,
        "version": OPTIMIZER_VERSION,
        "limits": {
            "max_state_bytes": int(MAX_STATE_BYTES),
            "max_sessions": int(MAX_SESSIONS),
            "session_ttl_seconds": float(SESSION_TTL_SECONDS),
            "max_preview_values": int(MAX_PREVIEW_VALUES),
            "full_preview_limit": int(FULL_PREVIEW_LIMIT),
            "max_grad_bytes_inherited": int(BACKMOD.MAX_GRAD_BYTES),
        },
        "default_config": copy.deepcopy(DEFAULT_CONFIG),
        "moments": list(MOMENTS),
        "edit_operations": list(EDIT_OPERATIONS),
        "source_labels": copy.deepcopy(SOURCE_LABELS),
        "labels": {
            "authoritative": "SGD/momentum and AdamW updates, clipping, accumulation weighting and schedules are computed in Python/PyTorch",
            "true_execution": "optimizer steps execute real tensor math on private session shadow weights and pause before commit",
            "derived": "summaries, previews, norms, counts and formulas are derived displays of computed tensors",
            "precommit": "live model weights are unchanged by step/fork/edit/reset; only commit publishes pending weights and invalidates caches",
            "valid_token_weighting": "microbatch gradients are weighted by each loss denominator (Σ included positive-weight tokens) before reduction",
        },
    }
    if model is None or tok is None:
        base.update({"available": False, "reason": "model_unloaded", "model": None, "tokenizer": None,
                     "binding": {}, "backward_traces": [], "groups": [], "sessions": []})
        if optimizer_manager is not None:
            base["sessions"] = optimizer_manager.sessions_public()
        return base
    ok, why = _supports_optimizer(model)
    base["supported"] = bool(ok)
    if not ok:
        base["supported_reason"] = why
    try:
        meta = _build_model_meta(model)
        tok_fp = None
        try:
            tok_fp = BACKMOD.BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        except Exception:
            tok_fp = None
        base.update({
            "available": bool(ok),
            "reason": None if ok else why,
            "model": {
                "architecture": getattr(model, "adapter_id", type(model).__name__),
                "d_model": int(getattr(model, "d", 0) or 0),
                "layers": int(getattr(model, "L", 0) or 0),
                "vocab_size": int(getattr(model, "V", 0) or 0),
                "param_groups": len(meta["groups"]),
                "numel": int(sum(g["numel"] for g in meta["groups"])),
                "tied_embeddings": bool(meta["tied_shared"]),
                "shared_weights": {
                    "embed_key": meta["embed_key"], "unembed_key": meta["unembed_key"],
                    "tied_shared": bool(meta["tied_shared"]),
                    "storage_alias_groups": copy.deepcopy(meta["storage_alias_groups"]),
                },
            },
            "tokenizer": {"fingerprint": tok_fp},
            "binding": {
                "model_revision": int(model_revision), "model_id": model_id,
                "model_version": int(getattr(model, "version", 0) or 0),
                "live_fingerprint": _live_fingerprint(model),
                "tokenizer_fingerprint": tok_fp,
            },
            "groups": [
                {**{k: copy.deepcopy(g[k]) for k in ("canonical", "aliases", "shape", "numel", "layer", "kind", "shared", "tied_shared", "shared_aliases", "bytes")}}
                for g in meta["groups"]
            ],
            "sessions": optimizer_manager.sessions_public() if optimizer_manager is not None else [],
            "backward_traces": [],
        })
        traces = []
        if backward_manager is not None:
            for s in backward_manager.sessions.values():
                if s._cleared or s.status in ("cancelled", "expired", "failed"):
                    continue
                tproblem = _trace_binding_problem(s, model)
                traces.append({
                    "trace_id": s.trace_id,
                    "status": s.status,
                    "progress": {"cursor": int(s.progress_cursor), "total_steps": int(s.total_steps)},
                    "binding": copy.deepcopy(s.binding),
                    "edited": bool(s.edit_stack),
                    "frozen_count": len(getattr(s, "frozen_groups", set()) or set()),
                    "tracked_count": len(getattr(s, "tracked_groups", []) or []),
                    "reference_check": copy.deepcopy(getattr(s, "reference_check", None)),
                    "model_version": getattr(s, "model_version", None),
                    "stale": tproblem is not None,
                    "stale_reason": tproblem,
                    "eligible_for_optimizer": bool(s.status == "completed" and tproblem is None),
                    "note": "completed trace gradients are handed off from param_grads after edits; embedded frozen groups stay missing; traces from older live weights are stale",
                })
        base["backward_traces"] = traces
    except OptimizerError as exc:
        base.update({"available": False, "reason": exc.code,
                     "error": {"code": exc.code, "message": exc.message, "details": copy.deepcopy(exc.details)}})
    return base


__all__ = [
    "OPTIMIZER_SCHEMA", "OPTIMIZER_VERSION", "OptimizerError", "OptimizerManager",
    "OptimizerSession", "DEFAULT_CONFIG", "validate_config", "schedule_multiplier",
    "clip_global_norm", "sgd_update", "adamw_update", "environment_state",
]
