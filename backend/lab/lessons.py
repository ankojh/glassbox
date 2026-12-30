"""Ticket 59 · teachable, searchable lessons with computed challenges.

All numbers shown in a lesson operation (logits/probabilities, attention row,
cache accounting, parameter counts and an AdamW update) are computed here in
Python/PyTorch from the live workspace model/session or from an explicitly
labelled deterministic teaching fixture.  The browser only renders these
payloads and binds every payload to the current ``model_revision``.

The manager also captures a pre-lesson baseline (session, cache, sampler,
interventions, knobs and any edited weights) so an Escape / reset restores the
workspace atomically without touching the original model files.  Challenge
checks read computed state; wrong edits stay retryable and never mark success.
"""
from __future__ import annotations

import copy
import itertools
import math
import threading
import time
from typing import Any, Mapping, Sequence

import torch

from . import builder as BUILDERMOD
from . import history as H
from . import optimizer as OPTMOD
from .session import KVCache

LESSONS_SCHEMA = "glassbox.v2.lessons"
LESSONS_VERSION = 1

MAX_EVENTS = 128

CAPABILITY_LABELS = {
    "causal_decoder": "Causal decoder session",
    "generation": "Causal token generation",
    "attention": "Attention inspection",
    "kv_cache": "KV cache",
    "builder": "Tiny model builder preview",
    "optimizer_trace": "Optimizer update trace",
    "multimodal": "Vision-language workbench",
    "features": "Sparse-feature workbench",
    "weights": "Weight editor",
}

LESSON_IDS = [
    "one-token", "temperature", "tokens", "heads", "induction", "lens", "steering",
    "kv", "patching", "break-teach", "image-tokens", "sparse-features",
    "prompt-next", "change-head", "cache-error", "build-tiny", "weight-update",
]

# Requirement keys per lesson step (indices match frontend/src/tour/lessons.tsx).
_NONE: tuple[str, ...] = ()
LESSON_STEP_REQUIREMENTS: dict[str, list[tuple[str, ...]]] = {
    "one-token": [("causal_decoder",)] * 5,
    "temperature": [("causal_decoder",)] * 6,
    "tokens": [_NONE, _NONE, ("generation",), ("generation",), _NONE],
    "heads": [("causal_decoder",)] + [("attention",)] * 5,
    "induction": [_NONE] + [("attention",)] * 4,
    "lens": [("causal_decoder",)] * 6,
    "steering": [("causal_decoder",)] * 6,
    "kv": [("causal_decoder", "kv_cache"), ("causal_decoder", "kv_cache")] + [("kv_cache",)] * 4,
    "patching": [_NONE] + [("attention",)] * 4,
    "break-teach": [
        ("causal_decoder",), ("weights",), ("causal_decoder",), ("causal_decoder",),
        ("weights",), ("causal_decoder",), ("causal_decoder",),
    ],
    "image-tokens": [("multimodal",)] * 5,
    "sparse-features": [("features",)] * 5,
    "prompt-next": [
        ("causal_decoder",), ("causal_decoder",), ("generation",),
        ("causal_decoder",), ("causal_decoder",),
    ],
    "change-head": [
        ("causal_decoder",), ("attention",), ("attention",), ("attention",), ("causal_decoder",),
    ],
    "cache-error": [
        ("causal_decoder", "kv_cache"), ("kv_cache",), ("kv_cache",), ("kv_cache",), ("kv_cache",),
    ],
    "build-tiny": [("builder",)] * 4,
    "weight-update": [("optimizer_trace",), ("optimizer_trace",), ("optimizer_trace",), ("weights",)],
}

CHALLENGE_META: dict[str, dict[str, Any]] = {
    "prompt_next_token_challenge": {
        "id": "prompt_next_token_challenge", "operation": "prompt_to_next_token",
        "title": "Generate the computed next token",
        "prompt": (
            "Switch the sampler to Greedy and generate exactly one token from the current prompt. "
            "The computed check compares the generated token id with the model's highest-probability next token "
            "from the baseline context. Wrong or manual tokens stay retryable; reset restores the baseline."
        ),
        "kind": "live", "reset_label": "Reset to baseline",
    },
    "change_head_challenge": {
        "id": "change_head_challenge", "operation": "change_head",
        "title": "Zero attention head L0 h0",
        "prompt": (
            "Add an enabled head intervention for layer 0, head 0, mode zero. "
            "The check reads the live intervention list; other heads, layers or mean/scale modes remain retryable."
        ),
        "kind": "live", "reset_label": "Reset to baseline",
    },
    "cache_error_challenge": {
        "id": "cache_error_challenge", "operation": "find_cache_error",
        "title": "Create and detect one ghost cache slot",
        "prompt": (
            "Keep stale cache entries, then delete a context token. The computed check confirms policy=keep and "
            "ghost slots >= 1 from live cache metadata. Wrong policies or no ghost stay retryable."
        ),
        "kind": "live", "reset_label": "Reset to baseline",
    },
    "build_tiny_model_challenge": {
        "id": "build_tiny_model_challenge", "operation": "build_tiny_model",
        "title": "Preview the 2-layer tiny Llama",
        "prompt": (
            "Preview a tiny Llama checkpoint with width 32, 2 layers and seed 42 (preview only; no checkpoint is "
            "created). The computed check validates parameter geometry and the total parameter count in Python."
        ),
        "kind": "inputs", "reset_label": "Reset challenge",
        "inputs": [
            {"name": "hidden_size", "label": "Width (d_model)", "type": "select", "options": [16, 24, 32, 40, 48], "default": 32},
            {"name": "num_hidden_layers", "label": "Layers", "type": "select", "options": [1, 2, 3, 4], "default": 2},
            {"name": "seed", "label": "Seed", "type": "int", "default": 42, "min": 0, "max": 4294967295},
        ],
    },
    "trace_weight_update_challenge": {
        "id": "trace_weight_update_challenge", "operation": "trace_weight_update",
        "title": "Trace one AdamW update",
        "prompt": (
            "Run the labelled scalar AdamW teaching fixture with gradient 0.2 and learning rate 0.001. "
            "The computed check compares the Python/PyTorch update against the target update; other values stay retryable."
        ),
        "kind": "inputs", "reset_label": "Reset challenge",
        "inputs": [
            {"name": "grad", "label": "Gradient g", "type": "number", "step": "0.01", "default": 0.2},
            {"name": "lr", "label": "Learning rate", "type": "number", "step": "0.0001", "default": 0.001},
        ],
    },
}


class LessonError(Exception):
    """Structured lesson/baseline/challenge failure."""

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
         **details: Any) -> LessonError:
    return LessonError(code, message, status=status, reason=reason, **details)


def _clean(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _clean(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, torch.Tensor):
        return _clean(v.detach().cpu().tolist())
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if v is None or isinstance(v, (bool, int, str)):
        return v
    return str(v)


def _n(x: Any, digits: int = 6) -> str:
    try:
        f = float(x)
    except Exception:
        return "?"
    if not math.isfinite(f):
        return str(f)
    if f == 0.0:
        return "0"
    if abs(f) < 1e-4 or abs(f) >= 1e7:
        return f"{f:.{max(3, digits - 1)}e}"
    return f"{f:.{digits}g}"


def _semantic_sequence(s: Any) -> str:
    return str(getattr(s, "sequence_fingerprint", lambda: "")() or "")


def _revision_binding(ws: Any, rt: Any) -> dict[str, Any]:
    return {
        "workspace_id": getattr(ws, "id", None),
        "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        "model_id": getattr(rt, "model_id", None),
        "model_state": getattr(rt, "model_state", "unloaded"),
    }


def _runtime(ws: Any) -> Any:
    return getattr(ws, "runtime", None)


def _arch_mode(rt: Any) -> str:
    return str(getattr(getattr(rt, "model", None), "arch_mode", "decoder") or "decoder")


def _capabilities(ws: Any) -> dict[str, dict[str, Any]]:
    rt = _runtime(ws)
    loaded = bool(rt is not None and getattr(rt, "model", None) is not None
                  and getattr(rt, "model_state", "unloaded") == "loaded"
                  and getattr(rt, "S", None) is not None)
    arch = _arch_mode(rt) if loaded else "unloaded"
    model = getattr(rt, "model", None) if loaded else None
    causal = loaded and arch == "decoder" and hasattr(model, "forward")
    has_attention = bool(causal and getattr(model, "H", 0) and getattr(model, "dh", 0) and hasattr(model, "Hkv"))
    has_cache = bool(causal and getattr(rt, "S", None) is not None and hasattr(rt.S, "cache"))
    reason_load = "Load a local model in this workspace first."
    reason_arch = (
        f"Active model is {arch!r} mode; this lesson step needs a causal decoder model. "
        "Use the causal decoder workbench or select another local checkpoint."
    )
    caps = {
        "causal_decoder": {"supported": bool(causal), "reason": None if causal else (reason_arch if loaded else reason_load)},
        "generation": {"supported": bool(causal), "reason": None if causal else (reason_arch if loaded else reason_load)},
        "attention": {"supported": bool(has_attention), "reason": None if has_attention else (reason_arch if loaded else reason_load)},
        "kv_cache": {"supported": bool(has_cache), "reason": None if has_cache else (reason_arch if loaded else reason_load)},
        "builder": {"supported": True, "reason": None},
        "optimizer_trace": {"supported": bool(loaded), "reason": None if loaded else reason_load},
        "multimodal": {"supported": bool(causal), "reason": None if causal else (reason_arch if loaded else reason_load)},
        "features": {"supported": bool(causal), "reason": None if causal else (reason_arch if loaded else reason_load)},
        "weights": {"supported": bool(loaded), "reason": None if loaded else reason_load},
    }
    for key, value in caps.items():
        value["label"] = CAPABILITY_LABELS.get(key, key)
    return caps


def _support(caps: Mapping[str, Mapping[str, Any]], requires: Sequence[str]) -> dict[str, Any]:
    missing = [r for r in requires if not caps.get(r, {}).get("supported")]
    if not missing:
        return {"supported": True, "reason": None, "requires": list(requires), "missing": []}
    reasons = []
    for key in missing:
        r = caps.get(key, {}).get("reason") or f"{key} is unavailable"
        if r not in reasons:
            reasons.append(r)
    return {"supported": False, "reason": "; ".join(reasons), "requires": list(requires), "missing": missing}


def _readonly_session_snapshot(s: Any) -> dict[str, Any]:
    return H.session_snapshot(s)


def _session_next_math(model: Any, tok: Any, snap: Mapping[str, Any]) -> dict[str, Any]:
    """Run the real sampler-free forward on an isolated clone; never touches live state/RNG."""
    clone = H.clone_session_from_snapshot(model, tok, snap)
    with clone.lock:
        if not clone.ctx:
            raise ValueError("context is empty")
        logits, processed = clone.process_pending()
        row = logits.detach().float().reshape(-1).clone()
        if not bool(torch.isfinite(row).all()):
            raise ValueError("non-finite logits")
        max_logit = float(row.max())
        exp_row = torch.exp(row - max_logit)
        den = float(exp_row.sum())
        probs = exp_row / den
        top_vals, top_idx = torch.topk(probs, min(5, int(probs.numel())))
        rows = []
        for p, idx, lg in zip(top_vals.tolist(), top_idx.tolist(), row[top_idx].tolist()):
            rows.append({
                "id": int(idx), "text": tok.text(int(idx)), "p": float(p), "logit": float(lg),
            })
        hist = [t["id"] for t in clone.ctx]
        rng_state = clone.sampler.gen.get_state()
        mu = clone.sampler.mu
        _, rec = clone.sampler.process(logits, hist, clone.logit_bias(), draw=True)
        clone.sampler.gen.set_state(rng_state)
        clone.sampler.mu = mu
        # locate the raw stage row (before sampler filtering/bias) for reporting
        raw_stage = next((st for st in (rec.get("stages") or []) if st.get("stage") in ("raw", "raw_logits")), None)
        if raw_stage is None and rec.get("stages"):
            raw_stage = rec["stages"][0]
        return {
            "rows": rows,
            "denominator": den,
            "max_logit": max_logit,
            "processed": int(processed),
            "raw_stage": raw_stage,
            "processed_from_cache": bool(processed == 0),
        }


def _prompt_math_payload(model: Any, tok: Any, s: Any) -> dict[str, Any]:
    snap = _readonly_session_snapshot(s)
    math_ = _session_next_math(model, tok, snap)
    rows = math_["rows"]
    if not rows:
        raise ValueError("no next-token candidates")
    top = rows[0]
    second = rows[1] if len(rows) > 1 else None
    den = math_["denominator"]
    max_logit = math_["max_logit"]
    exp_top = math.exp(top["logit"] - max_logit)
    steps = [
        {
            "label": "Read the top logits",
            "expression": "z_i = final_norm(h_T) · U_i",
            "substituted": (
                f"z({top['text']!r}, id {top['id']}) = {_n(top['logit'])}"
                + (f"; z({second['text']!r}, id {second['id']}) = {_n(second['logit'])}" if second else "")
            ),
        },
        {
            "label": "Stabilise the softmax",
            "expression": "m = max_j z_j;  p_i = exp(z_i − m) / Σ_j exp(z_j − m)",
            "substituted": f"m = {_n(max_logit)};  z_top − m = {_n(top['logit'] - max_logit)}",
        },
        {
            "label": "Sum the shifted exponentials",
            "expression": "Σ_j exp(z_j − m)",
            "substituted": f"Σ_j exp(z_j − {_n(max_logit)}) = {_n(den)}",
        },
        {
            "label": "Top-token probability",
            "expression": "p_top = exp(z_top − m) / Σ_j exp(z_j − m)",
            "substituted": f"p({top['text']!r}) = exp({_n(top['logit'] - max_logit)}) / {_n(den)} = {_n(top['p'])}",
        },
    ]
    if second:
        steps.append({
            "label": "Second-token probability",
            "expression": "p_2 = exp(z_2 − m) / Σ_j exp(z_j − m)",
            "substituted": f"p({second['text']!r}) = exp({_n(second['logit'] - max_logit)}) / {_n(den)} = {_n(second['p'])}",
        })
    return {
        "rows": rows,
        "top": top,
        "second": second,
        "denominator": den,
        "max_logit": max_logit,
        "processed": math_["processed"],
        "steps": steps,
        "expression": "p_i = exp(z_i − m) / Σ_j exp(z_j − m),  m = max_j z_j,  p_top = argmax_i p_i",
        "result": f"p({top['text']!r}, id {top['id']}) = {_n(top['p'])}  (top-1 of {int(getattr(model, 'V', 0))} vocabulary tokens)",
    }


def _prompt_formula(math_payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "expression": math_payload["expression"],
        "substituted": "  ·  ".join(s["substituted"] for s in math_payload["steps"]),
        "result": math_payload["result"],
        "steps": math_payload["steps"],
        "values": {
            "top_id": math_payload["top"]["id"],
            "top_token": math_payload["top"]["text"],
            "top_logit": math_payload["top"]["logit"],
            "top_probability": math_payload["top"]["p"],
            "second_id": math_payload["second"]["id"] if math_payload["second"] else None,
            "second_token": math_payload["second"]["text"] if math_payload["second"] else None,
            "second_logit": math_payload["second"]["logit"] if math_payload["second"] else None,
            "second_probability": math_payload["second"]["p"] if math_payload["second"] else None,
            "denominator": math_payload["denominator"],
            "max_logit": math_payload["max_logit"],
        },
    }


def _head_math(model: Any, tok: Any, s: Any) -> dict[str, Any]:
    ctx = s.ctx
    if not ctx:
        raise ValueError("context is empty")
    ids = torch.tensor([[int(t["id"]) for t in ctx]], dtype=torch.long)
    pos = torch.tensor([s.eff_pos(i) for i in range(len(ctx))], dtype=torch.float32)
    kvis = torch.tensor([not bool(t.get("hidden", False)) for t in ctx], dtype=torch.bool)
    cap: dict[str, torch.Tensor] = {}
    layer_seen: dict[str, Any] = {}

    def hook(name: str, li: int, x: torch.Tensor, slot: int):
        if slot == 0 and name in ("q", "k", "v", "scores", "pattern"):
            cap[name] = x.detach().float().clone()
            layer_seen["layer"] = int(li)
        return x

    with torch.no_grad():
        model.forward(ids, pos, key_visible=kvis, logits="last", hook=hook)
    missing = [k for k in ("q", "k", "v", "scores", "pattern") if k not in cap]
    if missing:
        raise ValueError(f"model did not expose attention tensors: {', '.join(missing)}")
    q = cap["q"]  # [1, T, H, dh]
    k = cap["k"]  # [1, T, Hkv, dh]
    v = cap["v"]
    scores = cap["scores"]  # [1, H, T, T]
    pattern = cap["pattern"]
    Hq = int(q.shape[2])
    Hkv = int(k.shape[2])
    dh = int(q.shape[3])
    T = int(q.shape[1])
    rep = max(1, Hq // max(1, Hkv))
    head = 0
    kv_head = head // rep
    qpos = T - 1
    allowed = torch.isfinite(scores[0, head, qpos]) & (pattern[0, head, qpos] > 0)
    if not bool(allowed.any()):
        allowed = torch.isfinite(scores[0, head, qpos])
    if not bool(allowed.any()):
        raise ValueError("no visible keys for the selected attention row")
    score_row = scores[0, head, qpos].clone()
    allowed_scores = score_row[allowed]
    row_max = float(allowed_scores.max())
    shifted = torch.exp(score_row[allowed] - row_max)
    den = float(shifted.sum())
    prob_allowed = shifted / den
    allowed_idx = allowed.nonzero().flatten().tolist()
    best_local = int(torch.argmax(prob_allowed)) if prob_allowed.numel() else 0
    best_key = int(allowed_idx[best_local])
    prob_by_key = {int(kidx): float(prob_allowed[i]) for i, kidx in enumerate(allowed_idx)}
    top_keys = sorted(prob_by_key.items(), key=lambda kv: kv[1], reverse=True)[:3]
    q_vec = q[0, qpos, head]
    k_vec = k[0, best_key, kv_head]
    dot = float(torch.dot(q_vec, k_vec))
    scale = float(getattr(model, "knobs", {}).get("attn_scale", 1.0)) / math.sqrt(float(dh))
    score_best = float(score_row[best_key])
    prob_best = float(prob_by_key[best_key])
    v_mat = v[0, allowed_idx, kv_head]  # [n_allowed, dh]
    p_vec = torch.tensor([prob_by_key[int(kidx)] for kidx in allowed_idx], dtype=torch.float32)
    z_vec = p_vec @ v_mat
    z0 = float(z_vec[0]) if z_vec.numel() else 0.0
    key_rows = []
    for kidx, p in top_keys:
        token_text = tok.text(int(ctx[kidx]["id"])) if kidx < len(ctx) else "?"
        key_rows.append({
            "key_index": int(kidx),
            "key_token": token_text,
            "score": float(score_row[kidx]),
            "weight": float(p),
            "value_0": float(v[0, kidx, kv_head, 0]),
        })
    query_token = tok.text(int(ctx[qpos]["id"]))
    steps = [
        {
            "label": "Query · key for the top visible key",
            "expression": "dot = q_i[h] · k_j[kv(h)] = Σ_m q_m k_m",
            "substituted": (
                f"q[{qpos}, h={head}] · k[{best_key}, kv={kv_head}] over m=1..{dh} "
                f"= {_n(dot)}"
            ),
        },
        {
            "label": "Scaled score",
            "expression": "s_ij = attn_scale × (q_i · k_j) / √d_h",
            "substituted": (
                f"s = {_n(float(getattr(model, 'knobs', {}).get('attn_scale', 1.0)))} × {_n(dot)} / √{dh} "
                f"= {_n(score_best)}"
            ),
        },
        {
            "label": "Softmax denominator over visible keys",
            "expression": "Σ_{l visible} exp(s_il − max s_i)",
            "substituted": (
                f"{len(allowed_idx)} visible of {T} keys; max s = {_n(row_max)}; "
                f"denominator = {_n(den)}"
            ),
        },
        {
            "label": "Attention weight",
            "expression": "α_ij = exp(s_ij − max s_i) / denominator",
            "substituted": f"α = exp({_n(score_best - row_max)}) / {_n(den)} = {_n(prob_best)}",
        },
        {
            "label": "Weighted value contribution",
            "expression": "z_i[h, 0] = Σ_{l visible} α_il v_l[kv(h), 0]",
            "substituted": (
                f"z[0] = {_n(prob_best)}×{_n(float(v[0, best_key, kv_head, 0]))} + … "
                f"= {_n(z0)}"
            ),
        },
    ]
    return {
        "layer": int(layer_seen.get("layer", 0)),
        "slot": 0,
        "head": head,
        "kv_head": kv_head,
        "group_size": rep,
        "qpos": qpos,
        "query_token": query_token,
        "d_head": dh,
        "heads": Hq,
        "kv_heads": Hkv,
        "visible_keys": len(allowed_idx),
        "masked_keys": int(T - len(allowed_idx)),
        "top_key": best_key,
        "top_key_token": tok.text(int(ctx[best_key]["id"])) if best_key < len(ctx) else "?",
        "dot": dot,
        "score": score_best,
        "row_max": row_max,
        "denominator": den,
        "probability": prob_best,
        "z0": z0,
        "key_rows": key_rows,
        "steps": steps,
        "expression": "s_ij = (q_i · k_j)/√d_h;  α_ij = softmax_j(s_ij);  z_i,h = Σ_j α_ij v_j",
        "result": (
            f"L{layer_seen.get('layer', 0)} h{head} at query token {query_token!r}: "
            f"α({tok.text(int(ctx[best_key]['id']))!r}) = {_n(prob_best)}, z[0] = {_n(z0)}"
        ),
    }


def _cache_math(model: Any, s: Any) -> dict[str, Any]:
    meta = list(s.cache.meta)
    ghost = sum(1 for m in meta if m.get("ghost"))
    stale = sum(1 for m in meta if m.get("stale"))
    disabled = sum(1 for m in meta if m.get("disabled"))
    edited = sum(1 for m in meta if m.get("edited"))
    slots = len(meta)
    actual_bytes = int(s.cache.nbytes())
    L = len(model.order()) if hasattr(model, "order") else int(getattr(model, "L", 0) or 0)
    Hkv = int(getattr(model, "Hkv", 0) or 0)
    dh = int(getattr(model, "dh", 0) or 0)
    per_slot = 2 * L * Hkv * dh * 4
    expected_bytes = slots * per_slot
    ghost_slots = [int(i) for i, m in enumerate(meta) if m.get("ghost")]
    stale_slots = [int(i) for i, m in enumerate(meta) if m.get("stale")]
    steps = [
        {
            "label": "Audit live cache metadata",
            "expression": "slots = |cache.meta|;  ghost = count(meta.ghost);  stale = count(meta.stale)",
            "substituted": (
                f"slots = {slots}; ghost = {ghost}; stale = {stale}; disabled = {disabled}; edited = {edited}"
            ),
        },
        {
            "label": "Stored KV bytes",
            "expression": "bytes = slots × 2 × L × H_kv × d_h × 4",
            "substituted": (
                f"= {slots} × 2 × {L} × {Hkv} × {dh} × 4 = {expected_bytes} bytes; "
                f"measured cache.nbytes() = {actual_bytes} bytes"
            ),
        },
        {
            "label": "Cache error slots",
            "expression": "cache_error_slots = ghost + stale",
            "substituted": f"= {ghost} + {stale} = {ghost + stale}",
        },
        {
            "label": "What the model can still attend to",
            "expression": "visible_live = slots − ghost − disabled",
            "substituted": f"= {slots} − {ghost} − {disabled} = {slots - ghost - disabled}",
        },
    ]
    return {
        "slots": slots, "ghost": ghost, "stale": stale, "disabled": disabled, "edited": edited,
        "ghost_slots": ghost_slots, "stale_slots": stale_slots,
        "policy": str(s.policy if isinstance(s.policy, str) else getattr(s, "policy", "truncate")),
        "bytes": actual_bytes, "expected_bytes": expected_bytes, "per_slot": per_slot,
        "hits": int(s.cache.hits), "misses": int(s.cache.misses),
        "context_length": len(s.ctx), "L": L, "Hkv": Hkv, "d_head": dh,
        "steps": steps,
        "expression": "slots = |meta|;  bytes = slots × 2 × L × H_kv × d_h × 4;  error_slots = ghost + stale",
        "result": (
            f"policy={s.policy}: {slots} slots, {ghost} ghost, {stale} stale, {actual_bytes} bytes"
        ),
    }


def _builder_math(body: Mapping[str, Any] | None = None) -> dict[str, Any]:
    base = copy.deepcopy(BUILDERMOD.PRESETS["llama_2l_byte"])
    width = int((body or {}).get("hidden_size", 32))
    layers = int((body or {}).get("num_hidden_layers", 2))
    seed = int((body or {}).get("seed", 42))
    if width % 4 != 0:
        raise _err("invalid_request", "hidden_size must be divisible by 4 query heads",
                   reason="invalid_width", field="hidden_size")
    base.update({
        "name": f"lesson-tiny-{width}x{layers}",
        "hidden_size": width,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": width // 4,
        "seed": seed,
    })
    try:
        out = BUILDERMOD.preview_request({"spec": base})
    except BUILDERMOD.BuilderError as exc:
        raise _err(exc.code, exc.message, status=exc.status, reason=exc.details.get("reason"), **{k: v for k, v in exc.details.items() if k != "reason"}) from None
    if not out.get("valid"):
        first = (out.get("errors") or [{"message": "invalid build preview"}])[0]
        raise _err(first.get("code", "invalid_request"), first.get("message", "invalid build preview"),
                   reason=first.get("detail", {}).get("reason") or "invalid_spec", errors=out.get("errors"))
    preview = out["preview"]
    params = preview["params"]
    resolved = preview["resolved"]
    V = int(resolved["vocab_size"])
    d = int(resolved["hidden_size"])
    L = int(resolved["layer_count"])
    P = int(resolved["max_position_embeddings"])
    tied = bool(params["tied_embeddings"])
    embed = int(params["embedding_rows_params"])
    per_layer = params["per_layer"]
    attn = int(per_layer["attention"])
    mlp = int(per_layer["mlp"])
    norms = int(per_layer["norms"])
    layer_total = int(per_layer["total"])
    all_layers = int(params["all_layers"])
    components = {c["block"]: c for c in params.get("components", [])}
    final_norm = int((components.get("final_norm") or {}).get("params", 0))
    lm_head = int(params.get("lm_head_separate_params", 0) or 0)
    total = int(params["total"])
    steps = [
        {
            "label": "Token embedding table",
            "expression": "embed = V × d",
            "substituted": f"= {V} × {d} = {embed}",
        },
        {
            "label": "One transformer layer",
            "expression": "layer = attention + MLP + norms",
            "substituted": f"= {attn} + {mlp} + {norms} = {layer_total}",
        },
        {
            "label": "All layers",
            "expression": "layers_total = L × layer_total",
            "substituted": f"= {L} × {layer_total} = {all_layers}",
        },
        {
            "label": "Final norm and output head",
            "expression": "final_norm + lm_head_separate",
            "substituted": (
                f"= {final_norm} + {lm_head}"
                + ("  (LM head tied to embedding rows; counted once)" if tied else "  (untied LM head stored separately)")
            ),
        },
        {
            "label": "Total parameters",
            "expression": "total = embed + layers_total + final_norm + lm_head_separate",
            "substituted": f"= {embed} + {all_layers} + {final_norm} + {lm_head} = {total}",
        },
    ]
    shapes = [
        {"name": "input ids", "shape": "[B, T]"},
        {"name": "token embeddings", "shape": f"[B, T, {d}]"},
        {"name": "attention scores", "shape": f"[B, 4, T, T]"},
        {"name": "MLP hidden", "shape": f"[B, T, {int(resolved.get('intermediate_size', d * 2))}]"},
        {"name": "logits", "shape": f"[B, T, {V}]"},
        {"name": "context limit P", "shape": f"{P}"},
        {"name": "kv per token fp32", "shape": f"{int(preview['memory']['kv_bytes_per_token_fp32'])} bytes"},
    ]
    return {
        "valid": True,
        "inputs": {"hidden_size": width, "num_hidden_layers": layers, "seed": seed},
        "spec": {k: resolved.get(k) for k in ("family", "vocab_size", "max_position_embeddings", "num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "tie_word_embeddings", "seed")},
        "total_params": total,
        "embedding_params": embed,
        "per_layer": {"attention": attn, "mlp": mlp, "norms": norms, "total": layer_total},
        "all_layers": all_layers,
        "final_norm": final_norm,
        "lm_head_separate": lm_head,
        "tied": tied,
        "memory": {
            "checkpoint_f32_bytes": int(preview["memory"]["checkpoint_f32_bytes"]),
            "loaded_inference_model_bytes": int(preview["memory"]["loaded_inference_model_bytes"]),
            "kv_bytes_per_token_fp32": int(preview["memory"]["kv_bytes_per_token_fp32"]),
            "within_limits": bool(preview["memory"]["within_limits"]),
        },
        "shapes": shapes,
        "steps": steps,
        "expression": "total = V×d + L×(attention + MLP + norms) + final_norm + (untied ? V×d : 0)",
        "result": f"{total:,} parameters for V={V}, d={d}, L={L}, P={P}, tied={tied} — preview only, nothing allocated",
        "preview_formula": params.get("formula"),
    }


def _adamw_trace(grad: float, lr: float) -> dict[str, Any]:
    w0, g, lr_v = 0.5, float(grad), float(lr)
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 0.01
    m_prev, v_prev, pstep = 0.02, 0.01, 1
    res = OPTMOD.adamw_update(
        torch.tensor([w0], dtype=torch.float32),
        torch.tensor([g], dtype=torch.float32),
        lr=lr_v, beta1=b1, beta2=b2, eps=eps, weight_decay=wd,
        exp_avg=torch.tensor([m_prev], dtype=torch.float32),
        exp_avg_sq=torch.tensor([v_prev], dtype=torch.float32),
        param_step=pstep,
    )
    val = lambda k: float(res[k].reshape(-1)[0]) if isinstance(res.get(k), torch.Tensor) else float(res[k])
    p_before = val("weight_before")
    p_decay = val("weight_decay_applied")
    p_after = val("weight_after")
    m_after = val("exp_avg_after")
    v_after = val("exp_avg_sq_after")
    t = int(res["param_step_after"])
    bc1 = float(res["bias_correction1"])
    bc2 = float(res["bias_correction2"])
    m_hat = val("m_hat")
    v_hat = val("v_hat")
    denom = val("denom")
    direction = val("normalized_direction")
    update = val("update")
    decay = val("decoupled_decay")
    steps = [
        {
            "label": "Decoupled weight decay",
            "expression": "p_decay = p × (1 − lr × wd)",
            "substituted": f"= {_n(p_before)} × (1 − {_n(lr_v)} × {_n(wd)}) = {_n(p_decay)}",
        },
        {
            "label": "First moment",
            "expression": "m_t = β1·m_(t−1) + (1 − β1)·g",
            "substituted": f"= {_n(b1)}×{_n(m_prev)} + {_n(1 - b1)}×{_n(g)} = {_n(m_after)}",
        },
        {
            "label": "Second moment",
            "expression": "v_t = β2·v_(t−1) + (1 − β2)·g²",
            "substituted": f"= {_n(b2)}×{_n(v_prev)} + {_n(1 - b2)}×({_n(g)})² = {_n(v_after)}",
        },
        {
            "label": "Bias corrections at t = 2",
            "expression": "bc1 = 1 − β1^t;  bc2 = 1 − β2^t",
            "substituted": f"bc1 = 1 − {_n(b1)}^2 = {_n(bc1)};  bc2 = 1 − {_n(b2)}^2 = {_n(bc2)}",
        },
        {
            "label": "Bias-corrected moments",
            "expression": "m_hat = m_t / bc1;  v_hat = v_t / bc2",
            "substituted": f"m_hat = {_n(m_after)} / {_n(bc1)} = {_n(m_hat)};  v_hat = {_n(v_after)} / {_n(bc2)} = {_n(v_hat)}",
        },
        {
            "label": "Adaptive denominator and direction",
            "expression": "denom = sqrt(v_t)/sqrt(bc2) + ε;  direction = m_hat / denom",
            "substituted": f"denom = {_n(denom)};  direction = {_n(m_hat)} / {_n(denom)} = {_n(direction)}",
        },
        {
            "label": "Parameter update",
            "expression": "p_after = p_decay − lr × direction",
            "substituted": f"= {_n(p_decay)} − {_n(lr_v)} × {_n(direction)} = {_n(p_after)}",
        },
    ]
    return {
        "inputs": {"weight_before": p_before, "grad": g, "lr": lr_v, "beta1": b1, "beta2": b2,
                   "eps": eps, "weight_decay": wd, "exp_avg_before": m_prev, "exp_avg_sq_before": v_prev,
                   "param_step_before": pstep},
        "values": {
            "weight_before": p_before, "grad": g, "lr": lr_v, "weight_decay": wd,
            "weight_decay_applied": p_decay, "exp_avg_after": m_after, "exp_avg_sq_after": v_after,
            "param_step_after": t, "bias_correction1": bc1, "bias_correction2": bc2,
            "m_hat": m_hat, "v_hat": v_hat, "denom": denom, "normalized_direction": direction,
            "decoupled_decay": decay, "update": update, "weight_after": p_after,
        },
        "steps": steps,
        "expression": str(res.get("formula") or "p_after = p_decay - lr * direction"),
        "substituted": "  ·  ".join(f"{s['label']}: {s['substituted']}" for s in steps),
        "result": f"p_before = {_n(p_before)} → p_after = {_n(p_after)} (update {_n(update)}, lr {_n(lr_v)}, grad {_n(g)})",
    }


def _ops_common(op_id: str, title: str, tab: str, keywords: list[str], **fields: Any) -> dict[str, Any]:
    return {"id": op_id, "title": title, "tab": tab, "keywords": keywords, **fields}


def _build_operations(ws: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rt = _runtime(ws)
    caps = _capabilities(ws)
    binding = _revision_binding(ws, rt)
    loaded = binding["model_state"] == "loaded" and getattr(rt, "model", None) is not None
    model = getattr(rt, "model", None) if loaded else None
    tok = getattr(rt, "tok", None) if loaded else None
    s = getattr(rt, "S", None) if loaded else None
    rev = int(getattr(s, "revision", 0) or 0) if loaded else 0
    model_rev = binding["model_revision"]

    operations: list[dict[str, Any]] = []

    # 1 · prompt to next token
    support = _support(caps, ["causal_decoder"])
    prompt_math = None
    prompt_error = None
    if support["supported"] and s is not None and getattr(s, "ctx", None):
        try:
            prompt_math = _prompt_math_payload(model, tok, s)
        except Exception as exc:
            prompt_error = f"{type(exc).__name__}: {exc}"
    elif support["supported"]:
        prompt_error = "context is empty; compose a prompt first"
    if prompt_math is not None:
        ops_support = {"supported": True, "reason": None, "requires": ["causal_decoder"]}
        formula = _prompt_formula(prompt_math)
        shapes = [
            {"name": "context token ids", "shape": f"[T={len(s.ctx)}]"},
            {"name": "hidden states", "shape": f"[T, d={int(getattr(model, 'd', 0))}]"},
            {"name": "logits", "shape": f"[V={int(getattr(model, 'V', 0))}]"},
            {"name": "probabilities", "shape": f"[V={int(getattr(model, 'V', 0))}]"},
        ]
        live_rows = [
            {"rank": i + 1, "token": r["text"], "id": r["id"], "logit": r["logit"], "probability": r["p"]}
            for i, r in enumerate(prompt_math["rows"])
        ]
        substituted_extra = f"model revision {model_rev} · session revision {rev} · {prompt_math['processed']} token(s) processed on isolated clone"
    else:
        reason = prompt_error or support["reason"] or "unavailable"
        ops_support = {"supported": False, "reason": reason, "requires": ["causal_decoder"]}
        formula = {"expression": "p_i = exp(z_i − m) / Σ_j exp(z_j − m)", "substituted": f"Unavailable: {reason}", "result": "unavailable", "steps": [], "values": {}}
        shapes = []
        live_rows = []
        substituted_extra = f"Unavailable: {reason}"
    operations.append(_ops_common(
        "prompt_to_next_token", "Prompt to next token", "sampling",
        ["softmax", "logits", "probability", "next token", "prompt", "sampling", "temperature", "top token"],
        summary="How the model turns the current prompt into one probability for every vocabulary token and picks the next one.",
        units="logits: raw score units; probabilities: dimensionless with Σp = 1; surprisal: nats (uses ln)",
        shapes=shapes,
        definition=(
            "Run the active model over the current context, take the final hidden vector, project it with the unembedding rows to "
            "one logit per vocabulary token, then apply a numerically stable softmax to get the next-token distribution. "
            "The displayed numbers are computed in Python from an isolated clone of the live session (same context, cache, interventions and weights)."
        ),
        formula=formula,
        assumptions=[
            "Causal decoder forward on the current workspace context and weights, bound to the displayed model revision.",
            "Isolated clone of the session state (including cache policy, positions, visibility and interventions) with its own RNG; live cache and RNG are untouched.",
            "Softmax is shifted by the row maximum m for numerical stability; probabilities sum to 1 over all finite vocabulary logits.",
        ],
        misconceptions=[
            "Logits are not probabilities: only their differences matter after softmax.",
            "Temperature and truncation belong to the sampler stage after this raw distribution; they do not change the model logits shown here.",
            "The top token is not guaranteed to be generated unless the sampler is Greedy (or temperature is 0).",
        ],
        live_rows=live_rows,
        labels={
            "kind": "derived from Python/PyTorch forward pass on an isolated clone of the live session",
            "binding": f"model_revision={model_rev}, session_revision={rev}",
        },
        provenance=substituted_extra,
        revision=rev, **binding,
        support=ops_support,
        challenge=CHALLENGE_META["prompt_next_token_challenge"],
    ))

    # 2 · changing a head
    support = _support(caps, ["attention"])
    head_math = None
    head_error = None
    if support["supported"] and s is not None and getattr(s, "ctx", None):
        try:
            head_math = _head_math(model, tok, s)
        except Exception as exc:
            head_error = f"{type(exc).__name__}: {exc}"
    elif support["supported"]:
        head_error = "context is empty; compose a prompt first"
    if head_math is not None:
        ops_support = {"supported": True, "reason": None, "requires": ["attention"]}
        formula = {
            "expression": head_math["expression"],
            "substituted": "  ·  ".join(f"{x['label']}: {x['substituted']}" for x in head_math["steps"]),
            "result": head_math["result"],
            "steps": head_math["steps"],
            "values": {k: head_math[k] for k in ("layer", "head", "kv_head", "qpos", "d_head", "dot", "score", "denominator", "probability", "z0", "visible_keys", "masked_keys")},
        }
        shapes = [
            {"name": "q (per layer)", "shape": f"[T={len(s.ctx)}, H={head_math['heads']}, d_h={head_math['d_head']}]"},
            {"name": "k, v (per layer)", "shape": f"[T, H_kv={head_math['kv_heads']}, d_h={head_math['d_head']}]"},
            {"name": "scores / pattern", "shape": f"[H={head_math['heads']}, T, T]"},
            {"name": "head output z", "shape": f"[T, H, d_h]"},
            {"name": "gqa group size", "shape": f"{head_math['group_size']} query heads share each KV head"},
        ]
        live_rows = [
            {"rank": i + 1, "key_index": r["key_index"], "key_token": r["key_token"], "score": r["score"], "weight": r["weight"], "value_0": r["value_0"]}
            for i, r in enumerate(head_math["key_rows"])
        ]
        provenance = (
            f"model revision {model_rev} · session revision {rev} · clean full-context forward pass "
            f"(slot 0, layer {head_math['layer']}, head {head_math['head']}); no cache reuse or ghost slots"
        )
    else:
        reason = head_error or support["reason"] or "unavailable"
        ops_support = {"supported": False, "reason": reason, "requires": ["attention"]}
        formula = {"expression": "s_ij = (q_i·k_j)/√d_h; α = softmax(s); z = Σ α v", "substituted": f"Unavailable: {reason}", "result": "unavailable", "steps": [], "values": {}}
        shapes = []
        live_rows = []
        provenance = f"Unavailable: {reason}"
    operations.append(_ops_common(
        "change_head", "Changing one attention head", "attention",
        ["attention", "head", "ablate", "zero", "softmax", "query", "key", "value", "gqa", "intervention"],
        summary="Trace one query/key score through softmax and value mixing, then zero that head to see what its contribution was doing.",
        units="q, k, v, z: hidden activation units; scores: dot-product units; attention weights α: dimensionless with Σα = 1",
        shapes=shapes,
        definition=(
            "For a chosen layer and query head h, project the token vector to q, pair it with each visible key k (sharing KV heads in GQA), "
            "scale by 1/√d_h, softmax over visible keys to get attention weights α, and mix values v into head output z. "
            "A head intervention zeroes z only for the chosen head/layer rows before the output projection."
        ),
        formula=formula,
        assumptions=[
            "Head 0 of execution slot 0 is shown (clean full-context forward, no cached past keys or ghost slots).",
            "Causal mask keeps only the current and earlier tokens visible; the displayed row is the last query token.",
            "GQA maps query head h to KV head floor(h / (H_query / H_kv)); shared keys/values are not duplicated in storage.",
        ],
        misconceptions=[
            "Attention weights are not explanations: a high weight on a value that contributes nearly zero still changes little in z.",
            "Ablating a head zeroes its output z (all value positions), not its input q/k projections or the residual stream.",
            "Rows are token queries, columns are key positions; future columns are masked, not zero attention to real past tokens.",
        ],
        live_rows=live_rows,
        labels={
            "kind": "derived in Python/PyTorch from the active model weights and current context on a clean recompute",
            "binding": f"model_revision={model_rev}, session_revision={rev}",
        },
        provenance=provenance,
        revision=rev, **binding,
        support=ops_support,
        challenge=CHALLENGE_META["change_head_challenge"],
    ))

    # 3 · finding a cache error
    support = _support(caps, ["kv_cache"])
    cache_math = None
    cache_error = None
    if support["supported"] and s is not None:
        try:
            cache_math = _cache_math(model, s)
        except Exception as exc:
            cache_error = f"{type(exc).__name__}: {exc}"
    if cache_math is not None:
        ops_support = {"supported": True, "reason": None, "requires": ["kv_cache"]}
        formula = {
            "expression": cache_math["expression"],
            "substituted": "  ·  ".join(f"{x['label']}: {x['substituted']}" for x in cache_math["steps"]),
            "result": cache_math["result"],
            "steps": cache_math["steps"],
            "values": {k: cache_math[k] for k in ("slots", "ghost", "stale", "disabled", "edited", "policy", "bytes", "expected_bytes", "per_slot", "hits", "misses", "context_length")},
        }
        shapes = [
            {"name": "K cache", "shape": f"[L={cache_math['L']}, H_kv={cache_math['Hkv']}, slots={cache_math['slots']}, d_h={cache_math['d_head']}]"},
            {"name": "V cache", "shape": f"[L={cache_math['L']}, H_kv={cache_math['Hkv']}, slots={cache_math['slots']}, d_h={cache_math['d_head']}]"},
            {"name": "cache meta", "shape": f"{cache_math['slots']} slot records (uid, pos, ghost, stale, disabled, edited)"},
            {"name": "bytes per slot", "shape": f"{cache_math['per_slot']} bytes (fp32)"},
        ]
        live_rows = [
            {"slot": i, "uid": mt.get("uid"), "token_id": mt.get("id"), "position": mt.get("pos"),
             "ghost": bool(mt.get("ghost")), "stale": bool(mt.get("stale")), "disabled": bool(mt.get("disabled")),
             "edited": bool(mt.get("edited"))}
            for i, mt in list(enumerate(s.cache.meta))[:24]
        ]
        provenance = f"model revision {model_rev} · session revision {rev} · read from live Python KVCache metadata and tensor storage"
    else:
        reason = cache_error or support["reason"] or "unavailable"
        ops_support = {"supported": False, "reason": reason, "requires": ["kv_cache"]}
        formula = {"expression": "bytes = slots × 2 × L × H_kv × d_h × 4; error = ghost + stale", "substituted": f"Unavailable: {reason}", "result": "unavailable", "steps": [], "values": {}}
        shapes = []
        live_rows = []
        provenance = f"Unavailable: {reason}"
    operations.append(_ops_common(
        "find_cache_error", "Finding a cache error", "cache",
        ["cache", "kv cache", "ghost", "stale", "policy", "delete", "memory", "bytes", "rebuild"],
        summary="Audit cache slots, ghost and stale entries, bytes, and why deleting or replacing a token can leave the model attending to old memory.",
        units="slots and hit/miss counters: counts; bytes: 4-byte fp32 tensor storage; ghost/stale/disabled: boolean slot flags",
        shapes=shapes,
        definition=(
            "A KV cache stores one key and value tensor per layer and KV head for every computed slot. In 'keep' policy, deleting a context token "
            "does not remove its slot: it becomes a ghost (still visible to attention). Replacing a token in the same slot leaves stale K/V until rebuilt. "
            "The table and formula read the live cache metadata and tensor byte count in Python."
        ),
        formula=formula,
        assumptions=[
            "Byte accounting uses actual float32 compute tensors in KVCache.K/V (2 matrices × L layers × H_kv heads × slots × d_h × 4 bytes).",
            "Counts read live workspace cache metadata; policy 'keep' preserves ghost/stale slots until rebuilt or evicted.",
            "This is storage accounting for the live CPU session, not real RAM addresses or GPU memory.",
        ],
        misconceptions=[
            "Deleting text from the context does not automatically remove a cached slot under 'keep' policy; ghosts remain visible to attention.",
            "GQA shares KV heads across query groups, so cache size uses H_kv, not H_query.",
            "Cache hits/misses are separate from bytes: a ghost still occupies bytes and can affect predictions while no longer being in the context.",
        ],
        live_rows=live_rows,
        labels={
            "kind": "derived in Python from live KVCache metadata and exact tensor nbytes()",
            "binding": f"model_revision={model_rev}, session_revision={rev}",
        },
        provenance=provenance,
        revision=rev, **binding,
        support=ops_support,
        challenge=CHALLENGE_META["cache_error_challenge"],
    ))

    # 4 · building a tiny model
    builder_math = None
    builder_error = None
    try:
        builder_math = _builder_math(None)
    except Exception as exc:
        builder_error = exc.message if isinstance(exc, LessonError) else f"{type(exc).__name__}: {exc}"
    if builder_math is not None:
        ops_support = {"supported": True, "reason": None, "requires": ["builder"]}
        formula = {
            "expression": builder_math["expression"],
            "substituted": "  ·  ".join(f"{x['label']}: {x['substituted']}" for x in builder_math["steps"]),
            "result": builder_math["result"],
            "steps": builder_math["steps"],
            "values": {
                "total_params": builder_math["total_params"],
                "embedding_params": builder_math["embedding_params"],
                "all_layers": builder_math["all_layers"],
                "final_norm": builder_math["final_norm"],
                "lm_head_separate": builder_math["lm_head_separate"],
                "per_layer": builder_math["per_layer"],
                "inputs": builder_math["inputs"],
                "memory": builder_math["memory"],
            },
        }
        shapes = builder_math["shapes"]
        live_rows = [
            {"input": "Tiny Llama preset", "value": f"V={builder_math['spec']['vocab_size']} · P={builder_math['spec']['max_position_embeddings']} · d={builder_math['spec']['hidden_size']} · L={builder_math['spec']['num_hidden_layers']} · H={builder_math['spec']['num_attention_heads']} · H_kv={builder_math['spec']['num_key_value_heads']} · seed={builder_math['spec']['seed']}"},
            {"input": "total parameters", "value": f"{builder_math['total_params']:,}"},
            {"input": "checkpoint fp32 bytes", "value": f"{builder_math['memory']['checkpoint_f32_bytes']:,}"},
            {"input": "KV bytes per token", "value": f"{builder_math['memory']['kv_bytes_per_token_fp32']:,}"},
            {"input": "within limits", "value": str(builder_math["memory"]["within_limits"])},
        ]
        provenance = f"model revision {model_rev} · builder preview computed in Python from tensor-shape inventory; no tensors allocated, no checkpoint created"
    else:
        reason = builder_error or "builder preview unavailable"
        ops_support = {"supported": False, "reason": reason, "requires": ["builder"]}
        formula = {"expression": "total = V×d + L×layer + final_norm", "substituted": f"Unavailable: {reason}", "result": "unavailable", "steps": [], "values": {}}
        shapes = []
        live_rows = []
        provenance = f"Unavailable: {reason}"
    operations.append(_ops_common(
        "build_tiny_model", "Building a tiny model", "builder",
        ["builder", "tiny model", "parameters", "shapes", "vocab", "layers", "width", "memory", "tied embeddings", "checkpoint"],
        summary="Count and check a real tiny CPU transformer from its geometry before allocating a single tensor.",
        units="parameter counts: scalar numbers of stored weights; memory: bytes; shapes: tensor dimensions; seed: unsigned integer",
        shapes=shapes,
        definition=(
            "The model builder validates an explicit family, vocabulary, context length, layer count, hidden width, head geometry, MLP expansion, "
            "tie rule and seed, then derives a tensor inventory and exact parameter count before creating a checkpoint. "
            "The preview below uses the bundled tiny Llama preset (byte vocabulary, tied embeddings, RoPE, RMSNorm, SwiGLU)."
        ),
        formula=formula,
        assumptions=[
            "Byte-level tokenizer baseline has V=257 tokens (256 bytes + one template special token) and P=128 context positions.",
            "Tied embedding/LM-head rows are stored and counted once; untied heads add V×d separate parameters.",
            "Preview numbers are derived in Python from the exact tensor shapes; creation is a separate explicit action that allocates weights and marks the model untrained.",
        ],
        misconceptions=[
            "Parameter count is not memory usage: optimizer state, gradients and activations add much more during training.",
            "A bigger vocabulary or context table costs memory even though only one row/position is read per token.",
            "Building a model creates random untrained weights; it does not give the model language ability.",
        ],
        live_rows=live_rows,
        labels={
            "kind": "derived preview from Python builder shape inventory (no allocation, no live model change)",
            "binding": f"model_revision={model_rev}",
        },
        provenance=provenance,
        revision=rev, **binding,
        support=ops_support,
        challenge=CHALLENGE_META["build_tiny_model_challenge"],
    ))

    # 5 · tracing a weight update
    wt_support_raw = caps["optimizer_trace"]
    if wt_support_raw["supported"]:
        trace = _adamw_trace(0.2, 0.001)
        ops_support = {"supported": True, "reason": None, "requires": ["optimizer_trace"]}
        formula = {
            "expression": trace["expression"],
            "substituted": trace["substituted"],
            "result": trace["result"],
            "steps": trace["steps"],
            "values": trace["values"],
        }
        shapes = [
            {"name": "single parameter w", "shape": "[1] (scalar slice of a real weight tensor)"},
            {"name": "gradient g", "shape": "[1] same shape as w"},
            {"name": "exp_avg m", "shape": "[1] first moment buffer"},
            {"name": "exp_avg_sq v", "shape": "[1] second moment buffer"},
            {"name": "step counter t", "shape": "scalar integer; bias correction uses t = 2 here"},
        ]
        live_rows = [
            {"input": "weight before", "value": _n(trace["inputs"]["weight_before"])},
            {"input": "gradient g", "value": _n(trace["inputs"]["grad"])},
            {"input": "learning rate", "value": _n(trace["inputs"]["lr"])},
            {"input": "beta1 / beta2 / eps", "value": f"{trace['inputs']['beta1']} / {trace['inputs']['beta2']} / {trace['inputs']['eps']}"},
            {"input": "weight decay", "value": _n(trace["inputs"]["weight_decay"])},
            {"input": "m_prev / v_prev / step before", "value": f"{trace['inputs']['exp_avg_before']} / {trace['inputs']['exp_avg_sq_before']} / {trace['inputs']['param_step_before']}"},
            {"input": "weight after", "value": _n(trace["values"]["weight_after"])},
            {"input": "update", "value": _n(trace["values"]["update"])},
        ]
        provenance = f"model revision {model_rev} · derived teaching fixture in Python/PyTorch using lab.optimizer.adamw_update; not a live gradient and no live weights changed"
    else:
        reason = wt_support_raw["reason"] or "unavailable"
        trace = None
        ops_support = {"supported": False, "reason": reason, "requires": ["optimizer_trace"]}
        formula = {"expression": "p_after = p_decay − lr × m_hat / (sqrt(v)/sqrt(bc2) + eps)", "substituted": f"Unavailable: {reason}", "result": "unavailable", "steps": [], "values": {}}
        shapes = []
        live_rows = []
        provenance = f"Unavailable: {reason}"
    operations.append(_ops_common(
        "trace_weight_update", "Tracing a weight update", "training",
        ["adam", "adamw", "optimizer", "gradient", "weight update", "learning rate", "moment", "bias correction", "training"],
        summary="Follow one scalar parameter through AdamW: decoupled decay, moment updates, bias corrections, adaptive denominator and the final step.",
        units="parameter, gradient and moments: raw weight units; lr, beta and weight decay: dimensionless; update: weight units per step",
        shapes=shapes,
        definition=(
            "One AdamW step computes decoupled weight decay p_decay = p(1−lr·wd), updates exponential moving averages m and v of the gradient, "
            "applies bias corrections at step t, normalizes the direction by sqrt(v_hat)+eps, and subtracts lr times that direction. "
            "Values come from a labelled scalar fixture run through the real lab.optimizer.adamw_update in Python; it does not mutate live weights."
        ),
        formula=formula,
        assumptions=[
            "Teaching fixture: p=0.5, g=grad, lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, m_prev=0.02, v_prev=0.01, t=2.",
            "AdamW uses decoupled weight decay (p_decay before subtracting the adaptive update); gradients are already clipped/accumulated before the optimizer.",
            "All arithmetic runs in float32 Python/PyTorch; no live model parameter is modified by this trace.",
        ],
        misconceptions=[
            "Gradient descent is not just p − lr·g for Adam: each parameter is rescaled by its own moment estimates.",
            "Bias correction matters most in early steps; omitting it makes early updates much too small.",
            "Weight decay in AdamW is decoupled (p_decay = p(1−lr·wd)), not added to the gradient as in plain SGD.",
        ],
        live_rows=live_rows,
        labels={
            "kind": "derived from a labelled deterministic teaching fixture computed by Python/PyTorch lab.optimizer.adamw_update",
            "binding": f"model_revision={model_rev}",
        },
        provenance=provenance,
        revision=rev, **binding,
        support=ops_support,
        challenge=CHALLENGE_META["trace_weight_update_challenge"],
    ))

    return operations, caps


def _live_challenge(ws: Any, cid: str, caps: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    meta = CHALLENGE_META[cid]
    rt = _runtime(ws)
    loaded = bool(rt and getattr(rt, "model", None) is not None and getattr(rt, "model_state", "unloaded") == "loaded")
    model = getattr(rt, "model", None) if loaded else None
    tok = getattr(rt, "tok", None) if loaded else None
    s = getattr(rt, "S", None) if loaded else None
    base = {
        **meta,
        "status": "todo",
        "passed": False,
        "retryable": True,
        "message": "",
        "computed": {},
        "submitted": None,
        "expected": None,
        "computed_from": "live computed workspace state",
        "revision": int(getattr(s, "revision", 0) or 0) if loaded else 0,
        "model_revision": int(getattr(rt, "model_revision", 0) or 0) if rt else 0,
        "bound": True,
    }
    if cid == "prompt_next_token_challenge":
        support = _support(caps, ["causal_decoder", "generation"])
        if not support["supported"]:
            return {**base, "status": "unavailable", "retryable": False, "message": support["reason"] or "unavailable",
                    "unsupported_reason": support["reason"]}
        # baseline info passed via manager.records['_baseline_prompt']? handled in manager
        return base
    if cid == "change_head_challenge":
        support = _support(caps, ["attention"])
        if not support["supported"]:
            return {**base, "status": "unavailable", "retryable": False, "message": support["reason"] or "unavailable",
                    "unsupported_reason": support["reason"]}
        ivs = list(getattr(s, "interventions", []) or []) if s is not None else []
        heads = [iv for iv in ivs if iv.get("type") == "head"]
        match = [iv for iv in heads if iv.get("enabled", True) and int(iv.get("layer", -999)) == 0
                 and 0 in [int(h) for h in (iv.get("heads") if isinstance(iv.get("heads"), list) else [iv.get("heads")])]
                 and str(iv.get("mode", "zero")) == "zero"]
        computed = {
            "enabled_head_interventions": [
                {"id": iv.get("id"), "layer": iv.get("layer"), "heads": iv.get("heads"),
                 "mode": iv.get("mode", "zero"), "enabled": bool(iv.get("enabled", True))}
                for iv in heads
            ],
            "matching_intervention_ids": [iv.get("id") for iv in match],
        }
        if match and not [iv for iv in heads if not iv.get("enabled", True)]:
            return {**base, "status": "passed", "passed": True,
                    "message": "Computed state confirms an enabled zero intervention on layer 0 head 0.",
                    "computed": computed}
        if heads:
            return {**base, "status": "retry",
                    "message": "Head interventions exist but none is an enabled zero ablation of layer 0 head 0. Adjust the edit or reset to baseline.",
                    "computed": computed}
        return {**base, "status": "todo",
                "message": "No head intervention yet. Add an enabled zero ablation for layer 0, head 0.",
                "computed": computed}
    if cid == "cache_error_challenge":
        support = _support(caps, ["kv_cache"])
        if not support["supported"]:
            return {**base, "status": "unavailable", "retryable": False, "message": support["reason"] or "unavailable",
                    "unsupported_reason": support["reason"]}
        st = s.state()
        cache = st.get("cache") or {}
        ghost = int(cache.get("ghost", 0))
        policy = str(cache.get("policy", ""))
        computed = {
            "policy": policy, "slots": int(cache.get("slots", 0)), "ghost": ghost,
            "stale": int(cache.get("stale", 0)), "disabled": int(cache.get("disabled", 0)),
            "bytes": int(cache.get("bytes", 0)), "context_tokens": len(st.get("tokens") or []),
            "ghost_slots": [int(i) for i, m in enumerate(s.cache.meta) if m.get("ghost")],
        }
        if policy == "keep" and ghost >= 1:
            return {**base, "status": "passed", "passed": True,
                    "message": f"Computed cache state shows policy=keep with {ghost} ghost slot(s); the model can still attend to deleted memory.",
                    "computed": computed}
        if policy != "keep":
            return {**base, "status": "retry",
                    "message": f"Cache policy is {policy!r}; set it to 'keep stale entries' before deleting a token.",
                    "computed": computed}
        return {**base, "status": "todo",
                "message": "Policy is keep but no ghost slot exists yet. Delete one context token and check again.",
                "computed": computed}
    return base


class LessonsManager:
    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self.binding: dict[str, Any] | None = None
        self.baseline: dict[str, Any] | None = None
        self.active_lesson: str | None = None
        self.challenge_records: dict[str, dict[str, Any]] = {}
        self.skipped: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    # ----------------------------------------------------------------- helpers
    def _event(self, kind: str, code: str, message: str, **details: Any) -> None:
        self.events.append({
            "at": time.time(), "kind": str(kind), "code": str(code), "message": str(message), **copy.deepcopy(details),
        })
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def _current_binding(self) -> dict[str, Any]:
        return _revision_binding(self.ws, _runtime(self.ws))

    def bind(self, ws: Any | None = None) -> dict[str, Any]:
        with self.lock:
            b = self._current_binding()
            if self.binding is not None and b != self.binding:
                had = bool(self.baseline or self.challenge_records or self.active_lesson)
                self.baseline = None
                self.active_lesson = None
                self.challenge_records = {}
                if had:
                    self._event("invalidation", "model_or_workspace_changed",
                                "lesson baseline and challenges invalidated by model/workspace change",
                                previous_model_revision=self.binding.get("model_revision"),
                                current_model_revision=b.get("model_revision"),
                                current_model_id=b.get("model_id"))
            self.binding = b
            return b

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            self.baseline = None
            self.active_lesson = None
            self.challenge_records = {}
            self.skipped = {}
            self._event("release", str(reason), "lesson workspace state released")

    # ---------------------------------------------------------------- baseline
    def _capture_baseline_locked(self) -> dict[str, Any]:
        rt = _runtime(self.ws)
        if rt is None or getattr(rt, "model", None) is None or getattr(rt, "S", None) is None:
            raise _err("unavailable", "no loaded model; start a lesson after loading a local checkpoint",
                       status=409, reason="model_unloaded")
        model, tok, s = rt.model, rt.tok, rt.S
        with s.lock:
            snap = H.session_snapshot(s)
            extra = {
                "cache_window": copy.deepcopy(getattr(s, "cache_window", None)),
                "evicted_tokens": copy.deepcopy(getattr(s, "evicted_tokens", {}) or {}),
            }
            knobs = copy.deepcopy(getattr(model, "knobs", {}) or {})
            norm_eps = copy.deepcopy(getattr(model, "norm_eps_overrides", {}) or {})
            modified = sorted(getattr(model, "modified", set()) or set())
            w_values = {n: model.W[n].detach().clone() for n in modified if n in getattr(model, "W", {})}
            weight_version = int(getattr(model, "version", 0) or 0)
            gen_len = len(getattr(s, "gen_log", []) or [])
            seq = _semantic_sequence(s)
        next_math = None
        if _capabilities(self.ws)["causal_decoder"]["supported"]:
            try:
                next_math = _session_next_math(model, tok, snap)
            except Exception:
                next_math = None
        baseline = {
            "captured_at": time.time(),
            "binding": self._current_binding(),
            "session": snap,
            "session_extra": extra,
            "session_revision": int(snap["revision"]),
            "compute_revision": int(snap["compute_revision"]),
            "sequence": seq,
            "knobs": knobs,
            "norm_eps_overrides": norm_eps,
            "weights": {"modified": modified, "values": w_values, "version": weight_version},
            "gen_len": gen_len,
            "next_math": next_math,
        }
        self.baseline = baseline
        self._event("baseline", "captured", "pre-lesson workspace baseline captured",
                    model_revision=baseline["binding"]["model_revision"], session_revision=baseline["session_revision"])
        return baseline

    def _restore_baseline_locked(self) -> dict[str, Any]:
        baseline = self.baseline
        if baseline is None:
            raise _err("no_baseline", "no pre-lesson baseline is recorded for this workspace",
                       status=409, reason="no_baseline")
        rt = _runtime(self.ws)
        cur_binding = self._current_binding()
        if baseline["binding"] != cur_binding:
            self.baseline = None
            raise _err("stale_baseline", "the model revision changed after the baseline was captured; baseline discarded",
                       status=409, reason="stale_baseline")
        if rt is None or getattr(rt, "model", None) is None or getattr(rt, "S", None) is None:
            raise _err("unavailable", "no loaded model to restore", status=409, reason="model_unloaded")
        model, s = rt.model, rt.S
        # 1) restore weights exactly (only modified tensors were cloned; pristine originals remain immutable)
        wsnap = baseline["weights"]
        with torch.no_grad():
            cur_mods = set(getattr(model, "modified", set()) or set())
            base_mods = set(wsnap["modified"])
            originals = getattr(model, "original", {})
            for n in sorted(cur_mods - base_mods):
                orig = originals.get(n)
                if orig is not None and n in getattr(model, "W", {}):
                    model.W[n] = orig.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
            for n, t in wsnap["values"].items():
                if n in getattr(model, "W", {}):
                    model.W[n].copy_(t.to(dtype=model.W[n].dtype, device=model.W[n].device))
            model.modified = set(base_mods)
            model.version = int(wsnap["version"])
            if isinstance(getattr(model, "knobs", None), dict):
                model.knobs = copy.deepcopy(baseline["knobs"])
            if hasattr(model, "norm_eps_overrides"):
                model.norm_eps_overrides = copy.deepcopy(baseline["norm_eps_overrides"])
        # 2) restore session state (context, interventions, cache, sampler RNG, branches, vectors, revisions)
        snap = baseline["session"]
        extra = baseline["session_extra"]
        with s.lock:
            s.ctx = copy.deepcopy(snap["ctx"])
            s.uids = itertools.count(max(1, int(snap.get("uids_next", 1))))
            s.interventions = copy.deepcopy(snap.get("interventions", []))
            s.iv_ids = itertools.count(max(1, int(snap.get("iv_next", 1))))
            s.vectors = {
                name: {
                    **{k: copy.deepcopy(v) for k, v in vec.items() if k != "vec"},
                    "vec": vec["vec"].detach().clone(),
                }
                for name, vec in (snap.get("vectors") or {}).items()
            }
            s.policy = str(snap.get("policy", "truncate"))
            s.pos_offset = int(snap.get("pos_offset", 0))
            s.compose = copy.deepcopy(snap.get("compose", {}))
            cs = snap.get("cache") or {}
            K = [k.detach().clone() for k in cs.get("K", [])]
            cache = KVCache(len(K), getattr(model, "Hkv", 1), getattr(model, "dh", 1))
            cache.K = K
            cache.V = [v.detach().clone() for v in cs.get("V", [])]
            cache.meta = copy.deepcopy(cs.get("meta", []))
            cache.hits = int(cs.get("hits", 0))
            cache.misses = int(cs.get("misses", 0))
            cache.version = int(cs.get("version", 0))
            s.cache = cache
            s.branches = copy.deepcopy(snap.get("branches", {}))
            s.branch_ids = itertools.count(max(1, int(snap.get("branch_ids_next", 1))))
            s.branch = snap.get("branch")
            s.run_id = str(snap.get("run_id", s.run_id))
            s.revision = int(snap.get("revision", s.revision))
            s.compute_revision = int(snap.get("compute_revision", s.compute_revision))
            s.last_step = copy.deepcopy(snap.get("last_step"))
            s.run_end = copy.deepcopy(snap.get("run_end"))
            s.gen_log = copy.deepcopy(snap.get("gen_log", []))
            sampler_snap = snap.get("sampler") or {}
            if sampler_snap:
                s.sampler.cfg = copy.deepcopy(sampler_snap.get("cfg", s.sampler.cfg))
                gs = sampler_snap.get("gen_state")
                if isinstance(gs, torch.Tensor):
                    s.sampler.gen.set_state(gs.detach().clone())
                s.sampler.mu = float(sampler_snap.get("mu", s.sampler.mu))
            s.cache_window = copy.deepcopy(extra.get("cache_window"))
            s.evicted_tokens = copy.deepcopy(extra.get("evicted_tokens") or {})
            s.trace = None
            s.trace_dirty = True
            s.stop_flag = False
        self._event("baseline", "restored", "pre-lesson workspace baseline restored",
                    model_revision=cur_binding["model_revision"], session_revision=int(s.revision))
        return {"restored": True, "session_revision": int(s.revision), "model_revision": cur_binding["model_revision"]}

    # ---------------------------------------------------------------- actions
    def start(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        lesson_id = body.get("lesson_id")
        if not isinstance(lesson_id, str) or lesson_id not in LESSON_IDS:
            raise _err("invalid_request", f"unknown lesson_id {lesson_id!r}", reason="invalid_lesson",
                       allowed=list(LESSON_IDS))
        with self.lock:
            self.bind(ws)
            had_baseline = self.baseline is not None
            if not had_baseline:
                self._capture_baseline_locked()
            if self.active_lesson != lesson_id:
                self.challenge_records = {}
            self.active_lesson = lesson_id
            self._event("lesson", "start", f"started lesson {lesson_id}", lesson_id=lesson_id,
                        baseline_new=not had_baseline)
            return self._state_locked(ws)

    def escape(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            restored = self._restore_baseline_locked()
            self.baseline = None
            self.active_lesson = None
            self.challenge_records = {}
            self.skipped = {}
            self._event("lesson", "escape", "left lesson and restored pre-lesson baseline")
            out = self._state_locked(ws)
            out.update(restored)
            return out

    def reset(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        cid = body.get("challenge_id")
        if cid is not None and not isinstance(cid, str):
            raise _err("invalid_request", "challenge_id must be a string", reason="invalid_challenge_id")
        with self.lock:
            self.bind(ws)
            restored = self._restore_baseline_locked()
            if cid:
                self.challenge_records.pop(str(cid), None)
            else:
                self.challenge_records = {}
            # keep active lesson and skipped reasons; clear challenge attempt records
            self._event("lesson", "reset", "restored baseline and reset lesson challenge(s)",
                        challenge_id=cid, active_lesson=self.active_lesson)
            out = self._state_locked(ws)
            out.update(restored)
            return out

    def skip(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        lesson_id = body.get("lesson_id")
        step_index = body.get("step_index")
        if not isinstance(lesson_id, str) or lesson_id not in LESSON_STEP_REQUIREMENTS:
            raise _err("invalid_request", f"unknown lesson_id {lesson_id!r}", reason="invalid_lesson")
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise _err("invalid_request", "step_index must be an integer", reason="invalid_step")
        reqs = LESSON_STEP_REQUIREMENTS[lesson_id]
        if step_index < 0 or step_index >= len(reqs):
            raise _err("invalid_request", f"step_index {step_index} out of range for {lesson_id}",
                       reason="invalid_step", step_count=len(reqs))
        with self.lock:
            self.bind(ws)
            caps = _capabilities(ws)
            sup = _support(caps, reqs[step_index])
            if sup["supported"]:
                raise _err("step_supported", "this step is supported by the active model and cannot be skipped",
                           status=409, reason="step_supported")
            key = f"{lesson_id}:{step_index}"
            self.skipped[key] = {
                "lesson_id": lesson_id, "step_index": step_index,
                "reason": sup["reason"], "missing": sup["missing"], "at": time.time(),
            }
            self._event("lesson", "step_skipped", f"skipped unsupported step {key}: {sup['reason']}",
                        lesson_id=lesson_id, step_index=step_index, reason=sup["reason"])
            return self._state_locked(ws)

    def challenge(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = dict(body or {})
        cid = body.get("challenge_id")
        action = str(body.get("action", "check") or "check").strip().lower()
        if not isinstance(cid, str) or cid not in CHALLENGE_META:
            raise _err("invalid_request", f"unknown challenge_id {cid!r}", reason="invalid_challenge",
                       allowed=sorted(CHALLENGE_META.keys()))
        if action not in ("check", "run", "reset"):
            raise _err("invalid_request", f"unknown action {action!r}", reason="invalid_action",
                       allowed=["check", "run", "reset"])
        with self.lock:
            self.bind(ws)
            if action == "reset":
                out = self.reset(ws, {"challenge_id": cid})
                out["challenge"] = next((c for c in out["challenges"] if c["id"] == cid), None)
                return out
            meta = CHALLENGE_META[cid]
            if meta["kind"] == "live":
                if action == "check":
                    self._event("challenge", "checked", f"checked live challenge {cid}")
                rec = self._challenge_status_locked(ws, cid)
                out = self._state_locked(ws)
                out["challenge"] = rec
                return out
            # inputs challenge
            inputs = body.get("inputs")
            if not isinstance(inputs, Mapping):
                inputs = {}
            rec = self._run_input_challenge_locked(ws, cid, inputs)
            self.challenge_records[cid] = rec
            out = self._state_locked(ws)
            out["challenge"] = rec
            return out

    def _run_input_challenge_locked(self, ws: Any, cid: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
        meta = CHALLENGE_META[cid]
        rt = _runtime(ws)
        model_rev = int(getattr(rt, "model_revision", 0) or 0) if rt else 0
        base = {
            **meta, "status": "todo", "passed": False, "retryable": True, "message": "",
            "computed": {}, "submitted": {}, "expected": {}, "computed_from": "Python/PyTorch computed state",
            "revision": int(getattr(getattr(rt, "S", None), "revision", 0) or 0),
            "model_revision": model_rev, "bound": True,
        }
        if cid == "build_tiny_model_challenge":
            try:
                width = int(inputs.get("hidden_size", 32))
                layers = int(inputs.get("num_hidden_layers", 2))
                seed = int(inputs.get("seed", 42))
            except Exception:
                return {**base, "status": "retry", "message": "Width, layers and seed must be integers."}
            if width not in (16, 24, 32, 40, 48):
                return {**base, "status": "retry", "message": "Choose a supported width: 16, 24, 32, 40 or 48."}
            if layers not in (1, 2, 3, 4):
                return {**base, "status": "retry", "message": "Choose 1 to 4 layers."}
            if seed < 0 or seed > 4294967295:
                return {**base, "status": "retry", "message": "Seed must be in [0, 4294967295]."}
            try:
                target = _builder_math({"hidden_size": 32, "num_hidden_layers": 2, "seed": 42})
            except Exception as exc:
                return {**base, "status": "retry", "message": f"Reference preview failed: {exc}"}
            try:
                got = _builder_math({"hidden_size": width, "num_hidden_layers": layers, "seed": seed})
            except LessonError as exc:
                return {**base, "status": "retry", "submitted": {"hidden_size": width, "num_hidden_layers": layers, "seed": seed},
                        "message": f"Preview rejected the geometry: {exc.message}",
                        "expected": {"total_params": target["total_params"], "inputs": target["inputs"]}}
            computed = {
                "inputs": got["inputs"], "total_params": got["total_params"],
                "embedding_params": got["embedding_params"], "all_layers": got["all_layers"],
                "final_norm": got["final_norm"], "lm_head_separate": got["lm_head_separate"],
                "per_layer": got["per_layer"], "memory": got["memory"], "steps": got["steps"],
                "result": got["result"],
            }
            expected = {"inputs": target["inputs"], "total_params": target["total_params"]}
            match_inputs = (width, layers, seed) == (32, 2, 42)
            match_total = got["total_params"] == target["total_params"]
            if match_inputs and match_total:
                return {**base, "status": "passed", "passed": True,
                        "submitted": got["inputs"], "computed": computed, "expected": expected,
                        "message": f"Computed preview total {got['total_params']:,} matches the target 2-layer width-32 seed-42 tiny Llama."}
            return {**base, "status": "retry",
                    "submitted": got["inputs"], "computed": computed, "expected": expected,
                    "message": (
                        f"Computed total for width {width}, {layers} layer(s), seed {seed} is {got['total_params']:,} parameters; "
                        f"the target width 32 × 2 layers has {target['total_params']:,}. Adjust width/layers and preview again."
                    )}
        if cid == "trace_weight_update_challenge":
            try:
                grad = float(inputs.get("grad", 0.2))
                lr = float(inputs.get("lr", 0.001))
            except Exception:
                return {**base, "status": "retry", "message": "Gradient and learning rate must be finite numbers."}
            if not (math.isfinite(grad) and math.isfinite(lr)) or abs(grad) > 5.0 or not (1e-6 <= lr <= 0.5):
                return {**base, "status": "retry",
                        "message": "Use a finite gradient in [-5, 5] and learning rate in [1e-6, 0.5]."}
            try:
                got = _adamw_trace(grad, lr)
                target = _adamw_trace(0.2, 0.001)
            except Exception as exc:
                return {**base, "status": "retry", "message": f"Optimizer trace failed: {exc}"}
            computed = {"inputs": got["inputs"], "values": got["values"], "steps": got["steps"],
                        "expression": got["expression"], "substituted": got["substituted"], "result": got["result"]}
            expected = {"inputs": target["inputs"], "values": {"weight_after": target["values"]["weight_after"]}}
            match = abs(grad - 0.2) <= 1e-12 and abs(lr - 0.001) <= 1e-12
            match_val = abs(got["values"]["weight_after"] - target["values"]["weight_after"]) <= 1e-9
            if match and match_val:
                return {**base, "status": "passed", "passed": True,
                        "submitted": {"grad": grad, "lr": lr}, "computed": computed, "expected": expected,
                        "message": f"Computed AdamW update gives weight {_n(got['values']['weight_after'], 8)} from p=0.5, matching the target trace."}
            return {**base, "status": "retry",
                    "submitted": {"grad": grad, "lr": lr}, "computed": computed, "expected": expected,
                    "message": (
                        f"For grad={_n(grad)} and lr={_n(lr)}, the computed weight after is {_n(got['values']['weight_after'], 8)} "
                        f"(target grad=0.2, lr=0.001 gives {_n(target['values']['weight_after'], 8)}). Adjust and trace again."
                    )}
        return base

    def _challenge_status_locked(self, ws: Any, cid: str) -> dict[str, Any]:
        caps = _capabilities(ws)
        rt = _runtime(ws)
        s = getattr(rt, "S", None) if rt else None
        model = getattr(rt, "model", None) if rt else None
        tok = getattr(rt, "tok", None) if rt else None
        if CHALLENGE_META[cid]["kind"] == "inputs":
            rec = self.challenge_records.get(cid)
            if rec is None:
                return {
                    **CHALLENGE_META[cid], "status": "todo", "passed": False, "retryable": True,
                    "message": "Enter the requested values and run the computed check.",
                    "computed": {}, "submitted": None, "expected": None,
                    "computed_from": "Python/PyTorch computed state", "revision": int(getattr(s, "revision", 0) or 0),
                    "model_revision": int(getattr(rt, "model_revision", 0) or 0) if rt else 0, "bound": True,
                }
            rec = copy.deepcopy(rec)
            rec["model_revision"] = int(getattr(rt, "model_revision", 0) or 0) if rt else rec.get("model_revision")
            rec["revision"] = int(getattr(s, "revision", 0) or 0)
            return _clean(rec)
        if cid == "prompt_next_token_challenge":
            base = _live_challenge(ws, cid, caps)
            if base["status"] == "unavailable":
                return _clean(base)
            if self.baseline is None or s is None:
                return {**base, "status": "todo",
                        "message": "Start the lesson to capture a baseline, then set Greedy and generate one token."}
            exp = self.baseline.get("next_math") or {}
            rows = exp.get("rows") or []
            if not rows:
                return {**base, "status": "unavailable", "retryable": False,
                        "message": "Baseline next-token math is unavailable for this model/context.",
                        "unsupported_reason": "next_token_math_unavailable"}
            expected_top = rows[0]
            gen = list(getattr(s, "gen_log", []) or [])
            baseline_len = int(self.baseline.get("gen_len", 0))
            new_records = gen[baseline_len:] if len(gen) >= baseline_len else gen[-1:]
            token_recs = [r for r in new_records if r.get("type") == "token"]
            computed = {
                "expected_id": expected_top["id"], "expected_token": expected_top["text"],
                "expected_probability": expected_top["p"], "expected_logit": expected_top["logit"],
                "sampler_mode": s.sampler.cfg.get("mode"),
                "sampler_temperature": s.sampler.cfg.get("temperature"),
                "new_generated_tokens": len(token_recs),
            }
            expected = {"id": expected_top["id"], "text": expected_top["text"], "probability": expected_top["p"],
                        "assumption": "highest-probability raw next token of the baseline session"}
            if not token_recs:
                return {**base, "status": "todo", "computed": computed, "expected": expected,
                        "message": "No new token has been generated since the baseline. Set Greedy and generate one token."}
            last = token_recs[-1]
            chosen_id = last.get("chosen_id")
            if chosen_id is None and isinstance(last.get("chosen"), Mapping):
                chosen_id = last["chosen"].get("id")
            chosen_text = (last.get("chosen") or {}).get("text") if isinstance(last.get("chosen"), Mapping) else None
            if chosen_text is None and chosen_id is not None and tok is not None:
                chosen_text = tok.text(int(chosen_id))
            cfg = s.sampler.cfg
            greedy = str(cfg.get("mode")) == "greedy" or (str(cfg.get("mode")) == "sample" and float(cfg.get("temperature", 1.0)) <= 0.0)
            computed.update({"generated_id": chosen_id, "generated_token": chosen_text,
                             "generated_final_p": last.get("chosen_final_p")})
            if not greedy:
                return {**base, "status": "retry", "computed": computed, "expected": expected,
                        "message": f"Sampler is in mode {cfg.get('mode')!r} at temperature {cfg.get('temperature')!r}, not Greedy. Set Greedy and generate again, or reset to baseline."}
            if chosen_id == expected_top["id"]:
                return {**base, "status": "passed", "passed": True, "computed": computed, "expected": expected,
                        "message": f"Computed greedy token {chosen_text!r} (id {chosen_id}) matches the predicted top token with probability {_n(expected_top['p'])}."}
            return {**base, "status": "retry", "computed": computed, "expected": expected,
                    "message": f"Generated token {chosen_text!r} (id {chosen_id}) differs from the computed top token {expected_top['text']!r} (id {expected_top['id']}, p={_n(expected_top['p'])}). Reset to baseline and try Greedy generation again."}
        return _clean(_live_challenge(ws, cid, caps))

    # ----------------------------------------------------------------- state
    def state(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            return self._state_locked(ws)

    def _state_locked(self, ws: Any) -> dict[str, Any]:
        rt = _runtime(ws)
        binding = self._current_binding()
        caps = _capabilities(ws)
        try:
            operations, caps = _build_operations(ws)
        except Exception as exc:
            operations = []
            self._event("error", "operations_failed", f"operation computation failed: {exc}")
        challenges = [self._challenge_status_locked(ws, cid) for cid in CHALLENGE_META]
        step_support = {}
        for lid, reqs in LESSON_STEP_REQUIREMENTS.items():
            step_support[lid] = []
            for idx, req in enumerate(reqs):
                sup = _support(caps, req)
                skipped = self.skipped.get(f"{lid}:{idx}")
                step_support[lid].append({
                    "step_index": idx, **sup,
                    "skipped": bool(skipped), "skipped_reason": (skipped or {}).get("reason"),
                })
        s = getattr(rt, "S", None) if rt else None
        base = self.baseline
        baseline_public = None
        if base is not None:
            baseline_public = {
                "active": True,
                "captured_at": base["captured_at"],
                "model_revision": base["binding"]["model_revision"],
                "session_revision": base["session_revision"],
                "sequence": base["sequence"],
                "token_count": len(base["session"].get("ctx", [])),
                "modified_weights_count": len(base["weights"]["modified"]),
                "interventions_count": len(base["session"].get("interventions", [])),
                "policy": base["session"].get("policy"),
                "cache_slots": len(base["session"].get("cache", {}).get("meta", [])),
                "active_lesson": self.active_lesson,
            }
        return _clean({
            "ok": True,
            "schema": LESSONS_SCHEMA,
            "version": LESSONS_VERSION,
            "binding": binding,
            "model_revision": binding["model_revision"],
            "model_id": binding["model_id"],
            "model_state": binding["model_state"],
            "session_revision": int(getattr(s, "revision", 0) or 0) if s is not None else 0,
            "capabilities": caps,
            "operations": operations,
            "challenges": challenges,
            "step_support": step_support,
            "active_lesson": self.active_lesson,
            "baseline": baseline_public,
            "skipped": copy.deepcopy(self.skipped),
            "events": copy.deepcopy(self.events[-MAX_EVENTS:]),
            "labels": {
                "authoritative": "all formula values, operations, parameter counts, cache accounting and checks are computed in Python/PyTorch",
                "derived": "teaching fixture values are explicitly labelled and do not modify live weights",
                "binding": "every operation, challenge and baseline is bound to the current workspace model_revision and session revision",
                "baseline": "baseline captures context, cache, sampler/RNG, interventions, knobs and any edited weight tensors for exact restoration",
            },
            "computed_at": time.time(),
        })


def definitions_payload() -> dict[str, Any]:
    return _clean({
        "ok": True,
        "schema": LESSONS_SCHEMA,
        "version": LESSONS_VERSION,
        "lesson_ids": list(LESSON_IDS),
        "challenges": copy.deepcopy(CHALLENGE_META),
        "step_requirements": {k: [list(x) for x in v] for k, v in LESSON_STEP_REQUIREMENTS.items()},
        "labels": {
            "authoritative": "formula values are computed in Python/PyTorch from live workspace state or labelled teaching fixtures",
            "challenges": "checks read computed state; wrong edits remain retryable; reset restores the captured pre-lesson baseline",
            "baseline": "pre-lesson snapshot includes session context, cache, sampler RNG, interventions, knobs and modified weight tensors",
        },
    })


def get_manager(ws: Any) -> LessonsManager:
    mgr = getattr(ws, "lessons_manager", None)
    if mgr is None or not isinstance(mgr, LessonsManager):
        mgr = LessonsManager(ws)
        ws.lessons_manager = mgr
    return mgr
