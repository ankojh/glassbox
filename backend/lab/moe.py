"""Ticket 36 · sparse mixture-of-experts block, routing and workbench math.

All routing, capacity/overflow, auxiliary load-balance and gradient calculations
live here in Python and run on the CPU alongside the shared from-scratch model.
The browser only renders the returned values bound to a model/state revision.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

MOE_SCHEMA = "glassbox.v2.moe"
MOE_VERSION = 1
MOE_CONFIG_KEY = "glassbox_moe"
MOE_CONFIG_VERSION = 1
MOE_OVERFLOW_POLICIES = ("drop", "drop_token", "keep")
MAX_MOE_EXPERTS = 32
MAX_EXPERT_FF = 16384
MAX_ROUTE_TOKENS = 128
MAX_ROUTE_TOKENS_GRAD = 128
_CONFIG_KEYS = (
    "version", "num_experts", "num_experts_per_tok", "expert_intermediate_size",
    "layers", "renormalize", "shared_expert", "capacity_factor",
    "overflow_policy", "aux_loss_weight",
)


class MoeError(Exception):
    """Structured MoE validation/workbench failure."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> MoeError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return MoeError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return float(v)
    return v


# ---------------------------------------------------------------- config validation
def validate_moe_config(raw: Any, *, hidden_size: int, num_layers: int,
                        max_experts: int = MAX_MOE_EXPERTS,
                        max_ff: int = MAX_EXPERT_FF) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate and normalize a ``glassbox_moe`` config object strictly.

    Returns ``(normalized_or_None, errors)``. Unknown fields and unsupported
    combinations are errors, never silently ignored.
    """
    errors: list[dict[str, Any]] = []

    def bad(field: str, code: str, message: str, **detail: Any) -> None:
        errors.append({"field": field, "code": code, "message": message, "detail": detail})

    if not isinstance(raw, Mapping):
        bad("glassbox_moe", "invalid_config", "glassbox_moe must be a JSON object")
        return None, errors
    for key in sorted(str(k) for k in raw.keys()):
        if key not in _CONFIG_KEYS:
            bad(f"glassbox_moe.{key}", "unsupported_config",
                f"unsupported MoE config field {key!r}", value=copy.deepcopy(raw.get(key)),
                allowed=list(_CONFIG_KEYS))
    ver = raw.get("version", 1)
    if not _is_int(ver) or int(ver) != MOE_CONFIG_VERSION:
        bad("glassbox_moe.version", "unsupported_config",
            f"glassbox_moe.version must be {MOE_CONFIG_VERSION}", value=ver)
    E = raw.get("num_experts")
    if not _is_int(E) or int(E) < 1 or int(E) > max_experts:
        bad("glassbox_moe.num_experts", "invalid_config",
            f"num_experts must be an integer in [1, {max_experts}]", value=E, minimum=1, maximum=max_experts)
        E = None
    if E is not None:
        E = int(E)
    K = raw.get("num_experts_per_tok")
    if not _is_int(K) or int(K) < 1 or (E is not None and int(K) > E):
        bad("glassbox_moe.num_experts_per_tok", "invalid_config",
            "num_experts_per_tok must be an integer >= 1 and <= num_experts",
            value=K, num_experts=E)
        K = None
    if K is not None:
        K = int(K)
    ff_e = raw.get("expert_intermediate_size")
    if not _is_int(ff_e) or int(ff_e) < 1 or int(ff_e) > max_ff:
        bad("glassbox_moe.expert_intermediate_size", "invalid_config",
            f"expert_intermediate_size must be an integer in [1, {max_ff}]", value=ff_e, maximum=max_ff)
        ff_e = None
    else:
        ff_e = int(ff_e)
    raw_layers = raw.get("layers")
    layers: list[int] = []
    if not isinstance(raw_layers, list) or not raw_layers:
        bad("glassbox_moe.layers", "invalid_config", "layers must be a non-empty list of layer indices")
    else:
        seen: set[int] = set()
        ok_layers = True
        for idx, item in enumerate(raw_layers):
            if not _is_int(item):
                bad("glassbox_moe.layers", "invalid_config",
                    f"layers[{idx}] must be an integer", value=item, index=idx)
                ok_layers = False
                break
            li = int(item)
            if li < 0 or li >= int(num_layers):
                bad("glassbox_moe.layers", "invalid_config",
                    f"layers[{idx}]={li} is outside [0, {int(num_layers)})", value=li, index=idx,
                    layers=int(num_layers))
                ok_layers = False
                break
            if li in seen:
                bad("glassbox_moe.layers", "invalid_config",
                    f"layers contains duplicate layer index {li}", value=li, index=idx)
                ok_layers = False
                break
            seen.add(li)
            layers.append(li)
        if ok_layers:
            layers = sorted(layers)
    renorm = raw.get("renormalize")
    if not isinstance(renorm, bool):
        bad("glassbox_moe.renormalize", "invalid_config", "renormalize must be a boolean", value=renorm)
        renorm = False
    shared = raw.get("shared_expert")
    if not isinstance(shared, bool):
        bad("glassbox_moe.shared_expert", "invalid_config", "shared_expert must be a boolean", value=shared)
        shared = False
    cf = raw.get("capacity_factor")
    if not _finite(cf) or float(cf) <= 0 or float(cf) > 64:
        bad("glassbox_moe.capacity_factor", "invalid_config",
            "capacity_factor must be a finite number in (0, 64]", value=cf)
        cf = 1.0
    else:
        cf = float(cf)
    policy = raw.get("overflow_policy")
    if policy not in MOE_OVERFLOW_POLICIES:
        bad("glassbox_moe.overflow_policy", "invalid_config",
            f"overflow_policy must be one of {list(MOE_OVERFLOW_POLICIES)}", value=policy,
            supported=list(MOE_OVERFLOW_POLICIES))
        policy = "drop"
    aux = raw.get("aux_loss_weight")
    if not _finite(aux) or float(aux) < 0 or float(aux) > 100:
        bad("glassbox_moe.aux_loss_weight", "invalid_config",
            "aux_loss_weight must be a finite number in [0, 100]", value=aux)
        aux = 0.0
    else:
        aux = float(aux)
    if errors:
        return None, errors
    d = int(hidden_size) if _is_int(hidden_size) and int(hidden_size) > 0 else None
    return {
        "version": MOE_CONFIG_VERSION,
        "num_experts": int(E),
        "num_experts_per_tok": int(K),
        "expert_intermediate_size": int(ff_e),
        "layers": [int(x) for x in layers],
        "renormalize": bool(renorm),
        "shared_expert": bool(shared),
        "capacity_factor": float(cf),
        "overflow_policy": str(policy),
        "aux_loss_weight": float(aux),
    }, errors


def moe_tensor_shapes(moe_cfg: Mapping[str, Any], layer: int, d: int) -> dict[str, tuple[int, ...]]:
    """Deterministic MoE tensor shapes for one layer (replaces the dense MLP)."""
    E = int(moe_cfg["num_experts"])
    ff_e = int(moe_cfg["expert_intermediate_size"])
    p = f"model.layers.{int(layer)}.moe."
    shapes: dict[str, tuple[int, ...]] = {p + "router.weight": (E, int(d))}
    for e in range(E):
        ep = p + f"experts.{e}."
        shapes[ep + "gate_proj.weight"] = (ff_e, int(d))
        shapes[ep + "up_proj.weight"] = (ff_e, int(d))
        shapes[ep + "down_proj.weight"] = (int(d), ff_e)
    if bool(moe_cfg.get("shared_expert", False)):
        sp = p + "shared."
        shapes[sp + "gate_proj.weight"] = (ff_e, int(d))
        shapes[sp + "up_proj.weight"] = (ff_e, int(d))
        shapes[sp + "down_proj.weight"] = (int(d), ff_e)
    return shapes


def moe_param_counts(moe_cfg: Mapping[str, Any] | None, d: int, *,
                     total_params: int | None = None) -> dict[str, Any]:
    """Derived resident vs active parameter counts with explicit definitions."""
    if not moe_cfg:
        out = {
            "enabled": False,
            "resident": int(total_params) if total_params is not None else None,
            "active": int(total_params) if total_params is not None else None,
            "resident_definition": "dense model: all stored parameters are resident",
            "active_definition": "dense model: the dense forward uses all stored parameters (embedding gather sparsity is not counted)",
        }
        return out
    E = int(moe_cfg["num_experts"])
    K = int(moe_cfg["num_experts_per_tok"])
    ff_e = int(moe_cfg["expert_intermediate_size"])
    layers = list(moe_cfg["layers"])
    n_layers = len(layers)
    per_expert = 3 * ff_e * int(d)
    router_per_layer = E * int(d)
    shared_per_layer = 3 * ff_e * int(d) if bool(moe_cfg.get("shared_expert", False)) else 0
    resident_moe = n_layers * (router_per_layer + E * per_expert + shared_per_layer)
    active_moe = n_layers * (router_per_layer + K * per_expert + shared_per_layer)
    total = int(total_params) if total_params is not None else None
    active_total = (total - resident_moe + active_moe) if total is not None else None
    return {
        "enabled": True,
        "config": copy.deepcopy(dict(moe_cfg)),
        "num_experts": E,
        "top_k": K,
        "expert_intermediate_size": ff_e,
        "layers": list(layers),
        "layer_count": n_layers,
        "params_per_expert": per_expert,
        "router_params_per_layer": router_per_layer,
        "shared_params_per_layer": shared_per_layer,
        "resident_expert_params": n_layers * E * per_expert,
        "active_expert_params": n_layers * K * per_expert,
        "router_params_total": n_layers * router_per_layer,
        "shared_params_total": n_layers * shared_per_layer,
        "resident_moe_params": resident_moe,
        "active_moe_params": active_moe,
        "resident_total_params": total,
        "active_total_params": active_total,
        "resident_definition": "all stored checkpoint parameters including every expert and router in every MoE layer",
        "active_definition": (
            "proportional to top_k per token: all non-MoE stored parameters (embeddings, attention, norms, dense MLP layers, heads) "
            "+ router + shared expert if enabled + top_k distinct experts per MoE layer; ignores sparse embedding-row gather and actual dropped assignments"
        ),
        "labels": {
            "derived": "counted from tensor shapes in Python before allocation (or from the loaded tensor inventory)",
            "active": "top_k-based upper bound per token; routing may drop assignments or (if forced) use one expert",
            "shared": "shared expert branch is always active and counted in active parameters",
        },
    }


def public_moe_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(cfg))
    out["formula"] = {
        "router_logits": "x @ router.weight.T + router_coefficients",
        "probabilities": "softmax(router_logits, dim=-1)",
        "selection": "top_k by probability descending, ties by expert index ascending (non-differentiable)",
        "weights": "raw top-k probabilities / sum(top-k probabilities) when renormalize=true, else raw probabilities",
        "capacity": "ceil(capacity_factor * tokens / num_experts), at least 1",
        "overflow": {
            "drop": "assignments beyond capacity are dropped (zero contribution, zero gradient)",
            "drop_token": "if any selected assignment for a token overflows, all that token's MoE assignments are dropped",
            "keep": "never drop overflow assignments; capacity and overflow counts stay visible as advisory",
        },
        "expert_mlp": "down_proj(activation(gate_proj(x)) * up_proj(x)); bias-free gated MLP like the dense rotary block",
        "combine": "sum over accepted assignments of weight * expert_mlp(x) (+ shared expert output if enabled)",
        "aux_loss": "E * sum_e f_e * P_e where f_e is dispatch fraction (non-differentiable counts) and P_e is mean router probability (differentiable)",
    }
    return out


# ---------------------------------------------------------------- routing core
def compute_routing(logits: torch.Tensor, *, top_k: int, renormalize: bool,
                    forced_expert: int | None, capacity_factor: float,
                    overflow_policy: str) -> dict[str, Any]:
    """Deterministic sparse top-k routing with capacity/overflow accounting.

    ``logits`` is ``[N, E]``.  Selection indices, admission and drop masks are
    non-differentiable; probabilities/weights/gate values remain attached to the
    autograd graph so gradients flow only through accepted assignments and the
    auxiliary probability term.
    """
    if logits.dim() != 2:
        raise ValueError("routing logits must be [tokens, experts]")
    N, E = int(logits.shape[0]), int(logits.shape[1])
    if not isinstance(overflow_policy, str) or overflow_policy not in MOE_OVERFLOW_POLICIES:
        raise ValueError(f"overflow_policy must be one of {list(MOE_OVERFLOW_POLICIES)}")
    if not isinstance(forced_expert, (type(None), int)) or isinstance(forced_expert, bool):
        raise ValueError("forced_expert must be null or an expert index")
    if forced_expert is not None and (int(forced_expert) < 0 or int(forced_expert) >= E):
        raise ValueError(f"forced_expert must be in [0, {E})")
    if not _finite(capacity_factor) or float(capacity_factor) <= 0:
        raise ValueError("capacity_factor must be finite and positive")
    probs = torch.softmax(logits, dim=-1)
    device = logits.device
    # Deterministic order: descending probability, ties by ascending expert index.
    order = torch.argsort(-probs, dim=-1, stable=True)
    forced = int(forced_expert) if forced_expert is not None else None
    if forced is not None:
        k_eff = 1
        selected = torch.full((N, 1), forced, dtype=torch.long, device=device)
        raw_weights = torch.ones((N, 1), dtype=probs.dtype, device=device)
        weights = raw_weights
    else:
        k_eff = int(top_k)
        if k_eff < 1 or k_eff > E:
            raise ValueError(f"top_k must be in [1, {E}]")
        selected = order[:, :k_eff]
        raw_weights = probs.gather(1, selected)
        if bool(renormalize):
            denom = raw_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            weights = raw_weights / denom
        else:
            weights = raw_weights
    capacity = max(1, int(math.ceil(float(capacity_factor) * N / max(1, E))))
    # Deterministic capacity admission per expert: score desc, token index asc.
    admitted = torch.zeros((N, k_eff), dtype=torch.bool, device=device)
    overflow = torch.zeros((N, k_eff), dtype=torch.bool, device=device)
    admission_rank: list[list[int | None]] = [[None] * k_eff for _ in range(N)]
    selected_cpu = selected.detach().to("cpu").tolist()
    prob_cpu = probs.detach().to("cpu")
    per_expert: list[list[tuple[float, int, int]]] = [[] for _ in range(E)]
    for ti in range(N):
        for rank in range(k_eff):
            e = int(selected_cpu[ti][rank])
            score = 1.0 if forced is not None else float(prob_cpu[ti, e].item())
            per_expert[e].append((score, ti, rank))
    overhead_rank: dict[tuple[int, int], int] = {}
    for e in range(E):
        cand = per_expert[e]
        cand.sort(key=lambda item: (-item[0], item[1], item[2]))
        for place, (_score, ti, rank) in enumerate(cand):
            overhead_rank[(ti, rank)] = place
            admission_rank[ti][rank] = place
            if place < capacity:
                admitted[ti, rank] = True
            else:
                overflow[ti, rank] = True
    if overflow_policy == "keep":
        accepted = torch.ones_like(admitted)
    elif overflow_policy == "drop_token":
        token_ok = admitted.all(dim=1)
        accepted = admitted & token_ok[:, None]
    else:
        accepted = admitted
    dropped = ~accepted
    effective_weights = weights * accepted.to(weights.dtype)
    # Expert counts.
    routed_counts = [0] * E
    accepted_counts = [0] * E
    dropped_counts = [0] * E
    overflow_counts = [0] * E
    selected_list = selected.detach().to("cpu").tolist()
    accepted_list = accepted.detach().to("cpu").tolist()
    overflow_list = overflow.detach().to("cpu").tolist()
    dropped_list = dropped.detach().to("cpu").tolist()
    for ti in range(N):
        for rank in range(k_eff):
            e = int(selected_list[ti][rank])
            routed_counts[e] += 1
            if accepted_list[ti][rank]:
                accepted_counts[e] += 1
            if dropped_list[ti][rank]:
                dropped_counts[e] += 1
            if overflow_list[ti][rank]:
                overflow_counts[e] += 1
    token_has_accepted = accepted.any(dim=1) if N else torch.zeros(0, dtype=torch.bool)
    dropped_tokens = int((~token_has_accepted).sum().item()) if N else 0
    affected_tokens = int(dropped.any(dim=1).sum().item()) if N else 0
    assignment_count = int(N * k_eff)
    accepted_total = int(accepted.sum().item()) if assignment_count else 0
    dropped_total = int(dropped.sum().item()) if assignment_count else 0
    overflow_total = int(overflow.sum().item()) if assignment_count else 0
    # Load-balance auxiliary objective. Dispatch fraction f_e uses counts
    # (non-differentiable); P_e is the mean differentiable router probability.
    if N > 0 and k_eff > 0:
        counts_t = torch.tensor(routed_counts, dtype=logits.dtype, device=device)
        f = counts_t / float(N * k_eff)
        p_mean = probs.mean(dim=0)
        aux_unweighted = float(E) * (f.detach() * p_mean).sum()
        f_list = [float(x) for x in f.tolist()]
        p_list = [float(x) for x in p_mean.detach().to("cpu").tolist()]
    else:
        aux_unweighted = probs.sum() * 0.0
        f_list = [0.0] * E
        p_list = [0.0] * E
    experts = []
    for e in range(E):
        routed = routed_counts[e]
        accepted_e = accepted_counts[e]
        dropped_e = dropped_counts[e]
        overflow_e = overflow_counts[e]
        experts.append({
            "expert": e,
            "routed": int(routed),
            "accepted": int(accepted_e),
            "dropped": int(dropped_e),
            "overflow": int(overflow_e),
            "capacity": int(capacity),
            "routed_capacity_utilization": (float(routed) / float(capacity)) if capacity else 0.0,
            "accepted_capacity_utilization": (float(accepted_e) / float(capacity)) if capacity else 0.0,
            "accepted_fraction": (float(accepted_e) / float(N)) if N else 0.0,
            "unused": bool(routed == 0),
            "active": bool(accepted_e > 0),
            "overloaded": bool(overflow_e > 0),
            "load_probability_mean": p_list[e],
            "dispatch_fraction": f_list[e],
        })
    return {
        "probs": probs,
        "order": order,
        "selected": selected,
        "raw_weights": raw_weights,
        "weights": weights,
        "effective_weights": effective_weights,
        "admitted_pre_policy": admitted,
        "accepted": accepted,
        "overflow": overflow,
        "dropped": dropped,
        "capacity": int(capacity),
        "k_eff": int(k_eff),
        "top_k": int(k_eff),
        "forced_expert": forced,
        "renormalize": bool(renormalize),
        "capacity_factor": float(capacity_factor),
        "overflow_policy": str(overflow_policy),
        "experts": experts,
        "routed_counts": routed_counts,
        "accepted_counts": accepted_counts,
        "dropped_counts": dropped_counts,
        "overflow_counts": overflow_counts,
        "active_experts": [e for e in range(E) if accepted_counts[e] > 0],
        "routed_experts": [e for e in range(E) if routed_counts[e] > 0],
        "unused_experts": [e for e in range(E) if routed_counts[e] == 0],
        "overloaded_experts": [e for e in range(E) if overflow_counts[e] > 0],
        "counts": {
            "tokens": int(N),
            "experts": int(E),
            "assignments": int(assignment_count),
            "accepted_assignments": int(accepted_total),
            "dropped_assignments": int(dropped_total),
            "overflow_assignments": int(overflow_total),
            "dropped_tokens": int(dropped_tokens),
            "affected_tokens": int(affected_tokens),
            "tokens_with_accepted_output": int(N - dropped_tokens),
        },
        "aux_unweighted": aux_unweighted,
        "aux_f": f_list,
        "aux_p_mean": p_list,
        "admission_rank": admission_rank,
        "selected_list": selected_list,
        "accepted_list": accepted_list,
        "dropped_list": dropped_list,
        "overflow_list": overflow_list,
    }


def _expert_mlp(x: torch.Tensor, weights: Mapping[str, torch.Tensor], prefix: str,
                act_fn: Any) -> torch.Tensor:
    gate = x @ weights[prefix + ".gate_proj.weight"].T
    up = x @ weights[prefix + ".up_proj.weight"].T
    return (act_fn(gate) * up) @ weights[prefix + ".down_proj.weight"].T


def moe_knob_effective(knobs: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve and validate live routing knobs against the model's MoE config."""
    E = int(cfg["num_experts"])
    k_raw = knobs.get("moe_top_k", cfg["num_experts_per_tok"])
    if not _is_int(k_raw) or int(k_raw) < 1 or int(k_raw) > E:
        raise ValueError(f"moe_top_k must be an integer in [1, {E}]")
    k = int(k_raw)
    cf_raw = knobs.get("moe_capacity_factor", cfg["capacity_factor"])
    if not _finite(cf_raw) or float(cf_raw) <= 0 or float(cf_raw) > 64:
        raise ValueError("moe_capacity_factor must be a finite number in (0, 64]")
    cf = float(cf_raw)
    forced_raw = knobs.get("moe_forced_expert", None)
    if forced_raw is not None:
        if not _is_int(forced_raw) or int(forced_raw) < 0 or int(forced_raw) >= E:
            raise ValueError(f"moe_forced_expert must be null or an integer in [0, {E})")
        forced = int(forced_raw)
    else:
        forced = None
    aux_raw = knobs.get("moe_aux_weight", cfg["aux_loss_weight"])
    if not _finite(aux_raw) or float(aux_raw) < 0 or float(aux_raw) > 100:
        raise ValueError("moe_aux_weight must be a finite number in [0, 100]")
    aux = float(aux_raw)
    policy = knobs.get("moe_overflow_policy", cfg["overflow_policy"])
    if not isinstance(policy, str) or policy not in MOE_OVERFLOW_POLICIES:
        raise ValueError(f"moe_overflow_policy must be one of {list(MOE_OVERFLOW_POLICIES)}")
    renorm_raw = knobs.get("moe_renormalize", cfg["renormalize"])
    if not isinstance(renorm_raw, bool):
        raise ValueError("moe_renormalize must be a boolean")
    coeff_raw = knobs.get("moe_router_coefficients", [0.0] * E)
    if not isinstance(coeff_raw, (list, tuple)) or len(coeff_raw) != E:
        raise ValueError(f"moe_router_coefficients must be a list of {E} finite numbers")
    coeff: list[float] = []
    for i, v in enumerate(coeff_raw):
        if not _finite(v) or abs(float(v)) > 100:
            raise ValueError(f"moe_router_coefficients[{i}] must be a finite number in [-100, 100]")
        coeff.append(float(v))
    return {
        "top_k": k,
        "capacity_factor": cf,
        "forced_expert": forced,
        "aux_weight": aux,
        "overflow_policy": str(policy),
        "renormalize": bool(renorm_raw),
        "router_coefficients": coeff,
    }


def moe_layer_forward(x: torch.Tensor, weights: Mapping[str, torch.Tensor], layer: int,
                      cfg: Mapping[str, Any], *, act_fn: Any, knobs: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
    """Authoritative sparse MoE block forward for one transformer layer."""
    if x.dim() != 3:
        raise ValueError("MoE input must be [batch, token, hidden]")
    B, T, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    E = int(cfg["num_experts"])
    ff_e = int(cfg["expert_intermediate_size"])
    effective = moe_knob_effective(knobs, cfg)
    x_flat = x.reshape(B * T, d)
    router_w = weights[f"model.layers.{int(layer)}.moe.router.weight"]
    logits = x_flat @ router_w.T
    coeff = effective["router_coefficients"]
    if any(abs(v) > 0.0 for v in coeff):
        logits = logits + torch.tensor(coeff, dtype=logits.dtype, device=logits.device)
    routing = compute_routing(
        logits,
        top_k=effective["top_k"], renormalize=effective["renormalize"],
        forced_expert=effective["forced_expert"],
        capacity_factor=effective["capacity_factor"],
        overflow_policy=effective["overflow_policy"],
    )
    N = B * T
    selected = routing["selected"]
    accepted = routing["accepted"]
    eff_w = routing["effective_weights"]
    combined = torch.zeros((N, d), dtype=x.dtype, device=x.device)
    active_token_counts: list[int] = []
    for e in range(E):
        mask = (selected == e) & accepted
        if not bool(mask.any().item()):
            active_token_counts.append(0)
            continue
        token_rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
        active_token_counts.append(int(token_rows.numel()))
        slot_w = (selected[token_rows] == e).to(eff_w.dtype)
        w_e = (eff_w[token_rows] * slot_w).sum(dim=1)
        prefix = f"model.layers.{int(layer)}.moe.experts.{e}"
        contrib = _expert_mlp(x_flat[token_rows], weights, prefix, act_fn) * w_e[:, None]
        combined = combined.index_add(0, token_rows, contrib)
    routed_output = combined.reshape(B, T, d)
    shared_output = None
    if bool(cfg.get("shared_expert", False)):
        shared_output = _expert_mlp(x_flat, weights, f"model.layers.{int(layer)}.moe.shared", act_fn).reshape(B, T, d)
        output = routed_output + shared_output
    else:
        output = routed_output
    aux_weight = float(effective["aux_weight"])
    aux_weighted = routing["aux_unweighted"] * aux_weight
    info = {
        "layer": int(layer),
        "num_experts": E,
        "expert_intermediate_size": ff_e,
        "effective": effective,
        "logits": logits,
        "router_logits": logits.reshape(B, T, E),
        "router_probs": routing["probs"].reshape(B, T, E),
        "probs": routing["probs"],
        "selected": selected,
        "selected_batched": selected.reshape(B, T, -1),
        "raw_weights": routing["raw_weights"],
        "weights": routing["weights"],
        "effective_weights": eff_w,
        "accepted": accepted,
        "dropped": routing["dropped"],
        "overflow": routing["overflow"],
        "admitted_pre_policy": routing["admitted_pre_policy"],
        "capacity": routing["capacity"],
        "capacity_factor": routing["capacity_factor"],
        "k_eff": routing["k_eff"],
        "top_k": int(effective["top_k"]),
        "requested_top_k": int(effective["top_k"]),
        "overflow_policy": routing["overflow_policy"],
        "forced_expert": routing["forced_expert"],
        "renormalize": routing["renormalize"],
        "router_coefficients": list(coeff),
        "experts": routing["experts"],
        "routed_counts": routing["routed_counts"],
        "accepted_counts": routing["accepted_counts"],
        "dropped_counts": routing["dropped_counts"],
        "overflow_counts": routing["overflow_counts"],
        "active_experts": routing["active_experts"],
        "routed_experts": routing["routed_experts"],
        "unused_experts": routing["unused_experts"],
        "overloaded_experts": routing["overloaded_experts"],
        "counts": routing["counts"],
        "active_token_counts": active_token_counts,
        "aux_unweighted": routing["aux_unweighted"],
        "aux_weight": aux_weight,
        "aux_weighted": aux_weighted,
        "aux_f": routing["aux_f"],
        "aux_p_mean": routing["aux_p_mean"],
        "admission_rank": routing["admission_rank"],
        "selected_list": routing["selected_list"],
        "accepted_list": routing["accepted_list"],
        "dropped_list": routing["dropped_list"],
        "overflow_list": routing["overflow_list"],
        "routed_output": routed_output,
        "shared_output": shared_output,
        "output": output,
    }
    return output, info


# ---------------------------------------------------------------- workbench helpers
def _canonical_digest(obj: Any) -> str:
    text = json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _round(x: float, n: int = 8) -> float:
    if not math.isfinite(float(x)):
        return 0.0
    return float(round(float(x), n))


def _jlist(t: torch.Tensor, n: int = 8) -> list[Any]:
    arr = t.detach().to("cpu").float()
    return [[_round(v, n) for v in row] for row in arr.tolist()]


def _vec(t: torch.Tensor, n: int = 8) -> list[float]:
    return [_round(v, n) for v in t.detach().to("cpu").float().tolist()]


def _token_entries(model: Any, tok: Any, session: Any, text: str | None) -> dict[str, Any]:
    if text is not None:
        if not isinstance(text, str):
            raise _err("invalid_request", "text must be a string or null", reason="invalid_text", field="text")
        if len(text) > 200_000:
            raise _err("invalid_request", "text is too long for the routing workbench", status=413,
                       reason="text_too_large", max_chars=200_000)
        ids = [int(x) for x in tok.encode(text)]
        if not ids:
            raise _err("empty_input", "text tokenized to zero tokens", reason="empty_input", source="text")
        source_kind = "text"
        all_entries = [
            {"index": i, "uid": i + 1, "id": tid, "text": tok.text(tid), "piece": tok.piece(tid),
             "position": float(i), "source_index": i}
            for i, tid in enumerate(ids)
        ]
        text_value = text
    else:
        ctx = list(getattr(session, "ctx", []) or [])
        if not ctx:
            raise _err("empty_context", "the current session context is empty; enter routing text or add tokens first",
                       reason="empty_context", source="session")
        ids = [int(t["id"]) for t in ctx]
        positions = [float(session.eff_pos(i)) for i in range(len(ctx))]
        source_kind = "session"
        all_entries = [
            {"index": i, "uid": int(ctx[i]["uid"]), "id": int(ctx[i]["id"]),
             "text": tok.text(int(ctx[i]["id"])), "piece": tok.piece(int(ctx[i]["id"])),
             "position": positions[i], "source_index": i}
            for i in range(len(ctx))
        ]
        text_value = tok.decode(ids)
    total = len(all_entries)
    truncated = total > MAX_ROUTE_TOKENS
    entries = all_entries[-MAX_ROUTE_TOKENS:] if truncated else all_entries
    # Re-index display positions 0..N-1 while preserving source_index/uid/position.
    for j, e in enumerate(entries):
        e["display_index"] = j
    return {
        "source": source_kind,
        "text": text_value,
        "total_tokens": total,
        "truncated": bool(truncated),
        "truncated_from": total if truncated else 0,
        "max_tokens": MAX_ROUTE_TOKENS,
        "tokens": entries,
        "ids": [e["id"] for e in entries],
        "positions": [e["position"] for e in entries],
    }


def _validate_overrides(model: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    cfg = getattr(model, "moe_cfg", None)
    if not cfg:
        raise _err("not_moe_model", "the active model has no mixture-of-experts block; build one in the Model builder first",
                   status=409, reason="not_moe_model", model_id=getattr(model, "model_id", None))
    E = int(cfg["num_experts"])
    base = dict(getattr(model, "default_knobs", {}) or {})
    cur = dict(getattr(model, "knobs", {}) or {})
    merged = dict(base)
    merged.update(cur)
    changes: dict[str, Any] = {}
    field_map = {
        "top_k": "moe_top_k",
        "capacity_factor": "moe_capacity_factor",
        "forced_expert": "moe_forced_expert",
        "aux_weight": "moe_aux_weight",
        "router_coefficients": "moe_router_coefficients",
        "overflow_policy": "moe_overflow_policy",
        "renormalize": "moe_renormalize",
    }
    for key, knob_key in field_map.items():
        if key not in body or body.get(key) is None and key not in ("forced_expert",):
            continue
        changes[knob_key] = copy.deepcopy(body.get(key))
    if "forced_expert" in body:
        changes["moe_forced_expert"] = body.get("forced_expert")
    candidate = dict(merged)
    candidate.update(changes)
    try:
        effective = moe_knob_effective(candidate, cfg)
    except ValueError as exc:
        raise _err("invalid_override", str(exc), reason="invalid_moe_override", field="moe_override",
                   detail=str(exc))
    return effective


def _effective_knobs_dict(effective: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "moe_top_k": int(effective["top_k"]),
        "moe_capacity_factor": float(effective["capacity_factor"]),
        "moe_forced_expert": effective["forced_expert"],
        "moe_aux_weight": float(effective["aux_weight"]),
        "moe_router_coefficients": list(effective["router_coefficients"]),
        "moe_overflow_policy": str(effective["overflow_policy"]),
        "moe_renormalize": bool(effective["renormalize"]),
    }


def _capture_layers(model: Any, tok: Any, session: Any, token_info: Mapping[str, Any],
                    knobs_override: Mapping[str, Any]) -> tuple[list[dict[str, Any]], Any]:
    ids = torch.tensor([token_info["ids"]], dtype=torch.long)
    pos = torch.tensor(token_info["positions"], dtype=torch.float32)
    capture: list[dict[str, Any]] = []
    knobs = {k: copy.deepcopy(v) for k, v in knobs_override.items()}
    out = model.forward(ids, pos, logits="none", knobs=knobs, moe_capture=capture)
    return capture, out


def _moe_knob_key_updates(body: Mapping[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    field_map = {
        "top_k": "moe_top_k",
        "capacity_factor": "moe_capacity_factor",
        "forced_expert": "moe_forced_expert",
        "aux_weight": "moe_aux_weight",
        "router_coefficients": "moe_router_coefficients",
        "overflow_policy": "moe_overflow_policy",
        "renormalize": "moe_renormalize",
    }
    for key, knob_key in field_map.items():
        if key not in body:
            continue
        val = body.get(key)
        if key != "forced_expert" and val is None:
            continue
        updates[knob_key] = copy.deepcopy(val)
    return updates


def apply_knobs(model: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and apply editable routing knobs to the live model (workspace-scoped)."""
    cfg = getattr(model, "moe_cfg", None)
    if not cfg:
        raise _err("not_moe_model", "the active model has no mixture-of-experts block; build one in the Model builder first",
                   status=409, reason="not_moe_model", model_id=getattr(model, "model_id", None))
    # Validate the complete resulting candidate before mutating anything.
    effective = _validate_overrides(model, body)
    updates = _moe_knob_key_updates(body)
    if not updates:
        raise _err("invalid_request", "no editable MoE routing fields were supplied",
                   reason="no_override_fields", allowed=list(("top_k", "capacity_factor", "forced_expert",
                                                              "aux_weight", "router_coefficients",
                                                              "overflow_policy", "renormalize")))
    model.knobs.update(updates)
    # Ensure the resulting state validates as a complete routing configuration.
    final_effective = moe_knob_effective(dict(model.knobs), cfg)
    if final_effective != effective:
        # This should be identical; keep explicit if future fields diverge.
        pass
    return {
        "applied_fields": sorted(updates.keys()),
        "updates": copy.deepcopy(updates),
        "effective": _effective_knobs_dict(final_effective),
    }


def reset_knobs(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "moe_cfg", None)
    if not cfg:
        raise _err("not_moe_model", "the active model has no mixture-of-experts block; build one in the Model builder first",
                   status=409, reason="not_moe_model", model_id=getattr(model, "model_id", None))
    defaults = moe_knob_effective(dict(getattr(model, "default_knobs", {}) or {}), cfg)
    eff = _effective_knobs_dict(defaults)
    for key, val in eff.items():
        model.knobs[key] = copy.deepcopy(val)
    return {"reset_fields": sorted(eff.keys()), "effective": eff}


def validate_overrides(model: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    return _validate_overrides(model, body)


def effective_knobs_dict(effective: Mapping[str, Any]) -> dict[str, Any]:
    return _effective_knobs_dict(effective)


def _build_route_payload(model: Any, tok: Any, session: Any, body: Mapping[str, Any], *,
                         model_revision: int, state_revision: int, preview: bool) -> dict[str, Any]:
    cfg = getattr(model, "moe_cfg", None)
    if not cfg:
        raise _err("not_moe_model", "the active model has no mixture-of-experts block; build one in the Model builder first",
                   status=409, reason="not_moe_model", model_id=getattr(model, "model_id", None))
    effective = _validate_overrides(model, body)
    token_info = _token_entries(model, tok, session, body.get("text"))
    override = _effective_knobs_dict(effective)
    with torch.no_grad():
        capture, _out = _capture_layers(model, tok, session, token_info, override)
    if not capture:
        raise _err("not_moe_model", "active model forward produced no MoE layer captures", status=409,
                   reason="no_moe_capture")
    tokens = token_info["tokens"]
    N = len(tokens)
    d = int(getattr(model, "d", 0))
    summary = moe_param_counts(cfg, d, total_params=int(model.param_count()))
    layers_out: list[dict[str, Any]] = []
    digest_layers: list[dict[str, Any]] = []
    tie_any = False
    for cap in capture:
        li = int(cap["layer"])
        sl = int(cap["slot"])
        probs = cap["probs"].detach().to("cpu").float()
        logits = cap["logits"].detach().to("cpu").float()
        selected = cap["selected"].detach().to("cpu").long()
        raw_w = cap["raw_weights"].detach().to("cpu").float()
        weights = cap["weights"].detach().to("cpu").float()
        eff_w = cap["effective_weights"].detach().to("cpu").float()
        accepted = cap["accepted"].detach().to("cpu")
        dropped = cap["dropped"].detach().to("cpu")
        overflow = cap["overflow"].detach().to("cpu")
        admission_rank = cap["admission_rank"]
        k_eff = int(cap["k_eff"])
        E = int(cap["num_experts"])
        policy = str(cap["overflow_policy"])
        forced = cap["forced_expert"]
        forced_flag = forced is not None
        assignments: list[dict[str, Any]] = []
        token_records: list[dict[str, Any]] = []
        tied_tokens: list[int] = []
        capacity_ties: list[dict[str, Any]] = []
        probs_list = probs.tolist()
        logits_list = logits.tolist()
        selected_list = selected.tolist()
        raw_list = raw_w.tolist()
        weights_list = weights.tolist()
        eff_list = eff_w.tolist()
        acc_list = accepted.tolist()
        drop_list = dropped.tolist()
        overflow_list = overflow.tolist()
        for i, tok_entry in enumerate(tokens):
            row_probs = probs_list[i]
            row_logits = logits_list[i]
            # tie groups by exact equal probability/logit
            groups: dict[float, list[int]] = {}
            for e, v in enumerate(row_probs):
                groups.setdefault(round(float(v), 12), []).append(e)
            ties = [g for g in groups.values() if len(g) > 1]
            if ties:
                tied_tokens.append(i)
                tie_any = True
            sel_i = selected_list[i]
            statuses = []
            for rank in range(k_eff):
                e = int(sel_i[rank])
                is_forced = bool(forced_flag)
                adm = bool(acc_list[i][rank])
                is_drop = bool(drop_list[i][rank])
                is_over = bool(overflow_list[i][rank])
                if adm:
                    status = "accepted"
                    reason = None
                else:
                    status = "dropped"
                    if policy == "drop_token" and is_drop:
                        reason = "dropped_token"
                    else:
                        reason = "capacity"
                if adm and is_over and policy == "keep":
                    status = "accepted_overflow_kept"
                assignments.append({
                    "id": f"L{li}:S{sl}:T{i}:U{int(tok_entry['uid'])}:K{rank}",
                    "layer": li,
                    "slot": sl,
                    "token_index": i,
                    "token_source_index": int(tok_entry["source_index"]),
                    "token_uid": int(tok_entry["uid"]),
                    "token_id": int(tok_entry["id"]),
                    "token_text": str(tok_entry["text"]),
                    "position": _round(float(tok_entry["position"]), 6),
                    "rank": int(rank),
                    "expert": e,
                    "gate_prob": _round(row_probs[e]),
                    "raw_weight": _round(raw_list[i][rank]),
                    "normalized_weight": _round(weights_list[i][rank]),
                    "applied_weight": _round(eff_list[i][rank]),
                    "selected": True,
                    "accepted": adm,
                    "dropped": is_drop,
                    "overflow": is_over,
                    "overflow_kept": bool(adm and is_over and policy == "keep"),
                    "forced": is_forced,
                    "status": status,
                    "drop_reason": reason,
                    "admission_rank": admission_rank[i][rank],
                    "capacity": int(cap["capacity"]),
                    "differentiable": {
                        "selection": False,
                        "gate_probability": not is_forced,
                        "expert_and_weight": bool(adm and not is_forced),
                        "capacity_or_drop_mask": False,
                    },
                })
                statuses.append({"rank": rank, "expert": e, "status": status,
                                 "accepted": adm, "dropped": is_drop, "overflow": is_over,
                                 "weight": _round(eff_list[i][rank]),
                                 "drop_reason": reason})
            token_records.append({
                "index": i,
                "source_index": int(tok_entry["source_index"]),
                "uid": int(tok_entry["uid"]),
                "id": int(tok_entry["id"]),
                "text": str(tok_entry["text"]),
                "position": _round(float(tok_entry["position"]), 6),
                "router_logits": [_round(v, 8) for v in row_logits],
                "router_probs": [_round(v, 8) for v in row_probs],
                "selected_experts": [int(x) for x in sel_i],
                "selected_raw_weights": [_round(v, 8) for v in raw_list[i]],
                "selected_weights": [_round(v, 8) for v in eff_list[i]],
                "statuses": statuses,
                "ties": ties,
            })
        # capacity ties: equal scores at the capacity boundary within an expert
        for e in range(E):
            cand = []
            for i in range(N):
                for rank in range(k_eff):
                    if int(selected_list[i][rank]) == e:
                        score = 1.0 if forced_flag else float(probs_list[i][e])
                        cand.append((score, i, rank))
            if len(cand) > int(cap["capacity"]):
                cand.sort(key=lambda x: (-x[0], x[1], x[2]))
                cap_score = cand[int(cap["capacity"]) - 1][0]
                over_score = cand[int(cap["capacity"])][0]
                if cap_score == over_score:
                    capacity_ties.append({"expert": e, "score": _round(cap_score),
                                          "boundary_rank": int(cap["capacity"])})
        out_stats = cap["output"].detach().to("cpu").float()
        active_counts = [int(x) for x in cap["active_token_counts"]]
        layer_obj = {
            "layer": li,
            "slot": sl,
            "occurrence": int(cap.get("occurrence", 0)),
            "num_experts": E,
            "expert_intermediate_size": int(cap["expert_intermediate_size"]),
            "capacity": int(cap["capacity"]),
            "capacity_factor": _round(cap["capacity_factor"]),
            "top_k": int(cap["top_k"]) if "top_k" in cap else k_eff,
            "effective_k": k_eff,
            "forced_expert": forced,
            "renormalize": bool(cap["renormalize"]),
            "overflow_policy": policy,
            "router_coefficients": [_round(v, 8) for v in cap["router_coefficients"]],
            "aux_weight": _round(cap["aux_weight"]),
            "aux_loss_unweighted": _round(cap["aux_unweighted"]),
            "aux_loss_weighted": _round(cap["aux_weighted"]),
            "aux_f": [_round(float(v), 8) for v in cap["aux_f"]],
            "aux_p_mean": [_round(float(v), 8) for v in cap["aux_p_mean"]],
            "experts": cap["experts"],
            "active_experts": cap["active_experts"],
            "routed_experts": cap["routed_experts"],
            "unused_experts": cap["unused_experts"],
            "overloaded_experts": cap["overloaded_experts"],
            "active_token_counts": active_counts,
            "counts": cap["counts"],
            "output": {
                "shape": [N, d],
                "norm": _round(float(out_stats.pow(2).sum().sqrt())),
                "abs_max": _round(float(out_stats.abs().max())) if out_stats.numel() else 0.0,
                "mean": _round(float(out_stats.mean())) if out_stats.numel() else 0.0,
            },
            "tokens": token_records,
            "assignments": assignments,
            "determinism": {
                "selection_rule": "router probability descending, equal probabilities by expert index ascending (torch.argsort stable on -prob)",
                "capacity_rule": "per expert: score descending, equal scores by token index ascending, then rank ascending",
                "tied_tokens": tied_tokens,
                "ties_detected": bool(tied_tokens),
                "capacity_ties": capacity_ties,
                "capacity_ties_detected": bool(capacity_ties),
                "tie_policy": "deterministic: no randomness in selection, capacity admission, forced expert or overflow",
            },
            "gradient_paths": {
                "differentiable": [
                    "router probabilities (softmax logits)",
                    "selected gate weights (through gathered probabilities and optional renormalization)",
                    "accepted expert MLP outputs weighted by effective gate weight",
                    "auxiliary load-balance probability term P_e",
                ],
                "non_differentiable": [
                    "top-k expert indices (argsort/selection)",
                    "capacity admission and overflow/drop masks",
                    "forced_expert override (selection and weight 1.0)",
                ],
                "dropped_assignments_gradient": "zero: dropped assignments carry weight 0 and execute no expert contribution",
            },
        }
        layers_out.append(layer_obj)
        digest_layers.append({
            "layer": li, "slot": sl, "capacity": int(cap["capacity"]), "k": k_eff,
            "forced_expert": forced, "overflow_policy": policy,
            "assignments": [
                [int(a["token_uid"]), int(a["token_index"]), int(a["rank"]), int(a["expert"]),
                 bool(a["accepted"]), bool(a["dropped"]), bool(a["forced"]), a["applied_weight"]]
                for a in assignments
            ],
        })
    # Route identities/digest: deterministic inputs + effective routing + outputs.
    digest_payload = {
        "model_id": getattr(model, "model_id", None) or getattr(model, "name", None),
        "model_revision": int(model_revision),
        "state_revision": int(state_revision),
        "source": token_info["source"],
        "truncated": bool(token_info["truncated"]),
        "tokens": [[int(t["uid"]), int(t["source_index"]), int(t["id"]), _round(float(t["position"]), 6)] for t in tokens],
        "knobs": override,
        "layers": digest_layers,
    }
    route_digest = _canonical_digest(digest_payload)
    request_echo = {
        "text": body.get("text"),
        "top_k": int(effective["top_k"]),
        "capacity_factor": float(effective["capacity_factor"]),
        "forced_expert": effective["forced_expert"],
        "aux_weight": float(effective["aux_weight"]),
        "router_coefficients": list(effective["router_coefficients"]),
        "overflow_policy": str(effective["overflow_policy"]),
        "renormalize": bool(effective["renormalize"]),
    }
    return {
        "ok": True,
        "schema": MOE_SCHEMA,
        "version": MOE_VERSION,
        "preview": bool(preview),
        "applied_to_live_knobs": not bool(preview),
        "model_id": getattr(model, "model_id", None) or getattr(model, "name", None),
        "model_revision": int(model_revision),
        "state_revision": int(state_revision),
        "compute_revision": int(getattr(session, "compute_revision", 0)),
        "model_version": int(getattr(model, "version", 0)),
        "route_digest": route_digest,
        "request": request_echo,
        "source": {
            "kind": token_info["source"],
            "text": token_info["text"],
            "total_tokens": int(token_info["total_tokens"]),
            "token_count": N,
            "truncated": bool(token_info["truncated"]),
            "truncated_from": int(token_info["truncated_from"]),
            "max_tokens": int(token_info["max_tokens"]),
        },
        "tokens": tokens,
        "config": public_moe_config(cfg),
        "params": summary,
        "knobs": override,
        "default_knobs": moe_knob_effective(dict(getattr(model, "default_knobs", {}) or {}), cfg),
        "layers": layers_out,
        "determinism": {
            "tie_break": "equal router logits/probabilities pick lower expert index; equal capacity scores admit lower token index",
            "replay": "identical model revision, state revision, input tokens, weights and routing knobs reproduce the same route_digest and identities",
            "ties_detected": bool(tie_any),
            "route_identity_fields": ["token_uid", "token_index", "rank", "expert", "layer", "slot", "accepted", "dropped", "forced"],
        },
        "gradient_paths": {
            "differentiable": ["router logits/probabilities", "selected gate weights", "accepted expert MLP outputs", "aux load-balance probability term"],
            "non_differentiable": ["top-k expert selection indices", "capacity admission / overflow / drop masks", "forced_expert override"],
        },
        "labels": {
            "source": "authoritative CPU forward pass on the active model; captured MoE inputs are the real post-attention RMSNorm outputs",
            "untrained": "built models remain randomly initialized and untrained; expert outputs and gradients are real math, not learned language skill",
            "preview": "preview routing does not mutate the live model or session knobs" if preview else "routing knobs were applied to the live session workspace; cache/traces invalidated",
            "derived": "capacity, utilization, active/dropped counts, resident/active parameter counts and digests are computed in Python",
            "deterministic": "route identities/digest include token UIDs, source indices, positions, selected experts, admission decisions and applied weights",
            "non_differentiable": "selection indices, capacity masks and forced routing are constants for autograd; see gradient_paths and assignments[].differentiable",
        },
    }


def state_payload(model: Any, tok: Any, session: Any, *, model_revision: int) -> dict[str, Any]:
    cfg = getattr(model, "moe_cfg", None)
    base = {
        "ok": True,
        "schema": MOE_SCHEMA,
        "version": MOE_VERSION,
        "available": bool(cfg),
        "loaded": True,
        "model_id": getattr(model, "model_id", None) or getattr(model, "name", None),
        "model_revision": int(model_revision),
        "state_revision": int(getattr(session, "revision", 0)),
        "compute_revision": int(getattr(session, "compute_revision", 0)),
        "model_version": int(getattr(model, "version", 0)),
        "labels": {
            "source": "active live model and session state in Python",
            "revision": "all displayed values are bound to model_revision/state_revision; stale requests are rejected",
        },
    }
    if not cfg:
        base.update({
            "reason": "not_moe_model",
            "hint": "Enable the mixture-of-experts block in the Model builder specification (or choose the llama MoE preset) and create the model; dense models keep their original path.",
            "config": None,
            "params": moe_param_counts(None, int(getattr(model, "d", 0)), total_params=int(model.param_count())),
            "knobs": {},
        })
        return base
    effective = moe_knob_effective(dict(getattr(model, "knobs", {}) or {}), cfg)
    defaults = moe_knob_effective(dict(getattr(model, "default_knobs", {}) or {}), cfg)
    base.update({
        "config": public_moe_config(cfg),
        "params": moe_param_counts(cfg, int(getattr(model, "d", 0)), total_params=int(model.param_count())),
        "knobs": _effective_knobs_dict(effective),
        "default_knobs": _effective_knobs_dict(defaults),
        "untrained": bool(getattr(model, "untrained", False) or False),
    })
    return base


def _loss_gradients_payload(model: Any, tok: Any, session: Any, body: Mapping[str, Any], *,
                            model_revision: int, state_revision: int) -> dict[str, Any]:
    cfg = getattr(model, "moe_cfg", None)
    if not cfg:
        raise _err("not_moe_model", "the active model has no mixture-of-experts block; build one in the Model builder first",
                   status=409, reason="not_moe_model", model_id=getattr(model, "model_id", None))
    effective = _validate_overrides(model, body)
    token_info = _token_entries(model, tok, session, body.get("text"))
    ids = token_info["ids"]
    if len(ids) < 2:
        raise _err("too_few_tokens", "loss gradients need at least 2 tokens (one next-token prediction target)",
                   reason="too_few_tokens", tokens=len(ids))
    if len(ids) > MAX_ROUTE_TOKENS_GRAD:
        ids = ids[-MAX_ROUTE_TOKENS_GRAD:]
    override = _effective_knobs_dict(effective)
    # Clone all live weights into an isolated autograd graph; never mutate live W.
    W: dict[str, torch.Tensor] = {}
    original_digest = hashlib.sha256()
    for name in sorted(model.W.keys()):
        src = model.W[name]
        original_digest.update(name.encode("utf-8"))
        original_digest.update(src.detach().to("cpu").float().numpy().tobytes())
        W[name] = src.detach().clone().float().requires_grad_(True)
    ids_t = torch.tensor([ids], dtype=torch.long)
    pos_t = torch.arange(len(ids), dtype=torch.float32)
    capture: list[dict[str, Any]] = []
    logits = None
    with torch.enable_grad():
        out = model.forward(ids_t, pos_t, logits="all", weights=W, knobs=override, moe_capture=capture)
        logits = out.logits
        ce = F.cross_entropy(logits[0, :-1], torch.tensor(ids[1:], dtype=torch.long))
        aux_sum = torch.zeros((), dtype=ce.dtype)
        for cap in capture:
            aux_sum = aux_sum + cap["aux_weighted"]
        total_loss = ce + aux_sum
        total_loss.backward()
    # Summaries (detached values; graph stays isolated to W clones).
    layer_grads: list[dict[str, Any]] = []
    total_moe_grad_sq = 0.0
    for cap in capture:
        li = int(cap["layer"])
        base = f"model.layers.{li}.moe."
        router_name = base + "router.weight"
        router_grad = W[router_name].grad
        router_norm = float(router_grad.detach().float().norm()) if router_grad is not None else 0.0
        router_row_norms = (
            [float(x) for x in router_grad.detach().float().norm(dim=1).to("cpu").tolist()]
            if router_grad is not None else [0.0] * int(cap["num_experts"])
        )
        E = int(cap["num_experts"])
        experts_grad = []
        for e in range(E):
            tensors_grad = []
            row_sq = 0.0
            for tname in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                name = base + f"experts.{e}.{tname}"
                g = W[name].grad
                norm = float(g.detach().float().norm()) if g is not None else 0.0
                row_sq += norm * norm
                tensors_grad.append({"name": name, "grad_norm": _round(norm, 8),
                                     "finite": bool(torch.isfinite(g).all().item()) if g is not None else True})
                total_moe_grad_sq += norm * norm
            total_norm = math.sqrt(row_sq)
            active_tokens = int(cap["active_token_counts"][e])
            experts_grad.append({
                "expert": e,
                "grad_norm": _round(total_norm, 8),
                "parameter_grad_norm": _round(total_norm, 8),
                "accepted_tokens": active_tokens,
                "routed_tokens": int(cap["routed_counts"][e]),
                "dropped_assignments": int(cap["dropped_counts"][e]),
                "gradient_flows": bool(active_tokens > 0 and total_norm > 0.0),
                "zero_reason": (
                    None if (active_tokens > 0 and total_norm > 0.0) else
                    ("unused expert: no accepted token assignments in this route" if active_tokens == 0
                     else "no gradient reached this expert in this pass")
                ),
                "tensors": tensors_grad,
            })
        shared_grads = []
        if bool(cfg.get("shared_expert", False)):
            for tname in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                name = base + f"shared.{tname}"
                g = W[name].grad
                norm = float(g.detach().float().norm()) if g is not None else 0.0
                shared_grads.append({"name": name, "grad_norm": _round(norm, 8),
                                     "finite": bool(torch.isfinite(g).all().item()) if g is not None else True})
                total_moe_grad_sq += norm * norm
        total_moe_grad_sq += router_norm * router_norm
        layer_grads.append({
            "layer": li,
            "slot": int(cap.get("slot", 0)),
            "router": {
                "tensor": router_name,
                "grad_norm": _round(router_norm, 8),
                "row_grad_norms": [_round(v, 8) for v in router_row_norms],
                "finite": bool(torch.isfinite(router_grad).all().item()) if router_grad is not None else True,
            },
            "experts": experts_grad,
            "shared_expert": {"enabled": bool(cfg.get("shared_expert", False)), "tensors": shared_grads},
            "accepted_tokens": [int(x) for x in cap["active_token_counts"]],
            "routed_tokens": [int(x) for x in cap["routed_counts"]],
            "dropped_assignments": int(cap["counts"]["dropped_assignments"]),
            "non_differentiable": {
                "selection_indices": True,
                "capacity_admission_mask": True,
                "overflow_drop_mask": True,
                "forced_expert_override": bool(cap["forced_expert"] is not None),
                "note": "top-k indices, capacity/drop masks and forced routing are discrete constants; no gradient flows through them",
            },
        })
    # Verify live weights untouched.
    after_digest = hashlib.sha256()
    for name in sorted(model.W.keys()):
        src = model.W[name]
        after_digest.update(name.encode("utf-8"))
        after_digest.update(src.detach().to("cpu").float().numpy().tobytes())
    unchanged = original_digest.hexdigest() == after_digest.hexdigest()
    return {
        "ok": True,
        "schema": MOE_SCHEMA,
        "version": MOE_VERSION,
        "preview": True,
        "applied_to_live_knobs": False,
        "model_id": getattr(model, "model_id", None) or getattr(model, "name", None),
        "model_revision": int(model_revision),
        "state_revision": int(state_revision),
        "compute_revision": int(getattr(session, "compute_revision", 0)),
        "tokens": token_info["tokens"][-len(ids):],
        "knobs": override,
        "objective": {
            "kind": "mean_next_token_cross_entropy_plus_aux_load_balance",
            "definition": "mean next-token cross-entropy on the routed tokens + sum over MoE layers of aux_weight * (E * sum_e f_e * P_e)",
            "ce_loss": _round(float(ce.detach())),
            "aux_loss_raw": _round(float(sum(float(cap["aux_unweighted"].detach()) for cap in capture))),
            "aux_loss_weighted": _round(float(aux_sum.detach())),
            "total_loss": _round(float(total_loss.detach())),
            "finite": bool(math.isfinite(float(total_loss.detach()))),
            "target_tokens": len(ids) - 1,
            "weights_cloned": True,
            "live_weights_unchanged": bool(unchanged),
            "detail": "gradients are computed on isolated clones of the live workspace weights (autograd); live weights, edits and session are not mutated",
        },
        "moe_grad_norm": _round(math.sqrt(total_moe_grad_sq), 8),
        "layers": layer_grads,
        "gradient_paths": {
            "differentiable": ["router probabilities and aux P_e", "selected gate weights for accepted assignments", "accepted expert MLP parameters"],
            "non_differentiable": ["top-k expert indices (argsort)", "capacity admission / drop masks", "forced_expert override"],
            "dropped_assignments": "zero gradient contribution (masked out before expert execution)",
        },
        "labels": {
            "objective": "teacher-forced next-token cross-entropy plus explicit load-balance auxiliary objective computed in Python/PyTorch autograd",
            "gradients": "true autograd gradients on cloned live weights; computed without updating parameters",
            "untrained": "built models are untrained; gradients are real but not evidence of language capability",
            "non_differentiable": "expert selection and capacity masks are not differentiable; only probabilities/weights and selected expert parameters receive gradient",
        },
    }


def route_payload(model: Any, tok: Any, session: Any, body: Mapping[str, Any], *,
                  model_revision: int, state_revision: int, preview: bool = True) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "MoE route request must be a JSON object", reason="invalid_request")
    out = _build_route_payload(model, tok, session, body, model_revision=model_revision,
                               state_revision=state_revision, preview=preview)
    return out


def gradients_payload(model: Any, tok: Any, session: Any, body: Mapping[str, Any], *,
                      model_revision: int, state_revision: int) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "MoE gradient request must be a JSON object", reason="invalid_request")
    return _loss_gradients_payload(model, tok, session, body, model_revision=model_revision,
                                   state_revision=state_revision)


def replay_payload(model: Any, tok: Any, session: Any, body: Mapping[str, Any], *,
                   model_revision: int, state_revision: int) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "MoE replay request must be a JSON object", reason="invalid_request")
    expected = body.get("expected_digest")
    if expected is not None and not isinstance(expected, str):
        raise _err("invalid_request", "expected_digest must be a string or null", reason="invalid_request",
                   field="expected_digest")
    route_body = {k: v for k, v in body.items() if k != "expected_digest"}
    out = _build_route_payload(model, tok, session, route_body, model_revision=model_revision,
                               state_revision=state_revision, preview=True)
    out["replay"] = {
        "expected_digest": expected,
        "replay_digest": out["route_digest"],
        "match": bool(expected == out["route_digest"]) if expected is not None else None,
        "identities_preserved": bool(expected == out["route_digest"]) if expected is not None else True,
        "deterministic": True,
        "rule": "identical input tokens, model/state revision, weights and routing knobs reproduce identical route identities and digest; ties resolve deterministically",
    }
    out["labels"] = {
        **out.get("labels", {}),
        "replay": "recomputed from live Python state, never replayed from stored display values",
    }
    return out
