"""Ticket 57 · two virtual ranks, sharded tensors and continuous batching on CPU.

This module is a teaching simulation backed by *real* PyTorch tensors.  Two
virtual ranks live inside the same Python process and are timed on one CPU, so
every collective, stage hand-off and virtual-rank timing is explicitly labelled
as simulated/derived rather than a real device measurement.

Included:

* data parallel: split an uneven, masked training batch across two ranks with
  real forward/backward, all-reduce local gradient sums and valid-token weights
  (global mean gradient), and compare gathered logits and gradients with one
  single-rank reference.  The naive equal-rank gradient average is also
  reported to show why valid-token weighting matters.
* tensor parallel: real column-parallel up projection + GELU and row-parallel
  down projection over evenly sharded weights, an all-reduce sum of partial
  outputs and parity against one unsharded reference.  Unsupported/uneven
  shard partitions are rejected.
* pipeline parallel: real layer stacks assigned unevenly to two stages and
  passed across microbatches, parity against a single-stage reference, and a
  deterministic discrete-event timeline (simulated cost units) showing order,
  stage bubbles and stage-to-stage transfer bytes.
* continuous decode batching: a tiny synthetic causal LM with per-request KV
  cache tensors and per-request ``torch.Generator`` streams.  Requests join at
  boundaries, stop at length or a stop token, can be cancelled in isolation
  (releasing only their own cache) and report live measured cache/timing plus
  simulated/derived padded-batch cost.  Manual barriers hold queued requests
  until an explicit barrier releases them.

Nothing here writes files, uses the network or mutates active workspace model
weights, sessions, caches or RNG state.  The manager in ``runtime.py`` owns the
volatile results and binds/invalidates them with the workspace runtime.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import OrderedDict
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

PARALLEL_SCHEMA = "glassbox.v2.parallel"
PARALLEL_VERSION = 1

RANKS = 2
MAX_DATA_BATCH = 8
MIN_DATA_BATCH = 2
MAX_SEQ_LEN = 16
MIN_VOCAB = 4
MAX_VOCAB = 64
MIN_HIDDEN = 4
MAX_HIDDEN = 64
MIN_FF = 4
MAX_FF = 128
MAX_LAYERS = 8
MAX_MICROBATCHES = 8
MAX_MICROBATCH_SIZE = 4
MAX_TRANSFER_UNITS = 4
MAX_SEED = 2_147_483_647

PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-4

# Continuous tiny decoder bounds
CB_VOCAB = 64
CB_DIM = 16
CB_HEADS = 2
CB_HEAD_DIM = CB_DIM // CB_HEADS
CB_LAYERS = 1
CB_CONTEXT = 64
CB_MAX_PROMPT_TOKENS = 16
CB_MAX_NEW_TOKENS = 16
CB_MAX_REQUESTS = 16
CB_MAX_ACTIVE = 8
CB_MAX_ROUNDS = 64
CB_MAX_TIMELINE = 256
CB_DEFAULT_SEED = 57

PARALLEL_LABELS = {
    "authoritative": (
        "all tensor outputs, gradients, parity differences, parameter counts and cache bytes are computed in Python/PyTorch; "
        "gradient and output parity are measured against a single-rank/single-stage reference"
    ),
    "measured": (
        "parity max absolute/relative differences, live tensor shapes/bytes, per-request KV cache tensor bytes and the wall-clock "
        "milliseconds of a decode step are measured on this CPU"
    ),
    "simulated": (
        "virtual rank timelines, pipeline bubbles/utilization and per-round cost units are deterministic teaching simulations "
        "inside one Python process, not multi-device or wall-clock measurements"
    ),
    "estimated": (
        "padded-batch cache sizes and optimizer-state sizes use explicit shape/byte formulas; they are not allocator measurements"
    ),
    "derived": (
        "collective payload/ring bytes, padding waste and ratios are derived from real tensor shapes and byte sizes according to "
        "the stated formulas; no network transfer occurs between the two virtual ranks"
    ),
    "v1": (
        "ticket 57 is additive (/api/runtime/parallel/*, /api/runtime/batch/* and a section of the Experiments runtime workbench); "
        "v1 generation, training, session, cache, RNG and trace paths remain untouched when it is inactive"
    ),
    "binding": (
        "parallel and batch results are workspace-scoped volatile memory bound to workspace_id, model_revision, model_id and "
        "weight/tokenizer fingerprints; model changes, workspace release or reset invalidate and release them"
    ),
}

PARALLEL_FORMULAS = {
    "data_parallel": (
        "single-rank reference: logits = embed[input_ids] @ W + b; loss = sum(cross_entropy(logits,target) * valid_mask) / sum(valid_mask); "
        "backward gives reference gradients. Two ranks own contiguous uneven row shards of the batch; each computes local logits and local "
        "sum-of-valid-token gradient sums plus local valid count. all_reduce(sum) adds both gradient sums and both counts; global gradients "
        "divide the summed gradient by the summed valid count (not by the number of ranks). Gathered logits concatenate rank shards in row order."
    ),
    "tensor_parallel": (
        "single-rank reference: h = gelu(X @ W_up + b_up); out = h @ W_down + b_down. With ff shards of size ff/2: rank r stores column slice "
        "W_up[:, r*s:(r+1)*s] and row slice W_down[r*s:(r+1)*s, :], computes h_r = gelu(X @ W_up_r + b_up_r) and partial_r = h_r @ W_down_r; "
        "all_reduce(sum) yields sum_r partial_r, then b_down is added once. The partition is supported only when ranks == 2 and ff % ranks == 0 "
        "with a non-empty shard on every rank; unsupported partitions are rejected."
    ),
    "pipeline_parallel": (
        "layers are assigned in order to two stages (default split ceil(L/2) then floor(L/2), or explicit stage_layers summing to L); each "
        "layer computes h = h + gelu(h @ W_l + b_l) on real tensors. Microbatch m is processed on stage 0 then sent across the boundary and "
        "processed on stage 1; changing layer order changes the output. Simulated schedule: one cost unit per layer per microbatch plus "
        "transfer_units per boundary hand-off, using a deterministic discrete-event timeline."
    ),
    "pipeline_bubbles": (
        "bubble_units = total_stage_time_units * ranks - busy_units, where busy_units = microbatches * total_layers and total_stage_time_units "
        "is the simulated schedule makespan; utilization = busy_units / (total_stage_time_units * ranks). Stage queue depth is the maximum "
        "number of completed stage-0 microbatches waiting for stage 1 at any simulated time."
    ),
    "collective_bytes": (
        "payload_bytes = numel * element_size of the reduced tensor; ring all-reduce derived communication = 2*(R-1)/R * payload_bytes "
        "(for R=2 this equals payload_bytes); pipeline send/recv bytes = microbatches * microbatch_size * seq_len * hidden * 4. These are "
        "derived byte counts for virtual ranks in one process, not measured network traffic."
    ),
    "continuous_batch": (
        "a tiny synthetic causal LM (embedding + position embedding + single 2-head self-attention layer + GELU MLP + readout, random untrained "
        "weights) processes each active request against its own KV cache tensors. Each request owns a torch.Generator seeded separately; sampling "
        "draws only from that request's generator, so cancelling or finishing another request does not change its RNG stream or cache."
    ),
    "padding_cost": (
        "for admitted, non-cancelled requests N, static padded batching is simulated as N * max(max_new_tokens) * max(prompt_len + max_new_tokens) "
        "token slots and N * max_total_len * per_token_cache_bytes padded cache bytes; continuous token slots sum each eligible request's actual "
        "attended lengths P+1..P+G = G*P + G*(G+1)/2 for its G generated tokens and prompt length P (cancelled requests excluded); "
        "wasted slots = max(0, padded - continuous) and padding ratio = padded / continuous. "
        "These costs are shape-derived simulations, not measured wall time."
    ),
    "manual_barriers": (
        "in manual barrier mode new requests stay queued until POST /api/runtime/batch/barrier admits them (bounded by active capacity); in "
        "automatic mode requests are admitted at the next synchronization boundary. Each barrier records the active/queued sets and admissions."
    ),
    "limits": (
        f"data batch [{MIN_DATA_BATCH},{MAX_DATA_BATCH}], seq_len [1,{MAX_SEQ_LEN}], vocab [{MIN_VOCAB},{MAX_VOCAB}], hidden "
        f"[{MIN_HIDDEN},{MAX_HIDDEN}]; tensor ff [{MIN_FF},{MAX_FF}] divisible by 2; pipeline layers [2,{MAX_LAYERS}], microbatches "
        f"[1,{MAX_MICROBATCHES}], microbatch_size [1,{MAX_MICROBATCH_SIZE}], transfer_units [0,{MAX_TRANSFER_UNITS}]; batch max requests "
        f"{CB_MAX_REQUESTS}, active {CB_MAX_ACTIVE}, prompt tokens {CB_MAX_PROMPT_TOKENS}, new tokens {CB_MAX_NEW_TOKENS}, context {CB_CONTEXT}, "
        f"rounds {CB_MAX_ROUNDS}"
    ),
}

PARALLEL_DEFINITIONS = {
    "schema": PARALLEL_SCHEMA,
    "version": PARALLEL_VERSION,
    "ranks": RANKS,
    "modes": ["data", "tensor", "pipeline"],
    "limits": {
        "ranks": RANKS,
        "data": {"batch": [MIN_DATA_BATCH, MAX_DATA_BATCH], "seq_len": [1, MAX_SEQ_LEN],
                 "vocab": [MIN_VOCAB, MAX_VOCAB], "hidden": [MIN_HIDDEN, MAX_HIDDEN]},
        "tensor": {"batch": [1, 4], "seq_len": [1, MAX_SEQ_LEN],
                   "hidden": [MIN_HIDDEN, MAX_HIDDEN], "ff": [MIN_FF, MAX_FF]},
        "pipeline": {"layers": [2, MAX_LAYERS], "microbatches": [1, MAX_MICROBATCHES],
                     "microbatch_size": [1, MAX_MICROBATCH_SIZE], "seq_len": [1, MAX_SEQ_LEN],
                     "hidden": [MIN_HIDDEN, MAX_HIDDEN], "transfer_units": [0, MAX_TRANSFER_UNITS]},
        "batch": {"max_requests": CB_MAX_REQUESTS, "max_active": CB_MAX_ACTIVE,
                  "max_prompt_tokens": CB_MAX_PROMPT_TOKENS, "max_new_tokens": CB_MAX_NEW_TOKENS,
                  "max_context": CB_CONTEXT, "max_rounds": CB_MAX_ROUNDS,
                  "max_timeline": CB_MAX_TIMELINE},
    },
    "defaults": {
        "data": {"batch": 5, "seq_len": 6, "vocab": 24, "hidden": 12, "seed": CB_DEFAULT_SEED},
        "tensor": {"batch": 2, "seq_len": 4, "hidden": 16, "ff": 32, "seed": CB_DEFAULT_SEED},
        "pipeline": {"layers": 5, "microbatches": 4, "microbatch_size": 2, "seq_len": 4,
                     "hidden": 16, "transfer_units": 1, "stage_layers": None, "seed": CB_DEFAULT_SEED},
        "batch": {"manual_barriers": False, "seed": CB_DEFAULT_SEED, "model_seed": CB_DEFAULT_SEED},
    },
    "tiny_decoder": {"vocab": CB_VOCAB, "dim": CB_DIM, "heads": CB_HEADS,
                     "head_dim": CB_HEAD_DIM, "layers": CB_LAYERS, "context": CB_CONTEXT,
                     "untrained": True, "kind": "synthetic teaching model"},
    "formulas": copy.deepcopy(PARALLEL_FORMULAS),
    "labels": copy.deepcopy(PARALLEL_LABELS),
    "math": PARALLEL_FORMULAS,
}


class ParallelError(Exception):
    """Structured parallel/batch error (converted to RuntimeLabError by runtime.py)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = dict(details)
        if reason is not None:
            self.details["reason"] = str(reason)


def _perr(code: str, message: str, *, status: int = 400, reason: str | None = None,
          **details: Any) -> ParallelError:
    return ParallelError(code, message, status=status, reason=reason, **details)


def _as_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _perr("invalid_request", "request body must be a JSON object", reason="invalid_request")
    return dict(body)


def _check_keys(body: Mapping[str, Any], allowed: Sequence[str]) -> None:
    allowed_set = set(allowed)
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed_set)
    if unknown:
        raise _perr("invalid_request", f"unknown field(s): {', '.join(unknown)}",
                    reason="unknown_field", fields=unknown, allowed=sorted(allowed_set))


def _int_field(body: Mapping[str, Any], name: str, default: int, lo: int, hi: int) -> int:
    if name not in body or body[name] is None:
        return int(default)
    v = body[name]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
            or float(v) != int(v):
        raise _perr("invalid_request", f"{name} must be an integer", reason="invalid_field", field=name)
    iv = int(v)
    if iv < lo or iv > hi:
        raise _perr("invalid_request", f"{name} must be between {lo} and {hi}",
                    reason="out_of_bounds", field=name, value=iv, min=lo, max=hi)
    return iv


def _bool_field(body: Mapping[str, Any], name: str, default: bool) -> bool:
    if name not in body or body[name] is None:
        return bool(default)
    v = body[name]
    if not isinstance(v, bool):
        raise _perr("invalid_request", f"{name} must be a boolean", reason="invalid_field", field=name)
    return v


def _str_field(body: Mapping[str, Any], name: str, default: str, *, min_len: int = 0,
               max_len: int = 512) -> str:
    if name not in body or body[name] is None:
        s = str(default)
    else:
        v = body[name]
        if not isinstance(v, str):
            raise _perr("invalid_request", f"{name} must be a string", reason="invalid_field", field=name)
        s = v
    if len(s) < min_len or len(s) > max_len:
        raise _perr("invalid_request", f"{name} must be {min_len}..{max_len} characters",
                    reason="out_of_bounds", field=name, length=len(s), min=min_len, max=max_len)
    return s


def _shape(t: torch.Tensor) -> list[int]:
    return [int(x) for x in t.shape]


def _tbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _tlist(t: torch.Tensor, limit: int = 8) -> list[float]:
    flat = t.detach().reshape(-1)
    return [round(float(x), 7) for x in flat[:limit].tolist()]


def _parity(a: torch.Tensor, b: torch.Tensor, *, atol: float = PARITY_ATOL,
            rtol: float = PARITY_RTOL) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"same_shape": False, "shape_a": _shape(a), "shape_b": _shape(b),
                "allclose": False, "all_finite": False, "max_abs_diff": None,
                "max_rel_diff": None, "kind": "measured"}
    af = a.detach().to(torch.float32)
    bf = b.detach().to(torch.float32)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    rel = diff / bf.abs().clamp_min(1e-12)
    max_rel = float(rel.max().item()) if rel.numel() else 0.0
    return {
        "same_shape": True,
        "shape": _shape(a),
        "allclose": bool(torch.allclose(af, bf, atol=atol, rtol=rtol)),
        "all_finite": bool(torch.isfinite(af).all().item() and torch.isfinite(bf).all().item()),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "atol": atol, "rtol": rtol,
        "num_elements": int(a.numel()),
        "preview_reference": _tlist(bf),
        "preview_result": _tlist(af),
        "kind": "measured",
    }


def _param_parity(grads_a: Mapping[str, torch.Tensor], grads_b: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    per: dict[str, Any] = {}
    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    all_finite = True
    for name in sorted(grads_a.keys()):
        p = _parity(grads_a[name], grads_b[name])
        per[name] = p
        if not p.get("same_shape"):
            allclose = False
            all_finite = False
            continue
        max_abs = max(max_abs, float(p["max_abs_diff"] or 0.0))
        max_rel = max(max_rel, float(p["max_rel_diff"] or 0.0))
        allclose = allclose and bool(p["allclose"])
        all_finite = all_finite and bool(p["all_finite"])
    return {"per_parameter": per, "max_abs_diff": max_abs, "max_rel_diff": max_rel,
            "allclose": allclose, "all_finite": all_finite, "kind": "measured"}


def _allreduce_collective(name: str, shape: list[int], numel: int, dtype: str,
                          payload_bytes: int, ranks: int = RANKS) -> dict[str, Any]:
    ring = int(math.ceil(2.0 * (ranks - 1) / ranks * payload_bytes)) if payload_bytes > 0 else 0
    return {
        "name": name, "kind": "all_reduce", "op": "sum", "ranks": list(range(ranks)),
        "shape": shape, "numel": int(numel), "dtype": dtype,
        "payload_bytes": int(payload_bytes),
        "ring_bytes": int(ring),
        "algorithm": "ring (derived; virtual ranks in one process, no network)",
        "kind_label": "derived",
    }


def _timeline_event(stage: int, microbatch: int | None, kind: str, start: float, end: float,
                    label: str, **extra: Any) -> dict[str, Any]:
    return {
        "stage": int(stage), "rank": int(stage), "microbatch": microbatch,
        "kind": kind, "label": label,
        "start_units": float(start), "end_units": float(end),
        "duration_units": float(end - start),
        "unit": "simulated_cost_unit", "label_kind": "simulated",
        **extra,
    }


# ------------------------------------------------------------------ data parallel
DATA_ALLOWED = {"batch", "seq_len", "vocab", "hidden", "seed", "ranks"}
DATA_DEFAULTS = {"batch": 5, "seq_len": 6, "vocab": 24, "hidden": 12, "seed": 57}


def _validate_data_config(body: Mapping[str, Any]) -> dict[str, Any]:
    b = _as_dict(body)
    _check_keys(b, sorted(DATA_ALLOWED))
    ranks = _int_field(b, "ranks", RANKS, 1, 8)
    if ranks != RANKS:
        raise _perr("unsupported_partition", "data parallel teaching mode uses exactly two virtual ranks",
                    reason="unsupported_partition", ranks=ranks, supported_ranks=RANKS)
    batch = _int_field(b, "batch", DATA_DEFAULTS["batch"], MIN_DATA_BATCH, MAX_DATA_BATCH)
    seq_len = _int_field(b, "seq_len", DATA_DEFAULTS["seq_len"], 1, MAX_SEQ_LEN)
    vocab = _int_field(b, "vocab", DATA_DEFAULTS["vocab"], MIN_VOCAB, MAX_VOCAB)
    hidden = _int_field(b, "hidden", DATA_DEFAULTS["hidden"], MIN_HIDDEN, MAX_HIDDEN)
    seed = _int_field(b, "seed", DATA_DEFAULTS["seed"], 0, MAX_SEED)
    return {"batch": batch, "seq_len": seq_len, "vocab": vocab, "hidden": hidden,
            "seed": seed, "ranks": ranks}


def _tiny_lm_logits(params: Mapping[str, torch.Tensor], ids: torch.Tensor) -> torch.Tensor:
    h = F.embedding(ids, params["embed"])
    return h @ params["proj"] + params["bias"]


def _tiny_lm_grads(params: Mapping[str, torch.Tensor], ids: torch.Tensor,
                   targets: torch.Tensor, mask: torch.Tensor, *,
                   reduce: str = "sum") -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    p = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    logits = _tiny_lm_logits(p, ids)
    B, T, V = logits.shape
    ce = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T),
                         reduction="none").reshape(B, T)
    masked = ce * mask.to(ce.dtype)
    if reduce == "sum":
        loss = masked.sum()
        valid = int(mask.sum().item())
        if valid > 0:
            loss.backward()
            grads = {k: (p[k].grad.detach().clone() if p[k].grad is not None
                         else torch.zeros_like(p[k])) for k in p}
        else:
            grads = {k: torch.zeros_like(p[k]) for k in p}
        return grads, logits.detach(), masked.detach()
    valid = int(mask.sum().item())
    loss = masked.sum() / max(1, valid)
    loss.backward()
    grads = {k: p[k].grad.detach().clone() for k in p}
    return grads, logits.detach(), masked.detach()


def data_parallel_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _validate_data_config(config)
    B, T, V, H, seed = cfg["batch"], cfg["seq_len"], cfg["vocab"], cfg["hidden"], cfg["seed"]
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    params = {
        "embed": torch.randn(V, H, generator=g, dtype=torch.float32) * 0.35,
        "proj": torch.randn(H, V, generator=g, dtype=torch.float32) * 0.35,
        "bias": torch.randn(V, generator=g, dtype=torch.float32) * 0.05,
    }
    input_ids = torch.randint(0, V, (B, T), generator=g, dtype=torch.long)
    targets = torch.randint(0, V, (B, T), generator=g, dtype=torch.long)
    # Uneven per-row valid lengths, so ranks own different valid-token counts.
    lengths = []
    for row in range(B):
        if row == 0:
            L = T
        else:
            L = 1 + ((seed + row * 3 + T) % T)
        lengths.append(max(1, min(T, int(L))))
    if len(set(lengths)) == 1 and B > 1:
        lengths[-1] = max(1, lengths[-1] - 1)
    valid_mask = torch.zeros(B, T, dtype=torch.float32)
    for row, L in enumerate(lengths):
        valid_mask[row, :L] = 1.0
    # valid rows also have an interior masked token to exercise token weighting
    if T >= 4 and B >= 2:
        valid_mask[1, T // 2] = 0.0
    total_valid = int(valid_mask.sum().item())
    if total_valid <= 0:
        raise _perr("invalid_request", "at least one valid target token is required",
                    reason="empty_batch", field="batch")

    # Single-rank reference: weighted mean over all valid tokens.
    ref_grads, ref_logits, ref_ce = _tiny_lm_grads(
        params, input_ids, targets, valid_mask, reduce="mean")
    ref_loss = float((ref_ce * valid_mask).sum().item() / total_valid)

    # Uneven contiguous row shards across two virtual ranks.
    first = (B + 1) // 2
    bounds = [(0, first), (first, B)]
    rank_info: list[dict[str, Any]] = []
    rank_logits: list[torch.Tensor] = []
    rank_sum_grads: list[dict[str, torch.Tensor]] = []
    rank_weights: list[int] = []
    rank_means: list[dict[str, torch.Tensor]] = []
    for r, (lo, hi) in enumerate(bounds):
        ids_r = input_ids[lo:hi].detach().clone()
        tgt_r = targets[lo:hi].detach().clone()
        mask_r = valid_mask[lo:hi].detach().clone()
        gsum, logits_r, ce_r = _tiny_lm_grads(params, ids_r, tgt_r, mask_r, reduce="sum")
        w_r = int(mask_r.sum().item())
        if w_r <= 0:
            raise _perr("unsupported_partition",
                        "every rank shard must contain at least one valid target token for weighted data parallel",
                        reason="unsupported_partition", rank=r, rows=[lo, hi],
                        valid_tokens=w_r, total_valid_tokens=total_valid)
        gmean = {k: v / float(w_r) for k, v in gsum.items()}
        rank_logits.append(logits_r)
        rank_sum_grads.append(gsum)
        rank_weights.append(w_r)
        rank_means.append(gmean)
        rank_info.append({
            "rank": r,
            "row_range": [lo, hi],
            "batch_rows": hi - lo,
            "input_shape": _shape(ids_r),
            "target_shape": _shape(tgt_r),
            "valid_tokens": w_r,
            "valid_weight_fraction": w_r / total_valid,
            "local_ce_sum": float((ce_r * mask_r).sum().item()),
            "local_loss_mean": float((ce_r * mask_r).sum().item() / w_r),
            "logits_shape": _shape(logits_r),
            "parameter_shapes": {k: _shape(v) for k, v in params.items()},
            "kind": "measured",
        })

    gathered_logits = torch.cat(rank_logits, dim=0)
    output_parity = _parity(gathered_logits, ref_logits)
    # All-reduce: sum local gradient sums and valid counts, then divide once.
    summed_grads = {k: rank_sum_grads[0][k] + rank_sum_grads[1][k] for k in params}
    total_weight_ar = rank_weights[0] + rank_weights[1]
    dp_grads = {k: v / float(total_weight_ar) for k, v in summed_grads.items()}
    grad_parity = _param_parity(dp_grads, ref_grads)
    naive_grads = {k: 0.5 * (rank_means[0][k] + rank_means[1][k]) for k in params}
    naive_parity = _param_parity(naive_grads, ref_grads)
    weight_ar_ok = bool(total_weight_ar == total_valid)

    param_bytes = sum(_tbytes(v) for v in params.values())
    grad_bytes = param_bytes
    input_bytes = int(input_ids.numel() * input_ids.element_size())
    target_bytes = int(targets.numel() * targets.element_size())
    logits_bytes_full = B * T * V * 4
    bottleneck_bytes = B * T * H * 4
    collectives = [
        _allreduce_collective("all_reduce gradient sums (embed, proj, bias)", [sum(v.numel() for v in params.values())],
                              sum(v.numel() for v in params.values()), "float32", grad_bytes),
        _allreduce_collective("all_reduce valid-token counts", [2], 2, "int64", 16),
    ]
    comm_payload = sum(c["payload_bytes"] for c in collectives)
    comm_ring = sum(c["ring_bytes"] for c in collectives)

    max_work = max(ri["batch_rows"] * T for ri in rank_info)
    reduce_units = 1
    timelines = []
    for r, ri in enumerate(rank_info):
        work = ri["batch_rows"] * T
        timelines.append({
            "rank": r,
            "kind": "simulated",
            "events": [
                _timeline_event(r, None, "compute", 0.0, float(work), "local forward + backward"),
                _timeline_event(r, None, "wait", float(work), float(max_work), "wait at all-reduce barrier"),
                _timeline_event(r, None, "all_reduce", float(max_work), float(max_work + reduce_units),
                                "sum gradient sums + weights"),
            ],
            "busy_units": float(work), "wait_units": float(max_work - work),
            "total_units": float(max_work + reduce_units),
        })
    wall_ms = (time.perf_counter() - t0) * 1000.0

    storage = {
        "kind": "measured tensor bytes + logical placement",
        "parameters": {
            "placement": "replicated",
            "per_rank_bytes": param_bytes,
            "total_bytes": param_bytes * RANKS,
            "per_rank": [{"rank": r, "bytes": param_bytes} for r in range(RANKS)],
            "shapes": {k: _shape(v) for k, v in params.items()},
            "note": "both virtual ranks keep a full copy of embed/proj/bias",
        },
        "input_batch": {
            "placement": "partitioned",
            "total_bytes": input_bytes + target_bytes,
            "per_rank_bytes": [int((bounds[r][1] - bounds[r][0]) * T * 8) for r in range(RANKS)],
            "shard_rows": [bounds[r][1] - bounds[r][0] for r in range(RANKS)],
            "shard_shapes": [[bounds[r][1] - bounds[r][0], T] for r in range(RANKS)],
        },
        "activations_and_logits": {
            "placement": "partitioned",
            "per_rank_bytes": [int((bounds[r][1] - bounds[r][0]) * T * H * 4) for r in range(RANKS)],
            "total_bytes": bottleneck_bytes,
            "gathered_logits_bytes": logits_bytes_full,
            "note": "logits are partitioned per rank until gathered in row order",
        },
        "gradients": {
            "placement": "replicated (local full-shape gradients; all-reduced sum)",
            "per_rank_bytes": grad_bytes,
            "total_bytes": grad_bytes * RANKS,
        },
        "optimizer_state": {
            "placement": "estimated replicated",
            "per_rank_bytes": 2 * param_bytes,
            "total_bytes": 2 * param_bytes * RANKS,
            "kind": "estimated",
            "formula": "2 moments × parameter elements × 4 bytes on each virtual rank",
        },
    }

    return {
        "mode": "data",
        "schema": PARALLEL_SCHEMA,
        "version": PARALLEL_VERSION,
        "ranks": RANKS,
        "config": cfg,
        "shape": {"batch": B, "seq_len": T, "vocab": V, "hidden": H},
        "valid_tokens_total": total_valid,
        "lengths": lengths,
        "reference": {
            "loss_mean": ref_loss,
            "logits_shape": _shape(ref_logits),
            "parameter_shapes": {k: _shape(v) for k, v in params.items()},
            "kind": "authoritative",
        },
        "ranks_detail": rank_info,
        "gathered_outputs": {
            "shape": _shape(gathered_logits),
            "parity_vs_reference": output_parity,
            "preview": _tlist(gathered_logits),
        },
        "gradients": {
            "weighted_all_reduce": {
                "summed_valid_tokens": total_weight_ar,
                "matches_total_valid_tokens": weight_ar_ok,
                "parity_vs_reference": grad_parity,
                "kind": "authoritative",
            },
            "naive_equal_rank_average": {
                "parity_vs_reference": naive_parity,
                "formula": "0.5 * (rank0_mean_gradient + rank1_mean_gradient); wrong when valid counts differ",
                "kind": "derived",
            },
        },
        "parity": {
            "outputs_allclose": bool(output_parity["allclose"]),
            "gradients_allclose": bool(grad_parity["allclose"]),
            "verified": bool(output_parity["allclose"] and grad_parity["allclose"] and weight_ar_ok),
            "kind": "measured",
        },
        "collectives": collectives,
        "communication": {
            "collectives": collectives,
            "payload_bytes_total": comm_payload,
            "ring_bytes_total": comm_ring,
            "kind": "derived",
            "note": "virtual ranks share one CPU; bytes are derived from reduced tensor shapes",
        },
        "storage": storage,
        "timeline": {
            "kind": "simulated",
            "labels": PARALLEL_LABELS["simulated"],
            "cost_model": "1 simulated cost unit per local row-token position; all-reduce adds 1 simulated sync unit",
            "ranks": timelines,
            "makespan_units": float(max_work + reduce_units),
            "straggler_wait_units": float(max_work - min(ri["batch_rows"] * T for ri in rank_info)),
        },
        "measured": {"wall_ms": wall_ms, "kind": "measured",
                     "note": "single real CPU run including Python orchestration; not a benchmark"},
        "labels": copy.deepcopy(PARALLEL_LABELS),
        "formulas": {k: PARALLEL_FORMULAS[k] for k in ("data_parallel", "collective_bytes")},
        "computed_at": time.time(),
    }


# ---------------------------------------------------------------- tensor parallel
TENSOR_ALLOWED = {"batch", "seq_len", "hidden", "ff", "seed", "ranks"}
TENSOR_DEFAULTS = {"batch": 2, "seq_len": 4, "hidden": 16, "ff": 32, "seed": 57}


def _validate_tensor_config(body: Mapping[str, Any]) -> dict[str, Any]:
    b = _as_dict(body)
    _check_keys(b, sorted(TENSOR_ALLOWED))
    ranks = _int_field(b, "ranks", RANKS, 1, 8)
    if ranks != RANKS:
        raise _perr("unsupported_partition", "tensor parallel teaching mode supports exactly two virtual ranks",
                    reason="unsupported_partition", ranks=ranks, supported_ranks=RANKS)
    batch = _int_field(b, "batch", TENSOR_DEFAULTS["batch"], 1, 4)
    seq_len = _int_field(b, "seq_len", TENSOR_DEFAULTS["seq_len"], 1, MAX_SEQ_LEN)
    hidden = _int_field(b, "hidden", TENSOR_DEFAULTS["hidden"], MIN_HIDDEN, MAX_HIDDEN)
    ff = _int_field(b, "ff", TENSOR_DEFAULTS["ff"], MIN_FF, MAX_FF)
    if ff % ranks != 0:
        raise _perr("unsupported_partition",
                    f"ff={ff} cannot be evenly partitioned across {ranks} tensor-parallel ranks",
                    reason="unsupported_partition", field="ff", ff=ff, ranks=ranks,
                    shard_size=ff // ranks, hint="choose ff divisible by 2")
    shard = ff // ranks
    if shard < 1:
        raise _perr("unsupported_partition", "every tensor-parallel shard must be non-empty",
                    reason="unsupported_partition", field="ff", ff=ff, ranks=ranks, shard_size=shard)
    seed = _int_field(b, "seed", TENSOR_DEFAULTS["seed"], 0, MAX_SEED)
    return {"batch": batch, "seq_len": seq_len, "hidden": hidden, "ff": ff,
            "seed": seed, "ranks": ranks, "shard": shard}


def tensor_parallel_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _validate_tensor_config(config)
    B, T, D, FF, seed, R, S = (cfg["batch"], cfg["seq_len"], cfg["hidden"], cfg["ff"],
                               cfg["seed"], cfg["ranks"], cfg["shard"])
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, T, D, generator=g, dtype=torch.float32)
    W_up = torch.randn(D, FF, generator=g, dtype=torch.float32) * 0.25
    b_up = torch.randn(FF, generator=g, dtype=torch.float32) * 0.05
    W_down = torch.randn(FF, D, generator=g, dtype=torch.float32) * 0.25
    b_down = torch.randn(D, generator=g, dtype=torch.float32) * 0.05

    ref_h = F.gelu(X @ W_up + b_up)
    ref_out = ref_h @ W_down + b_down

    shard_info = []
    partials = []
    hs = []
    for r in range(R):
        lo, hi = r * S, (r + 1) * S
        W_up_r = W_up[:, lo:hi].detach().clone()
        b_up_r = b_up[lo:hi].detach().clone()
        W_down_r = W_down[lo:hi, :].detach().clone()
        h_r = F.gelu(X @ W_up_r + b_up_r)
        partial_r = h_r @ W_down_r
        hs.append(h_r)
        partials.append(partial_r)
        shard_info.append({
            "rank": r,
            "feature_range": [lo, hi],
            "shard_size": hi - lo,
            "weight_shapes": {
                "W_up_shard": _shape(W_up_r), "b_up_shard": _shape(b_up_r),
                "W_down_shard": _shape(W_down_r), "b_down_replica": _shape(b_down),
            },
            "activation_h_shape": _shape(h_r),
            "partial_output_shape": _shape(partial_r),
            "parameter_bytes": int(_tbytes(W_up_r) + _tbytes(b_up_r) + _tbytes(W_down_r) + _tbytes(b_down)),
            "partitioned_parameter_bytes": int(_tbytes(W_up_r) + _tbytes(b_up_r) + _tbytes(W_down_r)),
            "kind": "measured",
        })
    gathered_h = torch.cat(hs, dim=-1)
    reduced_partial = partials[0] + partials[1]
    tp_out = reduced_partial + b_down
    output_parity = _parity(tp_out, ref_out)
    h_parity = _parity(gathered_h, ref_h)

    full_param_bytes = int(_tbytes(W_up) + _tbytes(b_up) + _tbytes(W_down) + _tbytes(b_down))
    partitioned_param_bytes = int(_tbytes(W_up) + _tbytes(b_up) + _tbytes(W_down))
    replicated_bias_bytes = int(_tbytes(b_down) * R)
    out_bytes = _tbytes(ref_out)
    partial_bytes = _tbytes(partials[0])
    activation_shard_bytes = _tbytes(hs[0])
    collective = _allreduce_collective("all_reduce partial outputs (sum)", _shape(reduced_partial),
                                       int(reduced_partial.numel()), "float32", partial_bytes)
    collectives = [collective]
    comm_payload = collective["payload_bytes"]
    comm_ring = collective["ring_bytes"]

    work_per_rank = int(B * T * D * S)
    reduce_units = 1
    timelines = []
    for r in range(R):
        timelines.append({
            "rank": r, "kind": "simulated",
            "events": [
                _timeline_event(r, None, "compute", 0.0, float(work_per_rank),
                                "column-parallel up projection + GELU + row-parallel down projection"),
                _timeline_event(r, None, "wait", float(work_per_rank), float(work_per_rank),
                                "no straggler: equal feature shard"),
                _timeline_event(r, None, "all_reduce", float(work_per_rank),
                                float(work_per_rank + reduce_units), "sum partial outputs"),
            ],
            "busy_units": float(work_per_rank), "wait_units": 0.0,
            "total_units": float(work_per_rank + reduce_units),
        })
    wall_ms = (time.perf_counter() - t0) * 1000.0

    storage = {
        "kind": "measured tensor bytes + logical placement",
        "parameters": {
            "placement": "partitioned (W_up/b_up/W_down) + replicated bias",
            "per_rank_bytes": [si["parameter_bytes"] for si in shard_info],
            "partitioned_total_bytes": partitioned_param_bytes,
            "replicated_bias_total_bytes": replicated_bias_bytes,
            "total_bytes": partitioned_param_bytes + replicated_bias_bytes,
            "full_single_copy_bytes": full_param_bytes,
            "saved_vs_data_parallel_replicas_bytes": max(0, full_param_bytes * R - (partitioned_param_bytes + replicated_bias_bytes)),
            "note": "each rank owns half of the up columns and down rows; b_down is replicated and added once after all-reduce",
        },
        "activations": {
            "placement": "partitioned intermediates, replicated output after all-reduce",
            "input_replicated_bytes_per_rank": _tbytes(X),
            "intermediate_h_bytes_per_rank": activation_shard_bytes,
            "partial_output_bytes_per_rank": partial_bytes,
            "reduced_output_bytes_per_rank": out_bytes,
            "total_reduced_output_bytes": out_bytes * R,
            "note": "X is replicated; h_r is partitioned by feature shard; reduced outputs are replicated on both virtual ranks",
        },
        "gradients_estimate": {
            "placement": "partitioned like weights",
            "total_bytes": partitioned_param_bytes,
            "kind": "estimated",
        },
        "optimizer_state_estimate": {
            "placement": "estimated partitioned like weights",
            "total_bytes": 2 * partitioned_param_bytes,
            "kind": "estimated",
            "formula": "2 moments × partitioned parameter elements × 4 bytes",
        },
    }

    return {
        "mode": "tensor",
        "schema": PARALLEL_SCHEMA,
        "version": PARALLEL_VERSION,
        "ranks": R,
        "config": cfg,
        "shape": {"batch": B, "seq_len": T, "hidden": D, "ff": FF, "shard_ff": S},
        "reference": {
            "h_shape": _shape(ref_h), "output_shape": _shape(ref_out),
            "parameter_bytes": full_param_bytes, "kind": "authoritative",
        },
        "ranks_detail": shard_info,
        "output": {
            "shape": _shape(tp_out),
            "parity_vs_reference": output_parity,
            "preview": _tlist(tp_out),
        },
        "intermediate": {
            "gathered_h_shape": _shape(gathered_h),
            "parity_vs_reference": h_parity,
        },
        "parity": {
            "output_allclose": bool(output_parity["allclose"]),
            "intermediate_allclose": bool(h_parity["allclose"]),
            "verified": bool(output_parity["allclose"] and h_parity["allclose"]),
            "kind": "measured",
        },
        "collectives": collectives,
        "communication": {
            "collectives": collectives, "payload_bytes_total": comm_payload,
            "ring_bytes_total": comm_ring, "kind": "derived",
            "formula": "one all-reduce sum of [batch, seq_len, hidden] partial outputs",
        },
        "storage": storage,
        "timeline": {
            "kind": "simulated",
            "cost_model": "1 simulated unit per (batch × seq_len × hidden × shard) multiply-add element; all-reduce adds 1 simulated sync unit",
            "ranks": timelines, "makespan_units": float(work_per_rank + reduce_units),
            "straggler_wait_units": 0.0,
            "labels": PARALLEL_LABELS["simulated"],
        },
        "measured": {"wall_ms": wall_ms, "kind": "measured",
                     "note": "single real CPU run including Python orchestration; not a benchmark"},
        "labels": copy.deepcopy(PARALLEL_LABELS),
        "formulas": {k: PARALLEL_FORMULAS[k] for k in ("tensor_parallel", "collective_bytes")},
        "computed_at": time.time(),
    }


# --------------------------------------------------------------- pipeline parallel
PIPE_ALLOWED = {"layers", "microbatches", "microbatch_size", "seq_len", "hidden",
                "transfer_units", "stage_layers", "seed", "ranks"}
PIPE_DEFAULTS = {"layers": 5, "microbatches": 4, "microbatch_size": 2, "seq_len": 4,
                 "hidden": 16, "transfer_units": 1, "stage_layers": None, "seed": 57}


def _validate_pipeline_config(body: Mapping[str, Any]) -> dict[str, Any]:
    b = _as_dict(body)
    _check_keys(b, sorted(PIPE_ALLOWED))
    ranks = _int_field(b, "ranks", RANKS, 1, 8)
    if ranks != RANKS:
        raise _perr("unsupported_partition", "pipeline teaching mode supports exactly two virtual stages/ranks",
                    reason="unsupported_partition", ranks=ranks, supported_ranks=RANKS)
    layers = _int_field(b, "layers", PIPE_DEFAULTS["layers"], 2, MAX_LAYERS)
    if layers < ranks:
        raise _perr("unsupported_partition", "each pipeline stage must own at least one layer",
                    reason="unsupported_partition", layers=layers, ranks=ranks)
    raw_split = b.get("stage_layers")
    if raw_split is None:
        split = [layers - layers // 2, layers // 2]
    else:
        if not isinstance(raw_split, (list, tuple)) or len(raw_split) != ranks:
            raise _perr("unsupported_partition",
                        f"stage_layers must be a list of {ranks} positive integers summing to layers",
                        reason="unsupported_partition", field="stage_layers",
                        stage_layers=raw_split, ranks=ranks)
        split = []
        for i, v in enumerate(raw_split):
            if isinstance(v, bool) or not isinstance(v, int):
                raise _perr("invalid_request", f"stage_layers[{i}] must be an integer",
                            reason="invalid_field", field=f"stage_layers[{i}]")
            if v < 1:
                raise _perr("unsupported_partition", "each pipeline stage must own at least one layer",
                            reason="unsupported_partition", stage_layers=list(raw_split),
                            stage_index=i, layers_assigned=v)
            split.append(int(v))
        if sum(split) != layers:
            raise _perr("unsupported_partition",
                        f"stage_layers sums to {sum(split)} but layers is {layers}",
                        reason="unsupported_partition", field="stage_layers",
                        stage_layers=split, layers=layers)
        if any(v < 1 for v in split) or len(split) != ranks:
            raise _perr("unsupported_partition", "every stage must own at least one layer",
                        reason="unsupported_partition", stage_layers=split, ranks=ranks)
    microbatches = _int_field(b, "microbatches", PIPE_DEFAULTS["microbatches"], 1, MAX_MICROBATCHES)
    mb_size = _int_field(b, "microbatch_size", PIPE_DEFAULTS["microbatch_size"], 1, MAX_MICROBATCH_SIZE)
    seq_len = _int_field(b, "seq_len", PIPE_DEFAULTS["seq_len"], 1, MAX_SEQ_LEN)
    hidden = _int_field(b, "hidden", PIPE_DEFAULTS["hidden"], MIN_HIDDEN, MAX_HIDDEN)
    transfer = _int_field(b, "transfer_units", PIPE_DEFAULTS["transfer_units"], 0, MAX_TRANSFER_UNITS)
    seed = _int_field(b, "seed", PIPE_DEFAULTS["seed"], 0, MAX_SEED)
    return {"layers": layers, "microbatches": microbatches, "microbatch_size": mb_size,
            "seq_len": seq_len, "hidden": hidden, "transfer_units": transfer,
            "stage_layers": split, "seed": seed, "ranks": ranks}


def _pipe_layer(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x + F.gelu(x @ W + b)


def pipeline_parallel_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _validate_pipeline_config(config)
    L, M, mb, T, D, transfer, split, seed = (
        cfg["layers"], cfg["microbatches"], cfg["microbatch_size"], cfg["seq_len"],
        cfg["hidden"], cfg["transfer_units"], cfg["stage_layers"], cfg["seed"])
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    W = [torch.randn(D, D, generator=g, dtype=torch.float32) * 0.3 for _ in range(L)]
    b = [torch.randn(D, generator=g, dtype=torch.float32) * 0.05 for _ in range(L)]
    xs = [torch.randn(mb, T, D, generator=g, dtype=torch.float32) for _ in range(M)]
    stage_ranges = [(0, split[0]), (split[0], L)]
    stage_layers = [list(range(a, c)) for a, c in stage_ranges]

    # Single-stage reference over all microbatches and layers in order.
    refs = []
    for x in xs:
        h = x
        for li in range(L):
            h = _pipe_layer(h, W[li], b[li])
        refs.append(h.detach())
    ref_all = torch.stack(refs, dim=0)

    # Real layer computation in stage order per microbatch, recording boundary activations.
    pipe_outputs: list[torch.Tensor] = []
    stage0_outputs: list[torch.Tensor] = []
    boundary_bytes = 0
    for m in range(M):
        h = xs[m].detach().clone()
        for li in stage_layers[0]:
            h = _pipe_layer(h, W[li], b[li])
        stage0_outputs.append(h.detach().clone())
        boundary_bytes += _tbytes(h)
        for li in stage_layers[1]:
            h = _pipe_layer(h, W[li], b[li])
        pipe_outputs.append(h.detach().clone())
    gathered = torch.stack(pipe_outputs, dim=0)
    output_parity = _parity(gathered, ref_all)

    # Deterministic discrete-event simulated pipeline schedule (single cost unit per layer).
    s0, s1 = split
    timeline: list[dict[str, Any]] = []
    mb_schedule: list[dict[str, Any]] = []
    stage1_free = 0.0
    intervals = []
    for m in range(M):
        st0 = float(m * s0)
        en0 = float(st0 + s0)
        timeline.append(_timeline_event(0, m, "compute", st0, en0,
                                        f"stage 0 layers {stage_layers[0][0]}..{stage_layers[0][-1]}"))
        send_end = en0 + transfer
        if transfer > 0:
            timeline.append(_timeline_event(0, m, "send", en0, send_end,
                                            "send activation stage 0 → stage 1"))
        st1 = max(stage1_free, send_end)
        en1 = st1 + s1
        if st1 > send_end:
            timeline.append(_timeline_event(1, m, "bubble", send_end, st1,
                                            "stage 1 waits for activation / previous microbatch"))
        timeline.append(_timeline_event(1, m, "compute", st1, en1,
                                        f"stage 1 layers {stage_layers[1][0]}..{stage_layers[1][-1]}"))
        stage1_free = en1
        intervals.append((en0, st1))
        mb_schedule.append({
            "microbatch": m,
            "stage0_start": st0, "stage0_end": en0,
            "transfer_start": en0, "transfer_end": send_end,
            "stage1_start": st1, "stage1_end": en1,
            "wait_units_stage1": max(0.0, st1 - send_end),
            "activation_shape": _shape(xs[m]),
            "activation_bytes": _tbytes(xs[m]),
            "kind": "simulated",
        })
    makespan = max(e["end_units"] for e in timeline)
    busy_units = M * L
    total_stage_time = makespan * RANKS
    bubble_units = max(0.0, total_stage_time - busy_units)
    utilization = busy_units / total_stage_time if total_stage_time > 0 else 0.0
    stage_stats = []
    for r in range(RANKS):
        busy = M * split[r]
        events_r = [e for e in timeline if e["stage"] == r]
        stage_stats.append({
            "rank": r, "layers": stage_layers[r], "layer_count": split[r],
            "busy_units": float(busy),
            "bubble_units": float(max(0.0, makespan - busy)),
            "total_units": float(makespan),
            "utilization": (busy / makespan) if makespan > 0 else 0.0,
            "kind": "simulated",
            "events": events_r,
        })
    # Max queue depth of stage-0 outputs waiting for stage 1 (derived from intervals).
    max_queue = 0
    sample_times = sorted({x for iv in intervals for x in iv})
    for tt in sample_times:
        depth = sum(1 for a, c in intervals if a <= tt < c)
        max_queue = max(max_queue, depth)

    layer_param_bytes = [_tbytes(W[li]) + _tbytes(b[li]) for li in range(L)]
    stage_param_bytes = [sum(layer_param_bytes[li] for li in stage_layers[r]) for r in range(RANKS)]
    full_param_bytes = sum(layer_param_bytes)

    transfer_collectives = []
    for m in range(M):
        transfer_collectives.append({
            "name": f"send/recv microbatch {m} stage 0 → stage 1",
            "kind": "point_to_point", "op": "send_recv", "ranks": [0, 1],
            "shape": _shape(xs[m]), "numel": int(xs[m].numel()), "dtype": "float32",
            "payload_bytes": _tbytes(xs[m]), "ring_bytes": int(_tbytes(xs[m])),
            "algorithm": "simulated stage hand-off inside one CPU process; bytes derived from tensor shape",
            "kind_label": "derived",
        })
    comm_total = sum(c["payload_bytes"] for c in transfer_collectives)

    storage = {
        "kind": "measured tensor bytes + logical placement",
        "parameters": {
            "placement": "partitioned by layer across stages",
            "per_stage_layers": stage_layers,
            "per_stage_bytes": stage_param_bytes,
            "total_bytes": full_param_bytes,
            "full_single_copy_bytes": full_param_bytes,
            "layer_shapes": [{"layer": li, "W": _shape(W[li]), "b": _shape(b[li]),
                              "bytes": layer_param_bytes[li]} for li in range(L)],
            "note": "each stage stores only its own layers; compared with data-parallel replicas this stores one copy",
        },
        "activations": {
            "placement": "partitioned microbatches with stage-boundary activations",
            "microbatch_shape": [mb, T, D],
            "microbatch_bytes": _tbytes(xs[0]),
            "boundary_bytes_per_microbatch": _tbytes(stage0_outputs[0]),
            "boundary_bytes_total": boundary_bytes,
            "max_stage0_to_stage1_queue_depth": int(max_queue),
            "in_flight_boundary_bytes_peak_estimate": int(max_queue * _tbytes(stage0_outputs[0])),
            "kind": "measured/derived",
        },
        "optimizer_state_estimate": {
            "placement": "estimated partitioned by stage layers",
            "per_stage_bytes": [2 * sb for sb in stage_param_bytes],
            "total_bytes": 2 * full_param_bytes,
            "kind": "estimated",
            "formula": "2 moments × layer parameters × 4 bytes",
        },
    }

    wall_ms = (time.perf_counter() - t0) * 1000.0
    timeline_sorted = sorted(timeline, key=lambda e: (e["start_units"], e["stage"], e["microbatch"] if e["microbatch"] is not None else -1))
    execution_order = [
        {"order_index": i, "stage": e["stage"], "microbatch": e["microbatch"],
         "kind": e["kind"], "start_units": e["start_units"], "end_units": e["end_units"],
         "label_kind": "simulated"}
        for i, e in enumerate(timeline_sorted)
    ]

    return {
        "mode": "pipeline",
        "schema": PARALLEL_SCHEMA,
        "version": PARALLEL_VERSION,
        "ranks": RANKS,
        "config": cfg,
        "shape": {"layers": L, "microbatches": M, "microbatch_size": mb,
                  "seq_len": T, "hidden": D},
        "stage_layers": split,
        "stages": [{"rank": r, "layer_indices": stage_layers[r], "layer_count": split[r],
                    "layer_start": stage_ranges[r][0], "layer_end": stage_ranges[r][1]} for r in range(RANKS)],
        "reference": {
            "output_shape": _shape(ref_all), "parameter_bytes": full_param_bytes,
            "layer_order": list(range(L)), "kind": "authoritative",
        },
        "output": {
            "shape": _shape(gathered),
            "parity_vs_reference": output_parity,
            "preview": _tlist(gathered),
        },
        "parity": {
            "output_allclose": bool(output_parity["allclose"]),
            "verified": bool(output_parity["allclose"]),
            "kind": "measured",
        },
        "collectives": transfer_collectives,
        "communication": {
            "collectives": transfer_collectives,
            "payload_bytes_total": int(comm_total),
            "ring_bytes_total": int(comm_total),
            "boundary_transfer_bytes": int(boundary_bytes),
            "kind": "derived",
        },
        "storage": storage,
        "schedule": {
            "kind": "simulated",
            "unit": "simulated_cost_unit",
            "cost_model": "1 simulated unit per layer per microbatch + transfer_units per stage hand-off; discrete event with one worker per stage",
            "transfer_units": transfer,
            "makespan_units": float(makespan),
            "busy_units": float(busy_units),
            "bubble_units": float(bubble_units),
            "total_stage_time_units": float(total_stage_time),
            "utilization": float(utilization),
            "bubble_fraction": float(1.0 - utilization) if total_stage_time > 0 else 0.0,
            "microbatches": mb_schedule,
            "stages": stage_stats,
            "execution_order": execution_order,
            "timeline": timeline_sorted,
            "note": "simulated virtual-rank schedule; the real tensors were computed sequentially on one CPU",
        },
        "measured": {"wall_ms": wall_ms, "kind": "measured",
                     "note": "single real CPU run including Python orchestration; not a benchmark"},
        "labels": copy.deepcopy(PARALLEL_LABELS),
        "formulas": {k: PARALLEL_FORMULAS[k] for k in
                     ("pipeline_parallel", "pipeline_bubbles", "collective_bytes")},
        "computed_at": time.time(),
    }


def run_distributed(mode: str, config: Mapping[str, Any]) -> dict[str, Any]:
    mode_name = str(mode or "").strip().lower()
    if mode_name == "data":
        return data_parallel_experiment(config)
    if mode_name == "tensor":
        return tensor_parallel_experiment(config)
    if mode_name == "pipeline":
        return pipeline_parallel_experiment(config)
    raise _perr("invalid_request", "mode must be one of data, tensor, pipeline",
                reason="invalid_field", field="mode", mode=mode_name,
                allowed=["data", "tensor", "pipeline"])


# ------------------------------------------------------------ continuous batching
class TinyCausalLM:
    """Small deterministic synthetic causal LM with per-request KV cache support."""

    def __init__(self, seed: int = CB_DEFAULT_SEED):
        self.seed = int(seed)
        g = torch.Generator().manual_seed(self.seed)
        d, ff, vocab = CB_DIM, CB_DIM * 4, CB_VOCAB
        self.embed = torch.randn(vocab, d, generator=g, dtype=torch.float32) * 0.4
        self.pos = torch.randn(CB_CONTEXT, d, generator=g, dtype=torch.float32) * 0.2
        self.Wq = torch.randn(d, d, generator=g, dtype=torch.float32) * 0.25
        self.Wk = torch.randn(d, d, generator=g, dtype=torch.float32) * 0.25
        self.Wv = torch.randn(d, d, generator=g, dtype=torch.float32) * 0.25
        self.Wo = torch.randn(d, d, generator=g, dtype=torch.float32) * 0.25
        self.ln_g = torch.ones(d, dtype=torch.float32)
        self.ln_b = torch.zeros(d, dtype=torch.float32)
        self.W1 = torch.randn(d, ff, generator=g, dtype=torch.float32) * 0.25
        self.b1 = torch.randn(ff, generator=g, dtype=torch.float32) * 0.05
        self.W2 = torch.randn(ff, d, generator=g, dtype=torch.float32) * 0.25
        self.b2 = torch.randn(d, generator=g, dtype=torch.float32) * 0.05
        self.lm_head = torch.randn(d, vocab, generator=g, dtype=torch.float32) * 0.3
        self.lm_bias = torch.randn(vocab, generator=g, dtype=torch.float32) * 0.05

    def empty_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.empty(CB_HEADS, 0, CB_HEAD_DIM, dtype=torch.float32),
                torch.empty(CB_HEADS, 0, CB_HEAD_DIM, dtype=torch.float32))

    def forward_ids(self, ids: Sequence[int], positions: Sequence[int],
                    cache_k: torch.Tensor, cache_v: torch.Tensor,
                    *, causal: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_t = torch.tensor(list(ids), dtype=torch.long)
        pos_t = torch.tensor(list(positions), dtype=torch.long)
        x = self.embed[ids_t] + self.pos[pos_t]
        x_norm = F.layer_norm(x, (CB_DIM,), self.ln_g, self.ln_b, eps=1e-5)
        q = (x_norm @ self.Wq).view(-1, CB_HEADS, CB_HEAD_DIM).transpose(0, 1)
        k_new = (x_norm @ self.Wk).view(-1, CB_HEADS, CB_HEAD_DIM).transpose(0, 1)
        v_new = (x_norm @ self.Wv).view(-1, CB_HEADS, CB_HEAD_DIM).transpose(0, 1)
        K = torch.cat([cache_k, k_new], dim=1)
        V = torch.cat([cache_v, v_new], dim=1)
        Tn = len(ids)
        Ktot = K.shape[1]
        scores = torch.matmul(q, K.transpose(-1, -2)) / math.sqrt(CB_HEAD_DIM)
        if causal and Tn > 1:
            qpos = torch.tensor(list(positions), dtype=torch.long).view(Tn, 1)
            kpos = torch.arange(Ktot - Tn, Ktot, dtype=torch.long).view(1, Ktot)
            allowed = kpos <= qpos
            scores = scores.masked_fill(~allowed.unsqueeze(0), -1e9)
        pattern = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(pattern, V)  # [H,T,dh]
        merged = mixed.transpose(0, 1).contiguous().view(Tn, CB_DIM)
        h = x + merged @ self.Wo
        mlp = F.gelu(h @ self.W1 + self.b1) @ self.W2 + self.b2
        out = h + mlp
        logits = out @ self.lm_head + self.lm_bias
        return logits, K, V

    def prefill(self, prompt_tokens: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k0, v0 = self.empty_cache()
        logits, K, V = self.forward_ids(prompt_tokens, list(range(len(prompt_tokens))), k0, v0, causal=True)
        return logits, K, V


def _gen_digest(gen: torch.Generator) -> str:
    st = gen.get_state()
    raw = bytes(int(x) & 0xFF for x in st.tolist())
    return hashlib.sha256(raw).hexdigest()[:16]


class ContinuousBatch:
    """Bounded continuous decode batch with per-request cache tensors and RNG streams."""

    def __init__(self, *, manual_barriers: bool = False, seed: int = CB_DEFAULT_SEED,
                 model_seed: int = CB_DEFAULT_SEED, scheduler_id: str | None = None):
        self.scheduler_id = scheduler_id or ("cb-" + hashlib.sha256(
            f"{time.time_ns()}:{seed}:{model_seed}".encode()).hexdigest()[:12])
        self.manual_barriers = bool(manual_barriers)
        self.seed = int(seed)
        self.model_seed = int(model_seed)
        self.model = TinyCausalLM(self.model_seed)
        self.requests: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self.active_ids: list[str] = []
        self.queued_ids: list[str] = []
        self.timeline: list[dict[str, Any]] = []
        self.step_records: list[dict[str, Any]] = []
        self.current_step = 0
        self.barrier_count = 0
        self.last_barrier: dict[str, Any] | None = None
        self._next_num = 1
        self._cache_peak_total = 0
        self.created_at = time.time()

    # ------------------------------------------------------------- helpers
    def _event(self, kind: str, **details: Any) -> dict[str, Any]:
        ev = {
            "index": len(self.timeline),
            "kind": kind,
            "step": int(self.current_step),
            "at": time.time(),
            **details,
        }
        self.timeline.append(ev)
        if len(self.timeline) > CB_MAX_TIMELINE:
            self.timeline = self.timeline[-CB_MAX_TIMELINE:]
        return ev

    @staticmethod
    def _cache_bytes(req: Mapping[str, Any]) -> int:
        k = req.get("_cache_k")
        v = req.get("_cache_v")
        if k is None or v is None:
            return 0
        return int(k.numel() * k.element_size() + v.numel() * v.element_size())

    def _cache_public(self, req: Mapping[str, Any]) -> dict[str, Any]:
        k = req.get("_cache_k")
        v = req.get("_cache_v")
        bytes_now = self._cache_bytes(req)
        if k is None or v is None:
            return {
                "owner_id": req["id"], "layers": 0, "heads": CB_HEADS,
                "head_dim": CB_HEAD_DIM, "seq_len": 0, "shape": [0],
                "measured_bytes": 0, "peak_measured_bytes": int(req.get("cache_peak_bytes", 0)),
                "live": False, "kind": "measured",
                "note": "cache released (owner no longer holds tensors)",
            }
        return {
            "owner_id": req["id"], "layers": CB_LAYERS, "heads": CB_HEADS,
            "head_dim": CB_HEAD_DIM, "seq_len": int(k.shape[1]),
            "shape": _shape(k), "v_shape": _shape(v),
            "measured_bytes": bytes_now,
            "peak_measured_bytes": int(req.get("cache_peak_bytes", 0)),
            "live": True, "kind": "measured",
            "note": "per-request K/V tensors owned exclusively by this request",
        }

    def _record_cache_peak(self, req: dict[str, Any]) -> None:
        b = self._cache_bytes(req)
        req["cache_peak_bytes"] = max(int(req.get("cache_peak_bytes", 0)), b)
        total = sum(self._cache_bytes(r) for r in self.requests.values() if r["status"] == "active")
        self._cache_peak_total = max(self._cache_peak_total, total)

    def _total_cache_bytes(self) -> int:
        return sum(self._cache_bytes(r) for r in self.requests.values() if r["status"] == "active")

    def _release_cache(self, req: dict[str, Any]) -> int:
        released = self._cache_bytes(req)
        req["_cache_k"] = None
        req["_cache_v"] = None
        req["_logits"] = None
        req["cache_released_bytes"] = int(req.get("cache_released_bytes", 0)) + released
        return released

    def _admit(self, req: dict[str, Any], *, source: str = "auto") -> dict[str, Any]:
        if req["status"] != "queued":
            return {"request_id": req["id"], "admitted": False, "reason": f"status_{req['status']}"}
        if len(self.active_ids) >= CB_MAX_ACTIVE:
            return {"request_id": req["id"], "admitted": False, "reason": "batch_active_capacity"}
        logits, K, V = self.model.prefill(req["prompt_tokens"])
        req["_cache_k"] = K
        req["_cache_v"] = V
        req["_logits"] = logits[-1].detach().clone()
        req["status"] = "active"
        req["admitted_at_step"] = int(self.current_step)
        req["admit_source"] = source
        req["_admit_seq"] = int(req.get("_admit_seq", 0)) + 1
        if req["id"] in self.queued_ids:
            self.queued_ids.remove(req["id"])
        if req["id"] not in self.active_ids:
            self.active_ids.append(req["id"])
        self._record_cache_peak(req)
        ev = self._event("admit", request_id=req["id"], source=source,
                         prompt_tokens=len(req["prompt_tokens"]),
                         cache_bytes=self._cache_bytes(req),
                         active_ids=list(self.active_ids))
        return {"request_id": req["id"], "admitted": True, "source": source,
                "cache_bytes": self._cache_bytes(req), "event_index": ev["index"]}

    def _admit_queued(self, *, source: str) -> list[dict[str, Any]]:
        admitted = []
        for rid in list(self.queued_ids):
            if len(self.active_ids) >= CB_MAX_ACTIVE:
                break
            req = self.requests[rid]
            if req["status"] != "queued":
                if rid in self.queued_ids:
                    self.queued_ids.remove(rid)
                continue
            info = self._admit(req, source=source)
            if info.get("admitted"):
                admitted.append(info)
        return admitted

    # ------------------------------------------------------------- public ops
    def add_request(self, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        allowed = {"prompt_tokens", "prompt_length", "max_new_tokens", "seed", "label",
                   "sample_mode", "temperature", "stop_token"}
        _check_keys(b, sorted(allowed))
        if len(self.requests) >= CB_MAX_REQUESTS:
            raise _perr("batch_capacity", f"batch already holds {len(self.requests)} requests (max {CB_MAX_REQUESTS})",
                        status=409, reason="batch_capacity", max_requests=CB_MAX_REQUESTS)
        seed = _int_field(b, "seed", self.seed, 0, MAX_SEED)
        max_new = _int_field(b, "max_new_tokens", 4, 1, CB_MAX_NEW_TOKENS)
        sample_mode = _str_field(b, "sample_mode", "sample", max_len=16).lower()
        if sample_mode not in ("sample", "greedy"):
            raise _perr("invalid_request", "sample_mode must be sample or greedy",
                        reason="invalid_field", field="sample_mode", allowed=["sample", "greedy"])
        temperature = 1.0
        if b.get("temperature") is not None:
            raw = b["temperature"]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise _perr("invalid_request", "temperature must be a finite number",
                            reason="invalid_field", field="temperature")
            temperature = float(raw)
            if temperature < 0.1 or temperature > 2.0:
                raise _perr("invalid_request", "temperature must be between 0.1 and 2.0",
                            reason="out_of_bounds", field="temperature", value=temperature,
                            min=0.1, max=2.0)
        raw_tokens = b.get("prompt_tokens")
        if raw_tokens is not None:
            if not isinstance(raw_tokens, (list, tuple)) or len(raw_tokens) < 1 \
                    or len(raw_tokens) > CB_MAX_PROMPT_TOKENS:
                raise _perr("invalid_request",
                            f"prompt_tokens must be a list of 1..{CB_MAX_PROMPT_TOKENS} integers",
                            reason="invalid_field", field="prompt_tokens")
            tokens = []
            for i, v in enumerate(raw_tokens):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= CB_VOCAB:
                    raise _perr("invalid_request",
                                f"prompt_tokens[{i}] must be an integer in [0, {CB_VOCAB - 1}]",
                                reason="out_of_bounds", field=f"prompt_tokens[{i}]",
                                value=v if isinstance(v, int) else str(v), min=0, max=CB_VOCAB - 1)
                tokens.append(int(v))
        else:
            plen = _int_field(b, "prompt_length", 4, 1, CB_MAX_PROMPT_TOKENS)
            # pure deterministic token ids derived from seed/length (no shared RNG draw)
            tokens = [((seed * 31 + i * 17 + 3) % CB_VOCAB) for i in range(plen)]
        if len(tokens) + max_new > CB_CONTEXT:
            raise _perr("invalid_request",
                        f"prompt + max_new_tokens exceeds context {CB_CONTEXT}",
                        reason="out_of_bounds", field="max_new_tokens",
                        prompt_tokens=len(tokens), max_new_tokens=max_new,
                        max_context=CB_CONTEXT)
        stop_token = None
        if b.get("stop_token") is not None:
            sv = b["stop_token"]
            if isinstance(sv, bool) or not isinstance(sv, int) or sv < 0 or sv >= CB_VOCAB:
                raise _perr("invalid_request", f"stop_token must be an integer in [0, {CB_VOCAB - 1}]",
                            reason="out_of_bounds", field="stop_token")
            stop_token = int(sv)
        label = _str_field(b, "label", "", max_len=48)
        rid = f"req-{self._next_num:04d}"
        self._next_num += 1
        gen = torch.Generator(device="cpu").manual_seed(seed)
        req: dict[str, Any] = {
            "id": rid,
            "label": label or rid,
            "status": "queued",
            "prompt_tokens": list(tokens),
            "generated_tokens": [],
            "max_new_tokens": int(max_new),
            "seed": int(seed),
            "sample_mode": sample_mode,
            "temperature": float(temperature),
            "stop_token": stop_token,
            "created_at_step": int(self.current_step),
            "admitted_at_step": None,
            "finished_at_step": None,
            "cancelled_at_step": None,
            "stop_reason": None,
            "rng_draws": 0,
            "cache_peak_bytes": 0,
            "cache_released_bytes": 0,
            "_gen": gen,
            "_cache_k": None,
            "_cache_v": None,
            "_logits": None,
        }
        self.requests[rid] = req
        self.queued_ids.append(rid)
        self._event("queued", request_id=rid, prompt_tokens=len(tokens),
                    max_new_tokens=int(max_new), seed=int(seed),
                    manual_barriers=self.manual_barriers)
        admission = None
        if not self.manual_barriers:
            admission = self._admit(req, source="auto")
        return {
            "request_id": rid,
            "admission": admission,
            "status": req["status"],
            "state": self.public(),
        }

    def _sample(self, req: dict[str, Any]) -> int:
        logits = req["_logits"]
        if req["sample_mode"] == "greedy":
            tok = int(torch.argmax(logits).item())
            req["rng_draws"] = int(req["rng_draws"])
            return tok
        probs = torch.softmax(logits.to(torch.float32) / float(req["temperature"]), dim=-1)
        tok = int(torch.multinomial(probs, num_samples=1, generator=req["_gen"]).item())
        req["rng_draws"] = int(req["rng_draws"]) + 1
        return tok

    def _decode_one(self, req: dict[str, Any]) -> dict[str, Any]:
        token = self._sample(req)
        req["generated_tokens"].append(token)
        # Real forward of the newly generated token against this request's own cache.
        pos = len(req["prompt_tokens"]) + len(req["generated_tokens"]) - 1
        logits, K, V = self.model.forward_ids([token], [pos], req["_cache_k"], req["_cache_v"], causal=False)
        req["_cache_k"] = K
        req["_cache_v"] = V
        req["_logits"] = logits[-1].detach().clone()
        self._record_cache_peak(req)
        attended_tokens = int(K.shape[1])
        done = False
        reason = None
        if len(req["generated_tokens"]) >= req["max_new_tokens"]:
            done, reason = True, "length"
        elif req["stop_token"] is not None and token == req["stop_token"]:
            done, reason = True, "stop_token"
        if done:
            req["status"] = "finished"
            req["stop_reason"] = reason
            req["finished_at_step"] = int(self.current_step)
            released = self._release_cache(req)
            if req["id"] in self.active_ids:
                self.active_ids.remove(req["id"])
            self._event("finish", request_id=req["id"], stop_reason=reason,
                        token=token, released_cache_bytes=released)
        return {
            "request_id": req["id"],
            "token": token,
            "generated_count": len(req["generated_tokens"]),
            "attended_tokens": attended_tokens,
            "cache_bytes": self._cache_bytes(req),
            "cache_live": req["status"] == "active",
            "finished": done,
            "stop_reason": reason,
        }

    def step(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        b = _as_dict(body or {})
        _check_keys(b, ["steps"])
        n_steps = _int_field(b, "steps", 1, 1, 16)
        all_rounds = []
        for _ in range(n_steps):
            if len(self.step_records) >= CB_MAX_ROUNDS:
                raise _perr("batch_round_limit", f"maximum {CB_MAX_ROUNDS} decode rounds reached; reset or cancel",
                            status=409, reason="batch_round_limit", max_rounds=CB_MAX_ROUNDS)
            if not self.active_ids:
                if self.queued_ids and self.manual_barriers:
                    raise _perr("barrier_required",
                                "queued requests wait for an explicit barrier in manual barrier mode",
                                status=409, reason="barrier_required",
                                queued_ids=list(self.queued_ids), hint="POST /api/runtime/batch/barrier")
                if self.queued_ids and not self.manual_barriers:
                    self._admit_queued(source="auto")
                if not self.active_ids:
                    raise _perr("no_active_requests", "no active requests to decode",
                                status=409, reason="no_active_requests",
                                queued_ids=list(self.queued_ids))
            if not self.manual_barriers and self.queued_ids:
                self._admit_queued(source="auto")
            self.current_step += 1
            active_before = list(self.active_ids)
            t0 = time.perf_counter()
            generated = []
            token_slots = 0
            for rid in active_before:
                req = self.requests.get(rid)
                if req is None or req["status"] != "active":
                    continue
                res = self._decode_one(req)
                generated.append(res)
                token_slots += res["attended_tokens"]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            # In automatic mode, freed active slots are filled at the end-of-step boundary.
            admitted_after: list[dict[str, Any]] = []
            if not self.manual_barriers and self.queued_ids:
                admitted_after = self._admit_queued(source="auto_after_step")
            rec = {
                "round": self.current_step,
                "active_before": active_before,
                "active_after": list(self.active_ids),
                "queued_after": list(self.queued_ids),
                "generated": generated,
                "token_slots": int(token_slots),
                "requests_decoded": len(generated),
                "measured_ms": wall_ms,
                "simulated_cost_units": int(token_slots),
                "admitted_after_step": admitted_after,
                "kind": "measured_latency_with_simulated_cost_units",
            }
            self.step_records.append(rec)
            self._event("step", round=self.current_step, active_ids=active_before,
                        active_after=list(self.active_ids),
                        token_slots=int(token_slots), measured_ms=wall_ms,
                        simulated_cost_units=int(token_slots),
                        generated=[{"request_id": g["request_id"], "token": g["token"]}
                                   for g in generated],
                        cost_kind="measured_latency_with_simulated_cost_units")
            all_rounds.append(rec)
        return {"rounds": all_rounds, "steps_executed": len(all_rounds), "state": self.public()}

    def barrier(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        b = _as_dict(body or {})
        _check_keys(b, [])
        self.barrier_count += 1
        admitted = self._admit_queued(source="barrier")
        info = {
            "barrier_number": int(self.barrier_count),
            "step": int(self.current_step),
            "manual": True,
            "manual_barriers_mode": self.manual_barriers,
            "admitted": admitted,
            "active_ids": list(self.active_ids),
            "queued_ids": list(self.queued_ids),
            "active_cache_bytes": self._total_cache_bytes(),
            "kind": "derived",
        }
        self.last_barrier = copy.deepcopy(info)
        self._event("barrier", barrier_number=int(self.barrier_count),
                    admitted=[a["request_id"] for a in admitted],
                    active_ids=list(self.active_ids),
                    queued_ids=list(self.queued_ids))
        return {"barrier": info, "state": self.public()}

    def cancel(self, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _as_dict(body)
        _check_keys(b, ["request_id"])
        rid = _str_field(b, "request_id", "", min_len=1, max_len=64)
        req = self.requests.get(rid)
        if req is None:
            raise _perr("request_not_found", f"unknown request_id {rid!r}",
                        status=404, reason="request_not_found", request_id=rid)
        if req["status"] == "cancelled":
            return {
                "cancel": {"request_id": rid, "already_cancelled": True,
                           "released_cache_bytes": 0, "status": "cancelled"},
                "state": self.public(),
            }
        if req["status"] == "finished":
            raise _perr("request_finished", f"request {rid} already finished ({req.get('stop_reason')})",
                        status=409, reason="request_finished", request_id=rid,
                        stop_reason=req.get("stop_reason"))
        was_active = req["status"] == "active"
        released = self._release_cache(req)
        req["status"] = "cancelled"
        req["cancelled_at_step"] = int(self.current_step)
        req["stop_reason"] = "cancelled"
        if rid in self.active_ids:
            self.active_ids.remove(rid)
        if rid in self.queued_ids:
            self.queued_ids.remove(rid)
        self._event("cancel", request_id=rid, was_active=was_active,
                    released_cache_bytes=int(released),
                    remaining_active_ids=list(self.active_ids))
        return {
            "cancel": {
                "request_id": rid,
                "already_cancelled": False,
                "was_active": was_active,
                "released_cache_bytes": int(released),
                "status": "cancelled",
                "remaining_active_ids": list(self.active_ids),
                "remaining_active_cache_bytes": self._total_cache_bytes(),
            },
            "state": self.public(),
        }

    def _padding_cost(self) -> dict[str, Any]:
        eligible = [r for r in self.requests.values()
                    if r.get("admitted_at_step") is not None and r["status"] != "cancelled"]
        # Actual attended token slots for each eligible request: P+1 .. P+G.
        continuous_slots = 0
        for r in eligible:
            g = len(r["generated_tokens"])
            p = len(r["prompt_tokens"])
            continuous_slots += g * p + g * (g + 1) // 2
        per_token_cache_bytes = 2 * CB_HEADS * CB_HEAD_DIM * 4  # K + V per position, single layer
        if not eligible:
            return {
                "kind": "simulated/derived",
                "batch_size": 0,
                "continuous_token_slots": continuous_slots,
                "static_padded_token_slots": 0,
                "wasted_padding_slots": 0,
                "padding_ratio": None,
                "static_wasted_fraction": None,
                "max_rounds_planned": 0,
                "max_total_len": 0,
                "per_token_cache_bytes": per_token_cache_bytes,
                "static_padded_cache_bytes_estimate": 0,
                "continuous_peak_measured_cache_bytes": int(self._cache_peak_total),
                "continuous_current_measured_cache_bytes": self._total_cache_bytes(),
                "static_formula": PARALLEL_FORMULAS["padding_cost"],
            }
        max_rounds = max(int(r["max_new_tokens"]) for r in eligible)
        max_total_len = max(len(r["prompt_tokens"]) + int(r["max_new_tokens"]) for r in eligible)
        n = len(eligible)
        padded_slots = int(n * max_rounds * max_total_len)
        wasted = max(0, padded_slots - continuous_slots)
        ratio = (padded_slots / continuous_slots) if continuous_slots > 0 else None
        static_cache = int(n * max_total_len * per_token_cache_bytes)
        return {
            "kind": "simulated/derived",
            "batch_size": n,
            "continuous_token_slots": continuous_slots,
            "static_padded_token_slots": padded_slots,
            "wasted_padding_slots": wasted,
            "padding_ratio": ratio,
            "static_wasted_fraction": (wasted / padded_slots) if padded_slots > 0 else None,
            "max_rounds_planned": max_rounds,
            "max_total_len": max_total_len,
            "per_token_cache_bytes": per_token_cache_bytes,
            "static_padded_cache_bytes_estimate": static_cache,
            "continuous_peak_measured_cache_bytes": int(self._cache_peak_total),
            "continuous_current_measured_cache_bytes": self._total_cache_bytes(),
            "cache_bytes_saved_estimate_vs_static": int(max(0, static_cache - self._cache_peak_total)),
            "static_formula": PARALLEL_FORMULAS["padding_cost"],
        }

    def public(self) -> dict[str, Any]:
        reqs = []
        for rid, req in self.requests.items():
            tokens_all = list(req["prompt_tokens"]) + list(req["generated_tokens"])
            reqs.append({
                "id": rid,
                "label": req["label"],
                "status": req["status"],
                "prompt_tokens": list(req["prompt_tokens"]),
                "generated_tokens": list(req["generated_tokens"]),
                "tokens": tokens_all,
                "prompt_len": len(req["prompt_tokens"]),
                "generated_count": len(req["generated_tokens"]),
                "total_len": len(tokens_all),
                "max_new_tokens": req["max_new_tokens"],
                "seed": req["seed"],
                "rng": {
                    "algorithm": "torch.Generator(CPU) per request",
                    "draws": int(req["rng_draws"]),
                    "state_sha256_prefix": _gen_digest(req["_gen"]),
                    "kind": "measured",
                },
                "cache": self._cache_public(req),
                "cache_peak_bytes": int(req.get("cache_peak_bytes", 0)),
                "cache_released_bytes": int(req.get("cache_released_bytes", 0)),
                "sample_mode": req["sample_mode"],
                "temperature": req["temperature"],
                "stop_token": req["stop_token"],
                "stop_reason": req["stop_reason"],
                "created_at_step": req["created_at_step"],
                "admitted_at_step": req["admitted_at_step"],
                "finished_at_step": req["finished_at_step"],
                "cancelled_at_step": req["cancelled_at_step"],
            })
        return {
            "schema": PARALLEL_SCHEMA,
            "version": PARALLEL_VERSION,
            "scheduler_id": self.scheduler_id,
            "config": {
                "manual_barriers": bool(self.manual_barriers),
                "seed": int(self.seed),
                "model_seed": int(self.model_seed),
            },
            "model": {
                "kind": "synthetic teaching causal LM", "untrained": True,
                "vocab": CB_VOCAB, "dim": CB_DIM, "heads": CB_HEADS,
                "head_dim": CB_HEAD_DIM, "layers": CB_LAYERS, "context": CB_CONTEXT,
                "model_seed": int(self.model_seed),
            },
            "status": ("idle" if not self.requests else
                       ("active" if self.active_ids else
                        ("queued_manual_barrier" if self.queued_ids and self.manual_barriers else "idle"))),
            "current_step": int(self.current_step),
            "barrier_count": int(self.barrier_count),
            "manual_barriers": bool(self.manual_barriers),
            "last_barrier": copy.deepcopy(self.last_barrier),
            "active_ids": list(self.active_ids),
            "queued_ids": list(self.queued_ids),
            "requests": reqs,
            "request_count": len(reqs),
            "active_count": len(self.active_ids),
            "queued_count": len(self.queued_ids),
            "timeline": copy.deepcopy(self.timeline[-128:]),
            "timeline_count": len(self.timeline),
            "steps": copy.deepcopy(self.step_records[-128:]),
            "costs": {
                "padding_cost": self._padding_cost(),
                "measured_wall_ms_total": float(sum(rec["measured_ms"] for rec in self.step_records)),
                "simulated_cost_units_total": int(sum(rec["token_slots"] for rec in self.step_records)),
                "measured_cache_bytes_current": int(self._total_cache_bytes()),
                "measured_cache_bytes_peak": int(self._cache_peak_total),
                "kind": "measured/derived",
            },
            "limits": {
                "max_requests": CB_MAX_REQUESTS, "max_active": CB_MAX_ACTIVE,
                "max_prompt_tokens": CB_MAX_PROMPT_TOKENS, "max_new_tokens": CB_MAX_NEW_TOKENS,
                "max_context": CB_CONTEXT, "max_rounds": CB_MAX_ROUNDS,
                "max_timeline": CB_MAX_TIMELINE,
            },
            "labels": copy.deepcopy(PARALLEL_LABELS),
            "formulas": {k: PARALLEL_FORMULAS[k] for k in
                         ("continuous_batch", "padding_cost", "manual_barriers", "collective_bytes")},
            "computed_at": time.time(),
        }


def batch_reset(body: Mapping[str, Any] | None = None, *,
                scheduler_id: str | None = None) -> ContinuousBatch:
    b = _as_dict(body or {})
    _check_keys(b, ["manual_barriers", "seed", "model_seed"])
    manual = _bool_field(b, "manual_barriers", False)
    seed = _int_field(b, "seed", CB_DEFAULT_SEED, 0, MAX_SEED)
    model_seed = _int_field(b, "model_seed", seed, 0, MAX_SEED)
    return ContinuousBatch(manual_barriers=manual, seed=seed, model_seed=model_seed,
                           scheduler_id=scheduler_id)


def definitions_payload() -> dict[str, Any]:
    return copy.deepcopy(PARALLEL_DEFINITIONS)
