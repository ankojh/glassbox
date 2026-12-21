"""Ticket 44 · Real, pausable reverse computation through the training loss graph.

The tracer reuses ticket 43's authoritative ``compute_loss_bundle`` from
``lab.loss`` (which returns the differentiable loss tensor, denominator, raw
per-token rows and objective specs) and executes the reverse pass as a sequence
of real local VJP contractions over forward values captured from the executed
model pass.

Design highlights
-----------------
* Live ``model.W`` parameters, ``requires_grad`` flags, ``.grad`` buffers and RNG
  state are never modified.  The forward pass runs on a shallow shadow model
  whose weight dictionary holds cloned leaves; the live model is only read to
  validate the loss plan and to copy weights once at start.
* Each reverse step performs exactly one bounded local VJP (saved inputs +
  upstream adjoint -> parent adjoints and parameter contributions).  It never
  materialises a full Jacobian.  Branch contributions are summed explicitly and
  parameter contributions accumulate across repeated slots and tied uses.
* ``step`` mutates only the session's detached adjoint/gradient buffers and
  pauses after every boundary; no optimizer is ever called.  ``cancel`` /
  ``expire`` release every captured graph tensor and clone.
* Gradient edits have explicit scope: ``pre_accumulation`` edits the incoming
  adjoint of the next boundary before its local VJP/contribution is computed;
  ``post_accumulation`` edits the accumulated parameter-gradient buffer after
  accumulated contributions.  Every edit snapshots dynamic state for rollback.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import math
import os
import re
import threading
import time
import uuid
import weakref
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import batch as BATCHMOD
from . import loss as LOSSMOD
from .gpt2 import GPT2Model
from .cross import CrossModel
from .model import ACTIVATIONS, Model
from .state import StateModel

BACKWARD_SCHEMA = "glassbox.v2.backward"
BACKWARD_VERSION = 1
GRADIENT_VOLUME_SCHEMA = "glassbox.v2.backward.gradient_volume"
GRADIENT_VOLUME_VERSION = 1
VOLUME_OPS = ("embed", "attn_add", "mlp_add")
MAX_VOLUME_ROWS = int(os.environ.get("LAB_BACKWARD_VOLUME_MAX_ROWS", "64"))
MAX_VOLUME_TOKENS = int(os.environ.get("LAB_BACKWARD_VOLUME_MAX_TOKENS", "16"))
MAX_VOLUME_CHANNELS = int(os.environ.get("LAB_BACKWARD_VOLUME_MAX_CHANNELS", "16"))

MAX_NODES = int(os.environ.get("LAB_BACKWARD_MAX_NODES", "4096"))
MAX_PREVIEW_VALUES = 24
FULL_PREVIEW_LIMIT = 256
MAX_GRAD_BYTES = int(os.environ.get("LAB_BACKWARD_MAX_GRAD_BYTES", str(192 * 1024 * 1024)))
MAX_CAPTURE_BYTES = int(os.environ.get("LAB_BACKWARD_MAX_CAPTURE_BYTES", str(256 * 1024 * 1024)))
MAX_ACTIVE_EDITS = 16
SESSION_TTL_SECONDS = float(os.environ.get("LAB_BACKWARD_TTL", "900"))
MAX_SESSIONS = int(os.environ.get("LAB_BACKWARD_MAX_SESSIONS", "8"))
VANISH_THRESHOLD = 1e-8
EXPLODE_THRESHOLD = 1e4
SATURATION_INPUT_THRESHOLD = 4.0
SATURATION_FRACTION_WARN = 0.5
SOFTMAX_SATURATION_PROB = 0.999

ALLOWED_START_FIELDS = {
    "plan_id", "expected_plan_revision", "expected_binding_fingerprint",
    "expected_model_revision", "objective", "mode", "dropout_prob",
    "dropout_seed", "smoothing", "label_edits", "weight_edits", "edits",
    "param_scope", "param_layer", "params", "tracked_params", "frozen_params",
    "max_steps",
}

HOOK_NAMES = {
    "embed", "resid_pre", "q", "k", "v", "pattern", "z", "attn_out",
    "resid_mid", "act", "mlp_out", "resid_post", "final",
}
SKIP_NO_GRAD = {"mask_setup", "position_setup"}

CATEGORY_BY_OP = {
    "embed": "embedding",
    "input_norm": "norm",
    "post_attention_norm": "norm",
    "final_norm": "norm",
    "rope_q": "rotary",
    "rope_k": "rotary",
    "q_proj": "attention",
    "k_proj": "attention",
    "v_proj": "attention",
    "o_proj": "attention",
    "q_reshape": "attention",
    "k_reshape": "attention",
    "v_reshape": "attention",
    "k_permute": "attention",
    "v_permute": "attention",
    "kv_expand_k": "attention",
    "kv_expand_v": "attention",
    "scores": "attention",
    "mask_apply": "attention",
    "softmax": "attention",
    "value_mix": "attention",
    "gate_activation": "activation",
    "mlp_product": "mlp",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
    "attn_add": "residual",
    "mlp_add": "residual",
    "embed_dropout": "dropout",
    "attn_resid_dropout": "dropout",
    "mlp_resid_dropout": "dropout",
    "logits": "readout",
    "loss_total": "loss",
    "loss_mean": "loss",
    "loss_numerator": "loss",
    "segment_sum": "loss",
    "token_terms": "loss",
    "row_select": "loss",
    "auxiliary_loss": "loss",
}

LABEL_BY_OP = {
    "embed": "embedding lookup (shared with tied output head when tied)",
    "input_norm": "pre-attention normalization",
    "post_attention_norm": "pre-MLP normalization",
    "final_norm": "final normalization",
    "rope_q": "rotary position rotation (Q)",
    "rope_k": "rotary position rotation (K)",
    "q_proj": "query projection",
    "k_proj": "key projection",
    "v_proj": "value projection",
    "o_proj": "attention output projection",
    "q_reshape": "Q head reshape",
    "k_reshape": "K head reshape",
    "v_reshape": "V head reshape",
    "k_permute": "K head transpose",
    "v_permute": "V head transpose",
    "kv_expand_k": "grouped-query KV head expansion (K)",
    "kv_expand_v": "grouped-query KV head expansion (V)",
    "scores": "scaled Q·K attention scores",
    "mask_apply": "causal/visibility mask fill",
    "softmax": "attention softmax",
    "value_mix": "attention weighted value sum",
    "gate_activation": "MLP gate activation",
    "mlp_product": "gated MLP product",
    "gate_proj": "MLP gate projection",
    "up_proj": "MLP up projection",
    "down_proj": "MLP down projection",
    "attn_add": "residual add (attention branch)",
    "mlp_add": "residual add (MLP branch)",
    "embed_dropout": "embedding dropout (sampled mask)",
    "attn_resid_dropout": "attention residual dropout (sampled mask)",
    "mlp_resid_dropout": "MLP residual dropout (sampled mask)",
    "logits": "unembedding / output head",
    "loss_total": "total loss (main + auxiliary)",
    "loss_mean": "main loss mean (numerator / denominator)",
    "loss_numerator": "weighted numerator sum across document segments",
    "segment_sum": "segment weighted token-loss sum",
    "token_terms": "smooth softmax cross-entropy per target token",
    "row_select": "gather selected logits rows for target tokens",
    "auxiliary_loss": "auxiliary loss branch",
}

SOURCE_LABELS = {
    "captured_executed_forward": "saved values are captured from the actually executed forward pass",
    "executed_reverse_accumulation": "upstream adjoints are tensors accumulated by previous reverse steps (true reverse execution, not a replay)",
    "explicit_local_vjp_execution": "each step contracts the upstream adjoint with a local derivative / VJP using saved inputs",
    "derived_summary": "stats, previews, saturation fractions and warnings are derived views of computed tensors",
    "sampled_seeded_dropout_mask": "dropout masks come from the local seeded generator used by the forward pass",
    "derived_formula_check": "formula checks and threshold warnings are derived verification readouts",
}


class BackwardError(Exception):
    """Structured backward-workbench failure (never contains private raw text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> BackwardError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return BackwardError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if torch.is_tensor(v):
        v = v.detach().to("cpu", torch.float64).item()
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _json_safe(obj: Any) -> Any:
    return LOSSMOD._json_sanitize(obj)


def _checksum_str(payload: Any) -> str:
    raw = repr(payload).encode("utf-8", "replace")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:24]


def _module_device(t: torch.Tensor) -> str:
    return str(t.device) if hasattr(t, "device") else "cpu"


def _tensor_summary(t: Any, *, preview_limit: int = MAX_PREVIEW_VALUES,
                    full_limit: int = FULL_PREVIEW_LIMIT) -> dict[str, Any] | None:
    """Bounded JSON-safe summary of a tensor (never returns a tensor)."""
    if not isinstance(t, torch.Tensor):
        return None
    tf = t.detach().to("cpu")
    shape = [int(x) for x in tf.shape]
    numel = int(tf.numel())
    dtype = str(tf.dtype)
    out: dict[str, Any] = {
        "shape": shape, "numel": numel, "dtype": dtype,
        "checksum": "sha256:" + hashlib.sha256(tf.contiguous().numpy().tobytes()).hexdigest()[:24] if numel <= 1_048_576 else None,
    }
    if numel == 0:
        out.update({
            "empty": True, "finite": True, "l2": 0.0, "l1": 0.0, "signed_sum": 0.0,
            "abs_sum": 0.0, "max_abs": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0,
            "positive_count": 0, "negative_count": 0, "zero_count": 0,
            "positive_mass": 0.0, "negative_mass": 0.0, "signed_balance": 0.0,
            "values": [], "value_indices": [], "preview_complete": True,
            "preview_policy": "empty tensor",
        })
        return out
    if not (tf.is_floating_point() or tf.is_complex()):
        vals = tf.reshape(-1)[:preview_limit].tolist()
        out.update({
            "finite": True, "values": LOSSMOD._json_sanitize(vals),
            "value_indices": list(range(len(vals))),
            "preview_complete": numel <= preview_limit,
            "preview_policy": "non-floating tensor preview",
        })
        return out
    work = tf.to(torch.float64) if numel <= 2_000_000 else tf
    finite_mask = torch.isfinite(work)
    finite = bool(finite_mask.all().item())
    if finite:
        flat = work.reshape(-1)
        abs_flat = flat.abs()
        l1 = float(abs_flat.sum().item())
        l2 = float(torch.linalg.vector_norm(flat).item())
        signed_sum = float(flat.sum().item())
        max_abs = float(abs_flat.max().item())
        min_v = float(flat.min().item())
        max_v = float(flat.max().item())
        pos = flat > 0
        neg = flat < 0
        pos_count = int(pos.sum().item())
        neg_count = int(neg.sum().item())
        zero_count = int(numel - pos_count - neg_count)
        pos_mass = float(flat[pos].sum().item()) if pos_count else 0.0
        neg_mass = float(flat[neg].sum().item()) if neg_count else 0.0
        out.update({
            "finite": True, "l2": l2, "l1": l1, "signed_sum": signed_sum,
            "abs_sum": l1, "max_abs": max_abs, "min": min_v, "max": max_v,
            "mean": signed_sum / numel, "positive_count": pos_count,
            "negative_count": neg_count, "zero_count": zero_count,
            "positive_mass": pos_mass, "negative_mass": neg_mass,
            "signed_balance": (signed_sum / l1) if l1 > 0 else 0.0,
        })
        src = flat
    else:
        flat_all = work.reshape(-1)
        vals = flat_all[finite_mask.reshape(-1)]
        if vals.numel():
            l1 = float(vals.abs().sum().item())
            l2 = float(torch.linalg.vector_norm(vals).item())
            signed_sum = float(vals.sum().item())
            max_abs = float(vals.abs().max().item())
            min_v = float(vals.min().item())
            max_v = float(vals.max().item())
            pos_count = int((vals > 0).sum().item())
            neg_count = int((vals < 0).sum().item())
            pos_mass = float(vals[vals > 0].sum().item()) if pos_count else 0.0
            neg_mass = float(vals[vals < 0].sum().item()) if neg_count else 0.0
        else:
            l1 = l2 = signed_sum = max_abs = min_v = max_v = pos_mass = neg_mass = 0.0
            pos_count = neg_count = 0
        out.update({
            "finite": False, "nonfinite_count": int(numel - int(finite_mask.sum().item())),
            "l2": l2, "l1": l1, "signed_sum": signed_sum, "abs_sum": l1,
            "max_abs": max_abs, "min": min_v, "max": max_v,
            "mean": None, "positive_count": pos_count, "negative_count": neg_count,
            "zero_count": int(numel - pos_count - neg_count - int(numel - int(finite_mask.sum().item()))),
            "positive_mass": pos_mass, "negative_mass": neg_mass,
            "signed_balance": (signed_sum / l1) if l1 > 0 else 0.0,
            "stats_scope": "finite elements only",
        })
        src = flat_all
    if numel <= full_limit:
        idx = list(range(numel))
        complete = True
        policy = "all elements exact (bounded small tensor)"
    else:
        count = min(preview_limit, numel)
        idx = sorted({int(round(i * (numel - 1) / max(1, count - 1))) for i in range(count)})
        complete = False
        policy = "deterministic strided sample; stats cover full tensor"
    vals_raw = src[idx].tolist() if src is not None else []
    vals_safe = [float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None for v in vals_raw]
    out["values"] = vals_safe
    out["value_indices"] = [int(i) for i in idx]
    out["preview_complete"] = complete
    out["preview_policy"] = policy
    return out


def _mask_summary(mask: Any) -> dict[str, Any] | None:
    if not isinstance(mask, torch.Tensor):
        return None
    m = mask.detach().to("cpu").to(torch.bool)
    numel = int(m.numel())
    kept = int(m.sum().item()) if numel else 0
    flat = m.reshape(-1)
    preview_n = min(MAX_PREVIEW_VALUES, numel)
    return {
        "shape": [int(x) for x in m.shape],
        "total": numel, "kept": kept, "dropped": numel - kept,
        "keep_fraction": (kept / numel) if numel else 0.0,
        "preview": [bool(x) for x in flat[:preview_n].tolist()],
        "preview_note": "first elements of sampled mask",
    }


def _zero_summary(shape: Sequence[int], dtype: str = "torch.float32") -> dict[str, Any]:
    numel = 1
    for x in shape:
        numel *= int(x)
    return {
        "shape": [int(x) for x in shape], "numel": numel, "dtype": dtype,
        "finite": True, "l2": 0.0, "l1": 0.0, "signed_sum": 0.0,
        "abs_sum": 0.0, "max_abs": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0,
        "positive_count": 0, "negative_count": 0, "zero_count": numel,
        "positive_mass": 0.0, "negative_mass": 0.0, "signed_balance": 0.0,
        "values": [], "value_indices": [], "preview_complete": numel == 0,
        "preview_policy": "zero buffer (no contributions accumulated yet)",
    }


def _storage_key(t: torch.Tensor):
    try:
        return (int(t.untyped_storage().data_ptr()), int(t.storage_offset()), tuple(int(x) for x in t.shape),
                str(t.dtype))
    except Exception:
        return ("id", id(t), tuple(int(x) for x in t.shape), str(t.dtype))


def _layer_of_name(name: str) -> int:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    return -1


def _supports_backward(model: Any) -> tuple[bool, str | None]:
    if model is None or not isinstance(model, Model):
        return False, "unsupported_model"
    if isinstance(model, GPT2Model):
        return False, "gpt2_backward_unsupported"
    if isinstance(model, (CrossModel, StateModel)):
        return False, "architecture_backward_unsupported"
    if getattr(model, "moe_cfg", None) is not None:
        return False, "moe_backward_unsupported"
    if bool(getattr(model, "fused_qkv", False)):
        return False, "fused_qkv_backward_unsupported"
    return True, None


def _make_shadow_model(model: Any) -> tuple[Any, dict[str, Any]]:
    """Shallow model copy whose W holds cloned leaves; live model is never touched."""
    shadow = copy.copy(model)
    shadow.cfg = model.cfg
    shadow.knobs = copy.deepcopy(dict(getattr(model, "knobs", {}) or {}))
    shadow.modified = set(getattr(model, "modified", set()) or set())
    shadow.norm_eps_overrides = dict(getattr(model, "norm_eps_overrides", {}) or {})
    liveW = model.W
    storage_to_shadow: dict[Any, torch.Tensor] = {}
    newW: dict[str, torch.Tensor] = {}
    for name, t in liveW.items():
        sk = _storage_key(t)
        sh = storage_to_shadow.get(sk)
        if sh is None:
            sh = t.detach().clone()
            if sh.is_floating_point():
                sh.requires_grad_(True)
            storage_to_shadow[sk] = sh
        newW[str(name)] = sh
    shadow.W = newW
    leaf_groups: dict[int, list[str]] = {}
    tensor_by_id: dict[int, torch.Tensor] = {}
    for name, sh in newW.items():
        leaf_groups.setdefault(id(sh), []).append(name)
        tensor_by_id[id(sh)] = sh
    embed_key = model.embed_weight_key()
    unembed_key = model.unembed_weight_key(newW)
    groups: list[dict[str, Any]] = []
    name_to_canonical: dict[str, str] = {}
    for leaf_id, names in leaf_groups.items():
        names_sorted = sorted(names)
        primary = embed_key if embed_key in names_sorted else names_sorted[0]
        sh = tensor_by_id[leaf_id]
        layer = _layer_of_name(primary)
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
            "canonical": primary, "aliases": names_sorted, "tensor": sh,
            "shape": [int(x) for x in sh.shape], "numel": int(sh.numel()),
            "dtype": str(sh.dtype), "bytes": int(sh.numel() * sh.element_size()),
            "layer": int(layer), "kind": kind,
            "shared_aliases": len(names_sorted) > 1,
            "weight_summary": None,
        }
        groups.append(group)
        for n in names_sorted:
            name_to_canonical[n] = primary
    groups.sort(key=lambda g: g["canonical"])
    tied_shared = name_to_canonical.get(embed_key) == name_to_canonical.get(unembed_key)
    tied_canonical = name_to_canonical.get(embed_key) if tied_shared else None
    for g in groups:
        g["tied_shared"] = bool(tied_shared and g["canonical"] == tied_canonical)
        g["shared"] = bool(g["shared_aliases"] or g["tied_shared"])
    info = {
        "groups": groups,
        "by_canonical": {g["canonical"]: g for g in groups},
        "name_to_canonical": name_to_canonical,
        "embed_key": embed_key,
        "unembed_key": unembed_key,
        "tied_shared": tied_shared,
        "tied_canonical": tied_canonical,
        "storage_alias_groups": [g["aliases"] for g in groups if len(g["aliases"]) > 1],
        "config_tied_flag": bool(getattr(model, "tied", False)),
    }
    return shadow, info


class ForwardCapture:
    """Opt-in observer passed to Model.forward via loss.compute_loss_bundle."""

    def __init__(self) -> None:
        self.by_forward: dict[int, list[dict[str, Any]]] = {}
        self.contexts: dict[int, dict[str, Any]] = {}
        self._cur: dict[str, Any] | None = None
        self._extra_seq = 0
        self._addr_index: dict[tuple[int, str], dict[str, Any]] = {}
        self.record_count = 0

    def begin_forward(self, **ctx: Any) -> None:
        fwd = int(ctx.get("forward_index", 0))
        self.contexts[fwd] = copy.deepcopy(ctx)
        self.by_forward.setdefault(fwd, [])
        self._cur = self.contexts[fwd]

    def end_forward(self) -> None:
        self._cur = None

    def on_op(self, operation: str, tensor: torch.Tensor, meta: Mapping[str, Any] | None) -> None:
        if self._cur is None:
            return
        fwd = int(self._cur.get("forward_index", 0))
        m = dict(meta or {})
        rec = {
            "operation": str(operation), "tensor": tensor, "extra": False,
            "forward_index": fwd,
            "address": m.get("address"),
            "index": m.get("index"),
            "slot": int(m.get("slot", -1)), "source_layer": int(m.get("source_layer", -1)),
            "occurrence": int(m.get("occurrence", 0)),
            "input_parents": tuple(str(x) for x in (m.get("input_parents") or ()) if x),
            "axes": [str(a) for a in (m.get("axes") or ())],
            "shape": [int(x) for x in (m.get("shape") or tuple(tensor.shape))],
            "details": copy.deepcopy(m.get("details")) if isinstance(m.get("details"), Mapping) else None,
            "annotations": {},
            "sequence": self.record_count,
        }
        self.record_count += 1
        self.by_forward[fwd].append(rec)
        if rec["address"]:
            self._addr_index[(fwd, str(rec["address"]))] = rec

    def annotate(self, address: str, **values: Any) -> None:
        if self._cur is None or not address:
            return
        fwd = int(self._cur.get("forward_index", 0))
        rec = self._addr_index.get((fwd, str(address)))
        if rec is not None:
            rec.setdefault("annotations", {}).update(values)

    def record_extra(self, operation: str, tensor: torch.Tensor, parent_address: str | None,
                     meta: Mapping[str, Any] | None, mask: torch.Tensor | None = None) -> str:
        if self._cur is None:
            return ""
        fwd = int(self._cur.get("forward_index", 0))
        m = dict(meta or {})
        self._extra_seq += 1
        addr = (f"bc-extra:{fwd}:{self._extra_seq}:{operation}:slot={m.get('slot', -1)}:"
                f"layer={m.get('source_layer', -1)}:occ={m.get('occurrence', 0)}")
        rec = {
            "operation": str(operation), "tensor": tensor, "extra": True,
            "forward_index": fwd, "address": addr, "index": None,
            "slot": int(m.get("slot", -1)), "source_layer": int(m.get("source_layer", -1)),
            "occurrence": int(m.get("occurrence", 0)),
            "parent_address": parent_address,
            "input_parents": (str(parent_address),) if parent_address else (),
            "axes": [str(a) for a in (m.get("axes") or ())],
            "shape": [int(x) for x in (m.get("shape") or tuple(tensor.shape))],
            "details": copy.deepcopy(m.get("details")) if isinstance(m.get("details"), Mapping) else None,
            "annotations": {"dropout_mask": mask} if mask is not None else {},
            "sequence": self.record_count,
        }
        self.record_count += 1
        self.by_forward[fwd].append(rec)
        self._addr_index[(fwd, addr)] = rec
        return addr


# ---------------------------------------------------------------------------
# Local VJP helpers
# ---------------------------------------------------------------------------
def _local_autograd_vjp(fn, inputs: Sequence[torch.Tensor], grad_out: torch.Tensor,
                        want: Sequence[bool]) -> list[torch.Tensor | None]:
    """Contract grad_out with a local expression built from saved inputs only.

    ``inputs`` are detached leaves sharing storage with captured forward values
    (no copy) so the local graph contains only this operation; it cannot pick up
    indirect paths from the full forward graph.
    """
    leaves: list[torch.Tensor | None] = []
    requested: list[torch.Tensor] = []
    req_idx: list[int] = []
    for i, x in enumerate(inputs):
        if want[i]:
            leaf = x.detach().requires_grad_(True) if x.is_floating_point() else x.detach()
            leaves.append(leaf)
            if leaf.requires_grad:
                requested.append(leaf)
                req_idx.append(i)
        else:
            leaves.append(x.detach())
    y = fn(*[x for x in leaves if x is not None])
    if not isinstance(y, torch.Tensor):
        raise TypeError("local VJP expression did not return a tensor")
    if tuple(y.shape) != tuple(grad_out.shape):
        raise ValueError(f"local VJP output shape {tuple(y.shape)} != upstream shape {tuple(grad_out.shape)}")
    grads: list[torch.Tensor | None] = [None] * len(inputs)
    if requested:
        got = torch.autograd.grad(y, requested, grad_outputs=grad_out, allow_unused=True)
        for i, g in zip(req_idx, got):
            grads[i] = g
    return grads


def _activation_fn(name: str):
    return ACTIVATIONS.get(str(name), F.silu)


def _apply_region_view(tensor: torch.Tensor, region: Mapping[str, Any] | None) -> torch.Tensor:
    """Return a tensor/view addressed by region; edits apply to the returned view."""
    if not region or str(region.get("kind", "all")) == "all":
        return tensor
    kind = str(region.get("kind"))
    flat = tensor.reshape(-1)
    if kind == "index":
        if "flat" in region:
            idx = [int(region["flat"])]
        elif "indices" in region:
            idx = [int(i) for i in region["indices"]]
        else:
            raise _err("invalid_region", "index region requires flat or indices", reason="invalid_region")
        if not idx:
            raise _err("invalid_region", "index region requires at least one index", reason="invalid_region")
        for i in idx:
            if i < 0 or i >= flat.numel():
                raise _err("invalid_region", f"flat index {i} outside tensor of {flat.numel()} elements",
                           reason="invalid_region")
        return flat, idx  # type: ignore[return-value]
    if kind == "row":
        if tensor.dim() < 1:
            raise _err("invalid_region", "row region requires a tensor with at least one dimension", reason="invalid_region")
        r = int(region.get("index", 0))
        if r < 0 or r >= tensor.shape[0]:
            raise _err("invalid_region", f"row {r} outside first dimension of {tensor.shape[0]}", reason="invalid_region")
        return tensor[r]
    if kind == "slice":
        dim = int(region.get("dim", 0))
        if dim < 0:
            dim += tensor.dim()
        if dim < 0 or dim >= max(1, tensor.dim()):
            raise _err("invalid_region", "slice dim outside tensor rank", reason="invalid_region")
        start = int(region.get("start", 0))
        end = int(region.get("end", tensor.shape[dim]))
        if start < 0 or end < start or end > tensor.shape[dim]:
            raise _err("invalid_region", "invalid slice bounds", reason="invalid_region")
        sl = [slice(None)] * tensor.dim()
        sl[dim] = slice(start, end)
        return tensor[tuple(sl)]
    raise _err("invalid_region", f"unsupported region kind {kind!r}", reason="invalid_region")


def _apply_edit_op_to_tensor(t: torch.Tensor, operation: str, value: float) -> None:
    if operation == "set":
        t.fill_(value)
    elif operation == "add":
        t.add_(value)
    elif operation == "scale":
        t.mul_(value)
    elif operation == "zero":
        t.zero_()
    else:  # pragma: no cover - validated earlier
        raise _err("invalid_edit", f"unsupported edit operation {operation!r}", reason="invalid_edit")


def _edit_tensor(t: torch.Tensor, operation: str, value: float,
                 region: Mapping[str, Any] | None, *, clone: bool = False) -> torch.Tensor:
    out = t.detach().clone() if clone else t
    if not out.is_floating_point():
        raise _err("invalid_edit", "gradient edits require a floating tensor", reason="invalid_edit")
    if not region or str(region.get("kind", "all")) == "all":
        _apply_edit_op_to_tensor(out, operation, value)
        return out
    kind = str(region.get("kind"))
    if kind == "index":
        flat = out.reshape(-1)
        _flat, idx = _apply_region_view(out, region)
        sub = flat[idx].clone() if operation in ("add", "scale", "set", "zero") else None
        _apply_edit_op_to_tensor(sub, operation, value)
        flat[idx] = sub
        return out
    view = _apply_region_view(out, region)
    _apply_edit_op_to_tensor(view, operation, value)
    return out


def _resolve_scope(groups: Sequence[Mapping[str, Any]], scope: str, layer: int | None,
                   names: Sequence[str] | None) -> list[str]:
    if names is not None:
        if not isinstance(names, (list, tuple)) or not all(isinstance(x, str) for x in names):
            raise _err("invalid_request", "params must be a list of stored tensor names", reason="invalid_params")
        return list(dict.fromkeys(names))
    allowed = {"all", "embedding", "norms", "attention", "mlp", "layer", "layer_mlp", "layer_attention", "layer_norms"}
    if scope not in allowed:
        raise _err("invalid_request", f"param_scope must be one of {sorted(allowed)}", reason="invalid_param_scope")
    if scope in ("layer", "layer_mlp", "layer_attention", "layer_norms"):
        if not _is_int(layer) or int(layer) < 0:
            raise _err("invalid_request", "param_layer must be a non-negative integer for layer scopes",
                       reason="invalid_param_layer")
        li = int(layer)
    else:
        li = None
    out = []
    for g in groups:
        matched = False
        for n in g["aliases"]:
            if scope == "all":
                matched = True
            elif scope == "embedding":
                matched = "embed" in n
            elif scope == "norms":
                matched = "norm" in n
            elif scope == "attention":
                matched = "self_attn" in n
            elif scope == "mlp":
                matched = (".mlp." in n or ".moe." in n)
            elif scope == "layer":
                matched = f"layers.{li}." in n
            elif scope == "layer_mlp":
                matched = f"layers.{li}.mlp" in n or f"layers.{li}.moe" in n
            elif scope == "layer_attention":
                matched = f"layers.{li}.self_attn" in n
            elif scope == "layer_norms":
                matched = f"layers.{li}." in n and "norm" in n
            if matched:
                break
        if matched:
            out.append(g["canonical"])
    return out


def _scope_estimates(model: Any) -> list[dict[str, Any]]:
    if not _supports_backward(model)[0]:
        return []
    groups = []
    # estimate by storage group (same logic as shadow construction)
    storage: dict[Any, list[str]] = {}
    for name, t in model.W.items():
        storage.setdefault(_storage_key(t), []).append(name)
    for names in storage.values():
        names = sorted(names)
        t = model.W[names[0]]
        groups.append({"aliases": names, "bytes": int(t.numel() * t.element_size()), "numel": int(t.numel())})
    out = []
    for scope in ("all", "embedding", "attention", "mlp", "norms"):
        matched = []
        for g in groups:
            for n in g["aliases"]:
                ok = (
                    scope == "all" or
                    (scope == "embedding" and "embed" in n) or
                    (scope == "norms" and "norm" in n) or
                    (scope == "attention" and "self_attn" in n) or
                    (scope == "mlp" and (".mlp." in n or ".moe." in n))
                )
                if ok:
                    matched.append(g)
                    break
        b = sum(g["bytes"] for g in matched)
        out.append({
            "scope": scope, "tensor_groups": len(matched),
            "numel": sum(g["numel"] for g in matched), "bytes": b,
            "fits_limit": b <= MAX_GRAD_BYTES, "limit_bytes": MAX_GRAD_BYTES,
        })
    L = int(getattr(model, "L", 0) or 0)
    if L:
        layer_rows = []
        for li in range(L):
            matched = [g for g in groups if any(f"layers.{li}." in n for n in g["aliases"])]
            b = sum(g["bytes"] for g in matched)
            layer_rows.append({"layer": li, "tensor_groups": len(matched),
                               "numel": sum(g["numel"] for g in matched), "bytes": b,
                               "fits_limit": b <= MAX_GRAD_BYTES})
        out.append({"scope": "layer", "layers": layer_rows, "limit_bytes": MAX_GRAD_BYTES})
    return out


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class BackwardSession:
    def __init__(self, *, trace_id: str, live_model: Any, tok: Any, shadow: Any,
                 group_info: dict[str, Any], loss_out: dict[str, Any], capture: ForwardCapture,
                 binding: dict[str, Any], parsed_args: dict[str, Any], plan_preview: Mapping[str, Any],
                 tracked_names: Sequence[str], frozen_names: Sequence[str], param_scope: str,
                 param_layer: int | None, model_revision: int, model_id: str | None,
                 model_version: int, live_fingerprint: str, tokenizer_fingerprint: str,
                 ttl_seconds: float):
        self.trace_id = str(trace_id)
        self.live_model_ref = weakref.ref(live_model) if live_model is not None else None
        self.tok = tok
        self.shadow = shadow
        self.group_info = group_info
        self.loss_out = loss_out
        self.capture = capture
        self.binding = copy.deepcopy(binding)
        self.parsed_args = copy.deepcopy(parsed_args)
        self.plan_preview = copy.deepcopy(plan_preview) if isinstance(plan_preview, Mapping) else {}
        self.model_revision = int(model_revision)
        self.model_id = model_id
        self.model_version = int(model_version)
        self.live_fingerprint = str(live_fingerprint)
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.ttl_seconds = float(ttl_seconds)
        self.created_at = time.time()
        self.last_used = self.created_at
        self.revision = 1
        self.status = "paused"
        self.cancelled_at: float | None = None
        self.completed_at: float | None = None
        self.expired_at: float | None = None
        self._released = False
        self._graph_released = False
        self._graph_released_reason: str | None = None
        self._cleared = False
        self.raw = loss_out.get("_raw") or {}
        self.model_desc = copy.deepcopy(loss_out.get("model") or {})
        self.tokenizer_binding = copy.deepcopy(loss_out.get("tokenizer") or ((loss_out.get("binding") or {}).get("tokenizer")))
        self.objective = copy.deepcopy(loss_out.get("objective") or {})
        self.config = copy.deepcopy(loss_out.get("config") or {})
        self.batch_meta = copy.deepcopy(loss_out.get("batch") or {})
        self.reduction_meta = copy.deepcopy(loss_out.get("reduction") or {})
        self.progress_cursor = 0
        self._cleared_live_ref = False

        # parameter scope / referenced groups
        groups = group_info["groups"]
        by_can = group_info["by_canonical"]
        name_to_can = group_info["name_to_canonical"]
        try:
            selected = _resolve_scope(groups, param_scope, param_layer,
                                      list(tracked_names) if tracked_names is not None and len(tracked_names) else None)
        except BackwardError:
            raise
        resolved_selected: list[str] = []
        for n in selected:
            can = name_to_can.get(str(n))
            if can is None:
                raise _err("invalid_request", f"unknown parameter tensor {n!r}", reason="unknown_tensor", tensor=str(n))
            if can not in resolved_selected:
                resolved_selected.append(can)
        frozen_resolved: list[str] = []
        for n in (frozen_names or []):
            can = name_to_can.get(str(n))
            if can is None:
                raise _err("invalid_request", f"unknown frozen parameter tensor {n!r}", reason="unknown_tensor",
                           tensor=str(n))
            if can not in frozen_resolved:
                frozen_resolved.append(can)
        self.frozen_groups = set(frozen_resolved)
        self.tracked_groups = [c for c in resolved_selected if c not in self.frozen_groups]
        self.selected_groups = set(resolved_selected) | set(frozen_resolved)
        self.param_scope = str(param_scope)
        self.param_layer = param_layer
        self.selected_names = list(resolved_selected)
        self.frozen_names = list(frozen_resolved)
        grad_bytes = sum(int(by_can[c]["bytes"]) for c in self.tracked_groups)
        if grad_bytes > MAX_GRAD_BYTES:
            raise _err("gradient_memory_limit",
                       f"tracked gradient buffers need {grad_bytes} bytes, above the {MAX_GRAD_BYTES} byte limit; "
                       "choose a narrower param_scope/layer or set LAB_BACKWARD_MAX_GRAD_BYTES explicitly",
                       status=409, reason="gradient_memory_limit", estimate_bytes=grad_bytes,
                       limit_bytes=MAX_GRAD_BYTES, param_scope=param_scope,
                       suggestion="use param_scope='layer' with param_layer or params=[...]")
        self.memory_info = {
            "tracked_grad_bytes": int(grad_bytes),
            "tracked_grad_limit_bytes": int(MAX_GRAD_BYTES),
            "capture_limit_bytes": int(MAX_CAPTURE_BYTES),
            "max_nodes": int(MAX_NODES),
            "captured_tensor_bytes": 0,
            "notes": "selected gradient buffers are allocated up front; frozen/untracked parameter contributions are not accumulated",
        }

        # nodes and graph
        self.nodes: list[dict[str, Any]] = []
        self._build_nodes()
        if len(self.nodes) > MAX_NODES:
            self._release_all("node_limit")
            raise _err("trace_too_large", f"bounded backward trace would have {len(self.nodes)} steps, above limit {MAX_NODES}",
                       status=409, reason="node_limit", nodes=len(self.nodes), limit=MAX_NODES)

        # capture memory accounting
        seen_tensor_ids: set[int] = set()
        capture_bytes = 0
        for rec in capture.by_forward.values():
            for r in rec:
                t = r.get("tensor")
                if isinstance(t, torch.Tensor) and id(t) not in seen_tensor_ids:
                    seen_tensor_ids.add(id(t))
                    try:
                        capture_bytes += int(t.numel() * t.element_size())
                    except Exception:
                        pass
        self.memory_info["captured_tensor_bytes"] = int(capture_bytes)
        if capture_bytes > MAX_CAPTURE_BYTES:
            self._release_all("capture_memory_limit")
            raise _err("capture_memory_limit",
                       f"captured forward values need {capture_bytes} bytes, above limit {MAX_CAPTURE_BYTES}",
                       status=409, reason="capture_memory_limit", estimate_bytes=capture_bytes,
                       limit_bytes=MAX_CAPTURE_BYTES)

        # precompute node metadata summaries & param keys
        self._prepare_nodes()
        self._init_gradient_volume_plan()
        if any(n.get("unresolved_parents") for n in self.nodes):
            bad = [{"id": n["id"], "operation": n["operation"],
                    "unresolved": n.get("unresolved_parents")} for n in self.nodes if n.get("unresolved_parents")]
            self._release_all("graph_build_error")
            raise _err("capture_graph_error", "captured operation references an unresolved parent address",
                       status=500, reason="capture_graph_error", nodes=bad[:8])

        # reverse order = reverse forward construction order (root is last built)
        self.reverse_order = list(range(len(self.nodes) - 1, -1, -1))
        if not self.reverse_order:
            self._release_all("empty_graph")
            raise _err("empty_graph", "no differentiable boundaries were captured", status=409, reason="empty_graph")
        self.root_id = self.reverse_order[0]
        self.total_steps = len(self.reverse_order)
        self.progress_cursor = 0
        total_loss_t = self.raw.get("total_loss_tensor")
        if not isinstance(total_loss_t, torch.Tensor):
            self._release_all("no_loss_tensor")
            raise _err("no_loss_tensor", "loss bundle did not return a differentiable total loss tensor",
                       status=409, reason="no_loss_tensor")
        self._total_loss_tensor = total_loss_t
        self.adjoints: dict[int, torch.Tensor] = {self.root_id: torch.ones_like(total_loss_t)}
        self.incoming: dict[int, list[dict[str, Any]]] = {}
        self.param_grads: dict[str, torch.Tensor] = {}
        for c in self.tracked_groups:
            g = by_can[c]
            t = g["tensor"]
            self.param_grads[c] = torch.zeros(tuple(t.shape), dtype=t.dtype, device=t.device)
        self.param_stats: dict[str, dict[str, Any]] = {}
        for c in self.tracked_groups:
            g = by_can[c]
            self.param_stats[c] = _zero_summary(g["shape"], g["dtype"])
        self.param_branches: dict[str, list[dict[str, Any]]] = {c: [] for c in self.tracked_groups}
        self.volume_rows: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.warning_counts: dict[str, int] = {}
        self.saturation_records: list[dict[str, Any]] = []
        self.edit_stack: list[dict[str, Any]] = []
        self.reference_check: dict[str, Any] | None = None
        self.labels = {
            "authoritative": "loss, logits, saved forward values, upstream adjoints, local VJP contractions, branch sums and accumulated gradients are computed in Python/PyTorch",
            "true_execution": "forward tensors are captured from the executed pass; reverse steps execute real local VJP contractions and accumulate real adjoints",
            "derived": "stats, previews, norm summaries, saturation fractions, warnings and formula checks are derived displays of computed tensors",
            "sampled": "train-mode dropout masks come from the local seeded generator; eval mode consumes no RNG",
            "non_mutating": "the live model weights, requires_grad flags, .grad buffers and global RNG are never modified; no optimizer update is ever applied",
            "bounded": "previews are capped; no full Jacobian is ever materialised; local VJPs recompute one bounded op expression at a time",
        }
        self.live_fingerprint_after = self._fingerprint_live()

    # ------------------------------------------------------------- meta helpers
    def _fingerprint_live(self) -> str:
        if self.live_model_ref is not None:
            m = self.live_model_ref()
            if m is not None:
                h = hashlib.sha256()
                for k in sorted(m.W.keys()):
                    t = m.W[k].detach().to("cpu")
                    h.update(str(k).encode())
                    h.update(str(tuple(t.shape)).encode())
                    h.update(str(t.dtype).encode())
                    n = int(t.numel())
                    if n <= 20000:
                        h.update(t.contiguous().numpy().tobytes())
                    else:
                        flat = t.reshape(-1)
                        idx = torch.linspace(0, n - 1, steps=min(4096, n)).long().clamp_(0, n - 1)
                        h.update(flat[idx].contiguous().numpy().tobytes())
                return "sha256:" + h.hexdigest()[:32]
        return self.live_fingerprint

    def _touch(self) -> None:
        self.last_used = time.time()

    @property
    def is_terminal(self) -> bool:
        return self.status in ("cancelled", "expired", "failed")

    def _public_node(self, node: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": int(node["id"]),
            "operation": node["operation"],
            "label": node.get("label") or node["operation"],
            "kind": node.get("kind"),
            "category": node.get("category"),
            "tags": list(node.get("tags") or []),
            "source": node.get("source_kind"),
            "forward_index": node.get("forward_index"),
            "example_index": node.get("example_index"),
            "slot": int(node.get("slot", -1)),
            "source_layer": int(node.get("source_layer", -1)),
            "occurrence": int(node.get("occurrence", 0)),
            "shape": list(node.get("shape") or []),
            "axes": list(node.get("axes") or []),
            "dtype": node.get("dtype"),
            "address": node.get("address"),
            "parents": [
                {"id": int(pid), "operation": self.nodes[pid]["operation"],
                 "layer": int(self.nodes[pid].get("source_layer", -1)),
                 "slot": int(self.nodes[pid].get("slot", -1))}
                for pid in node.get("parent_ids", [])
            ],
            "params": [
                {"role": p.get("role"), "key": p.get("key"), "param": p.get("canonical"),
                 "aliases": list(self.group_info["by_canonical"].get(p.get("canonical"), {}).get("aliases") or [])}
                for p in (node.get("param_entries") or [])
            ],
            "frozen": any(p.get("canonical") in self.frozen_groups for p in (node.get("param_entries") or [])),
        }

    def graph_public(self) -> list[dict[str, Any]]:
        return [self._public_node(n) for n in self.nodes]

    def _node_static_meta(self, node: Mapping[str, Any]) -> dict[str, Any]:
        out = self._public_node(node)
        out["details"] = copy.deepcopy(node.get("details"))
        out["loss_meta"] = copy.deepcopy(node.get("loss_meta"))
        return out

    # ---------------------------------------------------------- graph building
    def _build_nodes(self) -> None:
        model = self.shadow
        group_info = self.group_info
        name_to_can = group_info["name_to_canonical"]
        W = shadow_W = getattr(model, "W", {})
        raw_segments = list(self.raw.get("segments") or [])
        if not raw_segments:
            raise _err("empty_batch_policy", "no included target token contributes to the loss; no backward trace exists",
                       status=409, reason="empty_batch")
        records_by_fwd = self.capture.by_forward
        self.node_by_key: dict[str, int] = {}
        self.param_keys_by_node: dict[int, list[dict[str, Any]]] = {}
        seg_sum_node_ids: list[int] = []
        for rawseg in raw_segments:
            fwd = int(rawseg["forward_index"])
            recs = list(records_by_fwd.get(fwd) or [])
            if not recs:
                raise _err("capture_missing", f"no forward boundaries were captured for segment {fwd}",
                           status=500, reason="capture_missing")
            ctx = self.capture.contexts.get(fwd) or {}
            addr_lookup: dict[str, int | None] = {}
            logits_node_id: int | None = None
            for rec in recs:
                op = str(rec["operation"])
                tensor = rec.get("tensor")
                if not isinstance(tensor, torch.Tensor):
                    continue
                if op in SKIP_NO_GRAD:
                    if rec.get("address"):
                        addr_lookup[str(rec["address"])] = None
                    continue
                parent_candidates = list(rec.get("input_parents") or ())
                parent_ids: list[int] = []
                unresolved: list[str] = []
                for pa in parent_candidates:
                    if not pa:
                        continue
                    if pa not in addr_lookup:
                        unresolved.append(str(pa))
                    else:
                        pid = addr_lookup[pa]
                        if pid is not None and pid not in parent_ids:
                            parent_ids.append(pid)
                        elif pid is not None:
                            parent_ids.append(pid)
                # identity alias: same tensor object as the single canonical parent
                if not rec.get("extra") and len(parent_ids) == 1 and self.nodes[parent_ids[0]]["tensor"] is tensor:
                    if rec.get("address"):
                        addr_lookup[str(rec["address"])] = parent_ids[0]
                    if logits_node_id is None and op == "logits":
                        logits_node_id = parent_ids[0]
                    continue
                if not (tensor.is_floating_point() or tensor.requires_grad):
                    if rec.get("address"):
                        addr_lookup[str(rec["address"])] = None
                    continue
                category = CATEGORY_BY_OP.get(op, "other")
                tags = []
                if category in ("embedding", "norm", "rotary", "attention", "activation", "mlp", "dropout", "residual", "readout"):
                    tags.append(category)
                if op in ("softmax", "mask_apply", "scores"):
                    tags.append("attention")
                if op in ("gate_activation", "mlp_product"):
                    tags.append("activation")
                if op in ("attn_add", "mlp_add"):
                    tags.append("residual")
                if op.endswith("_dropout"):
                    tags.append("dropout")
                node: dict[str, Any] = {
                    "id": len(self.nodes),
                    "kind": "dropout" if op.endswith("_dropout") else "op",
                    "operation": op,
                    "label": LABEL_BY_OP.get(op, op),
                    "category": category,
                    "tags": tags,
                    "source_kind": "true_executed_forward_boundary",
                    "forward_index": fwd,
                    "example_index": rawseg.get("example_index"),
                    "slot": int(rec.get("slot", -1)),
                    "source_layer": int(rec.get("source_layer", -1)),
                    "occurrence": int(rec.get("occurrence", 0)),
                    "axes": list(rec.get("axes") or []),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "address": rec.get("address"),
                    "details": copy.deepcopy(rec.get("details")),
                    "tensor": tensor,
                    "parent_ids": parent_ids,
                    "unresolved_parents": unresolved,
                    "annotations": dict(rec.get("annotations") or {}),
                    "forward_sequence": rec.get("sequence"),
                    "param_entries": [],
                    "saved": {},
                    "output_summary": None,
                    "extra_forward_context": ctx if op == "embed" else None,
                }
                if op == "embed":
                    node["saved"]["input_ids"] = list(ctx.get("input_ids") or [])
                if rec.get("extra"):
                    node["saved"]["dropout_mask"] = rec.get("annotations", {}).get("dropout_mask")
                # param keys
                pkeys = self._param_keys_for_op(model, node, W)
                entries = []
                for role, key in pkeys:
                    if key is None:
                        continue
                    can = name_to_can.get(str(key))
                    if can is None:
                        if role == "weight":
                            raise _err("capture_graph_error", f"parameter key {key!r} for {op} is missing from the shadow weights",
                                       status=500, reason="missing_param_key", operation=op, key=str(key))
                        continue
                    entries.append({"role": role, "key": str(key), "canonical": can})
                node["param_entries"] = entries
                if any(self.group_info["by_canonical"].get(e["canonical"], {}).get("shared") for e in entries):
                    node["tags"].append("shared_weight")
                if any(e["canonical"] in self.frozen_groups for e in entries):
                    node["tags"].append("frozen_parameter")
                if entries:
                    node["tags"].append("has_parameter")
                nid = len(self.nodes)
                node["id"] = nid
                self.nodes.append(node)
                if rec.get("address"):
                    addr_lookup[str(rec["address"])] = nid
                if op == "logits":
                    logits_node_id = nid
            if logits_node_id is None:
                raise _err("capture_graph_error", f"no logits boundary captured for segment {fwd}",
                           status=500, reason="missing_logits_boundary")
            # loss reduction boundaries for this segment
            rows_t = rawseg["rows_t"]
            used_positions = [int(x) for x in rawseg["used_positions"]]
            row_select_id = len(self.nodes)
            self.nodes.append({
                "id": row_select_id, "kind": "row_select", "operation": "row_select",
                "label": LABEL_BY_OP["row_select"], "category": "loss",
                "tags": ["loss"], "source_kind": "loss_reduction",
                "forward_index": fwd, "example_index": rawseg.get("example_index"),
                "slot": -1, "source_layer": -1, "occurrence": 0,
                "axes": ["selected_token", "vocab"], "shape": list(rows_t.shape),
                "dtype": str(rows_t.dtype), "address": None, "details": None,
                "tensor": rows_t, "parent_ids": [logits_node_id], "unresolved_parents": [],
                "annotations": {}, "param_entries": [],
                "saved": {"used_positions": used_positions, "p0": int(rawseg.get("p0", 0))},
                "output_summary": None,
                "loss_meta": {"p0": int(rawseg.get("p0", 0)), "used_positions": used_positions,
                              "abs_positions": list(rawseg.get("abs_positions") or [])},
            })
            token_terms_id = len(self.nodes)
            smoothed = rawseg["smoothed_nll_t"]
            self.nodes.append({
                "id": token_terms_id, "kind": "token_terms", "operation": "token_terms",
                "label": LABEL_BY_OP["token_terms"], "category": "loss",
                "tags": ["loss", "softmax_cross_entropy"], "source_kind": "loss_reduction",
                "forward_index": fwd, "example_index": rawseg.get("example_index"),
                "slot": -1, "source_layer": -1, "occurrence": 0,
                "axes": ["selected_token"], "shape": list(smoothed.shape),
                "dtype": str(smoothed.dtype), "address": None, "details": None,
                "tensor": smoothed, "parent_ids": [row_select_id], "unresolved_parents": [],
                "annotations": {}, "param_entries": [],
                "saved": {
                    "rows_t": rows_t, "labels_t": rawseg["labels_t"],
                    "weights_t": rawseg["weights_t"], "smoothing": float(rawseg.get("smoothing", 0.0)),
                    "objective": rawseg.get("objective"),
                },
                "output_summary": None,
                "loss_meta": {
                    "labels": list(rawseg.get("labels") or []),
                    "weights": list(rawseg.get("weights") or []),
                    "smoothing": float(rawseg.get("smoothing", 0.0)),
                    "objective": rawseg.get("objective"),
                    "derivative_formula": "d smoothed_nll_i / d logits_i = (1 - eps) * (softmax(z_i) - onehot(label_i)) + eps * (softmax(z_i) - 1/V)",
                },
            })
            seg_sum_id = len(self.nodes)
            seg_sum = rawseg["seg_sum_t"]
            self.nodes.append({
                "id": seg_sum_id, "kind": "segment_sum", "operation": "segment_sum",
                "label": LABEL_BY_OP["segment_sum"], "category": "loss",
                "tags": ["loss", "reduction"], "source_kind": "loss_reduction",
                "forward_index": fwd, "example_index": rawseg.get("example_index"),
                "slot": -1, "source_layer": -1, "occurrence": 0,
                "axes": ["scalar"], "shape": list(seg_sum.shape), "dtype": str(seg_sum.dtype),
                "address": None, "details": None, "tensor": seg_sum,
                "parent_ids": [token_terms_id], "unresolved_parents": [],
                "annotations": {}, "param_entries": [],
                "saved": {"weights_t": rawseg["weights_t"]},
                "output_summary": None,
                "loss_meta": {"weights": list(rawseg.get("weights") or []),
                              "denominator": float(rawseg.get("denominator", 0.0))},
            })
            seg_sum_node_ids.append(seg_sum_id)
        numerator_t = self.raw.get("numerator_tensor")
        main_loss_t = self.raw.get("main_loss_tensor")
        aux_t = self.raw.get("aux_weighted_tensor")
        total_loss_t = self.raw.get("total_loss_tensor")
        if not isinstance(numerator_t, torch.Tensor) or not isinstance(main_loss_t, torch.Tensor) or not isinstance(total_loss_t, torch.Tensor):
            raise _err("no_loss_tensor", "loss bundle did not expose differentiable reduction tensors",
                       status=409, reason="no_loss_tensor")
        denominator = float(self.raw.get("denominator", 0.0) or 0.0)
        numerator_id = len(self.nodes)
        self.nodes.append({
            "id": numerator_id, "kind": "loss_numerator", "operation": "loss_numerator",
            "label": LABEL_BY_OP["loss_numerator"], "category": "loss", "tags": ["loss", "reduction"],
            "source_kind": "loss_reduction", "forward_index": None, "example_index": None,
            "slot": -1, "source_layer": -1, "occurrence": 0, "axes": ["scalar"],
            "shape": list(numerator_t.shape), "dtype": str(numerator_t.dtype),
            "address": None, "details": None, "tensor": numerator_t,
            "parent_ids": list(seg_sum_node_ids), "unresolved_parents": [],
            "annotations": {}, "param_entries": [], "saved": {},
            "output_summary": None,
            "loss_meta": {"denominator": denominator, "segment_count": len(seg_sum_node_ids)},
        })
        main_id = len(self.nodes)
        self.nodes.append({
            "id": main_id, "kind": "loss_mean", "operation": "loss_mean",
            "label": LABEL_BY_OP["loss_mean"], "category": "loss", "tags": ["loss", "reduction"],
            "source_kind": "loss_reduction", "forward_index": None, "example_index": None,
            "slot": -1, "source_layer": -1, "occurrence": 0, "axes": ["scalar"],
            "shape": list(main_loss_t.shape), "dtype": str(main_loss_t.dtype),
            "address": None, "details": None, "tensor": main_loss_t,
            "parent_ids": [numerator_id], "unresolved_parents": [],
            "annotations": {}, "param_entries": [], "saved": {},
            "output_summary": None,
            "loss_meta": {"denominator": denominator, "formula": "main_loss = numerator / denominator"},
        })
        total_parents = [main_id]
        if isinstance(aux_t, torch.Tensor):
            aux_id = len(self.nodes)
            self.nodes.append({
                "id": aux_id, "kind": "auxiliary_loss", "operation": "auxiliary_loss",
                "label": LABEL_BY_OP["auxiliary_loss"], "category": "loss",
                "tags": ["loss", "auxiliary"], "source_kind": "loss_reduction",
                "forward_index": None, "example_index": None, "slot": -1,
                "source_layer": -1, "occurrence": 0, "axes": ["scalar"],
                "shape": list(aux_t.shape), "dtype": str(aux_t.dtype), "address": None,
                "details": None, "tensor": aux_t, "parent_ids": [], "unresolved_parents": [],
                "annotations": {}, "param_entries": [], "saved": {}, "output_summary": None,
                "loss_meta": {"note": "auxiliary auxiliary loss branch; no per-op boundary decomposition"},
            })
            total_parents.append(aux_id)
        total_id = len(self.nodes)
        self.nodes.append({
            "id": total_id, "kind": "loss_total", "operation": "loss_total",
            "label": LABEL_BY_OP["loss_total"], "category": "loss", "tags": ["loss", "reduction"],
            "source_kind": "loss_reduction", "forward_index": None, "example_index": None,
            "slot": -1, "source_layer": -1, "occurrence": 0, "axes": ["scalar"],
            "shape": list(total_loss_t.shape), "dtype": str(total_loss_t.dtype),
            "address": None, "details": None, "tensor": total_loss_t,
            "parent_ids": total_parents, "unresolved_parents": [],
            "annotations": {}, "param_entries": [], "saved": {}, "output_summary": None,
            "loss_meta": {"formula": "total_loss = main_loss + aux_weighted_sum" if isinstance(aux_t, torch.Tensor) else "total_loss = main_loss"},
        })

    def _param_keys_for_op(self, model: Any, node: Mapping[str, Any],
                           W: Mapping[str, torch.Tensor]) -> list[tuple[str, str | None]]:
        op = str(node["operation"])
        li = int(node.get("source_layer", -1))
        if op == "embed":
            return [("weight", model.embed_weight_key())]
        if op == "input_norm":
            keys = [("weight", model.norm_gain_key(li, "pre"))]
            b = model.norm_bias_key(li, "pre")
            if b in W:
                keys.append(("bias", b))
            return keys
        if op == "post_attention_norm":
            keys = [("weight", model.norm_gain_key(li, "mid"))]
            b = model.norm_bias_key(li, "mid")
            if b in W:
                keys.append(("bias", b))
            return keys
        if op == "final_norm":
            keys = [("weight", model.final_norm_weight_key())]
            b = model.final_norm_bias_key()
            if b in W:
                keys.append(("bias", b))
            return keys
        if op in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            wk = model.projection_weight_key(li, op)
            keys = [("weight", wk)]
            bk = model.projection_bias_key(li, op)
            if bk in W:
                keys.append(("bias", bk))
            return keys
        if op == "logits":
            uk = model.unembed_weight_key(W)
            keys = [("weight", uk)]
            if "lm_head.bias" in W:
                keys.append(("bias", "lm_head.bias"))
            return keys
        return []

    def _prepare_nodes(self) -> None:
        # summaries of executed outputs (also serves as saved-input display)
        for node in self.nodes:
            t = node.get("tensor")
            node["output_summary"] = _tensor_summary(t)
            node["tags"] = list(dict.fromkeys(node.get("tags") or []))
            if node.get("kind") == "dropout":
                node["saved"]["dropout_mask_summary"] = _mask_summary(node["saved"].get("dropout_mask"))
            if node.get("operation") in ("rope_q", "rope_k"):
                cos = node.get("annotations", {}).get("rope_cos")
                sin = node.get("annotations", {}).get("rope_sin")
                node["saved"]["rope_cos_summary"] = _tensor_summary(cos) if isinstance(cos, torch.Tensor) else None
                node["saved"]["rope_sin_summary"] = _tensor_summary(sin) if isinstance(sin, torch.Tensor) else None
            if node.get("operation") == "token_terms":
                node["saved"]["rows_summary"] = _tensor_summary(node["saved"].get("rows_t"))
            if node.get("operation") == "row_select":
                pst = node["saved"].get("used_positions") or []
                node["saved"]["used_positions"] = [int(x) for x in pst]
            if node.get("operation") == "embed":
                ids = node["saved"].get("input_ids") or []
                tok = self.tok
                tokens = []
                for tid in ids:
                    try:
                        info = LOSSMOD.token_text(tok, int(tid))
                    except Exception:
                        info = {"id": int(tid), "piece": str(tid), "text": str(tid)}
                    tokens.append({"id": int(tid), **{k: info.get(k) for k in ("piece", "text", "special")}})
                node["saved"]["tokens"] = tokens

    # ------------------------------------------------- gradient volume plan/data
    def _init_gradient_volume_plan(self) -> None:
        """Plan fixed, comparable sampled axes for residual-adjoint volume cells.

        Only node metadata and sampling indices are planned here; cell values
        are extracted exclusively when a matching reverse step actually runs.
        """
        fwd_tokens: dict[int, list[dict[str, Any]]] = {}
        if self.capture is not None:
            for fwd, ctx in self.capture.contexts.items():
                ids = list(ctx.get("input_ids") or [])
                toks: list[dict[str, Any]] = []
                for i, tid in enumerate(ids):
                    try:
                        info = LOSSMOD.token_text(self.tok, int(tid))
                    except Exception:
                        info = {"id": int(tid), "piece": str(tid), "text": str(tid), "special": False}
                    toks.append({
                        "index": int(i), "token_id": int(tid),
                        "piece": info.get("piece"), "text": info.get("text"),
                        "special": bool(info.get("special")),
                    })
                fwd_tokens[int(fwd)] = toks
        self.forward_tokens = fwd_tokens
        hidden = int(getattr(self.shadow, "d", 0) or 0)
        candidates: list[dict[str, Any]] = []
        for n in self.nodes:
            if n.get("kind") != "op" or n.get("operation") not in VOLUME_OPS:
                continue
            shp = list(n.get("shape") or [])
            if len(shp) != 3 or int(shp[0]) != 1:
                continue
            if hidden and int(shp[2]) != hidden:
                continue
            if not isinstance(n.get("tensor"), torch.Tensor):
                continue
            candidates.append(n)
        total = len(candidates)
        if total > MAX_VOLUME_ROWS:
            idxs = sorted({int(round(i * (total - 1) / max(1, MAX_VOLUME_ROWS - 1))) for i in range(MAX_VOLUME_ROWS)})
            chosen = [candidates[i] for i in idxs]
            row_policy = f"uniformly sampled {len(chosen)} of {total} residual boundaries (fixed by forward node order)"
        else:
            chosen = candidates
            row_policy = f"all {total} residual boundaries (a row appears only after its reverse step executes)"
        max_t = 0
        for n in chosen:
            toks = fwd_tokens.get(int(n.get("forward_index") or 0)) or []
            max_t = max(max_t, len(toks), int((n.get("shape") or [0, 0, 0])[1]))
        hidden_sizes = {int((n.get("shape") or [0, 0, hidden])[2]) for n in chosen}
        d = int(next(iter(hidden_sizes))) if len(hidden_sizes) == 1 else int(hidden)
        if max_t <= MAX_VOLUME_TOKENS:
            token_indices = list(range(max_t))
            token_policy = f"all {max_t} token positions"
        elif max_t > 0:
            count = MAX_VOLUME_TOKENS
            token_indices = sorted({int(round(i * (max_t - 1) / max(1, count - 1))) for i in range(count)})
            token_policy = (f"uniformly sampled {len(token_indices)} of {max_t} token positions "
                            f"(fixed exact indices {token_indices}; not all positions)")
        else:
            token_indices = []
            token_policy = "no token positions"
        if d <= MAX_VOLUME_CHANNELS and d > 0:
            channel_indices = list(range(d))
            channel_policy = f"all {d} hidden channels"
        elif d > 0:
            count = MAX_VOLUME_CHANNELS
            channel_indices = sorted({int(round(i * (d - 1) / max(1, count - 1))) for i in range(count)})
            channel_policy = (f"uniformly sampled {len(channel_indices)} of {d} hidden channels "
                              f"(fixed exact channel indices {channel_indices}; not all channels)")
        else:
            channel_indices = []
            channel_policy = "no hidden channel axis"
        self.volume_plan: dict[str, Any] = {
            "candidate_node_ids": {int(n["id"]) for n in chosen},
            "candidates_total": int(total),
            "rows_planned": int(len(chosen)),
            "hidden_size": int(d),
            "max_tokens": int(max_t),
            "token_indices": token_indices,
            "token_policy": token_policy,
            "channel_indices": channel_indices,
            "channel_policy": channel_policy,
            "row_policy": row_policy,
            "row_ops": list(VOLUME_OPS),
        }

    def _extract_volume_row(self, node: Mapping[str, Any], adj: torch.Tensor,
                            step_id: int, *, pre_edited: bool = False) -> dict[str, Any] | None:
        """Extract bounded exact signed cells from an already-executed adjoint step."""
        plan = getattr(self, "volume_plan", None) or {}
        if int(node["id"]) not in set(plan.get("candidate_node_ids") or ()):
            return None
        d = int(plan.get("hidden_size") or 0)
        if (not isinstance(adj, torch.Tensor) or adj.dim() != 3 or int(adj.shape[0]) != 1
                or (d and int(adj.shape[2]) != d)):
            return None
        token_indices = list(plan.get("token_indices") or [])
        channel_indices = list(plan.get("channel_indices") or [])
        T = int(adj.shape[1])
        D = int(adj.shape[2])
        t_adj = adj.detach().to("cpu")
        fwd_tokens = self.forward_tokens.get(int(node.get("forward_index") or 0)) or []
        tokens: list[dict[str, Any] | None] = []
        cells: list[list[Any]] = []
        for ti_pos, t_idx in enumerate(token_indices):
            if int(t_idx) >= T:
                tokens.append(None)
                continue
            base = fwd_tokens[int(t_idx)] if int(t_idx) < len(fwd_tokens) else None
            if base is None:
                tokens.append({"index": int(t_idx), "token_id": None, "piece": f"#{t_idx}",
                               "text": f"position {t_idx}", "special": False})
            else:
                tokens.append({
                    "index": int(t_idx), "token_id": int(base["token_id"]),
                    "piece": base.get("piece"), "text": base.get("text"),
                    "special": bool(base.get("special")),
                })
            for ci_pos, c_idx in enumerate(channel_indices):
                if int(c_idx) >= D:
                    continue
                val = float(t_adj[0, int(t_idx), int(c_idx)].item())
                if math.isfinite(val):
                    value: float | None = val
                    exact = repr(val)
                else:
                    value = None
                    exact = "nan" if math.isnan(val) else ("inf" if val > 0 else "-inf")
                cells.append([int(ti_pos), int(ci_pos), value, exact])
        row_index = len(self.volume_rows)
        source_layer = int(node.get("source_layer", -1))
        slot = int(node.get("slot", -1))
        occurrence = int(node.get("occurrence", 0))
        label = f"step #{step_id} · {node['operation']} · L{source_layer} / slot {slot} occ {occurrence}"
        if pre_edited:
            label += " · pre-adjoint edit"
        row: dict[str, Any] = {
            "row_index": int(row_index),
            "step_id": int(step_id),
            "node_id": int(node["id"]),
            "operation": str(node["operation"]),
            "source_layer": source_layer,
            "slot": slot,
            "occurrence": occurrence,
            "forward_index": int(node.get("forward_index") or 0),
            "pre_edited": bool(pre_edited),
            "label": label,
            "tokens": tokens,
            "cells": cells,
        }
        self.volume_rows.append(row)
        return row

    def _gradient_volume_public(self) -> dict[str, Any]:
        plan = getattr(self, "volume_plan", None) or {}
        rows = list(getattr(self, "volume_rows", None) or [])
        token_indices = list(plan.get("token_indices") or [])
        channel_indices = list(plan.get("channel_indices") or [])
        rows_public = copy.deepcopy(rows)
        cells_count = 0
        nonfinite = 0
        max_abs = 0.0
        signed_sum = 0.0
        pos = neg = zero = 0
        for r in rows:
            for c in r.get("cells") or []:
                if len(c) < 3:
                    continue
                val = c[2]
                if val is None:
                    nonfinite += 1
                    continue
                v = float(val)
                if not math.isfinite(v):
                    nonfinite += 1
                    continue
                cells_count += 1
                signed_sum += v
                av = abs(v)
                if av > max_abs:
                    max_abs = av
                if v > 0:
                    pos += 1
                elif v < 0:
                    neg += 1
                else:
                    zero += 1
        planned = int(plan.get("rows_planned", 0) or 0)
        total_candidates = int(plan.get("candidates_total", planned) or 0)
        reason = None
        if not rows:
            reason = "no_computed_residual_boundaries_yet" if planned > 0 else "no_residual_boundaries"
        return {
            "ok": True,
            "schema": GRADIENT_VOLUME_SCHEMA,
            "version": GRADIENT_VOLUME_VERSION,
            "available": len(rows) > 0,
            "reason": reason,
            "axes": {
                "token": {
                    "name": "token position",
                    "values": [{"index": int(i), "label": f"pos {i}"} for i in token_indices],
                    "policy": plan.get("token_policy"),
                    "sampled": len(token_indices) < int(plan.get("max_tokens", len(token_indices)) or 0),
                    "max_positions": int(plan.get("max_tokens", len(token_indices)) or 0),
                },
                "reverse_boundary": {
                    "name": "reverse layer/slot boundary",
                    "values": [
                        {
                            "row_index": int(r["row_index"]), "step_id": int(r["step_id"]),
                            "node_id": int(r["node_id"]), "operation": r["operation"],
                            "source_layer": int(r["source_layer"]), "slot": int(r["slot"]),
                            "occurrence": int(r["occurrence"]), "pre_edited": bool(r.get("pre_edited")),
                            "label": r["label"],
                        }
                        for r in rows
                    ],
                    "policy": plan.get("row_policy"),
                    "planned_rows": planned,
                    "computed_rows": len(rows),
                    "sampled": planned < total_candidates,
                    "candidate_total": total_candidates,
                },
                "channel": {
                    "name": "hidden channel",
                    "values": [{"channel": int(c), "label": f"ch {c}"} for c in channel_indices],
                    "policy": plan.get("channel_policy"),
                    "sampled": len(channel_indices) < int(plan.get("hidden_size", len(channel_indices)) or 0),
                    "hidden_size": int(plan.get("hidden_size", len(channel_indices)) or 0),
                },
            },
            "rows": rows_public,
            "totals": {
                "rows_computed": len(rows),
                "rows_planned": planned,
                "cells_computed": cells_count,
                "nonfinite_cells": nonfinite,
                "max_abs": max_abs if cells_count else None,
                "signed_sum": signed_sum if cells_count else None,
                "positive_cells": pos,
                "negative_cells": neg,
                "zero_cells": zero,
                "cell_axes_order": ["token_axis_index", "channel_axis_index", "value", "exact"],
            },
            "bounds": {
                "rows": [len(rows), planned],
                "tokens": [len(token_indices), int(plan.get("max_tokens", len(token_indices)) or 0)],
                "channels": [len(channel_indices), int(plan.get("hidden_size", len(channel_indices)) or 0)],
            },
            "labels": {
                "authoritative": "cell values are exact signed upstream-adjoint entries from already-executed residual boundary steps (embed / attn_add / mlp_add) computed in Python/PyTorch",
                "true_execution": "rows/cells are extracted only when the reverse step executes; unexecuted boundaries are absent, never inferred, replayed or computed on demand by the volume",
                "derived": "axis lists, totals, sign counts and sampling policies are derived summaries; each cell carries its exact raw value string",
                "sampling": f"rows: {plan.get('row_policy') or 'none'} · tokens: {plan.get('token_policy') or 'none'} · channels: {plan.get('channel_policy') or 'none'}",
                "comparable_axes": "the same fixed hidden-channel sample and token positions are used for every residual boundary so adjoints are comparable across depth/slot/token/channel",
                "no_graph_retention": "only bounded numeric cells and metadata are retained; no tensor or autograd graph references are stored in the volume",
                "pre_edit": "a cell extracted after a pre-accumulation adjoint edit reflects the edited executed adjoint and is tagged pre_edited",
            },
            "limits": {
                "max_rows": MAX_VOLUME_ROWS,
                "max_tokens": MAX_VOLUME_TOKENS,
                "max_channels": MAX_VOLUME_CHANNELS,
            },
            "bound_to": {
                "trace_id": self.trace_id,
                "model_revision": int(self.model_revision),
                "plan_revision": self.binding.get("plan_revision"),
                "binding_fingerprint": self.binding.get("binding_fingerprint"),
                "tokenizer_fingerprint": self.binding.get("tokenizer_fingerprint"),
                "trace_revision": int(self.revision),
            },
        }

    # -------------------------------------------------------------- public info
    def _groups_public(self) -> list[dict[str, Any]]:
        out = []
        by_can = self.group_info["by_canonical"]
        for g in self.group_info["groups"]:
            can = g["canonical"]
            tracked = can in self.tracked_groups
            frozen = can in self.frozen_groups
            st = self.param_stats.get(can) or _zero_summary(g["shape"], g["dtype"])
            out.append({
                "param": can,
                "name": can,
                "aliases": list(g["aliases"]),
                "shape": list(g["shape"]),
                "numel": int(g["numel"]),
                "bytes": int(g["bytes"]),
                "layer": int(g["layer"]),
                "kind": g["kind"],
                "shared_aliases": bool(g["shared_aliases"]),
                "shared": bool(g.get("shared")),
                "tied_shared": bool(g.get("tied_shared")),
                "tracked": bool(tracked),
                "frozen": bool(frozen),
                "accumulated": bool(tracked and not frozen),
                "gradient": copy.deepcopy(st),
                "uses": len(self.param_branches.get(can) or []),
            })
        return out

    def _layers_summary(self) -> list[dict[str, Any]]:
        layers: dict[int, list[dict[str, Any]]] = {}
        for g in self._groups_public():
            layers.setdefault(int(g["layer"]), []).append(g)
        out = []
        for layer in sorted(layers.keys()):
            items = layers[layer]
            grad_norm_sq = 0.0
            all_finite = True
            for it in items:
                if it["tracked"] and not it["frozen"]:
                    st = it["gradient"]
                    if st.get("finite") and st.get("l2") is not None:
                        grad_norm_sq += float(st["l2"]) ** 2
                    else:
                        all_finite = False
            norm = math.sqrt(grad_norm_sq) if all_finite else None
            signed_sum = sum(float(it["gradient"].get("signed_sum") or 0.0)
                             for it in items if it["tracked"] and not it["frozen"])
            warnings = []
            if norm is not None:
                if norm == 0.0 and any(it["uses"] > 0 for it in items):
                    warnings.append({"code": "layer_vanishing", "severity": "warning",
                                     "message": f"layer {layer} has zero accumulated gradient norm"})
                if norm >= EXPLODE_THRESHOLD:
                    warnings.append({"code": "layer_exploding", "severity": "error",
                                     "message": f"layer {layer} accumulated gradient norm {norm:.4g} exceeds {EXPLODE_THRESHOLD:g}"})
            if not all_finite:
                warnings.append({"code": "layer_nonfinite", "severity": "error",
                                 "message": f"layer {layer} contains a non-finite accumulated gradient"})
            out.append({
                "layer": int(layer),
                "label": "embeddings / global" if layer < 0 else f"layer {layer}",
                "grad_norm": norm,
                "signed_sum": signed_sum,
                "all_finite": all_finite,
                "params": [
                    {
                        "param": it["param"], "aliases": it["aliases"], "shape": it["shape"],
                        "tracked": it["tracked"], "frozen": it["frozen"], "uses": it["uses"],
                        "grad_norm": it["gradient"].get("l2"),
                        "signed_sum": it["gradient"].get("signed_sum"),
                        "max_abs": it["gradient"].get("max_abs"),
                    }
                    for it in items
                ],
                "warnings": warnings,
            })
        return out

    def _inspection_index(self) -> dict[str, Any]:
        groups = self._groups_public()
        shared = [g for g in groups if g.get("shared") or g["kind"] == "embedding" or g["kind"] == "readout"]
        frozen = [g for g in groups if g["frozen"]]
        node_tags: dict[str, list[int]] = {}
        for n in self.nodes:
            for tag in n.get("tags") or []:
                node_tags.setdefault(str(tag), []).append(int(n["id"]))
        return {
            "categories": {
                k: {"node_ids": node_tags.get(k, []), "count": len(node_tags.get(k, []))}
                for k in ("embedding", "norm", "rotary", "attention", "activation", "dropout", "residual", "mlp", "readout", "loss")
            },
            "shared_weights": [
                {"param": g["param"], "aliases": g["aliases"], "kind": g["kind"],
                 "uses": g["uses"], "gradient": g["gradient"]}
                for g in shared
            ],
            "frozen_parameters": frozen,
            "note": "category counts index captured/constructed boundaries; shared_weights and frozen_parameters index parameter groups",
        }

    def _next_node(self) -> dict[str, Any] | None:
        if self.status != "paused":
            return None
        if self.progress_cursor >= self.total_steps:
            return None
        return self.nodes[self.reverse_order[self.progress_cursor]]

    def _steps_summaries(self) -> list[dict[str, Any]]:
        out = []
        for h in self.history:
            out.append({
                "step_id": h["step_id"],
                "node_id": h["node"]["id"],
                "operation": h["node"]["operation"],
                "label": h["node"]["label"],
                "category": h["node"]["category"],
                "source_layer": h["node"]["source_layer"],
                "slot": h["node"]["slot"],
                "occurrence": h["node"]["occurrence"],
                "shape": h["node"]["shape"],
                "adjoint_l2": h.get("upstream_adjoint", {}).get("l2"),
                "adjoint_signed_sum": h.get("upstream_adjoint", {}).get("signed_sum"),
                "adjoint_max_abs": h.get("upstream_adjoint", {}).get("max_abs"),
                "param_grads": [
                    {"param": p.get("param"), "norm": (p.get("contribution") or {}).get("l2"),
                     "signed_sum": (p.get("contribution") or {}).get("signed_sum"),
                     "accumulated": p.get("accumulated")}
                    for p in (h.get("parameter_contributions") or [])
                ],
                "warnings": [w.get("code") for w in (h.get("warnings") or [])],
                "edited_pre": bool(h.get("pre_accumulation_edits")),
            })
        return out

    def _edits_public(self) -> list[dict[str, Any]]:
        return [self._edit_public(e) for e in self.edit_stack]

    def _edit_public(self, e: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "edit_id": e.get("edit_id"),
            "scope": e.get("scope"),
            "operation": e.get("operation"),
            "value": e.get("value"),
            "region": copy.deepcopy(e.get("region")),
            "boundary_id": e.get("boundary_id"),
            "node_id": e.get("node_id"),
            "boundary_operation": e.get("boundary_operation"),
            "param": e.get("param"),
            "status": e.get("status"),
            "revision": e.get("revision"),
            "before": copy.deepcopy(e.get("before")),
            "after": copy.deepcopy(e.get("after")),
            "applied_stats": copy.deepcopy(e.get("applied_stats")),
            "note": e.get("note"),
            "created_at": e.get("created_at"),
        }

    def state_payload(self, *, include_steps: bool = False, include_graph: bool = False,
                      include_latest: bool = True) -> dict[str, Any]:
        if self._cleared:
            return {
                "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                "trace_id": self.trace_id, "status": self.status, "released": True,
                "graph_released": True, "binding": copy.deepcopy(self.binding),
                "progress": {"cursor": self.progress_cursor, "total_steps": self.total_steps,
                             "remaining": max(0, self.total_steps - self.progress_cursor)},
                "gradient_volume": {
                    "ok": True, "schema": GRADIENT_VOLUME_SCHEMA, "version": GRADIENT_VOLUME_VERSION,
                    "available": False, "reason": "trace_released", "rows": [],
                    "labels": {"cleanup": "numeric gradient-volume rows were released with the cancelled/expired trace"},
                },
                "edits": [], "history_cleared": True,
                "labels": {"cleanup": "graph, adjoints, gradient buffers, volume rows and edit snapshots were released"},
            }
        nxt = self._next_node()
        payload: dict[str, Any] = {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id,
            "status": self.status,
            "released": bool(self._released),
            "graph_released": bool(self._graph_released),
            "graph_released_reason": self._graph_released_reason,
            "revision": int(self.revision),
            "binding": copy.deepcopy(self.binding),
            "model": copy.deepcopy(self.model_desc),
            "tokenizer": copy.deepcopy(self.tokenizer_binding),
            "objective": copy.deepcopy(self.objective),
            "config": copy.deepcopy(self.config),
            "batch": copy.deepcopy(self.batch_meta),
            "reduction": copy.deepcopy(self.reduction_meta),
            "params": {
                "scope": self.param_scope,
                "layer": self.param_layer,
                "selected": list(self.selected_names),
                "tracked": list(self.tracked_groups),
                "frozen": list(self.frozen_names),
                "frozen_groups": sorted(self.frozen_groups),
                "untracked_note": "parameters outside the tracked scope do not accumulate gradients (still saved as forward inputs)",
            },
            "memory": copy.deepcopy(self.memory_info),
            "limits": {
                "max_nodes": MAX_NODES,
                "max_grad_bytes": MAX_GRAD_BYTES,
                "max_capture_bytes": MAX_CAPTURE_BYTES,
                "max_preview_values": MAX_PREVIEW_VALUES,
                "max_active_edits": MAX_ACTIVE_EDITS,
                "volume_max_rows": MAX_VOLUME_ROWS,
                "volume_max_tokens": MAX_VOLUME_TOKENS,
                "volume_max_channels": MAX_VOLUME_CHANNELS,
                "session_ttl_seconds": self.ttl_seconds,
                "vanish_threshold": VANISH_THRESHOLD,
                "explode_threshold": EXPLODE_THRESHOLD,
                "saturation_input_threshold": SATURATION_INPUT_THRESHOLD,
                "softmax_saturation_prob": SOFTMAX_SATURATION_PROB,
            },
            "progress": {
                "cursor": int(self.progress_cursor),
                "total_steps": int(self.total_steps),
                "remaining": int(max(0, self.total_steps - self.progress_cursor)),
                "completed_steps": int(len(self.history)),
            },
            "next_boundary": self._next_node_public(nxt) if nxt is not None else None,
            "params_summary": self._groups_public(),
            "layers": self._layers_summary(),
            "total_grad_norm": self._total_grad_norm(),
            "steps": self._steps_summaries(),
            "step_count": len(self.history),
            "warnings": copy.deepcopy(self.warnings[-256:]),
            "warning_count": len(self.warnings),
            "warning_counts": copy.deepcopy(self.warning_counts),
            "saturation": copy.deepcopy(self.saturation_records[-128:]),
            "dropout": {
                "mode": self.config.get("mode"),
                "applied": bool(self.config.get("mode") == "train" and float(self.config.get("dropout_prob") or 0.0) > 0.0),
                "prob": self.config.get("dropout_prob"),
                "seed": self.config.get("dropout_seed"),
                "note": (
                    "train mode applies seeded local-generator dropout; dropout boundaries expose sampled masks"
                    if self.config.get("mode") == "train" and float(self.config.get("dropout_prob") or 0.0) > 0.0
                    else "eval mode (or dropout_prob=0) disables dropout; no dropout boundary executes and no RNG is consumed"
                ),
            },
            "inspection_index": self._inspection_index(),
            "gradient_volume": self._gradient_volume_public(),
            "edits": self._edits_public(),
            "active_edits": len(self.edit_stack),
            "reference_check": copy.deepcopy(self.reference_check),
            "labels": copy.deepcopy(self.labels),
            "source_labels": copy.deepcopy(SOURCE_LABELS),
            "created_at": self.created_at,
            "last_used": self.last_used,
            "completed_at": self.completed_at,
            "cancelled_at": self.cancelled_at,
            "expired_at": self.expired_at,
        }
        if include_graph:
            payload["graph"] = self.graph_public()
        if include_steps:
            payload["history"] = copy.deepcopy(self.history)
        elif include_latest and self.history:
            payload["latest_step"] = copy.deepcopy(self.history[-1])
        return payload

    def _next_node_public(self, node: Mapping[str, Any]) -> dict[str, Any]:
        out = self._node_static_meta(node)
        out["param_contributions_expected"] = [e["canonical"] for e in (node.get("param_entries") or [])]
        out["pending_pre_edits"] = [
            self._edit_public(e) for e in self.edit_stack
            if e.get("scope") == "pre_accumulation" and e.get("status") == "pending"
            and e.get("node_id") == node["id"]
        ]
        return out

    def _total_grad_norm(self) -> float | None:
        sq = 0.0
        for c in self.tracked_groups:
            st = self.param_stats.get(c) or {}
            if not st.get("finite", True) or st.get("l2") is None:
                return None
            sq += float(st["l2"]) ** 2
        return math.sqrt(sq)

    def _param_before_after_entry(self, node: Mapping[str, Any], param_entry: Mapping[str, Any],
                                  grad: torch.Tensor | None, reason: str | None) -> dict[str, Any]:
        can = str(param_entry["canonical"])
        g = self.group_info["by_canonical"][can]
        frozen = can in self.frozen_groups
        tracked = can in self.tracked_groups
        out: dict[str, Any] = {
            "param": can, "key": param_entry.get("key"), "role": param_entry.get("role"),
            "aliases": list(g["aliases"]), "shape": list(g["shape"]),
            "frozen": bool(frozen), "tracked": bool(tracked or frozen),
            "contribution": _tensor_summary(grad) if isinstance(grad, torch.Tensor) else None,
            "accumulated": bool(tracked and not frozen and grad is not None),
            "accumulated_after": None,
        }
        if grad is None:
            out["reason"] = reason or ("frozen_parameter_excluded" if frozen else "not_in_tracked_scope")
            out["accumulated_after"] = copy.deepcopy(self.param_stats.get(can) or _zero_summary(g["shape"], g["dtype"]))
            return out
        if frozen:
            out["reason"] = "frozen_parameter_excluded"
            out["accumulated_after"] = _zero_summary(g["shape"], g["dtype"])
        elif tracked:
            out["accumulated_after"] = copy.deepcopy(self.param_stats.get(can))
        else:
            out["reason"] = "not_in_tracked_scope"
            out["accumulated_after"] = _zero_summary(g["shape"], g["dtype"])
        return out

    # ------------------------------------------------------------ dynamic snapshot
    def _snapshot_dynamic(self) -> dict[str, Any]:
        return {
            "cursor": int(self.progress_cursor),
            "status": self.status,
            "adjoints": {int(k): v.detach().clone() for k, v in self.adjoints.items()},
            "incoming": {
                int(k): [{"meta": copy.deepcopy(b.get("meta") or {}),
                          "tensor": b["tensor"].detach().clone()} for b in v]
                for k, v in self.incoming.items()
            },
            "param_grads": {str(k): v.detach().clone() for k, v in self.param_grads.items()},
            "param_stats": copy.deepcopy(self.param_stats),
            "param_branches": copy.deepcopy(self.param_branches),
            "history_len": len(self.history),
            "warnings_len": len(self.warnings),
            "warning_counts": copy.deepcopy(self.warning_counts),
            "saturation_len": len(self.saturation_records),
            "volume_len": len(getattr(self, "volume_rows", []) or []),
            "reference_check": copy.deepcopy(self.reference_check),
        }

    def _restore_dynamic(self, snap: Mapping[str, Any]) -> int:
        prev_cursor = int(self.progress_cursor)
        prev_history_len = len(self.history)
        self.progress_cursor = int(snap["cursor"])
        self.adjoints = {int(k): v.detach().clone() for k, v in (snap.get("adjoints") or {}).items()}
        self.incoming = {
            int(k): [{"meta": copy.deepcopy(b.get("meta") or {}), "tensor": b["tensor"].detach().clone()}
                     for b in v]
            for k, v in (snap.get("incoming") or {}).items()
        }
        self.param_grads = {str(k): v.detach().clone() for k, v in (snap.get("param_grads") or {}).items()}
        self.param_stats = copy.deepcopy(snap.get("param_stats") or {})
        self.param_branches = copy.deepcopy(snap.get("param_branches") or {})
        self.history = self.history[: int(snap.get("history_len", 0))]
        self.warnings = self.warnings[: int(snap.get("warnings_len", 0))]
        self.warning_counts = copy.deepcopy(snap.get("warning_counts") or {})
        self.saturation_records = self.saturation_records[: int(snap.get("saturation_len", 0))]
        if "volume_len" in snap:
            self.volume_rows = list(getattr(self, "volume_rows", []) or [])[: int(snap.get("volume_len", 0))]
        self.reference_check = copy.deepcopy(snap.get("reference_check"))
        self.completed_at = None
        self.status = "paused" if self.progress_cursor < self.total_steps else "completed"
        if self.progress_cursor >= self.total_steps:
            self.status = "completed"
        return max(0, prev_history_len - len(self.history))

    # -------------------------------------------------------------- local VJPs
    def _get_param_tensor(self, node: Mapping[str, Any], role: str) -> tuple[dict[str, Any] | None, torch.Tensor | None]:
        for e in node.get("param_entries") or []:
            if e.get("role") == role:
                g = self.group_info["by_canonical"].get(e["canonical"])
                if g is not None and isinstance(g.get("tensor"), torch.Tensor):
                    return g, g["tensor"]
        return None, None

    def _want_param(self, canonical: str | None) -> bool:
        return bool(canonical and canonical in self.selected_groups)

    def _compute_local_vjp(self, node: Mapping[str, Any], adj: torch.Tensor) -> dict[str, Any]:
        """Execute one explicit local VJP for ``node`` with upstream adjoint ``adj``.

        Returns parent gradient slots, parameter contributions (only selected
        groups), method/formula metadata and derived inspection readouts.  No
        session state is mutated here.
        """
        kind = node.get("kind")
        op = str(node["operation"])
        parents = [self.nodes[pid] for pid in node.get("parent_ids", [])]
        ptensors = [p["tensor"] for p in parents]
        parent_grads: list[dict[str, Any]] = []
        param_grads: list[dict[str, Any]] = []
        derived: dict[str, Any] = {}
        method = "explicit local VJP"
        formula = ""

        def add_parent(slot: int, grad: torch.Tensor | None, formula_note: str | None = None) -> None:
            if slot < 0 or slot >= len(parents):
                return
            p = parents[slot]
            parent_grads.append({
                "slot": int(slot),
                "parent_id": int(p["id"]),
                "parent_operation": p["operation"],
                "parent_layer": int(p.get("source_layer", -1)),
                "parent_slot": int(p.get("slot", -1)),
                "grad": grad,
                "formula": formula_note,
            })

        def add_param(entry: Mapping[str, Any] | None, grad: torch.Tensor | None, note: str | None = None) -> None:
            if entry is None:
                return
            param_grads.append({"entry": dict(entry), "grad": grad, "note": note})

        # ---------------------------------------------------------- loss nodes
        if kind == "loss_total":
            method = "analytic sum VJP"
            formula = "total_loss = main_loss (+ aux_weighted_sum); d total / d main = 1"
            for i in range(len(parents)):
                add_parent(i, adj.detach().clone() if len(parents) > 1 else adj.detach())
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "loss_mean":
            method = "analytic scaling VJP"
            denom = float((node.get("loss_meta") or {}).get("denominator", 0.0) or 0.0)
            formula = "main_loss = weighted_numerator / denominator; d main / d numerator = 1 / denominator"
            g = (adj / denom) if denom > 0 else torch.zeros_like(adj)
            add_parent(0, g, "g_numerator = upstream / denominator")
            derived["denominator"] = denom
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "loss_numerator":
            method = "analytic branch-sum VJP"
            formula = "weighted_numerator = sum_segments segment_sum; d / d segment_sum = 1 (branch contribution)"
            for i in range(len(parents)):
                add_parent(i, adj.detach().clone(), "branch contribution to segment sum")
            derived["segment_branches"] = len(parents)
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "segment_sum":
            weights_t = node["saved"].get("weights_t")
            method = "explicit weighted-sum VJP"
            formula = "segment_sum = sum_i w_i * smoothed_nll_i; d / d smoothed_nll_i = w_i"
            if len(parents) == 1 and isinstance(weights_t, torch.Tensor):
                g = adj.detach().to(weights_t.dtype) * weights_t.detach()
                add_parent(0, g, "g_smoothed_nll = upstream * token_weights")
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "token_terms":
            rows_t = node["saved"].get("rows_t")
            labels_t = node["saved"].get("labels_t")
            smoothing = float(node["saved"].get("smoothing", 0.0))
            method = "explicit analytic softmax cross-entropy VJP"
            formula = ("rows_grad_i = upstream_i * ((1 - eps) * (softmax(z_i) - onehot(label_i)) "
                       "+ eps * (softmax(z_i) - 1/V))")
            if len(parents) == 1 and isinstance(rows_t, torch.Tensor) and isinstance(labels_t, torch.Tensor):
                lf = rows_t.detach().to(torch.float64)
                V = int(lf.shape[-1]) if lf.dim() >= 2 else 0
                p = torch.softmax(lf, dim=-1)
                labels = labels_t.detach().to(torch.long)
                one_hot = F.one_hot(labels, num_classes=V).to(torch.float64)
                eps = float(smoothing)
                local_deriv = (1.0 - eps) * (p - one_hot) + eps * (p - 1.0 / max(1, V))
                g_rows_f64 = local_deriv * adj.detach().to(torch.float64).unsqueeze(-1)
                g_rows = g_rows_f64.to(rows_t.dtype)
                add_parent(0, g_rows, "per-row logits gradient (stable softmax derivative)")
                derived["rows_gradient"] = _tensor_summary(g_rows)
                # independent local autograd check of the closed-form derivative (small bounded)
                if labels.numel() and V > 0 and int(labels.numel()) * V <= 65536:
                    try:
                        leaf = rows_t.detach().requires_grad_(True)
                        terms = LOSSMOD.token_terms(leaf, labels, eps)
                        ref = torch.autograd.grad(terms["smoothed_nll"], leaf, grad_outputs=adj.detach(), allow_unused=True)[0]
                        if ref is not None:
                            match = float((ref.to(torch.float64) - g_rows.to(torch.float64)).abs().max().item())
                            derived["formula_match_max_abs"] = match
                            derived["formula_check"] = "independent local autograd on the same saved rows"
                    except Exception as exc:  # pragma: no cover - defensive
                        derived["formula_check_error"] = f"{type(exc).__name__}: {exc}"
                derived["softmax_cross_entropy"] = {
                    "formula": formula, "smoothing": eps, "vocab_size": V,
                    "selected_tokens": int(labels.numel()),
                    "weights": [float(x) for x in (node["saved"].get("weights_t").tolist() if isinstance(node["saved"].get("weights_t"), torch.Tensor) else [])],
                }
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "row_select":
            method = "explicit row-gather scatter VJP"
            formula = "rows = logits[0, used_positions]; d / d logits[0, p] = rows_grad for p in used_positions, else 0"
            if len(parents) == 1 and isinstance(ptensors[0], torch.Tensor):
                parent_t = ptensors[0]
                full = torch.zeros_like(parent_t)
                used = node["saved"].get("used_positions") or []
                if used:
                    idx = torch.tensor([int(x) for x in used], dtype=torch.long, device=parent_t.device)
                    if parent_t.dim() == 3:
                        full[0].index_add_(0, idx, adj.detach().to(parent_t.dtype))
                    elif parent_t.dim() == 2:
                        full.index_add_(0, idx, adj.detach().to(parent_t.dtype))
                    else:
                        flat = full.reshape(-1, full.shape[-1])
                        flat.index_add_(0, idx, adj.detach().to(parent_t.dtype))
                add_parent(0, full, "scatter into selected logits rows; zero elsewhere")
                derived["selected_rows"] = [int(x) for x in used]
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}
        if kind == "auxiliary_loss":
            method = "boundary only"
            formula = "auxiliary loss branch boundary; no decomposed op boundaries"
            derived["note"] = "auxiliary loss parameter contributions are not decomposed in this bounded tracer"
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        # ------------------------------------------------------ captured ops
        want_x = True
        entries_by_role = {e.get("role"): e for e in (node.get("param_entries") or [])}
        weight_entry = entries_by_role.get("weight")
        bias_entry = entries_by_role.get("bias")
        weight_group = self.group_info["by_canonical"].get(weight_entry["canonical"]) if weight_entry else None
        bias_group = self.group_info["by_canonical"].get(bias_entry["canonical"]) if bias_entry else None
        weight_want = bool(weight_group and self._want_param(weight_group["canonical"]))
        bias_want = bool(bias_group and self._want_param(bias_group["canonical"]))
        # ensure entries are always reported, even when their grads were not computed
        def report_param_entries_with_grads(grads_by_role: Mapping[str, torch.Tensor | None]) -> None:
            for role in ("weight", "bias"):
                e = entries_by_role.get(role)
                if e is not None:
                    add_param(e, grads_by_role.get(role),
                              None if grads_by_role.get(role) is not None else
                              ("frozen_parameter_excluded" if e["canonical"] in self.frozen_groups else "not_in_tracked_scope"))

        if op == "embed":
            method = "local gather VJP via PyTorch autograd on shadow embedding leaf"
            formula = "h[b, t, :] = E[ids[b, t], :] * embed_scale; dL/dE[row] += sum_{positions with id=row} g[b,t,:]*embed_scale"
            scale = float((node.get("details") or {}).get("embedding_scale", 1.0))
            ids = node["saved"].get("input_ids") or []
            grads_by_role: dict[str, torch.Tensor | None] = {"weight": None}
            if weight_group is not None and weight_want and isinstance(weight_group.get("tensor"), torch.Tensor) and ids:
                E = weight_group["tensor"]
                ids_t = torch.tensor([ids], dtype=torch.long, device=E.device)
                grads = _local_autograd_vjp(lambda leaf: leaf[ids_t] * scale, [E], adj, [True])
                grads_by_role["weight"] = grads[0]
            report_param_entries_with_grads(grads_by_role)
            # per-position and grouped-row embedding contribution readout (derived)
            try:
                adj_cpu = adj.detach().to(torch.float64)
                if adj_cpu.dim() == 3:
                    per_pos = adj_cpu[0] * scale
                else:
                    per_pos = adj_cpu.reshape(len(ids), -1) * scale
                rows: dict[int, dict[str, Any]] = {}
                for t_i, tid in enumerate(ids):
                    v = per_pos[t_i]
                    norm = float(torch.linalg.vector_norm(v).item())
                    entry = rows.setdefault(int(tid), {"token_id": int(tid), "positions": [], "row_grad_norms": [], "row_grad_signed_sums": []})
                    entry["positions"].append(int(t_i))
                    entry["row_grad_norms"].append(norm)
                    entry["row_grad_signed_sums"].append(float(v.sum().item()))
                for entry in rows.values():
                    entry["grouped_row_grad_norm"] = float(
                        torch.linalg.vector_norm(
                            sum(per_pos[t_i] for t_i, tid in enumerate(ids) if int(tid) == entry["token_id"])
                        ).item()
                    )
                derived["embedding_rows"] = list(rows.values())
                derived["embed_scale"] = scale
                derived["repeated_token_ids"] = [int(k) for k, v in rows.items() if len(v["positions"]) > 1]
            except Exception:
                pass
            if weight_group and weight_group.get("shared"):
                derived["shared_weight_note"] = "this embedding table is tied/shared with the output head; logits contributions accumulate into the same gradient buffer"
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one activation parent, found {len(parents)}",
                           status=500, reason="parent_mismatch", operation=op)
            method = "local linear VJP via PyTorch autograd on saved input and shadow weight leaf (no full Jacobian)"
            formula = "y = x @ W.T (+ b); g_x = g @ W; g_W = g^T @ x; g_b = sum over leading axes"
            want = [True, weight_want] + ([bias_want] if bias_group is not None else [])
            inputs = [ptensors[0]]
            if weight_group is not None and isinstance(weight_group.get("tensor"), torch.Tensor):
                inputs.append(weight_group["tensor"])
            else:
                raise _err("capture_graph_error", f"{op} missing weight tensor", status=500, reason="missing_param")
            if bias_group is not None and isinstance(bias_group.get("tensor"), torch.Tensor):
                inputs.append(bias_group["tensor"])
            else:
                bias_group = None
                want = want[:2]
            x_shape = tuple(ptensors[0].shape)
            out_shape = tuple(node["shape"])

            def lin_fn(x, w, *rest):
                b = rest[0] if rest else None
                y = x.reshape(-1, w.shape[1]) @ w.T
                if b is not None:
                    y = y + b
                return y.reshape(out_shape)

            grads = _local_autograd_vjp(lin_fn, inputs, adj, want)
            g_x = grads[0].reshape(x_shape)
            add_parent(0, g_x, "g_x = upstream @ W (reshaped back to input shape)")
            grads_by_role = {"weight": grads[1] if len(grads) > 1 else None,
                             "bias": grads[2] if len(grads) > 2 else None}
            report_param_entries_with_grads(grads_by_role)
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "logits":
            if len(parents) != 1:
                raise _err("capture_graph_error", f"logits expected one parent, found {len(parents)}",
                           status=500, reason="parent_mismatch", operation=op)
            scale = float((node.get("details") or {}).get("unembed_scale", 1.0))
            method = "local linear unembedding VJP via PyTorch autograd on saved final hidden state and shadow head leaf"
            formula = "logits = (hf @ U.T (+ b)) * unembed_scale; g_hf = (g * scale) @ U; g_U = (g * scale)^T @ hf"
            if weight_group is None or not isinstance(weight_group.get("tensor"), torch.Tensor):
                raise _err("capture_graph_error", "logits missing output head weight tensor", status=500, reason="missing_param")
            inputs = [ptensors[0], weight_group["tensor"]]
            want = [True, weight_want]
            if bias_group is not None and isinstance(bias_group.get("tensor"), torch.Tensor):
                inputs.append(bias_group["tensor"])
                want.append(bias_want)
            else:
                bias_group = None
                want = want[:2]
            x_shape = tuple(ptensors[0].shape)
            out_shape = tuple(node["shape"])

            def logits_fn(x, w, *rest):
                b = rest[0] if rest else None
                y = x.reshape(-1, w.shape[1]) @ w.T
                if b is not None:
                    y = y + b
                return (y * scale).reshape(out_shape)

            grads = _local_autograd_vjp(logits_fn, inputs, adj, want)
            add_parent(0, grads[0].reshape(x_shape), "g_hf = (upstream * unembed_scale) @ U")
            grads_by_role = {"weight": grads[1], "bias": grads[2] if len(grads) > 2 else None}
            report_param_entries_with_grads(grads_by_role)
            derived["unembed_scale"] = scale
            if weight_group and weight_group.get("shared"):
                derived["shared_weight_note"] = "output head uses the tied embedding table; this contribution accumulates with embedding lookup contributions"
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("input_norm", "post_attention_norm", "final_norm"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent, found {len(parents)}",
                           status=500, reason="parent_mismatch", operation=op)
            eps = float((node.get("details") or {}).get("eps", getattr(self.shadow, "knobs", {}).get("rms_eps", 1e-5)))
            kind_norm = self.shadow.norm_kind() if hasattr(self.shadow, "norm_kind") else "rmsnorm"
            method = f"local {kind_norm} VJP via PyTorch autograd on saved input and shadow gain leaf"
            if kind_norm == "layernorm":
                formula = "y = (x - mean) * rsqrt(var + eps) * w (+ b)"
            else:
                formula = "y = x * rsqrt(mean(x^2) + eps) * w"
            if weight_group is None or not isinstance(weight_group.get("tensor"), torch.Tensor):
                raise _err("capture_graph_error", f"{op} missing norm weight tensor", status=500, reason="missing_param")
            inputs = [ptensors[0], weight_group["tensor"]]
            want = [True, weight_want]
            if bias_group is not None and isinstance(bias_group.get("tensor"), torch.Tensor):
                inputs.append(bias_group["tensor"])
                want.append(bias_want)

                def norm_fn(x, w, b):
                    if kind_norm == "layernorm":
                        mean = x.mean(-1, keepdim=True)
                        xc = x - mean
                        var = xc.pow(2).mean(-1, keepdim=True)
                        return xc * torch.rsqrt(var + eps) * w + b
                    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
                grads = _local_autograd_vjp(norm_fn, inputs, adj, want)
            else:
                bias_group = None

                def norm_fn2(x, w):
                    if kind_norm == "layernorm":
                        mean = x.mean(-1, keepdim=True)
                        xc = x - mean
                        var = xc.pow(2).mean(-1, keepdim=True)
                        return xc * torch.rsqrt(var + eps) * w
                    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
                grads = _local_autograd_vjp(norm_fn2, inputs, adj, want)
            add_parent(0, grads[0], "normalization VJP to input x")
            grads_by_role = {"weight": grads[1], "bias": grads[2] if len(grads) > 2 else None}
            report_param_entries_with_grads(grads_by_role)
            derived["norm_kind"] = kind_norm
            derived["eps"] = eps
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("q_reshape", "k_reshape", "v_reshape"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent", status=500, reason="parent_mismatch")
            method = "explicit reshape VJP"
            formula = "y = x.reshape(shape); g_x = g_y.reshape(x.shape) (elementwise bijection)"
            g = adj.detach().reshape(ptensors[0].shape)
            add_parent(0, g, "reshape upstream adjoint back to input shape")
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("k_permute", "v_permute"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent", status=500, reason="parent_mismatch")
            method = "explicit permutation VJP"
            formula = "y = x.permute(0, 2, 1, 3); g_x = g_y.permute(0, 2, 1, 3) (inverse permutation)"
            g = adj.detach().permute(0, 2, 1, 3)
            add_parent(0, g.reshape(ptensors[0].shape), "inverse transpose VJP")
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("kv_expand_k", "kv_expand_v"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent", status=500, reason="parent_mismatch")
            x = ptensors[0]
            g = adj.detach()
            B = int(g.shape[0]); H = int(g.shape[1]); T = int(g.shape[2]); Dh = int(g.shape[3])
            Hkv = int(x.shape[1]); rep = H // max(1, Hkv)
            method = "explicit repeat_interleave VJP (grouped-query shared heads)"
            formula = "y[b, i*rep + r, t, :] = x[b, i, t, :]; g_x[b, i] = sum_r g_y[b, i*rep + r]"
            if H == Hkv * rep and rep >= 1:
                g_reshaped = g.reshape(B, Hkv, rep, T, Dh).sum(dim=2)
            else:  # pragma: no cover - defensive
                g_reshaped = torch.zeros_like(x)
            add_parent(0, g_reshaped, "sum shared-head adjoints back into each KV head")
            derived["group_size"] = rep
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("rope_q", "rope_k"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent", status=500, reason="parent_mismatch")
            x = ptensors[0]
            cos = node["annotations"].get("rope_cos")
            sin = node["annotations"].get("rope_sin")
            if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
                raise _err("capture_graph_error", f"{op} missing saved rotary cos/sin", status=500, reason="missing_rope_tables")
            method = "local rotary VJP via PyTorch autograd on saved rotation tables (orthogonal re-rotation)"
            formula = "y = x*cos + rot(x)*sin, rot([x1,x2]) = [-x2,x1]; local VJP contracts upstream with the rotation transpose"
            def rope_fn(xl, c, s):
                half = xl.shape[-1] // 2
                x1, x2 = xl[..., :half], xl[..., half:]
                rot = torch.cat([-x2, x1], -1)
                return xl * c[None, :, None, :] + rot * s[None, :, None, :]
            grads = _local_autograd_vjp(rope_fn, [x, cos.detach(), sin.detach()], adj, [True, False, False])
            add_parent(0, grads[0], "rotation-transpose VJP to pre-rotation tensor")
            derived["cos_summary"] = _tensor_summary(cos)
            derived["sin_summary"] = _tensor_summary(sin)
            derived["orthogonal_rotation"] = True
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "scores":
            if len(parents) != 2:
                raise _err("capture_graph_error", f"scores expected two parents, found {len(parents)}",
                           status=500, reason="parent_mismatch", operation=op)
            scale = float((node.get("details") or {}).get("scale", 1.0))
            method = "local bilinear einsum VJP via PyTorch autograd on saved Q and expanded K"
            formula = "scores[b,h,t,s] = scale * sum_d Q[b,t,h,d] * K[b,h,s,d]"
            grads = _local_autograd_vjp(
                lambda q, k: torch.einsum("bthd,bhsd->bhts", q, k) * scale,
                [ptensors[0], ptensors[1]], adj, [True, True])
            add_parent(0, grads[0], "attention score VJP to Q")
            add_parent(1, grads[1], "attention score VJP to expanded K")
            derived["scale"] = scale
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "mask_apply":
            if len(parents) != 1:
                raise _err("capture_graph_error", "mask_apply expected one parent", status=500, reason="parent_mismatch")
            out_t = node["tensor"]
            mask = ~torch.isfinite(out_t.detach())
            method = "explicit masked-fill VJP"
            formula = "masked_scores = scores.masked_fill(mask, -inf); g_scores = g where visible, 0 where masked"
            g = adj.detach().masked_fill(mask, 0.0)
            add_parent(0, g, "zero gradient on masked score entries")
            total = int(mask.numel())
            masked = int(mask.sum().item()) if total else 0
            derived["masked_entries_fraction"] = (masked / total) if total else 0.0
            derived["masked_entries"] = masked
            derived["total_entries"] = total
            derived["mask_summary"] = {
                "shape": [int(x) for x in mask.shape], "masked": masked,
                "visible": total - masked, "masked_fraction": (masked / total) if total else 0.0,
                "note": "mask inferred from executed -inf masked_fill output; visible entries are finite",
            }
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "softmax":
            if len(parents) != 1:
                raise _err("capture_graph_error", "softmax expected one parent", status=500, reason="parent_mismatch")
            p = node["tensor"].detach()
            method = "explicit softmax Jacobian-vector contraction (row-wise, no full Jacobian)"
            formula = "p = softmax(x); g_x = p * (g - sum_j g_j p_j)"
            g = p * (adj.detach() - (adj.detach() * p).sum(dim=-1, keepdim=True))
            # rows fully masked to p=0 carry zero gradient; p=0 already yields zero
            add_parent(0, g, "row-wise softmax VJP")
            try:
                pf = p.to(torch.float64)
                max_p = pf.max(dim=-1).values
                row_sums = pf.sum(dim=-1)
                logp = torch.where(pf > 0, torch.log(pf.clamp_min(1e-300)), torch.zeros_like(pf))
                entropy = -(pf * logp).sum(dim=-1)
                valid_rows = row_sums > 0.5
                sat = (max_p >= SOFTMAX_SATURATION_PROB) & valid_rows
                n_rows = int(max_p.numel())
                n_sat = int(sat.sum().item())
                derived["softmax"] = {
                    "row_count": n_rows,
                    "saturated_rows": n_sat,
                    "saturation_fraction": (n_sat / n_rows) if n_rows else 0.0,
                    "mean_max_prob": float(max_p.mean().item()) if n_rows else None,
                    "mean_entropy": float(entropy.mean().item()) if n_rows else None,
                    "threshold": SOFTMAX_SATURATION_PROB,
                    "note": "derived attention saturation: rows whose maximum softmax probability is near 1",
                }
            except Exception:
                pass
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "value_mix":
            if len(parents) != 2:
                raise _err("capture_graph_error", f"value_mix expected two parents, found {len(parents)}",
                           status=500, reason="parent_mismatch")
            method = "local weighted-value einsum VJP via PyTorch autograd on saved pattern and V"
            formula = "z[b,t,h,d] = sum_s pattern[b,h,t,s] * V[b,h,s,d]"
            grads = _local_autograd_vjp(
                lambda pat, v: torch.einsum("bhts,bhsd->bthd", pat, v),
                [ptensors[0], ptensors[1]], adj, [True, True])
            add_parent(0, grads[0], "value-mix VJP to attention pattern")
            add_parent(1, grads[1], "value-mix VJP to expanded V")
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "gate_activation":
            if len(parents) != 1:
                raise _err("capture_graph_error", "gate_activation expected one parent", status=500, reason="parent_mismatch")
            act_name = str((node.get("details") or {}).get("activation") or "silu")
            act_fn = _activation_fn(act_name)
            method = f"local pointwise {act_name} VJP via PyTorch autograd on saved pre-activation"
            formula = f"y = {act_name}(x); g_x = g_y * d{act_name}/dx evaluated elementwise"
            grads = _local_autograd_vjp(lambda x: act_fn(x), [ptensors[0]], adj, [True])
            add_parent(0, grads[0], "elementwise activation derivative")
            x = ptensors[0].detach()
            try:
                an = act_name.lower()
                if an in ("silu", "gelu", "tanh", "sigmoid"):
                    sat_mask = x.abs() >= SATURATION_INPUT_THRESHOLD
                    note = f"|pre-activation| >= {SATURATION_INPUT_THRESHOLD:g}"
                elif an == "relu":
                    sat_mask = x <= 0
                    note = "pre-activation <= 0 (inactive unit)"
                else:
                    sat_mask = torch.zeros_like(x, dtype=torch.bool)
                    note = "identity activation has no saturation region"
                total = int(x.numel())
                n_sat = int(sat_mask.sum().item()) if total else 0
                frac = (n_sat / total) if total else 0.0
                derived["saturation"] = {
                    "activation": act_name, "region": note,
                    "saturated_elements": n_sat, "total_elements": total,
                    "fraction": frac, "threshold": SATURATION_INPUT_THRESHOLD,
                    "note": "derived saturation readout from saved pre-activation input",
                }
            except Exception:
                pass
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op == "mlp_product":
            if len(parents) != 2:
                raise _err("capture_graph_error", f"mlp_product expected two parents, found {len(parents)}",
                           status=500, reason="parent_mismatch")
            method = "local elementwise product VJP via PyTorch autograd on saved gate activation and up"
            formula = "y = a * b; g_a = g_y * b; g_b = g_y * a"
            grads = _local_autograd_vjp(lambda a, b: a * b, [ptensors[0], ptensors[1]], adj, [True, True])
            add_parent(0, grads[0], "gradient to gate activation")
            add_parent(1, grads[1], "gradient to up projection")
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op in ("attn_add", "mlp_add"):
            if len(parents) != 2:
                raise _err("capture_graph_error", f"{op} expected two parents, found {len(parents)}",
                           status=500, reason="parent_mismatch")
            scale = float((node.get("details") or {}).get("attn_scale" if op == "attn_add" else "mlp_scale", 1.0))
            method = "explicit residual-add VJP with branch sums kept separate"
            formula = f"y = residual + scale * sublayer; g_residual = g_y; g_sublayer = g_y * scale; scale={scale:g}"
            add_parent(0, adj.detach().clone(), "residual branch contribution")
            add_parent(1, adj.detach() * scale, "sublayer branch contribution")
            derived["residual_scale"] = scale
            derived["branch_note"] = "incoming branch sums merge residual and sublayer adjoints at the residual stream boundary"
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        if op.endswith("_dropout"):
            if len(parents) != 1:
                raise _err("capture_graph_error", f"{op} expected one parent", status=500, reason="parent_mismatch")
            mask = node["saved"].get("dropout_mask", node.get("annotations", {}).get("dropout_mask"))
            det = node.get("details") or {}
            prob = float(det.get("prob", 0.0))
            scale = float(det.get("scale", (1.0 / (1.0 - prob)) if prob < 1.0 else 1.0))
            method = "explicit scaled-mask dropout VJP using the sampled forward mask"
            formula = "y = x * mask / (1 - p); g_x = g_y * mask / (1 - p)"
            if isinstance(mask, torch.Tensor):
                mask_b = mask.to(dtype=adj.dtype, device=adj.device)
                g = adj.detach() * mask_b * scale
                derived["dropout_mask"] = _mask_summary(mask)
                add_parent(0, g, "dropout VJP applies the captured sampled keep mask and inverted scale")
            else:
                g = adj.detach() * scale
                derived["dropout_mask"] = None
                add_parent(0, g, "dropout VJP (mask metadata unavailable)")
            derived["dropout"] = {
                "site": det.get("site"), "layer": det.get("layer"),
                "prob": prob, "seed": det.get("seed"), "stream": det.get("stream"),
                "keep_scale": scale,
                "source": "sampled_seeded_dropout_mask",
            }
            return {"parent_grads": parent_grads, "param_grads": param_grads, "method": method,
                    "formula": formula, "derived": derived, "edges": []}

        raise _err("unsupported_operation",
                   f"operation {op!r} has no explicit local VJP in the bounded backward tracer",
                   status=409, reason="unsupported_operation", operation=op, node_id=node["id"])

    # ---------------------------------------------------------- step execution
    def _execute_node(self, node: Mapping[str, Any], adj_original: torch.Tensor) -> dict[str, Any]:
        step_id = len(self.history) + 1
        cursor_before = self.progress_cursor
        node_id = int(node["id"])
        incoming_branches = self.incoming.pop(node_id, [])
        branch_sums: list[dict[str, Any]] = []
        branch_sum_check: dict[str, Any] | None = None
        if incoming_branches:
            tensors = [b["tensor"] for b in incoming_branches]
            summed = tensors[0]
            for t in tensors[1:]:
                summed = summed + t
            try:
                diff = float((summed - adj_original).abs().max().item()) if summed.numel() else 0.0
            except Exception:
                diff = None
            branch_sum_check = {
                "branch_count": len(incoming_branches),
                "max_abs_diff_sum_vs_adjoint": diff,
                "matches": bool(diff is not None and (math.isfinite(diff) and diff <= 1e-5)),
                "note": "explicit sum of child branch contributions vs accumulated upstream adjoint",
            }
            for b in incoming_branches:
                meta = b.get("meta") or {}
                branch_sums.append({
                    "from_step_id": meta.get("from_step_id"),
                    "from_node_id": meta.get("from_node_id"),
                    "from_operation": meta.get("from_operation"),
                    "from_layer": meta.get("from_layer"),
                    "from_slot": meta.get("from_slot"),
                    "contribution": copy.deepcopy(meta.get("summary")),
                    "formula": meta.get("formula"),
                })

        pre_edits_public: list[dict[str, Any]] = []
        adj_work = adj_original
        applied_pre_edits = [
            e for e in self.edit_stack
            if e.get("scope") == "pre_accumulation" and e.get("status") == "pending" and e.get("node_id") == node_id
        ]
        if applied_pre_edits:
            adj_work = adj_original.detach().clone()
            for e in applied_pre_edits:
                before = _tensor_summary(adj_work)
                adj_work = _edit_tensor(adj_work, e["operation"], float(e["value"]), e.get("region"))
                after = _tensor_summary(adj_work)
                e["status"] = "applied"
                e["applied_stats"] = {
                    "step_id": step_id, "boundary_id": node_id,
                    "upstream_before": before, "upstream_after": after,
                    "note": "pre-accumulation adjoint edit applied before local VJP and gradient accumulation",
                }
                pre_edits_public.append(self._edit_public(e))
        adj = adj_work

        try:
            local = self._compute_local_vjp(node, adj)
        except BackwardError:
            raise
        except Exception as exc:
            raise _err("local_vjp_failed", f"local VJP failed at {node['operation']}: {type(exc).__name__}: {exc}",
                       status=500, reason="local_vjp_failed", node_id=node_id,
                       operation=node["operation"]) from None

        # accumulate parent branches / adjoints
        parent_out = []
        branch_entries_to_send: list[dict[str, Any]] = []
        for pg in local["parent_grads"]:
            grad = pg.get("grad")
            pid = int(pg["parent_id"])
            pmeta = {}
            summary = None
            if isinstance(grad, torch.Tensor):
                grad = grad.detach()
                summary = _tensor_summary(grad)
                if pid in self.adjoints:
                    self.adjoints[pid] = self.adjoints[pid] + grad
                else:
                    self.adjoints[pid] = grad
                pmeta = {
                    "from_step_id": step_id, "from_node_id": node_id,
                    "from_operation": node["operation"],
                    "from_layer": int(node.get("source_layer", -1)),
                    "from_slot": int(node.get("slot", -1)),
                    "summary": summary, "formula": pg.get("formula"),
                }
                self.incoming.setdefault(pid, []).append({"meta": pmeta, "tensor": grad.detach().clone()})
                branch_entries_to_send.append({
                    "to_node_id": pid, "to_operation": pg["parent_operation"],
                    "parent_layer": pg["parent_layer"], "slot": pg["slot"],
                    "summary": summary, "formula": pg.get("formula"),
                })
            parent_out.append({
                "slot": pg["slot"], "parent_id": pid,
                "parent_operation": pg["parent_operation"],
                "parent_layer": pg["parent_layer"],
                "parent_slot": pg["parent_slot"],
                "contribution": summary,
                "formula": pg.get("formula"),
            })

        # accumulate parameter contributions
        param_records: list[dict[str, Any]] = []
        accumulated_changed: list[dict[str, Any]] = []
        for pe in local["param_grads"]:
            entry = pe["entry"]
            can = str(entry["canonical"])
            g = self.group_info["by_canonical"].get(can)
            if g is None:
                continue
            grad_t = pe.get("grad")
            rec = self._param_before_after_entry(node, entry, grad_t, pe.get("note"))
            if isinstance(grad_t, torch.Tensor):
                grad_t = grad_t.detach()
                summ = _tensor_summary(grad_t)
                rec["contribution"] = summ
                if can in self.frozen_groups:
                    rec["accumulated"] = False
                    rec["reason"] = "frozen_parameter_excluded"
                    rec["accumulated_after"] = _zero_summary(g["shape"], g["dtype"])
                elif can in self.tracked_groups:
                    buf = self.param_grads.get(can)
                    if buf is None:
                        buf = torch.zeros(tuple(g["shape"]), dtype=g["dtype"], device="cpu")
                        self.param_grads[can] = buf
                    try:
                        buf.add_(grad_t.to(dtype=buf.dtype, device=buf.device).reshape(buf.shape))
                    except Exception as exc:
                        raise _err("gradient_accumulation_failed",
                                   f"could not accumulate gradient for {can}: {type(exc).__name__}",
                                   status=500, reason="gradient_accumulation_failed", param=can) from None
                    st = _tensor_summary(buf)
                    self.param_stats[can] = st
                    self.param_branches.setdefault(can, []).append({
                        "step_id": step_id, "node_id": node_id, "operation": node["operation"],
                        "layer": int(node.get("source_layer", -1)),
                        "slot": int(node.get("slot", -1)),
                        "occurrence": int(node.get("occurrence", 0)),
                        "role": entry.get("role"), "key": entry.get("key"),
                        "contribution": summ,
                        "accumulated_after": copy.deepcopy(st),
                        "scope": "post_accumulation_buffer",
                    })
                    rec["accumulated"] = True
                    rec["accumulated_after"] = copy.deepcopy(st)
                    accumulated_changed.append({
                        "param": can, "aliases": list(g["aliases"]), "layer": int(g["layer"]),
                        "gradient": copy.deepcopy(st),
                        "frozen": False,
                    })
                else:
                    rec["accumulated"] = False
                    rec["reason"] = "not_in_tracked_scope"
                    rec["accumulated_after"] = _zero_summary(g["shape"], g["dtype"])
                # frozen group local contribution display keeps summary in rec["contribution"]
            elif rec.get("reason") is None:
                rec["reason"] = pe.get("note")
            param_records.append(rec)

        # step warnings and saturation
        step_warnings: list[dict[str, Any]] = []
        adj_summary = _tensor_summary(adj)
        derived = local.get("derived") or {}
        if not adj_summary or not adj_summary.get("finite", True):
            step_warnings.append({"code": "nonfinite_adjoint", "severity": "error",
                                  "message": f"non-finite upstream adjoint at {node['operation']}",
                                  "layer": int(node.get("source_layer", -1))})
        elif float(adj_summary.get("l2") or 0.0) <= VANISH_THRESHOLD and node.get("kind") not in ("loss_total",):
            step_warnings.append({"code": "vanishing_gradient", "severity": "warning",
                                  "message": f"upstream adjoint L2 {adj_summary.get('l2'):.3g} <= {VANISH_THRESHOLD:g} at {node['operation']}",
                                  "layer": int(node.get("source_layer", -1)),
                                  "threshold": VANISH_THRESHOLD})
        if adj_summary and adj_summary.get("finite", True) and float(adj_summary.get("l2") or 0.0) >= EXPLODE_THRESHOLD:
            step_warnings.append({"code": "exploding_gradient", "severity": "warning",
                                  "message": f"upstream adjoint L2 {adj_summary.get('l2'):.3g} >= {EXPLODE_THRESHOLD:g} at {node['operation']}",
                                  "layer": int(node.get("source_layer", -1)),
                                  "threshold": EXPLODE_THRESHOLD})
        for po in parent_out:
            c = po.get("contribution") or {}
            if c and not c.get("finite", True):
                step_warnings.append({"code": "nonfinite_local_gradient", "severity": "error",
                                      "message": f"non-finite local VJP contribution to {po['parent_operation']}",
                                      "layer": po.get("parent_layer")})
            elif c and c.get("finite", True) and float(c.get("l2") or 0.0) >= EXPLODE_THRESHOLD:
                step_warnings.append({"code": "exploding_local_contraction", "severity": "warning",
                                      "message": f"local contraction to {po['parent_operation']} has L2 {c.get('l2'):.3g}",
                                      "layer": po.get("parent_layer"), "threshold": EXPLODE_THRESHOLD})
        sat_rec = None
        if isinstance(derived.get("saturation"), dict):
            sat = derived["saturation"]
            if float(sat.get("fraction") or 0.0) >= SATURATION_FRACTION_WARN:
                step_warnings.append({"code": "saturation", "severity": "warning",
                                      "message": f"{sat.get('activation')} activation saturation fraction {sat.get('fraction'):.3f} >= {SATURATION_FRACTION_WARN:g}",
                                      "layer": int(node.get("source_layer", -1)),
                                      "fraction": sat.get("fraction")})
            sat_rec = {"step_id": step_id, "node_id": node_id, "layer": int(node.get("source_layer", -1)),
                       "operation": node["operation"], **sat}
        if isinstance(derived.get("softmax"), dict):
            sm = derived["softmax"]
            if float(sm.get("saturation_fraction") or 0.0) >= SATURATION_FRACTION_WARN:
                step_warnings.append({"code": "attention_saturation", "severity": "warning",
                                      "message": f"attention softmax saturation fraction {sm.get('saturation_fraction'):.3f} >= {SATURATION_FRACTION_WARN:g}",
                                      "layer": int(node.get("source_layer", -1)),
                                      "fraction": sm.get("saturation_fraction")})
            sat_rec = {"step_id": step_id, "node_id": node_id, "layer": int(node.get("source_layer", -1)),
                       "operation": node["operation"], **sm}
        for w in step_warnings:
            w["step_id"] = step_id
            w["node_id"] = node_id
            w["operation"] = node["operation"]
            self.warnings.append(w)
            self.warning_counts[w["code"]] = self.warning_counts.get(w["code"], 0) + 1
        if len(self.warnings) > 2048:
            self.warnings = self.warnings[-2048:]
        if sat_rec is not None:
            self.saturation_records.append(sat_rec)
            if len(self.saturation_records) > 1024:
                self.saturation_records = self.saturation_records[-1024:]

        # saved inputs public
        saved_inputs = []
        parents = [self.nodes[int(pid)] for pid in node.get("parent_ids", [])]
        for p in parents:
            saved_inputs.append({
                "kind": "parent_boundary_output",
                "node_id": int(p["id"]),
                "operation": p["operation"],
                "layer": int(p.get("source_layer", -1)),
                "slot": int(p.get("slot", -1)),
                "shape": list(p.get("shape") or []),
                "source": "captured_executed_forward",
                "value": copy.deepcopy(p.get("output_summary")),
            })
        for e in node.get("param_entries") or []:
            g = self.group_info["by_canonical"].get(e["canonical"])
            if g is not None:
                if g.get("weight_summary") is None and isinstance(g.get("tensor"), torch.Tensor):
                    g["weight_summary"] = _tensor_summary(g["tensor"])
                saved_inputs.append({
                    "kind": "parameter_operand",
                    "role": e.get("role"), "param": e["canonical"], "key": e.get("key"),
                    "aliases": list(g["aliases"]), "shape": g["shape"],
                    "source": "shadow_parameter_leaf_clone_of_live_weight",
                    "frozen": e["canonical"] in self.frozen_groups,
                    "value": copy.deepcopy(g.get("weight_summary")),
                })
        if node.get("operation") == "token_terms":
            saved_inputs.append({
                "kind": "loss_objective_spec",
                "source": "loss_compute_loss_bundle",
                "value": copy.deepcopy(node.get("loss_meta")),
            })
        if node.get("operation") == "embed":
            saved_inputs.append({
                "kind": "embedding_indices",
                "source": "executed_batch_tokens",
                "value": {"tokens": copy.deepcopy(node["saved"].get("tokens") or []),
                          "input_ids": list(node["saved"].get("input_ids") or [])},
            })
        if node.get("operation") in ("rope_q", "rope_k"):
            saved_inputs.append({
                "kind": "rotary_tables",
                "source": "captured_executed_forward",
                "value": {"cos": copy.deepcopy(node["saved"].get("rope_cos_summary")),
                          "sin": copy.deepcopy(node["saved"].get("rope_sin_summary")),
                          "details": copy.deepcopy(node.get("details"))},
            })
        if node.get("kind") == "dropout":
            saved_inputs.append({
                "kind": "dropout_sampled_mask",
                "source": "sampled_seeded_dropout_mask",
                "value": copy.deepcopy(node["saved"].get("dropout_mask_summary")),
            })
        if node.get("operation") == "mask_apply":
            saved_inputs.append({
                "kind": "mask_details",
                "source": "derived_from_masked_output",
                "value": copy.deepcopy((derived or {}).get("mask_summary")),
            })
        if node.get("operation") == "token_terms":
            saved_inputs.append({
                "kind": "selected_logits_rows",
                "source": "captured_executed_forward",
                "value": copy.deepcopy(node["saved"].get("rows_summary")),
            })

        result: dict[str, Any] = {
            "ok": True,
            "step_id": int(step_id),
            "cursor_before": int(cursor_before),
            "cursor_after": int(cursor_before + 1),
            "node": self._node_static_meta(node),
            "execution": {
                "kind": "explicit_local_vjp",
                "method": local.get("method"),
                "formula": local.get("formula"),
                "source": "explicit_local_vjp_execution",
                "note": "this reverse step executed one local VJP contraction on saved forward values and the upstream adjoint; it is not a recorded replay",
            },
            "upstream_adjoint": {
                **adj_summary,
                "source": "executed_reverse_accumulation",
                "edited_pre_accumulation": bool(pre_edits_public),
                "original_before_edits": None,
            },
            "pre_accumulation_edits": pre_edits_public,
            "upstream_branch_sums": branch_sums,
            "branch_sum_check": branch_sum_check,
            "saved_inputs": saved_inputs,
            "local_contraction": {
                "method": local.get("method"),
                "formula": local.get("formula"),
                "parent_contributions": parent_out,
                "outgoing_branches": branch_entries_to_send,
                "derived": copy.deepcopy(derived),
                "source": "explicit_local_vjp_execution",
            },
            "parameter_contributions": param_records,
            "accumulated_gradients": accumulated_changed,
            "saturation": sat_rec,
            "warnings": step_warnings,
            "labels": {
                "upstream_adjoint": "true reverse execution (accumulated child branch contributions; edited adjoint marked)",
                "saved_inputs": "captured executed forward values / shadow parameter clones / captured sampled masks",
                "local_contraction": "explicit local VJP executed from saved inputs and upstream adjoint",
                "parameter_contributions": "explicit local parameter VJP accumulated into session buffers; frozen/untracked entries are not accumulated",
                "derived": "stats/previews/saturation/warnings/formula checks are derived summaries",
            },
        }
        if pre_edits_public and applied_pre_edits:
            first_stats = applied_pre_edits[0].get("applied_stats") or {}
            result["upstream_adjoint"]["original_before_edits"] = copy.deepcopy(first_stats.get("upstream_before"))
        vol_row = self._extract_volume_row(node, adj, step_id, pre_edited=bool(pre_edits_public))
        result["gradient_volume"] = {
            "included": vol_row is not None,
            "row_index": int(vol_row["row_index"]) if vol_row is not None else None,
            "step_id": int(step_id),
            "axes": ["reverse layer/slot boundary", "token position", "hidden channel"] if vol_row is not None else None,
            "source": "executed_residual_boundary_adjoint" if vol_row is not None else None,
        }
        return result

    def step(self, count: int = 1) -> dict[str, Any]:
        self._touch()
        if self._cleared or self.status in ("cancelled", "expired"):
            raise _err("session_closed", f"backward trace is {self.status}", status=409,
                       reason="session_closed", trace_id=self.trace_id, state=self.status)
        if not _is_int(count) or count < 1 or count > max(1, self.total_steps):
            raise _err("invalid_request", f"count must be an integer in [1, {max(1, self.total_steps)}]",
                       reason="invalid_count", field="count")
        if self.status == "completed":
            return {"ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                    "trace_id": self.trace_id, "status": "completed", "no_op": True,
                    "results": [], "session": self.state_payload()}
        if self.status != "paused":
            raise _err("invalid_state", f"cannot step trace in state {self.status}", status=409,
                       reason="invalid_state", state=self.status)
        results: list[dict[str, Any]] = []
        for _ in range(int(count)):
            if self.progress_cursor >= self.total_steps:
                break
            node = self.nodes[self.reverse_order[self.progress_cursor]]
            adj_original = self.adjoints.get(int(node["id"]))
            if adj_original is None:
                if isinstance(node.get("tensor"), torch.Tensor):
                    adj_original = torch.zeros_like(node["tensor"])
                else:
                    raise _err("missing_adjoint", "upstream adjoint buffer is missing and graph released",
                               status=409, reason="missing_adjoint")
            try:
                result = self._execute_node(node, adj_original)
            except Exception:
                self.status = "failed"
                try:
                    self._release_all("step_failed")
                except Exception:
                    pass
                raise
            self.history.append(result)
            self.progress_cursor += 1
            results.append(copy.deepcopy(result))
        if self.progress_cursor >= self.total_steps and self.status == "paused":
            self._complete()
        return {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id, "status": self.status,
            "results": results,
            "session": self.state_payload(),
        }

    # -------------------------------------------------------------- completion
    def _complete(self) -> None:
        if self.status == "completed":
            return
        self.status = "completed"
        self.completed_at = time.time()
        try:
            self.reference_check = self._run_reference_check()
        except Exception as exc:
            self.reference_check = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
            self._add_warning("reference_check_failed", f"autograd reference check failed: {type(exc).__name__}", severity="warning")
            self.reference_check = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        if self.reference_check and self.reference_check.get("available") and not self.reference_check.get("edits_present"):
            if not self.reference_check.get("matched"):
                w = {"code": "reference_mismatch", "severity": "error",
                     "message": "accumulated local-VJP gradients differ from torch.autograd.grad reference",
                     "max_abs_diff": self.reference_check.get("max_abs_diff")}
                self.warnings.append(w)
                self.warning_counts["reference_mismatch"] = self.warning_counts.get("reference_mismatch", 0) + 1
        self._maybe_release_graph_after_complete()

    def _add_warning(self, code: str, message: str, *, severity: str = "warning") -> None:
        self.warnings.append({"code": code, "severity": severity, "message": message})
        self.warning_counts[code] = self.warning_counts.get(code, 0) + 1

    def _run_reference_check(self) -> dict[str, Any]:
        if self._graph_released or not isinstance(self._total_loss_tensor, torch.Tensor):
            return {"available": False, "reason": "graph_released", "edits_present": bool(self.edit_stack)}
        edits_present = bool(self.edit_stack)
        results = []
        max_diff = 0.0
        ok = True
        checked = 0
        for can in self.tracked_groups:
            g = self.group_info["by_canonical"][can]
            leaf = g.get("tensor")
            if not isinstance(leaf, torch.Tensor):
                continue
            try:
                got = torch.autograd.grad(self._total_loss_tensor, [leaf], retain_graph=True, allow_unused=True)
                ref = got[0] if got and got[0] is not None else torch.zeros_like(leaf)
                acc = self.param_grads.get(can)
                if acc is None:
                    continue
                ref = ref.detach().to(dtype=acc.dtype, device=acc.device)
                diff = float((acc - ref).abs().max().item()) if acc.numel() else 0.0
                checked += 1
                max_diff = max(max_diff, diff)
                entries = {"param": can, "max_abs_diff": diff, "matched": bool(math.isfinite(diff) and diff <= 1e-4)}
                results.append(entries)
                if not entries["matched"]:
                    ok = False
            except Exception as exc:
                entries = {"param": can, "error": f"{type(exc).__name__}: {exc}", "matched": False}
                results.append(entries)
                ok = False
        return {
            "available": bool(checked > 0),
            "params_checked": checked,
            "max_abs_diff": max_diff if checked else None,
            "matched": bool(ok and checked > 0),
            "edits_present": edits_present,
            "tolerance": 1e-4,
            "note": (
                "compared accumulated local-VJP gradients with torch.autograd.grad on the retained executed graph"
                if not edits_present else
                "gradient edits are active; accumulated buffers intentionally differ from the unedited autograd reference"
            ),
            "tolerance_reference": "float32 numerical tolerance 1e-4 max abs",
            "params": results,
            "source": "derived_formula_check",
        }

    def _maybe_release_graph_after_complete(self) -> None:
        if self.status != "completed":
            return
        active_pre = any(e.get("scope") == "pre_accumulation" for e in self.edit_stack)
        if not active_pre:
            self._release_graph("complete")
        else:
            # keep the graph alive only so a pre-accumulation edit can be rolled back/rewound
            pass

    def _release_graph(self, reason: str) -> bool:
        if self._graph_released:
            return False
        self._graph_released = True
        self._graph_released_reason = str(reason)
        # drop references to autograd graph and captured tensors
        self.capture = None
        self.raw = {}
        self._total_loss_tensor = None
        self.shadow = None
        for n in self.nodes:
            n["tensor"] = None
            n["saved"] = {}
            n["annotations"] = {}
            n["extra_forward_context"] = None
        for g in self.group_info["groups"]:
            g["tensor"] = None
        self.adjoints.clear()
        self.incoming.clear()
        self.tok = None
        try:
            gc.collect()
        except Exception:
            pass
        return True

    def _release_all(self, reason: str) -> None:
        self._release_graph(reason)
        self.param_grads.clear()
        self.param_stats.clear()
        self.param_branches.clear()
        self.adjoints.clear()
        self.incoming.clear()
        self.edit_stack.clear()
        self.history.clear()
        self.volume_rows = []
        self.volume_plan = {}
        self.forward_tokens = {}
        self.nodes = []
        self.reverse_order = []
        self.warnings.clear()
        self.warning_counts.clear()
        self.saturation_records.clear()
        self.reference_check = None
        self._cleared = True
        self._released = True
        self._graph_released = True
        self._graph_released_reason = str(reason)
        self.tok = None
        self.shadow = None
        self.capture = None
        self.raw = {}
        self._total_loss_tensor = None
        self.plan_preview = {}
        self.loss_out = {}
        try:
            gc.collect()
        except Exception:
            pass

    def cancel(self, reason: str = "user_cancel") -> dict[str, Any]:
        self._touch()
        if self.status in ("cancelled", "expired"):
            return {"ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                    "trace_id": self.trace_id, "status": self.status, "cancelled": False,
                    "released": True, "reason": reason, "session": self.state_payload()}
        prev_status = self.status
        self._release_all("cancelled")
        self.status = "cancelled"
        self.cancelled_at = time.time()
        self.release_reason = str(reason)
        self.previous_status = prev_status
        return {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id, "status": "cancelled", "cancelled": True,
            "released": True, "previous_status": prev_status, "reason": str(reason),
            "graph_released": True, "optimizer_applied": False,
            "session": self.state_payload(),
        }

    def expire(self, reason: str = "ttl_expired") -> dict[str, Any]:
        if self.status in ("cancelled", "expired"):
            return self.state_payload()
        self._release_all("expired")
        self.status = "expired"
        self.expired_at = time.time()
        self.release_reason = str(reason)
        return self.state_payload()

    def close(self) -> dict[str, Any]:
        self._release_all("closed")
        self.status = "cancelled"
        self.cancelled_at = self.cancelled_at or time.time()
        self.release_reason = "closed"
        return {"ok": True, "closed": True, "released": True, "trace_id": self.trace_id}

    def __del__(self):  # pragma: no cover - defensive
        try:
            if not self._released:
                self._release_all("deleted")
        except Exception:
            pass

    # ---------------------------------------------------------- gradient edits
    def _current_next_node(self) -> dict[str, Any] | None:
        if self.status != "paused":
            return None
        if self.progress_cursor >= self.total_steps:
            return None
        return self.nodes[self.reverse_order[self.progress_cursor]]

    def _resolve_param_name(self, name: Any) -> str:
        if not isinstance(name, str) or not name.strip():
            raise _err("invalid_request", "param must be a non-empty stored tensor name", reason="invalid_param")
        can = self.group_info["name_to_canonical"].get(str(name))
        if can is None:
            raise _err("invalid_request", f"unknown parameter tensor {name!r}", reason="unknown_tensor", tensor=str(name))
        return can

    def _validate_edit_body(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "edit body must be an object", reason="invalid_request")
        allowed = {"scope", "operation", "value", "region", "boundary_id", "node_id", "param", "command_id"}
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise _err("invalid_request", f"unknown edit field(s): {', '.join(unknown)}", reason="unknown_field", fields=unknown)
        scope = body.get("scope")
        if scope not in ("pre_accumulation", "post_accumulation"):
            raise _err("invalid_request", "scope must be 'pre_accumulation' or 'post_accumulation'",
                       reason="invalid_scope", field="scope")
        operation = body.get("operation")
        if operation not in ("scale", "add", "set", "zero"):
            raise _err("invalid_request", "operation must be one of scale/add/set/zero",
                       reason="invalid_edit", field="operation")
        raw_val = body.get("value", 0.0)
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise _err("invalid_request", "value must be a finite number", reason="invalid_edit", field="value")
        val = float(raw_val)
        if not math.isfinite(val):
            raise _err("invalid_request", "value must be finite (NaN/Inf rejected)", reason="nonfinite_edit_value")
        if operation in ("scale", "add", "set") and "value" not in body:
            raise _err("invalid_request", f"operation {operation!r} requires a finite value", reason="missing_field", field="value")
        region = body.get("region")
        if region is not None and not isinstance(region, Mapping):
            raise _err("invalid_request", "region must be an object", reason="invalid_region")
        if isinstance(region, Mapping) and str(region.get("kind", "all")) not in ("all", "index", "row", "slice"):
            raise _err("invalid_request", "region.kind must be all, index, row or slice", reason="invalid_region")
        return {"scope": scope, "operation": operation, "value": val,
                "region": copy.deepcopy(dict(region)) if isinstance(region, Mapping) else None,
                "boundary_id": body.get("boundary_id", body.get("node_id")),
                "param": body.get("param"), "command_id": body.get("command_id")}

    def _pre_edit_target(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        node = self._current_next_node()
        if node is None:
            raise _err("no_pending_boundary", "no paused reverse boundary is available for a pre-accumulation edit",
                       status=409, reason="no_pending_boundary", state=self.status)
        req_id = body.get("boundary_id")
        if req_id is not None:
            if not _is_int(req_id) or int(req_id) != int(node["id"]):
                raise _err("invalid_edit_target",
                           f"pre-accumulation edits target the next pending boundary {node['id']} ({node['operation']}); got {req_id}",
                           reason="invalid_edit_target", next_boundary_id=int(node["id"]),
                           next_boundary_operation=node["operation"])
        adj = self.adjoints.get(int(node["id"]))
        if adj is None:
            if isinstance(node.get("tensor"), torch.Tensor):
                adj = torch.zeros_like(node["tensor"])
            else:
                raise _err("missing_adjoint", "upstream adjoint buffer is missing", status=409, reason="missing_adjoint")
        return node, adj, node["tensor"]

    def _post_edit_target(self, body: Mapping[str, Any]) -> tuple[str, torch.Tensor]:
        can = self._resolve_param_name(body.get("param"))
        if can in self.frozen_groups:
            raise _err("frozen_parameter_edit", f"parameter {can!r} is frozen; frozen parameters have no accumulated gradient buffer",
                       status=409, reason="frozen_parameter", param=can)
        if can not in self.tracked_groups:
            raise _err("parameter_not_tracked",
                       f"parameter {can!r} is outside the tracked gradient scope; start with a scope including it",
                       status=409, reason="parameter_not_tracked", param=can,
                       tracked=list(self.tracked_groups))
        buf = self.param_grads.get(can)
        if buf is None:
            raise _err("missing_gradient_buffer", f"no accumulated gradient buffer for {can!r}", status=409,
                       reason="missing_gradient_buffer")
        return can, buf

    def preview_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._touch()
        if self._cleared or self.status in ("cancelled", "expired"):
            raise _err("session_closed", f"backward trace is {self.status}", status=409,
                       reason="session_closed", trace_id=self.trace_id, state=self.status)
        req = self._validate_edit_body(body)
        if req["scope"] == "pre_accumulation":
            node, adj, _tensor = self._pre_edit_target(req)
            # account for already queued pending pre-accumulation edits on this boundary
            pending = [
                e for e in self.edit_stack
                if e.get("scope") == "pre_accumulation" and e.get("status") == "pending"
                and e.get("node_id") == int(node["id"])
            ]
            work = adj.detach().clone() if pending else adj
            for e in pending:
                work = _edit_tensor(work, e["operation"], float(e["value"]), e.get("region"))
            before = _tensor_summary(work)
            edited = _edit_tensor(work, req["operation"], req["value"], req["region"], clone=True)
            after = _tensor_summary(edited)
            projected = None
            try:
                local = self._compute_local_vjp(node, edited)
                parent_proj = [
                    {"parent_id": pg["parent_id"], "parent_operation": pg["parent_operation"],
                     "parent_layer": pg["parent_layer"],
                     "contribution_summary": _tensor_summary(pg.get("grad"))}
                    for pg in local["parent_grads"]
                ]
                param_proj = [
                    {"param": pe["entry"]["canonical"], "role": pe["entry"].get("role"),
                     "contribution_summary": _tensor_summary(pe.get("grad")),
                     "will_accumulate": bool(pe["entry"]["canonical"] in self.tracked_groups and pe.get("grad") is not None),
                     "frozen": bool(pe["entry"]["canonical"] in self.frozen_groups)}
                    for pe in local["param_grads"]
                ]
                projected = {"parent_contributions": parent_proj, "parameter_contributions": param_proj,
                             "method": local.get("method"), "formula": local.get("formula")}
            except Exception as exc:
                projected = {"error": f"{type(exc).__name__}: {exc}"}
            return {
                "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                "trace_id": self.trace_id, "preview": True, "scope": "pre_accumulation",
                "target": {"kind": "upstream_adjoint", "boundary_id": int(node["id"]),
                           "node_id": int(node["id"]), "operation": node["operation"],
                           "layer": int(node.get("source_layer", -1)),
                           "slot": int(node.get("slot", -1))},
                "operation": req["operation"], "value": req["value"], "region": req["region"],
                "before": before, "after": after,
                "projected_step": projected,
                "note": "panel-mode preview only: no session state, adjoint, gradient buffer or model weight was modified",
                "labels": {"source": "derived_formula_check"},
            }
        can, buf = self._post_edit_target(req)
        before = _tensor_summary(buf)
        edited = _edit_tensor(buf, req["operation"], req["value"], req["region"], clone=True)
        after = _tensor_summary(edited)
        return {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id, "preview": True, "scope": "post_accumulation",
            "target": {"kind": "accumulated_gradient", "param": can,
                       "aliases": list(self.group_info["by_canonical"][can]["aliases"]),
                       "shape": list(buf.shape)},
            "operation": req["operation"], "value": req["value"], "region": req["region"],
            "before": before, "after": after,
            "note": "panel-mode preview only: no session state or gradient buffer was modified; live weights are untouched",
            "labels": {"source": "derived_formula_check"},
        }

    def apply_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._touch()
        if self._cleared or self.status in ("cancelled", "expired"):
            raise _err("session_closed", f"backward trace is {self.status}", status=409,
                       reason="session_closed", trace_id=self.trace_id, state=self.status)
        if len(self.edit_stack) >= MAX_ACTIVE_EDITS:
            raise _err("too_many_edits", f"at most {MAX_ACTIVE_EDITS} active edits (rollback older edits first)",
                       status=409, reason="too_many_edits", limit=MAX_ACTIVE_EDITS)
        req = self._validate_edit_body(body)
        edit_id = "edit-" + uuid.uuid4().hex[:12]
        snapshot = self._snapshot_dynamic()
        now = time.time()
        if req["scope"] == "pre_accumulation":
            node, adj, _tensor = self._pre_edit_target(req)
            pending = [
                e for e in self.edit_stack
                if e.get("scope") == "pre_accumulation" and e.get("status") == "pending"
                and e.get("node_id") == int(node["id"])
            ]
            work = adj.detach().clone() if pending else adj
            for e in pending:
                work = _edit_tensor(work, e["operation"], float(e["value"]), e.get("region"))
            before = _tensor_summary(work)
            edited = _edit_tensor(work, req["operation"], req["value"], req["region"], clone=True)
            after = _tensor_summary(edited)
            record = {
                "edit_id": edit_id, "scope": "pre_accumulation",
                "operation": req["operation"], "value": req["value"], "region": req["region"],
                "boundary_id": int(node["id"]), "node_id": int(node["id"]),
                "boundary_operation": node["operation"],
                "param": None, "status": "pending",
                "revision": self.revision + 1, "before": before, "after": after,
                "applied_stats": None,
                "note": "pending pre-accumulation adjoint edit; applied when the next reverse step executes the target boundary. Rollback restores the pre-edit state.",
                "created_at": now, "snapshot": snapshot,
            }
            self.edit_stack.append(record)
            self.revision += 1
            return {
                "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                "trace_id": self.trace_id, "applied": True, "preview": False,
                "edit": self._edit_public(record),
                "session": self.state_payload(),
                "note": "pre-accumulation edit queued for the next boundary; call step to execute it. No weights changed.",
            }
        can, buf = self._post_edit_target(req)
        before = _tensor_summary(buf)
        _edit_tensor(buf, req["operation"], req["value"], req["region"], clone=False)
        st = _tensor_summary(buf)
        self.param_stats[can] = st
        after = copy.deepcopy(st)
        record = {
            "edit_id": edit_id, "scope": "post_accumulation",
            "operation": req["operation"], "value": req["value"], "region": req["region"],
            "boundary_id": None, "node_id": None, "boundary_operation": None,
            "param": can, "status": "applied",
            "revision": self.revision + 1, "before": before, "after": after,
            "applied_stats": {"param": can, "buffer_after": copy.deepcopy(st)},
            "note": "post-accumulation gradient buffer edit applied to the session buffer only; adjoint propagation and live model weights are unchanged.",
            "created_at": now, "snapshot": snapshot,
        }
        self.edit_stack.append(record)
        self.revision += 1
        return {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id, "applied": True, "preview": False,
            "edit": self._edit_public(record),
            "session": self.state_payload(),
            "note": "post-accumulation gradient edit applied to the session gradient buffer only. No weights changed; no optimizer update was applied.",
        }

    def rollback_edit(self, edit_id: Any = None) -> dict[str, Any]:
        self._touch()
        if self._cleared or self.status in ("cancelled", "expired"):
            raise _err("session_closed", f"backward trace is {self.status}", status=409,
                       reason="session_closed", trace_id=self.trace_id, state=self.status)
        if not self.edit_stack:
            raise _err("no_edits", "there is no active gradient edit to roll back", status=409, reason="no_edits")
        if edit_id is not None:
            if not isinstance(edit_id, str) or self.edit_stack[-1].get("edit_id") != edit_id:
                raise _err("edit_order", "rollback is LIFO: only the latest active edit can be rolled back",
                           status=409, reason="edit_order", latest_edit_id=self.edit_stack[-1].get("edit_id"))
        record = self.edit_stack.pop()
        rewound = self._restore_dynamic(record["snapshot"])
        self.revision += 1
        # if completed with no remaining pre edits, release retained graph
        self._maybe_release_graph_after_complete()
        if self.status == "completed" and not any(e.get("scope") == "pre_accumulation" for e in self.edit_stack):
            self._maybe_release_graph_after_complete()
        public = self._edit_public(record)
        public["status"] = "rolled_back"
        return {
            "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
            "trace_id": self.trace_id, "rolled_back": True, "edit": public,
            "rewound_steps": int(rewound), "status": self.status,
            "session": self.state_payload(),
            "note": "dynamic reverse state restored from the snapshot recorded before the edit; live weights unchanged",
        }

    def cancel_edit(self) -> dict[str, Any]:
        """Discard the latest pending pre-accumulation edit without stepping (rollback alias)."""
        if not self.edit_stack:
            raise _err("no_edits", "there is no active gradient edit to cancel", status=409, reason="no_edits")
        return self.rollback_edit()


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class BackwardManager:
    def __init__(self, *, ttl_seconds: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS):
        self.ttl_seconds = float(ttl_seconds)
        self.max_sessions = int(max_sessions)
        self.sessions: dict[str, BackwardSession] = {}
        self._lock = threading.RLock()
        self._counter = 0

    def _expire_due(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else float(now)
        expired = []
        for tid, sess in list(self.sessions.items()):
            if sess.status in ("cancelled", "expired"):
                continue
            if sess.ttl_seconds > 0 and now - sess.last_used > sess.ttl_seconds:
                sess.expire("ttl_expired")
                expired.append(tid)
        return expired

    def expire_due(self, now: float | None = None) -> list[str]:
        with self._lock:
            return self._expire_due(now)

    def sessions_public(self) -> list[dict[str, Any]]:
        with self._lock:
            self._expire_due()
            out = []
            for s in self.sessions.values():
                out.append({
                    "trace_id": s.trace_id, "status": s.status,
                    "released": bool(s._released), "graph_released": bool(s._graph_released),
                    "created_at": s.created_at, "last_used": s.last_used,
                    "progress": {"cursor": s.progress_cursor if not s._cleared else 0,
                                 "total_steps": s.total_steps if not s._cleared else 0},
                    "binding": copy.deepcopy(s.binding),
                })
            return out

    def get(self, trace_id: Any, *, touch: bool = True) -> BackwardSession:
        if not isinstance(trace_id, str) or not trace_id:
            raise _err("invalid_request", "trace_id must be a non-empty string", reason="missing_field", field="trace_id")
        with self._lock:
            self._expire_due()
            sess = self.sessions.get(trace_id)
            if sess is None:
                raise _err("not_found", f"unknown backward trace {trace_id!r}", status=404, reason="trace_not_found")
            if touch:
                sess._touch()
            return sess

    def start(self, body: Mapping[str, Any], *, model: Any, tok: Any, model_revision: int,
              model_id: str | None, model_info: Mapping[str, Any] | None,
              corpus_store: Any, vocab_store: Any, batch_store: Any,
              state_revision: int = 0) -> dict[str, Any]:
        with self._lock:
            self._expire_due()
            if not isinstance(body, Mapping):
                raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
            unknown = sorted(str(k) for k in body.keys() if str(k) not in ALLOWED_START_FIELDS)
            if unknown:
                raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                           reason="unknown_field", fields=unknown, allowed=sorted(ALLOWED_START_FIELDS))
            if model is None or tok is None:
                raise _err("model_unloaded", "load a model and tokenizer before starting a backward trace",
                           status=409, reason="model_unloaded")
            ok, why = _supports_backward(model)
            if not ok:
                raise _err("backward_unsupported",
                           f"bounded backward trace is not available for this model architecture ({type(model).__name__})",
                           status=409, reason=why or "unsupported_model", architecture=type(model).__name__,
                           supported_architectures=["glassbox_decoder"],
                           note="the current bounded tracer targets the dense decoder glassbox Model; other architectures keep the ticket-43 loss trace and existing v1 behavior")
            plan_id = body.get("plan_id")
            if not isinstance(plan_id, str) or not plan_id.strip():
                raise _err("invalid_request", "plan_id must be a non-empty batch plan id", reason="missing_field", field="plan_id")
            # Use ticket-43 LossEngine strictly for plan/binding/objective validation and arg parsing.
            eng = LOSSMOD.LossEngine(
                model=model, tok=tok, model_revision=int(model_revision), model_id=model_id,
                model_info=dict(model_info or {}), corpus_store=corpus_store,
                vocab_store=vocab_store, batch_store=batch_store, state_revision=int(state_revision),
            )
            eng._validate_binding(body.get("expected_model_revision"))
            objective = eng._resolve_objective(body.get("objective"))
            if objective != "causal":
                raise _err("objective_unsupported",
                           f"bounded backward boundaries currently support the causal decoder objective; got {objective!r}",
                           status=409, reason="objective_unsupported", objective=objective,
                           supported_objectives=["causal"], architecture=eng.model_desc.get("architecture"))
            plan = eng._load_plan_preview(plan_id, body.get("expected_plan_revision"),
                                          body.get("expected_binding_fingerprint"))
            args = eng._parse_trace_args(body, objective, plan)
            # raw edits passed to compute_loss_bundle
            label_edits = body.get("label_edits")
            weight_edits = body.get("weight_edits")
            nested = body.get("edits")
            if isinstance(nested, Mapping):
                if label_edits is None:
                    label_edits = nested.get("labels")
                if weight_edits is None:
                    weight_edits = nested.get("weights")
            frozen_raw = body.get("frozen_params")
            if frozen_raw is None:
                frozen_names: list[str] = []
            elif isinstance(frozen_raw, str):
                frozen_names = [x.strip() for x in frozen_raw.split(",") if x.strip()]
            elif isinstance(frozen_raw, list) and all(isinstance(x, str) for x in frozen_raw):
                frozen_names = list(frozen_raw)
            else:
                raise _err("invalid_request", "frozen_params must be a list of stored tensor names",
                           reason="invalid_frozen_params")
            scope = body.get("param_scope", "all")
            if not isinstance(scope, str):
                raise _err("invalid_request", "param_scope must be a string", reason="invalid_param_scope")
            layer_raw = body.get("param_layer")
            if layer_raw is not None and not _is_int(layer_raw):
                raise _err("invalid_request", "param_layer must be an integer", reason="invalid_param_layer")
            layer = int(layer_raw) if layer_raw is not None else None
            tracked_names = body.get("tracked_params", body.get("params"))
            if tracked_names is not None and not (isinstance(tracked_names, list) and all(isinstance(x, str) for x in tracked_names)):
                raise _err("invalid_request", "params must be a list of stored tensor names", reason="invalid_params")
            if scope in ("layer", "layer_mlp", "layer_attention", "layer_norms") and layer is None:
                raise _err("invalid_request", "param_layer is required for layer parameter scopes",
                           reason="invalid_param_layer")
            # Shadow model + weight groups
            shadow, group_info = _make_shadow_model(model)
            capture = ForwardCapture()
            loss_out = LOSSMOD.compute_loss_bundle(
                shadow, tok, plan["preview"], objective=objective, mode=args["mode"],
                smoothing=float(args["smoothing"]), dropout_prob=args["dropout_prob"],
                dropout_seed=int(args["dropout_seed"]), label_edits=label_edits,
                weight_edits=weight_edits, include_gradients=False,
                model_revision=int(model_revision), model_id=model_id, model_info=dict(model_info or {}),
                corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
                plan_id=plan.get("plan_id"), plan_revision=int(plan.get("revision", 0)),
                binding_fingerprint=plan.get("binding_fingerprint"), backward_capture=capture,
            )
            if loss_out.get("empty_batch", {}).get("is_empty") or not isinstance(loss_out.get("_raw", {}).get("total_loss_tensor"), torch.Tensor):
                raise _err("empty_batch_policy", "no included target token contributes to the loss; nothing to differentiate",
                           status=409, reason="empty_batch",
                           policy=loss_out.get("empty_batch", {}).get("policy"))
            trace_id = "bwd-" + uuid.uuid4().hex[:16]
            binding = copy.deepcopy(loss_out.get("binding") or {})
            binding.update({
                "plan_id": plan.get("plan_id"),
                "plan_revision": int(plan.get("revision", 0)),
                "binding_fingerprint": plan.get("binding_fingerprint"),
                "model_revision": int(model_revision),
                "tokenizer_fingerprint": ((loss_out.get("tokenizer") or eng.tok_binding) or {}).get("fingerprint"),
                "objective": objective,
            })
            live_fp = _live_weights_fingerprint(model)
            try:
                sess = BackwardSession(
                    trace_id=trace_id, live_model=model, tok=tok, shadow=shadow,
                    group_info=group_info, loss_out=loss_out, capture=capture, binding=binding,
                    parsed_args=args, plan_preview=plan, tracked_names=tracked_names or [],
                    frozen_names=frozen_names, param_scope=scope, param_layer=layer,
                    model_revision=int(model_revision), model_id=model_id,
                    model_version=int(getattr(model, "version", 0) or 0),
                    live_fingerprint=live_fp,
                    tokenizer_fingerprint=str(binding.get("tokenizer_fingerprint")),
                    ttl_seconds=self.ttl_seconds,
                )
            except Exception:
                try:
                    del shadow, capture, loss_out
                    gc.collect()
                except Exception:
                    pass
                raise
            # enforce session bound: evict oldest cleared/terminal or reject
            active = [s for s in self.sessions.values() if s.status not in ("cancelled", "expired")]
            if len(active) >= self.max_sessions:
                # expire the least-recently used session to stay bounded
                oldest = min(active, key=lambda s: s.last_used)
                oldest.expire("session_limit_evicted")
            self.sessions[trace_id] = sess
            self._counter += 1
            payload = sess.state_payload(include_graph=True)
            payload["optimizer_applied"] = False
            payload["labels"]["session"] = "new paused reverse trace; no gradients have been accumulated and no optimizer exists in this flow"
            return payload

    def step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        allowed = {"trace_id", "count"}
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}", reason="unknown_field", fields=unknown)
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return sess.step(body.get("count", 1))

    def cancel(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        with self._lock:
            sess = self.get(body.get("trace_id"))
            reason = body.get("reason", "user_cancel") if isinstance(body.get("reason", "user_cancel"), str) else "user_cancel"
            return sess.cancel(reason)

    def close(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        with self._lock:
            sess = self.get(body.get("trace_id"))
            out = sess.close()
            self.sessions.pop(sess.trace_id, None)
            return out

    def preview_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return sess.preview_edit({k: v for k, v in body.items() if k != "trace_id"})

    def apply_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return sess.apply_edit({k: v for k, v in body.items() if k != "trace_id"})

    def rollback_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return sess.rollback_edit(body.get("edit_id"))

    def cancel_edit(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return sess.cancel_edit()

    def status(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            sess = self.get(body.get("trace_id"))
            return {"ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
                    "session": sess.state_payload()}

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


def _live_weights_fingerprint(model: Any) -> str:
    h = hashlib.sha256()
    W = getattr(model, "W", {}) or {}
    for k in sorted(W.keys()):
        t = W[k].detach().to("cpu")
        h.update(str(k).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        n = int(t.numel())
        if n <= 20000:
            h.update(t.contiguous().numpy().tobytes())
        else:
            flat = t.reshape(-1)
            idx = torch.linspace(0, n - 1, steps=min(4096, n)).long().clamp_(0, n - 1)
            h.update(flat[idx].contiguous().numpy().tobytes())
    return "sha256:" + h.hexdigest()[:32]


def environment_state(*, model: Any, tok: Any, model_revision: int, model_id: str | None,
                      model_info: Mapping[str, Any] | None, corpus_store: Any, vocab_store: Any,
                      batch_store: Any, state_revision: int = 0) -> dict[str, Any]:
    """State/capability endpoint payload for the Training backward workbench."""
    base: dict[str, Any] = {
        "ok": True, "schema": BACKWARD_SCHEMA, "version": BACKWARD_VERSION,
        "limits": {
            "max_nodes": MAX_NODES, "max_grad_bytes": MAX_GRAD_BYTES,
            "max_capture_bytes": MAX_CAPTURE_BYTES,
            "max_preview_values": MAX_PREVIEW_VALUES, "full_preview_limit": FULL_PREVIEW_LIMIT,
            "max_active_edits": MAX_ACTIVE_EDITS,
            "volume_max_rows": MAX_VOLUME_ROWS,
            "volume_max_tokens": MAX_VOLUME_TOKENS,
            "volume_max_channels": MAX_VOLUME_CHANNELS,
            "session_ttl_seconds": SESSION_TTL_SECONDS,
            "vanish_threshold": VANISH_THRESHOLD, "explode_threshold": EXPLODE_THRESHOLD,
            "saturation_input_threshold": SATURATION_INPUT_THRESHOLD,
            "softmax_saturation_prob": SOFTMAX_SATURATION_PROB,
        },
        "labels": {
            "authoritative": "loss, logits, saved forward values, local VJP contractions, branch sums and accumulated gradients are computed in Python/PyTorch",
            "true_execution": "forward values are captured from the executed pass; each reverse step executes an explicit local VJP contraction and accumulates adjoints",
            "derived": "stats, previews, norms, saturation fractions, warnings and formula checks are derived displays",
            "sampled": "train-mode dropout masks use the local seeded generator; eval mode consumes no RNG",
            "non_mutating": "live model weights, requires_grad flags, .grad buffers and global RNG are never modified; no optimizer is ever run",
            "bounded": "previews are capped, no full Jacobian is materialised, trace steps and gradient buffers are bounded",
        },
        "dropout_policy": "eval mode disables dropout and consumes no RNG; train mode uses a local seeded generator and exposes sampled masks",
        "gradient_edit_policy": {
            "scopes": {
                "pre_accumulation": "edit the next pending boundary's upstream adjoint before local VJP and parameter-gradient accumulation",
                "post_accumulation": "edit the accumulated parameter-gradient buffer after accumulated contributions",
            },
            "operations": ["scale", "add", "set", "zero"],
            "regions": ["all", "index", "row", "slice"],
            "rollback": "LIFO rollback restores dynamic state snapshotted before the edit and rewinds any later steps",
            "weights": "edits target session buffers only; live weights are never changed and no optimizer update is applied",
        },
        "frozen_policy": "frozen_params (stored tensor names) still show local parameter contributions but never accumulate into the gradient buffer",
        "supported_architectures": ["glassbox_decoder"],
        "source_labels": copy.deepcopy(SOURCE_LABELS),
    }
    if model is None or tok is None:
        base.update({"available": False, "reason": "model_unloaded", "model": None, "tokenizer": None,
                     "plans": [], "objective": None, "supported_objectives": [], "environment": "unloaded"})
        return base
    ok, why = _supports_backward(model)
    base["supported"] = bool(ok)
    if not ok:
        base["supported_reason"] = why
    try:
        eng = LOSSMOD.LossEngine(
            model=model, tok=tok, model_revision=int(model_revision), model_id=model_id,
            model_info=dict(model_info or {}), corpus_store=corpus_store,
            vocab_store=vocab_store, batch_store=batch_store, state_revision=int(state_revision),
        )
        st = eng.state()
        tok_fp = eng.tok_binding.get("fingerprint")
        plans = []
        for p in st.get("plans") or []:
            plans.append({
                **copy.deepcopy(p),
                "tokenizer_matches_active": p.get("tokenizer_fingerprint") == tok_fp
                if p.get("tokenizer_fingerprint") is not None else None,
            })
        alias_storage: dict[Any, list[str]] = {}
        if ok:
            for name, t in model.W.items():
                alias_storage.setdefault(_storage_key(t), []).append(name)
        storage_alias_groups = [sorted(v) for v in alias_storage.values() if len(v) > 1]
        try:
            embed_key = model.embed_weight_key()
            unembed_key = model.unembed_weight_key(model.W)
            tied_pair = (embed_key == unembed_key) or any(embed_key in g and unembed_key in g for g in storage_alias_groups)
        except Exception:
            embed_key = unembed_key = None
            tied_pair = bool(getattr(model, "tied", False))
        base.update({
            "available": True, "model": copy.deepcopy(eng.model_desc),
            "tokenizer": copy.deepcopy(eng.tok_binding),
            "binding": copy.deepcopy(st.get("binding") or {}),
            "plans": plans,
            "objectives": {
                "supported": ["causal"] if ok else [],
                "loss_objectives": copy.deepcopy((st.get("objectives") or {})),
                "modes": ["eval", "train"],
                "empty_batch_policy": "no included positive-weight target token means no backward trace (null loss policy)",
            },
            "objective": {
                "supported": ["causal"] if ok else [],
                "default": "causal" if ok else None,
                "specs": copy.deepcopy((st.get("objectives") or {})),
            },
            "dropout_supported": bool(eng.model_desc.get("dropout_supported")),
            "shared_weights": {
                "embed_key": embed_key,
                "unembed_key": unembed_key,
                "tied_embeddings": bool(tied_pair),
                "storage_alias_groups": storage_alias_groups,
                "note": "shared/tied parameter contributions accumulate into one gradient buffer and expose per-use branch history",
            } if ok else {},
            "gradient_scopes": _scope_estimates(model) if ok else [],
            "environment": "loaded",
        })
    except LOSSMOD.LossError as exc:
        base.update({
            "available": False, "reason": exc.code, "error": {"code": exc.code, "message": exc.message,
                                                               "details": copy.deepcopy(exc.details)},
            "model": None, "tokenizer": None, "plans": [], "objective": None,
            "supported_objectives": [], "environment": "error",
        })
    return base


__all__ = [
    "BACKWARD_SCHEMA", "BACKWARD_VERSION", "BackwardError", "BackwardManager",
    "BackwardSession", "ForwardCapture", "environment_state",
]
