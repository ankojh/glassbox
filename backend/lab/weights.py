"""Browsing and editing the raw weights, plus a tiny training loop."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from collections import OrderedDict

import torch
import torch.nn.functional as F

from .analysis import enc

WEIGHTS_SCHEMA = "glassbox.v2.weights"
WEIGHTS_VERSION = 1
DEFAULT_PROBE_TEXT = "The capital of France is Paris."
MAX_TARGETS = 64
MAX_WS_LOG = 64
PATCH_OPS = (
    "cells", "rows", "blocks", "scale", "shuffle", "noise", "prune",
    "low_rank", "quantize", "reset", "reset_all",
)
OP_ALIASES = {"cell": "cells", "row": "rows", "block": "blocks", "resetall": "reset_all"}


class WeightsError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: dict | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details) -> WeightsError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return WeightsError(code, message, status=status, details=d)


def _canonical(payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _dtype_str(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "")


def _jnum(v):
    if isinstance(v, bool) or v is None:
        return v
    try:
        f = float(v)
    except Exception:
        return None
    if not math.isfinite(f):
        return "nan" if math.isnan(f) else ("inf" if f > 0 else "-inf")
    return f


def _tok_text(tok, tid: int) -> str:
    try:
        return str(tok.text(int(tid)))
    except Exception:
        try:
            return str(tok.piece(int(tid)))
        except Exception:
            return str(int(tid))


def _tensor_fingerprint(t: torch.Tensor) -> str:
    x = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(_dtype_str(x).encode("utf-8"))
    h.update(str(tuple(x.shape)).encode("utf-8"))
    try:
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    except Exception:
        h.update(x.float().reshape(-1).numpy().tobytes())
    return h.hexdigest()[:16]


def _storage_key(t: torch.Tensor):
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:
        return id(t)


_FUSED_SLICE_RE = re.compile(r"^(.*\.attn\.c_attn\.(?:weight|bias))\[(q|k|v)\]$")


def _base_weight_name(m, name: str) -> str:
    """Strip a GPT-2 fused slice selector such as [q] to the stored tensor key."""
    match = _FUSED_SLICE_RE.match(str(name))
    if match and match.group(1) in getattr(m, "W", {}):
        return match.group(1)
    return str(name)


def _parse_fused_slice_name(m, name: str):
    """Return (base_key, index_tuple, metadata) for a GPT-2 fused slice edit target."""
    match = _FUSED_SLICE_RE.match(str(name))
    if not match or not bool(getattr(m, "fused_qkv", False)):
        return None
    base, sl = match.group(1), match.group(2)
    W = getattr(m, "W", {})
    if base not in W:
        return None
    d = int(getattr(m, "d", 0) or 0)
    if d <= 0:
        return None
    ranges = {"q": (0, d), "k": (d, 2 * d), "v": (2 * d, 3 * d)}
    s, e = ranges[sl]
    if base.endswith(".weight"):
        t = W[base]
        if t.dim() != 2 or t.shape[1] < 3 * d:
            return None
        idx = (slice(None), slice(s, e))
        meta = {"tensor": base, "slice": sl, "axis": "out", "range": [s, e],
                "orientation": "conv1d_in_out", "slice_relative_coordinates": True,
                "note": "edits apply to this q/k/v slice of the fused GPT-2 c_attn weight only"}
    else:
        t = W[base]
        if t.dim() != 1 or t.numel() < 3 * d:
            return None
        idx = (slice(s, e),)
        meta = {"tensor": base, "slice": sl, "axis": "out", "range": [s, e],
                "orientation": "fused_bias_qkv", "slice_relative_coordinates": True,
                "note": "edits apply to this q/k/v slice of the fused GPT-2 c_attn bias only"}
    return base, idx, meta


def group_of(name: str) -> str:
    raw = str(name)
    base = raw[len("transformer."):] if raw.startswith("transformer.") else raw
    if "embed" in raw or base in ("wte.weight", "wpe.weight"):
        return "embedding"
    if "lm_head" in raw:
        return "output head"
    if raw == "model.norm.weight" or base.startswith("ln_f."):
        return "final norm"
    m = re.match(r"^(?:transformer\.)?h\.(\d+)\.", raw)
    if m:
        return f"layer {m.group(1)}"
    parts = raw.split(".")
    if len(parts) > 2:
        return f"layer {parts[2]}"
    return "other"


def _layer_of(name: str):
    m = re.match(r"^model\.layers\.(\d+)\.(.+)\.weight$", name)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


def _param_axes(name: str, rank: int) -> list[str]:
    raw = str(name)
    base = raw[len("transformer."):] if raw.startswith("transformer.") else raw
    if raw in ("model.embed_tokens.weight", "lm_head.weight") or base == "wte.weight":
        return ["vocab", "hidden"] if rank == 2 else [f"dim{i}" for i in range(rank)]
    if base == "wpe.weight":
        return ["position", "hidden"] if rank == 2 else ["position"]
    if name.endswith("layernorm.weight") or name == "model.norm.weight" or base.startswith(("ln_1.", "ln_2.", "ln_f.")):
        return ["hidden"] if rank == 1 else [f"dim{i}" for i in range(rank)]
    if base.endswith("attn.c_attn.weight"):
        return ["in", "fused_qkv"]
    if base.endswith("attn.c_attn.bias"):
        return ["fused_qkv"]
    if base.endswith("attn.c_proj.weight"):
        return ["in", "out"]
    if base.endswith("mlp.c_fc.weight"):
        return ["in", "ff"]
    if base.endswith("mlp.c_proj.weight"):
        return ["ff", "hidden"]
    _, part = _layer_of(name)
    if part in ("self_attn.q_proj",):
        return ["q_hidden", "hidden"]
    if part in ("self_attn.k_proj", "self_attn.v_proj"):
        return ["kv_hidden", "hidden"]
    if part in ("self_attn.o_proj",):
        return ["hidden", "attn_hidden"]
    elif part in ("mlp.gate_proj", "mlp.up_proj"):
        return ["ff", "hidden"]
    if part == "mlp.down_proj":
        return ["hidden", "ff"]
    if part == "moe.router":
        return ["expert", "hidden"]
    if part and part.endswith((".gate_proj", ".up_proj")) and part.startswith("moe."):
        return ["ff", "hidden"]
    if part and part.endswith(".down_proj") and part.startswith("moe."):
        return ["hidden", "ff"]
    return [f"dim{i}" for i in range(rank)]


def _roles_for(m, name: str) -> list[str]:
    if getattr(m, "family", "") == "gpt2":
        raw = str(name)
        base = raw[len("transformer."):] if raw.startswith("transformer.") else raw
        if base == "wte.weight":
            return ["embedding_lookup", "unembedding_logits"]
        if base == "wpe.weight":
            return ["learned_position_embedding"]
        if base == "ln_f.weight":
            return ["final_norm_gain"]
        if base == "ln_f.bias":
            return ["final_norm_bias"]
        mm = re.match(r"^h\.(\d+)\.(.+)$", base)
        if mm:
            part = mm.group(2)
            if part == "ln_1.weight":
                return ["input_norm_gain"]
            if part == "ln_1.bias":
                return ["input_norm_bias"]
            if part == "ln_2.weight":
                return ["post_attention_norm_gain"]
            if part == "ln_2.bias":
                return ["post_attention_norm_bias"]
            if part == "attn.c_attn.weight":
                return ["fused_qkv_weight", "q_projection", "k_projection", "v_projection"]
            if part == "attn.c_attn.bias":
                return ["fused_qkv_bias", "q_projection", "k_projection", "v_projection"]
            if part == "attn.c_proj.weight":
                return ["o_projection"]
            if part == "attn.c_proj.bias":
                return ["o_projection_bias"]
            if part == "mlp.c_fc.weight":
                return ["up_projection"]
            if part == "mlp.c_fc.bias":
                return ["up_projection_bias"]
            if part == "mlp.c_proj.weight":
                return ["down_projection"]
            if part == "mlp.c_proj.bias":
                return ["down_projection_bias"]
        return ["parameter"]
    if name == "model.embed_tokens.weight":
        U = m.U
        E = m.W.get(name)
        tied = U is E or (_storage_key(U) == _storage_key(E) and int(U.data_ptr()) == int(E.data_ptr()))
        return ["embedding_lookup", "unembedding_logits"] if tied else ["embedding_lookup"]
    if name == "lm_head.weight":
        return ["unembedding_logits"]
    if name == "model.norm.weight":
        return ["final_norm_gain"]
    layer, part = _layer_of(name)
    if layer is not None:
        role_map = {
            "input_layernorm": ["input_norm_gain"],
            "post_attention_layernorm": ["post_attention_norm_gain"],
            "self_attn.q_proj": ["q_projection"],
            "self_attn.k_proj": ["k_projection"],
            "self_attn.v_proj": ["v_projection"],
            "self_attn.o_proj": ["o_projection"],
            "mlp.gate_proj": ["gate_projection"],
            "mlp.up_proj": ["up_projection"],
            "mlp.down_proj": ["down_projection"],
            "moe.router": ["moe_router_weight"],
        }
        if part in role_map:
            return role_map[part]
        moe_part = str(part or "")
        if moe_part.startswith("moe.") and moe_part.endswith(".gate_proj"):
            return ["moe_gate_projection"]
        if moe_part.startswith("moe.") and moe_part.endswith(".up_proj"):
            return ["moe_up_projection"]
        if moe_part.startswith("moe.") and moe_part.endswith(".down_proj"):
            return ["moe_down_projection"]
        return ["parameter"]
    return ["parameter"]


def _alias_pair(m) -> dict:
    W = m.W
    efn = getattr(m, "embed_weight_key", None)
    ufn = getattr(m, "unembed_weight_key", None)
    embed_key = str(efn()) if callable(efn) else "model.embed_tokens.weight"
    unembed_key = str(ufn(W)) if callable(ufn) else ("lm_head.weight" if "lm_head.weight" in W else "model.embed_tokens.weight")
    E = W.get(embed_key)
    U = m.U
    lm_present = unembed_key in W and unembed_key != embed_key
    same_tensor = E is U
    same_storage = bool(E is not None and U is not None and (
        same_tensor or (_storage_key(E) == _storage_key(U) and int(E.data_ptr()) == int(U.data_ptr()))
    ))
    equal_values = bool(E is not None and U is not None and tuple(E.shape) == tuple(U.shape) and torch.equal(E, U))
    if same_storage:
        kind = "true_tied_storage"
        behavior = "same tensor/storage is used as both the embedding lookup table and the unembedding logits matrix; an edit propagates to both uses and must be undone together"
    elif equal_values:
        kind = "equal_values_distinct_storage"
        behavior = "values are equal now but storage is separate; edits to one do not propagate to the other"
    else:
        kind = "distinct"
        behavior = "embedding table and output head have distinct storage and different values"
    return {
        "a": embed_key,
        "b": unembed_key if lm_present else f"{unembed_key} (resolved to {embed_key})",
        "resolved_b": unembed_key,
        "config_tie_word_embeddings": bool(getattr(m, "tied", False)),
        "lm_head_tensor_present": bool(lm_present),
        "same_tensor_object": bool(same_tensor),
        "storage_shared": bool(same_storage),
        "equal_values": bool(equal_values),
        "alias_kind": kind,
        "edit_behavior": behavior,
    }


def _storage_alias_groups(m) -> list[list[str]]:
    groups: dict[int, list[str]] = {}
    for n, t in m.W.items():
        groups.setdefault(_storage_key(t), []).append(n)
    return [g for g in groups.values() if len(g) > 1]


def _aliases_summary(m) -> dict:
    groups = _storage_alias_groups(m)
    pair = _alias_pair(m)
    return {
        "tied_embeddings": pair,
        "storage_alias_groups": groups,
        "equal_value_pairs": [pair] if pair["alias_kind"] == "equal_values_distinct_storage" else [],
        "labels": {
            "true_tied_storage": "same tensor/storage is shared (edits propagate and undo restores the shared storage once)",
            "equal_values_distinct_storage": "values happen to be equal but storage is separate (edits do not propagate)",
            "checked_pairs": "embedding/output-head pair plus every shared-storage group among stored W tensors",
        },
    }


def _inventory(m) -> list[dict]:
    pair = _alias_pair(m)
    groups = _storage_alias_groups(m)
    group_of_name = {}
    for g in groups:
        for n in g:
            group_of_name[n] = [x for x in g if x != n]
    out = []
    for n, w in m.W.items():
        orig = m.original[n]
        axes = _param_axes(n, w.dim())
        alias_kind = "none"
        semantic = []
        pair_a, pair_b = pair.get("a"), pair.get("resolved_b")
        if n in (pair_a, pair_b):
            alias_kind = pair["alias_kind"]
            other = pair_b if n == pair_a else pair_a
            if alias_kind in ("true_tied_storage", "equal_values_distinct_storage") and other != n:
                semantic.append(other)
        shared = group_of_name.get(n, [])
        if shared:
            alias_kind = "shared_storage" if alias_kind == "none" else alias_kind
        out.append({
            "name": n,
            "group": group_of(n),
            "shape": [int(x) for x in w.shape],
            "numel": int(w.numel()),
            "layout": {
                "shape": [int(x) for x in w.shape],
                "strides": [int(x) for x in w.stride()],
                "contiguous": bool(w.is_contiguous()),
                "rank": int(w.dim()),
                "axes": axes,
                "element_size_compute": int(w.element_size()),
                "element_size_storage": int(orig.element_size()),
            },
            "storage_dtype": _dtype_str(orig),
            "compute_dtype": _dtype_str(w),
            "trainable": True,
            "requires_grad": bool(w.requires_grad),
            "trainability": "trainable (optimizer can update this tensor in place)",
            "storage_bytes": int(orig.numel() * orig.element_size()),
            "compute_bytes": int(w.numel() * w.element_size()),
            "roles": _roles_for(m, n),
            "alias": {
                "kind": alias_kind,
                "storage_aliases": shared,
                "semantic_aliases": semantic,
                "tied_pair": pair if n in (pair_a, pair_b) else None,
            },
            "modified": bool(n in m.modified),
        })
    return out


def _inventory_summary(m, inv: list[dict]) -> dict:
    pair = _alias_pair(m)
    return {
        "tensor_count": len(inv),
        "parameter_count": int(sum(x["numel"] for x in inv)),
        "trainable_tensors": sum(1 for x in inv if x["trainable"]),
        "compute_dtype": _dtype_str(next(iter(m.W.values()))) if m.W else None,
        "storage_dtype": _dtype_str(next(iter(m.original.values()))) if m.original else None,
        "compute_bytes": int(sum(x["compute_bytes"] for x in inv)),
        "original_storage_bytes": int(sum(x["storage_bytes"] for x in inv)),
        "modified_count": int(len(m.modified)),
        "modified_tensors": sorted(m.modified)[:64],
        "tied_embeddings": pair,
        "storage_alias_groups": _storage_alias_groups(m),
        "aliases_distinction": {
            "tied_storage": bool(pair["alias_kind"] == "true_tied_storage"),
            "equal_values_only": bool(pair["alias_kind"] == "equal_values_distinct_storage"),
            "alias_kind": pair["alias_kind"],
        },
    }


def _diff_stats(w: torch.Tensor, orig: torch.Tensor) -> dict:
    d = w.float() - orig.float()
    ad = d.abs()
    denom = float(orig.float().norm().item())
    changed = int((d != 0).sum().item())
    res = {
        "changed": changed,
        "diff_norm": float(d.norm().item()),
        "rel_diff": float(d.norm().item() / max(denom, 1e-9)),
        "max_abs_diff": float(ad.max().item()) if ad.numel() else 0.0,
        "mean_abs_diff": float(ad.mean().item()) if ad.numel() else 0.0,
        "top_changed_cells": [],
        "labels": {"kind": "derived diff between current float32 W and immutable bf16 original"},
    }
    if changed and ad.numel():
        flat = ad.reshape(-1)
        k = min(8, int(changed))
        vals, idx = torch.topk(flat, min(flat.numel(), k))
        for v, i in zip(vals.tolist(), idx.tolist()):
            if v <= 0:
                continue
            if w.dim() == 2:
                r, c = divmod(int(i), int(w.shape[1]))
            elif w.dim() == 1:
                r, c = 0, int(i)
            else:
                r, c = int(i), 0
            res["top_changed_cells"].append({"row": int(r), "col": int(c), "abs_diff": float(v)})
    return res


def _stats_detail(m, name: str) -> dict:
    w = m.W[name].float()
    o = m.original[name].float()
    lo, hi = float(w.min().item()), float(w.max().item())
    if w.numel() and hi > lo:
        hist = torch.histc(w.flatten(), bins=60, min=lo, max=hi)
    else:
        hist = torch.zeros(60)
        if w.numel():
            hist[30] = float(w.numel())
    res = {
        "name": name,
        "shape": [int(x) for x in w.shape],
        "numel": int(w.numel()),
        "mean": float(w.mean().item()) if w.numel() else 0.0,
        "std": float(w.std().item()) if w.numel() > 1 else 0.0,
        "min": lo,
        "max": hi,
        "abs_max": float(w.abs().max().item()) if w.numel() else 0.0,
        "abs_mean": float(w.abs().mean().item()) if w.numel() else 0.0,
        "frac_zero": float((w == 0).float().mean().item()) if w.numel() else 0.0,
        "hist": [float(x) for x in hist.tolist()],
        "hist_lo": lo,
        "hist_hi": hi,
        "hist_label": "60-bin derived histogram over the current float32 tensor range",
        "modified": bool(name in m.modified),
        "diff": _diff_stats(w, o),
        "fingerprint": _tensor_fingerprint(w),
        "labels": {"derived": "statistics/histogram/diff computed in Python from the current float32 tensor and immutable original"},
    }
    res.update({
        "diff_norm": res["diff"]["diff_norm"],
        "rel_diff": res["diff"]["rel_diff"],
        "changed": res["diff"]["changed"],
    })
    return res


def _svd_info(m, name: str) -> dict:
    w = m.W[name]
    if w.dim() != 2:
        return {
            "available": False, "reason": "requires_2d", "name": name, "shape": [int(x) for x in w.shape],
            "label": "singular spectrum requires a 2-D weight matrix",
        }
    wf = w.detach().float()
    sv = torch.linalg.svdvals(wf)
    sv2 = sv ** 2
    total = sv2.sum().clamp_min(1e-30)
    energy = torch.cumsum(sv2, 0) / total
    rank = int(min(wf.shape))
    r90 = int((energy < 0.9).sum().item()) + 1
    r99 = int((energy < 0.99).sum().item()) + 1

    def approx(label, r, is_exact=False):
        r = max(1, min(int(r), rank))
        captured = float(energy[r - 1].item()) if sv.numel() else 1.0
        rel_err = math.sqrt(max(0.0, 1.0 - captured))
        return {
            "label": label, "rank": r, "full_rank": rank, "exact": bool(is_exact or r >= rank),
            "approximation": bool(not (is_exact or r >= rank)),
            "energy_captured": captured,
            "reconstruction_error_rel_frobenius": rel_err,
            "reconstruction_error_abs_frobenius": float(torch.sqrt((sv2[r:].sum()).clamp_min(0.0)).item()) if r < sv.numel() else 0.0,
        }

    approximations = [
        approx("exact full spectrum (rank = min(m,n))", rank, True),
        approx("derived rank-90 approximation", r90),
        approx("derived rank-99 approximation", r99),
    ]
    return {
        "available": True,
        "name": name,
        "shape": [int(x) for x in w.shape],
        "modified": bool(name in m.modified),
        "sv": [float(x) for x in sv[:256].tolist()],
        "sv_count": int(sv.numel()),
        "sv_truncated": bool(sv.numel() > 256),
        "energy": [float(x) for x in energy[:256].tolist()],
        "rank": rank,
        "rank90": r90,
        "rank99": r99,
        "approximations": approximations,
        "labels": {
            "derived": "singular values/energies computed in Python from the current float32 tensor",
            "approximation": "rank90/rank99 entries are labelled derived low-rank approximations; full rank is exact",
        },
    }


def _layer_slots(m, layer: int) -> list[int]:
    return [slot for slot, li in enumerate(m.order()) if int(li) == int(layer)]


def _use_sites(m, name: str, row: int | None, col: int | None, tok=None) -> dict:
    w = m.W[name]
    shape = [int(x) for x in w.shape]
    axes = _param_axes(name, w.dim())
    R = 1 if w.dim() == 1 else int(w.shape[0])
    C = int(w.shape[-1]) if w.dim() >= 1 else 1
    if row is None and col is None:
        return {
            "name": name, "shape": shape, "axes": axes, "cell": None,
            "sites_overview": _sites_overview(m, name),
            "labels": {"derived": "structural use sites derived from the model architecture/config and layer order"},
        }
    row = 0 if row is None else row
    col = 0 if col is None else col
    if not (0 <= row < R) or not (0 <= col < C):
        raise _err("invalid_request", f"cell ({row}, {col}) outside tensor {name} shape {shape}", reason="coordinate_out_of_range", row=row, col=col, shape=shape)
    value = float(w[row, col].item()) if w.dim() == 2 else float(w[col].item())
    orig = m.original[name].float()
    oval = float(orig[row, col].item()) if orig.dim() == 2 else float(orig[col].item())
    sites: list[dict] = []
    layer, part = _layer_of(name)
    if name == "model.embed_tokens.weight":
        site = {
            "operation": "embed", "hook": "embed", "slot": -1, "source_layer": -1,
            "tensor_role": "embedding lookup table", "token_id": int(row), "hidden_dim": int(col),
            "role": "embedding row for token id r (hidden component c) is gathered for every context token with that id",
        }
        if tok is not None:
            site["token_text"] = _tok_text(tok, row)
        sites.append(site)
        pair = _alias_pair(m)
        if pair["alias_kind"] == "true_tied_storage":
            sites.append({
                "operation": "logits", "hook": "logits", "slot": -1, "source_layer": -1,
                "tensor_role": "unembedding logits matrix (tied storage with embed_tokens)", "token_id": int(row),
                "hidden_dim": int(col),
                "role": "same stored value is unembedding row for vocabulary token r (contributes hidden c to its logit); edits propagate because storage is truly shared",
            })
    elif name == "lm_head.weight":
        sites.append({
            "operation": "logits", "hook": "logits", "slot": -1, "source_layer": -1,
            "tensor_role": "unembedding logits matrix", "token_id": int(row), "hidden_dim": int(col),
            "role": "unembedding row for vocabulary token r (contributes hidden component c to its logit)",
        })
    elif name == "model.norm.weight":
        sites.append({
            "operation": "final_norm", "hook": "final", "slot": -1, "source_layer": -1,
            "hidden_dim": int(col), "role": "final norm gain for hidden component c applied before unembedding",
        })
    elif layer is not None and part == "input_layernorm":
        slots = _layer_slots(m, layer)
        sites.append({
            "operation": "input_norm", "hook": None, "layer": layer, "slots": slots,
            "hidden_dim": int(col), "active": bool(slots),
            "role": "RMSNorm gain for hidden component c applied to resid_pre before attention",
        })
    elif layer is not None and part == "post_attention_layernorm":
        slots = _layer_slots(m, layer)
        sites.append({
            "operation": "post_attention_norm", "hook": None, "layer": layer, "slots": slots,
            "hidden_dim": int(col), "active": bool(slots),
            "role": "RMSNorm gain for hidden component c applied to resid_mid before the MLP",
        })
    elif layer is not None:
        slots = _layer_slots(m, layer)
        H, Hkv, dh, ff = int(m.H), int(m.Hkv), int(m.dh), int(m.ff)
        rep = max(1, H // Hkv) if Hkv else 1
        if part == "self_attn.q_proj" and w.dim() == 2:
            head, dim = divmod(int(row), dh)
            base = {"layer": layer, "slots": slots, "active": bool(slots), "head": head, "head_kind": "query", "dim": dim, "hidden_in": int(col)}
            sites += [
                {**base, "operation": "q_proj", "hook": "q_proj", "role": "query projection row (head, dim) dotted with residual hidden c"},
                {**base, "operation": "q_reshape", "hook": None, "role": "q projection reshaped into head/dim"},
                {**base, "operation": "rope_q", "hook": None, "role": "query head/dim rotated by RoPE"},
                {**base, "operation": "q", "hook": "q", "role": "effective query value at the q hook boundary"},
            ]
        elif part in ("self_attn.k_proj", "self_attn.v_proj") and w.dim() == 2:
            kv_head, dim = divmod(int(row), dh)
            shared = list(range(kv_head * rep, (kv_head + 1) * rep))
            base = {"layer": layer, "slots": slots, "active": bool(slots), "kv_head": kv_head, "dim": dim, "hidden_in": int(col), "shared_query_heads": shared}
            if part == "self_attn.k_proj":
                sites += [
                    {**base, "operation": "k_proj", "hook": "k_proj", "role": "key projection row (kv_head, dim) dotted with normalized residual hidden c"},
                    {**base, "operation": "k_reshape", "hook": None, "role": "key projection reshaped into kv_head/dim"},
                    {**base, "operation": "rope_k", "hook": None, "role": "key head/dim rotated by absolute position"},
                    {**base, "operation": "k", "hook": "k", "role": "effective key value at the k hook boundary"},
                    {**base, "operation": "cache_write_k", "hook": None, "role": "written into KV cache slot for this token; later tokens attend to it"},
                    {**base, "operation": "cache_read_k", "hook": None, "role": "read back from KV cache for future attention scores"},
                    {**base, "operation": "kv_expand_k", "hook": None, "role": f"lazily shared by query heads {shared} (grouped-query attention)"},
                ]
            else:
                sites += [
                    {**base, "operation": "v_proj", "hook": "v_proj", "role": "value projection row (kv_head, dim) dotted with normalized residual hidden c"},
                    {**base, "operation": "v_reshape", "hook": None, "role": "value projection reshaped into kv_head/dim"},
                    {**base, "operation": "v", "hook": "v", "role": "effective value at the v hook boundary"},
                    {**base, "operation": "cache_write_v", "hook": None, "role": "written into KV cache slot for this token; later tokens attend to it"},
                    {**base, "operation": "cache_read_v", "hook": None, "role": "read back from KV cache for future attention value mixing"},
                    {**base, "operation": "kv_expand_v", "hook": None, "role": f"lazily shared by query heads {shared} (grouped-query attention)"},
                ]
        elif part == "self_attn.o_proj" and w.dim() == 2:
            head, dim = divmod(int(col), dh)
            base = {"layer": layer, "slots": slots, "active": bool(slots), "hidden_out": int(row), "head": head, "head_kind": "query", "dim": dim}
            sites += [
                {**base, "operation": "o_proj", "hook": "o_proj", "role": "attention output projection row hidden_out dotted with z head/dim component"},
                {**base, "operation": "attn_out", "hook": "attn_out", "role": "contributes to attention block output"},
                {**base, "operation": "attn_add", "hook": None, "role": "added to residual stream at resid_mid"},
            ]
        elif part in ("mlp.gate_proj", "mlp.up_proj") and w.dim() == 2:
            neuron = int(row)
            base = {"layer": layer, "slots": slots, "active": bool(slots), "neuron": neuron, "hidden_in": int(col)}
            if part == "mlp.gate_proj":
                sites += [
                    {**base, "operation": "gate_proj", "hook": "gate_proj", "role": "gate projection row for neuron r dotted with post-attention normalized hidden c"},
                    {**base, "operation": "gate_activation", "hook": None, "role": "gate value enters activation"},
                    {**base, "operation": "mlp_product", "hook": None, "role": "multiplies activated gate with up projection for neuron r"},
                    {**base, "operation": "act", "hook": "act", "role": "neuron r's effective activation"},
                ]
            else:
                sites += [
                    {**base, "operation": "up_proj", "hook": "up_proj", "role": "up projection row for neuron r dotted with post-attention normalized hidden c"},
                    {**base, "operation": "mlp_product", "hook": None, "role": "multiplied by activated gate for neuron r"},
                    {**base, "operation": "act", "hook": "act", "role": "neuron r's effective activation"},
                    {**base, "operation": "down_proj", "hook": None, "role": "neuron r feeds column r of down_proj"},
                ]
        elif part == "mlp.down_proj" and w.dim() == 2:
            neuron = int(col)
            base = {"layer": layer, "slots": slots, "active": bool(slots), "hidden_out": int(row), "neuron": neuron}
            sites += [
                {**base, "operation": "down_proj", "hook": "down_proj", "role": "down projection row hidden_out dotted with neuron r activation"},
                {**base, "operation": "mlp_out", "hook": "mlp_out", "role": "contributes to MLP block output"},
                {**base, "operation": "mlp_add", "hook": None, "role": "added to residual stream at resid_post"},
            ]
        if not sites:
            sites.append({
                "operation": "parameter", "hook": None, "layer": layer, "slots": slots,
                "active": bool(slots), "role": "parameter cell used by the layer forward pass",
            })
    return {
        "name": name,
        "shape": shape,
        "axes": axes,
        "cell": {
            "row": int(row), "col": int(col), "value": value, "original": oval,
            "delta": value - oval, "modified": bool(value != oval),
            "use_sites": sites,
        },
        "labels": {
            "derived": "structural use-site trace derived from the model architecture and current layer order; hook/operation names match Model._forward_sequence",
            "values": "value/original read directly from Python float32 W and immutable original tensors",
        },
    }


def _sites_overview(m, name: str) -> list[dict]:
    layer, part = _layer_of(name)
    if name == "model.embed_tokens.weight":
        out = [{"operation": "embed", "role": "gathers row = token id from the vocab x hidden table"}]
        if _alias_pair(m)["alias_kind"] == "true_tied_storage":
            out.append({"operation": "logits", "role": "same table transposed as vocab x hidden unembedding matrix (true tied storage)"})
        return out
    if name == "lm_head.weight":
        return [{"operation": "logits", "role": "hidden @ table.T produces vocabulary logits"}]
    if name == "model.norm.weight":
        return [{"operation": "final_norm", "role": "per-hidden gain before unembedding"}]
    if layer is not None:
        slots = _layer_slots(m, layer)
        return [
            {"operation": "input_norm" if part == "input_layernorm" else
             "post_attention_norm" if part == "post_attention_layernorm" else
             "q_proj" if part == "self_attn.q_proj" else "k_proj" if part == "self_attn.k_proj" else
             "v_proj" if part == "self_attn.v_proj" else "o_proj" if part == "self_attn.o_proj" else
             "gate_proj" if part == "mlp.gate_proj" else "up_proj" if part == "mlp.up_proj" else
             "down_proj", "layer": layer, "slots": slots, "active": bool(slots)}
        ]
    return []


# ---------------------------------------------------------------- patch engine
def _as_int(v, field: str) -> int:
    if isinstance(v, bool) or v is None:
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
        return int(v.strip())
    raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer", field=field)


def _as_float(v, field: str) -> float:
    if isinstance(v, bool) or v is None:
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    try:
        f = float(v)
    except Exception:
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number", field=field)
    if not math.isfinite(f):
        raise _err("invalid_request", f"{field} must be finite", reason="nonfinite_number", field=field)
    return f


def _normalize_op(op: str) -> str:
    s = str(op or "").strip().lower()
    s = OP_ALIASES.get(s, s)
    if s not in PATCH_OPS:
        raise _err("invalid_request", f"unknown weights patch op {op!r}", reason="unknown_op", op=str(op))
    return s


def resolve_target_names(m, op: str, params: dict) -> list[str]:
    op_n = OP_ALIASES.get(str(op or "").strip().lower(), str(op or "").strip().lower())
    raw = params.get("names")
    if raw is None:
        if params.get("name") is not None:
            raw = [params["name"]]
        elif op_n == "reset_all":
            raw = sorted(m.W.keys())
        else:
            raise _err("invalid_request", "patch requires names list or name", reason="missing_target")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise _err("invalid_request", "names must be a non-empty list of tensor names", reason="missing_target")
    slice_param = params.get("slice")
    if slice_param is not None:
        sl = str(slice_param).strip().lower()
        if sl not in ("q", "k", "v"):
            raise _err("invalid_request", f"fused slice must be 'q', 'k' or 'v' (got {slice_param!r})", reason="invalid_slice", slice=str(slice_param))
        if len(raw) != 1 or not isinstance(raw[0], str):
            raise _err("invalid_request", "slice param requires exactly one base c_attn tensor name", reason="invalid_slice_target")
        raw = [f"{raw[0].strip()}[{sl}]"]
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise _err("invalid_request", "tensor name must be a non-empty string", reason="invalid_target")
        n = item.strip()
        if n.endswith("*"):
            prefix = n[:-1]
            matches = sorted(k for k in m.W if k.startswith(prefix))
            if not matches:
                raise _err("invalid_request", f"no tensor matches {n!r}", reason="unknown_tensor", name=n)
            names.extend(matches)
        elif _parse_fused_slice_name(m, n) is not None:
            names.append(n)
        elif n.endswith(("[q]", "[k]", "[v]")):
            raise _err("invalid_request", f"unknown or unsupported fused slice target {n!r}", reason="unknown_tensor", name=n)
        else:
            if n not in m.W:
                raise _err("invalid_request", f"unknown tensor {n!r}", reason="unknown_tensor", name=n)
            names.append(n)
    names = list(dict.fromkeys(names))
    if len(names) > MAX_TARGETS:
        raise _err("invalid_request", f"at most {MAX_TARGETS} target tensors per patch", reason="too_many_targets", count=len(names))
    return names


def expand_storage_aliases(m, names: list[str]) -> list[str]:
    keys = {_storage_key(m.W[_base_weight_name(m, n)]) for n in names if _base_weight_name(m, n) in m.W}
    out = list(names)
    for n, t in m.W.items():
        if n not in out and _storage_key(t) in keys:
            out.append(n)
    return out


def expanded_target_names(m, op: str, params: dict) -> list[str]:
    names = resolve_target_names(m, op, params)
    return expand_storage_aliases(m, names)


def _region(params: dict, shape2: tuple[int, int], *, allow: bool = True) -> tuple[int, int, int, int]:
    R, C = int(shape2[0]), int(shape2[1])
    keys = ("r0", "r1", "c0", "c1")
    if not allow and any(params.get(k) is not None for k in keys):
        raise _err("invalid_request", "this operation does not accept a region", reason="invalid_region")
    r0 = _as_int(params.get("r0", 0), "r0")
    c0 = _as_int(params.get("c0", 0), "c0")
    r1 = R if params.get("r1") is None else _as_int(params.get("r1"), "r1")
    c1 = C if params.get("c1") is None else _as_int(params.get("c1"), "c1")
    if r0 < 0 or c0 < 0 or r1 > R or c1 > C:
        raise _err("invalid_request", f"region rows {r0}:{r1}, cols {c0}:{c1} outside tensor shape [{R}, {C}]", reason="region_out_of_range", region=[r0, r1, c0, c1], shape=[R, C])
    if r0 >= r1 or c0 >= c1:
        raise _err("invalid_request", f"region rows {r0}:{r1}, cols {c0}:{c1} is empty or reversed", reason="invalid_region", region=[r0, r1, c0, c1], shape=[R, C])
    return r0, r1, c0, c1


def _memory_block(kind: str, **kw) -> dict:
    return {
        "kind": kind,
        "actual_edited_bytes": int(kw.pop("actual_edited_bytes", 0)),
        "original_storage_bytes": int(kw.pop("original_storage_bytes", 0)),
        "labels": {
            "actual": "exact bytes of materialized edited float32 compute tensor in Model.W; originals stay immutable in bf16",
            "simulated": "simulated packed/factor representation estimate; NOT allocated memory and no native low-bit kernel is used",
        },
        **kw,
    }


def _recon_error(before: torch.Tensor, after: torch.Tensor) -> tuple[dict, torch.Tensor]:
    d = after.float() - before.float()
    ad = d.abs()
    denom = float(before.float().norm().item())
    return {
        "max_abs": float(ad.max().item()) if ad.numel() else 0.0,
        "mean_abs": float(ad.mean().item()) if ad.numel() else 0.0,
        "rel_l2": float(d.norm().item() / max(denom, 1e-12)),
        "abs_l2": float(d.norm().item()),
        "compared_elements": int(d.numel()),
    }, d


def _normalize_group_axis(group_axis) -> tuple[str, list[str], list[str]]:
    g = "row" if group_axis is None else str(group_axis).strip().lower()
    if g in ("row", "rows", "last", "axis1", "1", "per_row", "along_row"):
        return "row", ["out"], ["in"]
    if g in ("col", "cols", "column", "columns", "first", "axis0", "0", "per_col", "along_col"):
        return "col", ["in"], ["out"]
    if g in ("tensor", "all", "none", "per_tensor", ""):
        return "tensor", [], ["out", "in"]
    raise _err("invalid_request", f"unknown quantize group_axis {group_axis!r} (use row, col or tensor)", reason="invalid_group_axis", group_axis=str(group_axis))


def _normalize_rounding(rounding) -> str:
    r = "nearest_even" if rounding is None else str(rounding).strip().lower()
    if r in ("nearest_even", "nearest", "round", "round_half_to_even", "round_half_even", "even"):
        return "nearest_even"
    raise _err("invalid_request", f"unsupported rounding mode {rounding!r} (use nearest_even)", reason="invalid_rounding", rounding=str(rounding))


def _quantize_region(sub: torch.Tensor, *, bits: int, group_axis: str, symmetric: bool) -> tuple[torch.Tensor, dict]:
    orig_shape = tuple(int(x) for x in sub.shape)
    x = sub.detach().float()
    if x.dim() == 1:
        x2 = x.reshape(1, -1)
    elif x.dim() == 2:
        x2 = x
    else:
        raise _err("invalid_request", "quantize supports 1-D or 2-D tensors", reason="invalid_shape", shape=list(orig_shape))
    R, C = int(x2.shape[0]), int(x2.shape[1])
    norm_axis, group_axes, reduce_axes = _normalize_group_axis(group_axis)
    if norm_axis == "row":
        reduce_dims = (1,)
    elif norm_axis == "col":
        reduce_dims = (0,)
    else:
        reduce_dims = (0, 1)
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    lo = x2.amin(dim=reduce_dims, keepdim=True)
    hi = x2.amax(dim=reduce_dims, keepdim=True)
    tiny = 1e-12
    if symmetric:
        smin = -qmax
        smax = qmax
        scale = torch.maximum(lo.abs(), hi.abs()) / float(qmax)
        scale = scale.clamp_min(tiny)
        zero_point = torch.zeros_like(scale)
        q_float = x2 / scale
        q_unclamped = torch.round(q_float)
    else:
        qrange = float(qmax - qmin)
        constant = (hi == lo)
        scale_range = ((hi - lo) / qrange).clamp_min(tiny)
        # Exact special case for constant groups (including negative constants and zero):
        # choose q=0 with scale 1 for zero, q=sign-extreme with scale |c|/bound otherwise, zp=0.
        scale_const = torch.where(
            lo < 0,
            lo.abs() / float(abs(qmin)),
            torch.where(lo > 0, lo / float(qmax), torch.ones_like(lo)),
        ).clamp_min(tiny)
        scale = torch.where(constant, scale_const, scale_range)
        zp_raw = torch.round(float(qmin) - lo / scale)
        zp_clamped = zp_raw.clamp(float(qmin), float(qmax))
        zero_point = torch.where(constant, torch.zeros_like(scale), zp_clamped)
        q_float = x2 / scale + zero_point
        q_unclamped = torch.round(q_float)
        smin, smax = qmin, qmax
    low_mask = q_unclamped < float(smin)
    high_mask = q_unclamped > float(smax)
    q = q_unclamped.clamp(float(smin), float(smax))
    dequant = (q - zero_point) * scale
    if not symmetric:
        # constant groups are represented exactly; avoid float32 multiply round-off drift
        dequant = torch.where(constant.expand_as(dequant), lo.expand_as(dequant), dequant)
    dequant = dequant.reshape(orig_shape)
    q_flat = q.reshape(-1)
    zp_flat = zero_point.reshape(-1)
    scale_flat = scale.reshape(-1)
    n_groups = int(scale_flat.numel())
    group_size = float(int(x2.numel()) // max(1, n_groups))
    zero_point_fraction = float(zp_raw.ne(zp_clamped).float().mean().item()) if not symmetric else 0.0
    # count groups whose raw zero point exceeded quantized range
    zp_clip_groups = int(zp_raw.ne(zp_clamped).sum().item()) if not symmetric else 0
    const_groups = int(constant.sum().item()) if not symmetric else 0
    const_mask = constant.reshape(-1) if not symmetric else torch.zeros(n_groups, dtype=torch.bool)
    const_err = 0.0
    if const_groups:
        # compare original x layout matching dequant
        dm2 = dequant.reshape(orig_shape).float()
        if x.dim() == 1:
            dm2 = dm2.reshape(1, -1)
        err_const = (dm2 - x2).abs()
        const_mask2 = constant.expand_as(err_const)
        const_err = float(err_const[const_mask2].max().item()) if bool(const_mask2.any()) else 0.0
    neg_ext = {
        "min": float(lo.min().item()),
        "max": float(hi.max().item()),
        "min_quantized": int(q_flat.min().item()),
        "max_quantized": int(q_flat.max().item()),
        "low_clipped_count": int(low_mask.sum().item()),
        "high_clipped_count": int(high_mask.sum().item()),
    }
    zp_bytes = 1 if bits <= 8 else 2
    packed_bytes = int(math.ceil(x.numel() * bits / 8.0))
    scale_bytes = int(n_groups * 4)
    zp_bytes_total = int(n_groups * zp_bytes)
    sim_total = packed_bytes + scale_bytes + zp_bytes_total
    actual_bytes = int(x.numel() * 4)
    sim = _memory_block(
        "simulated_affine_quantization" if not symmetric else "simulated_symmetric_quantization",
        actual_edited_bytes=actual_bytes,
        packed_code_bytes=packed_bytes,
        scale_bytes=scale_bytes,
        zero_point_bytes=zp_bytes_total,
        total_bytes=sim_total,
        saved_vs_actual_bytes=actual_bytes - sim_total,
        bits=int(bits),
        effective_bits_per_weight=float(sim_total * 8.0 / max(1, x.numel())),
        group_count=n_groups,
        zero_point_bytes_per_group=zp_bytes,
        note="integer codes packed at the requested bit width + float32 scales + 1/2-byte zero points per group; materialized tensor remains float32",
    )
    diag = {
        "bits": int(bits),
        "bits_label": f"{int(bits)}-bit signed integer",
        "qmin": int(qmin),
        "qmax": int(qmax),
        "symmetric": bool(symmetric),
        "rounding": "nearest_even",
        "group_axis": norm_axis,
        "group_axes": group_axes,
        "reduce_axes": reduce_axes,
        "group_count": n_groups,
        "group_size": group_size,
        "scale_dtype": "float32",
        "zero_point_dtype": "int8" if bits <= 8 else "int16",
        "scales": [float(v) for v in scale_flat[:128].tolist()],
        "scales_truncated": bool(n_groups > 128),
        "scales_summary": {
            "count": n_groups, "min": float(scale_flat.min().item()), "max": float(scale_flat.max().item()),
            "mean": float(scale_flat.mean().item()),
        },
        "zero_points": [float(v) for v in zp_flat[:128].tolist()],
        "zero_points_truncated": bool(n_groups > 128),
        "zero_points_summary": {
            "count": n_groups, "min": float(zp_flat.min().item()), "max": float(zp_flat.max().item()),
            "mean": float(zp_flat.mean().item()), "unique_count": int(torch.unique(zp_flat).numel()),
        },
        "zero_point_clipping": {"groups_clamped": zp_clip_groups, "fraction": zero_point_fraction},
        "clipping": {
            "low": int(low_mask.sum().item()), "high": int(high_mask.sum().item()),
            "total": int(low_mask.sum().item() + high_mask.sum().item()),
            "fraction": float((low_mask.sum().item() + high_mask.sum().item()) / max(1, x.numel())),
        },
        "constant_groups": const_groups,
        "constant_group_max_error": float(const_err),
        "negative_extremes": neg_ext,
        "simulated_memory": sim,
    }
    return dequant, diag


def _compute_new_tensor(m, name: str, before: torch.Tensor, op: str, params: dict, shared_cache: dict | None = None):
    """Return (after, details, simulated_memory) for one target without mutating before."""
    slice_info = _parse_fused_slice_name(m, name)
    if slice_info is not None:
        base, idx, meta = slice_info
        before_full = before
        before_sub = before_full[idx].detach().clone()
        orig_full = m.original[base]
        orig_sub = orig_full[idx]
        shim = type("_SliceShim", (), {})()
        shim.W = {name: before_sub}
        shim.original = {name: orig_sub}
        after_sub, sub_details, sim = _compute_new_tensor(shim, name, before_sub, op, params, shared_cache)
        after_full = before_full.clone()
        after_full[idx] = after_sub.to(dtype=after_full.dtype)
        details = dict(sub_details or {})
        details["fused_slice"] = dict(meta)
        details["fused_slice"]["before_slice_summary"] = {"shape": list(before_sub.shape), "numel": int(before_sub.numel())}
        return after_full, details, sim
    w = before
    R = 1 if w.dim() == 1 else int(w.shape[0])
    C = int(w.shape[-1]) if w.dim() >= 1 else 1
    orig = m.original[name]
    orig_bytes = int(orig.numel() * orig.element_size())
    actual_bytes = int(w.numel() * w.element_size())
    if op == "reset" or op == "reset_all":
        after = orig.float().clone()
        return after, {"op": op, "restored_from": "immutable original bf16 tensor cast to float32"}, None
    if op == "cells":
        raw_cells = params.get("cells")
        if raw_cells is None and all(k in params for k in ("row", "col", "value")):
            raw_cells = [[params.get("row"), params.get("col"), params.get("value")]]
        if not isinstance(raw_cells, (list, tuple)) or not raw_cells:
            raise _err("invalid_request", "cells requires a non-empty list of [row, col, value]", reason="invalid_cells")
        cells = []
        for i, item in enumerate(raw_cells):
            if isinstance(item, dict):
                if not all(k in item for k in ("row", "col", "value")):
                    raise _err("invalid_request", f"cell {i} requires row, col and value", reason="invalid_cell_format")
                r, c, v = item["row"], item["col"], item["value"]
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                r, c, v = item
            else:
                raise _err("invalid_request", f"cell {i} must be [row, col, value]", reason="invalid_cell_format")
            ri = _as_int(r, f"cells[{i}].row")
            ci = _as_int(c, f"cells[{i}].col")
            fv = _as_float(v, f"cells[{i}].value")
            cells.append((ri, ci, fv))
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        for ri, ci, fv in cells:
            if ri < 0 or ri >= view.shape[0] or ci < 0 or ci >= view.shape[1]:
                raise _err("invalid_request", f"cell ({ri}, {ci}) outside tensor {name} shape {list(w.shape)}", reason="cell_out_of_range", row=ri, col=ci, shape=[int(x) for x in w.shape])
            view[ri, ci] = fv
        return after, {"op": "cells", "cells": [[int(r), int(c), float(v)] for r, c, v in cells]}, None
    if op == "rows":
        raw_rows = params.get("rows")
        if raw_rows is None and params.get("row") is not None:
            raw_rows = [params.get("row")]
        if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
            raise _err("invalid_request", "rows requires a non-empty list of row indices", reason="invalid_rows")
        rows = [_as_int(x, "rows") for x in raw_rows]
        mode = str(params.get("mode", "scale")).strip().lower()
        if mode not in ("scale", "zero", "set", "add"):
            raise _err("invalid_request", f"unknown rows mode {mode!r}", reason="invalid_operation_mode")
        factor = _as_float(params.get("factor", 1.0), "factor") if mode == "scale" else None
        value = _as_float(params.get("value", 0.0), "value") if mode in ("set", "add") else None
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        for ri in rows:
            if ri < 0 or ri >= view.shape[0]:
                raise _err("invalid_request", f"row {ri} outside tensor {name} shape {list(w.shape)}", reason="row_out_of_range", row=ri, shape=[int(x) for x in w.shape])
        for ri in rows:
            if mode == "scale":
                view[ri] = view[ri] * factor
            elif mode == "zero":
                view[ri] = 0
            elif mode == "set":
                view[ri] = value
            elif mode == "add":
                view[ri] = view[ri] + value
        return after, {"op": "rows", "rows": rows, "mode": mode, "factor": factor, "value": value}, None
    if op == "blocks":
        r0, r1, c0, c1 = _region(params, (R, C))
        mode = str(params.get("mode", "scale")).strip().lower()
        if mode not in ("scale", "set", "add", "zero", "sign_flip"):
            raise _err("invalid_request", f"unknown blocks mode {mode!r}", reason="invalid_operation_mode")
        factor = _as_float(params.get("factor", 1.0), "factor") if mode == "scale" else None
        value = _as_float(params.get("value", 0.0), "value") if mode in ("set", "add") else None
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        region = view[r0:r1, c0:c1]
        if mode == "scale":
            region *= factor
        elif mode == "set":
            region.fill_(value)
        elif mode == "add":
            region += value
        elif mode == "zero":
            region.zero_()
        elif mode == "sign_flip":
            region.neg_()
        return after, {"op": "blocks", "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1}, "mode": mode, "factor": factor, "value": value}, None
    if op == "scale":
        factor = _as_float(params.get("factor"), "factor")
        r0, r1, c0, c1 = _region(params, (R, C))
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        view[r0:r1, c0:c1] *= factor
        return after, {"op": "scale", "factor": factor, "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1}}, None
    if op == "shuffle":
        seed = _as_int(params.get("seed", 0), "seed")
        r0, r1, c0, c1 = _region(params, (R, C))
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        region = view[r0:r1, c0:c1]
        flat = region.reshape(-1)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(flat.numel(), generator=g)
        shuffled = flat[perm].clone()
        flat.copy_(shuffled)
        return after, {"op": "shuffle", "seed": seed, "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1}, "permutation_size": int(flat.numel())}, None
    if op == "noise":
        seed = _as_int(params.get("seed", 0), "seed")
        std = _as_float(params.get("std", 0.1), "std")
        if std < 0:
            raise _err("invalid_request", "std must be >= 0", reason="invalid_std")
        r0, r1, c0, c1 = _region(params, (R, C))
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        region = view[r0:r1, c0:c1]
        ref_std = float(region.float().std(unbiased=False).item()) if region.numel() > 1 else 0.0
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(region.shape, generator=g, dtype=torch.float32) * std * ref_std
        region.add_(noise.to(region.dtype))
        return after, {
            "op": "noise", "seed": seed, "std": std, "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1},
            "region_std_reference": ref_std, "realized_noise_l2": float(noise.norm().item()),
            "realized_noise_max_abs": float(noise.abs().max().item()) if noise.numel() else 0.0,
        }, None
    if op == "prune":
        fraction = _as_float(params.get("fraction", 0.5), "fraction")
        if fraction < 0 or fraction >= 1:
            raise _err("invalid_request", "fraction must be in [0, 1)", reason="invalid_fraction")
        r0, r1, c0, c1 = _region(params, (R, C))
        after = w.clone()
        view = after if after.dim() == 2 else after[None]
        region = view[r0:r1, c0:c1]
        numel = int(region.numel())
        before_sparsity = float((region == 0).float().mean().item()) if numel else 0.0
        k = int(fraction * numel)
        threshold = None
        if k > 0:
            threshold = float(region.abs().reshape(-1).kthvalue(max(1, k)).values.item())
            region[region.abs() <= threshold] = 0
        # count nonzeros that became zero
        view_before = w if w.dim() == 2 else w[None]
        before_region = view_before[r0:r1, c0:c1]
        zeroed = int(((before_region != 0) & (region == 0)).sum().item())
        after_sparsity = float((region == 0).float().mean().item()) if numel else 0.0
        nnz = int((region != 0).sum().item())
        sparse_bytes = nnz * (4 + 4)  # value float32 + int32 index simulated, bounded metadata omitted
        sim = _memory_block(
            "simulated_sparse_pruning", actual_edited_bytes=actual_bytes, original_storage_bytes=orig_bytes,
            nonzero_elements=nnz, index_bytes=nnz * 4, value_bytes=nnz * 4, total_bytes=int(sparse_bytes),
            saved_vs_actual_bytes=int(actual_bytes - sparse_bytes),
            note="simulated COO-like nonzero payload (float32 value + int32 index); materialized tensor remains dense float32",
        )
        return after, {
            "op": "prune", "fraction": fraction, "threshold": threshold,
            "requested_zero_count": int(k), "zeroed_nonzero_count": zeroed,
            "sparsity_before": before_sparsity, "sparsity_after": after_sparsity,
            "nonzero_after": nnz, "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1},
            "simulated_memory": sim,
        }, sim
    if op == "low_rank":
        if w.dim() != 2:
            raise _err("invalid_request", "low_rank requires a 2-D tensor", reason="low_rank_requires_2d", name=name, shape=[int(x) for x in w.shape])
        r0, r1, c0, c1 = _region(params, (R, C))
        rank = _as_int(params.get("rank"), "rank")
        sub = w[r0:r1, c0:c1]
        full_rank = int(min(sub.shape))
        if rank < 1 or rank > full_rank:
            raise _err("invalid_request", f"rank {rank} outside 1..{full_rank} for region shape {list(sub.shape)}", reason="rank_out_of_range", rank=rank, full_rank=full_rank, shape=[int(x) for x in sub.shape])
        U, S, Vh = torch.linalg.svd(sub.float(), full_matrices=False)
        recon = (U[:, :rank] * S[:rank]) @ Vh[:rank]
        after = w.clone()
        after[r0:r1, c0:c1] = recon.to(after.dtype)
        total_e = (S ** 2).sum().clamp_min(1e-30)
        captured = float(((S[:rank] ** 2).sum() / total_e).item())
        sub_before = sub.clone()
        sub_after = after[r0:r1, c0:c1]
        err, _ = _recon_error(sub_before, sub_after)
        factor_count = int(rank * (sub.shape[0] + sub.shape[1]))
        sim_bytes = int(factor_count * 4)
        sub_actual = int(sub.numel() * 4)
        sim = _memory_block(
            "simulated_low_rank_factors", actual_edited_bytes=actual_bytes, original_storage_bytes=orig_bytes,
            total_bytes=sim_bytes, considered_region_actual_bytes=sub_actual,
            saved_vs_actual_bytes=int(sub_actual - sim_bytes), factor_count=factor_count,
            factor_bytes=sim_bytes, rank=rank, full_rank=full_rank, energy_captured=captured,
            note="simulated two-factor storage rank*(rows+cols)*float32 for the edited region; materialized tensor remains dense float32",
        )
        details = {
            "op": "low_rank", "rank": rank, "full_rank": full_rank,
            "energy_captured": captured, "exact_full_rank": bool(rank >= full_rank),
            "approximation": bool(rank < full_rank),
            "singular_values_kept": [float(x) for x in S[:min(rank, 16)].tolist()],
            "region": {"r0": r0, "r1": r1, "c0": c0, "c1": c1},
            "reconstruction_error": err, "simulated_memory": sim,
            "label": "derived low-rank approximation from exact SVD in Python; rank < full rank is approximate",
        }
        return after, details, sim
    if op == "quantize":
        bits_raw = params.get("bits", 8)
        bits = _as_int(bits_raw, "bits")
        if bits < 2 or bits > 16:
            raise _err("invalid_request", "bits must be an integer in 2..16", reason="bits_out_of_range", bits=bits)
        rounding = _normalize_rounding(params.get("rounding"))
        symmetric = bool(params.get("symmetric", False))
        if not isinstance(params.get("symmetric", False), bool):
            raise _err("invalid_request", "symmetric must be a boolean", reason="invalid_boolean")
        r0, r1, c0, c1 = _region(params, (R, C))
        sub = w[r0:r1, c0:c1] if w.dim() == 2 else w[c0:c1]
        deq, qdiag = _quantize_region(sub, bits=bits, group_axis=params.get("group_axis", "row"), symmetric=symmetric)
        after = w.clone()
        if w.dim() == 2:
            after[r0:r1, c0:c1] = deq
            sub_before = w[r0:r1, c0:c1]
        else:
            after[c0:c1] = deq
            sub_before = w[c0:c1]
        err, _ = _recon_error(sub_before, after[r0:r1, c0:c1] if w.dim() == 2 else after[c0:c1])
        qdiag["rounding"] = rounding
        qdiag["reconstruction_error"] = err
        qdiag["region"] = {"r0": r0, "r1": r1, "c0": c0, "c1": c1}
        details = {"op": "quantize", **qdiag, "simulated_memory": qdiag["simulated_memory"]}
        return after, details, qdiag["simulated_memory"]
    raise _err("invalid_request", f"unknown weights patch op {op!r}", reason="unknown_op", op=str(op))


def apply_patch_to_weights(m, op: str, params: dict) -> dict:
    """Validate, compute all new tensors, then commit atomically. Original tensors never mutate."""
    op_n = _normalize_op(op)
    p = copy.deepcopy(dict(params or {}))
    names = resolve_target_names(m, op_n, p)
    expanded = expand_storage_aliases(m, names)
    # group expanded names by shared storage; apply once per unique storage group
    groups: "OrderedDict[int, list[str]]" = OrderedDict()
    for n in expanded:
        groups.setdefault(_storage_key(m.W[_base_weight_name(m, n)]), []).append(n)
    computed = {}
    diagnostics = []
    total_changed = 0
    total_sim = 0
    all_sim = True
    actual_total = 0
    storage_total = 0
    for key, group_names in groups.items():
        rep = group_names[0]
        base_name = _base_weight_name(m, rep)
        before = m.W[base_name].detach().clone()
        after, details, sim = _compute_new_tensor(m, rep, before, op_n, p)
        if not bool(torch.isfinite(after).all()):
            raise _err("invalid_request", f"patch produced non-finite values for {rep}", reason="nonfinite_result", name=rep)
        err, _ = _recon_error(before, after)
        changed = int((after != before).sum().item())
        changed_global = int((after != before).sum().item())
        # global compare for whole tensor; if region patch changed count is same tensor comparison
        actual_bytes = int(after.numel() * after.element_size())
        storage_bytes = int(sum(m.original[_base_weight_name(m, n)].numel() * m.original[_base_weight_name(m, n)].element_size() for n in group_names) / max(1, len(group_names)))
        storage_bytes = int(m.original[base_name].numel() * m.original[base_name].element_size())
        diag = {
            "name": rep,
            "base_name": base_name,
            "names": list(group_names),
            "shape": [int(x) for x in before.shape],
            "numel": int(before.numel()),
            "changed_values": changed_global,
            "reconstruction_error": err,
            "actual_memory_bytes": actual_bytes,
            "original_storage_bytes": storage_bytes,
            "simulated_memory": sim,
            "details": details,
        }
        diagnostics.append(diag)
        computed[key] = (group_names, after)
        total_changed += changed_global
        actual_total += actual_bytes
        storage_total += storage_bytes
        if sim is None:
            all_sim = False
        else:
            total_sim += int(sim.get("total_bytes", 0))
    # commit: in-place copies preserve tensor object/storage identity and true alias sharing
    with torch.no_grad():
        for key, (group_names, after) in computed.items():
            for n in group_names:
                base_n = _base_weight_name(m, n)
                target = m.W[base_n]
                if tuple(target.shape) == tuple(after.shape):
                    target.copy_(after.to(dtype=target.dtype))
                else:
                    m.W[base_n] = after.to(dtype=target.dtype).clone()
    for n in expanded:
        base_n = _base_weight_name(m, n)
        if base_n in m.W and tuple(m.W[base_n].shape) == tuple(m.original[base_n].shape) and torch.equal(m.W[base_n], m.original[base_n].float()):
            m.modified.discard(base_n)
        elif base_n in m.W:
            m.modified.add(base_n)
    memory = _memory_block(
        "patch_memory_summary",
        actual_edited_bytes=actual_total,
        original_storage_bytes=storage_total,
        simulated_bytes=int(total_sim) if all_sim and diagnostics else None,
        saved_vs_actual_bytes=int(actual_total - total_sim) if all_sim and diagnostics else None,
        simulated_applicable=bool(all_sim and diagnostics),
        labels={
            "actual": "exact bytes of materialized edited float32 compute tensors in Model.W; originals stay immutable in bf16",
            "simulated": "simulated packed/factor representation estimate only when applicable; no native low-bit or sparse kernel is used",
        },
    )
    return {
        "op": op_n,
        "params": p,
        "targets": list(names),
        "expanded_targets": list(expanded),
        "groups": [{"storage_key": int(k), "names": g} for k, g in groups.items()],
        "changed_values": int(total_changed),
        "reconstruction_error": {
            "max_abs": max((d["reconstruction_error"]["max_abs"] for d in diagnostics), default=0.0),
            "mean_abs": max((d["reconstruction_error"]["mean_abs"] for d in diagnostics), default=0.0),
            "rel_l2": max((d["reconstruction_error"]["rel_l2"] for d in diagnostics), default=0.0),
            "compared_elements": int(sum(d["reconstruction_error"]["compared_elements"] for d in diagnostics)),
            "labels": {"kind": "derived per-target reconstruction error against pre-patch tensor (max/mean across targets)"},
        },
        "memory": memory,
        "diagnostics": diagnostics,
        "details": diagnostics[0]["details"] if len(diagnostics) == 1 else None,
        "labels": {
            "authoritative": "patch arithmetic executed in Python on float32 Model.W tensors; original bf16 tensors remain immutable",
            "memory": "actual_edited_bytes counts materialized float32 edits; simulated_bytes is an estimate, clearly labelled and never claimed as allocated storage",
            "aliasing": "shared-storage alias groups are patched once; distinct tensors that merely have equal values are patched independently",
        },
    }


# ----------------------------------------------------------------- model effects
def _probe_prepare(tok, text=None):
    txt = DEFAULT_PROBE_TEXT if text is None else str(text)
    if not txt.strip():
        raise _err("invalid_request", "probe_text must be non-empty", reason="invalid_probe")
    try:
        ids = [int(x) for x in tok.encode(txt)]
    except Exception as exc:
        raise _err("invalid_request", f"probe_text could not be encoded: {type(exc).__name__}: {exc}", reason="invalid_probe")
    ids = ids[:64]
    if not ids:
        raise _err("invalid_request", "probe_text encoded to zero tokens", reason="invalid_probe")
    return txt, ids


def _probe_tokens(tok, ids):
    return [{"id": int(i), "text": _tok_text(tok, int(i))} for i in ids]


def _probe_fit(m, ids):
    """Truncate probe tokens to the model's finite position context (learned position tables)."""
    cfg = getattr(m, "cfg", {}) or {}
    try:
        max_pos = int(cfg.get("max_position_embeddings")) if cfg.get("max_position_embeddings") is not None else None
    except Exception:
        max_pos = None
    if max_pos is not None and max_pos > 0 and len(ids) > max_pos:
        return list(ids[:max_pos])
    return list(ids)


def _probe_logits(m, ids):
    ids = _probe_fit(m, ids)
    x = torch.tensor([list(ids)], dtype=torch.long)
    pos = torch.arange(len(ids), dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = m.forward(x, pos, logits="last")
    lg = out.logits[0].detach().float().clone()
    ms = (time.perf_counter() - t0) * 1000.0
    return lg, ms


def _logits_summary(lg: torch.Tensor | None, tok) -> dict | None:
    if lg is None:
        return None
    lf = lg.detach().float().reshape(-1)
    if lf.numel() == 0:
        return None
    p = torch.softmax(lf, -1)
    k = min(5, int(p.numel()))
    tv, ti = torch.topk(p, k)
    top1 = int(ti[0].item())
    return {
        "numel": int(lf.numel()),
        "top1_id": top1,
        "top1_text": _tok_text(tok, top1),
        "top1_prob": float(tv[0].item()),
        "top5": [
            {"id": int(i), "text": _tok_text(tok, int(i)), "p": float(v)}
            for v, i in zip(tv.tolist(), ti.tolist())
        ],
    }


def compare_weight_logits(a: torch.Tensor | None, b: torch.Tensor | None, tok, *, label_a: str, label_b: str) -> dict:
    if a is None or b is None:
        return {"available": False, "reason": "logits_unavailable", "label_a": label_a, "label_b": label_b}
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.shape != bf.shape or af.numel() == 0:
        return {"available": False, "reason": "shape_mismatch", "label_a": label_a, "label_b": label_b}
    d = (af - bf).abs()
    denom = float(bf.norm().item())
    sa = _logits_summary(af, tok)
    sb = _logits_summary(bf, tok)
    return {
        "available": True,
        "label_a": label_a,
        "label_b": label_b,
        "max_abs_diff": float(d.max().item()),
        "mean_abs_diff": float(d.mean().item()),
        "rel_l2_diff": float((af - bf).norm().item() / max(denom, 1e-12)),
        "exact_equal": bool(torch.equal(af, bf)),
        "top1_match": bool(sa and sb and sa["top1_id"] == sb["top1_id"]),
        "top1_prob_diff": abs(float(sa["top1_prob"]) - float(sb["top1_prob"])) if sa and sb else None,
        "a": sa,
        "b": sb,
        "labels": {"kind": "derived comparison of authoritative Python held-out probe logits", "source_a": label_a, "source_b": label_b},
    }


def _effect_payload(before_lg, after_lg, tok, probe: dict, *, restored_lg=None) -> dict:
    comparison = compare_weight_logits(after_lg, before_lg, tok, label_a="weights after patch", label_b="weights before patch")
    res = {
        "measured": bool(before_lg is not None and after_lg is not None),
        "probe": probe,
        "before": _logits_summary(before_lg, tok),
        "after": _logits_summary(after_lg, tok),
        "comparison": comparison,
        "restore": None,
        "labels": {
            "measurement": "authoritative Python full forward of the held-out probe prompt under current model weights/knobs; logits='last' at the final token",
            "derived": "diff statistics and top-k probabilities are derived from those measured logits; costs/memory are reported separately",
        },
    }
    if restored_lg is not None:
        rc = compare_weight_logits(restored_lg, before_lg, tok, label_a="weights after restore", label_b="weights before patch")
        res["restore"] = {
            "comparison": rc,
            "restored_exact": bool(rc.get("available") and rc.get("exact_equal")),
            "restored_max_abs_diff": rc.get("max_abs_diff"),
            "summary": _logits_summary(restored_lg, tok),
            "labels": {"kind": "held-out logits measured after restoring the original tensor snapshot"},
        }
    return res


def _probe_info(text, ids, tok, ms=None) -> dict:
    return {
        "text": text,
        "token_ids": [int(i) for i in ids],
        "tokens": _probe_tokens(tok, ids),
        "token_count": len(ids),
        "position": "last",
        "forward_ms": _jnum(ms) if ms is not None else None,
        "held_out": True,
        "labels": {"source": "held-out probe prompt independent of session context/cache; forward pass is read-only"},
    }


# --------------------------------------------------------------------- inspect
def inspect_weights(s, m, tok, params: dict | None = None) -> dict:
    p = dict(params or {})
    inv = _inventory(m)
    aliases = _aliases_summary(m)
    summary = _inventory_summary(m, inv)
    name = p.get("name")
    selected = None
    cell = None
    if name is not None:
        if not isinstance(name, str) or name not in m.W:
            raise _err("invalid_request", f"unknown tensor {name!r}", reason="unknown_tensor", name=str(name))
        meta = next(x for x in inv if x["name"] == name)
        selected = {
            "name": name,
            "meta": meta,
            "stats": _stats_detail(m, name),
            "svd": _svd_info(m, name),
            "use_sites_overview": _sites_overview(m, name),
        }
        if p.get("row") is not None or p.get("col") is not None:
            row = _as_int(p.get("row", 0), "row")
            col = _as_int(p.get("col", 0), "col")
            cell = _use_sites(m, name, row, col, tok=tok)
        else:
            cell = _use_sites(m, name, None, None, tok=tok)
    return {
        "schema": WEIGHTS_SCHEMA,
        "version": WEIGHTS_VERSION,
        "ok": True,
        "action": "inspect",
        "bind": {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "model_version": int(getattr(m, "version", 0)),
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "weights_fingerprint": hashlib.sha256("".join(f"{x['name']}:{x['modified']}" for x in inv).encode()).hexdigest()[:16],
        },
        "inventory": inv,
        "alias_summary": aliases,
        "summary": summary,
        "selected": selected,
        "cell": cell,
        "labels": {
            "authoritative": "inventory/layout/alias metadata and cell values read from Python Model.W and immutable Model.original",
            "derived": "statistics, histograms, SVD spectrum/approximations, diffs and structural use sites are derived metadata bound to the returned revisions",
            "aliases": "true tied storage is detected from actual tensor storage/data pointers; equal values with distinct storage are labelled separately",
        },
    }


def _clone_model_for_preview(m, target_names: list[str]):
    touched_keys = {_storage_key(m.W[_base_weight_name(m, n)]) for n in target_names if _base_weight_name(m, n) in m.W}
    W = dict(m.W)
    storage_clones: dict[int, torch.Tensor] = {}
    for n, t in m.W.items():
        k = _storage_key(t)
        if k in touched_keys:
            if k not in storage_clones:
                storage_clones[k] = t.detach().clone()
            W[n] = storage_clones[k]
    clone = copy.copy(m)
    clone.W = W
    clone.original = m.original  # immutable shared read-only
    clone.modified = set(getattr(m, "modified", set()) or set())
    clone.knobs = dict(getattr(m, "knobs", {}) or {})
    clone.norm_eps_overrides = dict(getattr(m, "norm_eps_overrides", {}) or {})
    clone.version = int(getattr(m, "version", 0))
    return clone


def preview_patch(s, m, tok, op: str, params: dict | None = None, *, probe_text=None, measure: bool = True) -> dict:
    p = copy.deepcopy(dict(params or {}))
    op_n = _normalize_op(op)
    text, ids = _probe_prepare(tok, probe_text if probe_text is not None else p.get("probe_text"))
    ids = _probe_fit(m, ids)
    names = resolve_target_names(m, op_n, p)
    expanded = expand_storage_aliases(m, names)
    clone = _clone_model_for_preview(m, expanded)
    before_lg = after_lg = restored_lg = None
    before_ms = after_ms = restore_ms = None
    if measure:
        before_lg, before_ms = _probe_logits(m, ids)
    # keep pre-patch clones for restoring the isolated clone after measurement
    pre_clone = {_base_weight_name(m, n): clone.W[_base_weight_name(m, n)].detach().clone() for n in expanded if _base_weight_name(m, n) in clone.W}
    # ensure compute-only patch never mutates live model; stdout labels
    patch = apply_patch_to_weights(clone, op_n, p)
    if measure:
        after_lg, after_ms = _probe_logits(clone, ids)
        with torch.no_grad():
            for n, t in pre_clone.items():
                if tuple(t.shape) == tuple(clone.W[n].shape):
                    clone.W[n].copy_(t.to(dtype=clone.W[n].dtype))
        restored_lg, restore_ms = _probe_logits(clone, ids)
    probe = _probe_info(text, ids, tok, before_ms)
    probe["after_forward_ms"] = _jnum(after_ms) if after_ms is not None else None
    probe["restore_forward_ms"] = _jnum(restore_ms) if restore_ms is not None else None
    effect = _effect_payload(before_lg, after_lg, tok, probe, restored_lg=restored_lg) if measure else {
        "measured": False, "reason": "include_model is false", "probe": None,
        "before": None, "after": None, "comparison": None, "restore": None,
    }
    return {
        "schema": WEIGHTS_SCHEMA,
        "version": WEIGHTS_VERSION,
        "ok": True,
        "action": "preview",
        "op": op_n,
        "read_only_preview": True,
        "explicit_commit_required": True,
        "parent_untouched": True,
        "params": p,
        "patch": patch,
        "effect": effect,
        "bind": {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "model_version": int(getattr(m, "version", 0)),
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
        },
        "labels": {
            "authoritative": "patch computed on an isolated lightweight model clone (touched tensors copied; untouched tensors shared read-only); probe logits computed by real Python forward passes",
            "preview": "live session/model/cache were not mutated; applying requires an explicit command",
            "model_effect": "held-out probe logits before/after and after restoring the isolated clone are measured, not estimated",
        },
    }


# ------------------------------------------------------------- live apply/restore
def _cache_live_snapshot(s) -> dict:
    c = s.cache
    return {
        "cache_obj": c,
        "K": [k.detach().clone() for k in c.K],
        "V": [v.detach().clone() for v in c.V],
        "meta": copy.deepcopy(c.meta),
        "hits": int(c.hits), "misses": int(c.misses), "version": int(c.version),
        "log": copy.deepcopy(getattr(c, "log", []) or []),
        "log_seq": int(getattr(c, "log_seq", 0) or 0),
        "policy": str(s.policy),
        "revision": int(s.revision),
    }


def _cache_live_restore(s, snap: dict) -> None:
    c = snap["cache_obj"]
    for l in range(len(c.K)):
        if l < len(snap["K"]):
            c.K[l] = snap["K"][l].detach().clone()
            c.V[l] = snap["V"][l].detach().clone()
    c.meta = copy.deepcopy(snap["meta"])
    c.hits = int(snap["hits"]); c.misses = int(snap["misses"]); c.version = int(snap["version"])
    c.log = copy.deepcopy(snap["log"]); c.log_seq = int(snap["log_seq"])
    s.cache = c
    s.policy = str(snap["policy"])
    s.revision = int(snap["revision"])
    s.trace_dirty = True


# --------------------------------------------------- branch-isolated weights
def _clone_weight_branch_state(st: dict | None) -> dict | None:
    if not st:
        return None
    return {
        "active": bool(st.get("active", False)),
        "last_branch": st.get("last_branch"),
        "baseline": dict(st.get("baseline", {}) or {}),
        "branches": {k: dict(v) for k, v in (st.get("branches", {}) or {}).items()},
    }


def _weight_branch_state(s) -> dict:
    st = getattr(s, "_weights_branch_state", None)
    if not isinstance(st, dict):
        st = {"active": False, "last_branch": None, "baseline": {}, "branches": {}}
        try:
            s._weights_branch_state = st
        except Exception:
            pass
    st.setdefault("baseline", {})
    st.setdefault("branches", {})
    return st


def _ensure_weight_branch_state(s, names: list[str]) -> tuple[dict, object, dict]:
    st = _weight_branch_state(s)
    st["active"] = True
    branch = getattr(s, "branch", None)
    ov = st["branches"].setdefault(branch, {})
    for n in names:
        if n in s.m.W and n not in st["baseline"]:
            st["baseline"][n] = s.m.W[n].detach().clone()
    st["last_branch"] = branch
    return st, branch, ov


def _record_branch_overrides(s, names: list[str], values: dict | None = None) -> None:
    st = getattr(s, "_weights_branch_state", None)
    if not isinstance(st, dict) or not st.get("active"):
        return
    branch = getattr(s, "branch", None)
    ov = st.setdefault("branches", {}).setdefault(branch, {})
    for n in names:
        if n not in s.m.W:
            continue
        src = values.get(n) if isinstance(values, dict) and n in values else s.m.W[n]
        t = src.detach().clone() if isinstance(src, torch.Tensor) else s.m.W[n].detach().clone()
        base = st.get("baseline", {}).get(n)
        if base is not None and tuple(base.shape) == tuple(t.shape) and torch.equal(t, base):
            ov.pop(n, None)
        else:
            ov[n] = t


def copy_branch_weights_on_fork(s, parent_branch, child_branch) -> dict | None:
    """Fork inherits the parent's effective weights at this moment; later edits stay isolated."""
    st = getattr(s, "_weights_branch_state", None)
    if not isinstance(st, dict) or not st.get("active"):
        return None
    parent_ov = dict(st.get("branches", {}).get(parent_branch, {}) or {})
    st.setdefault("branches", {})[child_branch] = dict(parent_ov)
    st["last_branch"] = child_branch
    return {
        "active": True,
        "parent": parent_branch,
        "child": child_branch,
        "inherited_overrides": sorted(parent_ov.keys()),
        "weights_unchanged": True,
        "label": "forked branch inherited the parent's effective float32 weights; subsequent branch patches are isolated",
    }


def switch_branch_weights(s, old_branch, new_branch, *, reason: str = "branch_weights_restore") -> dict:
    """Restore the target branch's actual effective weights on checkout and invalidate cache."""
    st = getattr(s, "_weights_branch_state", None)
    if not isinstance(st, dict) or not st.get("active"):
        return {"active": False, "changed": False, "from_branch": old_branch, "to_branch": new_branch, "reason": "branch_weight_isolation_inactive"}
    baseline = dict(st.get("baseline", {}) or {})
    branches = st.setdefault("branches", {})
    target_ov = dict(branches.get(new_branch, {}) or {})
    branches.setdefault(new_branch, dict(target_ov))
    before_info = _before_info(s)
    changed: list[str] = []
    for name, base in baseline.items():
        if name not in s.m.W:
            continue
        desired = target_ov.get(name, base)
        cur = s.m.W[name]
        if tuple(cur.shape) != tuple(desired.shape):
            continue
        if not torch.equal(cur, desired):
            with torch.no_grad():
                cur.copy_(desired.to(dtype=cur.dtype))
            changed.append(name)
    invalidation = None
    if changed:
        expanded = expand_storage_aliases(s.m, changed)
        for n in expanded:
            if n not in s.m.W:
                continue
            if torch.equal(s.m.W[n], s.m.original[n].float()):
                s.m.modified.discard(n)
            else:
                s.m.modified.add(n)
        invalidation = invalidate_after_weight_change(
            s, op="branch_switch", targets=expanded, before_info=before_info, reason=reason,
        )
    st["last_branch"] = new_branch
    return {
        "active": True,
        "changed": bool(changed),
        "names": changed,
        "from_branch": old_branch,
        "to_branch": new_branch,
        "cache_invalidation": invalidation,
        "effective_override_count": len(target_ov),
        "labels": {
            "effective": "target branch's stored effective float32 weights were applied in place; parent/other branch patches stayed isolated",
            "invalidation": "if effective weights differed across branches, Session.weights_changed invalidated KVCache and logged an invalidate event with exact bytes",
        },
    }


def edit_snapshot(s, names: list[str] | None = None) -> dict:
    m = s.m
    names = list(m.W.keys()) if names is None else list(dict.fromkeys(names))
    names = [n for n in names if n in m.W]
    return {
        "names": names,
        "W": {n: m.W[n].detach().clone() for n in names},
        "modified": set(getattr(m, "modified", set()) or set()),
        "model_version": int(getattr(m, "version", 0)),
        "session_revision": int(s.revision),
        "compute_revision": int(s.compute_revision),
        "cache": _cache_live_snapshot(s),
        "trace_dirty": bool(s.trace_dirty),
        "weight_branch_state": _clone_weight_branch_state(getattr(s, "_weights_branch_state", None)),
    }


def edit_restore(s, snap: dict) -> None:
    m = s.m
    with torch.no_grad():
        for n, t in snap["W"].items():
            if n not in m.W:
                m.W[n] = t.detach().clone()
            elif tuple(m.W[n].shape) == tuple(t.shape):
                m.W[n].copy_(t)
            else:
                m.W[n] = t.detach().clone()
    m.modified = set(snap["modified"])
    m.version = int(snap["model_version"])
    s.revision = int(snap["session_revision"])
    s.compute_revision = int(snap["compute_revision"])
    _cache_live_restore(s, snap["cache"])
    s.trace_dirty = bool(snap.get("trace_dirty", True))
    if "weight_branch_state" in snap:
        cloned = _clone_weight_branch_state(snap.get("weight_branch_state"))
        if cloned is None:
            try:
                delattr(s, "_weights_branch_state")
            except Exception:
                pass
        else:
            s._weights_branch_state = cloned


def invalidate_after_weight_change(s, *, op: str, targets: list[str], before_info: dict, command_id: str | None = None, reason: str = "weights_changed") -> dict:
    """Run the real Session.weights_changed invalidation and record a KVCache log event."""
    m = s.m
    before_cache_version = int(before_info["cache_version"])
    before_policy = str(before_info["policy"])
    old_cache = s.cache
    old_cache_id = id(old_cache)
    s.weights_changed()
    reset = id(s.cache) != old_cache_id
    if not reset and str(s.policy) == "keep":
        # mark stale happened inside weights_changed; bump cache version so dependency/binding notices the mutation
        s.cache.version += 1
    after = {
        "model_version": int(getattr(m, "version", 0)),
        "compute_revision": int(s.compute_revision),
        "session_revision": int(s.revision),
        "cache_version": int(s.cache.version),
        "slots": len(s.cache.meta),
        "bytes": int(s.cache.nbytes()),
        "stale_slots": sum(1 for mt in s.cache.meta if mt.get("stale")),
        "policy": str(s.policy),
    }
    ev = s.cache.record(
        "invalidate",
        reason=reason,
        trigger="weights_patch",
        patch_op=str(op),
        targets=list(targets)[:64],
        command_id=command_id,
        model_version_before=int(before_info["model_version"]),
        model_version_after=after["model_version"],
        compute_revision_before=int(before_info["compute_revision"]),
        compute_revision_after=after["compute_revision"],
        session_revision_before=int(before_info["session_revision"]),
        session_revision_after=after["session_revision"],
        cache_version_before=before_cache_version,
        cache_version_after=after["cache_version"],
        slots_before=int(before_info["slots"]),
        slots_after=after["slots"],
        bytes_before=int(before_info["bytes"]),
        bytes_after=after["bytes"],
        policy_before=before_policy,
        policy_after=after["policy"],
        cache_reset=bool(reset),
    )
    return {
        "reason": reason,
        "cache_reset": bool(reset),
        "policy": str(s.policy),
        "before": copy.deepcopy(before_info),
        "after": after,
        "dependencies_invalidated": True,
        "event": copy.deepcopy(ev),
        "exact_bytes": {"before": int(before_info["bytes"]), "after": int(after["bytes"]), "delta": int(after["bytes"]) - int(before_info["bytes"])},
        "labels": {
            "mechanism": "Session.weights_changed bumped model.version/compute_revision and either reset the truncate-policy cache or marked keep-policy slots stale via KVCache metadata",
            "cache_log": "an explicit invalidate event was appended to the KVCache append/reuse/invalidate/evict/rebuild log; bytes are exact tensor bytes",
        },
    }


def _before_info(s) -> dict:
    c = s.cache
    return {
        "model_version": int(getattr(s.m, "version", 0)),
        "compute_revision": int(s.compute_revision),
        "session_revision": int(s.revision),
        "cache_version": int(c.version),
        "slots": len(c.meta),
        "bytes": int(c.nbytes()),
        "policy": str(s.policy),
        "cache_log_seq": int(getattr(c, "log_seq", 0)),
    }


def apply_patch_live(s, m, tok, op: str, params: dict | None = None, *, measure: bool = True, probe_text=None, command_id: str | None = None):
    p = copy.deepcopy(dict(params or {}))
    op_n = _normalize_op(op)
    text, ids = _probe_prepare(tok, probe_text if probe_text is not None else p.get("probe_text"))
    ids = _probe_fit(m, ids)
    names = expand_storage_aliases(m, resolve_target_names(m, op_n, p))
    before_lg = after_lg = None
    before_ms = after_ms = None
    if measure:
        before_lg, before_ms = _probe_logits(m, ids)
    snap = edit_snapshot(s, names)
    before_info = _before_info(s)
    try:
        _ensure_weight_branch_state(s, names)
        patch = apply_patch_to_weights(m, op_n, p)
        # capture after state for undo/redo redo snapshots
        after_W = {n: m.W[n].detach().clone() for n in snap["names"]}
        after_modified = set(m.modified)
        invalidation = invalidate_after_weight_change(
            s, op=op_n, targets=patch["expanded_targets"], before_info=before_info,
            command_id=command_id, reason="weights_patch",
        )
        if measure:
            after_lg, after_ms = _probe_logits(m, ids)
        _record_branch_overrides(s, snap["names"], values=after_W)
    except Exception:
        try:
            edit_restore(s, snap)
        except Exception:
            pass
        raise
    probe = _probe_info(text, ids, tok, before_ms)
    probe["after_forward_ms"] = _jnum(after_ms) if after_ms is not None else None
    effect = _effect_payload(before_lg, after_lg, tok, probe) if measure else {
        "measured": False, "reason": "include_model is false", "probe": None,
        "before": None, "after": None, "comparison": None, "restore": None,
    }
    after_info = _before_info(s)
    result = {
        "schema": WEIGHTS_SCHEMA,
        "version": WEIGHTS_VERSION,
        "ok": True,
        "action": "apply",
        "op": op_n,
        "accepted": True,
        "changed": bool(patch["changed_values"] > 0 or snap["modified"] != m.modified),
        "command_id": command_id,
        "params": p,
        "patch": patch,
        "effect": effect,
        "cache_invalidation": invalidation,
        "bind": {
            "session_revision_before": int(snap["session_revision"]),
            "session_revision_after": int(s.revision),
            "compute_revision_before": int(snap["compute_revision"]),
            "compute_revision_after": int(s.compute_revision),
            "model_version_before": int(snap["model_version"]),
            "model_version_after": int(getattr(m, "version", 0)),
            "cache_version_before": int(before_info["cache_version"]),
            "cache_version_after": int(s.cache.version),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "cache_log_seq": int(getattr(s.cache, "log_seq", 0) or 0),
            "modified_count": len(m.modified),
        },
        "labels": {
            "authoritative": "live patch mutated float32 Model.W tensors in Python; original bf16 tensors stayed immutable",
            "invalidation": "KVCache was invalidated through Session.weights_changed and a cache invalidate event was logged with exact bytes and model/session revisions",
            "model_effect": "held-out probe logits measured before and after the live patch",
        },
    }
    entry = {
        "op": op_n,
        "params": p,
        "names": list(snap["names"]),
        "before_W": snap["W"],
        "after_W": after_W,
        "before_modified": set(snap["modified"]),
        "after_modified": after_modified,
        "before_model_version": int(snap["model_version"]),
        "baseline_logits": before_lg,
        "after_logits": after_lg,
        "probe": copy.deepcopy(probe),
        "text": text,
        "ids": list(ids),
        "created_at": time.time(),
        "patch_brief": _patch_brief(patch),
        "effect_brief": copy.deepcopy(effect.get("comparison")) if effect.get("comparison") else None,
        "cache_event_seq": invalidation["event"].get("seq"),
    }
    return result, entry


def _patch_brief(patch: dict) -> dict:
    return {
        "op": patch["op"],
        "targets": list(patch["targets"]),
        "expanded_targets": list(patch["expanded_targets"]),
        "changed_values": int(patch["changed_values"]),
        "reconstruction_error": copy.deepcopy(patch["reconstruction_error"]),
        "memory": copy.deepcopy(patch["memory"]),
        "diagnostics": [copy.deepcopy(d) for d in patch.get("diagnostics", [])],
        "params": copy.deepcopy(patch.get("params")),
    }


def restore_entry_live(s, m, tok, entry: dict, *, use_after: bool = False, measure: bool = True, probe_text=None, command_id: str | None = None):
    text, ids = _probe_prepare(tok, probe_text if probe_text is not None else entry.get("text"))
    ids = _probe_fit(m, ids)
    snap = edit_snapshot(s, entry["names"])
    before_lg = after_lg = None
    before_ms = after_ms = None
    if measure:
        before_lg, before_ms = _probe_logits(m, ids)
    before_info = _before_info(s)
    target_W = entry["after_W"] if use_after else entry["before_W"]
    target_mod = entry["after_modified"] if use_after else entry["before_modified"]
    try:
        _ensure_weight_branch_state(s, entry["names"])
        with torch.no_grad():
            for n, t in target_W.items():
                if n not in m.W:
                    m.W[n] = t.detach().clone()
                elif tuple(m.W[n].shape) == tuple(t.shape):
                    m.W[n].copy_(t)
                else:
                    m.W[n] = t.detach().clone()
        m.modified = set(target_mod)
        mode = "redo" if use_after else "undo"
        invalidation = invalidate_after_weight_change(
            s, op=entry["op"], targets=entry["names"], before_info=before_info,
            command_id=command_id, reason="weights_redo" if use_after else "weights_undo",
        )
        if measure:
            after_lg, after_ms = _probe_logits(m, ids)
        _record_branch_overrides(s, entry["names"], values=target_W)
    except Exception:
        try:
            edit_restore(s, snap)
        except Exception:
            pass
        raise
    probe = _probe_info(text, ids, tok, before_ms)
    probe["after_forward_ms"] = _jnum(after_ms) if after_ms is not None else None
    effect = _effect_payload(before_lg, after_lg, tok, probe) if measure else {
        "measured": False, "reason": "include_model is false", "probe": None,
        "before": None, "after": None, "comparison": None, "restore": None,
    }
    baseline_cmp = None
    restored_exact = None
    if measure and entry.get("baseline_logits") is not None and after_lg is not None and not use_after:
        baseline_cmp = compare_weight_logits(after_lg, entry["baseline_logits"], tok, label_a="weights after undo/restore", label_b="weights before original patch")
        restored_exact = bool(baseline_cmp.get("available") and baseline_cmp.get("exact_equal"))
    elif measure and use_after and entry.get("after_logits") is not None and after_lg is not None:
        baseline_cmp = compare_weight_logits(after_lg, entry["after_logits"], tok, label_a="weights after redo", label_b="weights after original patch")
        restored_exact = bool(baseline_cmp.get("available") and baseline_cmp.get("exact_equal"))
    if baseline_cmp is not None:
        effect["restore"] = {
            "comparison": baseline_cmp,
            "restored_exact": restored_exact,
            "restored_max_abs_diff": baseline_cmp.get("max_abs_diff"),
            "summary": _logits_summary(after_lg, tok),
            "labels": {"kind": "held-out probe logits compared with the recorded state before the original patch (undo) or after it (redo)"},
        }
    return {
        "schema": WEIGHTS_SCHEMA,
        "version": WEIGHTS_VERSION,
        "ok": True,
        "action": "redo" if use_after else "undo",
        "op": entry["op"],
        "accepted": True,
        "changed": True,
        "command_id": command_id,
        "restored": {
            "patch_op": entry["op"],
            "restored_state": "after_patch" if use_after else "before_patch",
            "names": list(entry["names"]),
            "restored_exact_to_baseline_logits": restored_exact,
            "baseline_available": bool(baseline_cmp is not None),
            "model_version_before": int(snap["model_version"]),
            "model_version_after": int(getattr(m, "version", 0)),
            "modified_count": len(m.modified),
        },
        "effect": effect,
        "cache_invalidation": invalidation,
        "bind": {
            "session_revision_before": int(snap["session_revision"]),
            "session_revision_after": int(s.revision),
            "compute_revision_before": int(snap["compute_revision"]),
            "compute_revision_after": int(s.compute_revision),
            "model_version_before": int(snap["model_version"]),
            "model_version_after": int(getattr(m, "version", 0)),
            "cache_version_before": int(before_info["cache_version"]),
            "cache_version_after": int(s.cache.version),
            "session_sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "cache_log_seq": int(getattr(s.cache, "log_seq", 0) or 0),
            "modified_count": len(m.modified),
        },
        "labels": {
            "authoritative": "tensor snapshots restored in place in Python; originals remained immutable and modified set restored",
            "restore_evidence": "held-out probe logits measured before/after restore and compared with the recorded baseline state",
            "invalidation": "KVCache invalidated after restore and a cache invalidate event logged",
        },
    }


class Weights:
    def __init__(self, session):
        self.s = session
        self.m = session.m
        self._svd_cache = {}
        self._ws_store: dict[str, dict] = {}
        self._ws_commands: "OrderedDict[str, tuple[str, dict]]" = OrderedDict()

    def list(self):
        out = []
        for n, w in self.m.W.items():
            out.append({
                "name": n, "group": group_of(n), "shape": list(w.shape), "numel": w.numel(),
                "modified": n in self.m.modified,
            })
        return out

    def stats(self, name: str):
        w = self.m.W[name]
        o = self.m.original[name].float()
        hist = torch.histc(w.flatten(), bins=60)
        lo, hi = float(w.min()), float(w.max())
        d = (w - o)
        res = {
            "name": name, "shape": list(w.shape), "mean": float(w.mean()), "std": float(w.std()), "min": lo, "max": hi,
            "abs_mean": float(w.abs().mean()), "frac_zero": float((w == 0).float().mean()),
            "hist": hist.tolist(), "hist_lo": lo, "hist_hi": hi, "modified": name in self.m.modified,
            "diff_norm": float(d.norm()), "rel_diff": float(d.norm() / o.norm().clamp_min(1e-9)), "changed": int((d != 0).sum()),
        }
        return res

    def view(self, name: str, r0=0, c0=0, rows=None, cols=None, max_cells=96, mode="overview", diff=False):
        w = self.m.W[name]
        if diff:
            w = w - self.m.original[name].float()
        if w.dim() == 1:
            w2 = w[None]
        else:
            w2 = w
        R, C = w2.shape
        if mode == "window":
            rows = min(rows or 32, R - r0)
            cols = min(cols or 32, C - c0)
            win = w2[r0:r0 + rows, c0:c0 + cols]
            return {"mode": "window", "r0": r0, "c0": c0, "data": enc(win), "R": R, "C": C}
        # overview: block-average |w| (and signed mean) down to at most max_cells per side
        br = math.ceil(R / max_cells)
        bc = math.ceil(C / max_cells)
        pr, pc = br * math.ceil(R / br) - R, bc * math.ceil(C / bc) - C
        x = F.pad(w2[None, None], (0, pc, 0, pr))[0, 0]
        x = x.reshape(x.shape[0] // br, br, x.shape[1] // bc, bc)
        signed = x.mean((1, 3))
        return {"mode": "overview", "block": [br, bc], "data": enc(signed), "R": R, "C": C}

    def svd(self, name: str):
        w = self.m.W[name]
        key = (name, self.m.version)
        if key in self._svd_cache:
            return self._svd_cache[key]
        if w.dim() != 2:
            return {"error": "1-D tensor"}
        sv = torch.linalg.svdvals(w)
        energy = torch.cumsum(sv ** 2, 0) / (sv ** 2).sum()
        res = {"sv": sv[:256].tolist(), "energy": energy[:256].tolist(), "rank": min(w.shape),
               "rank90": int((energy < 0.9).sum()) + 1, "rank99": int((energy < 0.99).sum()) + 1}
        self._svd_cache = {key: res}
        return res

    def _targets(self, op):
        names = op.get("names") or [op["name"]]
        out = []
        for n in names:
            if n.endswith("*"):
                out += [k for k in self.m.W if k.startswith(n[:-1])]
            else:
                out.append(n)
        return out

    def edit(self, op: dict):
        kind = op["op"]
        m = self.m
        g = torch.Generator().manual_seed(int(op.get("seed", 0)))
        touched = []
        if kind == "reset_all":
            # Always a copy: a float32 original would otherwise be shared, and the next edit would write over it.
            for n in list(m.modified):
                m.W[n] = m.original[n].to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
            touched = list(m.modified)
            m.modified.clear()
            self.s.weights_changed()
            return {"touched": touched}
        for n in self._targets(op):
            w = m.W[n]
            view = w if w.dim() == 2 else w[None]
            r0, r1 = int(op.get("r0", 0)), op.get("r1")
            c0, c1 = int(op.get("c0", 0)), op.get("c1")
            r1 = view.shape[0] if r1 is None else int(r1)
            c1 = view.shape[1] if c1 is None else int(c1)
            region = view[r0:r1, c0:c1]
            if kind == "reset":
                m.W[n] = m.original[n].to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
                m.modified.discard(n)
                touched.append(n)
                continue
            if kind == "set":
                for (r, c, v) in op["cells"]:
                    view[int(r), int(c)] = float(v)
            elif kind == "scale":
                region *= float(op["factor"])
            elif kind == "add":
                region += float(op["value"])
            elif kind == "zero":
                region.zero_()
            elif kind == "noise":
                region += torch.randn(region.shape, generator=g) * float(op.get("std", 0.1)) * region.std()
            elif kind == "sign_flip":
                region.neg_()
            elif kind == "shuffle":
                flat = region.flatten()
                region.copy_(flat[torch.randperm(flat.numel(), generator=g)].view_as(region))
            elif kind == "prune":
                # magnitude pruning: zero the smallest fraction of weights
                frac = float(op.get("fraction", 0.5))
                thr = region.abs().flatten().kthvalue(max(1, int(frac * region.numel()))).values
                region[region.abs() <= thr] = 0
            elif kind == "quantize":
                bits = int(op.get("bits", 8))
                qmax = 2 ** (bits - 1) - 1
                if w.dim() == 2:
                    sc = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
                else:
                    sc = w.abs().max().clamp_min(1e-12) / qmax
                w.copy_((w / sc).round().clamp(-qmax - 1, qmax) * sc)
            elif kind == "low_rank":
                if w.dim() != 2:
                    continue
                r = int(op.get("rank", 32))
                U, S, Vh = torch.linalg.svd(w, full_matrices=False)
                w.copy_((U[:, :r] * S[:r]) @ Vh[:r])
            elif kind == "transpose_swap":
                # swap two rows (e.g. two tokens' embeddings, or two neurons)
                a, b = int(op["a"]), int(op["b"])
                tmp = view[a].clone()
                view[a] = view[b]
                view[b] = tmp
            m.modified.add(n)
            touched.append(n)
        self.s.weights_changed()
        return {"touched": touched}

    # ----------------------------------------------------------------- training
    def scope_params(self, scope: str, layer: int | None):
        names = []
        for n in self.m.W:
            if scope == "all":
                names.append(n)
            elif scope == "embedding" and "embed" in n:
                names.append(n)
            elif scope == "norms" and "norm" in n:
                names.append(n)
            elif scope == "attention" and "self_attn" in n:
                names.append(n)
            elif scope == "mlp" and (".mlp." in n or ".moe." in n):
                names.append(n)
            elif scope == "layer" and layer is not None and f"layers.{layer}." in n:
                names.append(n)
            elif scope == "layer_mlp" and layer is not None and f"layers.{layer}.mlp" in n:
                names.append(n)
        return names

    def token_losses(self, ids: list[int]):
        T = len(ids)
        with torch.no_grad():
            out = self.m.forward(torch.tensor([ids]), torch.arange(T).float(), logits="all")
            lp = torch.log_softmax(out.logits[0, :-1], -1)
            loss = -lp.gather(1, torch.tensor(ids[1:])[:, None]).squeeze(1)
        return loss.tolist()

    def _continue(self, ids: list[int], n: int) -> dict | None:
        """The likeliest continuation of ``ids``, one token at a time. A full run each time, so it reads no cache and
        leaves the session alone. None when the scores are no longer numbers."""
        tok, cfg = self.s.tok, self.m.cfg
        room = int(cfg.get("max_position_embeddings") or 0) or None
        stop, out, ended = {int(tok.eos_id), 0}, [], False
        with torch.no_grad():
            while len(out) < n and (room is None or len(ids) + len(out) <= room):
                seq = ids + out
                row = self.m.forward(torch.tensor([seq]), torch.arange(len(seq)).float()).logits[0]
                if not bool(torch.isfinite(row).all()):
                    return None
                nxt = int(row.argmax())
                if nxt in stop:
                    ended = True
                    break
                out.append(nxt)
        return {"text": tok.decode(out), "ended": ended}

    def train(self, text: str, steps=10, lr=1e-4, scope="all", layer=None, optimizer="adam", only_last=False, prompt_text=None,
              *, guess=False, trainable_groups=None, targets=None, groups=None, layer_rates=None,
              layer_lr_multipliers=None, lora=None, adapter_name=None, exclude=None,
              clip_norm=None, weight_decay=0.0):
        extended = any(x is not None for x in (
            trainable_groups, targets, groups, layer_rates, layer_lr_multipliers, lora, exclude
        ))
        if extended:
            from . import adapt as ADAPT
            try:
                return ADAPT.train_v1(
                    self.m, self.s.tok, self.s, text, steps=steps, lr=lr, scope=scope, layer=layer,
                    optimizer=optimizer, only_last=only_last, prompt_text=prompt_text,
                    trainable_groups=trainable_groups, targets=targets, groups=groups,
                    layer_rates=layer_rates, layer_lr_multipliers=layer_lr_multipliers,
                    lora=lora, adapter_name=adapter_name, exclude=exclude,
                    clip_norm=clip_norm, weight_decay=weight_decay,
                )
            except ADAPT.AdaptError as exc:
                raise _err(exc.code, exc.message, status=exc.status,
                           reason=exc.details.get("reason"), **{k: v for k, v in exc.details.items() if k != "reason"}) from None
        tok = self.s.tok
        ids = tok.encode(text)
        prompt_len = len(tok.encode(prompt_text)) if prompt_text else 0
        if len(ids) < 2:
            return {"error": "need at least 2 tokens"}
        names = self.scope_params(scope, layer)
        if not names:
            return {"error": "no parameters in scope"}
        params = [self.m.W[n] for n in names]
        before = self.token_losses(ids)
        # What it says after the prompt, about as long as the answer it is taught.
        asked = ids[:prompt_len] if guess and 0 < prompt_len < len(ids) else []
        n_guess = max(8, min(24, len(ids) - prompt_len))
        said = self._continue(asked, n_guess) if asked else None
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr) if optimizer == "adam" else torch.optim.SGD(params, lr=lr)
        x = torch.tensor([ids])
        tgt = torch.tensor(ids[1:])
        mask = torch.ones(len(ids) - 1)
        if prompt_len:
            mask[: max(0, prompt_len - 1)] = 0
        if only_last:
            mask[:-1] = 0
        losses, gnorms = [], []
        t0 = time.time()
        try:
            with torch.enable_grad():
                for _ in range(int(steps)):
                    out = self.m.forward(x, torch.arange(len(ids)).float(), logits="all")
                    l = F.cross_entropy(out.logits[0, :-1], tgt, reduction="none")
                    loss = (l * mask).sum() / mask.sum()
                    opt.zero_grad()
                    loss.backward()
                    gnorms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None))))
                    opt.step()
                    losses.append(loss.item())
        finally:
            for p in params:
                p.requires_grad_(False)
                p.grad = None
        self.m.modified.update(names)
        self.s.weights_changed()
        after = self.token_losses(ids)
        # Each loss above was measured before its step, so this one is the only one after the last step.
        loss_after = float((torch.tensor(after) * mask).sum() / mask.sum())
        # Too large a learning rate can push the numbers past what the computer can write down. JSON has no word for
        # that, so such a value goes out as None instead of failing after the weights have already changed.
        losses, gnorms, before, after = ([v if math.isfinite(v) else None for v in x] for x in (losses, gnorms, before, after))
        return {
            "loss_after": loss_after if math.isfinite(loss_after) else None,
            "guess": {"before": said, "after": self._continue(asked, n_guess)} if asked else None,
            "losses": losses, "grad_norms": gnorms, "before": before, "after": after,
            "tokens": [tok.text(i) for i in ids], "params": sum(self.m.W[n].numel() for n in names),
            "n_tensors": len(names), "seconds": time.time() - t0,
        }

    # ------------------------------------------------------------ v2 weights audit
    def inventory(self):
        return _inventory(self.m)

    def inspect(self, params: dict | None = None):
        return inspect_weights(self.s, self.m, self.s.tok, params)

    def svd_info(self, name: str):
        if name not in self.m.W:
            raise _err("invalid_request", f"unknown tensor {name!r}", reason="unknown_tensor", name=str(name))
        return _svd_info(self.m, name)

    def use_sites(self, name: str, row: int | None = None, col: int | None = None):
        if name not in self.m.W:
            raise _err("invalid_request", f"unknown tensor {name!r}", reason="unknown_tensor", name=str(name))
        return _use_sites(self.m, name, row, col, tok=self.s.tok)

    def preview_patch(self, op: str, params: dict | None = None, *, probe_text=None, measure: bool = True):
        with self.s.lock:
            return preview_patch(self.s, self.m, self.s.tok, op, params, probe_text=probe_text, measure=measure)

    def _ws_key(self) -> str:
        return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def _ws(self) -> dict:
        key = self._ws_key()
        ws = self._ws_store.get(key)
        if ws is None:
            ws = {
                "workspace_id": f"weights-v1-{key}",
                "revision": 0,
                "seq": 0,
                "undo": [],
                "redo": [],
                "log": [],
                "last_action": None,
            }
            self._ws_store[key] = ws
            while len(self._ws_store) > 32:
                old_key, _ = next(iter(self._ws_store.items()))
                if old_key == key:
                    break
                self._ws_store.pop(old_key, None)
        return ws

    def _ws_log(self, ws: dict, action: str, result: dict, *, entry: dict | None = None) -> None:
        ws["seq"] = int(ws.get("seq", 0)) + 1
        patch = result.get("patch") or {}
        item = {
            "seq": ws["seq"],
            "action": action,
            "op": result.get("op"),
            "params": copy.deepcopy(result.get("params") or patch.get("params")),
            "targets": list(patch.get("targets") or (entry or {}).get("names") or []),
            "changed": bool(result.get("changed")),
            "reconstruction_error": copy.deepcopy(patch.get("reconstruction_error")),
            "memory": copy.deepcopy(patch.get("memory")) if patch else None,
            "effect": copy.deepcopy((result.get("effect") or {}).get("comparison")),
            "restore": copy.deepcopy((result.get("effect") or {}).get("restore")),
            "restored_exact_to_baseline": bool((result.get("restored") or {}).get("restored_exact_to_baseline_logits")) if action == "undo" else None,
            "model_version_before": (result.get("bind") or {}).get("model_version_before"),
            "model_version_after": (result.get("bind") or {}).get("model_version_after"),
            "session_revision_after": int(self.s.revision),
            "cache_version_after": int(self.s.cache.version),
            "cache_event_seq": (result.get("cache_invalidation") or {}).get("event", {}).get("seq"),
            "at": time.time(),
        }
        ws["log"].append(item)
        if len(ws["log"]) > MAX_WS_LOG:
            ws["log"] = ws["log"][-MAX_WS_LOG:]
        ws["last_action"] = action
        ws["revision"] = int(ws.get("revision", 0)) + 1

    def workspace_summary(self) -> dict:
        key = self._ws_key()
        ws = self._ws_store.get(key)
        c = self.s.cache
        return {
            "schema": WEIGHTS_SCHEMA,
            "version": WEIGHTS_VERSION,
            "workspace_id": ws["workspace_id"] if ws else f"weights-v1-{key}",
            "mode": "v1_branch_live",
            "branch_key": key,
            "active": True,
            "revision": int(ws["revision"]) if ws else 0,
            "seq": int(ws["seq"]) if ws else 0,
            "entries": copy.deepcopy(ws["log"][-32:]) if ws else [],
            "undo_count": len(ws["undo"]) if ws else 0,
            "redo_count": len(ws["redo"]) if ws else 0,
            "last_action": ws.get("last_action") if ws else None,
            "parent": {
                "kind": "v1_session",
                "run_id": getattr(self.s, "run_id", None),
                "branch": getattr(self.s, "branch", None),
                "session_revision": int(self.s.revision),
                "compute_revision": int(self.s.compute_revision),
                "model_version": int(getattr(self.m, "version", 0)),
                "cache_version": int(c.version),
                "cache_bytes": int(c.nbytes()),
                "cache_slots": len(c.meta),
                "policy": str(self.s.policy),
                "modified_weights": sorted(self.m.modified)[:64],
                "sequence": self.s.sequence_fingerprint(),
                "branch_weight_isolation": bool((getattr(self.s, "_weights_branch_state", None) or {}).get("active")),
                "branch_weight_overrides": len((((getattr(self.s, "_weights_branch_state", None) or {}).get("branches", {}) or {}).get(getattr(self.s, "branch", None), {}) or {})),
            },
            "labels": {
                "isolation": "inspect/preview run on isolated lightweight model clones and an immutable original; live session/model/cache are untouched until an explicit command",
                "undo": "branch-scoped undo/redo restores exact per-patch tensor snapshots in place, re-invalidates KVCache via Session.weights_changed with a cache invalidate event, and advances model/session revisions",
                "aliases": "shared-storage alias groups are snapshotted and restored together; originals stay immutable",
            },
        }

    def workspace_state(self, params: dict | None = None) -> dict:
        with self.s.lock:
            out = self.inspect(params or {})
            out["workspace"] = self.workspace_summary()
            out["workspace_revision"] = int(self.workspace_summary()["revision"])
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["model_version"] = int(self.m.version)
            return out

    def apply_patch(self, op: str, params: dict | None = None, *, measure: bool = True, probe_text=None, command_id: str | None = None):
        with self.s.lock:
            result, entry = apply_patch_live(
                self.s, self.m, self.s.tok, op, params, measure=measure,
                probe_text=probe_text, command_id=command_id,
            )
            ws = self._ws()
            ws["undo"].append(entry)
            ws["redo"].clear()
            if len(ws["undo"]) > 16:
                ws["undo"] = ws["undo"][-16:]
            self._ws_log(ws, "apply", result, entry=entry)
            return result

    def undo(self, *, measure: bool = True, probe_text=None, command_id: str | None = None):
        with self.s.lock:
            ws = self._ws()
            if not ws["undo"]:
                raise _err("invalid_transition", "nothing to undo in weights workspace", status=409, reason="undo_empty")
            entry = ws["undo"][-1]
            result = restore_entry_live(
                self.s, self.m, self.s.tok, entry, use_after=False, measure=measure,
                probe_text=probe_text, command_id=command_id,
            )
            ws["undo"].pop()
            ws["redo"].append(entry)
            self._ws_log(ws, "undo", result, entry=entry)
            return result

    def redo(self, *, measure: bool = True, probe_text=None, command_id: str | None = None):
        with self.s.lock:
            ws = self._ws()
            if not ws["redo"]:
                raise _err("invalid_transition", "nothing to redo in weights workspace", status=409, reason="redo_empty")
            entry = ws["redo"][-1]
            result = restore_entry_live(
                self.s, self.m, self.s.tok, entry, use_after=True, measure=measure,
                probe_text=probe_text, command_id=command_id,
            )
            ws["redo"].pop()
            ws["undo"].append(entry)
            self._ws_log(ws, "redo", result, entry=entry)
            return result

    def _unwrap_patch(self, op: str, params: dict) -> tuple[str, dict]:
        op_n = str(op or "").strip().lower()
        if op_n in ("preview", "apply", "patch", "edit", "command"):
            inner = str(params.get("op") or params.get("kind") or "").strip().lower()
            if not inner:
                raise _err("invalid_request", f"{op_n} requires params.op naming a patch operation", reason="missing_patch_op")
            inner_params = {k: v for k, v in params.items() if k not in ("op", "kind")}
            return inner, inner_params
        return op_n, params

    def workspace_preview(self, body: dict | None = None) -> dict:
        body = dict(body or {})
        with self.s.lock:
            expected = body.get("expected_session_revision")
            if expected is not None and int(expected) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected)
            op = str(body.get("op") or "inspect").strip().lower()
            if isinstance(body.get("params"), dict):
                params = copy.deepcopy(body["params"])
            else:
                params = {k: v for k, v in body.items() if k not in ("op", "params", "workspace_id", "expected_revision", "expected_session_revision", "command_id")}
            if op in ("inspect", "state"):
                out = self.inspect(params)
                out["workspace"] = self.workspace_summary()
                out["workspace_revision"] = int(self.workspace_summary()["revision"])
                out["session_revision"] = int(self.s.revision)
                out["session_sequence"] = self.s.sequence_fingerprint()
                out["cache_version"] = int(self.s.cache.version)
                out["explicit_commit_required"] = True
                out["read_only_preview"] = True
                out["parent_untouched"] = True
                return out
            inner, inner_params = self._unwrap_patch(op, params)
            if inner not in PATCH_OPS:
                raise _err("invalid_request", f"operation {op!r} is not previewable as a weights patch", reason="preview_only_op")
            probe_text = inner_params.get("probe_text", body.get("probe_text"))
            include_model = inner_params.get("include_model", body.get("include_model", True))
            out = preview_patch(self.s, self.m, self.s.tok, inner, inner_params, probe_text=probe_text, measure=bool(include_model))
            out["workspace"] = self.workspace_summary()
            out["workspace_revision"] = int(self.workspace_summary()["revision"])
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["model_version"] = int(self.m.version)
            return out

    def workspace_command(self, body: dict | None = None) -> dict:
        body = dict(body or {})
        command_id = str(body.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for weights workspace commands", reason="missing_command_id")
        with self.s.lock:
            op = str(body.get("op") or "").strip().lower()
            params = copy.deepcopy(body["params"]) if isinstance(body.get("params"), dict) else {
                k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
            }
            ws = self._ws()
            fp_payload = {
                "op": op, "params": copy.deepcopy(params), "workspace_id": ws["workspace_id"],
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            if command_id in self._ws_commands:
                old_fp, stored = self._ws_commands[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different weights workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True, "payload_fingerprint": fp}
                return out
            expected = body.get("expected_session_revision")
            if expected is not None and int(expected) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected)
            measure = bool(params.get("include_model", True))
            probe_text = params.get("probe_text")
            if op in ("undo", "redo"):
                out = self.undo(measure=measure, probe_text=probe_text, command_id=command_id) if op == "undo" else self.redo(measure=measure, probe_text=probe_text, command_id=command_id)
            elif op in ("apply", "patch", "edit") or op in PATCH_OPS:
                inner, inner_params = self._unwrap_patch(op, params)
                if inner not in PATCH_OPS:
                    raise _err("invalid_request", f"unknown weights patch operation {inner!r}", reason="unknown_op", op=inner)
                out = self.apply_patch(inner, inner_params, measure=measure, probe_text=probe_text, command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown weights workspace command op {op!r}", reason="unknown_op", op=op)
            out = copy.deepcopy(out)
            out["schema"] = WEIGHTS_SCHEMA
            out["version"] = WEIGHTS_VERSION
            out["ok"] = True
            out["workspace"] = self.workspace_summary()
            out["workspace_revision"] = int(self.workspace_summary()["revision"])
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["model_version"] = int(self.m.version)
            out["command"] = {"id": command_id, "replayed": False, "payload_fingerprint": fp}
            self._ws_commands[command_id] = (fp, copy.deepcopy(out))
            while len(self._ws_commands) > 256:
                self._ws_commands.popitem(last=False)
            return out
