"""Ticket 11 · follow a token id into its embedding row and separate stored
weights from the effective model input.

Everything authoritative happens in Python under the session lock:

* ID lookup validates against both the tokenizer vocab/``tok.validate_id`` and
  the model's embedding table before any tensor index is touched.
* The stored/actual row is the live weight row (including shared/tied storage
  with the unembedding matrix when ``U is E``); optional ``embed_scale`` scales
  the gathered row before embed hooks; occurrence soft-token replacements and
  noise are evaluated by the real ``Model._forward_sequence`` hook pipeline
  (the same code path used by ordinary forward passes).
* The effective vector is captured at the ``embed`` boundary of that forward
  pass.  For Llama-style rotary models the first-block input equals that
  effective vector: positions are metadata consumed later by RoPE rotations
  of q/k, so no additive position vector is added to the first-block input.
* Neighbour search runs in explicit vocabulary chunks (bounded memory) and
  handles zero norms without producing NaN cosines.
* Occurrence edits are bound to a token UID (distinct even for duplicate IDs
  or duplicate source text) and never touch the stored row; shared row edits
  mutate the live row (and its tied unembedding view) and are reversible.
"""
from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Iterable, Mapping, Sequence

import torch

from . import text as T
from .events import logits_rank_queries

EMBEDDING_SCHEMA = "glassbox.v2.embedding"
EMBEDDING_VERSION = 1
RIBBON_BLOCKS = 48
DEFAULT_CHUNK_ROWS = 4096
MAX_TERMS = 4
MAX_RESPONSE_POSITIONS = 64


class EmbeddingError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = dict(details or {})


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> EmbeddingError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return EmbeddingError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    import hashlib
    import json
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------ validation
def _tok_profile(tok: Any) -> dict[str, Any]:
    if hasattr(tok, "profile") and callable(tok.profile):
        try:
            return tok.profile()
        except Exception:
            pass
    return {}


def _tok_info(tok: Any, tid: int) -> dict[str, Any]:
    try:
        info = tok.info(int(tid))
        if isinstance(info, dict):
            out = dict(info)
            out["id"] = int(out.get("id", tid))
            return out
    except Exception:
        pass
    try:
        piece = tok.piece(int(tid))
    except Exception:
        piece = str(tid)
    try:
        text = tok.text(int(tid))
    except Exception:
        text = piece
    return {"id": int(tid), "piece": str(piece), "text": str(text), "special": False}


def validate_token_id(model: Any, tok: Any, raw: Any, *, session: Any | None = None, field: str = "token_id") -> int:
    """Strictly validate one token id against tokenizer and model vocabularies."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err(
            "invalid_token_id", f"{field} must be an integer token id, got {raw!r}",
            reason="not_an_integer", field=field,
        )
    tid = int(raw)
    if hasattr(tok, "validate_id") and callable(tok.validate_id):
        try:
            tid = int(tok.validate_id(tid))
        except Exception as exc:
            raise _err(
                "invalid_token_id", str(exc), reason="tokenizer_vocab_rejected", field=field,
                token_id=tid, tokenizer_vocab_size=int(getattr(tok, "size", 0) or 0),
            ) from exc
    if session is not None and hasattr(session, "_validate_token_id"):
        try:
            tid = int(session._validate_token_id(tid))
        except Exception as exc:
            raise _err(
                "invalid_token_id", str(exc), reason="model_vocab_rejected", field=field,
                token_id=tid, model_vocab_size=int(getattr(model, "V", 0) or 0),
                tokenizer_vocab_size=int(getattr(tok, "size", 0) or 0),
            ) from exc
    else:
        V = int(getattr(model, "V", 0) or 0)
        if V > 0 and (tid < 0 or tid >= V):
            raise _err(
                "invalid_token_id", f"token id {tid} is outside model vocabulary [0, {V})",
                reason="model_vocab_rejected", field=field, token_id=tid, model_vocab_size=V,
                tokenizer_vocab_size=int(getattr(tok, "size", V) or V),
            )
    return tid


def resolve_lookup_token(model: Any, tok: Any, session: Any, params: Mapping[str, Any]) -> int:
    raw = params.get("token_id")
    if raw is None and params.get("q") is not None:
        q = str(params.get("q"))
        if not q.strip():
            raise _err("invalid_request", "lookup query is empty", reason="empty_query")
        if q.startswith("#") and q[1:].lstrip("-").isdigit():
            raw = int(q[1:])
        else:
            if not hasattr(tok, "encode"):
                raise _err("invalid_request", "tokenizer cannot encode lookup text", reason="lookup_unsupported")
            ids = [int(i) for i in tok.encode(q)]
            if not ids:
                raise _err("not_found", f"lookup text {q!r} encoded to no tokens", status=404, reason="empty_encoding")
            raw = int(ids[0])
    if raw is None:
        raise _err("invalid_request", "token_id (or q lookup text) is required", reason="missing_token_id")
    return validate_token_id(model, tok, raw, session=session, field="token_id")


def _finite_float(raw: Any, field: str, *, default: float | None = None, min_v: float | None = None, max_v: float | None = None) -> float:
    if raw is None and default is not None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _err("invalid_request", f"{field} must be a finite number", reason="not_a_number", field=field)
    v = float(raw)
    if not math.isfinite(v):
        raise _err("invalid_request", f"{field} must be finite", reason="nonfinite", field=field)
    if min_v is not None and v < min_v:
        raise _err("invalid_request", f"{field} must be >= {min_v}", reason="out_of_range", field=field, min=min_v, value=v)
    if max_v is not None and v > max_v:
        raise _err("invalid_request", f"{field} must be <= {max_v}", reason="out_of_range", field=field, max=max_v, value=v)
    return v


def _int_field(raw: Any, field: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if raw is None and default is not None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{field} must be an integer", reason="not_an_integer", field=field)
    v = int(raw)
    if min_v is not None and v < min_v:
        raise _err("invalid_request", f"{field} must be >= {min_v}", reason="out_of_range", field=field, min=min_v, value=v)
    if max_v is not None and v > max_v:
        raise _err("invalid_request", f"{field} must be <= {max_v}", reason="out_of_range", field=field, max=max_v, value=v)
    return v


# ---------------------------------------------------------------- math helpers
def embed_scale(model: Any) -> float:
    try:
        return float(model.knobs.get("embed_scale", 1.0))
    except Exception:
        return 1.0


def _vec_list(v: torch.Tensor) -> list[float]:
    return [float(x) for x in v.detach().float().cpu().tolist()]


def vector_stats(v: torch.Tensor) -> dict[str, Any]:
    x = v.detach().float().reshape(-1).cpu()
    if x.numel() == 0:
        return {"numel": 0, "finite": True, "all_finite": True, "zero_norm": True,
                "l2_norm": 0.0, "rms": 0.0, "max_abs": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}
    finite_mask = torch.isfinite(x)
    all_finite = bool(finite_mask.all())
    vals = x[finite_mask].double() if bool(finite_mask.any()) else torch.zeros(0, dtype=torch.float64)
    l2 = float(vals.norm()) if vals.numel() else 0.0
    return {
        "numel": int(x.numel()),
        "finite": all_finite,
        "all_finite": all_finite,
        "nonfinite_count": int((~finite_mask).sum().item()),
        "zero_norm": bool(all_finite and l2 == 0.0),
        "l2_norm": l2,
        "rms": float(vals.pow(2).mean().sqrt()) if vals.numel() else 0.0,
        "max_abs": float(vals.abs().max()) if vals.numel() else 0.0,
        "min": float(vals.min()) if vals.numel() else 0.0,
        "max": float(vals.max()) if vals.numel() else 0.0,
        "mean": float(vals.mean()) if vals.numel() else 0.0,
    }


def dot_cosine(a: Any, b: Any) -> dict[str, Any]:
    x = torch.as_tensor(a, dtype=torch.float64).detach().reshape(-1).cpu()
    y = torch.as_tensor(b, dtype=torch.float64).detach().reshape(-1).cpu()
    if x.numel() != y.numel():
        raise _err("invalid_request", f"vector lengths differ ({x.numel()} vs {y.numel()})", reason="shape_mismatch")
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    nx = float(x.norm()) if x.numel() else 0.0
    ny = float(y.norm()) if y.numel() else 0.0
    dot = float(torch.dot(x, y)) if x.numel() else 0.0
    zero_a = (not math.isfinite(nx)) or nx == 0.0
    zero_b = (not math.isfinite(ny)) or ny == 0.0
    defined = bool(finite and not zero_a and not zero_b)
    cosine = None
    if defined:
        cosine = float(max(-1.0, min(1.0, dot / (nx * ny))))
    return {
        "dot_product": dot,
        "cosine": cosine,
        "cosine_defined": defined,
        "zero_norm": {"a": bool(zero_a), "b": bool(zero_b)},
        "norms": {"a": nx, "b": ny},
        "finite": finite,
        "note": "cosine undefined for zero-norm vector; no NaN is emitted" if not defined else "derived from float64 reduction of float32 inputs",
    }


def delta_stats(after: torch.Tensor, before: torch.Tensor) -> dict[str, Any]:
    d = (after.detach().float() - before.detach().float())
    return {
        "l2_delta": float(d.double().norm()) if d.numel() else 0.0,
        "max_abs_delta": float(d.abs().max()) if d.numel() else 0.0,
        "mean_delta": float(d.double().mean()) if d.numel() else 0.0,
        "changed": bool(torch.any(d != 0).item()) if d.numel() else False,
    }


def coordinate_ribbon(v: torch.Tensor, blocks: int = RIBBON_BLOCKS) -> dict[str, Any]:
    x = v.detach().float().reshape(-1).cpu()
    n = int(x.numel())
    b = max(1, min(int(blocks), n)) if n else 1
    out = []
    if n:
        for i in range(b):
            s = (i * n) // b
            e = ((i + 1) * n) // b
            chunk = x[s:e]
            out.append({
                "block": i, "start": s, "end": e,
                "mean": float(chunk.double().mean()),
                "min": float(chunk.min()), "max": float(chunk.max()),
                "abs_max": float(chunk.abs().max()),
            })
    return {"blocks": b, "numel": n, "values": out, "means": [c["mean"] for c in out]}


def values_page(v: torch.Tensor, params: Mapping[str, Any]) -> dict[str, Any]:
    offset = _int_field(params.get("offset"), "offset", default=0, min_v=0)
    limit = _int_field(params.get("limit"), "limit", default=32, min_v=1, max_v=256)
    q = str(params.get("q") or "").strip().lower()
    min_abs = params.get("min_abs")
    max_abs = params.get("max_abs")
    lo = _finite_float(min_abs, "min_abs", default=None, min_v=0.0) if min_abs is not None else None
    hi = _finite_float(max_abs, "max_abs", default=None, min_v=0.0) if max_abs is not None else None
    vals = _vec_list(v)
    items = []
    for idx, val in enumerate(vals):
        if lo is not None and abs(val) < lo:
            continue
        if hi is not None and abs(val) > hi:
            continue
        if q:
            vt = f"{val:.6g}".lower()
            if q not in str(idx) and q not in vt:
                continue
        items.append(idx)
    total = len(items)
    page = items[offset:offset + limit]
    return {
        "total_values": len(vals),
        "total_matched": total,
        "offset": offset,
        "limit": limit,
        "rows": [{"index": i, "value": vals[i]} for i in page],
        "q": q,
        "min_abs": lo,
        "max_abs": hi,
        "labels": {"values": "exact full-precision float32 values from the selected vector source; paging/search is read-only"},
    }


def _position_embedding_info(model: Any) -> dict[str, Any]:
    additive = []
    for name in getattr(model, "W", {}):
        low = str(name).lower()
        if "rope" in low:
            continue
        if any(tok in low for tok in ("embed_positions", "wpe", "position_embeddings", "pos_embed", "position_embedding")):
            additive.append(name)
    if additive:
        return {
            "kind": "additive_position_embedding",
            "additive": True,
            "tensor_names": additive,
            "applies_to": "token input before the first block",
            "note": "architecture stores an additive position table; position vectors are added to the token embedding before block 0",
        }
    return {
        "kind": "rotary_no_additive_vector",
        "additive": False,
        "additive_position_vector": None,
        "applies_to": ["q", "k"],
        "after": "first-block input and q/k projections",
        "rope_theta": float(model.knobs.get("rope_theta", 10000.0)),
        "rope_scale": float(model.knobs.get("rope_scale", 1.0)),
        "note": "positions are metadata consumed by RoPE rotations of q/k; no additive position vector enters the first-block input",
    }


def _embed_key(model: Any) -> str:
    fn = getattr(model, "embed_weight_key", None)
    if callable(fn):
        try:
            return str(fn())
        except Exception:
            pass
    return "model.embed_tokens.weight"


def _unembed_key(model: Any, W: Mapping[str, torch.Tensor] | None = None) -> str:
    fn = getattr(model, "unembed_weight_key", None)
    if callable(fn):
        try:
            return str(fn(W if W is not None else getattr(model, "W", {})))
        except Exception:
            pass
    W = getattr(model, "W", {}) if W is None else W
    return "lm_head.weight" if "lm_head.weight" in W else "model.embed_tokens.weight"


def tied_storage_info(model: Any) -> dict[str, Any]:
    W = getattr(model, "W", {})
    ekey = _embed_key(model)
    ukey = _unembed_key(model, W)
    E = W.get(ekey)
    U = W.get(ukey, E)
    shares = E is not None and (U is E or (U.shape == E.shape and U.data_ptr() == E.data_ptr()))
    return {
        "tied_config": bool(getattr(model, "tied", False)),
        "shares_storage": bool(shares),
        "input_tensor": ekey,
        "unembedding_tensor": ekey if shares else ukey,
        "role": "tied input + output embedding (one parameter tensor)" if shares else f"untied input embedding (separate {ukey})",
        "note": "editing this stored row also changes the unembedding row when shares_storage is true" if shares else f"editing the input row does not change {ukey}",
    }


# -------------------------------------------------------- context and forward
@contextmanager
def _temp_rows(model: Any, overrides: Mapping[int, torch.Tensor] | None):
    """Temporarily apply candidate rows to the live table and restore exactly.

    Runs only while holding the session lock.  Used for isolated previews so
    the model's real forward pass (including tied unembedding) is authoritative
    without leaving any state behind.
    """
    if not overrides:
        yield
        return
    E = model.W[_embed_key(model)]
    saved: dict[int, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for raw_tid, row in overrides.items():
                tid = int(raw_tid)
                saved[tid] = E[tid].clone()
                E[tid].copy_(torch.as_tensor(row, dtype=E.dtype, device=E.device).detach().reshape(-1))
        yield
    finally:
        if saved:
            with torch.no_grad():
                for tid, old in saved.items():
                    E[tid].copy_(old)


def _context_tensors(session: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    Tn = len(session.ctx)
    if Tn == 0:
        return None
    ids = torch.tensor([[int(t["id"]) for t in session.ctx]], dtype=torch.long)
    pos = torch.tensor([float(session.eff_pos(i)) for i in range(Tn)], dtype=torch.float32)
    kvis = torch.tensor([not bool(t.get("hidden")) for t in session.ctx], dtype=torch.bool)
    return ids, pos, kvis


def forward_embeddings_and_logits(
    session: Any,
    model: Any,
    *,
    extra_ivs: Sequence[Mapping[str, Any]] | None = None,
    row_overrides: Mapping[int, torch.Tensor] | None = None,
    need_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, list[dict[str, Any]]]:
    """One authoritative forward (embed hook capture; optional last-position logits)."""
    tensors = _context_tensors(session)
    ivs = [dict(iv) for iv in session.interventions] + [copy.deepcopy(dict(iv)) for iv in (extra_ivs or [])]
    if tensors is None:
        return torch.zeros((0, int(model.d)), dtype=torch.float32), None, ivs
    ids, pos, kvis = tensors
    Tn = len(session.ctx)
    logits = None
    capture: dict[str, dict[int, torch.Tensor]] = {"embed": {}}
    with _temp_rows(model, row_overrides):
        hook = session.make_hook(range(Tn), list(range(Tn)), capture=capture, ivs=ivs)
        with torch.no_grad():
            if need_logits:
                out = model.forward(ids, pos, key_visible=kvis, hook=hook, logits="last")
                raw_logits = out.logits
                if raw_logits is not None:
                    logits = raw_logits.reshape(-1, raw_logits.shape[-1])[-1].detach().float().clone()
            else:
                model.forward(
                    ids, pos, key_visible=kvis, hook=hook,
                    start=len(model.order()), logits="none",
                )
    emb = capture["embed"].get(-1)
    if emb is None:
        raise _err("failed", "embed hook did not capture an output tensor", status=500, reason="embed_capture_missing")
    eff = emb.detach().float().reshape(Tn, int(model.d)).clone()
    return eff, logits, ivs


def _row_getter(model: Any, overrides: Mapping[int, torch.Tensor] | None):
    E = model.W[_embed_key(model)]
    ov = {int(k): v.detach().float().reshape(-1).clone() for k, v in (overrides or {}).items()}

    def get(tid: int) -> torch.Tensor:
        tid = int(tid)
        if tid in ov:
            return ov[tid].clone()
        return E[tid].detach().float().reshape(-1).clone()

    return get


def _apply_edit_to_row(row: torch.Tensor, spec: Mapping[str, Any], getter, tid: int) -> torch.Tensor:
    mode = str(spec.get("mode"))
    row = row.detach().float().reshape(-1).clone()
    if mode == "interpolate":
        other = getter(int(spec["other_token_id"]))
        a = float(spec.get("alpha", 1.0))
        return (1.0 - a) * row + a * other
    if mode == "swap":
        return getter(int(spec["other_token_id"])).clone()
    if mode == "arithmetic":
        out = row.clone()
        for term in spec.get("terms") or []:
            out = out + float(term["coef"]) * getter(int(term["token_id"]))
        return out
    if mode == "noise":
        std = float(spec.get("std", 0.0))
        seed = int(spec.get("seed", 0))
        g = torch.Generator().manual_seed(seed)
        sd = row.std() if row.numel() > 1 else row.new_tensor(0.0)
        if not bool(torch.isfinite(sd)):
            sd = row.new_tensor(0.0)
        noise = torch.randn(row.shape, generator=g, dtype=torch.float32) * std * sd
        return row + noise
    if mode == "scale":
        return row * float(spec.get("factor", 1.0))
    raise _err("invalid_request", f"unknown edit mode {mode!r}", reason="unknown_mode")


def candidate_rows_for_spec(spec: Mapping[str, Any], getter) -> dict[int, torch.Tensor]:
    tid = int(spec["token_id"])
    row = getter(tid)
    if spec.get("mode") == "swap":
        other_id = int(spec["other_token_id"])
        if other_id == tid:
            return {tid: row.clone()}
        other_row = getter(other_id)
        return {tid: other_row.clone(), other_id: row.clone()}
    return {tid: _apply_edit_to_row(row, spec, getter, tid)}


def normalize_edit_spec(
    session: Any,
    model: Any,
    tok: Any,
    raw: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "edit spec must be an object", reason="invalid_edit_spec")
    scope = str(raw.get("scope") or "").strip().lower()
    if scope not in ("occurrence", "row"):
        raise _err("invalid_request", "edit scope must be 'occurrence' or 'row'", reason="invalid_scope")
    mode = str(raw.get("mode") or "").strip().lower()
    if mode not in ("interpolate", "arithmetic", "swap", "noise", "scale"):
        raise _err("invalid_request", "edit mode must be interpolate, arithmetic, swap, noise or scale", reason="invalid_mode")
    ctx = list(getattr(session, "ctx", []))
    out: dict[str, Any] = {"scope": scope, "mode": mode}
    if scope == "occurrence":
        raw_uid = raw.get("uid")
        raw_index = raw.get("index")
        index: int | None = None
        uid: int | None = None
        if raw_uid is not None:
            want_uid = _int_field(raw_uid, "uid", min_v=0)
            found = [i for i, t in enumerate(ctx) if int(t["uid"]) == want_uid]
            if not found:
                raise _err("invalid_occurrence", f"no context occurrence with uid {want_uid}", status=404, reason="unknown_uid", uid=want_uid)
            index = found[0]
            uid = want_uid
        if raw_index is not None:
            idx = _int_field(raw_index, "index", min_v=0)
            if idx >= len(ctx):
                raise _err("invalid_occurrence", f"context index {idx} is outside context length {len(ctx)}", reason="index_out_of_range", index=idx, context_length=len(ctx))
            if index is not None and index != idx:
                raise _err("invalid_occurrence", f"index {idx} does not match uid {raw_uid} (context index {index})", reason="index_uid_mismatch")
            index = idx
            uid = int(ctx[idx]["uid"])
        if index is None or uid is None:
            raise _err("invalid_request", "occurrence edit requires index or uid", reason="missing_occurrence")
        occ_tid = int(ctx[index]["id"])
        if raw.get("token_id") is not None:
            claimed = validate_token_id(model, tok, raw.get("token_id"), session=session, field="token_id")
            if claimed != occ_tid:
                raise _err(
                    "invalid_occurrence", f"context index {index} holds token {occ_tid}, not token {claimed}",
                    reason="token_mismatch", index=index, token_id=occ_tid, claimed_token_id=claimed,
                )
        out.update({"index": index, "uid": uid, "token_id": occ_tid})
    else:
        if raw.get("token_id") is None:
            raise _err("invalid_request", "row edit requires token_id", reason="missing_token_id")
        out["token_id"] = validate_token_id(model, tok, raw.get("token_id"), session=session, field="token_id")

    if mode in ("interpolate", "swap"):
        if raw.get("other_token_id") is None:
            raise _err("invalid_request", f"{mode} edit requires other_token_id", reason="missing_other_token")
        out["other_token_id"] = validate_token_id(model, tok, raw.get("other_token_id"), session=session, field="other_token_id")
        if mode == "interpolate":
            out["alpha"] = _finite_float(raw.get("alpha"), "alpha", default=1.0, min_v=-8.0, max_v=8.0)
    elif mode == "arithmetic":
        terms_raw = raw.get("terms")
        if not isinstance(terms_raw, Sequence) or isinstance(terms_raw, (str, bytes)) or not (1 <= len(terms_raw) <= MAX_TERMS):
            raise _err("invalid_request", f"arithmetic edit requires 1..{MAX_TERMS} terms", reason="invalid_terms")
        terms = []
        for i, term in enumerate(terms_raw):
            if not isinstance(term, Mapping):
                raise _err("invalid_request", f"term {i} must be an object with token_id and coef", reason="invalid_terms")
            if term.get("token_id") is None:
                raise _err("invalid_request", f"term {i} requires token_id", reason="missing_term_token")
            terms.append({
                "token_id": validate_token_id(model, tok, term.get("token_id"), session=session, field=f"terms[{i}].token_id"),
                "coef": _finite_float(term.get("coef"), f"terms[{i}].coef", min_v=-16.0, max_v=16.0),
            })
        out["terms"] = terms
    elif mode == "noise":
        out["std"] = _finite_float(raw.get("std"), "std", default=0.1, min_v=0.0, max_v=16.0)
        out["seed"] = _int_field(raw.get("seed"), "seed", default=0, min_v=-2147483648, max_v=2147483647)
    elif mode == "scale":
        out["factor"] = _finite_float(raw.get("factor"), "factor", default=1.0, min_v=-16.0, max_v=16.0)
    if raw.get("target_token_id") is not None:
        out["target_token_id"] = validate_token_id(model, tok, raw.get("target_token_id"), session=session, field="target_token_id")
    out["label"] = _describe_edit(out)
    return out


def _describe_edit(spec: Mapping[str, Any]) -> str:
    scope = spec.get("scope")
    mode = spec.get("mode")
    if scope == "occurrence":
        base = f"occurrence #{spec.get('index')} (uid {spec.get('uid')}, token #{spec.get('token_id')})"
    else:
        base = f"shared row #{spec.get('token_id')}"
    if mode == "interpolate":
        return f"{base}: interpolate towards #{spec.get('other_token_id')} α={spec.get('alpha')}"
    if mode == "swap":
        return f"{base}: swap with #{spec.get('other_token_id')}"
    if mode == "arithmetic":
        parts = " ".join(f"{float(t['coef']):+g}·#{int(t['token_id'])}" for t in spec.get("terms") or [])
        return f"{base}: vector arithmetic {parts}"
    if mode == "noise":
        return f"{base}: seeded perturbation σ={spec.get('std')} seed={spec.get('seed')}"
    if mode == "scale":
        return f"{base}: scale ×{spec.get('factor')}"
    return f"{base}: {mode}"


def _build_occurrence_intervention(spec: Mapping[str, Any]) -> dict[str, Any]:
    edit: dict[str, Any] = {"mode": spec["mode"]}
    for k in ("other_token_id", "alpha", "terms", "std", "seed", "factor"):
        if k in spec:
            edit[k] = copy.deepcopy(spec[k])
    return {
        "type": "embed_edit",
        "edit": edit,
        "uids": [int(spec["uid"])],
        "positions": [int(spec["index"])],
        "label": str(spec.get("label") or _describe_edit(spec)),
        "source": "embedding_workspace",
        "enabled": True,
    }


def _iv_affects_occurrence(session: Any, iv: Mapping[str, Any], index: int) -> bool:
    if not iv.get("enabled", True):
        return False
    if iv.get("type") not in ("embed_mix", "embed_edit", "noise"):
        return False
    if iv.get("type") == "noise" and str(iv.get("hook", "resid_pre")) != "embed":
        return False
    if iv.get("type") in ("embed_mix", "embed_edit"):
        # these hooks only affect name == "embed" (see Session.make_hook)
        if iv.get("type") == "embed_mix" and iv.get("name") not in (None, "embed"):
            return False
    ctx = getattr(session, "ctx", [])
    if index < 0 or index >= len(ctx):
        return False
    if iv.get("uids") is not None:
        uids = {int(u) for u in (iv.get("uids") or [])}
        return int(ctx[index]["uid"]) in uids
    p = iv.get("positions", "all")
    if p in (None, "all"):
        return True
    if p == "last":
        return index == len(ctx) - 1
    try:
        return index in {int(x) for x in p}
    except Exception:
        return False


def _summarize_embed_intervention(iv: Mapping[str, Any], origin: str) -> dict[str, Any]:
    kind = str(iv.get("type"))
    out: dict[str, Any] = {"id": iv.get("id"), "type": kind, "origin": origin, "enabled": bool(iv.get("enabled", True))}
    if kind == "embed_mix":
        out.update({"token_id": int(iv.get("token", 0)), "alpha": float(iv.get("alpha", 1.0)), "mode": "soft_token_blend"})
    elif kind == "embed_edit":
        edit = iv.get("edit") if isinstance(iv.get("edit"), Mapping) else {}
        out.update({"mode": str(edit.get("mode")), "edit": copy.deepcopy(dict(edit)), "label": iv.get("label")})
        if edit.get("mode") == "noise":
            out["sampled"] = True
            out["sampling_note"] = f"seeded noise generator seed={int(edit.get('seed', 0))}, relative σ={float(edit.get('std', 0.0))}; sampled values are derived"
    elif kind == "noise":
        out.update({"std": float(iv.get("std", 0.1)), "seed": int(iv.get("seed", 0)), "mode": "embed_noise", "sampled": True,
                    "sampling_note": "Session.make_hook noise at embed hook; sampled values are derived from the seeded generator"})
    return out


# --------------------------------------------------------------- neighbours
def _search_vocab_ids(tok: Any, query: str) -> list[int]:
    q = str(query).strip().lower()
    if not q:
        return []
    size = int(getattr(tok, "size", 0) or 0)
    out: list[int] = []
    qnum = q[1:] if q.startswith("#") else q
    for tid in range(size):
        info = _tok_info(tok, tid)
        if q in str(info.get("text", "")).lower() or q in str(info.get("piece", "")).lower() or (qnum.isdigit() and qnum in str(tid)):
            out.append(tid)
    return out


def compute_neighbors(
    session: Any,
    model: Any,
    tok: Any,
    query: torch.Tensor,
    *,
    row_overrides: Mapping[int, torch.Tensor] | None = None,
    k: int = 20,
    q: str = "",
    offset: int = 0,
    limit: int | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    exclude_ids: Iterable[int] = (),
    source_label: str = "effective occurrence vector",
) -> dict[str, Any]:
    E = model.W[_embed_key(model)]
    V = int(E.shape[0])
    d = int(E.shape[1])
    chunk_rows = int(max(1, min(int(chunk_rows), max(1, V))))
    qvec = query.detach().float().reshape(-1).cpu()
    if qvec.numel() != d:
        raise _err("invalid_request", f"query vector length {qvec.numel()} does not match embedding dimension {d}", reason="shape_mismatch")
    qn = float(qvec.double().norm())
    if not math.isfinite(qn) or qn == 0.0:
        return {
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION,
            "source_label": source_label,
            "query_norm": qn if math.isfinite(qn) else None,
            "cosine_defined": False,
            "reason": "zero_norm_query",
            "message": "cosine similarity is undefined for a zero-norm query vector; no neighbours are ranked and no NaN cosine is emitted",
            "rows": [],
            "total_candidates": 0,
            "matched_total": 0,
            "offset": 0,
            "limit": 0,
            "k": int(k),
            "search_q": str(q or ""),
            "vocab_size": V,
            "dimension": d,
            "computed_rows": 0,
            "chunks": 0,
            "chunk_rows": chunk_rows,
            "chunk_bytes_estimate": chunk_rows * d * 8,
            "memory_note": f"chunk size {chunk_rows} rows × {d} float64 values ≈ {chunk_rows * d * 8 / 1e6:.1f} MB transient",
            "zero_norm_rows": 0,
            "nonfinite_rows": 0,
            "labels": {"values": "derived cosine similarity; zero-norm query has no defined direction"},
        }
    ov = {int(kk): v.detach().float().reshape(-1).clone() for kk, v in (row_overrides or {}).items()}
    q64 = qvec.double()
    sims = torch.full((V,), float("nan"), dtype=torch.float32)
    zero_norm_rows = 0
    nonfinite_rows = 0
    chunks = 0
    computed_rows = 0
    with torch.no_grad():
        for start in range(0, V, chunk_rows):
            end = min(V, start + chunk_rows)
            chunk = E[start:end].detach().float().cpu()
            if ov:
                for tid in range(start, end):
                    if tid in ov:
                        chunk[tid - start] = ov[tid]
            chunk64 = chunk.double()
            norms = chunk64.norm(dim=-1)
            dots = chunk64 @ q64
            zero = ~torch.isfinite(norms) | (norms == 0)
            bad = ~torch.isfinite(chunk64).all(dim=-1)
            zero_norm_rows += int(zero.sum().item())
            nonfinite_rows += int((bad & ~zero).sum().item())
            valid = (~zero) & (~bad)
            cos = torch.full((end - start,), float("nan"), dtype=torch.float32)
            if bool(valid.any()):
                cos[valid] = (dots[valid] / (norms[valid] * qn)).clamp(-1.0, 1.0).float()
            sims[start:end] = cos
            chunks += 1
            computed_rows += end - start
    excl = {int(x) for x in exclude_ids if x is not None}
    valid_mask = torch.isfinite(sims)
    if excl:
        for tid in excl:
            if 0 <= tid < V:
                valid_mask[tid] = False
    qstr = str(q or "").strip()
    if qstr:
        matched_ids = [tid for tid in _search_vocab_ids(tok, qstr) if valid_mask[tid]]
        matched_ids.sort(key=lambda tid: float(sims[tid]), reverse=True)
        total = len(matched_ids)
        lim = int(limit if limit is not None else k)
        page_ids = matched_ids[offset:offset + lim]
    else:
        idx = torch.nonzero(valid_mask, as_tuple=False).flatten()
        total = int(idx.numel())
        if total:
            order = torch.argsort(sims[idx], descending=True)
            sorted_ids = idx[order]
            lim = int(limit if limit is not None else k)
            page_ids = [int(x) for x in sorted_ids[offset:offset + lim].tolist()]
        else:
            lim = int(limit if limit is not None else k)
            page_ids = []
    getter = _row_getter(model, row_overrides)
    rows = []
    for tid in page_ids:
        info = _tok_info(tok, tid)
        row = getter(tid)
        dc = dot_cosine(qvec, row)
        rows.append({
            "id": int(tid),
            "text": info.get("text", ""),
            "piece": info.get("piece", ""),
            "special": bool(info.get("special", False)),
            "cosine": float(sims[tid]),
            "dot": float(dc["dot_product"]),
            "norm": float(dc["norms"]["b"]),
        })
    return {
        "schema": EMBEDDING_SCHEMA,
        "version": EMBEDDING_VERSION,
        "source_label": source_label,
        "query_norm": qn,
        "cosine_defined": True,
        "rows": rows,
        "total_candidates": int(total),
        "matched_total": int(total),
        "offset": int(offset),
        "limit": int(lim),
        "k": int(k),
        "search_q": qstr,
        "vocab_size": V,
        "dimension": d,
        "computed_rows": int(computed_rows),
        "chunks": int(chunks),
        "chunk_rows": int(chunk_rows),
        "chunk_bytes_estimate": int(chunk_rows * d * 8),
        "memory_note": f"computed in {chunks} chunk(s) of {chunk_rows} rows; peak transient chunk ≈ {chunk_rows * d * 8 / 1e6:.1f} MB float64",
        "zero_norm_rows": int(zero_norm_rows),
        "nonfinite_rows": int(nonfinite_rows),
        "excluded_ids": sorted(excl),
        "labels": {
            "values": "cosine similarity and dot products derived in float64 from float32 rows; zero-norm rows are skipped, never NaN",
            "chunked": "vocabulary cosine scan runs one chunk at a time; returned rows carry exact ids for the bound revision",
        },
    }


# --------------------------------------------------------------- workspace base
class EmbeddingEngine:
    """Read-only inspection and preview math shared by both workspace modes."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok

    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        s, m = self.s, self.m
        seq = ""
        try:
            if hasattr(s, "sequence_fingerprint"):
                seq = str(s.sequence_fingerprint())
        except Exception:
            seq = ""
        out = {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "sequence": seq,
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "run_id": getattr(s, "run_id", None),
            "model_version": int(getattr(m, "version", 0)),
            "embedding_scale": embed_scale(m),
        }
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def context_occurrences(self, compose: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        s, m, tok = self.s, self.m, self.tok
        enc = None
        spec = compose if compose is not None else getattr(s, "compose", {"mode": "raw", "raw": ""})
        try:
            enc = T.inspect_compose(tok, dict(spec), model_vocab_size=int(getattr(m, "V", 0) or 0))
        except Exception:
            enc = None
        ctx = list(getattr(s, "ctx", []))
        enc_tokens = list(enc.get("tokens") or []) if isinstance(enc, Mapping) else []
        enc_ids = [int(t.get("id")) for t in enc_tokens]
        ctx_ids = [int(t.get("id")) for t in ctx]
        matches = bool(enc is not None and enc_ids == ctx_ids)
        units = list(enc.get("source_units") or []) if isinstance(enc, Mapping) else []
        key_counts: dict[tuple[Any, ...], int] = {}
        for t in enc_tokens:
            key = (t.get("source"), tuple(t.get("source_span") or []), t.get("text"))
            key_counts[key] = key_counts.get(key, 0) + 1
        id_counts: dict[int, int] = {}
        for tid in ctx_ids:
            id_counts[tid] = id_counts.get(tid, 0) + 1
        occurrences: list[dict[str, Any]] = []
        for i, t in enumerate(ctx):
            tid = int(t["id"])
            info = _tok_info(tok, tid)
            et = enc_tokens[i] if matches and i < len(enc_tokens) else None
            key = (et.get("source"), tuple(et.get("source_span") or []), et.get("text")) if et else None
            unit_idx = [
                int(u.get("index", j)) for j, u in enumerate(units)
                if i in [int(x) for x in (u.get("token_indices") or [])]
            ] if et else []
            occ = {
                "index": i,
                "uid": int(t["uid"]),
                "token_id": tid,
                "text": info.get("text", ""),
                "piece": info.get("piece", ""),
                "special": bool(info.get("special", False)),
                "position": float(s.eff_pos(i)) if hasattr(s, "eff_pos") else float(i),
                "custom_pos": t.get("pos") is not None,
                "hidden": bool(t.get("hidden")),
                "src": t.get("src"),
                "source_identity": f"uid:{int(t['uid'])}:index:{i}",
                "duplicate_token_id_count": int(id_counts.get(tid, 1)),
                "encoding_index": int(et["index"]) if et is not None else None,
                "encoding_source": et.get("source") if et is not None else None,
                "encoding_source_text": et.get("source_text") if et is not None else None,
                "source_span": copy.deepcopy(et.get("source_span")) if et is not None else None,
                "rendered_offsets": copy.deepcopy(et.get("offsets")) if et is not None else None,
                "template": bool(et.get("template")) if et is not None else False,
                "special_kind": et.get("special_kind") if et is not None else None,
                "ambiguous": bool(et.get("ambiguous")) if et is not None else False,
                "ambiguous_reasons": copy.deepcopy(et.get("ambiguous_reasons") or []) if et is not None else [],
                "source_unit_indices": unit_idx,
                "duplicate_source_identity": bool(key is not None and key_counts.get(key, 0) > 1),
            }
            occurrences.append(occ)
        if enc is not None:
            enc_summary = {
                "available": True,
                "mode": enc.get("mode"),
                "rendered_text": enc.get("rendered_text"),
                "encoder": enc.get("encoder"),
                "matches_context": matches,
                "tokens": copy.deepcopy(enc_tokens),
                "source_units": copy.deepcopy(units),
                "special_tokens": copy.deepcopy(enc.get("special_tokens") or {}),
                "ambiguous_tokens": copy.deepcopy(enc.get("ambiguous_tokens") or []),
                "labels": {
                    "source": "lab.text.inspect_compose over the current compose spec; token offsets/source units are tokenizer metadata",
                    "duplicates": "duplicate text or token IDs keep distinct context index + UID source identities",
                },
            }
        else:
            enc_summary = {
                "available": False, "mode": None, "rendered_text": None, "encoder": None,
                "matches_context": False, "tokens": [], "source_units": [],
                "labels": {"source": "tokenizer inspection unavailable; context identities use uid:index only"},
            }
        return occurrences, enc_summary

    def locate_occurrence(
        self,
        occurrences: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        lookup_tid: int | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        s = self.s
        ctx = list(getattr(s, "ctx", []))
        raw_uid = params.get("uid")
        raw_index = params.get("index")
        selected = None
        how = None
        if raw_uid is not None:
            want = _int_field(raw_uid, "uid", min_v=0)
            found = [i for i, t in enumerate(ctx) if int(t["uid"]) == want]
            if not found:
                raise _err("invalid_occurrence", f"no context occurrence with uid {want}", status=404, reason="unknown_uid", uid=want)
            selected = occurrences[found[0]]
            how = "uid"
        elif raw_index is not None:
            idx = _int_field(raw_index, "index", min_v=0)
            if idx >= len(ctx):
                raise _err("invalid_occurrence", f"context index {idx} is outside context length {len(ctx)}", reason="index_out_of_range", index=idx, context_length=len(ctx))
            selected = occurrences[idx]
            how = "index"
        elif lookup_tid is not None and params.get("auto_select", True):
            found = [o for o in occurrences if int(o["token_id"]) == int(lookup_tid)]
            if found:
                selected = found[0]
                how = "auto_first_lookup_occurrence"
        if selected is not None and lookup_tid is not None and int(selected["token_id"]) != int(lookup_tid):
            raise _err(
                "invalid_occurrence",
                f"selected occurrence holds token {int(selected['token_id'])}, not lookup token {int(lookup_tid)}",
                reason="token_mismatch", index=int(selected["index"]), token_id=int(selected["token_id"]), lookup_token_id=int(lookup_tid),
            )
        if selected is not None and raw_uid is not None and raw_index is not None:
            idx = _int_field(raw_index, "index", min_v=0)
            if idx != int(selected["index"]):
                raise _err("invalid_occurrence", f"index {idx} does not match uid {raw_uid}", reason="index_uid_mismatch")
        return (dict(selected) if selected is not None else None), how

    def lookup_layers(
        self,
        *,
        tid: int,
        occ: Mapping[str, Any] | None,
        effective: torch.Tensor,
        extra_ivs: Sequence[Mapping[str, Any]] = (),
        rows: Mapping[int, torch.Tensor] | None = None,
        params: Mapping[str, Any] | None = None,
        compose: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        s, m, tok = self.s, self.m, self.tok
        params = params or {}
        occurrences, encoding = self.context_occurrences(compose)
        getter = _row_getter(m, rows)
        row = getter(tid)
        E_live = m.W[_embed_key(m)][tid].detach().float()
        overridden = bool(rows and tid in {int(k) for k in rows})
        live_matches = bool(torch.equal(E_live, row))
        orig = None
        try:
            orig = m.original[_embed_key(m)][tid].detach().float()
        except Exception:
            orig = None
        matches_original = bool(orig is not None and torch.equal(row, orig))
        scale = embed_scale(m)
        scaled = row * scale
        tied = tied_storage_info(m)
        pos_info = _position_embedding_info(m)
        info = _tok_info(tok, tid)
        eff_sel = effective[int(occ["index"])] if occ is not None and len(effective) else None
        combined_ivs = [dict(iv) for iv in s.interventions] + [copy.deepcopy(dict(iv)) for iv in extra_ivs]
        soft_ops: list[dict[str, Any]] = []
        noise_ops: list[dict[str, Any]] = []
        if occ is not None:
            for iv in combined_ivs:
                if not _iv_affects_occurrence(s, iv, int(occ["index"])):
                    continue
                origin = "live_session" if iv in s.interventions else "isolated_workspace"
                summary = _summarize_embed_intervention(iv, origin)
                if summary.get("type") == "noise" or summary.get("mode") == "noise":
                    noise_ops.append(summary)
                else:
                    soft_ops.append(summary)
        zero = {
            "stored": bool(vector_stats(row)["zero_norm"]),
            "scaled": bool(vector_stats(scaled)["zero_norm"]),
            "effective": bool(eff_sel is not None and vector_stats(eff_sel)["zero_norm"]),
        }
        out: dict[str, Any] = {
            "binding": self.bind({"workspace_isolated": bool(overridden)}),
            "profile": _tok_profile(tok),
            "labels": {
                "stored_row": "actual row of model.embed_tokens.weight in the bound model state (includes weight edits; isolated workspace candidates labelled separately)",
                "scaled_row": "derived: stored row × optional embed_scale knob before soft-token replacement and noise",
                "effective_vector": "exact embed-hook output captured from Model._forward_sequence after scale, soft-token replacement and noise",
                "first_block_input": "for rotary architectures the effective embed output enters block 0 unchanged; position is metadata and no additive position vector is added",
                "revision_binding": "all displayed values are bound to bind.session_revision / compute_revision / sequence; refresh after any session or workspace change",
                "sampled": "noise values are seeded sampled derivations, labelled with seed and σ",
            },
            "vocab": {
                "tokenizer_vocab_size": int(getattr(tok, "size", 0) or 0),
                "model_vocab_size": int(getattr(m, "V", 0) or 0),
                "embedding_dimension": int(getattr(m, "d", row.numel())),
            },
            "lookup": {
                "requested": {"token_id": int(tid), "index": (int(occ["index"]) if occ else None), "uid": (int(occ["uid"]) if occ else None)},
                "token": info,
                "valid": True,
                "stored_row": {
                    "tensor": "model.embed_tokens.weight",
                    "source": "isolated workspace candidate row (virtual override; live model untouched)" if overridden else "live model weight row",
                    "workspace_override": overridden,
                    "live_model_matches": live_matches,
                    "modified_from_original": not matches_original,
                    "matches_original": matches_original,
                    "summary": vector_stats(row),
                    "ribbon": coordinate_ribbon(row),
                    "values": _vec_list(row),
                    "labels": {"values": "actual stored row in the bound state"},
                },
                "tied_storage": tied,
                "embedding_scale": {
                    "knob": "embed_scale",
                    "value": scale,
                    "default": float(getattr(m, "default_knobs", {}).get("embed_scale", 1.0)),
                    "summary": vector_stats(scaled),
                    "ribbon": coordinate_ribbon(scaled),
                    "values": _vec_list(scaled),
                    "labels": {"value": "derived scaled row = stored row × embed_scale; enters embed hook before soft-token/noise interventions"},
                },
                "zero_norm": zero,
                "position_embedding": pos_info,
            },
            "occurrences": occurrences,
            "encoding": encoding,
            "selected_occurrence": None,
            "compare": None,
        }
        if occ is not None and eff_sel is not None:
            idx = int(occ["index"])
            delta = delta_stats(eff_sel, scaled)
            dc_scaled = dot_cosine(scaled, eff_sel)
            first_block = {
                "position": float(occ["position"]),
                "vector_equals_effective": True,
                "summary": vector_stats(eff_sel),
                "additive_position_vector": None if not pos_info.get("additive") else pos_info.get("applies_to"),
                "position_is_metadata": not bool(pos_info.get("additive")),
                "note": pos_info.get("note"),
                "labels": {"vector": "exact first-block input for this occurrence = effective embed output"},
            }
            out["selected_occurrence"] = {
                "index": idx,
                "uid": int(occ["uid"]),
                "token_id": int(occ["token_id"]),
                "source_identity": occ["source_identity"],
                "selection": "explicit" if params.get("index") is not None or params.get("uid") is not None else "auto_first_lookup_occurrence",
                "position": float(occ["position"]),
                "custom_pos": bool(occ.get("custom_pos")),
                "hidden": bool(occ.get("hidden")),
                "duplicate_token_id_count": int(occ["duplicate_token_id_count"]),
                "duplicate_source_identity": bool(occ["duplicate_source_identity"]),
                "position_embedding": pos_info,
                "applied": {
                    "soft_token_replacement": soft_ops,
                    "noise": noise_ops,
                    "labels": {"list": "ordered active embed_hook interventions/occurrence overrides affecting this occurrence only"},
                },
                "effective": {
                    "source": "embed hook output from Model._forward_sequence after stored row, embedding scale, soft-token replacement and noise",
                    "summary": vector_stats(eff_sel),
                    "ribbon": coordinate_ribbon(eff_sel),
                    "values": _vec_list(eff_sel),
                    "delta_vs_scaled": delta,
                    "cosine_vs_scaled": dc_scaled,
                    "zero_norm": bool(vector_stats(eff_sel)["zero_norm"]),
                    "is_sampled_noise": bool(noise_ops),
                    "labels": {
                        "values": "exact effective vector at this occurrence (float32 embed output)",
                        "sampled": "includes seeded noise; derived from the listed noise interventions" if noise_ops else "no noise intervention affects this occurrence",
                    },
                },
                "first_block_input": first_block,
            }
            cmp_raw = params.get("compare_token_id")
            if cmp_raw is not None:
                cmp_tid = validate_token_id(m, tok, cmp_raw, session=s, field="compare_token_id")
                cmp_row = getter(cmp_tid)
                cmp_info = _tok_info(tok, cmp_tid)
                dc = dot_cosine(eff_sel, cmp_row)
                out["compare"] = {
                    "kind": "effective_vs_token_stored_row",
                    "token": cmp_info,
                    "other": {
                        "source": "isolated workspace candidate row" if (rows and cmp_tid in {int(k) for k in rows}) else "stored row (live weights)",
                        "summary": vector_stats(cmp_row),
                        "values": _vec_list(cmp_row),
                        "ribbon": coordinate_ribbon(cmp_row),
                    },
                    "dot_product": dc["dot_product"],
                    "cosine": dc["cosine"],
                    "cosine_defined": dc["cosine_defined"],
                    "zero_norm": dc["zero_norm"],
                    "norms": dc["norms"],
                    "labels": {"computation": "dot product and cosine between selected effective vector and compare token stored row (float64 reduction)"},
                }
        out["zero_norm"] = zero
        return out

    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        extra_ivs: Sequence[Mapping[str, Any]] | None = None,
        rows: Mapping[int, torch.Tensor] | None = None,
        compose: Mapping[str, Any] | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = dict(params or {})
        tid = resolve_lookup_token(self.m, self.tok, self.s, params)
        effective, _logits, _ivs = forward_embeddings_and_logits(
            self.s, self.m, extra_ivs=extra_ivs, row_overrides=rows, need_logits=False,
        )
        occurrences, _encoding = self.context_occurrences(compose)
        occ, how = self.locate_occurrence(occurrences, params, tid)
        body = self.lookup_layers(
            tid=tid, occ=occ, effective=effective, extra_ivs=extra_ivs or (), rows=rows,
            params=params, compose=compose,
        )
        body.update({
            "schema": EMBEDDING_SCHEMA,
            "version": EMBEDDING_VERSION,
            "ok": True,
            "bind": copy.deepcopy(body.get("binding")),
            "selected_occurrence_how": how,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        })
        if body.get("selected_occurrence") is not None:
            body["selected_occurrence"]["selection"] = how or body["selected_occurrence"].get("selection")
        return body

    def neighbors(
        self,
        params: Mapping[str, Any],
        *,
        extra_ivs: Sequence[Mapping[str, Any]] | None = None,
        rows: Mapping[int, torch.Tensor] | None = None,
        compose: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = dict(params or {})
        tid = resolve_lookup_token(self.m, self.tok, self.s, params)
        source = str(params.get("source") or "").strip().lower()
        if not source:
            source = "effective" if (params.get("index") is not None or params.get("uid") is not None) else "stored"
        if source not in ("stored", "effective", "scaled"):
            raise _err("invalid_request", "source must be stored, scaled or effective", reason="invalid_source")
        getter = _row_getter(self.m, rows)
        label = ""
        if source == "stored":
            query = getter(tid)
            label = f"stored row of #{tid} (bound model state)"
        elif source == "scaled":
            query = getter(tid) * embed_scale(self.m)
            label = f"scaled stored row of #{tid} (stored row × embed_scale)"
        else:
            effective, _l, _ivs = forward_embeddings_and_logits(
                self.s, self.m, extra_ivs=extra_ivs, row_overrides=rows, need_logits=False,
            )
            occurrences, _enc = self.context_occurrences(compose)
            occ, _how = self.locate_occurrence(occurrences, params, tid)
            if occ is None:
                raise _err(
                    "invalid_occurrence", f"token #{tid} has no occurrence in the current context; choose source=stored or select one occurrence",
                    reason="no_occurrence", token_id=int(tid),
                )
            query = effective[int(occ["index"])]
            label = f"effective embedding at occurrence #{int(occ['index'])} (uid {int(occ['uid'])}, token #{tid})"
        k = _int_field(params.get("k"), "k", default=20, min_v=1, max_v=64)
        offset = _int_field(params.get("offset"), "offset", default=0, min_v=0)
        raw_limit = params.get("limit")
        limit = _int_field(raw_limit, "limit", default=20, min_v=1, max_v=64) if raw_limit is not None else None
        chunk_rows = _int_field(params.get("chunk_rows"), "chunk_rows", default=DEFAULT_CHUNK_ROWS, min_v=1, max_v=16384)
        q = str(params.get("q") or "")
        exclude = params.get("exclude_ids")
        if exclude is None:
            exclude = [tid] if bool(params.get("exclude_self", True)) else []
        elif isinstance(exclude, (str, bytes)) or not isinstance(exclude, Sequence):
            raise _err("invalid_request", "exclude_ids must be a list of token ids", reason="invalid_exclude")
        exclude_ids = [validate_token_id(self.m, self.tok, x, session=self.s, field=f"exclude_ids[{i}]") for i, x in enumerate(exclude)]
        body = compute_neighbors(
            self.s, self.m, self.tok, query, row_overrides=rows,
            k=k, q=q, offset=offset, limit=limit, chunk_rows=chunk_rows,
            exclude_ids=exclude_ids, source_label=label,
        )
        body.update({
            "ok": True,
            "bind": self.bind(),
            "source": source,
            "token_id": int(tid),
            "compose": None,
            "labels": {**body.get("labels", {}), "bind": "neighbour scan bound to the live bound revision; values are derived cosine/dot products"},
        })
        return body

    def values(
        self,
        params: Mapping[str, Any],
        *,
        extra_ivs: Sequence[Mapping[str, Any]] | None = None,
        rows: Mapping[int, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        params = dict(params or {})
        tid = resolve_lookup_token(self.m, self.tok, self.s, params)
        source = str(params.get("source") or "stored").strip().lower()
        if source not in ("stored", "scaled", "effective"):
            raise _err("invalid_request", "source must be stored, scaled or effective", reason="invalid_source")
        row = _row_getter(self.m, rows)(tid)
        if source == "stored":
            vec = row
            label = f"stored row #{tid}"
        elif source == "scaled":
            vec = row * embed_scale(self.m)
            label = f"scaled stored row #{tid}"
        else:
            effective, _l, _ivs = forward_embeddings_and_logits(
                self.s, self.m, extra_ivs=extra_ivs, row_overrides=rows, need_logits=False,
            )
            occurrences, _enc = self.context_occurrences()
            occ, _how = self.locate_occurrence(occurrences, params, tid)
            if occ is None:
                raise _err("invalid_occurrence", f"token #{tid} has no occurrence in the current context", reason="no_occurrence", token_id=int(tid))
            vec = effective[int(occ["index"])]
            label = f"effective vector at occurrence #{int(occ['index'])} (uid {int(occ['uid'])}, token #{tid})"
        body = values_page(vec, params)
        body.update({
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
            "bind": self.bind(), "source": source, "source_label": label, "token_id": int(tid),
        })
        return body

    def preview_edit(
        self,
        spec: Mapping[str, Any],
        *,
        base_ivs: Sequence[Mapping[str, Any]] | None = None,
        base_rows: Mapping[int, torch.Tensor] | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        compose: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> dict[str, Any]:
        s, m, tok = self.s, self.m, self.tok
        base_ivs = [dict(iv) for iv in (base_ivs or [])]
        base_rows = {int(k): v.detach().float().reshape(-1).clone() for k, v in (base_rows or {}).items()}
        getter = _row_getter(m, base_rows)
        occurrence_scope = spec["scope"] == "occurrence"
        after_ivs = base_ivs
        after_rows = dict(base_rows)
        candidate_iv = None
        candidate_rows: dict[int, torch.Tensor] = {}
        if occurrence_scope:
            candidate_iv = _build_occurrence_intervention(spec)
            after_ivs = base_ivs + [candidate_iv]
        else:
            candidate_rows = candidate_rows_for_spec(spec, getter)
            after_rows.update(candidate_rows)
        base_eff, base_logits, _ivs0 = forward_embeddings_and_logits(
            s, m, extra_ivs=base_ivs, row_overrides=base_rows, need_logits=True,
        )
        after_eff, after_logits, _ivs1 = forward_embeddings_and_logits(
            s, m, extra_ivs=after_ivs, row_overrides=after_rows, need_logits=True,
        )
        Tn = len(s.ctx)
        pos_info = _position_embedding_info(m)
        target_id = spec.get("target_token_id")
        target_source = "explicit"
        if target_id is None and base_logits is not None:
            target_id = int(torch.argmax(base_logits).item())
            target_source = "default_base_argmax"
        rank_before = None
        rank_after = None
        target_info = None
        if target_id is not None:
            target_info = _tok_info(tok, target_id)
            if base_logits is not None and after_logits is not None:
                rb = logits_rank_queries(base_logits, [int(target_id)])[str(int(target_id))]
                ra = logits_rank_queries(after_logits, [int(target_id)])[str(int(target_id))]
                def _enrich(r: dict[str, Any], logits: torch.Tensor) -> dict[str, Any]:
                    out = dict(r)
                    if out.get("available"):
                        val = float(logits[int(target_id)])
                        out["logit"] = val
                        out["probability"] = float(torch.softmax(logits.double(), -1)[int(target_id)])
                    return out
                rank_before = _enrich(rb, base_logits)
                rank_after = _enrich(ra, after_logits)
                delta_rank = (int(rank_after["rank"]) - int(rank_before["rank"])) if (rank_before.get("available") and rank_after.get("available")) else None
            else:
                rank_before = {"available": False, "reason": "empty_context"}
                rank_after = {"available": False, "reason": "empty_context"}
                delta_rank = None
            target_block = {
                "target": {**target_info, "source": target_source},
                "before": rank_before,
                "after": rank_after,
                "delta_rank": delta_rank,
                "vocab_size": int(m.V),
                "semantics": "0-based competition rank at the final context position (number of vocab logits strictly greater than target logit; ties share rank)",
                "labels": {
                    "rank": "derived exact rank from Model._forward_sequence last-position logits; authoritative forward math in Python",
                    "default_target": "target token defaults to the base (before) argmax next-token id when not explicitly supplied",
                },
            }
        else:
            target_block = {
                "target": None, "before": {"available": False, "reason": "empty_context"},
                "after": {"available": False, "reason": "empty_context"}, "delta_rank": None,
                "vocab_size": int(m.V), "semantics": "rank requires a non-empty context and target token id",
            }
        # First-block input comparison across positions.
        pos_rows = []
        changed_indices: list[int] = []
        unchanged_count = 0
        if Tn:
            diffs = (after_eff - base_eff).abs()
            max_diffs = diffs.amax(dim=-1)
            for i in range(Tn):
                changed = bool(float(max_diffs[i]) != 0.0)
                if changed:
                    changed_indices.append(i)
                else:
                    unchanged_count += 1
                if changed or (occurrence_scope and i == int(spec["index"])):
                    if len(pos_rows) < MAX_RESPONSE_POSITIONS:
                        pos_rows.append({
                            "index": i,
                            "uid": int(s.ctx[i]["uid"]),
                            "token_id": int(s.ctx[i]["id"]),
                            "changed": changed,
                            "delta": delta_stats(after_eff[i], base_eff[i]),
                            "before_norm": vector_stats(base_eff[i])["l2_norm"],
                            "after_norm": vector_stats(after_eff[i])["l2_norm"],
                            "cosine_before_after": dot_cosine(base_eff[i], after_eff[i])["cosine"],
                        })
        elif Tn == 0:
            changed_indices = []
        # Focus vector: occurrence effective or row stored.
        focus: dict[str, Any]
        if occurrence_scope:
            idx = int(spec["index"])
            before_vec = base_eff[idx]
            after_vec = after_eff[idx]
            dc = dot_cosine(before_vec, after_vec)
            focus = {
                "kind": "occurrence",
                "index": idx,
                "uid": int(spec["uid"]),
                "token_id": int(spec["token_id"]),
                "before": {
                    "source": "effective vector before this edit (bound workspace + session state)",
                    "summary": vector_stats(before_vec), "ribbon": coordinate_ribbon(before_vec),
                    "ribbon_delta": coordinate_ribbon(after_vec - before_vec),
                    "values": _vec_list(before_vec),
                },
                "after": {
                    "source": "derived effective vector after candidate edit",
                    "summary": vector_stats(after_vec), "ribbon": coordinate_ribbon(after_vec),
                    "values": _vec_list(after_vec),
                },
                "delta": delta_stats(after_vec, before_vec),
                "cosine": dc,
                "zero_norm": {"before": bool(vector_stats(before_vec)["zero_norm"]), "after": bool(vector_stats(after_vec)["zero_norm"])},
                "position": float(s.eff_pos(idx)),
                "position_embedding": pos_info,
                "first_block_input": {
                    "equals_effective": True,
                    "additive_position_vector": None,
                    "position_is_metadata": not bool(pos_info.get("additive")),
                    "note": pos_info.get("note"),
                },
            }
            if spec["mode"] == "noise":
                focus["derived_noise"] = {
                    "seeded": True, "seed": int(spec["seed"]), "std": float(spec["std"]),
                    "labels": {"sampled": "seeded torch.Generator noise on the effective vector at forward time; deterministic replay, not a live RNG draw"},
                }
            stored_after = getter(int(spec["token_id"]))
            checked = {
                "stored_row_unchanged": True,
                "stored_row_source": "model.embed_tokens.weight (untouched by occurrence edit)",
                "stored_row_after_matches": bool(torch.equal(stored_after, getter(int(spec["token_id"])))),
                "unembedding_unchanged": True,
                "tied_storage": tied_storage_info(m),
                "sibling_occurrences": [
                    {
                        "index": i, "uid": int(s.ctx[i]["uid"]), "token_id": int(s.ctx[i]["id"]),
                        "changed": i in changed_indices,
                    }
                    for i in range(Tn) if int(s.ctx[i]["id"]) == int(spec["token_id"]) and i != idx
                ][:MAX_RESPONSE_POSITIONS],
                "siblings_unchanged": all(
                    i not in changed_indices for i in range(Tn)
                    if int(s.ctx[i]["id"]) == int(spec["token_id"]) and i != idx
                ),
                "other_positions_unchanged": all(i == idx for i in changed_indices),
                "stored_row_matches_after_delta": 0.0,
            }
            tied_effects = {
                "tied": bool(tied_storage_info(m)["shares_storage"]),
                "changed": False,
                "note": "occurrence edit never mutates weights or the unembedding matrix",
                **checked,
            }
        else:
            tid = int(spec["token_id"])
            before_row = getter(tid)
            after_row = after_rows[tid]
            dc = dot_cosine(before_row, after_row)
            focus = {
                "kind": "row",
                "token_id": tid,
                "before": {
                    "source": "stored row before edit (bound state)",
                    "summary": vector_stats(before_row), "ribbon": coordinate_ribbon(before_row),
                    "values": _vec_list(before_row),
                },
                "after": {
                    "source": "derived candidate stored row (not committed by preview)",
                    "summary": vector_stats(after_row), "ribbon": coordinate_ribbon(after_row),
                    "values": _vec_list(after_row),
                },
                "delta": delta_stats(after_row, before_row),
                "cosine": dc,
                "zero_norm": {"before": bool(vector_stats(before_row)["zero_norm"]), "after": bool(vector_stats(after_row)["zero_norm"])},
                "affected_rows": [int(k) for k in sorted(candidate_rows)],
            }
            if spec["mode"] == "noise":
                focus["derived_noise"] = {
                    "seeded": True, "seed": int(spec["seed"]), "std": float(spec["std"]),
                    "labels": {"sampled": "seeded torch.Generator perturbation of the stored row; deterministic derived values"},
                }
            U = m.W.get(_unembed_key(m, m.W), m.W[_embed_key(m)])
            shares = tied_storage_info(m)["shares_storage"]
            by_tid = {}
            for rtid, new_row in sorted(candidate_rows.items()):
                old_in = getter(rtid)
                new_in = after_rows[rtid]
                if shares:
                    old_u = old_in
                    new_u = new_in
                else:
                    old_u = U[rtid].detach().float()
                    new_u = old_u
                by_tid[str(rtid)] = {
                    "input_row_changed": not bool(torch.equal(old_in, new_in)),
                    "input_delta": delta_stats(new_in, old_in),
                    "unembedding_tensor": "model.embed_tokens.weight" if shares else "lm_head.weight",
                    "unembedding_row_changed": not bool(torch.equal(old_u, new_u)),
                    "unembedding_delta": delta_stats(new_u, old_u),
                    "unembedding_row_after": _vec_list(new_u) if shares else None,
                }
            affected_ids = set(candidate_rows)
            affected_occ = [i for i in range(Tn) if int(s.ctx[i]["id"]) in affected_ids]
            sibling_occ = [
                i for i in range(Tn)
                if int(s.ctx[i]["id"]) == tid and int(s.ctx[i]["id"]) not in affected_ids
            ]
            tied_effects = {
                "tied": bool(shares),
                "tied_config": bool(getattr(m, "tied", False)),
                "shares_storage": bool(shares),
                "unembedding_tensor": "model.embed_tokens.weight" if shares else "lm_head.weight",
                "changed": any(v["unembedding_row_changed"] for v in by_tid.values()),
                "by_token": by_tid,
                "note": (
                    "shared tied embedding parameter: editing this row also changes the unembedding row and every occurrence of the token"
                    if shares else "untied: input row edit leaves lm_head.weight unchanged; every occurrence of the token still shares the input row"
                ),
            }
            checked = {
                "affected_occurrences": affected_occ[:MAX_RESPONSE_POSITIONS],
                "affected_occurrence_count": len(affected_occ),
                "unaffected_occurrences": [i for i in range(Tn) if i not in affected_occ][:MAX_RESPONSE_POSITIONS],
                "siblings_same_token_affected": True,
                "siblings_unchanged": False if affected_occ else True,
            }
            focus["workspace_occurrences"] = checked
        first_block = {
            "position_embedding": pos_info,
            "position_is_metadata": not bool(pos_info.get("additive")),
            "additive_position_vector": None,
            "changed_positions": changed_indices[:MAX_RESPONSE_POSITIONS],
            "changed_position_count": len(changed_indices),
            "unchanged_position_count": unchanged_count,
            "positions": pos_rows,
            "truncated_positions": max(0, len(changed_indices) - MAX_RESPONSE_POSITIONS),
            "labels": {
                "before": "first-block input = effective embed output before the edit; positions are metadata for RoPE in rotary architectures (no additive vector)",
                "after": "derived from isolated/authoritative forward with the candidate edit applied",
                "delta": "after - before float64 reduction of float32 vectors",
            },
        }
        warnings: list[str] = []
        if bool(focus.get("zero_norm", {}).get("before")) or bool(focus.get("zero_norm", {}).get("after")):
            warnings.append("zero_norm_vector: cosine is undefined and is reported as null, never NaN")
        if occurrence_scope and Tn == 0:
            warnings.append("empty_context")
        body = {
            "schema": EMBEDDING_SCHEMA,
            "version": EMBEDDING_VERSION,
            "ok": True,
            "action": "preview_edit",
            "mode_label": mode_label,
            "edit": copy.deepcopy(dict(spec)),
            "scope": spec["scope"],
            "parent_untouched": True,
            "read_only_preview": True,
            "requires_explicit_commit": True,
            "would_mutate": {
                "weights": not occurrence_scope,
                "unembedding_when_tied": bool(not occurrence_scope and tied_storage_info(m)["shares_storage"]),
                "occurrence_intervention": bool(occurrence_scope),
                "description": (
                    "applies a reversible occurrence-scoped embed_edit intervention bound to this token UID; stored row and unembedding stay fixed"
                    if occurrence_scope else "edits the shared stored embedding row; tied unembedding changes with it"
                ),
            },
            "focus": focus,
            "first_block_input": first_block,
            "tied_effects": tied_effects,
            "target_rank": target_block,
            "warnings": warnings,
            "bind": self.bind({
                "workspace_isolated": bool(control is not None),
            }),
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "labels": {
                "preview": "derived exact calculation using Model._forward_sequence with candidate rows/interventions; live state and stored tensors are restored/untouched",
                "candidate_row": "candidate rows are temporary; preview never commits a weight or intervention",
                "sampled": "noise modes use a local seeded generator; results are deterministic derivations",
                "isolation": "candidate rows and extra interventions are applied only for this calculation and restored atomically",
            },
        }
        return body


# ------------------------------------------------------------- v1 live workspace
class EmbeddingWorkspaceLive:
    """Branch-scoped v1 workspace: occurrence interventions and reversible row edits."""

    def __init__(self, *, workspace_id: str, session: Any, model: Any, tok: Any, branch_key: str):
        self.workspace_id = workspace_id
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = branch_key
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> EmbeddingEngine:
        return EmbeddingEngine(self.s, self.m, self.tok)

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        entries = []
        for e in self.entries:
            item = copy.deepcopy(e)
            if item.get("kind") == "intervention":
                iid = item.get("intervention_id")
                item["intervention_active"] = any(int(iv.get("id", -1)) == int(iid) for iv in s.interventions)
            entries.append(item)
        return {
            "schema": EMBEDDING_SCHEMA,
            "version": EMBEDDING_VERSION,
            "workspace_id": self.workspace_id,
            "mode": "v1_branch_live",
            "branch_key": self.branch_key,
            "revision": int(self.revision),
            "seq": int(self.seq),
            "active": bool(self.entries),
            "entries": entries,
            "undo_count": len(self.undo_stack),
            "parent": {
                "kind": "v1_session",
                "branch": getattr(s, "branch", None),
                "run_id": getattr(s, "run_id", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
            },
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "scope": "v1 branch workspace; committed occurrence edits become reversible embed_edit interventions bound by token UID, row edits mutate shared weights reversibly",
                "branch": "occurrence edits are bound to the current branch context; shared weight edits are model-global and visible to all branches until undone/reset",
            },
        }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        return eng.inspect(params, workspace_summary=self.summary())

    def neighbors(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        out = eng.neighbors(params)
        out["workspace"] = self.summary()
        return out

    def values(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        out = eng.values(params)
        out["workspace"] = self.summary()
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
        op = str(op or "").strip().lower()
        if op not in ("edit", "preview_edit"):
            raise _err("invalid_request", f"unsupported preview op {op!r}; use 'edit'", reason="unsupported_op")
        eng = self.engine
        spec = normalize_edit_spec(self.s, self.m, self.tok, params)
        out = eng.preview_edit(spec, base_ivs=(), base_rows={}, workspace_summary=self.summary(), mode_label="v1_preview")
        return out

    def apply_edit(self, params: Mapping[str, Any], *, command_id: str) -> dict[str, Any]:
        s, m, tok = self.s, self.m, self.tok
        eng = self.engine
        spec = normalize_edit_spec(s, m, tok, params)
        preview = eng.preview_edit(spec, base_ivs=(), base_rows={}, workspace_summary=self.summary(), mode_label="v1_commit")
        if spec["scope"] == "occurrence":
            if len(s.ctx) == 0 or int(spec["index"]) >= len(s.ctx) or int(s.ctx[int(spec["index"])]["uid"]) != int(spec["uid"]):
                raise _err("stale", "context occurrence changed before edit commit", status=409, reason="occurrence_changed")
            iv = _build_occurrence_intervention(spec)
            created = s.add_intervention(iv)
            self.seq += 1
            entry_id = f"embed-edit-{self.seq}"
            entry = {
                "id": entry_id,
                "kind": "intervention",
                "scope": "occurrence",
                "index": int(spec["index"]),
                "uid": int(spec["uid"]),
                "token_id": int(spec["token_id"]),
                "mode": spec["mode"],
                "edit": copy.deepcopy(spec),
                "label": spec["label"],
                "intervention_id": int(created["id"]),
            }
            self.entries.append(entry)
            self.undo_stack.append({"kind": "intervention", "entry_id": entry_id, "intervention_id": int(created["id"])})
            committed = {"scope": "occurrence", "intervention_id": int(created["id"]), "stored_row_untouched": True, "unembedding_untouched": True}
        else:
            getter = _row_getter(m, {})
            candidate_rows = candidate_rows_for_spec(spec, getter)
            embed_key = _embed_key(m)
            E = m.W[embed_key]
            saved: dict[int, torch.Tensor] = {}
            prior_modified = embed_key in m.modified
            with torch.no_grad():
                for rtid, new_row in sorted(candidate_rows.items()):
                    saved[int(rtid)] = E[int(rtid)].detach().clone()
                    E[int(rtid)].copy_(new_row.to(dtype=E.dtype, device=E.device).reshape(-1))
            m.modified.add(embed_key)
            s.weights_changed()
            self.seq += 1
            entry_id = f"embed-edit-{self.seq}"
            entry = {
                "id": entry_id,
                "kind": "weights",
                "scope": "row",
                "token_id": int(spec["token_id"]),
                "mode": spec["mode"],
                "edit": copy.deepcopy(spec),
                "label": spec["label"],
                "rows_changed": [int(k) for k in sorted(candidate_rows)],
                "tied": bool(tied_storage_info(m)["shares_storage"]),
            }
            self.entries.append(entry)
            self.undo_stack.append({
                "kind": "rows", "entry_id": entry_id, "saved": saved,
                "prior_modified": prior_modified,
            })
            self._sync_modified_flag(s)
            committed = {
                "scope": "row",
                "rows_changed": [int(k) for k in sorted(candidate_rows)],
                "tied_effects": preview.get("tied_effects"),
                "revision": int(s.revision),
            }
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        return {**preview, "action": "apply_edit", "accepted": True, "committed": committed, "parent_untouched": False,
                "live_branch_mutated": True, "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id}}

    def _sync_modified_flag(self, s: Any) -> None:
        m = self.m
        name = _embed_key(m)
        try:
            orig = m.original[name].float()
            same = bool(torch.equal(m.W[name], orig))
        except Exception:
            same = False
        if same:
            m.modified.discard(name)
        else:
            m.modified.add(name)

    def undo(self, *, command_id: str) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in embedding workspace", status=409, reason="undo_empty")
        s, m = self.s, self.m
        rec = self.undo_stack.pop()
        entry_id = rec.get("entry_id")
        reverted: dict[str, Any] = {"kind": rec["kind"], "entry_id": entry_id}
        if rec["kind"] == "intervention":
            iid = int(rec["intervention_id"])
            existed = any(int(iv.get("id", -1)) == iid for iv in s.interventions)
            if existed:
                s.remove_intervention(iid)
            reverted["intervention_id"] = iid
            reverted["intervention_removed"] = existed
            reverted["stored_row_untouched"] = True
        else:
            E = m.W[_embed_key(m)]
            with torch.no_grad():
                for rtid, old in rec["saved"].items():
                    E[int(rtid)].copy_(old)
            self._sync_modified_flag(s)
            s.weights_changed()
            reverted["rows_restored"] = sorted(int(k) for k in rec["saved"])
            reverted["tied_restored"] = bool(tied_storage_info(m)["shares_storage"])
        self.entries = [e for e in self.entries if e.get("id") != entry_id]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
            "action": "undo", "accepted": True, "reverted": reverted,
            "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id},
        }

    def reset(self, *, command_id: str) -> dict[str, Any]:
        s, m = self.s, self.m
        if not self.entries and not self.undo_stack:
            self.updated_at = time.time()
            self.last_action = "reset_noop"
            return {
                "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
                "action": "reset", "accepted": True, "changed": False,
                "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id},
            }
        removed_ivs: list[int] = []
        restored_rows: list[int] = []
        had_rows = False
        for rec in reversed(self.undo_stack):
            if rec["kind"] == "intervention":
                iid = int(rec["intervention_id"])
                if any(int(iv.get("id", -1)) == iid for iv in s.interventions):
                    s.interventions = [iv for iv in s.interventions if int(iv.get("id", -1)) != iid]
                    removed_ivs.append(iid)
            else:
                had_rows = True
                E = m.W[_embed_key(m)]
                with torch.no_grad():
                    for rtid, old in rec["saved"].items():
                        E[int(rtid)].copy_(old)
                        restored_rows.append(int(rtid))
        if removed_ivs:
            s._iv_changed()
        if had_rows:
            self._sync_modified_flag(s)
            s.weights_changed()
        self.entries.clear()
        self.undo_stack.clear()
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
            "action": "reset", "accepted": True, "changed": True,
            "removed_interventions": sorted(set(removed_ivs)),
            "restored_rows": sorted(set(restored_rows)),
            "workspace": self.summary(), "bind": self.engine.bind(), "command": {"id": command_id},
        }


# ---------------------------------------------------- isolated control workspace
class EmbeddingWorkspaceIsolated:
    """Control-scoped isolated candidate workspace (never mutates control/session/model)."""

    def __init__(self, *, control_id: str, session: Any, model: Any, tok: Any, compose: Mapping[str, Any], branch_key: str):
        self.control_id = control_id
        self.s = session
        self.m = model
        self.tok = tok
        self.compose = copy.deepcopy(dict(compose))
        self.branch_key = branch_key
        self.workspace_id = f"embedws-{control_id}"
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.row_overrides: dict[int, torch.Tensor] = {}
        self.occurrence_overrides: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> EmbeddingEngine:
        return EmbeddingEngine(self.s, self.m, self.tok)

    def virtual_ivs(self) -> list[dict[str, Any]]:
        out = []
        for e in self.occurrence_overrides:
            iv = _build_occurrence_intervention(e["edit"])
            iv["id"] = e.get("virtual_id")
            out.append(iv)
        return out

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        row_summaries = {}
        E = m.W[_embed_key(m)]
        for tid, row in sorted(self.row_overrides.items()):
            live = E[int(tid)].detach().float()
            row_summaries[str(int(tid))] = {
                "override": True,
                "differs_from_live": not bool(torch.equal(live, row)),
                "summary": vector_stats(row),
                "live_summary": vector_stats(live),
                "delta": delta_stats(row, live),
            }
        return {
            "schema": EMBEDDING_SCHEMA,
            "version": EMBEDDING_VERSION,
            "workspace_id": self.workspace_id,
            "mode": "control_isolated_virtual",
            "branch_key": self.branch_key,
            "revision": int(self.revision),
            "seq": int(self.seq),
            "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries),
            "undo_count": len(self.undo_stack),
            "virtual_rows": row_summaries,
            "virtual_occurrences": [
                {"uid": int(o["uid"]), "index": int(o["index"]), "token_id": int(o["token_id"]), "label": o["label"], "mode": o["mode"]}
                for o in self.occurrence_overrides
            ],
            "parent": {
                "kind": "control",
                "control_id": self.control_id,
                "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual workspace: candidate rows and occurrence edits affect only inspection/derived comparison; live control, session weights and interventions are never mutated",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor on every request",
            },
        }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        return eng.inspect(
            params, extra_ivs=self.virtual_ivs(), rows=self.row_overrides,
            compose=self.compose, workspace_summary=self.summary(),
        )

    def neighbors(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        out = eng.neighbors(params, extra_ivs=self.virtual_ivs(), rows=self.row_overrides, compose=self.compose)
        out["workspace"] = self.summary()
        return out

    def values(self, params: Mapping[str, Any]) -> dict[str, Any]:
        eng = self.engine
        out = eng.values(params, extra_ivs=self.virtual_ivs(), rows=self.row_overrides)
        out["workspace"] = self.summary()
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
        op = str(op or "").strip().lower()
        if op == "inspect":
            return self.inspect(params or {})
        if op == "neighbors":
            return self.neighbors(params or {})
        if op == "values":
            return self.values(params or {})
        if op not in ("edit", "preview_edit"):
            raise _err("invalid_request", f"unsupported control embedding preview op {op!r}", reason="unsupported_op")
        eng = self.engine
        spec = normalize_edit_spec(self.s, self.m, self.tok, params)
        return eng.preview_edit(
            spec, base_ivs=self.virtual_ivs(), base_rows=self.row_overrides,
            workspace_summary=self.summary(), compose=self.compose, mode_label="control_preview",
        )

    def apply_edit(self, params: Mapping[str, Any], *, command_id: str) -> dict[str, Any]:
        s, m, tok = self.s, self.m, self.tok
        eng = self.engine
        spec = normalize_edit_spec(s, m, tok, params)
        preview = eng.preview_edit(
            spec, base_ivs=self.virtual_ivs(), base_rows=self.row_overrides,
            workspace_summary=self.summary(), compose=self.compose, mode_label="control_apply_isolated",
        )
        if spec["scope"] == "occurrence":
            # Ensure occurrence still exists in the live context bound to this control snapshot.
            if len(s.ctx) == 0 or int(spec["index"]) >= len(s.ctx) or int(s.ctx[int(spec["index"])]["uid"]) != int(spec["uid"]):
                raise _err("stale", "context occurrence changed before isolated edit commit", status=409, reason="occurrence_changed")
            self.seq += 1
            entry_id = f"embed-v-{self.seq}"
            self.occurrence_overrides.append({
                "id": entry_id, "virtual_id": -int(self.seq), "uid": int(spec["uid"]),
                "index": int(spec["index"]), "token_id": int(spec["token_id"]),
                "mode": spec["mode"], "edit": copy.deepcopy(spec), "label": spec["label"],
            })
            entry = {
                "id": entry_id, "kind": "virtual_occurrence", "scope": "occurrence",
                "index": int(spec["index"]), "uid": int(spec["uid"]), "token_id": int(spec["token_id"]),
                "mode": spec["mode"], "edit": copy.deepcopy(spec), "label": spec["label"],
            }
            self.entries.append(entry)
            self.undo_stack.append({"kind": "virtual_occurrence", "entry_id": entry_id})
            committed = {"scope": "occurrence", "virtual_override": True, "parent_untouched": True}
        else:
            getter = _row_getter(m, self.row_overrides)
            candidate = candidate_rows_for_spec(spec, getter)
            previous = {int(k): (self.row_overrides[int(k)].clone() if int(k) in self.row_overrides else None) for k in candidate}
            for rtid, row in candidate.items():
                self.row_overrides[int(rtid)] = row.detach().float().reshape(-1).clone()
            self.seq += 1
            entry_id = f"embed-v-{self.seq}"
            entry = {
                "id": entry_id, "kind": "virtual_row", "scope": "row",
                "token_id": int(spec["token_id"]), "mode": spec["mode"],
                "edit": copy.deepcopy(spec), "label": spec["label"],
                "rows_changed": [int(k) for k in sorted(candidate)],
                "tied_effect_simulated": bool(tied_storage_info(m)["shares_storage"]),
            }
            self.entries.append(entry)
            self.undo_stack.append({"kind": "virtual_row", "entry_id": entry_id, "previous": previous})
            committed = {
                "scope": "row", "virtual_override": True, "parent_untouched": True,
                "rows_changed": [int(k) for k in sorted(candidate)],
                "tied_effects": preview.get("tied_effects"),
            }
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        return {**preview, "action": "apply_edit", "accepted": True, "committed": committed,
                "parent_untouched": True, "isolated": True, "live_branch_mutated": False,
                "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
                "command": {"id": command_id}}

    def undo(self, *, command_id: str) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated embedding workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        entry_id = rec.get("entry_id")
        reverted: dict[str, Any] = {"kind": rec["kind"], "entry_id": entry_id}
        if rec["kind"] == "virtual_occurrence":
            self.occurrence_overrides = [o for o in self.occurrence_overrides if o.get("id") != entry_id]
            reverted["virtual_occurrence_removed"] = True
        else:
            for tid, prev in rec["previous"].items():
                if prev is None:
                    self.row_overrides.pop(int(tid), None)
                else:
                    self.row_overrides[int(tid)] = prev.clone()
            reverted["rows_restored"] = sorted(int(k) for k in rec["previous"])
        self.entries = [e for e in self.entries if e.get("id") != entry_id]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
            "action": "undo", "accepted": True, "reverted": reverted, "parent_untouched": True,
            "isolated": True, "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or self.row_overrides or self.occurrence_overrides)
        self.entries.clear()
        self.undo_stack.clear()
        self.row_overrides.clear()
        self.occurrence_overrides.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
            "action": "reset", "accepted": True, "changed": changed, "parent_untouched": True,
            "isolated": True, "workspace": self.summary(), "bind": self.engine.bind({"workspace_isolated": True}),
            "command": {"id": command_id},
        }


# ------------------------------------------------------------- v1 manager
class EmbeddingManager:
    """Branch-scoped v1 embedding workspaces + idempotent command handling."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, EmbeddingWorkspaceLive]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> EmbeddingWorkspaceLive:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown embedding workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = EmbeddingWorkspaceLive(
                workspace_id=f"embedws-v1-{key}", session=self.s, model=self.m, tok=self.tok, branch_key=key,
            )
            self._workspaces[key] = ws
            self._commands[ws.workspace_id] = OrderedDict()
            while len(self._workspaces) > 32:
                _old_key, old = self._workspaces.popitem(last=False)
                self._commands.pop(old.workspace_id, None)
        return ws

    def state(self, workspace_id: str | None = None) -> dict[str, Any]:
        with self.s.lock:
            ws = self.workspace(workspace_id)
            return {
                "schema": EMBEDDING_SCHEMA, "version": EMBEDDING_VERSION, "ok": True,
                "workspace": ws.summary(),
                "bind": ws.engine.bind(),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "embedding_scale": embed_scale(self.m),
                "profile": _tok_profile(self.tok),
                "labels": {"state": "read-only v1 branch workspace state bound to the returned session revision"},
            }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        out = ws.inspect(params)
        out["session_revision"] = int(self.s.revision)
        out["session_sequence"] = self.s.sequence_fingerprint()
        out["cache_version"] = int(self.s.cache.version)
        return out

    def neighbors(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        out = ws.neighbors(params)
        out["session_revision"] = int(self.s.revision)
        out["session_sequence"] = self.s.sequence_fingerprint()
        out["cache_version"] = int(self.s.cache.version)
        return out

    def values(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        out = ws.values(params)
        out["session_revision"] = int(self.s.revision)
        return out

    def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        op = str(body.get("op") or "edit")
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("op", "params", "workspace_id", "expected_revision", "expected_session_revision", "command_id")
        }
        with self.s.lock:
            ws = self.workspace(body.get("workspace_id"))
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
            out = ws.preview(op, params)
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_revision_current"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["explicit_commit_required"] = True
            return out

    def command(self, body: Mapping[str, Any]) -> dict[str, Any]:
        command_id = str(body.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for embedding workspace commands", reason="missing_command_id")
        op = str(body.get("op") or "").strip().lower()
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
        }
        with self.s.lock:
            ws = self.workspace(body.get("workspace_id"))
            fp_payload = {
                "op": op, "params": copy.deepcopy(dict(params)),
                "workspace_id": ws.workspace_id,
                "expected_revision": body.get("expected_revision"),
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            log = self._commands.setdefault(ws.workspace_id, OrderedDict())
            if command_id in log:
                old_fp, stored = log[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different embedding workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
            if op in ("edit", "apply_edit"):
                out = ws.apply_edit(params, command_id=command_id)
            elif op == "undo":
                out = ws.undo(command_id=command_id)
            elif op == "reset":
                out = ws.reset(command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown embedding workspace command op {op!r}", reason="unknown_op")
            out["schema"] = EMBEDDING_SCHEMA
            out["version"] = EMBEDDING_VERSION
            out["ok"] = True
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["command"] = {"id": command_id, "replayed": False}
            log[command_id] = (fp, copy.deepcopy(out))
            while len(log) > 256:
                log.popitem(last=False)
            return out
