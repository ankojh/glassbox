"""Python-authoritative embedding geometry and residual paths in a frozen basis (ticket 26).

Everything numeric is computed here under the session lock:

* Point clouds combine a bounded vocabulary sample of authoritative embedding
  table rows with context hidden vectors (``embed`` and per-slot
  ``resid_post``) captured by a bounded recorded-pass replay from the nearest
  checkpoint snapshot, stopped at the latest needed *already recorded* event.
  Nothing is executed ahead of the paused control cursor; uncomputed points are
  explicit missing entries with reasons.
* Projections are one of: named raw dimensions (coordinate slices), centered
  PCA (float64 covariance eigendecomposition with a deterministic sign
  convention) or a seeded orthonormal random projection.  A basis can be
  explicitly fitted and frozen on the control record; subsequent views reuse
  the same basis for before/after alignment.  A frozen basis fitted in an
  unaligned model/tokenizer space (model version/fingerprint, d_model or
  tokenizer fingerprint changed) is reported as incompatible and no coordinates
  are emitted or compared.
* Original-space distances are computed in full hidden dimension ``d_model``
  in float64; projected distances are derived from the same basis and reported
  separately.  Nearest-neighbour searches in original space use deterministic
  ordering with explicit tie groups.
* A lasso selection is summarised in Python (projected centroid, original-space
  centroid norm/radius/diameter) from the displayed computed points.
* An inverse-projection edit is an explicit isolated workspace rule.  Because
  the 3-D projection is not invertible, the edit is always labelled a
  constrained approximation: only the projection axes change and the
  orthogonal complement is held fixed (minimal-norm delta).  When such a rule
  is active the displayed hidden points are an explicit intervention forecast
  (bounded replay with the rule on a checkpoint snapshot clone, stopped at the
  same boundary) and the recorded baseline values are kept separately in
  ``recorded_baseline`` / per-point ``recorded_baseline`` fields.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Iterable, Mapping, Sequence

import torch

from . import attention3d as At
from . import history as H
from . import slices as Sl
from . import volume as Vo

GEOMETRY3D_SCHEMA = "glassbox.v2.geometry3d"
GEOMETRY3D_VERSION = 1

PROJECTIONS = ("raw", "pca", "random")
FIT_SAMPLES = ("displayed", "vocab", "context")

MAX_VOCAB_COUNT = 2000
MAX_VOCAB_IDS = 64
MAX_CONTEXT_CELLS = 4096
MAX_LASSO_IDS = 512
MAX_NEIGHBORS = 64
MAX_SEARCH = 64
MAX_EDIT_RULES = 16
MAX_PAIRWISE_LASSO = 128
VOCAB_SEARCH_CACHE_LIMIT = 50000

_REPLAY_CACHE_MAX = 12
_REPLAY_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_REPLAY_CACHE_LOCK = threading.RLock()


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = str(reason)
    return Sl.SliceError(code, message, status=status, details=d)


# ----------------------------------------------------------------- JSON helpers
def _jnum(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _exact(v: Any) -> str | None:
    f = _jnum(v)
    return None if f is None else repr(f)


def _float_list(t: torch.Tensor | None) -> list[float] | None:
    if t is None:
        return None
    return [float(x) for x in t.detach().to("cpu", torch.float64).reshape(-1).tolist()]


def _exact_list(t: torch.Tensor | None) -> list[str] | None:
    if t is None:
        return None
    return [repr(float(x)) for x in t.detach().to("cpu", torch.float64).reshape(-1).tolist()]


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _parse_int(raw: Any, name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    try:
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError
        val = int(raw)
    except Exception:
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    if min_v is not None and val < min_v:
        raise _err("invalid_request", f"{name}={val} must be >= {min_v}", reason="value_out_of_range", field=name, value=val, min=min_v)
    if max_v is not None and val > max_v:
        raise _err("invalid_request", f"{name}={val} must be <= {max_v}", reason="value_out_of_range", field=name, value=val, max=max_v)
    return val


def _parse_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    raise _err("invalid_request", "boolean field has an invalid value", reason="invalid_boolean")


def _finite_number(raw: Any, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _err("invalid_request", f"{name} must be a finite number", reason="not_a_number", field=name)
    v = float(raw)
    if not math.isfinite(v):
        raise _err("invalid_request", f"{name} must be finite", reason="nonfinite_value", field=name)
    return v


# ------------------------------------------------------------ token / vocab helpers
def _tok_text(tok: Any, tid: int) -> str:
    try:
        return str(tok.text(int(tid)))
    except Exception:
        try:
            return str(tok.piece(int(tid)))
        except Exception:
            return str(int(tid))


def _tok_piece(tok: Any, tid: int) -> str:
    try:
        return str(tok.piece(int(tid)))
    except Exception:
        return _tok_text(tok, tid)


def _tok_info(tok: Any, tid: int) -> dict[str, Any]:
    try:
        info = tok.info(int(tid))
        if isinstance(info, dict):
            out = dict(info)
            out["id"] = int(out.get("id", tid))
            return out
    except Exception:
        pass
    return {"id": int(tid), "piece": _tok_piece(tok, tid), "text": _tok_text(tok, tid)}


def _validate_vocab_id(model: Any, tok: Any, raw: Any, *, field: str = "token_id") -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{field} must be an integer token id", reason="not_an_integer", field=field)
    tid = int(raw)
    V = int(getattr(model, "V", 0) or 0)
    if tid < 0 or (V > 0 and tid >= V):
        raise _err(
            "invalid_request", f"token id {tid} is outside model vocabulary [0, {V})",
            reason="token_id_out_of_range", field=field, token_id=tid, vocab_size=V,
        )
    if hasattr(tok, "validate_id") and callable(tok.validate_id):
        try:
            tok.validate_id(tid)
        except Exception as exc:
            raise _err(
                "invalid_request", f"token id {tid} was rejected by the tokenizer: {exc}",
                reason="tokenizer_vocab_rejected", field=field, token_id=tid,
            ) from exc
    return tid


def _vocab_texts(tok: Any, V: int) -> list[str]:
    cache = getattr(tok, "_geometry_vocab_texts", None)
    if isinstance(cache, dict) and int(cache.get("V", -1)) == int(V) and len(cache.get("texts") or []) >= V:
        return cache["texts"]
    texts: list[str] = []
    limit = min(int(V), VOCAB_SEARCH_CACHE_LIMIT)
    for tid in range(limit):
        texts.append(_tok_text(tok, tid))
    try:
        setattr(tok, "_geometry_vocab_texts", {"V": int(V), "texts": texts})
    except Exception:
        pass
    return texts


def search_vocab(model: Any, tok: Any, query: str, limit: int) -> dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        raise _err("invalid_request", "search query is empty", reason="empty_query")
    lim = max(1, min(int(limit), MAX_SEARCH))
    V = int(getattr(model, "V", 0) or 0)
    matches: list[dict[str, Any]] = []
    seen: set[int] = set()
    total = 0
    matched_by = "substring"

    def add(tid: int, how: str, *, exact: bool = False) -> bool:
        nonlocal total
        if tid < 0 or (V > 0 and tid >= V):
            return False
        total += 1
        if tid in seen:
            return False
        seen.add(tid)
        if len(matches) < lim:
            info = _tok_info(tok, tid)
            matches.append({
                "token_id": int(tid),
                "id": int(tid),
                "text": _tok_text(tok, tid),
                "piece": _tok_piece(tok, tid),
                "special": bool(info.get("special", False)),
                "matched_by": how,
                "exact": bool(exact),
            })
        return True

    # Explicit #id lookup, or a pure numeric query treated as an exact token id.
    id_candidate: int | None = None
    if q.startswith("#") and q[1:].strip().isdigit():
        id_candidate = int(q[1:].strip())
    elif q.isdigit():
        id_candidate = int(q)
    if id_candidate is not None:
        tid = _validate_vocab_id(model, tok, id_candidate, field="query")
        info = _tok_info(tok, tid)
        matches.append({
            "token_id": int(tid), "id": int(tid),
            "text": _tok_text(tok, tid), "piece": _tok_piece(tok, tid),
            "special": bool(info.get("special", False)),
            "matched_by": "exact_id", "exact": True,
        })
        return {
            "query": q, "matches": matches, "total_matches": 1, "returned": len(matches),
            "truncated": False, "limit": lim, "matched_by": "exact_id",
            "labels": {
                "search": "explicit #id / numeric query validated against the model vocabulary and tokenizer",
            },
        }

    ql = q.lower()
    texts = _vocab_texts(tok, V)
    # Encoder lookup (first encoded piece) is reported separately if valid.
    encoded_ids: list[int] = []
    try:
        if hasattr(tok, "encode"):
            encoded_ids = [int(x) for x in tok.encode(q)][:4]
    except Exception:
        encoded_ids = []

    # Exact text matches first, then encoder id, then substring matches.
    for tid in range(min(V, len(texts))):
        t = texts[tid]
        if t.lower() == ql or (" " + t).lower() == ql or (" " + t).lower().lstrip() == ql:
            add(tid, "exact_text", exact=True)
        if total > 4096 and len(matches) >= lim:
            break
    for tid in encoded_ids:
        if 0 <= tid < V:
            add(tid, "encoder", exact=(_tok_text(tok, tid).strip().lower() == ql))
    matched_by = "exact_or_encoder_or_substring"
    if len(matches) < lim:
        for tid in range(min(V, len(texts))):
            if tid in seen:
                continue
            t = texts[tid]
            if ql in t.lower() or ql in (" " + t).lower():
                add(tid, "substring", exact=False)
            if len(matches) >= lim and total > lim:
                break
            if total > 4096 and len(matches) >= lim:
                break
    return {
        "query": q, "matches": matches, "total_matches": int(total),
        "returned": len(matches), "truncated": bool(total > len(matches)),
        "limit": lim, "matched_by": matched_by,
        "labels": {
            "search": "vocabulary search over decoded token texts, exact text/encoder matches first, then bounded substring matches; deterministic token-id order; results bound to the control revision",
        },
    }


# --------------------------------------------------------------- spec normalize
def _spec_defaults() -> dict[str, Any]:
    return {
        "projection": "pca",
        "raw_dims": None,
        "seed": 0,
        "vocab_start": 0,
        "vocab_count": 320,
        "vocab_ids": [],
        "include_vocab": True,
        "include_context": True,
        "fit_sample": "displayed",
        "basis_id": None,
        "lasso_ids": None,
        "token_start": None,
        "token_count": None,
    }


def _normalize_spec(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    p = dict(raw or {})
    proj = str(p.get("projection") or "pca").strip().lower()
    if proj not in PROJECTIONS:
        raise _err("invalid_request", f"unknown projection {proj!r}", reason="invalid_projection", allowed=list(PROJECTIONS))
    raw_dims = p.get("raw_dims")
    if raw_dims is not None:
        if not isinstance(raw_dims, (list, tuple)) or len(raw_dims) != 3:
            raise _err("invalid_request", "raw_dims must be a list of exactly 3 distinct hidden dimension indices", reason="invalid_raw_dims")
        cleaned = []
        for i, d in enumerate(raw_dims):
            if isinstance(d, bool) or not isinstance(d, int):
                raise _err("invalid_request", "raw_dims entries must be integers", reason="invalid_raw_dims", entry=i)
            cleaned.append(int(d))
        raw_dims = cleaned
    seed = _parse_int(p.get("seed"), "seed", default=0, min_v=0, max_v=2_147_483_647)
    vocab_start = _parse_int(p.get("vocab_start"), "vocab_start", default=0, min_v=0, max_v=10_000_000)
    vocab_count = _parse_int(p.get("vocab_count"), "vocab_count", default=320, min_v=1, max_v=MAX_VOCAB_COUNT)
    raw_vocab_ids = p.get("vocab_ids")
    vocab_ids: list[int] = []
    if raw_vocab_ids is not None:
        if not isinstance(raw_vocab_ids, (list, tuple)):
            raise _err("invalid_request", "vocab_ids must be a list of token ids", reason="invalid_vocab_ids")
        if len(raw_vocab_ids) > MAX_VOCAB_IDS:
            raise _err("oversized", f"vocab_ids has {len(raw_vocab_ids)} entries, above the {MAX_VOCAB_IDS} hard limit", status=413, reason="vocab_ids_budget", max_vocab_ids=MAX_VOCAB_IDS)
        seen: set[int] = set()
        for v in raw_vocab_ids:
            if isinstance(v, bool) or not isinstance(v, int):
                raise _err("invalid_request", "vocab_ids entries must be integer token ids", reason="invalid_vocab_ids")
            if v not in seen:
                seen.add(int(v))
                vocab_ids.append(int(v))
    fit_sample = str(p.get("fit_sample") or "displayed").strip().lower()
    if fit_sample not in FIT_SAMPLES:
        raise _err("invalid_request", f"unknown fit_sample {fit_sample!r}", reason="invalid_fit_sample", allowed=list(FIT_SAMPLES))
    basis_id = p.get("basis_id")
    if basis_id is not None:
        basis_id = str(basis_id).strip() or None
    raw_lasso = p.get("lasso_ids")
    lasso_ids: list[str] | None = None
    if raw_lasso is not None:
        if not isinstance(raw_lasso, (list, tuple)):
            raise _err("invalid_request", "lasso_ids must be a list of point ids", reason="invalid_lasso_ids")
        if len(raw_lasso) > MAX_LASSO_IDS:
            raise _err("oversized", f"lasso_ids has {len(raw_lasso)} entries, above the {MAX_LASSO_IDS} hard limit", status=413, reason="lasso_budget", max_lasso_ids=MAX_LASSO_IDS)
        lasso_ids = []
        seen_l: set[str] = set()
        for x in raw_lasso:
            if not isinstance(x, str) or not x or len(x) > 200:
                raise _err("invalid_request", "lasso_ids entries must be point id strings", reason="invalid_lasso_ids")
            if x not in seen_l:
                seen_l.add(x)
                lasso_ids.append(x)
    token_start = _parse_int(p.get("token_start"), "token_start", default=None, min_v=0, max_v=1_000_000)
    token_count = _parse_int(p.get("token_count"), "token_count", default=None, min_v=1, max_v=1_000_000)
    return {
        "projection": proj,
        "raw_dims": raw_dims,
        "seed": int(seed),
        "vocab_start": int(vocab_start),
        "vocab_count": int(vocab_count),
        "vocab_ids": vocab_ids,
        "include_vocab": _parse_bool(p.get("include_vocab"), True),
        "include_context": _parse_bool(p.get("include_context"), True),
        "fit_sample": fit_sample,
        "basis_id": basis_id,
        "lasso_ids": lasso_ids,
        "token_start": token_start,
        "token_count": token_count,
    }


def _resolve_raw_dims(d_model: int, raw_dims: Sequence[int] | None) -> list[int]:
    d = int(d_model)
    if d < 3:
        raise _err("invalid_request", f"d_model={d} is smaller than 3; three named hidden dimensions are required for a 3D projection", reason="d_model_too_small", d_model=d)
    dims = [0, 1, 2] if raw_dims is None else [int(x) for x in raw_dims]
    if len(dims) != 3 or len(set(dims)) != 3:
        raise _err("invalid_request", "raw_dims must contain 3 distinct hidden dimension indices", reason="invalid_raw_dims")
    for x in dims:
        if x < 0 or x >= d:
            raise _err("invalid_request", f"raw dimension {x} is outside [0, {d})", reason="raw_dim_out_of_range", dim=x, d_model=d)
    return dims


# ------------------------------------------------------------------ projection math
def _sign_fix_rows(axes: torch.Tensor) -> torch.Tensor:
    """Deterministic sign convention: largest-magnitude loading (lowest dim on ties) is positive."""
    out = axes.clone()
    for i in range(out.shape[0]):
        row = out[i]
        if row.numel() == 0:
            continue
        idx = int(torch.argmax(row.abs()).item())
        if float(row[idx].item()) < 0.0:
            out[i] = -row
    return out


def _sign_fix_vec(vec: torch.Tensor) -> torch.Tensor:
    if vec.numel() == 0:
        return vec
    idx = int(torch.argmax(vec.abs()).item())
    return -vec if float(vec[idx].item()) < 0.0 else vec


def _loadings_top(loadings: torch.Tensor, top_k: int = 8) -> list[dict[str, Any]]:
    d = int(loadings.shape[1])
    k = max(1, min(int(top_k), d))
    out: list[dict[str, Any]] = []
    for axis in range(3):
        row = loadings[axis]
        order = sorted(range(d), key=lambda i: (-abs(float(row[i].item())), i))[:k]
        entries = [
            {"dim": int(i), "loading": float(row[i].item()), "loading_exact": repr(float(row[i].item())), "abs": abs(float(row[i].item()))}
            for i in order
        ]
        out.append({"axis": axis, "name": f"axis_{axis}", "entries": entries})
    return out


def fit_projection_basis(
    kind: str,
    vectors: Any = None,
    *,
    raw_dims: Sequence[int] | None = None,
    seed: int = 0,
    space: Mapping[str, Any] | None = None,
    sample: Mapping[str, Any] | None = None,
    d_model: int | None = None,
) -> dict[str, Any]:
    """Fit one projection basis in float64 (pure, deterministic).

    ``vectors`` is an [N, d_model] tensor/list of finite hidden vectors.  For
    ``raw`` vectors may be omitted when ``d_model`` is given.  Returns an
    internal basis dict with float64 tensors under ``mean``/``axes``/``loadings``
    plus a deterministic ``basis_id``.
    """
    k = str(kind or "").strip().lower()
    if k not in PROJECTIONS:
        raise _err("invalid_request", f"unknown projection {k!r}", reason="invalid_projection", allowed=list(PROJECTIONS))
    if k == "raw":
        if d_model is None:
            if vectors is None:
                raise _err("invalid_request", "raw projection requires d_model or vectors", reason="missing_d_model")
            Xtmp = torch.as_tensor(vectors, dtype=torch.float64)
            if Xtmp.ndim != 2:
                raise _err("invalid_request", "vectors must be 2D [N, d_model]", reason="invalid_vectors")
            d = int(Xtmp.shape[1])
        else:
            d = int(d_model)
        dims = _resolve_raw_dims(d, raw_dims)
        loadings = torch.zeros((3, d), dtype=torch.float64)
        for a, dim in enumerate(dims):
            loadings[a, dim] = 1.0
        s = int(seed)
        core = {"kind": "raw", "d_model": d, "raw_dims": dims, "seed": None, "mean": None, "axes": None}
        basis_id = "gb-" + hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()[:20]
        return {
            "basis_id": basis_id,
            "kind": "raw",
            "d_model": d,
            "raw_dims": dims,
            "seed": None,
            "mean": None,
            "axes": None,
            "loadings": loadings,
            "loadings_top": _loadings_top(loadings),
            "centering": {
                "applied": False,
                "mean_norm": 0.0,
                "note": "raw named dimensions are coordinate slices of the hidden vector; no mean is subtracted",
            },
            "explained_variance": {
                "applicable": False,
                "eigenvalues": None,
                "ratios": None,
                "cumulative_3": None,
                "total_variance": None,
                "effective_rank": None,
                "zero_variance": False,
                "reason": "raw named coordinate slices have no fitted eigenbasis; explained variance is not applicable",
            },
            "sample": copy.deepcopy(dict(sample or {})),
            "space": copy.deepcopy(dict(space or {})),
            "sign_convention": "not_applicable_raw",
            "requested_seed": s,
        }
    if vectors is None:
        if k != "random":
            raise _err("invalid_request", f"{k} projection requires fitted sample vectors", reason="missing_fit_sample")
        if d_model is None:
            raise _err("invalid_request", "random projection requires d_model when vectors are omitted", reason="missing_d_model")
        X = None
        N, d = 0, int(d_model)
        if d < 3:
            raise _err("invalid_request", f"d_model={d} is smaller than 3; three projected axes are required", reason="d_model_too_small", d_model=d)
    else:
        X = torch.as_tensor(vectors, dtype=torch.float64)
        if X.ndim != 2:
            raise _err("invalid_request", "vectors must be 2D [N, d_model]", reason="invalid_vectors")
        X = X.detach().to("cpu", torch.float64).contiguous()
        if d_model is not None and int(X.shape[1]) != int(d_model):
            raise _err("invalid_request", f"fit vectors have d={int(X.shape[1])}, expected {int(d_model)}", reason="vector_dimension_mismatch")
        N, d = int(X.shape[0]), int(X.shape[1])
        if k == "pca" and N <= 0:
            raise _err("invalid_request", "fit sample contains no finite vectors", reason="empty_fit_sample")
        if N > 0 and not bool(torch.isfinite(X).all().item()):
            raise _err("invalid_request", "fit sample contains nonfinite values", reason="nonfinite_fit_sample")
    if k == "pca":
        s = int(seed)
        mean = X.mean(0)
        Xc = X - mean
        C = (Xc.T @ Xc) / float(max(1, N))
        evals, evecs = torch.linalg.eigh(C)  # ascending eigenvalues, deterministic
        order = sorted(range(int(evals.numel())), key=lambda i: (-float(evals[i].item()), i))
        total = float(sum(max(0.0, float(evals[i].item())) for i in range(int(evals.numel()))))
        zero_var = bool(total <= 0.0)
        tol = (total * 1e-12) if total > 0.0 else 0.0
        rows: list[torch.Tensor] = []
        top_eigs: list[float] = []
        for j in range(3):
            if j < len(order):
                i = order[j]
                ev = max(0.0, float(evals[i].item()))
                if ev > tol and N > 1:
                    vec = _sign_fix_vec(evecs[:, i].clone())
                    rows.append(vec)
                    top_eigs.append(ev)
                else:
                    rows.append(torch.zeros(d, dtype=torch.float64))
                    top_eigs.append(0.0)
            else:
                rows.append(torch.zeros(d, dtype=torch.float64))
                top_eigs.append(0.0)
        axes = torch.stack(rows, 0)
        ratios = [(ev / total if (not zero_var and total > 0.0) else 0.0) for ev in top_eigs]
        cumulative_3 = (float(sum(ratios)) if not zero_var else None)
        effective_rank = int(sum(1 for i in range(int(evals.numel())) if total > 0.0 and float(evals[i].item()) > tol))
        explained = {
            "applicable": True,
            "eigenvalues": [float(x) for x in top_eigs],
            "ratios": [float(x) for x in ratios],
            "cumulative_3": cumulative_3,
            "total_variance": total,
            "effective_rank": effective_rank,
            "zero_variance": zero_var,
            "centered": True,
            "covariance_definition": "population covariance (Xc^T Xc)/N in float64; explained ratios = eigenvalue / trace(covariance)",
            "reason": None if not zero_var else "all fitted vectors coincide (zero covariance); components are zero and coordinates are all 0",
        }
        mean_public = mean
        centering = {
            "applied": True,
            "mean_norm": float(torch.linalg.vector_norm(mean).item()),
            "mean": _float_list(mean),
            "note": "centered PCA subtracts the fitted sample mean before projecting; coordinates are relative to this mean and reconstruction adds it back",
        }
        sign_conv = "each component's largest-magnitude loading (lowest hidden dimension on ties) is positive; zero-variance directions are zero rows"
        core = {
            "kind": "pca", "d_model": d, "raw_dims": None, "seed": None,
            "mean": _exact_list(mean), "axes": _exact_list(axes),
        }
    else:  # random
        s = int(seed)
        g = torch.Generator(device="cpu")
        g.manual_seed(s)
        R = torch.randn((d, 3), generator=g, dtype=torch.float64)
        Q, _ = torch.linalg.qr(R, mode="reduced")
        axes = _sign_fix_rows(Q.T.contiguous())
        loadings = axes
        mean_public = None
        centering = {
            "applied": False,
            "mean_norm": 0.0,
            "note": "seeded random projection is a linear orthonormal projection; no mean is subtracted",
        }
        explained = {
            "applicable": False,
            "eigenvalues": None,
            "ratios": None,
            "cumulative_3": None,
            "total_variance": None,
            "effective_rank": None,
            "zero_variance": False,
            "reason": "seeded random orthonormal projection is not an eigenbasis; explained variance is not defined",
        }
        sign_conv = "each random axis is sign-fixed so its largest-magnitude loading (lowest hidden dimension on ties) is positive; seeded QR orthonormal basis"
        core = {
            "kind": "random", "d_model": d, "raw_dims": None, "seed": s,
            "mean": None, "axes": _exact_list(axes),
        }
    if k == "pca":
        loadings = axes
    basis_id = "gb-" + hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()[:20]
    return {
        "basis_id": basis_id,
        "kind": k,
        "d_model": d,
        "raw_dims": None,
        "seed": s if k == "random" else None,
        "mean": mean_public,
        "axes": axes,
        "loadings": loadings,
        "loadings_top": _loadings_top(loadings),
        "centering": centering,
        "explained_variance": explained,
        "sample": copy.deepcopy(dict(sample or {})),
        "space": copy.deepcopy(dict(space or {})),
        "sign_convention": sign_conv,
        "requested_seed": s,
        "fit_count": N,
    }


def project_vectors(basis: Mapping[str, Any], vectors: Any) -> dict[str, Any]:
    """Project finite hidden vectors [N, d] into 3 coordinates in float64 and compute projection error."""
    X = torch.as_tensor(vectors, dtype=torch.float64).detach().to("cpu", torch.float64)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError("vectors must be 2D [N, d_model]")
    d = int(basis["d_model"])
    if int(X.shape[1]) != d:
        raise ValueError(f"vectors have dimension {int(X.shape[1])}, basis expects {d}")
    if not bool(torch.isfinite(X).all().item()):
        raise ValueError("project_vectors requires finite vectors")
    kind = str(basis["kind"])
    if kind == "pca":
        mean = basis["mean"].to(torch.float64)
        axes = basis["axes"].to(torch.float64)
        centered = X - mean[None, :]
        coords = centered @ axes.T
        recon = mean[None, :] + coords @ axes
        residual = X - recon
        ref_norm = torch.linalg.vector_norm(centered, dim=1)
        formula = "coords = (x - mean) @ V^T; reconstruction = mean + coords @ V; error = ||x - reconstruction|| (float64)"
    elif kind == "random":
        axes = basis["axes"].to(torch.float64)
        coords = X @ axes.T
        recon = coords @ axes
        residual = X - recon
        ref_norm = torch.linalg.vector_norm(X, dim=1)
        formula = "coords = x @ V^T (seeded orthonormal V); reconstruction = coords @ V; error = ||x - reconstruction|| (float64)"
    elif kind == "raw":
        dims = [int(x) for x in basis["raw_dims"]]
        coords = X[:, dims]
        recon = torch.zeros_like(X)
        recon[:, dims] = coords
        residual = X - recon
        ref_norm = torch.linalg.vector_norm(X, dim=1)
        formula = "coords = x[raw_dims]; reconstruction keeps only the three named raw dimensions; error = norm of omitted coordinates (float64)"
    else:
        raise ValueError(f"unknown basis kind {kind!r}")
    err = torch.linalg.vector_norm(residual, dim=1)
    hidden_norm = torch.linalg.vector_norm(X, dim=1)
    projected_norm = torch.linalg.vector_norm(coords, dim=1)
    relative = torch.where(ref_norm > 0.0, err / ref_norm.clamp_min(1e-300), torch.where(err == 0.0, torch.zeros_like(err), torch.full_like(err, float("nan"))))
    return {
        "coordinates": coords,
        "projection_error_norm": err,
        "projection_error_relative": relative,
        "reference_norm": ref_norm,
        "hidden_norm": hidden_norm,
        "projected_norm": projected_norm,
        "reconstruction": recon,
        "residual": residual,
        "formula": formula,
    }


def inverse_projection_delta(basis: Mapping[str, Any], delta_projected: Sequence[float]) -> torch.Tensor:
    """Minimal hidden-space delta that changes the 3 projected coordinates by delta_projected."""
    delta = [float(x) for x in delta_projected]
    if len(delta) != 3 or any(not math.isfinite(x) for x in delta):
        raise _err("invalid_request", "delta_projected must be 3 finite numbers", reason="invalid_delta_projected")
    d = int(basis["d_model"])
    out = torch.zeros(d, dtype=torch.float64)
    kind = str(basis["kind"])
    if kind == "raw":
        dims = [int(x) for x in basis["raw_dims"]]
        for i, dim in enumerate(dims):
            out[dim] += delta[i]
    else:
        axes = basis["axes"].to(torch.float64)
        for i in range(3):
            out += float(delta[i]) * axes[i]
    return out


# --------------------------------------------------------------- distance helpers
def pair_distance(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    va = torch.as_tensor(a, dtype=torch.float64).detach().to("cpu", torch.float64).reshape(-1)
    vb = torch.as_tensor(b, dtype=torch.float64).detach().to("cpu", torch.float64).reshape(-1)
    if int(va.numel()) != int(vb.numel()):
        raise ValueError("pair_distance requires equal-length vectors")
    diff = va - vb
    dist = float(torch.linalg.vector_norm(diff).item())
    na = float(torch.linalg.vector_norm(va).item())
    nb = float(torch.linalg.vector_norm(vb).item())
    dot = float(torch.dot(va, vb).item())
    cosine_defined = bool(na > 0.0 and nb > 0.0)
    cosine = (dot / (na * nb)) if cosine_defined else None
    return {
        "distance": dist,
        "distance_exact": repr(dist),
        "squared_distance": float(torch.dot(diff, diff).item()),
        "dot": dot,
        "dot_exact": repr(dot),
        "norm_a": na,
        "norm_b": nb,
        "cosine": cosine,
        "cosine_exact": repr(cosine) if cosine is not None else None,
        "cosine_defined": cosine_defined,
        "coincident": bool(dist == 0.0),
        "dimension": int(va.numel()),
        "formula": "Euclidean distance ||a - b||_2 in full hidden dimension space, computed in float64 from captured float32 values",
    }


def rank_original_neighbors(
    query: torch.Tensor,
    candidate_vectors: torch.Tensor,
    candidate_ids: Sequence[str],
    k: int,
) -> list[dict[str, Any]]:
    """Deterministic full-space Euclidean ranking with explicit tie groups."""
    q = torch.as_tensor(query, dtype=torch.float64).detach().to("cpu", torch.float64).reshape(-1)
    C = torch.as_tensor(candidate_vectors, dtype=torch.float64).detach().to("cpu", torch.float64)
    if C.ndim == 1:
        C = C[None, :]
    if int(C.shape[0]) != len(candidate_ids):
        raise ValueError("candidate ids length mismatch")
    if int(C.shape[1]) != int(q.numel()):
        raise ValueError("candidate dimension mismatch")
    if int(C.shape[0]) == 0:
        return []
    diff = C - q[None, :]
    dist = torch.linalg.vector_norm(diff, dim=1)
    dists = [float(x) for x in dist.tolist()]
    order = sorted(range(len(candidate_ids)), key=lambda i: (dists[i], str(candidate_ids[i])))
    # Exact tie groups on the identical float64 distance value.
    groups: list[tuple[float, list[int]]] = []
    for i in order:
        dv = dists[i]
        if groups and groups[-1][0] == dv:
            groups[-1][1].append(i)
        else:
            groups.append((dv, [i]))
    out: list[dict[str, Any]] = []
    competition_rank = 1
    group_id = 0
    for dv, idxs in groups:
        group_id += 1
        size = len(idxs)
        for j, i in enumerate(idxs):
            if len(out) >= int(k):
                break
            out.append({
                "id": str(candidate_ids[i]),
                "candidate_index": int(i),
                "rank": len(out) + 1,
                "competition_rank": int(competition_rank),
                "tied": bool(size > 1),
                "tie_group_id": int(group_id),
                "tie_group_size": int(size),
                "distance": float(dv),
                "distance_exact": repr(float(dv)),
            })
        if len(out) >= int(k):
            break
        competition_rank += size
    return out


# --------------------------------------------------------------- public basis views
def _public_compatibility(space: Mapping[str, Any], cur_space: Mapping[str, Any]) -> dict[str, Any]:
    b = dict(space or {})
    c = dict(cur_space or {})
    reasons: list[str] = []
    if int(b.get("d_model", -1)) != int(c.get("d_model", -2)):
        reasons.append("d_model_mismatch")
    if int(b.get("model_version", -1)) != int(c.get("model_version", -2)):
        reasons.append("model_version_changed")
    if str(b.get("model_fingerprint")) != str(c.get("model_fingerprint")):
        reasons.append("model_fingerprint_mismatch")
    if str(b.get("tokenizer_fingerprint")) != str(c.get("tokenizer_fingerprint")):
        reasons.append("tokenizer_fingerprint_mismatch")
    return {
        "compatible": len(reasons) == 0,
        "reasons": reasons,
        "basis_space": b,
        "current_space": c,
        "comparison_allowed": len(reasons) == 0,
        "rule": "Coordinates are only comparable inside one aligned model/tokenizer hidden space (same d_model, model_version, model fingerprint and tokenizer fingerprint). Coordinates of unaligned spaces are never returned as shared.",
    }


def _current_space(model: Any, tok: Any) -> dict[str, Any]:
    return {
        "d_model": int(getattr(model, "d", 0)),
        "model_version": int(getattr(model, "version", 0)),
        "model_fingerprint": H.model_fingerprint(model),
        "tokenizer_fingerprint": H.tokenizer_fingerprint(tok),
    }


def public_basis(
    basis: Mapping[str, Any],
    *,
    frozen: bool = False,
    auto_fitted: bool = False,
    fit_binding: Mapping[str, Any] | None = None,
    compatibility: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    comp = dict(compatibility) if compatibility is not None else {
        "compatible": True,
        "reasons": [],
        "comparison_allowed": True,
        "basis_space": copy.deepcopy(dict(basis.get("space") or {})),
        "current_space": copy.deepcopy(dict(basis.get("space") or {})),
        "rule": "coordinates are only comparable inside one aligned model/tokenizer hidden space",
    }
    return {
        "schema": GEOMETRY3D_SCHEMA,
        "basis_id": str(basis["basis_id"]),
        "kind": str(basis["kind"]),
        "projection": str(basis["kind"]),
        "frozen": bool(frozen),
        "auto_fitted": bool(auto_fitted),
        "compatible": bool(comp.get("compatible", False)),
        "compatibility": copy.deepcopy(comp),
        "d_model": int(basis["d_model"]),
        "raw_dims": copy.deepcopy(basis.get("raw_dims")),
        "raw_dim_names": [f"hidden dim {int(x)}" for x in basis["raw_dims"]] if basis.get("raw_dims") is not None else None,
        "seed": basis.get("seed"),
        "centering": copy.deepcopy(dict(basis.get("centering") or {})),
        "explained_variance": copy.deepcopy(dict(basis.get("explained_variance") or {})),
        "loadings": [[float(x) for x in row] for row in basis["loadings"].detach().to("cpu", torch.float64).tolist()],
        "loadings_shape": [3, int(basis["d_model"])],
        "loadings_top": copy.deepcopy(basis.get("loadings_top") or []),
        "fitted_sample": copy.deepcopy(dict(basis.get("sample") or {})),
        "space": copy.deepcopy(dict(basis.get("space") or {})),
        "sign_convention": str(basis.get("sign_convention") or ""),
        "fit_binding": copy.deepcopy(dict(fit_binding or {})),
        "labels": {
            "derived": "projection coordinates, projection error, loadings and explained variance are derived in Python float64 from the authoritative hidden vectors",
            "axes": "axis names are mechanical (axis 0/1/2, hidden dim k for raw slices); no semantic labels are invented for axes",
            "centering": "centered PCA subtracts the fitted sample mean before projection; raw and random projections are not centered",
            "sign": "PCA/random axis signs are fixed deterministically so the largest-magnitude loading is positive (lowest hidden dim on ties)",
            "error": "projection error = Euclidean norm of x - reconstruct(project(x)) in full hidden space; zero means the point lies exactly in the projected 3D subspace",
            "variance": "explained variance ratios apply only to centered PCA; raw slices and seeded random projections report not applicable",
            "freeze": "a frozen basis keeps the same mean/axes across later views (before/after); incompatible model/tokenizer spaces never share coordinates",
        },
    }


# ------------------------------------------------------------------ context plan
def _ctx_uids(ctx: Sequence[Mapping[str, Any]]) -> list[int]:
    return [int(t["uid"]) for t in ctx]


def _resolve_token_window(T: int, len_plan: int, token_start: int | None, token_count: int | None) -> dict[str, Any]:
    S = max(0, int(len_plan))
    sources_per_token = 1 + S
    explicit = token_start is not None or token_count is not None
    full_cells = int(T) * int(sources_per_token)
    if explicit:
        start = 0 if token_start is None else int(token_start)
        if start < 0 or start >= T:
            raise _err("invalid_request", f"token_start {start} is outside context range [0, {T})", reason="invalid_token_window", token_start=start, token_total=T)
        count = (T - start) if token_count is None else int(token_count)
        if count < 1:
            raise _err("invalid_request", "token_count must be >= 1", reason="invalid_token_window", token_count=count)
        end = min(T, start + count)
        cells = (end - start) * sources_per_token
        if cells > MAX_CONTEXT_CELLS:
            raise _err(
                "oversized",
                f"requested token window would contain {cells} context points, above the {MAX_CONTEXT_CELLS}-point hard budget",
                status=413, reason="context_point_budget", cells=cells, max_cells=MAX_CONTEXT_CELLS,
                token_window=end - start, sources_per_token=sources_per_token,
            )
        return {
            "windowed": bool(not (start == 0 and end == T)),
            "complete": bool(start == 0 and end == T),
            "automatic": False,
            "explicit": True,
            "reason": "explicit_token_range",
            "token_start": int(start), "token_end": int(end), "token_count": int(end - start), "token_total": int(T),
            "sources_per_token": int(sources_per_token), "full_points": int(full_cells),
            "window_points": int(cells), "max_cells": int(MAX_CONTEXT_CELLS),
        }
    if full_cells <= MAX_CONTEXT_CELLS:
        return {
            "windowed": False, "complete": True, "automatic": False, "explicit": False, "reason": None,
            "token_start": 0, "token_end": int(T), "token_count": int(T), "token_total": int(T),
            "sources_per_token": int(sources_per_token), "full_points": int(full_cells),
            "window_points": int(full_cells), "max_cells": int(MAX_CONTEXT_CELLS),
        }
    max_tokens = max(1, MAX_CONTEXT_CELLS // int(sources_per_token))
    start = max(0, int(T) - max_tokens)
    end = int(T)
    cells = (end - start) * sources_per_token
    return {
        "windowed": True, "complete": False, "automatic": True, "explicit": False,
        "reason": "context_point_budget_auto_tail_window",
        "token_start": int(start), "token_end": int(end), "token_count": int(end - start), "token_total": int(T),
        "sources_per_token": int(sources_per_token), "full_points": int(full_cells),
        "window_points": int(cells), "max_cells": int(MAX_CONTEXT_CELLS),
    }


def _plan_entries(scope: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, p in enumerate(scope.get("graph_plan") or []):
        out.append({
            "slot": int(p.get("slot", i)),
            "slot_id": str(p.get("slot_id") or f"slot-{i}"),
            "source": int(p.get("source", i)),
            "occurrence": int(p.get("occurrence", 0)),
        })
    return out


def _context_sources(plan: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = [{
        "key": "embed", "kind": "embed", "source": "embed", "operation": "embed",
        "slot": -1, "slot_id": "embed", "source_layer": -1, "occurrence": 0,
        "label": "input embedding (embed boundary, slot -1)",
    }]
    for p in plan:
        sources.append({
            "key": f"resid_post:{int(p['slot'])}", "kind": "resid_post", "source": "resid_post",
            "operation": "resid_post", "slot": int(p["slot"]), "slot_id": str(p["slot_id"]),
            "source_layer": int(p["source"]), "occurrence": int(p["occurrence"]),
            "label": f"residual post slot {int(p['slot'])} {p['slot_id']} -> L{int(p['source'])}"
                     + (f" #{int(p['occurrence']) + 1}" if int(p.get("occurrence", 0)) > 0 else ""),
        })
    return sources


def _context_point_id(source: Mapping[str, Any], uid: int) -> str:
    if source["kind"] == "embed":
        return f"ctx:embed:uid{int(uid)}"
    return f"ctx:resid:s{int(source['slot'])}:{source['slot_id']}:uid{int(uid)}"


def _valid_hidden_event(ev: Mapping[str, Any], model: Any, ctx_index_by_uid: Mapping[int, int], uid_order: Sequence[int]) -> bool:
    if not isinstance(ev, Mapping) or not Sl.event_is_tensor(ev):
        return False
    axes = [str(a) for a in (ev.get("axes") or [])]
    shape = [int(n) for n in (ev.get("shape") or [])]
    if len(shape) != 3 or axes != ["batch", "token", "hidden"]:
        return False
    if shape[0] != 1 or shape[2] != int(getattr(model, "d", 0)):
        return False
    uids = [int(u) for u in (ev.get("token_uids") or [])]
    if len(uids) != shape[1] or len(uids) == 0:
        return False
    if any(u not in ctx_index_by_uid for u in uids):
        return False
    idxs = [int(ctx_index_by_uid[u]) for u in uids]
    if any(idxs[i] >= idxs[i + 1] for i in range(len(idxs) - 1)):
        return False
    return True


def plan_context_capture(
    *,
    session: Any,
    model: Any,
    tok: Any,
    history: Any,
    scope: Mapping[str, Any],
    budgets: Sl.SliceBudgets,
    window: Mapping[str, Any],
) -> dict[str, Any]:
    ctx = list(getattr(session, "ctx", []) or [])
    T = len(ctx)
    ctx_uids = _ctx_uids(ctx)
    ctx_index_by_uid = {int(u): i for i, u in enumerate(ctx_uids)}
    plan = _plan_entries(scope)
    sources = _context_sources(plan)
    start, end = int(window["token_start"]), int(window["token_end"])
    tokens = []
    for i in range(start, end):
        t = ctx[i]
        tid = int(t["id"])
        tokens.append({
            "index": int(i),
            "uid": int(t["uid"]),
            "token_id": tid,
            "text": _tok_text(tok, tid),
            "piece": _tok_piece(tok, tid),
            "pos": _jnum(session.eff_pos(i)),
            "src": t.get("src"),
            "hidden": bool(t.get("hidden", False)),
        })
    events = list(getattr(history, "events", []) or [])
    valid_events: dict[tuple[str, int], list[dict[str, Any]]] = {}
    any_event: dict[tuple[str, int], bool] = {}
    for ev in events:
        if not isinstance(ev, Mapping) or not Sl.event_is_tensor(ev):
            continue
        op = str(ev.get("operation") or "")
        if op not in ("embed", "resid_post"):
            continue
        try:
            slot = int(ev.get("slot", -999999))
        except Exception:
            continue
        key = (op, slot)
        any_event[key] = True
        if _valid_hidden_event(ev, model, ctx_index_by_uid, ctx_uids):
            valid_events.setdefault(key, []).append(dict(ev))
    for key in valid_events:
        valid_events[key].sort(key=lambda e: int(e.get("index", -1)))

    points: list[dict[str, Any]] = []
    event_meta: dict[int, dict[str, Any]] = {}
    wanted_events: dict[int, tuple[str, int]] = {}
    for si, src in enumerate(sources):
        key = (str(src["operation"]), int(src["slot"]))
        cands = valid_events.get(key, [])
        for ti, tok_rec in enumerate(tokens):
            uid = int(tok_rec["uid"])
            chosen: dict[str, Any] | None = None
            row = -1
            for ev in cands:
                uids = [int(u) for u in (ev.get("token_uids") or [])]
                if uid in uids:
                    chosen = ev
                    row = uids.index(uid)
            pid = _context_point_id(src, uid)
            if chosen is None:
                if not cands and not any_event.get(key, False):
                    reason = "uncomputed_future_slot_or_operation"
                else:
                    reason = "token_not_in_recorded_pass"
                points.append({
                    "point_id": pid, "source_index": si, "source_key": src["key"], "kind": src["kind"],
                    "token_uid": uid, "token_index": int(tok_rec["index"]), "token_id": int(tok_rec["token_id"]),
                    "token_text": tok_rec["text"], "token_piece": tok_rec["piece"],
                    "slot": int(src["slot"]), "slot_id": src["slot_id"], "source_layer": src["source_layer"],
                    "occurrence": src["occurrence"],
                    "computed": False, "missing": True, "missing_reason": reason,
                    "event_index": None, "event_row": None, "event_meta": None,
                })
                continue
            idx = int(chosen.get("index", -1))
            prev = wanted_events.get(idx)
            if prev is not None and prev != key:
                raise _err("failed", f"recorded event {idx} maps to both {prev} and {key}", status=500, reason="capture_event_collision")
            Sl.validate_event_budget(chosen, budgets)
            wanted_events[idx] = key
            if idx not in event_meta:
                uids = [int(u) for u in (chosen.get("token_uids") or [])]
                event_meta[idx] = {
                    "event_index": int(idx),
                    "operation": str(chosen.get("operation")),
                    "slot": int(chosen.get("slot", -1)),
                    "source_layer": int(chosen.get("source_layer", -1)),
                    "occurrence": int(chosen.get("occurrence", 0)),
                    "phase": chosen.get("phase"),
                    "stage": chosen.get("stage"),
                    "address": chosen.get("address"),
                    "fingerprint": chosen.get("fingerprint"),
                    "dtype": chosen.get("dtype"),
                    "axes": [str(a) for a in (chosen.get("axes") or [])],
                    "shape": [int(n) for n in (chosen.get("shape") or [])],
                    "token_uids": uids,
                    "row_by_uid": {int(u): i for i, u in enumerate(uids)},
                }
            em = event_meta[idx]
            points.append({
                "point_id": pid, "source_index": si, "source_key": src["key"], "kind": src["kind"],
                "token_uid": uid, "token_index": int(tok_rec["index"]), "token_id": int(tok_rec["token_id"]),
                "token_text": tok_rec["text"], "token_piece": tok_rec["piece"],
                "slot": int(src["slot"]), "slot_id": src["slot_id"], "source_layer": src["source_layer"],
                "occurrence": src["occurrence"],
                "computed": True, "missing": False, "missing_reason": None,
                "event_index": int(idx), "event_row": int(row), "event_meta": em,
            })
    return {
        "tokens": tokens,
        "sources": sources,
        "plan": plan,
        "points": points,
        "events": event_meta,
        "wanted_events": wanted_events,
        "window": dict(window),
        "missing_reasons": {
            p["point_id"]: p["missing_reason"] for p in points if p.get("missing")
        },
    }


# ------------------------------------------------------------------ replay capture
def _rule_value_edit(rules: Sequence[Mapping[str, Any]]):
    prepared = []
    for rule in rules:
        tgt = dict(rule.get("target") or {})
        delta = torch.as_tensor(rule.get("delta_hidden"), dtype=torch.float64).reshape(-1)
        prepared.append({
            "id": str(rule.get("id") or ""),
            "operation": str(tgt.get("operation") or ""),
            "slot": int(tgt.get("slot", -999999)),
            "token_uids": tuple(int(u) for u in (tgt.get("token_uids") or [])),
            "uid": int(tgt.get("uid", -1)),
            "shape": [int(n) for n in (tgt.get("shape") or [])],
            "delta": delta,
        })

    def hook(info: Mapping[str, Any], tensor: torch.Tensor):
        if str(info.get("timing") or "") != "after":
            return tensor
        op = str(info.get("operation") or "")
        try:
            slot = int(info.get("slot", -999999))
        except Exception:
            return tensor
        uids = tuple(int(u) for u in (info.get("token_uids") or ()))
        shape = [int(n) for n in (info.get("shape") or ())]
        out = tensor
        edited_ids: list[str] = []
        for r in prepared:
            if r["operation"] != op or r["slot"] != slot:
                continue
            if tuple(r["token_uids"]) != uids:
                continue
            if r["shape"] and list(r["shape"]) != shape:
                continue
            if r["uid"] not in uids or len(shape) != 3 or shape[0] != 1:
                continue
            row_idx = uids.index(r["uid"])
            t = out.clone()
            row = t[0, row_idx, :].to(torch.float64) + r["delta"]
            t[0, row_idx, :] = row.to(t.dtype)
            out = t
            edited_ids.append(r["id"])
        if edited_ids:
            return out, {"geometry_inverse_projection_rules": edited_ids}
        return out

    return hook


def _replay_cache_key(
    control_id: str,
    rec: Any,
    session: Any,
    model: Any,
    wanted_events: Mapping[int, tuple[str, int]],
    provenance: str,
    rules_sig: str,
) -> str:
    return _canonical({
        "workspace": str(getattr(model, "workspace_id", "")),
        "control_id": str(control_id),
        "revision": int(getattr(rec, "revision", 0)),
        "cursor": str(getattr(rec, "cursor", "")),
        "session_revision": int(getattr(session, "revision", 0)),
        "model_version": int(getattr(model, "version", 0)),
        "provenance": provenance,
        "wanted": [[int(k), str(v[0]), int(v[1])] for k, v in sorted(wanted_events.items())],
        "rules": rules_sig,
    })


def _cache_get(key: str) -> Any | None:
    with _REPLAY_CACHE_LOCK:
        item = _REPLAY_CACHE.get(key)
        if item is None:
            return None
        _REPLAY_CACHE.move_to_end(key)
        return item


def _cache_put(key: str, value: Any) -> None:
    with _REPLAY_CACHE_LOCK:
        _REPLAY_CACHE[key] = value
        _REPLAY_CACHE.move_to_end(key)
        while len(_REPLAY_CACHE) > _REPLAY_CACHE_MAX:
            _REPLAY_CACHE.popitem(last=False)


def capture_context_events(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    plan_info: Mapping[str, Any],
    provenance: str = "recorded_pass_replay",
    rules: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any], str | None, int | None]:
    wanted_events = dict(plan_info.get("wanted_events") or {})
    if not wanted_events:
        return {}, {
            "mode": "none", "provenance": provenance, "reason": "no_computed_hidden_points_at_cursor",
            "events_requested": 0, "events_captured": 0, "events_executed": 0,
            "later_ops_executed": False, "stops_at_latest_needed_recorded_boundary": True,
            "labels": {
                "bounded": "no recorded hidden-vector boundary is needed or available at this paused cursor; nothing is executed ahead",
            },
        }, None, None
    rules_list = list(rules or [])
    forecast = provenance == "intervention_forecast" and bool(rules_list)
    rules_sig = _canonical([{"id": r.get("id"), "target": r.get("target"), "delta": r.get("delta_hidden")} for r in rules_list]) if forecast else ""
    cache_key = _replay_cache_key(control_id, rec, session, model, wanted_events, provenance, rules_sig)
    if not forecast:
        cached = _cache_get(cache_key)
        if cached is not None:
            captured, info = cached
            return dict(captured), copy.deepcopy(info), info.get("checkpoint_id"), info.get("boundary_event")
    cp, boundary, earliest = At._checkpoint_for_replay(history, wanted_events, model, tok, budgets)
    checkpoint_id = str(cp.id)
    if forecast:
        hook = _rule_value_edit(rules_list)
        captured, forecast_info = At._replay_forecast_capture(
            cp=cp, model=model, tok=tok, history=history,
            wanted_events=wanted_events, boundary=boundary, budgets=budgets,
            knobs_override=None, extra_ivs=[], key_vis=None,
            value_edit=hook, visibility_override_needed=False,
        )
        info = {
            **forecast_info,
            "events_requested": len(wanted_events),
            "events_captured": len(captured),
            "checkpoint_id": checkpoint_id,
            "geometry_rules": [str(r.get("id") or "") for r in rules_list],
        }
        return captured, info, checkpoint_id, int(boundary)
    captured, replay = At._replay_parent_capture(
        cp=cp, model=model, tok=tok, history=history,
        wanted_events=wanted_events, boundary=boundary, budgets=budgets,
    )
    info = {
        **replay,
        "events_requested": len(wanted_events),
        "events_captured": len(captured),
        "checkpoint_id": checkpoint_id,
        "cached_replay_reused": False,
        "labels": {
            "bounded": "recorded-pass replay starts from the nearest compatible checkpoint snapshot and stops exactly at the latest already-recorded event needed for the displayed hidden vectors; later operations are never executed",
        },
    }
    _cache_put(cache_key, (dict(captured), copy.deepcopy(info)))
    return captured, info, checkpoint_id, int(boundary)


def vectors_from_capture(
    plan_info: Mapping[str, Any],
    captured: Mapping[int, torch.Tensor],
    *,
    model: Any,
) -> dict[str, dict[str, Any]]:
    d = int(getattr(model, "d", 0))
    out: dict[str, dict[str, Any]] = {}
    for p in plan_info.get("points") or []:
        if not p.get("computed"):
            continue
        idx = p.get("event_index")
        if idx is None or int(idx) not in captured:
            continue
        em = p.get("event_meta") or {}
        tensor = captured[int(idx)]
        uids = list(em.get("token_uids") or [])
        row = int(em.get("row_by_uid", {}).get(int(p["token_uid"]), p.get("event_row", -1)))
        if tensor.ndim != 3 or int(tensor.shape[0]) != 1 or row < 0 or row >= int(tensor.shape[1]) or int(tensor.shape[2]) != d:
            raise _err(
                "failed", f"captured hidden event {int(idx)} has unexpected shape {list(tensor.shape)}",
                status=500, reason="captured_shape_mismatch", event_index=int(idx),
            )
        if row >= len(uids) or int(uids[row]) != int(p["token_uid"]):
            raise _err(
                "failed", f"captured hidden event {int(idx)} row mapping does not match token uid {p['token_uid']}",
                status=500, reason="captured_row_mismatch", event_index=int(idx),
            )
        vec = tensor[0, row, :].detach().to("cpu", torch.float64).clone()
        out[str(p["point_id"])] = {
            "vec": vec,
            "finite": bool(torch.isfinite(vec).all().item()),
            "dtype": str(em.get("dtype") or str(tensor.dtype).replace("torch.", "")),
            "event_index": int(idx),
            "event_meta": em,
        }
    return out


# --------------------------------------------------------------- vocab sample
def _resolve_vocab_sample(model: Any, tok: Any, spec: Mapping[str, Any]) -> tuple[list[int], dict[str, Any]]:
    V = int(getattr(model, "V", 0) or 0)
    if V <= 0:
        return [], {
            "vocab_size": 0, "start": 0, "end": 0, "sampled": 0, "pinned_count": 0,
            "pinned_ids": [], "returned": 0, "bounded": True,
            "note": "model exposes no vocabulary rows",
        }
    start = int(spec["vocab_start"])
    if start >= V:
        raise _err("invalid_request", f"vocab_start {start} is outside vocabulary [0, {V})", reason="vocab_start_out_of_range", vocab_start=start, vocab_size=V)
    count = int(spec["vocab_count"])
    end = min(V, start + count)
    ids = list(range(start, end))
    sampled = set(ids)
    pinned: list[int] = []
    for raw in spec.get("vocab_ids") or []:
        tid = _validate_vocab_id(model, tok, raw, field="vocab_ids")
        if tid not in sampled and tid not in pinned:
            pinned.append(tid)
    all_ids = ids + pinned
    meta = {
        "vocab_size": int(V), "start": int(start), "end": int(end),
        "sampled": len(ids), "pinned_count": len(pinned), "pinned_ids": pinned,
        "returned": len(all_ids), "bounded": True,
        "note": f"bounded deterministic vocabulary sample ids [{start}, {end}) plus {len(pinned)} explicitly pinned id(s); point-count budget {MAX_VOCAB_COUNT}",
    }
    return all_ids, meta


# --------------------------------------------------------------- projection apply
def _apply_projection_to_records(basis: Mapping[str, Any], records: list[dict[str, Any]]) -> None:
    """Fill coordinates/projection diagnostics on record dicts in place (records need 'vec')."""
    idxs: list[int] = []
    vecs: list[torch.Tensor] = []
    for i, r in enumerate(records):
        v = r.get("vec")
        if v is not None and bool(torch.isfinite(v).all().item()):
            idxs.append(i)
            vecs.append(v.to(torch.float64))
    if not idxs:
        for r in records:
            r["coordinates"] = None
            r["coordinate_exact"] = None
            r["projection_error_norm"] = None
            r["projection_error_relative"] = None
            r["reference_norm"] = None
            r["hidden_norm"] = None
            r["projected_norm"] = None
        return
    X = torch.stack(vecs, 0)
    pr = project_vectors(basis, X)
    coords = pr["coordinates"]
    for k, i in enumerate(idxs):
        r = records[i]
        r["coordinates"] = [float(x) for x in coords[k].tolist()]
        r["coordinate_exact"] = [repr(float(x)) for x in coords[k].tolist()]
        r["projection_error_norm"] = float(pr["projection_error_norm"][k].item())
        rel = float(pr["projection_error_relative"][k].item())
        r["projection_error_relative"] = rel if math.isfinite(rel) else None
        r["reference_norm"] = float(pr["reference_norm"][k].item())
        r["hidden_norm"] = float(pr["hidden_norm"][k].item())
        r["projected_norm"] = float(pr["projected_norm"][k].item())
    for i, r in enumerate(records):
        if i in idxs:
            continue
        r["coordinates"] = None
        r["coordinate_exact"] = None
        r["projection_error_norm"] = None
        r["projection_error_relative"] = None
        r["reference_norm"] = None
        r["hidden_norm"] = None
        r["projected_norm"] = None


def _error_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errs = [float(r["projection_error_norm"]) for r in records if r.get("projection_error_norm") is not None]
    rels = [float(r["projection_error_relative"]) for r in records if r.get("projection_error_relative") is not None]
    refs = [float(r["reference_norm"]) for r in records if r.get("reference_norm") is not None]
    hns = [float(r["hidden_norm"]) for r in records if r.get("hidden_norm") is not None]
    pns = [float(r["projected_norm"]) for r in records if r.get("projected_norm") is not None]
    if not errs:
        return {
            "count": 0, "mean_norm": None, "max_norm": None, "rms_norm": None,
            "mean_relative": None, "max_relative": None, "zero_error_count": 0,
            "reference_norm_mean": None, "hidden_norm_mean": None, "projected_norm_mean": None,
        }
    n = len(errs)
    return {
        "count": int(n),
        "mean_norm": float(sum(errs) / n),
        "max_norm": float(max(errs)),
        "rms_norm": float(math.sqrt(sum(x * x for x in errs) / n)),
        "mean_relative": float(sum(rels) / len(rels)) if rels else None,
        "max_relative": float(max(rels)) if rels else None,
        "zero_error_count": int(sum(1 for x in errs if x == 0.0)),
        "reference_norm_mean": float(sum(refs) / len(refs)) if refs else None,
        "hidden_norm_mean": float(sum(hns) / len(hns)) if hns else None,
        "projected_norm_mean": float(sum(pns) / len(pns)) if pns else None,
    }


def _projection_diagnostics(basis: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stats = _error_stats(records)
    basis_proj = project_vectors(basis, torch.zeros((1, int(basis["d_model"])), dtype=torch.float64))
    return {
        "basis_id": str(basis["basis_id"]),
        "projection": str(basis["kind"]),
        "sample": copy.deepcopy(dict(basis.get("sample") or {})),
        "centering": copy.deepcopy(dict(basis.get("centering") or {})),
        "explained_variance": copy.deepcopy(dict(basis.get("explained_variance") or {})),
        "coordinate_loadings": copy.deepcopy(basis.get("loadings_top") or []),
        "loadings_shape": [3, int(basis["d_model"])],
        "projection_error": {
            **stats,
            "definition": "projection error is ||x - reconstruct(project(x))||_2 in full d_model space computed in float64; relative error divides by ||x - mean|| for centered PCA or ||x|| otherwise (0 if both are zero, null if the reference norm is 0 and error is nonzero)",
            "formula": str(basis_proj["formula"]),
            "reconstruction_formula": (
                "reconstruct = mean + coords @ V" if basis["kind"] == "pca"
                else "reconstruct = coords @ V" if basis["kind"] == "random"
                else "reconstruct keeps only the three named raw dimensions; all other coordinates are zero"
            ),
        },
        "loadings_note": "coordinate loadings show how each projected axis is composed from named raw hidden dimensions; top entries sorted by |loading| then hidden dim",
        "labels": {
            "derived": "projection coordinates, projection error, loadings and explained variance are derived in Python float64 from authoritative hidden vectors",
            "axes": "axes are named mechanically axis_0..axis_2 / hidden dim k; no semantic meaning is assigned",
        },
    }


# --------------------------------------------------------------- lasso summary
def _lasso_summary(lasso_ids: Sequence[str] | None, records: Sequence[Mapping[str, Any]], missing_ids: Sequence[str]) -> dict[str, Any] | None:
    if lasso_ids is None:
        return None
    by_id = {str(r["id"]): r for r in records if r.get("coordinates") is not None}
    missing_set = set(str(x) for x in missing_ids)
    selected: list[Mapping[str, Any]] = []
    unknown: list[str] = []
    missing_sel: list[str] = []
    seen: set[str] = set()
    for pid in lasso_ids:
        s = str(pid)
        if s in seen:
            continue
        seen.add(s)
        if s in by_id:
            selected.append(by_id[s])
        elif s in missing_set:
            missing_sel.append(s)
        else:
            unknown.append(s)
    if not selected:
        return {
            "requested_ids": [str(x) for x in lasso_ids],
            "ids": [], "count": 0, "unknown_ids": unknown, "missing_ids": missing_sel,
            "membership_valid": len(unknown) == 0 and len(missing_sel) == 0,
            "coordinates_bound": True,
            "centroid_projected": None, "centroid_projected_exact": None,
            "centroid_original_norm": None, "original_radius_rms": None,
            "original_diameter": None, "original_diameter_reason": "empty_selection",
            "projected_diameter": None,
            "labels": {"lasso": "lasso selection matched no displayed computed points; selection ids are bound to this view revision"},
        }
    coords = torch.tensor([r["coordinates"] for r in selected], dtype=torch.float64)
    vecs = torch.stack([r["vec"].to(torch.float64) for r in selected], 0)
    centroid_proj = coords.mean(0)
    centroid_orig = vecs.mean(0)
    diff_o = vecs - centroid_orig[None, :]
    radius_rms = float(torch.sqrt(torch.mean(torch.sum(diff_o * diff_o, dim=1))).item())
    if len(selected) <= MAX_PAIRWISE_LASSO:
        od = torch.cdist(vecs, vecs)
        orig_diam = float(od.max().item()) if int(od.numel()) else 0.0
        orig_diam_reason = None
    else:
        orig_diam = None
        orig_diam_reason = f"selection has {len(selected)} points above exact pairwise cap {MAX_PAIRWISE_LASSO}; radius_rms reported instead"
    pd = torch.cdist(coords, coords)
    proj_diam = float(pd.max().item()) if int(pd.numel()) else 0.0
    return {
        "requested_ids": [str(x) for x in lasso_ids],
        "ids": [str(r["id"]) for r in selected],
        "count": len(selected),
        "unknown_ids": unknown,
        "missing_ids": missing_sel,
        "membership_valid": len(unknown) == 0 and len(missing_sel) == 0,
        "coordinates_bound": True,
        "centroid_projected": [float(x) for x in centroid_proj.tolist()],
        "centroid_projected_exact": [repr(float(x)) for x in centroid_proj.tolist()],
        "centroid_original_norm": float(torch.linalg.vector_norm(centroid_orig).item()),
        "original_radius_rms": radius_rms,
        "original_diameter": orig_diam,
        "original_diameter_reason": orig_diam_reason,
        "projected_diameter": proj_diam,
        "coordinate_count": len(coords),
        "labels": {
            "lasso": "lasso membership is resolved in Python against displayed computed point ids bound to this view revision; unknown/missing ids are reported explicitly",
            "distances": "projected centroid/diameter are in the 3D projected coordinates; original centroid norm/radius/diameter are computed in full hidden dimension space (float64) from captured vectors",
        },
    }


# --------------------------------------------------------------- fit sample data
def _collect_fit_vectors(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    spec: Mapping[str, Any],
    scope: Mapping[str, Any],
    plan_info: Mapping[str, Any] | None,
    captured: Mapping[int, torch.Tensor] | None,
    events_info: Mapping[str, Any] | None,
    displayed_records: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Gather finite fit vectors for the requested fit_sample and describe the sample."""
    d = int(model.d)
    kind = str(spec["fit_sample"])
    sample: dict[str, Any] = {
        "requested": kind,
        "d_model": d,
        "excluded_nonfinite": 0,
        "excluded_uncomputed": 0,
        "vocab": None,
        "context": None,
    }
    chunks: list[torch.Tensor] = []
    if kind == "vocab":
        ids, vmeta = _resolve_vocab_sample(model, tok, spec)
        vecs: list[torch.Tensor] = []
        excl = 0
        for tid in ids:
            v = model.E[int(tid)].detach().to("cpu", torch.float64).clone()
            if bool(torch.isfinite(v).all().item()):
                vecs.append(v)
            else:
                excl += 1
        if vecs:
            chunks.append(torch.stack(vecs, 0))
        sample["vocab"] = {**vmeta, "included": len(vecs), "excluded_nonfinite": excl, "source": "model.embed_tokens.weight rows (authoritative model weights)"}
        sample["excluded_nonfinite"] += excl
        sample["used_for_fit"] = True
    elif kind == "context":
        if plan_info is None or captured is None:
            raise _err("invalid_request", "context fit sample requires recorded hidden vectors", reason="empty_fit_sample")
        vec_map = vectors_from_capture(plan_info, captured, model=model)
        vecs = []
        excl = 0
        missing = 0
        for p in plan_info.get("points") or []:
            if p.get("missing"):
                missing += 1
                continue
            rec_v = vec_map.get(str(p["point_id"]))
            if rec_v is None:
                missing += 1
                continue
            if not rec_v["finite"]:
                excl += 1
                continue
            vecs.append(rec_v["vec"])
        if vecs:
            chunks.append(torch.stack(vecs, 0))
        sample["context"] = {
            "included": len(vecs), "planned": len(plan_info.get("points") or []), "missing": missing,
            "excluded_nonfinite": excl,
            "token_window": {k: plan_info["window"].get(k) for k in ("token_start", "token_end", "token_count", "token_total")},
            "slots": [{"slot": int(s["slot"]), "slot_id": s["slot_id"], "source_layer": s["source_layer"], "occurrence": s["occurrence"]} for s in _context_sources(plan_info["plan"])],
            "provenance": "recorded_pass_replay",
            "replay": copy.deepcopy(dict(events_info or {})) if events_info else None,
            "events_used": sorted(int(x) for x in events_info.get("events_used", [])) if isinstance(events_info, Mapping) and isinstance(events_info.get("events_used"), (list, tuple)) else None,
        }
        sample["excluded_nonfinite"] += excl
        sample["excluded_uncomputed"] += missing
        sample["used_for_fit"] = True
    elif kind == "displayed":
        if displayed_records is not None:
            for r in displayed_records:
                if r.get("vec") is None:
                    continue
                if bool(torch.isfinite(r["vec"]).all().item()):
                    chunks.append(r["vec"].to(torch.float64).reshape(1, -1))
                else:
                    sample["excluded_nonfinite"] += 1
            n_vocab = sum(1 for r in displayed_records if r.get("kind") == "vocab" and r.get("vec") is not None and bool(torch.isfinite(r["vec"]).all().item()))
            n_ctx = sum(1 for r in displayed_records if r.get("kind") != "vocab" and r.get("vec") is not None and bool(torch.isfinite(r["vec"]).all().item()))
            sample["vocab"] = {"included": n_vocab, "source": "displayed vocabulary sample rows"}
            sample["context"] = {"included": n_ctx, "source": "displayed recorded hidden points (embed + per-slot resid_post)"}
            sample["used_for_fit"] = True
        else:
            # Fallback for basis-only fit endpoint: use requested display spec sample.
            if bool(spec["include_vocab"]):
                ids, vmeta = _resolve_vocab_sample(model, tok, spec)
                vecs = []
                excl_v = 0
                for tid in ids:
                    v = model.E[int(tid)].detach().to("cpu", torch.float64).clone()
                    if bool(torch.isfinite(v).all().item()):
                        vecs.append(v)
                    else:
                        excl_v += 1
                if vecs:
                    chunks.append(torch.stack(vecs, 0))
                sample["vocab"] = {**vmeta, "included": len(vecs), "excluded_nonfinite": excl_v, "source": "model.embed_tokens.weight rows (authoritative model weights)"}
                sample["excluded_nonfinite"] += excl_v
            if bool(spec["include_context"]):
                if plan_info is None or captured is None:
                    raise _err("invalid_request", "displayed fit sample requires recorded hidden vectors", reason="empty_fit_sample")
                vec_map = vectors_from_capture(plan_info, captured, model=model)
                vecs = []
                excl_c = 0
                missing = 0
                for p in plan_info.get("points") or []:
                    if p.get("missing"):
                        missing += 1
                        continue
                    rv = vec_map.get(str(p["point_id"]))
                    if rv is None:
                        missing += 1
                        continue
                    if not rv["finite"]:
                        excl_c += 1
                        continue
                    vecs.append(rv["vec"])
                if vecs:
                    chunks.append(torch.stack(vecs, 0))
                sample["context"] = {
                    "included": len(vecs), "planned": len(plan_info.get("points") or []), "missing": missing,
                    "excluded_nonfinite": excl_c,
                    "token_window": {k: plan_info["window"].get(k) for k in ("token_start", "token_end", "token_count", "token_total")},
                    "provenance": "recorded_pass_replay",
                    "replay": copy.deepcopy(dict(events_info or {})) if events_info else None,
                }
                sample["excluded_nonfinite"] += excl_c
                sample["excluded_uncomputed"] += missing
            sample["used_for_fit"] = True
    else:
        raise _err("invalid_request", f"unknown fit_sample {kind!r}", reason="invalid_fit_sample")
    if not chunks:
        raise _err(
            "invalid_request",
            f"fit sample {kind!r} contains no finite vectors at the paused cursor; pause after an embed/resid_post boundary or include vocabulary rows",
            status=400, reason="empty_fit_sample", fit_sample=kind, sample=sample,
        )
    X = torch.cat(chunks, 0)
    sample["total_included"] = int(X.shape[0])
    sample["values_kind"] = "finite_hidden_vectors_float64_from_authoritative_values"
    return X, sample


def _fit_binding(rec: Any, session: Any, model: Any, scope: Mapping[str, Any], *, frozen: bool) -> dict[str, Any]:
    return {
        "control_id": str(getattr(rec, "id", "")),
        "revision": int(getattr(rec, "revision", 0)),
        "cursor": str(getattr(rec, "cursor", "")),
        "session_revision": int(getattr(session, "revision", 0)),
        "compute_revision": int(getattr(rec, "compute_revision", 0)),
        "run_id": getattr(rec, "run_id", None),
        "branch": int(getattr(rec, "branch", 0) or 0),
        "model_version": int(getattr(model, "version", 0)),
        "scope": copy.deepcopy(dict(scope)),
        "frozen_at_fit": bool(frozen),
    }


def _stored_basis_valid(rec: Any) -> dict[str, Any] | None:
    stored = getattr(rec, "geometry_basis", None)
    if not isinstance(stored, dict) or not isinstance(stored.get("internal"), dict):
        return None
    return stored


def _basis_from_public_payload(rec: Any, basis_id: str) -> dict[str, Any]:
    stored = _stored_basis_valid(rec)
    if stored is None:  # backwards compat: maybe stored directly as internal
        raw = getattr(rec, "geometry_basis", None)
        if isinstance(raw, dict) and "kind" in raw and "internal" not in raw:
            stored = {"internal": raw, "public": public_basis(raw, frozen=True), "fit_binding": {}}
        else:
            raise _err("stale", f"basis {basis_id!r} is not the frozen basis on this control", status=409, reason="stale_basis", requested_basis_id=basis_id, frozen_basis_id=None)
    pub = stored.get("public") or {}
    if str(pub.get("basis_id")) != str(basis_id):
        raise _err(
            "stale", f"basis {basis_id!r} does not match the frozen basis {pub.get('basis_id')!r}",
            status=409, reason="stale_basis", requested_basis_id=basis_id, frozen_basis_id=pub.get("basis_id"),
        )
    return stored


# --------------------------------------------------------------- public fit builder
def build_geometry_basis(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    raw_req: Mapping[str, Any],
) -> dict[str, Any]:
    spec = _normalize_spec(raw_req)
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope)
    if not plan:
        raise _err("failed", "authoritative graph plan is empty", status=500, reason="empty_graph_plan")
    ctx = list(getattr(session, "ctx", []) or [])
    if not ctx:
        raise _err("invalid_request", "context is empty; apply a prompt before fitting a geometry basis", reason="empty_context")
    d = int(model.d)
    raw_dims = _resolve_raw_dims(d, spec["raw_dims"]) if spec["projection"] == "raw" else None
    space = _current_space(model, tok)
    need_context = False
    if spec["projection"] != "raw" and spec["fit_sample"] == "context":
        need_context = True
    if spec["projection"] != "raw" and spec["fit_sample"] == "displayed" and bool(spec["include_context"]):
        need_context = True
    plan_info = None
    captured = None
    events_info = None
    replay_info: dict[str, Any] | None = None
    if need_context:
        window = _resolve_token_window(len(ctx), len(plan), spec["token_start"], spec["token_count"])
        plan_info = plan_context_capture(
            session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, window=window,
        )
        captured, replay_info, _cp, _boundary = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=plan_info, provenance="recorded_pass_replay", rules=None,
        )
        events_info = {
            "events_used": sorted(int(k) for k in (plan_info.get("events") or {}).keys()),
            "wanted": sorted(int(v["event_index"]) for v in (plan_info.get("events") or {}).values()),
            "replay": replay_info,
        }
    if spec["projection"] == "raw":
        sample = {
            "requested": spec["fit_sample"],
            "used_for_fit": False,
            "d_model": d,
            "total_included": 0,
            "excluded_nonfinite": 0,
            "excluded_uncomputed": 0,
            "vocab": None,
            "context": None,
            "description": "raw named hidden dimensions require no fitted sample; no model replay is needed for a raw basis",
        }
        basis = fit_projection_basis(
            "raw", raw_dims=raw_dims, seed=spec["seed"], space=space, sample=sample, d_model=d,
        )
        replay_block = {
            "mode": "none", "provenance": "recorded_pass_replay",
            "reason": "raw_named_dimensions_require_no_fit_sample", "events_executed": 0,
            "later_ops_executed": False, "stops_at_latest_needed_recorded_boundary": True,
        }
        fit_prov = "raw_named_hidden_dimensions_no_replay"
    else:
        X, sample = _collect_fit_vectors(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, spec=spec, scope=scope, plan_info=plan_info, captured=captured,
            events_info=events_info, displayed_records=None,
        )
        basis = fit_projection_basis(
            spec["projection"], X, raw_dims=None, seed=spec["seed"], space=space, sample=sample, d_model=d,
        )
        description = {
            "vocab": f"Centered PCA fitted on {sample['total_included']} finite vocabulary embedding row(s)" if spec["projection"] == "pca"
                     else f"Seeded random projection (seed {spec['seed']}) fitted with a seeded orthonormal basis; the fit sample is recorded for diagnostics only"
                     if spec["projection"] == "random" else "",
            "context": f"Centered PCA fitted on {sample['total_included']} finite recorded hidden vector(s) from bounded recorded-pass replay" if spec["projection"] == "pca"
                       else f"Seeded random projection (seed {spec['seed']}) fitted with a seeded orthonormal basis; the recorded hidden sample is recorded for diagnostics only",
            "displayed": f"Centered PCA fitted on {sample['total_included']} finite displayed vector(s) ({(sample.get('vocab') or {}).get('included', 0)} vocab row(s), {(sample.get('context') or {}).get('included', 0)} recorded hidden vector(s))" if spec["projection"] == "pca"
                         else f"Seeded random projection (seed {spec['seed']}) fitted with a seeded orthonormal basis; the displayed sample is recorded for diagnostics only",
        }[spec["fit_sample"]]
        sample["description"] = description
        basis["sample"] = sample
        basis["fitted_sample_description"] = description
        replay_block = copy.deepcopy(replay_info or {
            "mode": "none", "provenance": "recorded_pass_replay", "reason": "vocab_sample_no_replay_needed",
            "events_executed": 0, "later_ops_executed": False, "stops_at_latest_needed_recorded_boundary": True,
        })
        fit_prov = "recorded_pass_replay_baseline_sample" if (sample.get("context") or {}).get("included", 0) else "model_embedding_table_weights"
    basis["sample"].setdefault("description", "explicit raw named hidden dimensions; no fitted sample")
    basis["sample"]["fit_binding_provenance"] = fit_prov
    fit_binding = _fit_binding(rec, session, model, scope, frozen=True)
    compat = _public_compatibility(space, space)
    pub = public_basis(basis, frozen=True, auto_fitted=False, fit_binding=fit_binding, compatibility=compat)
    pub["fit_provenance"] = fit_prov
    rec.geometry_basis = {
        "internal": basis,
        "public": copy.deepcopy(pub),
        "space": copy.deepcopy(space),
        "fit_binding": copy.deepcopy(fit_binding),
        "stored_at": time.time(),
        "stored_at_revision": int(rec.revision),
        "stored_at_cursor": rec.cursor,
    }
    binding = Vo._binding(rec, session, history, "geometry_basis_frozen")
    binding["scope"] = copy.deepcopy(scope)
    return {
        "schema": GEOMETRY3D_SCHEMA,
        "version": GEOMETRY3D_VERSION,
        "ok": True,
        "action": "fit",
        "frozen": True,
        **binding,
        "spec": {**spec, "raw_dims_resolved": raw_dims},
        "basis": copy.deepcopy(pub),
        "basis_id": str(basis["basis_id"]),
        "compatibility": copy.deepcopy(compat),
        "replay": copy.deepcopy(replay_block),
        "bounded_replay": True,
        "read_only_model_state": True,
        "parent_untouched": True,
        "labels": {
            "fit": "basis fitting is an explicit action; it computes a projection basis in Python from the stated sample and stores it frozen on the control record. It does not mutate the model, session, cache, interventions or RNG and never advances the control.",
            "freeze": "the frozen basis is reused by later geometry views (before/after) until explicitly reset; basis ids are exact floats-derived hashes",
            "comparable": "coordinates are only comparable inside one aligned model/tokenizer hidden space; an incompatible space is reported and never shared",
        },
    }


# --------------------------------------------------------------- main geometry view
def build_geometry3d(
    *,
    control_id: str,
    rec: Any,
    history: Any,
    session: Any,
    model: Any,
    tok: Any,
    budgets: Sl.SliceBudgets,
    raw_req: Mapping[str, Any],
) -> dict[str, Any]:
    spec = _normalize_spec(raw_req)
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope)
    if not plan:
        raise _err("failed", "authoritative graph plan is empty", status=500, reason="empty_graph_plan")
    ctx = list(getattr(session, "ctx", []) or [])
    if not ctx:
        raise _err("invalid_request", "context is empty; apply a prompt before inspecting geometry", reason="empty_context")
    T = len(ctx)
    d = int(model.d)
    projection_req = spec["projection"]
    raw_dims_req = _resolve_raw_dims(d, spec["raw_dims"]) if projection_req == "raw" else None
    if raw_dims_req is None and spec["raw_dims"] is not None:
        # Validate supplied raw dims even when another projection is selected, so a bad request is rejected consistently.
        _resolve_raw_dims(d, spec["raw_dims"])
    current_space = _current_space(model, tok)
    window = _resolve_token_window(T, len(plan), spec["token_start"], spec["token_count"])

    # ---- stored frozen basis or explicit auto fit
    req_basis_id = spec["basis_id"]
    stored_basis: dict[str, Any] | None = None
    if req_basis_id:
        stored_basis = _basis_from_public_payload(rec, req_basis_id)
    basis: dict[str, Any] | None = None
    basis_frozen = False
    basis_public_fit: dict[str, Any] | None = None
    compatibility: dict[str, Any] | None = None
    if stored_basis is not None:
        basis = stored_basis["internal"]
        basis_frozen = True
        space = stored_basis.get("space") or basis.get("space") or {}
        compatibility = _public_compatibility(space, current_space)
        fit_binding = copy.deepcopy(stored_basis.get("fit_binding") or {})
        public_stored = copy.deepcopy(stored_basis.get("public") or public_basis(basis, frozen=True, fit_binding=fit_binding))
        public_stored["compatible"] = bool(compatibility["compatible"])
        public_stored["compatibility"] = copy.deepcopy(compatibility)
        public_stored["frozen"] = True
        public_stored["auto_fitted"] = False
        basis_public_fit = public_stored

    need_hidden = bool(spec["include_context"]) or (basis is None and spec["fit_sample"] != "vocab" and projection_req != "raw")
    plan_info: dict[str, Any] | None = None
    captured_parent: dict[int, torch.Tensor] = {}
    parent_vectors: dict[str, dict[str, Any]] = {}
    parent_replay_info: dict[str, Any] = {
        "mode": "none", "provenance": "recorded_pass_replay", "reason": "context_points_not_requested",
        "events_executed": 0, "later_ops_executed": False, "stops_at_latest_needed_recorded_boundary": True,
    }
    capture_boundary: int | None = None
    checkpoint_id: str | None = None
    if need_hidden:
        plan_info = plan_context_capture(
            session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, window=window,
        )
        captured_parent, parent_replay_info, checkpoint_id, capture_boundary = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=plan_info, provenance="recorded_pass_replay", rules=None,
        )
        parent_vectors = vectors_from_capture(plan_info, captured_parent, model=model)

    # ---- workspace state / forecast
    ws = getattr(rec, "geometry_workspace", None)
    ws_summary = ws.summary() if ws is not None else GeometryWorkspaceIsolated.inactive_summary(
        control_id=control_id, session=session, model=model,
    )
    active_rules = list(ws.rules()) if ws is not None else []
    edit_child_active = bool(active_rules)
    forecast_active = False
    forecast_vectors: dict[str, dict[str, Any]] = {}
    forecast_replay_info: dict[str, Any] | None = None
    provenance = "recorded_pass_replay"
    warnings: list[str] = []
    if edit_child_active and plan_info is not None and plan_info.get("wanted_events"):
        forecast_active = True
        provenance = "intervention_forecast"
        captured_fc, forecast_replay_info, _cp_fc, _bnd_fc = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=plan_info, provenance="intervention_forecast", rules=active_rules,
        )
        forecast_vectors = vectors_from_capture(plan_info, captured_fc, model=model)
    elif edit_child_active:
        warnings.append(
            "Isolated inverse-projection workspace edits are active, but no recorded hidden-vector boundary is available at this cursor for a forecast; displayed values remain the recorded baseline."
        )
    display_vectors = forecast_vectors if forecast_active else parent_vectors

    # ---- fit an ephemeral basis if none was frozen/requested
    ephemeral = False
    if basis is None:
        ephemeral = True
        if projection_req == "raw":
            sample = {
                "requested": spec["fit_sample"], "used_for_fit": False, "d_model": d, "total_included": 0,
                "excluded_nonfinite": 0, "excluded_uncomputed": 0, "vocab": None, "context": None,
                "description": "raw named hidden dimensions require no fitted sample; this basis is ephemeral (not frozen)",
            }
            basis = fit_projection_basis("raw", raw_dims=raw_dims_req, seed=spec["seed"], space=current_space, sample=sample, d_model=d)
            fit_prov = "raw_named_hidden_dimensions"
        else:
            fit_spec = dict(spec)
            fit_spec["fit_sample"] = "displayed" if spec["fit_sample"] == "displayed" else spec["fit_sample"]
            # For auto fit, collect from the displayed records already computed below; build temp records now.
            temp_records: list[dict[str, Any]] = []
            if bool(spec["include_vocab"]):
                vids, _vm = _resolve_vocab_sample(model, tok, spec)
                for tid in vids:
                    temp_records.append({"kind": "vocab", "id": f"vocab:tok{int(tid)}", "vec": model.E[int(tid)].detach().to("cpu", torch.float64).clone()})
            if bool(spec["include_context"]) and plan_info is not None:
                for p in plan_info.get("points") or []:
                    rv = display_vectors.get(str(p["point_id"])) if not p.get("missing") else None
                    if rv is not None:
                        temp_records.append({"kind": p["kind"], "id": str(p["point_id"]), "vec": rv["vec"]})
            if str(spec["fit_sample"]) in ("displayed", "vocab", "context"):
                if spec["fit_sample"] == "vocab":
                    temp_records = [r for r in temp_records if r["kind"] == "vocab"]
                elif spec["fit_sample"] == "context":
                    temp_records = [r for r in temp_records if r["kind"] != "vocab"]
            X_fit, sample = _collect_fit_vectors(
                control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
                budgets=budgets, spec=fit_spec, scope=scope, plan_info=None, captured=None,
                events_info=None, displayed_records=temp_records,
            )
            sample["used_for_fit"] = True
            sample["ephemeral_auto_fit"] = True
            sample["values_provenance"] = provenance if spec["fit_sample"] == "displayed" else ("recorded_pass_replay" if spec["fit_sample"] == "context" else "model_embedding_table_weights")
            desc = (
                f"Ephemeral centered PCA auto-fitted for this view on {sample['total_included']} finite vector(s) ({spec['fit_sample']}); click Fit & freeze basis to reuse it across before/after views"
                if projection_req == "pca"
                else f"Ephemeral seeded random projection (seed {spec['seed']}) for this view; click Fit & freeze basis to reuse it across before/after views"
            )
            sample["description"] = desc
            sample["fit_sample"] = spec["fit_sample"]
            basis = fit_projection_basis(projection_req, X_fit, raw_dims=None, seed=spec["seed"], space=current_space, sample=sample, d_model=d)
            basis["sample"] = sample
            fit_prov = "recorded_pass_replay" if spec["fit_sample"] == "context" else ("model_embedding_table_weights" if spec["fit_sample"] == "vocab" else provenance)
        fit_binding = _fit_binding(rec, session, model, scope, frozen=False)
        compatibility = _public_compatibility(current_space, current_space)
        pub = public_basis(basis, frozen=False, auto_fitted=True, fit_binding=fit_binding, compatibility=compatibility)
        pub["fit_provenance"] = fit_prov
        basis_public_fit = pub
    basis_public = copy.deepcopy(basis_public_fit or public_basis(basis, frozen=basis_frozen, auto_fitted=ephemeral, compatibility=compatibility))
    if compatibility is None:
        compatibility = basis_public.get("compatibility") or _public_compatibility(current_space, current_space)
    compatible = bool(compatibility.get("compatible", True))

    coverage = {
        "windowed": bool(window["windowed"]),
        "complete": bool(window["complete"]),
        "automatic": bool(window["automatic"]),
        "explicit": bool(window["explicit"]),
        "reason": window["reason"],
        "token_start": int(window["token_start"]),
        "token_end": int(window["token_end"]),
        "token_count": int(window["token_count"]),
        "token_total": int(window["token_total"]),
        "sources_per_token": int(window["sources_per_token"]),
        "full_points": int(window["full_points"]),
        "window_points": int(window["window_points"]),
        "max_cells": int(MAX_CONTEXT_CELLS),
        "recorded_through_event": int(history.next_index) - 1,
        "event_total": int(history.next_index),
        "event_floor": int(history.event_floor),
        "vocab": None,
        "context": None,
        "computed_points": 0,
        "missing_points": 0,
        "no_execution_beyond_paused_boundary": True,
        "labels": {
            "coverage": "context hidden points are computed only from events already recorded through the paused cursor and replayed from the nearest checkpoint; future slots/operations and tokens not in a recorded pass are explicit missing points",
            "window": "the full token grid is displayed when it fits the hard context-point budget; otherwise an explicit token window or automatic tail window is used and totals stay visible",
        },
    }

    # ---- incompatible frozen basis: never return shared coordinates across unaligned spaces
    missing_points: list[dict[str, Any]] = []
    if not compatible:
        if plan_info is not None:
            for p in plan_info.get("points") or []:
                if p.get("missing"):
                    missing_points.append({
                        "id": p["point_id"], "kind": p["kind"], "source": p["source_key"],
                        "token_id": p["token_id"], "text": p["token_text"], "piece": p["token_piece"],
                        "token_index": p["token_index"], "token_uid": p["token_uid"],
                        "slot": p["slot"], "slot_id": p["slot_id"], "source_layer": p["source_layer"], "occurrence": p["occurrence"],
                        "computed": False, "missing": True, "missing_reason": p["missing_reason"],
                    })
        coverage["missing_points"] = len(missing_points)
        warnings.append(
            "Frozen basis is incompatible with the current model/tokenizer space (" + ", ".join(compatibility.get("reasons") or []) + "); no coordinates are returned and no cross-space comparison is allowed. Reset the basis or fit a new one in the current space."
        )
        binding = Vo._binding(rec, session, history, "geometry_incompatible_basis")
        binding["scope"] = copy.deepcopy(scope)
        binding["provenance"] = "incompatible_space_no_coordinates"
        replay_block = {
            "provenance": provenance, "bounded_to_latest_needed_recorded_boundary": True,
            "latest_needed_event_index": capture_boundary, "capture_is_intervention_forecast": bool(forecast_active),
            "parent_recorded_replay": copy.deepcopy(parent_replay_info),
            "forecast_replay": copy.deepcopy(forecast_replay_info) if forecast_active else None,
            "no_later_ops_executed": True, "after_boundary_ops_executed": 0,
            "checkpoint_id": checkpoint_id,
            "labels": {"bounded": "bounded replay stops at the latest already-recorded event needed; later operations are never executed"},
        }
        return {
            "schema": GEOMETRY3D_SCHEMA, "version": GEOMETRY3D_VERSION, "ok": True, **binding,
            "provenance": provenance, "compatible": False, "compatibility": copy.deepcopy(compatibility),
            "comparison_allowed": False, "incompatible_reasons": list(compatibility.get("reasons") or []),
            "spec": {**spec, "raw_dims_resolved": raw_dims_req, "token_window": copy.deepcopy(window)},
            "architecture": {"d_model": d, "vocab_size": int(getattr(model, "V", 0) or 0), "slot_count": len(plan), "slot_plan": copy.deepcopy(plan)},
            "basis": copy.deepcopy(basis_public),
            "basis_id": str(basis["basis_id"]), "basis_frozen": bool(basis_frozen), "basis_ephemeral": bool(ephemeral),
            "coverage": copy.deepcopy(coverage), "points": [], "missing_points": missing_points,
            "trajectories": [], "lasso": None, "projection_diagnostics": None,
            "stats": {"points": 0, "vocab_points": 0, "context_points": 0, "missing_context_points": len(missing_points)},
            "replay": replay_block, "recorded_replay": copy.deepcopy(parent_replay_info),
            "forecast_replay": copy.deepcopy(forecast_replay_info) if forecast_active else None,
            "intervention_forecast": None, "recorded_baseline": None,
            "edit_state": {**copy.deepcopy(ws_summary), "forecast_active": False, "forecast_provenance": "incompatible_space_no_coordinates", "forecast_separate_from_recorded": True},
            "warnings": warnings,
            "labels": {
                "incompatible": "coordinates from unaligned model/tokenizer spaces are never comparable as shared; this response emits no points or coordinates",
                "reset": "explicitly Reset basis or Fit & freeze a new basis to inspect the current space",
            },
        }

    # ---- build vocab + context records
    records: list[dict[str, Any]] = []
    vocab_meta: dict[str, Any] = None  # type: ignore
    if bool(spec["include_vocab"]):
        vids, vocab_meta = _resolve_vocab_sample(model, tok, spec)
        for tid in vids:
            vec = model.E[int(tid)].detach().to("cpu", torch.float64).clone()
            fin = bool(torch.isfinite(vec).all().item())
            info = _tok_info(tok, tid)
            rec_pt = {
                "id": f"vocab:tok{int(tid)}",
                "kind": "vocab",
                "source": "vocab",
                "token_id": int(tid),
                "token_text": _tok_text(tok, tid),
                "token_piece": _tok_piece(tok, tid),
                "token_uid": None,
                "token_index": None,
                "slot": -1,
                "slot_id": "embedding_table",
                "source_layer": None,
                "occurrence": None,
                "computed": True,
                "missing": False,
                "missing_reason": None,
                "nonfinite": not fin,
                "provenance": "model_weight_embedding_row",
                "derived": True,
                "vec": vec if fin else None,
                "hidden_vector": {
                    "kind": "embedding_row",
                    "token_id": int(tid),
                    "source": "model.embed_tokens.weight",
                    "row_index": int(tid),
                    "address": f"embedding_table:row:{int(tid)}",
                    "shape": [int(d)],
                    "axes": ["hidden"],
                    "dtype": "float32" if str(getattr(model.E, "dtype", "")).endswith("float32") else str(getattr(model.E, "dtype", "")).replace("torch.", ""),
                    "address_link": {"tab": "embeddings", "token_id": int(tid), "note": "model embedding table row; inspect exact values in Embeddings or weights view"},
                },
            }
            if not fin:
                rec_pt["missing_reason"] = "nonfinite_hidden_vector"
            records.append(rec_pt)
    else:
        vocab_meta = {"vocab_size": int(getattr(model, "V", 0) or 0), "returned": 0, "bounded": True, "note": "vocabulary cloud excluded by request"}

    missing_by_id: dict[str, dict[str, Any]] = {}
    if bool(spec["include_context"]) and plan_info is not None:
        for p in plan_info.get("points") or []:
            pid = str(p["point_id"])
            if p.get("missing"):
                mp = {
                    "id": pid, "kind": p["kind"], "source": p["source_key"],
                    "token_id": p["token_id"], "text": p["token_text"], "piece": p["token_piece"],
                    "token_index": p["token_index"], "token_uid": p["token_uid"],
                    "slot": p["slot"], "slot_id": p["slot_id"], "source_layer": p["source_layer"], "occurrence": p["occurrence"],
                    "computed": False, "missing": True, "missing_reason": p["missing_reason"],
                    "provenance": provenance,
                }
                missing_by_id[pid] = mp
                continue
            rv = display_vectors.get(pid)
            if rv is None:
                # event was planned but not captured (should not happen); explicit missing rather than invented zero
                mp = {
                    "id": pid, "kind": p["kind"], "source": p["source_key"],
                    "token_id": p["token_id"], "text": p["token_text"], "piece": p["token_piece"],
                    "token_index": p["token_index"], "token_uid": p["token_uid"],
                    "slot": p["slot"], "slot_id": p["slot_id"], "source_layer": p["source_layer"], "occurrence": p["occurrence"],
                    "computed": False, "missing": True, "missing_reason": "capture_not_available",
                    "provenance": provenance,
                }
                missing_by_id[pid] = mp
                continue
            em = dict(p.get("event_meta") or {})
            uids = [int(u) for u in (em.get("token_uids") or [])]
            row = int(em.get("row_by_uid", {}).get(int(p["token_uid"]), p.get("event_row", -1)))
            provenance_pt = "intervention_forecast" if forecast_active else "recorded_pass_replay"
            rec_pt = {
                "id": pid,
                "kind": p["kind"],
                "source": p["source_key"],
                "token_id": int(p["token_id"]),
                "token_text": p["token_text"],
                "token_piece": p["token_piece"],
                "token_uid": int(p["token_uid"]),
                "token_index": int(p["token_index"]),
                "slot": int(p["slot"]),
                "slot_id": str(p["slot_id"]),
                "source_layer": int(p["source_layer"]),
                "occurrence": int(p["occurrence"]),
                "computed": True,
                "missing": False,
                "missing_reason": None,
                "nonfinite": not rv["finite"],
                "provenance": provenance_pt,
                "derived": True,
                "vec": rv["vec"] if rv["finite"] else None,
                "hidden_vector": {
                    "kind": "event_tensor",
                    "event_index": int(p["event_index"]),
                    "operation": str(em.get("operation") or p["kind"]),
                    "slot": int(em.get("slot", p["slot"])),
                    "phase": em.get("phase"),
                    "stage": em.get("stage"),
                    "address": em.get("address"),
                    "fingerprint": em.get("fingerprint"),
                    "dtype": em.get("dtype"),
                    "axes": list(em.get("axes") or []),
                    "shape": list(em.get("shape") or []),
                    "token_uids": uids,
                    "token_uid": int(p["token_uid"]),
                    "token_row_index": row,
                    "shape_row_hint": {"batch": 0, "token": row},
                    "selection_hint": {
                        "axes": [
                            {"axis": "batch", "index": 0},
                            {"axis": "token", "index": row},
                            {"axis": "hidden", "start": 0, "stop": int(d), "stride": 1},
                        ],
                    },
                    "capture_provenance": provenance_pt,
                    "link": {
                        "kind": "tensor_slice",
                        "api": "/api/control/tensor/slice",
                        "event_index": int(p["event_index"]),
                        "operation": str(em.get("operation") or p["kind"]),
                        "address": em.get("address"),
                        "fingerprint": em.get("fingerprint"),
                        "note": "exact unrounded hidden vector is available via the paged tensor slice API / Debug tensor inspector at this recorded event boundary",
                    },
                },
            }
            if not rv["finite"]:
                rec_pt["missing_reason"] = "nonfinite_hidden_vector"
            records.append(rec_pt)

    # ---- project displayed records
    _apply_projection_to_records(basis, records)

    # ---- forecast baseline projection and separation
    baseline_records: list[dict[str, Any]] = []
    baseline_by_id: dict[str, dict[str, Any]] = {}
    if forecast_active:
        for p in plan_info.get("points") or []:
            pid = str(p["point_id"])
            if p.get("missing"):
                continue
            pr = parent_vectors.get(pid)
            if pr is None or not pr["finite"]:
                continue
            em = dict(p.get("event_meta") or {})
            uids = [int(u) for u in (em.get("token_uids") or [])]
            row = int(em.get("row_by_uid", {}).get(int(p["token_uid"]), p.get("event_row", -1)))
            baseline_records.append({
                "id": pid, "kind": p["kind"], "source": p["source_key"], "vec": pr["vec"].detach().to("cpu", torch.float64).clone(),
                "provenance": "recorded_pass_replay",
                "token_id": p["token_id"], "token_text": p["token_text"], "token_piece": p["token_piece"],
                "token_uid": p["token_uid"], "token_index": p["token_index"],
                "slot": p["slot"], "slot_id": p["slot_id"], "source_layer": p["source_layer"], "occurrence": p["occurrence"],
                "_event_meta": em, "_row": row, "_uids": uids,
            })
        _apply_projection_to_records(basis, baseline_records)
        for br in baseline_records:
            em = br.pop("_event_meta", {}) or {}
            row = int(br.pop("_row", -1))
            uids = list(br.pop("_uids", []) or [])
            baseline_by_id[str(br["id"])] = {
                "id": str(br["id"]),
                "provenance": "recorded_pass_replay",
                "coordinates": copy.deepcopy(br.get("coordinates")),
                "coordinate_exact": copy.deepcopy(br.get("coordinate_exact")),
                "projection_error_norm": br.get("projection_error_norm"),
                "projection_error_relative": br.get("projection_error_relative"),
                "hidden_norm": br.get("hidden_norm"),
                "projected_norm": br.get("projected_norm"),
                "hidden_vector": {
                    "kind": "event_tensor", "event_index": int(em.get("event_index", -1)),
                    "operation": str(em.get("operation") or ""), "slot": int(em.get("slot", -1)),
                    "address": em.get("address"), "fingerprint": em.get("fingerprint"),
                    "token_uids": uids, "token_row_index": row,
                },
            }
    # attach recorded baseline per displayed context point + delta
    for r in records:
        if forecast_active and r.get("kind") != "vocab":
            br = baseline_by_id.get(str(r["id"]))
            if br is not None and r.get("coordinates") is not None and br.get("coordinates") is not None:
                dc = [float(r["coordinates"][i]) - float(br["coordinates"][i]) for i in range(3)]
                d_o = float(torch.linalg.vector_norm(torch.tensor(dc, dtype=torch.float64)).item())
                r["recorded_baseline"] = {
                    **copy.deepcopy(br),
                    "delta_coordinates": dc,
                    "delta_projected_length": d_o,
                    "changed_from_recorded": bool(any(x != 0.0 for x in dc)),
                }
            elif br is not None:
                r["recorded_baseline"] = copy.deepcopy(br)
        elif r.get("kind") != "vocab":
            r["recorded_baseline"] = None

    # ---- public points (no raw full hidden vectors; exact link metadata retained)
    points_out: list[dict[str, Any]] = []
    point_records_by_id: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("computed") and r.get("missing_reason") == "nonfinite_hidden_vector":
            # computed boundary but nonfinite vector: keep explicit point metadata without coordinates
            pass
        point_records_by_id[str(r["id"])] = r
        pt = {k: v for k, v in r.items() if k not in ("vec", "_event_meta", "_row", "_uids")}
        points_out.append(pt)
    for mp in missing_by_id.values():
        missing_points.append(mp)
    # include nonfinite computed records in missing_points as explicit gaps too (no coordinates)
    for r in list(records):
        if r.get("computed") and r.get("nonfinite"):
            missing_points.append({
                "id": str(r["id"]), "kind": r["kind"], "source": r["source"],
                "token_id": r.get("token_id"), "text": r.get("token_text"), "piece": r.get("token_piece"),
                "token_index": r.get("token_index"), "token_uid": r.get("token_uid"),
                "slot": r.get("slot"), "slot_id": r.get("slot_id"), "source_layer": r.get("source_layer"), "occurrence": r.get("occurrence"),
                "computed": False, "missing": True, "missing_reason": "nonfinite_hidden_vector", "provenance": r.get("provenance"),
            })
    missing_points.sort(key=lambda x: str(x["id"]))
    missing_ids = [str(x["id"]) for x in missing_points]

    # ---- trajectories across sources/slots
    trajectories: list[dict[str, Any]] = []
    if bool(spec["include_context"]) and plan_info is not None:
        tokens_meta = plan_info.get("tokens") or []
        sources = plan_info.get("sources") or []
        for tok_rec in tokens_meta:
            uid = int(tok_rec["uid"])
            path_entries: list[dict[str, Any]] = []
            vecs_for_path: list[torch.Tensor | None] = []
            for src in sources:
                pid = _context_point_id(src, uid)
                rec_p = point_records_by_id.get(pid)
                if rec_p is None:
                    mp = missing_by_id.get(pid)
                    path_entries.append({
                        "source": src["key"], "kind": src["kind"], "slot": int(src["slot"]), "slot_id": src["slot_id"],
                        "source_layer": int(src["source_layer"]), "occurrence": int(src["occurrence"]),
                        "point_id": pid, "computed": False, "missing_reason": (mp or {}).get("missing_reason", "uncomputed"),
                        "coordinates": None, "projection_error_norm": None, "hidden_norm": None,
                        "provenance": provenance,
                    })
                    vecs_for_path.append(None)
                else:
                    path_entries.append({
                        "source": src["key"], "kind": src["kind"], "slot": int(src["slot"]), "slot_id": src["slot_id"],
                        "source_layer": int(src["source_layer"]), "occurrence": int(src["occurrence"]),
                        "point_id": pid, "computed": bool(rec_p.get("coordinates") is not None),
                        "missing_reason": rec_p.get("missing_reason"),
                        "coordinates": copy.deepcopy(rec_p.get("coordinates")),
                        "coordinate_exact": copy.deepcopy(rec_p.get("coordinate_exact")),
                        "projection_error_norm": rec_p.get("projection_error_norm"),
                        "hidden_norm": rec_p.get("hidden_norm"),
                        "provenance": rec_p.get("provenance"),
                        "recorded_baseline_coordinates": copy.deepcopy((rec_p.get("recorded_baseline") or {}).get("coordinates")) if rec_p.get("recorded_baseline") else None,
                    })
                    vecs_for_path.append(rec_p.get("vec"))
            segments: list[dict[str, Any]] = []
            for i in range(len(path_entries) - 1):
                a, b = path_entries[i], path_entries[i + 1]
                if not (a["computed"] and b["computed"]):
                    continue
                va, vb = vecs_for_path[i], vecs_for_path[i + 1]
                ca, cb = a.get("coordinates"), b.get("coordinates")
                if va is None or vb is None or ca is None or cb is None:
                    continue
                orig_d = float(torch.linalg.vector_norm(va.to(torch.float64) - vb.to(torch.float64)).item())
                proj_vec = torch.tensor(ca, dtype=torch.float64) - torch.tensor(cb, dtype=torch.float64)
                proj_d = float(torch.linalg.vector_norm(proj_vec).item())
                delta = [float(cb[j]) - float(ca[j]) for j in range(3)]
                segments.append({
                    "from": str(a["point_id"]), "to": str(b["point_id"]),
                    "from_source": a["source"], "to_source": b["source"],
                    "from_slot": a["slot"], "to_slot": b["slot"],
                    "original_distance": orig_d,
                    "projected_distance": proj_d,
                    "delta_coordinates": delta,
                    "projection_error_change": (
                        float(b["projection_error_norm"]) - float(a["projection_error_norm"])
                        if a.get("projection_error_norm") is not None and b.get("projection_error_norm") is not None else None
                    ),
                })
            trajectories.append({
                "token_uid": uid, "token_index": int(tok_rec["index"]), "token_id": int(tok_rec["token_id"]),
                "token_text": tok_rec["text"], "token_piece": tok_rec["piece"],
                "points": path_entries,
                "segments": segments,
                "computed_steps": len(segments),
                "total_original_length": float(sum(s["original_distance"] for s in segments)),
                "total_projected_length": float(sum(s["projected_distance"] for s in segments)),
                "provenance": provenance,
            })

    # ---- lasso + diagnostics + stats
    lasso = _lasso_summary(spec["lasso_ids"], records, missing_ids)
    diagnostics = _projection_diagnostics(basis, records)
    diagnostics["fitted_sample"] = copy.deepcopy(dict(basis.get("sample") or {}))
    diagnostics["basis_frozen"] = bool(basis_frozen)
    diagnostics["basis_ephemeral_auto_fit"] = bool(ephemeral)
    diagnostics["values_provenance"] = provenance
    computed_ctx_points = sum(1 for r in records if r.get("kind") != "vocab")
    vocab_points = sum(1 for r in records if r.get("kind") == "vocab")
    coverage["vocab"] = copy.deepcopy(vocab_meta)
    by_source_cov: dict[str, Any] = {}
    if plan_info is not None:
        for src in plan_info.get("sources") or []:
            pts = [p for p in (plan_info.get("points") or []) if p.get("source_key") == src["key"]]
            comp = sum(1 for p in pts if p.get("computed") and not by_id_missing(missing_ids, str(p["point_id"])))
            miss = sum(1 for p in pts if p.get("missing") or by_id_missing(missing_ids, str(p["point_id"])))
            evs = sorted({int(p["event_index"]) for p in pts if p.get("event_index") is not None})
            by_source_cov[src["key"]] = {
                "kind": src["kind"], "slot": int(src["slot"]), "slot_id": src["slot_id"],
                "source_layer": int(src["source_layer"]), "occurrence": int(src["occurrence"]),
                "computed": comp, "missing": miss, "total": len(pts),
                "event_indices": evs,
                "recorded": len(evs) > 0,
            }
        coverage["context"] = {
            "planned": len(plan_info.get("points") or []),
            "computed": computed_ctx_points,
            "missing": len(missing_ids),
            "by_source": by_source_cov,
            "sources": copy.deepcopy(plan_info.get("sources") or []),
            "slots": copy.deepcopy(plan),
            "events_used": {
                str(k): {
                    "event_index": int(v["event_index"]), "operation": v["operation"], "slot": int(v["slot"]),
                    "address": v.get("address"), "fingerprint": v.get("fingerprint"),
                    "token_uids": list(v.get("token_uids") or []), "shape": list(v.get("shape") or []),
                } for k, v in sorted((plan_info.get("events") or {}).items())
            },
        }
    coverage["computed_points"] = len(points_out)
    coverage["missing_points"] = len(missing_points)
    coverage["vocab_points"] = vocab_points
    coverage["context_points"] = computed_ctx_points

    recorded_baseline_block: dict[str, Any] | None = None
    intervention_forecast_block: dict[str, Any] | None = None
    if forecast_active:
        recorded_baseline_block = {
            "provenance": "recorded_pass_replay",
            "separate_from_forecast": True,
            "points": [
                {
                    **{k: v for k, v in br.items() if k not in ("vec", "_event_meta", "_row", "_uids")},
                    "coordinates": copy.deepcopy(br.get("coordinates")),
                    "coordinate_exact": copy.deepcopy(br.get("coordinate_exact")),
                    "projection_error_norm": br.get("projection_error_norm"),
                    "hidden_norm": br.get("hidden_norm"),
                }
                for br in baseline_records
            ],
            "count": len(baseline_records),
            "replay": copy.deepcopy(parent_replay_info),
            "labels": {
                "baseline": "recorded parent pass hidden vectors replayed from the nearest checkpoint through the latest needed recorded boundary, projected with the same frozen basis; kept separate from the displayed intervention forecast",
            },
        }
        intervention_forecast_block = {
            "active": True,
            "merged_into_recorded": False,
            "separate_from_recorded": True,
            "provenance": "intervention_forecast",
            "basis": "explicit isolated inverse-projection forecast: checkpoint snapshot clone + active geometry workspace rules replayed to the same latest needed recorded boundary; not recorded pass values",
            "rules": [
                {
                    "id": e.get("id"), "kind": e.get("kind"), "label": e.get("label"),
                    "target": copy.deepcopy(e.get("target")), "basis_id": e.get("basis_id"),
                    "delta_projected": copy.deepcopy(e.get("delta_projected")),
                    "constrained_approximation": True,
                }
                for e in ws_summary.get("entries") or []
            ],
            "replay": copy.deepcopy(forecast_replay_info),
            "recorded_replay": copy.deepcopy(parent_replay_info),
            "recorded_baseline": copy.deepcopy(recorded_baseline_block),
            "labels": {
                "forecast": "displayed context hidden points and trajectories are forecast values with provenance intervention_forecast",
                "separate": "recorded parent baseline values are returned separately in each context point's recorded_baseline field and top-level recorded_baseline block",
                "not_recorded": "forecast values are never labelled or merged as recorded pass values; vocabulary embedding-table rows are unaffected model weights",
            },
        }
        warnings.append(
            "Explicit isolated INTERVENTION FORECAST: displayed context points are forecast values from a bounded replay with active inverse-projection workspace rules, not recorded pass values. Recorded baseline coordinates are kept separately in recorded_baseline and per-point recorded_baseline fields."
        )

    if not compatible:
        pass
    if missing_points:
        warnings.append(
            f"{len(missing_points)} context point(s) are explicit missing gaps at the paused cursor (uncomputed future operations/slots or tokens outside the recorded pass); nothing was run ahead."
        )
    if window["windowed"]:
        warnings.append(
            f"Displayed context coverage is windowed to tokens [{window['token_start']}, {window['token_end']}) of {window['token_total']} ({window['window_points']} of {window['full_points']} planned context points, hard limit {MAX_CONTEXT_CELLS})."
        )
    if basis.get("explained_variance", {}).get("zero_variance"):
        warnings.append("Fitted sample has zero variance (coincident vectors): PCA components are zero and all coordinates are 0; projection error is 0.")
    if ephemeral:
        warnings.append("Basis is ephemeral/auto-fitted for this view. Click Fit & freeze basis to keep the exact same basis for before/after comparisons.")
    replay_block = {
        "provenance": provenance,
        "bounded_to_latest_needed_recorded_boundary": True,
        "latest_needed_event_index": capture_boundary,
        "latest_needed_operation": (parent_replay_info.get("last_operation") if provenance == "recorded_pass_replay" else (forecast_replay_info or {}).get("last_operation")),
        "latest_needed_slot": (parent_replay_info.get("last_slot") if provenance == "recorded_pass_replay" else (forecast_replay_info or {}).get("last_slot")),
        "capture_is_intervention_forecast": bool(forecast_active),
        "parent_recorded_replay": copy.deepcopy(parent_replay_info),
        "forecast_replay": copy.deepcopy(forecast_replay_info) if forecast_active else None,
        "no_later_ops_executed": True,
        "after_boundary_ops_executed": 0,
        "checkpoint_id": checkpoint_id,
        "labels": {
            "bounded": "bounded replay stops exactly at the latest already-recorded hidden event needed for the displayed context points; operations after that boundary are never executed",
            "recorded": "recorded_pass_replay restores the actual checkpoint session snapshot and resumes the recorded runner stage; hidden vectors are the recorded values up to the paused cursor",
            "forecast": "intervention_forecast is explicit and separate: checkpoint snapshot clone plus active geometry workspace inverse-projection rules, stopped at the same recorded boundary; recorded baseline values stay in recorded_baseline / per-point recorded_baseline",
        },
    }
    binding = Vo._binding(rec, session, history, "child_isolated" if edit_child_active else "parent")
    binding["scope"] = copy.deepcopy(scope)
    binding["parent_untouched"] = True
    binding["isolated_workspace"] = bool(edit_child_active)
    binding["provenance"] = provenance
    binding["bounded_replay"] = True
    binding["capture_boundary_event"] = capture_boundary
    edit_state = {
        **copy.deepcopy(ws_summary),
        "child_active": bool(edit_child_active),
        "forecast_active": bool(forecast_active),
        "forecast_provenance": provenance,
        "forecast_separate_from_recorded": True,
        "labels": {
            "isolation": "inverse-projection edit rules live in an isolated geometry workspace; the live parent session, cache, interventions, weights, revisions and RNG are never mutated",
            "forecast": "when workspace rules are active, displayed hidden points are an explicit isolated intervention forecast computed on a checkpoint snapshot clone with those rules and stopped at the same recorded boundary; recorded baseline values stay in recorded_baseline and per-point recorded_baseline, never merged into recorded pass provenance",
            "approximation": "inverse-projection edits are always constrained approximations (only the three projection axes change; the orthogonal complement is held fixed)",
        },
    }
    return {
        "schema": GEOMETRY3D_SCHEMA,
        "version": GEOMETRY3D_VERSION,
        "ok": True,
        **binding,
        "provenance": provenance,
        "compatible": True,
        "compatibility": copy.deepcopy(compatibility),
        "comparison_allowed": True,
        "incompatible_reasons": [],
        "replay": replay_block,
        "recorded_replay": copy.deepcopy(parent_replay_info),
        "forecast_replay": copy.deepcopy(forecast_replay_info) if forecast_active else None,
        "intervention_forecast": intervention_forecast_block,
        "recorded_baseline": recorded_baseline_block,
        "coverage": copy.deepcopy(coverage),
        "checkpoint_id": checkpoint_id,
        "capture_boundary_event": capture_boundary,
        "spec": {
            **spec,
            "raw_dims_resolved": raw_dims_req if raw_dims_req is not None else (basis.get("raw_dims") if basis.get("kind") == "raw" else None),
            "token_window": copy.deepcopy(window),
            "basis_mode": "frozen" if basis_frozen else "ephemeral_auto_fit",
            "lasso_count": len(spec["lasso_ids"]) if spec["lasso_ids"] is not None else 0,
        },
        "architecture": {
            "d_model": d,
            "vocab_size": int(getattr(model, "V", 0) or 0),
            "slot_count": len(plan),
            "slot_plan": copy.deepcopy(plan),
            "projection": str(basis["kind"]),
            "axis_names": [f"axis_{i}" for i in range(3)],
            "raw_axis_names": [f"hidden dim {int(x)}" for x in basis["raw_dims"]] if basis.get("raw_dims") is not None else None,
        },
        "basis": copy.deepcopy(basis_public),
        "basis_id": str(basis["basis_id"]),
        "basis_frozen": bool(basis_frozen),
        "basis_ephemeral": bool(ephemeral),
        "points": points_out,
        "missing_points": missing_points,
        "trajectories": trajectories,
        "lasso": lasso,
        "projection_diagnostics": diagnostics,
        "stats": {
            "points": len(points_out),
            "vocab_points": vocab_points,
            "context_points": computed_ctx_points,
            "missing_context_points": len(missing_points),
            "trajectories": len(trajectories),
            "planned_context_points": int(window["window_points"]),
            "lasso_count": int((lasso or {}).get("count", 0)),
        },
        "edit_state": edit_state,
        "warnings": warnings,
        "labels": {
            "values": (
                "Python-authoritative EMBEDDING GEOMETRY: vocabulary points are actual rows of the model embedding table; context points are recorded hidden vectors "
                "(embed + per-slot resid_post) reproduced by a bounded recorded-pass replay from the nearest checkpoint snapshot through the latest needed already-recorded event. "
                "No later operation is executed and no run-ahead is exposed."
                if not forecast_active else
                "Python-authoritative EMBEDDING GEOMETRY (EXPLICIT INTERVENTION FORECAST): displayed context hidden vectors come from an isolated forecast replay on a checkpoint "
                "snapshot clone with active inverse-projection workspace rules, stopped at the same recorded boundary. Recorded baseline coordinates remain separate in recorded_baseline."
            ),
            "basis": "Basis is either an explicit frozen basis bound to the control record or an ephemeral auto-fit for this view; coordinates are derived in Python float64 from authoritative hidden vectors.",
            "freeze": "Frozen basis reuse keeps before/after projections aligned; an incompatible model/tokenizer space is flagged and no coordinates are compared across unaligned spaces.",
            "centering": "Centered PCA subtracts the fitted sample mean before projection and adds it back for reconstruction; raw and seeded random projections are not centered.",
            "explained_variance": "Explained variance ratios/eigenvalues are reported only for centered PCA; raw named dimensions and seeded random projections report not applicable.",
            "loadings": "Coordinate loadings describe how each projected axis combines named raw hidden dimensions; only mechanical axis names are shown, never invented semantic labels.",
            "projection_error": "Projection error is computed in full hidden dimension space as a norm of the discarded orthogonal component; it is 0 for points lying exactly in the projected subspace.",
            "distances": "Original-space distances are Euclidean distances in full hidden space R^d computed in float64; projected distances are measured in the 3D coordinate space and never substituted for original-space distance.",
            "trajectories": "Token residual paths connect embed -> slot 0 -> slot 1 -> ... in authoritative graph-plan slot order; each segment reports original-space and projected step lengths; uncomputed steps are explicit gaps.",
            "lasso": "Lasso membership is resolved in Python from displayed computed point ids; centroid/original-space radius/diameter summaries are computed from full hidden vectors, not the 3D projection.",
            "neighbors": "Nearest-neighbour searches in original space use full hidden-space Euclidean distance with deterministic ordering and explicit tie groups.",
            "edit_approximation": "Any inverse-projection edit is a CONSTRAINED APPROXIMATION: the 3D projection is not invertible, so only the three basis-axis components are changed (minimal-norm delta) while the orthogonal complement stays fixed; edits require an explicitly frozen compatible basis and run only in an isolated workspace.",
            "forecast": "When inverse-projection workspace rules are active, displayed hidden points are an explicit isolated intervention forecast separate from the recorded replay baseline; recorded baseline coordinates are never overwritten.",
            "coverage": "Recorded hidden events cover only what was already executed through the paused cursor; future slots/operations and tokens outside the recorded pass are explicit missing points.",
            "revision": "Bind displayed results to the returned control revision, cursor, session/compute/cache revisions and Session.viewport_scope() graph plan; any state change makes this response stale.",
            "out_of_scope": "Axes carry only mechanical names (axis_i / hidden dim k); no semantic meaning is invented for projected axes.",
        },
    }


def by_id_missing(missing_ids: Sequence[str], pid: str) -> bool:
    return str(pid) in set(missing_ids)


# --------------------------------------------------------------- neighbors / distance / search
def _ref_to_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        p = dict(raw)
    elif hasattr(raw, "model_dump"):
        p = dict(raw.model_dump(exclude_none=True))
    else:
        raise _err("invalid_request", "point reference must be an object", reason="invalid_point_ref")
    kind = str(p.get("kind") or p.get("source") or "").strip().lower()
    if kind == "vocab" or kind == "embedding_row" or kind == "embedding":
        kind = "vocab"
    elif kind == "embed":
        kind = "embed"
    elif kind in ("resid_post", "resid", "slot"):
        kind = "resid_post"
    else:
        raise _err("invalid_request", f"unknown point kind {kind!r}", reason="invalid_point_ref", allowed=["vocab", "embed", "resid_post"])
    token_id = p.get("token_id")
    uid = p.get("uid")
    slot = p.get("slot")
    if token_id is not None:
        token_id = _parse_int(token_id, "token_id", default=None, min_v=0)
    if uid is not None:
        uid = _parse_int(uid, "uid", default=None, min_v=0)
    if slot is not None:
        slot = _parse_int(slot, "slot", default=None, min_v=-1)
    if kind == "vocab":
        if token_id is None:
            raise _err("invalid_request", "vocab point reference requires token_id", reason="missing_token_id", field="token_id")
    else:
        if uid is None:
            raise _err("invalid_request", f"{kind} point reference requires token uid", reason="missing_uid", field="uid")
        if kind == "resid_post" and (slot is None or int(slot) < 0):
            raise _err("invalid_request", "resid_post point reference requires a non-negative slot", reason="missing_slot", field="slot")
    return {"kind": kind, "token_id": token_id, "uid": uid, "slot": slot}


def _ref_id(ref: Mapping[str, Any], plan: Sequence[Mapping[str, Any]]) -> str:
    if ref["kind"] == "vocab":
        return f"vocab:tok{int(ref['token_id'])}"
    if ref["kind"] == "embed":
        return f"ctx:embed:uid{int(ref['uid'])}"
    slot = int(ref["slot"])
    entry = next((p for p in plan if int(p["slot"]) == slot), None)
    slot_id = str(entry["slot_id"]) if entry else f"slot-{slot}"
    return f"ctx:resid:s{slot}:{slot_id}:uid{int(ref['uid'])}"


def _single_point_plan(
    *,
    session: Any, model: Any, tok: Any, history: Any, scope: Mapping[str, Any], budgets: Sl.SliceBudgets,
    ref: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    ctx = list(getattr(session, "ctx", []) or [])
    if not ctx:
        raise _err("invalid_request", "context is empty", reason="empty_context")
    plan = _plan_entries(scope)
    if ref["kind"] == "vocab":
        raise _err("invalid_request", "vocab point has no context event plan", reason="invalid_point_ref")
    uid = int(ref["uid"])
    ctx_index = next((i for i, t in enumerate(ctx) if int(t["uid"]) == uid), None)
    if ctx_index is None:
        raise _err("invalid_request", f"token uid {uid} is not in the current context", reason="unknown_uid", uid=uid)
    if ref.get("token_id") is not None and int(ref["token_id"]) != int(ctx[ctx_index]["id"]):
        raise _err(
            "invalid_request", f"token_id {ref['token_id']} does not match context token {ctx_index} id {int(ctx[ctx_index]['id'])}",
            reason="token_id_mismatch", token_id=int(ref["token_id"]), context_token_id=int(ctx[ctx_index]["id"]),
        )
    if ref["kind"] == "resid_post":
        slot = int(ref["slot"])
        if not any(int(p["slot"]) == slot for p in plan):
            raise _err("invalid_request", f"slot {slot} is not in the authoritative graph plan", reason="invalid_slot", slot=slot, available_slots=[int(p["slot"]) for p in plan])
    T = len(ctx)
    window = {
        "windowed": bool(not (ctx_index == 0 and ctx_index + 1 == T)),
        "complete": bool(ctx_index == 0 and ctx_index + 1 == T),
        "automatic": False, "explicit": True, "reason": "single_target_point",
        "token_start": int(ctx_index), "token_end": int(ctx_index + 1), "token_count": 1, "token_total": int(T),
        "sources_per_token": 1 + len(plan), "full_points": int(T * (1 + len(plan))), "window_points": int(1 + len(plan)),
        "max_cells": int(MAX_CONTEXT_CELLS),
    }
    # Return only the requested point from plan by filtering afterwards.
    pinfo = plan_context_capture(
        session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, window=window,
    )
    want_id = (
        f"ctx:embed:uid{uid}" if ref["kind"] == "embed"
        else _context_point_id(next(s for s in _context_sources(plan) if s["kind"] == "resid_post" and int(s["slot"]) == int(ref["slot"])), uid)
    )
    target = next((p for p in pinfo["points"] if str(p["point_id"]) == want_id), None)
    if target is None:
        raise _err("invalid_request", f"point {want_id} is not in the planned context window", reason="point_not_found")
    # Filter plan to only needed event for target
    if not target.get("computed"):
        return {"target": target, "point_id": want_id, "event_index": None, "meta": None}, {
            "wanted_events": {}, "events": {}, "points": [target], "tokens": pinfo["tokens"], "sources": pinfo["sources"], "window": window, "plan": plan,
        }
    ev_idx = int(target["event_index"])
    em = pinfo["events"][ev_idx]
    ev_meta = {ev_idx: em}
    wanted = {ev_idx: (str(target["kind"]), int(target["slot"]))}
    return {"target": target, "point_id": want_id, "event_index": ev_idx, "meta": em}, {
        "wanted_events": wanted, "events": ev_meta, "points": [target], "tokens": pinfo["tokens"], "sources": pinfo["sources"], "window": window, "plan": plan,
    }


def _resolve_point_vector(
    *,
    control_id: str, rec: Any, history: Any, session: Any, model: Any, tok: Any, budgets: Sl.SliceBudgets,
    scope: Mapping[str, Any], ref: Mapping[str, Any],
) -> dict[str, Any]:
    plan = _plan_entries(scope)
    d = int(model.d)
    pid = _ref_id(ref, plan)
    if ref["kind"] == "vocab":
        tid = _validate_vocab_id(model, tok, ref["token_id"], field="token_id")
        vec = model.E[tid].detach().to("cpu", torch.float64).clone()
        finite = bool(torch.isfinite(vec).all().item())
        if not finite:
            raise _err("invalid_request", f"embedding row {tid} contains nonfinite values", reason="nonfinite_hidden_vector", token_id=tid)
        return {
            "id": pid, "kind": "vocab", "source": "vocab", "token_id": tid,
            "token_text": _tok_text(tok, tid), "token_piece": _tok_piece(tok, tid),
            "token_uid": None, "token_index": None, "slot": -1, "slot_id": "embedding_table",
            "source_layer": None, "occurrence": None,
            "vec": vec, "finite": True, "provenance": "model_weight_embedding_row",
            "hidden_vector": {
                "kind": "embedding_row", "token_id": tid, "source": "model.embed_tokens.weight",
                "row_index": tid, "address": f"embedding_table:row:{tid}", "shape": [d], "axes": ["hidden"],
                "address_link": {"tab": "embeddings", "token_id": tid, "note": "model embedding table row; inspect exact values in Embeddings or weights view"},
            },
            "replay": None,
        }
    target_info, mini_plan = _single_point_plan(session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, ref=ref)
    target = target_info["target"]
    if target.get("missing"):
        raise _err(
            "event_not_recorded", f"point {pid} is uncomputed at the paused cursor: {target.get('missing_reason')}",
            status=409, reason=str(target.get("missing_reason") or "target_uncomputed"), point_id=pid,
            target={k: target.get(k) for k in ("point_id", "kind", "slot", "slot_id", "token_uid", "token_index", "missing_reason")},
        )
    ws = getattr(rec, "geometry_workspace", None)
    active_rules = list(ws.rules()) if ws is not None else []
    provenance = "recorded_pass_replay"
    vectors = None
    info = None
    if active_rules:
        cap_fc, info_fc, _cp, _bnd = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=mini_plan, provenance="intervention_forecast", rules=active_rules,
        )
        vectors = vectors_from_capture(mini_plan, cap_fc, model=model)
        info = info_fc
        provenance = "intervention_forecast"
    else:
        cap_p, info_p, _cp, _bnd = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=mini_plan, provenance="recorded_pass_replay", rules=None,
        )
        vectors = vectors_from_capture(mini_plan, cap_p, model=model)
        info = info_p
    rv = vectors.get(pid)
    if rv is None or not rv["finite"]:
        raise _err("failed", f"captured hidden vector for {pid} is missing or nonfinite", status=500, reason="capture_missing_vector", point_id=pid)
    em = rv["event_meta"]
    uids = [int(u) for u in (em.get("token_uids") or [])]
    row = int(em.get("row_by_uid", {}).get(int(target["token_uid"]), target.get("event_row", -1)))
    hidden_vector = {
        "kind": "event_tensor", "event_index": int(target["event_index"]),
        "operation": str(em.get("operation") or target["kind"]), "slot": int(em.get("slot", target["slot"])),
        "phase": em.get("phase"), "stage": em.get("stage"),
        "address": em.get("address"), "fingerprint": em.get("fingerprint"), "dtype": em.get("dtype"),
        "axes": list(em.get("axes") or []), "shape": list(em.get("shape") or []),
        "token_uids": uids, "token_uid": int(target["token_uid"]), "token_row_index": row,
        "capture_provenance": provenance,
        "link": {
            "kind": "tensor_slice", "api": "/api/control/tensor/slice",
            "event_index": int(target["event_index"]), "operation": str(em.get("operation") or target["kind"]),
            "address": em.get("address"), "fingerprint": em.get("fingerprint"),
            "note": "exact unrounded hidden vector is available via the paged tensor slice API / Debug tensor inspector at this recorded event boundary",
        },
    }
    return {
        "id": pid, "kind": target["kind"], "source": target["source_key"],
        "token_id": int(target["token_id"]), "token_text": target["token_text"], "token_piece": target["token_piece"],
        "token_uid": int(target["token_uid"]), "token_index": int(target["token_index"]),
        "slot": int(target["slot"]), "slot_id": str(target["slot_id"]),
        "source_layer": int(target["source_layer"]), "occurrence": int(target["occurrence"]),
        "vec": rv["vec"], "finite": True, "provenance": provenance,
        "hidden_vector": hidden_vector, "replay": info,
        "event_meta": em,
    }


def _public_point_ref(res: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: copy.deepcopy(res.get(k)) for k in (
            "id", "kind", "source", "token_id", "token_text", "token_piece", "token_uid", "token_index",
            "slot", "slot_id", "source_layer", "occurrence", "provenance", "hidden_vector",
        )
    }


def build_geometry_neighbors(
    *,
    control_id: str, rec: Any, history: Any, session: Any, model: Any, tok: Any, budgets: Sl.SliceBudgets, raw_req: Mapping[str, Any],
) -> dict[str, Any]:
    p = dict(raw_req or {})
    ref = _ref_to_dict(p.get("point"))
    k = _parse_int(p.get("k"), "k", default=8, min_v=1, max_v=MAX_NEIGHBORS)
    space = str(p.get("space") or "vocab").strip().lower()
    if space not in ("vocab", "context"):
        raise _err("invalid_request", f"unknown neighbor space {space!r}", reason="invalid_neighbor_space", allowed=["vocab", "context"])
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope)
    query = _resolve_point_vector(
        control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
        budgets=budgets, scope=scope, ref=ref,
    )
    warnings: list[str] = []
    candidates: list[dict[str, Any]] = []
    excluded_self = []
    V = int(getattr(model, "V", 0) or 0)
    if space == "vocab":
        if ref["kind"] == "vocab":
            excluded_self.append(query["id"])
        chunk = 4096
        qv = query["vec"]
        dists_parts: list[torch.Tensor] = []
        ids_all: list[int] = []
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            ids_chunk = [tid for tid in range(start, end) if not (ref["kind"] == "vocab" and tid == int(ref["token_id"]))]
            if not ids_chunk:
                continue
            C = model.E[ids_chunk].detach().to("cpu", torch.float64)
            diff = C - qv[None, :]
            dist = torch.linalg.vector_norm(diff, dim=1)
            dists_parts.append(dist)
            ids_all.extend(ids_chunk)
        if not dists_parts:
            raise _err("invalid_request", "no candidate vocabulary rows exist", reason="empty_neighbor_space")
        dists = torch.cat(dists_parts, 0)
        cand_ids = [f"vocab:tok{tid}" for tid in ids_all]
        # deterministic ranking from precomputed distances
        dist_vals = [float(x) for x in dists.tolist()]
        order = sorted(range(len(cand_ids)), key=lambda i: (dist_vals[i], cand_ids[i]))
        top_idx: list[int] = []
        groups: list[tuple[float, list[int]]] = []
        for i in order:
            dv = dist_vals[i]
            if groups and groups[-1][0] == dv:
                groups[-1][1].append(i)
            else:
                groups.append((dv, [i]))
            if len(groups) > int(k) + 1:
                break
        top_meta: list[dict[str, Any]] = []
        comp_rank = 1
        gid = 0
        for dv, idxs in groups:
            gid += 1
            size = len(idxs)
            for i in idxs:
                if len(top_meta) >= int(k):
                    break
                tid = ids_all[i]
                row_vec = model.E[tid].detach().to("cpu", torch.float64)
                dot = float(torch.dot(qv, row_vec).item())
                nq = float(torch.linalg.vector_norm(qv).item())
                nc = float(torch.linalg.vector_norm(row_vec).item())
                cos_defined = bool(nq > 0.0 and nc > 0.0)
                cos = (dot / (nq * nc)) if cos_defined else None
                top_meta.append({
                    "id": f"vocab:tok{tid}", "kind": "vocab", "source": "vocab", "token_id": int(tid),
                    "text": _tok_text(tok, tid), "piece": _tok_piece(tok, tid),
                    "rank": len(top_meta) + 1, "competition_rank": comp_rank, "tied": bool(size > 1),
                    "tie_group_id": gid, "tie_group_size": size,
                    "distance": float(dv), "distance_exact": repr(float(dv)),
                    "dot": dot, "dot_exact": repr(dot), "norm": nc,
                    "cosine": cos, "cosine_defined": cos_defined,
                    "hidden_vector": {
                        "kind": "embedding_row", "token_id": int(tid), "source": "model.embed_tokens.weight",
                        "row_index": int(tid), "address": f"embedding_table:row:{tid}", "shape": [int(model.d)], "axes": ["hidden"],
                        "address_link": {"tab": "embeddings", "token_id": int(tid)},
                    },
                })
            if len(top_meta) >= int(k):
                break
            comp_rank += size
        total_candidates = len(cand_ids)
        matches = top_meta
        space_meta = {
            "space": "vocab", "total_candidates": total_candidates, "candidate_source": "all model.embed_tokens.weight rows except the query row itself when the query is a vocabulary point",
            "excluded_self": excluded_self,
        }
    else:
        # Context candidate space: all computed context hidden points in the displayed/full token window
        window = {
            "windowed": False, "complete": True, "automatic": False, "explicit": False, "reason": None,
            "token_start": 0, "token_end": len(session.ctx), "token_count": len(session.ctx), "token_total": len(session.ctx),
            "sources_per_token": 1 + len(plan), "full_points": len(session.ctx) * (1 + len(plan)),
            "window_points": len(session.ctx) * (1 + len(plan)), "max_cells": int(MAX_CONTEXT_CELLS),
        }
        if window["window_points"] > MAX_CONTEXT_CELLS:
            window = _resolve_token_window(len(session.ctx), len(plan), None, None)
        pinfo = plan_context_capture(session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, window=window)
        ws = getattr(rec, "geometry_workspace", None)
        active_rules = list(ws.rules()) if ws is not None else []
        provenance = "intervention_forecast" if active_rules else "recorded_pass_replay"
        if active_rules:
            cap, info, _cp, _bnd = capture_context_events(
                control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
                budgets=budgets, plan_info=pinfo, provenance="intervention_forecast", rules=active_rules,
            )
        else:
            cap, info, _cp, _bnd = capture_context_events(
                control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
                budgets=budgets, plan_info=pinfo, provenance="recorded_pass_replay", rules=None,
            )
        vec_map = vectors_from_capture(pinfo, cap, model=model)
        qv = query["vec"]
        for cp_pt in pinfo.get("points") or []:
            cid = str(cp_pt["point_id"])
            if cid == query["id"]:
                excluded_self.append(cid)
                continue
            rv = vec_map.get(cid)
            if rv is None or not rv["finite"]:
                continue
            candidates.append({"id": cid, "vec": rv["vec"], "pt": cp_pt, "meta": rv["event_meta"]})
        if not candidates:
            raise _err("invalid_request", "no computed context candidates are available at this cursor", reason="empty_neighbor_space")
        C = torch.stack([c["vec"] for c in candidates], 0)
        dists = torch.linalg.vector_norm(C - qv[None, :], dim=1)
        dist_vals = [float(x) for x in dists.tolist()]
        order = sorted(range(len(candidates)), key=lambda i: (dist_vals[i], str(candidates[i]["id"])))
        groups_ctx: list[tuple[float, list[int]]] = []
        for i in order:
            dv = dist_vals[i]
            if groups_ctx and groups_ctx[-1][0] == dv:
                groups_ctx[-1][1].append(i)
            else:
                groups_ctx.append((dv, [i]))
        matches = []
        comp_rank = 1
        gid = 0
        for dv, idxs in groups_ctx:
            gid += 1
            size = len(idxs)
            for i in idxs:
                if len(matches) >= int(k):
                    break
                c = candidates[i]
                pt = c["pt"]
                em = c["meta"]
                uids = [int(u) for u in (em.get("token_uids") or [])]
                row = int(em.get("row_by_uid", {}).get(int(pt["token_uid"]), pt.get("event_row", -1)))
                vec = c["vec"]
                dot = float(torch.dot(qv, vec).item())
                nq = float(torch.linalg.vector_norm(qv).item())
                nc = float(torch.linalg.vector_norm(vec).item())
                cos_defined = bool(nq > 0.0 and nc > 0.0)
                cos = (dot / (nq * nc)) if cos_defined else None
                matches.append({
                    "id": str(pt["point_id"]), "kind": pt["kind"], "source": pt["source_key"],
                    "token_id": int(pt["token_id"]), "text": pt["token_text"], "piece": pt["token_piece"],
                    "token_uid": int(pt["token_uid"]), "token_index": int(pt["token_index"]),
                    "slot": int(pt["slot"]), "slot_id": str(pt["slot_id"]),
                    "source_layer": int(pt["source_layer"]), "occurrence": int(pt["occurrence"]),
                    "rank": len(matches) + 1, "competition_rank": comp_rank, "tied": bool(size > 1),
                    "tie_group_id": gid, "tie_group_size": size,
                    "distance": float(dv), "distance_exact": repr(float(dv)),
                    "dot": dot, "dot_exact": repr(dot), "norm": nc,
                    "cosine": cos, "cosine_defined": cos_defined,
                    "provenance": provenance,
                    "hidden_vector": {
                        "kind": "event_tensor", "event_index": int(pt["event_index"]),
                        "operation": str(em.get("operation") or pt["kind"]), "slot": int(em.get("slot", pt["slot"])),
                        "address": em.get("address"), "fingerprint": em.get("fingerprint"), "dtype": em.get("dtype"),
                        "axes": list(em.get("axes") or []), "shape": list(em.get("shape") or []),
                        "token_uids": uids, "token_uid": int(pt["token_uid"]), "token_row_index": row,
                        "capture_provenance": provenance,
                        "link": {
                            "kind": "tensor_slice", "api": "/api/control/tensor/slice",
                            "event_index": int(pt["event_index"]), "operation": str(em.get("operation") or pt["kind"]),
                            "address": em.get("address"), "fingerprint": em.get("fingerprint"),
                            "note": "exact unrounded hidden vector via paged tensor slice API / Debug tensor inspector",
                        },
                    },
                })
            if len(matches) >= int(k):
                break
            comp_rank += size
        space_meta = {
            "space": "context", "total_candidates": len(candidates),
            "candidate_source": "computed context hidden points (embed + resid_post) in the displayed token window at the paused cursor",
            "excluded_self": excluded_self,
            "token_window": window,
            "values_provenance": provenance,
            "replay": copy.deepcopy(info),
        }
        if provenance == "intervention_forecast":
            warnings.append("Context nearest neighbours use the explicit isolated intervention forecast values (active geometry workspace rules); they are not recorded pass values.")
    tie_groups = [m for m in matches if m.get("tied")]
    tie_summary = {
        "has_ties": len(tie_groups) > 0,
        "tie_group_count": len(set(m["tie_group_id"] for m in matches if m.get("tied"))),
        "max_tie_group_size": max([m.get("tie_group_size", 1) for m in matches] or [1]),
    }
    binding = Vo._binding(rec, session, history, "geometry_neighbors")
    binding["scope"] = copy.deepcopy(scope)
    return {
        "schema": GEOMETRY3D_SCHEMA,
        "version": GEOMETRY3D_VERSION,
        "ok": True,
        **binding,
        "provenance": query.get("provenance") if space == "vocab" else space_meta.get("values_provenance", "recorded_pass_replay"),
        "point": _public_point_ref(query),
        "k_requested": int(k),
        "k_returned": len(matches),
        "space": space,
        "candidate_space": space_meta,
        "distances": {
            "space": "original_full_hidden",
            "dimension": int(model.d),
            "formula": "Euclidean distance ||candidate - query||_2 in full hidden dimension space, computed in float64 from authoritative values; projected 3-D distance is not used for ranking",
            "ordering": "distance ascending, then stable candidate id ascending; tied distance groups are explicit",
            "tie_summary": tie_summary,
        },
        "neighbors": matches,
        "warnings": warnings,
        "labels": {
            "neighbors": "nearest neighbours in ORIGINAL hidden space R^d computed in Python float64 by scanning the full vocabulary embedding table in bounded chunks (or computed context hidden points); deterministic tie handling is reported",
            "identity": "token identities are token ids for vocabulary rows and recorded token UIDs for context hidden points; repeated token text keeps distinct UIDs",
            "links": "each neighbour carries a hidden-vector link to its exact model embedding row or recorded event tensor boundary",
            "trust": "model embedding table rows are authoritative model weights; context hidden vectors come from bounded recorded-pass replay (or explicit isolated forecast when active) and are labelled accordingly",
        },
    }


def build_geometry_distance(
    *,
    control_id: str, rec: Any, history: Any, session: Any, model: Any, tok: Any, budgets: Sl.SliceBudgets, raw_req: Mapping[str, Any],
) -> dict[str, Any]:
    p = dict(raw_req or {})
    ref_a = _ref_to_dict(p.get("a"))
    ref_b = _ref_to_dict(p.get("b"))
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope)
    current_space = _current_space(model, tok)
    stored_basis = None
    basis_id = p.get("basis_id")
    if basis_id is not None and str(basis_id).strip():
        stored_basis = _basis_from_public_payload(rec, str(basis_id).strip())
    else:
        raw_stored = _stored_basis_valid(rec)
        if raw_stored is not None:
            stored_basis = raw_stored
    a = _resolve_point_vector(control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok, budgets=budgets, scope=scope, ref=ref_a)
    b = _resolve_point_vector(control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok, budgets=budgets, scope=scope, ref=ref_b)
    dist = pair_distance(a["vec"], b["vec"])
    warnings: list[str] = []
    projected: dict[str, Any] | None = None
    basis_pub: dict[str, Any] | None = None
    compatibility: dict[str, Any] | None = None
    if stored_basis is not None:
        internal = stored_basis["internal"]
        space = stored_basis.get("space") or internal.get("space") or {}
        compatibility = _public_compatibility(space, current_space)
        basis_pub = copy.deepcopy(stored_basis.get("public") or public_basis(internal, frozen=True))
        basis_pub["compatible"] = bool(compatibility["compatible"])
        basis_pub["compatibility"] = copy.deepcopy(compatibility)
        if compatibility["compatible"]:
            X = torch.stack([a["vec"], b["vec"]], 0)
            pr = project_vectors(internal, X)
            ca = pr["coordinates"][0]
            cb = pr["coordinates"][1]
            diff = ca - cb
            pd = float(torch.linalg.vector_norm(diff).item())
            ratio = (pd / dist["distance"]) if dist["distance"] > 0.0 else None
            projected = {
                "available": True,
                "basis_id": str(internal["basis_id"]),
                "coordinates_a": [float(x) for x in ca.tolist()],
                "coordinates_b": [float(x) for x in cb.tolist()],
                "distance": pd,
                "distance_exact": repr(pd),
                "delta_coordinates": [float(x) for x in diff.tolist()],
                "contraction_ratio": ratio,
                "original_minus_projected": float(dist["distance"] - pd),
                "formula": "projected distance = ||project(a) - project(b)||_2 in the 3D projected coordinates; it is <= original distance by orthogonality of the projection axes",
                "projection_error_a": float(pr["projection_error_norm"][0].item()),
                "projection_error_b": float(pr["projection_error_norm"][1].item()),
            }
        else:
            projected = {
                "available": False,
                "reason": "incompatible_basis_space",
                "basis_id": str(internal["basis_id"]),
                "compatibility": copy.deepcopy(compatibility),
                "note": "frozen basis was fitted in an unaligned model/tokenizer space; projected coordinates are not generated or compared",
            }
            warnings.append("Frozen basis is incompatible with the current model/tokenizer space; projected distance is unavailable and no cross-space coordinates are shared.")
    else:
        projected = {
            "available": False, "reason": "no_frozen_basis",
            "note": "no frozen basis is bound; original-space distance does not require a basis. Fit & freeze a basis to also inspect projected distance.",
        }
    binding = Vo._binding(rec, session, history, "geometry_distance")
    binding["scope"] = copy.deepcopy(scope)
    prov_a = a.get("provenance")
    prov_b = b.get("provenance")
    return {
        "schema": GEOMETRY3D_SCHEMA,
        "version": GEOMETRY3D_VERSION,
        "ok": True,
        **binding,
        "provenance": "intervention_forecast" if "intervention_forecast" in (prov_a, prov_b) else "recorded_pass_replay",
        "point_a": _public_point_ref(a),
        "point_b": _public_point_ref(b),
        "original": {
            **dist,
            "exact_hidden_values_note": "distance/cosine/dot are computed from authoritative hidden vectors in full d_model space; exact per-coordinate values are available through each point's hidden-vector link",
        },
        "projected": projected,
        "basis": basis_pub,
        "compatibility": compatibility,
        "warnings": warnings,
        "labels": {
            "original": "original-space distance is Euclidean distance in full hidden dimension space R^d in float64; identical (coincident) vectors yield distance 0 and coincident=true",
            "projected": "projected distance is computed in the 3D projected coordinates under the bound frozen basis and reported separately; it never replaces the original-space distance",
            "zero_norm": "cosine is undefined (null) when either vector has zero norm",
            "incompatible": "unaligned spaces never produce shared projected coordinates; incompatible bases report projected.available=false",
        },
    }


# --------------------------------------------------------------- inverse edit preview / workspace
def preview_inverse_projection_edit(
    *,
    control_id: str, rec: Any, history: Any, session: Any, model: Any, tok: Any, budgets: Sl.SliceBudgets, params: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    p = dict(params or {})
    ref = _ref_to_dict(p.get("target"))
    if ref["kind"] == "vocab":
        raise _err("invalid_request", "inverse-projection edits target a recorded context hidden vector (embed or resid_post), not a vocabulary table row", reason="invalid_edit_target")
    delta_raw = p.get("delta_projected")
    if not isinstance(delta_raw, (list, tuple)) or len(delta_raw) != 3:
        raise _err("invalid_request", "delta_projected must be a list of 3 finite numbers", reason="invalid_delta_projected")
    delta_projected = [_finite_number(x, f"delta_projected[{i}]") for i, x in enumerate(delta_raw)]
    stored = _stored_basis_valid(rec)
    if stored is None:
        raise _err(
            "basis_required", "fit and freeze a basis before previewing an inverse-projection edit",
            status=409, reason="no_frozen_basis",
            hint="Call /api/control/geometry3d/basis with action=fit to freeze an explicit basis first.",
        )
    pub = stored.get("public") or {}
    frozen_id = str(pub.get("basis_id") or stored["internal"].get("basis_id"))
    req_basis_id = p.get("basis_id")
    if req_basis_id is not None and str(req_basis_id).strip() and str(req_basis_id).strip() != frozen_id:
        raise _err(
            "stale", f"basis_id {req_basis_id!r} does not match the frozen basis {frozen_id!r}",
            status=409, reason="stale_basis", requested_basis_id=str(req_basis_id), frozen_basis_id=frozen_id,
        )
    basis = stored["internal"]
    current_space = _current_space(model, tok)
    compatibility = _public_compatibility(stored.get("space") or basis.get("space") or {}, current_space)
    if not compatibility["compatible"]:
        raise _err(
            "stale", "frozen basis is incompatible with the current model/tokenizer space; reset basis or fit a new one",
            status=409, reason="incompatible_basis",
            compatibility=compatibility,
        )
    scope = Vo._scope_copy(session)
    plan = _plan_entries(scope)
    resolved = _resolve_point_vector(
        control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
        budgets=budgets, scope=scope, ref=ref,
    )
    # Inverse edit preview must be based on the recorded baseline value at the current cursor.
    # If a forecast rule is already active, recapture parent baseline for this single point.
    ws = getattr(rec, "geometry_workspace", None)
    active_rules = list(ws.rules()) if ws is not None else []
    baseline_replay = None
    if active_rules:
        _ti, mini_plan = _single_point_plan(session=session, model=model, tok=tok, history=history, scope=scope, budgets=budgets, ref=ref)
        cap_p, info_p, _cp, _bnd = capture_context_events(
            control_id=control_id, rec=rec, history=history, session=session, model=model, tok=tok,
            budgets=budgets, plan_info=mini_plan, provenance="recorded_pass_replay", rules=None,
        )
        vecs_p = vectors_from_capture(mini_plan, cap_p, model=model)
        rv = vecs_p.get(resolved["id"])
        if rv is None or not rv["finite"]:
            raise _err("failed", f"recorded baseline hidden vector for {resolved['id']} is missing or nonfinite", status=500, reason="capture_missing_vector")
        baseline_replay = info_p
        base_vec = rv["vec"]
    else:
        base_vec = resolved["vec"]
        baseline_replay = resolved.get("replay")
    hmeta = copy.deepcopy(resolved.get("hidden_vector") or {})
    em = hmeta
    dtype_name = str(em.get("dtype") or "float32")
    dtype = getattr(torch, dtype_name, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        dtype = torch.float32
        dtype_name = "float32"
    coords_before_pr = project_vectors(basis, base_vec.reshape(1, -1))
    coords_before = coords_before_pr["coordinates"][0]
    delta_hidden = inverse_projection_delta(basis, delta_projected)
    delta_t = delta_hidden.to(torch.float64)
    vec_new_f64 = base_vec.to(torch.float64) + delta_t
    vec_new_cast = vec_new_f64.to(dtype)
    cast_back = vec_new_cast.to(torch.float64)
    cast_err = cast_back - vec_new_f64
    cast_err_max = float(torch.max(torch.abs(cast_err)).item()) if int(cast_err.numel()) else 0.0
    coords_after_pr = project_vectors(basis, cast_back.reshape(1, -1))
    coords_after = coords_after_pr["coordinates"][0]
    requested_target = coords_before + torch.tensor(delta_projected, dtype=torch.float64)
    achieved_delta = coords_after - coords_before
    delta_err_vec = achieved_delta - torch.tensor(delta_projected, dtype=torch.float64)
    delta_err_norm = float(torch.linalg.vector_norm(delta_err_vec).item())
    err_before = float(coords_before_pr["projection_error_norm"][0].item())
    err_after = float(coords_after_pr["projection_error_norm"][0].item())
    orth = torch.linalg.vector_norm(delta_hidden).item()
    approx_note = (
        "CONSTRAINED APPROXIMATION: the 3D projection is not invertible. This edit changes only the three components along the projection axes "
        "(minimal-norm hidden delta) and holds the orthogonal complement fixed; it does not specify a unique inverse projection. "
        + (f"The hidden vector is cast to {dtype_name}, so the achieved projected delta differs from the request by {delta_err_norm:.3e}." if delta_err_norm > 0 else "No dtype cast error occurred.")
    )
    target_info = {
        "point_id": resolved["id"], "kind": resolved["kind"], "source": resolved["source"],
        "token_id": resolved["token_id"], "token_text": resolved["token_text"], "token_piece": resolved["token_piece"],
        "token_uid": resolved["token_uid"], "token_index": resolved["token_index"],
        "slot": resolved["slot"], "slot_id": resolved["slot_id"],
        "source_layer": resolved["source_layer"], "occurrence": resolved["occurrence"],
        "hidden_vector": hmeta,
        "provenance": "recorded_pass_replay",
    }
    em_full = resolved.get("event_meta") or {}
    target_rule = {
        "kind": resolved["kind"], "source": resolved["source"],
        "token_id": int(resolved["token_id"]), "token_text": resolved["token_text"], "token_piece": resolved["token_piece"],
        "token_uid": int(resolved["token_uid"]), "token_index": int(resolved["token_index"]),
        "slot": int(resolved["slot"]), "slot_id": str(resolved["slot_id"]),
        "source_layer": int(resolved["source_layer"]), "occurrence": int(resolved["occurrence"]),
        "operation": str(em_full.get("operation") or resolved["kind"]),
        "slot": int(em_full.get("slot", resolved["slot"])),
        "event_index": int(em_full.get("event_index", -1)),
        "event_fingerprint": em_full.get("fingerprint"),
        "event_address": em_full.get("address"),
        "shape": list(em_full.get("shape") or []),
        "axes": list(em_full.get("axes") or []),
        "dtype": dtype_name,
        "token_uids": [int(u) for u in (em_full.get("token_uids") or [])],
        "uid": int(resolved["token_uid"]),
        "row_index": int(em_full.get("token_row_index", -1)),
        "token_uids_row_match": True,
    }
    target_rule["slot_id"] = str(resolved["slot_id"])
    # For embed slot_id is "embed" while slot from event is -1; keep event slot authoritative for matching.
    target_rule["slot"] = int(em_full.get("slot", resolved["slot"]))
    rule = {
        "kind": "inverse_projection",
        "label": f"inverse-projection Δ {tuple(round(x, 4) for x in delta_projected)} -> {resolved['kind']} uid {resolved['token_uid']} slot {resolved['slot']}",
        "basis_id": frozen_id,
        "target": target_rule,
        "delta_projected": delta_projected,
        "delta_hidden": [float(x) for x in delta_hidden.tolist()],
        "delta_hidden_exact": [repr(float(x)) for x in delta_hidden.tolist()],
        "constrained_approximation": True,
        "approximation_note": approx_note,
        "achieved_delta_error": delta_err_norm,
        "cast_dtype": dtype_name,
    }
    ws_summary = ws.summary() if ws is not None else GeometryWorkspaceIsolated.inactive_summary(control_id=control_id, session=session, model=model)
    basis_pub = copy.deepcopy(pub)
    basis_pub["compatible"] = True
    basis_pub["compatibility"] = copy.deepcopy(compatibility)
    binding = Vo._binding(rec, session, history, "geometry_edit_preview")
    binding["scope"] = copy.deepcopy(scope)
    body = {
        "schema": GEOMETRY3D_SCHEMA,
        "version": GEOMETRY3D_VERSION,
        "ok": True,
        "action": "preview_edit",
        "accepted": False,
        "read_only_preview": True,
        "explicit_commit_required": True,
        "isolated": True,
        "parent_untouched": True,
        **binding,
        "provenance": "recorded_pass_replay",
        "baseline_separate_from_forecast": True,
        "target": target_info,
        "basis": basis_pub,
        "edit": {
            "kind": "inverse_projection",
            "delta_projected": delta_projected,
            "delta_hidden": [float(x) for x in delta_hidden.tolist()],
            "delta_hidden_exact": [repr(float(x)) for x in delta_hidden.tolist()],
            "delta_hidden_norm": orth,
            "projected_before": [float(x) for x in coords_before.tolist()],
            "projected_before_exact": [repr(float(x)) for x in coords_before.tolist()],
            "requested_target_projected": [float(x) for x in requested_target.tolist()],
            "achieved_after_projected": [float(x) for x in coords_after.tolist()],
            "achieved_after_exact": [repr(float(x)) for x in coords_after.tolist()],
            "achieved_delta_projected": [float(x) for x in achieved_delta.tolist()],
            "projected_delta_error": [float(x) for x in delta_err_vec.tolist()],
            "projected_delta_error_norm": delta_err_norm,
            "cast_dtype": dtype_name,
            "cast_max_abs_error": cast_err_max,
            "projection_error_before": err_before,
            "projection_error_after": err_after,
            "orthogonal_complement_held_fixed": True,
            "constrained_approximation": True,
            "approximation_note": approx_note,
            "formula": "x_new = x_recorded + Σ_i delta_projected[i] · axis_i(V) ; cast to event dtype; coords_new = project_basis(x_new)",
        },
        "approximation": {
            "is_approximation": True,
            "kind": "constrained_inverse_projection",
            "constrained": True,
            "orthogonal_complement_held_fixed": True,
            "note": approx_note,
            "why": "proj: R^d -> R^3 has a (d-3)-dimensional kernel; many hidden vectors map to the same 3D coordinate. Holding the orthogonal complement fixed and moving only along the three basis axes is a constrained approximation, not a unique inverse.",
        },
        "workspace": copy.deepcopy(ws_summary),
        "workspace_revision": int(ws_summary.get("revision", 0)),
        "replay": copy.deepcopy(baseline_replay),
        "warnings": [
            "Inverse-projection edit preview is read-only and isolated; nothing is committed or applied to the live parent session/cache/interventions/RNG.",
            approx_note,
        ],
        "labels": {
            "approximation": approx_note,
            "isolation": "preview only computes the constrained hidden-space delta and projected diagnostics; apply commits an isolated workspace rule that only affects a bounded forecast replay clone",
            "forecast": "after apply, displayed hidden points are an explicit isolated intervention forecast while recorded baseline coordinates remain separate",
            "cast": "hidden tensors in this model are stored in the recorded event dtype; the requested double-precision delta is cast to that dtype before the forecast replay, and the resulting projected delta error is reported",
        },
    }
    plan_out = {"rule": rule, "target_info": target_info, "preview_body": body}
    return body, plan_out


def _workspace_public_entry(rule: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": rule.get("id"),
        "kind": "inverse_projection",
        "label": rule.get("label"),
        "basis_id": rule.get("basis_id"),
        "target": copy.deepcopy(rule.get("target")),
        "delta_projected": copy.deepcopy(rule.get("delta_projected")),
        "constrained_approximation": True,
        "approximation": "constrained approximation: only the projection axes change; orthogonal complement held fixed",
    }


class GeometryWorkspaceIsolated:
    """Isolated inverse-projection workspace rules (never mutates the live parent session)."""

    def __init__(self, *, control_id: str, session: Any, model: Any):
        self.control_id = str(control_id)
        self.s = session
        self.m = model
        self.workspace_id = f"geomws-{self.control_id}"
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self._rules: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @staticmethod
    def inactive_summary(*, control_id: str, session: Any, model: Any) -> dict[str, Any]:
        return {
            "schema": GEOMETRY3D_SCHEMA, "version": GEOMETRY3D_VERSION,
            "workspace_id": f"geomws-{control_id}", "mode": "control_isolated_virtual",
            "revision": 0, "seq": 0, "active": False, "entries": [], "undo_count": 0,
            "parent": {
                "kind": "control", "control_id": control_id, "run_id": getattr(session, "run_id", None),
                "branch": getattr(session, "branch", None), "session_revision": int(getattr(session, "revision", 0)),
                "compute_revision": int(getattr(session, "compute_revision", 0)),
                "model_version": int(getattr(model, "version", 0)), "parent_untouched": True,
            },
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "isolated geometry workspace: inverse-projection edit rules affect only explicit bounded forecast replays; live session, cache, interventions, weights, revisions and RNG are never mutated",
                "approximation": "inverse-projection edits are constrained approximations (only projection axes change; orthogonal complement held fixed)",
            },
        }

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": GEOMETRY3D_SCHEMA, "version": GEOMETRY3D_VERSION,
            "workspace_id": self.workspace_id, "mode": "control_isolated_virtual",
            "revision": int(self.revision), "seq": int(self.seq),
            "active": bool(self.entries), "entries": copy.deepcopy(self.entries),
            "undo_count": len(self.undo_stack),
            "parent": {
                "kind": "control", "control_id": self.control_id, "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None), "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)), "parent_untouched": True,
            },
            "updated_at": self.updated_at, "last_action": self.last_action,
            "labels": {
                "isolation": "isolated geometry workspace: inverse-projection edit rules affect only explicit bounded forecast replays; live session, cache, interventions, weights, revisions and RNG are never mutated",
                "approximation": "inverse-projection edits are constrained approximations: only the three projection-axis components change (minimal-norm delta) and the orthogonal complement is held fixed",
                "forecast": "when rules are active, displayed hidden points are an explicit isolated intervention forecast; recorded baseline values stay separate",
            },
        }

    def rules(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for r in self._rules]

    def apply_rule(self, rule: Mapping[str, Any], *, command_id: str) -> dict[str, Any]:
        if len(self._rules) >= MAX_EDIT_RULES:
            raise _err("oversized", f"geometry workspace already holds {len(self._rules)} rules (max {MAX_EDIT_RULES}); undo or reset first", status=413, reason="geometry_rules_budget", max_rules=MAX_EDIT_RULES)
        self.seq += 1
        rule_copy = copy.deepcopy(dict(rule))
        rule_copy["id"] = f"geom-rule-{self.seq}"
        self._rules.append(rule_copy)
        entry = _workspace_public_entry(rule_copy)
        self.entries.append(entry)
        self.undo_stack.append(copy.deepcopy(rule_copy))
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        return {
            "action": "apply_edit", "accepted": True, "entry": copy.deepcopy(entry), "rule_id": rule_copy["id"],
            "committed": {
                "scope": "isolated_virtual", "rule_id": rule_copy["id"], "kind": "inverse_projection",
                "constrained_approximation": True, "parent_untouched": True, "virtual_override": True,
                "live_branch_mutated": False, "live_cache_mutated": False,
            },
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "command": {"id": command_id},
            "parent_untouched": True, "isolated": True,
            "labels": {
                "committed": "rule stored only in the isolated geometry workspace; the next geometry view computes an explicit separate intervention forecast and keeps recorded baseline values separate",
            },
        }

    def undo(self, *, command_id: str) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated geometry workspace", status=409, reason="undo_empty")
        rule = self.undo_stack.pop()
        rid = rule.get("id")
        self._rules = [r for r in self._rules if r.get("id") != rid]
        self.entries = [e for e in self.entries if e.get("id") != rid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": GEOMETRY3D_SCHEMA, "version": GEOMETRY3D_VERSION, "ok": True,
            "action": "undo", "accepted": True,
            "reverted": {"rule_id": rid, "kind": "inverse_projection", "restored": True},
            "parent_untouched": True, "isolated": True,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or self._rules)
        self._rules.clear()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": GEOMETRY3D_SCHEMA, "version": GEOMETRY3D_VERSION, "ok": True,
            "action": "reset", "accepted": True, "changed": bool(changed),
            "parent_untouched": True, "isolated": True,
            "workspace": self.summary(), "workspace_revision": int(self.revision),
            "command": {"id": command_id},
        }
