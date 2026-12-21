"""Ticket 20 · audit every KV-cache read, write, invalidation and rebuild.

Authoritative model math and tensor storage stay in Python (``session.KVCache``,
``runner.PendingPass`` and the real forward pass).  This module derives a
revision-bound timeline, storage indexes, exact byte accounting, cached-decode
vs fresh-recompute parity, attention-column-to-storage links, isolated previews
and live cache mutations.  Nothing here mutates the live session for an
``inspect`` or ``preview`` call; live commands are explicit and atomic.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict
from typing import Any, Mapping

import torch

from . import history as H

CACHE_SCHEMA = "glassbox.v2.cache"
CACHE_VERSION = 1
PARITY_TOL = 1e-4
MAX_IMPLANT_TOKENS = 512


class CacheError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> CacheError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return CacheError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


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


def _jnum(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _cache_bytes_layout(c: Any) -> dict[str, int]:
    n_layers = int(getattr(c, "n_layers", len(getattr(c, "K", []) or [])))
    hkv = int(getattr(c, "Hkv", 0) or 0)
    dh = int(getattr(c, "dh", 0) or 0)
    elem = 4
    K = getattr(c, "K", []) or []
    if K and isinstance(K[0], torch.Tensor) and K[0].numel():
        elem = int(K[0].element_size())
    per_head = int(n_layers * 2 * dh * elem)
    per_slot = int(per_head * hkv)
    return {"element_bytes": elem, "per_head_bytes": per_head, "per_slot_bytes": per_slot, "n_layers": n_layers, "kv_heads": hkv, "d_head": dh}


def _kv_tensors(c: Any):
    if not len(getattr(c, "K", []) or []):
        return None, None
    try:
        K = torch.stack([k.detach().float() for k in c.K], dim=0)  # [L, Hkv, S, dh]
        V = torch.stack([v.detach().float() for v in c.V], dim=0)
        return K, V
    except Exception:
        return None, None


def _slot_fingerprints(c: Any) -> list[str]:
    out = []
    n = len(getattr(c, "meta", []) or [])
    for j in range(n):
        h = hashlib.sha256()
        for k in c.K:
            t = k[:, j].detach().to("cpu").contiguous()
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        for v in c.V:
            t = v[:, j].detach().to("cpu").contiguous()
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        out.append(h.hexdigest()[:16])
    return out


def clone_session(s: Any):
    snap = H.session_snapshot(s)
    clone = H.clone_session_from_snapshot(s.m, s.tok, snap)
    return clone


def session_brief(s: Any) -> dict[str, Any]:
    c = s.cache
    lay = _cache_bytes_layout(c)
    return {
        "session_revision": int(s.revision),
        "compute_revision": int(s.compute_revision),
        "sequence": s.sequence_fingerprint(),
        "model_version": int(getattr(s.m, "version", 0)),
        "policy": str(s.policy),
        "slots": len(c.meta),
        "bytes": int(c.nbytes()),
        "hits": int(c.hits),
        "misses": int(c.misses),
        "version": int(c.version),
        "context_length": len(s.ctx),
        "layout": lay,
    }


def fresh_reference(s: Any, *, capture_pattern: bool = False) -> dict[str, Any]:
    """Authoritative full recomputation over current context (never uses cache)."""
    ctx = s.ctx
    T = len(ctx)
    if T == 0:
        return {
            "available": False, "empty": True, "reason": "empty_context", "logits": None,
            "K": None, "V": None, "pattern": None, "order": list(s.m.order()), "ms": 0.0,
            "context_length": 0, "uids": [], "positions": [],
        }
    order = list(s.m.order())
    cap: dict[str, dict] = {"k": {}, "v": {}}
    if capture_pattern:
        cap["pattern"] = {}
    hook = s.make_hook(range(T), list(range(T)), capture=cap)
    ids = torch.tensor([[int(t["id"]) for t in ctx]])
    pos = torch.tensor([s.eff_pos(i) for i in range(T)])
    kvis = torch.tensor([not bool(t.get("hidden")) for t in ctx], dtype=torch.bool)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = s.m.forward(ids, pos, key_visible=kvis, hook=hook, logits="last")
    ms = (time.perf_counter() - t0) * 1000.0
    logits = out.logits[0, -1].detach().float().clone() if out.logits is not None else None
    K = V = pattern = None
    if order and all(slot in cap["k"] for slot in range(len(order))):
        K = torch.stack([cap["k"][slot].detach().float().clone() for slot in range(len(order))], dim=0)  # [L,T,Hkv,dh]
        V = torch.stack([cap["v"][slot].detach().float().clone() for slot in range(len(order))], dim=0)
    if capture_pattern and order and all(slot in cap["pattern"] for slot in range(len(order))):
        pattern = torch.stack([cap["pattern"][slot].detach().float().clone() for slot in range(len(order))], dim=0)
    return {
        "available": True,
        "empty": False,
        "reason": None,
        "logits": logits,
        "K": K,
        "V": V,
        "pattern": pattern,
        "order": order,
        "ms": ms,
        "context_length": T,
        "uids": [int(t["uid"]) for t in ctx],
        "positions": [s.eff_pos(i) for i in range(T)],
    }


def cached_decode_path(s: Any) -> dict[str, Any]:
    """Run the next real cached decode on an isolated session clone.

    Uses ``Session.start_pending`` / ``PendingPass`` (same commit semantics,
    hit/miss counters and staged->committed boundary) without touching the live
    session, cache, revision or RNG.
    """
    if not s.ctx:
        return {"available": False, "reason": "empty_context", "logits": None}
    clone = clone_session(s)
    lay = _cache_bytes_layout(clone.cache)
    with clone.lock:
        plan = clone.pending_plan()
        slots_before = len(clone.cache.meta)
        bytes_before = int(clone.cache.nbytes())
        t0 = time.perf_counter()
        try:
            p = clone.start_pending()
            pending_indices = list(p.pending)
            hits_delta = int(p._hits_delta)
            misses_delta = int(p._misses_delta)
            recompute_slot = p._recompute_slot
            with torch.no_grad():
                out = p.run()
        except Exception as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "logits": None}
        ms = (time.perf_counter() - t0) * 1000.0
        logits = out.logits[0, -1].detach().float().clone() if out.logits is not None else None
        ctx = s.ctx
        pending_tokens = [
            {
                "index": int(i),
                "uid": int(ctx[i]["uid"]),
                "id": int(ctx[i]["id"]),
                "text": _tok_text(s.tok, int(ctx[i]["id"])),
                "pos": s.eff_pos(int(i)),
                "hidden": bool(ctx[i].get("hidden")),
                "src": ctx[i].get("src"),
            }
            for i in pending_indices
            if 0 <= i < len(ctx)
        ]
        bytes_read = max(0, slots_before - (1 if recompute_slot is not None else 0)) * int(lay["per_slot_bytes"])
        bytes_written = len(pending_indices) * int(lay["per_slot_bytes"])
        return {
            "available": True,
            "reason": None,
            "logits": logits,
            "ms": ms,
            "tokens_processed": len(pending_indices),
            "tokens_reused": int(hits_delta),
            "hits_delta": hits_delta,
            "misses_delta": misses_delta,
            "recompute_slot": recompute_slot,
            "pending_indices": pending_indices,
            "pending_tokens": pending_tokens,
            "slots_before": slots_before,
            "slots_after": len(clone.cache.meta),
            "bytes_before": bytes_before,
            "bytes_after": int(clone.cache.nbytes()),
            "bytes_read": int(bytes_read),
            "bytes_written": int(bytes_written),
            "cache_version_before": int(s.cache.version),
            "cache_version_after": int(clone.cache.version),
            "events_added": len(getattr(clone.cache, "log", []) or []),
            "plan_pending": list(plan.get("pending", [])),
            "source": "isolated session clone · real PendingPass",
        }


def _logit_summary(logits: torch.Tensor | None, tok: Any) -> dict[str, Any] | None:
    if logits is None:
        return None
    lf = logits.detach().float().reshape(-1)
    if lf.numel() == 0:
        return None
    p = torch.softmax(lf, -1)
    topv, topi = torch.topk(p, min(5, p.numel()))
    top1 = int(topi[0].item())
    return {
        "top1_id": top1,
        "top1_text": _tok_text(tok, top1),
        "top1_prob": float(topv[0].item()),
        "top5": [
            {"id": int(i), "text": _tok_text(tok, int(i)), "p": float(v)}
            for v, i in zip(topv.tolist(), topi.tolist())
        ],
    }


def compare_logits(a: torch.Tensor | None, b: torch.Tensor | None, tok: Any, *, label_a: str, label_b: str) -> dict[str, Any]:
    if a is None or b is None:
        return {"available": False, "reason": "logits_unavailable", "label_a": label_a, "label_b": label_b}
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.shape != bf.shape or af.numel() == 0:
        return {"available": False, "reason": "shape_mismatch", "label_a": label_a, "label_b": label_b}
    d = (af - bf).abs()
    sa = _logit_summary(af, tok)
    sb = _logit_summary(bf, tok)
    rel = float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))
    max_abs = float(d.max().item())
    return {
        "available": True,
        "label_a": label_a,
        "label_b": label_b,
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(d.mean().item()),
        "rel_l2_diff": rel,
        "parity_matches": bool(max_abs <= PARITY_TOL),
        "tolerance": PARITY_TOL,
        "top1_match": bool(sa and sb and sa["top1_id"] == sb["top1_id"]),
        "top1_prob_diff": abs(float((sa or {}).get("top1_prob", 0.0)) - float((sb or {}).get("top1_prob", 0.0))) if sa and sb else None,
        "a": sa,
        "b": sb,
        "labels": {"kind": "derived comparison of authoritative Python logits", "bits": "float32", "source_a": label_a, "source_b": label_b},
    }


def evaluate_paths(s: Any, *, fresh: dict[str, Any] | None = None, cached: dict[str, Any] | None = None) -> dict[str, Any]:
    if fresh is None:
        fresh = fresh_reference(s)
    if cached is None:
        cached = cached_decode_path(s)
    lay = _cache_bytes_layout(s.cache)
    ctx_len = len(s.ctx)
    fresh_logits = fresh.get("logits") if isinstance(fresh, Mapping) else None
    cached_logits = cached.get("logits") if isinstance(cached, Mapping) else None
    comparison = compare_logits(cached_logits, fresh_logits, s.tok, label_a="cached decode (committed cache + pending)", label_b="fresh full recompute (no cache)")
    cost = {
        "cached_path": {
            "tokens_processed": cached.get("tokens_processed") if cached.get("available") else None,
            "tokens_reused_from_cache": cached.get("tokens_reused") if cached.get("available") else None,
            "hits_delta": cached.get("hits_delta"),
            "misses_delta": cached.get("misses_delta"),
            "ms_forward": _jnum(cached.get("ms")),
            "bytes_read": cached.get("bytes_read"),
            "bytes_written": cached.get("bytes_written"),
            "slots_before": cached.get("slots_before"),
            "slots_after": cached.get("slots_after"),
            "recompute_slot": cached.get("recompute_slot"),
            "pending_count": len(cached.get("pending_indices") or []) if cached.get("available") else None,
        },
        "full_recompute": {
            "tokens_processed": ctx_len,
            "tokens_reused_from_cache": 0,
            "ms_forward": _jnum(fresh.get("ms")),
            "bytes_written_if_materialized": int(ctx_len * int(lay["per_slot_bytes"])),
        },
        "saved": {
            "tokens_not_recomputed": max(0, ctx_len - int(cached.get("tokens_processed", ctx_len) or 0)) if cached.get("available") else None,
            "ms_saved": _jnum(float(fresh.get("ms") or 0.0) - float(cached.get("ms") or 0.0)) if cached.get("available") and fresh.get("available") else None,
        },
        "labels": {"kind": "derived timing/byte metadata; model logits are computed in Python", "timing": "single machine run; informational, not deterministic"},
    }
    return {
        "available": bool(fresh.get("available") and cached.get("available")),
        "cost": cost,
        "output_change": comparison,
        "fresh": {"available": bool(fresh.get("available")), "ms": _jnum(fresh.get("ms")), "context_length": fresh.get("context_length"), "logits": _logit_summary(fresh_logits, s.tok)},
        "cached": {"available": bool(cached.get("available")), "reason": cached.get("reason"), "pending_tokens": cached.get("pending_tokens") if cached.get("available") else None},
        "fresh_reference": fresh,
        "cached_path": cached,
    }


def _meta_dependency(mt: Mapping[str, Any], s: Any) -> dict[str, Any]:
    wr = mt.get("write_revision")
    wc = mt.get("write_compute_revision")
    wm = mt.get("write_model_version")
    current_c = int(s.compute_revision)
    current_r = int(s.revision)
    causes = []
    if mt.get("ghost"):
        causes.append("ghost_context_missing")
    if mt.get("stale"):
        causes.append("stale_flagged")
    if mt.get("disabled"):
        causes.append("masked")
    if wc is not None and int(wc) != current_c:
        causes.append("compute_revision_changed")
    if wm is not None and int(wm) != int(getattr(s.m, "version", 0)):
        causes.append("model_version_changed")
    return {
        "write_revision": int(wr) if wr is not None else None,
        "write_compute_revision": int(wc) if wc is not None else None,
        "write_model_version": int(wm) if wm is not None else None,
        "current_session_revision": current_r,
        "current_compute_revision": current_c,
        "current_model_version": int(getattr(s.m, "version", 0)),
        "edited_revision": int(mt["edited_revision"]) if mt.get("edited_revision") is not None else None,
        "label": f"r{wr}/c{wc}" if wr is not None and wc is not None else "legacy/unrecorded",
        "current_label": f"r{current_r}/c{current_c}",
        "matches_current_compute": bool((wc is None or int(wc) == current_c) and not mt.get("stale") and not mt.get("ghost")),
        "mismatch_causes": causes,
    }


def _render_events(c: Any) -> list[dict[str, Any]]:
    out = []
    for ev in list(getattr(c, "log", []) or []):
        try:
            out.append(copy.deepcopy(ev))
        except Exception:
            out.append({"seq": ev.get("seq"), "op": str(ev.get("op"))})
    return out


def _stale_summary(s: Any) -> dict[str, Any]:
    c = s.cache
    meta = c.meta
    deliberate = [j for j, mt in enumerate(meta) if mt.get("deliberate_stale")]
    stale = [j for j, mt in enumerate(meta) if mt.get("stale")]
    ghost = [j for j, mt in enumerate(meta) if mt.get("ghost")]
    edited = [j for j, mt in enumerate(meta) if mt.get("edited")]
    disabled = [j for j, mt in enumerate(meta) if mt.get("disabled")]
    hidden_uids = {int(t["uid"]) for t in s.ctx if t.get("hidden")}
    hidden = [j for j, mt in enumerate(meta) if int(mt.get("uid", 0)) in hidden_uids]
    active = bool(str(s.policy) == "keep" or deliberate or stale or ghost)
    return {
        "active": active,
        "policy": str(s.policy),
        "deliberate_stale_slots": deliberate,
        "stale_slots": stale,
        "ghost_slots": ghost,
        "edited_slots": edited,
        "masked_slots": disabled,
        "hidden_source_slots": hidden,
        "warning": (
            "Deliberate stale mode active: cached K/V no longer matches the current context or was intentionally mutated. "
            "The model will read these values until you return to fresh (rebuild from context)."
            if active else None
        ),
        "return_to_fresh_op": "return_to_fresh" if active else None,
    }


def _build_slots(s: Any, fresh: Mapping[str, Any] | None, *, params: Mapping[str, Any], pending_pass: Any = None) -> dict[str, Any]:
    c = s.cache
    meta = c.meta
    n = len(meta)
    lay = _cache_bytes_layout(c)
    K, V = _kv_tensors(c)
    order = list(s.m.order())
    ctx = s.ctx
    uid_to_idx = {}
    for i, t in enumerate(ctx):
        uid_to_idx.setdefault(int(t["uid"]), i)
    hidden_uids = {int(t["uid"]) for t in ctx if t.get("hidden")}
    Kf = fresh.get("K") if isinstance(fresh, Mapping) else None
    Vf = fresh.get("V") if isinstance(fresh, Mapping) else None
    fresh_uid_to_idx = {int(u): i for i, u in enumerate((fresh or {}).get("uids") or [])} if isinstance(fresh, Mapping) else {}
    H = int(getattr(s.m, "H", 0) or 0)
    Hkv = int(getattr(s.m, "Hkv", 0) or 0)
    rep = max(1, H // Hkv) if Hkv else 1
    slots = []
    kn_mean = vn_mean = None
    if K is not None and n > 0:
        kn_mean = K.norm(dim=-1).mean(dim=0)  # [Hkv, S]
        vn_mean = V.norm(dim=-1).mean(dim=0)
    total_bytes = int(c.nbytes())
    for j, mt in enumerate(meta):
        uid = int(mt.get("uid", 0))
        tid = int(mt.get("id", -1))
        ctx_idx = uid_to_idx.get(uid)
        hidden = bool(uid in hidden_uids)
        disabled = bool(mt.get("disabled"))
        ghost = bool(mt.get("ghost"))
        stale = bool(mt.get("stale"))
        edited = bool(mt.get("edited"))
        implanted = bool(mt.get("implanted"))
        copied_from = mt.get("copied_from_slot")
        reasons = []
        if disabled:
            reasons.append("masked")
        if hidden:
            reasons.append("hidden_in_context")
        if ghost:
            reasons.append("ghost")
        if stale:
            reasons.append("stale")
        if edited:
            reasons.append("edited")
        if implanted:
            reasons.append("implanted")
        primary = (
            "masked" if disabled else "hidden" if hidden else "ghost" if ghost else "stale" if stale
            else "copied" if copied_from is not None else "edited" if edited else "pending" if ctx_idx is None else "clean"
        )
        heads = []
        slot_delta_vals = []
        fresh_idx = fresh_uid_to_idx.get(uid) if (fresh and not ghost) else None
        for h in range(Hkv):
            kh = vh = fk_mean = fv_mean = None
            fk_delta = fv_delta = None
            fdelta_max = None
            if kn_mean is not None:
                kh = float(kn_mean[h, j].item()) if h < kn_mean.shape[0] else None
                vh = float(vn_mean[h, j].item()) if h < vn_mean.shape[0] else None
            if Kf is not None and Vf is not None and K is not None and fresh_idx is not None and fresh_idx < Kf.shape[1]:
                fk = Kf[:, fresh_idx, h, :].float()  # [L,dh]
                fv = Vf[:, fresh_idx, h, :].float()
                ck = K[:, h, j, :].float()  # [L,dh]
                cv = V[:, h, j, :].float()
                fk_mean = float(fk.norm(dim=-1).mean().item())
                fv_mean = float(fv.norm(dim=-1).mean().item())
                den_k = fk.norm(dim=-1).clamp_min(1e-6)
                den_v = fv.norm(dim=-1).clamp_min(1e-6)
                krel = (fk - ck).norm(dim=-1) / den_k
                vrel = (fv - cv).norm(dim=-1) / den_v
                fk_delta = float(krel.mean().item())
                fv_delta = float(vrel.mean().item())
                fdelta_max = float(torch.maximum(krel, vrel).max().item())
                slot_delta_vals.extend([fk_delta, fv_delta])
            heads.append({
                "kv_head": h,
                "shared_query_heads": list(range(h * rep, (h + 1) * rep)),
                "share_count": rep,
                "bytes": int(lay["per_head_bytes"]),
                "k_norm_mean": kh,
                "v_norm_mean": vh,
                "fresh_k_norm_mean": fk_mean,
                "fresh_v_norm_mean": fv_mean,
                "fresh_k_delta": fk_delta,
                "fresh_v_delta": fv_delta,
                "fresh_delta_max": fdelta_max,
                "fresh_comparable": bool(fk_delta is not None),
            })
        slot = {
            "slot": j,
            "kv_heads": heads,
            "uid": uid,
            "source_uid": int(mt.get("source_uid", uid)),
            "id": tid,
            "text": _tok_text(s.tok, tid) if tid >= 0 else "",
            "piece": _tok_piece(s.tok, tid) if tid >= 0 else "",
            "pos": _jnum(mt.get("pos")),
            "context_index": ctx_idx,
            "current_pos": s.eff_pos(ctx_idx) if ctx_idx is not None else None,
            "position_matches": bool(ctx_idx is not None and s.eff_pos(ctx_idx) == mt.get("pos")),
            "state": primary,
            "states": reasons,
            "ghost": ghost,
            "stale": stale,
            "disabled": disabled,
            "edited": edited,
            "hidden": hidden,
            "implanted": implanted,
            "copied_from_slot": int(copied_from) if copied_from is not None else None,
            "origin": mt.get("origin") or ("implant" if implanted else "legacy"),
            "visible": bool(not disabled and not hidden),
            "visibility": {"past_visible": bool(not disabled and not hidden), "reasons": reasons},
            "bytes": int(lay["per_slot_bytes"]),
            "head_bytes": int(lay["per_head_bytes"]),
            "dependency": _meta_dependency(mt, s),
            "stale_revision": mt.get("stale_revision"),
            "fresh_delta_mean": float(sum(slot_delta_vals) / len(slot_delta_vals)) if slot_delta_vals else None,
            "fresh_delta_max": float(max(slot_delta_vals)) if slot_delta_vals else None,
        }
        if ctx_idx is not None and ctx_idx < len(ctx):
            slot["context_uid"] = int(ctx[ctx_idx]["uid"])
            slot["context_hidden"] = bool(ctx[ctx_idx].get("hidden"))
        slots.append(slot)
    return {"slots": slots, "layout": lay, "order": order, "total_bytes": total_bytes}


def _pending_and_staged(s: Any, pending_pass: Any = None) -> dict[str, Any]:
    c = s.cache
    lay = _cache_bytes_layout(c)
    plan = s.pending_plan() if s.ctx else {"pending": [], "tokens": [], "recompute_slot": None, "hits_delta": 0, "misses_delta": 0, "cache_len": len(c.meta), "effective_cache_len": 0}
    pending_rows = []
    for i in plan.get("pending", []):
        if 0 <= int(i) < len(s.ctx):
            t = s.ctx[int(i)]
            pending_rows.append({
                "context_index": int(i), "uid": int(t["uid"]), "id": int(t["id"]),
                "text": _tok_text(s.tok, int(t["id"])), "pos": s.eff_pos(int(i)),
                "hidden": bool(t.get("hidden")), "src": t.get("src"), "state": "pending",
                "bytes_if_committed": int(lay["per_slot_bytes"]),
            })
    staged = None
    if pending_pass is not None:
        try:
            staged = pending_pass.staged_cache_view()
        except Exception as exc:
            staged = {"active": False, "error": f"{type(exc).__name__}: {exc}"}
    recompute_slot = plan.get("recompute_slot")
    projected_slots = len(c.meta) - (1 if recompute_slot is not None else 0) + len(plan.get("pending", []))
    projected_bytes = max(0, projected_slots) * int(lay["per_slot_bytes"])
    return {
        "plan": {
            "pending_indices": list(plan.get("pending", [])),
            "pending_count": len(plan.get("pending", [])),
            "hits_delta": int(plan.get("hits_delta", 0)),
            "misses_delta": int(plan.get("misses_delta", 0)),
            "recompute_slot": recompute_slot,
            "recompute_uid": plan.get("recompute_uid"),
            "cache_len": int(plan.get("cache_len", len(c.meta))),
            "effective_cache_len": int(plan.get("effective_cache_len", 0)),
        },
        "tokens": pending_rows,
        "staged": staged,
        "projected_slots_after_commit": int(projected_slots),
        "projected_bytes_after_commit": int(projected_bytes),
        "staged_bytes": int((staged or {}).get("staged_bytes", 0)) if isinstance(staged, Mapping) else 0,
        "committed_bytes": int(c.nbytes()),
        "labels": {
            "committed": "committed K/V tensors in KVCache.K / KVCache.V (counted in nbytes())",
            "pending": "context tokens not yet committed to cache slots; listed with expected storage cost only",
            "staged": "private K/V tensors captured by a suspended PendingPass after real k/v hooks; discarded on abort/invalidate and committed only at pass completion",
        },
    }


def cell(s: Any, slot: int, layer_slot: int, kv_head: int, *, fresh: Mapping[str, Any] | None = None) -> dict[str, Any]:
    c = s.cache
    try:
        slot, layer_slot, kv_head = int(slot), int(layer_slot), int(kv_head)
    except Exception:
        raise _err("invalid_request", "slot, layer_slot and kv_head must be integers", reason="invalid_cell_coordinates")
    if not (0 <= slot < len(c.meta)):
        raise _err("not_found", f"cache slot {slot} does not exist (slots: {len(c.meta)})", status=404, reason="slot_out_of_range")
    if not (0 <= layer_slot < len(c.K)):
        raise _err("invalid_request", f"layer slot {layer_slot} outside 0..{len(c.K) - 1}", reason="layer_slot_out_of_range")
    if not (0 <= kv_head < int(c.Hkv)):
        raise _err("invalid_request", f"kv head {kv_head} outside 0..{int(c.Hkv) - 1}", reason="kv_head_out_of_range")
    mt = c.meta[slot]
    k = c.K[layer_slot][kv_head, slot].detach().float()
    v = c.V[layer_slot][kv_head, slot].detach().float()
    order = list(s.m.order())
    res = {
        "slot": slot, "layer_slot": layer_slot, "source_layer": int(order[layer_slot]) if layer_slot < len(order) else layer_slot,
        "kv_head": kv_head, "uid": int(mt.get("uid", 0)), "source_uid": int(mt.get("source_uid", mt.get("uid", 0))),
        "id": int(mt.get("id", -1)), "text": _tok_text(s.tok, int(mt.get("id", -1))), "pos": _jnum(mt.get("pos")),
        "state": "masked" if mt.get("disabled") else "hidden" if int(mt.get("uid", 0)) in {int(t["uid"]) for t in s.ctx if t.get("hidden")} else "ghost" if mt.get("ghost") else "stale" if mt.get("stale") else "edited" if mt.get("edited") else "clean",
        "k": k.tolist(), "v": v.tolist(), "k_norm": float(k.norm().item()), "v_norm": float(v.norm().item()),
        "bytes": int(k.numel() * k.element_size() + v.numel() * v.element_size()),
        "dependency": _meta_dependency(mt, s),
        "fresh_available": False,
        "labels": {"k": "committed KVCache.K tensor (post-hook, post-RoPE; float32)", "v": "committed KVCache.V tensor (float32)"},
    }
    if fresh is None:
        try:
            fresh = fresh_reference(s)
        except Exception:
            fresh = None
    if isinstance(fresh, Mapping) and fresh.get("available") and fresh.get("K") is not None and not mt.get("ghost"):
        uid = int(mt.get("uid", 0))
        uid_to_idx = {int(u): i for i, u in enumerate(fresh.get("uids") or [])}
        idx = uid_to_idx.get(uid)
        if idx is not None and layer_slot < fresh["K"].shape[0] and idx < fresh["K"].shape[1]:
            fk = fresh["K"][layer_slot, idx, kv_head, :].detach().float()
            fv = fresh["V"][layer_slot, idx, kv_head, :].detach().float()
            kerr = float(((fk - k).norm() / fk.norm().clamp_min(1e-6)).item())
            verr = float(((fv - v).norm() / fv.norm().clamp_min(1e-6)).item())
            res.update({
                "fresh_available": True,
                "fresh_k": fk.tolist(), "fresh_v": fv.tolist(),
                "fresh_k_norm": float(fk.norm().item()), "fresh_v_norm": float(fv.norm().item()),
                "k_err": kerr, "v_err": verr,
            })
    return res


def attention_columns(s: Any, layer_slot: int, query_token: int | None = None, query_head: int = 0, *, fresh: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Link each attention key column to its committed cache slot or pending row."""
    try:
        layer_slot = int(layer_slot)
        query_head = int(query_head)
    except Exception:
        raise _err("invalid_request", "layer_slot and query_head must be integers", reason="invalid_attention_coordinates")
    order = list(s.m.order())
    H = int(getattr(s.m, "H", 0) or 0)
    Hkv = int(getattr(s.m, "Hkv", 0) or 0)
    if not order:
        return {"available": False, "reason": "no_layers", "columns": []}
    if not (0 <= layer_slot < len(order)):
        raise _err("invalid_request", f"layer slot {layer_slot} outside 0..{len(order) - 1}", reason="layer_slot_out_of_range")
    if not (0 <= query_head < H):
        raise _err("invalid_request", f"query head {query_head} outside 0..{H - 1}", reason="query_head_out_of_range")
    rep = max(1, H // Hkv) if Hkv else 1
    kv_head = query_head // rep
    if not s.ctx:
        return {"available": False, "reason": "empty_context", "columns": [], "layer_slot": layer_slot, "query_head": query_head, "kv_head": kv_head}
    plan = s.pending_plan()
    pending = [int(i) for i in plan.get("pending", [])]
    T = len(s.ctx)
    if query_token is None:
        q = pending[-1] if pending else T - 1
    else:
        q = int(query_token)
    if not (0 <= q < T):
        raise _err("invalid_request", f"query token {q} outside 0..{T - 1}", reason="query_token_out_of_range")
    c = s.cache
    meta = list(c.meta)
    recompute_slot = plan.get("recompute_slot")
    uid_to_idx = {int(t["uid"]): i for i, t in enumerate(s.ctx)}
    hidden_uids = {int(t["uid"]) for t in s.ctx if t.get("hidden")}
    if q in pending:
        try:
            effective = [(orig, mt) for orig, mt in enumerate(meta) if orig != recompute_slot]
            S = len(effective)
            ids = torch.tensor([[int(s.ctx[i]["id"]) for i in pending]])
            pos = torch.tensor([s.eff_pos(i) for i in pending])
            kvis = torch.tensor([not bool(s.ctx[i].get("hidden")) for i in pending], dtype=torch.bool)
            key_cols = [None if mt.get("ghost") else uid_to_idx.get(int(mt["uid"])) for _, mt in effective] + pending
            cap = {"pattern": {}}
            hook = s.make_hook(pending, key_cols, capture=cap)
            if S:
                past_vis = torch.tensor([not mt.get("disabled") and int(mt.get("uid", 0)) not in hidden_uids for _, mt in effective], dtype=torch.bool)
                if recompute_slot is None:
                    pk = [k for k in c.K]
                    pv = [v for v in c.V]
                else:
                    pk = [torch.cat([k[:, :recompute_slot], k[:, recompute_slot + 1:]], dim=1) for k in c.K]
                    pv = [torch.cat([v[:, :recompute_slot], v[:, recompute_slot + 1:]], dim=1) for v in c.V]
            else:
                pk = pv = past_vis = None
            with torch.no_grad():
                s.m.forward(ids, pos, past_k=pk, past_v=pv, past_visible=past_vis, key_visible=kvis, hook=hook, logits="none")
            pattern = cap["pattern"].get(layer_slot)
            if pattern is None:
                return {"available": False, "reason": "pattern_missing", "columns": [], "layer_slot": layer_slot, "query_head": query_head, "kv_head": kv_head}
            pat = pattern  # make_hook capture strips batch -> [H, Tbatch, S+Tbatch]
            row = pending.index(q)
            cols = []
            for col, (orig, mt) in enumerate(effective):
                uid = int(mt.get("uid", 0))
                disabled = bool(mt.get("disabled"))
                hidden = bool(uid in hidden_uids) or bool(mt.get("ghost") and mt.get("uid") not in uid_to_idx)
                vis = bool(not disabled and uid not in hidden_uids)
                weights = [float(pat[h, row, col].item()) for h in range(H)]
                cols.append({
                    "column": col,
                    "storage_slot": int(orig),
                    "kind": "ghost" if mt.get("ghost") else "stale" if mt.get("stale") else "masked" if disabled else "committed",
                    "uid": uid,
                    "source_uid": int(mt.get("source_uid", uid)),
                    "id": int(mt.get("id", -1)),
                    "text": _tok_text(s.tok, int(mt.get("id", -1))),
                    "pos": _jnum(mt.get("pos")),
                    "context_index": uid_to_idx.get(uid),
                    "visible": vis,
                    "mask_reason": "disabled_slot" if disabled else "hidden_in_context" if uid in hidden_uids else "ghost_has_no_context_token" if mt.get("ghost") else None,
                    "weight": weights[query_head],
                    "weights_by_query_head": weights,
                    "shared_group_max_weight": max(weights[h] for h in range(H) if h // rep == kv_head),
                    "bytes": int(_cache_bytes_layout(c)["per_slot_bytes"]),
                })
            for k, idx in enumerate(pending):
                col = S + k
                t = s.ctx[idx]
                weights = [float(pat[h, row, col].item()) for h in range(H)]
                cols.append({
                    "column": col, "storage_slot": None, "kind": "pending", "uid": int(t["uid"]), "source_uid": int(t["uid"]),
                    "id": int(t["id"]), "text": _tok_text(s.tok, int(t["id"])), "pos": s.eff_pos(idx),
                    "context_index": idx, "visible": bool(not t.get("hidden") or idx == q),
                    "mask_reason": "hidden_in_context" if t.get("hidden") and idx != q else None,
                    "weight": weights[query_head], "weights_by_query_head": weights,
                    "shared_group_max_weight": max(weights[h] for h in range(H) if h // rep == kv_head),
                    "bytes_if_committed": int(_cache_bytes_layout(c)["per_slot_bytes"]),
                })
            return {
                "available": True,
                "mode": "cached_decode_forward",
                "label": "actual cached-decode forward over committed cache slots (effective K/V read order) + pending batch rows; weights are real softmax pattern values",
                "layer_slot": layer_slot, "source_layer": int(order[layer_slot]), "query_token": q,
                "query_head": query_head, "kv_head": kv_head, "query_row_in_pending": row,
                "columns": cols,
                "sum_weight": float(sum(col["weight"] for col in cols)),
                "storage_columns": S,
                "pending_columns": len(pending),
                "recompute_slot_excluded": recompute_slot,
            }
        except CacheError:
            raise
        except Exception as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "columns": [], "layer_slot": layer_slot, "query_head": query_head, "kv_head": kv_head}
    # Fallback: fresh full-recompute pattern for an already-cached query token, mapped to storage by UID.
    if fresh is None or not isinstance(fresh, Mapping) or fresh.get("pattern") is None:
        fresh = fresh_reference(s, capture_pattern=True)
    pat = fresh.get("pattern") if isinstance(fresh, Mapping) else None
    if pat is None:
        return {"available": False, "reason": "fresh_pattern_unavailable", "columns": [], "layer_slot": layer_slot, "query_token": q, "query_head": query_head, "kv_head": kv_head}
    slot_by_uid = {}
    for j, mt in enumerate(meta):
        if not mt.get("ghost"):
            slot_by_uid.setdefault(int(mt["uid"]), j)
    cols = []
    p = pat[layer_slot, query_head, q, :] if layer_slot < pat.shape[0] and q < pat.shape[2] else None
    if p is None:
        return {"available": False, "reason": "query_out_of_fresh_pattern", "columns": [], "layer_slot": layer_slot, "query_token": q, "query_head": query_head, "kv_head": kv_head}
    for col in range(min(T, p.shape[0])):
        t = s.ctx[col]
        slot_j = slot_by_uid.get(int(t["uid"]))
        vis = bool(not t.get("hidden"))
        cols.append({
            "column": col, "storage_slot": slot_j, "kind": "committed" if slot_j is not None else "pending",
            "uid": int(t["uid"]), "source_uid": int(t["uid"]), "id": int(t["id"]), "text": _tok_text(s.tok, int(t["id"])),
            "pos": s.eff_pos(col), "context_index": col, "visible": vis,
            "mask_reason": "hidden_in_context" if t.get("hidden") else None,
            "weight": float(p[col].item()),
            "weights_by_query_head": [float(pat[layer_slot, h, q, col].item()) for h in range(H)],
            "shared_group_max_weight": max(float(pat[layer_slot, h, q, col].item()) for h in range(H) if h // rep == kv_head),
            "bytes": int(_cache_bytes_layout(c)["per_slot_bytes"]) if slot_j is not None else None,
        })
    return {
        "available": True,
        "mode": "fresh_full_recompute_fallback",
        "label": "query token is already committed (not recomputed in the next cached decode); columns come from a fresh full recompute labeled derived, mapped to storage slots by source UID",
        "layer_slot": layer_slot, "source_layer": int(order[layer_slot]), "query_token": q,
        "query_head": query_head, "kv_head": kv_head, "query_row_in_pending": None,
        "columns": cols, "sum_weight": float(sum(col["weight"] for col in cols)),
        "storage_columns": sum(1 for col in cols if col["storage_slot"] is not None),
        "pending_columns": sum(1 for col in cols if col["storage_slot"] is None),
        "recompute_slot_excluded": recompute_slot,
    }


def build_inspect(
    s: Any,
    params: Mapping[str, Any] | None = None,
    *,
    pending_pass: Any = None,
    fresh: Mapping[str, Any] | None = None,
    cached: Mapping[str, Any] | None = None,
    compute_model: bool = True,
) -> dict[str, Any]:
    p = dict(params or {})
    layer_slot = p.get("layer_slot")
    if layer_slot is not None:
        try:
            layer_slot = int(layer_slot)
        except Exception:
            raise _err("invalid_request", "layer_slot must be an integer", reason="invalid_layer_slot")
    kv_head = int(p.get("kv_head", 0) or 0)
    query_token = p.get("query_token")
    if query_token is not None and str(query_token).strip() != "":
        try:
            query_token = int(query_token)
        except Exception:
            raise _err("invalid_request", "query_token must be an integer", reason="invalid_query_token")
    else:
        query_token = None
    query_head = int(p.get("query_head", 0) or 0)
    include_model = bool(p.get("include_model", True))
    if not include_model:
        compute_model = False
    if compute_model:
        if fresh is None:
            fresh = fresh_reference(s, capture_pattern=(layer_slot is not None))
        if cached is None:
            cached = cached_decode_path(s)
        evaluation = evaluate_paths(s, fresh=fresh, cached=cached)
    else:
        evaluation = {"available": False, "reason": "model_eval_disabled", "cost": None, "output_change": None}
    slot_view = _build_slots(s, fresh if compute_model else None, params=p, pending_pass=pending_pass)
    pending = _pending_and_staged(s, pending_pass=pending_pass)
    c = s.cache
    lay = slot_view["layout"]
    n_slots = len(c.meta)
    H = int(getattr(s.m, "H", 0) or 0)
    Hkv = int(getattr(s.m, "Hkv", 0) or 0)
    rep = max(1, H // Hkv) if Hkv else 1
    state = session_brief(s)
    stale = _stale_summary(s)
    total_k_bytes = sum(int(k.numel() * k.element_size()) for k in c.K)
    total_v_bytes = sum(int(v.numel() * v.element_size()) for v in c.V)
    theoretical_mha = int(n_slots * lay["n_layers"] * 2 * H * lay["d_head"] * lay["element_bytes"])
    committed_bytes = int(c.nbytes())
    storage = {
        "slots": n_slots,
        "committed_bytes": committed_bytes,
        "k_bytes": int(total_k_bytes),
        "v_bytes": int(total_v_bytes),
        "per_slot_bytes": int(lay["per_slot_bytes"]),
        "per_head_bytes": int(lay["per_head_bytes"]),
        "layers": int(lay["n_layers"]),
        "kv_heads": int(lay["kv_heads"]),
        "query_heads": H,
        "shared_query_heads_per_kv_head": rep,
        "shared_head_savings_ratio": rep,
        "theoretical_mha_bytes": theoretical_mha,
        "gqa_saved_bytes": max(0, theoretical_mha - committed_bytes),
        "masked_slots": len(stale["masked_slots"]),
        "ghost_slots": len(stale["ghost_slots"]),
        "stale_slots": len(stale["stale_slots"]),
        "edited_slots": len(stale["edited_slots"]),
        "masked_bytes_still_allocated": int(len(stale["masked_slots"]) * lay["per_slot_bytes"]),
        "ghost_bytes_still_allocated": int(len(stale["ghost_slots"]) * lay["per_slot_bytes"]),
        "staged_bytes": int(pending["staged_bytes"]),
        "pending_projected_bytes": int(pending["projected_bytes_after_commit"]),
        "exact_check": {
            "sum_slot_heads_equals_total": bool(n_slots * Hkv * int(lay["per_head_bytes"]) == committed_bytes),
            "tensor_bytes_equal_nbytes": bool(total_k_bytes + total_v_bytes == committed_bytes),
        },
    }
    attention = None
    if layer_slot is not None:
        attention = attention_columns(s, layer_slot, query_token, query_head, fresh=fresh if compute_model else None)
    selected_cell = None
    if p.get("slot") is not None:
        try:
            selected_cell = cell(s, int(p["slot"]), int(layer_slot or 0), kv_head, fresh=fresh if compute_model else None)
        except CacheError as exc:
            selected_cell = {"error": exc.message, "details": exc.details}
    warnings = []
    if stale["active"]:
        warnings.append({"code": "deliberate_stale_or_stale_entries", "severity": "warning", "message": stale["warning"],
                         "slots": stale["stale_slots"], "ghost": stale["ghost_slots"], "policy": stale["policy"]})
    if compute_model and evaluation.get("output_change", {}).get("available"):
        oc = evaluation["output_change"]
        if not oc.get("parity_matches"):
            warnings.append({
                "code": "cached_vs_fresh_mismatch", "severity": "warning",
                "message": f"Cached decode differs from full fresh recompute: max |Δlogit| = {oc.get('max_abs_diff'):.6g} (tolerance {PARITY_TOL}). This is the measured model-output effect of stale/edited/masked/implanted cache values.",
                "max_abs_diff": oc.get("max_abs_diff"), "top1_match": oc.get("top1_match"),
            })
    if stale["edited_slots"]:
        warnings.append({"code": "edited_slots", "severity": "info", "message": f"{len(stale['edited_slots'])} slot(s) were directly edited (copy/noise/scale).", "slots": stale["edited_slots"]})
    bind = {
        "session_revision": int(s.revision),
        "compute_revision": int(s.compute_revision),
        "cache_version": int(c.version),
        "cache_seq": int(getattr(c, "log_seq", 0)),
        "cache_bytes": committed_bytes,
        "cache_slots": n_slots,
        "session_sequence": s.sequence_fingerprint(),
        "model_version": int(getattr(s.m, "version", 0)),
        "policy": str(s.policy),
        "hits": int(c.hits),
        "misses": int(c.misses),
        "requested": {"layer_slot": layer_slot, "kv_head": kv_head, "query_token": query_token, "query_head": query_head, "slot": p.get("slot")},
    }
    ev = {k: v for k, v in evaluation.items() if k not in ("fresh_reference", "cached_path")}
    return {
        "schema": CACHE_SCHEMA,
        "version": CACHE_VERSION,
        "ok": True,
        "action": "inspect",
        "bind": bind,
        "state": state,
        "storage": storage,
        "timeline": slot_view["slots"],
        "pending": pending,
        "stale_mode": stale,
        "warnings": warnings,
        "evaluation": ev,
        "attention": attention,
        "selected_cell": selected_cell,
        "events": _render_events(c),
        "labels": {
            "authoritative": "KVCache.K / KVCache.V tensors, PendingPass staged outputs, attention patterns and logits are computed in Python",
            "fresh": "fresh reference is a full forward over current context without reading cache",
            "cached": "cached path is an isolated clone running the real PendingPass over committed cache + pending tokens",
            "derived": "byte costs, dependency labels, deltas and compared logits are derived metadata bound to the returned session/cache revisions",
            "staged_vs_committed": "only committed tensors are counted in committed_bytes; staged PendingPass tensors are listed separately and disappear on abort/invalidate",
        },
    }


def inspect(s: Any, params: Mapping[str, Any] | None = None, *, pending_pass: Any = None) -> dict[str, Any]:
    return build_inspect(s, params, pending_pass=pending_pass)


# --------------------------------------------------------------- live operations
def _slot_list(c: Any, raw: Any, *, field: str = "slots", allow_empty: bool = False) -> list[int]:
    if raw is None:
        raw = []
    if not isinstance(raw, (list, tuple, set)):
        raise _err("invalid_request", f"{field} must be a list of slot indices", reason="invalid_slots")
    out = []
    for x in raw:
        try:
            j = int(x)
        except Exception:
            raise _err("invalid_request", f"{field} contains non-integer slot {x!r}", reason="invalid_slots")
        if j < 0 or j >= len(c.meta):
            raise _err("invalid_request", f"slot {j} outside 0..{len(c.meta) - 1}", reason="slot_out_of_range", slot=j, slots=len(c.meta))
        if j not in out:
            out.append(j)
    if not out and not allow_empty:
        raise _err("invalid_request", f"{field} must select at least one slot", reason="empty_slots")
    return out


def _finite_number(v: Any, name: str) -> float:
    if isinstance(v, bool):
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_number")
    try:
        f = float(v)
    except Exception:
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_number")
    if not math.isfinite(f):
        raise _err("invalid_request", f"{name} must be finite", reason="non_finite_number")
    return f


def _layer_head_indices(s: Any, params: Mapping[str, Any]) -> tuple[list[int], list[int], list[str]]:
    c = s.cache
    L = len(c.K)
    Hkv = int(c.Hkv)
    layers = params.get("layers", "all")
    if layers == "all" or layers is None:
        li = list(range(L))
    else:
        li = sorted({int(x) for x in layers})
        if any(x < 0 or x >= L for x in li):
            raise _err("invalid_request", "layers index out of range", reason="layer_out_of_range")
    heads = params.get("heads", "all")
    if heads == "all" or heads is None:
        hi = list(range(Hkv))
    else:
        hi = sorted({int(x) for x in heads})
        if any(x < 0 or x >= Hkv for x in hi):
            raise _err("invalid_request", "heads index out of range", reason="head_out_of_range")
    which = str(params.get("which", "both")).lower()
    if which == "both":
        arrs = ["K", "V"]
    elif which == "k":
        arrs = ["K"]
    elif which == "v":
        arrs = ["V"]
    else:
        raise _err("invalid_request", "which must be both, k or v", reason="invalid_which")
    return li, hi, arrs


def apply_op(s: Any, op: str, params: Mapping[str, Any] | None = None, *, command_id: str | None = None) -> dict[str, Any]:
    """Apply one cache/context mutation in place. Caller holds ``s.lock``."""
    opn = str(op or "").strip().lower()
    p = dict(params or {})
    c = s.cache
    lay = _cache_bytes_layout(c)
    slots_before = len(c.meta)
    bytes_before = int(c.nbytes())
    version_before = int(c.version)
    ctx_before = len(s.ctx)
    policy_before = str(s.policy)
    result: dict[str, Any] = {"op": opn, "changed": False}
    if opn == "evict":
        slots = _slot_list(c, p.get("slots"))
        removed = [
            {"slot": j, "uid": c.meta[j].get("uid"), "pos": c.meta[j].get("pos"), "id": c.meta[j].get("id"),
             "ghost": bool(c.meta[j].get("ghost")), "stale": bool(c.meta[j].get("stale")), "bytes": int(lay["per_slot_bytes"])}
            for j in slots
        ]
        c.remove(slots)
        s.revision += 1
        s.trace_dirty = True
        c.record("evict", reason=str(p.get("reason") or "manual"), removed=removed, slots_before=slots_before,
                 slots_after=len(c.meta), bytes_before=bytes_before, bytes_after=int(c.nbytes()),
                 version_before=version_before, version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "evicted_slots": slots, "removed": removed})
    elif opn in ("mask", "disable", "unmask", "enable"):
        slots = _slot_list(c, p.get("slots"))
        disable = opn in ("mask", "disable")
        s.revision += 1
        changed = False
        for j in slots:
            if bool(c.meta[j].get("disabled")) != disable:
                changed = True
            c.meta[j]["disabled"] = disable
            c.meta[j]["masked_revision"] = int(s.revision)
            c.meta[j]["edited"] = bool(c.meta[j].get("edited")) or False
        c.version += 1
        s.trace_dirty = True
        c.record("mask" if disable else "unmask", slots=slots, changed=changed, slots_after=len(c.meta),
                 bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                 version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "masked": disable, "slots": slots})
    elif opn == "copy":
        try:
            src, dst = int(p["src"]), int(p["dst"])
        except Exception:
            raise _err("invalid_request", "copy requires integer src and dst slots", reason="invalid_copy_slots")
        for j in (src, dst):
            if not (0 <= j < len(c.meta)):
                raise _err("invalid_request", f"slot {j} outside 0..{len(c.meta) - 1}", reason="slot_out_of_range")
        if src == dst:
            raise _err("invalid_request", "copy src and dst must differ", reason="copy_same_slot")
        src_mt = c.meta[src]
        for l in range(len(c.K)):
            c.K[l][:, dst] = c.K[l][:, src]
            c.V[l][:, dst] = c.V[l][:, src]
        dst_mt = c.meta[dst]
        s.revision += 1
        dst_mt["edited"] = True
        dst_mt["edited_revision"] = int(s.revision)
        dst_mt["copied_from_slot"] = src
        dst_mt["copied_from_uid"] = src_mt.get("uid")
        dst_mt["source_uid"] = src_mt.get("source_uid", src_mt.get("uid"))
        dst_mt["origin"] = "copied"
        c.version += 1
        s.trace_dirty = True
        c.record("copy", src=src, dst=dst, src_uid=src_mt.get("uid"), dst_uid=dst_mt.get("uid"),
                 slots_before=slots_before, slots_after=len(c.meta), bytes_before=bytes_before,
                 bytes_after=int(c.nbytes()), version_before=version_before, version_after=int(c.version),
                 revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "src": src, "dst": dst})
    elif opn == "scale":
        slots = _slot_list(c, p.get("slots"))
        factor = _finite_number(p.get("factor", 1.0), "factor")
        layers, heads, arrs = _layer_head_indices(s, p)
        for l in layers:
            for arr_name in arrs:
                arr = getattr(c, arr_name)[l]
                for j in slots:
                    for h in heads:
                        arr[h, j] = arr[h, j] * factor
        s.revision += 1
        for j in slots:
            c.meta[j]["edited"] = True
            c.meta[j]["edited_revision"] = int(s.revision)
            if c.meta[j].get("origin") in (None, "computed"):
                c.meta[j]["origin"] = "edited"
        c.version += 1
        s.trace_dirty = True
        c.record("scale", slots=slots, factor=factor, layers=layers, heads=heads, which=arrs,
                 bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                 version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "factor": factor, "slots": slots})
    elif opn in ("noise",):
        slots = _slot_list(c, p.get("slots"))
        std = _finite_number(p.get("std", 0.5), "std")
        if std < 0:
            raise _err("invalid_request", "std must be >= 0", reason="invalid_std")
        seed = int(p.get("seed", 0))
        layers, heads, arrs = _layer_head_indices(s, p)
        g = torch.Generator().manual_seed(seed)
        for l in layers:
            for arr_name in arrs:
                arr = getattr(c, arr_name)[l]
                for j in slots:
                    for h in heads:
                        arr[h, j] += torch.randn(arr.shape[-1], generator=g) * std * arr[h, j].norm() / math.sqrt(arr.shape[-1])
        s.revision += 1
        for j in slots:
            c.meta[j]["edited"] = True
            c.meta[j]["edited_revision"] = int(s.revision)
            if c.meta[j].get("origin") in (None, "computed"):
                c.meta[j]["origin"] = "edited"
        c.version += 1
        s.trace_dirty = True
        c.record("noise", slots=slots, std=std, seed=seed, layers=layers, heads=heads, which=arrs,
                 bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                 version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "std": std, "seed": seed, "slots": slots})
    elif opn == "implant":
        text = p.get("text")
        if not isinstance(text, str) or not text:
            raise _err("invalid_request", "implant requires non-empty text", reason="empty_implant_text")
        ids = [int(x) for x in s.tok.encode(text)]
        if not ids:
            raise _err("invalid_request", "implant text encoded to zero tokens", reason="empty_implant_tokens")
        if len(ids) > MAX_IMPLANT_TOKENS:
            raise _err("invalid_request", f"implant text encodes to {len(ids)} tokens; limit is {MAX_IMPLANT_TOKENS}", reason="implant_too_long")
        start = _finite_number(p.get("pos_start", 0.0), "pos_start")
        T = len(ids)
        pos = torch.arange(T, dtype=torch.float32) + start
        s.revision += 1
        rev = int(s.revision)
        with torch.no_grad():
            out = s.m.forward(torch.tensor([ids]), pos, hook=s.make_hook(range(T), list(range(T))), logits="none")
        metas = [
            {
                "uid": -next(s.uids), "id": int(t), "pos": float(pos[i]),
                "ghost": True, "implanted": True, "origin": "implant",
                "source_uid": int(0), "write_revision": rev,
                "write_compute_revision": int(s.compute_revision),
                "write_model_version": int(getattr(s.m, "version", 0)),
            }
            for i, t in enumerate(ids)
        ]
        for mt in metas:
            mt["source_uid"] = int(mt["uid"])
        append_start = len(c.meta)
        c.append(out.new_k, out.new_v, metas)
        new_slots = list(range(append_start, len(c.meta)))
        s.trace_dirty = True
        c.record("implant", text=text, pos_start=start, token_ids=ids, slots=new_slots,
                 slots_before=slots_before, slots_after=len(c.meta), bytes_before=bytes_before,
                 bytes_after=int(c.nbytes()), bytes_added=int(c.nbytes()) - bytes_before,
                 version_before=version_before, version_after=int(c.version), revision=rev, command_id=command_id)
        result.update({"changed": True, "slots": new_slots, "token_count": T, "pos_start": start, "token_ids": ids})
    elif opn == "window":
        try:
            size = int(p["size"])
        except Exception:
            raise _err("invalid_request", "window requires integer size >= 0", reason="invalid_window_size")
        if size < 0:
            raise _err("invalid_request", "window size must be >= 0", reason="invalid_window_size")
        if not c.meta:
            s.revision += 1
            c.version += 1
            s.trace_dirty = True
            c.record("window", size=size, evicted=[], kept_slots=[], slots_before=0, slots_after=0,
                     bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                     version_after=int(c.version), revision=int(s.revision), command_id=command_id)
            result.update({"changed": True, "size": size, "evicted_slots": [], "kept_slots": []})
        else:
            order_idx = sorted(range(len(c.meta)), key=lambda j: (float(c.meta[j].get("pos", 0.0)), j))
            keep = set(order_idx[-size:]) if size > 0 else set()
            evict = sorted(j for j in range(len(c.meta)) if j not in keep)
            removed = [
                {"slot": j, "uid": c.meta[j].get("uid"), "pos": c.meta[j].get("pos"), "id": c.meta[j].get("id"),
                 "bytes": int(lay["per_slot_bytes"])}
                for j in evict
            ]
            if evict:
                c.remove(evict)
            else:
                c.version += 1
            s.revision += 1
            s.trace_dirty = True
            c.record("window", reason="bounded_window", size=size, basis="absolute_position",
                     removed=removed, evicted_slots=evict, kept_slots=sorted(keep),
                     slots_before=slots_before, slots_after=len(c.meta), bytes_before=bytes_before,
                     bytes_after=int(c.nbytes()), bytes_freed=int(bytes_before) - int(c.nbytes()),
                     version_before=version_before, version_after=int(c.version),
                     revision=int(s.revision), command_id=command_id)
            result.update({"changed": True, "size": size, "evicted_slots": evict, "kept_slots": sorted(keep), "removed": removed})
    elif opn == "stale":
        enabled = bool(p.get("enabled", True))
        if not enabled:
            return apply_op(s, "return_to_fresh", p, command_id=command_id)
        s.revision += 1
        s.policy = "keep"
        marked = []
        for j, mt in enumerate(c.meta):
            if mt.get("ghost"):
                continue
            mt["stale"] = True
            mt["deliberate_stale"] = True
            mt["stale_revision"] = int(s.revision)
            marked.append(j)
        c.version += 1
        s.trace_dirty = True
        c.record("stale_mode", enabled=True, slots=marked, slots_after=len(c.meta),
                 bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                 version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "enabled": True, "stale_slots": marked, "policy": "keep"})
    elif opn in ("return_to_fresh", "rebuild"):
        s.revision += 1
        rev = int(s.revision)
        s.policy = "truncate"
        s.trace_dirty = True
        old_c = c
        old_bytes = int(old_c.nbytes())
        old_slots = len(old_c.meta)
        old_version = int(old_c.version)
        s.reset_cache()
        if s.ctx:
            s.process_pending()
        nc = s.cache
        nc.record(
            "rebuild", reason="return_to_fresh" if opn == "return_to_fresh" else "rebuild",
            slots_before=old_slots, slots_after=len(nc.meta), bytes_before=old_bytes,
            bytes_after=int(nc.nbytes()), version_before=old_version, version_after=int(nc.version),
            revision=rev, context_tokens=len(s.ctx), policy="truncate", command_id=command_id,
        )
        result.update({"changed": True, "rebuilt": True, "op": opn, "slots": len(nc.meta), "bytes": int(nc.nbytes())})
    elif opn == "clear":
        s.revision += 1
        s.trace_dirty = True
        old_slots = len(c.meta)
        old_bytes = int(c.nbytes())
        s.reset_cache(reason="clear")
        c = s.cache
        c.record("clear", slots_before=old_slots, slots_after=0, bytes_before=old_bytes, bytes_after=0,
                 version_before=version_before, version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "cleared": True})
    elif opn == "reorder":
        order = p.get("order")
        if not isinstance(order, (list, tuple)):
            raise _err("invalid_request", "reorder requires order: permutation of current slot indices", reason="invalid_reorder")
        try:
            order = [int(x) for x in order]
        except Exception:
            raise _err("invalid_request", "reorder order must contain integers", reason="invalid_reorder")
        if sorted(order) != list(range(len(c.meta))):
            raise _err("invalid_request", f"reorder order must be a permutation of 0..{len(c.meta) - 1}", reason="invalid_reorder_permutation")
        idx_t = torch.tensor(order, dtype=torch.long)
        for l in range(len(c.K)):
            c.K[l] = c.K[l].index_select(1, idx_t).contiguous()
            c.V[l] = c.V[l].index_select(1, idx_t).contiguous()
        old_meta = c.meta
        c.meta = [old_meta[i] for i in order]
        s.revision += 1
        c.version += 1
        s.trace_dirty = True
        c.record("reorder", old_to_new=order, slots_before=slots_before, slots_after=len(c.meta),
                 bytes_before=bytes_before, bytes_after=int(c.nbytes()), version_before=version_before,
                 version_after=int(c.version), revision=int(s.revision), command_id=command_id)
        result.update({"changed": True, "order": order})
    elif opn in ("append", "process_pending"):
        if not s.ctx:
            raise _err("invalid_request", "context is empty; nothing to append", reason="empty_context")
        s.revision += 1
        s.process_pending()
        c = s.cache
        result.update({"changed": True, "op": "append", "slots": len(c.meta), "bytes": int(c.nbytes())})
    else:
        raise _err("invalid_request", f"unknown cache operation {opn!r}", reason="unknown_op")
    result.update({
        "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "ok": True, "accepted": True,
        "slots_before": int(slots_before), "slots_after": int(len(s.cache.meta)),
        "bytes_before": int(bytes_before), "bytes_after": int(s.cache.nbytes()),
        "bytes_delta": int(s.cache.nbytes()) - int(bytes_before),
        "version_before": int(version_before), "version_after": int(s.cache.version),
        "policy_before": policy_before, "policy_after": str(s.policy),
        "context_length_before": int(ctx_before), "context_length_after": int(len(s.ctx)),
        "session_revision_before": int(s.revision) - 1 if opn not in ("clear",) else int(s.revision) - 1,
        "session_revision_after": int(s.revision),
        "labels": {"cost": "exact tensor byte accounting from KVCache tensors and per-slot layout; bytes_delta equals after - before", "scope": "live cache mutation on the session"},
    })
    return result


def _context_edit_preview(s: Any, params: Mapping[str, Any], *, selection: Mapping[str, Any]) -> dict[str, Any]:
    p = dict(params or {})
    edit = p.get("edit") if isinstance(p.get("edit"), Mapping) else p
    edit = dict(edit)
    kind = str(edit.get("kind") or edit.get("op") or "").strip().lower()
    if not kind:
        raise _err("invalid_request", "context_edit requires kind (replace/delete/hide/set_pos/insert)", reason="missing_kind")
    policy = str(p.get("policy") or "truncate").lower()
    if policy not in ("truncate", "keep"):
        raise _err("invalid_request", "policy must be truncate or keep", reason="invalid_policy")
    rebuild = bool(p.get("rebuild", True))
    clone0 = clone_session(s)
    before_fps = _slot_fingerprints(clone0.cache)
    before_meta = copy.deepcopy(clone0.cache.meta)
    before_selection = dict(selection)
    fresh_before = fresh_reference(clone0, capture_pattern=(before_selection.get("layer_slot") is not None))
    cached_before = cached_decode_path(clone0)
    before = build_inspect(clone0, before_selection, fresh=fresh_before, cached=cached_before)

    clone = clone_session(s)
    clone.policy = policy
    ctx_op: dict[str, Any]
    if kind == "replace":
        if "index" not in edit:
            raise _err("invalid_request", "replace requires index", reason="missing_index")
        idx = int(edit["index"])
        if not (0 <= idx < len(clone.ctx)):
            raise _err("invalid_request", f"token index {idx} outside 0..{len(clone.ctx) - 1}", reason="index_out_of_range")
        if edit.get("id") is not None:
            tid = int(edit["id"])
        elif edit.get("text") is not None:
            ids = list(clone.tok.encode(str(edit["text"])))
            if not ids:
                raise _err("invalid_request", "replacement text encoded to no tokens", reason="empty_text")
            tid = int(ids[0])
        else:
            raise _err("invalid_request", "replace requires id or text", reason="missing_replacement")
        if tid < 0 or tid >= int(getattr(clone.m, "V", 1 << 30)):
            raise _err("invalid_request", f"token id {tid} outside vocabulary", reason="invalid_token_id")
        ctx_op = {"op": "replace", "index": idx, "id": tid}
        boundary_idx = idx
    elif kind == "delete":
        if "index" not in edit:
            raise _err("invalid_request", "delete requires index", reason="missing_index")
        idx = int(edit["index"])
        if not (0 <= idx < len(clone.ctx)):
            raise _err("invalid_request", f"token index {idx} outside 0..{len(clone.ctx) - 1}", reason="index_out_of_range")
        ctx_op = {"op": "delete", "start": idx, "end": idx + int(edit.get("count", 1))}
        boundary_idx = idx
    elif kind == "insert":
        if "index" not in edit:
            raise _err("invalid_request", "insert requires index", reason="missing_index")
        idx = int(edit["index"])
        if not (0 <= idx <= len(clone.ctx)):
            raise _err("invalid_request", f"insert index {idx} outside 0..{len(clone.ctx)}", reason="index_out_of_range")
        if edit.get("id") is not None:
            ids = [int(edit["id"])]
        elif edit.get("text") is not None:
            ids = list(clone.tok.encode(str(edit["text"])))
        else:
            raise _err("invalid_request", "insert requires id or text", reason="missing_insert")
        ctx_op = {"op": "insert", "at": idx, "ids": ids}
        boundary_idx = idx
    elif kind == "hide":
        indices = [int(x) for x in (edit.get("indices") or ([edit["index"]] if edit.get("index") is not None else []))]
        if not indices:
            raise _err("invalid_request", "hide requires index or indices", reason="missing_indices")
        for i in indices:
            if not (0 <= i < len(clone.ctx)):
                raise _err("invalid_request", f"token index {i} out of range", reason="index_out_of_range")
        ctx_op = {"op": "hide", "indices": indices, "hidden": bool(edit.get("hidden", True))}
        boundary_idx = min(indices)
    elif kind in ("set_pos", "position"):
        indices = [int(x) for x in (edit.get("indices") or ([edit["index"]] if edit.get("index") is not None else []))]
        if not indices:
            raise _err("invalid_request", "set_pos requires index or indices", reason="missing_indices")
        for i in indices:
            if not (0 <= i < len(clone.ctx)):
                raise _err("invalid_request", f"token index {i} out of range", reason="index_out_of_range")
        pos = edit.get("pos")
        if pos is not None:
            pos = _finite_number(pos, "pos")
        ctx_op = {"op": "set_pos", "indices": indices, "pos": pos}
        boundary_idx = min(indices)
    else:
        raise _err("invalid_request", f"unsupported context edit kind {kind!r}", reason="unknown_kind")
    clone.context_op(ctx_op)
    invalidation_events = [copy.deepcopy(ev) for ev in getattr(clone.cache, "log", [])[-4:]]
    if rebuild and clone.ctx:
        if policy == "truncate":
            clone.process_pending()
            rebuild_events = [copy.deepcopy(ev) for ev in getattr(clone.cache, "log", [])[-4:]]
        else:
            # deliberate keep policy: rebuild flag still returns to a fresh clean cache
            clone.policy = "truncate"
            clone.revision += 1
            clone.reset_cache()
            clone.process_pending()
            clone.cache.record("rebuild", reason="context_edit_rebuild_after_keep", revision=int(clone.revision))
            rebuild_events = [copy.deepcopy(ev) for ev in getattr(clone.cache, "log", [])[-4:]]
    else:
        rebuild_events = []
    after_fps = _slot_fingerprints(clone.cache)
    after_meta = copy.deepcopy(clone.cache.meta)
    fresh_after = fresh_reference(clone, capture_pattern=(selection.get("layer_slot") is not None))
    cached_after = cached_decode_path(clone)
    after = build_inspect(clone, selection, fresh=fresh_after, cached=cached_after)
    # Verify unaffected prefix: slots for context tokens before the edited index keep identical K/V bytes.
    before_by_uid = {int(before_meta[j].get("uid")): j for j in range(len(before_meta)) if not before_meta[j].get("ghost")}
    prefix_limit = boundary_idx
    prefix = []
    for i in range(min(prefix_limit, len(clone.ctx))):
        uid = int(clone.ctx[i]["uid"])
        bj = before_by_uid.get(uid)
        if bj is None:
            continue
        aj = next((j for j, mt in enumerate(after_meta) if int(mt.get("uid", 0)) == uid and not mt.get("ghost")), None)
        prefix.append({
            "context_index": i, "uid": uid,
            "slot_before": bj, "slot_after": aj,
            "bytes_identical": bool(aj is not None and before_fps[bj] == after_fps[aj]),
            "k_v_equal": bool(aj is not None and before_fps[bj] == after_fps[aj]),
        })
    prefix_ok = bool(prefix and all(x["k_v_equal"] for x in prefix)) if prefix_limit > 0 else True
    removed = []
    for j, mt in enumerate(before_meta):
        uid = int(mt.get("uid", 0))
        still = any(int(am.get("uid", 0)) == uid and not am.get("ghost") for am in after_meta)
        if not still:
            removed.append({"slot_before": j, "uid": uid, "pos": mt.get("pos")})
    rebuilt_suffix = [
        after_tl for after_tl in after["timeline"]
        if after_tl.get("context_index") is not None and int(after_tl["context_index"]) >= prefix_limit
    ]
    cost = {
        "bytes_before": int(before["storage"]["committed_bytes"]),
        "bytes_after": int(after["storage"]["committed_bytes"]),
        "bytes_delta": int(after["storage"]["committed_bytes"]) - int(before["storage"]["committed_bytes"]),
        "slots_before": int(before["storage"]["slots"]),
        "slots_after": int(after["storage"]["slots"]),
        "prefix_slots_retained": sum(1 for x in prefix if x["k_v_equal"]),
        "invalidated_slots": len(removed),
        "rebuilt_suffix_slots": len(rebuilt_suffix),
        "recomputed_tokens_after": int(after["evaluation"]["cost"]["full_recompute"]["tokens_processed"]) if after.get("evaluation", {}).get("cost") else None,
        "labels": {"kind": "derived exact byte/slot accounting of isolated context-edit preview"},
    }
    output_change = {
        "cached_before": before["evaluation"].get("output_change"),
        "cached_after": after["evaluation"].get("output_change"),
        "fresh_before_vs_after": compare_logits(fresh_before.get("logits"), fresh_after.get("logits"), s.tok, label_a="fresh before context edit", label_b="fresh after context edit"),
        "cached_before_vs_cached_after": compare_logits(cached_before.get("logits"), cached_after.get("logits"), s.tok, label_a="cached before context edit", label_b="cached after context edit"),
    }
    return {
        "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "ok": True,
        "action": "preview", "op": "context_edit", "preview_only": True,
        "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
        "params": {"edit": ctx_op, "policy": policy, "rebuild": rebuild},
        "before": before, "after": after,
        "cost": cost, "effect": output_change, "output_change": output_change,
        "context_edit": {
            "kind": kind, "policy": policy, "rebuild": bool(rebuild), "edit": ctx_op,
            "boundary_index": int(boundary_idx),
            "prefix": prefix, "prefix_verified": bool(prefix_ok),
            "prefix_slots_retained": sum(1 for x in prefix if x["k_v_equal"]),
            "invalidated_slots": removed,
            "rebuilt_suffix": [
                {"slot": x["slot"], "context_index": x.get("context_index"), "uid": x["uid"], "pos": x["pos"],
                 "text": x["text"], "dependency": x["dependency"], "fresh_delta_max": x.get("fresh_delta_max")}
                for x in rebuilt_suffix
            ],
            "event_ops_added": [ev.get("op") for ev in invalidation_events + rebuild_events],
            "events_added": invalidation_events + rebuild_events,
        },
        "warnings": after.get("warnings") or [],
        "labels": {
            "authoritative": "context edit and suffix rebuild ran on an isolated clone through real SessionKVCache/PendingPass paths; live parent untouched",
            "fresh_vs_stale": "prefix slots verified by exact K/V byte fingerprints; suffix listed from rebuilt committed slots",
        },
    }


def _event_cost_effect(before_eval: Mapping[str, Any] | None, after_eval: Mapping[str, Any] | None, before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cost = {
        "bytes_before": int(before["storage"]["committed_bytes"]),
        "bytes_after": int(after["storage"]["committed_bytes"]),
        "bytes_delta": int(after["storage"]["committed_bytes"]) - int(before["storage"]["committed_bytes"]),
        "slots_before": int(before["storage"]["slots"]),
        "slots_after": int(after["storage"]["slots"]),
        "slots_delta": int(after["storage"]["slots"]) - int(before["storage"]["slots"]),
        "per_slot_bytes": int(after["storage"]["per_slot_bytes"]),
        "before_cached_tokens_processed": (before_eval or {}).get("cost", {}).get("cached_path", {}).get("tokens_processed"),
        "after_cached_tokens_processed": (after_eval or {}).get("cost", {}).get("cached_path", {}).get("tokens_processed"),
        "before_cached_ms": (before_eval or {}).get("cost", {}).get("cached_path", {}).get("ms_forward"),
        "after_cached_ms": (after_eval or {}).get("cost", {}).get("cached_path", {}).get("ms_forward"),
        "labels": {"kind": "derived cost metadata (exact bytes; timings informational)", "separate_from_output": True},
    }
    bo = (before_eval or {}).get("output_change") or {}
    ao = (after_eval or {}).get("output_change") or {}
    cb = (before_eval or {}).get("cached_path") if isinstance(before_eval, Mapping) else None
    # compare cached before/after top predictions when available via output_change nested? evaluation trimmed path, but output_change has a/b for cached vs fresh only.
    effect = {
        "cached_vs_fresh_before": bo,
        "cached_vs_fresh_after": ao,
        "before_cached_top": (bo.get("a") if isinstance(bo, Mapping) else None),
        "after_cached_top": (ao.get("a") if isinstance(ao, Mapping) else None),
        "top_prediction_changed": bool(
            isinstance(bo, Mapping) and isinstance(ao, Mapping) and bo.get("a") and ao.get("a")
            and bo["a"].get("top1_id") != ao["a"].get("top1_id")
        ),
        "logs": {"kind": "derived comparison of authoritative Python logits; costs are reported separately"},
    }
    return cost, effect


def preview(s: Any, op: str, params: Mapping[str, Any] | None = None, *, pending_pass: Any = None) -> dict[str, Any]:
    opn = str(op or "inspect").strip().lower()
    p = dict(params or {})
    if opn in ("preview", "preview_edit", "edit"):
        inner = str(p.get("op") or p.get("kind") or "").strip().lower()
        if inner:
            opn = inner
            nested = p.get("params") if isinstance(p.get("params"), Mapping) else None
            p = dict(nested) if nested is not None else {k: v for k, v in p.items() if k not in ("op", "kind")}
    if opn in ("inspect", "state"):
        out = inspect(s, p, pending_pass=pending_pass)
        out["action"] = "inspect"
        out["read_only_preview"] = True
        out["parent_untouched"] = True
        return out
    if opn in ("context_edit", "middle_edit", "edit_context"):
        selection = {k: p.get(k) for k in ("slot", "layer_slot", "kv_head", "query_token", "query_head") if p.get(k) is not None}
        if not selection:
            selection = {"layer_slot": 0, "kv_head": 0, "query_head": 0}
        return _context_edit_preview(s, p, selection=selection)
    selection = {k: p.get(k) for k in ("slot", "layer_slot", "kv_head", "query_token", "query_head") if p.get(k) is not None}
    if not selection:
        selection = {"layer_slot": 0, "kv_head": 0, "query_head": 0}
    clone0 = clone_session(s)
    fresh_before = fresh_reference(clone0, capture_pattern=(selection.get("layer_slot") is not None))
    cached_before = cached_decode_path(clone0)
    before = build_inspect(clone0, selection, fresh=fresh_before, cached=cached_before)
    clone = clone_session(s)
    mutation = apply_op(clone, opn, p, command_id="preview")
    # The context is unchanged for cache ops, so the fresh reference stays valid.
    cached_after = cached_decode_path(clone)
    after = build_inspect(clone, selection, fresh=fresh_before, cached=cached_after)
    cost, effect = _event_cost_effect(before.get("evaluation"), after.get("evaluation"), before, after)
    # Add mutation-specific projected cost details (evicted/rebuilt tokens etc.).
    cost.update({
        "operation": mutation,
        "projected_after_commit_slots": after["pending"]["projected_slots_after_commit"],
        "projected_after_commit_bytes": after["pending"]["projected_bytes_after_commit"],
        "staged_bytes_after": after["pending"]["staged_bytes"],
    })
    return {
        "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "ok": True,
        "action": "preview", "op": mutation.get("op", opn), "accepted": True,
        "read_only_preview": True, "explicit_commit_required": True, "parent_untouched": True,
        "params": copy.deepcopy(p), "mutation": mutation,
        "before": before, "after": after,
        "cost": cost, "effect": effect, "output_change": effect,
        "warnings": after.get("warnings") or [],
        "labels": {
            "authoritative": "isolated clone executed the real cache operation, then evaluated cached decode and fresh recompute in Python; live parent untouched",
            "cost_vs_effect": "cost block reports byte/slot/work changes; effect block reports model output changes from logits",
        },
    }


def apply_live(s: Any, op: str, params: Mapping[str, Any] | None = None, *, command_id: str | None = None) -> dict[str, Any]:
    opn = str(op or "").strip().lower()
    p = dict(params or {})
    if opn in ("inspect", "context_edit", "middle_edit", "edit_context", "state"):
        raise _err("invalid_request", f"operation {opn!r} is read-only or preview-only and cannot be applied to live state", reason="preview_only_op")
    selection = {k: p.get(k) for k in ("slot", "layer_slot", "kv_head", "query_token", "query_head") if p.get(k) is not None}
    if not selection:
        selection = {"layer_slot": 0, "kv_head": 0, "query_head": 0}
    fresh_before = fresh_reference(s, capture_pattern=(selection.get("layer_slot") is not None))
    cached_before = cached_decode_path(s)
    before = build_inspect(s, selection, fresh=fresh_before, cached=cached_before)
    mutation = apply_op(s, opn, p, command_id=command_id)
    # After a context-changing op (none currently live through cache endpoints) the fresh reference would change; cache ops keep context fixed.
    cached_after = cached_decode_path(s)
    fresh_after = fresh_before
    after = build_inspect(s, selection, fresh=fresh_after, cached=cached_after)
    cost, effect = _event_cost_effect(before.get("evaluation"), after.get("evaluation"), before, after)
    cost["operation"] = mutation
    return {
        "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "ok": True,
        "action": "apply", "op": mutation.get("op", opn), "accepted": True,
        "changed": bool(mutation.get("changed")),
        "command_id": command_id,
        "mutation": mutation,
        "before": before, "after": after,
        "cost": cost, "effect": effect, "output_change": effect,
        "warnings": after.get("warnings") or [],
        "bind": after.get("bind"),
        "labels": {
            "authoritative": "live cache mutation ran in Python on the real session cache; before/after snapshots bound to returned revision/cache version",
            "cost_vs_effect": "cost block reports exact bytes/slots/work; effect block reports cached-vs-fresh and before/after model output changes",
        },
    }


# ------------------------------------------------------------------ v1 manager
class CacheManager:
    """v1 cache workspace: read-only inspection/preview + idempotent live commands."""

    def __init__(self, session: Any, model: Any = None, tok: Any = None):
        self.s = session
        self.m = model or getattr(session, "m", None)
        self.tok = tok or getattr(session, "tok", None)
        self._commands: "OrderedDict[str, tuple[str, dict[str, Any]]]" = OrderedDict()
        self._undo_stack: list[dict[str, Any]] = []

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def _snapshot_cache(self) -> dict[str, Any]:
        c = self.s.cache
        return {
            "cache_obj": c,
            "K": [k.detach().clone() for k in c.K],
            "V": [v.detach().clone() for v in c.V],
            "meta": copy.deepcopy(c.meta),
            "hits": int(c.hits), "misses": int(c.misses), "version": int(c.version),
            "policy": str(self.s.policy),
            "revision": int(self.s.revision),
            "log": copy.deepcopy(getattr(c, "log", []) or []),
            "log_seq": int(getattr(c, "log_seq", 0) or 0),
        }

    def _restore_cache_snapshot(self, snap: Mapping[str, Any], *, command_id: str | None = None) -> None:
        s = self.s
        c = s.cache
        for l in range(min(len(c.K), len(snap.get("K") or []))):
            c.K[l] = snap["K"][l].detach().clone()
            c.V[l] = snap["V"][l].detach().clone()
        c.meta = copy.deepcopy(list(snap.get("meta") or []))
        c.hits = int(snap.get("hits", 0))
        c.misses = int(snap.get("misses", 0))
        c.version += 1
        c.log = copy.deepcopy(list(snap.get("log") or []))[-getattr(c, "MAX_LOG", 256):]
        c.log_seq = int(snap.get("log_seq", 0) or 0)
        s.policy = str(snap.get("policy") or "truncate")
        s.revision += 1
        s.trace_dirty = True
        c.record("undo", restored_policy=s.policy, slots=len(c.meta), bytes=int(c.nbytes()), version_after=int(c.version), revision=int(s.revision), command_id=command_id)

    def workspace_summary(self) -> dict[str, Any]:
        s = self.s
        return {
            "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "workspace_id": f"cachews-v1-{self._branch_key()}",
            "mode": "v1_live_cache", "branch_key": self._branch_key(),
            "revision": int(s.revision), "seq": int(getattr(s.cache, "log_seq", 0)),
            "active": True, "entries": copy.deepcopy(getattr(s.cache, "log", []) or [])[-32:],
            "undo_count": len(self._undo_stack),
            "parent": {
                "kind": "v1_session", "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None), "session_revision": int(s.revision),
                "compute_revision": int(s.compute_revision),
                "cache_version": int(s.cache.version), "cache_bytes": int(s.cache.nbytes()),
                "slots": len(s.cache.meta), "hits": int(s.cache.hits), "misses": int(s.cache.misses),
                "policy": str(s.policy),
            },
            "last_action": None,
            "labels": {
                "isolation": "inspect and preview run on isolated clones and never mutate live v1 session/cache; workspace commands apply explicitly and atomically through the v1 mutation guard",
                "undo": "undo restores the previous cache snapshot/revision with a new cache version and records an undo event",
            },
        }

    def state(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.s.lock:
            out = inspect(self.s, params or {})
            out["workspace"] = self.workspace_summary()
            return out

    def inspect(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.s.lock:
            out = inspect(self.s, params or {})
            out["workspace"] = self.workspace_summary()
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            return out

    def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        op = str(body.get("op") or "inspect")
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("op", "params", "workspace_id", "expected_revision", "expected_session_revision", "command_id")
        }
        with self.s.lock:
            expected = body.get("expected_session_revision")
            if expected is not None and int(expected) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected)
            out = preview(self.s, op, params)
            out["workspace"] = self.workspace_summary()
            out["workspace_revision"] = int(self.s.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["explicit_commit_required"] = True
            return out

    def command(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        command_id = str(body.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for cache workspace commands", reason="missing_command_id")
        op = str(body.get("op") or "").strip().lower()
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
        }
        with self.s.lock:
            fp_payload = {
                "op": op, "params": copy.deepcopy(dict(params)),
                "branch_key": self._branch_key(),
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            if command_id in self._commands:
                old_fp, stored = self._commands[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different cache workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_session_revision")
            if expected is not None and int(expected) != int(self.s.revision):
                raise _err("stale", f"expected session revision {expected} does not match live session revision {self.s.revision}", status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected)
            if op in ("apply", "edit", "apply_edit", "command"):
                sub_op = str(params.get("op") or "").strip().lower()
                sub_params = params.get("params") if isinstance(params.get("params"), Mapping) else {k: v for k, v in params.items() if k != "op"}
                before_snapshot = self._snapshot_cache()
                try:
                    out = apply_live(self.s, sub_op, sub_params, command_id=command_id)
                except Exception:
                    # Atomic rollback: restore exact prior cache/session state.
                    try:
                        c = before_snapshot["cache_obj"]
                        for l in range(len(c.K)):
                            c.K[l] = before_snapshot["K"][l].detach().clone()
                            c.V[l] = before_snapshot["V"][l].detach().clone()
                        c.meta = copy.deepcopy(before_snapshot["meta"])
                        c.hits = before_snapshot["hits"]; c.misses = before_snapshot["misses"]
                        c.version = int(before_snapshot["version"])
                        c.log = copy.deepcopy(before_snapshot["log"]); c.log_seq = before_snapshot["log_seq"]
                        self.s.cache = c
                        self.s.policy = before_snapshot["policy"]
                        self.s.revision = before_snapshot["revision"]
                        self.s.trace_dirty = True
                    except Exception:
                        pass
                    raise
                self._undo_stack.append(before_snapshot)
                if len(self._undo_stack) > 16:
                    self._undo_stack.pop(0)
            elif op == "undo":
                if not self._undo_stack:
                    raise _err("invalid_transition", "nothing to undo in cache workspace", status=409, reason="undo_empty")
                snap = self._undo_stack.pop()
                self._restore_cache_snapshot(snap, command_id=command_id)
                out = {
                    "schema": CACHE_SCHEMA, "version": CACHE_VERSION, "ok": True, "action": "undo", "op": "undo",
                    "accepted": True, "reverted": {"restored_slots": len(self.s.cache.meta), "restored_bytes": int(self.s.cache.nbytes()), "restored_policy": str(self.s.policy)},
                    "changed": True, "warnings": inspect(self.s, {"include_model": False}).get("warnings") or [],
                }
            elif op in ("return_to_fresh", "rebuild", "evict", "mask", "unmask", "disable", "enable", "copy", "implant", "noise", "scale", "window", "stale", "clear", "reorder", "append", "process_pending"):
                before_snapshot = self._snapshot_cache()
                try:
                    out = apply_live(self.s, op, params, command_id=command_id)
                except Exception:
                    try:
                        c = before_snapshot["cache_obj"]
                        for l in range(len(c.K)):
                            c.K[l] = before_snapshot["K"][l].detach().clone()
                            c.V[l] = before_snapshot["V"][l].detach().clone()
                        c.meta = copy.deepcopy(before_snapshot["meta"])
                        c.hits = before_snapshot["hits"]; c.misses = before_snapshot["misses"]
                        c.version = int(before_snapshot["version"])
                        c.log = copy.deepcopy(before_snapshot["log"]); c.log_seq = before_snapshot["log_seq"]
                        self.s.cache = c
                        self.s.policy = before_snapshot["policy"]
                        self.s.revision = before_snapshot["revision"]
                        self.s.trace_dirty = True
                    except Exception:
                        pass
                    raise
                self._undo_stack.append(before_snapshot)
                if len(self._undo_stack) > 16:
                    self._undo_stack.pop(0)
            else:
                raise _err("invalid_request", f"unknown cache workspace command op {op!r}", reason="unknown_op")
            out["schema"] = CACHE_SCHEMA
            out["version"] = CACHE_VERSION
            out["ok"] = True
            out["workspace"] = self.workspace_summary()
            out["workspace_revision"] = int(self.s.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["command"] = {"id": command_id, "replayed": False, "payload_fingerprint": fp}
            self._commands[command_id] = (fp, copy.deepcopy(out))
            while len(self._commands) > 256:
                self._commands.popitem(last=False)
            return out
