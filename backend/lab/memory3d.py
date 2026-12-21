"""Python-authoritative 3D storage inspection for KV cache and parameter allocations (ticket 27).

The view is a read-only projection of authoritative Python state:

* KV cache blocks are read directly from ``Session.cache`` (K/V tensors and
  per-slot metadata) with exact byte sizes, dtype, stale/ghost/masked/edited
  state, dependency revisions and stable graph-plan slot ids.  Query heads are
  never expanded: GQA savings are reported separately from the stored ``Hkv``
  blocks.
* Parameter blocks are read from ``Model.W`` and grouped by actual storage
  identity, so true tied/aliased storage resolves to ONE allocation while
  equal values with distinct storage remain separate allocations.  Tiles cover
  every element exactly once, so block bytes sum to unique inventory bytes.
* A small derived allocation-arena tracker (stored on the session as
  ``_memory3d_arena``) maps each cache slot UID to a physical allocation
  address.  Evicted UIDs leave visible holes in the physical layout while the
  virtual layout shows the authoritative dense/compacted slot indices.  This is
  a logical allocation model, NOT a measurement of real RAM addresses.
* Current-event read/write highlighting is derived from the paused control
  boundary metadata and the cache/weights audit logs; it is labelled derived.
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter, OrderedDict
from typing import Any, Mapping, Sequence

import torch

from . import slices as Sl
from . import volume as Vo
from . import weights as Wt

MEMORY3D_SCHEMA = "glassbox.v2.memory3d"
MEMORY3D_VERSION = 1

CACHE_LAYOUTS = ("slot", "head", "position")
ADDRESS_MODES = ("physical", "virtual")
PARAM_LAYOUTS = ("tensor", "row", "column")


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = str(reason)
    return Sl.SliceError(code, message, status=status, details=d)


def _jnum(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _safe_float(v: torch.Tensor) -> float | None:
    try:
        x = float(v.detach().to(torch.float64).item())
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _param_layout(req: Mapping[str, Any]) -> dict[str, Any]:
    layout = str(req.get("cache_layout") or "slot").strip().lower()
    if layout not in CACHE_LAYOUTS:
        raise _err("invalid_request", f"unknown cache_layout {layout!r}", reason="invalid_cache_layout", allowed=list(CACHE_LAYOUTS))
    addrm = str(req.get("address_mode") or "physical").strip().lower()
    if addrm not in ADDRESS_MODES:
        raise _err("invalid_request", f"unknown address_mode {addrm!r}", reason="invalid_address_mode", allowed=list(ADDRESS_MODES))
    pl = str(req.get("param_layout") or "tensor").strip().lower()
    if pl not in PARAM_LAYOUTS:
        raise _err("invalid_request", f"unknown param_layout {pl!r}", reason="invalid_param_layout", allowed=list(PARAM_LAYOUTS))
    try:
        tiles = int(req.get("param_tiles", 8))
        max_blocks = int(req.get("max_param_blocks", 1600))
    except Exception:
        raise _err("invalid_request", "param_tiles and max_param_blocks must be integers", reason="invalid_integer")
    if tiles < 1 or tiles > 64:
        raise _err("invalid_request", "param_tiles must be in 1..64", reason="invalid_param_tiles", param_tiles=tiles)
    if max_blocks < 1 or max_blocks > 20000:
        raise _err("invalid_request", "max_param_blocks must be in 1..20000", reason="invalid_max_param_blocks", max_param_blocks=max_blocks)
    return {
        "cache_layout": layout,
        "address_mode": addrm,
        "param_layout": pl,
        "param_tiles": tiles,
        "max_param_blocks": max_blocks,
        "include_cache": bool(req.get("include_cache", True)),
        "include_params": bool(req.get("include_params", True)),
    }


# ------------------------------------------------------------------ cache arena
def _storage_layout(c: Any) -> dict[str, Any]:
    n_layers = int(getattr(c, "n_layers", len(getattr(c, "K", []) or [])))
    hkv = int(getattr(c, "Hkv", 0) or 0)
    dh = int(getattr(c, "dh", 0) or 0)
    K = list(getattr(c, "K", []) or [])
    dtype_name = "float32"
    elem = 4
    if K and isinstance(K[0], torch.Tensor) and K[0].numel():
        dtype_name = str(K[0].dtype).replace("torch.", "")
        elem = int(K[0].element_size())
    per_layer_kind_head = int(dh * elem)
    per_head = int(n_layers * 2 * dh * elem)
    per_slot = int(per_head * hkv)
    return {
        "element_bytes": elem,
        "dtype": dtype_name,
        "per_layer_kind_head_bytes": per_layer_kind_head,
        "per_head_bytes": per_head,
        "per_slot_bytes": per_slot,
        "n_layers": n_layers,
        "kv_heads": hkv,
        "d_head": dh,
    }


def _find_removal_event(log: Sequence[Mapping[str, Any]], uid: int) -> dict[str, Any] | None:
    for ev in reversed(list(log or [])):
        for key in ("removed", "evicted"):
            arr = ev.get(key)
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, Mapping) and item.get("uid") is not None:
                        try:
                            if int(item.get("uid")) == int(uid):
                                return {
                                    "seq": ev.get("seq"), "op": ev.get("op"), "reason": ev.get("reason"),
                                    "removed_entry": copy.deepcopy(dict(item)),
                                }
                        except Exception:
                            pass
        if str(ev.get("op")) in ("clear", "rebuild") and not ev.get("removed"):
            return {"seq": ev.get("seq"), "op": ev.get("op"), "reason": ev.get("reason"), "removed_entry": None}
    return None


def _reconcile_arena(session: Any, meta: Sequence[Mapping[str, Any]], lay: Mapping[str, Any], log: Sequence[Mapping[str, Any]]) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Update the derived physical allocation arena and return (live_by_addr, holes_by_addr)."""
    arena = getattr(session, "_memory3d_arena", None)
    if not isinstance(arena, dict):
        arena = {
            "next_addr": 0,
            "live": {},
            "holes": {},
            "revision_seeded": int(getattr(session, "revision", 0)),
            "last_version": int(getattr(getattr(session, "cache", None), "version", 0)),
        }
        try:
            session._memory3d_arena = arena
        except Exception:
            pass
    arena.setdefault("live", {})
    arena.setdefault("holes", {})
    arena["next_addr"] = int(arena.get("next_addr", 0))

    # Current meta entries by uid (preserve multiplicity if a malformed cache repeats a uid).
    cur_rows: list[tuple[int, int, Mapping[str, Any]]] = []
    for j, mt in enumerate(meta):
        try:
            uid = int(mt.get("uid", 0))
        except Exception:
            uid = 0
        cur_rows.append((j, uid, mt))
    cur_counts = Counter(uid for _, uid, _ in cur_rows)

    live: dict[int, dict[str, Any]] = {int(k): dict(v) for k, v in arena["live"].items()}
    holes: dict[int, dict[str, Any]] = {int(k): dict(v) for k, v in arena["holes"].items()}

    # Find live entries whose UID disappeared / decreased in multiplicity.
    live_by_uid: dict[int, list[int]] = {}
    for addr, info in live.items():
        live_by_uid.setdefault(int(info.get("uid", 0)), []).append(addr)
    keep_by_uid: dict[int, list[int]] = {}
    for uid, addrs in live_by_uid.items():
        addrs = sorted(addrs)
        need = int(cur_counts.get(uid, 0))
        keep_by_uid[uid] = addrs[:need]
        for addr in addrs[need:]:
            info = live.pop(addr, None)
            if info is None:
                continue
            ev = _find_removal_event(log, uid)
            holes[addr] = {
                "addr": int(addr),
                "uid": int(uid),
                "id": info.get("id"),
                "text": info.get("text", ""),
                "pos": info.get("pos"),
                "slot_at_eviction": info.get("slot"),
                "pos_rank_at_eviction": info.get("pos_rank"),
                "freed_bytes": int(lay.get("per_slot_bytes", info.get("bytes", 0))),
                "event_seq": ev.get("seq") if ev else None,
                "event_op": ev.get("op") if ev else None,
                "reason": (ev.get("reason") if ev else None) or "removed_from_cache",
                "removed_at_revision": int(getattr(session, "revision", 0)),
            }

    for j, uid, mt in cur_rows:
        addr: int | None = None
        if keep_by_uid.get(uid):
            addr = keep_by_uid[uid].pop(0)
        if addr is None:
            # Restore a hole with the same UID (e.g. undo/rollback), otherwise allocate fresh.
            for a, h in sorted(holes.items()):
                if int(h.get("uid", -10**18)) == uid:
                    addr = int(a)
                    holes.pop(a, None)
                    break
        if addr is None:
            addr = int(arena["next_addr"])
            arena["next_addr"] = int(arena["next_addr"]) + 1
        live[addr] = {
            "addr": int(addr),
            "uid": int(uid),
            "slot": int(j),
            "id": mt.get("id"),
            "text": _tok_text(session, mt),
            "pos": _jnum(mt.get("pos")),
            "bytes": int(lay.get("per_slot_bytes", 0)),
        }

    arena["live"] = live
    arena["holes"] = holes
    arena["last_version"] = int(getattr(getattr(session, "cache", None), "version", 0))
    try:
        session._memory3d_arena = arena
    except Exception:
        pass
    return live, holes


def _tok_text(session: Any, mt: Mapping[str, Any]) -> str:
    tid = mt.get("id")
    if tid is None:
        return ""
    try:
        return str(session.tok.text(int(tid)))
    except Exception:
        try:
            return str(session.tok.piece(int(tid)))
        except Exception:
            return str(int(tid))


def _cache_layout_coord(
    *, layout: str, address_mode: str, slot: int, physical_addr: int, pos_rank: int | None,
    layer_slot: int, kv_head: int, kind: str,
) -> list[float]:
    slot_coord = float(physical_addr) if address_mode == "physical" else float(slot)
    hk = float(kv_head * 2 + (0 if kind == "k" else 1))
    if layout == "slot":
        return [slot_coord, float(layer_slot), hk]
    if layout == "head":
        return [hk, float(layer_slot), slot_coord]
    # position layout
    x = float(pos_rank if pos_rank is not None else slot)
    return [x, float(layer_slot), hk]


def _cache_axis_labels(layout: str, address_mode: str) -> list[str]:
    slot_label = "physical allocation address (modelled, not RAM)" if address_mode == "physical" else "slot index (virtual, dense)"
    if layout == "slot":
        return [slot_label, "execution layer slot", "KV head / K(0) V(1)"]
    if layout == "head":
        return ["KV head / K(0) V(1)", "execution layer slot", slot_label]
    return ["token position order (rank)", "execution layer slot", "KV head / K(0) V(1)"]


def _cache_highlight(
    rec: Any, boundary: Mapping[str, Any] | None, plan: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    op = str((boundary or {}).get("operation") or "")
    slot = int((boundary or {}).get("slot", -1)) if (boundary or {}).get("slot") is not None else -1
    read_k = read_v = write_k = write_v = False
    if op == "cache_read_k":
        read_k = True
    elif op == "cache_read_v":
        read_v = True
    elif op in ("k_permute", "kv_expand_k"):
        read_k = True
    elif op in ("v_permute", "kv_expand_v"):
        read_v = True
    elif op in ("scores", "mask_apply", "softmax", "pattern", "value_mix", "z"):
        read_k = read_v = True
    elif op == "cache_write_k":
        write_k = True
    elif op == "cache_write_v":
        write_v = True
    return {
        "operation": op or None,
        "slot": slot if slot < 0 else slot,
        "read_k": read_k, "read_v": read_v,
        "write_k": write_k, "write_v": write_v,
        "staged_write": bool(write_k or write_v),
        "note": (
            "Highlight roles are derived from the paused event operation/slot metadata. "
            "cache_write_* is a staged PendingPass write; committed cache blocks are not modified until commit."
            if (write_k or write_v) else
            "Highlight roles are derived from the paused event operation/slot metadata; they are not hardware access traces."
        ),
    }


def _build_cache(
    *, session: Any, model: Any, plan: Sequence[Mapping[str, Any]], layout: str, address_mode: str,
    boundary: Mapping[str, Any] | None, include: bool,
) -> dict[str, Any]:
    s = session
    c = s.cache
    meta = list(c.meta)
    lay = _storage_layout(c)
    log = list(getattr(c, "log", []) or [])
    live_addr, holes = _reconcile_arena(s, meta, lay, log)
    uid_to_addr: dict[int, int] = {}
    for addr, info in live_addr.items():
        uid = int(info.get("uid", 0))
        uid_to_addr.setdefault(uid, int(addr))
    live_by_uid: dict[int, list[int]] = {}
    for addr, info in live_addr.items():
        live_by_uid.setdefault(int(info.get("uid", 0)), []).append(int(addr))

    H = int(getattr(model, "H", 0) or 0)
    Hkv = int(getattr(model, "Hkv", 0) or 0)
    L = int(lay["n_layers"])
    dh = int(lay["d_head"])
    S = len(meta)
    unit_bytes = int(lay["per_layer_kind_head_bytes"])
    rep = max(1, H // Hkv) if Hkv else 1

    # Position ordering (rank) over current slots; ties broken deterministically by slot index.
    pos_values: list[float] = []
    for j, mt in enumerate(meta):
        p = _jnum(mt.get("pos"))
        pos_values.append(float(p) if p is not None else float(j))
    sorted_unique_pos = sorted(set(pos_values))
    pos_rank_map = {p: i for i, p in enumerate(sorted_unique_pos)}

    ctx_uid_to_idx = {int(t.get("uid")): i for i, t in enumerate(getattr(s, "ctx", []) or [])}
    hidden_uids = {int(t.get("uid")) for t in (getattr(s, "ctx", []) or []) if t.get("hidden")}
    branch_id = s.branch
    branch_name = None
    try:
        branch_name = (s.branches.get(branch_id) or {}).get("name") if branch_id is not None else None
    except Exception:
        branch_name = None
    hi = _cache_highlight(rec=None, boundary=boundary, plan=plan)

    blocks: list[dict[str, Any]] = []
    used_uid_addr: Counter = Counter()
    if include:
        for j, mt in enumerate(meta):
            uid = int(mt.get("uid", 0))
            addrs = sorted(live_by_uid.get(uid, []))
            pick = 0
            if addrs:
                pick = used_uid_addr[uid] % len(addrs)
                used_uid_addr[uid] += 1
            addr = int(addrs[pick]) if addrs else int(j)
            pos = _jnum(mt.get("pos"))
            pos_key = float(pos) if pos is not None else float(j)
            pos_rank = pos_rank_map.get(pos_key, j)
            if addr in live_addr:
                live_addr[addr]["pos_rank"] = int(pos_rank)
                live_addr[addr]["slot"] = int(j)
                live_addr[addr]["pos"] = pos
                live_addr[addr]["id"] = mt.get("id")
                live_addr[addr]["text"] = _tok_text(s, mt)
            text = _tok_text(s, mt)
            ctx_idx = ctx_uid_to_idx.get(uid)
            disabled = bool(mt.get("disabled"))
            ghost = bool(mt.get("ghost"))
            stale = bool(mt.get("stale"))
            edited = bool(mt.get("edited"))
            hidden = bool(uid in hidden_uids)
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
            if mt.get("implanted"):
                reasons.append("implanted")
            primary = (
                "masked" if disabled else "hidden" if hidden else "ghost" if ghost else "stale" if stale
                else "copied" if mt.get("copied_from_slot") is not None else "edited" if edited
                else "pending" if ctx_idx is None else "clean"
            )
            dep = {
                "write_revision": mt.get("write_revision"),
                "write_compute_revision": mt.get("write_compute_revision"),
                "write_model_version": mt.get("write_model_version"),
                "stale_revision": mt.get("stale_revision"),
                "origin": mt.get("origin") or ("implant" if mt.get("implanted") else "legacy"),
            }
            for l in range(L):
                slot_id = str(plan[l].get("slot_id") if l < len(plan) else f"slot-{l}")
                source_layer = int(plan[l].get("source", l)) if l < len(plan) else l
                occurrence = int(plan[l].get("occurrence", 0)) if l < len(plan) else 0
                hk_read_k = bool(hi["read_k"] and hi["slot"] == l)
                hk_read_v = bool(hi["read_v"] and hi["slot"] == l)
                hk_write_k = bool(hi["write_k"] and hi["slot"] == l)
                hk_write_v = bool(hi["write_v"] and hi["slot"] == l)
                for h in range(Hkv):
                    for kind in ("k", "v"):
                        try:
                            vec = (c.K[l] if kind == "k" else c.V[l])[h, j, :]
                            val = float(torch.linalg.vector_norm(vec.detach().to(torch.float64)).item())
                            if not math.isfinite(val):
                                val = None
                            b = int(vec.numel() * vec.element_size())
                            dt = str(vec.dtype).replace("torch.", "")
                        except Exception:
                            val = None
                            b = int(unit_bytes)
                            dt = lay["dtype"]
                        role = None
                        if (kind == "k" and hk_write_k) or (kind == "v" and hk_write_v):
                            role = "write"
                        elif (kind == "k" and hk_read_k) or (kind == "v" and hk_read_v):
                            role = "read"
                        bid = f"cache|uid:{uid}|slot:{slot_id}|head:{h}|{kind}"
                        coord = _cache_layout_coord(
                            layout=layout, address_mode=address_mode, slot=j, physical_addr=addr,
                            pos_rank=pos_rank, layer_slot=l, kv_head=h, kind=kind,
                        )
                        blocks.append({
                            "id": bid,
                            "stable_id": bid,
                            "kind": "cache",
                            "which": kind,
                            "slot": int(j),
                            "uid": int(uid),
                            "physical_addr": int(addr),
                            "pos": pos,
                            "pos_rank": int(pos_rank),
                            "ctx_index": ctx_idx,
                            "text": text,
                            "layer_slot": int(l),
                            "layer_slot_id": slot_id,
                            "source_layer": int(source_layer),
                            "occurrence": int(occurrence),
                            "kv_head": int(h),
                            "shared_query_heads": list(range(h * rep, (h + 1) * rep)),
                            "dtype": dt,
                            "element_bytes": int(lay["element_bytes"]),
                            "d_head": int(dh),
                            "bytes": int(b),
                            "value": val,
                            "value_kind": "derived_l2_norm",
                            "status": primary,
                            "states": list(reasons),
                            "stale": bool(stale), "ghost": bool(ghost), "masked": bool(disabled),
                            "edited": bool(edited), "hidden": bool(hidden),
                            "branch": branch_id,
                            "branch_name": branch_name,
                            "dependency": dep,
                            "highlight": role,
                            "coord": coord,
                        })

    # holes (evicted allocations) — physical layout keeps them visible
    holes_out: list[dict[str, Any]] = []
    if include:
        for addr in sorted(holes.keys()):
            hinfo = holes[addr]
            pos_rank = hinfo.get("pos_rank_at_eviction")
            if pos_rank is None:
                pos = _jnum(hinfo.get("pos"))
                if pos is not None and sorted_unique_pos:
                    pos_rank = pos_rank_map.get(float(pos), min(range(len(sorted_unique_pos)), key=lambda i: abs(sorted_unique_pos[i] - float(pos))))
                else:
                    pos_rank = int(hinfo.get("slot_at_eviction") or 0)
            coord = [0.0, 0.0, 0.0]
            span = [1.0, float(max(L, 1)), float(max(Hkv * 2, 1))]
            if layout == "slot":
                coord = [float(addr), (L - 1) / 2.0, (Hkv * 2 - 1) / 2.0]
                span = [1.0, float(max(L, 1)), float(max(Hkv * 2, 1))]
            elif layout == "head":
                coord = [(Hkv * 2 - 1) / 2.0, (L - 1) / 2.0, float(addr)]
                span = [float(max(Hkv * 2, 1)), float(max(L, 1)), 1.0]
            else:
                coord = [float(pos_rank), (L - 1) / 2.0, (Hkv * 2 - 1) / 2.0]
                span = [1.0, float(max(L, 1)), float(max(Hkv * 2, 1))]
            holes_out.append({
                "id": f"hole|addr:{addr}|uid:{hinfo.get('uid')}|seq:{hinfo.get('event_seq')}",
                "kind": "hole",
                "addr": int(addr),
                "uid": int(hinfo.get("uid", 0)),
                "text": hinfo.get("text", ""),
                "pos": hinfo.get("pos"),
                "slot_at_eviction": hinfo.get("slot_at_eviction"),
                "freed_bytes": int(hinfo.get("freed_bytes", lay["per_slot_bytes"])),
                "event_seq": hinfo.get("event_seq"),
                "event_op": hinfo.get("event_op"),
                "reason": hinfo.get("reason"),
                "removed_at_revision": hinfo.get("removed_at_revision"),
                "visible": bool(address_mode == "physical"),
                "coord": coord if address_mode == "physical" else None,
                "span": span if address_mode == "physical" else None,
            })

    sum_blocks = int(sum(int(b["bytes"]) for b in blocks))
    committed = int(c.nbytes())
    k_bytes = int(sum(int(k.numel() * k.element_size()) for k in c.K))
    v_bytes = int(sum(int(v.numel() * v.element_size()) for v in c.V))
    theoretical_mha = int(S * L * 2 * H * dh * int(lay["element_bytes"]))
    breakdown: dict[str, Any] = {"kind": {}, "status": {}, "dtype": {}, "branch": {}}
    for b in blocks:
        for key, val in (
            ("kind", b["which"]), ("status", b["status"]), ("dtype", b["dtype"]),
            ("branch", str(b.get("branch") if b.get("branch") is not None else "none")),
        ):
            bucket = breakdown[key].setdefault(val, {"blocks": 0, "bytes": 0})
            bucket["blocks"] += 1
            bucket["bytes"] += int(b["bytes"])

    # occupancy + before/after from authoritative cache log
    occupancy_events = []
    for ev in log:
        if ev.get("slots_before") is not None or ev.get("bytes_before") is not None:
            occupancy_events.append({
                "seq": ev.get("seq"), "op": ev.get("op"), "reason": ev.get("reason"),
                "slots_before": ev.get("slots_before"), "slots_after": ev.get("slots_after"),
                "bytes_before": ev.get("bytes_before"), "bytes_after": ev.get("bytes_after"),
                "revision": ev.get("revision"), "event_at": ev.get("at"),
            })
    last_change = occupancy_events[-1] if occupancy_events else None
    recent_events = []
    for ev in log[-12:]:
        item = {
            "seq": ev.get("seq"), "op": ev.get("op"), "reason": ev.get("reason"),
            "slots_before": ev.get("slots_before"), "slots_after": ev.get("slots_after"),
            "bytes_before": ev.get("bytes_before"), "bytes_after": ev.get("bytes_after"),
            "revision": ev.get("revision"),
        }
        if isinstance(ev.get("slots"), list):
            item["slots"] = list(ev.get("slots"))[-32:]
        if isinstance(ev.get("uids"), list):
            item["uids"] = list(ev.get("uids"))[-32:]
        if isinstance(ev.get("removed"), list):
            item["removed"] = [{"slot": x.get("slot"), "uid": x.get("uid"), "pos": x.get("pos")} for x in ev.get("removed")[-16:] if isinstance(x, Mapping)]
        recent_events.append(item)
    last_append = None
    for ev in reversed(log):
        if ev.get("op") == "append":
            last_append = {
                "seq": ev.get("seq"), "reason": ev.get("reason"),
                "slots": list(ev.get("slots") or [])[-64:],
                "uids": [int(u) for u in (ev.get("uids") or [])][-64:],
                "bytes_before": ev.get("bytes_before"), "bytes_after": ev.get("bytes_after"),
            }
            break

    return {
        "blocks": blocks,
        "holes": holes_out,
        "layout": {
            "cache_layout": layout,
            "address_mode": address_mode,
            "axes": _cache_axis_labels(layout, address_mode),
            "virtual_layout": "dense logical slot indices in KVCache.K/V tensors; deleting a slot repacks/compacts remaining slots",
            "physical_layout": "modelled fixed allocation addresses tracked by UID from the cache audit log; eviction leaves holes visible (NOT real RAM addresses)",
        },
        "highlight": {**hi, "cache_read_ids": [b["id"] for b in blocks if b["highlight"] == "read"],
                      "cache_write_ids": [b["id"] for b in blocks if b["highlight"] == "write"]},
        "storage": {
            "slots": int(S), "layers": int(L), "kv_heads": int(Hkv), "query_heads": int(H),
            "d_head": int(dh), "element_bytes": int(lay["element_bytes"]), "dtype": lay["dtype"],
            "per_slot_bytes": int(lay["per_slot_bytes"]), "per_head_bytes": int(lay["per_head_bytes"]),
            "per_layer_kind_head_bytes": int(unit_bytes),
            "committed_bytes": committed, "k_bytes": k_bytes, "v_bytes": v_bytes,
            "theoretical_mha_bytes": theoretical_mha,
            "gqa_saved_bytes": int(max(0, theoretical_mha - committed)),
            "shared_query_heads_per_kv_head": int(rep),
            "gqa_expanded": False,
            "reconciles": bool(sum_blocks == committed),
            "blocks_bytes_sum": sum_blocks,
            "block_count": len(blocks),
        },
        "inventory": {
            "blocks": len(blocks), "blocks_bytes": sum_blocks, "inventory_bytes": committed,
            "reconciles": bool(sum_blocks == committed),
            "k_bytes": k_bytes, "v_bytes": v_bytes,
            "theoretical_mha_bytes": theoretical_mha, "gqa_saved_bytes": int(max(0, theoretical_mha - committed)),
            "gqa_expanded": False, "slots": int(S), "layers": int(L), "kv_heads": int(Hkv),
            "query_heads": int(H), "per_slot_bytes": int(lay["per_slot_bytes"]),
            "per_head_bytes": int(lay["per_head_bytes"]),
        },
        "breakdown": breakdown,
        "occupancy": {
            "current": {
                "slots": int(S), "bytes": committed, "block_count": len(blocks),
                "hole_count": len(holes_out), "holes_freed_bytes": int(sum(int(h["freed_bytes"]) for h in holes_out)),
            },
            "last_change": last_change,
            "timeline": occupancy_events[-8:],
            "recent_events": recent_events,
            "last_append": last_append,
            "labels": {
                "before_after": "slots_before/slots_after and bytes_before/bytes_after are exact values from the cache audit log event; current is bound to this response's session/cache revision",
                "holes": "holes are derived from the modelled physical allocation arena; freed bytes are the per-slot K+V bytes no longer live and are NOT counted in committed inventory bytes",
            },
        },
        "branch": {"id": branch_id, "name": branch_name},
    }


# --------------------------------------------------------------- parameters
def _storage_key(t: torch.Tensor) -> int:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:
        return id(t)


def _split_axis(length: int, parts: int) -> list[tuple[int, int]]:
    parts = max(1, min(int(parts), int(length)))
    edges = sorted(set(int((i * length) // parts) for i in range(parts + 1)))
    out = []
    for a, b in zip(edges, edges[1:]):
        if b > a:
            out.append((int(a), int(b)))
    return out or [(0, int(length))]


def _choose_tile_grid(R: int, C: int, target: int) -> tuple[int, int]:
    if R <= 0 or C <= 0:
        return 1, 1
    target = max(1, int(target))
    if R == 1:
        return 1, max(1, min(C, target))
    if C == 1:
        return max(1, min(R, target)), 1
    best = None
    for nr in range(1, min(R, target) + 1):
        nc = max(1, min(C, max(1, target // nr)))
        tiles = nr * nc
        if tiles > target:
            continue
        aspect = abs(math.log((R / nr) / (C / nc))) if R > 0 and C > 0 else 0.0
        key = (tiles, -aspect)
        if best is None or key > best[0]:
            best = (key, nr, nc)
    if best is None:
        return 1, 1
    return int(best[1]), int(best[2])


def _choose_param_shelf_grid(n: int, panel_w: int, panel_h: int) -> tuple[int, int, int]:
    n = max(1, int(n))
    best = None
    max_g = min(n, 24)
    for gx in range(1, max_g + 1):
        for gy in range(1, max_g + 1):
            if gx * gy > n:
                break
            gz = int(math.ceil(n / float(gx * gy)))
            if (gz - 1) * gx * gy >= n:
                continue
            dims = [gx * max(1, panel_w), gy * max(1, panel_h), gz * 2.0]
            aspect = max(dims) / max(min(dims), 1e-9)
            empty = gx * gy * gz - n
            key = (round(aspect, 4), empty, round(max(dims), 4))
            if best is None or key < best[0]:
                best = (key, gx, gy, gz)
    if best is None:
        return 1, 1, n
    return int(best[1]), int(best[2]), int(best[3])


def _param_coord(*, layout: str, alloc_idx: int, row_idx: int, col_idx: int, shelf: tuple[int, int, int], panel: tuple[int, int]) -> list[float]:
    gx, gy, _gz = shelf
    panel_w, panel_h = panel
    idx = int(alloc_idx)
    shelf_x = idx % max(1, gx)
    shelf_y = (idx // max(1, gx)) % max(1, gy)
    shelf_z = idx // max(1, gx * gy)
    base_x = shelf_x * panel_w + int(col_idx)
    base_y = shelf_y * panel_h + int(row_idx)
    base_z = shelf_z * 2.0
    if layout == "tensor":
        return [float(base_x), float(base_y), float(base_z)]
    if layout == "row":
        return [float(base_y), float(base_z), float(base_x)]
    return [float(base_z), float(base_x), float(base_y)]


def _param_axis_labels(layout: str) -> list[str]:
    if layout == "tensor":
        return ["column tile + tensor shelf X", "row tile + tensor shelf Y", "tensor shelf Z (allocation panels)"]
    if layout == "row":
        return ["row tile + tensor shelf Y", "tensor shelf Z (allocation panels)", "column tile + tensor shelf X"]
    return ["tensor shelf Z (allocation panels)", "column tile + tensor shelf X", "row tile + tensor shelf Y"]


def _param_block_id(rep: str, r0: int, r1: int, c0: int, c1: int) -> str:
    return f"param|{rep}|r{r0}-{r1}|c{c0}-{c1}"


def _build_params(
    *, session: Any, model: Any, layout: str, target_tiles: int, max_blocks: int,
    boundary: Mapping[str, Any] | None, plan: Sequence[Mapping[str, Any]], weights_log: Sequence[Mapping[str, Any]],
    include: bool,
) -> dict[str, Any]:
    W = model.W
    orig = getattr(model, "original", {}) or {}
    # Group tensors by actual storage pointer: true tied aliases resolve to ONE allocation.
    groups: "OrderedDict[int, list[str]]" = OrderedDict()
    for name, t in W.items():
        groups.setdefault(_storage_key(t), []).append(name)
    alloc_groups = list(groups.values())
    n_allocs = len(alloc_groups)
    target = max(1, min(int(target_tiles), max(1, int(max_blocks) // max(1, n_allocs))))

    pair = None
    alias_groups = []
    try:
        pair = Wt._alias_pair(model)
        alias_groups = Wt._storage_alias_groups(model)
    except Exception:
        pair = None
    wbs = getattr(session, "_weights_branch_state", None)
    if isinstance(wbs, dict):
        branch_state = {
            "active": bool(wbs.get("active")),
            "baseline_known": bool(wbs.get("baseline")),
            "branches": {str(k): sorted(v.keys()) for k, v in (wbs.get("branches") or {}).items() if isinstance(v, Mapping)},
        }
    else:
        branch_state = {"active": False, "baseline_known": False, "branches": {}}
    current_branch = session.branch

    # Current event parameter read mapping (derived from event metadata).
    op = str((boundary or {}).get("operation") or "")
    slot = int((boundary or {}).get("slot", -1)) if (boundary or {}).get("slot") is not None else -1
    source_layer = None
    if (boundary or {}).get("source_layer") is not None and int((boundary or {}).get("source_layer")) >= 0:
        source_layer = int((boundary or {}).get("source_layer"))
    elif slot >= 0 and slot < len(plan):
        source_layer = int(plan[slot].get("source", slot))
    layer_prefix = f"model.layers.{source_layer}." if source_layer is not None else None

    def _target_tensor_names() -> set[str]:
        out: set[str] = set()
        if op == "embed":
            out.add("model.embed_tokens.weight")
        elif op == "input_norm" and layer_prefix:
            out.add(layer_prefix + "input_layernorm.weight")
        elif op == "post_attention_norm" and layer_prefix:
            out.add(layer_prefix + "post_attention_layernorm.weight")
        elif op in ("final_norm", "logits"):
            out.add("model.norm.weight")
        elif op == "logits":
            out.add("lm_head.weight")
            out.add("model.embed_tokens.weight")
        elif op in ("q_proj", "q_reshape", "rope_q", "q") and layer_prefix:
            out.add(layer_prefix + "self_attn.q_proj.weight")
        elif op in ("k_proj", "k_reshape", "rope_k", "k") and layer_prefix:
            out.add(layer_prefix + "self_attn.k_proj.weight")
        elif op in ("v_proj", "v_reshape", "v") and layer_prefix:
            out.add(layer_prefix + "self_attn.v_proj.weight")
        elif op in ("o_proj", "attn_out", "attn_add") and layer_prefix:
            out.add(layer_prefix + "self_attn.o_proj.weight")
        elif op in ("gate_proj", "gate_activation", "mlp_product", "act") and layer_prefix:
            out.add(layer_prefix + "mlp.gate_proj.weight")
            if op in ("gate_activation", "mlp_product", "act"):
                out.add(layer_prefix + "mlp.up_proj.weight")
        elif op == "up_proj" and layer_prefix:
            out.add(layer_prefix + "mlp.up_proj.weight")
        elif op in ("down_proj", "mlp_out", "mlp_add") and layer_prefix:
            out.add(layer_prefix + "mlp.down_proj.weight")
        return out

    read_targets = _target_tensor_names()
    recent_weight_targets: set[str] = set()
    last_weights_entry = None
    if weights_log:
        last = weights_log[-1]
        last_weights_entry = {
            "seq": last.get("seq"), "action": last.get("action"), "op": last.get("op"),
            "targets": list(last.get("targets") or [])[:64],
            "model_version_before": last.get("model_version_before"),
            "model_version_after": last.get("model_version_after"),
            "session_revision_after": last.get("session_revision_after"),
        }
        recent_weight_targets = set(str(x) for x in (last.get("targets") or []))

    allocations_out: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    sum_unique_compute = 0
    sum_unique_storage = 0
    naive_compute = 0
    naive_storage = 0
    by_dtype: dict[str, dict[str, Any]] = {}
    by_status: dict[str, dict[str, Any]] = {}
    by_branch: dict[str, dict[str, Any]] = {}
    alloc_plans: list[dict[str, Any]] = []
    max_nr = 1
    max_nc = 1

    for idx, names in enumerate(alloc_groups):
        rep = names[0]
        t = W[rep]
        ot = orig.get(rep, t)
        elem_size = int(t.element_size())
        storage_elem = int(getattr(ot, "element_size", lambda: elem_size)())
        numel = int(t.numel())
        compute_bytes = int(numel * elem_size)
        storage_bytes = int(numel * storage_elem)
        dtype = str(t.dtype).replace("torch.", "")
        storage_dtype = str(getattr(ot, "dtype", t.dtype)).replace("torch.", "")
        shape = [int(x) for x in t.shape]
        if len(shape) == 0:
            R, C = 1, 1
        elif len(shape) == 1:
            R, C = 1, int(shape[0])
        else:
            R = int(shape[0])
            C = int(numel // max(R, 1))
        modified = any(n in getattr(model, "modified", set()) for n in names)
        override_branches = []
        for bid, ov in (branch_state.get("branches") or {}).items():
            if any(n in (ov or []) for n in names):
                override_branches.append(bid)
        in_current_branch_override = any(str(current_branch) == str(bid) for bid in override_branches)
        status = "branch_override" if in_current_branch_override else ("modified" if modified else "clean")
        branch_changed = bool(override_branches) or modified or in_current_branch_override
        aliases = list(names)
        roles = []
        try:
            roles = Wt._roles_for(model, rep)
        except Exception:
            roles = []
        layout_info = {
            "shape": shape, "rank": int(t.dim()),
            "strides": [int(x) for x in t.stride()],
            "element_size_compute": elem_size, "element_size_storage": storage_elem,
            "row_major": True, "rows": R, "cols": C,
        }
        alloc_id = f"param-alloc|{rep}"
        alloc_read = any(n in read_targets for n in names)
        alloc_recent_write = any(n in recent_weight_targets for n in names)
        allocation = {
            "id": alloc_id,
            "representative": rep,
            "tensor": rep,
            "aliases": aliases,
            "alias_count": len(aliases),
            "alias_kind": "shared_storage" if len(aliases) > 1 else "unique",
            "shape": shape,
            "numel": numel,
            "rows": R,
            "cols": C,
            "compute_dtype": dtype,
            "storage_dtype": storage_dtype,
            "element_size_compute": elem_size,
            "element_size_storage": storage_elem,
            "compute_bytes": compute_bytes,
            "storage_bytes": storage_bytes,
            "layout": layout_info,
            "roles": roles,
            "modified": bool(modified),
            "branch_changed": bool(branch_changed),
            "branch_override_branches": override_branches,
            "branch_override_current": bool(in_current_branch_override),
            "status": status,
            "highlight": "read" if alloc_read else None,
            "recent_write": bool(alloc_recent_write),
            "index": idx,
        }
        allocations_out.append(allocation)
        sum_unique_compute += compute_bytes
        sum_unique_storage += storage_bytes
        naive_compute += sum(int(W[n].numel() * W[n].element_size()) for n in names)
        naive_storage += sum(int(orig.get(n, W[n]).numel() * orig.get(n, W[n]).element_size()) for n in names)

        by_dtype.setdefault(dtype, {"allocations": 0, "blocks": 0, "bytes": 0})["allocations"] += 1
        by_dtype[dtype]["bytes"] += compute_bytes
        by_status.setdefault(status, {"allocations": 0, "blocks": 0, "bytes": 0})["allocations"] += 1
        by_status[status]["bytes"] += compute_bytes
        bkey = str(current_branch if current_branch is not None else "none")
        by_branch.setdefault(bkey, {"allocations": 0, "blocks": 0, "bytes": 0})["allocations"] += 1
        by_branch[bkey]["bytes"] += compute_bytes

        nr, nc = _choose_tile_grid(R, C, target)
        max_nr = max(max_nr, len(_split_axis(R, nr)))
        max_nc = max(max_nc, len(_split_axis(C, nc)))
        alloc_plans.append({
            "idx": idx, "names": names, "rep": rep, "t": t, "R": R, "C": C,
            "elem_size": elem_size, "dtype": dtype, "storage_dtype": storage_dtype,
            "shape": shape, "numel": numel, "status": status, "modified": modified,
            "branch_changed": branch_changed, "in_current_branch_override": in_current_branch_override,
            "override_branches": override_branches, "aliases": aliases, "roles": roles,
            "layout_info": layout_info, "allocation": allocation, "alloc_id": alloc_id,
            "alloc_read": alloc_read, "alloc_recent_write": alloc_recent_write,
            "row_splits": _split_axis(R, nr), "col_splits": _split_axis(C, nc),
        })

    # Pack allocation panels in a compact 3-D shelf grid so every tensor's row/column tiles stay readable.
    panel_w = max_nc + 1
    panel_h = max_nr + 1
    shelf_grid = _choose_param_shelf_grid(n_allocs, panel_w, panel_h)

    if include:
        for plan in alloc_plans:
            idx = plan["idx"]
            t = plan["t"]
            rep = plan["rep"]
            R, C = plan["R"], plan["C"]
            elem_size = plan["elem_size"]
            alloc_id = plan["alloc_id"]
            alloc_read = plan["alloc_read"]
            alloc_recent_write = plan["alloc_recent_write"]
            w2 = t.reshape(R, C)
            for ri, (r0, r1) in enumerate(plan["row_splits"]):
                for ci, (c0, c1) in enumerate(plan["col_splits"]):
                    tile = w2[r0:r1, c0:c1]
                    try:
                        l2_val = float(torch.linalg.vector_norm(tile.detach().to(torch.float64)).item())
                        if not math.isfinite(l2_val):
                            l2_val = None
                    except Exception:
                        l2_val = None
                    elements = int((r1 - r0) * (c1 - c0))
                    b = int(elements * elem_size)
                    rms_val = (l2_val / math.sqrt(elements)) if (l2_val is not None and elements > 0) else None
                    bid = _param_block_id(rep, r0, r1, c0, c1)
                    role = "read" if alloc_read else None
                    coord = _param_coord(
                        layout=layout, alloc_idx=idx, row_idx=ri, col_idx=ci,
                        shelf=shelf_grid, panel=(panel_w, panel_h),
                    )
                    block = {
                        "id": bid,
                        "stable_id": bid,
                        "kind": "param",
                        "allocation_id": alloc_id,
                        "tensor": rep,
                        "aliases": plan["aliases"],
                        "alias_count": len(plan["aliases"]),
                        "alias_kind": plan["allocation"]["alias_kind"],
                        "row_start": int(r0), "row_end": int(r1), "rows": int(r1 - r0),
                        "col_start": int(c0), "col_end": int(c1), "cols": int(c1 - c0),
                        "elements": elements,
                        "shape": plan["shape"],
                        "dtype": plan["dtype"],
                        "storage_dtype": plan["storage_dtype"],
                        "element_bytes": elem_size,
                        "bytes": b,
                        "value": l2_val,
                        "rms": rms_val,
                        "value_kind": "derived_l2_norm",
                        "status": plan["status"],
                        "modified": bool(plan["modified"]),
                        "branch_changed": bool(plan["branch_changed"]),
                        "branch_override_current": bool(plan["in_current_branch_override"]),
                        "branch_override_branches": plan["override_branches"],
                        "branch": current_branch,
                        "roles": plan["roles"],
                        "highlight": role,
                        "recent_write": bool(alloc_recent_write),
                        "numel": plan["numel"],
                        "layout": plan["layout_info"],
                        "coord": coord,
                    }
                    blocks.append(block)
                    by_dtype[plan["dtype"]]["blocks"] += 1
                    by_status[plan["status"]]["blocks"] += 1
                    bkey = str(current_branch if current_branch is not None else "none")
                    by_branch[bkey]["blocks"] += 1
    sum_blocks = int(sum(int(b["bytes"]) for b in blocks))
    # Per-tile budget can be exceeded only if max_blocks < number of allocations; report honestly.
    tied_aliases = [a for a in allocations_out if len(a["aliases"]) > 1]
    inventory = {
        "blocks": len(blocks),
        "blocks_bytes": sum_blocks,
        "inventory_bytes": int(sum_unique_compute),
        "reconciles": bool(sum_blocks == int(sum_unique_compute)),
        "tensor_count": int(len(W)),
        "allocation_count": int(n_allocs),
        "unique_compute_bytes": int(sum_unique_compute),
        "naive_compute_bytes_including_aliases": int(naive_compute),
        "tied_saved_compute_bytes": int(max(0, naive_compute - sum_unique_compute)),
        "unique_storage_bytes": int(sum_unique_storage),
        "naive_storage_bytes_including_aliases": int(naive_storage),
        "tied_saved_storage_bytes": int(max(0, naive_storage - sum_unique_storage)),
        "tied_aliases_resolved": [
            {"allocation_id": a["id"], "representative": a["representative"], "aliases": a["aliases"]}
            for a in tied_aliases
        ],
        "aliases_summary": copy.deepcopy(pair) if isinstance(pair, dict) else None,
        "storage_alias_groups": copy.deepcopy(alias_groups),
        "gqa_expanded": False,
        "labels": {
            "unique": "each true shared-storage alias group is counted once (one allocation); equal values with distinct storage remain separate allocations",
            "blocks": "tile blocks partition every allocation exactly; sum of block bytes equals unique float32 compute-inventory bytes",
            "storage": "original storage bytes are reported separately from live float32 compute bytes",
        },
    }

    return {
        "blocks": blocks,
        "holes": [],
        "allocations": allocations_out,
        "layout": {
            "param_layout": layout,
            "axes": _param_axis_labels(layout),
            "target_tiles_per_allocation": int(target),
            "max_param_blocks": int(max_blocks),
            "shelf_packing": {
                "grid": [int(shelf_grid[0]), int(shelf_grid[1]), int(shelf_grid[2])],
                "panel_cells": [int(panel_w), int(panel_h)],
                "note": "each tensor allocation is one local row/col tile panel; panels are packed on a compact 3D shelf grid for readability",
            },
        },
        "highlight": {
            "operation": op or None,
            "slot": slot if slot >= 0 else None,
            "source_layer": source_layer,
            "read_tensor_targets": sorted(read_targets),
            "param_read_allocations": [a["id"] for a in allocations_out if a["highlight"] == "read"],
            "param_read_ids": [b["id"] for b in blocks if b["highlight"] == "read"],
            "recent_weight_write": {"allocations": [a["id"] for a in allocations_out if a["recent_write"]],
                                     "ids": [b["id"] for b in blocks if b.get("recent_write")],
                                     "entry": last_weights_entry},
            "note": "Parameter read highlighting is derived from the paused event operation/source-layer metadata; recent_weight_write is the latest entry in the control weights audit log (not a hardware access trace).",
        },
        "breakdown": {"dtype": by_dtype, "status": by_status, "branch": by_branch},
        "inventory": inventory,
        "branch": {
            "id": current_branch,
            "name": (session.branches.get(current_branch) or {}).get("name") if getattr(session, "branches", None) else None,
            "weights_branch_state": branch_state,
            "recent_weights_change": last_weights_entry,
            "note": "modifications are live float32 Model.W patches; branch overrides are per-branch reversible weight patches",
        },
        "labels": {
            "values": "tile L2 norms/RMS values are derived in Python from authoritative Model.W float32 values; layout metadata comes from real tensor shape/strides",
            "blocks": "each block covers a contiguous row range x column range of one allocation; bytes use live compute element size",
        },
    }


# ----------------------------------------------------------------- main view
def build_memory3d(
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
    spec = _param_layout(raw_req or {})
    with getattr(session, "lock", None) or _NullCtx():
        scope = Vo._scope_copy(session)
        plan = list(scope.get("graph_plan") or [])
        if not plan:
            try:
                plan = [dict(p) for p in session._public_plan(model.graph_plan(dict(model.knobs)))]
                scope["graph_plan"] = plan
            except Exception:
                plan = []
        boundary = copy.deepcopy(getattr(rec, "boundary", None) or {})
        if not boundary and history is not None:
            try:
                ev = history.event_at(int(history.next_index) - 1)
                if isinstance(ev, Mapping):
                    boundary = {
                        "index": ev.get("index"), "operation": ev.get("operation"), "slot": ev.get("slot"),
                        "source_layer": ev.get("source_layer"), "occurrence": ev.get("occurrence"),
                        "dtype": ev.get("dtype"), "phase": ev.get("phase"), "stage": ev.get("stage"),
                        "address": ev.get("address"), "shape": ev.get("shape"), "axes": ev.get("axes"),
                    }
            except Exception:
                pass
        cur_event = None
        if boundary:
            cur_event = {
                k: copy.deepcopy(boundary.get(k)) for k in (
                    "index", "operation", "slot", "source_layer", "occurrence", "dtype", "phase", "stage",
                    "address", "shape", "axes", "committed", "pass_status",
                ) if boundary.get(k) is not None
            }
        cache_part = _build_cache(
            session=session, model=model, plan=plan,
            layout=spec["cache_layout"], address_mode=spec["address_mode"],
            boundary=boundary, include=spec["include_cache"],
        )
        weights_log = list(getattr(rec, "weights_log", []) or [])
        param_part = _build_params(
            session=session, model=model, layout=spec["param_layout"],
            target_tiles=spec["param_tiles"], max_blocks=spec["max_param_blocks"],
            boundary=boundary, plan=plan, weights_log=weights_log, include=spec["include_params"],
        )
        ci = cache_part["inventory"]
        pi = param_part["inventory"]
        scope_block = copy.deepcopy(scope)
        try:
            branches = session.branch_list()
        except Exception:
            branches = []
        binding = {
            "control_id": getattr(rec, "id", control_id),
            "revision": int(getattr(rec, "revision", 0)),
            "session_revision": int(getattr(session, "revision", 0)),
            "compute_revision": int(getattr(rec, "compute_revision", int(getattr(session, "compute_revision", 0)))),
            "cache_version": int(getattr(getattr(session, "cache", None), "version", 0)),
            "model_version": int(getattr(model, "version", 0)),
            "cursor": getattr(rec, "cursor", None),
            "run_id": getattr(rec, "run_id", getattr(session, "run_id", None)),
            "branch": int(getattr(rec, "branch", 0) if getattr(rec, "branch", None) is not None else 0),
            "session_branch": getattr(session, "branch", None),
            "sequence": getattr(rec, "sequence", None) or (session.sequence_fingerprint() if hasattr(session, "sequence_fingerprint") else None),
            "state": getattr(rec, "state", None),
            "paused": bool(getattr(rec, "state", None) in ("ready", "paused") and not getattr(rec, "closed", False)),
            "closed": bool(getattr(rec, "closed", False)),
            "recorded_through_event": int(history.next_index) - 1 if history is not None else None,
            "event_total": int(history.next_index) if history is not None else None,
            "scope": scope_block,
        }
        inventory = {
            "cache": ci,
            "parameters": pi,
            "totals": {
                "live_compute_bytes": int(ci["inventory_bytes"] + pi["inventory_bytes"]),
                "blocks_bytes": int(ci["blocks_bytes"] + pi["blocks_bytes"]),
                "cache_bytes": int(ci["inventory_bytes"]),
                "parameter_compute_bytes": int(pi["inventory_bytes"]),
                "parameter_original_storage_bytes": int(pi["unique_storage_bytes"]),
            },
            "reconciles": bool(ci["reconciles"] and pi["reconciles"]),
        }
        return {
            "schema": MEMORY3D_SCHEMA,
            "version": MEMORY3D_VERSION,
            "ok": True,
            **binding,
            "request": spec,
            "current_event": cur_event,
            "cache": cache_part,
            "params": param_part,
            "inventory": inventory,
            "branch": {
                "control_branch": binding["branch"],
                "session_branch": binding["session_branch"],
                "session_branch_name": (session.branches.get(session.branch) or {}).get("name") if getattr(session, "branches", None) and session.branch in session.branches else None,
                "session_branches": branches,
                "weight_branch_changes": param_part["branch"],
                "cache_note": "KV cache slots belong to the current paused session/branch; block.branch records the session branch id",
            },
            "warnings": ([] if ci["reconciles"] else ["cache block bytes do not reconcile with KVCache.nbytes()"]) +
                        ([] if pi["reconciles"] else ["parameter block bytes do not reconcile with unique allocation inventory"]),
            "labels": {
                "authoritative": "KV cache tensors/metadata and Model.W/original tensors are read directly in Python; byte sizes, dtypes, shapes, buffers/strides and alias storage identity are authoritative",
                "derived": "block L2/RMS values, occupancy before/after summaries, hole spawn from the derived allocation arena, and read/write highlights are derived metadata bound to the returned revisions",
                "layout": "virtual layout = dense/compacted authoritative slot indices; physical layout = modelled allocation address per UID (holes persist after eviction); neither is a real RAM address",
                "footprint": "3-D cube volume is proportional to exact block bytes (with a small minimum display clamp for visibility); colour encodes the separate derived numeric value/state; exact numbers are in the linked table",
                "scope": "bound to Session.viewport_scope() graph plan and the paused control revision/cursor; stale responses are rejected by the client",
                "aliases": "true tied storage is grouped into one allocation; equal values stored separately remain distinct allocations",
                "revision": "any revision/cache/model change requires refreshing this response; no autoplay or run-ahead occurs while reading storage",
            },
        }


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False
