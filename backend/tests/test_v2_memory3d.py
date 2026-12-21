"""Focused checks for ticket 27: 3D cache and parameter storage inspection."""
from __future__ import annotations

import copy

import pytest
import torch

from lab.control import (
    CacheApplyRequest,
    ControlManager,
    Memory3DRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
)
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir


def _base(start, snap):
    return {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
    }


def _start_to_forward(tmp_path, *, ids=(3, 7, 3)):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=ids)
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-mem", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=True, max_tokens=3, prefill="parallel",
    )).body
    snap = ctl.run_until(RunUntilRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="run-forward", expected_revision=start["revision"], cursor=start["cursor"],
        until=RunUntilTarget(kind="operation", operation="forward"), max_steps=2048,
    )).body
    assert snap["state"] == "paused" and len(s.cache.meta) == 3
    return m, tok, s, ctl, start, snap


def test_memory3d_exact_bytes_tied_aliases_layouts_and_highlights(tmp_path):
    m, tok, s, ctl, start, snap = _start_to_forward(tmp_path)
    # Make embed/lm_head a true shared-storage tie to prove tied aliases resolve to one allocation.
    m.W["lm_head.weight"] = m.W["model.embed_tokens.weight"]
    base = _base(start, snap)
    r = ctl.memory3d(Memory3DRequest(**base))
    assert r.status == 200, r.body
    b = r.body
    assert b["schema"] == "glassbox.v2.memory3d" and b["ok"] is True
    assert b["scope"]["graph_plan"] == s.viewport_scope()["graph_plan"]
    # cache byte reconciliation without GQA expansion
    ci = b["inventory"]["cache"]
    blocks = b["cache"]["blocks"]
    assert len(blocks) == len(s.cache.meta) * len(s.cache.K) * m.Hkv * 2
    assert sum(x["bytes"] for x in blocks) == s.cache.nbytes() == ci["inventory_bytes"] == ci["blocks_bytes"]
    assert ci["reconciles"] is True and ci["gqa_expanded"] is False
    assert ci["k_bytes"] + ci["v_bytes"] == ci["inventory_bytes"]
    assert ci["blocks"] == len(blocks)
    assert ci["theoretical_mha_bytes"] > ci["inventory_bytes"] and ci["gqa_saved_bytes"] > 0
    assert all(x["kv_head"] < m.Hkv for x in blocks)
    assert any(x["physical_addr"] != x["slot"] for x in blocks) is False
    # parameter byte reconciliation, tied aliases resolved to one allocation
    pi = b["inventory"]["parameters"]
    pb = b["params"]["blocks"]
    allocs = b["params"]["allocations"]
    assert pi["reconciles"] is True
    assert sum(x["bytes"] for x in pb) == pi["inventory_bytes"] == pi["blocks_bytes"] == pi["unique_compute_bytes"]
    assert pi["allocation_count"] == len(m.W) - 1  # lm_head.weight shares embed storage
    assert pi["naive_compute_bytes_including_aliases"] - pi["unique_compute_bytes"] == m.W["model.embed_tokens.weight"].numel() * 4
    tied = pi["tied_aliases_resolved"]
    assert len(tied) == 1 and set(tied[0]["aliases"]) == {"model.embed_tokens.weight", "lm_head.weight"}
    assert sum(1 for a in allocs if set(a["aliases"]) == {"model.embed_tokens.weight", "lm_head.weight"}) == 1
    # tiles partition each allocation exactly (row/col bounds + bytes)
    for a in allocs:
        ab = [x for x in pb if x["allocation_id"] == a["id"]]
        assert sum(x["elements"] for x in ab) == a["numel"]
        assert sum(x["bytes"] for x in ab) == a["compute_bytes"]
        assert all(0 <= x["row_start"] < x["row_end"] <= a["rows"] and 0 <= x["col_start"] < x["col_end"] <= a["cols"] for x in ab)
    # layout switches produce distinct axis labels and coordinates
    for pl in ("tensor", "row", "column"):
        rr = ctl.memory3d(Memory3DRequest(**base, param_layout=pl, param_tiles=4))
        assert rr.status == 200 and rr.body["params"]["layout"]["param_layout"] == pl
        assert len(rr.body["params"]["layout"]["axes"]) == 3
        assert sum(x["bytes"] for x in rr.body["params"]["blocks"]) == pi["unique_compute_bytes"]
    for cl in ("slot", "head", "position"):
        rr = ctl.memory3d(Memory3DRequest(**base, cache_layout=cl))
        assert rr.status == 200 and rr.body["cache"]["layout"]["cache_layout"] == cl
        assert sum(x["bytes"] for x in rr.body["cache"]["blocks"]) == ci["inventory_bytes"]
    # occupancy before/after comes from exact audit-log values (append 0 -> 3 slots)
    occ = b["cache"]["occupancy"]
    assert occ["current"]["slots"] == 3 and occ["current"]["bytes"] == s.cache.nbytes()
    assert occ["last_change"]["op"] == "append"
    assert occ["last_change"]["slots_before"] == 0 and occ["last_change"]["slots_after"] == 3
    assert occ["last_change"]["bytes_before"] == 0 and occ["last_change"]["bytes_after"] == s.cache.nbytes()

    # Parameter read highlight tied to current event: pause just after q_proj of layer 0.
    s2 = _new_session(m, tok, ids=(3, 7, 3))
    ctl2 = ControlManager(s2, default_lease_seconds=120)
    st2 = ctl2.start(StartRequest(
        command_id="start-q", expected_revision=s2.revision, prompt="abc", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    run2 = ctl2.run_until(RunUntilRequest(
        control_id=st2["control_id"], owner_capability=st2["owner_capability"], command_id="run-q",
        expected_revision=st2["revision"], cursor=st2["cursor"],
        until=RunUntilTarget(kind="operation", operation="q_proj", slot=0), max_steps=2048,
    )).body
    b2 = ctl2.memory3d(Memory3DRequest(**_base(st2, run2))).body
    assert b2["current_event"]["operation"] == "q_proj"
    read_ids = b2["params"]["highlight"]["param_read_allocations"]
    assert read_ids and all("q_proj" in x for x in read_ids)
    assert read_ids == ["param-alloc|model.layers.0.self_attn.q_proj.weight"]
    assert all(x["highlight"] == "read" for x in b2["params"]["blocks"] if x["allocation_id"] in read_ids)

    # Cache read highlight tied to current event after prefill commit: value_mix at layer slot 0.
    s3 = _new_session(m, tok, ids=(3, 7, 3))
    ctl3 = ControlManager(s3, default_lease_seconds=120)
    st3 = ctl3.start(StartRequest(
        command_id="start-r", expected_revision=s3.revision, prompt="abc", prompt_mode="raw",
        generate=True, max_tokens=3, prefill="parallel",
    )).body
    fwd3 = ctl3.run_until(RunUntilRequest(
        control_id=st3["control_id"], owner_capability=st3["owner_capability"], command_id="run-fwd",
        expected_revision=st3["revision"], cursor=st3["cursor"],
        until=RunUntilTarget(kind="operation", operation="forward"), max_steps=2048,
    )).body
    vm = ctl3.run_until(RunUntilRequest(
        control_id=st3["control_id"], owner_capability=st3["owner_capability"], command_id="run-vm",
        expected_revision=fwd3["revision"], cursor=fwd3["cursor"],
        until=RunUntilTarget(kind="operation", operation="value_mix", slot=0), max_steps=2048,
    )).body
    b3 = ctl3.memory3d(Memory3DRequest(**_base(st3, vm))).body
    assert b3["current_event"]["operation"] == "value_mix"
    read3 = b3["cache"]["highlight"]["cache_read_ids"]
    assert read3
    by_id = {x["id"]: x for x in b3["cache"]["blocks"]}
    assert all(by_id[i]["layer_slot"] == 0 and by_id[i]["highlight"] == "read" for i in read3)
    assert {by_id[i]["which"] for i in read3} == {"k", "v"}
    assert len(s3.cache.meta) == 3


def test_memory3d_stale_rebuild_eviction_holes_and_repack_selection(tmp_path):
    m, tok, s, ctl, start, snap = _start_to_forward(tmp_path)
    base = _base(start, snap)
    before = ctl.memory3d(Memory3DRequest(**base, address_mode="physical")).body
    clean_ids = {}
    clean_addr = {}
    for x in before["cache"]["blocks"]:
        clean_ids.setdefault(int(x["uid"]), set()).add(x["stable_id"])
        clean_addr[int(x["uid"])] = x["physical_addr"]
    assert set(clean_ids) == {73, 74, 75}
    assert all(x["status"] == "clean" for x in before["cache"]["blocks"])

    # Mark all entries stale through the real live cache apply path.
    stale_apply = ctl.cache_apply(CacheApplyRequest(
        **base, command_id="mem-stale", op="stale", params={"enabled": True},
    ))
    assert stale_apply.status == 200, stale_apply.body
    stale_snap = stale_apply.body
    stale_mem = ctl.memory3d(Memory3DRequest(**_base(start, stale_snap), address_mode="physical")).body
    stale_blocks = stale_mem["cache"]["blocks"]
    assert all(x["status"] == "stale" and x["stale"] is True for x in stale_blocks)
    # selection keyed by UID/slot_id/head/KV survives the stale transition
    stale_ids = {}
    for x in stale_blocks:
        stale_ids.setdefault(int(x["uid"]), set()).add(x["stable_id"])
    assert stale_ids == clean_ids
    assert stale_mem["cache"]["occupancy"]["last_change"]["op"] == "stale_mode"

    # Rebuild: stale status clears, same UID stable ids remain selectable, bytes reconcile.
    rebuild_apply = ctl.cache_apply(CacheApplyRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="mem-rebuild", expected_revision=stale_snap["revision"], cursor=stale_snap["cursor"],
        op="rebuild", params={},
    ))
    assert rebuild_apply.status == 200, rebuild_apply.body
    rebuilt_snap = rebuild_apply.body
    rebuilt = ctl.memory3d(Memory3DRequest(**_base(start, rebuilt_snap), address_mode="physical")).body
    rebuilt_blocks = rebuilt["cache"]["blocks"]
    assert all(x["status"] == "clean" and x["stale"] is False for x in rebuilt_blocks)
    rebuilt_ids = {}
    for x in rebuilt_blocks:
        rebuilt_ids.setdefault(int(x["uid"]), set()).add(x["stable_id"])
    assert rebuilt_ids == clean_ids
    assert rebuilt["inventory"]["cache"]["reconciles"] is True
    assert sum(x["bytes"] for x in rebuilt_blocks) == s.cache.nbytes()

    # Evict slot 0: its UID disappears from live blocks and leaves a visible physical hole.
    evict_apply = ctl.cache_apply(CacheApplyRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="mem-evict", expected_revision=rebuilt_snap["revision"], cursor=rebuilt_snap["cursor"],
        op="evict", params={"slots": [0]},
    ))
    assert evict_apply.status == 200, evict_apply.body
    evicted_snap = evict_apply.body
    evicted = ctl.memory3d(Memory3DRequest(**_base(start, evicted_snap), address_mode="physical")).body
    ev_blocks = evicted["cache"]["blocks"]
    assert len(s.cache.meta) == 2
    assert {int(x["uid"]) for x in ev_blocks} == {74, 75}
    assert 73 not in {int(x["uid"]) for x in ev_blocks}
    holes = evicted["cache"]["holes"]
    assert len(holes) == 1
    h0 = holes[0]
    assert h0["uid"] == 73 and h0["event_op"] == "evict" and h0["reason"] == "manual"
    assert h0["freed_bytes"] == 128 and h0["visible"] is True and h0["coord"] is not None
    assert h0["addr"] == clean_addr[73]
    assert sum(x["bytes"] for x in ev_blocks) == s.cache.nbytes() == evicted["inventory"]["cache"]["inventory_bytes"]
    assert evicted["inventory"]["cache"]["reconciles"] is True
    # physical addresses of surviving UIDs did not shift; virtual layout hides holes
    assert all(x["physical_addr"] == clean_addr[int(x["uid"])] for x in ev_blocks)
    ev_virtual = ctl.memory3d(Memory3DRequest(**_base(start, evicted_snap), address_mode="virtual")).body
    assert ev_virtual["cache"]["holes"][0]["visible"] is False and ev_virtual["cache"]["holes"][0]["coord"] is None
    assert sum(x["bytes"] for x in ev_virtual["cache"]["blocks"]) == s.cache.nbytes()

    # Reorder remaining slots: stable ids survive repack by UID, slot/coord change, hole remains.
    ev_ids = {}
    ev_slots = {}
    for x in ev_blocks:
        ev_ids.setdefault(int(x["uid"]), set()).add(x["stable_id"])
        ev_slots[int(x["uid"])] = x["slot"]
    reorder_apply = ctl.cache_apply(CacheApplyRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="mem-reorder", expected_revision=evicted_snap["revision"], cursor=evicted_snap["cursor"],
        op="reorder", params={"order": [1, 0]},
    ))
    assert reorder_apply.status == 200, reorder_apply.body
    reorder_snap = reorder_apply.body
    reordered = ctl.memory3d(Memory3DRequest(**_base(start, reorder_snap), address_mode="physical")).body
    after_ids = {}
    after_slots = {}
    after_addrs = {}
    for x in reordered["cache"]["blocks"]:
        after_ids.setdefault(int(x["uid"]), set()).add(x["stable_id"])
        after_slots[int(x["uid"])] = x["slot"]
        after_addrs[int(x["uid"])] = x["physical_addr"]
    assert set(after_ids) == {74, 75}
    assert after_ids[74] == ev_ids[74] and after_ids[75] == ev_ids[75]
    assert after_slots[74] != ev_slots[74] and after_slots[75] != ev_slots[75]
    assert after_addrs[74] == clean_addr[74] and after_addrs[75] == clean_addr[75]
    assert len(reordered["cache"]["holes"]) == 1 and reordered["cache"]["holes"][0]["uid"] == 73
    assert reordered["inventory"]["cache"]["reconciles"] is True
    # stale rejected by stale revision/cursor binding
    stale_req = ctl.memory3d(Memory3DRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        expected_revision=evicted_snap["revision"], cursor=evicted_snap["cursor"],
    ))
    assert stale_req.status == 409 and stale_req.body["error"]["code"] == "stale"
