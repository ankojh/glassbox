"""Focused checks for ticket 22: reversible graph surgery, parity, rollback, branches and control safety."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import pytest
import torch

from lab import history as H
from lab import surgery as Surg
from lab.control import (
    BreakpointPredicate,
    BreakpointRequest,
    ControlManager,
    RunUntilRequest,
    RunUntilTarget,
    StepRequest,
    SurgeryApplyRequest,
    SurgeryPreviewRequest,
)
from lab.session import Session
from test_v2_control import _TinyTok, _control_req, _new_session, _start, _write_tiny_dir


def _ws(root: Path):
    m = _write_tiny_dir(root)
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3, 5))
    return m, tok, s, Surg.SurgeryManager(s)


def _logits(m, ids=(3, 7, 3, 5)):
    t = torch.tensor([list(ids)], dtype=torch.long)
    pos = torch.arange(len(ids), dtype=torch.float32)
    with torch.no_grad():
        return m.forward(t, pos, logits="last").logits.clone()


def test_identity_repeat_parity_shared_params_and_empty_policy(tmp_path):
    m, tok, s, mgr = _ws(tmp_path / "parity")
    base = _logits(m)
    # identity preset is semantically identical and logits remain bitwise exact
    pv = mgr.preview({"op": "preview", "params": {"op": "preset_load", "name": "identity"}, "expected_session_revision": s.revision})
    assert pv["ok"] and pv["semantic_changed"] is False and pv["parameter_sharing"]["shared_parameter_count"] == 0
    res = mgr.command({"op": "apply", "command_id": "id-1", "params": {"op": "preset_load", "name": "identity"}, "expected_session_revision": s.revision})
    assert res["ok"] and res["graph_result"]["previous_graph"] is None
    assert torch.equal(_logits(m), base)
    assert m.order() == [0, 1]
    # repeated layer parity against the legacy v1 layer_order path
    m.knobs["graph"] = None
    m.knobs["layer_order"] = [0, 0, 1]
    with torch.no_grad():
        t = torch.tensor([[3, 7, 3, 5]])
        legacy = m.forward(t, torch.arange(4, dtype=torch.float32), logits="all").logits.clone()
    m.knobs["layer_order"] = None
    graph = Surg.normalize_graph(m, {"slots": [{"id": "a", "source": 0}, {"id": "b", "source": 0}, {"id": "c", "source": 1}]})
    m.knobs["graph"] = graph
    with torch.no_grad():
        repeated = m.forward(t, torch.arange(4, dtype=torch.float32), logits="all").logits.clone()
    assert torch.equal(legacy, repeated)
    m.knobs["graph"] = Surg.normalize_graph(m, {"slots": [{"id": "slot-0", "source": 0}, {"id": "slot-1", "source": 1}]})
    # shared parameter count preview: two slots reuse layer 0 weights without copying them
    pv_rep = mgr.preview({"op": "preview", "params": {"op": "repeat", "slot": 0}})
    layer_params = sum(int(v.numel()) for k, v in m.W.items() if k.startswith("model.layers.0."))
    assert pv_rep["parameter_sharing"]["shared_parameter_count"] == layer_params
    assert pv_rep["parameter_sharing"]["candidate"]["shared_source_layers"][0]["source"] == 0
    # empty order policy: reject by default, explicit allow executes embed -> final/logits only
    with pytest.raises(Surg.SurgeryError) as ei:
        mgr.command({"op": "set", "params": {"graph": {"slots": []}}})
    assert ei.value.details.get("reason") == "empty_order"
    res_empty = mgr.command({"op": "set", "command_id": "empty-1", "params": {"graph": {"slots": [], "empty_policy": "allow"}}})
    assert res_empty["ok"] and res_empty["graph_result"]["plan"] == []
    out = _logits(m)
    assert out.shape == (1, m.V) and bool(torch.isfinite(out).all())
    # v1 baseline reset recovers exact original logits and inactive graph
    res_reset = mgr.command({"op": "reset", "command_id": "reset-1", "params": {}})
    assert res_reset["ok"] and m.knobs.get("graph") is None
    assert torch.equal(_logits(m), base)


def test_bypass_policies_invalid_and_transaction_rollback(tmp_path):
    m, tok, s, mgr = _ws(tmp_path / "policies")
    base = _logits(m)
    assert mgr.command({"op": "bypass", "command_id": "byp-1", "params": {"slot": 0}})["ok"]
    assert m.order() == [1] and not torch.equal(_logits(m), base)
    assert mgr.command({"op": "undo", "command_id": "un-1", "params": {}})["ok"] and m.order() == [0, 1]
    assert mgr.command({"op": "reorder", "command_id": "re-1", "params": {"order": [1, 0]}})["ok"]
    assert m.order() == [1, 0] and not torch.equal(_logits(m), base)
    # per-slot residual scale, mask, activation, norm and positional options all change real math
    props = [
        {"op": "scale", "slot": 0, "attn_scale": 0.0, "mlp_scale": 0.5},
        {"op": "mask", "slot": 0, "mask": "noncausal"},
        {"op": "activation", "slot": 0, "activation": "relu"},
        {"op": "norm", "slot": 0, "input_norm": False, "post_norm": False},
        {"op": "rope", "slot": 0, "rope": "off"},
    ]
    for i, spec in enumerate(props):
        r = mgr.command({"op": spec["op"], "command_id": f"prop-{i}", "params": {k: v for k, v in spec.items() if k != "op"}})
        assert r["ok"], r
        out = _logits(m)
        assert bool(torch.isfinite(out).all()) and not torch.equal(out, base)
    # reorder/mask/norm/rope operations validated without mutation on invalid requests
    before_graph = copy.deepcopy(m.knobs.get("graph"))
    before_rev = s.revision
    bad = [
        ("skip", {"slot": 99}, "slot_out_of_range"),
        ("set", {"graph": {"slots": [{"source": 4}]}}, "source_out_of_range"),
        ("reorder", {"order": [0, 0]}, "duplicate_order"),
        ("scale", {"slot": 0, "attn_scale": float("nan")}, "nonfinite_number"),
        ("repeat", {"slot": 0, "count": 0}, "invalid_count"),
    ]
    for op, params, reason in bad:
        with pytest.raises(Surg.SurgeryError) as ei:
            mgr.command({"op": op, "params": params})
        assert ei.value.details.get("reason") == reason
    assert m.knobs.get("graph") == before_graph and s.revision == before_rev
    # forced failure after scoped mutations must roll back graph, revisions, cache and undo stack
    orig_inv = Surg.invalidate_after_graph_change

    def boom(*args, **kwargs):
        raise RuntimeError("forced invalidation failure")

    Surg.invalidate_after_graph_change = boom
    try:
        ws_before = mgr.summary()
        with pytest.raises(RuntimeError):
            mgr.command({"op": "skip", "command_id": "fail-1", "params": {"slot": 1}})
    finally:
        Surg.invalidate_after_graph_change = orig_inv
    assert m.knobs.get("graph") == before_graph and s.revision == before_rev
    assert mgr.summary()["undo_count"] == ws_before["undo_count"]
    assert len(mgr.summary()["entries"]) == len(ws_before["entries"])


def test_branch_isolation_presets_builder_route_and_v1_baseline(tmp_path):
    m, tok, s, mgr = _ws(tmp_path / "branches")
    base = _logits(m)
    parent = s.branch
    # a sibling branch created before any graph edit must keep the v1 baseline
    sibling = s.fork(2, "sibling-pre")
    s.checkout(parent)
    assert m.graph_active() is False
    assert mgr.command({"op": "skip", "command_id": "p-skip", "params": {"slot": 0}})["ok"]
    assert m.order() == [1]
    child = s.fork(2, "child")
    assert m.order() == [1]  # fork inherits effective parent graph
    assert mgr.command({"op": "repeat", "command_id": "c-rep", "params": {"slot": 1}})["ok"]
    assert m.order() == [1, 1]
    s.checkout(parent)
    assert m.order() == [1]
    assert s._last_branch_graph_switch["changed"] is True
    assert s._last_branch_graph_switch["cache_invalidation"]["event"]["reason"] == "branch_graph_restore"
    s.checkout(sibling["id"])
    assert m.graph_active() is False and m.order() == [0, 1]
    s.checkout(child["id"])
    assert m.order() == [1, 1]
    s.checkout(parent)
    assert mgr.command({"op": "reset", "command_id": "p-reset", "params": {}})["ok"]
    assert m.knobs.get("graph") is None and torch.equal(_logits(m), base)
    s.checkout(child["id"])
    assert m.order() == [1, 1]
    # named presets carry model fingerprint and reject stale loads after weight edits
    s.checkout(parent)
    saved = mgr.command({"op": "preset_save", "command_id": "save-1", "params": {"name": "baseline"}})
    assert saved["ok"] and saved["graph_result"]["preset"]["matches_current_model_fingerprint"] is True
    pv_load = mgr.preview({"op": "preview", "params": {"op": "preset_load", "name": "baseline"}})
    assert pv_load["ok"] and pv_load["candidate"]["graph"] is None
    m.W["model.layers.0.mlp.down_proj.weight"][0, 0] += 0.25
    m.version += 1
    m.modified.add("model.layers.0.mlp.down_proj.weight")
    with pytest.raises(Surg.SurgeryError) as ei:
        mgr.preview({"op": "preview", "params": {"op": "preset_load", "name": "baseline"}})
    assert ei.value.code == "preset_stale" and ei.value.details.get("reason") == "model_fingerprint_changed"
    # changes requiring fresh weights route to the later builder and never resize tensors
    pv_builder = mgr.preview({"op": "preview", "params": {"op": "resize", "hidden_size": 32}})
    assert pv_builder["ok"] and pv_builder["routed_to_builder"] is True and pv_builder["ticket"] == "35-builder"
    with pytest.raises(Surg.SurgeryError) as ei:
        mgr.command({"op": "resize", "command_id": "builder-1", "params": {"hidden_size": 32}})
    assert ei.value.code == "requires_builder" and ei.value.details.get("route") == "builder"
    assert m.d == 16


def test_control_surgery_remaps_breakpoint_checkpoint_stale_guard_and_rollback(tmp_path):
    m, tok, s, _ = _ws(tmp_path / "control")
    base = _logits(m)
    ctl = ControlManager(s, default_lease_seconds=120)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, prefill="parallel", max_tokens=2)
    # reach paused pending_input with a breakpoint scoped to slot 1/source 1
    for i in range(12):
        st = ctl.status(__import__("lab.control", fromlist=["StatusRequest"]).StatusRequest(
            control_id=start["control_id"], owner_capability=start["owner_capability"])).body
        if (st.get("boundary") or {}).get("next_stage") == "pending_input":
            break
        r = ctl.step(_control_req(StepRequest, start, f"prep-{i}"))
        assert r.status == 200, r.body
        start = {**start, "revision": r.body["revision"], "cursor": r.body["cursor"]}
    rec = ctl._controls[start["control_id"]]
    bp = ctl.breakpoint(_control_req(
        BreakpointRequest, start, "bp-1", op="upsert", label="slot 1",
        predicate=BreakpointPredicate(operation="resid_pre", slot=1, source_layer=1),
    ))
    assert bp.status == 200
    start = {**start, "revision": bp.body["revision"], "cursor": bp.body["cursor"]}
    # preview reports sharing/memory/earliest invalidation and remaps scoped breakpoint slot 1 -> 0
    pv = ctl.surgery_preview(_control_req(SurgeryPreviewRequest, start, "spv-1", op="preview", params={"op": "skip", "slot": 0}))
    assert pv.status == 200 and pv.body["ok"]
    assert pv.body["remap"]["breakpoints"]["remapped"][0]["remap"]["slot"] == {"from": 1, "to": 0}
    assert pv.body["earliest_invalidated_execution_point"]["first_divergent_slot"] == 0
    ap = ctl.surgery_apply(_control_req(SurgeryApplyRequest, start, "sap-1", op="apply", params={"op": "skip", "slot": 0}))
    assert ap.status == 200 and ap.body["ok"]
    assert rec.history.breakpoints[0]["predicate"]["slot"] == 0 and not rec.history.breakpoints[0].get("invalidated")
    assert rec.history.events[-1]["operation"] == "surgery_edit"
    assert rec.history.checkpoints[-1].reason == "surgery_edit"
    assert rec.history.checkpoints[-1].fingerprints["knobs"] == H.knobs_fingerprint(m)
    old_cp = next(cp for cp in rec.history.checkpoints if cp.reason == "start")
    with pytest.raises(H.ReplayError) as rei:
        H.validate_checkpoint_compat(old_cp, m, tok)
    assert rei.value.details.get("reason") == "knobs_changed"
    start = {**start, "revision": ap.body["revision"], "cursor": ap.body["cursor"]}
    # control rollback restores graph/cache/stacks/log on a forced failure
    events_before = len(rec.history.events)
    orig_inv = Surg.invalidate_after_graph_change

    def boom(*args, **kwargs):
        raise RuntimeError("forced control surgery failure")

    Surg.invalidate_after_graph_change = boom
    try:
        fail = ctl.surgery_apply(_control_req(SurgeryApplyRequest, start, "sfail-1", op="apply", params={"op": "undo"}))
        assert fail.status == 500 and fail.body["error"]["code"] == "failed"
    finally:
        Surg.invalidate_after_graph_change = orig_inv
    assert m.order() == [1] and len(rec.history.events) == events_before
    assert len(rec.surgery_undo) == 1
    # undo restores baseline exact logits/cache rebuild and then reset yields v1 baseline
    undo = ctl.surgery_apply(_control_req(SurgeryApplyRequest, start, "sundo-1", op="undo"))
    assert undo.status == 200 and undo.body["ok"] and m.order() == [0, 1]
    start = {**start, "revision": undo.body["revision"], "cursor": undo.body["cursor"]}
    reset = ctl.surgery_apply(_control_req(SurgeryApplyRequest, start, "sreset-1", op="reset"))
    assert reset.status == 200 and m.knobs.get("graph") is None and m.order() == [0, 1]
    # stale retained logits at pre-draw/sample block graph edits without mutation
    m2, tok2, s2, _ = _ws(tmp_path / "control2")
    ctl2 = ControlManager(s2, default_lease_seconds=120)
    start2 = _start(ctl2, s2, prompt="abc", prompt_mode="raw", generate=True, prefill="parallel", max_tokens=2)
    ru = ctl2.run_until(_control_req(RunUntilRequest, start2, "run-fwd", max_steps=1000, until=RunUntilTarget(kind="operation", operation="forward")))
    assert ru.status == 200 and ru.body["run"]["next_stage"] == "sample"
    start2 = {**start2, "revision": ru.body["revision"], "cursor": ru.body["cursor"]}
    rev_before, cache_before = s2.revision, s2.cache.version
    blocked = ctl2.surgery_apply(_control_req(SurgeryApplyRequest, start2, "sblocked-1", op="apply", params={"op": "skip", "slot": 1}))
    assert blocked.status == 409 and blocked.body["error"]["details"]["reason"] == "stale_pre_edit_logits"
    assert m2.order() == [0, 1] and s2.revision == rev_before and s2.cache.version == cache_before