"""Focused checks for ticket 09: counterfactual boundary edits on an isolated child."""
from __future__ import annotations

import copy
import math

import torch

from lab import edits as E
from lab import history as H
from lab.control import (
    ControlManager,
    EditApplyRequest,
    EditPreviewRequest,
    EditRedoRequest,
    EditResetRequest,
    EditRunRequest,
    EditUndoRequest,
    HistoryRequest,
    RunUntilRequest,
    RunUntilTarget,
    StatusRequest,
)
from test_v2_control import _TinyTok, _control_req, _new_session, _start, _write_tiny_dir


def _run_to_complete(ctl, s):
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    res = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-complete",
        until=RunUntilTarget(kind="complete"), max_steps=5000,
    ))
    assert res.status == 200 and res.body["state"] == "complete", res.body
    history = ctl.history(HistoryRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500,
    )).body
    return start, res.body, history["events"]


def _edit_req(cls, start, snap, event, command_id, selection, action, params, **kw):
    base = {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "command_id": command_id,
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
        "event_index": event["index"],
        "operation": event["operation"],
        "event_fingerprint": event["fingerprint"],
        "phase": event.get("phase"),
        "stage": event.get("stage"),
        "slot": event["slot"],
        "source_layer": event["source_layer"],
        "occurrence": event["occurrence"],
        "address": event.get("address"),
        "shape": event["shape"],
        "axes": event["axes"],
        "selection": selection,
        "action": action,
        "params": params,
        "timing": "after",
        "scope": "one_shot",
    }
    base.update(kw)
    return cls(**base)


def _cell(event_entry, coord):
    return next(c for c in event_entry["cells"] if c["coord"] == coord)


def test_q_edit_matches_direct_scores_parent_untouched_undo_and_retry(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start, snap, events = _run_to_complete(ctl, s)
    q_ev = next(e for e in events if e["operation"] == "q" and e["slot"] == 0)
    scores_ev = next(e for e in events if e["operation"] == "scores" and e["slot"] == 0)
    kv_ev = next(e for e in events if e["operation"] == "kv_expand_k" and e["slot"] == 0)
    sel = {"axes": [
        {"axis": "batch", "index": 0}, {"axis": "token", "index": 2},
        {"axis": "head", "index": 0}, {"axis": "d_head", "index": 0},
    ]}
    parent_state = {
        "revision": s.revision, "compute_revision": s.compute_revision,
        "cache_version": s.cache.version, "cache_slots": [mt.copy() for mt in s.cache.meta],
        "ctx": [dict(t) for t in s.ctx], "rng": s.sampler.gen.get_state().clone(),
        "events": copy.deepcopy(events),
    }

    # Preview is read-only and rejects nothing; exact target before/after is reported.
    pv = ctl.edit_preview(_edit_req(
        EditPreviewRequest, start, snap, q_ev, "prev-q", sel, "scalar", {"value": 1.0},
    ))
    assert pv.status == 200 and pv.body["ok"] is True, pv.body
    assert pv.body["affected_coordinates"] == [[0, 2, 0, 0]]
    assert pv.body["target_preview"]["cells"][0]["after"] == 1.0
    assert pv.body["governing_input"]["event_index"] == q_ev["index"]

    apply = ctl.edit_apply(_edit_req(
        EditApplyRequest, start, snap, q_ev, "apply-q", sel, "scalar", {"value": 1.0},
    ))
    assert apply.status == 200 and apply.body["ok"] is True, apply.body
    body = apply.body
    comp = body["edit_result"]["workspace"]["comparison"]
    assert comp["child"]["unchanged_before_edit"] == q_ev["index"] - 3
    assert comp["child"]["first_diverged_event"] == q_ev["index"]
    assert comp["parent"]["parent_untouched"] is True
    q_cmp = next(e for e in comp["events"] if e["event_index"] == q_ev["index"])
    sc_cmp = next(e for e in comp["events"] if e["event_index"] == scores_ev["index"])
    assert q_cmp["computed"] and q_cmp["changed"] and sc_cmp["computed"] and sc_cmp["changed"]
    q_cell = _cell(q_cmp, [0, 2, 0, 0])
    assert abs(q_cell["before"] - (-0.011052340269088745)) < 1e-12
    assert q_cell["after"] == 1.0

    # Direct calculation: delta_score(q=2, head=0, key=k) = (after_q - before_q) * Ke[head0,key,dd0] * attn_scale / sqrt(dh).
    hist = ctl._controls[start["control_id"]].history
    cp = hist.find_checkpoint(q_ev["index"])
    captured, _ = E.capture_events(
        cp=cp, model=m, tok=tok, recorded=hist.event_at,
        target_indices=[kv_ev["index"]], up_to_event_index=kv_ev["index"],
        budgets=ctl.engine_budgets,
    )
    ke = captured[kv_ev["index"]]
    scale = float(m.knobs["attn_scale"]) / math.sqrt(float(m.dh))
    delta_q = float(q_cell["after"] - q_cell["before"])
    for key in range(3):
        actual = _cell(sc_cmp, [0, 0, 2, key])["delta"]
        expected = delta_q * float(ke[0, 0, key, 0].item()) * scale
        assert abs(actual - expected) < 2e-6, (key, actual, expected)
    # Unchanged score entries remain exactly zero delta.
    assert _cell(sc_cmp, [0, 0, 0, 0])["delta"] == 0.0

    # Parent session/cache/context/RNG/history remain untouched by preview + apply.
    now_events = copy.deepcopy(ctl.history(HistoryRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500,
    )).body["events"])
    assert s.revision == parent_state["revision"] and s.compute_revision == parent_state["compute_revision"]
    assert s.cache.version == parent_state["cache_version"]
    assert [dict(mt) for mt in s.cache.meta] == parent_state["cache_slots"]
    assert [dict(t) for t in s.ctx] == parent_state["ctx"]
    assert torch.equal(s.sampler.gen.get_state(), parent_state["rng"])
    assert now_events == parent_state["events"]

    # Exact undo removes the edit/child; redo reproduces identical parent/child values.
    cur_snap = {"revision": body["revision"], "cursor": body["cursor"]}
    undo = ctl.edit_undo(EditUndoRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="undo-q", expected_revision=cur_snap["revision"], cursor=cur_snap["cursor"],
    ))
    assert undo.status == 200 and undo.body["edit"]["edits"] == []
    assert undo.body["edit"]["active"] is False and undo.body["edit"]["comparison"] is None
    redo = ctl.edit_redo(EditRedoRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="redo-q", expected_revision=undo.body["revision"], cursor=undo.body["cursor"],
    ))
    assert redo.status == 200 and len(redo.body["edit"]["edits"]) == 1
    redone = redo.body["edit"]["comparison"]
    q2 = next(e for e in redone["events"] if e["event_index"] == q_ev["index"])
    assert _cell(q2, [0, 2, 0, 0])["after_exact"] == q_cell["after_exact"]
    assert _cell(next(e for e in redone["events"] if e["event_index"] == scores_ev["index"]), [0, 0, 2, 0])["delta_exact"] == \
        _cell(sc_cmp, [0, 0, 2, 0])["delta_exact"]

    # Repeating Apply (multiply 2 twice) cannot compound the delta.
    reset = ctl.edit_reset(EditResetRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="reset-q", expected_revision=redo.body["revision"], cursor=redo.body["cursor"],
    ))
    assert reset.status == 200 and reset.body["edit"]["edits"] == []
    base_req = {"revision": reset.body["revision"], "cursor": reset.body["cursor"]}
    m1 = ctl.edit_apply(_edit_req(
        EditApplyRequest, start, base_req, q_ev, "mul-1", sel, "multiply", {"factor": 2.0},
        expected_revision=base_req["revision"], cursor=base_req["cursor"],
    ))
    assert m1.status == 200, m1.body
    c1 = next(e for e in m1.body["edit"]["comparison"]["events"] if e["event_index"] == q_ev["index"])
    cell1 = _cell(c1, [0, 2, 0, 0])
    assert abs(cell1["after"] - cell1["before"] * 2.0) < 1e-12
    m2 = ctl.edit_apply(_edit_req(
        EditApplyRequest, start, m1.body, q_ev, "mul-2", sel, "multiply", {"factor": 2.0},
        expected_revision=m1.body["revision"], cursor=m1.body["cursor"],
    ))
    assert m2.status == 200 and m2.body["edit_result"]["deduplicated"] is True
    assert len(m2.body["edit"]["edits"]) == 1
    c2 = next(e for e in m2.body["edit"]["comparison"]["events"] if e["event_index"] == q_ev["index"])
    assert _cell(c2, [0, 2, 0, 0])["after_exact"] == cell1["after_exact"]


def test_edit_rejections_are_atomic_and_terminal_values(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start, snap, events = _run_to_complete(ctl, s)
    q_ev = next(e for e in events if e["operation"] == "q")
    sel = {"axes": [
        {"axis": "batch", "index": 0}, {"axis": "token", "index": 2},
        {"axis": "head", "index": 0}, {"axis": "d_head", "index": 0},
    ]}
    before = {"revision": s.revision, "cache": s.cache.version, "ctx": [dict(t) for t in s.ctx]}
    cur = {"revision": snap["revision"], "cursor": snap["cursor"]}

    def apply(cid, action="scalar", params=None, selection=None, **kw):
        pay = {"expected_revision": cur["revision"], "cursor": cur["cursor"]}
        pay.update(kw)
        return ctl.edit_apply(_edit_req(
            EditApplyRequest, start, snap, q_ev, cid, selection or sel, action,
            {"value": 2.0} if params is None and action == "scalar" else (params or {}), **pay,
        ))

    bad_paste = apply("bad-paste", action="paste", params={"text": "[1,"})
    assert bad_paste.status == 400 and bad_paste.body["error"]["details"]["reason"] == "malformed_paste"
    bad_nan = apply("bad-nan", params={"value": float("nan")})
    assert bad_nan.status == 400 and bad_nan.body["error"]["details"]["reason"] == "nonfinite_value"
    stale = apply("stale-fp", event_fingerprint="sha256:stale")
    assert stale.status == 409 and stale.body["error"]["code"] == "stale"
    oob = apply("oob", selection={"axes": [{"axis": "batch", "index": 0}, {"axis": "token", "index": 9}]})
    assert oob.status == 400 and oob.body["error"]["details"]["reason"] == "selection_out_of_bounds"
    status = ctl.status(StatusRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
    )).body
    assert status["edit"]["edits"] == [] and status["edit"]["active"] is False
    assert s.revision == before["revision"] and s.cache.version == before["cache"] and [dict(t) for t in s.ctx] == before["ctx"]

    # One valid zero edit, then undo/retry: exact base is restored and no delta compounds.
    zero = apply("zero-1", action="zero", params={})
    assert zero.status == 200, zero.body
    cur = {"revision": zero.body["revision"], "cursor": zero.body["cursor"]}
    zcell = _cell(next(e for e in zero.body["edit"]["comparison"]["events"] if e["event_index"] == q_ev["index"]), [0, 2, 0, 0])
    assert zcell["after"] == 0.0 and zcell["delta"] == -zcell["before"]
    undo = ctl.edit_undo(EditUndoRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="undo-zero", expected_revision=cur["revision"], cursor=cur["cursor"],
    ))
    assert undo.status == 200 and undo.body["edit"]["edits"] == []
    retry_req = _edit_req(
        EditApplyRequest, start, single_snap(undo.body), q_ev, "zero-1-retry", sel, "zero", {},
        expected_revision=undo.body["revision"], cursor=undo.body["cursor"],
    )
    retry = ctl.edit_apply(retry_req)
    assert retry.status == 200 and retry.body["command"]["replayed"] is False
    assert len(retry.body["edit"]["edits"]) == 1
    # Retrying the exact same command_id replays the original acknowledgement without compounding.
    retry_again = ctl.edit_apply(retry_req)
    assert retry_again.status == 200 and retry_again.body["command"]["replayed"] is True
    assert len(retry_again.body["edit"]["edits"]) == 1
    zcell2 = _cell(next(e for e in retry_again.body["edit"]["comparison"]["events"] if e["event_index"] == q_ev["index"]), [0, 2, 0, 0])
    assert zcell2["after_exact"] == zcell["after_exact"]


def single_snap(body):
    return {"revision": body["revision"], "cursor": body["cursor"]}


def test_child_run_extends_past_parent_pause_horizon(tmp_path):
    """Resumed generation: an edit made at an early pause can catch up and compare."""
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, max_tokens=3, prefill="parallel")
    paused = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-q",
        until=RunUntilTarget(kind="predicate", predicate={"operation": "q", "phase": "prefill"}),
    ))
    assert paused.status == 200 and paused.body["state"] == "paused", paused.body
    hist = ctl.history(HistoryRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500,
    ))
    q_ev = next(e for e in hist.body["events"] if e["operation"] == "q")
    sel = {"axes": [
        {"axis": "batch", "index": 0}, {"axis": "token", "index": 2},
        {"axis": "head", "index": 0}, {"axis": "d_head", "index": 0},
    ]}
    ap = ctl.edit_apply(_edit_req(
        EditApplyRequest, start, paused.body, q_ev, "apply-ext", sel, "scalar", {"value": 1.0},
    ))
    assert ap.status == 200, ap.body
    old_horizon = ap.body["edit"]["child"]["computed_through_event"] + 64
    resumed = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-parent-complete",
        revision=ap.body["revision"], cursor=ap.body["cursor"],
        until=RunUntilTarget(kind="complete"), max_steps=5000,
    ))
    assert resumed.status == 200 and resumed.body["state"] == "complete", resumed.body
    ran = ctl.edit_run(_control_req(
        EditRunRequest, start, "child-catch-up",
        revision=resumed.body["revision"], cursor=resumed.body["cursor"], max_steps=512,
    ))
    assert ran.status == 200, ran.body
    child = ran.body["edit"]["comparison"]["child"]
    assert child["computed_through_event"] > old_horizon, child
    assert child["status"] == "complete", child
    meta = ran.body["edit"]["comparison"]["metadata_events"]
    assert any(m.get("changed") for m in meta), meta
