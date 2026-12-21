"""Focused checks for ticket 25: attention 3D graph orientation/identity,
filtering mass accounting, masked-vs-zero-vs-uncomputed, compare layers and
isolated block/force + value-ablation edits."""
from __future__ import annotations

import copy
import math

import pytest

from lab.control import (
    Attention3DRequest,
    ControlManager,
    MixApplyRequest,
    RunUntilRequest,
    RunUntilTarget,
    ScoresApplyRequest,
    StartRequest,
)
from test_v2_control import _TinyTok, _control_req, _new_session, _write_tiny_dir


def _base(start, snap):
    return {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
    }


def test_attention3d_orientation_mass_masking_compare_and_isolated_edits(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))  # repeated token text 3 at indices 0 and 2
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-attn", expected_revision=s.revision,
        prompt="aba", prompt_mode="raw", generate=False, prefill="parallel",
    )).body

    # Pause after slot 0 attention has produced z but before later slots run.
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-to-attn-add",
        until=RunUntilTarget(kind="operation", operation="attn_add", slot=0), max_steps=5000,
    ))
    assert run.status == 200 and run.body["state"] == "paused", run.body
    snap = run.body
    base = _base(start, snap)
    rec = ctl._controls[start["control_id"]]
    tok_uids = [int(t["uid"]) for t in s.ctx]
    assert tok_uids == [73, 74, 75]
    # Real recorded event token UIDs match the current context and are used as identity.
    scores_ev = next(ev for ev in rec.history.events if ev["operation"] == "scores" and ev["slot"] == 0)
    assert [int(u) for u in scores_ev["token_uids"]] == tok_uids
    # ---- probability graph, top-N=1 sparse budget, causal orientation & repeated-token identity
    r = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="probability", top_n=1, query=2, key=2,
    ))
    assert r.status == 200, r.body
    body = r.body
    assert body["schema"] == "glassbox.v2.attention3d" and body["ok"] is True
    assert body["scope"]["graph_plan"] == s.viewport_scope()["graph_plan"]
    assert [int(t["uid"]) for t in body["axes"]["query"]] == tok_uids
    assert [int(t["uid"]) for t in body["axes"]["key"]] == tok_uids
    assert body["identity"]["token_uids_source"] == "recorded_event_token_uids"
    rep = [x for x in body["identity"]["repeated_tokens"] if x["text"] == str(int(s.ctx[0]["id"]))]
    assert rep and rep[0]["indices"] == [0, 2] and rep[0]["uids"] == [73, 75]
    assert len(set(rep[0]["uids"])) == 2
    assert body["axes"]["stack"][0]["computed"] is True
    # Causal orientation: query row 0 masks future keys 1 and 2; query row 2 allows key 1.
    by_id = {c["id"]: c for c in body["cells"]}
    sel0 = body["selection"]
    assert sel0["query_uid"] == 75 and sel0["key_uid"] == 75
    cell_masked = next(
        c for c in body["cells"]
        if c["stack_index"] == 0 and c["query_index"] == 0 and c["key_index"] == 2
    )
    cell_allowed = next(
        c for c in body["cells"]
        if c["stack_index"] == 0 and c["query_index"] == 2 and c["key_index"] == 1
    )
    assert cell_masked["masked"] is True and cell_masked["status"] == "masked"
    assert cell_masked["value"] is None and cell_masked["softmax"] is None
    assert cell_masked["post_hook_mass"] is None and cell_masked["contribution"] is None
    assert "causal_future" in cell_masked["mask_reasons"]
    assert cell_allowed["masked"] is False and cell_allowed["status"] == "computed"
    assert 0.0 < float(cell_allowed["value"]) <= 1.0
    # Every masked cell is an explicit null gap, never a real zero weight.
    masked_cells = [c for c in body["cells"] if c["masked"]]
    assert masked_cells and all(c["value"] is None and c["softmax"] is None for c in masked_cells)
    assert all(not (e["masked"]) for e in body["edges"])

    # Filtering accounts for all mass: kept/filtered + remainder = total allowed; masked mass 0.
    mass = body["mass"]
    assert mass["computed"] is True and mass["accounting_ok"] is True
    assert mass["softmax_accounting_ok"] is True
    assert mass["masked_mass_zero"] is True and abs(mass["masked_post_hook_mass"]) < 1e-12
    assert mass["kept_count"] == 1 and mass["allowed_count"] == 3 and mass["omitted_count"] == 2
    assert mass["filtered_post_hook_mass"] + mass["remainder_post_hook_mass"] == pytest.approx(mass["total_post_hook_mass"], abs=1e-9)
    assert mass["filtered_softmax_mass"] + mass["remainder_softmax_mass"] == pytest.approx(mass["total_softmax_mass"], abs=1e-9)
    assert mass["total_post_hook_mass"] == pytest.approx(1.0, abs=1e-6)
    assert body["stats"]["edges"] <= 2  # top-1 kept + optional selected drilldown extra
    assert sum(1 for e in body["edges"] if e["in_top_n"]) == 1
    # top_n=0 means all allowed keys; no remainder, no drilldown extra.
    r_all = ctl.attention3d(Attention3DRequest(**base, stack="heads", surface="probability", top_n=0, query=2, key=1))
    assert r_all.status == 200, r_all.body
    b_all = r_all.body
    assert b_all["mass"]["kept_count"] == 3 and b_all["mass"]["omitted_count"] == 0
    assert abs(b_all["mass"]["remainder_post_hook_mass"]) < 1e-12
    assert len(b_all["edges"]) == 3 and all(e["in_top_n"] and not e["drilldown_extra"] for e in b_all["edges"])

    # ---- score surface: masked cell stays a gap with pre-mask exact math available
    rs = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="score", top_n=8, query=0, key=2,
    ))
    assert rs.status == 200, rs.body
    sb = rs.body
    assert sb["selected_edge"]["masked"] is True and sb["selected_edge"]["value"] is None
    assert sb["selected_edge"]["sign"] is None
    assert "causal_future" in sb["selected_edge"]["mask"]["reasons"]
    assert sb["selected_edge"]["score"]["value"] is not None  # pre-mask logit still inspectable
    assert sb["selected_edge"]["dot_terms"]["available"] is True
    # Query 0 has only key 0 allowed; masked keys never appear as edges.
    assert all(e["query_index"] == 0 and e["key_index"] == 0 for e in sb["edges"])

    # ---- signed contribution surface + exact edge math (negative sign explicit)
    rc = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="contribution", dim=1, top_n=8, query=2, key=1,
    ))
    assert rc.status == 200, rc.body
    cb = rc.body
    se = cb["selected_edge"]
    assert se["computed"] is True and se["masked"] is False
    assert se["contribution"]["signed_contribution"] == pytest.approx(
        se["contribution"]["post_hook_mass"] * se["contribution"]["v_at_dim"], rel=1e-12, abs=1e-12
    )
    assert se["sign"] in ("positive", "negative", "zero")
    assert se["contribution"]["sign"] == se["sign"]
    if float(se["value"]) < 0:
        assert se["sign"] == "negative" and se["contribution"]["signed_contribution_exact"].startswith("-")
    assert cb["selected_edge"]["validation"]["derived_z_matches_actual_pre_hook"] is True
    assert abs(cb["selected_edge"]["z_sum"]["actual_pre_hook_value_mix"] - cb["selected_edge"]["z_sum"]["derived_signed_sum"]) <= 1e-4
    # selected edge source cache slot metadata is present
    assert "source_cache_slot_label" in cb["selected_edge"]["source_cache"]
    # compare layer 1 is uncomputed at this paused cursor (no run-ahead)
    rs_cmp = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="probability", top_n=8, query=2, key=1, compare_slot=1,
    ))
    assert rs_cmp.status == 200, rs_cmp.body
    assert rs_cmp.body["compare"]["available"] is False
    assert rs_cmp.body["compare"]["reason"] == "uncomputed_future_slot_or_operation"
    assert rs_cmp.body["selected_edge"]["compare"]["available"] is False
    # slot stack marks uncomputed layer 1 explicitly and does not expose values for it
    rst = ctl.attention3d(Attention3DRequest(
        **base, stack="slots", surface="probability", top_n=8,
    ))
    assert rst.status == 200, rst.body
    tb = rst.body
    assert [(x["slot"], x["computed"]) for x in tb["axes"]["stack"]] == [(0, True), (1, False)]
    slot1_cells = [c for c in tb["cells"] if c["slot"] == 1]
    assert slot1_cells and all((not c["computed"]) and c["missing"] and (not c["masked"]) and c["value"] is None for c in slot1_cells)
    assert all(c["missing_reason"] == "uncomputed_future_slot_or_operation" for c in slot1_cells)
    assert tb["stats"]["uncomputed_cells"] == 9

    # ---- run to complete: both slots recorded, compare layers available with exact float64 delta
    run_done = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-complete",
        until=RunUntilTarget(kind="complete"), max_steps=5000, revision=snap["revision"], cursor=snap["cursor"],
    ))
    assert run_done.status == 200 and run_done.body["state"] == "complete", run_done.body
    snap_done = run_done.body
    base_done = _base(start, snap_done)
    rc2 = ctl.attention3d(Attention3DRequest(
        **base_done, stack="heads", surface="contribution", dim=0, top_n=8,
        query=2, key=1, compare_slot=1,
    ))
    assert rc2.status == 200, rc2.body
    b2 = rc2.body
    assert b2["compare"]["available"] is True and b2["compare"]["computed"] is True
    # Compare-slot boundary: stops at slot 1 pattern (not later slot 1 value_mix/z/o_proj/adds).
    pattern1_ev = next(ev for ev in ctl._controls[start["control_id"]].history.events if ev["operation"] == "pattern" and ev["slot"] == 1)
    assert b2["capture_boundary_event"] == int(pattern1_ev["index"])
    assert b2["replay"]["parent_recorded_replay"]["last_operation"] == "pattern"
    assert b2["replay"]["parent_recorded_replay"]["last_slot"] == 1
    csel = b2["selected_edge"]["compare"]
    assert csel["available"] is True
    a_val = b2["selected_edge"]["value"]
    b_val = csel["value"]
    assert csel["delta"] == pytest.approx(float(b_val) - float(a_val), rel=1e-12, abs=1e-12)
    assert csel["changed"] is (csel["delta"] != 0.0)
    # delta surface cells carry values for finite non-masked pairs; masked cells remain masked gaps
    cmp_cells = [c for c in b2["cells"] if c["computed"] and not c["masked"]]
    assert any(c.get("delta") is not None for c in cmp_cells)
    assert all(c.get("delta") is None for c in b2["cells"] if c["masked"])

    # Parent session baseline at the completed boundary; isolated workspace edits must not mutate it.
    parent_session = {
        "revision": s.revision, "compute_revision": s.compute_revision,
        "cache_version": s.cache.version, "cache_meta": [dict(x) for x in s.cache.meta],
        "ctx": [dict(t) for t in s.ctx], "interventions": copy.deepcopy(s.interventions),
    }

    # ---- block edit via ScoresEngine isolated workspace: only selected child edge lost
    blk = ctl.scores_apply(ScoresApplyRequest(
        **{k: base_done[k] for k in ("control_id", "owner_capability")},
        command_id="attn-block", expected_revision=snap_done["revision"], cursor=snap_done["cursor"],
        op="edit", params={
            "edit": {"kind": "block", "slot": 0, "head": 0, "token": 2, "key": 1},
            "inspect": {"slot": 0, "head": 0, "token": 2, "key": 1},
        },
    ))
    assert blk.status == 200 and blk.body["ok"] is True, blk.body
    snap_blk = blk.body
    base_blk = _base(start, snap_blk)
    rb = ctl.attention3d(Attention3DRequest(
        **base_blk, stack="heads", surface="probability", top_n=8, query=2, key=1, compare_slot=1,
    ))
    assert rb.status == 200, rb.body
    bb = rb.body
    bsel = bb["selected_edge"]
    assert bsel["masked"] is True and bsel["value"] is None and bsel["probability"]["post_hook_mass"] is None
    assert "user_block" in bsel["mask"]["reasons"]
    assert all(not (e["key_index"] == 1 and e["head"] == 0) for e in bb["edges"])
    assert bb["edit_state"]["child_active"] is True and bb["edit_state"]["parent_untouched"] is True
    assert bb["mass"]["accounting_ok"] is True and abs(bb["mass"]["masked_post_hook_mass"]) < 1e-12
    # The parent session is untouched by the isolated child edit.
    assert s.revision == parent_session["revision"]
    assert s.cache.version == parent_session["cache_version"]
    assert [dict(x) for x in s.cache.meta] == parent_session["cache_meta"]
    assert [int(t["uid"]) for t in s.ctx] == tok_uids
    assert s.interventions == parent_session["interventions"]

    # reset scores workspace, then apply a V-ablation through MixEngine isolated workspace
    rst_scores = ctl.scores_apply(ScoresApplyRequest(
        **{k: base_blk[k] for k in ("control_id", "owner_capability")},
        command_id="attn-scores-reset", expected_revision=snap_blk["revision"], cursor=snap_blk["cursor"],
        op="reset", params={},
    ))
    assert rst_scores.status == 200, rst_scores.body
    snap_rst = rst_scores.body
    base_rst = _base(start, snap_rst)
    before_mix = ctl.attention3d(Attention3DRequest(
        **base_rst, stack="heads", surface="contribution", dim=0, top_n=0, query=2, key=1,
    )).body["selected_edge"]["value"]
    assert before_mix is not None and abs(float(before_mix)) > 1e-9
    mix = ctl.mix_apply(MixApplyRequest(
        **{k: base_rst[k] for k in ("control_id", "owner_capability")},
        command_id="attn-ablate-v", expected_revision=snap_rst["revision"], cursor=snap_rst["cursor"],
        op="edit", params={
            "edit": {"kind": "zero", "anchor": "v", "slot": 0, "token": 1, "head": 0, "dim": 0},
            "inspect": {"slot": 0, "head": 0, "token": 2, "key": 1, "dim": 0},
        },
    ))
    assert mix.status == 200 and mix.body["ok"] is True, mix.body
    snap_mix = mix.body
    base_mix = _base(start, snap_mix)
    rm = ctl.attention3d(Attention3DRequest(
        **base_mix, stack="heads", surface="contribution", dim=0, top_n=0, query=2, key=1,
    ))
    assert rm.status == 200, rm.body
    selm = rm.body["selected_edge"]
    assert selm["status"] == "zero" and selm["is_zero"] is True
    assert float(selm["value"]) == 0.0 and float(selm["contribution"]["v_at_dim"]) == 0.0
    assert rm.body["edit_state"]["child_active"] is True and rm.body["edit_state"]["parent_untouched"] is True
    assert rm.body["mass"]["accounting_ok"] is True
    # Parent session/cache/context stay untouched through the isolated ablation.
    assert s.revision == parent_session["revision"]
    assert s.cache.version == parent_session["cache_version"]
    assert [dict(x) for x in s.cache.meta] == parent_session["cache_meta"]
    assert [int(t["uid"]) for t in s.ctx] == tok_uids
    assert s.interventions == parent_session["interventions"]

    # ---- force edit backward-only validation and undo; stale cursor rejected
    undo_mix = ctl.mix_apply(MixApplyRequest(
        **{k: base_mix[k] for k in ("control_id", "owner_capability")},
        command_id="attn-mix-undo", expected_revision=snap_mix["revision"], cursor=snap_mix["cursor"],
        op="undo", params={},
    ))
    assert undo_mix.status == 200, undo_mix.body
    snap_um = undo_mix.body
    base_um = _base(start, snap_um)
    forced = ctl.scores_apply(ScoresApplyRequest(
        **{k: base_um[k] for k in ("control_id", "owner_capability")},
        command_id="attn-force", expected_revision=snap_um["revision"], cursor=snap_um["cursor"],
        op="edit", params={
            "edit": {"kind": "force", "slot": 0, "head": 0, "token": 2, "key": 0},
            "inspect": {"slot": 0, "head": 0, "token": 2, "key": 0},
        },
    ))
    assert forced.status == 200 and forced.body["ok"] is True, forced.body
    snap_forced = forced.body
    base_forced = _base(start, snap_forced)
    rf = ctl.attention3d(Attention3DRequest(
        **base_forced, stack="heads", surface="probability", top_n=0, query=2, key=0,
    ))
    assert rf.status == 200, rf.body
    assert rf.body["selected_edge"]["probability"]["post_hook_mass"] == pytest.approx(1.0, abs=1e-6)
    assert rf.body["selected_edge"]["masked"] is False
    # force on future key is rejected atomically (no mutation)
    rev_before = snap_forced["revision"]
    bad = ctl.scores_apply(ScoresApplyRequest(
        **{k: base_forced[k] for k in ("control_id", "owner_capability")},
        command_id="attn-force-future", expected_revision=snap_forced["revision"], cursor=snap_forced["cursor"],
        op="edit", params={
            "edit": {"kind": "force", "slot": 0, "head": 0, "token": 0, "key": 2},
            "inspect": {"slot": 0, "head": 0, "token": 0, "key": 2},
        },
    ))
    assert bad.status == 400 and bad.body["ok"] is False
    assert bad.body["error"]["details"]["reason"] == "force_requires_backward_key"
    assert ctl._controls[start["control_id"]].revision == rev_before
    # stale cursor is rejected by attention graph scope guard
    stale = ctl.attention3d(Attention3DRequest(**{**base_forced, "cursor": snap["cursor"]}, stack="heads", surface="score"))
    assert stale.status == 409 and stale.body["error"]["code"] == "stale"


def test_attention3d_bounded_replay_stops_at_needed_boundary_and_forecast_is_separate(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-attn-bound", expected_revision=s.revision,
        prompt="aba", prompt_mode="raw", generate=False, prefill="parallel",
    )).body
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-to-attn-add",
        until=RunUntilTarget(kind="operation", operation="attn_add", slot=0), max_steps=5000,
    )).body
    assert run["state"] == "paused"
    base = _base(start, run)
    rec = ctl._controls[start["control_id"]]
    hist = rec.history
    z_ev = next(ev for ev in hist.events if ev["operation"] == "z" and ev["slot"] == 0)

    # Wrap the model's forward generator to observe exactly which operations a graph request executes.
    seen: list[tuple[str, int]] = []
    orig_fwd = m._forward_sequence

    def wrapped_fwd(*args, **kwargs):
        gen = orig_fwd(*args, **kwargs)
        try:
            while True:
                try:
                    step = next(gen)
                except StopIteration as stop:
                    return stop.value
                seen.append((str(getattr(step, "operation", "")), int(getattr(step, "slot", -1))))
                yield step
        finally:
            try:
                gen.close()
            except Exception:
                pass

    m._forward_sequence = wrapped_fwd
    try:
        # Recorded parent view: bounded replay stops at selected slot 0 z (latest needed event);
        # no o_proj/attn_add or later layer operations are executed.
        seen.clear()
        rp = ctl.attention3d(Attention3DRequest(
            **base, stack="heads", surface="probability", top_n=1, query=2, key=1,
        ))
        assert rp.status == 200, rp.body
        bp = rp.body
        assert bp["provenance"] == "recorded_pass_replay"
        assert bp["capture_boundary_event"] == int(z_ev["index"])
        assert bp["replay"]["parent_recorded_replay"]["last_event_index"] == int(z_ev["index"])
        assert bp["replay"]["parent_recorded_replay"]["last_operation"] == "z"
        assert bp["replay"]["parent_recorded_replay"]["last_slot"] == 0
        assert bp["replay"]["parent_recorded_replay"]["verified_fingerprints_through_boundary"] is True
        assert bp["replay"]["parent_recorded_replay"]["matched_events"] > 0
        assert bp["intervention_forecast"] is None
        assert seen, "expected bounded replay to execute recorded pass up to boundary"
        assert seen[-1] == ("z", 0), seen[-6:]
        assert ("q", 0) in seen and ("z", 0) in seen
        assert all(slot <= 0 for _op, slot in seen)
        assert not any(op in ("o_proj", "attn_add") for op, _slot in seen)

        # Apply a Mix ablation (existing isolated workspace); the graph request itself is an explicit
        # forecast, bounded to the same recorded boundary and kept separate from the recorded baseline.
        mix = ctl.mix_apply(MixApplyRequest(
            **{k: base[k] for k in ("control_id", "owner_capability")},
            command_id="attn-fc-apply", expected_revision=run["revision"], cursor=run["cursor"],
            op="edit", params={
                "edit": {"kind": "zero", "anchor": "v", "slot": 0, "token": 1, "head": 0, "dim": 0},
                "inspect": {"slot": 0, "head": 0, "token": 2, "key": 1, "dim": 0},
            },
        ))
        assert mix.status == 200 and mix.body["ok"] is True, mix.body
        snap_fc = mix.body
        base_fc = _base(start, snap_fc)
        seen.clear()
        rf = ctl.attention3d(Attention3DRequest(
            **base_fc, stack="heads", surface="contribution", dim=0, top_n=1, query=2, key=1,
        ))
        assert rf.status == 200, rf.body
        bf = rf.body
        assert bf["provenance"] == "intervention_forecast"
        assert bf["replay"]["capture_is_intervention_forecast"] is True
        assert bf["intervention_forecast"]["active"] is True
        assert bf["intervention_forecast"]["separate_from_recorded"] is True
        assert bf["intervention_forecast"]["merged_into_recorded"] is False
        assert bf["recorded_replay"]["provenance"] == "recorded_pass_replay"
        assert bf["recorded_baseline"]["provenance"] == "recorded_pass_replay"
        assert bf["selected_edge"]["provenance"] == "intervention_forecast"
        assert bf["selected_edge"]["recorded_baseline"]["provenance"] == "recorded_pass_replay"
        assert bf["selected_edge"]["recorded_baseline"]["value"] != bf["selected_edge"]["value"]
        assert bf["mass"]["recorded_baseline"]["provenance"] == "recorded_pass_replay"
        fc_cells = [c for c in bf["cells"] if c.get("computed")]
        assert fc_cells and all("recorded_value" in c and c["provenance"] == "intervention_forecast" for c in fc_cells)
        # Forecast replay is also bounded: it stops at the same z event of slot 0.
        assert bf["capture_boundary_event"] == int(z_ev["index"])
        assert seen[-1] == ("z", 0), seen[-6:]
        assert all(slot <= 0 for _op, slot in seen)
        assert not any(op in ("o_proj", "attn_add") for op, _slot in seen)
    finally:
        m._forward_sequence = orig_fwd


def test_attention3d_long_prompt_auto_row_window_explicit_range_and_honest_mass(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    prompt = "a" * 65  # T=65, H=4 -> full heads grid 4*65*65=16900 > 16384
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-attn-long", expected_revision=s.revision,
        prompt=prompt, prompt_mode="raw", generate=False, prefill="parallel",
    )).body
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-long",
        until=RunUntilTarget(kind="operation", operation="attn_add", slot=0), max_steps=5000,
    )).body
    assert run["state"] == "paused"
    assert len(s.ctx) == 65
    base = _base(start, run)

    # Default over-limit request does not dead-end 413: it returns an automatic selected-row window.
    r = ctl.attention3d(Attention3DRequest(**base, stack="heads", surface="probability"))
    assert r.status == 200, r.body
    b = r.body
    cov = b["coverage"]
    assert cov["windowed"] is True and cov["complete"] is False and cov["automatic"] is True
    assert cov["reason"] == "grid_over_limit_auto_row_window"
    assert cov["query_start"] == 64 and cov["query_end"] == 65 and cov["query_count"] == 1 and cov["query_total"] == 65
    assert cov["key_start"] == 0 and cov["key_end"] == 65 and cov["key_count"] == 65 and cov["key_total"] == 65
    assert cov["grid"]["full_cells"] == 4 * 65 * 65 == 16900
    assert cov["grid"]["window_cells"] == 4 * 1 * 65 == 260
    assert cov["grid"]["max_cells"] == 16384 and cov["grid"]["within_limit"] is True
    assert b["stats"]["total_cells"] == 260 and len(b["cells"]) == 260
    assert b["stats"]["windowed"] is True and b["stats"]["full_grid_cells"] == 16900
    assert {c["query_index"] for c in b["cells"]} == {64}
    assert {c["key_index"] for c in b["cells"]} == set(range(65))
    # Mass stays honest over the full query row (all 65 keys), not window-truncated.
    assert b["mass"]["computed"] is True and b["mass"]["accounting_ok"] is True
    assert b["mass"]["allowed_count"] == 65
    assert b["mass"]["filtered_post_hook_mass"] + b["mass"]["remainder_post_hook_mass"] == pytest.approx(b["mass"]["total_post_hook_mass"], abs=1e-9)
    assert b["mass"]["total_post_hook_mass"] == pytest.approx(1.0, abs=1e-5)
    assert b["selected_edge"]["present"] is True

    # Explicit bounded query/key range selects just that submatrix (and exact selected edge still works outside it).
    r2 = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="score", top_n=0,
        query_start=0, query_count=8, key_start=10, key_count=5,
    ))
    assert r2.status == 200, r2.body
    b2 = r2.body
    cov2 = b2["coverage"]
    assert cov2["windowed"] is True and cov2["automatic"] is False and cov2["explicit"] is True
    assert cov2["reason"] == "explicit_query_key_range"
    assert (cov2["query_start"], cov2["query_end"], cov2["query_count"]) == (0, 8, 8)
    assert (cov2["key_start"], cov2["key_end"], cov2["key_count"]) == (10, 15, 5)
    assert cov2["grid"]["window_cells"] == 4 * 8 * 5 == 160
    assert len(b2["cells"]) == 160
    assert {c["query_index"] for c in b2["cells"]} == set(range(8))
    assert {c["key_index"] for c in b2["cells"]} == set(range(10, 15))
    assert cov2["selected_query_in_window"] is False and cov2["selected_key_in_window"] is False
    assert b2["selection"]["outside_window"] is True
    assert b2["selected_edge"]["outside_window"] is True
    assert b2["selected_edge"]["computed"] is True and b2["selected_edge"]["value"] is not None
    assert b2["mass"]["accounting_ok"] is True and b2["mass"]["allowed_count"] == 65

    # Explicit key-only window around the selected row: cells limited to keys 60..64, mass still full row.
    r3 = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="probability", query=64, key=0,
        query_start=64, query_count=1, key_start=60, key_count=5,
    ))
    assert r3.status == 200, r3.body
    b3 = r3.body
    assert len(b3["cells"]) == 20
    assert {c["key_index"] for c in b3["cells"]} == {60, 61, 62, 63, 64}
    assert b3["mass"]["allowed_count"] == 65 and b3["mass"]["accounting_ok"] is True
    assert b3["selected_edge"]["outside_window"] is True and b3["selected_edge"]["computed"] is True
    assert b3["mass"]["key_window"] == {"start": 60, "end": 65, "count": 5, "total": 65}

    # An explicitly requested oversized window still respects the hard server limit.
    bad = ctl.attention3d(Attention3DRequest(
        **base, stack="heads", surface="probability",
        query_start=0, query_count=65, key_start=0, key_count=65,
    ))
    assert bad.status == 413, bad.body
    assert bad.body["error"]["code"] == "oversized"
    assert bad.body["error"]["details"]["reason"] == "attention_cell_budget"


def test_attention3d_cached_decode_pass_replays_checkpoint_cache_prefix(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-attn-cached", expected_revision=s.revision,
        prompt="aba", prompt_mode="raw", generate=True, max_tokens=2, prefill="parallel",
    )).body
    from lab.control import StepRequest
    rec = ctl._controls[start["control_id"]]
    snap = start
    for i in range(400):
        res = ctl.step(StepRequest(
            **{k: start[k] for k in ("control_id", "owner_capability")},
            command_id=f"cached-step-{i}", expected_revision=snap["revision"], cursor=snap["cursor"],
        ))
        assert res.status == 200, res.body
        snap = res.body
        if snap.get("state") != "paused":
            break
        pending_pattern = [
            ev for ev in rec.history.events
            if len(s.ctx) > 3 and ev["operation"] == "pattern" and ev["slot"] == 0
            and [int(u) for u in ev.get("token_uids", [])] == [int(s.ctx[3]["uid"])]
        ]
        if pending_pattern:
            break
    assert snap["state"] == "paused" and len(s.ctx) == 4 and len(s.cache.meta) == 3
    base = _base(start, snap)
    r = ctl.attention3d(Attention3DRequest(**base, stack="heads", surface="probability", top_n=1))
    assert r.status == 200, r.body
    b = r.body
    assert b["provenance"] == "recorded_pass_replay"
    assert b["replay"]["cached_inputs_used"] is True
    assert b["replay"]["pass_modes_by_slot"] == {0: "cached"}
    assert b["replay"]["parent_recorded_replay"]["from_checkpoint_event"] > 0
    assert b["replay"]["parent_recorded_replay"]["checkpoint_cache_slots"] == 3
    assert b["replay"]["parent_recorded_replay"]["replayed_session_cache_slots"] == 3
    assert b["replay"]["parent_recorded_replay"]["matched_events"] > 0
    assert b["identity"]["primary_pass_mode"] == "cached"
    assert b["identity"]["cached_inputs_used"] is True
    # Only the pending query row (last context token) is computed; cached-prefix query rows stay uncomputed.
    comp_queries = sorted({c["query_index"] for c in b["cells"] if c["computed"]})
    assert comp_queries == [3]
    uncomputed = [c for c in b["cells"] if not c["computed"]]
    assert uncomputed and all(c["missing_reason"] == "token_not_in_recorded_pass" for c in uncomputed)
    # Key axis includes the cached prefix restored from the checkpoint snapshot + the pending token.
    assert {c["key_index"] for c in b["cells"] if c["computed"]} == {0, 1, 2, 3}
    assert b["selected_edge"]["computed"] is True
    assert b["selected_edge"]["query"]["index"] == 3
    assert b["selected_edge"]["source_cache"]["kind"] == "cache"
    assert b["selected_edge"]["source_cache"]["matches_recomputed"] is True
    assert b["mass"]["accounting_ok"] is True and b["mass"]["allowed_count"] == 4
    assert b["mass"]["total_post_hook_mass"] == pytest.approx(1.0, abs=1e-5)
