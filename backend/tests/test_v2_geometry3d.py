"""Focused checks for ticket 26: embedding geometry and residual paths in a frozen basis."""
from __future__ import annotations

import copy
import math

import pytest
import torch

from lab import geometry3d as G
from lab.control import (
    ControlManager,
    Geometry3DBasisRequest,
    Geometry3DDistanceRequest,
    Geometry3DEditApplyRequest,
    Geometry3DEditPreviewRequest,
    Geometry3DNeighborsRequest,
    Geometry3DRequest,
    Geometry3DSearchRequest,
    GeometryPointRef,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
    TensorSliceRequest,
)
from test_v2_control import _TinyTok, _control_req, _new_session, _write_tiny_dir


def _base(start, snap):
    return {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
    }


def _apply_base(req):
    return {
        "control_id": req["control_id"],
        "owner_capability": req["owner_capability"],
        "command_id": req.get("command_id"),
        "expected_revision": req["expected_revision"],
        "cursor": req["cursor"],
    }


def test_geometry_projection_math_acceptance():
    # ---- low-rank synthetic data: centered PCA recovers the exact subspace and explained variance
    torch.manual_seed(2612)
    Q = torch.linalg.qr(torch.randn(3, 12, dtype=torch.float64))[0]
    lat = torch.randn(40, 3, dtype=torch.float64)
    X = lat @ Q.T + torch.tensor([1.5, -2.0, 0.75], dtype=torch.float64)
    b = G.fit_projection_basis("pca", X)
    pr = G.project_vectors(b, X)
    assert b["explained_variance"]["applicable"] is True
    assert abs(b["explained_variance"]["cumulative_3"] - 1.0) < 1e-10
    assert b["explained_variance"]["effective_rank"] == 3
    assert float(pr["projection_error_norm"].max()) < 1e-10
    assert b["centering"]["applied"] is True and b["centering"]["mean_norm"] > 0
    # deterministic sign convention + repeatable fit: largest-magnitude loading positive, basis_id stable
    b2 = G.fit_projection_basis("pca", X)
    assert b["basis_id"] == b2["basis_id"]
    assert torch.allclose(b["axes"], b2["axes"], atol=0.0, rtol=0.0)
    for ax in range(3):
        row = b["axes"][ax]
        idx = int(torch.argmax(row.abs()).item())
        assert float(row[idx]) > 0.0 or float(row.abs().max()) == 0.0
    # loadings are the basis rows and top loadings reflect them
    assert torch.allclose(b["loadings"], b["axes"])
    for axis, item in enumerate(b["loadings_top"]):
        dim = item["entries"][0]["dim"]
        assert item["entries"][0]["loading"] == pytest.approx(float(b["axes"][axis, dim]))

    # rank-2 data: 3rd component is zero and cumulative explained variance is still 1
    X2 = lat[:, :2] @ torch.linalg.qr(torch.randn(2, 10, dtype=torch.float64))[0].T
    b_rank2 = G.fit_projection_basis("pca", X2)
    assert b_rank2["explained_variance"]["effective_rank"] == 2
    assert abs(b_rank2["explained_variance"]["cumulative_3"] - 1.0) < 1e-10
    assert float(b_rank2["axes"][2].abs().max()) == 0.0
    assert float(G.project_vectors(b_rank2, X2)["projection_error_norm"].max()) < 1e-10

    # ---- coincident vectors: zero variance, zero components/coords, zero error, no NaN
    Xc = torch.full((5, 8), 0.3, dtype=torch.float64)
    bc = G.fit_projection_basis("pca", Xc)
    pc = G.project_vectors(bc, Xc)
    assert bc["explained_variance"]["zero_variance"] is True
    assert bc["explained_variance"]["ratios"] == [0.0, 0.0, 0.0]
    assert bc["explained_variance"]["cumulative_3"] is None
    assert float(bc["axes"].abs().max()) == 0.0
    assert torch.equal(pc["coordinates"], torch.zeros((5, 3), dtype=torch.float64))
    assert float(pc["projection_error_norm"].max()) == 0.0
    pq = G.pair_distance(Xc[0], Xc[1])
    assert pq["coincident"] is True and pq["distance"] == 0.0 and pq["cosine"] == pytest.approx(1.0)

    # ---- named raw dimensions and seeded random projection
    raw = G.fit_projection_basis("raw", raw_dims=[5, 2, 9], d_model=12)
    assert raw["raw_dims"] == [5, 2, 9] and raw["explained_variance"]["applicable"] is False
    pr_raw = G.project_vectors(raw, X[:4, :12] if X.shape[1] == 12 else torch.arange(48, dtype=torch.float64).reshape(4, 12))
    X12 = torch.arange(48, dtype=torch.float64).reshape(4, 12)
    pr_raw = G.project_vectors(raw, X12)
    assert pr_raw["coordinates"][0].tolist() == [5.0, 2.0, 9.0]
    assert pr_raw["projection_error_norm"][0].item() == pytest.approx(math.sqrt(sum(float(i * i) for i in range(12) if i not in (5, 2, 9))))
    r1 = G.fit_projection_basis("random", d_model=16, seed=3)
    r2 = G.fit_projection_basis("random", d_model=16, seed=3)
    r3 = G.fit_projection_basis("random", d_model=16, seed=4)
    assert r1["basis_id"] == r2["basis_id"] and r1["basis_id"] != r3["basis_id"]
    assert r1["explained_variance"]["applicable"] is False
    assert torch.allclose(r1["axes"] @ r1["axes"].T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    Xr = torch.randn(6, 16, dtype=torch.float64)
    pr_r = G.project_vectors(r1, Xr)
    assert torch.all(pr_r["projection_error_norm"] >= 0)
    # orthonormal projection cannot increase distance
    assert float(torch.linalg.vector_norm(pr_r["coordinates"][0] - pr_r["coordinates"][1])) <= float(torch.linalg.vector_norm(Xr[0] - Xr[1])) + 1e-12

    # ---- inverse projection delta: changes only projected axes; minimal-norm pca delta
    delta = torch.tensor([0.25, -0.5, 0.75], dtype=torch.float64)
    dh = G.inverse_projection_delta(b, delta)
    x0 = X[0]
    x1 = x0 + dh
    y0 = G.project_vectors(b, x0.reshape(1, -1))["coordinates"][0]
    y1 = G.project_vectors(b, x1.reshape(1, -1))["coordinates"][0]
    assert torch.allclose(y1 - y0, delta, atol=1e-10)
    assert float(torch.linalg.vector_norm(dh)) == pytest.approx(float(torch.linalg.vector_norm(delta)), rel=1e-9)
    dh_raw = G.inverse_projection_delta(raw, delta)
    assert dh_raw[5] == pytest.approx(0.25) and dh_raw[2] == pytest.approx(-0.5) and dh_raw[9] == pytest.approx(0.75)
    assert float(dh_raw.norm()) == pytest.approx(float(torch.tensor([0.25, -0.5, 0.75]).norm()))

    # ---- tied distances: deterministic id tie-break, explicit tie groups, competition ranks
    q = torch.zeros(4, dtype=torch.float64)
    cand = torch.stack([
        torch.tensor([1.0, 0, 0, 0], dtype=torch.float64),
        torch.tensor([1.0, 0, 0, 0], dtype=torch.float64),
        torch.tensor([2.0, 0, 0, 0], dtype=torch.float64),
    ])
    ranked = G.rank_original_neighbors(q, cand, ["b", "a", "c"], 3)
    assert [r["id"] for r in ranked] == ["a", "b", "c"]
    assert ranked[0]["tied"] and ranked[1]["tied"] and not ranked[2]["tied"]
    assert ranked[0]["tie_group_size"] == 2 and ranked[1]["tie_group_size"] == 2
    assert ranked[0]["competition_rank"] == 1 and ranked[1]["competition_rank"] == 1 and ranked[2]["competition_rank"] == 3
    assert G.pair_distance(torch.zeros(3), torch.ones(3))["cosine_defined"] is False


def test_geometry_control_fixed_basis_lasso_forecast_and_guards(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))  # repeated token text 3 at indices 0 and 2
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-geom", expected_revision=s.revision,
        prompt="aba", prompt_mode="raw", generate=False, prefill="parallel",
    )).body
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-to-resid", until=RunUntilTarget(kind="operation", operation="resid_post", slot=0), max_steps=5000,
    ))
    assert run.status == 200 and run.body["state"] == "paused", run.body
    snap = run.body
    base = _base(start, snap)
    rec = ctl._controls[start["control_id"]]
    history = rec.history
    events_before = int(history.next_index)
    tok_uids = [int(t["uid"]) for t in s.ctx]
    assert tok_uids == [73, 74, 75]

    # ---- paused geometry view: vocab + context hidden points, explicit missing future slot, bounded replay
    r = ctl.geometry3d(Geometry3DRequest(**base, projection="pca", vocab_count=16))
    assert r.status == 200, r.body
    b = r.body
    assert b["schema"] == "glassbox.v2.geometry3d" and b["ok"] is True
    assert b["scope"]["graph_plan"] == s.viewport_scope()["graph_plan"]
    assert b["provenance"] == "recorded_pass_replay"
    assert b["basis"]["auto_fitted"] is True and b["basis"]["frozen"] is False
    assert b["basis"]["explained_variance"]["applicable"] is True
    assert b["basis"]["centering"]["applied"] is True
    assert len(b["basis"]["loadings"]) == 3 and len(b["basis"]["loadings"][0]) == m.d
    assert b["projection_diagnostics"]["projection_error"]["count"] == len(b["points"])
    assert b["replay"]["bounded_to_latest_needed_recorded_boundary"] is True
    assert b["replay"]["no_later_ops_executed"] is True and b["replay"]["after_boundary_ops_executed"] == 0
    resid_ev = next(ev for ev in history.events if ev["operation"] == "resid_post" and ev["slot"] == 0)
    assert b["capture_boundary_event"] == int(resid_ev["index"])
    assert b["replay"]["parent_recorded_replay"]["last_operation"] == "resid_post"
    assert b["replay"]["parent_recorded_replay"]["last_slot"] == 0
    # repeated token texts keep distinct token UIDs in context points/trajectories
    embed_pts = [p for p in b["points"] if p["kind"] == "embed"]
    assert sorted(p["token_uid"] for p in embed_pts) == tok_uids
    assert [t["token_uid"] for t in b["trajectories"]] == tok_uids
    # slot 1 is uncomputed at the paused cursor: explicit missing, never fabricated coordinates
    missing_slot1 = [mp for mp in b["missing_points"] if mp["slot"] == 1]
    assert len(missing_slot1) == 3 and all(mp["missing_reason"] == "uncomputed_future_slot_or_operation" for mp in missing_slot1)
    assert all(mp["computed"] is False and "coordinates" not in mp for mp in missing_slot1)
    traj0 = b["trajectories"][0]
    assert [(p["slot"], p["computed"]) for p in traj0["points"]] == [(-1, True), (0, True), (1, False)]
    assert len(traj0["segments"]) == 1 and traj0["segments"][0]["original_distance"] > 0
    assert b["labels"]["trajectories"] and "original" in b["labels"]["distances"]
    # exact hidden-vector link metadata and live slice API parity
    tgt = next(p for p in b["points"] if p["kind"] == "resid_post" and p["token_uid"] == tok_uids[1] and p["slot"] == 0)
    hv = tgt["hidden_vector"]
    assert hv["event_index"] == int(resid_ev["index"]) and hv["operation"] == "resid_post"
    assert hv["fingerprint"] == resid_ev["fingerprint"] and hv["token_row_index"] == 1
    assert hv["link"]["kind"] == "tensor_slice" and hv["link"]["api"] == "/api/control/tensor/slice"
    assert "recorded_replay" not in tgt and "vec" not in tgt
    sl = ctl.tensor_slice(TensorSliceRequest(**base, event_index=hv["event_index"], selection={"axes": hv["selection_hint"]["axes"]}, offset=0, limit=8))
    assert sl.status == 200, sl.body
    page = sl.body
    assert page["page"]["total"] == m.d and page["page"]["returned"] == 8
    raw_row = page["page"]["cells"][0]["exact"]
    assert isinstance(raw_row, str)
    # no recorded history was extended or executed beyond the paused boundary by geometry reads
    assert int(history.next_index) == events_before
    assert b["stats"]["missing_context_points"] == 3 and b["coverage"]["context"]["by_source"]["resid_post:1"]["computed"] == 0

    # stale revision/cursor guards
    stale_rev = ctl.geometry3d(Geometry3DRequest(**{**base, "expected_revision": snap["revision"] + 5}, projection="pca"))
    assert stale_rev.status == 409 and stale_rev.body["error"]["details"]["reason"] == "revision_mismatch"
    stale_cur = ctl.geometry3d(Geometry3DRequest(**{**base, "cursor": "v1:c999:r0"}, projection="pca"))
    assert stale_cur.status == 409 and stale_cur.body["error"]["details"]["reason"] == "cursor_mismatch"

    # ---- vocabulary search
    sr = ctl.geometry3d_search(Geometry3DSearchRequest(**base, query="#3", limit=8))
    assert sr.status == 200 and sr.body["matches"][0]["token_id"] == 3 and sr.body["matches"][0]["exact"] is True
    sr_bad = ctl.geometry3d_search(Geometry3DSearchRequest(**base, query="#99999", limit=8))
    assert sr_bad.status == 400

    # ---- explicit basis fit is required for inverse-projection edits
    early = ctl.geometry3d_edit_preview(Geometry3DEditPreviewRequest(
        **base, target=GeometryPointRef(kind="resid_post", uid=tok_uids[1], slot=0), delta_projected=[0.25, -0.5, 0.125],
    ))
    assert early.status == 409 and early.body["error"]["details"]["reason"] == "no_frozen_basis"

    # ---- fit & freeze basis explicitly; reuse it for lasso, neighbors, distances and before/after
    fit = ctl.geometry3d_basis(Geometry3DBasisRequest(**base, action="fit", projection="pca", fit_sample="context", vocab_count=16))
    assert fit.status == 200 and fit.body["ok"] is True, fit.body
    fb = fit.body
    bid = fb["basis_id"]
    assert fb["frozen"] is True and fb["basis"]["frozen"] is True
    assert fb["basis"]["fitted_sample"]["requested"] == "context"
    assert fb["basis"]["fitted_sample"]["context"]["included"] == 6  # embed + resid_post slot0 for 3 tokens
    assert fb["basis"]["fitted_sample"]["context"]["provenance"] == "recorded_pass_replay"
    assert len(fb["basis"]["loadings"]) == 3 and len(fb["basis"]["loadings"][0]) == m.d
    vf1 = ctl.geometry3d(Geometry3DRequest(**base, projection="pca", basis_id=bid, vocab_count=16))
    assert vf1.status == 200
    assert vf1.body["basis_id"] == bid and vf1.body["basis"]["frozen"] is True and vf1.body["basis"]["auto_fitted"] is False
    assert vf1.body["basis"]["compatible"] is True and vf1.body["comparison_allowed"] is True
    # unknown basis id is a stale-basis guard
    bad_basis = ctl.geometry3d(Geometry3DRequest(**base, projection="pca", basis_id="gb-does-not-exist"))
    assert bad_basis.status == 409 and bad_basis.body["error"]["details"]["reason"] == "stale_basis"
    # lasso over displayed points (including an unknown id)
    v_lasso = ctl.geometry3d(Geometry3DRequest(
        **base, projection="pca", basis_id=bid, vocab_count=16,
        lasso_ids=["vocab:tok0", "vocab:tok1", f"ctx:embed:uid{tok_uids[1]}", "unknown:point"],
    ))
    assert v_lasso.status == 200
    lasso = v_lasso.body["lasso"]
    assert lasso["count"] == 3 and lasso["unknown_ids"] == ["unknown:point"] and lasso["membership_valid"] is False
    assert lasso["coordinates_bound"] is True
    assert len(lasso["centroid_projected"]) == 3
    assert lasso["centroid_original_norm"] >= 0 and lasso["original_diameter"] >= 0
    # original-space neighbors: full-vocab search, sorted distances, deterministic tie metadata
    nb = ctl.geometry3d_neighbors(Geometry3DNeighborsRequest(
        **base, point=GeometryPointRef(kind="embed", uid=tok_uids[0]), k=6, space="vocab",
    ))
    assert nb.status == 200, nb.body
    nbb = nb.body
    assert nbb["point"]["token_uid"] == tok_uids[0] and nbb["distances"]["dimension"] == m.d
    assert len(nbb["neighbors"]) == 6
    dists = [x["distance"] for x in nbb["neighbors"]]
    assert dists == sorted(dists)
    first_tid = int(s.ctx[0]["id"])
    assert nbb["neighbors"][0]["token_id"] == first_tid and nbb["neighbors"][0]["distance"] == pytest.approx(0.0, abs=1e-12)
    assert all("distance_exact" in n and "tie_group_size" in n and "cosine_defined" in n for n in nbb["neighbors"])
    # context-space neighbors exclude self and list computed context points only
    nb_ctx = ctl.geometry3d_neighbors(Geometry3DNeighborsRequest(
        **base, point=GeometryPointRef(kind="embed", uid=tok_uids[0]), k=4, space="context",
    ))
    assert nb_ctx.status == 200, nb_ctx.body
    assert all(n["id"] != f"ctx:embed:uid{tok_uids[0]}" for n in nb_ctx.body["neighbors"])
    # inspect distances: original + projected under the frozen basis
    dist = ctl.geometry3d_distance(Geometry3DDistanceRequest(
        **base,
        a=GeometryPointRef(kind="embed", uid=tok_uids[1]),
        b=GeometryPointRef(kind="resid_post", uid=tok_uids[1], slot=0),
        basis_id=bid,
    ))
    assert dist.status == 200, dist.body
    db = dist.body
    assert db["original"]["distance"] > 0 and db["original"]["dimension"] == m.d
    assert db["projected"]["available"] is True
    assert db["projected"]["distance"] <= db["original"]["distance"] + 1e-9
    assert db["projected"]["basis_id"] == bid

    # ---- before/after: run to complete, reuse frozen basis; previously computed coordinates are unchanged
    done = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-complete-geom", until=RunUntilTarget(kind="complete"), max_steps=5000,
        revision=snap["revision"], cursor=snap["cursor"],
    ))
    assert done.status == 200 and done.body["state"] == "complete", done.body
    snap_done = done.body
    base_done = _base(start, snap_done)
    vf2 = ctl.geometry3d(Geometry3DRequest(**base_done, projection="pca", basis_id=bid, vocab_count=16))
    assert vf2.status == 200
    b2 = vf2.body
    assert b2["basis_id"] == bid and b2["basis"]["frozen"] is True
    assert b2["stats"]["missing_context_points"] == 0
    p_before = {p["id"]: p["coordinates"] for p in vf1.body["points"]}
    p_after = {p["id"]: p["coordinates"] for p in b2["points"]}
    common = sorted(set(p_before) & set(p_after))
    assert len(common) == len(p_before) and all(p_before[k] == p_after[k] for k in common)
    slot1_pts = [p for p in b2["points"] if p["slot"] == 1]
    assert len(slot1_pts) == 3 and all(p["coordinates"] is not None for p in slot1_pts)
    traj_done = b2["trajectories"][1]
    assert len(traj_done["segments"]) == 2

    # ---- constrained inverse-projection edit preview/apply -> isolated forecast separate from recorded baseline
    parent_session = {
        "revision": s.revision, "compute_revision": s.compute_revision,
        "cache_version": s.cache.version, "cache_meta": [dict(x) for x in s.cache.meta],
        "ctx": [dict(t) for t in s.ctx], "interventions": copy.deepcopy(s.interventions),
    }
    delta = [0.5, -0.25, 0.1]
    target_ref = GeometryPointRef(kind="resid_post", uid=tok_uids[1], slot=0)
    target_id = f"ctx:resid:s0:v1-slot-0:uid{tok_uids[1]}"
    target_before = next(p for p in b2["points"] if p["id"] == target_id)
    events_after_complete = int(history.next_index)
    ep = ctl.geometry3d_edit_preview(Geometry3DEditPreviewRequest(**base_done, target=target_ref, delta_projected=delta, basis_id=bid))
    assert ep.status == 200, ep.body
    eb = ep.body
    assert eb["ok"] is True and eb["read_only_preview"] is True and eb["accepted"] is False
    assert eb["approximation"]["is_approximation"] is True and eb["approximation"]["constrained"] is True
    assert eb["approximation"]["orthogonal_complement_held_fixed"] is True
    assert eb["edit"]["constrained_approximation"] is True and "CONSTRAINED APPROXIMATION" in eb["edit"]["approximation_note"]
    assert abs(eb["edit"]["projected_delta_error_norm"]) < 1e-4
    assert abs(eb["edit"]["projection_error_after"] - eb["edit"]["projection_error_before"]) < 1e-4
    assert eb["target"]["point_id"] == target_id and eb["target"]["provenance"] == "recorded_pass_replay"
    assert int(history.next_index) == events_after_complete  # read-only preview does not execute or apply
    # apply via isolated workspace (bumps cursor, never parent session/cache)
    ap = ctl.geometry3d_edit_apply(Geometry3DEditApplyRequest(
        **_apply_base({**base_done, "command_id": "geom-apply-1"}),
        op="apply_edit", params={"target": {"kind": "resid_post", "uid": tok_uids[1], "slot": 0}, "delta_projected": delta, "basis_id": bid},
    ))
    assert ap.status == 200, ap.body
    ab = ap.body
    gr = ab["geometry_result"]
    assert gr["action"] == "apply_edit" and gr["accepted"] is True and gr["rule_id"] == "geom-rule-1"
    assert gr["committed"]["constrained_approximation"] is True and gr["workspace"]["active"] is True
    assert int(ab["revision"]) == int(snap_done["revision"]) and ab["cursor"] != snap_done["cursor"]
    base_fc = _base(start, ab)
    # parent session/cache/interventions are untouched by the isolated workspace apply
    assert s.revision == parent_session["revision"] and s.compute_revision == parent_session["compute_revision"]
    assert s.cache.version == parent_session["cache_version"] and [dict(x) for x in s.cache.meta] == parent_session["cache_meta"]
    assert [int(t["uid"]) for t in s.ctx] == tok_uids and s.interventions == parent_session["interventions"]
    # forecast view: displayed context points are intervention_forecast, recorded baseline kept separate
    vfc = ctl.geometry3d(Geometry3DRequest(**base_fc, projection="pca", basis_id=bid, vocab_count=16))
    assert vfc.status == 200, vfc.body
    bfc = vfc.body
    assert bfc["provenance"] == "intervention_forecast"
    assert bfc["edit_state"]["child_active"] is True and bfc["edit_state"]["forecast_active"] is True
    assert bfc["intervention_forecast"]["active"] is True and bfc["intervention_forecast"]["separate_from_recorded"] is True
    assert bfc["recorded_baseline"]["provenance"] == "recorded_pass_replay"
    assert bfc["recorded_baseline"]["separate_from_forecast"] is True
    assert bfc["recorded_baseline"]["count"] == bfc["stats"]["context_points"]
    pt_fc = next(p for p in bfc["points"] if p["id"] == target_id)
    assert pt_fc["provenance"] == "intervention_forecast"
    rb = pt_fc["recorded_baseline"]
    assert rb["provenance"] == "recorded_pass_replay"
    assert rb["coordinates"] == target_before["coordinates"]
    # displayed forecast coords moved by ~delta relative to recorded baseline (float32 cast)
    for i in range(3):
        assert pt_fc["coordinates"][i] == pytest.approx(rb["coordinates"][i] + delta[i], abs=1e-4)
    assert pt_fc["recorded_baseline"]["changed_from_recorded"] is True
    vocab_pts = [p for p in bfc["points"] if p["kind"] == "vocab"]
    assert vocab_pts and all(p["provenance"] == "model_weight_embedding_row" for p in vocab_pts)
    # forecast/recorded replay provenance separate
    assert bfc["recorded_replay"]["provenance"] == "recorded_pass_replay"
    assert bfc["forecast_replay"]["provenance"] == "intervention_forecast"
    assert bfc["forecast_replay"]["separate_from_recorded"] is True
    # exact idempotent retry of apply returns stored result without compounding the rule
    retry = ctl.geometry3d_edit_apply(Geometry3DEditApplyRequest(
        **_apply_base({**base_done, "command_id": "geom-apply-1"}),
        op="apply_edit", params={"target": {"kind": "resid_post", "uid": tok_uids[1], "slot": 0}, "delta_projected": delta, "basis_id": bid},
    ))
    assert retry.status == 200 and retry.body["geometry_result"]["rule_id"] == "geom-rule-1"
    assert len(rec.geometry_workspace.rules()) == 1
    # basis fit/reset is refused while isolated edits are active
    blocked_fit = ctl.geometry3d_basis(Geometry3DBasisRequest(**base_fc, action="fit", projection="pca", fit_sample="context"))
    assert blocked_fit.status == 409 and blocked_fit.body["error"]["details"]["reason"] == "workspace_edits_active"
    blocked_reset = ctl.geometry3d_basis(Geometry3DBasisRequest(**base_fc, action="reset", projection="pca"))
    assert blocked_reset.status == 409 and blocked_reset.body["error"]["details"]["reason"] == "workspace_edits_active"
    # reset workspace edits -> recorded provenance restored and baseline coords match
    ws_reset = ctl.geometry3d_edit_apply(Geometry3DEditApplyRequest(
        **_apply_base({**base_fc, "command_id": "geom-ws-reset"}),
        op="reset", params={},
    ))
    assert ws_reset.status == 200 and ws_reset.body["geometry_result"]["action"] == "reset"
    base_after = _base(start, ws_reset.body)
    vr = ctl.geometry3d(Geometry3DRequest(**base_after, projection="pca", basis_id=bid, vocab_count=16))
    assert vr.status == 200 and vr.body["provenance"] == "recorded_pass_replay"
    assert vr.body["intervention_forecast"] is None and vr.body["recorded_baseline"] is None
    pt_re = next(p for p in vr.body["points"] if p["id"] == target_id)
    assert pt_re["coordinates"] == target_before["coordinates"]

    # ---- frozen basis reset explicitly -> next view auto-fits ephemeral; refit for incompatible-space check
    rst = ctl.geometry3d_basis(Geometry3DBasisRequest(**base_after, action="reset", projection="pca"))
    assert rst.status == 200 and rst.body["action"] == "reset" and rst.body["cleared"] is True and rst.body["basis"] is None
    v_eph = ctl.geometry3d(Geometry3DRequest(**base_after, projection="pca", vocab_count=16))
    assert v_eph.status == 200 and v_eph.body["basis"]["frozen"] is False and v_eph.body["basis"]["auto_fitted"] is True
    fit2 = ctl.geometry3d_basis(Geometry3DBasisRequest(**base_after, action="fit", projection="pca", fit_sample="context"))
    assert fit2.status == 200
    bid2 = fit2.body["basis_id"]

    # ---- unaligned model space: incompatible frozen basis never returns shared coordinates
    m.version += 1
    v_bad = ctl.geometry3d(Geometry3DRequest(**base_after, projection="pca", basis_id=bid2, vocab_count=16))
    assert v_bad.status == 200
    assert v_bad.body["compatible"] is False and v_bad.body["comparison_allowed"] is False
    assert v_bad.body["points"] == [] and v_bad.body["basis"]["compatible"] is False
    assert "model_version_changed" in v_bad.body["incompatible_reasons"]
    assert any("incompatible" in w.lower() for w in v_bad.body["warnings"])
    d_bad = ctl.geometry3d_distance(Geometry3DDistanceRequest(
        **base_after, a=GeometryPointRef(kind="embed", uid=tok_uids[0]), b=GeometryPointRef(kind="embed", uid=tok_uids[1]), basis_id=bid2,
    ))
    assert d_bad.status == 200 and d_bad.body["projected"]["available"] is False
    assert d_bad.body["projected"]["reason"] == "incompatible_basis_space"
    assert "coordinates_a" not in d_bad.body["projected"]
