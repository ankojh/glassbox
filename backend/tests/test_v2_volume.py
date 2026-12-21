"""Focused checks for ticket 24: activation volume, graph parent links, scalar drilldown and edit delta."""
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import torch

from lab import edits as E
from lab import history as H
from lab.control import (
    ControlManager,
    EditApplyRequest,
    EditPreviewRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
    VolumeCompareRequest,
    VolumeGraphRequest,
    VolumeRequest,
    VolumeScalarRequest,
)
from test_v2_control import _TinyTok, _control_req, _new_session, _write_tiny_dir
from test_v2_edit import _edit_req


def _base(start, snap):
    return {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
    }


def test_volume_bins_exact_scalar_graph_paused_future_and_edit_delta(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-vol", expected_revision=s.revision,
        prompt="abc", prompt_mode="raw", generate=False, prefill="parallel",
    )).body
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-to-mlp-add",
        until=RunUntilTarget(kind="operation", operation="mlp_add", slot=0), max_steps=5000,
    ))
    assert run.status == 200 and run.body["state"] == "paused", run.body
    snap = run.body
    base = _base(start, snap)
    rec = ctl._controls[start["control_id"]]
    history = rec.history
    assert history is not None
    tok_uids = [int(t["uid"]) for t in s.ctx]
    assert tok_uids == [73, 74, 75]

    # ---- paused volume: tokens x execution slots x feature bins, future slot empty
    vresp = ctl.volume(VolumeRequest(
        **base, operation="mlp_out", feature_mode="binned", bins=4, statistic="mean",
    ))
    assert vresp.status == 200, vresp.body
    vol = vresp.body
    assert vol["schema"] == "glassbox.v2.volume" and vol["ok"] is True
    assert vol["scope"]["graph_plan"] == s.viewport_scope()["graph_plan"]
    assert [t["uid"] for t in vol["axes"]["token"]] == tok_uids
    assert [slo["slot_id"] for slo in vol["axes"]["slot"]] == ["v1-slot-0", "v1-slot-1"]
    bins = vol["axes"]["feature"]["bins"]
    assert [(b["lo"], b["hi"], b["count"]) for b in bins] == [(0, 4, 4), (4, 8, 4), (8, 12, 4), (12, 16, 4)]
    assert bins[0]["lo"] == 0 and bins[-1]["hi"] == vol["axes"]["feature"]["dim"] == 16
    assert all(b["lo"] < b["hi"] for b in bins)
    assert all(bins[i]["hi"] == bins[i + 1]["lo"] for i in range(len(bins) - 1))
    cells = vol["cells"]
    assert len(cells) == 3 * 2 * 4
    computed = [c for c in cells if c["computed"]]
    missing = [c for c in cells if not c["computed"]]
    assert len(computed) == 12 and len(missing) == 12
    assert all(c["slot"] == 0 and c["slot_id"] == "v1-slot-0" for c in computed)
    assert all(c["slot"] == 1 and c["missing_reason"] == "uncomputed_future_slot_or_operation" and c["future"] for c in missing)
    assert all(c["value"] is None and c["exact"] is None for c in missing)
    assert {c["id"] for c in computed}.isdisjoint({c["id"] for c in missing})

    # Direct torch parity for every computed bin
    mlp_ev = history.event_at(computed[0]["event_index"])
    cp = history.find_checkpoint(int(mlp_ev["index"]))
    assert cp is not None
    caps, _ = E.capture_events(
        cp=cp, model=m, tok=tok, recorded=history.event_at,
        target_indices=[int(mlp_ev["index"])], up_to_event_index=int(mlp_ev["index"]),
        budgets=ctl.engine_budgets,
    )
    tensor = caps[int(mlp_ev["index"])]
    assert tensor.shape == (1, 3, 16)
    for c in computed:
        row = tok_uids.index(c["token_uid"])
        seg = tensor[0, row, c["bin_lo"]:c["bin_hi"]].to(torch.float64)
        expected = float(seg.mean().item())
        assert abs(c["value"] - expected) < 1e-12, (c["id"], c["value"], expected)
        assert c["exact"] == repr(c["value"]) and c["derived"] is True
        assert c["event_index"] == int(mlp_ev["index"])
        assert f"slot:{c['slot_id']}" in c["id"] and f"tok:{c['token_uid']}" in c["id"]

    # ---- exact feature permutation: same axis, exact coordinate and bounds
    vex = ctl.volume(VolumeRequest(**base, operation="mlp_out", feature_mode="exact", feature=7))
    assert vex.status == 200, vex.body
    exv = vex.body
    assert exv["axes"]["feature"]["bins"] == [{"index": 0, "lo": 7, "hi": 8, "count": 1}]
    ex_computed = {(c["token_uid"], c["slot"]): c for c in exv["cells"] if c["computed"]}
    assert len(ex_computed) == 3
    for (uid, slot), c in ex_computed.items():
        row = tok_uids.index(uid)
        raw = float(tensor[0, row, 7].item())
        assert c["feature_index"] == 7 and c["coord"][-1] == 7
        assert c["value"] == raw and c["exact"] == repr(raw)
        assert f"f7" in c["id"]

    # ---- scalar drilldown matrix -> row -> reduction terms -> raw scalar
    target_cell = next(c for c in computed if c["token_uid"] == tok_uids[1] and c["bin_index"] == 2)
    sc = ctl.volume_scalar(VolumeScalarRequest(
        **base, operation="mlp_out", event_index=target_cell["event_index"],
        token_uid=target_cell["token_uid"], feature_mode="binned", bins=4,
        bin_index=2, statistic="mean",
    ))
    assert sc.status == 200, sc.body
    sb = sc.body
    assert sb["aggregate"]["value"] == target_cell["value"]
    assert sb["aggregate"]["exact"] == target_cell["exact"]
    assert sb["reduction"]["range"] == [8, 12]
    assert [t["feature"] for t in sb["reduction"]["terms"]] == [8, 9, 10, 11]
    for term in sb["reduction"]["terms"]:
        expected = float(tensor[0, 1, term["feature"]].item())
        assert term["exact"] == repr(expected)
    assert sb["row"]["cells"] and any(r["feature"] == 8 and r["selected"] for r in sb["row"]["cells"])
    assert sb["matrix"]["cells"] and any(c["selected"] for c in sb["matrix"]["cells"])
    assert len(sb["axes_explained"]) == 3
    assert sb["governing_input"]["operation"] == "mlp_out"
    assert sb["governing_input"]["input_parents"] == list(mlp_ev.get("input_parents") or [])
    assert "mean" in sb["reduction"]["formula"]

    sc_exact = ctl.volume_scalar(VolumeScalarRequest(
        **base, operation="mlp_out", event_index=target_cell["event_index"],
        token_uid=tok_uids[1], feature_mode="exact", feature=7,
    ))
    assert sc_exact.status == 200, sc_exact.body
    ex = sc_exact.body
    raw7 = float(tensor[0, 1, 7].item())
    assert ex["raw"]["coord"] == [0, 1, 7] and ex["raw"]["value"] == raw7 and ex["raw"]["exact"] == repr(raw7)
    assert ex["reduction"]["derived"] is False and ex["reduction"]["terms"][0]["feature"] == 7
    assert ex["reduction"]["terms"][0]["exact"] == repr(raw7)

    # ---- exploded operation graph: actual nodes + directed parent links (skip connection)
    gresp = ctl.volume_graph(VolumeGraphRequest(**base, slot=0))
    assert gresp.status == 200, gresp.body
    graph = gresp.body
    nodes = {n["id"]: n for n in graph["nodes"]}
    mlp_add = next(n for n in graph["nodes"] if n["operation"] == "mlp_add")
    mlp_out = next(n for n in graph["nodes"] if n["operation"] == "mlp_out")
    resid_mid = next(n for n in graph["nodes"] if n["operation"] == "resid_mid")
    attn_add = next(n for n in graph["nodes"] if n["operation"] == "attn_add")
    attn_out = next(n for n in graph["nodes"] if n["operation"] == "attn_out")
    resid_pre = next(n for n in graph["nodes"] if n["operation"] == "resid_pre")
    assert set(mlp_add["parents"]) == {mlp_out["id"], resid_mid["id"]}
    assert set(attn_add["parents"]) == {attn_out["id"], resid_pre["id"]}
    assert mlp_add["id"] in mlp_out["children"] and mlp_add["children"] == []
    for parent_id, child in ((mlp_out["id"], mlp_add), (resid_mid["id"], mlp_add), (attn_out["id"], attn_add), (resid_pre["id"], attn_add)):
        assert any(e["parent"] == parent_id and e["child"] == child["id"] and not e["external"] for e in graph["edges"])
    assert all(n["slot"] == 0 and n["slot_id"] == "v1-slot-0" for n in graph["nodes"])
    assert all(n["event_index"] <= graph["counts"]["recorded_through_event"] for n in graph["nodes"])
    assert graph["counts"]["recorded_through_event"] == int(history.next_index) - 1
    assert not any(n["slot"] == 1 for n in graph["nodes"])
    assert graph["unresolved_parents"] == []

    # ---- branch edit via the real edit endpoints; parent untouched; delta volume authoritative
    edit_coord = [0, 1, 7]
    sel = {"axes": [{"axis": a, "index": edit_coord[i]} for i, a in enumerate(mlp_ev["axes"])]}
    new_value = raw7 + 1.25
    pv = ctl.edit_preview(_edit_req(EditPreviewRequest, start, snap, mlp_ev, "vol-prev", sel, "scalar", {"value": new_value}))
    assert pv.status == 200, pv.body
    assert pv.body["affected_coordinates"] == [edit_coord]
    ap = ctl.edit_apply(_edit_req(EditApplyRequest, start, snap, mlp_ev, "vol-apply", sel, "scalar", {"value": new_value}))
    assert ap.status == 200 and ap.body["ok"] is True, ap.body
    snap2 = ap.body
    base2 = _base(start, snap2)
    # Parent volume and underlying live session remain untouched at the parent boundary value
    vparent2 = ctl.volume(VolumeRequest(**base2, operation="mlp_out", feature_mode="exact", feature=7, view="parent"))
    assert vparent2.status == 200, vparent2.body
    pcell = next(c for c in vparent2.body["cells"] if c["token_uid"] == tok_uids[1] and c["computed"])
    assert pcell["value"] == raw7
    assert [int(t["uid"]) for t in s.ctx] == tok_uids

    vdelta = ctl.volume(VolumeRequest(**base2, operation="mlp_out", feature_mode="exact", feature=7, view="delta"))
    assert vdelta.status == 200, vdelta.body
    d_cell = next(c for c in vdelta.body["cells"] if c["token_uid"] == tok_uids[1] and c["computed"])
    expected_delta = float(torch.tensor(new_value, dtype=tensor.dtype).item()) - raw7
    assert d_cell["parent_value"] == raw7
    assert abs(d_cell["child_value"] - new_value) < 1e-6
    assert abs(d_cell["delta"] - expected_delta) < 1e-6
    assert d_cell["changed"] is True
    slot1_missing = [c for c in vdelta.body["cells"] if c["slot"] == 1]
    assert slot1_missing and all((not c["computed"]) and c["missing_reason"] == "uncomputed_future_slot_or_operation" for c in slot1_missing)

    vbin_delta = ctl.volume(VolumeRequest(**base2, operation="mlp_out", feature_mode="binned", bins=4, statistic="mean", view="delta"))
    assert vbin_delta.status == 200, vbin_delta.body
    bd = next(c for c in vbin_delta.body["cells"] if c["computed"] and c["changed"])
    assert bd["bin_lo"] == 4 and bd["bin_hi"] == 8 and bd["token_uid"] == tok_uids[1]
    assert abs(bd["delta"] - expected_delta / 4.0) < 1e-6

    # locked A/B compare endpoint with parent vs isolated child
    cmp = ctl.volume_compare(VolumeCompareRequest(
        **base2,
        a={"operation": "mlp_out", "feature_mode": "exact", "feature": 7, "statistic": "mean", "view": "parent"},
        b={"operation": "mlp_out", "feature_mode": "exact", "feature": 7, "statistic": "mean", "view": "child"},
    ))
    assert cmp.status == 200, cmp.body
    cc = next(c for c in cmp.body["cells"] if c["token_uid"] == tok_uids[1] and c["computed"])
    assert abs(cc["delta"] - expected_delta) < 1e-6 and cc["changed"] is True
    assert cmp.body["stats"]["changed_cells"] == 1

    # scalar delta matches volume delta; stale cursor is rejected
    scd = ctl.volume_scalar(VolumeScalarRequest(
        **base2, operation="mlp_out", event_index=int(mlp_ev["index"]),
        token_uid=tok_uids[1], feature_mode="exact", feature=7, view="delta",
    ))
    assert scd.status == 200, scd.body
    assert abs(scd.body["delta"] - expected_delta) < 1e-6
    stale = ctl.volume(VolumeRequest(**{**base2, "cursor": snap["cursor"]}, operation="mlp_out"))
    assert stale.status == 409 and stale.body["error"]["code"] == "stale"
