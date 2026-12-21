"""Focused checks for ticket 08: authoritative chart aggregation, raw points and drilldown."""
from __future__ import annotations

import threading

import torch

from lab import slices as Sl
from lab.control import (
    ControlManager,
    HistoryRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
    TensorChartRequest,
    TensorDescribeRequest,
)
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir
from test_v2_slices import _start_run_to_draw


def _mixed_tensor():
    return torch.tensor(
        [
            [1.0, -9.5, 2.0, float("nan")],
            [float("-inf"), 3.0, 0.0, 4.0],
        ],
        dtype=torch.float32,
    )


def test_histogram_totals_negative_outlier_drill_and_excluded_counts():
    b = Sl.SliceBudgets()
    t = _mixed_tensor()
    shape, axes = list(t.shape), ["row", "col"]

    chart = Sl.compute_chart_data(t, shape, axes, "float32", "mask_apply", {"kind": "histogram", "bins": 4}, b)
    acct = chart["accounting"]
    assert chart["aggregated"] is True and chart["raw"] is False
    assert acct["balanced"] is True
    assert acct["sum_bin_counts"] == 6 and acct["excluded_nonfinite"] == 2
    assert acct["sum_bin_counts"] + acct["out_of_range"] + acct["excluded_nonfinite"] == 8
    totals = chart["totals"]
    assert totals["total_entries"] == 8 and totals["included_finite"] == 6
    assert totals["excluded"] == {
        "total": 2, "nan": 1, "posinf": 0, "neginf": 1, "out_of_range": 0, "binned_outside_range": 0,
    }
    assert totals["masked"]["count"] == 1 and totals["masked"]["semantics"] == "neg_inf_mask_entries"
    # The negative outlier sits alone in the lowest bin; bin counts still total every finite entry.
    neg_bin = next(x for x in chart["bins"] if x["lo"] <= -9.5 <= x["hi"])
    assert neg_bin["count"] == 1
    assert sum(x["count"] for x in chart["bins"]) == 6

    drill = Sl.compute_chart_data(
        t, shape, axes, "float32", "mask_apply",
        {"kind": "histogram", "bins": 4, "drill": {"bin_index": neg_bin["index"], "offset": 0, "limit": 8}},
        b,
    )["drill"]
    assert drill["group"] == "bin" and drill["total_members"] == 1 and drill["returned"] == 1
    member = drill["cells"][0]
    assert member["flat_index"] == 1 and member["coord"] == [0, 1]
    assert member["exact"] == "-9.5" and member["value"] == -9.5
    assert drill["members_are_raw"] is True and member["plot_value"] == -9.5

    excluded = Sl.compute_chart_data(
        t, shape, axes, "float32", "mask_apply",
        {"kind": "histogram", "bins": 4, "drill": {"group": "nonfinite", "offset": 0, "limit": 8}},
        b,
    )["drill"]
    assert excluded["total_members"] == 2
    assert [(c["flat_index"], c["value"], c["masked"]) for c in excluded["cells"]] == [
        (3, "nan", False),
        (4, "-inf", True),
    ]

    masked = Sl.compute_chart_data(
        torch.tensor([[False, True, False]]), [1, 3], ["row", "col"], "bool", "mask_setup",
        {"kind": "histogram", "bins": 2, "drill": {"group": "masked", "offset": 0, "limit": 8}},
        b,
    )
    assert masked["totals"]["masked"]["count"] == 1
    assert masked["totals"]["masked"]["included_in_finite"] is True
    assert masked["accounting"]["balanced"] is True and masked["accounting"]["sum_bin_counts"] == 3
    assert [c["coord"] for c in masked["drill"]["cells"]] == [[0, 1]]
    assert masked["drill"]["cells"][0]["masked"] is True


def test_scale_validity_constant_series_missing_rows_and_top_n():
    b = Sl.SliceBudgets()
    t = _mixed_tensor()
    shape, axes = list(t.shape), ["row", "col"]

    # Positive-only data enables log; mixed-sign data falls back to linear with a clipping indicator count.
    pos = torch.tensor([1.0, float("nan"), 2.718281828459045, 10.0], dtype=torch.float64)
    log_chart = Sl.compute_chart_data(pos, [4], ["tok"], "float64", "logits", {"kind": "line", "scale": "log"}, b)
    assert log_chart["scale"]["valid"] is True and log_chart["scale"]["effective"] == "log"
    assert [round(p["plot_value"], 6) for p in log_chart["points"]] == [0.0, 1.0, 2.302585]
    assert log_chart["totals"]["excluded"]["nan"] == 1
    assert [g["flat_index"] for g in log_chart["gaps"]] == [1]

    fallback = Sl.compute_chart_data(t, shape, axes, "float32", "x", {"kind": "signed_bars", "scale": "log"}, b)
    assert fallback["scale"]["requested"] == "log" and fallback["scale"]["effective"] == "linear"
    assert fallback["scale"]["valid"] is False and fallback["scale"]["clipped_inputs"] == 2
    assert fallback["scale"]["available"]["log"] is False and fallback["scale"]["available"]["symlog"] is True

    sym = Sl.compute_chart_data(t, shape, axes, "float32", "x", {"kind": "signed_bars", "scale": "symlog"}, b)
    assert sym["scale"]["effective"] == "symlog"
    vals = {p["coord"][0] * 4 + p["coord"][1]: p["plot_value"] for p in sym["points"]}
    assert abs(vals[1] - (-torch.log1p(torch.tensor(9.5, dtype=torch.float64)).item())) < 1e-12

    # Constant series: degenerate single histogram bin, zero variance domain still exact and balanced.
    const = torch.full((2, 3), 2.5)
    ch = Sl.compute_chart_data(const, [2, 3], ["row", "col"], "float32", "x", {"kind": "histogram", "bins": 8}, b)
    assert ch["binning"]["degenerate"] is True and len(ch["bins"]) == 1
    assert ch["bins"][0]["lo"] == ch["bins"][0]["hi"] == 2.5 and ch["bins"][0]["count"] == 6
    assert ch["accounting"]["balanced"] is True and ch["domains"]["axis"] == {"min": 2.5, "max": 2.5}
    bars = Sl.compute_chart_data(const, [2, 3], ["row", "col"], "float32", "x", {"kind": "signed_bars"}, b)
    assert bars["domains"]["constant"] is True and bars["domains"]["axis"] == {"min": 0.0, "max": 2.5}
    assert bars["domains"]["baseline"]["plottable"] is True and bars["domains"]["baseline"]["in_axis"] is True
    # Constant zero: degenerate baseline still handled explicitly.
    zeros = Sl.compute_chart_data(torch.zeros(3), [3], ["x"], "float32", "x", {"kind": "signed_bars"}, b)
    assert zeros["domains"]["degenerate"] is True and zeros["totals"]["included_finite"] == 3

    # Missing/nonfinite rows and empty selections: gaps are listed, counts are exact and nothing crashes.
    empty = Sl.compute_chart_data(torch.empty(0, 3), [0, 3], ["row", "col"], "float32", "x",
                                  {"kind": "histogram", "bins": 4}, b)
    assert empty["bins"] == [] and empty["accounting"]["balanced"] is True
    assert empty["totals"]["total_entries"] == 0 and empty["domains"]["axis"] == {"min": None, "max": None}
    empty_heat = Sl.compute_chart_data(torch.empty(0, 3), [0, 3], ["row", "col"], "float32", "x",
                                       {"kind": "heatmap"}, b)
    assert empty_heat["layout"]["rows"] == 0 and empty_heat["cells"] == []

    # Top-N ranking is computed over all finite raw cells; rendered points stay raw and bounded.
    top = Sl.compute_chart_data(t, shape, axes, "float32", "x",
                                {"kind": "signed_bars", "top_n": 2, "order": "abs_desc"}, b)
    assert top["raw"] is True and top["aggregated"] is False and top["sampled"] is False
    assert [p["flat_index"] for p in top["points"]] == [1, 7]
    assert [p["exact"] for p in top["points"]] == ["-9.5", "4.0"]
    assert top["ranking"]["ranked_over_total_finite"] == 6 and top["ranking"]["truncated_by_top_n"] is True
    assert top["window"]["selected_total"] == 2 and top["window"]["returned"] == 2
    assert top["window"]["has_more"] is False

    # Explicit bin range excludes out-of-range finite values but accounts for them separately.
    ranged = Sl.compute_chart_data(t, shape, axes, "float32", "x",
                                   {"kind": "histogram", "bins": 4, "bin_range": [0.0, 4.0]}, b)
    assert ranged["accounting"]["out_of_range"] == 1  # -9.5 is outside [0, 4]; -inf is nonfinite/excluded
    assert ranged["accounting"]["excluded_nonfinite"] == 2
    assert ranged["accounting"]["balanced"] is True
    assert sum(x["count"] for x in ranged["bins"]) == 5


def test_named_axis_trace_fixed_coords_gaps_tokens_and_bounds():
    b = Sl.SliceBudgets()
    t = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("-inf")]], dtype=torch.float32)
    shape, axes = [2, 3], ["batch", "token"]

    c = Sl.compute_chart_data(
        t, shape, axes, "float32", "embed",
        {"kind": "line", "trace": {"mode": "axis", "axis": "token", "fixed": {"batch": 1}}},
        b,
        event_context={"index": 7, "token_uids": [11, 14, 15]},
    )
    tr = c["trace"]
    assert tr["mode"] == "axis" and tr["axis"] == "token" and tr["fixed"] == {"batch": 1}
    assert tr["total_positions"] == 3 and tr["finite_positions"] == 2 and tr["nonfinite_positions"] == 1
    assert tr["gaps_total"] == 1 and tr["token_uids"] == [11, 14, 15] and tr["token_uids_matched"] is True
    assert [(p["trace_index"], p["coord"], p["flat_index"], p["value"], p["trace_token_uid"]) for p in c["points"]] == [
        (0, [1, 0], 3, 4.0, 11),
        (1, [1, 1], 4, 5.0, 14),
    ]
    assert c["gaps"] == [{
        "flat_index": 5, "coord": [1, 2], "trace_index": 2, "trace_token_uid": 15,
        "reason": "neginf", "masked": True,
    }]
    assert c["domains"]["axis"] == {"min": 0.0, "max": 5.0}  # line zero baseline in shared value domain
    assert c["totals"]["total_entries"] == 6 and c["totals"]["included_finite"] == 4  # full view totals remain exact

    # Fixed coordinate chooses the other row; positive-only trace supports log; nonfinite becomes a labeled gap.
    c2 = Sl.compute_chart_data(
        t, shape, axes, "float32", "embed",
        {"kind": "line", "scale": "log", "trace": {"axis": "token", "fixed": {"batch": 0}}},
        b,
    )
    assert c2["scale"]["effective"] == "log" and c2["scale"]["valid"] is True
    assert [p["trace_index"] for p in c2["points"]] == [0, 2]
    assert [p["value"] for p in c2["points"]] == [1.0, 3.0]
    assert [g["trace_index"] for g in c2["gaps"]] == [1] and c2["gaps"][0]["reason"] == "nan"
    assert c2["trace"]["token_uids_matched"] is False  # no event context supplied

    # Bounded window labels truncation and next_offset.
    c3 = Sl.compute_chart_data(
        t, shape, axes, "float32", "embed",
        {"kind": "line", "limit": 2, "trace": {"axis": "token", "fixed": {"batch": 0}}},
        b,
    )
    assert c3["window"]["truncated"] is True and c3["window"]["has_more"] is True and c3["window"]["next_offset"] == 2
    assert c3["trace"]["bounded"] is True and [p["trace_index"] for p in c3["points"]] == [0]
    assert c3["gaps"][0]["trace_index"] == 1

    # Invalid trace requests are rejected with structured details.
    for req, reason in [
        ({"kind": "histogram", "trace": {"axis": "token"}}, "trace_requires_line"),
        ({"kind": "line", "trace": {"axis": "nope"}}, "unknown_trace_axis"),
        ({"kind": "line", "trace": {"axis": "token", "fixed": {"batch": 5}}}, "fixed_coordinate_out_of_bounds"),
        ({"kind": "line", "trace": {"axis": "token", "fixed": {"token": 0}}}, "trace_axis_fixed_conflict"),
    ]:
        try:
            Sl.compute_chart_data(t, shape, axes, "float32", "embed", req, b)
            raise AssertionError(f"expected rejection for {req}")
        except Sl.SliceError as exc:
            assert exc.code == "invalid_request" and exc.details.get("reason") == reason

    # Empty trace axis and scalar view are handled without crashing.
    empty = Sl.compute_chart_data(
        torch.empty(2, 0), [2, 0], ["batch", "token"], "float32", "embed",
        {"kind": "line", "trace": {"axis": "token", "fixed": {"batch": 0}}},
        b,
    )
    assert empty["points"] == [] and empty["trace"]["total_positions"] == 0
    assert empty["window"]["complete"] is True
    try:
        Sl.compute_chart_data(
            torch.tensor(1.0), [], [], "float32", "embed",
            {"kind": "line", "trace": {"axis": "token"}}, b,
        )
        raise AssertionError("scalar trace should be rejected")
    except Sl.SliceError as exc:
        assert exc.code == "invalid_request" and exc.details.get("reason") == "no_named_axes_for_trace"


def test_chart_integration_binding_stale_metadata_and_saved_snapshot(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30)
    _, cap, snap, base, hist = _start_run_to_draw(ctl, s, tok)
    events = hist["events"]
    mask_ev = next(e for e in events if e["operation"] == "mask_apply")
    logits_ev = next(e for e in events if e["operation"] == "logits")
    draw_ev = next(e for e in events if e["operation"] == "draw")

    res = ctl.tensor_chart(TensorChartRequest(
        **base, event_index=mask_ev["index"],
        selection={"axes": [{"axis": "batch", "index": 0}]},
        kind="histogram", bins=6,
    ))
    assert res.status == 200 and res.body["ok"] is True, res.body
    body = res.body
    assert body["schema"] == "glassbox.v2.slice" and body["revision"] == snap["revision"]
    assert body["cursor"] == snap["cursor"] and body["descriptor"]["event"]["index"] == mask_ev["index"]
    assert body["chart"]["schema"] == "glassbox.v2.chart" and body["chart"]["kind"] == "histogram"
    acct = body["chart"]["accounting"]
    assert acct["balanced"] is True and acct["excluded_nonfinite"] > 0
    assert body["chart"]["totals"]["masked"]["count"] == body["descriptor"]["flags"]["masked_count"]

    # Axis trace through the same bound read-only chart path.
    trace_res = ctl.tensor_chart(TensorChartRequest(
        **base, event_index=mask_ev["index"],
        selection={"axes": [{"axis": "batch", "index": 0}]},
        kind="line", trace={"mode": "axis", "axis": "head", "fixed": {"query": 0, "key": 0}},
    ))
    assert trace_res.status == 200, trace_res.body
    tr_body = trace_res.body["chart"]
    assert tr_body["trace"]["axis"] == "head" and tr_body["trace"]["fixed"] == {"query": 0, "key": 0}
    assert tr_body["trace"]["total_positions"] == body["selection"]["shape"][0]
    assert tr_body["schema"] == "glassbox.v2.chart" and tr_body["kind"] == "line"

    # Metadata events have no tensor chart.
    meta = ctl.tensor_chart(TensorChartRequest(**base, event_index=draw_ev["index"], kind="histogram"))
    assert meta.status == 409 and meta.body["error"]["code"] == "not_a_tensor"

    # Stale revision/cursor rejected read-only; invalid selection rejected before recapture.
    stale = ctl.tensor_chart(TensorChartRequest(
        **{**base, "expected_revision": base["expected_revision"] - 1}, event_index=mask_ev["index"],
    ))
    assert stale.status == 409 and stale.body["error"]["code"] == "stale"
    inserts = ctl.slice_cache_summary(snap["control_id"])["inserts"]
    bad = ctl.tensor_chart(TensorChartRequest(
        **base, event_index=mask_ev["index"], selection={"axes": [{"axis": "nope", "index": 0}]},
    ))
    assert bad.status == 400 and bad.body["error"]["code"] == "invalid_request"
    assert ctl.slice_cache_summary(snap["control_id"])["inserts"] == inserts

    # Cancellation before chart recapture returns structured cancelled with no cache insert.
    cancel = threading.Event()
    cancel.set()
    inserts_before_cancel = ctl.slice_cache_summary(snap["control_id"])["inserts"]
    cancelled = ctl.tensor_chart(
        TensorChartRequest(**base, event_index=logits_ev["index"], kind="scatter", top_n=4),
        cancel_event=cancel,
    )
    assert cancelled.status == 409 and cancelled.body["error"]["code"] == "cancelled"
    assert ctl.slice_cache_summary(snap["control_id"])["inserts"] == inserts_before_cancel

    # Read-only: live session, cursor and revision do not move.
    assert s.revision == snap["session_revision"] and snap["revision"] == body["revision"]
