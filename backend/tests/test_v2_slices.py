"""Focused checks for ticket 07: read-only recapture, descriptors and paged slices."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import threading
import time
from pathlib import Path

import pytest
import torch

from lab import history as H
from lab import slices as Sl
from lab.control import (
    CloseRequest,
    ControlManager,
    HistoryRequest,
    RunUntilRequest,
    RunUntilTarget,
    SeekRequest,
    StartRequest,
    StatusRequest,
    StepRequest,
    TensorDescribeRequest,
    TensorSliceRequest,
)
from test_v2_control import (
    _TinyTok,
    _assert_cache_equal,
    _cache_snapshot,
    _control_req,
    _new_session,
    _write_tiny_dir,
)


def _page_values(body):
    return [[c["value"], c["exact"]] for c in body["page"]["cells"]]


def _all_cells(ctl, base, event_index, selection=None, limit=2048):
    body = ctl.tensor_slice(TensorSliceRequest(
        **base, event_index=event_index, selection=selection, offset=0, limit=limit,
    )).body
    assert body.get("ok") is True, body
    return body


def test_selection_and_paging_match_torch_rank1_to_rank4_noncontiguous_empty_tiny_constant():
    budgets = Sl.SliceBudgets()

    # Rank 1..4 standard tensors, corners and transposes.
    rank_cases = [
        (
            torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, -6.0]), ["x"],
            {"axes": [{"axis": "x", "start": 1, "stop": 6, "stride": 2}], "transpose": ["x"]},
            torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])[1:6:2],
            ["x"],
        ),
        (
            torch.arange(20.0).reshape(4, 5), ["r", "c"],
            {"axes": [{"axis": "r", "index": -1}, {"axis": "c", "start": 1, "stop": 5, "stride": 2}], "transpose": ["c"]},
            torch.arange(20.0).reshape(4, 5)[-1, 1:5:2],
            ["c"],
        ),
        (
            torch.arange(24.0).reshape(2, 3, 4), ["b", "t", "h"],
            {
                "axes": [{"axis": "b", "index": 1}, {"axis": "t", "start": 0, "stop": 3, "stride": 2}],
                "transpose": ["h", "t"],
            },
            torch.arange(24.0).reshape(2, 3, 4)[1, 0:3:2].permute(1, 0),
            ["h", "t"],
        ),
        (
            torch.arange(120.0).reshape(2, 3, 4, 5), ["b", "t", "h", "d"],
            {
                "axes": [{"axis": "b", "index": 0}, {"axis": "h", "start": 0, "stop": 4, "stride": 2}],
                "transpose": ["d", "t", "h"],
            },
            torch.arange(120.0).reshape(2, 3, 4, 5)[0, :, 0:4:2, :].permute(2, 0, 1),
            ["d", "t", "h"],
        ),
    ]
    for tensor, axes, selection, ref, out_axes in rank_cases:
        plan = Sl.plan_selection(list(tensor.shape), axes, selection)
        view, got_axes, is_view = Sl.apply_selection(tensor, plan)
        assert is_view is True and got_axes == out_axes == plan.output_axes
        assert torch.equal(view, ref), (tensor.shape, selection)
        page = Sl.materialize_page(view, list(ref.shape), got_axes, "float32", "x", 0, 2048, budgets)
        assert [c["value"] for c in page["cells"]] == ref.reshape(-1).tolist()
        # Corners: first and last cell coordinates match the reference tensor corners.
        assert page["cells"][0]["coord"] == Sl._coords_for_flat(0, list(ref.shape))
        assert page["cells"][-1]["coord"] == Sl._coords_for_flat(ref.numel() - 1, list(ref.shape))
        # Paging boundaries return exact slices of the flattened reference.
        if ref.numel() >= 2:
            p1 = Sl.materialize_page(view, list(ref.shape), got_axes, "float32", "x", 1, 1, budgets)
            assert p1["cells"][0]["value"] == ref.reshape(-1)[1].item()

    # Noncontiguous (permuted) source tensor, captured and sliced by axis names.
    base = torch.arange(120.0).reshape(2, 3, 4, 5).permute(0, 2, 1, 3)
    assert not base.is_contiguous()
    axes = ["b", "h", "t", "d"]
    plan = Sl.plan_selection(list(base.shape), axes, {
        "axes": [{"axis": "b", "index": 1}, {"axis": "h", "start": 0, "stop": 4, "stride": 2}],
        "transpose": ["d", "h", "t"],
    })
    view, out_axes, is_view = Sl.apply_selection(base, plan)
    ref = base[1, 0:4:2].permute(2, 0, 1)
    assert is_view and torch.equal(view, ref)
    snap = base.detach().to("cpu").clone(memory_format=torch.preserve_format)
    assert not snap.is_contiguous()
    info = Sl._tensor_layout(snap)
    assert info["strides"] == list(base.stride()) and info["byte_strides"] == [s * 4 for s in base.stride()]

    # Empty tensor: zero-cell page, null stats, empty reductions handled explicitly.
    empty = torch.empty(0, 3)
    eb = Sl.build_snapshot_base(empty, {"operation": "x", "dtype": "float32", "axes": ["r", "c"]})
    assert eb["flags"]["empty"] is True and eb["flags"]["finite"] == 0
    assert eb["stats"]["min"] is None and eb["stats"]["max"] is None
    assert eb["stats"]["moments"]["variance"] is None
    assert eb["stats"]["quantiles"]["values"] == [None] * len(Sl.QUANTILE_PROBS)
    ep = Sl.plan_selection(list(empty.shape), ["r", "c"], {})
    ev, ea, _ = Sl.apply_selection(empty, ep)
    epage = Sl.materialize_page(ev, list(ev.shape), ea, "float32", "x", 0, 64, budgets)
    assert epage["total"] == 0 and epage["cells"] == [] and epage["has_more"] is False
    esum = Sl.plan_selection(list(empty.shape), ["r", "c"], {"reductions": [{"op": "sum", "axes": ["r"]}]})
    es, eas, is_v = Sl.apply_selection(empty, esum)
    assert not is_v and torch.equal(es, torch.zeros(3, dtype=torch.float64)) and eas == ["c"]
    emean = Sl.plan_selection(list(empty.shape), ["r", "c"], {"reductions": [{"op": "mean", "axes": None}]})
    em, _, _ = Sl.apply_selection(empty, emean)
    assert em.shape == () and torch.isnan(em)

    # Tiny 1x1 and scalar index selection.
    tiny = torch.tensor([[5.0]])
    tb = Sl.build_snapshot_base(tiny, {"operation": "x", "dtype": "float32", "axes": ["r", "c"]})
    assert tb["stats"]["min"] == 5.0 and tb["stats"]["max"] == 5.0 and tb["flags"]["finite"] == 1
    scalar_plan = Sl.plan_selection([1, 1], ["r", "c"], {"axes": [{"axis": "r", "index": 0}, {"axis": "c", "index": 0}]})
    sv, sa, _ = Sl.apply_selection(tiny, scalar_plan)
    assert sa == [] and sv.shape == () and sv.item() == 5.0
    spage = Sl.materialize_page(sv, [], [], "float32", "x", 0, 8, budgets)
    assert spage["returned"] == 1 and spage["cells"][0]["coord"] == [] and spage["cells"][0]["exact"] == "5.0"

    # Constant tensor: zero variance, undefined normalized moments, constant quantiles.
    const = torch.full((2, 2, 2), 3.5)
    cb = Sl.build_snapshot_base(const, {"operation": "x", "dtype": "float32", "axes": ["a", "b", "c"]})
    assert cb["stats"]["moments"]["variance"] == 0.0 and cb["stats"]["moments"]["std"] == 0.0
    assert cb["stats"]["moments"]["skewness"] is None and cb["stats"]["moments"]["kurtosis"] is None
    assert all(v == 3.5 for v in cb["stats"]["quantiles"]["values"])
    const_plan = Sl.plan_selection([2, 2, 2], ["a", "b", "c"], {
        "axes": [{"axis": "a", "index": 0}],
        "reductions": [{"op": "var", "axes": ["b", "c"]}, {"op": "mean", "axes": None}],
    })
    cv, ca, _ = Sl.apply_selection(const, const_plan)
    assert ca == [] and cv.item() == 0.0
    zero_const = Sl.build_snapshot_base(torch.zeros(2, 2), {"operation": "x", "dtype": "float32", "axes": ["r", "c"]})
    assert zero_const["stats"]["zeros"] == {"count": 4, "fraction": 1.0, "all_zero": True}

    # Reductions match torch float64 references.
    t = torch.arange(24.0).reshape(2, 3, 4)
    for op in ("sum", "mean", "min", "max", "norm", "var", "std"):
        p = Sl.plan_selection([2, 3, 4], ["b", "t", "d"], {"reductions": [{"op": op, "axes": ["t", "d"]}]})
        v, oa, is_view = Sl.apply_selection(t, p)
        assert not is_view and oa == ["b"]
        x = t.to(torch.float64)
        if op == "sum": ref = x.sum((1, 2))
        elif op == "mean": ref = x.mean((1, 2))
        elif op == "min": ref = x.amin((1, 2))
        elif op == "max": ref = x.amax((1, 2))
        elif op == "norm": ref = torch.sqrt((x * x).sum((1, 2)))
        elif op == "var": ref = x.var((1, 2), correction=0)
        else: ref = x.std((1, 2), correction=0)
        assert torch.equal(v, ref), op

    # Exact unrounded strings and nonfinite/masked JSON encoding.
    mixed = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.1])
    mb = Sl.build_snapshot_base(mixed, {"operation": "mask_apply", "dtype": "float32", "axes": ["x"]})
    assert mb["flags"]["nan"] == 1 and mb["flags"]["posinf"] == 1 and mb["flags"]["neginf"] == 1
    assert mb["flags"]["masked_count"] == 1 and mb["flags"]["nonfinite"] == 3
    mpage = Sl.materialize_page(mixed, [5], ["x"], "float32", "mask_apply", 0, 8, budgets)
    cells = mpage["cells"]
    assert cells[0]["value"] == "nan" and cells[0]["nonfinite"] and not cells[0]["masked"]
    assert cells[1]["value"] == "inf" and not cells[1]["masked"]
    assert cells[2]["value"] == "-inf" and cells[2]["masked"] and cells[2]["nonfinite"]
    assert cells[3]["exact"] == "-0.0"
    assert cells[4]["exact"] == repr(float(torch.tensor(0.1).item()))
    # JSON-safe page contains no bare NaN/Infinity tokens.
    json.dumps(mpage, allow_nan=False)

    # mask_setup boolean tensor marks true entries as masked.
    mask = torch.tensor([[False, True, False]])
    mask_base = Sl.build_snapshot_base(mask, {"operation": "mask_setup", "dtype": "bool", "axes": ["b", "k"]})
    assert mask_base["flags"]["masked_count"] == 1 and mask_base["flags"]["masked_semantics"] == "boolean_mask_true_entries"
    mask_page = Sl.materialize_page(mask, [1, 3], ["b", "k"], "bool", "mask_setup", 0, 8, budgets)
    assert [c["masked"] for c in mask_page["cells"]] == [False, True, False]

    # Search coordinate, value and nonfinite/masked.
    view = torch.tensor([[1.0, float("-inf"), 3.0], [0.0, float("nan"), 1.0]])
    sc = Sl.search_view(view, [2, 3], "float32", "x", {"query": "1,2"}, budgets)
    assert sc["mode"] == "coordinate" and sc["total_matches"] == 1
    assert sc["matches"][0]["coord"] == [1, 2] and sc["matches"][0]["value"] == 1.0
    sv2 = Sl.search_view(view, [2, 3], "float32", "x", {"query": "1"}, budgets)
    assert sv2["mode"] == "value" and sv2["total_matches"] == 2
    sinf = Sl.search_view(view, [2, 3], "float32", "x", {"query": "-inf"}, budgets)
    assert sinf["total_matches"] == 1 and sinf["matches"][0]["masked"] is True
    smask = Sl.search_view(view, [2, 3], "float32", "x", {"query": "masked"}, budgets)
    assert smask["total_matches"] == 1 and smask["matches"][0]["coord"] == [0, 1]


@pytest.fixture
def tiny(tmp_path):
    return _write_tiny_dir(tmp_path / "tiny"), _TinyTok()


def _start_run_to_draw(ctl, s, tok, *, budgets=None):
    start = ctl.start(StartRequest(
        command_id="start-1", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=True, max_tokens=2, prefill="parallel",
    )).body
    assert start.get("ok") is True, start
    cap = start["owner_capability"]
    run = ctl.run_until(RunUntilRequest(
        control_id=start["control_id"], owner_capability=cap, command_id="run-draw",
        expected_revision=start["revision"], cursor=start["cursor"],
        until=RunUntilTarget(kind="predicate", predicate={"operation": "draw"}), max_steps=2048,
    ))
    assert run.status == 200 and run.body["state"] == "paused" and run.body["stop_reason"] == "target_reached", run.body
    snap = run.body
    base = {
        "control_id": snap["control_id"], "owner_capability": cap,
        "expected_revision": snap["revision"], "cursor": snap["cursor"],
    }
    hist = ctl.history(HistoryRequest(control_id=snap["control_id"], owner_capability=cap, event_limit=500)).body
    return start, cap, snap, base, hist


def test_descriptor_integration_history_isolation_and_torch_parity(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30)
    start, cap, snap, base, hist = _start_run_to_draw(ctl, s, tok)
    events = hist["events"]
    ops = [e["operation"] for e in events]
    assert "embed" in ops and "mask_apply" in ops and "logits" in ops and "k_permute" in ops and "draw" in ops

    embed_ev = next(e for e in events if e["operation"] == "embed")
    mask_ev = next(e for e in events if e["operation"] == "mask_apply")
    logits_ev = next(e for e in events if e["operation"] == "logits")
    k_ev = next(e for e in events if e["operation"] == "k")
    kp_ev = next(e for e in events if e["operation"] == "k_permute")
    draw_ev = next(e for e in events if e["operation"] == "draw")

    cache_snap = _cache_snapshot(s)
    ctx_snap = [dict(t) for t in s.ctx]
    rng_state = s.sampler.gen.get_state().clone()
    mu = float(s.sampler.mu)
    rev_before = s.revision
    hist_count = hist["history"]["events_count"]

    # Metadata descriptor is versioned and declares unavailable; slicing is refused.
    md = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=draw_ev["index"]))
    assert md.status == 200
    mdesc = md.body["descriptor"]
    assert mdesc["schema"] == "glassbox.v2.slice" and mdesc["descriptor_version"] == 1
    assert mdesc["kind"] == "metadata" and mdesc["available"] is False
    msl = ctl.tensor_slice(TensorSliceRequest(**base, event_index=draw_ev["index"]))
    assert msl.status == 409 and msl.body["error"]["code"] == "not_a_tensor"

    # Descriptor for embed: layout, strides, flags, stats, quantiles/norms/zeros, sample policy, exact values.
    desc_res = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=embed_ev["index"]))
    assert desc_res.status == 200, desc_res.body
    assert desc_res.body["revision"] == snap["revision"] and desc_res.body["cursor"] == snap["cursor"]
    desc = desc_res.body["descriptor"]
    assert desc["event"]["fingerprint"] == embed_ev["fingerprint"]
    assert desc["tensor"]["shape"] == [1, 3, 16] and desc["tensor"]["axes"] == ["batch", "token", "hidden"]
    assert desc["tensor"]["dtype"] == "float32" and desc["tensor"]["units"] == "activation"
    assert desc["tensor"]["strides"] == [48, 16, 1] and desc["tensor"]["byte_strides"] == [192, 64, 4]
    assert desc["tensor"]["layout"]["kind"] == "strided" and desc["tensor"]["layout"]["is_contiguous"] is True
    assert desc["tensor"]["bytes"] == 192 and desc["tensor"]["itemsize"] == 4
    assert desc["value"]["origin"] == "replay_derived" and desc["value"]["detached"] is True
    assert desc["value"]["requires_grad"] is False and desc["value"]["snapshot_kind"] == "detached_cpu_copy"
    assert desc["value"]["capture"]["mode"] == "isolated_checkpoint_replay"
    assert desc["value"]["capture"]["read_only_isolation"] is True
    assert desc["value"]["capture"]["fingerprint_verified"] is True
    assert desc["value"]["capture"]["matched_events"] >= 1
    assert desc["flags"]["nonfinite"] == 0 and desc["flags"]["masked"] is False
    assert desc["sample_policy"]["mode"] == "exact_full" and desc["sample_policy"]["sampled"] is False
    assert desc["stats"]["numel"] == 48 and desc["stats"]["finite"] == 48
    assert desc["stats"]["min"] is not None and desc["stats"]["max"] is not None
    assert "quantiles" in desc["stats"] and "norms" in desc["stats"] and "moments" in desc["stats"]
    assert desc["stats"]["zeros"]["count"] >= 0 and desc["stats"]["exact"]["mean"] is not None
    assert desc["value"]["snapshot_id"]

    # Embed slice values match torch indexing of the embedding matrix (exact float32 values).
    embed_body = _all_cells(ctl, base, embed_ev["index"])
    assert embed_body["page"]["total"] == 48
    ids_ctx = [int(t["id"]) for t in s.ctx]
    embed_ref = m.W["model.embed_tokens.weight"][torch.tensor(ids_ctx)].reshape(1, len(ids_ctx), 16)
    got = [float(c["value"]) for c in embed_body["page"]["cells"]]
    assert got == embed_ref.reshape(-1).tolist()
    assert embed_body["descriptor"]["value"]["cache_hit"] is True  # descriptor already captured it

    # Cache hit on descriptor reuse is reported; cache stats are read-only.
    desc_res2 = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=embed_ev["index"]))
    assert desc_res2.body["descriptor"]["value"]["cache_hit"] is True

    # mask_apply slice: -inf mask flags, exact masked pattern and nonfinite cells.
    mask_body = _all_cells(
        ctl, base, mask_ev["index"],
        {"axes": [{"axis": "batch", "index": 0}, {"axis": "head", "index": 0}]},
    )
    assert mask_body["descriptor"]["flags"]["masked_count"] == 12
    assert mask_body["descriptor"]["flags"]["neginf"] == 12
    assert mask_body["descriptor"]["flags"]["nonfinite"] == 12
    cells = mask_body["page"]["cells"]
    def _num(v):
        return float("-inf") if v == "-inf" else float("inf") if v == "inf" else float("nan") if v == "nan" else float(v)
    mask_grid = torch.tensor([[_num(c["value"]) for c in cells[i * 3:(i + 1) * 3]] for i in range(3)], dtype=torch.float32)
    upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    assert torch.isneginf(mask_grid[upper]).all()
    assert torch.isfinite(mask_grid[~upper]).all()
    assert all(c["masked"] and c["nonfinite"] and c["value"] == "-inf" for c in cells if upper.reshape(-1)[c["flat_index"]])
    assert mask_body["selection"]["is_view"] is True and mask_body["selection"]["shape"] == [3, 3]

    # logits slice matches torch reference from an independent identical session.
    ref_s = _new_session(m, tok, ids=tuple(tok.encode("abc")))
    ref_logits, _ = ref_s.process_pending()
    logits_body = _all_cells(
        ctl, base, logits_ev["index"],
        {"axes": [{"axis": "batch", "index": 0}]},
    )
    got_logits = torch.tensor([float(c["value"]) for c in logits_body["page"]["cells"]], dtype=torch.float32)
    assert got_logits.shape == ref_logits.shape
    assert torch.allclose(got_logits, ref_logits, atol=1e-5, rtol=0.0)

    # Reduction is a labelled derived copy and matches torch float64 mean.
    red_body = _all_cells(
        ctl, base, logits_ev["index"],
        {"axes": [{"axis": "batch", "index": 0}], "reductions": [{"op": "mean", "axes": ["vocab"]}]},
    )
    assert red_body["selection"]["kind"] == "reduced_copy" and red_body["selection"]["is_copy"] is True
    assert red_body["selection"]["shape"] == []
    red_val = red_body["page"]["cells"][0]["value"]
    assert red_val == pytest.approx(ref_logits.to(torch.float64).mean().item(), rel=1e-12, abs=1e-12)

    # Noncontiguous captured event k_permute matches torch permutation of captured k event.
    k_body = _all_cells(ctl, base, k_ev["index"])
    kp_desc = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=kp_ev["index"])).body["descriptor"]
    assert kp_desc["tensor"]["layout"]["is_contiguous"] is False
    assert kp_desc["tensor"]["strides"] != [12, 4, 8, 1]  # non-contiguous stride order preserved
    kp_body = _all_cells(ctl, base, kp_ev["index"])
    k_tensor = torch.tensor([float(c["value"]) for c in k_body["page"]["cells"]]).reshape(1, 3, 2, 4)
    kp_tensor = torch.tensor([float(c["value"]) for c in kp_body["page"]["cells"]]).reshape(1, 2, 3, 4)
    assert torch.equal(kp_tensor, k_tensor.permute(0, 2, 1, 3))

    # Historical recapture left live session, RNG, history, cursor and revision untouched.
    _assert_cache_equal(s, cache_snap)
    assert [dict(t) for t in s.ctx] == ctx_snap
    assert s.revision == rev_before
    assert torch.equal(s.sampler.gen.get_state(), rng_state) and float(s.sampler.mu) == mu
    st = ctl.status(StatusRequest(control_id=snap["control_id"], owner_capability=cap)).body
    assert st["revision"] == snap["revision"] and st["cursor"] == snap["cursor"]
    assert st["history"]["events_count"] == hist_count
    hv = ctl.history(HistoryRequest(control_id=snap["control_id"], owner_capability=cap, event_limit=500)).body
    assert hv["history"]["events_count"] == hist_count and len(hv["events"]) == len(events)
    assert hv["events"][-1]["operation"] == "draw"

    # A later event can still be inspected, and an earlier event remains replayable after future steps.
    nxt = ctl.step(_control_req(StepRequest, start, "step-decode", revision=snap["revision"], cursor=snap["cursor"]))
    assert nxt.status == 200 and nxt.body["boundary"]["operation"] == "decode"
    snap2 = nxt.body
    base2 = {**base, "expected_revision": snap2["revision"], "cursor": snap2["cursor"]}
    again = _all_cells(ctl, base2, embed_ev["index"])
    assert [float(c["value"]) for c in again["page"]["cells"]] == embed_ref.reshape(-1).tolist()
    # No truncation: history grew, it did not seek/rewind.
    st2 = ctl.status(StatusRequest(control_id=snap["control_id"], owner_capability=cap)).body
    assert st2["history"]["events_count"] == hist_count + 1


def test_stale_owner_oversized_budget_and_cancel_rejections(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    budgets = Sl.SliceBudgets(cache_bytes=1024 * 1024)
    ctl = ControlManager(s, default_lease_seconds=30, slice_budgets=budgets)
    start, cap, snap, base, hist = _start_run_to_draw(ctl, s, tok)
    tensor_ev = next(e for e in hist["events"] if e["operation"] == "mask_apply")
    logits_ev = next(e for e in hist["events"] if e["operation"] == "logits")

    # Wrong owner capability: rejected without leaking the capability.
    wrong = ctl.tensor_slice(TensorSliceRequest(**{**base, "owner_capability": "wrong"}, event_index=tensor_ev["index"]))
    assert wrong.status == 403 and wrong.body["error"]["code"] == "unauthorized"
    assert cap not in json.dumps(wrong.body)

    # Stale revision and stale cursor are rejected read-only.
    stale_rev = ctl.tensor_describe(TensorDescribeRequest(**{**base, "expected_revision": base["expected_revision"] - 1}, event_index=tensor_ev["index"]))
    assert stale_rev.status == 409 and stale_rev.body["error"]["code"] == "stale"
    stale_cur = ctl.tensor_slice(TensorSliceRequest(**{**base, "cursor": "v1:c999:r0"}, event_index=tensor_ev["index"]))
    assert stale_cur.status == 409 and stale_cur.body["error"]["code"] == "stale"

    # Oversized page rejected before recapture/cache mutation.
    cache_before = ctl.slice_cache_summary(snap["control_id"])
    oversized = ctl.tensor_slice(TensorSliceRequest(**base, event_index=tensor_ev["index"], limit=5000))
    assert oversized.status == 413 and oversized.body["error"]["code"] == "oversized"
    assert oversized.body["error"]["details"]["budget"] == "slice_elements"
    cache_after = ctl.slice_cache_summary(snap["control_id"])
    assert cache_after["entries"] == cache_before["entries"] and cache_after["inserts"] == cache_before["inserts"]
    assert cache_after["misses"] == cache_before["misses"]  # rejected before cache lookup / replay

    # Oversized search limit rejected before recapture.
    big_search = ctl.tensor_slice(TensorSliceRequest(
        **base, event_index=tensor_ev["index"], limit=4, search={"query": "masked", "limit": 150},
    ))
    assert big_search.status == 413 and big_search.body["error"]["code"] == "oversized"
    assert big_search.body["error"]["details"]["budget"] == "search_matches"

    # Invalid selection rejected before recapture.
    bad_sel = ctl.tensor_slice(TensorSliceRequest(
        **base, event_index=tensor_ev["index"],
        selection={"axes": [{"axis": "not_an_axis", "index": 0}]},
    ))
    assert bad_sel.status == 400 and bad_sel.body["error"]["code"] == "invalid_request"
    assert ctl.slice_cache_summary(snap["control_id"])["inserts"] == cache_before["inserts"]

    # Tensor element/byte budget enforced before materialization, on a fresh manager.
    s2 = _new_session(m, tok, ids=(3, 7, 3))
    small = ControlManager(s2, default_lease_seconds=30, slice_budgets=Sl.SliceBudgets(max_tensor_elements=10))
    st2 = small.start(StartRequest(
        command_id="start-2", expected_revision=s2.revision, prompt="ab", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    cap2 = st2["owner_capability"]
    r2 = small.run_until(RunUntilRequest(
        control_id=st2["control_id"], owner_capability=cap2, command_id="run-2",
        expected_revision=st2["revision"], cursor=st2["cursor"],
        until=RunUntilTarget(kind="operation", operation="embed"), max_steps=2048,
    )).body
    h2 = small.history(HistoryRequest(control_id=st2["control_id"], owner_capability=cap2, event_limit=200)).body
    embed_ev = next(e for e in h2["events"] if e["operation"] == "embed")
    b2 = {
        "control_id": st2["control_id"], "owner_capability": cap2,
        "expected_revision": r2["revision"], "cursor": r2["cursor"],
    }
    big_tensor = small.tensor_slice(TensorSliceRequest(**b2, event_index=embed_ev["index"], limit=4))
    assert big_tensor.status == 413 and big_tensor.body["error"]["code"] == "oversized"
    assert big_tensor.body["error"]["details"]["budget"] == "tensor_capture"
    assert small.slice_cache_summary(st2["control_id"])["inserts"] == 0

    # Response-byte budget rejection before capture.
    s3 = _new_session(m, tok, ids=(3, 7, 3))
    byte_ctl = ControlManager(s3, default_lease_seconds=30, slice_budgets=Sl.SliceBudgets(max_response_bytes=1000))
    st3 = byte_ctl.start(StartRequest(
        command_id="start-3", expected_revision=s3.revision, prompt="ab", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    cap3 = st3["owner_capability"]
    r3 = byte_ctl.run_until(RunUntilRequest(
        control_id=st3["control_id"], owner_capability=cap3, command_id="run-3",
        expected_revision=st3["revision"], cursor=st3["cursor"],
        until=RunUntilTarget(kind="operation", operation="embed"), max_steps=2048,
    )).body
    h3 = byte_ctl.history(HistoryRequest(control_id=st3["control_id"], owner_capability=cap3, event_limit=200)).body
    embed3 = next(e for e in h3["events"] if e["operation"] == "embed")
    b3 = {"control_id": st3["control_id"], "owner_capability": cap3, "expected_revision": r3["revision"], "cursor": r3["cursor"]}
    too_big = byte_ctl.tensor_slice(TensorSliceRequest(**b3, event_index=embed3["index"], limit=8))
    assert too_big.status == 413 and too_big.body["error"]["code"] == "oversized"
    assert too_big.body["error"]["details"]["budget"] == "response_bytes"
    assert byte_ctl.slice_cache_summary(st3["control_id"])["inserts"] == 0

    # Cancellation before replay returns structured cancelled without touching state.
    ev = threading.Event()
    ev.set()
    snap_cache = _cache_snapshot(s)
    snap_ctx = [dict(t) for t in s.ctx]
    rng = s.sampler.gen.get_state().clone()
    cancelled = ctl.tensor_slice(TensorSliceRequest(**base, event_index=logits_ev["index"]), cancel_event=ev)
    assert cancelled.status == 409 and cancelled.body["error"]["code"] == "cancelled"
    _assert_cache_equal(s, snap_cache)
    assert [dict(t) for t in s.ctx] == snap_ctx and torch.equal(s.sampler.gen.get_state(), rng)
    st = ctl.status(StatusRequest(control_id=snap["control_id"], owner_capability=cap)).body
    assert st["revision"] == snap["revision"] and st["cursor"] == snap["cursor"]

    # Time budget exceeded during replay cancels the isolated run.
    s4 = _new_session(m, tok, ids=(3, 7, 3))
    time_ctl = ControlManager(s4, default_lease_seconds=30, slice_budgets=Sl.SliceBudgets(max_recapture_ms=0.001))
    st4 = time_ctl.start(StartRequest(
        command_id="start-4", expected_revision=s4.revision, prompt="abc", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    cap4 = st4["owner_capability"]
    r4 = time_ctl.run_until(RunUntilRequest(
        control_id=st4["control_id"], owner_capability=cap4, command_id="run-4",
        expected_revision=st4["revision"], cursor=st4["cursor"], until=RunUntilTarget(kind="complete"), max_steps=2048,
    )).body
    h4 = time_ctl.history(HistoryRequest(control_id=st4["control_id"], owner_capability=cap4, event_limit=500)).body
    logits4 = next(e for e in h4["events"] if e["operation"] == "logits")
    b4 = {"control_id": st4["control_id"], "owner_capability": cap4, "expected_revision": r4["revision"], "cursor": r4["cursor"]}
    timed = time_ctl.tensor_slice(TensorSliceRequest(**b4, event_index=logits4["index"], limit=4))
    assert timed.status == 408 and timed.body["error"]["code"] == "timeout"
    assert timed.body["error"]["details"]["budget"] == "recapture_time_ms"
    assert time_ctl.slice_cache_summary(st4["control_id"])["inserts"] == 0


def test_lru_eviction_immutability_and_close_purges_snapshots(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    # Two small snapshots cannot both fit in 250 bytes; LRU must evict the older one.
    ctl = ControlManager(s, default_lease_seconds=30, slice_budgets=Sl.SliceBudgets(cache_bytes=250))
    start, cap, snap, base, hist = _start_run_to_draw(ctl, s, tok)
    embed_ev = next(e for e in hist["events"] if e["operation"] == "embed")
    repeat_ev = next(e for e in hist["events"] if e["operation"] == "mask_apply")
    # embed snapshot is 192 bytes; mask_apply slice is reduced tiny copy? We slice mask_apply full 144*4=576 >250 too big;
    # use an event whose tensor is <= 250 bytes: k_permute is 96 bytes, mask_setup is 9 bytes.
    kp_ev = next(e for e in hist["events"] if e["operation"] == "k_permute")
    a = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=embed_ev["index"]))
    assert a.status == 200 and a.body["descriptor"]["value"]["cache_hit"] is False
    a2 = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=kp_ev["index"]))
    assert a2.status == 200 and a2.body["descriptor"]["value"]["cache_hit"] is False
    summary = ctl.slice_cache_summary(snap["control_id"])
    assert summary["entries"] == 1 and summary["evictions"] >= 1
    assert summary["bytes"] <= 250
    # Since embed (192) was inserted first, k_permute (96) could fit only by evicting embed; then embed is a miss.
    b = ctl.tensor_describe(TensorDescribeRequest(**base, event_index=embed_ev["index"]))
    assert b.status == 200 and b.body["descriptor"]["value"]["cache_hit"] is False
    assert ctl.slice_cache_summary(snap["control_id"])["inserts"] >= 3

    # Snapshot immutability: mutating a returned page/descriptor object cannot alter later responses.
    page_body = _all_cells(ctl, base, embed_ev["index"])
    first_exact = page_body["page"]["cells"][0]["exact"]
    page_body["page"]["cells"][0]["exact"] = "TAMPERED"
    page_body["descriptor"]["stats"]["min"] = 12345.0
    again = _all_cells(ctl, base, embed_ev["index"])
    assert again["page"]["cells"][0]["exact"] == first_exact
    assert again["descriptor"]["stats"]["min"] != 12345.0

    # Use a larger cache for close/no-graph checks.
    s2 = _new_session(m, tok, ids=(3, 7, 3))
    ctl2 = ControlManager(s2, default_lease_seconds=30)
    start2, cap2, snap2, base2, hist2 = _start_run_to_draw(ctl2, s2, tok, budgets=None)
    embed2 = next(e for e in hist2["events"] if e["operation"] == "embed")
    logits2 = next(e for e in hist2["events"] if e["operation"] == "logits")
    before = ctl2.slice_cache_summary(snap2["control_id"])
    assert before["bytes"] == 0
    got = _all_cells(ctl2, base2, embed2["index"])
    assert got["descriptor"]["value"]["requires_grad"] is False
    assert got["descriptor"]["value"]["capture"]["no_grad"] is True
    mid = ctl2.slice_cache_summary(snap2["control_id"])
    assert mid["entries"] >= 1 and mid["bytes"] > 0
    # Internal detached tensor has no autograd graph.
    entry = next(iter(ctl2._slice_engine.cache._entries.values()))
    assert entry.tensor.requires_grad is False and entry.tensor.grad_fn is None
    assert entry.tensor.device.type == "cpu"

    closed = ctl2.close(_control_req(
        CloseRequest, start2, "close-1", revision=snap2["revision"], cursor=snap2["cursor"],
    ))
    assert closed.status == 200 and closed.body["closed"] is True, closed.body
    after = ctl2.slice_cache_summary(snap2["control_id"])
    assert after["entries"] == 0 and after["bytes"] == 0 and after["purged_entries"] >= 1 and after["purged_bytes"] > 0
    rec = ctl2._controls[snap2["control_id"]]
    assert rec.run is not None and rec.run._last_logits is None and rec.run._pending is None
    assert rec.run.current is None
    # Closed control's history and status remain readable; live session was not mutated by inspection+close.
    st = ctl2.status(StatusRequest(control_id=snap2["control_id"], owner_capability=cap2))
    assert st.status == 200 and st.body["closed"] is True
    hv = ctl2.history(HistoryRequest(control_id=snap2["control_id"], owner_capability=cap2, event_limit=500))
    assert hv.status == 200 and hv.body["history"]["events_count"] == hist2["history"]["events_count"]
