"""Focused checks for ticket 06: bounded history, replay, breakpoints, branches."""
import json
import threading
import time

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import save_file

from lab import history as H
from lab.control import (
    BookmarkRequest,
    BranchRequest,
    BranchResumeRequest,
    BreakpointPredicate,
    BreakpointRequest,
    CancelRequest,
    CloseRequest,
    ControlManager,
    HistoryRequest,
    RunUntilRequest,
    RunUntilTarget,
    SeekRequest,
    StepRequest,
)
from test_v2_control import (
    _TinyTok,
    _assert_cache_equal,
    _cache_snapshot,
    _control_req,
    _new_session,
    _start,
    _write_tiny_dir,
)


def _write_vocab_model(root, vocab=64):
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(60606)
    d, h, hkv, dh, ff, layers = 16, 4, 2, 4, 24, 2
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": False, "hidden_act": "silu",
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.randn(d),
        "lm_head.weight": torch.randn(vocab, d),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.randn(d)
        sd[p + "post_attention_layernorm.weight"] = torch.randn(d)
        for name, shape in (
            ("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (hkv * dh, d)),
            ("self_attn.v_proj", (hkv * dh, d)), ("self_attn.o_proj", (d, d)),
            ("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)),
            ("mlp.down_proj", (d, ff)),
        ):
            sd[p + name + ".weight"] = torch.randn(*shape) / d**0.5
    save_file(sd, str(root / "model.safetensors"))
    from lab.model import Model
    return Model(root)


def test_rank_predicate_exact_probe_and_recorded_event_unavailable():
    import tempfile
    from pathlib import Path

    root = Path(tempfile.mkdtemp()) / "vocab64"
    model = _write_vocab_model(root, vocab=64)
    tok = _TinyTok()
    ref = _new_session(model, tok, ids=tuple(tok.encode("abc")))
    logits, _ = ref.process_pending()
    row = logits.detach()
    assert row.numel() == 64
    ranks = [int((row > row[i]).sum()) for i in range(64)]
    assert 40 in ranks
    target_id = ranks.index(40)
    assert int((row > row[target_id]).sum()) == 40

    # Live breakpoint rank probe: actual rank 40 does not hit threshold 50.
    s = _new_session(model, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    bp = ctl.breakpoint(_control_req(
        BreakpointRequest, start, "bp-rank-50", op="upsert", label="rank >= 50",
        timing="after", predicate=BreakpointPredicate(
            operation="logits", rank={"op": "gte", "value": 50, "token_id": target_id},
        ),
    )).body
    r = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-rank-50", revision=bp["revision"], cursor=bp["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert r["state"] == "complete" and r["stop_reason"] == "complete"
    assert r["history"]["breakpoints"][0]["hits"] == 0
    assert r["history"]["last_rank_unavailable"] is None
    hv = ctl.history(HistoryRequest(control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500)).body
    logits_ev = [e for e in hv["events"] if e["operation"] == "logits"][-1]
    probe = logits_ev["rank_probes"][str(target_id)]
    assert probe["available"] is True and probe["rank"] == 40 and probe["vocab_size"] == 64
    assert set(logits_ev["rank_probes"].keys()) == {str(target_id)}
    assert len(logits_ev["metrics"]["top_ids"]) <= 32  # no full logits retained

    # Same live probe hits threshold 40 exactly once.
    s2 = _new_session(model, tok, ids=(3, 7, 3))
    ctl2 = ControlManager(s2, default_lease_seconds=30)
    start2 = _start(ctl2, s2, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    bp2 = ctl2.breakpoint(_control_req(
        BreakpointRequest, start2, "bp-rank-40", op="upsert", label="rank >= 40",
        timing="after", predicate=BreakpointPredicate(
            operation="logits", rank={"op": "gte", "value": 40, "token_id": target_id},
        ),
    )).body
    hit_run = ctl2.run_until(_control_req(
        RunUntilRequest, start2, "run-rank-40", revision=bp2["revision"], cursor=bp2["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert hit_run["state"] == "paused" and hit_run["stop_reason"] == "breakpoint"
    assert hit_run["boundary"]["operation"] == "logits"
    assert hit_run["history"]["last_break_hit"]["hits"] == 1
    assert hit_run["history"]["last_rank_unavailable"] is None
    rest = ctl2.run_until(_control_req(
        RunUntilRequest, start2, "run-rank-rest", revision=hit_run["revision"], cursor=hit_run["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert rest["state"] == "complete" and rest["history"]["breakpoints"][0]["hits"] == 1

    # Recorded logits event without a probe for this token: rank unavailable,
    # never inferred from vocabulary size; no spurious match/hit.
    s3 = _new_session(model, tok, ids=(3, 7, 3))
    ctl3 = ControlManager(s3, default_lease_seconds=30)
    start3 = _start(ctl3, s3, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    paused = ctl3.run_until(_control_req(
        RunUntilRequest, start3, "run-to-logits",
        until=RunUntilTarget(kind="operation", operation="logits"),
    )).body
    assert paused["state"] == "paused" and paused["boundary"]["operation"] == "logits"
    logits_index = paused["history"]["live_event"]
    hv3 = ctl3.history(HistoryRequest(control_id=start3["control_id"], owner_capability=start3["owner_capability"])).body
    assert hv3["events"][-1]["operation"] == "logits" and not hv3["events"][-1].get("rank_probes")
    miss = ctl3.run_until(_control_req(
        RunUntilRequest, start3, "recorded-rank-unavailable", revision=paused["revision"], cursor=paused["cursor"],
        until=RunUntilTarget(kind="predicate", predicate=BreakpointPredicate(
            operation="logits", rank={"op": "gte", "value": 0, "token_id": target_id},
        )),
    )).body
    assert miss["state"] == "complete" and miss["stop_reason"] == "complete"
    unavail = miss["history"]["last_rank_unavailable"]
    assert unavail is not None and unavail["source"] == "selection"
    assert unavail["event_index"] == logits_index
    assert unavail["reason"] == "recorded_event_outside_top_k"
    assert unavail["unavailable"][0]["available"] is False
    assert not (miss["history"].get("last_selection_hit") or {}).get("event_index") == logits_index


@pytest.fixture
def tiny(tmp_path):
    return _write_tiny_dir(tmp_path / "tiny"), _TinyTok()


def _seek(ctl, start, cid, event_index, rev, cur):
    return ctl.seek(_control_req(SeekRequest, start, cid, revision=rev, cursor=cur, event_index=event_index))


def test_replay_across_draw_keeps_next_token_cache_and_isolated_branch(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, max_tokens=2, prefill="parallel")

    b = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-draw",
        until=RunUntilTarget(kind="predicate", predicate=BreakpointPredicate(operation="draw")),
    )).body
    assert b["state"] == "paused" and b["stop_reason"] == "target_reached"
    draw_index = b["history"]["live_event"]
    chosen = b["run"]["draw"]["chosen_id"]
    cache_draw = _cache_snapshot(s)
    ctx_draw = [dict(t) for t in s.ctx]

    b2 = ctl.step(_control_req(StepRequest, start, "st-decode", revision=b["revision"], cursor=b["cursor"])).body
    b3 = ctl.step(_control_req(StepRequest, start, "st-append", revision=b2["revision"], cursor=b2["cursor"])).body
    assert b3["boundary"]["operation"] == "append" and b3["run"]["output"]["token_ids"] == [chosen]

    bm = ctl.bookmark(_control_req(
        BookmarkRequest, start, "bm-draw", revision=b3["revision"], cursor=b3["cursor"],
        op="add", event_index=draw_index, label="the draw",
    )).body
    assert bm["history"]["bookmarks"][-1]["event_index"] == draw_index

    # Branch before the draw without changing the parent session/cache/history.
    parent_cache = _cache_snapshot(s)
    parent_ctx = [dict(t) for t in s.ctx]
    parent_rev = s.revision
    parent_events = bm["history"]["events_count"]
    br = ctl.branch(_control_req(
        BranchRequest, start, "branch-before-draw", revision=bm["revision"], cursor=bm["cursor"],
        event_index=draw_index - 1, name="before draw",
    ))
    assert br.status == 200
    created = br.body["branch_created"]
    assert created["event_index"] == draw_index - 1 and created["parent_event_index"] == draw_index - 1
    assert br.body["history"]["events_count"] == parent_events
    _assert_cache_equal(s, parent_cache)
    assert s.ctx == parent_ctx and s.revision == parent_rev

    # Recompute to the draw: same chosen token and exact cache/context state.
    sb = _seek(ctl, start, "seek-draw", draw_index, br.body["revision"], br.body["cursor"]).body
    assert sb["state"] == "paused" and sb["stop_reason"] == "seek"
    assert sb["run"]["draw"]["chosen_id"] == chosen
    replay = sb["history"]["last_replay"]
    assert replay["mode"] == "recomputation" and replay["event_index"] == draw_index
    assert replay["discarded_events"] == 2 and replay["matched_events"] > 0
    assert [dict(t) for t in s.ctx] == ctx_draw
    _assert_cache_equal(s, cache_draw)
    assert sb["history"]["last_replay"]["fingerprints"]["context"]

    # Replay forward through decode+append without double append.
    d1 = ctl.step(_control_req(StepRequest, start, "st-decode-2", revision=sb["revision"], cursor=sb["cursor"])).body
    a1 = ctl.step(_control_req(StepRequest, start, "st-append-2", revision=d1["revision"], cursor=d1["cursor"])).body
    assert a1["boundary"]["operation"] == "append"
    assert a1["run"]["output"]["token_ids"] == [chosen]
    assert len(s.ctx) == len(ctx_draw) + 1 and a1["run"]["output"]["count"] == 1

    # Parent can close; the stored branch resumes as an isolated paused control.
    closed = ctl.close(_control_req(CloseRequest, start, "close-parent", revision=a1["revision"], cursor=a1["cursor"]))
    assert closed.status == 200 and closed.body["closed"] is True
    resumed = ctl.resume_branch(BranchResumeRequest(
        branch_id=created["id"], command_id="resume-branch", expected_revision=s.revision,
    ))
    assert resumed.status == 200, resumed.body
    rb = resumed.body
    assert rb["state"] == "paused" and rb["stop_reason"] == "branch_resumed"
    assert rb["history"]["events_count"] == draw_index
    assert rb["history"]["lineage"][-1]["reason"] == "branch_from_history"
    st = ctl.step(_control_req(StepRequest, rb, "branch-step"))
    assert st.status == 200 and st.body["boundary"]["operation"] == "draw"


def test_breakpoint_second_layer_occurrence_and_before_skip_current_once(tiny):
    m, tok = tiny
    m.knobs["layer_order"] = [1, 0, 1]
    s = _new_session(m, tok, ids=(3, 7))
    ctl = ControlManager(s, default_lease_seconds=30)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")

    bp = ctl.breakpoint(_control_req(
        BreakpointRequest, start, "bp-second-L1", op="upsert", label="second L1",
        timing="after", predicate=BreakpointPredicate(operation="resid_pre", source_layer=1, occurrence=1),
        skip_current_once=True,
    )).body
    r = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-to-break", revision=bp["revision"], cursor=bp["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert r["state"] == "paused" and r["stop_reason"] == "breakpoint"
    assert r["boundary"]["operation"] == "resid_pre"
    assert r["boundary"]["source_layer"] == 1 and r["boundary"]["occurrence"] == 1 and r["boundary"]["slot"] == 2
    hit = r["history"]["last_break_hit"]
    assert hit["event_index"] == r["history"]["live_event"] and hit["hits"] == 1
    assert r["history"]["breakpoints"][0]["hits"] == 1
    r2 = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-rest", revision=r["revision"], cursor=r["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert r2["state"] == "complete"
    assert r2["history"]["breakpoints"][0]["hits"] == 1

    # Before-breakpoint pauses at the exact inputs before q and skip-current-once
    # prevents re-hitting the same event when stepping over it.
    s2 = _new_session(m, tok, ids=(3, 7))
    ctl2 = ControlManager(s2, default_lease_seconds=30)
    start2 = _start(ctl2, s2, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    bp2 = ctl2.breakpoint(_control_req(
        BreakpointRequest, start2, "bp-before-q", op="upsert", label="before second L1 q",
        timing="before", predicate=BreakpointPredicate(operation="q", source_layer=1, occurrence=1),
        skip_current_once=True,
    )).body
    rb = ctl2.run_until(_control_req(
        RunUntilRequest, start2, "run-before", revision=bp2["revision"], cursor=bp2["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert rb["state"] == "paused" and rb["stop_reason"] == "breakpoint_before"
    hit2 = rb["history"]["last_break_hit"]
    assert hit2["operation"] == "q" and hit2["timing"] == "before" and hit2["hits"] == 1
    assert hit2["stopped_event_index"] == hit2["event_index"] - 1
    assert rb["boundary"]["operation"] != "q" and rb["boundary"]["source_layer"] == 1
    assert rb["history"]["live_event"] == hit2["stopped_event_index"]
    stepped = ctl2.step(_control_req(
        StepRequest, start2, "step-over-q", revision=rb["revision"], cursor=rb["cursor"],
    )).body
    assert stepped["boundary"]["operation"] == "q" and stepped["boundary"]["occurrence"] == 1
    assert stepped["history"]["breakpoints"][0]["hits"] == 1
    rest = ctl2.run_until(_control_req(
        RunUntilRequest, start2, "run-rest-2", revision=stepped["revision"], cursor=stepped["cursor"],
        until=RunUntilTarget(kind="complete"),
    )).body
    assert rest["state"] == "complete" and rest["history"]["breakpoints"][0]["hits"] == 1


def test_bounded_eviction_missing_weights_and_incompatible_knobs(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30, max_history_events=10, max_checkpoints=2)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, max_tokens=2, prefill="parallel")
    r = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-draw",
        until=RunUntilTarget(kind="predicate", predicate=BreakpointPredicate(operation="draw")),
    )).body
    assert r["history"]["eviction"]["events"] > 0
    assert r["history"]["event_floor"] > 0 and r["history"]["events_retained"] == 10
    evicted = _seek(ctl, start, "seek-evicted", 0, r["revision"], r["cursor"])
    assert evicted.status == 409 and evicted.body["error"]["code"] == "evicted"
    assert evicted.body["error"]["details"]["reason"] == "event_evicted"

    # Stepping through a cycle forces checkpoint eviction; replay floor moves.
    cur = r
    for i, cid in enumerate(("st-d", "st-a", "st-s", "st-f")):
        cur = ctl.step(_control_req(StepRequest, start, cid, revision=cur["revision"], cursor=cur["cursor"])).body
    assert cur["history"]["eviction"]["checkpoints"] >= 1
    assert cur["history"]["eviction"]["replay_floor"] > 0
    evicted2 = _seek(ctl, start, "seek-replay-floor", 5, cur["revision"], cur["cursor"])
    assert evicted2.status == 409 and evicted2.body["error"]["code"] == "evicted"

    # Missing weights and incompatible knobs reject replay without mutating live.
    s2 = _new_session(m, tok, ids=(3, 7))
    ctl2 = ControlManager(s2, default_lease_seconds=30)
    start2 = _start(ctl2, s2, prompt="ab", prompt_mode="raw", generate=False, prefill="parallel")
    r2 = ctl2.run_until(_control_req(
        RunUntilRequest, start2, "run-to-q",
        until=RunUntilTarget(kind="operation", operation="q_proj", source_layer=0),
    )).body
    live_cache = _cache_snapshot(s2)
    live_ctx = [dict(t) for t in s2.ctx]
    saved = m.W.pop("model.layers.0.self_attn.q_proj.weight")
    try:
        missing = _seek(ctl2, start2, "seek-missing", 1, r2["revision"], r2["cursor"])
        assert missing.status == 409 and missing.body["error"]["code"] == "missing_weights"
        assert missing.body["error"]["details"]["missing"] == ["model.layers.0.self_attn.q_proj.weight"]
    finally:
        m.W["model.layers.0.self_attn.q_proj.weight"] = saved
    _assert_cache_equal(s2, live_cache)
    assert s2.ctx == live_ctx and s2.revision == r2["revision"]
    old_eps = m.knobs["rms_eps"]
    old_version = m.version
    m.knobs["rms_eps"] = old_eps / 2
    m.version += 1
    try:
        incompatible = _seek(ctl2, start2, "seek-knobs", 1, r2["revision"], r2["cursor"])
        assert incompatible.status == 409 and incompatible.body["error"]["code"] == "incompatible_revision"
        assert incompatible.body["error"]["details"]["reason"] == "knobs_changed"
    finally:
        m.knobs["rms_eps"] = old_eps
        m.version = old_version
    _assert_cache_equal(s2, live_cache)


def test_cancel_during_seek_leaves_live_unchanged_and_predicate_is_typed(tiny):
    m, tok = tiny
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=30)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, max_tokens=2, prefill="parallel")
    r = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-draw",
        until=RunUntilTarget(kind="predicate", predicate=BreakpointPredicate(operation="draw")),
    )).body
    cache_before = _cache_snapshot(s)
    ctx_before = [dict(t) for t in s.ctx]
    rev_before = s.revision

    orig_step = H.ReplayRun.step_once
    H.ReplayRun.step_once = lambda self: (time.sleep(0.005), orig_step(self))[1]
    box = {}

    def do_seek():
        box["res"] = _seek(ctl, start, "seek-cancel", 10, r["revision"], r["cursor"])

    th = threading.Thread(target=do_seek)
    th.start()
    time.sleep(0.04)
    cancel = ctl.cancel(_control_req(CancelRequest, start, "cancel-seek", revision=r["revision"], cursor=r["cursor"]))
    th.join(timeout=5)
    H.ReplayRun.step_once = orig_step
    assert cancel.status == 200 and cancel.body["state"] == "cancelled"
    assert box["res"].status == 200 and box["res"].body["state"] == "cancelled"
    _assert_cache_equal(s, cache_before)
    assert s.ctx == ctx_before and s.revision == rev_before

    # Typed predicate rejects expressions, extra fields and non-finite thresholds.
    with pytest.raises(ValidationError):
        BreakpointPredicate()
    with pytest.raises(ValidationError):
        BreakpointPredicate(operation="x", expression="__import__('os').system('true')")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        BreakpointPredicate(operation="x", threshold={"metric": "max", "op": "gt", "value": float("nan")})
    with pytest.raises(ValidationError):
        BreakpointPredicate(operation="x", threshold={"metric": "max", "op": "gt", "value": float("inf")})
    ok = BreakpointPredicate(operation="draw", nonfinite=False, rank={"op": "gte", "value": 1})
    assert ok.payload()["rank"]["value"] == 1

    # Defined tie semantics for stored top-k ranks: 0-based competition rank
    # (strictly greater logits; ties share a rank). Token 7 is at sorted index 2
    # but shares competition rank 1 with token 6; token 40 is outside top-3 and
    # therefore explicitly unavailable (vocab size is not a surrogate).
    tie_ev = {
        "operation": "logits",
        "metrics": {"top_ids": [5, 6, 7], "top_logits": [3.0, 2.0, 2.0], "vocab_size": 64},
    }
    assert H.predicate_matches({"operation": "logits", "rank": {"op": "eq", "value": 1, "token_id": 7}}, tie_ev)
    assert not H.predicate_matches({"operation": "logits", "rank": {"op": "eq", "value": 2, "token_id": 7}}, tie_ev)
    outside = H.evaluate_predicate({"operation": "logits", "rank": {"op": "gte", "value": 0, "token_id": 40}}, tie_ev)
    assert outside["matched"] is False
    assert outside["unavailable"][0]["reason"] == "recorded_event_outside_top_k"
    assert outside["unavailable"][0]["available"] is False
