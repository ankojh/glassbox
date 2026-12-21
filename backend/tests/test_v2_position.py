"""Focused checks for ticket 14: exact rotary pairs, shift invariance, cache invalidation."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from lab import position as P
from lab.model import Model
from lab.session import Session
from test_v2_control import _TinyTok
from test_v2_qkv import _write_qkv_model


def _setup(tmp_path: Path, ids=(3, 7, 3, 5, 9)):
    root = _write_qkv_model(tmp_path / "position", hkv=2, bias=True)
    m = Model(root)
    tok = _TinyTok()
    s = Session(m, tok)
    s.set_ids(list(ids))
    s.reset_cache()
    return root, m, tok, s, P.PositionEngine(s, m, tok)


def test_zero_angle_identity_hand_rotation_norm_and_shift_invariance(tmp_path):
    root, m, tok, s, eng = _setup(tmp_path)
    policy = eng.policy()
    assert policy["pairing_verified"] is True
    assert policy["convention"] == "rotate_half_split_halves"
    assert policy["non_interleaved"] is True
    assert policy["pairs"][0]["dims"] == [0, m.dh // 2]
    assert policy["rotary_dim"] == m.dh and policy["partial_rotary"] is False
    assert policy["unsupported_policies"] == []

    # Zero angle (token 0, position 0) is the identity rotation with preserved norm.
    zero = eng.inspect({"projection": "q_proj", "slot": 0, "token": 0, "head": 1, "frequency_index": 0})
    assert zero["frequency"]["angle_rad"] == 0.0
    assert zero["frequency"]["cos"] == pytest.approx(1.0)
    assert zero["frequency"]["sin"] == pytest.approx(0.0)
    assert zero["rotation"]["is_identity"] is True
    assert zero["rotation"]["zero_angle"] is True
    assert zero["rotation"]["matches_actual"] is True
    assert zero["rotation"]["norm_preserved"] is True
    assert zero["frequency"]["captured"]["matches_derived_cos"] is True

    # Nontrivial hand rotation on a fractional override position + custom base/scale.
    state = P.PositionState(
        positions={s.ctx[2]["uid"]: 2.75},
        rope_theta=50000.0,
        rope_scale=1.7,
        use_rope=True,
    )
    hand = eng.inspect({"projection": "q_proj", "slot": 0, "token": 2, "head": 1, "frequency_index": 1, "dot_token": 1}, state=state)
    d0, d1 = hand["selection"]["dims"]
    assert (d0, d1) == (1, 1 + m.dh // 2)
    freq = hand["frequency"]
    inv = 1.0 / (50000.0 ** (2.0 * 1 / m.dh))
    angle = (2.75 / 1.7) * inv
    assert freq["inv_freq"] == pytest.approx(inv, rel=1e-12)
    assert freq["angle_rad"] == pytest.approx(angle, rel=1e-12, abs=1e-12)
    assert freq["cos"] == pytest.approx(math.cos(angle), abs=1e-12)
    assert freq["sin"] == pytest.approx(math.sin(angle), abs=1e-12)
    pre = hand["rotation"]["pre_pair"]
    post = hand["rotation"]["actual_post_pair"]
    # Independent hand rotation of the captured pre pair: [x0 cos - x1 sin, x1 cos + x0 sin].
    hand_expected = [pre[0] * math.cos(angle) - pre[1] * math.sin(angle), pre[1] * math.cos(angle) + pre[0] * math.sin(angle)]
    assert post[0] == pytest.approx(hand_expected[0], abs=2e-5)
    assert post[1] == pytest.approx(hand_expected[1], abs=2e-5)
    assert hand["rotation"]["matches_actual"] is True
    assert hand["rotation"]["norm_preserved"] is True
    assert hand["rotation"]["is_identity"] is False
    # Key pair mapping uses the shared KV head and preserves norm too.
    key = eng.inspect({"projection": "k_proj", "slot": 0, "token": 3, "head": 2, "frequency_index": 1}, state=state)
    assert key["selection"]["kv_head"] == 1
    assert key["rotation"]["matches_actual"] is True and key["rotation"]["norm_preserved"] is True

    # Disabled RoPE is exactly the identity transform and matches the pre-rotation pair.
    off_state = P.PositionState(use_rope=False)
    off = eng.inspect({"projection": "q_proj", "slot": 0, "token": 2, "head": 1, "frequency_index": 1}, state=off_state)
    assert off["rotation"]["enabled"] is False
    assert off["rotation"]["angle_rad"] == 0.0 and off["frequency"]["cos"] == 1.0 and off["frequency"]["sin"] == 0.0
    assert off["rotation"]["is_identity"] is True and off["rotation"]["matches_actual"] is True
    assert off["rotation"]["pre_pair"] == pytest.approx(off["rotation"]["actual_post_pair"], abs=2e-5)

    # Common shift invariance vs relative displacement on ordinary RoPE.
    comp = eng.inspect({"projection": "q_proj", "slot": 0, "token": 3, "head": 2, "frequency_index": 1, "dot_token": 1, "compare": True})
    sh = comp["shift_comparison"]
    assert sh["checks"]["shared_offset_invariant"] is True
    assert sh["common_shift"]["angles_changed"] is True
    assert sh["common_shift"]["relative_angle_preserved"] is True
    assert sh["checks"]["relative_displacement_changes_dot"] is True
    assert sh["checks"]["norms_preserved"] is True

    # Unsupported configured policy is reported, never silently applied.
    cfg_path = root / "config.json"
    import json
    cfg = json.loads(cfg_path.read_text())
    cfg["rope_scaling"] = {"type": "linear", "factor": 2.0}
    cfg_path.write_text(json.dumps(cfg))
    m2 = Model(root)
    pol2 = P.probe_rope_policy(m2)
    assert pol2["pairing_verified"] is True
    assert any(u["code"] == "unsupported_rope_scaling" for u in pol2["unsupported_policies"])


def test_cache_regeneration_stale_key_prevention_and_workspace_isolation(tmp_path):
    root, m, tok, s, eng = _setup(tmp_path)
    s.process_pending()  # authoritative cache for all five tokens
    baseline = eng.inspect({"projection": "k_proj", "slot": 0, "token": 4, "head": 1, "frequency_index": 1, "dot_token": 2})
    assert baseline["cache_regeneration"]["requires_regeneration"] is False
    src = baseline["dot_contribution"]["key_cache_source"]
    assert src["kind"] == "cache" and src["cached"] is True and src["matches_recomputed"] is True
    assert baseline["stale_key_prevention"]["live_cache_used_for_candidate_values"] is False

    # Changing base invalidates every cached key entry; changing one token's position affects only that key.
    theta_state = P.PositionState(rope_theta=25000.0)
    theta_body = eng.inspect({"projection": "k_proj", "slot": 0, "token": 4, "head": 1, "frequency_index": 1}, state=theta_state)
    cr = theta_body["cache_regeneration"]
    assert cr["requires_regeneration"] is True and cr["config_changed"] is True
    assert cr["regenerate_count"] == cr["valid_cache_entries"] == 5
    assert all("rope_theta_changed" in e["reasons"] for e in cr["to_regenerate"])

    uid2 = s.ctx[2]["uid"]
    pos_state = P.PositionState(positions={uid2: 10.0})
    pos_body = eng.inspect({"projection": "k_proj", "slot": 0, "token": 2, "head": 0, "frequency_index": 0}, state=pos_state)
    pcr = pos_body["cache_regeneration"]
    assert pcr["regenerate_count"] == 1
    assert [e["token_index"] for e in pcr["to_regenerate"]] == [2]
    assert "position_changed" in pcr["to_regenerate"][0]["reasons"]

    # Preview a position edit on token 2: only its cached key needs regeneration; live state untouched.
    ws = P.PositionWorkspaceIsolated(control_id="c14", session=s, model=m, tok=tok, branch_key="v1:branch:1")
    preview, _plan = eng.preview_edit(
        {"edit": {"kind": "position", "token": 2, "value": 10.0},
         "inspect": {"projection": "k_proj", "slot": 0, "token": 2, "head": 0, "frequency_index": 0}},
        state=ws.state, workspace_summary=ws.summary(),
    )
    assert preview["edit"]["kind"] == "position"
    assert preview["diff"]["position"]["after"] == 10.0
    assert preview["cache_regeneration"]["regenerate_count"] == 1
    assert preview["rotation"]["norm_preserved"] is True and preview["rotation"]["matches_actual"] is True
    assert s.revision == baseline["bind"]["session_revision"]
    assert m.knobs["rope_theta"] == 10000.0 and m.knobs["use_rope"] is True and s.pos_offset == 0
    assert len(s.cache.meta) == 5

    # A stale live cached key is never mixed into candidate values: candidate recomputes fresh.
    s.set_policy("keep")
    s.context_op({"op": "set_pos", "indices": [4], "pos": 20.0})
    stale = eng.inspect({"projection": "k_proj", "slot": 0, "token": 4, "head": 1, "frequency_index": 1, "dot_token": 2})
    stale_src = stale["dot_contribution"]["key_cache_source"]
    assert stale_src["kind"] == "cache_stale" and stale_src["stale"] is True
    assert stale_src["matches_recomputed"] is False
    assert stale["cache_regeneration"]["selected_key"]["requires_regeneration"] is True
    assert stale["stale_key_prevention"]["live_cache_used_for_candidate_values"] is False
    assert stale["rotation"]["matches_actual"] is True and stale["rotation"]["norm_preserved"] is True
    assert any("stale" in w.lower() for w in stale["warnings"])

    # Workspace apply/undo/reset stay isolated: live session/model/cache revisions and knobs are preserved.
    rev_before = s.revision
    knobs_before = dict(m.knobs)
    cache_meta_before = [dict(x) for x in s.cache.meta]
    applied = ws.apply_edit({"edit": {"kind": "rope_scale", "value": 2.5}}, command_id="cmd-1")
    assert applied["workspace_revision"] == 1 and applied["workspace"]["virtual_edits"]["rope_scale"] == 2.5
    assert s.revision == rev_before and m.knobs == knobs_before and s.cache.meta == cache_meta_before
    undone = ws.undo(command_id="cmd-2")
    assert undone["workspace"]["virtual_edits"]["rope_scale"] is None
    reset = ws.reset(command_id="cmd-3")
    assert reset["changed"] is False and reset["workspace"]["entries"] == []
    out_a = ws.apply_edit({"edit": {"kind": "use_rope", "value": False}}, command_id="cmd-4")
    assert out_a["workspace_revision"] == 3
    assert out_a["rotation"]["is_identity"] is True
    # v1 manager isolated workspace + idempotent command replay.
    mgr = P.PositionManager(s, m, tok)
    body = {"command_id": "mgr-cmd-1", "op": "edit", "params": {"edit": {"kind": "use_rope", "value": False}}}
    m1 = mgr.command(body)
    m2 = mgr.command(body)
    assert m1["command"]["replayed"] is False and m2["command"]["replayed"] is True
    assert m2["workspace_revision"] == m1["workspace_revision"] == 1
    assert s.revision == rev_before and m.knobs == knobs_before and s.cache.meta == cache_meta_before
