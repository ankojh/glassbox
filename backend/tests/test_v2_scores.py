"""Focused checks for ticket 15: attention score → mask → softmax stages and isolated edits."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from lab import scores as S
from lab.control import (
    ControlManager,
    ScoresApplyRequest,
    ScoresPreviewRequest,
    StartRequest,
)
from lab.model import Model
from lab.session import Session
from test_v2_control import _TinyTok
from test_v2_qkv import _write_qkv_model


def _setup(tmp_path: Path, ids=(3, 7, 3, 5, 9)):
    root = _write_qkv_model(tmp_path / "scores", hkv=2, bias=True)
    m = Model(root)
    tok = _TinyTok()
    s = Session(m, tok)
    s.set_ids(list(ids))
    s.reset_cache()
    return root, m, tok, s, S.ScoresEngine(s, m, tok)


def _ws(s, m, tok, control_id="v1:scores", branch_key="v1:branch:0"):
    return S.ScoresWorkspaceIsolated(control_id=control_id, session=s, model=m, tok=tok, branch_key=branch_key)


def _apply(ws, edit, inspect, command_id):
    return ws.apply_edit({"edit": edit, "inspect": inspect}, command_id=command_id)


def _req(cls, start, op, params, command_id, rev=None, cur=None):
    return cls(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id=command_id, expected_revision=start["revision"] if rev is None else rev,
        cursor=start["cursor"] if cur is None else cur, op=op, params=params,
    )


def test_score_stages_logits_mask_policy_zero_row_force_and_non_normalized(tmp_path):
    root, m, tok, s, eng = _setup(tmp_path)
    # Baseline capture: all stages match authoritative boundaries; bias reported absent; stage list present.
    base = eng.inspect({"slot": 0, "head": 1, "token": 3, "key": 2})
    assert base["ok"] is True and base["validation"]["matches"] is True
    assert base["model_policy"]["score_bias"]["present"] is False
    assert base["model_policy"]["score_bias"]["value"] == 0.0
    assert [st["id"] for st in base["stages"]] == list(S.STAGE_ORDER)
    assert base["stages"][2]["values"] == pytest.approx(base["stages"][1]["values"])
    assert base["selection"]["head"] == 1 and base["selection"]["kv_head"] == 0
    assert base["model_policy"]["head_mapping"]["group_query_heads"] == [0, 1]
    # Selected cell dot terms sum to the captured dot product and scaled stage matches the logit.
    terms = base["cell"]["dot_terms"]
    assert len(terms["products"]) == m.dh
    assert sum(terms["products"]) == pytest.approx(base["cell"]["values"]["dot"], rel=1e-9, abs=1e-9)
    assert terms["bias_present"] is False
    assert base["cell"]["values"]["denominator"] == pytest.approx(base["row"]["denominator"])
    assert base["row"]["softmax_total"] == pytest.approx(1.0, abs=1e-6)
    assert base["row"]["post_hook_total_mass"] == pytest.approx(1.0, abs=1e-6)

    # Two-token row: logits [0, ln 3] show 0.25 and 0.75 exactly; mask key 2 -> key 1 becomes 1.0.
    root2, m2, tok2, s2, eng2 = _setup(tmp_path / "two", ids=(3, 7))
    ws = _ws(s2, m2, tok2)
    sel = {"slot": 0, "head": 1, "token": 1}
    out1 = _apply(ws, {"kind": "logit", "slot": 0, "head": 1, "token": 1, "key": 0, "mode": "set", "value": 0.0}, sel, "c1")
    assert out1["validation"]["matches"] is True
    out2 = _apply(ws, {"kind": "logit", "slot": 0, "head": 1, "token": 1, "key": 1, "mode": "set", "value": math.log(3.0)}, sel, "c2")
    assert out2["validation"]["matches"] is True
    soft = [c["softmax"] for c in out2["row"]["cells"]]
    assert soft[0] == pytest.approx(0.25, abs=1e-9) and soft[1] == pytest.approx(0.75, abs=1e-9)
    assert out2["stages"][8]["values"] == pytest.approx([0.25, 0.75], abs=1e-9)
    assert out2["row"]["denominator"] == pytest.approx(1.0 + 1.0 / 3.0, abs=1e-9)
    assert out2["row"]["entropy"]["bits"] == pytest.approx(-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75), abs=1e-6)
    assert out2["row"]["competing_keys"][0]["key"] == 1 and out2["row"]["competing_keys"][0]["rank"] == 1
    assert out2["cell"]["values"]["logit"] == pytest.approx(math.log(3.0), abs=1e-9)

    # Mask the second key: first becomes 1.0, masked key is explicit -inf (not missing data).
    out3 = _apply(ws, {"kind": "block", "slot": 0, "head": 1, "token": 1, "key": 1}, sel, "c3")
    assert out3["validation"]["matches"] is True
    cell1 = out3["row"]["cells"][1]
    assert cell1["masked"] is True and cell1["masked_value"] == "-inf" and cell1["softmax"] == 0.0
    assert cell1["status"] == "masked" and cell1["missing"] is False
    assert "user_block" in [r["code"] for r in cell1["mask_reasons"]]
    assert out3["row"]["cells"][0]["softmax"] == pytest.approx(1.0, abs=1e-9)
    assert out3["stages"][6]["values"][1] == "-inf" and out3["stages"][6]["masked"][1] is True
    assert out3["row"]["post_hook_total_mass"] == pytest.approx(1.0, abs=1e-9)

    # Masking all keys of a row exercises the zero-row policy: denominator 0, softmax 0 (never uniform/NaN).
    out4 = _apply(ws, {"kind": "block", "slot": 0, "head": 1, "token": 1, "key": 0}, sel, "c4")
    assert out4["validation"]["matches"] is True
    assert out4["row"]["zero_row"] is True and out4["row"]["denominator"] == 0.0
    assert out4["row"]["row_max"] is None
    assert out4["row"]["softmax_total"] == 0.0 and out4["row"]["post_hook_total_mass"] == 0.0
    assert out4["zero_row_policy"]["selected_row_zero"] is True
    assert out4["zero_row_policy"]["zero_denominator_rows"] == 1
    assert any("zero-row" in w.lower() or "no allowed keys" in w.lower() for w in out4["warnings"])
    # Force pattern on a zero row still sets explicit post-hook mass (pattern hook runs after softmax).
    ws.reset(command_id="r-zero")
    forced_zero = _apply(ws, {"kind": "block", "slot": 0, "head": 1, "token": 1, "key": 0}, sel, "fz1")
    forced_zero = _apply(ws, {"kind": "block", "slot": 0, "head": 1, "token": 1, "key": 1}, sel, "fz2")
    forced_zero = _apply(ws, {"kind": "force", "slot": 0, "head": 1, "token": 1, "key": 0}, sel, "fz3")
    assert forced_zero["validation"]["matches"] is True
    assert forced_zero["row"]["zero_row"] is True and forced_zero["row"]["softmax_total"] == 0.0
    assert forced_zero["row"]["post_hook_total_mass"] == pytest.approx(1.0, abs=1e-9)
    assert forced_zero["row"]["cells"][0]["post_hook_mass"] == pytest.approx(1.0)

    # Reject editing a logit that is already masked by the causal model mask.
    ws.reset(command_id="r-causal-reject")
    with pytest.raises(S.ScoresError) as ei:
        eng.preview_edit(
            {"edit": {"kind": "logit", "slot": 0, "head": 1, "token": 1, "key": 4, "mode": "set", "value": 1.0}, "inspect": sel},
            state=ws.state, workspace_summary=ws.summary(),
        )
    assert ei.value.details.get("reason") == "masked_cell"
    assert "causal_future" in ei.value.details.get("blocking_reasons", [])
    # Reject forcing a future key (matches attn_force backward-only policy).
    with pytest.raises(S.ScoresError) as ei2:
        eng.preview_edit(
            {"edit": {"kind": "force", "slot": 0, "head": 1, "token": 1, "key": 3}, "inspect": sel},
            state=ws.state, workspace_summary=ws.summary(),
        )
    assert ei2.value.details.get("reason") == "force_requires_backward_key"

    # Forced pattern on a finite row: one-hot post-hook mass, softmax stage untouched, capture matches.
    ws.reset(command_id="r-force")
    forced = _apply(ws, {"kind": "force", "slot": 0, "head": 1, "token": 1, "key": 0}, sel, "f1")
    assert forced["validation"]["matches"] is True
    assert forced["row"]["cells"][0]["post_hook_mass"] == pytest.approx(1.0)
    assert forced["row"]["cells"][1]["post_hook_mass"] == pytest.approx(0.0)
    assert forced["row"]["cells"][1]["softmax"] > 0.0  # pre-hook softmax preserved
    assert forced["row"]["forced_by"]["key"] == 0 and forced["row"]["forced_by"]["source"] == "workspace_rule"
    assert forced["row"]["mass_is_normalized"] is True

    # Explicit non-normalized post-hook pattern edit: mass total differs from 1 and is labelled.
    ws.reset(command_id="r-pattern")
    pat = _apply(ws, {"kind": "pattern", "slot": 0, "head": 1, "token": 1, "key": 1, "mode": "set", "value": 2.0}, sel, "p1")
    assert pat["validation"]["matches"] is True
    assert pat["row"]["mass_is_normalized"] is False
    assert pat["row"]["post_hook_total_mass"] > 2.0
    assert pat["row"]["cells"][1]["post_hook_mass"] == pytest.approx(2.0)
    assert pat["row"]["cells"][1]["softmax"] > 0.0 and pat["row"]["cells"][1]["softmax"] < 1.0
    assert any("non-normalized" in w.lower() for w in pat["warnings"])

    # Extreme logits: stable row max / shifted exp / denominator without NaN or overflow.
    ws.reset(command_id="r-extreme")
    ext1 = _apply(ws, {"kind": "logit", "slot": 0, "head": 1, "token": 1, "key": 0, "mode": "set", "value": -1000.0}, sel, "e1")
    ext2 = _apply(ws, {"kind": "logit", "slot": 0, "head": 1, "token": 1, "key": 1, "mode": "set", "value": 1000.0}, sel, "e2")
    assert ext2["validation"]["matches"] is True
    assert ext2["row"]["row_max"] == pytest.approx(1000.0, rel=1e-5)
    assert ext2["row"]["denominator"] == pytest.approx(1.0, abs=1e-9)
    assert ext2["row"]["cells"][0]["shifted_exp"] == 0.0
    assert ext2["row"]["cells"][1]["softmax"] == pytest.approx(1.0, abs=1e-9)
    assert ext2["row"]["cells"][0]["softmax"] == 0.0

    # Hidden past, self exception, and noncausal visibility policy on the 5-token context.
    uid0, uid3 = s.ctx[0]["uid"], s.ctx[3]["uid"]
    hidden_past = eng.inspect({"slot": 0, "head": 1, "token": 3, "key": 0}, state=S.ScoresState(visibility={uid0: False}))
    assert hidden_past["validation"]["matches"] is True
    assert hidden_past["cell"]["mask"]["allowed"] is False
    assert "key_hidden" in [r["code"] for r in hidden_past["cell"]["mask"]["reasons"]]
    assert hidden_past["cell"]["values"]["masked_value"] == "-inf"
    self_exc = eng.inspect({"slot": 0, "head": 1, "token": 3, "key": 3}, state=S.ScoresState(visibility={uid3: False}))
    assert self_exc["validation"]["matches"] is True
    assert self_exc["cell"]["mask"]["allowed"] is True
    assert self_exc["cell"]["mask"]["self_exception"] is True
    assert [r["code"] for r in self_exc["cell"]["mask"]["reasons"]] == ["self_exception"]
    assert self_exc["row"]["cells"][3]["softmax"] > 0.0
    # Same hidden token is masked for other query rows (not self).
    other_row = eng.inspect({"slot": 0, "head": 1, "token": 4, "key": 3}, state=S.ScoresState(visibility={uid3: False}))
    assert other_row["cell"]["mask"]["allowed"] is False
    assert "key_hidden" in [r["code"] for r in other_row["cell"]["mask"]["reasons"]]
    assert other_row["validation"]["matches"] is True
    # Noncausal keeps future keys visible; causal masks them.
    causal_future = eng.inspect({"slot": 0, "head": 1, "token": 0, "key": 3})
    assert causal_future["cell"]["mask"]["allowed"] is False
    assert "causal_future" in [r["code"] for r in causal_future["cell"]["mask"]["reasons"]]
    noncausal = eng.inspect({"slot": 0, "head": 1, "token": 0, "key": 3}, state=S.ScoresState(causal=False))
    assert noncausal["validation"]["matches"] is True
    assert noncausal["model_policy"]["causal"] is False
    assert noncausal["cell"]["mask"]["allowed"] is True
    assert noncausal["cell"]["values"]["softmax"] > 0.0
    assert noncausal["row"]["cells"][3]["softmax"] > 0.0


def test_scores_workspace_isolation_control_preview_apply_and_v1_commands(tmp_path):
    root, m, tok, s, eng = _setup(tmp_path)
    ws = _ws(s, m, tok)
    sel = {"slot": 0, "head": 1, "token": 3, "key": 2}
    rev_before = s.revision
    compute_before = s.compute_revision
    knobs_before = dict(m.knobs)
    meta_before = [dict(x) for x in s.cache.meta]
    ivs_before = copy.deepcopy(s.interventions)
    # Preview edit is read-only: parent revisions, knobs, cache and interventions never move.
    pv, _plan = eng.preview_edit(
        {"edit": {"kind": "logit", "slot": 0, "head": 1, "token": 3, "key": 2, "mode": "set", "value": 1.25}, "inspect": sel},
        state=ws.state, workspace_summary=ws.summary(),
    )
    assert pv["parent_untouched"] is True and pv["read_only_preview"] is True
    assert pv["diff"]["logit"]["after"] == pytest.approx(1.25)
    assert pv["diff"]["validation_matches_after"] is True
    assert pv["workspace_revision"] == 0
    # Apply logit edit, then block edit; undo/reset restore the isolated state only.
    ap = _apply(ws, {"kind": "logit", "slot": 0, "head": 1, "token": 3, "key": 2, "mode": "set", "value": 1.25}, sel, "cmd-1")
    assert ap["workspace_revision"] == 1 and ap["committed"]["scope"] == "isolated_virtual"
    assert ap["validation"]["matches"] is True
    assert ap["cell"]["values"]["logit"] == pytest.approx(1.25)
    assert s.revision == rev_before and s.compute_revision == compute_before
    assert m.knobs == knobs_before and [dict(x) for x in s.cache.meta] == meta_before and s.interventions == ivs_before
    ap2 = _apply(ws, {"kind": "block", "slot": 0, "head": 1, "token": 3, "key": 2}, sel, "cmd-2")
    assert ap2["workspace_revision"] == 2 and ap2["cell"]["mask"]["allowed"] is False
    und = ws.undo(command_id="cmd-3")
    assert und["workspace"]["revision"] == 3 and und["workspace"]["virtual_edits"]["block_rules"] == []
    assert und["workspace"]["virtual_edits"]["score_edits"][0]["value"] == pytest.approx(1.25)
    rst = ws.reset(command_id="cmd-4")
    assert rst["workspace"]["active"] is False and rst["workspace"]["virtual_edits"]["rule_count"] == 0
    assert s.revision == rev_before and m.knobs == knobs_before and [dict(x) for x in s.cache.meta] == meta_before

    # v1 manager commands are idempotent and isolated from live v1 state.
    mgr = S.ScoresManager(s, m, tok)
    body = {"command_id": "mgr-1", "op": "edit", "params": {
        "edit": {"kind": "temperature", "slot": 0, "head": 1, "token": 3, "value": 2.0}, "inspect": sel,
    }}
    m1 = mgr.command(body)
    m2 = mgr.command(body)
    assert m1["command"]["replayed"] is False and m2["command"]["replayed"] is True
    assert m2["workspace_revision"] == m1["workspace_revision"] == 1
    assert m1["row"]["temperature_effective"] == pytest.approx(2.0)
    assert m1["validation"]["matches"] is True
    assert s.revision == rev_before and m.knobs == knobs_before and s.interventions == ivs_before
    m3 = mgr.command({"command_id": "mgr-2", "op": "undo", "params": {}})
    m4 = mgr.command({"command_id": "mgr-3", "op": "reset", "params": {}})
    assert m3["reverted"]["kind"] == "temperature" and m4["workspace"]["active"] is False

    # Control workspace: preview / apply / undo / reset never mutate the live control session.
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(command_id="st-scores", expected_revision=s.revision, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")).body
    sess_rev = s.revision
    base = ctl.scores_preview(_req(ScoresPreviewRequest, start, "inspect", sel, "i1"))
    assert base.status == 200 and base.body["ok"] and base.body["validation"]["matches"] is True
    assert base.body["workspace"]["active"] is False
    rev, cur = base.body["revision"], base.body["cursor"]
    edit = {"kind": "logit", "slot": 0, "head": 1, "token": 3, "key": 2, "mode": "set", "value": 2.0}
    pv2 = ctl.scores_preview(_req(ScoresPreviewRequest, start, "preview_edit", {"edit": edit, "inspect": sel}, "p1", rev, cur))
    assert pv2.status == 200 and pv2.body["ok"] and pv2.body["parent_untouched"] is True
    assert pv2.body["diff"]["logit"]["after"] == pytest.approx(2.0)
    apc = ctl.scores_apply(_req(ScoresApplyRequest, start, "edit", {"edit": edit, "inspect": sel}, "a1", rev, cur))
    assert apc.status == 200 and apc.body["ok"] and apc.body["scores_result"]["isolated"] is True
    assert apc.body["scores"]["revision"] == 1 and apc.body["scores"]["entries"][0]["edit"]["kind"] == "logit"
    assert s.revision == sess_rev and len(s.interventions) == 0 and m.knobs == knobs_before
    rev2, cur2 = apc.body["revision"], apc.body["cursor"]
    ins = ctl.scores_preview(_req(ScoresPreviewRequest, start, "inspect", sel, "i2", rev2, cur2))
    assert ins.status == 200 and ins.body["ok"]
    assert ins.body["cell"]["values"]["logit"] == pytest.approx(2.0, abs=1e-6)
    assert ins.body["validation"]["matches"] is True
    un = ctl.scores_apply(_req(ScoresApplyRequest, start, "undo", {}, "u1", rev2, cur2))
    assert un.status == 200 and un.body["scores_result"]["reverted"]["kind"] == "logit"
    replay = ctl.scores_apply(_req(ScoresApplyRequest, start, "undo", {}, "u1", rev2, cur2))
    assert replay.status == 200 and replay.body["command"]["replayed"] is True
    rs = ctl.scores_apply(_req(ScoresApplyRequest, start, "reset", {}, "r1", replay.body["revision"], replay.body["cursor"]))
    assert rs.status == 200 and rs.body["scores"]["active"] is False and s.revision == sess_rev
