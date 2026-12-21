"""Focused checks for ticket 12: norm/residual reconstruction and isolated branch edits."""
from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import norms as N
from lab.control import (
    ControlManager,
    HistoryRequest,
    NormApplyRequest,
    NormPreviewRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
)
from lab.model import Model
from lab.session import Session
from test_v2_control import _TinyTok, _control_req, _new_session, _write_tiny_dir


def _req(cls, start, op, params, command_id, rev=None, cur=None):
    return cls(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id=command_id, expected_revision=start["revision"] if rev is None else rev,
        cursor=start["cursor"] if cur is None else cur, op=op, params=params,
    )


def _write_layernorm_dir(root: Path) -> Model:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261220)
    d, h, hkv, dh, ff, layers, vocab = 16, 4, 2, 4, 24, 2, 41
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": False, "hidden_act": "silu", "norm_type": "layernorm",
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.randn(d), "model.norm.bias": torch.randn(d),
        "lm_head.weight": torch.randn(vocab, d),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.randn(d)
        sd[p + "input_layernorm.bias"] = torch.randn(d)
        sd[p + "post_attention_layernorm.weight"] = torch.randn(d)
        sd[p + "post_attention_layernorm.bias"] = torch.randn(d)
        for name, shape in (
            ("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (hkv * dh, d)),
            ("self_attn.v_proj", (hkv * dh, d)), ("self_attn.o_proj", (d, d)),
            ("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)), ("mlp.down_proj", (d, ff)),
        ):
            sd[p + name + ".weight"] = torch.randn(*shape) / d**0.5
    save_file(sd, str(root / "model.safetensors"))
    return Model(root)


def test_scalar_reconstruction_zero_large_mixed_sign_disabled_and_repeated_slots(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3, 5, 9, 2, 4))
    eng = N.NormEngine(s, m, tok)

    # Selected scalar [3, 4] with explicit epsilon matches the real forward output.
    b = eng.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4, "epsilon": 1e-5})
    assert b["ok"] and b["architecture"]["kind"] == "rmsnorm"
    assert b["architecture"]["layer_norm_supported"] is False
    ar = b["selected_path"]["arithmetic"]
    assert ar["coordinate"] == [3, 4] and ar["coordinate_notation"] == "[3,4]"
    assert ar["reduction_count"] == m.d and ar["epsilon_source"] == "request_explicit"
    assert ar["match_actual"] is True and ar["delta_reconstruction_actual"] == 0.0
    assert ar["normalized"] == ar["actual_normalized"]
    assert "mean" not in ar and "bias" not in ar
    assert ar["layer_norm_extension"]["available"] is False
    # Independent float64 check of the selected scalar arithmetic.
    x, gain = ar["x"], ar["gain"]
    assert math.isclose(ar["square"], x * x, rel_tol=1e-6, abs_tol=1e-12)
    reconstructed = x * (1.0 / math.sqrt(ar["mean_square"] + ar["epsilon"])) * gain
    assert abs(reconstructed - ar["normalized"]) <= 1e-5 * max(1.0, abs(ar["normalized"]))
    deriv = b["selected_path"]["derivation"]
    assert deriv["kind"] == "derivation"
    assert deriv["labels"]["labelled"] == "derivation"
    assert any(s["label"] == "inverse root" for s in deriv["steps"])
    assert "sequential_minus_float64" in deriv["accumulation"]["differences"]
    assert deriv["accumulation"]["chunks"]
    # Residual terms, signed sum, angle and norm change.
    mid = eng.inspect({"slot": 0, "path": "mid", "token": 3, "coord": 4})
    terms = mid["selected_path"]["residual_terms"]
    assert terms["additive"] and terms["residual"]["name"] == "resid_pre" and terms["branch"]["name"] == "attn_out"
    assert terms["angle"]["defined"] and 0 <= terms["angle"]["angle_deg"] <= 180
    assert terms["norm_change"]["ratio_defined"] and terms["signed_sum"]["derived_minus_actual"]["max_abs_delta"] < 1e-6
    assert mid["selected_path"]["next_projection"]["primary"]["operation"] == "gate_proj"
    # pre/mid/post/final paths all exposed; post consumer is next pre norm; final consumer is final norm.
    assert mid["paths"]["pre"]["available"] and mid["paths"]["mid"]["available"]
    assert mid["paths"]["post"]["available"] and mid["paths"]["final"]["available"]
    assert mid["paths"]["post"]["norm_op"] == "input_norm"
    assert len(mid["slot_ratios"]) == 2 and mid["chart"]["series"]

    # Invalid epsilon is rejected explicitly.
    for bad, reason in ((0, "invalid_epsilon"), (-1, "invalid_epsilon"), ("nan", "nonfinite_value"), ("inf", "nonfinite_value")):
        with pytest.raises(N.NormError) as ei:
            eng.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4, "epsilon": bad})
        assert ei.value.details.get("reason") == reason

    # Zero input: epsilon keeps inverse root finite and normalized output exactly zero.
    with torch.no_grad():
        m.W["model.embed_tokens.weight"][3].zero_()
        orig_row = m.original["model.embed_tokens.weight"][3].clone()
    s.weights_changed(); s.reset_cache(); s.commit(list(s.ctx))
    zb = eng.inspect({"slot": 0, "path": "pre", "token": 0, "coord": 4})
    za = zb["selected_path"]["arithmetic"]
    assert za["x"] == 0.0 and za["sum_squares"] == 0.0
    assert math.isclose(za["inverse_root"], 1.0 / math.sqrt(za["epsilon"]), rel_tol=1e-6)
    assert za["normalized"] == 0.0 and za["actual_normalized"] == 0.0 and za["match_actual"] is True
    # Zero residual/branch guards undefined angle.
    zmid = eng.inspect({"slot": 0, "path": "mid", "token": 0, "coord": 4})
    assert zmid["selected_path"]["residual_terms"]["angle"]["defined"] is False
    assert zmid["selected_path"]["residual_terms"]["angle"]["reason"] == "zero_norm"
    assert any("angle undefined" in w for w in zmid["warnings"])

    # Large magnitude input follows actual float32 overflow behavior (sum of squares inf -> inv root 0 -> output 0).
    with torch.no_grad():
        m.W["model.embed_tokens.weight"][3].fill_(1e20)
    s.weights_changed(); s.reset_cache(); s.commit(list(s.ctx))
    lb = eng.inspect({"slot": 0, "path": "pre", "token": 0, "coord": 4})
    la = lb["selected_path"]["arithmetic"]
    assert la["square"] in ("inf", float("inf")) or la["sum_squares"] == "inf"
    assert la["inverse_root"] == 0.0 and la["normalized"] == 0.0 and la["actual_normalized"] == 0.0
    assert la["match_actual"] is True
    assert any("overflow" in w for w in lb["warnings"])
    with torch.no_grad():
        m.W["model.embed_tokens.weight"][3].copy_(orig_row)
    s.weights_changed(); s.reset_cache(); s.commit(list(s.ctx))

    # Mixed-sign vector reconstruction matches actual forward at every sampled coordinate.
    mb = eng.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 7})
    assert all(row["delta"] == 0.0 for row in mb["selected_path"]["per_coordinate"])

    # Disabled norm bypasses arithmetic; reconstruction equals the captured identity output.
    m.knobs["layer_norms"] = False
    s.weights_changed(); s.reset_cache(); s.commit(list(s.ctx))
    db = eng.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4})
    da = db["selected_path"]["arithmetic"]
    assert da["applied"] is False and da["norm_disabled"] is True
    assert da["normalized"] == da["actual_normalized"] == da["x"] and da["match_actual"] is True
    assert any("disabled" in w for w in db["warnings"])
    m.knobs["layer_norms"] = True

    # Repeated layer slots stay distinct by slot/occurrence and edits target only the selected slot.
    m.knobs["layer_order"] = [0, 0]
    s.weights_changed(); s.reset_cache(); s.commit(list(s.ctx))
    rb = eng.inspect({"slot": 1, "path": "pre", "token": 3, "coord": 4})
    assert rb["selection"]["slot"] == 1 and rb["selection"]["layer"] == 0 and rb["selection"]["occurrence"] == 1
    assert len(rb["slot_ratios"]) == 2 and rb["slot_ratios"][1]["occurrence"] == 1
    ws = N.NormWorkspaceIsolated(control_id="ctl-repeat", session=s, model=m, tok=tok, branch_key="k")
    base0 = ws.inspect({"slot": 0, "path": "mid", "token": 3, "coord": 4})
    base1 = ws.inspect({"slot": 1, "path": "mid", "token": 3, "coord": 4})
    ap = ws.apply_edit({"edit": {"kind": "bypass", "branch": "attn", "slot": 1},
                        "inspect": {"slot": 1, "path": "mid", "token": 3, "coord": 4}}, command_id="bypass-slot-1")
    assert ap["committed"]["virtual_override"] is True and ap["parent_untouched"] is True
    after1 = ws.inspect({"slot": 1, "path": "mid", "token": 3, "coord": 4})
    after0 = ws.inspect({"slot": 0, "path": "mid", "token": 3, "coord": 4})
    assert after1["selected_path"]["residual_terms"]["branch"]["summary"]["l2_norm"] == 0.0
    assert after1["selected_path"]["residual_terms"]["angle"]["defined"] is False
    assert after0["selected_path"]["residual_terms"]["branch"]["summary"]["l2_norm"] == base0["selected_path"]["residual_terms"]["branch"]["summary"]["l2_norm"]
    assert base1["selected_path"]["residual_terms"]["branch"]["summary"]["l2_norm"] > 0.0


def test_control_norm_edits_isolated_and_v1_reversible(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3, 5, 9, 2, 4))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="st", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    assert start["ok"]
    rev0, cur0, sess_rev0 = start["revision"], start["cursor"], s.revision
    w_before = m.W["model.layers.0.input_layernorm.weight"].clone()
    knob_before = float(m.knobs["rms_eps"])

    r = ctl.norm_preview(_req(NormPreviewRequest, start, "inspect",
                              {"slot": 0, "path": "pre", "token": 3, "coord": 4}, "i1"))
    assert r.status == 200 and r.body["ok"] and r.body["read_only_preview"] is True
    rev, cur = r.body["revision"], r.body["cursor"]
    base_norm = r.body["selected_path"]["arithmetic"]["normalized"]

    edits = [
        ("gain", {"kind": "gain", "path": "pre", "slot": 0, "hidden": 4, "factor": 2.0}, "pre", 2.0, None),
        ("eps", {"kind": "epsilon", "path": "pre", "slot": 0, "value": 0.01}, "pre", None, 0.01),
        ("branch", {"kind": "branch_multiplier", "branch": "attn", "slot": 0, "factor": 0.5}, "mid", None, None),
        ("bypass", {"kind": "bypass", "branch": "attn", "slot": 0}, "mid", None, None),
    ]
    for i, (tag, spec, path, gain_mult, eps_val) in enumerate(edits):
        sel = {"slot": 0, "path": path, "token": 3, "coord": 4}
        pv = ctl.norm_preview(_req(NormPreviewRequest, start, "preview_edit", {"edit": spec, "inspect": sel}, f"p{i}", rev, cur)).body
        assert pv["ok"] and pv["parent_untouched"] is True and pv["read_only_preview"] is True
        assert float(m.W["model.layers.0.input_layernorm.weight"][4]) == pytest.approx(w_before[4].item())
        ap = ctl.norm_apply(_req(NormApplyRequest, start, "edit", {"edit": spec, "inspect": sel}, f"a{i}", rev, cur))
        assert ap.status == 200 and ap.body["ok"] and ap.body["norm_result"]["isolated"] is True
        assert ap.body["norm"]["revision"] == i + 1
        assert s.revision == sess_rev0 and m.version >= 0
        assert torch.equal(m.W["model.layers.0.input_layernorm.weight"], w_before)
        assert float(m.knobs["rms_eps"]) == pytest.approx(knob_before)
        assert m.norm_eps_overrides == {}
        assert s.interventions == []
        rev, cur = ap.body["revision"], ap.body["cursor"]

    # Isolated workspace state now affects only derived inspect values.
    ins = ctl.norm_preview(_req(NormPreviewRequest, start, "inspect", {"slot": 0, "path": "pre", "token": 3, "coord": 4}, "i2", rev, cur)).body
    assert ins["ok"] and ins["workspace"]["revision"] == 4
    assert ins["selected_path"]["arithmetic"]["normalized"] != base_norm
    assert ins["selected_path"]["epsilon"]["effective"] == pytest.approx(0.01)
    assert ins["selected_path"]["arithmetic"]["gain"] == pytest.approx(float(w_before[4]) * 2.0, rel=1e-6)
    mid = ctl.norm_preview(_req(NormPreviewRequest, start, "inspect", {"slot": 0, "path": "mid", "token": 3, "coord": 4}, "i3", rev, cur)).body
    assert mid["selected_path"]["residual_terms"]["branch"]["summary"]["l2_norm"] == 0.0

    # Undo/reset restore isolated workspace state; replay/retry is idempotent; parent never mutates.
    un = ctl.norm_apply(_req(NormApplyRequest, start, "undo", {}, "u1", rev, cur))
    assert un.status == 200 and un.body["norm_result"]["reverted"]["kind"] == "bypass"
    retry = ctl.norm_apply(_req(NormApplyRequest, start, "undo", {}, "u1", rev, cur))
    assert retry.status == 200 and retry.body["command"]["replayed"] is True
    rs = ctl.norm_apply(_req(NormApplyRequest, start, "reset", {}, "r1", retry.body["revision"], retry.body["cursor"]))
    assert rs.status == 200 and rs.body["norm"]["active"] is False and rs.body["norm_result"]["changed"] is True
    assert torch.equal(m.W["model.layers.0.input_layernorm.weight"], w_before)
    assert s.revision == sess_rev0 and s.interventions == []

    # v1 live workspace: real reversible mutations + undo/reset.
    nm = N.NormManager(s, m, tok)
    assert nm.state()["workspace"]["mode"] == "v1_branch_live"
    unsup = nm.inspect({"slot": 0, "path": "post", "token": 3, "coord": 4})
    assert unsup["selected_path"]["arithmetic"]["match_actual"] is True
    cmd = nm.command({
        "command_id": "v1-gain", "op": "edit",
        "params": {"edit": {"kind": "gain", "path": "pre", "slot": 0, "hidden": 4, "factor": 2.0},
                   "inspect": {"slot": 0, "path": "pre", "token": 3, "coord": 4}},
    })
    assert cmd["ok"] and m.W["model.layers.0.input_layernorm.weight"][4] == pytest.approx(w_before[4].item() * 2.0, rel=1e-6)
    assert nm.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4})["selected_path"]["arithmetic"]["match_actual"] is True
    cmd2 = nm.command({
        "command_id": "v1-branch", "op": "edit",
        "params": {"edit": {"kind": "branch_multiplier", "branch": "mlp", "slot": 0, "factor": 0.25},
                   "inspect": {"slot": 0, "path": "post", "token": 3, "coord": 4}},
    })
    assert cmd2["ok"] and len(s.interventions) == 1 and s.interventions[0]["type"] == "branch"
    assert nm.inspect({"slot": 0, "path": "post", "token": 3, "coord": 4})["selected_path"]["arithmetic"]["match_actual"] is True
    undo = nm.command({"command_id": "v1-undo", "op": "undo", "params": {}})
    assert undo["ok"] and len(s.interventions) == 0
    reset = nm.command({"command_id": "v1-reset", "op": "reset", "params": {}})
    assert reset["ok"] and torch.equal(m.W["model.layers.0.input_layernorm.weight"], w_before)
    # Replaying the earlier command id returns stored result without re-applying.
    replay = nm.command({
        "command_id": "v1-gain", "op": "edit",
        "params": {"edit": {"kind": "gain", "path": "pre", "slot": 0, "hidden": 4, "factor": 2.0},
                   "inspect": {"slot": 0, "path": "pre", "token": 3, "coord": 4}},
    })
    assert replay["command"]["replayed"] is True and torch.equal(m.W["model.layers.0.input_layernorm.weight"], w_before)


def test_layernorm_mean_and_bias_only_for_supported_models(tmp_path):
    m = _write_layernorm_dir(tmp_path / "ln")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3, 5, 9, 2, 4))
    eng = N.NormEngine(s, m, tok)
    b = eng.inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4, "epsilon": 1e-5})
    assert b["architecture"]["kind"] == "layernorm" and b["architecture"]["bias"] is True
    ar = b["selected_path"]["arithmetic"]
    assert ar["match_actual"] is True and ar["delta_reconstruction_actual"] == 0.0
    assert "mean" in ar and "centered_x" in ar and "bias" in ar and ar["bias_available"] is True
    labels = [s["label"] for s in b["selected_path"]["derivation"]["steps"]]
    assert "mean subtraction" in labels and "add LayerNorm bias" in labels
    # mean-subtraction + bias are arithmetically required to match actual LayerNorm output.
    x, mean, gain, bias = ar["x"], ar["mean"], ar["gain"], ar["bias"]
    centered = x - mean
    inv = 1.0 / math.sqrt(ar["mean_square"] + ar["epsilon"])
    assert abs((centered * inv * gain + bias) - ar["actual_normalized"]) <= 1e-5

    rms = _write_tiny_dir(tmp_path / "rms")
    rs = _new_session(rms, _TinyTok(), ids=(3, 7, 3, 5, 9, 2, 4))
    rb = N.NormEngine(rs, rms, _TinyTok()).inspect({"slot": 0, "path": "pre", "token": 3, "coord": 4})
    rar = rb["selected_path"]["arithmetic"]
    assert rb["architecture"]["kind"] == "rmsnorm"
    assert "mean" not in rar and "centered_x" not in rar and "bias" not in rar
    assert all("LayerNorm bias" not in s["label"] for s in rb["selected_path"]["derivation"]["steps"])


def test_recorded_norm_event_replay_and_final_path_edits(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3, 5, 9, 2, 4))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="st", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    run = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-norm",
        until=RunUntilTarget(kind="operation", operation="input_norm", slot=0), max_steps=5000,
    ))
    assert run.status == 200 and run.body["state"] == "paused"
    hist = ctl.history(HistoryRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500,
    )).body
    norm_ev = next(e for e in hist["events"] if e["operation"] == "input_norm" and e["slot"] == 0)
    rev, cur = run.body["revision"], run.body["cursor"]
    parent_rev, parent_knobs, parent_w = s.revision, copy.deepcopy(m.knobs), m.W["model.layers.0.input_layernorm.weight"].clone()
    rec = ctl.norm_preview(NormPreviewRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], command_id="rec-i",
        expected_revision=rev, cursor=cur, op="inspect",
        params={"event_index": norm_ev["index"], "coord": 4},
    )).body
    assert rec["ok"] and rec["action"] == "inspect_recorded"
    assert rec["recorded"]["event_index"] == norm_ev["index"] and rec["recorded"]["norm_event_index"] == norm_ev["index"]
    ar = rec["selected_path"]["arithmetic"]
    assert ar["match_actual"] is True and ar["delta_reconstruction_actual"] == 0.0
    assert rec["selection"]["source"] == "recorded_event"
    assert s.revision == parent_rev and m.knobs == parent_knobs
    assert torch.equal(m.W["model.layers.0.input_layernorm.weight"], parent_w)
    # Recorded inspection of a residual event whose consuming norm has not executed yet is guarded.
    run2 = ctl.run_until(_control_req(
        RunUntilRequest, dict(run.body, owner_capability=start["owner_capability"]), "run-rp",
        until=RunUntilTarget(kind="operation", operation="resid_post", slot=0), max_steps=5000,
    ))
    assert run2.status == 200 and run2.body["state"] == "paused"
    hist2 = ctl.history(HistoryRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500,
    )).body
    rp_ev = next(e for e in reversed(hist2["events"]) if e["operation"] == "resid_post" and e["slot"] == 0)
    missing = ctl.norm_preview(NormPreviewRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], command_id="rec-rp",
        expected_revision=run2.body["revision"], cursor=run2.body["cursor"], op="inspect",
        params={"event_index": rp_ev["index"]},
    ))
    assert missing.status == 409 and missing.body["error"]["details"]["reason"] == "norm_event_not_recorded"
    # Final path gain/epsilon edits are supported on isolated workspace without touching parent.
    fin = ctl.norm_preview(NormPreviewRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], command_id="fin-eps",
        expected_revision=run2.body["revision"], cursor=run2.body["cursor"], op="preview_edit",
        params={"edit": {"kind": "epsilon", "path": "final", "value": 0.02},
                "inspect": {"slot": -1, "path": "final", "token": 0, "coord": 4}},
    ))
    assert fin.status == 200 and fin.body["ok"] and fin.body["parent_untouched"] is True
    assert m.knobs["rms_eps"] == parent_knobs["rms_eps"] and s.revision == parent_rev
