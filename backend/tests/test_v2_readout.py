"""Focused checks for ticket 18: readout parity, probabilities, ties/labels, depth lenses, stage-order edits."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import readout as R
from lab.control import (
    ControlManager,
    ReadoutApplyRequest,
    ReadoutPreviewRequest,
    StartRequest,
)
from lab.model import Model
from lab.session import Session
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir


def _req(cls, start, op, params, command_id, rev=None, cur=None):
    return cls(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id=command_id, expected_revision=start["revision"] if rev is None else rev,
        cursor=start["cursor"] if cur is None else cur, op=op, params=params,
    )


def _write_vocab_model(root: Path, *, vocab: int = 5, tied: bool = False, bias: bool = False) -> Model:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261220 + vocab)
    d, h, hkv, dh, ff, layers = 8, 2, 1, 4, 12, 2
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": tied, "hidden_act": "silu",
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.randn(d),
    }
    if not tied:
        sd["lm_head.weight"] = torch.randn(vocab, d)
    if bias:
        sd["lm_head.bias"] = torch.randn(vocab)
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.randn(d)
        sd[p + "post_attention_layernorm.weight"] = torch.randn(d)
        for name, shape in (
            ("self_attn.q_proj", (d, d)),
            ("self_attn.k_proj", (hkv * dh, d)),
            ("self_attn.v_proj", (hkv * dh, d)),
            ("self_attn.o_proj", (d, d)),
            ("mlp.gate_proj", (ff, d)),
            ("mlp.up_proj", (ff, d)),
            ("mlp.down_proj", (d, ff)),
        ):
            sd[p + name + ".weight"] = torch.randn(*shape) / d**0.5
    save_file(sd, str(root / "model.safetensors"))
    return Model(root)


class _SmallTok(_TinyTok):
    def encode(self, text):
        return [0]


class _DupTok(_SmallTok):
    def text(self, i):
        return "dup-label" if int(i) in (2, 3) else f"tok-{i}"

    def piece(self, i):
        return f"p{i}"

    def info(self, i):
        return {"id": int(i), "text": self.text(i), "piece": self.piece(i)}


def test_final_logit_parity_mass_margin_and_final_position_without_target(tmp_path):
    m = _write_vocab_model(tmp_path / "v2", vocab=2, tied=False, bias=True)
    tok = _SmallTok()
    s = _new_session(m, tok, ids=(0, 1, 0))
    eng = R.ReadoutEngine(s, m, tok)
    b = eng.inspect({"token": 1, "slot": 0, "sublayer": "post", "coord": 1, "top_k": 2, "pins": [0], "token_limit": 3, "lens_limit": 4, "depth_limit": 8})
    assert b["ok"] is True
    # Match all final logits to model across every position and vocabulary entry.
    parity = b["validation"]["all_token_parity"]
    assert parity["checked_rows"] == 3 and parity["vocab_size"] == 2 and parity["checked_values"] == 6
    assert parity["matches"] is True and parity["max_abs_error"] <= parity["tolerance"]
    assert b["validation"]["matches"] is True
    # Full mass to one.
    full = b["logits"]["full_vocabulary"]
    assert full["mass_matches_one"] is True
    assert full["full_vocab_mass"] == pytest.approx(1.0, abs=1e-12)
    assert full["mass_abs_error_from_one"] <= 1e-12
    # Hand-computed two-token margin from the actual captured logits.
    out = s.m.forward(
        torch.tensor([[0, 1, 0]]), torch.tensor([0.0, 1.0, 2.0]), logits="all",
    )
    logits = out.logits[0, 1].detach().double()
    p0 = math.exp(float(logits[0])) / (math.exp(float(logits[0])) + math.exp(float(logits[1])))
    p1 = 1.0 - p0
    top_id = 0 if p0 >= p1 else 1
    other_id = 1 - top_id
    hand_margin_prob = abs(p0 - p1)
    hand_margin_logit = abs(float(logits[0] - logits[1]))
    assert b["logits"]["top"]["items"][0]["id"] == top_id
    assert full["margin"]["top1_minus_top2_prob"] == pytest.approx(hand_margin_prob, rel=1e-10, abs=1e-10)
    assert full["margin"]["top1_minus_top2_logit"] == pytest.approx(hand_margin_logit, rel=1e-9, abs=1e-9)
    assert b["logits"]["top"]["items"][0]["prob"] == pytest.approx(p0 if top_id == 0 else p1, rel=1e-10)
    assert b["logits"]["top"]["items"][0]["prob"] + b["logits"]["top"]["items"][1]["prob"] == pytest.approx(1.0, abs=1e-12)
    # Teacher-forced target exists at row 1 (next token 0) with hand-computed surprise.
    tf = b["logits"]["teacher_forced"]
    assert tf["available"] is True and tf["target_id"] == 0 and tf["target_index"] == 2
    p_target = math.exp(float(logits[0])) / (math.exp(float(logits[0])) + math.exp(float(logits[1])))
    assert tf["target_prob"] == pytest.approx(p_target, rel=1e-10)
    assert tf["surprise_nats"] == pytest.approx(-math.log(p_target), rel=1e-9, abs=1e-9)
    assert tf["surprise_bits"] == pytest.approx(-math.log(p_target) / math.log(2.0), rel=1e-9, abs=1e-9)
    # Final position has no target: mapping reports no next position and surprise is explicitly unavailable.
    b_final = eng.inspect({"token": 2, "pins": [0], "top_k": 2, "token_limit": 3, "lens_limit": 4, "depth_limit": 8})
    tf_final = b_final["logits"]["teacher_forced"]
    assert tf_final["available"] is False and tf_final["reason"] == "final_position_without_target"
    assert tf_final["target"] is None and tf_final["target_id"] is None
    assert b_final["logits"]["next_position"]["predicts_token_position"] is None
    assert b_final["logits"]["next_position"]["in_context"] is False
    assert b_final["validation"]["matches"] is True
    assert all(r["teacher_target"] is None for r in b_final["depth_profile"]["rows"])
    # Omitted mass identity for bounded top list.
    top = b["logits"]["top"]
    assert top["shown_mass"] + top["omitted_mass"] == pytest.approx(full["full_vocab_mass"], abs=1e-12)
    assert top["omitted_count"] == 0
    # Labels can cross positions; direct contributions reconcile to captured logit.
    dt = b["direct_contributions"]["targets"][0]
    assert dt["reconciles"] is True and dt["no_remainder_within_tol"] is True
    assert dt["remainder"] == pytest.approx(0.0, abs=1e-4)


def test_probability_extremes_ties_duplicate_labels_and_bounds(tmp_path):
    m = _write_vocab_model(tmp_path / "v5", vocab=5, tied=False)
    tok = _DupTok()
    s = _new_session(m, tok, ids=(0, 2, 3, 1))
    eng = R.ReadoutEngine(s, m, tok)
    # Hand-computed two-token probabilities/margin on explicit logits [2, 0].
    core = eng._prob_core(torch.tensor([2.0, 0.0]))
    e2 = math.exp(2.0)
    assert core["stats"]["full_vocab_mass"] == pytest.approx(1.0, abs=1e-12)
    assert float(core["probs"][0]) == pytest.approx(e2 / (e2 + 1.0), rel=1e-12)
    assert core["stats"]["margin"]["top1_minus_top2_prob"] == pytest.approx(math.tanh(1.0), rel=1e-12, abs=1e-12)
    assert core["stats"]["margin"]["top1_minus_top2_logit"] == pytest.approx(2.0, abs=1e-12)
    # Extreme values remain stable (max-shifted float64), mass still one, no NaN.
    ext = eng._prob_core(torch.tensor([1000.0, 999.0]))
    assert ext["stats"]["full_vocab_mass"] == pytest.approx(1.0, abs=1e-12)
    assert math.isfinite(float(ext["stats"]["stable_logsumexp"]))
    assert float(ext["probs"][0]) == pytest.approx(1.0 / (1.0 + math.exp(-1.0)), abs=1e-12)
    huge = eng._prob_core(torch.tensor([1e30, 0.0, -1e30]))
    assert huge["stats"]["full_vocab_mass"] == pytest.approx(1.0, abs=1e-12)
    assert float(huge["probs"][0]) == pytest.approx(1.0, abs=1e-12)
    assert float(huge["probs"][1]) == 0.0
    assert huge["stats"]["entropy"]["bits"] == pytest.approx(0.0, abs=1e-12)
    # Ties share rank 1, are ordered deterministically by ascending id, and have zero margin.
    tied = eng._prob_core(torch.tensor([3.0, 3.0, 1.0, 3.0]))
    assert tied["stats"]["top_tie"]["is_tied"] is True and tied["stats"]["top_tie"]["tie_count"] == 3
    assert tied["stats"]["top_tie"]["ids_sample"] == [0, 1, 3]
    assert tied["stats"]["margin"]["top1_minus_top2_logit"] == 0.0
    assert tied["stats"]["margin"]["top1_minus_top2_prob"] == 0.0
    assert [int(x) for x in tied["order"].tolist()] == [0, 1, 3, 2]
    row1 = eng._row_for_id(tied, 1, eng._label_dup_map())
    assert row1["rank"] == 1 and row1["tied"] is True and row1["tie_count"] == 3
    # Duplicate decoded labels are flagged; IDs remain canonical identity.
    b = eng.inspect({"token": 1, "pins": [2, 3], "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12})
    pins = {p["id"]: p for p in b["logits"]["pins"]}
    assert pins[2]["text"] == pins[3]["text"] == "dup-label"
    assert pins[2]["label_duplicate"] is True and pins[3]["label_duplicate"] is True
    assert pins[2]["label_duplicate_count"] == 2
    assert 3 in pins[2]["label_duplicate_ids_sample"] and 2 in pins[3]["label_duplicate_ids_sample"]
    assert pins[2]["label_identity"] == "token_id"
    assert {r["id"] for r in b["logits"]["candidates"]} >= {2, 3}
    # Bounded views: too many pins and oversized lens grid are rejected with explicit reasons.
    m41 = _write_tiny_dir(tmp_path / "v41")
    s41 = _new_session(m41, _TinyTok(), ids=(3, 7, 3))
    eng41 = R.ReadoutEngine(s41, m41, _TinyTok())
    with pytest.raises(R.ReadoutError) as ei:
        eng41.inspect({"pins": list(range(17))})
    assert ei.value.details.get("reason") == "too_many_items"
    s_long = _new_session(m, tok, ids=tuple(i % 5 for i in range(12)))
    eng_long = R.ReadoutEngine(s_long, m, tok)
    with pytest.raises(R.ReadoutError) as ei:
        eng_long.inspect({"lens_limit": 24, "token_limit": 24, "token_start": 0})
    assert ei.value.details.get("reason") == "view_limit_exceeded"
    with pytest.raises(R.ReadoutError) as ei:
        eng.inspect({"token": 99})
    assert ei.value.details.get("reason") == "out_of_range"


def test_tied_rows_coeff_edit_isolation_and_stage_order_predictions(tmp_path):
    # Tied model: output rows come from model.embed_tokens.weight; candidate coefficient edit uses an isolated copy.
    m_tied = _write_vocab_model(tmp_path / "tied", vocab=5, tied=True, bias=False)
    assert "lm_head.weight" not in m_tied.W
    tok = _SmallTok()
    s_tied = _new_session(m_tied, tok, ids=(0, 2, 3, 1))
    eng = R.ReadoutEngine(s_tied, m_tied, tok)
    base = eng.inspect({"token": 1, "pins": [2], "focus_token_id": 2, "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12})
    om = base["unembedding"]["output_matrix"]
    assert om["tied_model"] is True and om["original_weight_key"] == "model.embed_tokens.weight"
    assert om["effective_weight_key"] == "model.embed_tokens.weight" and om["shares_embedding_storage_in_candidate"] is True
    assert base["validation"]["matches"] is True
    model_w_before = {k: v.clone() for k, v in m_tied.W.items()}
    pv, _plan = eng.preview_edit({
        "edit": {"kind": "output_coeff", "vocab_id": 2, "coord": 1, "mode": "add", "value": 0.75},
        "inspect": {"token": 1, "pins": [2], "focus_token_id": 2, "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12},
    })
    assert pv["ok"] is True and pv["parent_untouched"] is True and pv["read_only_preview"] is True
    cand_om = pv["unembedding"]["output_matrix"]
    assert cand_om["tied_model"] is True and cand_om["effective_weight_key"] == "lm_head.weight"
    assert cand_om["isolated_readout_copy"] is True and cand_om["tied_isolated_copy"] is True
    assert cand_om["shares_embedding_storage_in_candidate"] is False
    assert pv["validation"]["matches"] is True
    assert pv["prediction"]["available"] is True and pv["prediction"]["matches_measured"] is True
    assert pv["measured_effect"]["logits"]["max_abs_logit_delta"] > 0.0
    # Tied storage untouched: no lm_head.weight key appears and all model weights are bit-identical.
    assert "lm_head.weight" not in m_tied.W
    assert all(torch.equal(m_tied.W[k], model_w_before[k]) for k in model_w_before)
    # Workspace edit path also isolates the tied copy and keeps validation parity.
    ws = R.ReadoutWorkspaceIsolated(control_id="v1:test", session=s_tied, model=m_tied, tok=tok, branch_key="k")
    ap = ws.apply_edit({
        "edit": {"kind": "output_coeff", "vocab_id": 2, "coord": 1, "mode": "add", "value": 0.75},
        "inspect": {"token": 1, "pins": [2], "focus_token_id": 2, "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12},
    }, command_id="tied-coeff-1")
    assert ap["ok"] is True and ap["workspace_revision"] == 1
    assert ap["unembedding"]["output_matrix"]["isolated_readout_copy"] is True
    assert ap["validation"]["matches"] is True
    assert "lm_head.weight" not in m_tied.W
    assert all(torch.equal(m_tied.W[k], model_w_before[k]) for k in model_w_before)

    # Independent model with stored lm_head.bias and unembed_scale != 1 proves the actual model order:
    # hidden edit -> matmul -> bias add -> unembed_scale; closed-form predictions match measured captures.
    m = _write_vocab_model(tmp_path / "indep", vocab=5, tied=False, bias=True)
    m.knobs["unembed_scale"] = 2.0
    s = Session(m, tok)
    s.set_ids([0, 2, 3, 1])
    s.reset_cache()
    eng2 = R.ReadoutEngine(s, m, tok)
    rev0 = s.revision
    cache_version0 = s.cache.version
    w_keys_before = set(m.W.keys())
    lm_head_before = m.W["lm_head.weight"].clone()
    base2 = eng2.inspect({"token": 1, "pins": [2], "focus_token_id": 2, "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12})
    assert base2["validation"]["matches"] is True
    assert base2["unembedding"]["bias"]["present"] is True
    assert base2["unembedding"]["scale"]["unembed_scale"] == pytest.approx(2.0)
    inspect_sel = {"token": 1, "pins": [2], "focus_token_id": 2, "coord": 3, "top_k": 5, "token_limit": 4, "lens_limit": 4, "depth_limit": 12}

    # logit_bias: effective logit change is delta_bias * unembed_scale (not delta_bias alone).
    pv_bias, _ = eng2.preview_edit({"edit": {"kind": "logit_bias", "vocab_id": 2, "mode": "add", "value": 1.5}, "inspect": inspect_sel})
    assert pv_bias["prediction"]["matches_measured"] is True
    assert pv_bias["prediction"]["predicted_delta_logit_focus"] == pytest.approx(3.0, abs=1e-5)
    assert pv_bias["prediction"]["measured_delta_logit_focus"] == pytest.approx(3.0, abs=1e-4)
    assert pv_bias["edit"]["stage"] == "logit_bias_after_matmul_before_unembed_scale"
    assert pv_bias["unembedding"]["bias"]["synthesized_candidate"] is False

    # output_coeff: delta_logit = delta_coeff * final_hidden[row, coord] * unembed_scale.
    pv_coeff, _ = eng2.preview_edit({"edit": {"kind": "output_coeff", "vocab_id": 2, "coord": 3, "mode": "add", "value": 0.5}, "inspect": inspect_sel})
    hf_val = pv_coeff["unembedding"]["target_dot_products"][0]["selected_coord_hidden_value"]
    assert pv_coeff["prediction"]["matches_measured"] is True
    assert pv_coeff["prediction"]["predicted_delta_logit_focus"] == pytest.approx(0.5 * hf_val * 2.0, rel=1e-4, abs=1e-4)
    assert pv_coeff["prediction"]["measured_delta_logit_focus"] == pytest.approx(0.5 * hf_val * 2.0, rel=1e-3, abs=5e-4)

    # hidden edit at final normalized boundary: delta_logits = delta_hidden @ U.T * unembed_scale.
    pv_hidden, _ = eng2.preview_edit({"edit": {"kind": "hidden", "anchor": "final", "token": 1, "coord": 3, "mode": "add", "value": 1.0}, "inspect": inspect_sel})
    assert pv_hidden["prediction"]["matches_measured"] is True
    assert pv_hidden["edit"]["stage"] == "hidden_final_normalized_after_final_hook_before_unembed"
    expected_dh = float(pv_hidden["unembedding"]["target_dot_products"][0]["selected_coord_output_coeff"]) * 1.0 * 2.0
    assert pv_hidden["prediction"]["predicted_delta_logit_focus"] == pytest.approx(expected_dh, rel=1e-5, abs=1e-5)
    assert pv_hidden["prediction"]["measured_delta_logit_focus"] == pytest.approx(expected_dh, rel=1e-3, abs=5e-4)

    # Earlier raw hidden edit propagates through layers: no closed-form prediction, but measured effect and parity hold.
    pv_raw, _ = eng2.preview_edit({"edit": {"kind": "hidden", "anchor": "raw_final", "token": 1, "coord": 2, "mode": "add", "value": 0.5}, "inspect": inspect_sel})
    assert pv_raw["prediction"]["available"] is False and pv_raw["prediction"]["reason"] == "earlier_hidden_edit_propagates_through_model"
    assert pv_raw["validation"]["matches"] is True
    assert pv_raw["measured_effect"]["logits"]["max_abs_logit_delta"] > 0.0
    # No live mutation from any preview.
    assert s.revision == rev0 and s.cache.version == cache_version0
    assert set(m.W.keys()) == w_keys_before
    assert torch.equal(m.W["lm_head.weight"], lm_head_before)


def test_control_readout_workspace_isolated_replay_and_release(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="st", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=False, prefill="parallel",
    )).body
    assert start["ok"]
    rev0, cur0, sess_rev0 = start["revision"], start["cursor"], s.revision
    w_before = {k: v.clone() for k, v in m.W.items()}
    iv_before = copy.deepcopy(s.interventions)
    sel = {"token": 1, "pins": [3, 7], "focus_token_id": 7, "top_k": 4, "token_limit": 3, "lens_limit": 4, "depth_limit": 8}
    r = ctl.readout_preview(_req(ReadoutPreviewRequest, start, "inspect", sel, "ri-1"))
    assert r.status == 200 and r.body["ok"] and r.body["read_only_preview"] is True
    assert r.body["validation"]["matches"] is True
    assert r.body["workspace"]["revision"] == 0
    edit = {"kind": "logit_bias", "vocab_id": 7, "mode": "add", "value": 1.25}
    pv = ctl.readout_preview(_req(ReadoutPreviewRequest, start, "preview_edit", {"edit": edit, "inspect": sel}, "rp-1"))
    assert pv.status == 200 and pv.body["ok"] is True and pv.body["parent_untouched"] is True
    assert pv.body["prediction"]["matches_measured"] is True
    assert pv.body["workspace_revision"] == 0
    assert pv.body["revision"] == rev0 and pv.body["cursor"] == cur0
    ap = ctl.readout_apply(_req(ReadoutApplyRequest, start, "edit", {"edit": edit, "inspect": sel}, "ra-1"))
    assert ap.status == 200 and ap.body["ok"] is True
    assert ap.body["readout_result"]["isolated"] is True
    assert ap.body["readout"]["active"] is True and ap.body["readout"]["revision"] == 1
    assert ap.body["cursor"] != cur0
    assert s.revision == sess_rev0
    assert all(torch.equal(m.W[k], w_before[k]) for k in w_before)
    assert s.interventions == iv_before
    rev1, cur1 = ap.body["revision"], ap.body["cursor"]
    # Replay of the identical request is idempotent and does not advance workspace revision.
    retry = ctl.readout_apply(_req(ReadoutApplyRequest, start, "edit", {"edit": edit, "inspect": sel}, "ra-1", rev0, cur0))
    assert retry.status == 200 and retry.body["command"]["replayed"] is True
    assert retry.body["readout"]["revision"] == 1
    # Applying a different edit in the isolated workspace still leaves parent intact.
    ap2 = ctl.readout_apply(_req(ReadoutApplyRequest, start, "edit", {"edit": {"kind": "hidden", "anchor": "final", "token": 1, "coord": 2, "mode": "add", "value": 0.5}, "inspect": sel}, "ra-2", rev1, cur1))
    assert ap2.status == 200 and ap2.body["readout"]["revision"] == 2
    assert all(torch.equal(m.W[k], w_before[k]) for k in w_before)
    assert s.revision == sess_rev0 and s.interventions == iv_before
    rev2, cur2 = ap2.body["revision"], ap2.body["cursor"]
    un = ctl.readout_apply(_req(ReadoutApplyRequest, start, "undo", {}, "ru-1", rev2, cur2))
    assert un.status == 200 and un.body["readout_result"]["reverted"]["restored"] is True
    assert un.body["readout"]["revision"] == 3 and un.body["readout"]["active"] is True
    rev3, cur3 = un.body["revision"], un.body["cursor"]
    rs = ctl.readout_apply(_req(ReadoutApplyRequest, start, "reset", {}, "rr-1", rev3, cur3))
    assert rs.status == 200 and rs.body["readout"]["active"] is False and rs.body["readout_result"]["changed"] is True
    assert all(torch.equal(m.W[k], w_before[k]) for k in w_before)
    # Stale revision is rejected explicitly.
    stale = ctl.readout_preview(_req(ReadoutPreviewRequest, start, "inspect", sel, "ri-stale", rev0, cur0))
    assert stale.status == 409 and stale.body["ok"] is False
    assert stale.body["error"]["code"] == "stale"
