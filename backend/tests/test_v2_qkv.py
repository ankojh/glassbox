"""Focused checks for ticket 13: reusable matmul inspector + grouped QKV heads."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import qkv as Q
from lab.control import (
    ControlManager,
    HistoryRequest,
    QkvApplyRequest,
    QkvPreviewRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
)
from lab.model import Model
from lab.session import Session
from test_v2_control import _TinyTok, _control_req, _write_tiny_dir


def _write_qkv_model(root: Path, *, hkv: int = 2, bias: bool = True, layers: int = 1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1313 + hkv)
    d, h, dh, ff, vocab = 16, 4, 4, 24, 41
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": False, "hidden_act": "silu", "rope_theta": 10000.0,
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.randn(d),
        "lm_head.weight": torch.randn(vocab, d),
    }
    if bias:
        sd["lm_head.bias"] = torch.randn(vocab) * 0.2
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
            sd[p + name + ".weight"] = torch.randn(*shape) * 0.25
            if bias:
                sd[p + name + ".bias"] = torch.randn(shape[0]) * 0.2
    save_file(sd, str(root / "model.safetensors"))
    return root


def _session(root: Path, ids=(3, 7, 3, 5, 9)) -> tuple[Model, _TinyTok, Session]:
    m = Model(root)
    tok = _TinyTok()
    s = Session(m, tok)
    s.set_ids(list(ids))
    s.reset_cache()
    return m, tok, s


def _req(cls, start, op, params, command_id, rev=None, cur=None):
    return cls(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id=command_id, expected_revision=start["revision"] if rev is None else rev,
        cursor=start["cursor"] if cur is None else cur, op=op, params=params,
    )


def test_matmul_inspector_bias_terms_rounding_and_trace(tmp_path):
    root = _write_qkv_model(tmp_path / "qkv")
    m, tok, s = _session(root)
    eng = Q.QkvEngine(s, m, tok)
    Wk = m.W["model.layers.0.self_attn.k_proj.weight"]
    assert not torch.allclose(Wk[:8, :8], Wk[:8, :8].transpose(0, 1))
    b = eng.inspect({"projection": "k_proj", "slot": 0, "token": 2, "head": 1, "dim": 3, "term_limit": 20})
    mm = b["matmul"]
    assert mm["output"]["actual"] is not None
    assert mm["output"]["match_actual"] is True
    assert abs(mm["output"]["residual_rounding"]) <= mm["output"]["tolerance"]["value"]
    assert mm["weight"]["bias"]["present"] is True
    out_coord = 3  # query head 1 maps to shared KV head 0 in 4Q/2KV, dim 3
    assert mm["weight"]["bias"]["value"] == pytest.approx(float(m.W["model.layers.0.self_attn.k_proj.bias"][out_coord].item()))
    # sorted signed contributions, bias term, cumulative prefix and paged lazy reduction
    items = mm["terms"]["items"]
    assert mm["terms"]["total"] == m.d + 1 and items[0]["kind"] in ("product", "bias")
    assert any(it["kind"] == "bias" for it in items)
    assert all(items[i]["abs_contribution"] >= items[i + 1]["abs_contribution"] for i in range(len(items) - 1))
    assert math.isclose(items[0]["cumulative_sum"], items[0]["contribution"], rel_tol=1e-9, abs_tol=1e-12)
    for i in range(1, len(items)):
        assert math.isclose(items[i]["cumulative_sum"], items[i - 1]["cumulative_sum"] + items[i]["contribution"], rel_tol=1e-9, abs_tol=1e-9)
    total = mm["terms"]["full_sum_float64"]
    page_sum = sum(it["contribution"] for it in items)
    omitted = mm["terms"]["omitted_count"]
    assert omitted == 0 and math.isclose(total, page_sum, rel_tol=1e-9, abs_tol=1e-9)
    # rebuild selected cell independently in float64 from stored X, W and bias
    x = torch.tensor([float(v) for v in _read_input(b, s, m, "k_proj", 2)])
    recon = float((x * Wk[out_coord].double()).sum().item() + m.W["model.layers.0.self_attn.k_proj.bias"][out_coord].double().item())
    assert mm["output"]["derived_scaled_float64"] == pytest.approx(recon, rel=1e-6, abs=1e-7)
    # layout trace includes reshape, positional, cache write, permute, concatenation policy and lazy expansion
    kinds = [t["kind"] for t in mm["trace"]]
    assert "linear" in kinds and "reshape" in kinds and "positional" in kinds and "permute" in kinds and "concatenation" in kinds and "expand" in kinds
    reshape = next(t for t in mm["trace"] if t["kind"] == "reshape")
    permute = next(t for t in mm["trace"] if t["kind"] == "permute")
    assert reshape["input_shape"] == [5, m.Hkv * m.dh] and reshape["shape"] == [5, m.Hkv, m.dh]
    assert permute["shape"] == [m.Hkv, 5, m.dh]
    assert permute["strides"] == [m.dh, m.Hkv * m.dh, 1] and permute["strides"] != [5 * m.dh, m.dh, 1]
    assert permute["contiguous"] is False
    # importable reuse for O, MLP and unembedding maps: derived matches actual captured output
    for proj, extra in (("o_proj", {"out_coord": 4}), ("gate_proj", {"out_coord": 3}), ("up_proj", {"out_coord": 3}), ("down_proj", {"out_coord": 2}), ("logits", {"token": 4, "out_coord": 6})):
        ib = eng.inspect({"projection": proj, "slot": 0, "token": 2, **extra})
        im = ib["matmul"]
        assert im["output"]["actual"] is not None, proj
        assert im["output"]["match_actual"] is True, (proj, im["output"])
        if proj == "logits":
            assert im["weight"]["tied"] is False
            assert im["output"]["scale"] == pytest.approx(float(m.knobs["unembed_scale"]))


def _read_input(body, session, model, projection, token):
    # read captured X from the authoritative boundary without exposing raw tensors in JSON
    from lab import qkv as Q
    cap = Q.QkvEngine(session, model, session.tok)._capture_for_state(None, projection=projection)
    x, _, _ = Q.QkvEngine(session, model, session.tok)._input_tensor(cap, projection, 0)
    return x[token].tolist()


def test_head_mappings_grouped_multi_query_and_ordinary(tmp_path):
    for hkv, kind, expected_map in ((2, "grouped_query", [0, 0, 1, 1]), (1, "multi_query", [0, 0, 0, 0]), (4, "ordinary_multi_head", [0, 1, 2, 3])):
        root = _write_qkv_model(tmp_path / f"h{hkv}", hkv=hkv, bias=True)
        m, tok, s = _session(root)
        eng = Q.QkvEngine(s, m, tok)
        b = eng.inspect({"projection": "q_proj", "slot": 0, "token": 2, "head": 3, "dim": 1})
        hm = b["head_mapping"]
        assert hm["mapping_kind"] == kind
        assert hm["architecture"]["head_mapping"] == expected_map
        assert hm["selected"]["query_head"] == 3 and hm["selected"]["kv_head"] == expected_map[3]
        assert len(hm["groups"]) == hkv
        group = hm["groups"][expected_map[3]]
        assert 3 in group["query_heads"] and group["v_proj_weight_rows"] == [expected_map[3] * m.dh, (expected_map[3] + 1) * m.dh]
        assert "shared" in hm["shared_weight_scope"]["text"].lower()
        assert hm["lazy_expansion"]["policy"] == "lazy_shared_group"
        assert hm["lazy_expansion"]["stored_kv_heads"] == hkv and hm["lazy_expansion"]["expanded_query_heads"] == 4
        assert hm["lazy_expansion"]["expanded_rows_serialized"] is False
        # every query head row maps to the shared KV row values
        for row in hm["heads"]:
            assert row["kv_head"] == expected_map[row["query_head"]]
            assert row["k_pre"] == hm["heads"][row["kv_head"] * (m.H // m.Hkv)]["k_pre"]
        # pre-positional and post-positional values captured from the real forward pass
        assert hm["selected"]["q"]["pre_value"] is not None and hm["selected"]["q"]["post_value"] is not None
        assert hm["selected"]["k"]["pre_value"] is not None and hm["selected"]["k"]["post_value"] is not None
        assert hm["selected"]["q"]["pre_value"] != pytest.approx(hm["selected"]["q"]["post_value"], abs=1e-7) or m.knobs["use_rope"] is False


def test_cached_key_source_and_score_boundary_group_edit(tmp_path):
    root = _write_qkv_model(tmp_path / "qkv")
    m, tok, s = _session(root, ids=(3, 7, 3, 5, 9))
    s.process_pending()  # authoritative prefill commits all five tokens to the cache
    s.append_token(13, "manual")  # sixth token is pending, not cached yet
    eng = Q.QkvEngine(s, m, tok)
    cached = eng.inspect({"projection": "k_proj", "slot": 0, "token": 4, "head": 1, "dim": 2})
    hm = cached["head_mapping"]
    src = hm["selected"]["k"]["cache_source"]
    assert src["kind"] == "cache" and src["cached"] is True and src["matches_recomputed"] is True
    assert hm["selected"]["k"]["display_source"] == "cache"
    assert hm["selected"]["k"]["display_value"] == pytest.approx(hm["selected"]["k"]["post_value"], rel=1e-6, abs=1e-6)
    assert hm["selected"]["k"]["display_value"] == pytest.approx(hm["selected"]["k"]["cache_value"], rel=1e-6)
    # cached prefix + pending token becomes a real concatenation layout descriptor
    trace = {t["operation"]: t for t in cached["matmul"]["trace"]}
    concat = trace["cache_read_k"]
    assert concat["available"] is True and concat["prefix_len"] == 5 and concat["new_pass_len"] == 1
    assert concat["result_shape"] == [m.Hkv, 6, m.dh] and concat["strides"]
    # pending token is labelled computed_pending rather than a cached source
    pending = eng.inspect({"projection": "k_proj", "slot": 0, "token": 5, "head": 1, "dim": 2})
    psrc = pending["head_mapping"]["selected"]["k"]["cache_source"]
    assert psrc["kind"] == "computed_pending" and psrc["cached"] is False
    # changing one K coordinate affects only the predicted shared group at the score boundary
    for head, expected in ((0, [0, 1]), (2, [2, 3])):
        pv, _plan = eng.preview_edit({
            "edit": {"kind": "projected", "projection": "k_proj", "stage": "post_pos", "head": head, "dim": 2, "mode": "delta", "value": 0.25},
            "inspect": {"projection": "k_proj", "slot": 0, "token": 4, "head": head, "dim": 2},
        })
        sb = pv["score_boundary"]
        assert sb["available"] is True and sb["matches_prediction"] is True
        assert sb["predicted_query_heads"] == expected and sb["changed_query_heads"] == expected
        assert all(h not in sb["changed_query_heads"] for h in range(4) if h not in expected)
        for row in sb["per_head"]:
            if row["head"] in expected:
                assert row["changed"] is True and row["max_abs_delta"] > 0
            else:
                assert row["changed"] is False and row["max_abs_delta"] == 0
    # V edit leaves scores unchanged; Q edit touches only its query head
    pv_v, _ = eng.preview_edit({"edit": {"kind": "projected", "projection": "v_proj", "stage": "post_pos", "head": 0, "dim": 1, "mode": "delta", "value": 0.5},
                                "inspect": {"projection": "v_proj", "slot": 0, "token": 4, "head": 0, "dim": 1}})
    assert pv_v["score_boundary"]["changed_query_heads"] == [] and pv_v["score_boundary"]["matches_prediction"] is True
    pv_q, _ = eng.preview_edit({"edit": {"kind": "projected", "projection": "q_proj", "stage": "post_pos", "head": 1, "dim": 1, "mode": "delta", "value": 0.5},
                                "inspect": {"projection": "q_proj", "slot": 0, "token": 3, "head": 1, "dim": 1}})
    assert pv_q["score_boundary"]["changed_query_heads"] == [1] and pv_q["score_boundary"]["matches_prediction"] is True


def test_control_isolated_workspace_edit_undo_recorded_and_v1_isolation(tmp_path):
    root = _write_qkv_model(tmp_path / "qkv")
    m, tok, s = _session(root)
    eng = Q.QkvEngine(s, m, tok)
    # product-input edit changes the captured input candidate and matches derived actual output
    pv, _ = eng.preview_edit({
        "edit": {"kind": "product_input", "projection": "q_proj", "token": 2, "coord": 3, "mode": "delta", "value": 0.5},
        "inspect": {"projection": "q_proj", "slot": 0, "token": 2, "out_coord": 4},
    })
    assert pv["parent_untouched"] is True and pv["focus"]["target_delta"] == pytest.approx(0.5)
    assert pv["matmul"]["after"]["input"]["edited_candidate"] is True
    assert pv["matmul"]["after"]["output"]["match_actual"] is True
    assert pv["matmul"]["before"]["output"]["actual"] != pytest.approx(pv["matmul"]["after"]["output"]["actual"])
    # control manager: isolated apply -> inspect sees virtual edit -> undo/reset; parent never mutates
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(command_id="st", expected_revision=s.revision, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")).body
    sess_rev = s.revision
    w_q = m.W["model.layers.0.self_attn.q_proj.weight"].clone()
    w_b = m.W["model.layers.0.self_attn.k_proj.bias"].clone()
    base = ctl.qkv_preview(_req(QkvPreviewRequest, start, "inspect", {"projection": "k_proj", "slot": 0, "token": 2, "head": 1, "dim": 2}, "i1"))
    assert base.status == 200 and base.body["ok"] and base.body["workspace"]["active"] is False
    rev, cur = base.body["revision"], base.body["cursor"]
    edit = {"kind": "projected", "projection": "k_proj", "stage": "post_pos", "head": 1, "dim": 2, "mode": "delta", "value": 0.25}
    sel = {"projection": "k_proj", "slot": 0, "token": 2, "head": 1, "dim": 2}
    pv2 = ctl.qkv_preview(_req(QkvPreviewRequest, start, "preview_edit", {"edit": edit, "inspect": sel}, "p1", rev, cur))
    assert pv2.status == 200 and pv2.body["ok"] and pv2.body["parent_untouched"] is True
    assert pv2.body["score_boundary"]["matches_prediction"] is True
    ap = ctl.qkv_apply(_req(QkvApplyRequest, start, "edit", {"edit": edit, "inspect": sel}, "a1", rev, cur))
    assert ap.status == 200 and ap.body["ok"] and ap.body["qkv_result"]["isolated"] is True
    assert ap.body["qkv"]["revision"] == 1 and ap.body["qkv"]["entries"][0]["edit"]["kind"] == "projected"
    assert s.revision == sess_rev and len(s.interventions) == 0
    assert torch.equal(m.W["model.layers.0.self_attn.q_proj.weight"], w_q)
    assert torch.equal(m.W["model.layers.0.self_attn.k_proj.bias"], w_b)
    rev2, cur2 = ap.body["revision"], ap.body["cursor"]
    ins = ctl.qkv_preview(_req(QkvPreviewRequest, start, "inspect", sel, "i2", rev2, cur2))
    assert ins.status == 200 and ins.body["ok"]
    assert ins.body["head_mapping"]["selected"]["k"]["display_value"] == pytest.approx(
        float(base.body["head_mapping"]["selected"]["k"]["display_value"]) + 0.25, rel=1e-5, abs=1e-6
    )
    # undo/reset + idempotent replay
    un = ctl.qkv_apply(_req(QkvApplyRequest, start, "undo", {}, "u1", rev2, cur2))
    assert un.status == 200 and un.body["qkv_result"]["reverted"]["kind"] == "projected"
    retry = ctl.qkv_apply(_req(QkvApplyRequest, start, "undo", {}, "u1", rev2, cur2))
    assert retry.status == 200 and retry.body["command"]["replayed"] is True
    rs = ctl.qkv_apply(_req(QkvApplyRequest, start, "reset", {}, "r1", retry.body["revision"], retry.body["cursor"]))
    assert rs.status == 200 and rs.body["qkv"]["active"] is False and s.revision == sess_rev
    # recorded event replay recaptures a recorded projection event without mutating parent
    latest = dict(start)
    latest["revision"], latest["cursor"] = rs.body["revision"], rs.body["cursor"]
    run = ctl.run_until(_control_req(RunUntilRequest, latest, "run-k", until=RunUntilTarget(kind="operation", operation="k_proj", slot=0), max_steps=5000))
    assert run.status == 200 and run.body["state"] == "paused"
    hist = ctl.history(HistoryRequest(control_id=start["control_id"], owner_capability=start["owner_capability"], event_limit=500)).body
    ev = next(e for e in hist["events"] if e["operation"] == "k_proj" and e["slot"] == 0)
    parent_rev = s.revision
    rec = ctl.qkv_preview(QkvPreviewRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"], command_id="rec1",
        expected_revision=run.body["revision"], cursor=run.body["cursor"], op="inspect",
        params={"event_index": ev["index"], "token": 2, "coord": 1},
    ))
    assert rec.status == 200 and rec.body["ok"] and rec.body["action"] == "inspect_recorded"
    assert rec.body["selection"]["source"] == "recorded_event" and rec.body["recorded"]["event_index"] == ev["index"]
    assert rec.body["matmul"]["output"]["match_actual"] is True
    assert s.revision == parent_rev and len(s.interventions) == 0
    assert torch.equal(m.W["model.layers.0.self_attn.q_proj.weight"], w_q)
    # v1 isolated workspace API leaves live v1 session/weights untouched
    nm = Q.QkvManager(s, m, tok)
    assert nm.state()["workspace"]["mode"] == "v1_isolated_virtual"
    v1_rev = s.revision
    v1_cmd = nm.command({"command_id": "v1-a", "op": "edit", "params": {"edit": {"kind": "product_input", "projection": "q_proj", "token": 2, "coord": 1, "mode": "delta", "value": 0.5},
                                                                      "inspect": {"projection": "q_proj", "slot": 0, "token": 2, "out_coord": 4}}})
    assert v1_cmd["ok"] and v1_cmd["parent_untouched"] is True
    assert s.revision == v1_rev and torch.equal(m.W["model.layers.0.self_attn.q_proj.weight"], w_q)
    v1_ins = nm.inspect({"projection": "q_proj", "slot": 0, "token": 2, "out_coord": 4})
    assert v1_ins["matmul"]["input"]["edited_candidate"] is True
    v1_reset = nm.command({"command_id": "v1-r", "op": "reset", "params": {}})
    assert v1_reset["ok"] and v1_reset["workspace"]["active"] is False
