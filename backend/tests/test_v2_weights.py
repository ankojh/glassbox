"""Focused checks for ticket 21: Weights inventory/aliases, reversible precision patches and invalidation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import history as H
from lab.control import (
    ControlManager,
    StartRequest,
    StepRequest,
    WeightsApplyRequest,
    WeightsPreviewRequest,
)
from lab.model import Model
from lab.session import Session
from lab.weights import Weights, WeightsError, _probe_logits, compare_weight_logits
from test_v2_control import _TinyTok, _new_session, _control_req, _start


def _write_weight_model(root: Path, *, tied: bool = True, equal_distinct: bool = False) -> Model:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2121)
    d, h, hkv, dh, ff, layers, vocab = 16, 4, 2, 4, 24, 2, 41
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": tied, "hidden_act": "silu", "rope_theta": 10000.0,
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.ones(d),
    }
    if not tied:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone() if equal_distinct else torch.randn(vocab, d)
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.ones(d)
        sd[p + "post_attention_layernorm.weight"] = torch.ones(d)
        for name, shape in (
            ("self_attn.q_proj", (d, d)),
            ("self_attn.k_proj", (hkv * dh, d)),
            ("self_attn.v_proj", (hkv * dh, d)),
            ("self_attn.o_proj", (d, d)),
            ("mlp.gate_proj", (ff, d)),
            ("mlp.up_proj", (ff, d)),
            ("mlp.down_proj", (d, ff)),
        ):
            sd[p + name + ".weight"] = torch.randn(*shape) * 0.2
    save_file(sd, str(root / "model.safetensors"))
    return Model(root)


def _ws(root: Path, *, tied: bool = True, equal_distinct: bool = False, ids=(3, 7, 3, 5, 9)):
    m = _write_weight_model(root, tied=tied, equal_distinct=equal_distinct)
    tok = _TinyTok()
    s = _new_session(m, tok, ids=ids)
    return m, tok, s, Weights(s)


def test_known_small_matrix_rank_reconstruction_labels_and_low_rank_apply(tmp_path):
    m, tok, s, W = _ws(tmp_path / "rank")
    name = "model.layers.0.self_attn.q_proj.weight"
    A = torch.randn(16, 2, generator=torch.Generator().manual_seed(3))
    B = torch.randn(2, 16, generator=torch.Generator().manual_seed(4))
    m.W[name] = (A @ B).contiguous()
    m.version += 1
    info = W.svd_info(name)
    assert info["available"] and info["rank"] == 16
    assert info["rank90"] <= 2 and info["rank99"] <= 2
    approx = {a["rank"]: a for a in info["approximations"]}
    assert approx[16]["exact"] is True and approx[16]["energy_captured"] == pytest.approx(1.0, abs=1e-9)
    assert all("approximation" in a["label"].lower() for a in info["approximations"][1:])
    # preview rank-2 is exact for this known rank-2 matrix; rank-1 is labelled approximate with a measured error
    pv2 = W.preview_patch("low_rank", {"names": [name], "rank": 2}, measure=False)
    d2 = pv2["patch"]["details"]
    assert d2["rank"] == 2 and d2["exact_full_rank"] is False and d2["approximation"] is True
    assert d2["energy_captured"] == pytest.approx(1.0, abs=1e-5)
    assert pv2["patch"]["reconstruction_error"]["max_abs"] < 1e-4
    assert pv2["patch"]["memory"]["simulated_bytes"] == 2 * (16 + 16) * 4
    assert pv2["patch"]["memory"]["actual_edited_bytes"] == 16 * 16 * 4
    pv1 = W.preview_patch("low_rank", {"names": [name], "rank": 1}, measure=False)
    d1 = pv1["patch"]["details"]
    assert d1["approximation"] is True and d1["energy_captured"] < 1.0
    expected_rel = math.sqrt(max(0.0, 1.0 - float((torch.linalg.svdvals(m.W[name])[:1] ** 2).sum() / (torch.linalg.svdvals(m.W[name]) ** 2).sum())))
    assert d1["reconstruction_error"]["rel_l2"] == pytest.approx(expected_rel, rel=1e-3, abs=1e-4)
    # live low-rank with measured effect, then undo restores exact held-out logits
    before = m.W[name].clone()
    res = W.apply_patch("low_rank", {"names": [name], "rank": 1, "probe_text": "abc"})
    assert res["effect"]["measured"] is True
    assert res["effect"]["comparison"]["max_abs_diff"] > 0.0
    assert res["cache_invalidation"]["event"]["op"] == "invalidate"
    undo = W.undo(probe_text="abc")
    assert undo["effect"]["restore"]["restored_exact"] is True
    assert undo["effect"]["restore"]["comparison"]["max_abs_diff"] == 0.0
    assert undo["restored"]["restored_exact_to_baseline_logits"] is True
    assert torch.equal(m.W[name], before)


def test_constant_group_quantization_and_affine_negative_extremes(tmp_path):
    m, tok, s, W = _ws(tmp_path / "quant")
    name = "model.layers.0.self_attn.q_proj.weight"
    rows = torch.randn(16, 16, generator=torch.Generator().manual_seed(9)) * 0.3
    rows[0] = -3.5
    rows[1] = -3.5
    rows[2] = 2.25
    rows[3] = 0.0
    m.W[name] = rows.clone()
    pv = W.preview_patch("quantize", {"names": [name], "bits": 4, "group_axis": "row"}, measure=False)
    d = pv["patch"]["details"]
    assert d["bits"] == 4 and d["group_axis"] == "row" and d["group_axes"] == ["out"] and d["reduce_axes"] == ["in"]
    assert d["rounding"] == "nearest_even" and d["qmin"] == -8 and d["qmax"] == 7
    assert d["group_count"] == 16 and len(d["scales"]) == 16 and len(d["zero_points"]) == 16
    assert d["constant_groups"] == 4 and d["constant_group_max_error"] == 0.0
    assert d["constant_group_max_error"] <= 0.0
    # captured rows keep exact reconstructed constants via the float32 materialized tensor
    qres = W.apply_patch("quantize", {"names": [name], "bits": 4, "group_axis": "row"})
    after = m.W[name]
    assert torch.equal(after[0], torch.full_like(after[0], -3.5))
    assert torch.equal(after[1], torch.full_like(after[1], -3.5))
    assert torch.equal(after[2], torch.full_like(after[2], 2.25))
    assert torch.equal(after[3], torch.zeros_like(after[3]))
    assert qres["patch"]["changed_values"] > 0
    assert qres["patch"]["memory"]["actual_edited_bytes"] == 16 * 16 * 4
    assert qres["patch"]["memory"]["simulated_bytes"] < qres["patch"]["memory"]["actual_edited_bytes"]
    sim = qres["patch"]["details"]["simulated_memory"]
    assert sim["packed_code_bytes"] == math.ceil(256 * 4 / 8)
    assert sim["scale_bytes"] == 16 * 4 and sim["zero_point_bytes"] == 16
    assert sim["total_bytes"] == sim["packed_code_bytes"] + sim["scale_bytes"] + sim["zero_point_bytes"]
    # all-negative group with extreme spread: zero point clamps and clipping is reported honestly
    neg = torch.full((16, 16), -1.0)
    neg[0, 0] = -2.0
    neg[0, 1] = -0.25
    m.W[name] = neg.clone()
    pneg = W.preview_patch("quantize", {"names": [name], "bits": 4, "group_axis": "tensor"}, measure=False)
    dn = pneg["patch"]["details"]
    assert dn["negative_extremes"]["min"] == pytest.approx(-2.0)
    assert dn["zero_point_clipping"]["groups_clamped"] == 1
    assert dn["clipping"]["low"] > 0 and dn["clipping"]["total"] >= dn["clipping"]["low"]
    assert math.isfinite(dn["reconstruction_error"]["max_abs"]) and dn["reconstruction_error"]["max_abs"] > 0
    # symmetric mode represents the negative extreme exactly without clipping
    psym = W.preview_patch("quantize", {"names": [name], "bits": 4, "group_axis": "tensor", "symmetric": True}, measure=False)
    ds = psym["patch"]["details"]
    assert ds["symmetric"] is True and ds["clipping"]["total"] == 0
    assert ds["negative_extremes"]["min_quantized"] == -7
    assert ds["reconstruction_error"]["max_abs"] > 0
    # quantization changes held-out logits; undo restores exactly
    before = m.W[name].clone()
    res = W.apply_patch("quantize", {"names": [name], "bits": 4, "group_axis": "row", "probe_text": "abc"})
    assert res["effect"]["comparison"]["max_abs_diff"] > 0
    u = W.undo(probe_text="abc")
    assert u["effect"]["restore"]["restored_exact"] is True and torch.equal(m.W[name], before)


def test_true_tied_storage_vs_equal_values_and_shared_alias_undo_with_invalidation(tmp_path):
    # true tied storage: one tensor carries both embed and unembed use sites
    m, tok, s, W = _ws(tmp_path / "tied", tied=True)
    pair = W.inspect()["summary"]["tied_embeddings"]
    assert pair["alias_kind"] == "true_tied_storage" and pair["storage_shared"] is True and pair["lm_head_tensor_present"] is False
    embed = "model.embed_tokens.weight"
    sites = W.use_sites(embed, 3, 2)["cell"]["use_sites"]
    assert [x["operation"] for x in sites] == ["embed", "logits"]
    s.process_pending()
    orig_tensor = m.original[embed].clone()
    snap_logits, _ = _probe_logits(m, tok.encode("abc"))
    res = W.apply_patch("noise", {"names": [embed], "std": 0.2, "seed": 5, "probe_text": "abc"})
    assert res["patch"]["changed_values"] > 0
    assert torch.equal(m.original[embed], orig_tensor)  # immutable original
    assert res["cache_invalidation"]["event"]["op"] == "invalidate"
    assert res["cache_invalidation"]["event"]["reason"] == "weights_patch"
    assert s.cache.log[-1]["op"] == "invalidate"
    assert s.cache.log[-1]["model_version_after"] == m.version
    assert res["cache_invalidation"]["exact_bytes"]["after"] == int(s.cache.nbytes())
    changed_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert not torch.equal(changed_logits, snap_logits)
    undo = W.undo(probe_text="abc")
    assert undo["effect"]["restore"]["restored_exact"] is True
    assert undo["restored"]["restored_exact_to_baseline_logits"] is True
    assert torch.equal(m.W[embed], orig_tensor.float())
    assert "model.embed_tokens.weight" not in m.modified
    restored_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert torch.equal(restored_logits, snap_logits)
    assert compare_weight_logits(restored_logits, snap_logits, tok, label_a="restored", label_b="before")["exact_equal"] is True
    # redo reapplies exactly and another undo restores again
    redo = W.redo(probe_text="abc")
    assert redo["effect"]["restore"]["restored_exact"] is True
    assert not torch.equal(m.W[embed], orig_tensor.float())
    assert W.undo(probe_text="abc")["restored"]["restored_exact_to_baseline_logits"] is True
    # every live mutation logged invalidation events in KVCache log
    ops = [e["op"] for e in s.cache.log[-3:]]
    assert ops == ["invalidate", "invalidate", "invalidate"]

    # equal values with distinct storage: edits must not propagate
    m2, tok2, s2, W2 = _ws(tmp_path / "equal_distinct", tied=False, equal_distinct=True)
    pair2 = W2.inspect()["summary"]["tied_embeddings"]
    assert pair2["alias_kind"] == "equal_values_distinct_storage"
    assert pair2["storage_shared"] is False and pair2["equal_values"] is True
    lm_before = m2.W["lm_head.weight"].clone()
    embed_before = m2.W["model.embed_tokens.weight"].clone()
    res2 = W2.apply_patch("noise", {"names": ["model.embed_tokens.weight"], "std": 0.2, "seed": 7, "include_model": False}, measure=False)
    assert res2["changed"] is True
    assert not torch.equal(m2.W["model.embed_tokens.weight"], embed_before)
    assert torch.equal(m2.W["lm_head.weight"], lm_before)
    undo2 = W2.undo(measure=False)
    assert torch.equal(m2.W["model.embed_tokens.weight"], embed_before)
    assert torch.equal(m2.W["lm_head.weight"], lm_before)

    # distinct values with separate lm_head are also distinct
    m3, tok3, s3, W3 = _ws(tmp_path / "distinct", tied=False, equal_distinct=False)
    p3 = W3.inspect()["summary"]["tied_embeddings"]
    assert p3["alias_kind"] == "distinct" and p3["storage_shared"] is False and p3["equal_values"] is False


def test_invalid_shapes_and_parameters_are_typed_and_never_partially_mutate(tmp_path):
    m, tok, s, W = _ws(tmp_path / "invalid")
    name = "model.layers.0.self_attn.q_proj.weight"
    before = {n: t.clone() for n, t in m.W.items()}
    version = m.version
    s_rev = s.revision
    bad = [
        ("cells", {"names": [name], "cells": [[99, 0, 1.0]]}, "cell_out_of_range"),
        ("cells", {"names": [name], "cells": [[0, 0]]}, "invalid_cell_format"),
        ("cells", {"names": [name], "cells": []}, "invalid_cells"),
        ("rows", {"names": [name], "rows": [99], "mode": "zero"}, "row_out_of_range"),
        ("blocks", {"names": [name], "r0": 5, "r1": 2, "c0": 0, "c1": 3, "mode": "zero"}, "invalid_region"),
        ("low_rank", {"names": [name], "rank": 17}, "rank_out_of_range"),
        ("low_rank", {"names": ["model.norm.weight"], "rank": 1}, "low_rank_requires_2d"),
        ("quantize", {"names": [name], "bits": 1}, "bits_out_of_range"),
        ("quantize", {"names": [name], "bits": 17}, "bits_out_of_range"),
        ("quantize", {"names": [name], "bits": 4, "group_axis": "diagonal"}, "invalid_group_axis"),
        ("quantize", {"names": [name], "bits": 4, "rounding": "stochastic"}, "invalid_rounding"),
        ("prune", {"names": [name], "fraction": 1.0}, "invalid_fraction"),
        ("noise", {"names": [name], "std": -1}, "invalid_std"),
        ("scale", {"names": [name], "factor": float("nan")}, "nonfinite_number"),
        ("noise", {"names": ["missing.weight"], "std": 0.1}, "unknown_tensor"),
        # multiple targets where the second is invalid must not partially patch the first
        ("cells", {"names": [name, "model.layers.0.self_attn.k_proj.weight"], "cells": [[10, 0, 1.0]]}, "cell_out_of_range"),
    ]
    for op, params, reason in bad:
        with pytest.raises(WeightsError) as ei:
            W.preview_patch(op, params, measure=False)
        assert ei.value.status == 400 and ei.value.details.get("reason") == reason, (op, params, ei.value.details)
        with pytest.raises(WeightsError) as ei2:
            W.apply_patch(op, params, measure=False)
        assert ei2.value.details.get("reason") == reason
    # nothing changed after all rejected patches
    assert m.version == version and s.revision == s_rev
    assert all(torch.equal(m.W[n], before[n]) for n in before)
    assert not m.modified and not W.workspace_summary()["entries"]


def test_branch_workspace_isolation_idempotent_commands_and_stale_preview(tmp_path):
    m, tok, s, W = _ws(tmp_path / "ws", ids=(3, 7, 3))
    name = "model.layers.0.mlp.down_proj.weight"
    prev = W.workspace_preview({"op": "preview", "params": {"op": "noise", "name": name, "std": 0.2, "seed": 3}, "expected_session_revision": s.revision})
    assert prev["ok"] and prev["read_only_preview"] and prev["parent_untouched"]
    assert prev["effect"]["measured"] and prev["effect"]["restore"]["restored_exact"] is True
    before = m.W[name].clone()
    assert torch.equal(m.W[name], before) and m.version == 0
    # stale preview revision rejected
    with pytest.raises(WeightsError) as ei:
        W.workspace_preview({"op": "preview", "params": {"op": "noise", "name": name}, "expected_session_revision": s.revision + 5})
    assert ei.value.code == "stale" and ei.value.status == 409
    # command apply and exact replay idempotency
    cmd_body = {"command_id": "ws-1", "op": "apply", "params": {"op": "scale", "name": name, "factor": 0.5, "probe_text": "abc"}, "expected_session_revision": s.revision}
    first = W.workspace_command(cmd_body)
    assert first["ok"] and first["changed"] and first["command"]["replayed"] is False
    rev_after = s.revision
    second = W.workspace_command(cmd_body)
    assert second["command"]["replayed"] is True and second["workspace_revision"] == first["workspace_revision"]
    assert s.revision == rev_after  # replay did not re-apply
    # same command_id with different params is rejected
    with pytest.raises(WeightsError) as ei:
        W.workspace_command({**cmd_body, "params": {"op": "scale", "name": name, "factor": 0.25}})
    assert ei.value.code == "command_conflict" and ei.value.status == 409
    # undo/redo through workspace commands, then branch switch isolates history
    un = W.workspace_command({"command_id": "ws-u1", "op": "undo", "params": {"include_model": True, "probe_text": "abc"}, "expected_session_revision": s.revision})
    assert un["ok"] and un["restored"]["restored_exact_to_baseline_logits"] is True
    assert torch.equal(m.W[name], before)
    re = W.workspace_command({"command_id": "ws-r1", "op": "redo", "params": {"include_model": True, "probe_text": "abc"}, "expected_session_revision": s.revision})
    assert re["ok"] and re["restored"]["restored_exact_to_baseline_logits"] is True
    # fork creates a different branch -> independent workspace stack
    s.fork(1, "branch-test")
    assert W.workspace_summary()["undo_count"] == 0 and W.workspace_summary()["entries"] == []
    with pytest.raises(WeightsError) as ei:
        W.undo(measure=False)
    assert ei.value.status == 409 and ei.value.details.get("reason") == "undo_empty"


def test_control_weights_apply_checkpoint_rollback_and_stale_replay_invalidation(tmp_path):
    m, tok, s, W = _ws(tmp_path / "control")
    ctl = ControlManager(s, default_lease_seconds=120)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=False, prefill="parallel")
    rec = ctl._controls[start["control_id"]]
    # step to pending_input so history has an older checkpoint at the old model fingerprint
    for i in range(4):
        snap = ctl.status(__import__("lab.control", fromlist=["StatusRequest"]).StatusRequest(control_id=start["control_id"], owner_capability=start["owner_capability"])).body
        if (snap.get("boundary") or {}).get("next_stage") == "pending_input":
            break
        r = ctl.step(_control_req(StepRequest, start, f"cstep-{i}"))
        assert r.status == 200, r.body
        start = {**start, "revision": r.body["revision"], "cursor": r.body["cursor"]}
    old_cps = [cp for cp in rec.history.checkpoints if cp.fingerprints.get("model") == H.model_fingerprint(m)]
    assert old_cps, "expected a pre-edit checkpoint at the old model fingerprint"
    old_cp = old_cps[0]
    # inspect preview is read-only, bound to control revisions
    name = "model.layers.0.mlp.down_proj.weight"
    orig = m.W[name].clone()
    pv = ctl.weights_preview(_control_req(WeightsPreviewRequest, start, "wprev-1", op="preview", params={"op": "quantize", "name": "model.layers.0.mlp.down_proj.weight", "bits": 4, "group_axis": "row"}))
    assert pv.status == 200 and pv.body["ok"] and pv.body["read_only_preview"] and pv.body["parent_untouched"]
    assert pv.body["effect"]["restore"]["restored_exact"] is True
    version_before = m.version
    assert m.version == version_before and torch.equal(m.W[name], orig)
    # apply live weights patch -> event + checkpoint + invalidation, retained logits/queue preserved
    apply_req = _control_req(
        WeightsApplyRequest, start, "wapply-1", op="apply",
        params={"op": "quantize", "name": name, "bits": 4, "group_axis": "row", "probe_text": "abc"},
    )
    ap = ctl.weights_apply(apply_req)
    assert ap.status == 200 and ap.body["ok"], ap.body
    wr = ap.body["weights_result"]
    assert wr["changed"] and wr["event_index"] is not None and wr["checkpoint_id"]
    assert wr["replay"]["truthful"] is True
    assert wr["cache_invalidation"]["event"]["op"] == "invalidate"
    assert wr["effect"]["measured"] and wr["effect"]["comparison"]["max_abs_diff"] > 0
    ev = rec.history.events[-1]
    assert ev["operation"] == "weights_edit" and ev["phase"] == "weights"
    new_cp = rec.history.checkpoints[-1]
    assert new_cp.reason == "weights_edit" and new_cp.fingerprints["model"] == H.model_fingerprint(m)
    # stale replay invalidation: older checkpoint's model fingerprint no longer matches live weights
    with pytest.raises(H.ReplayError) as rei:
        H.validate_checkpoint_compat(old_cp, m, tok)
    assert rei.value.code == "incompatible_revision" and rei.value.details.get("reason") == "model_fingerprint_changed"
    # newer post-edit checkpoint remains compatible
    H.validate_checkpoint_compat(new_cp, m, tok)
    # exact replay of the same command returns stored result without double apply
    rev1, cur1 = ap.body["revision"], ap.body["cursor"]
    replay = ctl.weights_apply(apply_req)
    assert replay.status == 200 and replay.body["command"]["replayed"] is True
    # reusing the command id with a different request/current cursor conflicts
    conflict = ctl.weights_apply(_control_req(WeightsApplyRequest, start, "wapply-1", revision=rev1, cursor=cur1, op="apply",
        params={"op": "quantize", "name": name, "bits": 4, "group_axis": "row", "probe_text": "abc"}))
    assert conflict.status == 409 and conflict.body["error"]["code"] == "command_conflict"
    # undo returns exact baseline held-out logits and tensor
    un = ctl.weights_apply(_control_req(WeightsApplyRequest, start, "wundo-1", revision=rev1, cursor=cur1, op="undo", params={"probe_text": "abc"}))
    assert un.status == 200 and un.body["ok"], un.body
    ur = un.body["weights_result"]
    assert ur["restored"]["restored_exact_to_baseline_logits"] is True
    assert ur["effect"]["restore"]["restored_exact"] is True
    assert ur["effect"]["restore"]["comparison"]["max_abs_diff"] == 0.0
    assert torch.equal(m.W[name], orig)
    assert not m.modified
    # stale cursor/revision rejected without mutation
    rev2, cur2 = un.body["revision"], un.body["cursor"]
    stale = ctl.weights_apply(_control_req(WeightsApplyRequest, start, "wundo-stale", revision=rev2, cursor="bogus", op="undo", params={}))
    assert stale.status == 409 and stale.body["error"]["code"] == "stale"
    assert stale.body["error"]["details"]["reason"] == "cursor_mismatch"
    # invalid patch inside control is typed and leaves weights/versions unchanged
    bad = ctl.weights_apply(_control_req(WeightsApplyRequest, start, "wbad-1", revision=rev2, cursor=cur2, op="apply", params={"op": "cells", "name": name, "cells": [[999, 0, 1.0]]}))
    assert bad.status == 400 and bad.body["error"]["details"]["reason"] == "cell_out_of_range"
    assert torch.equal(m.W[name], orig) and m.version == un.body["model_version"]
    # rollback on failed internal apply (invalid probe text checked before mutation; use a forced failure via bad op)
    fail = ctl.weights_apply(_control_req(WeightsApplyRequest, start, "wbad-2", revision=rev2, cursor=cur2, op="apply", params={"op": "noise", "name": "does.not.exist", "std": 0.1}))
    assert fail.status == 400 and fail.body["error"]["details"]["reason"] == "unknown_tensor"
    assert torch.equal(m.W[name], orig)


def test_branch_switch_restore_preserves_effective_parent_and_child_weights(tmp_path):
    m, tok, s, W = _ws(tmp_path / "branch_weights", tied=True, ids=(3, 7, 3, 5))
    name = "model.layers.0.mlp.down_proj.weight"
    base = m.W[name].clone()
    parent_branch = s.branch
    # a sibling branch created before any v2 weight patch must stay at the baseline weights
    sibling = s.fork(1, "sibling-before-patch")
    sibling_branch = sibling["id"]
    s.checkout(parent_branch)
    p_base, _ = _probe_logits(m, tok.encode("abc"))
    r1 = W.apply_patch("noise", {"names": [name], "std": 0.25, "seed": 2, "probe_text": "abc"})
    parent_w = m.W[name].clone()
    assert not torch.equal(parent_w, base)
    parent_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert not torch.equal(parent_logits, p_base)
    # fork inherits the parent's actual effective weights; the child has its own patch stack
    child = s.fork(2, "child")
    child_branch = child["id"]
    assert torch.equal(m.W[name], parent_w)
    assert W.workspace_summary()["undo_count"] == 0 and W.workspace_summary()["entries"] == []
    r2 = W.apply_patch("scale", {"names": [name], "factor": 0.5, "probe_text": "abc"})
    child_w = m.W[name].clone()
    assert torch.equal(child_w, parent_w * 0.5)
    child_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert not torch.equal(child_logits, parent_logits)
    # switching back restores the parent's effective weights, not the child patch, and invalidates cache
    events_before = len(s.cache.log)
    s.checkout(parent_branch)
    assert torch.equal(m.W[name], parent_w)
    sw_parent = s._last_branch_weight_switch
    assert sw_parent["changed"] is True and sw_parent["to_branch"] == parent_branch
    assert sw_parent["cache_invalidation"]["event"]["op"] == "invalidate"
    assert sw_parent["cache_invalidation"]["event"]["reason"] == "branch_weights_restore"
    assert len(s.cache.log) > events_before
    parent_restored_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert torch.equal(parent_restored_logits, parent_logits)
    assert W.workspace_summary()["undo_count"] == 1
    # switching to the untouched sibling restores baseline (pre-v2) weights and exact baseline logits
    s.checkout(sibling_branch)
    assert torch.equal(m.W[name], base)
    sibling_logits, _ = _probe_logits(m, tok.encode("abc"))
    assert torch.equal(sibling_logits, p_base)
    assert s._last_branch_weight_switch["changed"] is True
    # child branch restores its own edited effective weights, then undo restores fork-inherited parent state
    s.checkout(child_branch)
    assert torch.equal(m.W[name], child_w)
    assert torch.equal(_probe_logits(m, tok.encode("abc"))[0], child_logits)
    assert W.workspace_summary()["undo_count"] == 1
    un_child = W.undo(probe_text="abc")
    assert un_child["restored"]["restored_exact_to_baseline_logits"] is True
    assert torch.equal(m.W[name], parent_w)
    assert torch.equal(_probe_logits(m, tok.encode("abc"))[0], parent_logits)
    # undo on the parent restores baseline without leaking into the child branch
    s.checkout(parent_branch)
    assert torch.equal(m.W[name], parent_w)
    un_parent = W.undo(probe_text="abc")
    assert un_parent["restored"]["restored_exact_to_baseline_logits"] is True
    assert torch.equal(m.W[name], base)
    assert torch.equal(_probe_logits(m, tok.encode("abc"))[0], p_base)
    s.checkout(child_branch)
    assert torch.equal(m.W[name], parent_w)  # child remains at its own undone state
    assert torch.equal(_probe_logits(m, tok.encode("abc"))[0], parent_logits)


def test_control_weights_edit_rejected_at_pre_draw_sample_stage_then_allowed_after_forward_boundary(tmp_path):
    from lab.control import RunUntilRequest, RunUntilTarget, StatusRequest

    m, tok, s, W = _ws(tmp_path / "pre_draw", tied=True)
    ctl = ControlManager(s, default_lease_seconds=120)
    start = _start(ctl, s, prompt="abc", prompt_mode="raw", generate=True, prefill="parallel", max_tokens=2)
    ru = ctl.run_until(_control_req(
        RunUntilRequest, start, "w-run-to-forward", max_steps=1000,
        until=RunUntilTarget(kind="operation", operation="forward"),
    ))
    assert ru.status == 200, ru.body
    start = {**start, "revision": ru.body["revision"], "cursor": ru.body["cursor"]}
    assert ru.body["state"] == "paused" and ru.body["run"]["next_stage"] == "sample"
    rec = ctl._controls[start["control_id"]]
    assert rec.run._last_logits is not None
    pre_edit_logits = rec.run._last_logits.detach().clone()
    name = "model.layers.0.mlp.down_proj.weight"
    orig = m.W[name].clone()
    model_v = m.version
    s_rev = s.revision
    cache_v = s.cache.version
    cache_log_len = len(s.cache.log)
    cache_bytes = int(s.cache.nbytes())
    events_before = len(rec.history.events)

    # direct apply at pre-draw/sample stage must be rejected with explicit recompute guidance, no mutation
    bad = ctl.weights_apply(_control_req(
        WeightsApplyRequest, start, "w-pre-draw", op="apply",
        params={"op": "scale", "name": name, "factor": 0.5, "probe_text": "abc"},
    ))
    assert bad.status == 409 and bad.body["ok"] is False
    err = bad.body["error"]
    assert err["code"] == "invalid_transition"
    assert err["details"]["reason"] == "stale_pre_edit_logits"
    assert err["details"]["stage"] == "sample" and err["details"]["recompute_required"] is True
    assert err["details"]["retained_logits_present"] is True
    assert err["details"]["guidance"] == "step_to_pending_input_or_restart"
    assert "recomputed" in err["message"] and "stale pre-edit logits" in err["message"]
    assert torch.equal(m.W[name], orig) and m.version == model_v and s.revision == s_rev
    assert int(s.cache.nbytes()) == cache_bytes and len(s.cache.log) == cache_log_len
    assert len(rec.history.events) == events_before
    assert rec.run._last_logits is not None and torch.equal(rec.run._last_logits, pre_edit_logits)
    # read-only preview is still allowed at this stage and does not mutate live state
    pv = ctl.weights_preview(_control_req(
        WeightsPreviewRequest, start, "w-pre-draw-preview", op="preview",
        params={"op": "scale", "name": name, "factor": 0.5, "probe_text": "abc"},
    ))
    assert pv.status == 200 and pv.body["ok"] and pv.body["read_only_preview"] is True
    assert pv.body["effect"]["comparison"]["max_abs_diff"] > 0
    assert torch.equal(m.W[name], orig) and torch.equal(rec.run._last_logits, pre_edit_logits)
    # summary exposes the edit-safety guard to the debugger UI
    st = ctl.status(StatusRequest(control_id=start["control_id"], owner_capability=start["owner_capability"])).body
    assert st["weights"]["edit_safety"]["stale_pre_edit_logits"] is True
    assert st["weights"]["edit_safety"]["safe_to_apply_weights"] is False
    assert st["weights"]["edit_safety"]["recompute_required"] is True

    # step through sample/draw/decode/append to the next pending_input forward boundary
    cur_req = start
    reached = False
    for i in range(400):
        r = ctl.step(_control_req(StepRequest, cur_req, f"w-step-{i}"))
        assert r.status == 200, r.body
        cur_req = {**cur_req, "revision": r.body["revision"], "cursor": r.body["cursor"]}
        b = r.body.get("boundary") or {}
        if b.get("next_stage") == "pending_input":
            reached = True
            break
    assert reached, "did not reach pending_input after pre-draw sample stages"
    # a draw completed; old retained logits were cleared/replaced only by the next real forward
    assert ctl._controls[start["control_id"]].run._last_logits is None
    st2 = ctl.status(StatusRequest(control_id=start["control_id"], owner_capability=start["owner_capability"])).body
    assert st2["weights"]["edit_safety"]["stale_pre_edit_logits"] is False
    # apply at pending_input is allowed; cache invalidates and next forward recomputes logits under edited weights
    ap = ctl.weights_apply(_control_req(
        WeightsApplyRequest, cur_req, "w-after-boundary", op="apply",
        params={"op": "scale", "name": name, "factor": 0.5, "probe_text": "abc"},
    ))
    assert ap.status == 200 and ap.body["ok"], ap.body
    assert torch.equal(m.W[name], orig * 0.5)
    assert ap.body["weights_result"]["cache_invalidation"]["event"]["op"] == "invalidate"
    cur_req = {**cur_req, "revision": ap.body["revision"], "cursor": ap.body["cursor"]}
    # running to the next forward produces logits with the edited weights, not the stale pre-edit logits
    ru2 = ctl.run_until(_control_req(
        RunUntilRequest, cur_req, "w-run-next-forward", max_steps=2000,
        until=RunUntilTarget(kind="operation", operation="forward"),
    ))
    assert ru2.status == 200, ru2.body
    assert ru2.body["state"] == "paused" and ru2.body["run"]["next_stage"] == "sample"
    new_logits = ctl._controls[start["control_id"]].run._last_logits.detach().clone()
    assert new_logits.shape == pre_edit_logits.shape
    assert not torch.equal(new_logits, pre_edit_logits)
    # undo is also rejected at the new pre-draw sample stage (would make retained logits stale again)
    cur_req = {**cur_req, "revision": ru2.body["revision"], "cursor": ru2.body["cursor"]}
    bad_undo = ctl.weights_apply(_control_req(WeightsApplyRequest, cur_req, "w-undo-pre-draw", op="undo", params={"probe_text": "abc"}))
    assert bad_undo.status == 409 and bad_undo.body["error"]["details"]["reason"] == "stale_pre_edit_logits"
    assert torch.equal(m.W[name], orig * 0.5)
    assert torch.equal(ctl._controls[start["control_id"]].run._last_logits, new_logits)
