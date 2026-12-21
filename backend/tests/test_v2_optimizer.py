"""Focused checks for ticket 45: stepwise SGD/AdamW optimizer inspector.

Covers first two SGD-with-momentum and AdamW steps against torch.optim,
global-norm clipping, valid-token weighted accumulation (unequal microbatches
vs equivalent batch), zero vs missing gradient, edited-gradient handoff, tied
parameters updated once, precommit pause, fork state edits, freezing groups,
moment reset, non-finite atomic rollback, and skipped-update preservation.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest
import torch

from lab import optimizer as O
from lab.backward import BackwardManager
from lab.session import Session

from test_v2_backward import (
    _Tok,
    _batch,
    _live_snapshot,
    _assert_live_same,
    _model,
    _run_all,
    _start,
)


def _tmp(prefix):
    return Path(tempfile.mkdtemp(prefix=prefix))


def _traces_for(model, tok, batch, **extra):
    mgr = BackwardManager(ttl_seconds=60)
    started = _start(mgr, model, tok, batch, **extra)
    sess = _run_all(mgr, started["trace_id"])
    assert sess.status == "completed"
    return mgr, sess


def _start_opt(manager, bmgr, trace, model, tok, config=None):
    body = {"trace_id": trace.trace_id}
    if config is not None:
        body["config"] = config
    return manager.start(
        body, backward_manager=bmgr, model=model, tok=tok,
        model_revision=1, model_id="tiny", model_info={}, live_session=None,
    )


def _param_entry(res, name):
    return next(p for p in res["params"] if p["param"] == name)


def _row(ids, labels, mask, seg):
    return (list(ids), list(labels), list(mask), list(seg))


BATCH_A = _row([3, 7, 3, 5], [7, 3, 5, 1], [True] * 4, [0, 0, 0, 0])


def test_pure_sgd_momentum_adamw_schedules_and_clipping_match_torch():
    torch.manual_seed(5)
    w0 = torch.randn(3, 4)
    g1 = torch.randn(3, 4)
    g2 = torch.randn(3, 4)
    # SGD + momentum: exactly torch.optim.SGD (dampening=0, first buffer = grad)
    p = w0.clone(); ref = w0.clone(); buf = None
    opt = torch.optim.SGD([ref], lr=0.05, momentum=0.9)
    for g in (g1, g2):
        out = O.sgd_update(p, g, lr=0.05, momentum=0.9, momentum_buffer=buf)
        p, buf = out["weight_after"], out["momentum_buffer_after"]
        opt.zero_grad(); ref.grad = g.clone(); opt.step()
        assert torch.allclose(p, ref, atol=1e-7, rtol=0)
    # AdamW: exactly torch.optim.AdamW (decoupled decay + bias-corrected moments)
    p = w0.clone(); ref = w0.clone(); m = v = None; ps = 0
    opt = torch.optim.AdamW([ref], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    for g in (g1, g2):
        out = O.adamw_update(p, g, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1,
                             exp_avg=m, exp_avg_sq=v, param_step=ps)
        p, m, v, ps = out["weight_after"], out["exp_avg_after"], out["exp_avg_sq_after"], out["param_step_after"]
        opt.zero_grad(); ref.grad = g.clone(); opt.step()
        assert torch.allclose(p, ref, atol=1e-7, rtol=0)
    # global-norm clipping exact coefficient
    cg = {"a": torch.tensor([3.0, 4.0]), "b": torch.tensor([0.0, 0.0])}
    clip = O.clip_global_norm(cg, 2.5)
    assert clip["global_grad_norm"] == pytest.approx(5.0)
    assert clip["coefficient"] == pytest.approx(2.5 / (5.0 + 1e-6))
    assert clip["applied"] is True
    assert torch.equal(clip["clipped_grads"]["a"], cg["a"] * clip["coefficient"])
    # warmup + constant / linear / cosine schedules
    lin = {"type": "linear", "warmup_steps": 2, "total_steps": 6, "min_lr_ratio": 0.2}
    assert O.schedule_multiplier(lin, 0)["factor"] == pytest.approx(0.5)
    assert O.schedule_multiplier(lin, 1)["factor"] == pytest.approx(1.0)
    assert O.schedule_multiplier(lin, 2)["factor"] == pytest.approx(1.0)
    assert O.schedule_multiplier(lin, 4)["factor"] == pytest.approx(0.6)
    assert O.schedule_multiplier(lin, 6)["factor"] == pytest.approx(0.2)
    cos = {"type": "cosine", "warmup_steps": 0, "total_steps": 4, "min_lr_ratio": 0.0}
    assert O.schedule_multiplier(cos, 0)["factor"] == pytest.approx(1.0)
    assert O.schedule_multiplier(cos, 2)["factor"] == pytest.approx(0.5)
    assert O.schedule_multiplier(cos, 4)["factor"] == pytest.approx(0.0)
    const = {"type": "constant", "warmup_steps": 1, "total_steps": None, "min_lr_ratio": 0.0}
    assert O.schedule_multiplier(const, 0)["factor"] == pytest.approx(1.0)
    assert O.schedule_multiplier(const, 3)["factor"] == pytest.approx(1.0)


def test_first_two_sgd_and_adamw_steps_match_torch_optim_and_commit():
    tok = _Tok()
    batch = _batch(tok, [BATCH_A])
    for optimizer_kind in ("sgd", "adamw"):
        model = _model(_tmp(f"opt_{optimizer_kind}_"), tied=True)
        live_session = Session(model, tok, auto_compose=False)
        live_session.set_ids([3, 7, 3]); live_session.reset_cache()
        snap = _live_snapshot(model)
        opt_mgr = O.OptimizerManager(ttl_seconds=60)
        ref_params = {n: model.W[n].detach().clone().requires_grad_(True) for n in model.W}
        if optimizer_kind == "sgd":
            cfg = {"optimizer": "sgd", "lr": 0.05, "momentum": 0.9, "weight_decay": 0.0,
                   "no_decay": [], "clip_norm": 0.25}
            ref_opt = torch.optim.SGD([{"params": list(ref_params.values()), "weight_decay": 0.0}],
                                      lr=0.05, momentum=0.9)
        else:
            cfg = {"optimizer": "adamw", "lr": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
                   "weight_decay": 0.05, "no_decay": ["*norm*", "*embed*"], "clip_norm": None}
            decayed, undecayed = [], []
            for n, p in ref_params.items():
                (undecayed if ("norm" in n or "embed" in n) else decayed).append(p)
            ref_opt = torch.optim.AdamW(
                [{"params": decayed, "weight_decay": 0.05}, {"params": undecayed, "weight_decay": 0.0}],
                lr=0.01, betas=(0.9, 0.999), eps=1e-8,
            )
        prev_model_version = model.version
        sid = None
        for step_idx in (1, 2):
            bmgr, trace = _traces_for(model, tok, batch, smoothing=0.1)
            if step_idx == 1:
                started = _start_opt(opt_mgr, bmgr, trace, model, tok, cfg)
                sid = started["session_id"]
                assert started["status"] == "ready"
                assert started["handoff"]["valid_token_weight"] == pytest.approx(4.0)
                assert started["session"]["memory"]["fits_limit"]
            else:
                handed = opt_mgr.handoff({"session_id": sid, "trace_id": trace.trace_id},
                                         backward_manager=bmgr, model=model, tok=tok)
                assert handed["microbatch_index"] == 1
            sess = opt_mgr.get(sid)
            assert sess.status == "ready"
            grads = {}
            for can in sess._ordered_params():
                uses = len(trace.param_branches.get(can) or [])
                if uses > 0 and can in trace.param_grads:
                    grads[can] = trace.param_grads[can].detach().float()
            res = opt_mgr.step({"session_id": sid})
            assert res["status"] == "stepped" and res["skipped"] is False
            upd = res["update"]
            assert upd["step_before"] == step_idx - 1 and upd["step_after"] == step_idx
            # precommit pause: live weights/flags/grads/RNG untouched
            _assert_live_same(model, snap)
            clip_coef = upd["clipping"]["coefficient"]
            if optimizer_kind == "sgd":
                assert upd["clipping"]["applied"] is True
                gnorm = math.sqrt(sum(float((g.double() ** 2).sum()) for g in grads.values()))
                assert upd["clipping"]["global_grad_norm"] == pytest.approx(gnorm, rel=1e-5)
                assert clip_coef == pytest.approx(0.25 / (gnorm + 1e-6), rel=1e-5)
                for n, rp in ref_params.items():
                    rp.grad = grads[n] * clip_coef
            else:
                for n, rp in ref_params.items():
                    rp.grad = grads[n]
                assert _param_entry(upd, "model.norm.weight")["no_decay"] is True
                assert _param_entry(upd, "model.norm.weight")["weight_decay"] == 0.0
                assert _param_entry(upd, "model.embed_tokens.weight")["no_decay"] is True
                assert _param_entry(upd, "model.layers.0.self_attn.q_proj.weight")["weight_decay"] == 0.05
            ref_opt.step()
            embed_entry = _param_entry(upd, "model.embed_tokens.weight")
            assert embed_entry["updated"] is True
            assert sum(1 for p in upd["params"] if p["param"] == "model.embed_tokens.weight") == 1
            assert sum(1 for p in upd["params"] if p["updated"] and p["param"] == "model.embed_tokens.weight") == 1
            for entry in upd["params"]:
                can = entry["param"]
                if not entry["updated"]:
                    continue
                local_after = sess.state["weights"][can]
                assert torch.allclose(local_after, ref_params[can].detach(), atol=2e-5, rtol=2e-5), (
                    optimizer_kind, step_idx, can)
                assert entry["weight_after"]["preview_complete"] is True
                assert torch.allclose(torch.tensor(entry["weight_after"]["values"], dtype=torch.float32),
                                      local_after.reshape(-1), atol=1e-6)
                assert entry["raw_gradient"]["preview_complete"] is True
                assert torch.allclose(torch.tensor(entry["raw_gradient"]["values"], dtype=torch.float32),
                                      grads[can].reshape(-1), atol=1e-5)
                if optimizer_kind == "adamw":
                    bc = entry["bias_correction"]
                    t = step_idx
                    assert bc["param_step"] == t
                    assert bc["bias_correction1"] == pytest.approx(1 - 0.9 ** t)
                    assert bc["bias_correction2"] == pytest.approx(1 - 0.999 ** t)
                    m = sess.state["exp_avg"][can]; v = sess.state["exp_avg_sq"][can]
                    direction = (m / (1 - 0.9 ** t)) / (torch.sqrt(v) / math.sqrt(1 - 0.999 ** t) + 1e-8)
                    assert torch.allclose(torch.tensor(entry["normalized_direction"]["values"]), direction.reshape(-1), atol=2e-6)
                    if entry["weight_decay"] > 0:
                        expected_decay = -0.01 * 0.05 * torch.tensor(entry["weight_before"]["values"])
                        assert torch.allclose(torch.tensor(entry["decoupled_decay"]["values"]), expected_decay, atol=1e-6)
                    else:
                        assert entry["weight_decay"] == 0.0
            if step_idx == 1:
                discard = opt_mgr.discard({"session_id": sid})
                assert discard["discarded"] is True and discard["status"] == "ready"
                assert opt_mgr.get(sid).global_step == 0
                _assert_live_same(model, snap)
                res = opt_mgr.step({"session_id": sid})
                upd = res["update"]
                sess = opt_mgr.get(sid)
                _assert_live_same(model, snap)
            commit = opt_mgr.commit({"session_id": sid}, model=model, live_session=live_session)
            assert commit["committed"] is True and commit["status"] == "committed"
            assert model.version == prev_model_version + 1
            assert live_session.revision > 0
            prev_model_version = model.version
            for entry in upd["params"]:
                if not entry["updated"]:
                    continue
                can = entry["param"]
                assert torch.equal(model.W[can], sess.state["weights"][can])
                assert torch.allclose(model.W[can], ref_params[can].detach(), atol=2e-5, rtol=2e-5)
            snap = _live_snapshot(model)
        # backward trace captured before the commit is stale for a new optimizer session
        with pytest.raises(O.OptimizerError) as stale_start:
            _start_opt(opt_mgr, bmgr, trace, model, tok, cfg)
        assert stale_start.value.code == "stale" and stale_start.value.details.get("reason") == "model_weights_changed"


def test_unequal_microbatches_match_equivalent_batch_with_valid_token_weighting():
    row_a = BATCH_A
    row_b = _row([5, 6, 1, 2], [6, 1, -100, -100], [True, True, False, False], [0, 0, -1, -1])
    tok = _Tok()
    combined_batch = _batch(tok, [row_a, row_b])
    batch_a = _batch(tok, [row_a])
    batch_b = _batch(tok, [row_b])
    cfg = {"optimizer": "adamw", "lr": 0.02, "weight_decay": 0.1, "no_decay": ["*norm*"],
           "clip_norm": 1.5}
    results = {}
    for label, batches in (("combined", [combined_batch]), ("micro", [batch_a, batch_b])):
        model = _model(_tmp(f"opt_{label}_"), tied=True)
        opt_mgr = O.OptimizerManager(ttl_seconds=60)
        sid = None
        for b in batches:
            bmgr, trace = _traces_for(model, tok, b, smoothing=0.1)
            if sid is None:
                started = _start_opt(opt_mgr, bmgr, trace, model, tok, cfg)
                sid = started["session_id"]
                if label == "combined":
                    assert started["handoff"]["valid_token_weight"] == pytest.approx(6.0)
            else:
                opt_mgr.handoff({"session_id": sid, "trace_id": trace.trace_id},
                                backward_manager=bmgr, model=model, tok=tok)
        sess = opt_mgr.get(sid)
        if label == "micro":
            assert sess.accum_denominator == pytest.approx(6.0)
            assert [m["valid_token_weight"] for m in sess.microbatches] == pytest.approx([4.0, 2.0])
            assert "valid_tokens" in sess.state_payload()["accumulation"]["formula"]
        res = opt_mgr.step({"session_id": sid})
        results[label] = (sess, res["update"])
    _, upd_c = results["combined"]
    _, upd_m = results["micro"]
    assert upd_c["reduction"]["total_valid_tokens"] == pytest.approx(6.0)
    assert upd_m["reduction"]["total_valid_tokens"] == pytest.approx(6.0)
    assert [m["valid_token_weight"] for m in upd_m["reduction"]["microbatches"]] == pytest.approx([4.0, 2.0])
    assert "Σ_i valid_tokens_i" in upd_m["reduction"]["formula"]
    max_raw_diff = max_weight_diff = 0.0
    for e_c, e_m in zip(upd_c["params"], upd_m["params"]):
        assert e_c["param"] == e_m["param"]
        if not e_c["updated"]:
            continue
        raw_c = torch.tensor(e_c["raw_gradient"]["values"])
        raw_m = torch.tensor(e_m["raw_gradient"]["values"])
        max_raw_diff = max(max_raw_diff, float((raw_c - raw_m).abs().max()))
        w_c = torch.tensor(e_c["weight_after"]["values"])
        w_m = torch.tensor(e_m["weight_after"]["values"])
        max_weight_diff = max(max_weight_diff, float((w_c - w_m).abs().max()))
    assert max_raw_diff < 2e-5, max_raw_diff
    assert max_weight_diff < 5e-5, max_weight_diff
    # prove weighting mattered: separate microbatch mean gradients vs weighted sum differ measurably
    raw_a, raw_b = {}, {}
    for batch, store in ((batch_a, raw_a), (batch_b, raw_b)):
        model = _model(_tmp("opt_single_"), tied=True)
        _, trace = _traces_for(model, tok, batch, smoothing=0.1)
        for can, g in trace.param_grads.items():
            if len(trace.param_branches.get(can) or []) > 0:
                store[can] = g.float()
    can = "model.layers.0.self_attn.q_proj.weight"
    weighted = (4.0 * trace_den_a * raw_a[can] + 2.0 * trace_den_b * raw_b[can]) / 6.0 if False else (4.0 * raw_a[can] + 2.0 * raw_b[can]) / 6.0
    unweighted = (raw_a[can] + raw_b[can]) / 2.0
    assert float((weighted - unweighted).abs().max()) > 1e-3
    assert torch.allclose(torch.tensor(_param_entry(upd_c, can)["raw_gradient"]["values"]),
                          weighted.reshape(-1), atol=2e-5)


def test_zero_vs_missing_edited_gradient_and_tied_parameter_updated_once():
    model = _model(_tmp("opt_zero_"), tied=True)
    tok = _Tok()
    batch = _batch(tok, [BATCH_A])
    bmgr, trace = _traces_for(
        model, tok, batch, smoothing=0.1,
        frozen_params=["model.layers.0.mlp.up_proj.weight", "model.norm.weight"],
    )
    zero_name = "model.layers.0.self_attn.q_proj.weight"
    edited = bmgr.apply_edit({"trace_id": trace.trace_id, "scope": "post_accumulation",
                              "param": zero_name, "operation": "zero", "value": 0.0})
    assert edited["applied"] is True
    snap = _live_snapshot(model)
    cfg = {"optimizer": "adamw", "lr": 0.1, "betas": [0.9, 0.999], "eps": 1e-8,
           "weight_decay": 0.5, "no_decay": [], "clip_norm": None}
    opt_mgr = O.OptimizerManager(ttl_seconds=60)
    started = _start_opt(opt_mgr, bmgr, trace, model, tok, cfg)
    sid = started["session_id"]
    assert started["handoff"]["edited"] is True
    assert zero_name in started["handoff"]["zero_param_names"]
    sess = opt_mgr.get(sid)
    q_state = sess.param_detail(zero_name)["param"]
    assert q_state["gradient_status"] == "zero" and q_state["gradient_present"] is True
    assert "model.layers.0.mlp.up_proj.weight" in started["handoff"]["frozen_param_names"]
    assert sess.param_detail("model.layers.0.mlp.up_proj.weight")["param"]["gradient_status"] == "missing"
    assert sess.param_detail("model.layers.0.mlp.up_proj.weight")["param"]["gradient_present"] is False
    l1_name = "model.norm.weight"  # frozen in backward -> missing gradient buffer
    assert sess.param_detail(l1_name)["param"]["gradient_status"] == "missing"
    res = opt_mgr.step({"session_id": sid})
    upd = res["update"]
    q_entry = _param_entry(upd, zero_name)
    assert q_entry["updated"] is True and q_entry["gradient_status"] == "zero"
    before = torch.tensor(q_entry["weight_before"]["values"], dtype=torch.float32)
    after = torch.tensor(q_entry["weight_after"]["values"], dtype=torch.float32)
    assert torch.allclose(after, before * (1.0 - 0.1 * 0.5), atol=1e-5)
    assert q_entry["raw_gradient"]["l2"] == 0.0 and q_entry["clipped_gradient"]["l2"] == 0.0
    assert q_entry["decoupled_decay"]["l2"] > 0.0
    for missing_name in ("model.layers.0.mlp.up_proj.weight", l1_name):
        entry = _param_entry(upd, missing_name)
        assert entry["updated"] is False
        assert entry["raw_gradient"] is None
        assert torch.equal(torch.tensor(entry["weight_before"]["values"]),
                           torch.tensor(entry["weight_after"]["values"]))
    # tied canonical appears once and its raw gradient is the full accumulated trace buffer (both uses)
    embed_entries = [p for p in upd["params"] if p["param"] == "model.embed_tokens.weight"]
    assert len(embed_entries) == 1 and embed_entries[0]["updated"] is True
    assert torch.allclose(torch.tensor(embed_entries[0]["raw_gradient"]["values"]),
                          trace.param_grads["model.embed_tokens.weight"].float().reshape(-1), atol=1e-6)
    _assert_live_same(model, snap)  # pending step has not touched live weights
    # pending original cannot be edited until commit/discard/fork
    with pytest.raises(O.OptimizerError) as pend_edit:
        opt_mgr.update_group({"session_id": sid, "group_id": "attention", "frozen": True})
    assert pend_edit.value.code == "pending_step"
    opt_mgr.discard({"session_id": sid})
    # freezing the attention group skips q_proj while keeping its raw gradient visible
    frozen = opt_mgr.update_group({"session_id": sid, "group_id": "attention", "frozen": True})
    assert next(g for g in frozen["groups"] if g["group_id"] == "attention")["frozen"] is True
    res3 = opt_mgr.step({"session_id": sid})
    q3 = _param_entry(res3["update"], zero_name)
    assert q3["frozen"] is True and q3["updated"] is False
    assert q3["raw_gradient"]["l2"] == 0.0  # raw gradient still shown for frozen present param
    _assert_live_same(model, snap)
    opt_mgr.discard({"session_id": sid})
    opt_mgr.update_group({"session_id": sid, "group_id": "attention", "frozen": False})
    res2 = opt_mgr.step({"session_id": sid})
    q2 = _param_entry(res2["update"], zero_name)
    assert q2["updated"] is True and q2["frozen"] is False


def test_fork_edit_reset_freeze_skip_and_nonfinite_atomic_rollback():
    model = _model(_tmp("opt_fork_"), tied=True)
    tok = _Tok()
    batch = _batch(tok, [BATCH_A])
    cfg = {"optimizer": "adamw", "lr": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
           "weight_decay": 0.0, "no_decay": [], "clip_norm": None,
           "schedule": {"type": "linear", "warmup_steps": 2, "total_steps": 6, "min_lr_ratio": 0.2}}
    # ---- nonfinite update abort leaves session/live state and scheduler intact
    bmgr, trace = _traces_for(model, tok, batch, smoothing=0.1)
    opt_mgr = O.OptimizerManager(ttl_seconds=60)
    started = _start_opt(opt_mgr, bmgr, trace, model, tok,
                         {"optimizer": "adamw", "lr": 1e55, "betas": [0.9, 0.999], "eps": 1e-8,
                          "weight_decay": 0.0, "no_decay": []})
    sid = started["session_id"]
    sess = opt_mgr.get(sid)
    pre_state = sess._snapshot_runtime()
    snap = _live_snapshot(model)
    with pytest.raises(O.OptimizerError) as exc:
        opt_mgr.step({"session_id": sid})
    assert exc.value.code == "nonfinite_update" and exc.value.details.get("weights_unchanged") is True
    assert sess.status == "ready" and sess.global_step == 0 and sess.pending is None
    assert sess.accum_denominator == pytest.approx(4.0) and sess.microbatches
    assert set(sess.state["weights"].keys()) == set(pre_state["state"]["weights"].keys())
    _assert_live_same(model, snap)
    # configure valid lr and step with schedule warmup step 0 -> factor 0.5 => lr 0.005
    opt_mgr.update_config({"session_id": sid, "lr": 0.01,
                           "schedule": {"type": "linear", "warmup_steps": 2, "total_steps": 6, "min_lr_ratio": 0.2}})
    res = opt_mgr.step({"session_id": sid})
    assert res["skipped"] is False and res["update"]["step_after"] == 1
    upd = res["update"]
    assert upd["schedule"]["factor"] == pytest.approx(0.5)
    q_name = "model.layers.0.self_attn.q_proj.weight"
    gate_name = "model.layers.0.mlp.gate_proj.weight"
    assert _param_entry(upd, q_name)["scheduled_lr"] == pytest.approx(0.005)
    _assert_live_same(model, snap)
    # ---- fork pending step; edit moments in fork undoes fork proposal then applies edit
    fork_out = opt_mgr.fork({"session_id": sid})
    fid = fork_out["session_id"]
    fork = opt_mgr.get(fid)
    assert fork.fork_of == sid and fork.status == "stepped"
    orig_m = opt_mgr.get(sid).state["exp_avg"][q_name].clone()
    edit = opt_mgr.edit_moments({"session_id": fid, "param": q_name, "moment": "exp_avg",
                                 "operation": "set", "value": 0.25})
    assert edit["created"] is True and edit["session"]["status"] == "ready"
    fork = opt_mgr.get(fid)
    assert fork.global_step == 0 and fork.microbatches and fork.accum_denominator == pytest.approx(4.0)
    assert torch.allclose(fork.state["exp_avg"][q_name], torch.full_like(orig_m, 0.25), atol=1e-7)
    edit2 = opt_mgr.edit_moments({"session_id": fid, "param": q_name, "moment": "exp_avg",
                                  "operation": "scale", "value": 0.5,
                                  "region": {"kind": "index", "flat": 0}})
    assert edit2["created"] is False
    fork = opt_mgr.get(fid)
    after_edit2 = fork.state["exp_avg"][q_name].reshape(-1)
    assert after_edit2[0].item() == pytest.approx(0.125) and after_edit2[1].item() == pytest.approx(0.25)
    orig = opt_mgr.get(sid)
    assert orig.status == "stepped" and orig.global_step == 1
    assert torch.allclose(orig.state["exp_avg"][q_name], orig_m, atol=1e-7)  # original untouched
    # nonfinite moment edit rejected atomically (preserves fork's pre-edit ready state)
    fsnap = fork.state["exp_avg"][q_name].clone()
    with pytest.raises(O.OptimizerError) as excn:
        opt_mgr.edit_moments({"session_id": fid, "param": q_name, "moment": "exp_avg",
                              "operation": "set", "value": 1e39})
    assert excn.value.code == "nonfinite_state_edit"
    fork = opt_mgr.get(fid)
    assert fork.status == "ready" and fork.microbatches
    assert torch.equal(fork.state["exp_avg"][q_name], fsnap)
    # reset moments preserves global step, schedule, weights and accumulated gradients
    w_before_reset = {k: v.clone() for k, v in fork.state["weights"].items()}
    reset = opt_mgr.reset_moments({"session_id": fid, "scope": "param", "param": q_name})
    assert reset["reset_count"] == 1
    fork = opt_mgr.get(fid)
    assert fork.global_step == 0 and fork.param_steps.get(q_name, 0) == 0
    assert q_name not in fork.state["exp_avg"] and q_name not in fork.state["exp_avg_sq"]
    assert all(torch.equal(fork.state["weights"][k], w_before_reset[k]) for k in w_before_reset)
    assert fork.accum_denominator == pytest.approx(4.0)
    # freeze all groups -> skipped update preserves step counter, scheduler and accumulation
    for g in fork.state_payload()["groups"]:
        opt_mgr.update_group({"session_id": fid, "group_id": g["group_id"], "frozen": True})
    skip = opt_mgr.step({"session_id": fid})
    assert skip["skipped"] is True and skip["update"]["skipped"] is True
    assert skip["update"]["step_before"] == 0 and skip["update"]["step_after"] == 0
    assert skip["update"]["scheduler_before"]["factor"] == pytest.approx(0.5)
    assert skip["update"]["scheduler_after"] == skip["update"]["scheduler_before"]
    assert skip["update"]["scheduler_preserved"] is True
    fork = opt_mgr.get(fid)
    assert fork.status == "ready" and fork.global_step == 0 and fork.pending is None
    assert fork.accum_denominator == pytest.approx(4.0) and fork.microbatches
    assert not fork.state["exp_avg"]
    # unfreeze attention only; step updates attention and leaves frozen MLP unchanged
    opt_mgr.update_group({"session_id": fid, "group_id": "attention", "frozen": False})
    step2 = opt_mgr.step({"session_id": fid})
    assert step2["skipped"] is False
    assert _param_entry(step2["update"], q_name)["updated"] is True
    assert _param_entry(step2["update"], q_name)["scheduled_lr"] == pytest.approx(0.005)
    assert _param_entry(step2["update"], gate_name)["updated"] is False
    assert _param_entry(step2["update"], gate_name)["frozen"] is True
    # commit fork publishes attention changes only; original pending commit is now stale
    w_live_before = {n: t.clone() for n, t in model.W.items()}
    commit = opt_mgr.commit({"session_id": fid}, model=model)
    assert commit["committed"] is True and commit["model_version"] == model.version
    assert not torch.equal(model.W[q_name], w_live_before[q_name])
    assert torch.equal(model.W[gate_name], w_live_before[gate_name])
    with pytest.raises(O.OptimizerError) as stale:
        opt_mgr.commit({"session_id": sid}, model=model)
    assert stale.value.code == "stale" and stale.value.details.get("reason") == "model_weights_changed"


def test_nonfinite_gradient_handoff_is_atomic():
    model = _model(_tmp("opt_badgrad_"), tied=True)
    tok = _Tok()
    batch = _batch(tok, [BATCH_A])
    bmgr, trace = _traces_for(model, tok, batch, smoothing=0.1)
    opt_mgr = O.OptimizerManager(ttl_seconds=60)
    started = _start_opt(opt_mgr, bmgr, trace, model, tok, {"optimizer": "adamw", "lr": 0.01})
    sid = started["session_id"]
    sess = opt_mgr.get(sid)
    before_micro = len(sess.microbatches)
    before_den = sess.accum_denominator
    before_keys = set(sess.accum)
    # corrupt a second completed trace's param_grads to NaN and try to accumulate it
    bmgr2, trace2 = _traces_for(model, tok, batch, smoothing=0.1)
    target = next(iter(trace2.param_grads))
    trace2.param_grads[target].reshape(-1)[0] = float("nan")
    with pytest.raises(O.OptimizerError) as exc:
        opt_mgr.handoff({"session_id": sid, "trace_id": trace2.trace_id},
                        backward_manager=bmgr2, model=model, tok=tok)
    assert exc.value.code == "nonfinite_gradient" and exc.value.details.get("session_unchanged") is True
    sess = opt_mgr.get(sid)
    assert len(sess.microbatches) == before_micro
    assert sess.accum_denominator == pytest.approx(before_den)
    assert set(sess.accum) == before_keys
    # valid trace still cannot be added after pending step; fork/commit/discard semantics
    res = opt_mgr.step({"session_id": sid})
    assert res["skipped"] is False and res["update"]["step_after"] == 1
    with pytest.raises(O.OptimizerError) as pend:
        opt_mgr.handoff({"session_id": sid, "trace_id": trace2.trace_id},
                        backward_manager=bmgr2, model=model, tok=tok)
    assert pend.value.code == "pending_step"
