"""Focused checks for ticket 28: isolated patching, ablation and attribution experiments."""
from __future__ import annotations

import json
import time

import pytest
import torch

from lab import circuits as C
from lab.control import (
    CircuitJobRequest,
    CircuitJobResumeRequest,
    CircuitJobStartRequest,
    ControlManager,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
)
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir


def _base(start, snap):
    return {
        "control_id": start["control_id"],
        "owner_capability": start["owner_capability"],
        "expected_revision": snap["revision"],
        "cursor": snap["cursor"],
    }


def _paused_control(tmp_path, *, ids=(3, 7, 3)):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=ids)
    ctl = ControlManager(s, default_lease_seconds=120)
    start = ctl.start(StartRequest(
        command_id="start-circuits", expected_revision=s.revision, prompt="abc", prompt_mode="raw",
        generate=True, max_tokens=3, prefill="parallel",
    )).body
    snap = ctl.run_until(RunUntilRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
        command_id="run-forward-circuits", expected_revision=start["revision"], cursor=start["cursor"],
        until=RunUntilTarget(kind="operation", operation="forward"), max_steps=2048,
    )).body
    assert snap["state"] == "paused" and len(s.cache.meta) == 3
    return m, tok, s, ctl, start, snap


def _start_job(ctl, base, experiment, **kw):
    return ctl.circuits_start(CircuitJobStartRequest(**base, experiment=experiment, **kw))


def _wait(ctl, base, job_id, timeout=20.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = ctl.circuits_status(CircuitJobRequest(**base, job_id=job_id))
        assert r.status == 200, r.body
        last = r.body
        if last["status"] in ("completed", "cancelled", "failed"):
            return last
        time.sleep(0.005)
    raise AssertionError(f"job did not settle: {last}")


def _run(ctl, base, experiment, **kw):
    r = _start_job(ctl, base, experiment, **kw)
    assert r.status == 200, r.body
    return _wait(ctl, base, r.body["job_id"], **({"timeout": kw["timeout"]} if "timeout" in kw else {}))


def _state_tuple(s):
    return (
        int(s.revision), int(s.compute_revision), int(s.cache.version), len(s.cache.meta),
        int(getattr(s.m, "version", 0)), tuple((t["uid"], t["id"]) for t in s.ctx),
        json.dumps(s.interventions, sort_keys=True, default=str),
    )


def test_circuits_identity_full_replacement_zero_denominator_and_token_mismatch(tmp_path):
    m, tok, s, ctl, start, snap = _paused_control(tmp_path)
    base = _base(start, snap)
    before = _state_tuple(s)
    ctl_before = (snap["revision"], snap["cursor"])

    # ---- identity patch: unchanged first token, clean != corrupt -> zero delta, denominator valid
    exp_identity = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abd", "target": 10, "alt": 11,
        "component": "resid_pre", "axis": "slot_position", "slots": [0], "positions": [0],
    }
    j = _run(ctl, base, exp_identity)
    assert j["status"] == "completed", j
    res = j["result"]
    assert res["schema"] == C.CIRCUITS_SCHEMA and res["ok"] is True
    assert res["evidence"] == C.EVIDENCE_MEASURED and res["kind"] == "patch_grid"
    assert res["score"]["denominator_valid"] is True and res["score"]["denominator_zero"] is False
    assert res["score"]["kind"] == "margin" and res["target"]["alt"]["id"] == 11
    cell = res["cells"][0]
    assert cell["id"] == "grid|patch_grid|slot:0|pos:0"
    assert abs(cell["delta"]) < 1e-6
    assert cell["recovery"] is not None and abs(cell["recovery"]) < 1e-5
    assert res["grid"]["metric"] == "recovery"
    assert len(res["nodes"]) >= 3 and any(e["source"].startswith("ctx|target_token") for e in res["edges"])
    # evidence types are kept distinct
    assert res["evidence_views"]["measured_intervention"]["used_by_result"] is True
    assert res["evidence_views"]["local_gradient"]["used_by_result"] is False
    assert res["evidence_views"]["direct_attribution"]["used_by_result"] is False
    # direct attribution is a clean additive decomposition with explicit residual
    da = res["direct_attribution"]
    assert da["evidence"] == C.EVIDENCE_DIRECT
    assert da["score_match_error"] is not None and da["score_match_error"] < 1e-4
    assert da["residual"] is not None
    assert abs((da["accounted"] + da["residual"]) - da["total"]) < 1e-6
    # live paused state / cache / weights untouched
    assert _state_tuple(s) == before
    assert (snap["revision"], snap["cursor"]) == ctl_before
    rt = C.runtime_state(m)
    assert rt["active_hooks"] == 0 and rt["active_grad_scopes"] == 0 and rt["model_grad_tensors"] == 0

    # ---- full replacement on controlled fixture recovers the clean score exactly (recovery = 1)
    exp_full = {
        "kind": "patch_path", "clean": "abc", "corrupt": "abd", "target": 10,
        "path": [{"component": "embed", "slot": 0, "positions": [0, 1, 2]}],
    }
    jf = _run(ctl, base, exp_full)
    assert jf["status"] == "completed", jf
    rf = jf["result"]
    assert rf["score"]["kind"] == "logit"
    cf = rf["cells"][0]
    assert abs(cf["score"] - rf["score"]["clean"]) < 1e-5
    assert cf["recovery"] == pytest.approx(1.0, abs=1e-5)
    assert cf["delta"] == pytest.approx(rf["score"]["denominator"], abs=1e-5)
    assert rf["residual_error"]["path_residual_to_clean"] is not None
    assert abs(rf["residual_error"]["path_residual_to_clean"]) < 1e-5

    # ---- zero recovery denominator: recovery is null, no division by zero, raw delta still available
    exp_zero = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abc", "target": 10, "alt": 11,
        "component": "resid_pre", "axis": "slot_position", "slots": [0, 1], "positions": [0, 1],
    }
    jz = _run(ctl, base, exp_zero)
    assert jz["status"] == "completed", jz
    rz = jz["result"]
    assert rz["score"]["denominator_valid"] is False and rz["score"]["denominator_zero"] is True
    assert rz["score"]["denominator"] == 0.0
    assert rz["grid"]["metric"] == "delta"
    assert all(c["recovery"] is None for c in rz["cells"])
    assert all(c["value"] is not None and abs(c["delta"]) < 1e-6 for c in rz["cells"])
    assert any("zero recovery denominator" in w for w in rz["warnings"])
    json.dumps(rz, allow_nan=False)

    # ---- ablation grid + normalized effect null when denominator is zero
    abl = {
        "kind": "ablation", "clean": "abc", "corrupt": "abc", "target": 10, "alt": 11,
        "component": "resid_post", "axis": "slot_position", "slots": [0], "positions": [0, 1], "mode": "zero",
    }
    ja = _run(ctl, base, abl)
    assert ja["status"] == "completed", ja
    ra = ja["result"]
    assert ra["kind"] == "ablation" and ra["grid"]["metric"] == "delta"
    assert all(c["normalized"] is None for c in ra["cells"])
    assert all(c["delta"] is not None for c in ra["cells"])
    # sliding scale ablation on nonzero denominator provides normalized effect
    abl_scale = {
        "kind": "ablation", "clean": "abc", "corrupt": "abd", "target": 10,
        "component": "mlp_out", "axis": "slot_head", "component_override": None,
    }
    # invalid component/axis pairing is rejected clearly
    bad_axis = {k: v for k, v in abl_scale.items() if k != "component_override"}
    rb = _start_job(ctl, base, bad_axis)
    assert rb.status == 400 and rb.body["error"]["details"]["reason"] == "axis_component_mismatch"

    # ---- mismatched tokenization is explicit; matched subset alignment works
    bad = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abcd", "target": 10,
        "component": "resid_pre", "slots": [0], "positions": [0],
    }
    rmis = _start_job(ctl, base, bad)
    assert rmis.status == 400, rmis.body
    err = rmis.body["error"]
    assert err["details"]["reason"] == "token_mismatch"
    assert err["details"]["clean_len"] == 3 and err["details"]["corrupt_len"] == 4
    assert err["details"]["clean_tokens"] and err["details"]["corrupt_tokens"]
    aligned = {
        **bad, "alignment": [[0, 0], [1, 1], [2, 2]],
    }
    jal = _run(ctl, base, aligned)
    assert jal["status"] == "completed", jal
    ral = jal["result"]
    assert ral["alignment"]["aligned_count"] == 3
    assert ral["alignment"]["unaligned_corrupt"] == [3]
    assert ral["alignment"]["tokenization_mismatch"] is True
    assert ral["cells"][0]["delta"] is not None

    # ---- auth / revision / cursor binding
    rbad = ctl.circuits_start(CircuitJobStartRequest(
        **{**base, "owner_capability": "wrong"}, experiment=exp_identity,
    ))
    assert rbad.status == 403 and rbad.body["schema"] == C.CIRCUITS_SCHEMA
    rstale = ctl.circuits_start(CircuitJobStartRequest(
        **{**base, "expected_revision": base["expected_revision"] + 1}, experiment=exp_identity,
    ))
    assert rstale.status == 409 and rstale.body["error"]["code"] == "stale"
    assert _state_tuple(s) == before


def test_circuits_gradient_ig_direct_confidence_and_isolated_runtime(tmp_path):
    m, tok, s, ctl, start, snap = _paused_control(tmp_path)
    base = _base(start, snap)
    before = _state_tuple(s)

    # ---- gradient x input with finite-difference check
    grad_exp = {
        "kind": "gradient_x_input", "clean": "abc", "corrupt": "abd", "target": 10, "alt": 11,
        "positions": [0, 1, 2], "check_gradient": True, "check_dims": 2,
    }
    jg = _run(ctl, base, grad_exp)
    assert jg["status"] == "completed", jg
    rg = jg["result"]
    assert rg["evidence"] == C.EVIDENCE_GRADIENT and rg["kind"] == "gradient_x_input"
    tested_g = [n for n in rg["nodes"] if n["kind"] == "tested_node"]
    assert len(tested_g) == 3
    assert all(n["evidence"] == C.EVIDENCE_GRADIENT and n["value"] is not None for n in tested_g)
    gc = rg["residual_error"]["gradient_check"]
    assert gc["passed"] is True and gc["eps"] == 1e-3
    assert len(gc["checked"]) == 2 and gc["max_abs_error"] < 0.05
    assert rg["evidence_views"]["local_gradient"]["used_by_result"] is True
    assert rg["evidence_views"]["measured_intervention"]["used_by_result"] is False
    assert rg["direct_attribution"]["total"] is not None
    # direct attribution additive residual is finite and recomputes clean score
    assert rg["direct_attribution"]["score_match_error"] < 1e-4
    assert abs(rg["direct_attribution"]["accounted"] + rg["direct_attribution"]["residual"] - rg["direct_attribution"]["total"]) < 1e-5

    # ---- integrated gradients with chosen baseline and step count
    ig_exp = {
        "kind": "integrated_gradients", "clean": "abc", "corrupt": "abd", "target": 10,
        "positions": [0, 1, 2], "steps": 8, "baseline": "zero_embedding",
    }
    jig = _run(ctl, base, ig_exp)
    assert jig["status"] == "completed", jig
    rig = jig["result"]
    assert rig["evidence"] == C.EVIDENCE_GRADIENT
    assert rig["request"]["steps"] == 8 and rig["request"]["baseline"] == "zero_embedding"
    tested_ig = [n for n in rig["nodes"] if n["kind"] == "tested_node"]
    assert len(tested_ig) == 3 and all(n["value"] is not None for n in tested_ig)
    ig_err = rig["residual_error"]["integrated_gradients_completeness_error"]
    assert ig_err["n"] == 1 and ig_err["mean"] is not None
    assert rig["residual_error"]["integrated_gradients_baseline_score"]["mean"] is not None
    assert rig["evidence_views"]["local_gradient"]["used_by_result"] is True

    # ---- direct attribution with selectable layers/heads/channels
    for axis, extra in (("components", {}), ("head", {"heads": [0, 2]}), ("channel", {"channels": [0, 3]})):
        da_exp = {"kind": "direct_attribution", "clean": "abc", "corrupt": "abd", "target": 10, "axis": axis, "slots": [0, 1], **extra}
        jd = _run(ctl, base, da_exp)
        assert jd["status"] == "completed", jd
        rd = jd["result"]
        assert rd["evidence"] == C.EVIDENCE_DIRECT
        tested_d = [n for n in rd["nodes"] if n["kind"] == "tested_node"]
        assert tested_d and all(n["evidence"] == C.EVIDENCE_DIRECT for n in tested_d)
        assert rd["grid"] is not None and rd["grid"]["values"]
        assert rd["residual_error"]["direct_attribution_residual"] is not None

    # ---- multi-example confidence (primary + extra pair)
    conf_exp = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abd", "target": 10, "alt": 11,
        "component": "resid_pre", "axis": "slot_position", "slots": [0], "positions": [1],
        "examples": [{"clean": "abc", "corrupt": "abe"}],
    }
    jc = _run(ctl, base, conf_exp)
    assert jc["status"] == "completed", jc
    rc = jc["result"]
    assert rc["confidence"]["n_examples"] == 2 and rc["confidence"]["available"] is True
    cell = rc["cells"][0]
    assert cell["confidence"]["n"] == 2
    rec_conf = cell["confidence"]["metrics"]["recovery"]
    assert rec_conf["ci95"] is not None and rec_conf["std"] is not None
    assert len(rec_conf["values"]) == 2
    assert len(rc["examples"]) == 2

    # ---- bounded selection / run budget rejection
    too_many = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abd", "target": 10,
        "component": "resid_pre", "axis": "slot_position", "slots": [0, 1], "positions": [0, 1, 2],
    }
    rb = _start_job(ctl, base, too_many, max_runs=4)
    assert rb.status == 413, rb.body
    assert rb.body["error"]["details"]["reason"] == "sweep_budget_exceeded"
    long_prompt = "a" * 50
    too_wide = {
        "kind": "patch_grid", "clean": long_prompt, "corrupt": "b" * 50, "target": 10,
        "component": "resid_pre", "axis": "slot_position", "slots": [0, 1], "positions": list(range(50)),
    }
    rw = _start_job(ctl, base, too_wide)
    assert rw.status == 413, rw.body
    assert rw.body["error"]["details"]["reason"] == "sweep_budget_exceeded"

    assert _state_tuple(s) == before
    rt = C.runtime_state(m)
    assert rt["active_hooks"] == 0 and rt["active_grad_scopes"] == 0 and rt["model_grad_tensors"] == 0


def test_circuits_cancel_resume_without_hook_or_gradient_leak(tmp_path):
    m, tok, s, ctl, start, snap = _paused_control(tmp_path)
    base = _base(start, snap)
    before = _state_tuple(s)
    before_grad_mode = torch.is_grad_enabled()
    exp = {
        "kind": "patch_grid", "clean": "abc", "corrupt": "abd", "target": 10, "alt": 11,
        "component": "resid_pre", "axis": "slot_position", "slots": [0, 1], "positions": [0, 1, 2],
    }
    cancel_seen = []

    def on_unit(ui, unit_values, job):
        if not cancel_seen:
            cancel_seen.append(ui)
            job.cancel_event.set()

    r = ctl.circuits_start(CircuitJobStartRequest(**base, experiment=exp, command_id="cancel-run"), on_unit=on_unit)
    assert r.status == 200, r.body
    job_id = r.body["job_id"]
    job = _wait(ctl, base, job_id)
    assert job["status"] == "cancelled", job
    assert cancel_seen and job["job"]["progress"]["completed_units"] == 1
    assert job["job"]["progress"]["total_units"] == 6
    assert job["job"]["can_resume"] is True and job["job"]["can_cancel"] is False
    assert job["result"]["partial"] is True and len(job["result"]["cells"]) == 1
    assert job["job"]["cleanup"]["active_hooks"] == 0
    assert job["job"]["cleanup"]["active_grad_scopes"] == 0
    assert job["job"]["cleanup"]["model_grad_tensors"] == 0
    assert C.runtime_state(m)["active_hooks"] == 0
    assert C.runtime_state(m)["active_grad_scopes"] == 0
    # cancel endpoint on an already-cancelled job is a harmless snapshot
    rc = ctl.circuits_cancel(CircuitJobRequest(**base, job_id=job_id))
    assert rc.status == 200 and rc.body["status"] == "cancelled"

    # resume completes remaining units without duplicating the completed one
    rr = ctl.circuits_resume(CircuitJobResumeRequest(**base, job_id=job_id, command_id="resume-run"))
    assert rr.status == 200, rr.body
    done = _wait(ctl, base, job_id)
    assert done["status"] == "completed", done
    assert done["job"]["progress"]["completed_units"] == 6 and done["job"]["progress"]["total_units"] == 6
    assert done["job"]["resume_count"] == 1
    res = done["result"]
    assert res["partial"] is False and len(res["cells"]) == 6
    ids = [c["id"] for c in res["cells"]]
    assert len(ids) == len(set(ids)) == 6
    assert done["job"]["cleanup"]["active_hooks"] == 0
    assert done["job"]["cleanup"]["active_grad_scopes"] == 0
    # resuming a completed job is rejected
    again = ctl.circuits_resume(CircuitJobResumeRequest(**base, job_id=job_id))
    assert again.status == 409 and again.body["error"]["details"]["reason"] == "job_completed"
    # cancellation between gradient/IG example units also leaves no active gradient scopes or grads
    ig = {
        "kind": "integrated_gradients", "clean": "abc", "corrupt": "abd", "target": 10,
        "positions": [0, 1, 2], "steps": 8,
        "examples": [{"clean": "abc", "corrupt": "abe"}],
    }
    seen = []

    def cancel_ig(ui, unit_values, job):
        if not seen:
            seen.append(ui)
            job.cancel_event.set()

    r2 = ctl.circuits_start(CircuitJobStartRequest(**base, experiment=ig, command_id="cancel-ig"), on_unit=cancel_ig)
    assert r2.status == 200, r2.body
    j2 = _wait(ctl, base, r2.body["job_id"])
    assert j2["status"] == "cancelled"
    assert j2["job"]["progress"]["completed_units"] == 1 and j2["job"]["progress"]["total_units"] == 2
    assert j2["job"]["cleanup"]["active_hooks"] == 0
    assert j2["job"]["cleanup"]["active_grad_scopes"] == 0
    assert j2["job"]["cleanup"]["model_grad_tensors"] == 0
    assert C.runtime_state(m)["active_hooks"] == 0
    assert C.runtime_state(m)["active_grad_scopes"] == 0
    assert torch.is_grad_enabled() == before_grad_mode
    assert _state_tuple(s) == before

    # direct mid-forward cancellation unwinds local hook and gradient scopes cleanly
    import copy, threading
    plan_direct = C.prepare_experiment(m, tok, {
        "kind": "gradient_x_input", "clean": "abc", "corrupt": "abd", "target": 10,
    })
    W = {k: v.detach() for k, v in m.W.items()}
    kn = copy.deepcopy(m.knobs)
    ev = threading.Event()
    runner = C.ExperimentRunner(m, tok, W, kn, None, cancel_event=ev, max_runs=10)
    calls = {"n": 0}

    def cancel_hook(scope):
        def hook(name, li, x, slot):
            calls["n"] += 1
            if calls["n"] == 3:
                ev.set()
            scope.check()
            return x
        return hook

    with pytest.raises(C._Cancelled):
        runner._forward([4, 5, 6], cancel_hook, grad=False)
    assert C.runtime_state(m)["active_hooks"] == 0
    assert C.runtime_state(m)["active_grad_scopes"] == 0

    ev2 = threading.Event()
    runner2 = C.ExperimentRunner(m, tok, W, kn, None, cancel_event=ev2, max_runs=10)
    calls2 = {"n": 0}

    def cancel_hook2(scope):
        def hook(name, li, x, slot):
            calls2["n"] += 1
            if calls2["n"] == 3:
                ev2.set()
            scope.check()
            return x
        return hook

    with pytest.raises(C._Cancelled):
        with C._GradScope(m):
            runner2._forward([4, 5, 6], cancel_hook2, grad=True, grad_embeds=True)
    assert C.runtime_state(m)["active_hooks"] == 0
    assert C.runtime_state(m)["active_grad_scopes"] == 0
    assert C.runtime_state(m)["model_grad_tensors"] == 0
    assert torch.is_grad_enabled() == before_grad_mode
    assert _state_tuple(s) == before

    # status with wrong cursor is rejected as stale without touching job
    stale_req = CircuitJobRequest(**{**base, "cursor": "v1:c0:r0"}, job_id=job_id)
    rs = ctl.circuits_status(stale_req)
    assert rs.status == 409 and rs.body["error"]["code"] == "stale"
    # unknown job id 404
    rn = ctl.circuits_status(CircuitJobRequest(**base, job_id="nope"))
    assert rn.status == 404 and rn.body["error"]["details"]["reason"] == "unknown_job"
    assert _state_tuple(s) == before
