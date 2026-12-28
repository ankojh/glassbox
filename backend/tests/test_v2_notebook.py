"""Focused regressions for ticket 30: notebook records, manifests and sweeps."""
from __future__ import annotations

import copy
import json
import re
import stat
import time

import pytest

from lab.notebook import NotebookError, NotebookManager, _canon
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir


def _wait_sweep_status(manager, job_id, target, *, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        snap = manager.sweep_status({"job_id": job_id})
        if snap["status"] == target:
            return snap
        assert snap["status"] != "failed", snap
        if time.monotonic() > deadline:
            raise AssertionError(f"sweep {job_id} did not reach {target!r}; status={snap['status']!r}")
        time.sleep(0.01)


def test_notebook_save_reopen_redaction_and_manifest_validation(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    manager = NotebookManager(s, m, tok, store_dir=tmp_path / "store")

    view_state = {
        "viewports": {
            "activation-volume": {
                "viewKey": "activation-volume",
                "sceneKind": "volume",
                "selectedIds": ["cell-1"],
                "primaryId": "cell-1",
                "camera": {
                    "projection": "perspective",
                    "position": [0.0, 0.0, 3.0],
                    "target": [0.0, 0.0, 0.0],
                    "fov": 45.0,
                    "zoom": 1.0,
                    "orthoHeight": 1.0,
                },
                "clip": {"enabled": True, "axis": "z", "value": 0.5, "flip": False},
                "savedViews": [],
            }
        },
        "selection": {
            "slice": {
                "selectedCell": {
                    "coord": [0, 1, 2],
                    "exact": "0.987654",
                    "value": "0.987654",
                }
            }
        },
        "selected_cells": [
            {
                "viewKey": "activation-volume",
                "selectedIds": ["cell-1"],
                "primaryId": "cell-1",
            },
            {
                "coord": [0, 1, 2],
                "exact": "0.987654",
                "value": "0.987654",
            },
        ],
    }

    live_before = {
        "revision": s.revision,
        "ctx_ids": [int(t["id"]) for t in s.ctx],
        "cache_version": s.cache.version,
        "cache_len": len(s.cache.meta),
    }

    saved = manager.save_record({"name": "child", "output_tokens": 2, "view_state": view_state})
    rid = saved["id"]
    assert saved["ok"] is True
    assert re.fullmatch(r"exp-[0-9a-f]{12}", rid)
    assert saved["reopen_supported"] is True

    record_path = manager.records_dir / f"{rid}.json"
    assert record_path.is_file()
    assert stat.S_IMODE(record_path.stat().st_mode) == 0o600
    saved_output = json.loads(record_path.read_text(encoding="utf-8"))["output"]

    reopened = manager.reopen_record({"record_id": rid})["reopened"]
    assert reopened["matches"] is True
    assert reopened["parity"]["output_match"] is True
    assert reopened["parity"]["selected_cells_match"] is True
    assert reopened["output"]["ids"] == saved_output["ids"]
    assert reopened["output"]["text"] == saved_output["text"]
    assert any(
        isinstance(c, dict) and c.get("viewKey") == "activation-volume" and c.get("selectedIds") == ["cell-1"]
        for c in reopened["selected_cells"]
    )

    assert s.revision == live_before["revision"]
    assert [int(t["id"]) for t in s.ctx] == live_before["ctx_ids"]
    assert s.cache.version == live_before["cache_version"]
    assert len(s.cache.meta) == live_before["cache_len"]

    redacted = manager.export_manifest({"record_id": rid})
    assert redacted["redacted"] is True
    assert redacted["prompt_included"] is False
    assert redacted["weights_included"] is False
    red_record = redacted["manifest"]["record"]
    assert "snapshot_packed" not in red_record
    assert "output" not in red_record
    assert red_record["compatibility"]["weights"]["external"] is True
    assert red_record["compatibility"]["weights"]["included"] is False
    prompt_text = tok.decode([3, 7, 3])
    for text in (redacted["json_text"], json.dumps(redacted["manifest"])):
        assert prompt_text not in text
        assert "0.987654" not in text
        assert "snapshot_packed" not in text

    red_import = manager.import_manifest({"manifest": redacted["manifest"]})
    assert red_import["ok"] is True
    assert red_import["verified"]["redacted"] is True
    assert red_import["verified"]["reopen_supported"] is False
    red_id = red_import["record"]["id"]
    with pytest.raises(NotebookError) as exc:
        manager.reopen_record({"record_id": red_id})
    assert exc.value.details.get("reason") == "prompt_redacted"

    full = manager.export_manifest({"record_id": rid, "include_prompt": True})
    assert full["redacted"] is False
    assert full["prompt_included"] is True
    full_import = manager.import_manifest({"manifest": full["manifest"]})
    assert full_import["verified"]["redacted"] is False
    assert full_import["verified"]["reopen_supported"] is True
    full_id = full_import["record"]["id"]
    full_reopen = manager.reopen_record({"record_id": full_id})["reopened"]
    assert full_reopen["matches"] is True
    assert full_reopen["output"]["ids"] == saved_output["ids"]
    assert full_reopen["output"]["text"] == saved_output["text"]
    assert (
        full_reopen["view_state"]["viewports"]["activation-volume"]["clip"]
        == view_state["viewports"]["activation-volume"]["clip"]
    )

    before_count = len(manager.list_records()["records"])

    missing_asset = copy.deepcopy(full["manifest"])
    missing_asset["record"]["assets"]["items"] = [
        it for it in missing_asset["record"]["assets"]["items"] if it.get("id") != "model_weights"
    ]
    with pytest.raises(NotebookError) as exc:
        manager.import_manifest({"manifest": missing_asset})
    assert exc.value.details.get("reason") == "asset_missing"

    bad_version = copy.deepcopy(full["manifest"])
    bad_version["version"] = 99
    with pytest.raises(NotebookError) as exc:
        manager.import_manifest({"manifest": bad_version})
    assert exc.value.details.get("reason") == "unsupported_version"

    for bad_name, reason in (
        ("../../etc/passwd", "unsafe_path"),
        ("<script>alert(1)</script>", "executable_payload"),
    ):
        mutated = copy.deepcopy(full["manifest"])
        mutated["record"]["name"] = bad_name
        mutated["integrity"]["record_digest"] = _canon(mutated["record"])
        with pytest.raises(NotebookError) as exc:
            manager.import_manifest({"manifest": mutated})
        assert exc.value.details.get("reason") == reason

    assert len(manager.list_records()["records"]) == before_count


def test_notebook_sweep_cancel_resume_2x3_grid_and_paired_trials(tmp_path):
    m = _write_tiny_dir(tmp_path / "tiny")
    tok = _TinyTok()
    s = _new_session(m, tok, ids=(3, 7, 3))
    manager = NotebookManager(s, m, tok, store_dir=tmp_path / "store")

    spec = {
        "mode": "grid",
        "axes": [
            {"control": "temperature", "values": [0.2, 0.8]},
            {"control": "top_p", "values": [0.5, 0.8, 0.95]},
        ],
        "trials": 1,
        "seed": 42,
        "max_new_tokens": 1,
    }
    preview = manager.sweep_preview({"spec": spec})
    assert preview["feasible"] is True
    assert preview["estimate"]["total_runs"] == 6

    hook_state = {"cancelled": False}

    def on_unit(unit_index, unit_results, job):
        if not hook_state["cancelled"]:
            hook_state["cancelled"] = True
            job.cancel_event.set()

    started = manager.sweep_start({"spec": spec}, on_unit=on_unit)
    jid = started["job_id"]
    cancelled = _wait_sweep_status(manager, jid, "cancelled")
    progress = cancelled["job"]["progress"]
    assert progress["completed_units"] == 1
    assert progress["total_units"] == 6
    assert len(cancelled["staged_frontier"]) == 5
    assert len(cancelled["committed_frontier"]) == 1
    partial_result = cancelled["result"]
    assert partial_result["partial"] is True
    assert len(partial_result["trials"]) == 1
    saved_run_id = partial_result["trials"][0]["run_id"]
    saved_unit_index = partial_result["trials"][0]["unit_index"]

    manager.sweep_resume({"job_id": jid})
    done = _wait_sweep_status(manager, jid, "completed")
    assert done["job"]["progress"]["completed_units"] == 6
    assert done["staged_count"] == 0
    assert done["committed_count"] == 6
    result = done["result"]
    assert result["partial"] is False
    assert len(result["trials"]) == 6
    unit_indexes = [t["unit_index"] for t in result["trials"]]
    run_ids = [t["run_id"] for t in result["trials"]]
    assert len(set(unit_indexes)) == 6
    assert len(set(run_ids)) == 6
    assert saved_unit_index in unit_indexes
    assert saved_run_id in run_ids
    assert sorted(unit_indexes) == list(range(6))
    assert len(result["points"]) == 6
    assert all(p["trials_committed"] == 1 for p in result["points"])

    csv_result = manager.sweep_results({"job_id": jid, "format": "csv"})
    assert csv_result["row_count"] == 6
    json_result = manager.sweep_results({"job_id": jid, "format": "json"})
    assert "completed" in json_result["content"]
    payload = json.loads(json_result["content"])
    assert payload["status"] == "completed"
    assert len(payload["result"]["trials"]) == 6

    with pytest.raises(NotebookError) as exc:
        manager.sweep_resume({"job_id": jid})
    assert exc.value.details.get("reason") == "job_completed"

    budget_spec = {**spec, "max_runs": 2}
    assert manager.sweep_preview({"spec": budget_spec})["feasible"] is False
    jobs_before = set(manager.sweeps._jobs)
    with pytest.raises(NotebookError) as exc:
        manager.sweep_start({"spec": budget_spec})
    assert exc.value.status == 413
    assert exc.value.details.get("reason") == "sweep_budget_exceeded"
    assert set(manager.sweeps._jobs) == jobs_before
    assert all(j.status not in ("queued", "running") for j in manager.sweeps._jobs.values())

    random_spec = {
        "mode": "random",
        "axes": [
            {"control": "temperature", "min": 0.2, "max": 0.9},
            {"control": "top_k", "min": 1, "max": 20},
        ],
        "points": 2,
        "random_seed": 7,
        "trials": 2,
        "seed": 5,
        "max_new_tokens": 1,
    }
    random_started = manager.sweep_start({"spec": random_spec})
    random_done = _wait_sweep_status(manager, random_started["job_id"], "completed")
    random_result = random_done["result"]
    assert len(random_result["trials"]) == 4
    assert len(random_result["points"]) == 2
    assert all(p["trials_committed"] == 2 for p in random_result["points"])
    for point in random_result["points"]:
        ci95 = point["metrics"]["mean_logprob"]["ci95"]
        assert isinstance(ci95, list) and len(ci95) == 2

    by_trial = {}
    for trial in random_result["trials"]:
        by_trial.setdefault(trial["trial_index"], []).append(trial)
    assert set(by_trial) == {0, 1}
    for group in by_trial.values():
        assert len(group) == 2
        assert {t["point_index"] for t in group} == {0, 1}
        assert len({t["seed"] for t in group}) == 1
    assert len({group[0]["seed"] for group in by_trial.values()}) == 2


def test_session_copy_keeps_the_cache_limit_and_the_dropped_tokens(tmp_path):
    """Every sweep unit runs on a copy; a copy without these fields failed at once."""
    from lab.history import adopt_session, clone_session_from_snapshot, session_snapshot

    m = _write_tiny_dir(tmp_path / "tiny")
    s = _new_session(m, _TinyTok(), ids=(3, 7, 3, 5))
    s.ensure_trace()
    s.seed_cache_from_trace()
    s.set_cache_window(2)
    assert len(s.evicted_tokens) == 2
    clone = clone_session_from_snapshot(m, s.tok, session_snapshot(s))
    assert clone.cache_window == 2
    assert clone.evicted_tokens == s.evicted_tokens
    clone.evicted_tokens.clear()
    assert len(s.evicted_tokens) == 2  # the copy does not share the list
    live = _new_session(m, s.tok)
    adopt_session(live, clone_session_from_snapshot(m, s.tok, session_snapshot(s)))
    assert live.cache_window == 2 and live.evicted_tokens == s.evicted_tokens
