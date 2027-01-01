"""Focused tests for fast training from scratch (ticket 01)."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402
from lab import builder as B  # noqa: E402
from lab import scratch as SCRATCH  # noqa: E402
from lab.registry import LocalModelRegistry  # noqa: E402


def _open_client():
    c = TestClient(server.app)
    r = c.post("/api/workspace/open", headers={"x-lab-new-workspace": "1"})
    assert r.status_code == 200, r.text
    return c, r.json()["workspace_id"]


def _headers(token: str) -> dict[str, str]:
    return {"x-lab-workspace": token}


def _cleanup_client(c: TestClient, token: str) -> None:
    try:
        c.post("/api/workspace/delete", headers=_headers(token))
    except Exception:
        pass


def _scratch_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("scratch-")]


def _wait_until(pred, timeout: float = 15.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


# ------------------------------------------------------------------ 1. parity
@pytest.mark.parametrize("size_id", ["small", "large"])
def test_forward_scores_match_app_model_for_small_and_large(tmp_path: Path, size_id: str):
    bundle = SCRATCH.build_initial_bundle(size_id, name=f"parity-{size_id}")
    s_model = bundle["model"]
    s_model.eval()
    tensors = s_model.export_builder_tensors()

    store = B.BuiltModelStore(tmp_path)
    saved = store.save_checkpoint(
        name=f"parity-{size_id}",
        spec=bundle["spec"],
        resolved=bundle["resolved"],
        config=bundle["config"],
        tokenizer=bundle["tokenizer"],
        tensors=tensors,
        distributions=B.distribution_report(tensors, bundle["resolved"]),
        preset=SCRATCH.PRESET_ID,
    )
    app_model, _tok, _info = LocalModelRegistry(
        roots=[store.path_for(saved["model_id"]).parent]
    ).load_by_id(saved["model_id"])

    ids = torch.tensor([list(b"Once upon a time, the king said to the fox.")], dtype=torch.long)
    with torch.no_grad():
        scratch_logits = s_model(ids)[0]
        app_logits = app_model.forward(ids, torch.arange(ids.shape[1]), logits="all").logits[0]
    assert scratch_logits.shape == app_logits.shape
    assert torch.allclose(scratch_logits, app_logits, atol=1e-4, rtol=1e-4), (
        f"max diff={(scratch_logits - app_logits).abs().max().item()}"
    )


# ------------------------------------------------------ 2. learn, use, reload
def test_short_run_lowers_loss_matches_after_use_and_reloads_after_swap_back():
    c, tok = _open_client()
    try:
        before_info = c.get("/api/model/status", headers=_headers(tok)).json()
        orig_id = before_info["active"]["model_id"]
        orig_rev = before_info["model_revision"]

        init = c.get("/api/scratch", headers=_headers(tok))
        assert init.status_code == 200, init.text
        init_body = init.json()
        assert [t["id"] for t in init_body["texts"]] == ["grimm", "alice"]
        assert [s["id"] for s in init_body["sizes"]] == ["small", "medium", "large"]
        assert [s["params"] for s in init_body["sizes"]] == [26816, 164480, 919296]

        server_threads_before = torch.get_num_threads()
        started = c.post("/api/scratch/start", json={"text": "grimm", "size": "small"}, headers=_headers(tok))
        assert started.status_code == 200, started.text
        assert started.json()["run"]["status"] == "training"

        # Let it train long enough to record multiple improving points.
        assert _wait_until(
            lambda: (
                (r := c.get("/api/scratch", headers=_headers(tok)).json()["run"]) is not None
                and len(r["points"]) >= 3
                and r["rounds"] >= 80
            ),
            timeout=20.0,
        )
        stopped = c.post("/api/scratch/stop", headers=_headers(tok))
        assert stopped.status_code == 200, stopped.text
        run = stopped.json()["run"]
        assert run["status"] == "finished"
        assert run["stopped_early"] is True
        assert run["model_id"]
        assert run["points"][-1]["loss"] < run["points"][0]["loss"]
        assert torch.get_num_threads() == server_threads_before

        # Run's own deterministic sample vs workspace model after "use".
        ws = server._WORKSPACES[tok]
        scratch_run = server._scratch_manager(ws).require_run()
        prompt = "Once upon a time"
        w_res = c.post("/api/scratch/write", json={"start": prompt, "seed": 11}, headers=_headers(tok))
        assert w_res.status_code == 200, w_res.text
        written = w_res.json()
        assert written["text"].startswith(prompt)

        # Stale revision must be refused without changing the active model.
        stale_use = c.post(
            "/api/scratch/use",
            json={"expected_model_revision": orig_rev + 99},
            headers=_headers(tok),
        )
        assert stale_use.status_code == 409

        # Real swap via /api/scratch/use.
        used = c.post(
            "/api/scratch/use",
            json={"expected_model_revision": orig_rev},
            headers=_headers(tok),
        )
        assert used.status_code == 200, used.text
        used_body = used.json()
        mid = used_body["model_id"]
        assert used_body["run"]["used"] is True
        assert used_body["active"]["untrained"] is False
        assert used_body["active"]["trained"] is True
        assert "untrained" not in used_body["active"]["labels"]["training"].lower()
        assert used_body["active"]["local_training"]["text_title"] == "Grimms\u2019 fairy tales"
        assert used_body["active"]["local_training"]["size"] == "small"
        assert used_body["active"]["local_training"]["rounds"] == run["rounds"]

        # Verify the loaded workspace model produces the exact same continuation for seed 11.
        app_model = ws.runtime.model
        ctx = int(scratch_run._resolved["max_position_embeddings"])
        gen = torch.Generator(device="cpu").manual_seed(11)
        seq = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long)
        out_ids: list[int] = []
        with torch.no_grad():
            for _ in range(SCRATCH.WRITE_TOKENS):
                window = seq[:, -ctx:]
                logits = app_model.forward(window, torch.arange(window.shape[1]), logits="last").logits[0]
                nxt = torch.multinomial(torch.softmax(logits / SCRATCH.SAMPLE_TEMP, dim=-1), 1, generator=gen)
                out_ids.append(int(nxt.item()))
                seq = torch.cat([seq, nxt[None]], dim=1)
        assert SCRATCH._decode_safe(out_ids) == written["continuation"]

        # Appears under "Models you have made" and is marked trained.
        listed = c.get("/api/builder/models", headers=_headers(tok)).json()["models"]
        entry = next(m for m in listed if m["id"] == mid)
        assert entry["trained"] is True and entry["untrained"] is False
        assert entry["provenance"]["scratch_training"]["rounds"] == run["rounds"]

        # Item 4: edited snapshot of a trained model says trained and edited (never "untrained").
        snap_res = c.post(
            f"/api/builder/models/{mid}/snapshot",
            json={"expected_model_revision": used_body["model_revision"]},
            headers=_headers(tok),
        )
        assert snap_res.status_code == 200, snap_res.text
        snap_body = snap_res.json()
        assert snap_body["saved"]["trained"] is True
        assert snap_body["saved"]["untrained"] is False
        assert "untrained" not in snap_body["labels"]["training"].lower()
        assert "edited" in snap_body["labels"]["training"].lower()
        # Clean up snapshot so it doesn't interfere with later checks.
        assert c.delete(f"/api/builder/models/{snap_body['model_id']}", headers=_headers(tok)).status_code == 200

        # Item 3: "more" replaces the previous minute's model once /api/scratch/use switches away.
        assert c.post("/api/scratch/more", headers=_headers(tok)).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] > run["rounds"] + 5,
            timeout=15.0,
        )
        run2 = c.post("/api/scratch/stop", headers=_headers(tok)).json()["run"]
        mid2 = run2["model_id"]
        assert mid2 and mid2 != mid
        # Old model is still loaded right now, so it must remain.
        ids_before_switch = [m["id"] for m in c.get("/api/builder/models", headers=_headers(tok)).json()["models"]]
        assert mid in ids_before_switch and mid2 in ids_before_switch
        # Switching to mid2 releases and deletes mid.
        used2 = c.post(
            "/api/scratch/use",
            json={"expected_model_revision": used_body["model_revision"]},
            headers=_headers(tok),
        )
        assert used2.status_code == 200, used2.text
        ids_after_switch = [m["id"] for m in c.get("/api/builder/models", headers=_headers(tok)).json()["models"]]
        assert mid2 in ids_after_switch and mid not in ids_after_switch

        # Swap back to original model, then reload mid2 again.
        back = c.post(
            "/api/model/swap",
            json={"model_id": orig_id, "expected_model_revision": used2.json()["model_revision"]},
            headers=_headers(tok),
        )
        assert back.status_code == 200, back.text
        reloaded = c.post(
            "/api/model/swap",
            json={"model_id": mid2, "expected_model_revision": back.json()["model_revision"]},
            headers=_headers(tok),
        )
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json()["active"]["trained"] is True
        assert reloaded.json()["active"]["untrained"] is False
        assert "untrained" not in reloaded.json()["active"]["labels"]["training"].lower()

        # Item 5: a failed extra minute keeps the previous good model_id and restores its weights.
        good_write = c.post("/api/scratch/write", json={"start": prompt, "seed": 19}, headers=_headers(tok)).json()
        assert c.post("/api/scratch/more", headers=_headers(tok)).status_code == 200
        # Wait for it to pause cleanly, corrupt in-memory weights to simulate non-finite failure.
        assert c.post("/api/scratch/pause", headers=_headers(tok)).status_code == 200
        with scratch_run._weights_lock:
            scratch_run._model.e.weight.data.fill_(float("nan"))
        assert c.post("/api/scratch/resume", headers=_headers(tok)).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["status"] == "failed",
            timeout=15.0,
        )
        failed_run = c.get("/api/scratch", headers=_headers(tok)).json()["run"]
        assert failed_run["model_id"] == mid2
        assert failed_run["error"]
        after_fail_write = c.post("/api/scratch/write", json={"start": prompt, "seed": 19}, headers=_headers(tok))
        assert after_fail_write.status_code == 200, after_fail_write.text
        assert after_fail_write.json()["continuation"] == good_write["continuation"]
        after_fail_use = c.post(
            "/api/scratch/use",
            json={"expected_model_revision": reloaded.json()["model_revision"]},
            headers=_headers(tok),
        )
        assert after_fail_use.status_code == 200, after_fail_use.text
    finally:
        _cleanup_client(c, tok)


def test_worker_thread_cap_sticks_without_changing_server_default():
    # Item 1: calling torch.get_num_threads() before _apply_worker_threads sticks after torch ops.
    server_before = torch.get_num_threads()
    observed: dict[str, int] = {}

    def check_worker() -> None:
        _ = torch.get_num_threads()
        SCRATCH._apply_worker_threads(1, None)
        observed["before_op"] = torch.get_num_threads()
        x = torch.randn(32, 32, requires_grad=True)
        (x @ x).sum().backward()
        observed["after_op"] = torch.get_num_threads()

    t = threading.Thread(target=check_worker, name="test-thread-cap")
    t.start()
    t.join(timeout=10.0)
    assert observed == {"before_op": 1, "after_op": 1}
    assert torch.get_num_threads() == server_before
    fresh_seen: list[int] = []
    t2 = threading.Thread(target=lambda: fresh_seen.append(torch.get_num_threads()))
    t2.start()
    t2.join(timeout=10.0)
    assert fresh_seen == [server_before]


# ----------------------------------------- 3. visitor model & edits untouched
def test_training_leaves_active_model_and_edits_untouched_until_use():
    c, tok = _open_client()
    try:
        assert c.post("/api/compose", json={"mode": "raw", "raw": "Hello world"}, headers=_headers(tok)).status_code == 200
        assert c.post(
            "/api/interventions",
            json={"type": "logit_bias", "token": 100, "bias": 1.25},
            headers=_headers(tok),
        ).status_code == 200
        before_state = c.get("/api/state", headers=_headers(tok)).json()
        before_status = c.get("/api/model/status", headers=_headers(tok)).json()
        ws = server._WORKSPACES[tok]
        before_w0 = ws.runtime.model.W["model.embed_tokens.weight"][0, :8].clone()

        started = c.post("/api/scratch/start", json={"text": "alice", "size": "small"}, headers=_headers(tok))
        assert started.status_code == 200, started.text
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] >= 20,
            timeout=15.0,
        )
        # /api/scratch/write must not touch the session either.
        assert c.post("/api/scratch/write", json={"start": "Alice"}, headers=_headers(tok)).status_code == 200
        assert c.post("/api/scratch/stop", headers=_headers(tok)).status_code == 200

        after_state = c.get("/api/state", headers=_headers(tok)).json()
        after_status = c.get("/api/model/status", headers=_headers(tok)).json()
        after_w0 = ws.runtime.model.W["model.embed_tokens.weight"][0, :8].clone()

        assert after_status["model_revision"] == before_status["model_revision"]
        assert after_status["active"]["model_id"] == before_status["active"]["model_id"]
        assert after_state["interventions"] == before_state["interventions"]
        assert after_state["revision"] == before_state["revision"]
        assert after_state["tokens"] == before_state["tokens"]
        assert torch.equal(before_w0, after_w0)
    finally:
        _cleanup_client(c, tok)


# ----------------------------- 4. pause, resume, stop, close, no stray threads
def test_pause_resume_stop_and_close_leave_clean_state_and_no_threads():
    c, tok = _open_client()
    try:
        # Also confirm /api/scratch routes work with no model loaded and stale revision header.
        assert c.post("/api/model/unload", json={}, headers=_headers(tok)).status_code == 200
        stale_hdr = {**_headers(tok), "x-lab-model-revision": "999"}
        assert c.get("/api/scratch", headers=stale_hdr).status_code == 200

        assert c.post("/api/scratch/start", json={"text": "alice", "size": "small"}, headers=stale_hdr).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=stale_hdr).json()["run"]["rounds"] >= 10,
            timeout=15.0,
        )
        # Double pause is harmless and stops the worker promptly.
        t0 = time.monotonic()
        p1 = c.post("/api/scratch/pause", headers=stale_hdr)
        dt_pause = time.monotonic() - t0
        p2 = c.post("/api/scratch/pause", headers=stale_hdr)
        assert p1.status_code == 200 and p1.json()["run"]["status"] == "paused"
        assert p2.status_code == 200 and p2.json()["changed"] is False
        assert dt_pause < 2.0
        rounds_paused = p1.json()["run"]["rounds"]
        assert not _scratch_threads()

        # Resume continues from paused rounds.
        r1 = c.post("/api/scratch/resume", headers=stale_hdr)
        r2 = c.post("/api/scratch/resume", headers=stale_hdr)
        assert r1.status_code == 200 and r1.json()["run"]["status"] == "training"
        assert r2.status_code == 200 and r2.json()["changed"] is False
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=stale_hdr).json()["run"]["rounds"] > rounds_paused + 10,
            timeout=15.0,
        )

        # Double stop saves cleanly and leaves no worker thread.
        s1 = c.post("/api/scratch/stop", headers=stale_hdr)
        s2 = c.post("/api/scratch/stop", headers=stale_hdr)
        assert s1.status_code == 200 and s1.json()["run"]["status"] == "finished"
        assert s1.json()["run"]["model_id"]
        assert s2.status_code == 200 and s2.json()["changed"] is False
        assert not _scratch_threads()

        # Start another run and close the workspace directly (eviction path).
        assert c.post("/api/scratch/start", json={"text": "grimm", "size": "small"}, headers=stale_hdr).status_code == 200
        assert _wait_until(lambda: len(_scratch_threads()) == 1, timeout=5.0)
        ws = server._WORKSPACES[tok]
        server._WORKSPACES.pop(tok, None)
        ws.closed = True
        server._cleanup_workspace(ws)
        assert _wait_until(lambda: not _scratch_threads(), timeout=5.0)
        assert ws.scratch_manager.get_run() is None
    finally:
        _cleanup_client(c, tok)


# ------------------------------------------- 5. own_text limits and privacy
def test_own_text_bounds_and_privacy():
    c, tok = _open_client()
    try:
        secret_short = "XYZZY_PRIVATE_SHORT_TOKEN_9876 "
        short_res = c.post(
            "/api/scratch/start",
            json={"text": "own", "own_text": secret_short * 20, "size": "small"},
            headers=_headers(tok),
        )
        assert short_res.status_code == 400
        assert "XYZZY_PRIVATE_SHORT_TOKEN_9876" not in short_res.text

        secret_long = "QWERTY_PRIVATE_LONG_TOKEN_1234 "
        long_text = (secret_long * ((SCRATCH.MAX_OWN_TEXT_CHARS // len(secret_long)) + 10))
        long_res = c.post(
            "/api/scratch/start",
            json={"text": "own", "own_text": long_text, "size": "small"},
            headers=_headers(tok),
        )
        assert long_res.status_code == 400
        assert "QWERTY_PRIVATE_LONG_TOKEN_1234" not in long_res.text

        # Minimum valid length (2,000 chars, held-out 5% is < 128 bytes) must work and never leak words.
        marker = "VELVET_SECRET_SENTENCE_4422"
        valid_own = (f"The quiet forest had {marker}. ") * 60
        assert 2000 <= len(valid_own) <= 3500
        ok_res = c.post(
            "/api/scratch/start",
            json={"text": "own", "own_text": valid_own, "size": "small"},
            headers=_headers(tok),
        )
        assert ok_res.status_code == 200, ok_res.text
        assert marker not in ok_res.text
        assert _wait_until(
            lambda: len(c.get("/api/scratch", headers=_headers(tok)).json()["run"]["points"]) >= 2,
            timeout=15.0,
        )
        stopped = c.post("/api/scratch/stop", headers=_headers(tok))
        assert stopped.status_code == 200, stopped.text
        assert marker not in stopped.text
        mid = stopped.json()["run"]["model_id"]
        assert mid

        ws = server._WORKSPACES[tok]
        store = server._workspace_builder_store(ws.workspace_dir)
        meta_path = store.path_for(mid) / B.BUILDER_META_FILE
        meta_text = meta_path.read_text(encoding="utf-8")
        assert marker not in meta_text
        meta_obj = json.loads(meta_text)
        assert meta_obj["untrained"] is False
        assert meta_obj["trained"] is True
        assert meta_obj["scratch_training"]["text_title"] == "Your own text"
    finally:
        _cleanup_client(c, tok)


def test_use_more_use_keeps_original_previous_model_and_compose():
    c, tok = _open_client()
    try:
        before_info = c.get("/api/model/status", headers=_headers(tok)).json()
        orig_id = before_info["active"]["model_id"]
        orig_name = before_info["active"]["name"]

        chat_compose = {
            "mode": "chat",
            "messages": [{"role": "user", "content": "Hello ocean"}],
        }
        assert c.post("/api/compose", json=chat_compose, headers=_headers(tok)).status_code == 200
        saved_compose = c.get("/api/state", headers=_headers(tok)).json()["compose"]

        assert c.post("/api/scratch/start", json={"text": "grimm", "size": "small"}, headers=_headers(tok)).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] >= 10,
            timeout=15.0,
        )
        run1 = c.post("/api/scratch/stop", headers=_headers(tok)).json()["run"]
        m1 = run1["model_id"]
        assert m1

        u1 = c.post("/api/scratch/use", json={}, headers=_headers(tok))
        assert u1.status_code == 200, u1.text
        assert u1.json()["run"]["previous_model"] == {"id": orig_id, "name": orig_name}
        assert u1.json()["run"]["previous_compose"] == saved_compose

        # Replace compose with raw prompt as the page does after switching, then train more and use again.
        assert c.post("/api/compose", json={"mode": "raw", "raw": "Once upon a time"}, headers=_headers(tok)).status_code == 200
        assert c.post("/api/scratch/more", headers=_headers(tok)).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] > run1["rounds"] + 5,
            timeout=15.0,
        )
        run2 = c.post("/api/scratch/stop", headers=_headers(tok)).json()["run"]
        m2 = run2["model_id"]
        assert m2 and m2 != m1

        u2 = c.post("/api/scratch/use", json={}, headers=_headers(tok))
        assert u2.status_code == 200, u2.text
        assert u2.json()["run"]["previous_model"] == {"id": orig_id, "name": orig_name}
        assert u2.json()["run"]["previous_compose"] == saved_compose

        # GET /api/scratch returns the same previous model & compose (survives page reload).
        got = c.get("/api/scratch", headers=_headers(tok)).json()["run"]
        assert got["previous_model"] == {"id": orig_id, "name": orig_name}
        assert got["previous_compose"] == saved_compose

        # If the previous model can no longer be inspected/loaded, no link is offered.
        ws = server._WORKSPACES[tok]
        scratch_run = server._scratch_manager(ws).require_run()
        scratch_run.previous_model = {"id": "built-missing-gone", "name": "Gone"}
        got_missing = c.get("/api/scratch", headers=_headers(tok)).json()["run"]
        assert got_missing["previous_model"] is None
    finally:
        _cleanup_client(c, tok)


def test_start_again_while_using_trained_model_keeps_original_previous():
    c, tok = _open_client()
    try:
        before_info = c.get("/api/model/status", headers=_headers(tok)).json()
        orig_id = before_info["active"]["model_id"]
        orig_name = before_info["active"]["name"]

        chat_compose = {
            "mode": "chat",
            "messages": [{"role": "user", "content": "Keep this prompt"}],
        }
        assert c.post("/api/compose", json=chat_compose, headers=_headers(tok)).status_code == 200
        saved_compose = c.get("/api/state", headers=_headers(tok)).json()["compose"]

        assert c.post("/api/scratch/start", json={"text": "grimm", "size": "small"}, headers=_headers(tok)).status_code == 200
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] >= 10,
            timeout=15.0,
        )
        run1 = c.post("/api/scratch/stop", headers=_headers(tok)).json()["run"]
        m1 = run1["model_id"]
        assert m1
        u1 = c.post("/api/scratch/use", json={}, headers=_headers(tok))
        assert u1.status_code == 200, u1.text
        assert u1.json()["run"]["previous_model"] == {"id": orig_id, "name": orig_name}
        assert u1.json()["run"]["previous_compose"] == saved_compose

        # Replace compose and start a brand-new run while m1 is still loaded.
        assert c.post("/api/compose", json={"mode": "raw", "raw": "Once upon a time"}, headers=_headers(tok)).status_code == 200
        s2 = c.post("/api/scratch/start", json={"text": "alice", "size": "small"}, headers=_headers(tok))
        assert s2.status_code == 200, s2.text
        assert s2.json()["run"]["previous_model"] == {"id": orig_id, "name": orig_name}
        assert s2.json()["run"]["previous_compose"] == saved_compose
        assert _wait_until(
            lambda: c.get("/api/scratch", headers=_headers(tok)).json()["run"]["rounds"] >= 10,
            timeout=15.0,
        )
        run2 = c.post("/api/scratch/stop", headers=_headers(tok)).json()["run"]
        m2 = run2["model_id"]
        assert m2 and m2 != m1
        u2 = c.post("/api/scratch/use", json={}, headers=_headers(tok))
        assert u2.status_code == 200, u2.text
        assert u2.json()["run"]["previous_model"] == {"id": orig_id, "name": orig_name}
        assert u2.json()["run"]["previous_compose"] == saved_compose

        # Display name helper uses the model's real name, never its built-* id.
        ws = server._WORKSPACES[tok]
        info_m2 = server._inspect_model_from_workspace_dir(ws.workspace_dir, m2)
        disp = server._scratch_model_display_name(info_m2, None, m2)
        assert disp != m2
        assert "Alice" in disp

        # When there is no run object (e.g. after restart) while m2 is loaded, default_model is offered.
        server._scratch_manager(ws).release_workspace(wait=True)
        after_restart = c.get("/api/scratch", headers=_headers(tok)).json()
        assert after_restart["run"] is None
        assert after_restart["default_model"] == {"id": orig_id, "name": orig_name}
        assert after_restart["active"]["local_training"]["source"] == "scratch_training"
    finally:
        _cleanup_client(c, tok)
