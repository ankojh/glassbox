"""Focused regressions for Glassbox v2 live debugger controls (ticket 03)."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab.control import (
    COMPLETE,
    PAUSED,
    CancelRequest,
    ControlManager,
    PauseRequest,
    RunUntilRequest,
    RunUntilTarget,
    StartRequest,
    StatusRequest,
    StepRequest,
)
from lab.model import Model
from lab.session import Session


class _TinyTok:
    eos_id = 0
    special: dict = {}
    template: dict = {}

    def render_chat(self, messages, template=None):
        return " ".join(m["content"] for m in messages)

    def render_chat_segments(self, messages, template=None):
        return self.render_chat(messages, template), [], {}

    def bytes_of(self, i):
        return [i]

    def encode(self, text):
        return [(ord(c) % 40) + 1 for c in text] or [1]

    def decode(self, ids):
        return "".join(chr(97 + (i % 26)) for i in ids)

    def text(self, i):
        return str(i)

    def piece(self, i):
        return str(i)

    def info(self, i):
        return {"id": i, "text": str(i)}


def _write_tiny_dir(root: Path, *, with_tokenizer: bool = False) -> Model:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261220)
    d, h, hkv, dh, ff, layers, vocab = 16, 4, 2, 4, 24, 2, 41
    (root / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False, "hidden_act": "silu",
    }))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.randn(d),
        "lm_head.weight": torch.randn(vocab, d),
    }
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
    if with_tokenizer:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        chars = "abcdefghijklmnopqrstuvwxyz0123456789 .,!?"
        tk = Tokenizer(BPE(vocab={c: i for i, c in enumerate(chars)}, merges=[], unk_token="?"))
        tk.save(str(root / "tokenizer.json"))
    return Model(root)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    return _write_tiny_dir(tmp_path_factory.mktemp("tiny_control_model"))


@pytest.fixture
def tiny(tiny_model_dir):
    return tiny_model_dir, _TinyTok()


def _new_session(model, tok, ids=(3, 7, 3)):
    s = Session(model, tok)
    s.set_ids(list(ids))
    s.reset_cache()
    return s


def _cache_snapshot(s):
    return {
        "version": s.cache.version,
        "len": len(s.cache.meta),
        "hits": s.cache.hits,
        "misses": s.cache.misses,
        "meta": [dict(mt) for mt in s.cache.meta],
        "K": [k.clone() for k in s.cache.K],
        "V": [v.clone() for v in s.cache.V],
    }


def _assert_cache_equal(s, snap):
    assert s.cache.version == snap["version"]
    assert len(s.cache.meta) == snap["len"]
    assert s.cache.hits == snap["hits"]
    assert s.cache.misses == snap["misses"]
    assert [dict(mt) for mt in s.cache.meta] == snap["meta"]
    assert all(torch.equal(a, b) for a, b in zip(s.cache.K, snap["K"]))
    assert all(torch.equal(a, b) for a, b in zip(s.cache.V, snap["V"]))


def _start(ctl, s, command_id="start-1", **kw):
    res = ctl.start(StartRequest(command_id=command_id, expected_revision=s.revision, **kw))
    assert res.status == 200, res.body
    return res.body


def _control_req(cls, start, command_id, *, revision=None, cursor=None, **kw):
    return cls(
        control_id=start["control_id"],
        owner_capability=start["owner_capability"],
        command_id=command_id,
        expected_revision=start["revision"] if revision is None else revision,
        cursor=start["cursor"] if cursor is None else cursor,
        **kw,
    )


def _status(ctl, start):
    res = ctl.status(StatusRequest(
        control_id=start["control_id"], owner_capability=start["owner_capability"],
    ))
    assert res.status == 200, res.body
    return res.body


# --------------------------------------------------------------- idempotency
def test_step_replay_is_idempotent_and_stale_cursor_rejected(tiny):
    m, tok = tiny
    s = _new_session(m, tok)
    ctl = ControlManager(s, default_lease_seconds=10)
    start = _start(ctl, s)
    cache_before = _cache_snapshot(s)

    step_req = _control_req(StepRequest, start, "step-1")
    first = ctl.step(step_req)
    assert first.status == 200
    b1 = first.body
    assert b1["state"] == PAUSED
    assert b1["command"] == {"id": "step-1", "replayed": False}
    assert b1["pass"]["steps"] == 1 and not b1["pass"]["committed"]
    assert b1["boundary"]["steps"] == 1 and b1["boundary"]["operation"]
    assert b1["cursor"] != start["cursor"]
    _assert_cache_equal(s, cache_before)

    replay = ctl.step(step_req)
    assert replay.status == 200
    b2 = replay.body
    assert b2["command"] == {"id": "step-1", "replayed": True}
    assert {k: v for k, v in b2.items() if k != "command"} == {
        k: v for k, v in b1.items() if k != "command"
    }
    snap = _status(ctl, start)
    assert snap["state"] == PAUSED
    assert snap["cursor"] == b1["cursor"]
    assert snap["boundary"] == b1["boundary"]
    assert snap["pass"]["steps"] == 1
    _assert_cache_equal(s, cache_before)

    # Different command id with the pre-step cursor is stale and must not advance.
    stale = ctl.step(_control_req(
        StepRequest, start, "step-stale", revision=b1["revision"], cursor=start["cursor"],
    ))
    assert stale.status == 409
    assert stale.body["ok"] is False
    assert stale.body["error"]["code"] == "stale"
    assert stale.body["error"]["recovery"]["reason"] == "cursor_mismatch"
    snap2 = _status(ctl, start)
    assert snap2["pass"]["steps"] == 1
    assert snap2["cursor"] == b1["cursor"]
    assert snap2["boundary"] == b1["boundary"]
    _assert_cache_equal(s, cache_before)

    second = ctl.step(_control_req(StepRequest, start, "step-2", revision=b1["revision"], cursor=b1["cursor"]))
    assert second.status == 200
    assert second.body["pass"]["steps"] == 2
    assert second.body["cursor"] != b1["cursor"]
    _assert_cache_equal(s, cache_before)


# -------------------------------------------------------- race / auth / busy
def test_concurrent_step_race_unauthorized_and_busy_start(tiny):
    m, tok = tiny
    s = _new_session(m, tok)
    ctl = ControlManager(s, default_lease_seconds=10)
    start = _start(ctl, s)
    cache_before = _cache_snapshot(s)

    barrier = threading.Barrier(2)
    results = [None, None]

    def race(idx, command_id):
        barrier.wait()
        results[idx] = ctl.step(_control_req(StepRequest, start, command_id))

    threads = [threading.Thread(target=race, args=(i, f"race-{i}")) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert all(not t.is_alive() for t in threads)
    assert sorted(r.status for r in results) == [200, 409]
    win = next(r for r in results if r.status == 200)
    lose = next(r for r in results if r.status == 409)
    assert win.body["state"] == PAUSED
    assert win.body["pass"]["steps"] == 1
    assert lose.body["error"]["code"] == "stale"
    assert win.body["command"]["id"] != lose.body["command"]["id"]
    snap = _status(ctl, start)
    assert snap["state"] == PAUSED
    assert snap["pass"]["steps"] == 1
    assert snap["cursor"] == win.body["cursor"]
    assert snap["boundary"] == win.body["boundary"]
    _assert_cache_equal(s, cache_before)

    wrong = "not-the-owner-capability"
    wrong_results = [
        ctl.status(StatusRequest(control_id=start["control_id"], owner_capability=wrong)),
        ctl.step(StepRequest(
            control_id=start["control_id"], owner_capability=wrong, command_id="bad-step",
            expected_revision=snap["revision"], cursor=snap["cursor"],
        )),
        ctl.cancel(CancelRequest(
            control_id=start["control_id"], owner_capability=wrong, command_id="bad-cancel",
            expected_revision=snap["revision"], cursor=snap["cursor"],
        )),
    ]
    for res in wrong_results:
        assert res.status == 403
        assert res.body["error"]["code"] == "unauthorized"
        assert start["owner_capability"] not in json.dumps(res.body)
    snap2 = _status(ctl, start)
    assert snap2["state"] == PAUSED
    assert snap2["pass"]["steps"] == 1
    assert snap2["cursor"] == snap["cursor"]
    assert snap2["boundary"] == snap["boundary"]
    assert not snap2["closed"] and snap2["pass"]["done"] is False
    _assert_cache_equal(s, cache_before)

    busy = ctl.start(StartRequest(command_id="start-2", expected_revision=s.revision))
    assert busy.status == 423
    assert busy.body["ok"] is False
    assert busy.body["error"]["code"] == "busy"
    assert "owner_capability" not in json.dumps(busy.body)
    assert start["owner_capability"] not in json.dumps(busy.body)
    assert ctl.active_control_id == start["control_id"]


# ------------------------------------------------------- pause during run
class _SlowPending:
    def __init__(self, inner, first_started, steps_log, log_lock):
        self._inner = inner
        self._first_started = first_started
        self._steps_log = steps_log
        self._log_lock = log_lock
        self._first = True

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def step(self):
        if self._first:
            self._first = False
            self._first_started.set()
            time.sleep(0.1)
        step = self._inner.step()
        with self._log_lock:
            self._steps_log.append(step)
        return step


def test_run_until_pause_acknowledges_at_boundary_without_commit(tiny):
    m, tok = tiny
    s = _new_session(m, tok)
    ctl = ControlManager(s, default_lease_seconds=10)
    cache_before = _cache_snapshot(s)

    first_started = threading.Event()
    steps_log = []
    log_lock = threading.Lock()
    orig_start_pending = s.start_pending

    def wrapped_start_pending(*args, **kwargs):
        return _SlowPending(orig_start_pending(*args, **kwargs), first_started, steps_log, log_lock)

    s.start_pending = wrapped_start_pending
    try:
        start = _start(ctl, s)
    finally:
        s.start_pending = orig_start_pending

    run_result = {}
    pause_result = {}

    def do_run():
        run_result["res"] = ctl.run_until(_control_req(
            RunUntilRequest, start, "run-1", until=RunUntilTarget(kind="complete"),
        ))

    run_thread = threading.Thread(target=do_run, daemon=True)
    run_thread.start()
    assert first_started.wait(2.0)

    def do_pause():
        pause_result["res"] = ctl.pause(_control_req(PauseRequest, start, "pause-1"))

    pause_thread = threading.Thread(target=do_pause, daemon=True)
    pause_thread.start()
    run_thread.join(timeout=5)
    pause_thread.join(timeout=5)
    assert not run_thread.is_alive() and not pause_thread.is_alive()

    rr = run_result["res"]
    pr = pause_result["res"]
    assert rr.status == 200 and pr.status == 200
    rb, pb = rr.body, pr.body
    assert rb["state"] == PAUSED and pb["state"] == PAUSED
    assert rb["cursor"] == pb["cursor"]
    assert rb["boundary"] == pb["boundary"]
    assert rb["boundary"] is not None
    assert rb["pass"]["steps"] == pb["pass"]["steps"]
    assert rb["pass"]["committed"] is False and rb["pass"]["done"] is False
    assert rb["command"]["id"] == "run-1" and pb["command"]["id"] == "pause-1"

    with log_lock:
        executed = list(steps_log)
    assert len(executed) == rb["pass"]["steps"]
    assert executed[-1] is not None
    assert rb["boundary"]["index"] == executed[-1].index
    assert rb["boundary"]["operation"] == executed[-1].operation
    _assert_cache_equal(s, cache_before)

    # Once paused, no further operations execute and nothing commits.
    time.sleep(0.05)
    with log_lock:
        assert len(steps_log) == len(executed)
    _assert_cache_equal(s, cache_before)
    snap = _status(ctl, start)
    assert snap["state"] == PAUSED
    assert snap["cursor"] == rb["cursor"]
    assert snap["boundary"] == rb["boundary"]
    assert snap["pass"]["committed"] is False


# ------------------------------------------------------------ endpoint tests
@pytest.fixture(scope="module")
def tiny_server(tmp_path_factory):
    from lab.tokenizer import Tok

    root = tmp_path_factory.mktemp("tiny_control_server")
    _write_tiny_dir(root, with_tokenizer=True)
    old_env = os.environ.get("LAB_MODEL")
    if "server" not in sys.modules:
        os.environ["LAB_MODEL"] = str(root)
    import server  # noqa: E402
    saved = {name: getattr(server, name) for name in ("model", "tok", "S", "A", "Wt", "ctl")}
    tiny_m = Model(root)
    tiny_t = Tok(root)
    try:
        yield server, tiny_m, tiny_t
    finally:
        for name, value in saved.items():
            setattr(server, name, value)
        if old_env is None:
            os.environ.pop("LAB_MODEL", None)
        else:
            os.environ["LAB_MODEL"] = old_env


@pytest.fixture
def api(tiny_server):
    from fastapi.testclient import TestClient
    from lab.analysis import Analysis
    from lab.weights import Weights

    server, tiny_m, tiny_t = tiny_server
    saved = {name: getattr(server, name) for name in ("model", "tok", "S", "A", "Wt", "ctl")}
    s = _new_session(tiny_m, tiny_t)
    ctl = ControlManager(s, default_lease_seconds=10)
    server.model = tiny_m
    server.tok = tiny_t
    server.S = s
    server.A = Analysis(s)
    server.Wt = Weights(s)
    server.ctl = ctl
    try:
        yield TestClient(server.app), server, s, ctl
    finally:
        for name, value in saved.items():
            setattr(server, name, value)


def test_v1_busy_during_control_and_released_after_cancel(api):
    client, server, s, ctl = api
    rev_before = s.revision
    cache_before = _cache_snapshot(s)

    r = client.post("/api/control/start", json={"command_id": "start-http", "expected_revision": rev_before})
    assert r.status_code == 200, r.text
    start = r.json()
    cid, cap = start["control_id"], start["owner_capability"]
    step_payload = {
        "control_id": cid,
        "owner_capability": cap,
        "command_id": "step-http",
        "expected_revision": start["revision"],
        "cursor": start["cursor"],
    }
    step = client.post("/api/control/step", json=step_payload)
    assert step.status_code == 200, step.text
    step_body = step.json()
    assert step_body["state"] == "paused" and step_body["pass"]["steps"] == 1
    _assert_cache_equal(s, cache_before)

    # HTTP retry is idempotent; stale cursor is rejected without advancing.
    retry = client.post("/api/control/step", json=step_payload)
    assert retry.status_code == 200
    rb = retry.json()
    assert rb["command"] == {"id": "step-http", "replayed": True}
    assert rb["cursor"] == step_body["cursor"]
    assert rb["boundary"] == step_body["boundary"]
    assert rb["pass"]["steps"] == 1
    stale = client.post("/api/control/step", json={
        **step_payload, "command_id": "step-http-stale", "cursor": start["cursor"],
    })
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "stale"
    _assert_cache_equal(s, cache_before)

    # Old v1 mutation routes are rejected with 423 busy while control is active.
    for path, payload in (
        ("/api/pick", {"id": 5}),
        ("/api/context", {"op": "append_text", "text": "abc"}),
    ):
        mr = client.post(path, json=payload)
        assert mr.status_code == 423, (path, mr.status_code, mr.text)
        mb = mr.json()
        assert mb["ok"] is False
        assert mb["error"]["code"] == "busy"
        assert mb["error"]["status"] == 423

    # Read routes stay available and state revision did not change.
    sr = client.get("/api/state")
    assert sr.status_code == 200
    sb = sr.json()
    assert sb["revision"] == rev_before
    assert [t["id"] for t in sb["tokens"]] == [3, 7, 3]
    assert sb["cache"]["slots"] == 0 and sb["cache"]["hits"] == 0 and sb["cache"]["misses"] == 0
    _assert_cache_equal(s, cache_before)

    # Another tab with the wrong capability is unauthorized and cannot mutate.
    wrong = "wrong-owner-capability"
    for path, payload in (
        ("/api/control/status", {"control_id": cid, "owner_capability": wrong}),
        ("/api/control/step", {
            "control_id": cid, "owner_capability": wrong, "command_id": "bad-step",
            "expected_revision": step_body["revision"], "cursor": step_body["cursor"],
        }),
        ("/api/control/cancel", {
            "control_id": cid, "owner_capability": wrong, "command_id": "bad-cancel",
            "expected_revision": step_body["revision"], "cursor": step_body["cursor"],
        }),
    ):
        ur = client.post(path, json=payload)
        assert ur.status_code == 403
        ub = ur.json()
        assert ub["ok"] is False and ub["error"]["code"] == "unauthorized"
        assert cap not in ur.text
    # A tab that omits the capability is rejected without mutating (schema validation 422).
    missing = client.post("/api/control/cancel", json={
        "control_id": cid, "command_id": "missing-cap-cancel",
        "expected_revision": step_body["revision"], "cursor": step_body["cursor"],
    })
    assert missing.status_code in (403, 422)
    mb = missing.json()
    assert mb["ok"] is False
    assert mb["error"]["code"] in ("unauthorized", "invalid_request")
    assert cap not in missing.text
    st = client.post("/api/control/status", json={"control_id": cid, "owner_capability": cap})
    assert st.status_code == 200
    assert st.json()["state"] == "paused" and st.json()["pass"]["steps"] == 1
    _assert_cache_equal(s, cache_before)

    # A second start while active is 423 busy and never leaks the capability.
    busy = client.post("/api/control/start", json={"command_id": "start-http-2", "expected_revision": rev_before})
    assert busy.status_code == 423
    bb = busy.json()
    assert bb["error"]["code"] == "busy"
    assert "owner_capability" not in busy.text
    assert cap not in busy.text

    # Cancel discards staged effects and releases old v1 mutations immediately.
    cancel = client.post("/api/control/cancel", json={
        "control_id": cid, "owner_capability": cap, "command_id": "cancel-http",
        "expected_revision": step_body["revision"], "cursor": step_body["cursor"],
    })
    assert cancel.status_code == 200, cancel.text
    cb = cancel.json()
    assert cb["state"] == "cancelled"
    assert cb["pass"]["committed"] is False and cb["pass"]["status"] == "aborted"
    _assert_cache_equal(s, cache_before)

    pick = client.post("/api/pick", json={"id": 5})
    assert pick.status_code == 200, pick.text
    pb = pick.json()
    assert pb["revision"] == rev_before + 1
    assert [t["id"] for t in pb["tokens"]] == [3, 7, 3, 5]
    assert len(s.cache.meta) == 0 and s.cache.hits == 0 and s.cache.misses == 0


def test_lease_expiry_cleans_staged_pass_and_releases_v1(api):
    client, server, s, ctl = api
    rev_before = s.revision
    cache_before = _cache_snapshot(s)

    r = client.post("/api/control/start", json={
        "command_id": "lease-start", "expected_revision": rev_before, "lease_seconds": 0.3,
    })
    assert r.status_code == 200, r.text
    start = r.json()
    assert start["lease"]["seconds"] == 0.3
    cid, cap = start["control_id"], start["owner_capability"]
    step = client.post("/api/control/step", json={
        "control_id": cid, "owner_capability": cap, "command_id": "lease-step",
        "expected_revision": start["revision"], "cursor": start["cursor"],
    })
    assert step.status_code == 200, step.text
    step_body = step.json()
    assert step_body["state"] == "paused"
    _assert_cache_equal(s, cache_before)

    blocked = client.post("/api/pick", json={"id": 5})
    assert blocked.status_code == 423 and blocked.json()["error"]["code"] == "busy"

    # Let the lease expire without making any control call; v1 must work immediately.
    time.sleep(0.7)
    ok = client.post("/api/pick", json={"id": 5})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["revision"] == rev_before + 1
    assert [t["id"] for t in body["tokens"]] == [3, 7, 3, 5]
    _assert_cache_equal(s, cache_before)

    st = client.post("/api/control/status", json={"control_id": cid, "owner_capability": cap})
    assert st.status_code == 200
    sb = st.json()
    assert sb["state"] == "expired"
    assert sb["pass"]["status"] == "aborted" and sb["pass"]["committed"] is False


# ------------------------------------------------------- complete parity
def test_run_until_complete_commits_same_cache_as_process_pending(tiny):
    m, tok = tiny
    s_fast = _new_session(m, tok)
    s_fast.process_pending()
    s_ctl = _new_session(m, tok)
    ctl = ControlManager(s_ctl, default_lease_seconds=10)
    start = _start(ctl, s_ctl)

    res = ctl.run_until(_control_req(
        RunUntilRequest, start, "run-complete", until=RunUntilTarget(kind="complete"),
    ))
    assert res.status == 200
    body = res.body
    assert body["state"] == COMPLETE
    assert body["pass"]["committed"] is True
    assert body["pass"]["done"] is True
    assert body["pass"]["steps"] > 0
    assert body["boundary"]["committed"] is True
    assert body["boundary"]["state"] == COMPLETE
    assert ctl.active_control_id is None

    assert len(s_ctl.cache.meta) == len(s_fast.cache.meta) == 3
    assert (s_ctl.cache.hits, s_ctl.cache.misses) == (s_fast.cache.hits, s_fast.cache.misses) == (0, 3)
    assert [(mt["id"], mt["pos"]) for mt in s_ctl.cache.meta] == [
        (mt["id"], mt["pos"]) for mt in s_fast.cache.meta
    ]
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(s_ctl.cache.K, s_fast.cache.K))
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(s_ctl.cache.V, s_fast.cache.V))
