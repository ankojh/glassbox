"""Ticket 9: faults an independent review found in the numbers behind the Flow page.

Each test failed before its fix. The numbers are checked against the model run that made the
answer on screen, or against a small calculation of the test's own.
"""
import base64
import math
import time
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from lab import analysis as A  # noqa: E402
from lab import builder as B  # noqa: E402
from lab.registry import LocalModelRegistry  # noqa: E402
from lab.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    def clean():
        client.post("/api/interventions_clear")
        client.post("/api/knobs/reset")
        client.post("/api/sampler/reset")
        client.post("/api/policy", json={"policy": "truncate"})
        client.post("/api/context", json={"op": "clear"})
    clean()
    yield
    clean()


def prompt(client, text="The capital of France is"):
    assert client.post("/api/compose", json={"mode": "raw", "raw": text}).status_code == 200


def session(client):
    return server._WORKSPACES[client.cookies[server.WORKSPACE_COOKIE]].runtime.S


def get(client, path, **params):
    r = client.get(path, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def numbers(e):
    a = np.frombuffer(base64.b64decode(e["b64"]), dtype=np.float32 if e["dtype"] == "f32" else np.uint8)
    a = a.astype(np.float64)
    if e["dtype"] == "u8":
        a = e["lo"] + a / 255 * (e["hi"] - e["lo"])
    return a.reshape(e["shape"])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Two-layer models built on demand, all in one folder."""
    store = B.BuiltModelStore(tmp_path_factory.mktemp("t09"))

    def make(preset, text, **spec):
        made = B.create_from_request(store, {"preset": preset, "spec": {"name": f"t09-{preset}-{len(text)}", **spec}})
        m, tok, _ = LocalModelRegistry(roots=[store.path_for(made["model_id"]).parent]).load_by_id(made["model_id"])
        s = Session(m, tok, auto_compose=False)
        s.set_ids(tok.encode(text))
        return s, A.Analysis(s)
    return make


# ------------------------------------------------------------ 1: one answer, one run
def edit_and_keep(client):
    prompt(client)
    get(client, "/api/flow")  # fills the store with keys and values of the old text
    assert client.post("/api/policy", json={"policy": "keep"}).status_code == 200
    r = client.post("/api/context", json={"op": "replace", "index": 3, "id": 7042})
    assert r.status_code == 200, r.text


def test_worked_score_is_the_score_on_screen_when_an_old_cache_is_kept(client):
    edit_and_keep(client)
    flow = get(client, "/api/flow")
    best = flow["top"][0]
    out = get(client, "/api/flow/out", id=best["id"])["score"]
    assert out["logit"] == pytest.approx(best["logit"], abs=1e-3)
    assert out["p"] == pytest.approx(best["p"], abs=1e-4)
    assert out["matches"] and out["sum"] == pytest.approx(best["logit"], abs=1e-2)
    assert get(client, "/api/flow/out")["score"]["id"] == best["id"]


def test_worked_score_before_flow_is_fresh_and_leaves_cache_alone(client):
    edit_and_keep(client)
    s = session(client)
    before = (s.cache.version, s.cache.hits, s.cache.misses, s.revision)
    d = get(client, "/api/flow/out")
    assert before == (s.cache.version, s.cache.hits, s.cache.misses, s.revision)
    assert d["fresh"] and d["score"]["matches"]
    assert d["score"]["logit"] == pytest.approx(float(s.ensure_trace().last_logits.max()), abs=1e-3)
    flow = get(client, "/api/flow")
    assert flow["fresh"]["word"]["id"] == d["score"]["id"]
    assert get(client, "/api/flow/out")["score"]["logit"] == pytest.approx(flow["top"][0]["logit"], abs=1e-3)


def test_flow_says_when_the_layers_come_from_another_run_than_the_answer(client):
    prompt(client)
    assert get(client, "/api/flow")["fresh"] is None
    edit_and_keep(client)
    flow = get(client, "/api/flow")
    fresh = flow["fresh"]
    assert fresh["stale"] == 1
    logits = session(client).ensure_trace().last_logits.float()
    p = torch.softmax(logits, -1)
    assert fresh["word"]["id"] == int(p.argmax())
    assert fresh["word"]["p"] == pytest.approx(float(p.max()), abs=1e-4)
    assert fresh["p"] == pytest.approx(float(p[flow["top"][0]["id"]]), abs=1e-4)
    assert abs(fresh["p"] - flow["top"][0]["p"]) > 0.05


def test_clean_cache_and_next_words_are_the_same_run(client):
    prompt(client)
    get(client, "/api/flow")
    client.post("/api/generate", json={"n": 2})
    flow = get(client, "/api/flow")
    assert flow["fresh"] is None
    out = get(client, "/api/flow/out")["score"]
    assert out["logit"] == pytest.approx(flow["top"][0]["logit"], abs=1e-4) and out["matches"]


# ------------------------------------------------------------ 4: the length limit
def test_generating_at_the_limit_adds_nothing_and_keeps_the_session_working(tiny):
    s, an = tiny("gpt2_2l_byte", "a" * 31, family="gpt2", norm_type="layernorm", activation="gelu_new",
                 position_scheme="learned_absolute_table", max_position_embeddings=32)
    assert len(s.ctx) == 31
    first = list(s.generate(1))
    assert [r["type"] for r in first] == ["token", "done"] and len(s.ctx) == 32
    before = [t["id"] for t in s.ctx]
    recs = list(s.generate(3))
    assert [r["type"] for r in recs] == ["done"]
    assert recs[0]["reason"] == "context_limit"
    assert [t["id"] for t in s.ctx] == before
    assert an.flow()["pos"] == 31 and an.flow_inside(0)["pos"] == 31


# ------------------------------------------------------------ 6: the tiny number in the norms
@pytest.mark.parametrize("key,phase,slot", [("mid:0", "norm2", 0), ("pre:1", "norm1", 1), ("mid", "norm2", 1)])
def test_norm_epsilon_follows_the_place_it_was_set_for(client, key, phase, slot):
    prompt(client)
    s = session(client)
    s.m.norm_eps_overrides = {key: 0.5}
    try:
        s.weights_changed()
        d = get(client, "/api/flow/inside", slot=slot)
        info = d["norm1"] if phase == "norm1" else d["mlp"]["norm"]
        assert info["eps"] == 0.5
        assert info["after"] == pytest.approx(float(
            (torch.tensor(1.0) * s.m.norm_forward(
                (s.trace.resid_pre if phase == "norm1" else s.trace.resid_mid)[slot, -1][None],
                s.m.lw(slot, "input_layernorm" if phase == "norm1" else "post_attention_layernorm"),
                None, kind=s.m.norm_kind(), eps=0.5, enabled=True)[0]).norm()), rel=1e-4)
        assert d["mlp"]["matches"] is True
        checks = get(client, "/api/flow/mlp", slot=slot)["checks"]
        assert checks == {"product": True, "answer": True, "added": True}
        other = get(client, "/api/flow/inside", slot=2)
        assert (other["mlp"]["norm"]["eps"] == 0.5) is (key == "mid")
    finally:
        s.m.norm_eps_overrides = {}
        s.weights_changed()


# ------------------------------------------------------------ 8: what a head really gave
@pytest.mark.parametrize("edit,where,share", [
    ({"type": "head", "mode": "zero"}, "result", 0.0),
    ({"type": "head", "mode": "scale", "factor": 0.5}, "result", 0.5),
    ({"type": "attn_force", "key": 0}, "shares", None),
    ({"type": "attn_temp", "temp": 3.0}, "scores", None),
])
def test_an_edited_head_says_where_the_edit_acts_and_what_it_gave(client, edit, where, share):
    prompt(client)
    client.post("/api/interventions", json={**edit, "layer": 2, "heads": [1]})
    q = get(client, "/api/flow/inside", slot=2, head=1)["query"]
    z = session(client).ensure_trace().z[2, -1, 1]
    assert [e["where"] for e in q["edits"]] == [where]
    assert q["used"] == pytest.approx(z.tolist(), abs=1e-5)
    assert q["used_norm"] == pytest.approx(float(z.norm()), abs=1e-4)
    if share is not None:
        assert q["used_norm"] == pytest.approx(share * q["mixed_norm"], abs=1e-3)
        assert q["mixed_norm"] > 0.01
    assert get(client, "/api/flow/inside", slot=2, head=0)["query"]["edits"] == []
    assert get(client, "/api/flow/inside", slot=3, head=1)["query"]["edits"] == []


def test_an_edit_for_other_words_is_not_reported_for_the_last_one(client):
    prompt(client)
    client.post("/api/interventions", json={"type": "head", "mode": "zero", "layer": 2, "heads": [1], "positions": [0, 1]})
    q = get(client, "/api/flow/inside", slot=2, head=1)["query"]
    assert q["edits"] == [] and q["used_norm"] == pytest.approx(q["mixed_norm"], abs=1e-3)


# ------------------------------------------------------------ 10: any part of a big attention map
def test_rows_and_columns_of_the_attention_map_move_separately(client):
    prompt(client, "one two three four five six seven eight nine ten eleven twelve")
    P = session(client).ensure_trace().pattern[3].float().numpy()
    T = P.shape[-1]
    d = get(client, "/api/attention", slot=3, head=2, row=T - 3, rows=3, col=0, cols=4)
    assert (d["row"], d["rows"], d["col"], d["cols"], d["T"]) == (T - 3, 3, 0, 4, T)
    assert numbers(d["pattern"]) == pytest.approx(P[2, T - 3:, :4], abs=1e-6)
    assert len(d["out_norm"]) == 3
    every = get(client, "/api/attention", slot=3, row=T - 3, rows=3, col=0, cols=4)["heads"]
    assert [numbers(e).shape for e in every] == [(3, 4)] * 9
    line = numbers(get(client, "/api/attention", slot=3, head=2, row=T - 1, rows=1)["pattern"])
    assert line.shape == (1, T) and line.sum() == pytest.approx(1, abs=2e-3)


# ------------------------------------------------------------ 16: bytes, and a number without a text
def test_pieces_of_a_character_show_their_own_bytes(client):
    prompt(client, "Hello 🚀")
    ids = [t["id"] for t in get(client, "/api/flow")["tokens"]]
    got = [b for i in range(len(ids)) for b in get(client, "/api/flow/token", i=i)["bytes"]]
    assert bytes(got) == "Hello 🚀".encode()


def test_special_tokens_and_a_byte_model_show_their_own_bytes(client, tiny):
    prompt(client)
    assert bytes(get(client, "/api/flow/token", id=1)["bytes"]).decode() == "<|im_start|>"
    _, an = tiny("gpt2_2l_byte", "é", family="gpt2", norm_type="layernorm", activation="gelu_new",
                 position_scheme="learned_absolute_table")
    assert [an.flow_token(i)["bytes"] for i in range(2)] == [[0xC3], [0xA9]]


def test_a_token_number_needs_no_text(client):
    d = get(client, "/api/flow/token", id=0)
    assert d["id"] == 0 and d["i"] is None and d["norm"] > 0
    assert get(client, "/api/flow/token", i=0) == {"empty": True}
    assert math.isfinite(d["neighbors"][0]["sim"])


# ------------------------------------------------------------ 15: a model made for a check can be taken away again
def test_a_built_model_can_be_deleted_but_not_while_it_is_open():
    spec = {"name": "t09-gone", "family": "llama", "vocab_size": 257, "max_position_embeddings": 32, "num_hidden_layers": 1,
            "hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8}
    with TestClient(server.app) as own, TestClient(server.app) as other:
        made = own.post("/api/builder/create", json={"spec": spec, "activate": True})
        assert made.status_code == 200, made.text
        mid = made.json()["model_id"]
        assert own.delete(f"/api/builder/models/{mid}").status_code == 409, "it is open"
        assert other.delete(f"/api/builder/models/{mid}").status_code == 404, "it belongs to someone else"
        assert own.post("/api/model/unload", json={}).status_code == 200
        ws = server._WORKSPACES[own.cookies[server.WORKSPACE_COOKIE]]
        ws.model_swap = {"target_model_id": mid}
        try:
            assert own.delete(f"/api/builder/models/{mid}").status_code == 409
        finally:
            ws.model_swap = None
        assert mid in [m["id"] for m in get(own, "/api/builder/models")["models"]]
        assert own.delete(f"/api/builder/models/{mid}").status_code == 200
        assert mid not in [m["id"] for m in get(own, "/api/builder/models")["models"]]
        assert own.delete(f"/api/builder/models/{mid}").status_code == 404
        own.post("/api/workspace/delete")
        other.post("/api/workspace/delete")


def test_a_tab_opened_while_a_delete_waits_still_protects_its_model(monkeypatch):
    """The list of tabs is read once the delete holds its lock, so a tab opened just before counts."""
    import threading
    import types
    with TestClient(server.app) as own:
        own.get("/api/state")
        ws = server._WORKSPACES[own.cookies[server.WORKSPACE_COOKIE]]
        deleted, answer = [], []
        store = types.SimpleNamespace(path_for=lambda i: None, delete=deleted.append)
        reached = threading.Event()
        monkeypatch.setattr(server, "_workspace_builder_store", lambda _: (reached.set(), store)[1])
        late = types.SimpleNamespace(workspace_dir=ws.workspace_dir, model_swap={"target_model_id": "m"}, runtime=ws.runtime, closed=False)
        try:
            with server._MODEL_DELETE_LOCK:
                t = threading.Thread(target=lambda: answer.append(own.delete("/api/builder/models/m").status_code))
                t.start()
                assert reached.wait(10)
                time.sleep(0.3)
                with server._WORKSPACES_LOCK:
                    server._WORKSPACES["late-tab"] = late
            t.join(10)
        finally:
            with server._WORKSPACES_LOCK:
                server._WORKSPACES.pop("late-tab", None)
            monkeypatch.undo()
            own.post("/api/workspace/delete")
        assert answer == [409] and deleted == []


def test_an_edit_of_saved_work_makes_old_details_out_of_date(client):
    prompt(client)
    v = get(client, "/api/flow")["version"]
    import json
    headers = {"X-Flow-Version": json.dumps(v)}
    assert client.get("/api/cache", headers=headers).status_code == 200
    assert client.post("/api/cache/edit", json={"op": "scale", "slots": [0], "factor": 0.5}).status_code == 200
    assert client.get("/api/cache", headers=headers).status_code == 409


def test_limit_releases_lock_between_stream_workers(tiny):
    from concurrent.futures import ThreadPoolExecutor

    s, _ = tiny("gpt2_2l_byte", "a" * 32, family="gpt2", norm_type="layernorm", activation="gelu_new",
                position_scheme="learned_absolute_table", max_position_embeddings=32)
    stream = s.generate(1)

    def take_lock():
        if not s.lock.acquire(timeout=0.25):
            return False
        s.lock.release()
        return True

    with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second, ThreadPoolExecutor(1) as third:
        assert first.submit(next, stream).result()["reason"] == "context_limit"
        end = second.submit(next, stream, None)
        assert third.submit(take_lock).result()
        assert end.result() is None


def test_output_when_the_last_token_was_evicted(tiny):
    s, a = tiny("gpt2_2l_byte", "hello", family="gpt2", norm_type="layernorm", activation="gelu_new",
                position_scheme="learned_absolute_table")
    s.commit([dict(t, pos=p) for t, p in zip(s.ctx, [5, 6, 7, 8, 1])])
    a.flow()
    s.set_cache_window(2)
    assert s.ctx[-1]["uid"] in s.evicted_tokens
    before = (s.cache.version, s.cache.hits, s.cache.misses, s.revision)
    assert a.flow_out()["fresh"]
    assert before == (s.cache.version, s.cache.hits, s.cache.misses, s.revision)


def test_flow_version_applies_even_if_ids_stay_the_same(client):
    assert get(client, "/api/flow")["version"]["revision"] == session(client).revision
    prompt(client)
    v = get(client, "/api/flow")["version"]
    s = session(client)
    assert v == dict(workspace_id=client.cookies[server.WORKSPACE_COOKIE], revision=s.revision, model_revision=s.model_revision)
    import json
    def header(**change):
        return {"X-Flow-Version": json.dumps({**v, **change})}
    assert client.get("/api/flow/inside", headers=header()).status_code == 200
    for change in [dict(model_revision=v["model_revision"]+1), dict(workspace_id="other")]:
        assert client.get("/api/flow/inside", headers=header(**change)).status_code == 409
    s.commit([dict(t, hidden=i == 0) for i, t in enumerate(s.ctx)])
    for path in ["flow/inside", "flow/match?slot=0&head=0&i=0", "flow/mlp?slot=0", "flow/token?i=0", "flow/out",
                 "flow/word?i=0", "attention?slot=0", "weights", "heads", "cache", "norms"]:
        assert client.get("/api/"+path, headers=header()).status_code == 409, path
    assert client.post("/api/bpe", json={"text":"hello"}, headers=header()).status_code == 409
    assert client.get("/api/flow/inside").status_code == 200


def test_edited_map_gives_full_row_total_even_for_a_single_cell(client):
    prompt(client)
    s = session(client)
    s.interventions = [{"enabled": True, "type": "pattern_edit", "layer": 0, "heads": [0], "positions": [0], "keys": [1], "value": 0.5}]
    s.weights_changed()
    d = get(client, "/api/attention", slot=0, head=0, row=0, rows=2, col=1, cols=1)
    assert numbers(d["pattern"])[0, 0] == 0.5
    assert d["row_sums"] == pytest.approx([1.5, 1], abs=0.001)
    assert d["edited_rows"] == [0]


@pytest.mark.parametrize("scope", [{"uids": []}, {"positions": []}, {"positions": [999]}])
def test_empty_temperature_scope_is_not_an_edit(client, scope):
    prompt(client)
    s = session(client)
    s.interventions = [{"enabled": True, "type": "attn_temp", "layer": 0, "temp": 5, **scope}]
    s.weights_changed()
    assert get(client, "/api/flow/inside", slot=0)["query"]["edits"] == []


def test_stop_tokens_include_zero_and_an_added_marker(client):
    prompt(client)
    s = session(client)
    client.post("/api/interventions", json={"type": "logit_bias", "token": 0, "bias": 100})
    f = get(client, "/api/flow")
    assert {e["id"] for e in f["stops"]} == {0, s.tok.eos_id}
    assert f["stop_after"] == pytest.approx(1)
    assert not f["finished"]
    assert list(s.generate(1))[-1]["reason"] == "eos"
    assert get(client, "/api/flow")["finished"]


def test_cache_warning_even_when_scores_agree(client):
    prompt(client)
    s = session(client)
    assert get(client, "/api/flow")["cache_warning"] is None
    s.commit([dict(t, hidden=i == 0) for i, t in enumerate(s.ctx)])
    assert get(client, "/api/flow")["cache_warning"] == "hidden"
    client.post("/api/knobs", json={"causal": False})
    assert get(client, "/api/flow")["cache_warning"] == "ahead"


def test_gpt2_projection_biases(tiny):
    _, a = tiny("gpt2_2l_byte", "bias", family="gpt2", norm_type="layernorm", activation="gelu_new",
                position_scheme="learned_absolute_table")
    assert set(a.flow_inside(0)["biases"]) >= {"q", "k", "v", "up", "down"}


# ------------------------------------------------------------ what ended the last run
def test_a_stop_phrase_counts_only_in_new_words(client):
    prompt(client)
    s = session(client)
    client.post("/api/sampler", json={"mode": "greedy", "stop_strings": ["capital"]})
    assert get(client, "/api/flow")["run_end"] is None  # the reader's own text ended nothing
    first = list(s.generate(1))
    assert first[-1] == {"type": "done", "reason": "length"}
    assert get(client, "/api/flow")["run_end"] == {"reason": "length", "phrase": None}
    word = first[0]["chosen"]["text"]
    prompt(client)
    client.post("/api/sampler", json={"stop_strings": [word]})
    r = client.post("/api/generate", json={"n": 5})
    end = r.text.strip().splitlines()[-1]
    assert '"stop string"' in end and word.strip() in end
    assert get(client, "/api/flow")["run_end"] == {"reason": "stop string", "phrase": word}
    prompt(client)
    assert get(client, "/api/flow")["run_end"] is None  # another text, another story


def test_a_stop_phrase_can_be_spread_over_the_rounds_of_one_run(client):
    prompt(client)
    client.post("/api/sampler", json={"mode": "greedy"})
    s = session(client)
    a, b = (r["chosen"]["text"] for r in list(s.generate(2))[:2])
    client.post("/api/sampler", json={"stop_strings": [a + b]})

    def two_rounds(**more):
        prompt(client)
        for body in ({"n": 1}, {"n": 1, **more}):
            assert client.post("/api/generate", json=body).status_code == 200
        return get(client, "/api/flow")["run_end"]

    assert two_rounds() == {"reason": "length", "phrase": None}
    assert two_rounds(continues=True) == {"reason": "stop string", "phrase": a + b}


def test_stop_is_named_even_between_two_rounds(client):
    prompt(client)
    client.post("/api/generate", json={"n": 1})
    client.post("/api/stop")
    assert get(client, "/api/flow")["run_end"]["reason"] == "stopped"
    client.post("/api/context", json={"op": "delete_uid", "uid": session(client).ctx[-1]["uid"]})
    assert get(client, "/api/flow")["run_end"] is None
