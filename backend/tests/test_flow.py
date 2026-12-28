"""Tests for GET /api/flow, run in-process against the FastAPI app with TestClient.

These do NOT touch the already-running server on port 8800 - they load their own
Model/Session/Analysis instances by importing backend/server.py directly.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

PROMPT = "The capital of France is"


@pytest.fixture(scope="session")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    """Reset all session state before every test so tests are order-independent."""
    client.post("/api/interventions_clear")
    client.post("/api/knobs/reset")
    client.post("/api/sampler/reset")
    client.post("/api/context", json={"op": "clear"})
    yield


def set_prompt(client, text=PROMPT):
    r = client.post("/api/compose", json={"mode": "raw", "raw": text})
    assert r.status_code == 200
    return r


def find_token(top, text):
    return next((t for t in top if t["text"] == text), None)


# --------------------------------------------------------------------- empty
def test_flow_empty_context(client):
    r = client.get("/api/flow")
    assert r.status_code == 200
    body = r.json()
    assert body["empty"] and "revision" in body["version"]


def test_flow_empty_context_after_clearing_nonempty(client):
    set_prompt(client)
    assert client.get("/api/flow").json().get("empty") is not True

    client.post("/api/context", json={"op": "clear"})
    r = client.get("/api/flow")
    assert r.status_code == 200
    assert r.json()["empty"] and "revision" in r.json()["version"]


# --------------------------------------------------------------- response shape
def test_flow_response_shape(client):
    set_prompt(client)
    r = client.get("/api/flow")
    assert r.status_code == 200
    body = r.json()

    for key in ("pos", "compose", "tokens", "embeddings", "layers", "logits", "top", "sampler", "ms"):
        assert key in body, f"missing top-level key {key!r}"

    n_tokens = len(server.tok.encode(PROMPT))
    assert n_tokens == 5
    assert body["pos"] == n_tokens - 1

    # ---- compose
    compose = body["compose"]
    assert compose["mode"] == "raw"
    assert compose["rendered"] == PROMPT
    assert compose["template_used"] is False

    # ---- tokens (now includes uid)
    tokens = body["tokens"]
    assert len(tokens) == n_tokens
    for i, t in enumerate(tokens):
        assert set(t.keys()) >= {"i", "uid", "id", "text", "special", "hidden"}
        assert t["i"] == i
        assert isinstance(t["uid"], int)
        assert isinstance(t["id"], int)
        assert isinstance(t["text"], str)
        assert isinstance(t["special"], bool)
        assert isinstance(t["hidden"], bool)
    assert tokens[0]["text"] == "The"
    assert tokens[-1]["text"] == " is"

    # ---- embeddings
    emb = body["embeddings"]
    assert set(emb.keys()) == {"strips", "norms"}
    strips = emb["strips"]
    assert set(strips.keys()) >= {"shape", "dtype", "b64"}
    assert strips["shape"] == [n_tokens, 48]
    assert strips["dtype"] == "f32"
    assert isinstance(strips["b64"], str) and len(strips["b64"]) > 0
    assert len(emb["norms"]) == n_tokens
    assert all(isinstance(x, float) for x in emb["norms"])

    # ---- layers: embed + 30 transformer layers = 31
    layers = body["layers"]
    assert len(layers) == 31
    assert layers[0]["name"] == "embed"
    assert layers[0]["layer"] == -1
    assert layers[0]["attn_norm"] is None
    assert layers[0]["mlp_norm"] is None
    assert layers[0]["attends"] == []
    for layer in layers[1:]:
        assert set(layer.keys()) == {"name", "layer", "guess", "top", "final_p", "attn_norm", "mlp_norm", "attends"}
        assert layer["name"] == f"L{layer['layer']}"
        assert isinstance(layer["attn_norm"], float)
        assert isinstance(layer["mlp_norm"], float)
        assert len(layer["attends"]) == min(5, n_tokens)
        for a in layer["attends"]:
            assert set(a.keys()) == {"i", "text", "w"}
        for guess_holder in (layer["guess"], *layer["top"]):
            assert set(guess_holder.keys()) == {"id", "text", "p"}
    layer_ids = [layer["layer"] for layer in layers[1:]]
    assert len(layer_ids) == 30
    assert len(set(layer_ids)) == 30  # each real layer appears once

    # ---- logits (raw top-200 + tail_mass + tail_count)
    logits = body["logits"]
    assert len(logits["ids"]) == len(logits["values"]) == len(logits["texts"]) == 200
    assert logits["values"] == sorted(logits["values"], reverse=True)
    assert isinstance(logits["tail_mass"], float)
    assert 0.0 <= logits["tail_mass"] < 1.0
    assert logits["tail_count"] == server.model.V - 200

    # ---- top (softmax over all logits, top 20) = "final" model probabilities
    top = body["top"]
    assert len(top) == 20
    for t in top:
        assert set(t.keys()) == {"id", "text", "p", "logit"}
        assert isinstance(t["id"], int)
        assert 0.0 <= t["p"] <= 1.0
    probs = [t["p"] for t in top]
    assert probs == sorted(probs, reverse=True)

    # ---- sampler record ("after_sampler" view: the sampler chain + draw)
    rec = body["sampler"]
    for key in ("stages", "final_alive", "final_entropy", "draw", "mode", "processed"):
        assert key in rec
    assert isinstance(rec["stages"], list) and len(rec["stages"]) > 0
    assert rec["stages"][0]["stage"] == "raw"

    # ---- interventions: flow() itself carries no "interventions" key, but the
    # full session state (which flow's hooks consult) is reachable via /api/state
    state = client.get("/api/state").json()
    assert state["interventions"] == []


def test_flow_tokens_match_state_tokens(client):
    set_prompt(client)
    flow_tokens = client.get("/api/flow").json()["tokens"]
    state_tokens = client.get("/api/state").json()["tokens"]
    assert len(flow_tokens) == len(state_tokens)
    for ft, st in zip(flow_tokens, state_tokens):
        assert ft["uid"] == st["uid"]
        assert ft["id"] == st["id"]
        assert ft["text"] == st["text"]
        assert ft["hidden"] == st["hidden"]


# ------------------------------------------------------------- matches peek()
def test_flow_matches_peek_greedy(client):
    """flow()'s 'top' (raw softmax) and 'sampler' record should agree with
    what /api/peek computes for the identical context + sampler config."""
    set_prompt(client)
    client.post("/api/sampler", json={"mode": "greedy"})

    flow_body = client.get("/api/flow").json()
    peek_rec = client.post("/api/peek").json()

    # chosen token and its probability agree closely (tiny float-op-order jitter only)
    assert flow_body["sampler"]["chosen"] == peek_rec["chosen"]
    assert flow_body["sampler"]["chosen_final_p"] == pytest.approx(peek_rec["chosen_final_p"], abs=1e-4)
    assert flow_body["sampler"]["final_entropy"] == pytest.approx(peek_rec["final_entropy"], abs=1e-4)
    assert flow_body["sampler"]["raw_rank"] == peek_rec["raw_rank"]

    # the raw-logit softmax top token (flow's "top") matches the sampler's own
    # "raw" stage snapshot, and matches peek's "raw" stage too
    flow_top0 = flow_body["top"][0]
    flow_raw_stage_top0 = flow_body["sampler"]["stages"][0]["top"][0]
    peek_raw_stage_top0 = peek_rec["stages"][0]["top"][0]
    assert flow_top0["id"] == flow_raw_stage_top0["id"] == peek_raw_stage_top0["id"]
    assert flow_top0["p"] == pytest.approx(flow_raw_stage_top0["p"], abs=1e-4)
    assert flow_top0["p"] == pytest.approx(peek_raw_stage_top0["p"], abs=1e-4)


def test_flow_matches_peek_sample_mode(client):
    """Even in stochastic 'sample' mode, flow() and peek() must not consume the
    sampler's RNG (both restore it), so repeated calls stay in lock-step."""
    set_prompt(client)
    client.post("/api/sampler/reset")  # default mode="sample", seed=42

    first = client.get("/api/flow").json()["sampler"]
    second_peek = client.post("/api/peek").json()
    third = client.get("/api/flow").json()["sampler"]

    assert first["chosen"] == second_peek["chosen"] == third["chosen"]
    for key in ("u", "rank", "lo", "hi"):
        assert first["draw"][key] == pytest.approx(second_peek["draw"][key], abs=1e-4)
        assert first["draw"][key] == pytest.approx(third["draw"][key], abs=1e-4)


# ------------------------------------------------------- layer-29 MLP ablation & B4 created.id
def test_layer29_mlp_off_drops_paris_then_restores(client):
    set_prompt(client, "The capital of France is")

    baseline = client.get("/api/flow").json()
    paris0 = find_token(baseline["top"], " Paris")
    assert paris0 is not None
    assert 0.44 <= paris0["p"] <= 0.50

    add_resp = client.post("/api/interventions", json={"type": "component", "component": "mlp", "layer": 29, "scale": 0})
    assert add_resp.status_code == 200
    payload = add_resp.json()
    # B4: returns {"state": ..., "created": iv}
    assert "created" in payload and "state" in payload
    iv_id = payload["created"]["id"]
    assert isinstance(iv_id, int)
    assert any(iv["id"] == iv_id for iv in payload["state"]["interventions"])

    ablated = client.get("/api/flow").json()
    paris1 = find_token(ablated["top"], " Paris")
    assert paris1 is not None
    assert 0.13 <= paris1["p"] <= 0.19

    del_resp = client.delete(f"/api/interventions/{iv_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["interventions"] == []

    restored = client.get("/api/flow").json()
    paris2 = find_token(restored["top"], " Paris")
    assert paris2 is not None
    assert 0.44 <= paris2["p"] <= 0.50
    assert paris2["p"] == pytest.approx(paris0["p"], abs=1e-6)


def test_post_interventions_returns_distinct_created_ids(client):
    """B4: multiple sequential POST /api/interventions return distinct created.id values."""
    set_prompt(client)
    r1 = client.post("/api/interventions", json={"type": "logit_bias", "token": 100, "bias": 2.0}).json()
    r2 = client.post("/api/interventions", json={"type": "logit_bias", "token": 200, "bias": -3.0}).json()
    assert r1["created"]["id"] != r2["created"]["id"]
    assert r1["created"]["token"] == 100
    assert r2["created"]["token"] == 200
    assert len(r2["state"]["interventions"]) == 2


# ------------------------------------------------------- S5: cold 200-token timing + cache seeding
def test_flow_cold_200_tokens_seeds_cache_and_fast(client):
    """S5: Cold /api/flow at ~200 tokens seeds the KV cache from the trace instead of
    doing a redundant prefill forward pass, keeping cold latency under 1.5s."""
    # Warm up PyTorch/BLAS kernels with a short prompt first
    set_prompt(client, "Warmup prompt")
    client.get("/api/flow")

    # Build a ~200-token prompt directly on the session with an empty cache and dirty trace
    long_text = " ".join(["The capital of France is Paris and the river Seine flows through it."] * 14)
    ids = server.tok.encode(long_text)[:200]
    assert len(ids) == 200
    with server.S.lock:
        server.S.compose["mode"] = "raw"
        server.S.compose["raw"] = server.tok.decode(ids)
        server.S.set_ids(ids)
        server.S.reset_cache()
        server.S.trace = None
        server.S.trace_dirty = True

    t0 = time.perf_counter()
    r = client.get("/api/flow")
    cold_ms = (time.perf_counter() - t0) * 1000
    assert r.status_code == 200
    body = r.json()
    assert len(body["tokens"]) == 200
    # KV cache must have been seeded directly from the trace (no separate full prefill)
    assert len(server.S.cache) == 200
    assert cold_ms < 1500.0, f"cold /api/flow at 200 tokens took {cold_ms:.0f} ms (target < 1500 ms)"

    # Subsequent peek must still match flow() closely
    peek_rec = client.post("/api/peek").json()
    assert body["sampler"]["chosen"] == peek_rec["chosen"]


# ------------------------------------------------------- N4: reject empty layer_order
def test_knobs_rejects_empty_layer_order(client):
    """N4: POST /api/knobs with layer_order=[] returns HTTP 400 and does not break /api/flow."""
    set_prompt(client)
    r = client.post("/api/knobs", json={"layer_order": []})
    assert r.status_code == 400
    assert "layer_order" in r.json().get("detail", "")

    # /api/flow continues working normally
    fr = client.get("/api/flow")
    assert fr.status_code == 200
    assert len(fr.json()["layers"]) == 31


# ------------------------------------------------------- S3: uid-targeted context ops
def test_context_uid_ops_survive_index_shifts(client):
    """S3: hide_uid, replace_uid, delete_uid, insert_uid target the intended token even after insertions."""
    set_prompt(client, "The capital of France is")
    toks0 = client.get("/api/state").json()["tokens"]
    france = next(t for t in toks0 if "France" in t["text"])
    france_uid = france["uid"]
    france_id = france["id"]
    of_uid = toks0[france["i"] - 1]["uid"]
    is_uid = toks0[france["i"] + 1]["uid"]

    # Insert a token at index 0 -> shifts all indices by +1, uids stay the same
    client.post("/api/context", json={"op": "insert", "at": 0, "ids": [toks0[0]["id"]]})

    # hide_uid still hides France (now at shifted index)
    st = client.post("/api/context", json={"op": "hide_uid", "uid": france_uid, "hidden": True}).json()
    found = next(t for t in st["tokens"] if t["uid"] == france_uid)
    assert found["hidden"] is True
    assert found["i"] == france["i"] + 1

    # delete_uid removes France
    st = client.post("/api/context", json={"op": "delete_uid", "uid": france_uid}).json()
    assert all(t["uid"] != france_uid for t in st["tokens"])

    # insert_uid restores France right after " of" / before " is"
    st = client.post(
        "/api/context",
        json={"op": "insert_uid", "after_uid": of_uid, "before_uid": is_uid, "ids": [france_id]},
    ).json()
    of_idx = next(t["i"] for t in st["tokens"] if t["uid"] == of_uid)
    assert st["tokens"][of_idx + 1]["id"] == france_id
    new_france_uid = st["tokens"][of_idx + 1]["uid"]

    # replace_uid replaces it with another token
    other_id = toks0[0]["id"]
    st = client.post("/api/context", json={"op": "replace_uid", "uid": new_france_uid, "id": other_id}).json()
    assert st["tokens"][of_idx + 1]["id"] == other_id
