"""Tests for GET /api/flow, run in-process against the FastAPI app with TestClient.

These do NOT touch the already-running server on port 8800 - they load their own
Model/Session/Analysis instances by importing backend/server.py directly.
"""
import math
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
    assert set(emb.keys()) == {"strips", "norms", "placed"}
    assert emb["placed"] is None  # only models with a learned place table have one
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


# ------------------------------------------------- intervention validation (T11.1)
@pytest.mark.parametrize("bad_body", [
    {"items": [{"type": "head"}]},
    {"type": "not_a_real_type"},
    {"type": None},
    {"type": "logit_bias", "bias": 2.0},
    {"type": "component", "component": "bogus", "layer": 0, "scale": 0},
    {"type": "head", "layer": "bad_layer", "heads": [0], "mode": "zero"},
    {"type": "head", "layer": 0, "heads": [0], "mode": "bogus"},
    {"type": "noise", "hook": "embed", "layer": "all", "std": "loud"},
    {"type": "steer", "layer": 0, "coef": 1.0, "positions": "bogus"},
])
def test_post_interventions_rejects_malformed_body_without_side_effects(client, bad_body):
    set_prompt(client)
    before = client.get("/api/state").json()
    r = client.post("/api/interventions", json=bad_body)
    assert r.status_code == 400
    detail = r.json().get("detail", "")
    assert isinstance(detail, str) and len(detail) > 10
    after = client.get("/api/state").json()
    assert after["interventions"] == before["interventions"]
    assert after["revision"] == before["revision"]
    flow_resp = client.get("/api/flow")
    assert flow_resp.status_code == 200


def test_update_intervention_rejects_bad_patch_without_side_effects(client):
    set_prompt(client)
    created = client.post(
        "/api/interventions",
        json={"type": "steer", "vector": "v", "layer": 1, "coef": 2.0, "hook": "resid_pre", "positions": "all"},
    )
    assert created.status_code == 200
    iv_id = created.json()["created"]["id"]

    # Valid partial updates still work
    r_ok = client.post(f"/api/interventions/{iv_id}", json={"coef": -4})
    assert r_ok.status_code == 200
    assert r_ok.json()["interventions"][0]["coef"] == -4

    r_ok2 = client.post(f"/api/interventions/{iv_id}", json={"enabled": False})
    assert r_ok2.status_code == 200
    assert r_ok2.json()["interventions"][0]["enabled"] is False

    before = client.get("/api/state").json()
    for bad_patch in [
        {},
        {"items": []},
        {"type": "bogus"},
        {"type": None},
        {"enabled": "yes"},
        {"coef": "bad"},
        {"id": iv_id + 1},
    ]:
        r = client.post(f"/api/interventions/{iv_id}", json=bad_patch)
        assert r.status_code == 400, f"expected 400 for {bad_patch!r}, got {r.status_code}"
        detail = r.json().get("detail", "")
        assert isinstance(detail, str) and len(detail) > 10
        after = client.get("/api/state").json()
        assert after["interventions"] == before["interventions"]
        assert after["revision"] == before["revision"]

    # An intervention that was just removed: nothing to change, and no error for the reader
    r_missing = client.post(f"/api/interventions/{iv_id + 999}", json={"enabled": True})
    assert r_missing.status_code == 200
    after = client.get("/api/state").json()
    assert after["interventions"] == before["interventions"]
    assert after["revision"] == before["revision"]

    assert client.get("/api/flow").status_code == 200


def test_post_interventions_accepts_all_ui_and_lesson_shapes(client):
    set_prompt(client)
    valid_shapes = [
        {"type": "head", "layer": 0, "heads": [0], "mode": "zero"},
        {"type": "head", "layer": 1, "heads": [0, 1], "mode": "scale", "factor": 0.5},
        {"type": "component", "component": "attn", "layer": 1, "scale": 0},
        {"type": "steer", "vector": "happy", "layer": 2, "coef": 4, "hook": "resid_pre", "positions": "all"},
        {"type": "noise", "hook": "embed", "layer": "all", "std": 0.1, "seed": 1},
        {"type": "embed_mix", "token": 10, "alpha": 0.5, "positions": [0]},
        {"type": "logit_bias", "token": 10, "bias": 5, "ban": False, "label": "tok"},
        {"type": "attn_temp", "layer": 0, "temp": 2.0},
        {"type": "attn_block", "layer": 0, "keys": [0]},
        {"type": "attn_force", "layer": 0, "heads": [0], "key": 0},
        {"type": "neuron", "layer": 0, "neurons": [0], "mode": "set", "value": 0},
        {"type": "branch", "branch": "mlp", "slot": 0, "scale": 0.5, "factor": 0.5, "bypass": False, "layer": "all", "positions": "all"},
    ]
    for body in valid_shapes:
        r = client.post("/api/interventions", json=body)
        assert r.status_code == 200, f"valid shape rejected: {body!r} -> {r.text}"
    assert client.get("/api/flow").status_code == 200


def test_bare_interventions_never_break_flow(client):
    """Only a type, no details: either refused, or Flow still answers."""
    for t in server.S._INTERVENTION_KEYS:
        set_prompt(client)
        client.post("/api/interventions_clear")
        r = client.post("/api/interventions", json={"type": t})
        assert r.status_code in (200, 400), (t, r.text)
        assert client.get("/api/flow").status_code == 200, t
    client.post("/api/interventions_clear")


# ------------------------------------------------- mlp_formula through /api/knobs (T11.2)
def test_mlp_formula_set_as_a_setting_changes_the_run_and_the_details(client):
    set_prompt(client)
    first = client.get("/api/flow").json()["top"][:5]
    assert client.get("/api/flow/mlp", params={"slot": 3}).json()["kind"] == "gated"
    try:
        rev = client.get("/api/state").json()["revision"]
        for bad in ("half", 3, ["plain"]):
            assert client.post("/api/knobs", json={"mlp_formula": bad}).status_code == 400
        assert client.get("/api/state").json()["revision"] == rev
        assert client.post("/api/knobs", json={"mlp_formula": "plain"}).status_code == 200
        assert client.get("/api/flow").json()["top"][:5] != first
        assert client.get("/api/flow/mlp", params={"slot": 3}).json()["kind"] == "plain"
        assert client.post("/api/knobs", json={"mlp_formula": "auto"}).status_code == 200
        assert client.get("/api/flow").json()["top"][:5] == first
        client.post("/api/knobs", json={"mlp_formula": "plain"})
        assert client.post("/api/knobs/reset").status_code == 200
        assert client.get("/api/flow").json()["top"][:5] == first
    finally:
        client.post("/api/knobs/reset")


# ------------------------------------------------- one run is stored once (T11.3, T11.5)
def test_trace_frees_each_layer_as_it_is_stored(client, monkeypatch):
    """The attention tables take gigabytes for a long text: never hold them all twice."""
    import torch

    set_prompt(client, "The capital of France is Paris and the river Seine flows through it.")
    from lab.session import Session

    held = {}
    real = Session.make_hook

    def spy(self, *a, capture=None, **k):
        if capture is not None:
            held["cap"] = capture
        return real(self, *a, capture=capture, **k)

    monkeypatch.setattr(Session, "make_hook", spy)
    with server.S.lock:
        server.S.trace, server.S.trace_dirty = None, True
        tr = server.S.ensure_trace()
    assert tr.pattern.shape[0] == len(tr.order)
    assert all(not rows for name, rows in held["cap"].items() if name != "embed")

    # The word scores are worked out a few rows at a time; the numbers are those of one big table.
    with torch.no_grad():
        ids = torch.tensor([tr.ids])
        lf = server.model.forward(ids, torch.tensor(tr.pos), logits="all").logits[0]
        logp = torch.log_softmax(lf, -1)
    assert tr.top_ids == torch.topk(logp, 5, -1).indices.tolist()
    entropy = -(logp.exp() * logp).sum(-1) / torch.log(torch.tensor(2.0))
    assert torch.allclose(torch.tensor(tr.entropy), entropy, atol=1e-4)
    said = logp[:-1].gather(1, ids[0, 1:, None])
    assert tr.ranks == [None] + (logp[:-1] > said).sum(-1).tolist()
    assert torch.allclose(torch.tensor(tr.surprisal[1:]), -said[:, 0] / torch.log(torch.tensor(2.0)), atol=1e-4)


def test_sampler_sorts_again_only_when_the_scores_changed():
    import torch
    from lab.sampler import Sampler, SamplerContinuation

    calls = []

    class Counting(Sampler):
        def _distribution(self, logits, *a, **k):
            calls.append(logits.clone())
            return super()._distribution(logits, *a, **k)

    logits = torch.randn(server.model.V, generator=torch.Generator().manual_seed(3))
    s = Counting(server.tok)
    s.cfg.update(mode="sample", temperature=0.7, top_k=40, top_p=0.9)
    cont = SamplerContinuation(s, logits, [1, 2, 3], {})
    while not cont.done:
        cont.step_stage()
    assert len(calls) <= 5  # the start, temperature, top-k, top-p
    assert all(not torch.equal(a, b) for a, b in zip(calls, calls[1:]))
    # Every recorded stage still shows the list that belongs to its own scores.
    plain = Sampler(server.tok)
    for st in cont.stages:
        assert st["top"] and abs(st["mass"] - 1) < 1e-3
    assert cont.stages[-1]["top"] == plain._distribution(cont.l)[0]["top"]
    # Lists are copies: changing one stage leaves the others alone.
    cont.trace[0]["after"]["top"].clear()
    assert cont.stages[0]["top"]


def test_peek_curve_gives_the_exact_chance_at_any_temperature(client):
    set_prompt(client)
    client.post("/api/sampler/reset")
    client.post("/api/sampler", json={"temperature": 1.5})
    rec = client.get("/api/peek").json()
    curve, raw = rec["temperature_curve"], rec["stages"][0]["top"][:5]
    assert len(curve["free"]) == 61 and curve["step"] == 0.05
    tempered = {r["id"]: r["p"] for s in rec["stages"] if s["stage"] == "temperature" for r in s["top"]}
    for r in raw:
        assert math.exp(r["logit"] - curve["free"][20]) == pytest.approx(r["p"], abs=1e-5)
        assert math.exp((r["logit"] - curve["free"][30]) / 1.5) == pytest.approx(tempered[r["id"]], abs=1e-4)
