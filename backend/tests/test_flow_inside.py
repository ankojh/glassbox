"""Tests for the Flow page's detail routes: /api/flow/inside and /api/flow/token.

The numbers shown to learners are compared with an independent run of the same
arithmetic on the model weights, not with the route's own intermediate values.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    client.post("/api/interventions_clear")
    client.post("/api/knobs/reset")
    client.post("/api/sampler/reset")
    client.post("/api/context", json={"op": "clear"})
    yield
    client.post("/api/interventions_clear")
    client.post("/api/knobs/reset")


def prompt(client, text="The capital of France is"):
    assert client.post("/api/compose", json={"mode": "raw", "raw": text}).status_code == 200


def session(client):
    """The live session behind this client. Each client owns a private workspace,
    and server.S is only the first client's."""
    return server._WORKSPACES[client.cookies[server.WORKSPACE_COOKIE]].runtime.S


def get(client, path, **params):
    r = client.get(path, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_empty_context(client):
    assert get(client, "/api/flow/inside") == {"empty": True}
    assert get(client, "/api/flow/token", i=0) == {"empty": True}


@pytest.mark.parametrize("slot", [0, 14, 29])
def test_layer_numbers_match_the_model(client, slot):
    prompt(client)
    d = get(client, "/api/flow/inside", slot=slot)
    s = session(client)
    m, tr = s.m, s.ensure_trace()
    T = len(tr.ids)
    h, rep = d["head"], m.H // m.Hkv

    # Redo the layer from its input using the raw weights only.
    def lw(part):
        return m.W[f"model.layers.{slot}.{part}.weight"]

    def norm(x, w):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w

    x = norm(tr.resid_pre[slot], lw("input_layernorm"))
    cos, sin = m.rope(torch.arange(T))
    q = m.apply_rope((x @ lw("self_attn.q_proj").T).view(1, T, m.H, m.dh), cos, sin)[0]
    k = m.apply_rope((x @ lw("self_attn.k_proj").T).view(1, T, m.Hkv, m.dh), cos, sin)[0]
    v = (x @ lw("self_attn.v_proj").T).view(T, m.Hkv, m.dh)
    score = k[:, h // rep] @ q[-1, h] / math.sqrt(m.dh)
    weight = torch.softmax(score, -1)
    keys = d["query"]["keys"]
    assert torch.allclose(torch.tensor([r["score"] for r in keys]), score, atol=2e-3)
    assert torch.allclose(torch.tensor([r["w"] for r in keys]), weight, atol=1e-3)
    assert torch.allclose(torch.tensor(d["query"]["mixed"]), weight @ v[:, h // rep], atol=2e-3)

    x2 = norm(tr.resid_mid[slot, -1], lw("post_attention_layernorm"))
    for n in d["mlp"]["neurons"]:
        g, u = float(lw("mlp.gate_proj")[n["n"]] @ x2), float(lw("mlp.up_proj")[n["n"]] @ x2)
        assert n["gate"] == pytest.approx(g, abs=1e-2)
        assert n["act"] == pytest.approx(g / (1 + math.exp(-g)) * u, rel=1e-2, abs=1e-2)

    assert d["norm1"]["after"] == pytest.approx(float(x[-1].norm()), rel=1e-4)
    assert d["checks"] == {"attention": True, "mix": True, "heads_sum": True}
    assert d["mlp"]["matches"] is True
    for a, b, c, e, f in d["stream"]["sample"]:
        assert a + b == pytest.approx(c, abs=1e-3) and c + e == pytest.approx(f, abs=1e-3)


def test_rotation_keeps_length_and_matches_position(client):
    prompt(client)
    d = get(client, "/api/flow/inside", slot=0)
    assert d["rope"]["enabled"] and d["rope"]["position"] == 4
    for p in d["rope"]["pairs"]:
        (x, y), (x2, y2), a = p["before"], p["after"], p["angle"]
        assert math.hypot(x, y) == pytest.approx(math.hypot(x2, y2), abs=1e-4)
        assert x * math.cos(a) - y * math.sin(a) == pytest.approx(x2, abs=1e-4)
        assert a == pytest.approx(4 * p["per_token"], rel=1e-5)


def test_hidden_token_is_masked_out(client):
    prompt(client)
    client.post("/api/context", json={"op": "hide", "indices": [1], "hidden": True})
    d = get(client, "/api/flow/inside", slot=3)
    row = d["query"]["keys"][1]
    assert row["allowed"] is False and row["w"] == 0
    assert d["checks"]["attention"] is True


def test_switched_off_attention_adds_nothing(client):
    prompt(client)
    client.post("/api/interventions", json={"type": "component", "component": "attn", "layer": 2, "scale": 0})
    d = get(client, "/api/flow/inside", slot=2)
    assert d["stream"]["attn"]["norm"] == pytest.approx(0, abs=1e-5)
    assert d["checks"]["heads_sum"] is False  # the heads wrote something, but it was not added


def test_slots_follow_a_changed_layer_order(client):
    prompt(client)
    client.post("/api/knobs", json={"layer_order": [0, 2, 3]})
    d = get(client, "/api/flow/inside", slot=1)
    assert (d["layer"], d["n_slots"]) == (2, 3)


@pytest.mark.parametrize("params", [{"slot": 30}, {"slot": -1}, {"slot": 0, "head": 9}])
def test_out_of_range_is_a_client_error(client, params):
    prompt(client)
    assert 400 <= client.get("/api/flow/inside", params=params).status_code < 500


def test_token_details(client):
    prompt(client)
    d = get(client, "/api/flow/token", i=3)
    assert d["text"] == " France" and bytes(d["bytes"]).decode() == " France"
    E = session(client).m.E
    best = d["neighbors"][0]
    assert best["id"] != d["id"]
    assert best["sim"] == pytest.approx(float(torch.cosine_similarity(E[d["id"]], E[best["id"]], dim=0)), abs=1e-4)
    assert [n["sim"] for n in d["neighbors"]] == sorted((n["sim"] for n in d["neighbors"]), reverse=True)
    assert 400 <= client.get("/api/flow/token", params={"i": 99}).status_code < 500


def test_flow_reports_end_of_turn_and_confidence(client):
    client.post("/api/compose", json={"mode": "chat", "messages": [{"role": "user", "content": "Hi"}]})
    f = get(client, "/api/flow")
    assert f["compose"]["rendered"].endswith("<|im_start|>assistant\n")  # left open for the model to fill
    assert f["end"]["text"] == "<|im_end|>" and 0 <= f["end"]["p"] <= 1
    assert f["layers"][-1]["final_p"] == pytest.approx(f["top"][0]["p"], abs=1e-4)
    assert all(0 <= x["final_p"] <= 1 for x in f["layers"])


def test_reading_details_changes_nothing(client):
    prompt(client)
    before = client.get("/api/state").json()["revision"]
    for path in ("/api/flow/inside", "/api/flow/token?i=0"):
        client.get(path)
    assert client.get("/api/state").json()["revision"] == before


def test_looks_summarises_every_layer(client):
    """The glass view's per-layer glance agrees with opening that layer and trying every head."""
    import base64
    import struct

    prompt(client, "Write one short sentence about the ocean.")
    f = get(client, "/api/flow")
    looks, T, L = f["looks"], len(f["tokens"]), len(f["layers"]) - 1
    assert looks["w"]["shape"] == [L, T] and len(looks["head"]) == len(looks["busy"]) == L
    flat = struct.unpack(f"<{L * T}f", base64.b64decode(looks["w"]["b64"]))
    for slot in (0, 13, L - 1):
        views = [get(client, "/api/flow/inside", slot=slot, head=h) for h in range(looks["heads"])]
        for i in range(T):
            shares = [v["query"]["keys"][i]["w"] for v in views]
            assert flat[slot * T + i] == pytest.approx(max(shares), abs=1e-5)
            assert shares[looks["head"][slot][i]] == pytest.approx(max(shares), abs=1e-5)
        assert looks["busy"][slot] == views[0]["mlp"]["busy"] and looks["width"] == views[0]["mlp"]["width"]
