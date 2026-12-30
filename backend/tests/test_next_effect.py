"""Ticket 10: the chances before and after on Surgery and Weights, and a model that was broken on purpose."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

TABLE = "model.layers.0.self_attn.q_proj.weight"


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    def clean():
        client.post("/api/interventions_clear")
        client.post("/api/knobs/reset")
        client.post("/api/weights/edit", json={"op": "reset_all"})
        client.post("/api/compose", json={"mode": "raw", "raw": "The capital of France is"})
    clean()
    yield
    clean()


def effect(client, of):
    r = client.get("/api/next/effect", params={"of": of})
    assert r.status_code == 200, r.text
    return r.json()


def chances(client):
    top = client.get("/api/peek").json()["stages"][0]["top"]
    return {t["id"]: t["p"] for t in top}


def test_unchanged_model_has_one_answer_that_matches_the_preview(client):
    for of in ("knobs", "weights"):
        out = effect(client, of)
        assert out["changed"] is False and out["before"] == out["now"]
        peek = chances(client)
        for tok, p in zip(out["tokens"], out["now"]["rows"]):
            assert p == pytest.approx(peek[tok["id"]], abs=1e-4)


@pytest.mark.parametrize("of,url,body", [
    ("knobs", "/api/knobs", {"use_rope": False}),
    ("weights", "/api/weights/edit", {"op": "noise", "names": [TABLE], "std": 1.0, "seed": 1}),
])
def test_before_is_the_old_answer_and_now_is_the_new_one(client, of, url, body):
    old = chances(client)
    assert client.post(url, json=body).status_code == 200
    new = chances(client)
    state = client.get("/api/state").json()
    out = effect(client, of)
    assert out["changed"] is True
    other = effect(client, "weights" if of == "knobs" else "knobs")
    assert other["changed"] is False and other["now"]["top"] == out["now"]["top"]
    seen = 0
    for i, tok in enumerate(out["tokens"]):
        for side, want in (("before", old), ("now", new)):
            if tok["id"] in want:
                seen += 1
                assert out[side]["rows"][i] == pytest.approx(want[tok["id"]], abs=1e-4)
    assert seen >= 10
    # Asking changes nothing: same revision, switches, cache and weights.
    assert client.get("/api/state").json() == state


def test_norms_off_overflows_and_is_still_answered(client):
    r = client.post("/api/knobs", json={"layer_norms": False})
    assert r.status_code == 200, r.text
    assert r.json()["knobs"]["layer_norms"] is False
    out = effect(client, "knobs")
    assert out["changed"] and out["before"]["top"]["text"] and out["now"] is None
    assert client.post("/api/knobs/reset").json()["knobs"]["layer_norms"] is True
    assert effect(client, "knobs")["changed"] is False


@pytest.mark.parametrize("method,path,body", [
    ("get", "/api/peek", None), ("get", "/api/flow", None), ("get", "/api/lens", None), ("get", "/api/pca", None),
    ("get", "/api/dla?pos=4", None), ("post", "/api/compare", {"n": 2}), ("post", "/api/sampling/inspect", {}),
])
def test_numbers_that_overflowed_are_explained_and_not_a_server_error(client, method, path, body):
    client.post("/api/knobs", json={"layer_norms": False})
    r = client.request(method, path, json=body)
    assert r.status_code == 422, r.text
    assert "grew too large" in r.json()["detail"]
    client.post("/api/knobs/reset")
    assert client.request(method, path, json=body).status_code == 200


def test_bad_requests_are_refused(client):
    assert client.get("/api/next/effect", params={"of": "sampler"}).status_code == 400
    client.post("/api/context", json={"op": "clear"})
    assert client.get("/api/next/effect", params={"of": "knobs"}).status_code == 400
