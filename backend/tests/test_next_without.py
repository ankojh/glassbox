"""Ticket 12: which token mattered on Experiments, measured by hiding one token at a time."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    def clean():
        client.post("/api/interventions_clear")
        client.post("/api/knobs/reset")
        client.post("/api/compose", json={"mode": "raw", "raw": "The capital of France is"})
    clean()
    yield
    clean()


def without(client, first, last):
    r = client.get("/api/next/without", params={"first": first, "last": last})
    assert r.status_code == 200, r.text
    return r.json()


def test_each_row_equals_really_hiding_that_token(client):
    state = client.get("/api/state").json()
    n = len(state["tokens"])
    out = without(client, 0, n)
    assert [r["i"] for r in out["rows"]] == list(range(n - 1)) and out["skipped"] == 0  # the last one is never hidden
    assert client.get("/api/state").json()["revision"] == state["revision"]  # asking changes nothing
    for row in (out["rows"][0], out["rows"][3]):
        client.post("/api/context", json={"op": "hide", "indices": [row["i"]], "hidden": True})
        now = client.get("/api/next/effect", params={"of": "knobs"}).json()["now"]
        assert row["guess"]["id"] == now["top"]["id"]
        assert row["guess"]["p"] == pytest.approx(now["top"]["p"], abs=1e-4)
        client.post("/api/context", json={"op": "hide", "indices": [row["i"]], "hidden": False})


def test_chances_match_the_guess_and_the_occlusion_scores(client):
    import math
    n = len(client.get("/api/state").json()["tokens"])
    out = without(client, 0, n)
    old = client.post("/api/attribution", json={"method": "occlusion"}).json()
    assert out["guess"]["id"] == old["target"]["id"]
    for row in out["rows"]:
        assert math.log(out["guess"]["p"]) - math.log(row["p"]) == pytest.approx(old["scores"][row["i"]], abs=1e-3)
        mine = {c["id"]: c for c in row["chances"]}
        assert mine[out["guess"]["id"]]["now"] == pytest.approx(row["p"])
        assert mine[out["guess"]["id"]]["before"] == pytest.approx(out["guess"]["p"])


def test_long_texts_try_only_the_last_tokens_and_say_so(client):
    client.post("/api/compose", json={"mode": "raw", "raw": "one two three four five six seven eight nine ten " * 8})
    n = len(client.get("/api/state").json()["tokens"])
    out = without(client, 0, n)
    assert len(out["rows"]) == min(48, 6000 // n) and out["skipped"] == n - 1 - len(out["rows"])
    assert out["rows"][-1]["i"] == n - 2


def test_a_range_outside_the_text_is_refused(client):
    assert client.get("/api/next/without", params={"first": 0, "last": 999}).status_code == 400
