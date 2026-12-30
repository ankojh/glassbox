"""Ticket 11: teaching one sentence on Training: the guess before and after, the loss after the last step, and undo."""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

PROMPT = "Q: What is the name of the lab's mascot?\nA:"
TEXT = PROMPT + " The lab's mascot is a purple axolotl named Ziggy."
BODY = {"text": TEXT, "prompt": PROMPT, "steps": 4, "lr": 3e-4, "scope": "mlp", "optimizer": "adam", "guess": True}


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clean_session(client):
    def clean():
        client.post("/api/weights/edit", json={"op": "reset_all"})
        client.post("/api/compose", json={"mode": "raw", "raw": "The capital of France is"})
    clean()
    yield
    clean()


def weights(client):
    """The weights this client's own tab uses. Tests that ran earlier may have made another tab the default one."""
    tab = server._WORKSPACES[client.cookies[server.WORKSPACE_COOKIE]]
    return {n: w.clone() for n, w in tab.runtime.model.W.items()}


def test_the_guess_and_the_loss_belong_to_the_model_before_and_after(client):
    r = client.post("/api/train", json=BODY).json()
    assert len(r["losses"]) == 4 and r["losses"][-1] < r["losses"][0]
    # The loss after the last step is the one the model has now, on the answer only.
    n = len(server.current_runtime().tok.encode(PROMPT))
    now = client.post("/api/loss", json={"text": TEXT}).json()["losses"][n - 1:]
    assert r["loss_after"] == pytest.approx(sum(now) / len(now), rel=1e-4)
    assert r["loss_after"] < r["losses"][-1]
    # Asked the taught question, it now says the taught answer, and it did not before.
    assert r["guess"]["after"]["text"].startswith(" The lab's mascot is a purple axolotl named")
    assert r["guess"]["before"]["text"] != r["guess"]["after"]["text"]


def test_the_guess_is_what_the_model_writes_when_asked(client):
    r = client.post("/api/train", json=BODY).json()
    client.post("/api/compose", json={"mode": "raw", "raw": PROMPT})
    top = client.get("/api/peek").json()["stages"][0]["top"][0]
    assert r["guess"]["after"]["text"].startswith(top["text"])


def test_the_text_of_the_reader_and_old_callers_are_left_alone(client):
    before = client.get("/api/state").json()
    r = client.post("/api/train", json={**BODY, "guess": False, "steps": 1}).json()
    assert r["guess"] is None
    after = client.get("/api/state").json()
    assert after["text"] == before["text"] and [t["id"] for t in after["tokens"]] == [t["id"] for t in before["tokens"]]


def test_reset_after_training_gives_back_the_exact_weights(client):
    old = weights(client)
    r = client.post("/api/train", json=BODY)
    assert r.status_code == 200, r.text
    assert any(not torch.equal(old[n], w) for n, w in weights(client).items()), r.text[:400]
    state = client.post("/api/weights/edit", json={"op": "reset_all"}).json()["state"]
    assert state["modified_weights"] == []
    new = weights(client)
    assert all(torch.equal(old[n], new[n]) for n in old)


def test_training_that_breaks_the_model_still_answers(client):
    res = client.post("/api/train", json={**BODY, "optimizer": "sgd", "lr": 1e30, "steps": 3})
    assert res.status_code == 200, res.text
    r = json.loads(res.text)
    assert r["loss_after"] is None and r["guess"]["after"] is None and r["guess"]["before"]
    assert all(v is None or math.isfinite(v) for v in r["losses"] + r["after"])
