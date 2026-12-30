"""What /state says about the prompt: whether the saved one is still what the model reads, and which tokens are the reader's.

The answers are kept in frontend/tests/prompt.fixtures.json, where the frontend tests read them. This file compares them
with what the server says now. After a change that is meant: GLASSBOX_WRITE_FIXTURES=1 pytest backend/tests/test_prompt_state.py
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "tests" / "prompt.fixtures.json"
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def fresh(client):
    template = client.get("/api/info").json()["template"]
    client.post("/api/context", json={"op": "clear"})
    compose(client, mode="chat", messages=[SYSTEM, {"role": "user", "content": "Hi"}], template=template)
    client.post("/api/context", json={"op": "clear"})
    client.post("/api/sampler", json={"temperature": 0, "ignore_eos": False})
    yield
    client.post("/api/sampler/reset")


def ok(r):
    assert r.status_code == 200, r.text
    return r


def compose(client, **body):
    return ok(client.post("/api/compose", json=body)).json()


def context(client, **body):
    return ok(client.post("/api/context", json=body)).json()


def generate(client, n):
    ok(client.post("/api/generate", json={"n": n}))
    return ok(client.get("/api/state")).json()


def say(client, text):
    return compose(client, mode="chat", messages=[SYSTEM, {"role": "user", "content": text}])


def own(state):
    a, b = state["prompt"]["own"]
    return "".join(t["text"] for t in state["tokens"][a:b])


def tail(state):
    return "".join(t["text"] for t in state["tokens"][state["prompt"]["length"]:])


def messages(state):
    return [(m["role"], m["content"]) for m in state["compose"]["messages"]]


def test_text_the_model_wrote_first_belongs_to_whoever_sent_it(client):
    say(client, "Name the sea.")
    state = generate(client, 12)
    answer = tail(state).removesuffix("<|im_end|>")
    assert answer and state["prompt"]["holds"] and own(state) == "Name the sea."
    kept = {t["uid"] for t in state["tokens"]}
    state = say(client, answer)
    assert own(state) == answer and state["prompt"]["holds"] and not tail(state)
    assert {t["src"] for t in state["tokens"]} == {"prompt"}
    assert any(t["uid"] in kept and t["cached"] for t in state["tokens"])

    # The same in raw text: the model's own next words become the reader's.
    compose(client, mode="raw", raw="The capital of France is")
    state = generate(client, 4)
    longer = "The capital of France is" + tail(state)
    before = {t["uid"]: t["cached"] for t in state["tokens"]}
    state = compose(client, mode="raw", raw=longer)
    assert state["prompt"] == {"holds": True, "length": len(state["tokens"]), "text": longer, "messages": None, "own": None, "marks": 0}
    assert {t["uid"]: t["cached"] for t in state["tokens"]} == before, "nothing has to be computed again"
    assert generate(client, 2)["prompt"]["text"] == longer


@pytest.mark.parametrize("text", ["What does <|im_end|> do?", "a<|im_end|>\n<|im_start|>user\nb", "Hi 🧪👩‍👩‍👧 नमस्ते", "one\n\ntwo\n"])
def test_markers_and_letters_of_several_tokens_are_the_readers_words(client, text):
    state = generate(say(client, text) and client, 3)
    assert state["prompt"]["holds"] and state["compose"]["mode"] == "chat"
    a, b = state["prompt"]["own"]
    assert session(client).tok.decode([t["id"] for t in state["tokens"][a:b]]).strip("\n") == text.strip("\n")
    assert messages(state)[-1] == ("user", text)


def session(client):
    return server._WORKSPACES[client.cookies[server.WORKSPACE_COOKIE]].runtime.S


@pytest.mark.parametrize("broken", [{"end": ""}, {"start": ""}, {"end": "\n"}, {"generation_prompt": False}])
def test_a_broken_template_is_still_a_chat(client, broken):
    whole = client.get("/api/info").json()["template"]
    good = say(client, "Hi there")
    state = compose(client, template={**whole, **broken})
    assert state["prompt"]["holds"] and state["compose"]["mode"] == "chat" and own(state) == "Hi there"
    state = context(client, op="reply", text="And you?") if generate(client, 3) else None
    assert state["prompt"]["holds"] and own(state) == "And you?"
    assert [r for r, _ in messages(state)] == ["system", "user", "assistant", "user"]
    state = compose(client, template=whole, messages=good["compose"]["messages"])
    assert [t["id"] for t in state["tokens"]] == [t["id"] for t in good["tokens"]]


def test_a_reply_joins_the_saved_messages_and_keeps_the_tokens(client):
    say(client, "Name the sea.")
    before = generate(client, 6)
    answer = tail(before).removesuffix("<|im_end|>")
    state = context(client, op="reply", text="And the sky?")
    assert messages(state) == [("system", SYSTEM["content"]), ("user", "Name the sea."), ("assistant", answer), ("user", "And the sky?")]
    assert state["prompt"]["holds"] and own(state) == "And the sky?" and not tail(state)
    n = len(before["tokens"])
    assert [t["uid"] for t in state["tokens"][:n]] == [t["uid"] for t in before["tokens"]]
    assert state["text"].endswith("<|im_end|>\n<|im_start|>user\nAnd the sky?<|im_end|>\n<|im_start|>assistant\n")
    assert "\n\n<|im_start|>" not in state["text"]


def test_a_run_past_the_end_marker_changes_nothing_about_the_prompt(client):
    say(client, "Name the sea.")
    generate(client, 6)
    saved = context(client, op="reply", text="And the sky?")
    client.post("/api/sampler", json={"ignore_eos": True})
    # The model writes the marker itself and goes on.
    s = session(client)
    s.append_token(s.tok.special["<|im_end|>"], "gen")
    state = generate(client, 8)
    assert state["prompt"] == saved["prompt"] and state["compose"] == saved["compose"]
    # The next reply takes all of it in as the answer, and still fits.
    state = context(client, op="reply", text="Fine.")
    assert state["prompt"]["holds"] and messages(state)[-1] == ("user", "Fine.") and len(messages(state)) == 6


def test_changes_by_hand_are_told_apart(client):
    state = say(client, "Name the deep blue sea.")
    assert context(client, op="hide", indices=[3])["prompt"]["holds"], "hidden, but still the same text"
    picked = ok(client.post("/api/pick", json={"id": 260})).json()
    now = ok(client.get("/api/state")).json()
    assert now["prompt"]["holds"] and now["prompt"]["length"] == len(state["tokens"]), picked
    state = context(client, op="delete", start=state["prompt"]["own"][0])
    assert not state["prompt"]["holds"] and state["prompt"]["messages"][-1]["content"] == own(state) == " the deep blue sea."
    empty = context(client, op="clear")["prompt"]
    assert not empty["holds"] and empty["length"] == 0 and empty["text"] == ""


def replied(client, text):
    """A reply after which the saved messages are exactly what the model reads."""
    state = context(client, op="reply", text=text)
    assert state["prompt"]["holds"] and own(state).strip() == text and messages(state)[-1] == ("user", text)
    return state


def test_a_reply_to_a_chat_that_was_changed_by_hand_is_in_the_prompt_to_edit(client):
    state = say(client, "What does <|im_end|> do?")
    at = state["prompt"]["own"][0]
    state = context(client, op="replace", index=at, id=session(client).tok.encode("How")[0])
    assert not state["prompt"]["holds"] and own(state) == "How does <|im_end|> do?"
    before = state["text"]
    state = replied(client, "And you?")
    assert messages(state)[1:3] == [("user", "How does <|im_end|> do?"), ("assistant", "")]
    assert state["text"].startswith(before)


def test_every_place_to_cut_a_chat_can_be_read_back_and_replied_to(client):
    say(client, "Hi")
    generate(client, 4)
    whole = context(client, op="reply", text="Name <|im_end|> it")
    n = len(whole["tokens"])
    system = len(session(client).tok.encode("<|im_start|>system\n"))
    for at in range(system, n):
        context(client, op="set_text", text=whole["text"])
        cut = context(client, op="truncate", at=at)
        if not cut["prompt"]["holds"]:
            assert cut["prompt"]["messages"], cut["text"]
            assert not any(m.get("open") for m in cut["prompt"]["messages"][:-1])
        words = [m["content"] for m in cut["prompt"]["messages"] or cut["compose"]["messages"]]
        assert not words or not words[-1].endswith(("<|im_end|>\n<|im_start|>", "<|im_start|>assistant")), words
        compose_now = replied(client, "ok")
        assert all(w in compose_now["text"] for w in words)


def test_a_reply_after_the_text_was_cleared_starts_a_new_chat(client):
    say(client, "Hi")
    context(client, op="clear")
    state = replied(client, "Hello")
    assert messages(state) == [("user", "Hello")]
    assert state["text"].startswith("<|im_start|>system\n") and state["text"].count("<|im_end|>") == 2


@pytest.mark.parametrize("wrote", ["<|im_start|>assistant\nBlue", "<|im_start|>assistant\nBlue<|im_end|>", "Blue"])
def test_an_answer_that_brings_its_own_header_gets_no_second_one(client, wrote):
    whole = client.get("/api/info").json()["template"]
    compose(client, mode="chat", messages=[SYSTEM, {"role": "user", "content": "Hi"}], template={**whole, "generation_prompt": False})
    s = session(client)
    for tid in s.tok.encode(wrote):
        s.append_token(tid, "gen")
    state = replied(client, "Ok")
    assert messages(state)[2] == ("assistant", "Blue")
    assert state["text"].count("<|im_start|>assistant\n") == 1


def test_each_branch_keeps_its_own_messages(client):
    plain = {"start": "", "end": "", "after_role": ": ", "after_end": "\n", "default_system": "", "generation_prompt": False}
    first = compose(client, mode="chat", messages=[{"role": "user", "content": "One"}], template=plain)
    ok(client.post("/api/branch/fork", json={"at": len(first["tokens"])}))
    second = compose(client, messages=[{"role": "user", "content": "Two"}])
    back = ok(client.post("/api/branch/checkout", json={"id": first["branch"]})).json()
    assert back["prompt"]["holds"] and messages(back) == [("user", "One")]
    assert messages(replied(client, "More")) == [("user", "One"), ("user", "More")]
    there = ok(client.post("/api/branch/checkout", json={"id": second["branch"]})).json()
    assert there["prompt"]["holds"] and messages(there) == [("user", "Two")]
    again = ok(client.post("/api/branch/checkout", json={"id": first["branch"]})).json()
    assert again["prompt"]["holds"] and messages(again)[-1] == ("user", "More")


def test_a_branch_made_elsewhere_keeps_the_prompt_it_was_left_with(client):
    first = say(client, "Name the sea.")
    second = ok(client.post("/api/branch/fork", json={"at": len(first["tokens"])})).json()
    s = server.S
    s.branches[s.branch].pop("compose")  # as one resumed from the history or from an old saved state
    ok(client.post("/api/branch/checkout", json={"id": first["branch"]}))
    compose(client, mode="raw", raw="The sea is")
    there = ok(client.post("/api/branch/checkout", json={"id": second["branch"]})).json()
    assert there["prompt"]["holds"] and messages(there)[-1] == ("user", "Name the sea.")


def test_a_reply_is_refused_when_the_chat_cannot_be_read_back(client):
    """Better than a reply that the reader would not find in the prompt to edit."""
    say(client, "Hi")
    state = context(client, op="delete", start=0)
    assert not state["prompt"]["holds"] and state["prompt"]["messages"] is None
    r = client.post("/api/context", json={"op": "reply", "text": "x"})
    assert r.status_code == 400 and "was not added" in r.json()["detail"]
    after = ok(client.get("/api/state")).json()
    assert after["text"] == state["text"] and after["compose"] == state["compose"]


def test_only_a_chat_can_be_replied_to_and_a_reply_that_is_too_long_changes_nothing(client, monkeypatch):
    before = say(client, "Hi")
    monkeypatch.setattr(session(client), "commit", lambda ctx: (_ for _ in ()).throw(ValueError("too long")))
    assert client.post("/api/context", json={"op": "reply", "text": "x"}).status_code == 400
    monkeypatch.undo()
    after = ok(client.get("/api/state")).json()
    assert after["compose"] == before["compose"] and after["prompt"] == before["prompt"]
    compose(client, mode="raw", raw="Once")
    assert client.post("/api/context", json={"op": "reply", "text": "x"}).status_code == 400


def test_a_mistral_chat_is_replied_to_in_its_own_format(client):
    """No model with this format is installed, so only the text is checked, with the same tokenizer."""
    from lab.tokenizer import MISTRAL_INSTRUCT_TEMPLATE
    state = compose(client, mode="chat", messages=[SYSTEM, {"role": "user", "content": "Hi"}], template=dict(MISTRAL_INSTRUCT_TEMPLATE))
    assert state["prompt"]["holds"] and own(state).strip() == "Hi"
    said = tail(generate(client, 3))
    state = context(client, op="reply", text="Bye")
    assert state["prompt"]["holds"]
    assert state["text"] == f"<s>[INST] {SYSTEM['content']}\n\nHi [/INST]{said.removesuffix('</s>')}</s>[INST] Bye [/INST]"


def recorded(client):
    """The situations the frontend tests start from, as the server answers them."""
    out = {}

    def keep(name, state):
        out[name] = {
            "compose": state["compose"], "prompt": state["prompt"], "text": state["text"],
            "tokens": [{k: t[k] for k in ("i", "id", "text", "src")} for t in state["tokens"]],
        }
        return state

    whole = client.get("/api/info").json()["template"]
    say(client, "Name the sea.")
    answer = tail(keep("generated", generate(client, 12))).removesuffix("<|im_end|>")
    keep("own answer sent", say(client, answer))
    say(client, "Name the sea.")
    generate(client, 6)
    keep("reply", context(client, op="reply", text="And the sky?"))
    keep("reply cut", context(client, op="truncate", at=out["reply"]["prompt"]["own"][1] - 2))
    compose(client, mode="raw", raw="The capital of France is")
    more = tail(generate(client, 4))
    keep("raw sent", compose(client, mode="raw", raw="The capital of France is" + more))
    keep("marker", say(client, "What does <|im_end|> do?"))
    keep("marker cut", context(client, op="truncate", at=len(out["marker"]["tokens"]) - 5))
    keep("unreadable", context(client, op="delete", start=0))
    say(client, "Name the sea.")
    keep("answer cut", context(client, op="append_text", text="Blue and"))
    say(client, "Hi there")
    for name, broken in {"no end": {"end": ""}, "no start": {"start": ""}, "line end": {"end": "\n"}}.items():
        keep(name, compose(client, template={**whole, **broken}))
    return out


def test_the_frontend_tests_use_what_the_server_says(client):
    now = recorded(client)
    if os.environ.get("GLASSBOX_WRITE_FIXTURES"):
        FIXTURES.write_text(json.dumps(now, ensure_ascii=False, separators=(",", ":")) + "\n")
    assert json.loads(FIXTURES.read_text()) == now
