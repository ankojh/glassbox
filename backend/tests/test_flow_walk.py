"""The two routes behind the step-by-step path: /api/flow/walk and /api/flow/space.

Shown numbers are compared with a separate calculation from the captured lists and the raw tables.
"""
import math

import pytest
import torch
from test_flow_inside import clean_session, client, get, prompt, session  # noqa: F401
from test_flow_t07 import gpt2  # noqa: F401

PAIRS = [(0, 0), (13, 6), (29, 2)]


@pytest.mark.parametrize("slot,head", PAIRS)
def test_walk_agrees_with_the_layer_it_describes(client, slot, head):  # noqa: F811
    prompt(client)
    d = get(client, "/api/flow/walk", slot=slot, head=head)
    inside = get(client, "/api/flow/inside", slot=slot, head=head)
    s = session(client)
    m, tr = s.m, s.ensure_trace()
    T = len(tr.ids)

    pre = tr.resid_pre[slot]
    x = pre / torch.sqrt(pre.pow(2).mean(-1, keepdim=True) + 1e-5) * m.W[f"model.layers.{slot}.input_layernorm.weight"]
    assert torch.allclose(torch.tensor(d["levels"]["before"]), pre.norm(dim=-1), rtol=1e-4)
    assert torch.allclose(torch.tensor(d["levels"]["after"]), x.norm(dim=-1), rtol=1e-4)
    assert d["levels"]["after"][-1] == pytest.approx(inside["norm1"]["after"], rel=1e-4)
    alike = torch.cosine_similarity(x, x[-1:], dim=-1)
    assert torch.allclose(torch.tensor(d["alike"]), alike, atol=1e-4)
    assert d["alike"][-1] == pytest.approx(1, abs=1e-5)

    # The query before its turn is the plain product of list and table.
    q0 = (x[-1] @ m.W[f"model.layers.{slot}.self_attn.q_proj.weight"].T).view(m.H, m.dh)[head]
    assert torch.allclose(torch.tensor(d["query"]), q0, atol=3e-3)
    made = d["made"]
    assert made["matches"] and made["n"] == int(q0.abs().argmax())
    assert sum(p["product"] for p in made["parts"]) + made["rest"] + made["bias"] == pytest.approx(made["total"], abs=1e-4)
    assert all(p["x"] * p["w"] == pytest.approx(p["product"], abs=1e-4) for p in made["parts"])
    assert len(made["parts"]) + made["rest_n"] == m.d

    # Height along the query times the query's size is the dot product.
    keys = inside["query"]["keys"]
    assert len(d["reach"]["keys"]) == T
    for p, k in zip(d["reach"]["keys"], keys):
        assert p[0] * d["reach"]["size"] == pytest.approx(k["dot"], abs=2e-2)

    # Tip to tail, the arrows end exactly at the result.
    end = torch.tensor(d["arrows"]["parts"]).sum(0)
    assert float(end[0]) == pytest.approx(inside["query"]["mixed_norm"], abs=2e-3)
    assert end[1:].abs().max() < 2e-3

    # Shares without marked positions, from the lists before any turn.
    k0 = (x @ m.W[f"model.layers.{slot}.self_attn.k_proj.weight"].T).view(T, m.Hkv, m.dh)[:, head // (m.H // m.Hkv)]
    assert torch.allclose(torch.tensor(d["unplaced"]), torch.softmax(k0 @ q0 / math.sqrt(m.dh), -1), atol=2e-3)


def test_any_number_of_the_query_can_be_worked_out(client):  # noqa: F811
    prompt(client)
    d = get(client, "/api/flow/walk", slot=5, head=1, n=17)
    assert d["made"]["n"] == 17 and d["made"]["matches"]
    assert d["made"]["total"] == pytest.approx(d["query"][17], abs=3e-3)


@pytest.mark.parametrize("params", [{"slot": 30}, {"slot": -1}, {"head": 9}, {"n": 64}, {"n": -1}])
def test_walk_out_of_range_is_a_client_error(client, params):  # noqa: F811
    prompt(client)
    assert client.get("/api/flow/walk", params=params).status_code == 400


def test_empty_text(client):  # noqa: F811
    assert get(client, "/api/flow/walk") == {"empty": True}
    assert get(client, "/api/flow/space") == {"empty": True}


def test_no_marked_positions_when_the_model_does_not_turn(client):  # noqa: F811
    prompt(client)
    assert client.post("/api/knobs", json={"use_rope": False}).status_code == 200
    d = get(client, "/api/flow/walk", slot=3, head=2)
    assert d["unplaced"] is None and d["made"]["matches"]


def test_another_kind_of_model(gpt2):  # noqa: F811
    s, an = gpt2
    d = an.flow_walk(1, 1)
    inside = an.flow_inside(1, 1)
    assert d["unplaced"] is None
    assert d["made"]["matches"]
    assert d["levels"]["after"][-1] == pytest.approx(inside["norm1"]["after"], rel=1e-4)
    for p, k in zip(d["reach"]["keys"], inside["query"]["keys"]):
        assert p[0] * d["reach"]["size"] == pytest.approx(k["dot"], abs=1e-3)
    assert len(an.flow_space(0)["points"][0]["at"]) == 3


def test_space_holds_the_nearest_words_and_their_places(client):  # noqa: F811
    prompt(client, "The capital of France is")
    d = get(client, "/api/flow/space", i=3, also="1,3")
    m = session(client).m
    assert d["text"] == " France"
    near = [n["text"].strip().lower() for n in d["near"]]
    assert "france" not in near and len(set(near)) == len(near) == 4
    assert [n["alike"] for n in d["near"]] == sorted((n["alike"] for n in d["near"]), reverse=True)
    assert [b["id"] for b in d["beside"]] == [d["id"] - 2, d["id"] - 1, d["id"] + 1, d["id"] + 2]
    own = [p for p in d["points"] if p["own"]]
    assert own[0]["id"] == d["id"] and " capital" in [p["text"] for p in own]
    assert len({p["id"] for p in d["points"]}) == len(d["points"])
    unit = torch.nn.functional.normalize(m.E.float(), dim=-1)
    for p in d["points"]:
        assert p["alike"] == pytest.approx(float(unit[p["id"]] @ unit[d["id"]]), abs=1e-4)
    # Flattening can only bring words closer together.
    a, b = d["points"][0], d["points"][1]
    assert math.dist(a["at"], b["at"]) <= float((unit[a["id"]] - unit[b["id"]]).norm()) + 1e-4
    assert 0 < d["kept"] <= 1
    for bad in ({"i": 99}, {"also": "99"}, {"also": "x"}):
        assert client.get("/api/flow/space", params=bad).status_code == 400
