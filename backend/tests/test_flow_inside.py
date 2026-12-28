"""Tests for the Flow page's detail routes: /api/flow/inside and /api/flow/token.

The numbers shown to learners are compared with an independent run of the same
arithmetic on the model weights, not with the route's own intermediate values.
"""
import json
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


# ---- Ticket 2: open a layer ------------------------------------------------

SLOTS = [0, 14, 29]


def _norm_check(info):
    """sample_after must follow the exact arithmetic of Model.norm_forward."""
    eps, g = info["eps"], info["sample_gain"]
    assert eps > 0 and info["var"] >= 0
    for i, (b, a) in enumerate(zip(info["sample_before"], info["sample_after"])):
        if info["kind"] == "layernorm":
            want = (b - info["mean"]) / math.sqrt(info["var"] + eps) * g[i]
            if info["sample_bias"] is not None:
                want += info["sample_bias"][i]
        else:
            want = b / math.sqrt(info["rms"] ** 2 + eps) * g[i]
        assert a == pytest.approx(want, rel=2e-3, abs=2e-3)


@pytest.mark.parametrize("slot", SLOTS)
def test_norm_pages_carry_their_worked_values(client, slot):
    prompt(client)
    d = get(client, "/api/flow/inside", slot=slot)
    for info in (d["norm1"], d["mlp"]["norm"]):
        for key in ("eps", "mean", "var", "sample_gain", "sample_bias", "rms"):
            assert key in info
        assert len(info["sample_gain"]) == 4
        _norm_check(info)
    assert d["checks"] == {"attention": True, "mix": True, "heads_sum": True}


@pytest.mark.parametrize("slot", SLOTS)
def test_stream_additions_obey_the_law_of_cosines(client, slot):
    prompt(client)
    s = get(client, "/api/flow/inside", slot=slot)["stream"]
    for base, add, out in (("pre", "attn", "mid"), ("mid", "mlp", "post")):
        a, b, c = s[base]["norm"], s[add]["norm"], s[out]["norm"]
        cos, ang = s[add]["cos"], s[add]["angle_deg"]
        assert -1 <= cos <= 1 and 0 <= ang <= 180
        assert ang == pytest.approx(math.degrees(math.acos(cos)), abs=1e-6)
        assert c ** 2 == pytest.approx(a ** 2 + b ** 2 + 2 * a * b * cos, rel=1e-3)


@pytest.mark.parametrize("half", ["attn", "mlp"])
def test_switched_off_half_has_no_angle(client, half):
    prompt(client)
    client.post("/api/interventions", json={"type": "component", "component": half, "layer": 2, "scale": 0})
    s = get(client, "/api/flow/inside", slot=2)["stream"]
    assert s[half]["norm"] == pytest.approx(0, abs=1e-5)
    assert s[half]["cos"] is None and s[half]["angle_deg"] is None
    before, after = ("pre", "mid") if half == "attn" else ("mid", "post")
    assert s[after]["norm"] == pytest.approx(s[before]["norm"], rel=1e-4)


# ---- Ticket 3: open attention ----------------------------------------------

PAIRS = [(0, 0), (3, 4), (14, 8), (29, 2)]
LONG = "The quick brown fox jumps over the lazy dog near the river bank today"


def floats(e):
    """Decode an array sent by enc(), from the raw bytes."""
    import base64
    raw = base64.b64decode(e["b64"])
    if e["dtype"] == "u8":
        x = torch.tensor(list(raw), dtype=torch.float32) / 255 * (e["hi"] - e["lo"]) + e["lo"]
    else:
        x = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    return x.reshape(e["shape"])


def step_of(e):
    """How far a decoded value may be from the true one: one u8 step, or float noise."""
    return (e["hi"] - e["lo"]) / 255 + 1e-6 if e["dtype"] == "u8" else 1e-6


@pytest.mark.parametrize("slot,head", PAIRS)
@pytest.mark.parametrize("text", ["The capital of France is", LONG])
def test_blend_splits_the_mixture_into_its_largest_parts(client, slot, head, text):
    prompt(client, text)
    d = get(client, "/api/flow/inside", slot=slot, head=head)
    tr = session(client).ensure_trace()
    m, T = session(client).m, len(tr.ids)
    w = tr.pattern[slot, head, T - 1].float()
    v = tr.v[slot, :, head // (m.H // m.Hkv)].float()
    size = w * v.norm(dim=-1)
    b = d["query"]["blend"]
    most = [r["i"] for r in b["rows"]]
    assert len(most) == min(5, T) and len(set(most)) == len(most)
    left = [i for i in range(T) if i not in most]
    assert [float(size[i]) for i in most] == sorted((float(size[i]) for i in most), reverse=True)
    if left:
        assert min(float(size[i]) for i in most) >= max(float(size[i]) for i in left) - 1e-6
    for r in b["rows"]:
        assert torch.allclose(torch.tensor(r["part"]), w[r["i"]] * v[r["i"]], atol=1e-5)
    total = torch.tensor([r["part"] for r in b["rows"]]).sum(0) + torch.tensor(b["rest"])
    assert torch.allclose(total, w @ v, atol=1e-4)
    assert torch.allclose(total, torch.tensor(d["query"]["mixed"]), atol=1e-4)
    assert b["rest_n"] == len(left)
    assert b["rest_w"] == pytest.approx(float(sum(w[i] for i in left)), abs=1e-5)


@pytest.mark.parametrize("slot,head", PAIRS)
def test_mask_follows_the_settings(client, slot, head):
    prompt(client, LONG)
    read = lambda: get(client, "/api/flow/inside", slot=slot, head=head)  # noqa: E731
    d = read()
    assert d["mask"] == {"causal": True, "window": None, "hidden": []}
    assert all(k["allowed"] for k in d["query"]["keys"])

    client.post("/api/context", json={"op": "hide", "indices": [1, 3], "hidden": True})
    d = read()
    assert d["mask"] == {"causal": True, "window": None, "hidden": [1, 3]}
    assert [k["i"] for k in d["query"]["keys"] if not k["allowed"]] == [1, 3]
    client.post("/api/context", json={"op": "hide", "indices": [1, 3], "hidden": False})

    n_layers = session(client).m.L
    assert client.post("/api/knobs", json={"layer_windows": [4] * n_layers}).status_code == 200
    d = read()
    T = len(d["query"]["keys"])
    assert d["mask"] == {"causal": True, "window": 4, "hidden": []}
    assert [k["allowed"] for k in d["query"]["keys"]] == [i >= T - 4 for i in range(T)]
    assert all(k["w"] == 0 for k in d["query"]["keys"][: T - 4])

    client.post("/api/knobs/reset")
    assert client.post("/api/knobs", json={"causal": False}).status_code == 200
    prompt(client, LONG)
    d = read()
    assert d["mask"] == {"causal": False, "window": None, "hidden": []}
    assert all(k["allowed"] for k in d["query"]["keys"])


@pytest.mark.parametrize("knobs", [{}, {"rope_theta": 500.0, "rope_scale": 2.0}])
def test_rope_speeds_follow_theta_and_scale(client, knobs):
    if knobs:
        assert client.post("/api/knobs", json=knobs).status_code == 200
    prompt(client)
    m = session(client).m
    for slot, head in PAIRS:
        rope = get(client, "/api/flow/inside", slot=slot, head=head)["rope"]
        theta, scale = rope["theta"], rope["scale"]
        assert theta == pytest.approx(knobs.get("rope_theta", m.knobs["rope_theta"]))
        assert scale == pytest.approx(knobs.get("rope_scale", m.knobs["rope_scale"]))
        want = [1 / theta ** (2 * i / m.dh) / scale for i in range(m.dh // 2)]
        assert rope["speeds"] == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("slot", SLOTS)
def test_heads_rows_hold_every_heads_last_token_shares(client, slot):
    prompt(client, LONG)
    d = get(client, "/api/flow/inside", slot=slot)
    tr, m = session(client).ensure_trace(), session(client).m
    T = len(tr.ids)
    e = d["heads_rows"]
    assert e["dtype"] == "u8" and e["shape"] == [m.H, T]
    assert torch.allclose(floats(e), tr.pattern[slot, :, T - 1].float(), atol=step_of(e))


@pytest.mark.parametrize("slot", SLOTS)
def test_output_sizes_match_the_output_table(client, slot):
    prompt(client)
    o = get(client, "/api/flow/inside", slot=slot)["output"]
    tr, m = session(client).ensure_trace(), session(client).m
    T = len(tr.ids)
    z, out = tr.z[slot, T - 1].float(), tr.attn_out[slot, T - 1].float()
    key = f"model.layers.{int(tr.order[slot])}.self_attn.o_proj"
    Wo, bias = m.W[f"{key}.weight"], m.W.get(f"{key}.bias")
    assert o["joined_norms"] == pytest.approx([float(z[h].norm()) for h in range(m.H)], rel=1e-5)
    assert o["norm"] == pytest.approx(float(out.norm()), rel=1e-5)
    extra = 0.0 if bias is None else float(bias @ out / out.norm())
    assert sum(p["toward"] for p in o["parts"]) + extra == pytest.approx(o["norm"], rel=1e-3)
    assert [p["head"] for p in o["parts"]] == list(range(m.H))
    for h, p in enumerate(o["parts"]):
        assert p["norm"] == pytest.approx(float((Wo[:, h * m.dh:(h + 1) * m.dh] @ z[h]).norm()), rel=1e-4)


@pytest.mark.parametrize("slot,head", PAIRS)
def test_match_shows_how_one_score_is_made(client, slot, head):
    # The setting goes in before the text: /api/knobs alone does not recompute the trace.
    assert client.post("/api/knobs", json={"attn_scale": 1.5}).status_code == 200
    prompt(client)
    tr, m = session(client).ensure_trace(), session(client).m
    T, kv = len(tr.ids), head // (m.H // m.Hkv)
    scores, shares = [], []
    for i in range(T):
        d = get(client, "/api/flow/match", slot=slot, head=head, i=i)
        q, k = tr.q[slot, T - 1, head].float(), tr.k[slot, i, kv].float()
        assert torch.allclose(torch.tensor(d["query"]), q) and torch.allclose(torch.tensor(d["key"]), k)
        assert torch.allclose(torch.tensor(d["value"]), tr.v[slot, i, kv].float())
        assert torch.allclose(torch.tensor(d["own_query"]), tr.q[slot, i, head].float())
        assert d["products"] == pytest.approx([float(a) * float(b) for a, b in zip(q, k)], abs=1e-4)
        assert d["dot"] == pytest.approx(sum(d["products"]), rel=1e-4, abs=1e-3)
        assert d["score"] == pytest.approx(d["dot"] / math.sqrt(m.dh) * 1.5, rel=1e-5, abs=1e-5)
        assert d["w"] == pytest.approx(float(tr.pattern[slot, head, T - 1, i]), abs=1e-6)
        assert (d["slot"], d["head"], d["i"]) == (slot, head, i)
        scores.append(d["score"])
        shares.append(d["w"])
    assert torch.softmax(torch.tensor(scores), 0).tolist() == pytest.approx(shares, abs=1e-3)


@pytest.mark.parametrize("change", [{"slot": 30}, {"slot": -1}, {"head": 9}, {"head": -1}, {"i": 99}, {"i": -1}])
def test_match_out_of_range_is_a_client_error(client, change):
    prompt(client)
    params = {"slot": 0, "head": 0, "i": 0, **change}
    assert 400 <= client.get("/api/flow/match", params=params).status_code < 500


@pytest.mark.parametrize("slot,head", PAIRS)
def test_attention_square_is_cut_from_the_full_answer(client, slot, head):
    prompt(client, LONG)
    full = get(client, "/api/attention", slot=slot, head=head)
    every = get(client, "/api/attention", slot=slot)
    T = full["T"]
    assert set(full) == {"slot", "layer", "T", "pattern", "out_norm", "row_sums", "edited_rows"}
    assert full["row_sums"] == pytest.approx([1.0] * T, abs=0.01) and full["edited_rows"] == []
    assert set(every) == {"slot", "layer", "T", "heads"}
    assert full["pattern"]["shape"] == [T, T] and len(full["out_norm"]) == T
    raw = session(client).ensure_trace().pattern[slot, head].float()
    whole = floats(full["pattern"])
    assert torch.allclose(whole, raw, atol=step_of(full["pattern"]))

    cases = [({"start": 2, "size": 5}, 2, 5), ({"start": T - 3, "size": 10}, T - 3, 3),
             ({"start": T + 50, "size": 4}, T - 1, 1), ({"start": 4}, 4, T - 4), ({"size": 3}, 0, 3)]
    for params, a, n in cases:
        cut = get(client, "/api/attention", slot=slot, head=head, **params)
        assert (cut["start"], cut["size"], cut["T"]) == (a, n, T), params
        e = cut["pattern"]
        assert e["shape"] == [n, n]
        assert torch.allclose(floats(e), raw[a:a + n, a:a + n], atol=step_of(e))
        assert torch.allclose(floats(e), whole[a:a + n, a:a + n], atol=step_of(e) + step_of(full["pattern"]))
        heads = get(client, "/api/attention", slot=slot, **params)
        assert (heads["start"], heads["size"]) == (a, n)
        assert len(heads["heads"]) == len(every["heads"])
        h = heads["heads"][head]  # all heads come as u8
        assert torch.allclose(floats(h), raw[a:a + n, a:a + n], atol=step_of(h))


def softmax_of_scores(client, slot, head, causal, scale):
    """Every query's shares in one head, worked out from the trace's queries and keys."""
    tr, m = session(client).ensure_trace(), session(client).m
    q, k = tr.q[slot, :, head].float(), tr.k[slot, :, head // (m.H // m.Hkv)].float()
    scores = q @ k.T * scale / math.sqrt(m.dh)
    if causal:
        later = torch.ones_like(scores, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(later, float("-inf"))
    return torch.softmax(scores, -1), q.clone(), k.clone()


@pytest.mark.parametrize("slot,head", PAIRS)
@pytest.mark.parametrize("knobs", [{"causal": False}, {"attn_scale": 1.5}, {"use_rope": False}])
def test_setting_changed_after_the_text_recomputes_the_shares(client, slot, head, knobs):
    prompt(client, LONG)
    before = get(client, "/api/flow/inside", slot=slot, head=head)
    _, q0, k0 = softmax_of_scores(client, slot, head, True, 1.0)

    assert client.post("/api/knobs", json=knobs).status_code == 200
    d = get(client, "/api/flow/inside", slot=slot, head=head)
    want, q, k = softmax_of_scores(client, slot, head, knobs.get("causal", True), knobs.get("attn_scale", 1.0))
    assert torch.allclose(session(client).ensure_trace().pattern[slot, head].float(), want, atol=1e-3)
    assert [r["w"] for r in d["query"]["keys"]] == pytest.approx(want[-1].tolist(), abs=1e-3)
    assert d["checks"]["attention"] is True
    if "use_rope" in knobs:
        assert not torch.allclose(q, q0, atol=1e-3) and not torch.allclose(k, k0, atol=1e-3)
        assert d["query"]["q"] != before["query"]["q"]
    if "attn_scale" in knobs:
        assert d["query"]["scale"] == pytest.approx(1.5 * before["query"]["scale"])
    if "causal" in knobs:
        assert float(want[0, 1:].sum()) > 0  # the first token now reads later ones


@pytest.mark.parametrize("key,default,changed", [("causal", True, False), ("attn_scale", 1.0, 1.5),
                                                 ("use_rope", True, False)])
def test_posting_the_same_setting_again_keeps_the_revision(client, key, default, changed):
    prompt(client)
    revision = lambda: client.get("/api/state").json()["revision"]  # noqa: E731

    def post(value):
        assert client.post("/api/knobs", json={key: value}).status_code == 200
        return revision()

    start = revision()
    assert post(default) == start
    moved = post(changed)
    assert moved > start
    assert post(changed) == moved


@pytest.mark.parametrize("slot,head", PAIRS)
def test_attention_cut_includes_out_norm(client, slot, head):
    prompt(client, LONG)
    full = get(client, "/api/attention", slot=slot, head=head)
    T = full["T"]
    for params, a, n in [({"start": 2, "size": 5}, 2, 5), ({"start": T - 3, "size": 10}, T - 3, 3),
                         ({"start": T + 50, "size": 4}, T - 1, 1), ({"start": 4}, 4, T - 4), ({"size": 3}, 0, 3)]:
        cut = get(client, "/api/attention", slot=slot, head=head, **params)
        assert cut["size"] == n == len(cut["out_norm"]), params
        assert cut["out_norm"] == pytest.approx(full["out_norm"][a:a + n], rel=1e-5), params


@pytest.mark.parametrize("params", [{"slot": 30}, {"slot": -1}, {"slot": 0, "head": 9}, {"slot": 0, "head": -1}])
def test_attention_out_of_range_is_a_client_error(client, params):
    prompt(client)
    assert client.get("/api/attention", params=params).status_code == 400


# ---- Ticket 4: open the MLP ------------------------------------------------

def mlp(client, slot=0, **params):
    return get(client, "/api/flow/mlp", slot=slot, **params)


def raw_mlp(client, slot, layer=None):
    """The last token's MLP redone from the raw weights: list in, both tables, results and answer."""
    s = session(client)
    m, tr = s.m, s.ensure_trace()
    li = slot if layer is None else layer

    def lw(part):
        return m.W[f"model.layers.{li}.{part}.weight"].float()

    h = tr.resid_mid[slot, -1].float()
    x = h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5) * lw("post_attention_layernorm")
    gate, content = lw("mlp.gate_proj") @ x, lw("mlp.up_proj") @ x
    opened = gate / (1 + torch.exp(-gate))
    down = lw("mlp.down_proj")
    return {"x": x, "gate": gate, "up": content, "opened": opened, "act": opened * content,
            "down": down, "out": down @ (opened * content), "tr": tr, "m": m, "s": s}


def close(a, b, rel=2e-3, abs_=2e-3):
    a = a if torch.is_tensor(a) else torch.tensor(a, dtype=torch.float32)
    b = b if torch.is_tensor(b) else torch.tensor(b, dtype=torch.float32)
    assert a.shape == b.shape
    assert torch.allclose(a.float(), b.float(), rtol=rel, atol=abs_), float((a - b).abs().max())


@pytest.mark.parametrize("slot", [0, 14, 29])
def test_mlp_numbers_match_the_raw_weights(client, slot):
    prompt(client)
    d = mlp(client, slot)
    r = raw_mlp(client, slot)
    act, peak = r["act"], float(r["act"].abs().max())
    assert (d["slot"], d["layer"], d["pos"], d["kind"]) == (slot, slot, len(r["tr"].ids) - 1, "gated")
    assert (d["width"], d["d_model"], d["activation"]) == (act.numel(), r["m"].d, "silu")
    close(floats(d["input"]["list"]), r["x"])
    assert d["input"]["norm"] == pytest.approx(float(r["x"].norm()), rel=1e-4)
    close(floats(d["into"]), r["gate"])
    close(floats(d["content"]), r["up"])
    close(floats(d["acts"]), act)
    assert d["peak"] == pytest.approx(peak, rel=1e-3)
    # A neuron sitting on the 5% line may fall either side of it.
    assert int((act.abs() >= 0.0501 * peak).sum()) <= d["busy"] <= int((act.abs() >= 0.0499 * peak).sum())
    assert d["open"] == pytest.approx(int((r["gate"] > 0).sum()), abs=2)
    top = [t["n"] for t in d["top"]]
    assert top == torch.topk(act.abs(), 8).indices.tolist()
    for t in d["top"]:
        n = t["n"]
        for key, table in (("act", act), ("gate", r["gate"]), ("opened", r["opened"]), ("up", r["up"])):
            assert t[key] == pytest.approx(float(table[n]), rel=2e-3, abs=2e-3), key
    assert d["checks"] == {"product": True, "answer": True, "added": True}


@pytest.mark.parametrize("slot", [0, 14, 29])
def test_mlp_follows_the_asked_neuron(client, slot):
    prompt(client)
    first = mlp(client, slot)
    r = raw_mlp(client, slot)
    act, down = r["act"], r["down"]
    sizes, ff = act.abs() * down.norm(dim=0), act.numel()
    assert first["neuron"]["n"] == int(act.abs().argmax())
    for n in (0, ff // 2, ff - 1):
        now = mlp(client, slot, n=n)["neuron"]
        assert now["n"] == n
        for key, table in (("act", act), ("gate", r["gate"]), ("opened", r["opened"]), ("up", r["up"]), ("size", sizes)):
            assert now[key] == pytest.approx(float(table[n]), rel=2e-3, abs=2e-3), key
        assert now["column"] == pytest.approx(float(down[:, n].norm()), rel=1e-4)
        # Ranks count the strictly larger ones; allow for near-ties in the last float digits.
        for key, table in (("rank", act.abs()), ("size_rank", sizes)):
            low = int((table > table[n] * (1 + 1e-4) + 1e-9).sum()) + 1
            high = int((table > table[n] * (1 - 1e-4) - 1e-9).sum()) + 1
            assert low <= now[key] <= max(high, low), key
        x = r["x"]
        assert float(floats(now["into_row"]) @ x) + now["into_bias"] == pytest.approx(now["gate"], abs=2e-3)
        assert float(floats(now["content_row"]) @ x) + now["content_bias"] == pytest.approx(now["up"], abs=2e-3)


@pytest.mark.parametrize("slot", [0, 14, 29])
def test_mlp_answer_is_the_sum_of_its_parts(client, slot):
    prompt(client)
    r = raw_mlp(client, slot)
    tr, out, act, ff = r["tr"], r["out"], r["act"], r["act"].numel()
    added = tr.resid_post[slot, -1].float() - tr.resid_mid[slot, -1].float()
    close(out, tr.mlp_out[slot, -1], abs_=1e-3 * float(out.abs().max()))
    close(added, out, rel=1e-2, abs_=2e-3 * float(tr.resid_mid[slot, -1].abs().max()))
    weakest = int(act.abs().argmin())
    for n in (None, weakest, ff - 1):
        d = mlp(client, slot, **({} if n is None else {"n": n}))
        assert d["answer"]["norm"] == pytest.approx(float(out.norm()), rel=2e-3)
        shown = [w["n"] for w in d["writers"]]
        assert d["neuron"]["n"] in shown and len(set(shown)) == len(shown) <= 5
        assert d["others"]["n"] == ff - len(shown)
        bias = d["bias"]
        total = sum(w["toward"] for w in d["writers"]) + d["others"]["toward"] + (bias["toward"] if bias else 0)
        assert total == pytest.approx(d["answer"]["norm"], rel=2e-3)
        strips = torch.tensor([w["strip"] for w in d["writers"]] + [d["others"]["strip"]] + ([bias["strip"]] if bias else []))
        close(strips.sum(0), torch.tensor(d["answer"]["strip"]), abs_=2e-3)
        unit = out / out.norm()
        rest = torch.ones(ff, dtype=torch.bool)
        rest[shown] = False
        assert d["others"]["size"] == pytest.approx(float((r["down"][:, rest] @ act[rest]).norm()), rel=2e-3, abs=1e-3)
        for w in d["writers"]:
            assert w["toward"] == pytest.approx(float(act[w["n"]] * (unit @ r["down"][:, w["n"]])), rel=2e-3, abs=2e-3)
    if n is not None:
        # Without asking, the writers are the neurons that add the longest lists.
        sizes = act.abs() * r["down"].norm(dim=0)
        assert [w["n"] for w in mlp(client, slot)["writers"]] == torch.topk(sizes, 5).indices.tolist()


@pytest.mark.parametrize("slot", [0, 14, 29])
def test_mlp_words_and_tokens(client, slot):
    prompt(client, LONG)
    first = mlp(client, slot)
    r = raw_mlp(client, slot)
    m, tr, tok = r["m"], r["tr"], r["s"].tok
    captured = tr.act[slot].float()
    across = captured.abs()
    peaks = across.max(-1).values
    busy = first["tokens"]["busy"]
    assert len(busy) == len(tr.ids)
    for i, b in enumerate(busy):
        assert int((across[i] >= 0.0501 * peaks[i]).sum()) <= b <= int((across[i] >= 0.0499 * peaks[i]).sum())
    assert floats(first["tokens"]["bars"]).shape == (len(tr.ids), 16)

    act = r["act"]
    # One neuron that fired positive and one that fired negative: the sign turns the direction round.
    picks = [int(act.argmax()), int(act.argmin())]
    assert act[picks[0]] > 0 > act[picks[1]]
    for n in picks:
        now = mlp(client, slot, n=n)["neuron"]
        close(now["over_text"], captured[:, n], abs_=1e-5)
        push = r["down"][:, n] * (1.0 if float(act[n]) >= 0 else -1.0) * m.norm_w.float()
        eff = m.U.float() @ push
        for key, e in (("towards", eff), ("away", -eff)):
            assert now[key] == [tok.text(int(i)) for i in torch.topk(e, 6).indices], (n, key)


def test_mlp_empty_context(client):
    assert mlp(client) == {"empty": True}


@pytest.mark.parametrize("params", [{"slot": 30}, {"slot": -1}, {"slot": 0, "n": -1}, {"slot": 0, "n": 10 ** 7}])
def test_mlp_out_of_range_is_a_client_error(client, params):
    prompt(client)
    assert 400 <= client.get("/api/flow/mlp", params=params).status_code < 500


def test_mlp_first_neuron_past_the_end_is_refused(client):
    prompt(client)
    width = mlp(client)["width"]
    assert 400 <= client.get("/api/flow/mlp", params={"slot": 0, "n": width}).status_code < 500


def test_reading_the_mlp_changes_nothing(client):
    prompt(client)
    before = client.get("/api/state").json()["revision"]
    mlp(client, 3)
    mlp(client, 3, n=5)
    assert client.get("/api/state").json()["revision"] == before


def test_mlp_follows_a_changed_layer_order(client):
    prompt(client)
    assert client.post("/api/knobs", json={"layer_order": [0, 2, 3]}).status_code == 200
    prompt(client, "The capital of Spain is")
    d = mlp(client, 1)
    assert (d["slot"], d["layer"]) == (1, 2)
    close(floats(d["acts"]), raw_mlp(client, 1, layer=2)["act"])
    assert d["checks"]["product"] and d["checks"]["answer"]


def test_switched_off_mlp_is_not_reported_as_adding_up(client):
    prompt(client)
    client.post("/api/interventions", json={"type": "component", "component": "mlp", "layer": 2, "scale": 0})
    c = mlp(client, 2)["checks"]
    assert c["answer"] is False or c["added"] is False


@pytest.mark.parametrize("act_fn", ["relu", "gelu"])
def test_mlp_reports_a_changed_curve(client, act_fn):
    assert client.post("/api/knobs", json={"act_fn": act_fn}).status_code == 200
    prompt(client)
    d = mlp(client, 4)
    assert d["activation"] == act_fn
    assert d["checks"] == {"product": True, "answer": True, "added": True}
    into, content = floats(d["into"]), floats(d["content"])
    fn = torch.relu if act_fn == "relu" else torch.nn.functional.gelu
    close(floats(d["acts"]), fn(into) * content)


def _small(model, tok, text="Hello there"):
    from lab.analysis import Analysis
    from lab.session import Session
    s = Session(model, tok)
    s.set_ids(tok.encode(text))
    return Analysis(s), s


def _tiny(tmp_path, *, gate=True, extra_cfg=None, extra=None):
    """A two-layer Llama-style model small enough to build for one test."""
    import json

    from lab.model import Model
    from lab.tokenizer import Tok
    from test_v2_gpt2 import _tiny_tokenizer
    d, ff, V = 16, 24, 257
    path = tmp_path / "tiny"
    path.mkdir()
    cfg = {"model_type": "llama", "hidden_size": d, "num_attention_heads": 4, "num_key_value_heads": 2,
           "num_hidden_layers": 2, "intermediate_size": ff, "vocab_size": V, **(extra_cfg or {})}
    (path / "config.json").write_text(json.dumps(cfg))
    _tiny_tokenizer(path)
    g = torch.Generator().manual_seed(4)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.1

    sd = {"model.embed_tokens.weight": r(V, d), "model.norm.weight": torch.ones(d)}
    for i in range(2):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = sd[p + "post_attention_layernorm.weight"] = torch.ones(d)
        sd[p + "self_attn.q_proj.weight"] = r(d, d)
        sd[p + "self_attn.k_proj.weight"], sd[p + "self_attn.v_proj.weight"] = r(d // 2, d), r(d // 2, d)
        sd[p + "self_attn.o_proj.weight"] = r(d, d)
        if gate:
            sd[p + "mlp.gate_proj.weight"] = r(ff, d)
        sd[p + "mlp.up_proj.weight"], sd[p + "mlp.down_proj.weight"] = r(ff, d), r(d, ff)
        if not gate:
            sd[p + "mlp.up_proj.bias"], sd[p + "mlp.down_proj.bias"] = r(ff), r(d)
    sd.update(extra or {})
    return Model(path, state_dict=sd), Tok(path)


def test_mlp_without_a_gate_is_plain(tmp_path):
    m, tok = _tiny(tmp_path, gate=False)
    a, s = _small(m, tok)
    d = a.flow_mlp(1)
    assert d["kind"] == "plain" and d["content"] is None and d["width"] == 24
    assert d["neuron"]["up"] is None and d["neuron"]["content_row"] is None
    assert all(t["up"] is None for t in d["top"])
    assert d["checks"] == {"product": True, "answer": True, "added": True}
    tr = s.ensure_trace()
    x = floats(d["input"]["list"])
    widened = m.W["model.layers.1.mlp.up_proj.weight"] @ x + m.W["model.layers.1.mlp.up_proj.bias"]
    close(floats(d["into"]), widened, abs_=1e-5)
    close(floats(d["acts"]), torch.nn.functional.silu(widened), abs_=1e-5)
    close(floats(d["acts"]), tr.act[1, -1], abs_=1e-5)
    assert d["bias"] is not None  # this model has one, so it is part of the sum
    total = sum(w["toward"] for w in d["writers"]) + d["others"]["toward"] + d["bias"]["toward"]
    assert total == pytest.approx(d["answer"]["norm"], rel=2e-3)
    strips = torch.tensor([w["strip"] for w in d["writers"]] + [d["others"]["strip"], d["bias"]["strip"]])
    close(strips.sum(0), torch.tensor(d["answer"]["strip"]), abs_=1e-5)
    n = d["neuron"]
    assert float(floats(n["into_row"]) @ x) + n["into_bias"] == pytest.approx(n["gate"], abs=1e-5)


def _moe(tmp_path):
    """The small model with its second layer's MLP replaced by three experts."""
    from lab import moe as MOE
    cfg = {"version": 1, "num_experts": 3, "num_experts_per_tok": 2, "expert_intermediate_size": 8,
           "layers": [1], "renormalize": True, "shared_expert": False, "capacity_factor": 4.0,
           "overflow_policy": "keep", "aux_loss_weight": 0.0}
    g = torch.Generator().manual_seed(5)
    experts = {k: torch.randn(*shape, generator=g) * 0.1 for k, shape in MOE.moe_tensor_shapes(cfg, 1, 16).items()}
    return _tiny(tmp_path, extra_cfg={MOE.MOE_CONFIG_KEY: cfg}, extra=experts)


def test_mixture_of_experts_has_no_neurons_to_open(tmp_path):
    from types import SimpleNamespace
    a, s = _small(*_moe(tmp_path))
    # A stand-in trace: the real one cannot be built for these models yet (next test),
    # and this answer only needs the layer order and the number of tokens.
    s.ensure_trace = lambda *args, **kw: SimpleNamespace(order=[0, 1], ids=[t["id"] for t in s.ctx])
    assert a.flow_mlp(1) == {"slot": 1, "layer": 1, "pos": len(s.ctx) - 1, "kind": "other"}


def test_mixture_of_experts_layer_can_be_opened(tmp_path):
    a, _ = _small(*_moe(tmp_path))
    assert a.flow_mlp(1)["kind"] == "other"
    inside = a.flow_inside(1)["mlp"]
    assert inside["kind"] == "other" and (inside["experts"], inside["top_k"]) == (3, 2)


# ------------------------------------------------- the way in: text to embedding
WAY_TEXTS = {
    "emoji": "Hi 😀 there 👍🏽!",
    "hindi": "नमस्ते दुनिया",
    "chinese": "你好,世界。今天天气很好",
    "code": "def f(x):\n    if x:\n        return 1\n\treturn 2\n",
    "lines": "one\n\ntwo\r\nthree\n",
    "mixed": "Hi 😀 नमस्ते 你好\n    def f(x):\n\treturn 1\n",
}


def chat(client, *messages):
    r = client.post("/api/compose", json={"mode": "chat", "messages": [{"role": r, "content": c} for r, c in messages]})
    assert r.status_code == 200, r.text


def flow_tokens(client):
    return get(client, "/api/flow")["tokens"]


def final_pieces(client, i):
    d = get(client, "/api/flow/word", i=i)
    assert d["steps"] is not None, d
    return d, d["steps"][-1]["parts"]


def independent_merges(tok, word):
    """A separate merge loop over the tokenizer's own rule list, not the code under test."""
    ranks = {tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m): n for n, m in enumerate(json.loads(tok.tk.to_str())["model"]["merges"])}
    parts = list(word)
    while len(parts) > 1:
        cand = [(ranks[p], k) for k, p in enumerate(zip(parts, parts[1:])) if p in ranks]
        if not cand:
            break
        _, k = min(cand)
        pair = (parts[k], parts[k + 1])
        out, j = [], 0
        while j < len(parts):
            if j < len(parts) - 1 and (parts[j], parts[j + 1]) == pair:
                out.append(parts[j] + parts[j + 1]); j += 2
            else:
                out.append(parts[j]); j += 1
        parts = out
    return parts


def test_word_empty_context_and_bad_index(client):
    assert get(client, "/api/flow/word", i=0) == {"empty": True}
    prompt(client, "one two")
    n = len(flow_tokens(client))
    for bad in (-1, n, n + 50):
        r = client.get("/api/flow/word", params={"i": bad})
        assert r.status_code == 400, bad
        assert str(n - 1) in r.json()["detail"]
    assert client.get("/api/flow/word", params={"i": "x"}).status_code == 422


def test_word_replays_to_the_pieces_the_model_received_for_a_role_name(client):
    chat(client, ("user", "hi"))
    toks = flow_tokens(client)
    start = max(i for i, t in enumerate(toks) if t["text"] == "<|im_start|>")
    for i in (start + 1, start + 2):
        d, parts = final_pieces(client, i)
        assert d["word"] == "assistant" and d["scope"] == "word" and d["made"] is True
        assert parts == ["ass", "istant"]
        assert (d["from"], d["to"]) == (start + 1, start + 2)
        assert [toks[k]["piece"] for k in range(d["from"], d["to"] + 1)] == parts
        assert [toks[k]["id"] for k in range(d["from"], d["to"] + 1)] == [520, 9531]
        assert d["n_merges"] > 1000
    # the first step is single bytes, every later step merged exactly one rule
    steps = d["steps"]
    assert steps[0]["merged"] is None and steps[0]["parts"] == list("assistant")
    assert all(s["merged"] and s["rank"] is not None for s in steps[1:])
    assert [s["rank"] for s in steps[1:]] == sorted(s["rank"] for s in steps[1:])


@pytest.mark.parametrize("key", list(WAY_TEXTS))
def test_word_final_pieces_equal_the_context_tokens_of_that_word(client, key):
    prompt(client, WAY_TEXTS[key])
    toks = flow_tokens(client)
    assert all(t["piece"] is not None for t in toks)
    for i, t in enumerate(toks):
        d = get(client, "/api/flow/word", i=i)
        assert d["i"] == i and d["from"] <= i <= d["to"], (key, i)
        assert d["special"] is t["special"]
        if d["steps"] is None:
            assert d["scope"] == "piece"
            continue
        assert d["made"] is True, (key, i, d["word"])
        got = [toks[k]["piece"] for k in range(d["from"], d["to"] + 1)]
        assert got == d["steps"][-1]["parts"], (key, i)
        assert [toks[k]["id"] for k in range(d["from"], d["to"] + 1)] == [server.tok.vocab[p] for p in got]
    # nothing is left unexplained: every token of an ordinary text has steps
    assert all(get(client, "/api/flow/word", i=i)["steps"] is not None for i in range(len(toks)))


def test_word_groups_are_the_same_for_every_token_of_a_word(client):
    prompt(client, WAY_TEXTS["emoji"])
    seen = {}
    for i in range(len(flow_tokens(client))):
        d = get(client, "/api/flow/word", i=i)
        seen.setdefault((d["from"], d["to"]), set()).add(d["word"])
    assert all(len(v) == 1 for v in seen.values())
    spans = sorted(seen)
    assert all(a[1] + 1 == b[0] for a, b in zip(spans, spans[1:]))  # words tile the text


def test_word_special_tokens_have_no_steps(client):
    chat(client, ("user", "hi"))
    toks = flow_tokens(client)
    specials = [i for i, t in enumerate(toks) if t["special"]]
    assert specials
    for i in specials:
        d = get(client, "/api/flow/word", i=i)
        assert d["special"] is True and d["steps"] is None
        assert (d["from"], d["to"]) == (i, i) and d["scope"] == "piece" and d["made"] is True
        assert d["word"] == toks[i]["piece"]


def test_word_does_not_cross_a_special_token(client):
    chat(client, ("user", "hi"))
    toks = flow_tokens(client)
    for i, t in enumerate(toks):
        d = get(client, "/api/flow/word", i=i)
        for k in range(d["from"], d["to"] + 1):
            assert toks[k]["special"] == t["special"] or d["from"] == d["to"]


def test_word_of_an_edited_token_is_not_made(client):
    prompt(client, "cat dog")
    toks = flow_tokens(client)
    assert [t["piece"] for t in toks] == ["cat", "Ġdog"]
    assert get(client, "/api/flow/word", i=0)["made"] is True
    # cat -> ca, plus a stray "t" put in front of the next word's space: the pieces are ca,t... not what the tokenizer writes
    r = client.post("/api/context", json={"op": "replace_uid", "uid": toks[0]["uid"], "id": server.tok.vocab["ca"]})
    assert r.status_code == 200, r.text
    r = client.post("/api/context", json={"op": "insert", "at": 1, "ids": [server.tok.vocab["t"]]})
    assert r.status_code == 200, r.text
    after = flow_tokens(client)
    assert [t["piece"] for t in after] == ["ca", "t", "Ġdog"]
    for i in (0, 1):
        d = get(client, "/api/flow/word", i=i)
        assert d["word"] == "cat" and (d["from"], d["to"]) == (0, 1)
        assert d["steps"][-1]["parts"] == ["cat"]
        assert d["made"] is False
    # the next word was not touched
    assert get(client, "/api/flow/word", i=2)["made"] is True


def test_word_with_half_a_character_left_behind_falls_back_to_one_piece(client):
    prompt(client, "ab 😀 cd")
    toks = flow_tokens(client)
    i = next(k for k, t in enumerate(toks) if t["piece"] == "Ģ")
    client.post("/api/context", json={"op": "replace_uid", "uid": toks[i]["uid"], "id": server.tok.vocab["a"]})
    for k in range(len(flow_tokens(client))):
        d = get(client, "/api/flow/word", i=k)  # never an error
        assert d["from"] <= k <= d["to"]


def test_word_longer_than_48_bytes_replays_only_the_piece(client):
    prompt(client, "x" * 120 + " end")
    toks = flow_tokens(client)
    assert any(len(t["piece"]) >= 2 for t in toks[:-1])
    for i, t in enumerate(toks[:-2]):
        d = get(client, "/api/flow/word", i=i)
        assert d["scope"] == "piece", i
        assert (d["from"], d["to"]) == (i, i)
        assert d["word"] == t["piece"]
        assert d["steps"] is not None and d["steps"][-1]["parts"] == [t["piece"]]
        assert d["made"] is True
    end = get(client, "/api/flow/word", i=len(toks) - 1)
    assert end["scope"] == "word" and end["word"] == "Ġend"


def test_word_of_exactly_48_bytes_is_still_a_word(client):
    prompt(client, "x" * 48)
    d = get(client, "/api/flow/word", i=0)
    assert d["scope"] == "word" and len(d["word"]) == 48
    prompt(client, "x" * 49)
    assert get(client, "/api/flow/word", i=0)["scope"] == "piece"


def test_flow_token_by_id_matches_by_place(client):
    prompt(client, "The capital of France is")
    toks = flow_tokens(client)
    for i in (0, 2, len(toks) - 1):
        a = get(client, "/api/flow/token", i=i)
        b = get(client, "/api/flow/token", id=toks[i]["id"])
        assert a["i"] == i and b["i"] is None
        assert {k: v for k, v in a.items() if k != "i"} == {k: v for k, v in b.items() if k != "i"}
    a = get(client, "/api/flow/token", i=1)
    assert a["id"] == toks[1]["id"] and a["text"] == toks[1]["text"]


def test_flow_token_by_id_needs_no_context_text_and_neighbours_carry_dot_and_norm(client):
    prompt(client, "hi")
    d = get(client, "/api/flow/token", id=0)
    assert d["id"] == 0 and d["i"] is None
    assert d["neighbors"]
    for n in d["neighbors"]:
        assert math.isclose(n["sim"], n["dot"] / (n["norm"] * d["norm"]), rel_tol=1e-3, abs_tol=1e-4)
        assert n["id"] != 0


def test_flow_token_id_out_of_range_is_a_400(client):
    prompt(client, "hi")
    vocab = get(client, "/api/flow/token", i=0)["vocab"]
    for bad in (-1, vocab, vocab + 10, 10**9):
        r = client.get("/api/flow/token", params={"id": bad})
        assert r.status_code == 400, bad
    assert client.get("/api/flow/token", params={"id": vocab - 1}).status_code in (200, 400)
    assert client.get("/api/flow/token", params={"i": 999}).status_code == 400


def test_flow_tokens_carry_their_piece(client):
    chat(client, ("user", "hi 😀"))
    toks = flow_tokens(client)
    assert all(isinstance(t["piece"], str) for t in toks)
    assert [t["piece"] for t in toks] == [server.tok.piece(t["id"]) for t in toks]
    assert any(t["text"] == "\n" and t["piece"] == "Ċ" for t in toks)
    # the cut emoji shows as a replacement character but its piece keeps the real bytes
    assert any("\ufffd" in t["text"] and "\ufffd" not in t["piece"] for t in toks)


def test_compose_past_the_limit_is_a_400_and_changes_nothing(client):
    limit = int(server.model.effective_position_limit)
    prompt(client, "keep me")
    before = client.get("/api/state").json()
    compose_before = dict(session(client).compose)
    tokens_before = [(t["id"], t["uid"]) for t in flow_tokens(client)]
    long = "word " * (limit + 100)
    n = len(server.tok.encode(long))
    r = client.post("/api/compose", json={"mode": "raw", "raw": long})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert f"{n:,}" in detail and f"{limit:,}" in detail, detail
    assert dict(session(client).compose) == compose_before
    assert session(client).compose["raw"] == "keep me"
    assert [(t["id"], t["uid"]) for t in flow_tokens(client)] == tokens_before
    now = client.get("/api/state").json()["tokens"]  # cache flags move when a trace runs; the tokens do not
    assert [(t["uid"], t["id"], t["text"]) for t in now] == [(t["uid"], t["id"], t["text"]) for t in before["tokens"]]
    # exactly at the limit is fine
    ok = client.post("/api/compose", json={"mode": "raw", "raw": "a a a"})
    assert ok.status_code == 200


def test_compose_past_the_limit_in_a_chat_keeps_the_old_chat(client):
    chat(client, ("user", "first"))
    keep = dict(session(client).compose)
    limit = int(server.model.effective_position_limit)
    r = client.post("/api/compose", json={"mode": "chat", "messages": [{"role": "user", "content": "word " * (limit + 5)}]})
    assert r.status_code == 400
    assert dict(session(client).compose) == keep
    assert any(t["piece"] == "first" for t in flow_tokens(client))


@pytest.mark.parametrize("text", ["assistant", " the", "unbelievably", "Hello, world!", "😀", "नमस्ते", "你好", "def f(x):", "\n\n", "  x", "a" * 30])
def test_bpe_still_answers_as_an_independent_merge_loop(client, text):
    r = client.post("/api/bpe", json={"text": text})
    assert r.status_code == 200
    d = r.json()
    assert d["n_merges"] == server.tok.n_merges
    assert d["words"], text
    for w in d["words"]:
        want = independent_merges(server.tok, w["word"])
        assert w["steps"][-1]["parts"] == want, w["word"]
        assert w["steps"][0] == {"parts": list(w["word"]), "merged": None, "rank": None}
        assert w["ids"] == [server.tok.vocab.get(p) for p in want]
        assert len(w["span"]) == 2
    got = [i for w in d["words"] for i in w["ids"]]
    assert got == server.tok.encode(text)


def test_bpe_empty_text_and_many_words(client):
    assert client.post("/api/bpe", json={"text": ""}).json()["words"] == []
    assert len(client.post("/api/bpe", json={"text": "a " * 100}).json()["words"]) == 40


# ---- Ticket 6: the way out --------------------------------------------------


def _check_score(d):
    """The pieces sent for one word's score must add up to the score the model gave it."""
    score = d["score"]
    y, row, products = floats(score["list"]), floats(score["row"]), floats(score["products"])
    bias = score["bias"] if score["bias"] is not None else 0.0
    close(products, row * y * score["scale"], rel=1e-5, abs_=1e-5)
    assert float(products.double().sum()) + bias == pytest.approx(score["sum"], abs=1e-4)
    assert score["sum"] == pytest.approx(score["logit"], abs=1e-3)
    assert score["matches"] is True
    assert score["row_norm"] == pytest.approx(float(row.norm()), rel=1e-5)


def _check_spread(d, scores):
    spread = d["spread"]
    assert len(spread["bins"]) == 64
    assert sum(spread["bins"]) == spread["count"] == scores.numel()
    assert spread["lo"] == pytest.approx(float(scores.min()), abs=1e-3)
    assert spread["hi"] == pytest.approx(float(scores.max()), abs=1e-3)
    assert spread["mean"] == pytest.approx(float(scores.mean()), abs=1e-3)


def test_flow_out_of_an_empty_context(client):
    assert get(client, "/api/flow/out") == {"empty": True}


def test_flow_out_without_an_id_describes_the_favourite(client):
    prompt(client)
    flow = get(client, "/api/flow")
    d = get(client, "/api/flow/out")
    best, score = flow["top"][0], d["score"]
    assert score["id"] == best["id"] and score["rank"] == 1
    assert score["logit"] == pytest.approx(best["logit"], abs=1e-4)
    assert score["p"] == pytest.approx(best["p"], rel=1e-4)
    assert score["text"] == best["text"]
    assert d["pos"] == flow["pos"]
    assert d["tied"] is True
    _check_score(d)


@pytest.mark.parametrize("which", ["favourite", "further down", "end marker"])
def test_flow_out_score_adds_up_and_matches_the_weights(client, which):
    prompt(client)
    flow = get(client, "/api/flow")
    tid = {"favourite": flow["top"][0]["id"], "further down": flow["top"][7]["id"], "end marker": flow["end"]["id"]}[which]
    d = get(client, "/api/flow/out", id=tid)
    _check_score(d)

    # The same score from the last layer's list, the final norm's gain and the output table alone.
    s = session(client)
    m, tr = s.m, s.ensure_trace()
    x = tr.h_final[-1].float()
    y = x / torch.sqrt(x.pow(2).mean() + m.knobs["rms_eps"]) * m.W["model.norm.weight"]
    U = m.W.get("lm_head.weight", m.W["model.embed_tokens.weight"])
    scores = U @ y
    assert d["score"]["id"] == tid
    assert d["score"]["sum"] == pytest.approx(float(scores[tid]), abs=1e-3)
    assert d["score"]["logit"] == pytest.approx(float(scores[tid]), abs=1e-3)
    assert d["score"]["p"] == pytest.approx(float(torch.softmax(scores, -1)[tid]), rel=1e-3)
    assert d["score"]["rank"] == int((scores > scores[tid]).sum()) + 1
    close(floats(d["score"]["list"]), y, abs_=1e-4)
    close(floats(d["score"]["row"]), U[tid], abs_=1e-6)
    _check_spread(d, scores)


def test_flow_out_final_norm_and_columns(client):
    prompt(client, "one two three four five six seven eight nine ten eleven twelve thirteen fourteen")
    d = get(client, "/api/flow/out")
    s = session(client)
    tr = s.ensure_trace()
    n, pos = d["norm"], len(tr.ids) - 1
    assert n["kind"] == "rmsnorm" and n["enabled"] is True and n["sample_bias"] is None
    _norm_check(n)
    x = tr.h_final[pos].float()
    y = x / torch.sqrt(x.pow(2).mean() + n["eps"]) * s.m.W["model.norm.weight"]
    close(torch.tensor(n["sample_before"]), x[:4], abs_=1e-5)
    close(torch.tensor(n["sample_after"]), y[:4], abs_=1e-5)
    assert n["rms"] == pytest.approx(float(x.pow(2).mean().sqrt()), rel=1e-5)
    assert n["before"] == pytest.approx(float(x.norm()), rel=1e-5)
    assert n["after"] == pytest.approx(float(y.norm()), rel=1e-4)
    assert len(n["strip_before"]) == len(n["strip_after"]) == 48

    values, first = torch.tensor(d["columns"]["values"]), d["columns"]["first"]
    assert pos > 11  # long enough to be cut
    assert len(values) == 12 and first + len(values) - 1 == d["pos"] == pos
    for row, i in ((0, first), (-1, pos)):
        close(values[row], torch.nn.functional.adaptive_avg_pool1d(tr.h_final[i].float()[None, None], 12)[0, 0], abs_=1e-4)


def test_flow_out_columns_of_a_short_text(client):
    prompt(client, "hi")
    d = get(client, "/api/flow/out")
    assert d["columns"]["first"] == 0 and d["pos"] == 0
    assert len(d["columns"]["values"]) == 1


@pytest.mark.parametrize("where", ["negative", "vocabulary size", "far past"])
def test_flow_out_id_outside_the_vocabulary_is_a_400(client, where):
    prompt(client)
    vocab = get(client, "/api/flow/out")["spread"]["count"]
    bad = {"negative": -1, "vocabulary size": vocab, "far past": 10**9}[where]
    r = client.get("/api/flow/out", params={"id": bad})
    assert r.status_code == 400, r.text
    assert client.get("/api/flow/out", params={"id": 0}).status_code == 200
    assert client.get("/api/flow/out", params={"id": vocab - 1}).status_code == 200


def test_flow_out_with_its_own_output_table(tmp_path):
    g = torch.Generator().manual_seed(7)
    head, bias = torch.randn(257, 16, generator=g) * 0.1, torch.randn(257, generator=g) * 0.1
    m, tok = _tiny(tmp_path, extra_cfg={"tie_word_embeddings": False},
                   extra={"lm_head.weight": head, "lm_head.bias": bias})
    m.knobs["unembed_scale"] = 2.5
    a, s = _small(m, tok)
    d = a.flow_out(3)
    assert d["tied"] is False
    _check_score(d)
    tr = s.ensure_trace()
    x = tr.h_final[-1].float()
    y = x / torch.sqrt(x.pow(2).mean() + m.knobs["rms_eps"]) * m.W["model.norm.weight"]
    scores = (head @ y + bias) * 2.5
    close(floats(d["score"]["row"]), head[3], abs_=1e-6)  # not the embedding row
    assert d["score"]["scale"] == 2.5
    assert d["score"]["bias"] == pytest.approx(float(bias[3]) * 2.5, abs=1e-6)
    assert d["score"]["logit"] == pytest.approx(float(scores[3]), abs=1e-4)
    assert d["score"]["sum"] == pytest.approx(float(scores[3]), abs=1e-4)
    _check_spread(d, scores)


def test_flow_out_after_a_layernorm_with_gain_and_bias(tmp_path):
    g = torch.Generator().manual_seed(8)
    gain, shift = 1 + torch.randn(16, generator=g) * 0.1, torch.randn(16, generator=g) * 0.1
    m, tok = _tiny(tmp_path, extra={"model.norm.weight": gain, "model.norm.bias": shift})
    a, s = _small(m, tok)
    d = a.flow_out()
    n = d["norm"]
    assert n["kind"] == "layernorm"
    _norm_check(n)
    _check_score(d)
    x = s.ensure_trace().h_final[-1].float()
    var = (x - x.mean()).pow(2).mean()
    y = (x - x.mean()) / torch.sqrt(var + n["eps"]) * gain + shift
    assert n["mean"] == pytest.approx(float(x.mean()), abs=1e-5)
    assert n["var"] == pytest.approx(float(var), rel=1e-5)
    close(torch.tensor(n["sample_bias"]), shift[:4], abs_=1e-6)
    close(torch.tensor(n["sample_after"]), y[:4], abs_=1e-5)
    close(floats(d["score"]["list"]), y, abs_=1e-5)
    scores = m.W["model.embed_tokens.weight"] @ y
    assert d["score"]["id"] == int(scores.argmax())
    assert d["score"]["sum"] == pytest.approx(float(scores.max()), abs=1e-4)
