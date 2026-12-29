"""Ticket 7: tail bins for the sampler preview, plain (GPT-2) MLPs and MoE layers in the Flow views.

Tiny models are built in memory with the builder, so the whole file runs in a few seconds.
"""
import base64
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab import analysis as A  # noqa: E402
from lab import builder as B  # noqa: E402
from lab.registry import LocalModelRegistry  # noqa: E402
from lab.session import Session  # noqa: E402


def _session(tmp_path, preset, spec):
    store = B.BuiltModelStore(tmp_path)
    made = B.create_from_request(store, {"preset": preset, "spec": spec})
    reg = LocalModelRegistry(roots=[store.path_for(made["model_id"]).parent])
    m, tok, _ = reg.load_by_id(made["model_id"])
    s = Session(m, tok)
    for t in tok.encode("hello there"):
        s.append_token(t)
    return s, A.Analysis(s)


@pytest.fixture(scope="module")
def gpt2(tmp_path_factory):
    return _session(tmp_path_factory.mktemp("gpt2"), "gpt2_2l_byte", {
        "name": "t07-gpt2", "family": "gpt2", "norm_type": "layernorm", "activation": "gelu_new",
        "position_scheme": "learned_absolute_table"})


@pytest.fixture(scope="module")
def moe(tmp_path_factory):
    return _session(tmp_path_factory.mktemp("moe"), "llama_2l_moe", {
        "name": "t07-moe", "moe_enabled": True, "moe_num_experts": 4, "moe_top_k": 2, "moe_layers": "last"})


def test_tail_bins_reproduce_the_true_softmax_at_two_temperatures(gpt2):
    s, an = gpt2
    f = an.flow()
    lg = f["logits"]
    bins = lg["tail_bins"]
    assert bins and all(len(b) == 2 and b[1] > 0 for b in bins)
    assert sum(c for _, c in bins) == lg["tail_count"]
    full = s.ensure_trace().last_logits.float()
    assert full.numel() == len(lg["ids"]) + lg["tail_count"]
    for T in (1.0, 1.6):
        truth = torch.softmax(full / T, -1)
        z = sum(math.exp(v / T) for v in lg["values"]) + sum(c * math.exp(m / T) for m, c in bins)
        for i, v in zip(lg["ids"][:10], lg["values"][:10]):
            assert math.exp(v / T) / z == pytest.approx(float(truth[i]), abs=2e-3), (T, i)
        tail_p = sum(c * math.exp(m / T) for m, c in bins) / z
        true_tail = 1.0 - float(truth[lg["ids"]].sum())
        assert tail_p == pytest.approx(true_tail, abs=5e-3)


def test_a_learned_place_is_part_of_the_starting_list(gpt2, moe):
    s, an = gpt2
    f, tr = an.flow(), s.ensure_trace()
    start = tr.resid_pre[0].float()
    assert not torch.allclose(start, tr.embed.float())
    want = torch.nn.functional.adaptive_avg_pool1d(start.unsqueeze(1), 48).squeeze(1)
    assert torch.allclose(torch.frombuffer(bytearray(base64.b64decode(f["embeddings"]["placed"]["b64"])), dtype=torch.float32).reshape(want.shape), want, atol=1e-5)
    p = torch.softmax(an.m.final_logits(tr.resid_pre[0][-1:]).float(), -1)[0]
    assert f["layers"][0]["guess"]["id"] == int(p.argmax())
    assert moe[1].flow()["embeddings"]["placed"] is None


def test_gpt2_trace_and_plain_mlp(gpt2):
    s, an = gpt2
    assert s.ensure_trace() is not None
    for slot in (0, 1):
        mlp = an.flow_inside(slot)["mlp"]
        assert mlp["kind"] == "plain" and mlp["activation"] == "gelu_new"
        d = an.flow_mlp(slot)
        assert d["kind"] == "plain" and d["activation"] == "gelu_new"
        nb = d["neuron"]
        assert nb["up"] is None and nb["content_row"] is None
        for k in ("gate", "opened", "act"):
            assert math.isfinite(nb[k])
        assert nb["opened"] == pytest.approx(nb["act"], abs=1e-4)  # plain: nothing multiplies the opened value
        assert d["width"] > 0 and d["checks"]["product"]
        for key in ("acts", "into"):
            assert d[key]
        assert d["content"] is None
        assert len(d["top"]) >= 1 and all(r["up"] is None for r in d["top"])


def test_moe_trace_runs_and_is_reported_honestly(moe):
    s, an = moe
    assert s.ensure_trace() is not None  # used to raise KeyError: 'act'
    moe_slot = an.flow_inside(1)["mlp"]
    assert moe_slot["kind"] == "other"
    assert moe_slot["experts"] == 4 and moe_slot["top_k"] == 2
    assert an.flow_inside(0)["mlp"]["kind"] == "gated"
    assert an.flow_mlp(1)["kind"] == "other"
    assert an.flow_mlp(0)["kind"] == "gated"
