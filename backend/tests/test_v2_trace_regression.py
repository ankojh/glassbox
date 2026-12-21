"""Focused regressions for Glassbox v2 trace identity and hook compatibility."""
import json

import pytest
import torch
from safetensors.torch import save_file

from lab.events import EventCollector
from lab.model import Model
from lab.runner import StaleContinuationError
from lab.session import Session


class _TinyTok:
    eos_id = 0
    special: dict = {}

    def render_chat(self, messages, template=None):
        return " ".join(m["content"] for m in messages)

    def encode(self, text):
        return [(ord(c) % 40) + 1 for c in text] or [1]

    def decode(self, ids):
        return "".join(chr(97 + (i % 26)) for i in ids)

    def text(self, i):
        return str(i)

    def piece(self, i):
        return str(i)

    def info(self, i):
        return {"id": i, "text": str(i)}


@pytest.fixture
def tiny_model(tmp_path):
    torch.manual_seed(20261220)
    d, h, hkv, dh, ff, layers, vocab = 16, 4, 2, 4, 24, 2, 41
    root = tmp_path / "tiny"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": False, "hidden_act": "silu",
    }))
    sd = {"model.embed_tokens.weight": torch.randn(vocab, d),
          "model.norm.weight": torch.randn(d), "lm_head.weight": torch.randn(vocab, d)}
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.randn(d)
        sd[p + "post_attention_layernorm.weight"] = torch.randn(d)
        for name, shape in (("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (hkv * dh, d)),
                            ("self_attn.v_proj", (hkv * dh, d)), ("self_attn.o_proj", (d, d)),
                            ("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)),
                            ("mlp.down_proj", (d, ff))):
            sd[p + name + ".weight"] = torch.randn(*shape) / d**0.5
    save_file(sd, str(root / "model.safetensors"))
    return Model(root)


def _forward(model, ids, pos, sink=None, **kw):
    ctx = kw.pop("event_ctx", {})
    ctx.setdefault("branch", 2)
    ctx.setdefault("compute_revision", 7)
    ctx.setdefault("token_uids", kw.pop("uids", list(range(ids.shape[1]))))
    return model.forward(ids, pos, event_sink=sink, event_ctx=ctx, **kw)


def test_order_addresses_gqa_and_replay(tiny_model):
    m = tiny_model
    ids = torch.tensor([[3, 7, 3]])
    pos = torch.arange(3)
    m.knobs["layer_order"] = [1, 0, 1]
    c = EventCollector()
    _forward(m, ids, pos, c, uids=[10, 11, 12])
    events = c.snapshot()
    layer_events = [e for e in events if e["operation"] == "resid_pre"]
    assert [(e["slot"], e["source_layer"], e["occurrence"]) for e in layer_events] == [(0, 1, 0), (1, 0, 0), (2, 1, 1)]
    assert [e["operation"] for e in events[-3:]] == ["final_norm", "final", "logits"]
    rows = [r["address"] for e in events for r in e["rows"]]
    assert len(rows) == len(set(rows))
    assert len({e["address"] for e in events}) == len(events)
    for op, axes in (("q_reshape", "head"), ("k_reshape", "kv_head"), ("v_reshape", "kv_head")):
        ev = next(e for e in events if e["operation"] == op)
        assert axes in ev["axes"]
    expand = next(e for e in events if e["operation"] == "kv_expand_k")
    assert expand["shape"][1] == m.H
    assert expand["details"]["shared_kv"] is True and expand["details"]["group_size"] == 2
    c2 = EventCollector()
    _forward(m, ids, pos, c2, uids=[10, 11, 12])
    assert [e["address"] for e in events] == [e["address"] for e in c2.events]


def test_cached_identity_and_hook_numerical_parity(tiny_model):
    m = tiny_model
    ids = torch.tensor([[3, 7, 3]])
    full_sink = EventCollector()
    full = _forward(m, ids, torch.arange(3), full_sink, logits="all", grad_embeds=True, uids=[20, 21, 22])
    full.logits.sum().backward()
    baseline_grad = full.embed_leaf.grad.clone()
    cached_sink = EventCollector()
    cached = _forward(m, ids[:, -1:], torch.tensor([2]), cached_sink,
                      past_k=[k[0].permute(1, 0, 2).contiguous() for k in full.new_k],
                      past_v=[v[0].permute(1, 0, 2).contiguous() for v in full.new_v],
                      logits="all", uids=[22], event_ctx={"branch": 2, "compute_revision": 7, "token_uids": [22]})
    shared = {e["operation"] for e in full_sink.events if e["source_layer"] >= 0} & {
        e["operation"] for e in cached_sink.events if e["source_layer"] >= 0
    }
    for op in shared:
        a = next(e for e in full_sink.events if e["operation"] == op and e["source_layer"] >= 0)
        b = next(e for e in cached_sink.events if e["operation"] == op and e["source_layer"] >= 0)
        assert a["rows"][-1]["address"] == b["rows"][0]["address"]
    plain = _forward(m, ids, torch.arange(3), logits="all", grad_embeds=True, uids=[20, 21, 22])
    plain.logits.sum().backward()
    assert torch.allclose(plain.logits, full.logits, atol=1e-6, rtol=1e-6)
    assert torch.allclose(baseline_grad, plain.embed_leaf.grad, atol=1e-6, rtol=1e-6)
    for a, b in zip(plain.new_k + plain.new_v, full.new_k + full.new_v):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        for kw in ({"logits": "last"}, {"logits": "last", "start": 1}):
            no_sink = _forward(m, ids, torch.arange(3), uids=[20, 21, 22], **kw)
            with_sink = _forward(m, ids, torch.arange(3), EventCollector(), uids=[20, 21, 22], **kw)
            assert torch.allclose(no_sink.logits, with_sink.logits, atol=1e-6, rtol=1e-6)
            if kw.get("start"):
                assert no_sink.new_k[0] is None and with_sink.new_k[0] is None


def test_metadata_immutability_collector_bounds(tiny_model):
    sink = EventCollector(max_events=1)
    out = _forward(tiny_model, torch.tensor([[1, 2]]), torch.arange(2), sink, logits="all")
    before = sink.snapshot()
    out.logits.zero_()
    assert sink.snapshot() == before
    assert sink.emit(before[0]) is False
    assert sink.summary()["truncated"] and sink.summary()["dropped"] >= 1



def test_stepped_pause_after_q_precedes_k_and_resumes_identically(tiny_model):
    m = tiny_model
    m.knobs["layer_order"] = [1, 0, 1]
    ids, pos = torch.tensor([[3, 7, 3]]), torch.arange(3)
    for use_rope in (True, False):
        m.knobs["use_rope"] = use_rope
        with torch.no_grad():
            fast = _forward(m, ids, pos, logits="all", uids=[20, 21, 22])
            cont = m.start_forward(ids, pos, logits="all", event_ctx={"branch": 2, "compute_revision": 7, "token_uids": [20, 21, 22]})
            seen = []
            while True:
                step = cont.step()
                if step is None:
                    break
                seen.append(step.operation)
                if step.operation == "q":
                    assert not any(op in seen for op in ("k_proj", "k_reshape", "rope_k", "k", "scores"))
                    break
            assert cont.status == "paused" and cont.current.operation == "q"
            assert cont.steps == len(seen)
            assert cont.step().operation == "k_proj"
            while cont.step() is not None:
                pass
            assert cont.status == "complete"
            assert torch.allclose(cont.result.logits, fast.logits, atol=1e-6, rtol=1e-6)
            assert torch.allclose(cont.result.h, fast.h, atol=1e-6, rtol=1e-6)
            for a, b in zip(cont.result.new_k + cont.result.new_v, fast.new_k + fast.new_v):
                assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)


def test_pending_pass_pause_abort_invalidation_and_parity(tiny_model):
    m = tiny_model
    tok = _TinyTok()
    s = Session(m, tok)
    s.set_ids([3, 7, 3])
    s.reset_cache()
    cache_before = (
        s.cache.version, len(s.cache.meta), s.cache.hits, s.cache.misses,
        [k.clone() for k in s.cache.K], [v.clone() for v in s.cache.V],
    )
    ctx_before = [dict(t) for t in s.ctx]
    weights_before = {k: v.clone() for k, v in m.W.items()}
    rng_before = torch.get_rng_state().clone()
    sampler_before = s.sampler.gen.get_state().clone()

    p = s.start_pending()
    while p.step().operation != "q":
        pass
    assert not p.committed
    assert len(s.cache.meta) == 0 and s.cache.hits == 0
    assert p.abort() is True and p.status == "aborted" and p.current is None and p.result is None
    assert (s.cache.version, len(s.cache.meta), s.cache.hits, s.cache.misses) == cache_before[:4]
    assert all(torch.equal(a, b) for a, b in zip(s.cache.K, cache_before[4]))
    assert all(torch.equal(a, b) for a, b in zip(s.cache.V, cache_before[5]))
    assert s.ctx == ctx_before and all(torch.equal(m.W[k], v) for k, v in weights_before.items())
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(s.sampler.gen.get_state(), sampler_before)

    # Context revision changes invalidate even though token UIDs/positions (and row addresses) stay identical.
    p2 = s.start_pending()
    p2.step()
    uids_before = [t["uid"] for t in s.ctx]
    s.context_op({"op": "hide", "indices": [0]})
    assert [t["uid"] for t in s.ctx] == uids_before
    with pytest.raises(StaleContinuationError):
        p2.step()
    assert p2.status == "stale" and p2.abort() is False and len(s.cache.meta) == 0

    # Stepped completion commits the same cache/logits as the fast path.
    s2 = Session(m, tok)
    s2.set_ids([3, 7, 3])
    s2.reset_cache()
    fast_logits, _ = s2.process_pending()
    fast_state = ([k.clone() for k in s2.cache.K], [v.clone() for v in s2.cache.V], s2.cache.hits, s2.cache.misses)
    s2.reset_cache()
    p3 = s2.start_pending()
    while p3.step() is not None:
        pass
    assert p3.status == "complete" and p3.committed and len(s2.cache.meta) == 3
    assert torch.allclose(p3.result.logits[0], fast_logits, atol=1e-6, rtol=1e-6)
    assert (s2.cache.hits, s2.cache.misses) == fast_state[2:]
    assert all(torch.equal(a, b) for a, b in zip(s2.cache.K, fast_state[0]))

    # Incremental cached decode matches a fresh full prefill.
    s3 = Session(m, tok)
    s3.set_ids([3, 7, 3, 12])
    s3.reset_cache()
    full_logits, _ = s3.process_pending()
    s3.reset_cache()
    s3.set_ids([3, 7, 3])
    s3.process_pending()
    s3.set_ids([3, 7, 3, 12])
    inc_logits, n_pending = s3.process_pending()
    assert n_pending == 1
    assert torch.allclose(inc_logits, full_logits, atol=1e-6, rtol=1e-6)
