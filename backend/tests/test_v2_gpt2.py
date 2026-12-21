"""Focused checks for ticket 33: GPT-2-style local decoder adapter."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import norms as N
from lab import position as P
from lab import qkv as Q
from lab import weights as Wt
from lab.events import EventCollector
from lab.registry import LocalModelRegistry, RegistryError
from lab.session import Session
from lab.tokenizer import Tok, bytes_to_unicode


def _tiny_tokenizer(path: Path) -> None:
    b2u = bytes_to_unicode()
    vocab = {b2u[i]: i for i in range(256)}
    vocab["<|endoftext|>"] = 256
    raw = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": 256, "content": "<|endoftext|>", "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False, "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": []},
    }
    (path / "tokenizer.json").write_text(json.dumps(raw))


def _tiny_gpt2(root: Path, *, prefix: str = "transformer.", transposed: bool = False,
               tied: bool = True) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    d, h, L, ff, Pn, V = 16, 4, 2, 24, 12, 257
    cfg = {
        "model_type": "gpt2", "architectures": ["GPT2LMHeadModel"],
        "n_embd": d, "n_head": h, "n_layer": L, "n_positions": Pn, "n_inner": ff, "vocab_size": V,
        "activation_function": "gelu_new", "layer_norm_epsilon": 1e-5,
        "resid_pdrop": 0.1, "embd_pdrop": 0.1, "attn_pdrop": 0.1,
        "tie_word_embeddings": tied, "bos_token_id": 0, "eos_token_id": 256, "pad_token_id": 256,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    _tiny_tokenizer(root)
    g = torch.Generator().manual_seed(3300)
    def r(*shape, scale=0.1):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)
    p = prefix
    sd = {
        f"{p}wte.weight": r(V, d), f"{p}wpe.weight": r(Pn, d),
        f"{p}ln_f.weight": (torch.ones(d) + r(d, scale=0.05)).to(torch.bfloat16),
        f"{p}ln_f.bias": r(d, scale=0.05),
    }
    for i in range(L):
        lp = f"{p}h.{i}."
        sd[lp + "ln_1.weight"] = (torch.ones(d) + r(d, scale=0.05)).to(torch.bfloat16)
        sd[lp + "ln_1.bias"] = r(d, scale=0.05)
        sd[lp + "ln_2.weight"] = (torch.ones(d) + r(d, scale=0.05)).to(torch.bfloat16)
        sd[lp + "ln_2.bias"] = r(d, scale=0.05)
        qkv_shape = (3 * d, d) if transposed else (d, 3 * d)
        sd[lp + "attn.c_attn.weight"] = r(*qkv_shape)
        sd[lp + "attn.c_attn.bias"] = r(3 * d, scale=0.05)
        sd[lp + "attn.c_proj.weight"] = r(d, d)
        sd[lp + "attn.c_proj.bias"] = r(d, scale=0.05)
        sd[lp + "mlp.c_fc.weight"] = r(d, ff)
        sd[lp + "mlp.c_fc.bias"] = r(ff, scale=0.05)
        sd[lp + "mlp.c_proj.weight"] = r(ff, d)
        sd[lp + "mlp.c_proj.bias"] = r(d, scale=0.05)
    save_file(sd, str(root / "model.safetensors"))
    return {"cfg": cfg, "sd": {k: v.float() for k, v in sd.items()}, "d": d, "h": h, "L": L, "ff": ff, "P": Pn, "V": V}


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = xc.pow(2).mean(-1, keepdim=True)
    return xc * torch.rsqrt(var + eps) * w + b


def _gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _reference_forward(meta: dict, ids: torch.Tensor, pos: torch.Tensor):
    W = meta["sd"]
    d, h, L = meta["d"], meta["h"], meta["L"]
    p = "transformer."
    x = W[p + "wte.weight"][ids] + W[p + "wpe.weight"][pos]
    ref = {"layers": []}
    for i in range(L):
        lp = f"{p}h.{i}."
        xn = _ln(x, W[lp + "ln_1.weight"], W[lp + "ln_1.bias"])
        qkv = xn @ W[lp + "attn.c_attn.weight"] + W[lp + "attn.c_attn.bias"]
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(1, ids.shape[1], h, d // h).transpose(1, 2)
        k = k.view(1, ids.shape[1], h, d // h).transpose(1, 2)
        v = v.view(1, ids.shape[1], h, d // h).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d // h)
        mask = torch.triu(torch.full((ids.shape[1], ids.shape[1]), float("-inf")), diagonal=1)
        pattern = torch.softmax(scores + mask, dim=-1)
        z = (pattern @ v).transpose(1, 2).reshape(1, ids.shape[1], d)
        x = x + (z @ W[lp + "attn.c_proj.weight"] + W[lp + "attn.c_proj.bias"])
        xn2 = _ln(x, W[lp + "ln_2.weight"], W[lp + "ln_2.bias"])
        act = _gelu_new(xn2 @ W[lp + "mlp.c_fc.weight"] + W[lp + "mlp.c_fc.bias"])
        x = x + (act @ W[lp + "mlp.c_proj.weight"] + W[lp + "mlp.c_proj.bias"])
        ref["layers"].append({"qkv": qkv, "q": q, "k": k, "v": v})
    hf = _ln(x, W[p + "ln_f.weight"], W[p + "ln_f.bias"])
    ref["logits"] = hf @ W[p + "wte.weight"].T
    ref["hf"] = hf
    return ref


def test_reference_parity_cached_positions_qkv_tokens_gradient_overflow_and_transposed(tmp_path):
    root = tmp_path / "tiny-gpt2"
    meta = _tiny_gpt2(root)
    reg = LocalModelRegistry(roots=[tmp_path])
    info = reg.inspect_id("tiny-gpt2")
    assert info["compatible"] and info["family"] == "gpt2" and info["adapter_id"] == "gpt2-local"
    assert info["config"]["position_scheme"] == "learned_absolute_table"
    assert info["config"]["norm_type"] == "layernorm" and info["config"]["fused_qkv"] is True
    assert info["capabilities"]["rope"]["supported"] is False
    assert info["capabilities"]["gate"]["supported"] is False
    assert "learned_absolute_positions" in info["capabilities"]["rope"]["detail"] or info["capabilities"]["rope"]["reason"]
    m, tok, public = reg.load_by_id("tiny-gpt2")
    assert isinstance(tok, Tok) and tok.eos_id == 256 and tok.template_kind == "plain_continuation"
    text = "Hello, world! 123 ✓"
    ids_text = tok.encode(text)
    assert tok.decode(ids_text) == text
    assert ids_text == list(text.encode("utf-8"))

    ids = torch.tensor([[10, 20, 30, 40]])
    pos = torch.arange(4)
    with torch.no_grad():
        out = m.forward(ids, pos, logits="all")
        ref = _reference_forward(meta, ids, pos)
    assert torch.allclose(out.logits, ref["logits"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out.hf, ref["hf"], atol=1e-5, rtol=1e-5)
    # Intermediate QKV captured at the fused projection and its slices match the reference.
    cap = {}
    def hook(name, li, x, slot):
        cap[(name, slot)] = x.detach().clone()
        return x
    def obs(info, tensor):
        if info.get("timing") == "after" and info.get("operation") in ("qkv_proj", "q_proj", "k_proj", "v_proj"):
            cap[(info["operation"], int(info["slot"]))] = tensor.detach().clone()
        return None
    with torch.no_grad():
        m.forward(ids, pos, logits="all", hook=hook, value_edit=obs)
    for i in range(meta["L"]):
        qkv_ref = ref["layers"][i]["qkv"]
        assert torch.allclose(cap[("qkv_proj", i)], qkv_ref, atol=1e-5, rtol=1e-5)
        d = meta["d"]
        assert torch.allclose(cap[("q_proj", i)], qkv_ref[..., :d], atol=1e-5, rtol=1e-5)
        assert torch.allclose(cap[("k_proj", i)], qkv_ref[..., d:2 * d], atol=1e-5, rtol=1e-5)
        assert torch.allclose(cap[("v_proj", i)], qkv_ref[..., 2 * d:], atol=1e-5, rtol=1e-5)
        assert torch.allclose(cap[("q", i)], ref["layers"][i]["q"].transpose(1, 2), atol=1e-5, rtol=1e-5)
        assert torch.allclose(cap[("k", i)], ref["layers"][i]["k"].transpose(1, 2), atol=1e-5, rtol=1e-5)
        assert torch.allclose(cap[("v", i)], ref["layers"][i]["v"].transpose(1, 2), atol=1e-5, rtol=1e-5)

    # Learned position-table lookup: wpe rows added before block 0.
    with torch.no_grad():
        cap_pos = {}
        def obs_pos(info, tensor):
            if info.get("timing") == "after" and info.get("operation") == "position_embed":
                cap_pos[("position_embed", -1)] = tensor.detach().clone()
            return None
        m.forward(ids, pos, logits="last", hook=lambda name, li, x, slot: (cap_pos.setdefault((name, slot), x.detach().clone()), x)[1], value_edit=obs_pos)
    assert torch.allclose(cap_pos[("position_embed", -1)][0], meta["sd"]["transformer.wpe.weight"][pos], atol=1e-6)
    assert torch.allclose(cap_pos[("embed", -1)][0], meta["sd"]["transformer.wte.weight"][ids[0]], atol=1e-6)

    # Cached decode parity (one token at a time with the real KV cache).
    s = Session(m, tok)
    s.set_ids([10, 20, 30, 40])
    s.reset_cache()
    with torch.no_grad():
        lg_full, n = s.process_pending()
    assert n == 4 and len(s.cache) == 4
    assert torch.allclose(lg_full, ref["logits"][0, -1], atol=1e-5, rtol=1e-5)
    s.append_token(50, "manual")
    with torch.no_grad():
        lg_cached, n2 = s.process_pending()
    assert n2 == 1
    with torch.no_grad():
        ref5 = _reference_forward(meta, torch.tensor([[10, 20, 30, 40, 50]]), torch.arange(5))["logits"][0, -1]
    assert torch.allclose(lg_cached, ref5, atol=1e-5, rtol=1e-5)

    # Gradient (embedding leaf + weight gradients through autograd).
    out_g = m.forward(ids, pos, logits="all", grad_embeds=True)
    out_g.logits.sum().backward()
    assert out_g.embed_leaf.grad is not None and torch.isfinite(out_g.embed_leaf.grad).all()
    # Independent gradient of logits.sum() w.r.t. the input embedding leaf via autograd reference.
    grad_leaf = out_g.embed_leaf.grad[0].double()
    W = {k: v.double() for k, v in meta["sd"].items()}
    p = "transformer."
    x0 = W[p + "wte.weight"][ids].detach().double().requires_grad_(True)
    x = x0 + W[p + "wpe.weight"][pos]
    for i in range(meta["L"]):
        lp = f"{p}h.{i}."
        xn = _ln(x, W[lp + "ln_1.weight"], W[lp + "ln_1.bias"])
        qkv = xn @ W[lp + "attn.c_attn.weight"] + W[lp + "attn.c_attn.bias"]
        q, k, v = qkv.split(meta["d"], dim=-1)
        q = q.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        k = k.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        v = v.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(meta["d"] // meta["h"])
        pat = torch.softmax(sc + torch.triu(torch.full((4, 4), float("-inf")), diagonal=1), dim=-1)
        z = (pat @ v).transpose(1, 2).reshape(1, 4, meta["d"])
        x = x + (z @ W[lp + "attn.c_proj.weight"] + W[lp + "attn.c_proj.bias"])
        xn2 = _ln(x, W[lp + "ln_2.weight"], W[lp + "ln_2.bias"])
        act = _gelu_new(xn2 @ W[lp + "mlp.c_fc.weight"] + W[lp + "mlp.c_fc.bias"])
        x = x + (act @ W[lp + "mlp.c_proj.weight"] + W[lp + "mlp.c_proj.bias"])
    hf = _ln(x, W[p + "ln_f.weight"], W[p + "ln_f.bias"])
    logits_ref = hf @ W[p + "wte.weight"].T
    logits_ref.sum().backward()
    assert torch.allclose(grad_leaf, x0.grad[0], atol=2e-5, rtol=2e-5)
    # Weight gradient parity through a stored parameter.
    param = m.W["transformer.h.0.attn.c_attn.weight"]
    param.requires_grad_(True)
    try:
        out_w = m.forward(ids, pos, logits="all")
        out_w.logits.sum().backward()
        grad_w = param.grad.detach().double().clone()
    finally:
        param.requires_grad_(False)
        param.grad = None
    W2 = {k: v.double().requires_grad_(True) for k, v in meta["sd"].items()}
    xw = W2[p + "wte.weight"][ids] + W2[p + "wpe.weight"][pos]
    for i in range(meta["L"]):
        lp = f"{p}h.{i}."
        xn = _ln(xw, W2[lp + "ln_1.weight"], W2[lp + "ln_1.bias"])
        qkv = xn @ W2[lp + "attn.c_attn.weight"] + W2[lp + "attn.c_attn.bias"]
        q, k, v = qkv.split(meta["d"], dim=-1)
        q = q.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        k = k.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        v = v.view(1, 4, meta["h"], meta["d"] // meta["h"]).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(meta["d"] // meta["h"])
        pat = torch.softmax(sc + torch.triu(torch.full((4, 4), float("-inf")), diagonal=1), dim=-1)
        z = (pat @ v).transpose(1, 2).reshape(1, 4, meta["d"])
        xw = xw + (z @ W2[lp + "attn.c_proj.weight"] + W2[lp + "attn.c_proj.bias"])
        xn2 = _ln(xw, W2[lp + "ln_2.weight"], W2[lp + "ln_2.bias"])
        act = _gelu_new(xn2 @ W2[lp + "mlp.c_fc.weight"] + W2[lp + "mlp.c_fc.bias"])
        xw = xw + (act @ W2[lp + "mlp.c_proj.weight"] + W2[lp + "mlp.c_proj.bias"])
    hfw = _ln(xw, W2[p + "ln_f.weight"], W2[p + "ln_f.bias"])
    (hfw @ W2[p + "wte.weight"].T).sum().backward()
    assert torch.allclose(grad_w, W2[p + "h.0.attn.c_attn.weight"].grad.double(), atol=3e-5, rtol=3e-5)

    # Finite-context overflow is rejected explicitly (direct forward, session commit, position table).
    with pytest.raises(ValueError) as exc:
        m.forward(ids, torch.tensor([0, 1, 2, meta["P"]]))
    assert "position_table_overflow" in str(getattr(exc.value, "reason", "")) or "exceeds" in str(exc.value)
    with pytest.raises(ValueError):
        s.context_op({"op": "set_pos", "indices": [0], "pos": meta["P"]})
    peng = P.PositionEngine(s, m, tok)
    with pytest.raises(P.PositionError) as pexc:
        peng.position_table({"positions": [meta["P"]]})
    assert pexc.value.details.get("reason") == "position_table_overflow"

    # Transposed non-square GPT-2 Conv1D weight is rejected before load.
    bad_root = tmp_path / "transposed-gpt2"
    _tiny_gpt2(bad_root, transposed=True)
    bad = LocalModelRegistry(roots=[tmp_path]).inspect_id("transposed-gpt2")
    assert bad["compatible"] is False
    codes = [r["code"] for r in bad["reasons"]]
    assert "shape_mismatch" in codes and "transposed_weight" in codes
    with pytest.raises(RegistryError) as rerr:
        LocalModelRegistry(roots=[tmp_path]).load_by_id("transposed-gpt2")
    assert rerr.value.status == 409 and rerr.value.details.get("reason") == "shape_mismatch"


def test_events_norm_bias_position_table_fused_slice_and_disabled_controls(tmp_path):
    root = tmp_path / "tiny-gpt2"
    meta = _tiny_gpt2(root)
    m, tok, _ = LocalModelRegistry(roots=[tmp_path]).load_by_id("tiny-gpt2")
    s = Session(m, tok)
    s.set_ids([10, 20, 30, 40])
    s.reset_cache()

    # Equivalent events with explicit GPT-2 differences.
    col = EventCollector()
    with torch.no_grad():
        m.forward(torch.tensor([[10, 20, 30, 40]]), torch.arange(4), logits="all", event_sink=col, event_ctx={"token_uids": [1, 2, 3, 4]})
    ops = [e["operation"] for e in col.events]
    assert "embed" in ops and "position_embed" in ops and "embed_add" in ops
    assert "qkv_proj" in ops and "q_proj" in ops and "k_proj" in ops and "v_proj" in ops
    assert "rope_q" not in ops and "rope_k" not in ops and "position_setup" not in ops
    assert "gate_proj" not in ops and "up_proj" in ops and "gate_activation" in ops and "mlp_product" in ops
    pe = next(e for e in col.events if e["operation"] == "position_embed")
    assert pe["details"]["position_table_key"] == "transformer.wpe.weight"
    assert pe["details"]["positions"] == [0.0, 1.0, 2.0, 3.0]

    # Norm bias inspection (LayerNorm mean subtraction + stored bias).
    ne = N.NormEngine(s, m, tok)
    pre = ne.inspect({"slot": 0, "path": "pre", "token": 2, "coord": 3})
    assert pre["architecture"]["kind"] == "layernorm" and pre["architecture"]["layer_norm_supported"] is True
    assert pre["selected_path"]["arithmetic"]["match_actual"] is True
    assert pre["selected_path"]["arithmetic"]["bias_available"] is True
    assert pre["selected_path"]["norm_parameters"]["bias_key"] == "transformer.h.0.ln_1.bias"
    assert pre["selected_path"]["arithmetic"]["bias"] == pytest.approx(float(m.W["transformer.h.0.ln_1.bias"][3].item()), abs=1e-7)
    mid = ne.inspect({"slot": 0, "path": "mid", "token": 2, "coord": 3})
    assert [p["operation"] for p in mid["selected_path"]["next_projection"]["projections"]] == ["up_proj"]
    final = ne.inspect({"slot": 0, "path": "final", "token": 2, "coord": 3})
    assert final["selected_path"]["norm_parameters"]["bias_key"] == "transformer.ln_f.bias"

    # Fused QKV inspector and gate rejection.
    qe = Q.QkvEngine(s, m, tok)
    qi = qe.inspect({"projection": "q_proj", "slot": 0, "token": 2, "head": 1, "dim": 2})
    assert qi["matmul"]["weight"]["key"] == "transformer.h.0.attn.c_attn.weight"
    assert qi["matmul"]["weight"]["orientation"] == "conv1d_in_out"
    assert qi["matmul"]["weight"]["fused_slice"]["name"] == "q"
    assert qi["matmul"]["output"]["match_actual"] is True
    with pytest.raises(Q.QkvError) as qexc:
        qe.inspect({"projection": "gate_proj", "slot": 0, "token": 2, "out_coord": 0})
    assert qexc.value.details.get("reason") == "gate_unavailable"

    # Position-table lookup + disabled RoPE edit.
    peng = P.PositionEngine(s, m, tok)
    pi = peng.inspect({"token": 2})
    assert pi["mode"] == "learned_position_table"
    assert pi["position"]["position_id"] == 2 and pi["position"]["table_key"] == "transformer.wpe.weight"
    assert pi["table_lookup"]["rows"][0]["values"][0]["value"] == pytest.approx(float(m.W["transformer.wpe.weight"][2, 0].item()), abs=1e-7)
    assert pi["embeddings"]["formula"] == "wte[token_id] + wpe[position]"
    assert pi["rope"]["supported"] is False
    with pytest.raises(P.PositionError) as rope_exc:
        peng.preview_edit({"edit": {"kind": "use_rope", "value": False}})
    assert rope_exc.value.details.get("reason") == "unsupported_model_policy"

    # Fused slice weight edit changes only q slice; undo restores exact tensor.
    we = Wt.Weights(s)
    base = m.W["transformer.h.0.attn.c_attn.weight"].clone()
    pv = we.preview_patch("scale", {"names": ["transformer.h.0.attn.c_attn.weight[q]"], "factor": 2.0}, measure=True)
    assert pv["patch"]["details"]["fused_slice"]["slice"] == "q"
    assert pv["effect"]["measured"] is True
    res = we.apply_patch("scale", {"names": ["transformer.h.0.attn.c_attn.weight[q]"], "factor": 2.0}, measure=True)
    assert res["changed"] is True
    d = meta["d"]
    assert torch.allclose(m.W["transformer.h.0.attn.c_attn.weight"][:, :d], base[:, :d] * 2.0)
    assert torch.equal(m.W["transformer.h.0.attn.c_attn.weight"][:, d:], base[:, d:])
    we.undo()
    assert torch.equal(m.W["transformer.h.0.attn.c_attn.weight"], base)

    # Surgery graph rope controls are rejected with reason; identity graph remains valid.
    from lab import surgery as S
    with pytest.raises(S.SurgeryError) as sexc:
        S.normalize_graph(m, {"slots": [{"source": 0, "rope": "on"}]})
    assert sexc.value.details.get("reason") == "rope_controls_disabled"
    g = S.normalize_graph(m, {"slots": [{"source": 0}]})
    assert g["slots"][0]["rope"] == "inherit"
