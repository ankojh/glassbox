"""Focused regressions for ticket 32: inspect-before-load local model registry."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab.interfaces import ModelInterface, TokenizerInterface
from lab.registry import LocalModelRegistry, RegistryError

SMOL = Path(__file__).resolve().parent.parent.parent / "models" / "SmolLM2-135M-Instruct"


def _tiny(tmp_path: Path, name: str, *, sharded: bool = False, bad: str | None = None,
          tied: bool = True, family: str = "llama", vocab: int = 49152) -> Path:
    root = tmp_path / name
    root.mkdir(parents=True)
    d, h, hkv, ff = 16, 2, 1, 32
    cfg = {
        "architectures": ["LlamaForCausalLM"] if family == "llama" else ["GPT2LMHeadModel"],
        "model_type": family,
        "is_llama_config": family == "llama",
        "hidden_size": d,
        "num_attention_heads": h,
        "num_key_value_heads": hkv,
        "num_hidden_layers": 1,
        "intermediate_size": ff,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tied,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "attention_bias": False,
        "mlp_bias": False,
    }
    if bad == "huge":
        cfg.update(hidden_size=100000, num_attention_heads=100, num_key_value_heads=20,
                   intermediate_size=400000, num_hidden_layers=100)
    if bad == "bad_special":
        cfg["eos_token_id"] = 999999
    (root / "config.json").write_text(json.dumps(cfg))
    shutil.copy(SMOL / "tokenizer.json", root / "tokenizer.json")
    if bad == "bad_tokenizer":
        tok = json.loads((root / "tokenizer.json").read_text())
        tok["model"]["merges"][0] = "malformed merge rule with words"
        (root / "tokenizer.json").write_text(json.dumps(tok))
    torch.manual_seed(7)
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d).to(torch.bfloat16),
        "model.norm.weight": torch.randn(d).to(torch.bfloat16),
    }
    if not tied:
        sd["lm_head.weight"] = torch.randn(vocab, d).to(torch.bfloat16)
    if bad == "tie_conflict" and tied:
        sd["lm_head.weight"] = torch.randn(vocab, d).to(torch.bfloat16)
    p = "model.layers.0."
    sd[p + "input_layernorm.weight"] = torch.randn(d).to(torch.bfloat16)
    sd[p + "post_attention_layernorm.weight"] = torch.randn(d).to(torch.bfloat16)
    for part, shape in (
        ("self_attn.q_proj", (d, d)),
        ("self_attn.k_proj", (hkv * (d // h), d)),
        ("self_attn.v_proj", (hkv * (d // h), d)),
        ("self_attn.o_proj", (d, d)),
        ("mlp.gate_proj", (ff, d)),
        ("mlp.up_proj", (ff, d)),
        ("mlp.down_proj", (d, ff)),
    ):
        sd[p + part + ".weight"] = (torch.randn(*shape) / d ** 0.5).to(torch.bfloat16)
    if bad == "shape":
        sd[p + "self_attn.q_proj.weight"] = torch.randn(d + 1, d).to(torch.bfloat16)
    if bad == "dtype":
        sd["model.norm.weight"] = torch.randn(d).to(torch.int8)
    if bad == "partial":
        (root / "model.safetensors").write_bytes(b"\x00" * 16)
        return root
    if sharded:
        names = sorted(sd)
        half = len(names) // 2
        shards = {
            "model-00001-of-00002.safetensors": names[:half],
            "model-00002-of-00002.safetensors": names[half:],
        }
        weight_map = {}
        for shard, keys in shards.items():
            save_file({k: sd[k] for k in keys}, str(root / shard))
            weight_map.update({k: shard for k in keys})
        (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
        if bad == "missing_shard":
            (root / "model-00002-of-00002.safetensors").unlink()
    else:
        save_file(sd, str(root / "model.safetensors"))
    return root


def _reasons(registry: LocalModelRegistry, model_id: str) -> list[str]:
    info = registry.inspect_id(model_id)
    assert info is not None
    return [r["code"] for r in info["reasons"]]


def test_validation_rejects_bad_local_checkpoints_before_load(tmp_path, monkeypatch):
    _tiny(tmp_path, "good")
    _tiny(tmp_path, "sharded", sharded=True)
    _tiny(tmp_path, "missing-shard", sharded=True, bad="missing_shard")
    _tiny(tmp_path, "missing-weights", bad="partial")
    _tiny(tmp_path, "shape", bad="shape")
    _tiny(tmp_path, "gpt2", family="gpt2")
    _tiny(tmp_path, "tie", bad="tie_conflict")
    _tiny(tmp_path, "dtype", bad="dtype")
    _tiny(tmp_path, "special", bad="bad_special")
    _tiny(tmp_path, "tokenizer", bad="bad_tokenizer")
    _tiny(tmp_path, "huge", bad="huge")
    reg = LocalModelRegistry(roots=[tmp_path])
    assert reg.inspect_id("good")["compatible"] is True
    assert reg.inspect_id("sharded")["compatible"] is True
    assert "missing_shard" in _reasons(reg, "missing-shard")
    assert "invalid_safetensors" in _reasons(reg, "missing-weights")
    assert "shape_mismatch" in _reasons(reg, "shape")
    assert "unsupported_family" in _reasons(reg, "gpt2")
    assert "tied_head_conflict" in _reasons(reg, "tie")
    assert "unsupported_dtype" in _reasons(reg, "dtype")
    assert "invalid_special_id" in _reasons(reg, "special")
    assert "invalid_tokenizer" in _reasons(reg, "tokenizer")
    assert "allocation_limit" in _reasons(reg, "huge")
    monkeypatch.setenv("LAB_MODEL_MAX_ALLOC_BYTES", "1000")
    assert "allocation_limit" in _reasons(reg, "good")
    monkeypatch.delenv("LAB_MODEL_MAX_ALLOC_BYTES")
    with pytest.raises(RegistryError) as exc:
        reg.load_by_id("shape")
    assert exc.value.status == 409 and exc.value.details["reason"] == "shape_mismatch"


def test_registry_contract_sharded_load_and_checkpoint_immutability(tmp_path):
    good = _tiny(tmp_path, "good")
    sharded = _tiny(tmp_path, "sharded", sharded=True)
    before = hashlib.sha256((good / "model.safetensors").read_bytes()).hexdigest()
    reg = LocalModelRegistry(roots=[tmp_path])
    info = reg.inspect_id("good")
    assert info is not None and info["compatible"] and info["offline"] is True
    assert set(info["capabilities"]) >= {
        "configuration", "shapes", "weights", "graph_operations", "cache",
        "edits", "gradients", "modality", "stop_policy", "tokenizer",
    }
    m1, tok1, public = reg.load_by_id("good")
    m2, tok2, _ = reg.load_by_id("sharded")
    assert isinstance(m1, ModelInterface) and isinstance(tok1, TokenizerInterface)
    assert public["id"] == "good" and m1.model_fingerprint
    ids = torch.tensor([[10, 20, 30]])
    pos = torch.arange(3)
    with torch.no_grad():
        a = m1.forward(ids, pos, logits="all")
        b = m2.forward(ids, pos, logits="all")
    assert torch.equal(a.logits, b.logits)
    # Editing the loaded model's original/W tensors never changes checkpoint files.
    m1.W["model.norm.weight"].add_(1.0)
    m1.original["model.norm.weight"].add_(1.0)
    after = hashlib.sha256((good / "model.safetensors").read_bytes()).hexdigest()
    assert after == before
