"""The parameter and compute figures in architecture() match sums over the model's own tensors."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab import builder as B  # noqa: E402
from lab.registry import LocalModelRegistry  # noqa: E402


def _build(tmp_path, preset, **spec):
    store = B.BuiltModelStore(tmp_path)
    made = B.create_from_request(store, {"preset": preset, "spec": {"name": "counts", **spec}})
    registry = LocalModelRegistry(roots=[store.path_for(made["model_id"]).parent])
    return registry.load_by_id(made["model_id"])[0]


def _size(model, *parts):
    return sum(v.numel() for k, v in model.W.items() if any(p in k for p in parts))


def _layer_sums(model, prefix):
    sums = {
        "attention": _size(model, ".self_attn.", ".attn."),
        "mlp": _size(model, ".mlp.", ".moe."),
        "norms": _size(model, "layernorm.", ".ln_1.", ".ln_2."),
    }
    every = sum(v.numel() for k, v in model.W.items() if k.startswith(prefix))
    assert sum(sums.values()) == every, "a layer tensor was left out of the independent sums"
    return sums, every


def _check_counts(model, layers):
    arch = model.architecture()
    p = arch["params"]
    sums, all_layers = _layer_sums(model, "model.layers.")
    for name, total in sums.items():
        assert p[f"{name}_per_layer"] == pytest.approx(total / layers, rel=1e-12), name
    assert p["per_layer"] == pytest.approx(all_layers / layers, rel=1e-12)
    assert p["all_layers"] == all_layers
    assert p["embedding"] == _size(model, "embed_tokens.")
    assert p["unembedding"] == _size(model, "lm_head.")
    assert p["final_norm"] == _size(model, "model.norm.")
    total = sum(v.numel() for v in model.W.values())
    assert p["total"] == total
    assert p["embedding"] + p["unembedding"] + p["all_layers"] + p["final_norm"] == total
    assert arch["flops_per_token"] == 2 * (all_layers + arch["vocab"] * arch["d_model"])
    return p


@pytest.mark.parametrize("tied", [True, False])
def test_each_layer_is_counted_once(tmp_path, tied):
    p = _check_counts(_build(tmp_path, "llama_2l_byte", num_hidden_layers=3, tie_word_embeddings=tied), 3)
    assert p["layers_equal"] is True
    assert (p["unembedding"] == 0) is tied


def test_unequal_layers_are_averaged_without_truncation(tmp_path):
    # The last of three layers is a set of experts, so the MLP sizes differ.
    model = _build(tmp_path, "llama_2l_moe", num_hidden_layers=3, moe_enabled=True, moe_layers="last")
    p = _check_counts(model, 3)
    assert p["layers_equal"] is False
    assert p["mlp_per_layer"] != int(p["mlp_per_layer"]), "the fixture should give a fractional average"


def test_gpt2_totals_stay_exact(tmp_path):
    model = _build(tmp_path, "gpt2_2l_byte", num_hidden_layers=3, family="gpt2", norm_type="layernorm",
                   activation="gelu_new", position_scheme="learned_absolute_table")
    arch = model.architecture()
    p = arch["params"]
    sums, all_layers = _layer_sums(model, "transformer.h.")
    for name, total in sums.items():
        assert p[f"{name}_per_layer"] * 3 == total, name
    assert p["per_layer"] * 3 == p["all_layers"] == all_layers
    assert p["embedding"] == _size(model, "wte.")
    assert p["position_embedding"] == _size(model, "wpe.")
    assert p["final_norm"] == _size(model, "ln_f.")
    assert p["embedding"] + p["position_embedding"] + p["all_layers"] + p["final_norm"] == p["total"]
    assert p["total"] == sum(v.numel() for v in model.W.values())
    assert arch["flops_per_token"] == 2 * (all_layers + arch["vocab"] * arch["d_model"])
