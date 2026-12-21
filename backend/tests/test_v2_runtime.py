"""Focused checks for ticket 56: tiled/dense parity, storage accounting, precision overflow and invalidation."""
from __future__ import annotations

import copy
import math
import threading
from pathlib import Path

import pytest
import torch

from lab import runtime as R


def test_tiled_dense_parity_uneven_blocks_masks_and_masked_rows():
    for dtype in ("float32", "float64", "float16", "bfloat16"):
        q, k, v = R._make_qkv(2, 4, 13, 64, dtype, seed=11)
        mask = R.make_attention_mask(
            2, 13, "causal_key_visible",
            [[(j % 3) != 0 for j in range(13)], [True] * 13],
            masked_rows=[2, 7],
        )
        blocks = R._parse_blocks(13, 7, [3, 4, 6])
        assert [b[2] for b in blocks] == [3, 4, 6] and blocks[-1][1] == 13
        scale = 1.0 / math.sqrt(16)
        dense, _pattern = R.dense_attention(q, k, v, mask, scale)
        tiled, trace = R.tiled_online_softmax(
            q, k, v, mask, scale, blocks,
            trace_rows=[(0, 0, 0), (0, 0, 2), (1, 3, 12)],
        )
        parity = R._parity(tiled, dense, dtype)
        assert parity["all_finite"] and parity["allclose"], (dtype, parity)
        limit = 1e-5 if dtype == "float32" else (1e-12 if dtype == "float64" else None)
        if limit is not None:
            assert parity["max_abs_diff"] < limit
        for out in (dense, tiled):
            mz = R._mask_zeros_per_backend(out, mask)
            assert mz["fully_masked_rows"] == 5
            assert mz["masked_rows_all_zero"] and mz["all_finite"]
        # masked row trace: l stays 0, normalization undefined, output is zero
        masked = next(r for r in trace["rows"] if r["batch"] == 0 and r["query"] == 2)
        assert masked["fully_masked_row"] is True
        assert masked["final"]["running_sum"] == 0.0
        assert masked["final"]["normalization_factor"] is None
        assert all(b["block_all_masked"] and b["running_max"] is None and b["block_sum"] == 0.0
                   for b in masked["blocks"])
        # valid row trace: block ranges, non-decreasing running max/sum, normalization = 1/l
        valid = next(r for r in trace["rows"] if r["batch"] == 1 and r["head"] == 3 and r["query"] == 12)
        assert [(b["key_start"], b["key_end"], b["block_size"]) for b in valid["blocks"]] == [
            (0, 3, 3), (3, 7, 4), (7, 13, 6)
        ]
        prev_sum = -1.0
        prev_max = None
        for b in valid["blocks"]:
            assert b["running_sum"] >= prev_sum
            prev_sum = b["running_sum"]
            if b["running_max"] is not None:
                if prev_max is not None:
                    assert b["running_max"] >= prev_max
                prev_max = b["running_max"]
        fin = valid["final"]
        assert math.isclose(fin["normalization_factor"], 1.0 / fin["running_sum"], rel_tol=1e-9)
        assert math.isclose(valid["blocks"][-1]["running_sum"], fin["running_sum"], rel_tol=1e-9)
    # fixed tile with a shorter final (uneven) block
    q, k, v = R._make_qkv(1, 4, 13, 64, "float32", seed=5)
    mask = R.make_attention_mask(1, 13, "causal")
    blocks2 = R._parse_blocks(13, 5, None)
    assert [b[2] for b in blocks2] == [5, 5, 3]
    dense, _ = R.dense_attention(q, k, v, mask, 0.25)
    tiled2, _ = R.tiled_online_softmax(q, k, v, mask, 0.25, blocks2)
    assert R._parity(tiled2, dense, "float32")["allclose"]
    # full case including optimized backend verification when present
    res = R._run_attention_case({
        "batch": 1, "heads": 4, "context": 13, "width": 64, "dtype": "float32",
        "seed": 7, "tile_size": 5, "block_sizes": [3, 4, 6], "mask_mode": "causal",
        "key_visible": None, "masked_rows": [4],
    }, repeats=1, include_trace=True)
    assert res["verified"] is True and res["masked_rows_zero_output"] is True
    assert res["mask"]["fully_masked_row_count"] == 1
    assert res["optimized"]["available"] is True
    assert res["optimized"]["verified"] is True and res["optimized"]["reason"] == "verified"
    assert res["parity_optimized_vs_dense"]["allclose"] is True


class _MiniKV:
    def __init__(self):
        self.K = [torch.zeros(1, 3, 3)]
        self.V = [torch.zeros(1, 3, 3)]
        self.meta = [{}, {}, {}]
        self.hits = 2
        self.misses = 1

    def nbytes(self):
        return sum(int(t.numel() * t.element_size()) for t in self.K + self.V)


class _MiniSession:
    def __init__(self):
        self.cache = _MiniKV()


class _MiniModel:
    def __init__(self, layers=1):
        self.W = {
            "model.embed_tokens.weight": torch.zeros(4, 3),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(5, 3),
            "model.layers.0.mlp.up_proj.weight": torch.zeros(7, 3),
        }
        self.L, self.d, self.H, self.Hkv, self.dh, self.ff, self.V = layers, 3, 1, 1, 3, 7, 4
        self.version = 0

    def order(self):
        return list(range(self.L))

    def param_count(self):
        return sum(int(t.numel()) for t in self.W.values())


def test_storage_accounting_and_unsupported_dtype():
    model = _MiniModel()
    params = R.parameter_report(model)
    expected_elems = 12 + 15 + 21
    assert params["measured"] == {"bytes": expected_elems * 4, "kind": "measured",
                                  "source": params["measured"]["source"]}
    assert params["logical"] == {"bytes": expected_elems * 4, "kind": "logical", "basis": "sum(numel) × 4 bytes"}
    assert params["derived"]["measured_equals_logical"] is True
    assert params["groups"]["embedding"]["measured_bytes"] == 12 * 4
    assert params["groups"]["attention"]["measured_bytes"] == 15 * 4
    assert params["groups"]["mlp"]["measured_bytes"] == 21 * 4
    cache = R.cache_report(model, _MiniSession(), planned_context=5)
    assert cache["measured"]["bytes"] == 72 and cache["measured"]["slots"] == 3
    assert cache["logical"]["bytes"] == 72 and cache["logical"]["kind"] == "logical"
    assert cache["estimated"]["bytes"] == 24 * 5 and cache["estimated"]["kind"] == "estimated"
    act = R.activation_report(model, batch=1, seq_len=8)
    assert act["estimated"]["kind"] == "estimated" and act["estimated"]["prefill_peak_bytes"] > 0
    assert act["logical"]["kind"] == "logical"
    assert act["measured_captured_bytes"] is None
    opt = R.optimizer_report(model)
    assert opt["measured"]["bytes"] is None and opt["measured"]["kind"] == "not materialized"
    assert opt["estimated"]["bytes"] == expected_elems * 2 * 4
    assert opt["logical"]["bytes"] == expected_elems * 2 * 4
    with pytest.raises(R.RuntimeLabError) as exc:
        R._dtype_name({"dtype": "int8"})
    assert exc.value.code == "unsupported_dtype" and exc.value.status == 400
    assert exc.value.details["reason"] == "unsupported_dtype"
    for name in R.DTYPE_NAMES:
        check = R.verify_dtype_runtime(name, force=True)
        assert check["verified"] is True, (name, check)


class _FakeRT:
    def __init__(self, model):
        self.model = model
        self.tok = object()
        self.model_state = "loaded"
        self.model_revision = 3
        self.model_id = "mini-probe-model"
        self.model_info = {}


class _FakeWS:
    def __init__(self, model):
        self.id = "ws-runtime-1234567890abcd"
        self.runtime = _FakeRT(model)
        self.model_lock = threading.RLock()
        self.workspace_dir = Path("/tmp/opencode/ws-runtime-test")


def _precision_model():
    g = torch.Generator().manual_seed(77)
    m = _MiniModel()
    m.W = {
        "a.w1": torch.randn(32, 16, generator=g, dtype=torch.float32),
        "b.w2": torch.randn(8, 32, generator=g, dtype=torch.float32),
    }
    return m


def test_precision_paths_nonfinite_gradients_invalidation_and_release():
    model = _precision_model()
    active_before = {k: v.clone() for k, v in model.W.items()}
    ws = _FakeWS(model)
    mgr = R.get_manager(ws)
    st = mgr.state(ws)
    paths = {p["id"]: p for p in st["precision_paths"]}
    assert paths["full_fp32"]["verified"] and paths["full_fp32"]["loss_scaling_verified"]
    assert paths["fp16_lowp"]["verified"] and paths["fp16_lowp"]["overflow_handling_verified"]
    assert st["binding"]["model_revision"] == 3 and st["model_revision"] == 3

    # Unverified path must be refused even if listed (verified-only controls).
    mgr.precision_paths = copy.deepcopy(mgr.precision_paths)
    for p in mgr.precision_paths:
        if p["id"] == "bf16_lowp":
            p["verified"] = False
            p["reason"] = "simulated_unverified"
    with pytest.raises(R.RuntimeLabError) as exc:
        mgr._precision_run(ws, {"path_id": "bf16_lowp"})
    assert exc.value.code == "unverified_path" and exc.value.status == 409
    assert exc.value.details["reason"] == "unverified_path"

    out = mgr._precision_run(ws, {
        "path_id": "fp16_lowp", "loss_scale": 1024.0, "auto_loss_scale": True,
        "steps": 3, "lr": 0.01, "optimizer": "adamw", "inject_nonfinite_step": 0,
        "inject_nonfinite_kind": "nan", "seed": 123,
    })
    res = out["precision_result"]
    steps = res["steps"]
    assert [s["overflow_detected"] for s in steps] == [True, False, False]
    assert steps[0]["action"] == "skip_optimizer_step" and steps[0]["param_changed"] is False
    assert steps[0]["param_digest_before"] == steps[0]["param_digest_after"]
    assert steps[0]["injected_nonfinite_diagnostic"] is True
    assert steps[0]["loss_scale_before"] == 1024.0 and steps[0]["loss_scale_after"] == 512.0
    assert steps[1]["action"] == "optimizer_step" and steps[1]["param_changed"] is True
    assert steps[2]["action"] == "optimizer_step" and steps[2]["loss_scale_after"] == 1024.0
    assert steps[-1]["optimizer_state_measured_bytes"] > 0
    assert res["summary"]["skipped_steps"] == 1 and res["summary"]["overflow_events"] == 1
    assert res["summary"]["optimizer_steps_executed"] == 2
    assert res["storage"]["active_model_unchanged"] is True
    # active model weights were cloned for the probe and never mutated
    for k, v in active_before.items():
        assert torch.equal(model.W[k], v)
    # binding invalidation on weight/version change releases volatile results
    model.version += 1
    st2 = mgr.state(ws)
    assert st2["precision"] is None and st2["attention"] is None
    assert st2["invalidated"]["reason"] == "model_or_workspace_changed"
    mgr.release_workspace("workspace_closed")
    assert mgr.precision_paths is None and mgr.binding is None
