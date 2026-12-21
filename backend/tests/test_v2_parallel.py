"""Focused checks for ticket 57: real-tensor DP/TP/PP parity, bubbles and batch isolation."""
from __future__ import annotations

import threading
from pathlib import Path

import pytest
import torch

from lab import parallel as P
from lab import runtime as R


def test_data_parallel_parity_uneven_shards_and_weighted_gradients():
    res = P.data_parallel_experiment({"batch": 5, "seq_len": 6, "vocab": 24,
                                      "hidden": 12, "seed": 57})
    assert res["mode"] == "data" and res["ranks"] == 2
    assert res["parity"]["verified"] is True
    assert res["gathered_outputs"]["shape"] == [5, 6, 24]
    out_p = res["gathered_outputs"]["parity_vs_reference"]
    grad_p = res["gradients"]["weighted_all_reduce"]["parity_vs_reference"]
    assert out_p["allclose"] and grad_p["allclose"]
    assert out_p["max_abs_diff"] < 1e-5 and grad_p["max_abs_diff"] < 1e-5
    # Uneven batch shards and different valid counts on each rank.
    shards = [r["batch_rows"] for r in res["ranks_detail"]]
    assert shards == [3, 2] and shards[0] != shards[1]
    weights = [r["valid_tokens"] for r in res["ranks_detail"]]
    assert weights[0] != weights[1]
    assert res["gradients"]["weighted_all_reduce"]["summed_valid_tokens"] == res["valid_tokens_total"]
    naive = res["gradients"]["naive_equal_rank_average"]["parity_vs_reference"]
    assert naive["allclose"] is False and naive["max_abs_diff"] > 1e-3
    # Derived communication bytes and storage placements.
    assert res["communication"]["payload_bytes_total"] > 0
    assert all(c["payload_bytes"] > 0 for c in res["collectives"])
    assert res["storage"]["parameters"]["placement"] == "replicated"
    assert res["storage"]["input_batch"]["placement"] == "partitioned"
    assert res["storage"]["parameters"]["total_bytes"] == 2 * res["storage"]["parameters"]["per_rank_bytes"]
    assert res["timeline"]["kind"] == "simulated"
    with pytest.raises(P.ParallelError) as exc:
        P.data_parallel_experiment({"batch": 5, "ranks": 3})
    assert exc.value.code == "unsupported_partition"


def test_tensor_parallel_parity_shards_and_unsupported_partitions():
    res = P.tensor_parallel_experiment({"batch": 2, "seq_len": 4, "hidden": 16,
                                        "ff": 32, "seed": 57})
    assert res["parity"]["verified"] is True
    assert res["output"]["parity_vs_reference"]["allclose"]
    assert res["intermediate"]["parity_vs_reference"]["allclose"]
    assert res["output"]["shape"] == [2, 4, 16]
    for rank in res["ranks_detail"]:
        assert rank["weight_shapes"]["W_up_shard"] == [16, 16]
        assert rank["weight_shapes"]["W_down_shard"] == [16, 16]
        assert rank["activation_h_shape"] == [2, 4, 16]
        assert rank["partial_output_shape"] == [2, 4, 16]
    assert res["storage"]["parameters"]["partitioned_total_bytes"] < res["storage"]["parameters"]["full_single_copy_bytes"] * 2
    assert res["storage"]["parameters"]["saved_vs_data_parallel_replicas_bytes"] > 0
    coll = res["collectives"][0]
    assert coll["kind"] == "all_reduce" and coll["shape"] == [2, 4, 16]
    assert coll["payload_bytes"] == 2 * 4 * 16 * 4
    assert coll["ring_bytes"] == coll["payload_bytes"]
    assert res["timeline"]["kind"] == "simulated"
    for bad in ({"ff": 17}, {"ff": 32, "ranks": 3}, {"ff": 3}):
        with pytest.raises(P.ParallelError) as exc:
            P.tensor_parallel_experiment(bad)
        assert exc.value.code in ("unsupported_partition", "invalid_request", "out_of_bounds")
    with pytest.raises(P.ParallelError) as exc:
        P.tensor_parallel_experiment({"ff": 17})
    assert exc.value.code == "unsupported_partition" and exc.value.status == 400


def test_pipeline_parallel_order_uneven_stages_bubbles_and_transfer_bytes():
    res = P.pipeline_parallel_experiment({"layers": 5, "microbatches": 4, "microbatch_size": 2,
                                          "seq_len": 4, "hidden": 16, "transfer_units": 1, "seed": 57})
    assert res["stage_layers"] == [3, 2]
    assert res["parity"]["verified"] is True
    assert res["output"]["shape"] == [4, 2, 4, 16]
    sched = res["schedule"]
    assert sched["kind"] == "simulated" and sched["unit"] == "simulated_cost_unit"
    assert sched["makespan_units"] > 0 and sched["bubble_units"] > 0
    assert 0.0 < sched["utilization"] < 1.0
    assert sched["busy_units"] == 4 * 5
    assert sched["bubble_units"] == sched["total_stage_time_units"] - sched["busy_units"]
    # Stage order for every microbatch: stage0 ends, transfer elapses, then stage1 starts.
    for mb in sched["microbatches"]:
        assert mb["stage0_end"] <= mb["transfer_end"] <= mb["stage1_start"]
        assert mb["stage1_start"] < mb["stage1_end"]
        assert mb["kind"] == "simulated"
    comp = [e for e in sched["execution_order"] if e["kind"] == "compute"]
    assert {(e["stage"], e["microbatch"]) for e in comp} == {
        (s, m) for s in (0, 1) for m in range(4)
    }
    assert res["communication"]["payload_bytes_total"] == 4 * 2 * 4 * 16 * 4
    assert res["storage"]["parameters"]["per_stage_bytes"][0] > res["storage"]["parameters"]["per_stage_bytes"][1]
    # Explicit uneven stage split and unsupported splits.
    res2 = P.pipeline_parallel_experiment({"layers": 4, "microbatches": 2, "stage_layers": [1, 3]})
    assert res2["stage_layers"] == [1, 3] and res2["parity"]["verified"] is True
    for bad in ({"stage_layers": [1, 1]}, {"stage_layers": [5, 0]},
                {"layers": 2, "stage_layers": [2]}, {"ranks": 3}):
        with pytest.raises(P.ParallelError) as exc:
            P.pipeline_parallel_experiment(bad)
        assert exc.value.code == "unsupported_partition"


def test_continuous_batch_rng_and_cache_isolation_cancellation_and_costs():
    prompt = [3, 17, 41]
    # Reference: request A alone for four decode rounds.
    alone = P.batch_reset({"seed": 57, "model_seed": 57})
    alone.add_request({"prompt_tokens": prompt, "max_new_tokens": 4, "seed": 11})
    alone_res = alone.step({"steps": 4})["rounds"]
    alone_final = alone.public()["requests"][0]
    assert alone_final["status"] == "finished" and alone_final["stop_reason"] == "length"
    assert alone_final["generated_tokens"] == [g["token"] for r in alone_res for g in r["generated"]]

    cb = P.batch_reset({"seed": 57, "model_seed": 57})
    a = cb.add_request({"prompt_tokens": prompt, "max_new_tokens": 4, "seed": 11, "label": "A"})
    b = cb.add_request({"prompt_tokens": [1, 2, 3, 4, 5], "max_new_tokens": 6, "seed": 99, "label": "B"})
    st = cb.public()
    a_pub, b_pub = st["requests"]
    assert a["status"] == "active" and b["status"] == "active"
    assert a_pub["cache"]["owner_id"] == a["request_id"]
    assert b_pub["cache"]["owner_id"] == b["request_id"]
    assert a_pub["cache"]["measured_bytes"] > 0 and b_pub["cache"]["measured_bytes"] > a_pub["cache"]["measured_bytes"]
    assert a_pub["seed"] == 11 and b_pub["seed"] == 99

    cb.step({"steps": 1})
    mid = cb.public()
    ma, mb = mid["requests"]
    a_cache_before = ma["cache"]["measured_bytes"]
    b_cache_before = mb["cache"]["measured_bytes"]
    assert ma["generated_count"] == 1 and mb["generated_count"] == 1
    # Static padded batch cost vs continuous slots on the same requests.
    pc = mid["costs"]["padding_cost"]
    assert pc["batch_size"] == 2
    assert pc["continuous_token_slots"] == mid["steps"][0]["token_slots"]
    assert pc["static_padded_token_slots"] == 2 * 6 * 11
    assert pc["wasted_padding_slots"] > 0 and pc["padding_ratio"] > 1.0
    assert pc["kind"] == "simulated/derived"
    assert pc["continuous_peak_measured_cache_bytes"] >= a_cache_before + b_cache_before

    # Cancel B: only B's cache is released; A cache/tokens/RNG untouched.
    cancelled = cb.cancel({"request_id": b["request_id"]})
    info = cancelled["cancel"]
    assert info["released_cache_bytes"] == b_cache_before
    assert info["remaining_active_ids"] == [a["request_id"]]
    assert info["remaining_active_cache_bytes"] == a_cache_before
    after_cancel = cb.public()
    ca, cb_req = after_cancel["requests"]
    assert ca["status"] == "active" and ca["cache"]["measured_bytes"] == a_cache_before
    assert ca["generated_tokens"] == ma["generated_tokens"]
    assert ca["rng"] == ma["rng"]
    assert cb_req["status"] == "cancelled" and cb_req["cache"]["measured_bytes"] == 0
    assert cb_req["generated_tokens"] == mb["generated_tokens"]
    # Idempotent second cancel and no further decode of the cancelled request.
    assert cb.cancel({"request_id": b["request_id"]})["cancel"]["already_cancelled"] is True
    cb.step({"steps": 3})
    final = cb.public()
    fa, fb = final["requests"]
    assert fa["status"] == "finished" and fa["stop_reason"] == "length"
    assert fa["cache"]["measured_bytes"] == 0 and fa["cache"]["live"] is False
    assert fa["generated_tokens"] == alone_final["generated_tokens"]
    assert fa["rng"]["draws"] == alone_final["rng"]["draws"] == 4
    assert fa["rng"]["state_sha256_prefix"] == alone_final["rng"]["state_sha256_prefix"]
    assert fb["status"] == "cancelled" and fb["generated_tokens"] == mb["generated_tokens"]
    assert fb["cache"]["measured_bytes"] == 0

    # Stopped sequence at an explicit stop token using greedy sampling (no RNG draw).
    model = P.TinyCausalLM(57)
    logits, _, _ = model.prefill(prompt)
    stop_tok = int(logits[-1].argmax().item())
    cb_stop = P.batch_reset({"seed": 57, "model_seed": 57})
    cb_stop.add_request({"prompt_tokens": prompt, "max_new_tokens": 5, "seed": 5,
                         "sample_mode": "greedy", "stop_token": stop_tok})
    rec = cb_stop.step({"steps": 1})["rounds"][0]["generated"][0]
    stopped = cb_stop.public()["requests"][0]
    assert rec["finished"] is True and rec["stop_reason"] == "stop_token"
    assert stopped["status"] == "finished" and stopped["stop_reason"] == "stop_token"
    assert stopped["generated_tokens"] == [stop_tok]
    assert stopped["cache"]["measured_bytes"] == 0 and stopped["cache"]["live"] is False
    assert stopped["cache_peak_bytes"] > 0


def test_manual_barrier_mode_and_unbounded_queue_rejection():
    cb = P.batch_reset({"manual_barriers": True})
    r1 = cb.add_request({"prompt_length": 3, "max_new_tokens": 2, "seed": 10})
    assert r1["status"] == "queued" and r1["admission"] is None
    assert cb.public()["queued_ids"] == [r1["request_id"]]
    assert cb.public()["requests"][0]["cache"]["measured_bytes"] == 0
    with pytest.raises(P.ParallelError) as exc:
        cb.step({})
    assert exc.value.code == "barrier_required" and exc.value.status == 409
    bar = cb.barrier({})
    admitted = bar["barrier"]["admitted"]
    assert len(admitted) == 1 and admitted[0]["request_id"] == r1["request_id"]
    assert admitted[0]["cache_bytes"] > 0
    assert bar["barrier"]["manual"] is True and bar["barrier"]["manual_barriers_mode"] is True
    assert cb.public()["active_ids"] == [r1["request_id"]]
    assert cb.step({"steps": 1})["rounds"][0]["requests_decoded"] == 1
    # Bounds: unknown request and oversized prompt/tokens rejected.
    with pytest.raises(P.ParallelError) as exc:
        cb.cancel({"request_id": "req-9999"})
    assert exc.value.code == "request_not_found" and exc.value.status == 404
    with pytest.raises(P.ParallelError) as exc:
        cb.add_request({"prompt_tokens": [999]})
    assert exc.value.code == "invalid_request"
    with pytest.raises(P.ParallelError) as exc:
        cb.add_request({"max_new_tokens": 17})
    assert exc.value.code == "invalid_request"


class _FakeRT:
    def __init__(self):
        self.model = None
        self.tok = None
        self.model_state = "unloaded"
        self.model_revision = 4
        self.model_id = "mini-parallel-model"
        self.model_info = {}


class _FakeWS:
    def __init__(self):
        self.id = "ws-parallel-1234567890abcd"
        self.runtime = _FakeRT()
        self.model_lock = threading.RLock()
        self.workspace_dir = Path("/tmp/opencode/parallel-test")


def test_runtime_manager_binds_and_invalidates_parallel_and_batch_state():
    ws = _FakeWS()
    mgr = R.get_manager(ws)
    st0 = mgr.state(ws)
    assert st0["parallel"] is None and st0["batch"] is None
    out = mgr._parallel_run(ws, {"mode": "pipeline", "layers": 4, "microbatches": 2})
    assert out["parallel"]["mode"] == "pipeline" and out["parallel"]["parity"]["verified"]
    assert out["parallel_result"]["model_revision"] == 4
    assert out["parallel"]["model_id"] == "mini-parallel-model"
    req = mgr._batch_request(ws, {"prompt_length": 3, "max_new_tokens": 2, "seed": 7})
    assert req["batch"]["requests"][0]["status"] == "active"
    step = mgr._batch_step(ws, {"steps": 1})
    assert step["batch_result"]["steps_executed"] == 1
    assert step["batch"]["requests"][0]["generated_count"] == 1
    barrier = mgr._batch_barrier(ws, {})
    assert barrier["barrier"]["manual"] is True
    cancel = mgr._batch_cancel(ws, {"request_id": step["batch"]["requests"][0]["id"]})
    assert cancel["cancel"]["released_cache_bytes"] > 0
    # Reset clears volatile parallel/batch results.
    cleared = mgr._reset_all(ws, {})
    assert cleared["parallel"] is None and cleared["batch"] is None
    # Repopulate, then a model revision change invalidates and releases both.
    mgr._parallel_run(ws, {"mode": "tensor", "ff": 16})
    mgr._batch_request(ws, {"prompt_length": 2, "max_new_tokens": 1, "seed": 8})
    assert mgr._state_locked(ws)["parallel"] is not None
    assert mgr._state_locked(ws)["batch"] is not None
    ws.runtime.model_revision = 5
    st2 = mgr.state(ws)
    assert st2["parallel"] is None and st2["batch"] is None
    assert st2["invalidated"]["reason"] == "model_or_workspace_changed"
    assert st2["invalidated"]["previous"]["had_parallel"] is True
    assert st2["invalidated"]["previous"]["had_batch"] is True
    assert st2["model_revision"] == 5
    # Release clears everything too.
    mgr._parallel_run(ws, {"mode": "data", "batch": 4})
    mgr.release_workspace("workspace_closed")
    assert mgr.last_parallel is None and mgr.batch_scheduler is None
