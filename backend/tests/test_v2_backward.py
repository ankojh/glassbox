"""Focused checks for ticket 44: real pausable reverse computation, local VJPs,
tied-row / repeated-slot accumulation, gradient edits and graph release."""
from __future__ import annotations

import copy
import gc
import json
import math
import weakref
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lab import backward as B
from lab import loss as L
from lab.model import Model


class _Tok:
    eos_id = 0
    special: dict = {}

    def __init__(self, vocab: int = 11):
        self.size = vocab
        self._raw_json = {"test": "tiny-v2-backward"}

    def piece(self, i):
        return str(i)

    def text(self, i):
        return str(i)

    def encode(self, text):
        return [(ord(c) % 10) + 1 for c in text] or [1]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)

    def info(self, i):
        return {"id": int(i), "text": str(i), "piece": str(i)}


def _model(root: Path, *, tied: bool = True, layers: int = 1, d: int = 8, h: int = 2,
           hkv: int = 1, dh: int = 4, ff: int = 12, vocab: int = 11, seed: int = 7) -> Model:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = {
        "hidden_size": d, "num_attention_heads": h, "num_key_value_heads": hkv,
        "num_hidden_layers": layers, "intermediate_size": ff, "vocab_size": vocab,
        "tie_word_embeddings": tied, "hidden_act": "silu", "rope_theta": 10000.0,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.ones(d),
    }
    if not tied:
        sd["lm_head.weight"] = torch.randn(vocab, d)
    for i in range(layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.ones(d)
        sd[p + "post_attention_layernorm.weight"] = torch.ones(d)
        for name, shape in (
            ("self_attn.q_proj", (d, d)),
            ("self_attn.k_proj", (hkv * dh, d)),
            ("self_attn.v_proj", (hkv * dh, d)),
            ("self_attn.o_proj", (d, d)),
            ("mlp.gate_proj", (ff, d)),
            ("mlp.up_proj", (ff, d)),
            ("mlp.down_proj", (d, ff)),
        ):
            sd[p + name + ".weight"] = torch.randn(*shape) * 0.2
    save_file(sd, str(root / "model.safetensors"))
    return Model(root)


def _batch(tok, rows):
    """rows: list of (ids, labels, loss_mask, segment_ids). All rows same length."""
    L_ = len(rows[0][0])
    exs = []
    for ids, labels, mask, seg in rows:
        roles = ["user" if s >= 0 else "padding" for s in seg]
        exs.append({
            "input_ids": list(ids), "labels": list(labels), "loss_mask": list(mask),
            "attention_mask": [s >= 0 for s in seg], "visible_keys": [s >= 0 for s in seg],
            "position_ids": [max(0, i) if s >= 0 else 0 for i, s in enumerate(seg)],
            "segment_ids": list(seg), "roles": roles,
        })
    return {
        "input_ids": [e["input_ids"] for e in exs],
        "labels": [e["labels"] for e in exs],
        "loss_mask": [e["loss_mask"] for e in exs],
        "attention_mask": [e["attention_mask"] for e in exs],
        "visible_keys": [e["visible_keys"] for e in exs],
        "position_ids": [e["position_ids"] for e in exs],
        "segment_ids": [e["segment_ids"] for e in exs],
        "roles": [e["roles"] for e in exs],
        "examples": [{k: e[k] for k in ("segment_ids", "labels", "loss_mask", "attention_mask",
                                        "visible_keys", "position_ids", "roles")} for e in exs],
        "supervised_count": int(sum(sum(1 for x, m in zip(e["labels"], e["loss_mask"]) if x >= 0 and m) for e in exs)),
        "supervised_counts": [int(sum(1 for x, m in zip(e["labels"], e["loss_mask"]) if x >= 0 and m)) for e in exs],
    }


class _Store:
    def __init__(self, plan: dict):
        self.plan = plan
        self.revision = int(plan["revision"])
        self.binding_fingerprint = plan["binding_fingerprint"]

    def view_plan(self, *args, **kwargs):
        return copy.deepcopy(self.plan)


def _plan(tok, batch, *, plan_id="bt-test", revision=1, binding="bf-test"):
    fp = B.BATCHMOD._active_tokenizer_fingerprint(tok)[0]
    return {
        "plan_id": plan_id, "revision": revision, "binding_fingerprint": binding,
        "stale": False, "preview": batch, "config": {},
        "binding": {"tokenizer": {"fingerprint": fp, "source": "active"},
                    "dataset": {"dataset_id": "unit-test"}},
    }


def _start(mgr, model, tok, batch, **extra):
    plan = _plan(tok, batch)
    body = {
        "plan_id": plan["plan_id"], "expected_plan_revision": plan["revision"],
        "expected_binding_fingerprint": plan["binding_fingerprint"],
        "expected_model_revision": 1, "objective": "auto", "mode": "eval",
    }
    body.update(extra)
    return mgr.start(body, model=model, tok=tok, model_revision=1, model_id="tiny",
                     model_info={}, corpus_store=None, vocab_store=None,
                     batch_store=_Store(plan))


def _live_snapshot(model):
    return (
        {k: v.detach().clone() for k, v in model.W.items()},
        {k: bool(v.requires_grad) for k, v in model.W.items()},
        {k: (None if v.grad is None else v.grad.detach().clone()) for k, v in model.W.items()},
        torch.get_rng_state().clone(),
        int(getattr(model, "version", 0)),
    )


def _assert_live_same(model, snap):
    w0, rg0, g0, rng0, ver0 = snap
    assert all(torch.equal(model.W[k], w0[k]) for k in w0)
    assert {k: bool(v.requires_grad) for k, v in model.W.items()} == rg0
    assert all((model.W[k].grad is None and g0[k] is None) or
               (model.W[k].grad is not None and torch.equal(model.W[k].grad, g0[k]))
               for k in w0)
    assert torch.equal(torch.get_rng_state(), rng0)
    assert int(getattr(model, "version", 0)) == ver0


def _run_all(mgr, trace_id):
    sess = mgr.get(trace_id)
    remaining = sess.total_steps - sess.progress_cursor
    if remaining > 0:
        mgr.step({"trace_id": trace_id, "count": remaining})
    return mgr.get(trace_id)


def test_paused_reverse_matches_autograd_and_central_differences(tmp_path):
    model = _model(tmp_path / "central", tied=True)
    tok = _Tok()
    batch = _batch(tok, [([3, 7, 3, 5], [7, 3, 5, 1], [True] * 4, [0, 0, 0, 0])])
    snap = _live_snapshot(model)
    mgr = B.BackwardManager(ttl_seconds=60)
    started = _start(mgr, model, tok, batch, smoothing=0.1)
    tid = started["trace_id"]
    assert started["status"] == "paused"
    assert started["progress"]["cursor"] == 0
    assert started["optimizer_applied"] is False
    _assert_live_same(model, snap)
    sess = mgr.get(tid)
    # pause before optimizer: one step executes exactly one local VJP and stays paused
    r1 = mgr.step({"trace_id": tid, "count": 1})
    assert r1["status"] == "paused" and len(r1["results"]) == 1
    assert r1["results"][0]["node"]["operation"] == "loss_total"
    _assert_live_same(model, snap)

    sess = _run_all(mgr, tid)
    assert sess.status == "completed"
    assert sess.reference_check and sess.reference_check["matched"]
    assert sess.reference_check["max_abs_diff"] < 1e-4
    _assert_live_same(model, snap)

    # central differences for smooth tiny parameters (eval mode, smoothing avoids hard boundaries)
    bundle = L.compute_loss_bundle(
        model, tok, batch, objective="causal", mode="eval", smoothing=0.1,
        plan_id="p", plan_revision=1, binding_fingerprint="bf",
    )
    assert bundle["_raw"]["total_loss_tensor"] is not None
    eps = 2e-2
    checks = [
        ("model.layers.0.self_attn.q_proj.weight", (0, 0)),
        ("model.layers.0.mlp.down_proj.weight", (3, 2)),
        ("model.embed_tokens.weight", (3, 1)),
    ]
    for name, idx in checks:
        orig = model.W[name].detach().clone()
        plus = orig.clone()
        plus[idx] += eps
        minus = orig.clone()
        minus[idx] -= eps
        model.W[name] = plus
        lp = float(L.compute_loss_bundle(model, tok, batch, objective="causal", mode="eval",
                                         smoothing=0.1)["reduction"]["total_loss"])
        model.W[name] = minus
        lm = float(L.compute_loss_bundle(model, tok, batch, objective="causal", mode="eval",
                                         smoothing=0.1)["reduction"]["total_loss"])
        model.W[name] = orig
        central = (lp - lm) / (2.0 * eps)
        analytic = float(sess.param_grads[name][idx].item())
        assert math.isfinite(central) and math.isfinite(analytic)
        assert abs(central - analytic) <= max(2e-3, 3e-2 * max(1.0, abs(analytic))), (name, idx, central, analytic)

    # softmax cross-entropy derivative: closed form matches independent local autograd
    tt = next(h for h in sess.history if h["node"]["operation"] == "token_terms")
    derived = tt["local_contraction"]["derived"]
    assert derived["formula_match_max_abs"] is not None
    assert derived["formula_match_max_abs"] < 1e-6
    assert "softmax(z_i) - onehot" in derived["softmax_cross_entropy"]["formula"]

    # tied row used twice in embeddings + shared output head: branch contributions sum to accumulated gradient
    em = next(h for h in sess.history if h["node"]["operation"] == "embed")
    lg = next(h for h in sess.history if h["node"]["operation"] == "logits")
    rows = derived_rows = em["local_contraction"]["derived"]["embedding_rows"]
    row3 = next(r for r in rows if r["token_id"] == 3)
    assert row3["positions"] == [0, 2]
    contrib_embed = em["parameter_contributions"][0]["contribution"]
    contrib_logits = lg["parameter_contributions"][0]["contribution"]
    accum = [g for g in sess.state_payload()["params_summary"] if g["param"] == "model.embed_tokens.weight"][0]
    assert accum["shared"] and accum["uses"] == 2
    assert contrib_embed["values"] and contrib_logits["values"] and accum["gradient"]["values"]
    # shape is [11, 8] = 88 elements, complete exact preview under the small-tensor cap
    assert contrib_embed["preview_complete"] and contrib_logits["preview_complete"] and accum["gradient"]["preview_complete"]
    summed = [float(a) + float(b) for a, b in zip(contrib_embed["values"], contrib_logits["values"])]
    assert all(abs(a - b) <= 1e-5 for a, b in zip(summed, accum["gradient"]["values"]))
    assert "logits" in [b["operation"] for b in sess.param_branches["model.embed_tokens.weight"]]

    # cancel releases graph/tensors and live model stays untouched
    root_ref = weakref.ref(sess._total_loss_tensor) if sess._total_loss_tensor is not None else None
    # graph already released on completion; start a second trace and cancel while paused
    started2 = _start(mgr, model, tok, batch, smoothing=0.0)
    tid2 = started2["trace_id"]
    sess2 = mgr.get(tid2)
    ref2 = weakref.ref(sess2._total_loss_tensor)
    assert ref2() is not None
    canc = mgr.cancel({"trace_id": tid2})
    assert canc["status"] == "cancelled" and canc["released"] is True
    assert sess2._cleared and len(sess2.param_grads) == 0
    assert ref2() is None
    with pytest.raises(B.BackwardError) as exc:
        mgr.step({"trace_id": tid2, "count": 1})
    assert exc.value.code == "session_closed"
    _assert_live_same(model, snap)
    if root_ref is not None:
        gc.collect()
        assert root_ref() is None


def test_repeated_slots_and_untied_head_accumulate_once_per_use(tmp_path):
    model = _model(tmp_path / "slots", tied=False)
    model.knobs["layer_order"] = [0, 0]  # execute source layer 0 in two slots
    tok = _Tok()
    batch = _batch(tok, [
        ([1, 2, 3, 4], [2, 3, 4, 5], [True] * 4, [0, 0, 0, 0]),
        ([5, 6, 1, 2], [6, 1, -100, -100], [True, True, False, False], [0, 0, -1, -1]),
    ])
    mgr = B.BackwardManager(ttl_seconds=60)
    started = _start(mgr, model, tok, batch, smoothing=0.0)
    tid = started["trace_id"]
    assert started["progress"]["total_steps"] > 50
    q_nodes = [g for g in started["graph"] if g["operation"] == "q_proj"]
    assert {(n["slot"], n["occurrence"]) for n in q_nodes} == {(0, 0), (1, 1)}
    assert len({n["forward_index"] for n in q_nodes}) == 2  # two document segments
    sess = _run_all(mgr, tid)
    assert sess.status == "completed"
    assert sess.reference_check["matched"], sess.reference_check
    assert sess.reference_check["max_abs_diff"] < 1e-4
    q_can = "model.layers.0.self_attn.q_proj.weight"
    branches = sess.param_branches[q_can]
    assert len(branches) == 4  # 2 repeated slots x 2 document segments
    assert sorted({(b["slot"], b["occurrence"]) for b in branches}) == [(0, 0), (1, 1)]
    # repeated-slot step contributions sum to the accumulated gradient tensor for q_proj
    step_contribs = []
    for h in sess.history:
        for p in h["parameter_contributions"]:
            if p["param"] == q_can and p["contribution"]:
                step_contribs.append(p["contribution"])
    assert len(step_contribs) == 4
    acc = sess.state_payload()["params_summary"]
    qsum = next(g for g in acc if g["param"] == q_can)["gradient"]
    assert all(c["preview_complete"] for c in step_contribs) and qsum["preview_complete"]
    total = [sum(float(c["values"][i]) for c in step_contribs) for i in range(len(qsum["values"]))]
    assert all(abs(a - b) <= 1e-5 for a, b in zip(total, qsum["values"]))
    # untied head and embedding stay separate parameter groups
    names = {g["param"] for g in acc}
    assert "model.embed_tokens.weight" in names and "lm_head.weight" in names
    assert next(g for g in acc if g["param"] == "lm_head.weight")["uses"] == 2
    assert next(g for g in acc if g["param"] == "model.embed_tokens.weight")["uses"] == 2


def test_gradient_volume_cells_are_exact_computed_executed_adjoints_only(tmp_path):
    model = _model(tmp_path / "volume", tied=True)
    tok = _Tok()
    batch = _batch(tok, [([3, 7, 3, 5], [7, 3, 5, 1], [True] * 4, [0, 0, 0, 0])])
    mgr = B.BackwardManager(ttl_seconds=60)
    started = _start(mgr, model, tok, batch, smoothing=0.1)
    tid = started["trace_id"]
    gv0 = started["gradient_volume"]
    assert gv0["available"] is False and gv0["rows"] == []
    assert gv0["axes"]["reverse_boundary"]["planned_rows"] == 3  # embed + attn_add + mlp_add
    assert gv0["totals"]["cells_computed"] == 0
    assert "all 3 residual boundaries" in gv0["axes"]["reverse_boundary"]["policy"]
    sess = mgr.get(tid)
    # step until the first residual boundary (mlp_add) executes; no future volume row may exist yet
    while sess._next_node()["operation"] != "mlp_add":
        r = mgr.step({"trace_id": tid, "count": 1})
        assert r["results"][0]["gradient_volume"]["included"] is False
        assert mgr.get(tid).state_payload()["gradient_volume"]["rows"] == []
        sess = mgr.get(tid)
    r = mgr.step({"trace_id": tid, "count": 1})
    res = r["results"][0]
    assert res["node"]["operation"] == "mlp_add"
    assert res["gradient_volume"]["included"] is True and res["gradient_volume"]["row_index"] == 0
    gv = mgr.get(tid).state_payload()["gradient_volume"]
    assert gv["available"] is True and len(gv["rows"]) == 1
    row = gv["rows"][0]
    assert row["operation"] == "mlp_add" and row["step_id"] == res["step_id"]
    assert len(row["cells"]) == 4 * 8  # all 4 tokens x 8 hidden channels (bounded exact sample)
    # exact cell == executed upstream adjoint tensor value from that step
    adj_vals = res["upstream_adjoint"]["values"]
    assert res["upstream_adjoint"]["preview_complete"] is True
    for ti, ci, val, exact in row["cells"]:
        flat = int(ti) * 8 + int(ci)
        assert val == pytest.approx(adj_vals[flat], abs=0, rel=0)
        assert exact == repr(float(adj_vals[flat]))
    # volume rows are JSON serializable numeric/metadata only
    json.dumps(gv)
    # pre-accumulation edit on attn_add: row appears only after step, tagged edited; rollback drops it
    while sess._next_node()["operation"] != "attn_add":
        mgr.step({"trace_id": tid, "count": 1})
        sess = mgr.get(tid)
    before_adj = sess.adjoints[sess._next_node()["id"]].detach().clone()
    edit = mgr.apply_edit({"trace_id": tid, "scope": "pre_accumulation", "operation": "scale", "value": 0.5})
    eid = edit["edit"]["edit_id"]
    r = mgr.step({"trace_id": tid, "count": 1})
    res2 = r["results"][0]
    assert res2["node"]["operation"] == "attn_add" and res2["gradient_volume"]["included"] is True
    gv2 = mgr.get(tid).state_payload()["gradient_volume"]
    assert len(gv2["rows"]) == 2 and gv2["rows"][1]["pre_edited"] is True
    ti, ci, val, exact = gv2["rows"][1]["cells"][0]
    expected = float(before_adj[0, int(gv2["axes"]["token"]["values"][int(ti)]["index"]), int(gv2["axes"]["channel"]["values"][int(ci)]["channel"])].item()) * 0.5
    assert val == pytest.approx(expected, rel=1e-6, abs=1e-9)
    rb = mgr.rollback_edit({"trace_id": tid, "edit_id": eid})
    assert rb["rolled_back"] is True and rb["rewound_steps"] == 1
    gv3 = mgr.get(tid).state_payload()["gradient_volume"]
    assert len(gv3["rows"]) == 1 and gv3["rows"][0]["operation"] == "mlp_add"
    # cancel releases numeric volume rows with the rest of the trace
    canc = mgr.cancel({"trace_id": tid})
    assert canc["session"]["gradient_volume"]["available"] is False
    assert canc["session"]["gradient_volume"]["reason"] == "trace_released"


def test_gradient_edit_scopes_rollback_frozen_and_expiry(tmp_path):
    model = _model(tmp_path / "edit", tied=True)
    tok = _Tok()
    batch = _batch(tok, [([3, 7, 3, 5], [7, 3, 5, 1], [True] * 4, [0, 0, 0, 0])])
    snap = _live_snapshot(model)
    mgr = B.BackwardManager(ttl_seconds=10, max_sessions=2)
    started = _start(mgr, model, tok, batch, smoothing=0.0,
                     frozen_params=["model.layers.0.mlp.up_proj.weight"])
    tid = started["trace_id"]
    sess = mgr.get(tid)
    assert "model.layers.0.mlp.up_proj.weight" in sess.frozen_groups

    # step until logits is the next pending boundary, then edit its upstream adjoint pre-accumulation
    while sess._next_node()["operation"] != "logits":
        mgr.step({"trace_id": tid, "count": 1})
        sess = mgr.get(tid)
    next_node = sess._next_node()
    cursor_at_edit = int(sess.progress_cursor)
    before_l2 = float(sess.adjoints[next_node["id"]].norm().item())
    pv = mgr.preview_edit({"trace_id": tid, "scope": "pre_accumulation", "operation": "scale", "value": 0.5})
    assert pv["preview"] is True and pv["scope"] == "pre_accumulation"
    assert abs(pv["after"]["l2"] - before_l2 * 0.5) < 1e-6
    assert pv["projected_step"]["parameter_contributions"]
    # preview did not mutate state
    assert abs(float(sess.adjoints[next_node["id"]].norm().item()) - before_l2) < 1e-7
    applied = mgr.apply_edit({"trace_id": tid, "scope": "pre_accumulation", "operation": "scale", "value": 0.5})
    edit_id = applied["edit"]["edit_id"]
    assert applied["edit"]["status"] == "pending"
    step_edit = mgr.step({"trace_id": tid, "count": 1})
    res = step_edit["results"][0]
    assert res["node"]["operation"] == "logits"
    assert res["upstream_adjoint"]["edited_pre_accumulation"] is True
    assert abs(res["upstream_adjoint"]["l2"] - before_l2 * 0.5) < 1e-5
    assert abs(res["upstream_adjoint"]["original_before_edits"]["l2"] - before_l2) < 1e-5
    # rollback pre edit rewinds the boundary step and restores the original adjoint
    rb = mgr.rollback_edit({"trace_id": tid, "edit_id": edit_id})
    assert rb["rolled_back"] is True and rb["rewound_steps"] == 1 and rb["status"] == "paused"
    assert rb["session"]["progress"]["cursor"] == cursor_at_edit
    res_again = mgr.step({"trace_id": tid, "count": 1})["results"][0]
    assert res_again["upstream_adjoint"]["edited_pre_accumulation"] is False
    assert abs(res_again["upstream_adjoint"]["l2"] - before_l2) < 1e-5

    # complete trace, then check frozen parameter contribution is shown but not accumulated
    sess = _run_all(mgr, tid)
    assert sess.status == "completed"
    assert sess.reference_check["matched"] is True
    up = next(h for h in sess.history if h["node"]["operation"] == "up_proj")
    up_rec = up["parameter_contributions"][0]
    assert up_rec["frozen"] is True and up_rec["accumulated"] is False
    assert up_rec["contribution"]["l2"] > 0
    up_group = next(g for g in sess.state_payload()["params_summary"] if g["param"] == "model.layers.0.mlp.up_proj.weight")
    assert up_group["frozen"] is True and up_group["gradient"]["l2"] == 0.0
    with pytest.raises(B.BackwardError) as exc:
        mgr.apply_edit({"trace_id": tid, "scope": "post_accumulation", "param": "model.layers.0.mlp.up_proj.weight",
                        "operation": "scale", "value": 0.5})
    assert exc.value.code == "frozen_parameter_edit"

    # post-accumulation gradient edit changes session buffer only; rollback restores exact buffer
    can = "model.embed_tokens.weight"
    buf_before = sess.param_grads[can].detach().clone()
    ppv = mgr.preview_edit({"trace_id": tid, "scope": "post_accumulation", "param": can,
                            "operation": "scale", "value": 0.25, "region": {"kind": "index", "flat": 1}})
    assert ppv["after"]["l2"] != ppv["before"]["l2"]
    assert torch.equal(sess.param_grads[can], buf_before)
    papp = mgr.apply_edit({"trace_id": tid, "scope": "post_accumulation", "param": can,
                           "operation": "scale", "value": 0.25, "region": {"kind": "index", "flat": 1}})
    assert papp["applied"] is True and papp["edit"]["param"] == can
    assert not torch.equal(sess.param_grads[can], buf_before)
    assert sess.param_grads[can].reshape(-1)[1].item() == pytest.approx(buf_before.reshape(-1)[1].item() * 0.25, rel=1e-5)
    prb = mgr.rollback_edit({"trace_id": tid, "edit_id": papp["edit"]["edit_id"]})
    assert prb["rolled_back"] is True and prb["rewound_steps"] == 0
    assert torch.equal(sess.param_grads[can], buf_before)
    _assert_live_same(model, snap)

    # expiry releases graphs/buffers
    sess2 = _start(mgr, model, tok, batch)["trace_id"]
    s2 = mgr.get(sess2)
    ref = weakref.ref(s2._total_loss_tensor)
    expired = mgr.expire_due(now=s2.last_used + 9999)
    assert sess2 in expired and s2.status == "expired" and s2._cleared
    assert ref() is None
    with pytest.raises(B.BackwardError) as exc2:
        mgr.step({"trace_id": sess2, "count": 1})
    assert exc2.value.code == "session_closed"
    _assert_live_same(model, snap)
