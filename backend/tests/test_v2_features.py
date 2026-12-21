"""Focused checks for ticket 58: train-only SAE/probe math, separable synthetic direction,
residual-retaining steering with zero parity, stale-basis refusal and reproducible exports."""
from __future__ import annotations

import copy
import threading
from pathlib import Path

import pytest
import torch

from lab import corpus as C
from lab import features as F
from test_v2_control import _TinyTok, _write_tiny_dir


class _FakeRT:
    def __init__(self, model=None, tok=None, state="unloaded", revision=4, model_id="mini-features-model"):
        self.model = model
        self.tok = tok
        self.model_state = state
        self.model_revision = revision
        self.model_id = model_id
        self.model_info = {}


class _FakeWS:
    def __init__(self, tmp_path: Path, rt: _FakeRT):
        self.id = "ws-features-1234567890abcd"
        self.runtime = rt
        self.model_lock = threading.RLock()
        self.workspace_dir = tmp_path / "workspace"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.features_manager = None


def _syn_ws(tmp_path):
    return _FakeWS(tmp_path, _FakeRT())


def _model_ws(tmp_path):
    model = _write_tiny_dir(tmp_path / "model")
    tok = _TinyTok()
    return _FakeWS(tmp_path, _FakeRT(model=model, tok=tok, state="loaded", revision=2, model_id="tiny-model")), model, tok


def _corpus_rows(ws):
    store = C.CorpusStore(ws.workspace_dir)
    created = store.create_dataset({"name": "features tiny docs"})
    did = created["dataset_id"]
    docs = [f"doc{i} alpha beta {i} gamma delta epsilon zeta eta theta" for i in range(12)]
    store.import_source(did, {
        "format": "paste", "filename": "pasted.txt", "content": "\n\n".join(docs) + "\n",
        "boundary": "blank_line", "permission_note": "synthetic ticket-58 test rows",
    })
    store.make_split(did, {"seed": 42, "ratios": {"train": 0.6, "validation": 0.2, "test": 0.2}})
    return did


def test_synthetic_fixture_recovers_direction_above_shuffled_control_and_is_reproducible(tmp_path):
    ws = _syn_ws(tmp_path)
    mgr = F.get_manager(ws)
    rng_before = torch.get_rng_state().clone()
    st = mgr.capture_activation(ws, {"source": "synthetic"})
    cap = st["capture"]
    assert cap["source"] == "synthetic" and cap["site_id"] == "synthetic"
    assert cap["sample_count"] == 96 + 32 + 32
    assert cap["split_counts"] == {"train": 96, "validation": 32, "test": 32}
    assert cap["label_counts"]["0"] == cap["label_counts"]["1"] == 80
    assert cap["synthetic_truth"]["label_kind"] == "synthetic_known_direction"
    assert len(cap["synthetic_truth"]["true_direction"]) == cap["dim"] == 32
    assert cap["id"].startswith("cap-")

    st = mgr.fit(ws, {"width": 8, "sparsity": 0.01, "seed": 42, "steps": 120, "lr": 0.01,
                      "probe_steps": 200, "probe_lr": 0.1})
    basis = st["basis"]
    probe = basis["metrics"]["probe"]
    held = probe["heldout_metrics"]
    shuf = probe["shuffled_label_control"]["heldout_metrics"]
    synth = probe["synthetic_control_comparison"]
    assert probe["available"] and held["available"] and shuf["available"]
    assert held["accuracy"] >= 0.8, held
    assert shuf["accuracy"] <= 0.7, shuf
    assert held["accuracy"] > shuf["accuracy"] + 0.15
    assert synth["cosine_to_true_direction"] > 0.6
    assert synth["direction_recovered"] is True and synth["better_than_shuffled"] is True
    assert basis["checks"]["fit_split"] == "train"
    assert basis["checks"]["heldout_excluded_from_fit"] is True
    assert basis["checks"]["train_heldout_keys_disjoint"] is True
    assert basis["checks"]["train_sample_count"] == 96
    assert basis["checks"]["validation_sample_count"] == 32 and basis["checks"]["test_sample_count"] == 32
    assert basis["dead_feature_count"] == basis["metrics"]["sae"]["dead_feature_count"]
    assert 0 <= basis["dead_feature_count"] <= 8
    for feature in basis["features"]:
        assert len(feature["top_spans"]) <= F.MAX_TOP_SPANS
        assert len(feature["decoder_coords3d"]) == 3 and len(feature["encoder_coords3d"]) == 3
        assert all("activation" in s and s["split"] == "train" for s in feature["top_spans"])
    assert st["selected_feature"]["feature_id"] == 0
    assert len(st["selected_feature"]["encoder_vector"]) == 32
    assert len(st["selected_feature"]["decoder_vector"]) == 32
    # local seed/state only: global torch RNG state was not consumed
    assert torch.equal(torch.get_rng_state(), rng_before)

    # refit with identical config/seed is reproducible (same basis id + weights)
    basis_id = basis["id"]
    export1 = mgr.export_payload(ws)
    st2 = mgr.fit(ws, {"width": 8, "sparsity": 0.01, "seed": 42, "steps": 120, "lr": 0.01,
                       "probe_steps": 200, "probe_lr": 0.1})
    assert st2["basis"]["id"] == basis_id
    assert st2["basis"]["weights_fingerprint"] == basis["weights_fingerprint"]
    export2 = mgr.export_payload(ws)
    assert export1["export_digest"] == export2["export_digest"]
    canonical_1 = F._canonical_json(mgr.export_payload(ws))
    canonical_2 = F._canonical_json(mgr.export_payload(ws))
    assert canonical_1 == canonical_2 and export1["export_digest"] in canonical_1
    # changing width changes basis fingerprint
    st3 = mgr.fit(ws, {"width": 5, "sparsity": 0.01, "seed": 42, "steps": 20, "lr": 0.01, "probe_steps": 30})
    assert st3["basis"]["id"] != basis_id


def test_no_validation_fit_and_bounded_capture_rejections(tmp_path):
    ws = _syn_ws(tmp_path)
    mgr = F.get_manager(ws)
    st = mgr.capture_activation(ws, {"source": "synthetic", "seed": 11})
    cap = mgr.capture
    cfg = {"width": 4, "sparsity": 0.02, "seed": 3, "steps": 25, "lr": 0.01,
           "probe_steps": 30, "probe_lr": 0.1, "probe_l2": 1e-4}
    binding = dict(mgr.binding)
    base = F._fit_basis(cap, binding, cfg)

    # Perturb held-out activations and labels wildly: train-only fit must be bit-identical.
    cap2 = copy.deepcopy({k: v for k, v in cap.items() if k != "_x"})
    cap2["_x"] = cap["_x"].clone()
    held_idx = [i for i, s in enumerate(cap2["samples"]) if s["split"] != "train"]
    assert held_idx
    g = torch.Generator().manual_seed(999)
    cap2["_x"][held_idx] = torch.randn(len(held_idx), int(cap2["_x"].shape[1]), generator=g) * 50.0
    for i in held_idx:
        cap2["samples"][i]["label"] = 1 - int(cap2["samples"][i]["label"])
    alt = F._fit_basis(cap2, binding, cfg)
    for name in ("W_enc", "b_enc", "W_dec", "b_dec"):
        assert torch.equal(base["_sae_params"][name], alt["_sae_params"][name]), name
    assert torch.equal(base["_probe_w_orig"], alt["_probe_w_orig"])
    assert torch.equal(base["_probe_b_orig"], alt["_probe_b_orig"])
    # held-out metrics legitimately differ because held-out data changed
    assert base["metrics"]["sae"]["heldout"]["reconstruction_mse"] != alt["metrics"]["sae"]["heldout"]["reconstruction_mse"]
    assert base["checks"]["fit_sample_fingerprint"] == alt["checks"]["fit_sample_fingerprint"]
    assert base["checks"]["heldout_sample_fingerprint"] != alt["checks"]["heldout_sample_fingerprint"]
    assert base["id"] == alt["id"]  # same capture fingerprint + same train-fitted weights

    # Bounded capture limits are enforced before allocation.
    with pytest.raises(F.FeatureError) as exc:
        mgr.capture_activation(ws, {"source": "synthetic", "n_train": 256, "n_validation": 256, "n_test": 256})
    assert exc.value.code == "capture_bounds_exceeded" and exc.value.status == 413
    with pytest.raises(F.FeatureError) as exc:
        mgr.capture_activation(ws, {"source": "synthetic", "dim": 1000})
    assert exc.value.code == "invalid_request" and exc.value.details.get("reason") == "value_out_of_range"
    with pytest.raises(F.FeatureError) as exc:
        mgr.fit(ws, {"width": 999})
    assert exc.value.code == "invalid_request" and exc.value.details.get("field") == "width"


def test_model_capture_steering_zero_parity_residual_controls_hypothesis_and_exports(tmp_path):
    ws, model, tok = _model_ws(tmp_path)
    mgr = F.get_manager(ws)
    did = _corpus_rows(ws)
    w_before = {k: v.clone() for k, v in model.W.items()}
    rng_before = torch.get_rng_state().clone()
    st = mgr.capture_activation(ws, {
        "source": "model", "dataset_id": did, "site": "resid_post", "layer": 1,
        "label_rule": "token_id_even", "splits": ["train", "validation", "test"],
        "max_rows_per_split": 4, "max_tokens_per_row": 6, "max_samples": 50,
    })
    cap = st["capture"]
    assert cap["source"] == "model" and cap["site"] == "resid_post" and cap["layer"] == 1
    assert cap["sample_count"] == 50 <= 50
    assert cap["split_counts"]["train"] > 0 and cap["split_counts"]["validation"] > 0 and cap["split_counts"]["test"] > 0
    assert cap["diagnostics"]["budget_trimmed_samples"] > 0
    assert cap["diagnostics"]["max_tokens_per_row"] == 6
    assert all(s["token_index"] < 6 for s in mgr.capture["samples"])
    assert cap["label_counts"]["0"] > 0 and cap["label_counts"]["1"] > 0
    # recapture with same policy reproduces the same capture id
    cap_id = cap["id"]
    assert mgr.capture_activation(ws, {
        "source": "model", "dataset_id": did, "site": "resid_post", "layer": 1,
        "label_rule": "token_id_even", "splits": ["train", "validation", "test"],
        "max_rows_per_split": 4, "max_tokens_per_row": 6, "max_samples": 50,
    })["capture"]["id"] == cap_id

    st = mgr.fit(ws, {"width": 4, "sparsity": 0.0, "seed": 1, "steps": 40, "lr": 0.02,
                      "probe_steps": 60, "probe_lr": 0.1})
    basis = st["basis"]
    assert basis["checks"]["fit_split"] == "train" and basis["checks"]["heldout_excluded_from_fit"]
    active = max(basis["features"], key=lambda f: f["active_fraction_train"])
    fid = int(active["feature_id"])
    # zero steering is an exact identity against clean unhooked logits
    st0 = mgr.steer(ws, {"basis_id": basis["id"], "feature_id": fid, "mode": "steer",
                         "strength": 0.0, "prompt": "ab 12 cd", "position_scope": "last",
                         "random_controls": 2, "control_seed": 5})
    iv0 = st0["intervention"]
    assert iv0["zero_intervention"]["verified"] is True
    assert iv0["zero_intervention"]["identity_matches_clean_logits"]["bit_exact"] is True
    assert iv0["zero_intervention"]["identity_matches_clean_logits"]["max_abs_diff"] == 0.0
    assert iv0["zero_intervention"]["steered_zero_strength_exact_identity"] is True
    assert iv0["change"]["target_logit_delta"] == 0.0
    assert iv0["change"]["kl_divergence"] == 0.0
    assert iv0["applied_delta"]["l2_norm"] == 0.0
    assert len(iv0["controls"]["random_direction_controls"]) == 2
    # nonzero ablation retains residual and reports controls
    st1 = mgr.steer(ws, {"basis_id": basis["id"], "feature_id": fid, "mode": "ablate",
                         "prompt": "ab 12 cd", "position_scope": "last",
                         "random_controls": 2, "control_seed": 5})
    iv1 = st1["intervention"]
    assert iv1["zero_intervention"]["verified"] is True
    assert iv1["mode"] == "ablate" and iv1["feature_id"] == fid
    assert iv1["residual"]["relative_residual"] >= 0.0
    assert iv1["residual"]["residual_norm"] >= 0.0
    assert "residual" in iv1["formula"]
    assert len(iv1["controls"]["random_feature_controls"]) <= 2
    assert len(iv1["controls"]["random_direction_controls"]) == 2
    for c in iv1["controls"]["random_direction_controls"]:
        assert math_is_close(c["target_logit_delta"], c["target_logit_delta"])
    # steering a nonzero strength changes logits deterministically
    st2 = mgr.steer(ws, {"basis_id": basis["id"], "feature_id": fid, "mode": "steer",
                         "strength": 2.0, "prompt": "ab 12 cd", "position_scope": "all",
                         "random_controls": 1, "control_seed": 5})
    iv2 = st2["intervention"]
    assert iv2["position_scope"] == "all" and iv2["selected_positions"] == iv2["prompt_tokens"] == 8
    assert iv2["zero_intervention"]["verified"] is True
    assert iv2["applied_delta"]["l2_norm"] > 0.0
    # user hypothesis is stored only as an explicitly unverified hypothesis
    st_h = mgr.set_hypothesis(ws, {"basis_id": basis["id"], "feature_id": fid, "hypothesis": "maybe digit parity?"})
    assert st_h["selected_feature"]["hypothesis"]["label_kind"] == "user_hypothesis"
    assert st_h["selected_feature"]["hypothesis"]["verified"] is False
    exp = mgr.export_payload(ws)
    assert exp["basis"]["hypotheses"][str(fid)]["text"] == "maybe digit parity?"
    assert exp["basis"]["hypotheses"][str(fid)]["verified"] is False
    assert exp["basis"]["weights"]["encoder_shape"] == [16, 4]
    assert len(exp["basis"]["weights"]["decoder"]) == 64
    assert len(exp["basis"]["probe"]["direction"]) == 16
    assert exp == mgr.export_payload(ws)
    # model weights and global RNG untouched by capture/fit/steer
    for k, v in w_before.items():
        assert torch.equal(model.W[k], v), k
    assert torch.equal(torch.get_rng_state(), rng_before)
    # clearing hypothesis works and changes export digest
    d_before = exp["export_digest"]
    st_h2 = mgr.set_hypothesis(ws, {"basis_id": basis["id"], "feature_id": fid, "hypothesis": ""})
    assert st_h2["selected_feature"]["hypothesis"] is None
    assert mgr.export_payload(ws)["export_digest"] != d_before

    # stale basis refusal after recapture
    mgr.capture_activation(ws, {"source": "synthetic", "seed": 99})
    for call in (
        lambda: mgr.select(ws, {"basis_id": basis["id"], "feature_id": 0}),
        lambda: mgr.set_hypothesis(ws, {"basis_id": basis["id"], "feature_id": 0, "hypothesis": "x"}),
        lambda: mgr.steer(ws, {"basis_id": basis["id"], "feature_id": 0, "mode": "steer", "strength": 0.0, "prompt": "ab"}),
    ):
        with pytest.raises(F.FeatureError) as exc:
            call()
        assert exc.value.code == "stale_basis" and exc.value.status == 409
        assert exc.value.details.get("reason") in ("stale_basis", "stale_capture", "stale_basis_binding")

    # model revision/weight change invalidates and releases feature state
    mgr.capture_activation(ws, {"source": "synthetic"})
    st_b = mgr.fit(ws, {"width": 2, "steps": 5, "probe_steps": 5})
    assert st_b["basis"] is not None
    ws.runtime.model_revision = 3
    st_inv = mgr.state(ws)
    assert st_inv["capture"] is None and st_inv["basis"] is None
    assert st_inv["invalidated"]["reason"] == "model_or_workspace_changed"
    with pytest.raises(F.FeatureError) as exc:
        mgr.select(ws, {"basis_id": st_b["basis"]["id"], "feature_id": 0})
    assert exc.value.code == "stale_basis"


def math_is_close(a, b):
    return abs(float(a) - float(b)) <= 1e-9
