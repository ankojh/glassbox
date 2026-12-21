"""Focused checks for ticket 55: local image patches, masks, trace, training and checkpoint parity."""
from __future__ import annotations

import base64
import math
import threading
import zlib
from pathlib import Path

import pytest
import torch

from lab import multimodal as M
from lab.workspace import WorkspaceFileStore


class _RT:
    def __init__(self, files):
        self.files = files
        self.model = None
        self.tok = None
        self.model_state = "unloaded"
        self.model_revision = 1
        self.model_id = "active-model-untouched"
        self.model_info = {}


class _WS:
    def __init__(self, tmp_path: Path):
        self.id = "ws-multimodal-1234567890"
        self.workspace_dir = tmp_path / "ws"
        self.workspace_dir.mkdir(parents=True)
        self.runtime = _RT(WorkspaceFileStore(self.workspace_dir / "files"))
        self.model_lock = threading.RLock()


def _ppm_rgb(width: int, height: int, pixel_fn) -> bytes:
    body = bytearray()
    for y in range(height):
        for x in range(width):
            body.extend(pixel_fn(x, y))
    return f"P6\n{width} {height}\n255\n".encode("ascii") + bytes(body)


def _tiny_png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (len(data).to_bytes(4, "big") + kind + data
                + (zlib.crc32(kind + data) & 0xFFFFFFFF).to_bytes(4, "big"))
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
    rows = []
    for y in range(height):
        rows.append(b"\x00" + b"".join(bytes([(y * 7 + x * 3) % 256, (y * 11) % 256, (x * 13) % 256])
                                       for x in range(width)))
    raw = b"".join(rows)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_image_mapping_counts_masks_logits_freshness_and_oversized(tmp_path):
    ws = _WS(tmp_path)
    mgr = M.get_manager(ws)
    st = mgr.state(ws)
    assert st["decoder"]["untrained"] is True and st["connector"]["trained"] is False
    assert "untrained" in st["connector"]["status"]
    assert st["limits"]["grid"] == [4, 4] and st["limits"]["num_patches"] == 16

    # Known 16x16 RGB image: resize is identity, so every patch value maps to an exact pixel.
    def px(x, y):
        return ((x * 16 + y) % 256, (y * 17) % 256, (x * 9 + y * 5) % 256)
    ppm = _ppm_rgb(16, 16, px)
    res = mgr.load_image(ws, {"content_b64": base64.b64encode(ppm).decode("ascii"), "name": "known.ppm", "content_type": "image/x-portable-pixmap"})
    image = res["image"]
    assert image["format"] == "ppm" and image["original_width"] == 16 and image["original_height"] == 16
    assert image["pixels"] == [c for y in range(16) for x in range(16) for c in px(x, y)]
    assert len(image["patches"]) == 16
    assert image["grid"] == {"patch_rows": 4, "patch_cols": 4, "patch_size": 4, "num_patches": 16, "patch_values": 48}
    for p, patch in enumerate(image["patches"]):
        r, c = divmod(p, 4)
        assert (patch["row"], patch["col"]) == (r, c)
        assert patch["pixel_bbox"] == [c * 4, r * 4, (c + 1) * 4, (r + 1) * 4]
        assert abs(patch["pos_coords"][0] - (c / 3 * 2 - 1)) < 1e-6
        assert abs(patch["pos_coords"][1] - (r / 3 * 2 - 1)) < 1e-6

    # Ordinary PNG decode plus bilinear resize to 16x16.
    png = _tiny_png(32, 24)
    png_res = mgr.load_image(ws, {"content_b64": base64.b64encode(png).decode("ascii"), "name": "tiny.png", "content_type": "image/png"})
    assert png_res["image"]["format"] == "png"
    assert len(png_res["image"]["pixels"]) == 16 * 16 * 3

    # Reload known PPM for exact selected-patch trace.
    mgr.load_image(ws, {"file_id": res["image"]["file_id"]})
    out = mgr.forward(ws, {"text": "shape: ", "target": "circle", "selected_patch": 5,
                           "prefix_index": 0, "patch_mask": [True] * 16,
                           "label_mask": [True, False, True, True, True, True]})
    seq = out["sequence"]
    assert seq["text_token_count"] == 7 + 6 and seq["visual_token_count"] == 16
    assert seq["total_positions"] == seq["text_token_count"] + seq["visual_token_count"] == 29
    assert seq["visual_positions"] == list(range(16))
    assert seq["text_positions"][-1] == 28 and seq["prompt_positions"][-1] == 22
    assert len(seq["text_tokens"]) == 13
    assert len(out["patches"]) == 16
    assert out["binding"]["grid_patch_count"] == 16 and out["binding"]["position_count"] == 29
    assert len({t["sequence_position"] for t in seq["text_tokens"]} | set(seq["visual_positions"])) == 29

    # Exact pixel -> patch -> normalized flatten -> projection mapping for selected patch 5 (row 1, col 1).
    sel = out["selected_patch"]
    assert (sel["patch_id"], sel["row"], sel["col"]) == (5, 1, 1)
    assert sel["pixel_bbox"] == [4, 4, 8, 8]
    stages = {s["stage"]: s for s in sel["trace_stages"]}
    expected_pixels = [c for ly in range(4) for lx in range(4) for c in px(4 + lx, 4 + ly)]
    assert stages["pixel_patch_uint8"]["values"] == expected_pixels
    expected_norm = [((v / 255.0) - 0.5) / 0.5 for v in expected_pixels]
    assert all(abs(a - b) < 1e-5 for a, b in zip(stages["normalized_patch"]["values"], expected_norm))
    assert stages["flattened_patch"]["values"] == pytest.approx(expected_norm, abs=2e-5)
    pv = torch.tensor(expected_norm, dtype=torch.float32)
    exp_proj = pv @ mgr.vision["patch_proj.weight"].T + mgr.vision["patch_proj.bias"]
    assert torch.allclose(torch.tensor(stages["patch_projection"]["values"]), exp_proj, atol=2e-5)
    assert sel["decoder_position"] == 5
    assert sel["world"][0] == 1.0 and sel["world"][2] == 1.0
    assert abs(sel["world"][1] - sel["stage_norms"]["connector_output"]) < 1e-9

    # Label mask: only 5 supervised tokens; mean excludes the masked token.
    target = out["target"]
    assert target["supervised_count"] == 5 and target["masked_count"] == 1
    assert target["tokens"][1]["label_mask"] is False and target["tokens"][1]["loss"] is None
    sup_losses = [t["loss_if_unmasked"] for t in target["tokens"] if t["label_mask"]]
    assert len(sup_losses) == 5
    assert math.isclose(target["loss_mean"], sum(sup_losses) / 5, rel_tol=1e-6, abs_tol=1e-6)

    # Text-only baseline equals the scratch decoder's ordinary embedding forward.
    tok, model = mgr.decoder_tok, mgr.decoder_model
    ids = tok.encode("shape: ") + tok.encode("circle")
    with torch.no_grad():
        base_all = model.forward(torch.tensor([ids]), torch.arange(len(ids)), logits="all").logits[0]
    base_digest = M._tensor_sha256(base_all[6])
    assert out["logits"]["text_only_baseline"]["baseline_logits_digest"] == base_digest

    # Attention links captured from real pattern hooks; ablation changes logits.
    att = out["attention"]
    assert att["captured"] and att["layers_captured"] == 2 and att["heads"] == 4
    assert att["selected_in_sequence"] and att["selected_patch_position"] == 5
    assert att["outgoing_by_key"] and att["incoming_by_query"] and att["top_links"]
    assert 0.0 < att["selected_patch_outgoing_total"] <= 1.0 + 1e-6
    assert out["logits"]["effect_vs_text_only"]["changed"] is True
    ab = out["logits"]["selected_patch_ablation"]
    assert ab and ab["comparison"]["changed"] is True and ab["comparison"]["max_abs_logit_diff"] > 0

    # Prefix placement after 3 prompt tokens, and masking selected patch omits it from prefix.
    placed = mgr.forward(ws, {"text": "shape: ", "selected_patch": 5, "prefix_index": 3, "patch_mask": [True] * 16})
    assert placed["sequence"]["visual_positions"][:2] == [3, 4]
    assert placed["sequence"]["prompt_positions"] == [0, 1, 2, 19, 20, 21, 22]
    mask = [True] * 16
    mask[5] = False
    masked = mgr.forward(ws, {"text": "shape: ", "selected_patch": 5, "prefix_index": 0, "patch_mask": mask})
    assert masked["sequence"]["visual_token_count"] == 15
    assert 5 in masked["sequence"]["masked_patch_ids"]
    assert masked["selected_patch"]["masked"] is True and masked["attention"]["selected_in_sequence"] is False
    assert masked["logits"]["next_logits_digest"] != out["logits"]["next_logits_digest"]
    assert masked["logits"]["selected_patch_ablation"] is None

    # Oversized and malformed input refusal.
    with pytest.raises(M.MultimodalError) as exc:
        mgr.load_image(ws, {"content_b64": base64.b64encode(b"x" * (M.MAX_IMAGE_BYTES + 1)).decode("ascii"), "name": "big.bin"})
    assert exc.value.status == 413 and exc.value.details.get("reason") == "image_too_large"
    big_side = _ppm_rgb(513, 1, lambda x, y: (0, 0, 0))
    with pytest.raises(M.MultimodalError) as exc:
        mgr.load_image(ws, {"content_b64": base64.b64encode(big_side).decode("ascii"), "name": "wide.ppm"})
    assert exc.value.details.get("reason") == "image_side_too_large" and exc.value.status == 413
    with pytest.raises(M.MultimodalError):
        mgr.load_image(ws, {"content_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nbad").decode("ascii"), "name": "bad.png"})

    # Owner-stored file deletion invalidates image/trace and refuses stale forwards.
    mgr.load_image(ws, {"file_id": res["image"]["file_id"]})
    ws.runtime.files.delete_file(res["image"]["file_id"])
    st2 = mgr.state(ws)
    assert st2.get("invalidated", {}).get("reason") == "image_removed"
    with pytest.raises(M.MultimodalError):
        mgr.forward(ws, {"text": "shape: "})

    # Synthetic fixture label and model revision invalidation.
    img2 = mgr.load_image(ws, {"fixture_id": "fixture-square"})
    assert img2["image"]["synthetic"] is True
    mgr.load_image(ws, {"fixture_id": "fixture-circle"})
    mgr.forward(ws, {"text": "shape: ", "selected_patch": 0})
    ws.runtime.model_revision = 2
    ws.runtime.model_id = "active-model-swapped"
    st3 = mgr.state(ws)
    assert st3["last_forward"] is None and st3["invalidated"]["reason"] == "model_or_workspace_changed"


def test_connector_training_pause_save_reload_parity_and_corruption(tmp_path):
    ws = _WS(tmp_path)
    mgr = M.get_manager(ws)
    mgr.load_image(ws, {"fixture_id": "fixture-circle"})
    st = mgr.train_reset(ws, {"lr": 0.05, "max_steps": 20})
    assert st["training"]["step"] == 0 and st["connector"]["trained"] is False
    st = mgr.train_step(ws, {"steps": 3})
    assert st["training"]["step"] == 3 and st["connector"]["trained"] is True
    assert st["training"]["last_loss"] < st["training"]["initial_loss"]
    assert st["last_forward"] is None  # connector changed -> old forward released

    st = mgr.train_pause(ws, {})
    assert st["paused"] is True and st["training"]["status"] == "paused"
    blocked = mgr.train_run(ws, {"steps": 3})
    assert blocked["training"]["step"] == 3  # no update while paused

    saved = mgr.checkpoint_save(ws, {"name": "parity"})
    cid = saved["saved_checkpoint"]["checkpoint_id"]
    assert saved["saved_checkpoint"]["step"] == 3
    before = mgr.forward(ws, {"text": "shape: ", "target": "circle", "selected_patch": 5})
    digest = before["logits"]["next_logits_digest"]
    reloaded = mgr.checkpoint_reload(ws, {"checkpoint_id": cid})
    assert reloaded["reload_parity"]["identical"] is True
    assert reloaded["reload_parity"]["matches_saved_connector_digest"] is True
    after = mgr.forward(ws, {"text": "shape: ", "target": "circle", "selected_patch": 5})
    assert after["logits"]["next_logits_digest"] == digest
    assert after["logits"]["all_logits_digest"] == before["logits"]["all_logits_digest"]

    # Resume determinism: one step after reload matches uninterrupted one step.
    mgr.train_resume(ws, {})
    uninterrupted = mgr.train_step(ws, {"steps": 1})
    loss_un = uninterrupted["training"]["last_loss"]
    digest_un = uninterrupted["binding"]["connector_digest"]
    mgr.checkpoint_reload(ws, {"checkpoint_id": cid})
    mgr.train_resume(ws, {})
    resumed = mgr.train_step(ws, {"steps": 1})
    assert resumed["training"]["step"] == 4
    assert math.isclose(resumed["training"]["last_loss"], loss_un, rel_tol=1e-7, abs_tol=1e-7)
    assert resumed["binding"]["connector_digest"] == digest_un

    # Corrupted checkpoint is rejected before mutating live connector state.
    saved2 = mgr.checkpoint_save(ws, {"name": "corrupt-target"})
    cid2 = saved2["saved_checkpoint"]["checkpoint_id"]
    live_digest = saved2["binding"]["connector_digest"]
    ck_path = Path(ws.workspace_dir) / "multimodal" / "checkpoints" / cid2 / "connector.safetensors"
    raw = bytearray(ck_path.read_bytes())
    raw[-1] ^= 0xFF
    ck_path.write_bytes(bytes(raw))
    with pytest.raises(M.MultimodalError) as exc:
        mgr.checkpoint_reload(ws, {"checkpoint_id": cid2})
    assert exc.value.details.get("reason") == "checksum_mismatch"
    st_live = mgr.state(ws)
    assert st_live["binding"]["connector_digest"] == live_digest
    assert st_live["connector"]["trained"] is True
