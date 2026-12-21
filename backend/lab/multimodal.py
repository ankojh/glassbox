"""Ticket 55 · Trace a local image into language tokens with a tiny vision-language adapter.

Everything authoritative happens in Python/PyTorch:

* bounded safe local image input (PNG / PPM P6 / PGM P5, <= 512 KiB, <= 512 px side,
  <= 262144 pixels) from the owner-private workspace file store or the bundled
  deterministic synthetic shape-caption fixture;
* deterministic bilinear resize to 16x16 RGB, channel normalization
  ``(pixel/255 - 0.5) / 0.5``, 4x4 patch grid (16 patches, each 4x4x3 = 48 values),
  linear patch projection, explicit 2D positional coordinates plus a learned
  position table, one tiny bidirectional vision-encoder layer, and a two-layer
  MLP connector into a compatible scratch decoder built from scratch by ticket 35's
  builder (a real Llama-style byte-tokenizer model, separate from the active
  workspace model; the active model revision is still used as the freshness key);
* editable patch mask (masked patches are omitted from the emitted visual prefix),
  editable prefix placement (insertion index within the prompt text tokens) and
  editable target-label mask (only supervised caption tokens contribute to loss);
* real decoder forwards using the model's ``h0`` input path: the connector's
  visual embeddings are spliced between text embedding rows, so the same
  transformer computations and attention ``pattern`` hooks run unchanged;
* selected-patch trace (pixel patch -> normalized vector -> projection -> position
  -> encoder output -> connector output -> decoder token), 3D grid coordinates,
  captured decoder and encoder attention links, and measured logit effects versus
  the text-only baseline and a single-patch ablation;
* actual connector-only training on the bundled synthetic shape-caption fixture
  with AdamW, explicit optimizer-step boundaries, pause/resume, owner-private
  atomic checkpoint save and validated reload.  Vision encoder and scratch decoder
  remain randomly initialized/untrained; every untrained state is labelled.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from . import builder as BUILDERMOD
from . import workspace as WSMOD

MULTIMODAL_SCHEMA = "glassbox.v2.multimodal"
MULTIMODAL_VERSION = 1
CHECKPOINT_SCHEMA = "glassbox.v2.multimodal-checkpoint"
CHECKPOINT_VERSION = 1

IMAGE_SIZE = 16
PATCH_SIZE = 4
GRID = IMAGE_SIZE // PATCH_SIZE
NUM_PATCHES = GRID * GRID
PATCH_VALUES = PATCH_SIZE * PATCH_SIZE * 3
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)
VISION_DIM = 24
VISION_HEADS = 2
VISION_HEAD_DIM = VISION_DIM // VISION_HEADS
VISION_FF = 48
CONNECTOR_HIDDEN = 64
DECODER_DIM = 32
DECODER_LAYERS = 2
DECODER_HEADS = 4
DECODER_KV_HEADS = 2
DECODER_HEAD_DIM = 8
DECODER_VOCAB = 257
DECODER_CONTEXT = 64
DECODER_SEED = 20261221
VISION_SEED = 20261220
CONNECTOR_SEED = 20261222

MAX_IMAGE_BYTES = 512 * 1024
MAX_IMAGE_SIDE = 512
MAX_IMAGE_PIXELS = 262144
MAX_REQUEST_IMAGE_B64 = MAX_IMAGE_BYTES * 2 + 65536
MAX_PROMPT_CHARS = 160
MAX_PROMPT_TOKENS = 40
MAX_TARGET_CHARS = 48
MAX_TARGET_TOKENS = 32
DEFAULT_PROMPT = "shape: "
MAX_STEPS_PER_CALL = 16
MAX_RUN_STEPS = 64
MAX_TRAIN_STEPS = 200
DEFAULT_TRAIN_STEPS = 60
MAX_HISTORY = 240
MAX_EVENTS = 64
MAX_LINK_ROWS = 12
MAX_MOVERS = 8
MAX_TOP_LOGITS = 8
MAX_CHECKPOINTS = 64
CHECKPOINT_ID_RE = re.compile(r"^mmckpt-[a-z0-9][a-z0-9-]{0,79}$")
_NAME_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

MIB = 1024 * 1024

SHAPE_FIXTURES: dict[str, dict[str, Any]] = {
    "circle": {"caption": "circle", "color": (245, 158, 11), "kind": "circle"},
    "square": {"caption": "square", "color": (56, 189, 248), "kind": "square"},
    "triangle": {"caption": "triangle", "color": (244, 114, 182), "kind": "triangle"},
    "cross": {"caption": "cross", "color": (74, 222, 128), "kind": "cross"},
}

IMAGE_FORMULAS = {
    "input_bounds": (
        "image bytes <= 512 KiB, side <= 512 px, pixels <= 262144; PNG (8-bit gray/RGB/gray+alpha/RGBA, "
        "non-interlaced, CRC-checked) or binary PPM P6 / PGM P5; decompression and scanline counts are bounded"
    ),
    "resize": (
        "deterministic bilinear resize of RGB pixels (0..255) to 16x16 using pixel-center mapping "
        "src = clamp((dst + 0.5) * (H/out) - 0.5, 0, H-1) and linear interpolation of the 4 neighbours"
    ),
    "normalize": "normalized[c] = (pixel/255 - 0.5) / 0.5 = pixel/127.5 - 1; mean = [0.5,0.5,0.5], std = [0.5,0.5,0.5]",
    "patchify": (
        "4x4 patch grid over 16x16: patch index p = patch_row*4 + patch_col; patch vector has 48 values in "
        "local_row, local_col, channel order: ((local_row*4 + local_col)*3 + channel)"
    ),
    "patch_projection": "proj[p] = patch_vector[p] @ patch_proj.weight.T + patch_proj.bias (48 -> 24), then + learned pos_embed[p]",
    "positional_coords": "explicit 2D coordinates per patch: col_norm = col/3*2 - 1, row_norm = row/3*2 - 1 (range [-1, 1])",
    "vision_encoder": (
        "one bidirectional 2-head transformer layer over unmasked patches only: LayerNorm -> q/k/v attention "
        "(scale 1/sqrt(12)) -> o projection + residual -> LayerNorm -> GELU MLP (24->48->24) + residual -> LayerNorm"
    ),
    "connector": "GELU(x @ fc1.weight.T + fc1.bias) @ fc2.weight.T + fc2.bias (24 -> 64 -> 32); only connector parameters train",
    "decoder_splice": (
        "decoder input embeddings for text tokens come from the scratch decoder embedding table; connector outputs "
        "replace the visual positions and the combined embedding sequence is passed through the decoder's real h0 path "
        "so attention/masks/MLP are unchanged"
    ),
    "patch_mask": "patch_mask[p] true keeps patch p; false omits its visual token from the connector prefix and encoder attention",
    "prefix_placement": "prefix_index (0..prompt_token_count) inserts all kept visual tokens before text token prefix_index; decoder positions are contiguous 0..T-1",
    "target_label_mask": (
        "target tokens are appended after the prompt; target token j is predicted by the logits at its previous sequence position; "
        "label_mask[j] true supervises it; loss = sum(-log softmax(logits)[target_id] for supervised j) / supervised_count"
    ),
    "attention_links": (
        "real decoder pattern hook tensors [head, query, key] per layer are aggregated for the selected patch token: "
        "outgoing row from the selected patch and incoming mass from text/target queries; encoder attention links come from "
        "the captured vision-encoder softmax pattern"
    ),
    "logit_effect": (
        "next-token logits at the last prompt token with image are compared with the text-only baseline forward and with a "
        "single-patch ablation (selected patch masked); max abs difference, KL and top probability movers are derived"
    ),
    "training": (
        "full-batch deterministic fixture updates using AdamW on connector parameters only; loss uses each fixture caption with "
        "all target tokens supervised; one API call performs complete optimizer-step boundaries and pause is checked before each step"
    ),
}

TIE_BREAK = "top-k sorted descending by probability then token id ascending; movers by |delta probability| descending then token id ascending"

LABELS = {
    "authoritative": (
        "image decode/resize/normalization/patchification, patch projection, positional coordinates, vision encoder, "
        "connector, scratch decoder logits/attention, target loss, logit effects and connector gradients/updates are "
        "computed in Python/PyTorch"
    ),
    "derived": (
        "norms, top-k rankings, probability deltas, KL summaries, attention aggregates, 3D display coordinates and "
        "checkpoint digests are derived from authoritative tensors/values; timings are measured wall-clock values"
    ),
    "untrained_examples": (
        "the vision encoder, patch projection, connector (until trained) and the scratch decoder are randomly initialized "
        "from fixed seeds; image-conditioned outputs before training and the decoder itself are untrained examples and do "
        "not represent learned image understanding"
    ),
    "decoder": (
        "compatible scratch decoder is a real ticket-35 builder checkpoint (Llama-style, byte tokenizer, 32 hidden, 2 layers, "
        "context 64) stored owner-privately and kept separate from the active workspace model; it is untrained and never swapped in"
    ),
    "connector_training": (
        "only connector parameters receive gradients; after training the connector is trained on the bundled synthetic "
        "shape-caption fixture while vision encoder and decoder remain untrained/random"
    ),
    "synthetic_fixture": (
        "bundled fixture images are deterministic synthetic 16x16 shapes with synthetic captions; they are not real-world images"
    ),
    "freshness": (
        "volatile image/trace/logit state is bound to the workspace, active model revision/weights/tokenizer, selected image "
        "file sha256/size, connector revision and vision/decoder configuration; any change discards stale results"
    ),
    "owner_storage": (
        "uploaded images are stored in the workspace's owner-private file store; connector checkpoints are owner-private "
        "atomic directories with bounded safe JSON and safetensors only"
    ),
    "v1": (
        "ticket 55 is additive (/api/multimodal/* and an Experiments workbench card); v1 text generation, session, cache, "
        "training and all earlier feature routes/state are untouched"
    ),
    "text_only": (
        "text-only baseline generation uses the normal embedding path and does not depend on image support; image features are optional"
    ),
}


class MultimodalError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400,
                 reason: str | None = None, **details: Any):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details))
        if reason is not None:
            self.details["reason"] = str(reason)


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> MultimodalError:
    return MultimodalError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _int_field(raw: Any, field: str, *, default: int | None = None, minimum: int,
               maximum: int) -> int:
    if raw is None:
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field} is required", reason="missing_field", field=field)
    if not _is_int(raw):
        raise _err("invalid_request", f"{field} must be an integer", reason="invalid_integer",
                   field=field, value=raw)
    val = int(raw)
    if val < minimum or val > maximum:
        raise _err("invalid_request", f"{field} must be in [{minimum}, {maximum}]",
                   reason="out_of_range", field=field, value=val, minimum=minimum, maximum=maximum)
    return val


def _finite_float(raw: Any, field: str, *, default: float | None = None,
                  minimum: float | None = None, maximum: float | None = None) -> float:
    if raw is None:
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field} is required", reason="missing_field", field=field)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _err("invalid_request", f"{field} must be a finite number", reason="invalid_number",
                   field=field, value=raw)
    val = float(raw)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field} must be finite", reason="nonfinite_number", field=field)
    if minimum is not None and val < minimum:
        raise _err("invalid_request", f"{field} must be >= {minimum}", reason="out_of_range",
                   field=field, value=val, minimum=minimum)
    if maximum is not None and val > maximum:
        raise _err("invalid_request", f"{field} must be <= {maximum}", reason="out_of_range",
                   field=field, value=val, maximum=maximum)
    return val


def _reject_unknown(body: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _tensor_sha256(t: torch.Tensor) -> str:
    x = t.detach().to("cpu", torch.float32).contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(int(v) for v in x.shape)).encode("utf-8"))
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _parse_safe_json(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"),
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
    except Exception as exc:
        raise _err("corrupt_checkpoint", f"{label} is not valid finite JSON: {type(exc).__name__}",
                   status=409, reason="invalid_json", file=label) from None


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _model_fingerprint(model: Any) -> str:
    try:
        from . import adapt as ADAPTMOD
        return ADAPTMOD._fingerprint_w(model.W)
    except Exception:
        return "w:" + hashlib.sha256(_json_bytes(sorted(
            (str(k), list(t.shape)) for k, t in (getattr(model, "W", {}) or {}).items()
        )).decode()).hexdigest()


def _tokenizer_fingerprint(tok: Any) -> str:
    try:
        from . import batch as BATCHMOD
        fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        if fp:
            return str(fp)
    except Exception:
        pass
    return "tok:" + hashlib.sha256(_json_bytes({
        "size": int(getattr(tok, "size", 0) or 0),
        "eos": getattr(tok, "eos_id", None),
        "special": copy.deepcopy(getattr(tok, "special", {}) or {}),
    })).hexdigest()


def _tok_text(tok: Any, tid: int) -> str:
    try:
        if hasattr(tok, "info"):
            info = tok.info(int(tid))
            if isinstance(info, Mapping) and info.get("text") is not None:
                return str(info["text"])
    except Exception:
        pass
    try:
        if hasattr(tok, "decode"):
            return str(tok.decode([int(tid)]))
    except Exception:
        pass
    return str(tid)


def _tok_piece(tok: Any, tid: int) -> str:
    try:
        if hasattr(tok, "info"):
            info = tok.info(int(tid))
            if isinstance(info, Mapping):
                return str(info.get("piece", info.get("text", tid)))
    except Exception:
        pass
    return _tok_text(tok, tid)


def _encode_ids(tok: Any, text: str) -> list[int]:
    try:
        return [int(x) for x in tok.encode(text)]
    except Exception as exc:
        raise _err("tokenization_failed", f"tokenizer encode failed: {type(exc).__name__}",
                   status=500, reason="tokenization_failed") from None


# ------------------------------------------------------------------ safe image decode
class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def byte(self) -> int:
        if self.pos >= len(self.data):
            raise ValueError("truncated header")
        b = self.data[self.pos]
        self.pos += 1
        return b

    def token(self) -> bytes:
        while True:
            while self.pos < len(self.data) and self.data[self.pos] in b" \t\r\n":
                self.pos += 1
            if self.pos < len(self.data) and self.data[self.pos] == 0x23:  # '#'
                while self.pos < len(self.data) and self.data[self.pos] not in b"\r\n":
                    self.pos += 1
                continue
            break
        start = self.pos
        while self.pos < len(self.data) and self.data[self.pos] not in b" \t\r\n#":
            self.pos += 1
        if start == self.pos:
            raise ValueError("missing header token")
        return self.data[start:self.pos]


def _validate_dims(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise _err("invalid_image", "image dimensions must be positive", reason="invalid_dimensions",
                   width=width, height=height)
    if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
        raise _err("oversized", f"image is {width}x{height}; maximum side is {MAX_IMAGE_SIDE} px",
                   status=413, reason="image_side_too_large", width=width, height=height,
                   max_side=MAX_IMAGE_SIDE)
    if width * height > MAX_IMAGE_PIXELS:
        raise _err("oversized", f"image has {width * height} pixels; maximum is {MAX_IMAGE_PIXELS}",
                   status=413, reason="image_pixels_too_large", width=width, height=height,
                   pixels=width * height, max_pixels=MAX_IMAGE_PIXELS)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png(data: bytes) -> tuple[int, int, list[int]]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise _err("invalid_image", "file is not a PNG", reason="invalid_png_signature")
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    idat_chunks: list[bytes] = []
    seen_iend = False
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        if length > MAX_IMAGE_BYTES + 64 or pos + 12 + length > len(data):
            raise _err("invalid_image", "truncated or oversized PNG chunk", reason="invalid_png_chunk")
        chunk = data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        if (zlib.crc32(ctype + chunk) & 0xFFFFFFFF) != crc:
            raise _err("invalid_image", "PNG chunk CRC mismatch", reason="invalid_png_crc")
        pos += 12 + length
        if ctype == b"IHDR":
            if length != 13 or width is not None:
                raise _err("invalid_image", "malformed PNG IHDR", reason="invalid_png_ihdr")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8:
                raise _err("unsupported_image", f"PNG bit depth {bit_depth} is not supported; only 8-bit",
                           reason="unsupported_png_bit_depth", bit_depth=int(bit_depth))
            if color_type not in (0, 2, 4, 6):
                raise _err("unsupported_image", f"PNG color type {color_type} is not supported (gray/RGB/GA/RGBA only)",
                           reason="unsupported_png_color_type", color_type=int(color_type))
            if comp != 0 or filt != 0 or interlace != 0:
                raise _err("unsupported_image", "only non-interlaced standard PNG compression/filter is supported",
                           reason="unsupported_png_layout")
            _validate_dims(int(width), int(height))
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
            if sum(len(c) for c in idat_chunks) > MAX_IMAGE_BYTES * 4:
                raise _err("oversized", "PNG compressed data exceeds bound", status=413,
                           reason="image_too_large")
        elif ctype == b"IEND":
            seen_iend = True
            break
        elif ctype and (ctype[0] & 0x20) == 0 and ctype not in (b"PLTE", b"tRNS"):
            raise _err("unsupported_image", f"unsupported critical PNG chunk {ctype!r}",
                       reason="unsupported_png_chunk")
    if width is None or height is None or not idat_chunks or not seen_iend:
        raise _err("invalid_image", "incomplete PNG", reason="invalid_png_structure")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[int(color_type)]
    expected = int(height) * (1 + int(width) * channels)
    try:
        dec = zlib.decompressobj()
        raw = dec.decompress(b"".join(idat_chunks), expected + 1)
        if len(raw) > expected or not dec.eof or dec.unconsumed_tail:
            raise ValueError("size mismatch or trailing data")
    except MultimodalError:
        raise
    except Exception:
        raise _err("invalid_image", "PNG pixel data failed bounded decompression",
                   reason="invalid_png_data", expected_bytes=expected) from None
    if len(raw) != expected:
        raise _err("invalid_image", "PNG scanline count mismatch", reason="invalid_png_data",
                   expected_bytes=expected, decoded_bytes=len(raw))
    bpp = channels
    stride = int(width) * channels
    prev = bytearray(stride)
    rgb: list[int] = []
    off = 0
    for _y in range(int(height)):
        ftype = raw[off]
        off += 1
        row = bytearray(raw[off:off + stride])
        off += stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + a) & 255
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 255
        else:
            raise _err("invalid_image", f"unsupported PNG filter {ftype}", reason="invalid_png_filter")
        if channels == 3:
            rgb.extend(row)
        elif channels == 1:
            for g in row:
                rgb.extend((g, g, g))
        elif channels == 2:
            for i in range(0, stride, 2):
                g, a = row[i], row[i + 1]
                v = (g * a + 255 * (255 - a)) // 255
                rgb.extend((v, v, v))
        else:  # RGBA composite over white
            for i in range(0, stride, 4):
                r, g, b, a = row[i], row[i + 1], row[i + 2], row[i + 3]
                ia = 255 - a
                rgb.extend(((r * a + 255 * ia) // 255, (g * a + 255 * ia) // 255, (b * a + 255 * ia) // 255))
        prev = row
    return int(width), int(height), rgb


def _decode_pnm(data: bytes) -> tuple[int, int, list[int]]:
    r = _Reader(data)
    magic = r.token()
    if magic not in (b"P6", b"P5"):
        raise _err("unsupported_image", "only binary PPM P6 / PGM P5 are supported", reason="unsupported_pnm")
    try:
        width = int(r.token())
        height = int(r.token())
        maxval = int(r.token())
    except Exception:
        raise _err("invalid_image", "malformed PNM header", reason="invalid_pnm_header") from None
    _validate_dims(width, height)
    if maxval != 255:
        raise _err("unsupported_image", f"PNM maxval {maxval} is not supported; only 255", reason="unsupported_pnm_maxval")
    if r.pos >= len(data) or data[r.pos] not in b" \t\r\n":
        raise _err("invalid_image", "missing PNM header terminator", reason="invalid_pnm_header")
    r.pos += 1
    channels = 3 if magic == b"P6" else 1
    need = width * height * channels
    pixels = data[r.pos:]
    if len(pixels) < need:
        raise _err("invalid_image", "PNM pixel data is truncated", reason="invalid_pnm_data",
                   expected_bytes=need, actual_bytes=len(pixels))
    pixels = pixels[:need]
    if channels == 3:
        rgb = list(pixels)
    else:
        rgb = []
        for g in pixels:
            rgb.extend((g, g, g))
    return width, height, rgb


def decode_image_bytes(data: bytes) -> dict[str, Any]:
    if not isinstance(data, (bytes, bytearray)):
        raise _err("invalid_request", "image data must be bytes", reason="invalid_content")
    raw = bytes(data)
    if len(raw) == 0:
        raise _err("invalid_image", "image file is empty", reason="empty_image")
    if len(raw) > MAX_IMAGE_BYTES:
        raise _err("oversized", f"image is {len(raw)} bytes; maximum is {MAX_IMAGE_BYTES} bytes",
                   status=413, reason="image_too_large", bytes=len(raw), max_bytes=MAX_IMAGE_BYTES)
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height, rgb = _decode_png(raw)
        fmt = "png"
    elif raw[:2] in (b"P6", b"P5"):
        width, height, rgb = _decode_pnm(raw)
        fmt = "ppm" if raw[:2] == b"P6" else "pgm"
    else:
        raise _err("unsupported_image", "unsupported image format; use 8-bit PNG or binary PPM P6/PGM P5",
                   reason="unsupported_image_format")
    return {"format": fmt, "width": width, "height": height, "rgb": rgb, "bytes": len(raw),
            "sha256": _sha256_bytes(raw)}


def resize_bilinear_rgb(width: int, height: int, rgb: Sequence[int], out_size: int = IMAGE_SIZE) -> list[int]:
    """Deterministic bilinear resize to out_size x out_size RGB uint8 list."""
    out: list[int] = []
    for oy in range(out_size):
        fy = clamp_f((oy + 0.5) * (height / out_size) - 0.5, 0.0, float(height - 1))
        y0 = int(math.floor(fy))
        y1 = min(height - 1, y0 + 1)
        wy = fy - y0
        for ox in range(out_size):
            fx = clamp_f((ox + 0.5) * (width / out_size) - 0.5, 0.0, float(width - 1))
            x0 = int(math.floor(fx))
            x1 = min(width - 1, x0 + 1)
            wx = fx - x0
            for c in range(3):
                p00 = rgb[(y0 * width + x0) * 3 + c]
                p01 = rgb[(y0 * width + x1) * 3 + c]
                p10 = rgb[(y1 * width + x0) * 3 + c]
                p11 = rgb[(y1 * width + x1) * 3 + c]
                v = (1 - wy) * ((1 - wx) * p00 + wx * p01) + wy * ((1 - wx) * p10 + wx * p11)
                out.append(int(max(0, min(255, round(v)))))
    return out


def clamp_f(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def normalized_tensor(resized_rgb: Sequence[int]) -> torch.Tensor:
    t = torch.tensor(list(resized_rgb), dtype=torch.float32).reshape(IMAGE_SIZE, IMAGE_SIZE, 3) / 255.0
    mean = torch.tensor(NORM_MEAN, dtype=torch.float32)
    std = torch.tensor(NORM_STD, dtype=torch.float32)
    return (t - mean) / std


def patchify(norm: torch.Tensor) -> torch.Tensor:
    # [H,W,C] -> [row_patch, local_y, col_patch, local_x, C] -> [16, 48]
    return norm.reshape(GRID, PATCH_SIZE, GRID, PATCH_SIZE, 3).permute(0, 2, 1, 3, 4).reshape(NUM_PATCHES, PATCH_VALUES)


def patch_coords() -> torch.Tensor:
    coords = []
    for p in range(NUM_PATCHES):
        r, c = divmod(p, GRID)
        coords.append((c / (GRID - 1) * 2.0 - 1.0, r / (GRID - 1) * 2.0 - 1.0))
    return torch.tensor(coords, dtype=torch.float32)


def _fixture_image(kind: str) -> list[int]:
    spec = SHAPE_FIXTURES[kind]
    color = spec["color"]
    bg = (16, 20, 28)
    rgb: list[int] = []
    for y in range(IMAGE_SIZE):
        for x in range(IMAGE_SIZE):
            cx = (x + 0.5) / IMAGE_SIZE * 2.0 - 1.0
            cy = (y + 0.5) / IMAGE_SIZE * 2.0 - 1.0
            k = spec["kind"]
            if k == "circle":
                inside = (cx * cx + cy * cy) <= 0.62
            elif k == "square":
                inside = abs(cx) <= 0.52 and abs(cy) <= 0.52
            elif k == "triangle":
                inside = cy >= -0.62 and cy <= 0.62 and abs(cx) <= (cy + 0.62) * 0.55
            elif k == "cross":
                inside = (abs(cx) <= 0.2 and abs(cy) <= 0.62) or (abs(cy) <= 0.2 and abs(cx) <= 0.62)
            else:
                inside = False
            rgb.extend(color if inside else bg)
    return rgb


def fixture_list() -> list[dict[str, Any]]:
    out = []
    for kind, spec in SHAPE_FIXTURES.items():
        rgb = _fixture_image(kind)
        out.append({
            "fixture_id": f"fixture-{kind}", "shape": kind, "caption": spec["caption"],
            "prompt": DEFAULT_PROMPT, "width": IMAGE_SIZE, "height": IMAGE_SIZE,
            "synthetic": True, "pixels": rgb,
        })
    return out


def _fixture_by_id(fixture_id: Any) -> dict[str, Any]:
    if not isinstance(fixture_id, str):
        raise _err("invalid_request", "fixture_id must be a string", reason="invalid_fixture", field="fixture_id")
    key = fixture_id.startswith("fixture-") and fixture_id[len("fixture-"):] or fixture_id
    if key not in SHAPE_FIXTURES:
        raise _err("not_found", f"unknown bundled synthetic fixture {fixture_id!r}", status=404,
                   reason="unknown_fixture", fixture_id=fixture_id, available=list(SHAPE_FIXTURES))
    spec = SHAPE_FIXTURES[key]
    return {
        "fixture_id": f"fixture-{key}", "shape": key, "caption": spec["caption"],
        "width": IMAGE_SIZE, "height": IMAGE_SIZE, "rgb": _fixture_image(key),
        "format": "synthetic", "bytes": IMAGE_SIZE * IMAGE_SIZE * 3,
        "synthetic": True,
    }


# ------------------------------------------------------------------ params / architecture
def _gen_linear(gen: torch.Generator, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    limit = math.sqrt(6.0 / float(in_features + out_features))
    w = (torch.rand((out_features, in_features), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * limit
    b = torch.zeros(out_features, dtype=torch.float32)
    return w, b


def initial_vision_params() -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(VISION_SEED)
    p: dict[str, torch.Tensor] = {}
    p["patch_proj.weight"], p["patch_proj.bias"] = _gen_linear(gen, VISION_DIM, PATCH_VALUES)
    p["pos_embed.weight"] = torch.randn((NUM_PATCHES, VISION_DIM), generator=gen, dtype=torch.float32) * 0.05
    for name, dim in (("ln1", VISION_DIM), ("ln2", VISION_DIM), ("ln_f", VISION_DIM)):
        p[f"enc.{name}.weight"] = torch.ones(dim, dtype=torch.float32)
        p[f"enc.{name}.bias"] = torch.zeros(dim, dtype=torch.float32)
    for name in ("q", "k", "v", "o"):
        w, b = _gen_linear(gen, VISION_DIM, VISION_DIM)
        p[f"enc.{name}.weight"] = w
        p[f"enc.{name}.bias"] = b
    p["enc.fc1.weight"], p["enc.fc1.bias"] = _gen_linear(gen, VISION_FF, VISION_DIM)
    p["enc.fc2.weight"], p["enc.fc2.bias"] = _gen_linear(gen, VISION_DIM, VISION_FF)
    return p


def initial_connector_params() -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(CONNECTOR_SEED)
    p: dict[str, torch.Tensor] = {}
    p["fc1.weight"], p["fc1.bias"] = _gen_linear(gen, CONNECTOR_HIDDEN, VISION_DIM)
    p["fc2.weight"], p["fc2.bias"] = _gen_linear(gen, DECODER_DIM, CONNECTOR_HIDDEN)
    return p


def connector_param_shapes() -> dict[str, list[int]]:
    return {
        "fc1.weight": [CONNECTOR_HIDDEN, VISION_DIM],
        "fc1.bias": [CONNECTOR_HIDDEN],
        "fc2.weight": [DECODER_DIM, CONNECTOR_HIDDEN],
        "fc2.bias": [DECODER_DIM],
    }


def _layernorm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps) * w + b


def vision_forward(vparams: Mapping[str, torch.Tensor], norm_img: torch.Tensor,
                   keep_indices: Sequence[int]) -> dict[str, Any]:
    pv = patchify(norm_img)  # [16,48]
    proj = pv @ vparams["patch_proj.weight"].T + vparams["patch_proj.bias"]  # [16,24]
    coords = patch_coords()
    pos = torch.arange(NUM_PATCHES, dtype=torch.long)
    proj_pos = proj + vparams["pos_embed.weight"][pos]
    keep = [int(i) for i in keep_indices]
    if keep:
        idx = torch.tensor(keep, dtype=torch.long)
        x = proj_pos[idx]
        h = _layernorm(x, vparams["enc.ln1.weight"], vparams["enc.ln1.bias"])
        q = (h @ vparams["enc.q.weight"].T + vparams["enc.q.bias"]).reshape(len(keep), VISION_HEADS, VISION_HEAD_DIM).permute(1, 0, 2)
        k = (h @ vparams["enc.k.weight"].T + vparams["enc.k.bias"]).reshape(len(keep), VISION_HEADS, VISION_HEAD_DIM).permute(1, 0, 2)
        v = (h @ vparams["enc.v.weight"].T + vparams["enc.v.bias"]).reshape(len(keep), VISION_HEADS, VISION_HEAD_DIM).permute(1, 0, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(VISION_HEAD_DIM)
        pattern = torch.softmax(scores, dim=-1)
        z = torch.matmul(pattern, v).permute(1, 0, 2).reshape(len(keep), VISION_DIM)
        out = z @ vparams["enc.o.weight"].T + vparams["enc.o.bias"]
        x = x + out
        h2 = _layernorm(x, vparams["enc.ln2.weight"], vparams["enc.ln2.bias"])
        ff = F.gelu(h2 @ vparams["enc.fc1.weight"].T + vparams["enc.fc1.bias"])
        ff = ff @ vparams["enc.fc2.weight"].T + vparams["enc.fc2.bias"]
        x = x + ff
        enc_out = _layernorm(x, vparams["enc.ln_f.weight"], vparams["enc.ln_f.bias"])
    else:
        pattern = torch.zeros((VISION_HEADS, 0, 0), dtype=torch.float32)
        enc_out = torch.zeros((0, VISION_DIM), dtype=torch.float32)
    return {
        "patch_vectors": pv, "projection": proj, "coords": coords,
        "projected_with_pos": proj_pos, "keep_indices": keep,
        "encoder_output": enc_out, "encoder_pattern": pattern,
    }


def connector_forward(cparams: Mapping[str, torch.Tensor], enc_out: torch.Tensor) -> torch.Tensor:
    h = F.gelu(enc_out @ cparams["fc1.weight"].T + cparams["fc1.bias"])
    return h @ cparams["fc2.weight"].T + cparams["fc2.bias"]


# ------------------------------------------------------------------ connector checkpoints
class ConnectorStore:
    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "multimodal"
        self.ckpt_dir = self.root / "checkpoints"
        self._lock = threading.RLock()

    def _check(self, *, create: bool = True) -> Path:
        for p in (self.root, self.ckpt_dir):
            if p.is_symlink():
                raise _err("unsafe_path", "multimodal storage directory must not be a symlink", status=409,
                           reason="unsafe_path")
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            create_mode(self.root, 0o700)
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            create_mode(self.ckpt_dir, 0o700)
        if not self.ckpt_dir.is_dir():
            return self.ckpt_dir
        try:
            root_r = self.workspace_dir.resolve()
            ck_r = self.ckpt_dir.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve multimodal storage root", status=409, reason="unsafe_path")
        if ck_r != root_r and root_r not in ck_r.parents:
            raise _err("unsafe_path", "multimodal storage escaped the workspace", status=409, reason="unsafe_path")
        return self.ckpt_dir

    @staticmethod
    def validate_id(raw: Any) -> str:
        if not isinstance(raw, str) or not CHECKPOINT_ID_RE.match(raw):
            raise _err("invalid_request", "checkpoint id is invalid", status=400, reason="invalid_checkpoint_id")
        return raw

    def _allocate_id(self, name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", str(name or "checkpoint").lower()).strip("-")[:24] or "checkpoint"
        base = f"mmckpt-{slug}-{int(time.time() * 1000):x}"
        candidate = base[:80]
        idx = 2
        while (self.ckpt_dir / candidate).exists() or (self.ckpt_dir / candidate).is_symlink():
            candidate = f"{base[:72]}-{idx}"
            idx += 1
        return candidate

    def save(self, *, name: str, connector: Mapping[str, torch.Tensor],
             optimizer_state: Mapping[str, Any] | None, meta: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            ckdir = self._check(create=True)
            if len(self._list_ids()) >= MAX_CHECKPOINTS:
                raise _err("limit", f"checkpoint limit {MAX_CHECKPOINTS} reached; delete an old checkpoint first",
                           status=409, reason="checkpoint_limit")
            cid = self._allocate_id(name)
            staging: Path | None = None
            try:
                staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=str(ckdir)))
                create_mode(staging, 0o700)
                conn_p = staging / "connector.safetensors"
                save_file({k: v.detach().to("cpu", torch.float32).contiguous() for k, v in connector.items()}, str(conn_p))
                create_mode(conn_p, 0o600)
                files = [{"name": "connector.safetensors", "bytes": conn_p.stat().st_size,
                          "sha256": _sha256_bytes(conn_p.read_bytes())}]
                opt_sha = None
                opt_bytes = 0
                if optimizer_state is not None:
                    flat: dict[str, torch.Tensor] = {}
                    for key, tensors in sorted(optimizer_state.get("tensors", {}).items()):
                        flat[str(key)] = tensors.detach().to("cpu", torch.float32).contiguous()
                    if flat:
                        opt_p = staging / "optimizer.safetensors"
                        save_file(flat, str(opt_p))
                        create_mode(opt_p, 0o600)
                        opt_bytes = opt_p.stat().st_size
                        opt_sha = _sha256_bytes(opt_p.read_bytes())
                        files.append({"name": "optimizer.safetensors", "bytes": opt_bytes, "sha256": opt_sha})
                manifest = {
                    "schema": CHECKPOINT_SCHEMA, "version": CHECKPOINT_VERSION,
                    "checkpoint_id": cid, "name": str(name), "created_at": time.time(),
                    "connector_shapes": {k: list(v.shape) for k, v in connector.items()},
                    "connector_digest": {k: _tensor_sha256(v) for k, v in sorted(connector.items())},
                    "files": files,
                    "optimizer": copy.deepcopy({k: v for k, v in (optimizer_state or {}).items() if k != "tensors"}),
                    "has_optimizer_tensors": bool(opt_sha),
                    "optimizer_tensor_sha256": opt_sha,
                    "meta": copy.deepcopy(dict(meta)),
                    "labels": {
                        "training": "connector weights saved from real optimizer updates on the synthetic shape-caption fixture; vision encoder and decoder remain untrained/random",
                        "storage": "owner-private workspace directory, mode 0700/0600, staged + fsynced + atomically renamed",
                        "safety": "only finite JSON and safetensors are read; loader validates schema, checksums, keys, shapes and finiteness before replacing live state",
                    },
                }
                man_bytes = _json_bytes(manifest)
                man_p = staging / "manifest.json"
                WSMOD._atomic_write(man_p, man_bytes, mode=0o600)
                _fsync_file(man_p)
                final = ckdir / cid
                if final.exists() or final.is_symlink():
                    raise _err("conflict", "checkpoint id collided", status=409, reason="checkpoint_exists")
                os.rename(staging, final)
                staging = None
                _fsync_dir(ckdir)
                return self._public(final / "manifest.json", cid)
            except MultimodalError:
                _rm_stage(staging, ckdir)
                raise
            except Exception as exc:
                _rm_stage(staging, ckdir)
                raise _err("save_failed", f"could not save connector checkpoint: {type(exc).__name__}",
                           status=500, reason="save_failed") from None

    def _list_ids(self) -> list[str]:
        try:
            ckdir = self._check(create=False)
        except MultimodalError:
            return []
        if not ckdir.is_dir():
            return []
        return sorted(p.name for p in ckdir.iterdir()
                      if p.is_dir() and not p.is_symlink() and CHECKPOINT_ID_RE.match(p.name))

    def _public(self, manifest_path: Path, cid: str) -> dict[str, Any]:
        try:
            if manifest_path.is_symlink() or not manifest_path.is_file():
                raise ValueError("missing")
            if manifest_path.stat().st_size > 512 * 1024:
                raise ValueError("too large")
            man = _parse_safe_json(manifest_path.read_bytes(), label="manifest.json")
            if not isinstance(man, dict) or man.get("schema") != CHECKPOINT_SCHEMA or int(man.get("version", 0)) != CHECKPOINT_VERSION:
                raise ValueError("bad schema")
            meta = man.get("meta") if isinstance(man.get("meta"), Mapping) else {}
            return {
                "checkpoint_id": cid, "name": str(man.get("name") or cid),
                "created_at": man.get("created_at"), "step": int(meta.get("step", 0) or 0),
                "lr": meta.get("lr"), "connector_revision": meta.get("connector_revision"),
                "trained": bool(meta.get("trained")), "source": "owner_private_multimodal_checkpoint",
                "files": copy.deepcopy(man.get("files") or []),
                "loaded_from": None,
                "labels": copy.deepcopy(man.get("labels") or {}),
            }
        except MultimodalError:
            raise
        except Exception as exc:
            raise _err("corrupt_checkpoint", f"checkpoint {cid} manifest is invalid: {type(exc).__name__}",
                       status=409, reason="invalid_manifest") from None

    def list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cid in self._list_ids():
            try:
                out.append(self._public(self._check(create=False) / cid / "manifest.json", cid))
            except Exception:
                out.append({"checkpoint_id": cid, "name": cid, "corrupt": True,
                            "error": "manifest failed validation"})
        out.sort(key=lambda e: (float(e.get("created_at") or 0.0), str(e.get("checkpoint_id"))), reverse=True)
        return out

    def load(self, cid: Any) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any] | None, dict[str, Any]]:
        cid = self.validate_id(cid)
        with self._lock:
            ckdir = self._check(create=False)
            d = ckdir / cid
            if d.is_symlink() or not d.is_dir():
                raise _err("not_found", f"checkpoint {cid!r} was not found in this owner store",
                           status=404, reason="unknown_checkpoint", checkpoint_id=cid)
            try:
                if d.resolve().parent != ckdir.resolve():
                    raise _err("unsafe_path", "checkpoint path escaped its store", status=409, reason="unsafe_path")
            except MultimodalError:
                raise
            except Exception:
                raise _err("unsafe_path", "cannot resolve checkpoint path", status=409, reason="unsafe_path")
            man_p = d / "manifest.json"
            if man_p.is_symlink() or not man_p.is_file() or man_p.stat().st_size > 512 * 1024:
                raise _err("corrupt_checkpoint", "checkpoint manifest is missing or too large",
                           status=409, reason="invalid_manifest")
            man = _parse_safe_json(man_p.read_bytes(), label="manifest.json")
            if not isinstance(man, dict) or man.get("schema") != CHECKPOINT_SCHEMA or int(man.get("version", 0)) != CHECKPOINT_VERSION:
                raise _err("corrupt_checkpoint", "checkpoint schema/version is unsupported", status=409,
                           reason="unsupported_checkpoint")
            if man.get("checkpoint_id") != cid:
                raise _err("corrupt_checkpoint", "checkpoint id mismatch", status=409, reason="invalid_manifest")
            files = man.get("files")
            if not isinstance(files, list):
                raise _err("corrupt_checkpoint", "checkpoint file manifest is malformed", status=409, reason="invalid_manifest")
            for f in files:
                if not isinstance(f, Mapping):
                    raise _err("corrupt_checkpoint", "checkpoint file entry is malformed", status=409, reason="invalid_manifest")
                fn = f.get("name")
                if fn not in ("connector.safetensors", "optimizer.safetensors"):
                    raise _err("corrupt_checkpoint", f"unexpected checkpoint file {fn!r}", status=409, reason="unsafe_file")
                p = d / str(fn)
                if p.is_symlink() or not p.is_file():
                    raise _err("corrupt_checkpoint", f"checkpoint file {fn!r} is missing", status=409, reason="missing_file")
                data = p.read_bytes()
                if len(data) != int(f.get("bytes", -1)) or _sha256_bytes(data) != f.get("sha256"):
                    raise _err("corrupt_checkpoint", f"checkpoint file {fn!r} failed size/sha256 validation",
                               status=409, reason="checksum_mismatch")
                if len(data) > 8 * MIB:
                    raise _err("corrupt_checkpoint", "checkpoint tensor file is oversized", status=409, reason="oversized_file")
            conn_p = d / "connector.safetensors"
            if not conn_p.is_file():
                raise _err("corrupt_checkpoint", "connector weights are missing", status=409, reason="missing_file")
            try:
                tensors = load_file(str(conn_p))
            except Exception:
                raise _err("corrupt_checkpoint", "connector tensor file could not be decoded", status=409,
                           reason="invalid_tensors") from None
            shapes = man.get("connector_shapes") or {}
            expected = connector_param_shapes()
            if set(tensors.keys()) != set(expected.keys()) or shapes != expected:
                raise _err("corrupt_checkpoint", "connector parameter inventory does not match this adapter",
                           status=409, reason="incompatible_checkpoint")
            for k, t in tensors.items():
                if list(t.shape) != expected[k]:
                    raise _err("corrupt_checkpoint", f"connector tensor {k} shape mismatch", status=409,
                               reason="incompatible_checkpoint")
                if not bool(torch.isfinite(t).all()):
                    raise _err("corrupt_checkpoint", f"connector tensor {k} contains non-finite values",
                               status=409, reason="nonfinite_tensor")
            opt_state: dict[str, Any] | None = None
            opt_outer = man.get("optimizer") if isinstance(man.get("optimizer"), Mapping) else {}
            opt_meta = opt_outer.get("meta") if isinstance(opt_outer.get("meta"), Mapping) else opt_outer
            if man.get("has_optimizer_tensors"):
                opt_p = d / "optimizer.safetensors"
                if not opt_p.is_file():
                    raise _err("corrupt_checkpoint", "optimizer tensor file is missing", status=409, reason="missing_file")
                try:
                    opt_tensors = load_file(str(opt_p))
                except Exception:
                    raise _err("corrupt_checkpoint", "optimizer tensor file could not be decoded", status=409,
                               reason="invalid_tensors") from None
                for k, t in opt_tensors.items():
                    if not bool(torch.isfinite(t).all()):
                        raise _err("corrupt_checkpoint", f"optimizer tensor {k} is non-finite", status=409,
                                   reason="nonfinite_tensor")
                expected_shapes = opt_meta.get("tensor_shapes") if isinstance(opt_meta.get("tensor_shapes"), Mapping) else {}
                if set(opt_tensors.keys()) != set(expected_shapes.keys()):
                    raise _err("corrupt_checkpoint", "optimizer tensor inventory is incomplete", status=409,
                               reason="incompatible_checkpoint")
                for k, t in opt_tensors.items():
                    if list(t.shape) != list(expected_shapes[k]):
                        raise _err("corrupt_checkpoint", f"optimizer tensor {k} shape mismatch", status=409,
                                   reason="incompatible_checkpoint")
                opt_state = {"meta": copy.deepcopy(dict(opt_meta)), "tensors": opt_tensors}
            return tensors, opt_state, copy.deepcopy(man)
    def delete(self, cid: Any) -> dict[str, Any]:
        cid = self.validate_id(cid)
        with self._lock:
            ckdir = self._check(create=False)
            d = ckdir / cid
            if d.is_symlink() or not d.is_dir():
                raise _err("not_found", f"checkpoint {cid!r} was not found", status=404,
                           reason="unknown_checkpoint", checkpoint_id=cid)
            WSMOD.remove_tree_within(d, ckdir)
            return {"deleted": True, "checkpoint_id": cid}


def create_mode(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except Exception:
        pass


def _rm_stage(staging: Path | None, root: Path) -> None:
    if staging is not None:
        try:
            WSMOD.remove_tree_within(staging, root)
        except Exception:
            pass


# ------------------------------------------------------------------ manager
class MultimodalManager:
    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self.store = ConnectorStore(ws.workspace_dir)
        self.bind_runtime: Any = None
        self.binding_sig: dict[str, Any] | None = None
        self.invalidated: dict[str, Any] | None = None
        self.last_discarded: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.revision: int = 0
        self.image: dict[str, Any] | None = None
        self.image_token: int = 0
        self.last_forward: dict[str, Any] | None = None
        self.connector: dict[str, torch.Tensor] = initial_connector_params()
        self.connector_revision: int = 0
        self.connector_steps: int = 0
        self.connector_trained: bool = False
        self.loaded_checkpoint: dict[str, Any] | None = None
        self.checkpoint_parity: dict[str, Any] | None = None
        self.vision: dict[str, torch.Tensor] | None = None
        self.decoder_model: Any = None
        self.decoder_tok: Any = None
        self.decoder_info: dict[str, Any] | None = None
        self.decoder_id: str | None = None
        self.decoder_digest: str | None = None
        # training run state
        self.training: dict[str, Any] | None = None
        self.train_params: dict[str, torch.nn.Parameter] | None = None
        self.train_optimizer: Any = None
        self.paused: bool = True
        self.status: str = "untrained"
        self._stepping: bool = False

    # -------------------------------------------------------------- binding/log
    def _event(self, kind: str, code: str, message: str, **details: Any) -> None:
        self.events.append({
            "seq": len(self.events) + 1, "kind": str(kind), "code": str(code),
            "message": str(message), "at": time.time(), "revision": int(self.revision),
            **copy.deepcopy(details),
        })
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def _signature(self, ws: Any) -> dict[str, Any]:
        rt = getattr(ws, "runtime", None)
        if rt is None:
            return {"runtime": None, "model_revision": 0, "model_id": None,
                    "model_state": "unloaded", "model_version": None, "weights_fp": None,
                    "tok_fp": None, "tokenizer_sha": None}
        model = getattr(rt, "model", None)
        tok = getattr(rt, "tok", None)
        info = getattr(rt, "model_info", {}) or {}
        loaded = getattr(rt, "model_state", "unloaded") == "loaded" and model is not None and tok is not None
        return {
            "runtime": rt,
            "model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "model_id": getattr(rt, "model_id", None),
            "model_state": "loaded" if loaded else "unloaded",
            "model_version": int(getattr(model, "version", 0) or 0) if loaded else None,
            "weights_fp": _model_fingerprint(model) if loaded else None,
            "tok_fp": _tokenizer_fingerprint(tok) if loaded else None,
            "tokenizer_sha": ((info.get("tokenizer") or {}).get("sha256")
                              if loaded and isinstance(info.get("tokenizer"), Mapping) else None),
        }

    def _derive_binding(self, sig: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in sig.items() if k != "runtime"}

    def _invalidate_locked(self, reason: str, **details: Any) -> None:
        had = self.image is not None or self.last_forward is not None or self.training is not None
        brief = {
            "had_image": self.image is not None,
            "had_forward": self.last_forward is not None,
            "had_training": self.training is not None,
            "image_id": (self.image or {}).get("image_id"),
            "connector_revision": int(self.connector_revision),
        }
        self.image = None
        self.last_forward = None
        self.image_token += 1
        if self.training is not None:
            self.paused = True
            self.training["status"] = "invalidated"
        if had:
            inv = {
                "reason": str(reason), "at": time.time(), "previous": brief,
                "workspace_id": getattr(self.ws, "id", None), **copy.deepcopy(details),
                "note": "volatile multimodal image/trace/training-run state was invalidated and released; "
                        "owner-private files and saved checkpoints remain",
            }
            self.invalidated = inv
            self.last_discarded = copy.deepcopy(inv)
            self._event("invalidation", str(reason), "multimodal state invalidated", **details)

    def bind(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            sig = self._signature(ws)
            binding = self._derive_binding(sig)
            same = (
                self.bind_runtime is sig["runtime"]
                and self.binding_sig == binding
            )
            if not same:
                if self.bind_runtime is not None or self.image is not None or self.last_forward is not None or self.training is not None:
                    self._invalidate_locked(
                        "model_or_workspace_changed",
                        previous_model_revision=(self.binding_sig or {}).get("model_revision"),
                        current_model_revision=sig["model_revision"],
                        current_model_id=sig["model_id"],
                        current_model_state=sig["model_state"],
                    )
                self.bind_runtime = sig["runtime"]
                self.binding_sig = binding
            return binding

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            self._invalidate_locked(str(reason), release=True)
            self.bind_runtime = None
            self.binding_sig = None
            self.vision = None
            self.decoder_model = None
            self.decoder_tok = None
            self.decoder_info = None
            self.train_params = None
            self.train_optimizer = None
            self.paused = True

    # -------------------------------------------------------------- decoder
    def _decoder_spec(self) -> dict[str, Any]:
        spec = copy.deepcopy(BUILDERMOD.PRESETS["llama_2l_byte"])
        spec.update({
            "name": "glassbox-vision-scratch-decoder",
            "family": "llama", "vocab_size": DECODER_VOCAB,
            "max_position_embeddings": DECODER_CONTEXT,
            "num_hidden_layers": DECODER_LAYERS, "hidden_size": DECODER_DIM,
            "num_attention_heads": DECODER_HEADS, "num_key_value_heads": DECODER_KV_HEADS,
            "head_dim": DECODER_HEAD_DIM, "mlp_expansion": 2.0, "seed": DECODER_SEED,
            "tie_word_embeddings": True, "tokenizer_template": "plain_continuation",
            "initializer": {"kind": "normal", "std": 0.3},
        })
        return spec

    def ensure_decoder(self) -> None:
        if self.decoder_model is not None and self.decoder_tok is not None:
            if self.vision is None:
                self.vision = initial_vision_params()
            return
        ws = self.ws
        store = BUILDERMOD.BuiltModelStore(ws.workspace_dir)
        spec = self._decoder_spec()
        target_id = None
        try:
            for m in store.list_models():
                prov = m.get("provenance") or {}
                if prov.get("name") == spec["name"] and prov.get("spec") == spec:
                    target_id = str(m.get("id"))
                    break
        except Exception:
            target_id = None
        if target_id is None:
            res = BUILDERMOD.create_from_request(store, {"spec": spec})
            target_id = str(res["model_id"])
        from . import registry as REGMOD
        reg = REGMOD.LocalModelRegistry()
        model, tok, info = reg.load_path(store.path_for(target_id), model_id=target_id)
        self.decoder_model = model
        self.decoder_tok = tok
        self.decoder_id = target_id
        self.decoder_info = {
            "model_id": target_id,
            "source": "scratch_builder_untrained",
            "family": getattr(model, "family", "llama"),
            "params": int(getattr(model, "param_count", lambda: sum(t.numel() for t in model.W.values()))()),
            "hidden_size": DECODER_DIM, "layers": DECODER_LAYERS, "heads": DECODER_HEADS,
            "kv_heads": DECODER_KV_HEADS, "vocab_size": int(getattr(model, "V", DECODER_VOCAB)),
            "context_limit": DECODER_CONTEXT,
            "tokenizer": "byte-level plain_continuation (256 bytes + EOS)",
            "seed": DECODER_SEED,
            "untrained": True, "trained": False,
            "weights_fingerprint": _model_fingerprint(model),
            "labels": {
                "training": "untrained scratch decoder: randomly initialized from a fixed seed by the builder; no training performed",
                "isolation": "separate from the active workspace model; the active model is never modified or swapped",
            },
        }
        self.decoder_digest = hashlib.sha256(_json_bytes({
            "spec": spec, "config_digest": info.get("config_digest"),
            "weights_fp": self.decoder_info["weights_fingerprint"],
        })).hexdigest()
        if self.vision is None:
            self.vision = initial_vision_params()

    def _vision_digest(self) -> str:
        if self.vision is None:
            self.vision = initial_vision_params()
        return hashlib.sha256(_json_bytes({k: _tensor_sha256(v) for k, v in sorted(self.vision.items())})).hexdigest()

    def _connector_digest(self) -> str:
        return hashlib.sha256(_json_bytes({k: _tensor_sha256(v) for k, v in sorted(self.connector.items())})).hexdigest()

    # -------------------------------------------------------------- image prep
    def _prep_image_locked(self, *, source: str, original: Mapping[str, Any]) -> dict[str, Any]:
        width = int(original["width"])
        height = int(original["height"])
        rgb = original["rgb"]
        resized = resize_bilinear_rgb(width, height, rgb)
        norm = normalized_tensor(resized)
        self.ensure_decoder()
        vision = vision_forward(self.vision, norm, list(range(NUM_PATCHES)))
        coords = patch_coords()
        token = int(self.image_token) + 1
        self.image_token = token
        image_id = f"img-{token}"
        patches = []
        for p in range(NUM_PATCHES):
            r, c = divmod(p, GRID)
            patches.append({
                "patch_id": p, "label": f"patch-{p:02d}", "row": r, "col": c,
                "pixel_bbox": [c * PATCH_SIZE, r * PATCH_SIZE, (c + 1) * PATCH_SIZE, (r + 1) * PATCH_SIZE],
                "pos_coords": [float(coords[p, 0]), float(coords[p, 1])],
                "projection_norm": float(torch.linalg.vector_norm(vision["projection"][p]).item()),
                "projected_with_pos_norm": float(torch.linalg.vector_norm(vision["projected_with_pos"][p]).item()),
                "world": [float(c), float(torch.linalg.vector_norm(vision["projection"][p]).item()), float(r)],
            })
        img = {
            "image_id": image_id, "source": source,
            "fixture_id": original.get("fixture_id"),
            "shape": original.get("shape"),
            "caption": original.get("caption"),
            "synthetic": bool(original.get("synthetic", False)),
            "file_id": original.get("file_id"),
            "name": original.get("name"),
            "sha256": original.get("sha256"),
            "bytes": original.get("bytes"),
            "format": original.get("format"),
            "original_width": width, "original_height": height,
            "resized_width": IMAGE_SIZE, "resized_height": IMAGE_SIZE,
            "resize_formula": IMAGE_FORMULAS["resize"],
            "normalization": {"mean": list(NORM_MEAN), "std": list(NORM_STD),
                              "formula": IMAGE_FORMULAS["normalize"]},
            "grid": {"patch_rows": GRID, "patch_cols": GRID, "patch_size": PATCH_SIZE,
                     "num_patches": NUM_PATCHES, "patch_values": PATCH_VALUES},
            "pixels": resized,
            "norm": norm,
            "prep": vision,
            "patches": patches,
            "synthetic_label": ("bundled synthetic 16x16 shape fixture; synthetic, not a real image"
                                if original.get("synthetic") else "local image resized to 16x16; derived pixels shown"),
            "derived_labels": (
                "resize/normalization/patch grid projection were computed in Python from decoded local pixels; "
                "preview pixels are the resized 16x16 RGB values"
            ),
        }
        return img

    def _check_image_fresh_locked(self) -> dict[str, Any] | None:
        if self.image is None:
            return None
        if self.image.get("source") == "fixture":
            return None
        fid = self.image.get("file_id")
        rt = getattr(self.ws, "runtime", None)
        store = getattr(rt, "files", None) if rt is not None else None
        if store is None:
            self._invalidate_locked("file_store_unavailable")
            return copy.deepcopy(self.invalidated)
        try:
            meta, raw = store.read_file(fid)
            raw_b = bytes(raw)
            sha = _sha256_bytes(raw_b)
            if sha != self.image.get("sha256") or len(raw_b) != int(self.image.get("bytes") or -1):
                self._invalidate_locked("image_changed", file_id=fid)
                return copy.deepcopy(self.invalidated)
        except Exception:
            self._invalidate_locked("image_removed", file_id=fid)
            return copy.deepcopy(self.invalidated)
        return None

    def _require_fresh_image_locked(self) -> dict[str, Any]:
        issue = self._check_image_fresh_locked()
        if issue is not None:
            raise _err("stale_image", f"selected image was invalidated ({issue.get('reason')}); load it again",
                       status=409, reason="image_invalidated", invalidation=copy.deepcopy(issue))
        if self.image is None:
            raise _err("no_image", "load a bundled fixture or local image first", status=409, reason="no_image")
        return self.image

    # -------------------------------------------------------------- requests
    def load_image(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"fixture_id", "file_id", "content_b64", "name", "content_type"})
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            self.last_forward = None
            if "fixture_id" in body and body.get("fixture_id") is not None:
                if "file_id" in body or "content_b64" in body:
                    raise _err("invalid_request", "provide exactly one image source", reason="multiple_sources")
                fx = _fixture_by_id(body["fixture_id"])
                img = self._prep_image_locked(source="fixture", original=fx)
                self.image = img
                self.revision += 1
                self.invalidated = None
                self._event("image_loaded", "fixture_loaded", f"loaded synthetic fixture {fx['fixture_id']}",
                            fixture_id=fx["fixture_id"], sha256=None)
                return self._state_locked(ws, include_pixels=True)
            rt = getattr(ws, "runtime", None)
            store = getattr(rt, "files", None) if rt is not None else None
            if store is None:
                raise _err("file_store_unavailable", "workspace file store is not available", status=409,
                           reason="file_store_unavailable")
            file_meta = None
            if "file_id" in body and body.get("file_id") is not None:
                if "content_b64" in body:
                    raise _err("invalid_request", "provide exactly one image source", reason="multiple_sources")
                meta, raw = store.read_file(body["file_id"])
                file_meta = meta
                raw = bytes(raw)
            elif "content_b64" in body and body.get("content_b64") is not None:
                val = body.get("content_b64")
                if not isinstance(val, str):
                    raise _err("invalid_request", "content_b64 must be a base64 string", reason="invalid_content",
                               field="content_b64")
                if len(val) > MAX_REQUEST_IMAGE_B64:
                    raise _err("oversized", f"encoded image exceeds {MAX_REQUEST_IMAGE_B64} characters",
                               status=413, reason="image_too_large", max_chars=MAX_REQUEST_IMAGE_B64)
                try:
                    raw = base64.b64decode(val.encode("ascii"), validate=True)
                except Exception:
                    raise _err("invalid_request", "content_b64 is not valid base64", reason="invalid_content",
                               field="content_b64") from None
                if len(raw) > MAX_IMAGE_BYTES:
                    raise _err("oversized", f"image is {len(raw)} bytes; maximum is {MAX_IMAGE_BYTES} bytes",
                               status=413, reason="image_too_large", bytes=len(raw), max_bytes=MAX_IMAGE_BYTES)
                name = body.get("name") or "image.png"
                if not isinstance(name, str) or not name.strip():
                    raise _err("invalid_request", "name must be a non-empty filename", reason="invalid_filename")
                ctype = body.get("content_type")
                if ctype is not None and not isinstance(ctype, str):
                    raise _err("invalid_request", "content_type must be a string", reason="invalid_content")
                saved = store.upload(name.strip(), raw, content_type=ctype or "image/png")
                file_meta = saved
            else:
                raise _err("invalid_request", "provide fixture_id, file_id or content_b64", reason="missing_image_source")
            decoded = decode_image_bytes(raw)
            if len(raw) != decoded["bytes"]:
                pass
            original = {
                "width": decoded["width"], "height": decoded["height"], "rgb": decoded["rgb"],
                "format": decoded["format"], "bytes": len(raw), "sha256": _sha256_bytes(raw),
                "file_id": file_meta.get("file_id") if isinstance(file_meta, Mapping) else None,
                "name": file_meta.get("name") if isinstance(file_meta, Mapping) else body.get("name"),
                "synthetic": False,
            }
            img = self._prep_image_locked(source="file", original=original)
            self.image = img
            self.revision += 1
            self.invalidated = None
            self._event("image_loaded", "file_loaded", f"loaded owner-stored image {original.get('name')}",
                        file_id=original.get("file_id"), sha256=original.get("sha256"),
                        width=original["width"], height=original["height"])
            return self._state_locked(ws, include_pixels=True)

    def _validate_mask(self, raw: Any, length: int, field: str, default: bool = True) -> list[bool]:
        if raw is None:
            return [bool(default)] * length
        if not isinstance(raw, list) or len(raw) != length:
            raise _err("invalid_request", f"{field} must be a list of {length} booleans",
                       reason="invalid_mask", field=field, expected_length=length)
        out = []
        for i, v in enumerate(raw):
            if isinstance(v, bool):
                out.append(bool(v))
            elif _is_int(v) and v in (0, 1):
                out.append(bool(v))
            else:
                raise _err("invalid_request", f"{field}[{i}] must be a boolean",
                           reason="invalid_mask", field=f"{field}[{i}]")
        return out

    def _decoder_capture(self, *, embeds: torch.Tensor, capture: bool = False,
                         grad: bool = False) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        model = self.decoder_model
        T = int(embeds.shape[0])
        if T <= 0:
            raise _err("invalid_request", "sequence is empty", reason="empty_sequence")
        if T > DECODER_CONTEXT:
            raise _err("context_limit_exceeded",
                       f"sequence needs {T} positions but scratch decoder context limit is {DECODER_CONTEXT}",
                       status=409, reason="context_limit_exceeded", sequence_length=T,
                       context_limit=DECODER_CONTEXT)
        ids = torch.zeros((1, T), dtype=torch.long)
        pos = torch.arange(T, dtype=torch.long)
        captures: list[dict[str, Any]] = []

        def hook(name, layer, x, slot):
            if capture and name == "pattern":
                captures.append({"layer": int(layer), "slot": int(slot),
                                 "pattern": x.detach().to("cpu", torch.float32).clone()})
            return x

        h0 = embeds.unsqueeze(0)
        if grad:
            out = model.forward(ids, pos, logits="all", h0=h0, hook=hook)
        else:
            with torch.no_grad():
                out = model.forward(ids, pos, logits="all", h0=h0, hook=hook)
        logits = out.logits[0]
        return logits, captures

    def _text_baseline_logits(self, text_ids: Sequence[int]) -> torch.Tensor:
        model = self.decoder_model
        T = len(text_ids)
        if T > DECODER_CONTEXT:
            raise _err("context_limit_exceeded",
                       f"text-only baseline needs {T} positions but context limit is {DECODER_CONTEXT}",
                       status=409, reason="context_limit_exceeded")
        ids = torch.tensor([list(text_ids)], dtype=torch.long)
        pos = torch.arange(T, dtype=torch.long)
        with torch.no_grad():
            out = model.forward(ids, pos, logits="all")
        return out.logits[0]

    def _connector_forward_impl(self, enc_out: torch.Tensor, *, grad: bool = False,
                                params: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        cp = params if params is not None else self.connector
        return connector_forward(cp, enc_out)

    def _forward_core_locked(self, *, text: str, target: str | None, patch_mask: list[bool],
                             prefix_index: int, target_label_mask: list[bool] | None,
                             selected_patch: int, capture_attention: bool = True,
                             grad: bool = False, params: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any]:
        img = self._require_fresh_image_locked()
        tok = self.decoder_tok
        model = self.decoder_model
        if tok is None or model is None:
            self.ensure_decoder()
            tok, model = self.decoder_tok, self.decoder_model
        prompt_ids = _encode_ids(tok, text)
        if not prompt_ids:
            raise _err("invalid_request", "prompt text encoded to zero tokens", reason="empty_prompt", field="text")
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise _err("invalid_request", f"prompt encodes to {len(prompt_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                       reason="prompt_too_many_tokens", field="text", token_count=len(prompt_ids),
                       max_tokens=MAX_PROMPT_TOKENS)
        target_ids = _encode_ids(tok, target) if target else []
        if target_ids and len(target_ids) > MAX_TARGET_TOKENS:
            raise _err("invalid_request", f"target encodes to {len(target_ids)} tokens; maximum is {MAX_TARGET_TOKENS}",
                       reason="target_too_many_tokens", field="target", token_count=len(target_ids),
                       max_tokens=MAX_TARGET_TOKENS)
        if prefix_index < 0 or prefix_index > len(prompt_ids):
            raise _err("invalid_request", f"prefix_index must be in [0, {len(prompt_ids)}]",
                       reason="invalid_prefix_index", field="prefix_index", value=prefix_index,
                       max=len(prompt_ids))
        if target_ids:
            if target_label_mask is None:
                lmask = [True] * len(target_ids)
            else:
                lmask = self._validate_mask(target_label_mask, len(target_ids), "label_mask")
        else:
            lmask = []
        keep = [p for p in range(NUM_PATCHES) if patch_mask[p]]
        keep_t = torch.tensor(keep, dtype=torch.long)
        norm = img["norm"]
        # vision path is frozen; connector params participate in autograd when requested
        if grad:
            enc = vision_forward(self.vision, norm, keep)
            enc_out = enc["encoder_output"]
            conn_out = connector_forward(params if params is not None else self.connector, enc_out)
        else:
            with torch.no_grad():
                enc = vision_forward(self.vision, norm, keep)
                enc_out = enc["encoder_output"]
                conn_out = connector_forward(params if params is not None else self.connector, enc_out)
        enc_full = torch.zeros((NUM_PATCHES, VISION_DIM), dtype=torch.float32)
        if keep:
            enc_full[keep_t] = enc_out.detach()
        N = len(keep)
        text_ids = prompt_ids + target_ids
        text_embeds = model.E[torch.tensor(text_ids, dtype=torch.long)].detach()
        if grad:
            text_embeds = text_embeds.to(torch.float32)
        T = len(text_ids) + N
        if T > DECODER_CONTEXT:
            raise _err("context_limit_exceeded",
                       f"sequence needs {len(text_ids)} text + {N} visual = {T} positions; "
                       f"scratch decoder context limit is {DECODER_CONTEXT}",
                       status=409, reason="context_limit_exceeded", sequence_length=T,
                       context_limit=DECODER_CONTEXT, text_tokens=len(text_ids), visual_tokens=N)
        pref = len(prompt_ids) if prefix_index == len(prompt_ids) else int(prefix_index)
        if N > 0:
            if grad:
                seq_embeds = torch.cat([text_embeds[:pref], conn_out, text_embeds[pref:]], dim=0)
            else:
                seq_embeds = torch.cat([text_embeds[:pref], conn_out.detach(), text_embeds[pref:]], dim=0)
        else:
            seq_embeds = text_embeds

        def text_to_seq(t_idx: int) -> int:
            return int(t_idx) + (N if int(t_idx) >= pref else 0)

        visual_positions = {}
        for rank, p in enumerate(keep):
            visual_positions[int(p)] = pref + rank
        q_text_index = len(prompt_ids) - 1
        qpos = text_to_seq(q_text_index)
        target_seq_positions = [text_to_seq(len(prompt_ids) + j) for j in range(len(target_ids))]
        logits, captures = self._decoder_capture(embeds=seq_embeds, capture=capture_attention, grad=grad)
        next_logits = logits[qpos]

        # target scoring over supervised mask
        target_tokens = []
        if target_ids:
            logp_all = F.log_softmax(logits, dim=-1)
            supervised_losses: list[float] = []
            for j, tid in enumerate(target_ids):
                seq_pos = target_seq_positions[j]
                prev_pos = seq_pos - 1
                lp = logp_all[prev_pos, int(tid)]
                loss_val = float((-lp).item())
                sup = bool(lmask[j])
                if sup:
                    supervised_losses.append(loss_val)
                target_tokens.append({
                    "index": j, "token_id": int(tid), "piece": _tok_piece(tok, int(tid)),
                    "text": _tok_text(tok, int(tid)), "label_mask": sup,
                    "supervised": sup, "ignored": not sup,
                    "sequence_position": int(seq_pos), "predictor_position": int(prev_pos),
                    "loss_if_unmasked": loss_val, "loss": loss_val if sup else None,
                })
            sup_count = len(supervised_losses)
            masked_count = len(target_ids) - sup_count
            loss_sum = float(sum(supervised_losses))
            loss_mean = float(loss_sum / sup_count) if sup_count else None
            target_summary = {
                "text": target, "token_count": len(target_ids),
                "supervised_count": sup_count, "masked_count": masked_count,
                "label_mask": lmask, "tokens": target_tokens,
                "loss_sum": loss_sum if sup_count else None,
                "loss_mean": loss_mean,
                "loss_natured": "sum(-log softmax(logits_at_predictor)[target_id]) / supervised_count; "
                                "masked labels are excluded from numerator and denominator",
                "empty_supervision": sup_count == 0,
            }
        else:
            target_summary = None

        result: dict[str, Any] = {
            "ok": True,
            "binding": {
                "workspace_id": getattr(self.ws, "id", None),
                "model_revision": int((self.binding_sig or {}).get("model_revision", 0) or 0),
                "model_id": (self.binding_sig or {}).get("model_id"),
                "image_id": img["image_id"], "image_sha256": img.get("sha256"),
                "connector_revision": int(self.connector_revision),
                "vision_digest": self._vision_digest(),
                "decoder_model_id": self.decoder_id,
                "decoder_weights_fingerprint": (self.decoder_info or {}).get("weights_fingerprint"),
                "connector_digest": self._connector_digest(),
                "sequence_positions": T,
                "grid_patch_count": NUM_PATCHES,
                "position_count": T,
            },
            "config": {
                "text": text, "target": target, "prompt_tokens": len(prompt_ids),
                "target_tokens": len(target_ids), "patch_mask": list(patch_mask),
                "prefix_index": int(prefix_index), "prefix_index_max": len(prompt_ids),
                "selected_patch": int(selected_patch),
                "label_mask": lmask,
            },
            "sequence": {
                "text_token_count": len(text_ids), "visual_token_count": N,
                "total_positions": T, "context_limit": DECODER_CONTEXT,
                "prefix_index": int(prefix_index), "visual_patch_ids": keep,
                "visual_positions": [visual_positions[p] for p in keep],
                "text_positions": [text_to_seq(i) for i in range(len(text_ids))],
                "prompt_positions": [text_to_seq(i) for i in range(len(prompt_ids))],
                "target_positions": target_seq_positions,
                "next_token_query_position": int(qpos),
                "text_tokens": [
                    {"index": i, "global_text_index": i, "id": int(text_ids[i]),
                     "piece": _tok_piece(tok, int(text_ids[i])),
                     "text": _tok_text(tok, int(text_ids[i])),
                     "role": "prompt" if i < len(prompt_ids) else "target",
                     "sequence_position": text_to_seq(i)}
                    for i in range(len(text_ids))
                ],
                "masked_patch_ids": [p for p in range(NUM_PATCHES) if not patch_mask[p]],
            },
            "selected_patch": None,
            "attention": None,
            "logits": None,
            "target": target_summary,
        }
        if grad:
            # training only needs tensors/loss; callers handle details
            result["_next_logits"] = next_logits
            result["_logits"] = logits
            result["_target_loss"] = (None if target_summary is None else target_summary["loss_mean"])
            return result

        selected_patch = int(selected_patch)
        if selected_patch < 0 or selected_patch >= NUM_PATCHES:
            raise _err("invalid_request", f"selected_patch must be in [0, {NUM_PATCHES - 1}]",
                       reason="invalid_selected_patch", field="selected_patch")
        resized_tensor = torch.tensor(img["pixels"], dtype=torch.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        pr, pc = divmod(selected_patch, GRID)
        pix_patch = resized_tensor[pr * PATCH_SIZE:(pr + 1) * PATCH_SIZE,
                                   pc * PATCH_SIZE:(pc + 1) * PATCH_SIZE, :]
        pvec = enc["patch_vectors"][selected_patch].detach()
        pproj = enc["projection"][selected_patch].detach()
        coords = enc["coords"][selected_patch].detach()
        ppos = enc["projected_with_pos"][selected_patch].detach()
        penc = enc_full[selected_patch]
        if selected_patch in visual_positions:
            rank = keep.index(selected_patch)
            pconn = conn_out[rank].detach()
            vis_pos = visual_positions[selected_patch]
            included = True
        else:
            pconn = torch.zeros(DECODER_DIM, dtype=torch.float32)
            vis_pos = None
            included = False
        conn_norm = float(torch.linalg.vector_norm(pconn).item())
        world = [float(pc), conn_norm, float(pr)]
        trace_stages = [
            {"stage": "pixel_patch_uint8", "shape": [PATCH_SIZE, PATCH_SIZE, 3],
             "values": pix_patch.reshape(-1).tolist(), "label": "authoritative decoded resized pixels"},
            {"stage": "normalized_patch", "shape": [PATCH_SIZE, PATCH_SIZE, 3],
             "values": norm[pr * PATCH_SIZE:(pr + 1) * PATCH_SIZE,
                              pc * PATCH_SIZE:(pc + 1) * PATCH_SIZE, :].reshape(-1).tolist(),
             "norm": float(torch.linalg.vector_norm(norm[pr * PATCH_SIZE:(pr + 1) * PATCH_SIZE,
                                                           pc * PATCH_SIZE:(pc + 1) * PATCH_SIZE, :]).item()),
             "label": "authoritative normalization (pixel/127.5 - 1)"},
            {"stage": "flattened_patch", "shape": [PATCH_VALUES], "values": pvec.tolist(),
             "norm": float(torch.linalg.vector_norm(pvec).item()), "label": "authoritative patch flatten"},
            {"stage": "patch_projection", "shape": [VISION_DIM], "values": pproj.tolist(),
             "norm": float(torch.linalg.vector_norm(pproj).item()), "label": "authoritative linear projection"},
            {"stage": "positional_coords", "shape": [2], "values": coords.tolist(),
             "label": "explicit 2D normalized patch coordinates [col,row] in [-1,1]"},
            {"stage": "projected_with_position", "shape": [VISION_DIM], "values": ppos.tolist(),
             "norm": float(torch.linalg.vector_norm(ppos).item()),
             "label": "authoritative projection + learned position embedding"},
            {"stage": "vision_encoder_output", "shape": [VISION_DIM], "values": penc.tolist(),
             "norm": float(torch.linalg.vector_norm(penc).item()),
             "masked": not included,
             "label": "authoritative encoder output (zero when patch masked)"},
            {"stage": "connector_output", "shape": [DECODER_DIM], "values": pconn.tolist(),
             "norm": conn_norm, "masked": not included,
             "label": "authoritative connector embedding (zero when patch masked)"},
        ]
        # encoder attention links for selected patch
        enc_links = None
        if included and enc["encoder_pattern"].numel() > 0:
            pat = enc["encoder_pattern"]  # [H,N,N]
            ri = keep.index(selected_patch)
            row = pat[:, ri, :].mean(dim=0).detach()
            enc_links = {
                "heads": VISION_HEADS,
                "query_patch_id": selected_patch,
                "keep_patch_ids": keep,
                "mean_outgoing": [
                    {"patch_id": keep[j], "weight": float(row[j].item())} for j in range(len(keep))
                ],
            }
        rank_by_patch = {int(p): r for r, p in enumerate(keep)}
        patch_summaries = []
        for p in range(NUM_PATCHES):
            rr, cc = divmod(p, GRID)
            inc = p in rank_by_patch
            pconn_s = conn_out[rank_by_patch[p]].detach() if inc else torch.zeros(DECODER_DIM, dtype=torch.float32)
            cnorm = float(torch.linalg.vector_norm(pconn_s).item())
            ennorm = float(torch.linalg.vector_norm(enc_full[p]).item())
            patch_summaries.append({
                "patch_id": p, "label": f"patch-{p:02d}",
                "row": rr, "col": cc,
                "pixel_bbox": [cc * PATCH_SIZE, rr * PATCH_SIZE, (cc + 1) * PATCH_SIZE, (rr + 1) * PATCH_SIZE],
                "included": bool(inc),
                "masked": not bool(inc),
                "decoder_position": int(visual_positions[p]) if inc else None,
                "pos_coords": [float(enc["coords"][p, 0]), float(enc["coords"][p, 1])],
                "projection_norm": float(torch.linalg.vector_norm(enc["projection"][p]).item()),
                "encoder_output_norm": ennorm,
                "connector_output_norm": cnorm,
                "world": [float(cc), cnorm, float(rr)],
                "world_axes": "x = patch column, y = connector output L2 norm (derived, Python), z = patch row",
                "selected": bool(p == selected_patch),
            })
        result["patches"] = patch_summaries
        selected_detail = {
            "patch_id": selected_patch, "label": f"patch-{selected_patch:02d}",
            "row": pr, "col": pc,
            "pixel_bbox": [pc * PATCH_SIZE, pr * PATCH_SIZE, (pc + 1) * PATCH_SIZE, (pr + 1) * PATCH_SIZE],
            "pixel_mapping": {
                "patch_row": pr, "patch_col": pc,
                "image_y_range": [pr * PATCH_SIZE, (pr + 1) * PATCH_SIZE],
                "image_x_range": [pc * PATCH_SIZE, (pc + 1) * PATCH_SIZE],
                "flatten_rule": IMAGE_FORMULAS["patchify"],
            },
            "masked": not included,
            "included_in_prefix": included,
            "pos_coords": coords.tolist(),
            "decoder_position": int(vis_pos) if vis_pos is not None else None,
            "world": world,
            "world_axes": "x = patch column, y = connector output L2 norm (derived, Python), z = patch row",
            "stage_norms": {s["stage"]: s["norm"] for s in trace_stages if "norm" in s},
            "trace_stages": trace_stages,
            "encoder_attention": enc_links,
        }

        attention = None
        if capture_attention and captures:
            labels_by_pos: dict[int, dict[str, Any]] = {}
            for rank, p in enumerate(keep):
                labels_by_pos[visual_positions[p]] = {
                    "kind": "image_patch", "patch_id": int(p), "label": f"patch-{p:02d}"
                }
            for i in range(len(text_ids)):
                sp = text_to_seq(i)
                labels_by_pos[sp] = {
                    "kind": "text", "text_index": i,
                    "role": "prompt" if i < len(prompt_ids) else "target",
                    "token_id": int(text_ids[i]), "label": _tok_text(tok, int(text_ids[i])),
                }
            first = captures[0]["pattern"][0]  # [H,T,T]
            Hc = int(first.shape[0])
            layers = len(captures)
            # sanity shape
            for cap in captures:
                if int(cap["pattern"].shape[-1]) < T or int(cap["pattern"].shape[-2]) < T:
                    raise _err("attention_shape", "captured attention pattern is smaller than sequence",
                               status=500, reason="attention_shape")
            target_predictors = [target_seq_positions[j] - 1 for j in range(len(target_ids))] or [qpos]
            target_predictors = [p for p in target_predictors if 0 <= p < T]
            if vis_pos is not None:
                outgoing = torch.zeros(T, dtype=torch.float32)
                incoming = torch.zeros(T, dtype=torch.float32)
                target_incoming = torch.zeros(T, dtype=torch.float32)
                layer_head = []
                for ci, cap in enumerate(captures):
                    pat = cap["pattern"][0].to(torch.float32)  # [H,T,T]
                    row = pat[:, vis_pos, :].mean(dim=0)
                    col = pat[:, :, vis_pos].mean(dim=0)
                    out_v = pat[:, vis_pos, :].mean().item()
                    out_f = pat[:, vis_pos, vis_pos].mean().item()
                    inc_v = pat[:, :, vis_pos].mean().item()
                    inc_target = pat[:, target_predictors, vis_pos].mean().item()
                    outgoing += row.detach()
                    incoming += col.detach()
                    layer_head.append({
                        "capture_index": ci, "layer": cap["layer"], "slot": cap["slot"],
                        "outgoing_patch_mass": float(out_v),
                        "outgoing_self_mass": float(out_f),
                        "incoming_mean_from_all_queries": float(inc_v),
                        "incoming_mean_from_target_queries": float(inc_target),
                    })
                outgoing /= max(1, layers)
                incoming /= max(1, layers)
                target_incoming = torch.zeros(T, dtype=torch.float32)
                for pi in target_predictors:
                    for cap in captures:
                        target_incoming += cap["pattern"][0][:, pi, :].mean(dim=0).detach()
                target_incoming /= max(1, layers * len(target_predictors))
                def rows_sorted(vec: torch.Tensor, limit_n: int = MAX_LINK_ROWS) -> list[dict[str, Any]]:
                    pairs = []
                    for pos in range(T):
                        lb = labels_by_pos.get(pos, {"kind": "position", "label": str(pos)})
                        pairs.append({
                            "position": pos, "key_kind": lb.get("kind"),
                            "patch_id": lb.get("patch_id"), "text_index": lb.get("text_index"),
                            "token_id": lb.get("token_id"), "text": lb.get("label"),
                            "role": lb.get("role"),
                            "weight": float(vec[pos].item()),
                        })
                    pairs.sort(key=lambda x: (-x["weight"], x["position"]))
                    return pairs[:limit_n]
                top_pairs = []
                for ci, cap in enumerate(captures):
                    pat = cap["pattern"][0]
                    for h in range(int(pat.shape[0])):
                        for qy in range(T):
                            row = pat[h, qy]
                            for kx in range(T):
                                w = float(row[kx].item())
                                if w <= 0:
                                    continue
                                qlb = labels_by_pos.get(qy, {"kind": "position", "label": str(qy)})
                                klb = labels_by_pos.get(kx, {"kind": "position", "label": str(kx)})
                                top_pairs.append({
                                    "capture_index": ci, "layer": cap["layer"], "head": h,
                                    "query_position": qy, "key_position": kx, "weight": w,
                                    "query_label": qlb.get("label"), "query_kind": qlb.get("kind"),
                                    "key_label": klb.get("label"), "key_kind": klb.get("kind"),
                                    "key_patch_id": klb.get("patch_id"),
                                })
                top_pairs.sort(key=lambda x: (-x["weight"], x["layer"], x["head"], x["query_position"], x["key_position"]))
                attention = {
                    "captured": True, "layers_captured": layers, "heads": Hc,
                    "pattern_shape": [1, Hc, T, T],
                    "selected_patch_id": selected_patch,
                    "selected_patch_position": int(vis_pos),
                    "selected_in_sequence": True,
                    "selected_patch_outgoing_total": float(outgoing.sum().item()),
                    "selected_patch_incoming_mean": float(incoming.mean().item()),
                    "target_queries": target_predictors,
                    "outgoing_by_key": rows_sorted(outgoing),
                    "incoming_by_query": rows_sorted(incoming),
                    "target_query_incoming_by_key": rows_sorted(target_incoming),
                    "layer_head": layer_head,
                    "top_links": top_pairs[:MAX_LINK_ROWS],
                    "formula": IMAGE_FORMULAS["attention_links"],
                    "derived_labels": "rows aggregated from real captured decoder pattern tensors; weights are derived means over layers/heads",
                }
            else:
                attention = {
                    "captured": True, "layers_captured": layers, "heads": Hc,
                    "pattern_shape": [1, Hc, T, T],
                    "selected_patch_id": selected_patch,
                    "selected_patch_position": None,
                    "selected_in_sequence": False,
                    "reason": "selected_patch_masked",
                    "target_queries": target_predictors,
                    "top_links": [],
                    "formula": IMAGE_FORMULAS["attention_links"],
                }
        selected_detail["attention"] = (
            None if attention is None else {
                "selected_in_sequence": attention.get("selected_in_sequence"),
                "outgoing_total": attention.get("selected_patch_outgoing_total"),
                "incoming_mean": attention.get("selected_patch_incoming_mean"),
                "top_links": attention.get("top_links", [])[:4],
            }
        )

        # logit comparisons
        probs = torch.softmax(next_logits, dim=-1)
        base_logits = self._text_baseline_logits(text_ids)
        base_probs = torch.softmax(base_logits[q_text_index], dim=-1)

        def top_tokens(vec_logits: torch.Tensor, vec_probs: torch.Tensor, base_p: torch.Tensor | None = None) -> list[dict[str, Any]]:
            vals, idx = torch.topk(vec_probs, k=min(MAX_TOP_LOGITS, vec_probs.numel()))
            rows = []
            for rank, (pval, tid) in enumerate(zip(vals.tolist(), idx.tolist()), start=1):
                row = {
                    "rank": rank, "token_id": int(tid), "piece": _tok_piece(tok, int(tid)),
                    "text": _tok_text(tok, int(tid)),
                    "prob": float(pval), "logit": float(vec_logits[int(tid)].item()),
                }
                if base_p is not None:
                    row["baseline_prob"] = float(base_p[int(tid)].item())
                    row["delta_prob"] = float(pval - base_p[int(tid)].item())
                rows.append(row)
            return rows

        def compare_logits(cur: torch.Tensor, base: torch.Tensor, cur_query: int, base_query: int) -> dict[str, Any]:
            p = torch.softmax(cur, dim=-1)
            q = torch.softmax(base, dim=-1)
            diff = (cur - base).detach()
            kl = float(torch.sum(p * (torch.log(torch.clamp(p, min=1e-12)) - torch.log(torch.clamp(q, min=1e-12)))).item())
            max_abs = float(diff.abs().max().item())
            l2 = float(torch.linalg.vector_norm(diff).item())
            dp = (p - q).detach()
            idx = torch.argsort(dp.abs(), descending=True)[:MAX_MOVERS]
            movers = []
            for tid in idx.tolist():
                movers.append({
                    "token_id": int(tid), "piece": _tok_piece(tok, int(tid)),
                    "text": _tok_text(tok, int(tid)),
                    "prob": float(p[int(tid)].item()), "baseline_prob": float(q[int(tid)].item()),
                    "delta_prob": float(dp[int(tid)].item()),
                    "logit": float(cur[int(tid)].item()), "baseline_logit": float(base[int(tid)].item()),
                })
            movers.sort(key=lambda x: (-abs(x["delta_prob"]), x["token_id"]))
            return {
                "max_abs_logit_diff": max_abs, "l2_logit_diff": l2,
                "kl_divergence": kl,
                "changed": bool(max_abs > 0.0),
                "top_movers": movers,
                "expected_token": int(torch.argmax(cur).item()),
                "baseline_expected_token": int(torch.argmax(base).item()),
                "cur_query_position": int(cur_query), "baseline_query_position": int(base_query),
                "derived_labels": "logit differences and KL computed in Python from authoritative forward logits",
            }

        vs_text = compare_logits(next_logits.detach(), base_logits[q_text_index].detach(), qpos, q_text_index)
        ablation = None
        ablation_mask = list(patch_mask)
        if 0 <= selected_patch < NUM_PATCHES and ablation_mask[selected_patch]:
            ablation_mask[selected_patch] = False
            try:
                ab = self._forward_core_locked(
                    text=text, target=None, patch_mask=ablation_mask, prefix_index=prefix_index,
                    target_label_mask=None, selected_patch=selected_patch,
                    capture_attention=False, grad=False,
                )
                ab_logits = ab["logits"]["next_logits_full"]
                ablation = {
                    "ablated_patch_id": selected_patch,
                    "ablated_visual_token_count": ab["sequence"]["visual_token_count"],
                    "sequence_length": ab["sequence"]["total_positions"],
                    "comparison": compare_logits(next_logits.detach(), ab_logits, qpos, ab["sequence"]["next_token_query_position"]),
                    "note": "logits with the selected patch masked (omitted from the visual prefix) compared with the current forward",
                }
            except MultimodalError as exc:
                ablation = {"ablated_patch_id": selected_patch, "error": exc.message,
                            "reason": exc.details.get("reason")}
        else:
            ablation = None

        logits_summary = {
            "top_k": top_tokens(next_logits.detach(), probs, base_probs),
            "probabilities_sum": float(probs.sum().item()),
            "entropy": float(-(probs * torch.log(torch.clamp(probs, min=1e-12))).sum().item()),
            "argmax_token_id": int(torch.argmax(next_logits).item()),
            "argmax_text": _tok_text(tok, int(torch.argmax(next_logits).item())),
            "next_logits_full": next_logits.detach(),
            "next_logits_digest": _tensor_sha256(next_logits.detach()),
            "all_logits_digest": _tensor_sha256(logits.detach()),
            "query_position": int(qpos),
            "text_only_baseline": {
                "top_k": top_tokens(base_logits[q_text_index], base_probs),
                "argmax_token_id": int(torch.argmax(base_logits[q_text_index]).item()),
                "argmax_text": _tok_text(tok, int(torch.argmax(base_logits[q_text_index]).item())),
                "query_position": int(q_text_index),
                "baseline_logits_digest": _tensor_sha256(base_logits[q_text_index]),
                "note": "normal decoder embedding path on the same text tokens with no visual tokens",
            },
            "effect_vs_text_only": vs_text,
            "selected_patch_ablation": ablation,
            "derived_labels": "top-k, probabilities, entropy, digests and comparisons are derived from Python logits",
        }
        result["selected_patch"] = selected_detail
        result["attention"] = attention
        result["logits"] = logits_summary
        result["revision"] = int(self.revision)
        return result

    def forward(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"text", "target", "patch_mask", "prefix_index", "label_mask", "selected_patch"})
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            img = self._require_fresh_image_locked()
            text = body.get("text", DEFAULT_PROMPT)
            if not isinstance(text, str) or not text:
                raise _err("invalid_request", "text must be a non-empty string", reason="invalid_text", field="text")
            if len(text) > MAX_PROMPT_CHARS:
                raise _err("invalid_request", f"text must be at most {MAX_PROMPT_CHARS} characters",
                           reason="text_too_long", field="text", max_chars=MAX_PROMPT_CHARS)
            target = body.get("target")
            if target is not None:
                if not isinstance(target, str):
                    raise _err("invalid_request", "target must be a string", reason="invalid_target", field="target")
                if len(target) > MAX_TARGET_CHARS:
                    raise _err("invalid_request", f"target must be at most {MAX_TARGET_CHARS} characters",
                               reason="target_too_long", field="target", max_chars=MAX_TARGET_CHARS)
                if target == "":
                    target = None
            tk = self.decoder_tok
            prompt_ids = _encode_ids(tk, text)
            if len(prompt_ids) > MAX_PROMPT_TOKENS:
                raise _err("invalid_request", f"prompt encodes to {len(prompt_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                           reason="prompt_too_many_tokens", field="text")
            prefix_index = _int_field(body.get("prefix_index"), "prefix_index", default=0,
                                      minimum=0, maximum=len(prompt_ids))
            patch_mask = self._validate_mask(body.get("patch_mask"), NUM_PATCHES, "patch_mask")
            target_ids = _encode_ids(tk, target) if target else []
            if target_ids:
                label_mask = self._validate_mask(body.get("label_mask"), len(target_ids), "label_mask")
            else:
                if body.get("label_mask") is not None:
                    raise _err("invalid_request", "label_mask requires a target string",
                               reason="label_mask_without_target", field="label_mask")
                label_mask = None
            selected_patch = _int_field(body.get("selected_patch"), "selected_patch", default=0,
                                        minimum=0, maximum=NUM_PATCHES - 1)
            res = self._forward_core_locked(
                text=text, target=target, patch_mask=patch_mask, prefix_index=prefix_index,
                target_label_mask=label_mask, selected_patch=selected_patch,
                capture_attention=True, grad=False,
            )
            # strip internal tensor
            if isinstance(res.get("logits"), dict):
                res["logits"].pop("next_logits_full", None)
            res["revision"] = int(self.revision) + 1
            self.revision += 1
            self.last_forward = copy.deepcopy(res)
            res["revision"] = int(self.revision)
            self.last_forward["revision"] = int(self.revision)
            self.invalidated = None
            self._event(
                "forward", "forward_complete", "image-conditioned forward, target scoring and selected patch trace completed",
                selected_patch=selected_patch, visual_tokens=res["sequence"]["visual_token_count"],
                positions=res["sequence"]["total_positions"],
                target_loss=(res["target"] or {}).get("loss_mean") if res.get("target") else None,
                logits_digest=res["logits"]["next_logits_digest"],
            )
            self.last_forward["revision"] = int(self.revision)
            return copy.deepcopy(self.last_forward)

    # -------------------------------------------------------------- training
    def _fixture_items(self) -> list[dict[str, Any]]:
        items = []
        for kind in SHAPE_FIXTURES:
            fx = _fixture_by_id(f"fixture-{kind}")
            norm = normalized_tensor(fx["rgb"])  # identity resize since 16x16
            items.append({
                "fixture_id": fx["fixture_id"], "shape": kind, "caption": fx["caption"],
                "prompt": DEFAULT_PROMPT, "norm": norm, "rgb": fx["rgb"],
                "sha256": _sha256_bytes(_json_bytes(fx["rgb"])),
            })
        return items

    def _ensure_training_locked(self) -> None:
        if self.training is None:
            self.training = {
                "run_id": "train-init",
                "lr": 0.05, "max_steps": DEFAULT_TRAIN_STEPS, "step": 0,
                "status": "untrained", "history": [], "paused": True,
                "optimizer": "adamw", "started_at": None,
                "fixture": "bundled-synthetic-shape-captions",
                "fixture_fingerprint": hashlib.sha256(_json_bytes([
                    {"shape": k, "caption": v["caption"]} for k, v in SHAPE_FIXTURES.items()
                ])).hexdigest(),
            }
        if self.train_params is None:
            self._make_opt_params_locked()

    def _make_opt_params_locked(self) -> None:
        self.train_params = {
            k: torch.nn.Parameter(v.detach().to(torch.float32).clone())
            for k, v in self.connector.items()
        }

    def _make_optimizer_locked(self, lr: float, state: Mapping[str, Any] | None = None) -> None:
        if self.train_params is None:
            self._make_opt_params_locked()
        opt = torch.optim.AdamW(list(self.train_params.values()), lr=float(lr),
                                betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        if state is not None:
            try:
                meta = dict(state.get("meta") or {})
                pg = meta.get("param_groups") or []
                if pg and isinstance(pg, list):
                    opt.param_groups[0]["lr"] = float(pg[0].get("lr", lr))
                    b = pg[0].get("betas")
                    if isinstance(b, list) and len(b) == 2:
                        opt.param_groups[0]["betas"] = (float(b[0]), float(b[1]))
                    opt.param_groups[0]["eps"] = float(pg[0].get("eps", 1e-8))
                    opt.param_groups[0]["weight_decay"] = float(pg[0].get("weight_decay", 0.0))
                tensors = state.get("tensors") or {}
                param_order = list(self.train_params.keys())
                sd: dict[str, Any] = {"state": {}, "param_groups": [dict(opt.param_groups[0])]}
                for idx, key in enumerate(param_order):
                    if idx not in tensors:
                        continue
                    tdict = tensors[idx]
                    if not isinstance(tdict, Mapping):
                        continue
                    ent = {str(sk): sv.clone() for sk, sv in tdict.items()}
                    # ensure step is tensor
                    if "step" in ent and not isinstance(ent["step"], torch.Tensor):
                        ent["step"] = torch.tensor(float(ent["step"]), dtype=torch.float32)
                    if ent:
                        sd["state"][idx] = ent
                if sd["state"]:
                    # torch expects step tensors as float tensor scalar (default) or int; saved as float
                    for idx, ent in sd["state"].items():
                        if "step" in ent and isinstance(ent["step"], torch.Tensor):
                            if ent["step"].numel() == 1:
                                ent["step"] = ent["step"].reshape(())
                    opt.load_state_dict(sd)
            except Exception:
                # fresh optimizer is still valid; checkpoint metadata was already validated
                pass
        self.train_optimizer = opt

    def _optimizer_state_for_save_locked(self) -> dict[str, Any] | None:
        if self.train_optimizer is None or self.train_params is None:
            return None
        try:
            sd = self.train_optimizer.state_dict()
        except Exception:
            return None
        param_order = list(self.train_params.keys())
        tensors: dict[str, torch.Tensor] = {}
        shapes: dict[str, list[int]] = {}
        for idx, key in enumerate(param_order):
            ent = sd.get("state", {}).get(idx)
            if not ent:
                continue
            for sk, sv in ent.items():
                if isinstance(sv, torch.Tensor):
                    if sv.numel() == 1 and sk != "step":
                        t = sv.detach().to(torch.float32).reshape(())
                    elif sk == "step":
                        t = torch.tensor(float(sv.item() if sv.numel() == 1 else sv.flatten()[0].item()), dtype=torch.float32)
                    else:
                        t = sv.detach().to(torch.float32).contiguous()
                    flat_key = f"p{idx}.{key}.{sk}"
                    tensors[flat_key] = t
                    shapes[flat_key] = list(t.shape)
        # model loader expects state tensor map keyed by strings in saved file, but load() returns flat dict.
        # Store optimizer tensors flattened and reconstruct in reload using metadata.
        pg = copy.deepcopy(sd.get("param_groups") or [])
        return {
            "meta": {
                "param_order": param_order,
                "param_groups": pg,
                "tensor_shapes": shapes,
                "tensor_map": {k: k for k in tensors},
            },
            "tensors": tensors,
        }

    def _restore_optimizer_from_ckpt_locked(self, opt_state: Mapping[str, Any] | None, lr: float) -> None:
        if not opt_state:
            self._make_optimizer_locked(lr)
            return
        meta = dict(opt_state.get("meta") or {})
        flat = opt_state.get("tensors") or {}
        param_order = meta.get("param_order") or list(self.train_params.keys())
        grouped: dict[int, dict[str, Any]] = {}
        for flat_key, t in flat.items():
            # format p{idx}.{param_key}.{state_key} where param_key contains dot (fc1.weight)
            if not isinstance(flat_key, str) or not flat_key.startswith("p"):
                continue
            try:
                head, rest = flat_key[1:].split(".", 1)
                idx = int(head)
            except Exception:
                continue
            # remove param key prefix
            if idx < 0 or idx >= len(param_order):
                continue
            pkey = param_order[idx]
            if rest.startswith(pkey + "."):
                sk = rest[len(pkey) + 1:]
            elif "." in rest:
                sk = rest.rsplit(".", 1)[-1]
            else:
                sk = rest
            grouped.setdefault(idx, {})[sk] = t.clone()
        state = {"meta": meta, "tensors": {idx: tdict for idx, tdict in grouped.items()}}
        self._make_optimizer_locked(lr, state)

    def train_reset(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"lr", "max_steps"})
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            lr = _finite_float(body.get("lr"), "lr", default=0.05, minimum=1e-4, maximum=1.0)
            max_steps = _int_field(body.get("max_steps"), "max_steps", default=DEFAULT_TRAIN_STEPS,
                                   minimum=1, maximum=MAX_TRAIN_STEPS)
            self._invalidate_forward_locked("connector_reset")
            self.connector = initial_connector_params()
            self.connector_steps = 0
            self.connector_trained = False
            self.connector_revision += 1
            self.loaded_checkpoint = None
            self.checkpoint_parity = None
            self.train_params = None
            self.train_optimizer = None
            self._ensure_training_locked()
            self.training.update({
                "run_id": f"run-{int(time.time() * 1000):x}", "lr": lr, "max_steps": max_steps,
                "step": 0, "status": "ready", "history": [], "paused": False,
                "started_at": time.time(), "finished_at": None,
            })
            self._make_opt_params_locked()
            self._make_optimizer_locked(lr)
            self.paused = False
            self.status = "ready"
            self.revision += 1
            self.invalidated = None
            self._event("train_reset", "train_ready", "connector reset to seeded untrained initialization; training ready",
                        lr=lr, max_steps=max_steps)
            return self._state_locked(ws)

    def _invalidate_forward_locked(self, reason: str) -> None:
        if self.last_forward is not None:
            self.last_discarded = {
                "reason": str(reason), "at": time.time(),
                "previous": {"had_forward": True, "logits_digest": (self.last_forward.get("logits") or {}).get("next_logits_digest")},
                "note": "previous forward/trace/logit result was derived from older connector weights and was released",
            }
            self.last_forward = None

    def _train_step_locked(self) -> dict[str, Any]:
        self._ensure_training_locked()
        if self.train_params is None:
            self._make_opt_params_locked()
        if self.train_optimizer is None:
            self._make_optimizer_locked((self.training or {}).get("lr", 0.05))
        assert self.training is not None
        if int(self.training.get("step", 0)) >= int(self.training.get("max_steps", DEFAULT_TRAIN_STEPS)):
            self.training["status"] = "completed"
            self.paused = True
            self.status = "completed"
            return {"stepped": False, "reason": "max_steps_reached",
                    "step": int(self.training["step"])}
        items = self._fixture_items()
        self.train_optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        per_item = []
        for item in items:
            res = self._forward_core_locked(
                text=item["prompt"], target=item["caption"],
                patch_mask=[True] * NUM_PATCHES, prefix_index=0,
                target_label_mask=[True] * len(_encode_ids(self.decoder_tok, item["caption"])),
                selected_patch=0, capture_attention=False, grad=True,
                params=self.train_params,
            )
            loss_val = res["_target_loss"]
            if loss_val is None or not math.isfinite(float(loss_val)):
                raise _err("training_failed", "fixture target loss is unavailable or non-finite",
                           status=500, reason="nonfinite_loss")
            loss_t = None
            # recompute loss tensor from returned logits to keep autograd path
            logits = res["_logits"]
            target_ids = _encode_ids(self.decoder_tok, item["caption"])
            prompt_ids = _encode_ids(self.decoder_tok, item["prompt"])
            seq = res["sequence"]
            N = int(seq["visual_token_count"])
            pref = 0
            losses_t = []
            logp = F.log_softmax(logits, dim=-1)
            for j, tid in enumerate(target_ids):
                seq_pos = int(seq["target_positions"][j])
                losses_t.append(-logp[seq_pos - 1, int(tid)])
            loss_t = torch.stack(losses_t).mean()
            total_loss = total_loss + loss_t
            per_item.append({"fixture_id": item["fixture_id"], "shape": item["shape"],
                             "caption": item["caption"], "loss": float(loss_t.detach().item()),
                             "supervised_tokens": len(target_ids)})
            # backward accumulates through shared params; must retain graph? each forward fresh graph, backward here
            (loss_t / len(items)).backward()
        # total_loss is sum of per-item means; batch mean = / len(items)
        batch_loss = float((total_loss / len(items)).detach().item())
        grad_norm_sq = 0.0
        for p in self.train_params.values():
            if p.grad is not None:
                grad_norm_sq += float(torch.sum(p.grad.detach() ** 2).item())
        grad_norm = math.sqrt(grad_norm_sq)
        if not math.isfinite(batch_loss) or not math.isfinite(grad_norm):
            self.train_optimizer.zero_grad(set_to_none=True)
            raise _err("training_failed", "non-finite loss or gradient; update aborted", status=500,
                       reason="nonfinite_update")
        lr = float(self.train_optimizer.param_groups[0]["lr"])
        self.train_optimizer.step()
        self.train_optimizer.zero_grad(set_to_none=True)
        for k, p in self.train_params.items():
            self.connector[k] = p.detach().to(torch.float32).clone()
        self.connector_steps += 1
        self.connector_trained = True
        self.connector_revision += 1
        self._invalidate_forward_locked("connector_updated")
        step = int(self.training.get("step", 0)) + 1
        self.training["step"] = step
        self.training["status"] = "running"
        point = {"step": step, "loss": batch_loss, "grad_norm": grad_norm, "lr": lr,
                 "per_item": per_item, "at": time.time()}
        self.training.setdefault("history", []).append(point)
        if len(self.training["history"]) > MAX_HISTORY:
            self.training["history"] = self.training["history"][-MAX_HISTORY:]
        self.connector_steps = step
        self.training["last_loss"] = batch_loss
        if step >= int(self.training.get("max_steps", DEFAULT_TRAIN_STEPS)):
            self.training["status"] = "completed"
            self.training["finished_at"] = time.time()
            self.paused = True
            self.status = "completed"
        else:
            self.status = "paused" if self.paused else "running"
        self.revision += 1
        return {"stepped": True, "step": step, "loss": batch_loss, "grad_norm": grad_norm,
                "lr": lr, "connector_revision": int(self.connector_revision), "point": point}

    def train_step(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"steps"})
        steps = _int_field(body.get("steps"), "steps", default=1, minimum=1, maximum=MAX_STEPS_PER_CALL)
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            self._ensure_training_locked()
            if self._stepping:
                raise _err("busy", "a training step is already in progress", status=409, reason="training_busy")
            self._stepping = True
            try:
                results = []
                for _ in range(steps):
                    r = self._train_step_locked()
                    results.append(r)
                    if not r.get("stepped"):
                        break
                    if self.paused and self.training.get("status") != "completed":
                        self.training["status"] = "paused"
                        self.status = "paused"
                        break
                if self.training is not None and self.training.get("status") == "invalidated":
                    pass
                elif self.training is not None and self.training.get("status") != "completed":
                    self.training["status"] = "paused" if self.paused else "ready"
                    self.training["paused"] = bool(self.paused)
                if self.training is not None and self.training.get("status") == "completed":
                    self.training["paused"] = True
                self.last_train_result = {"steps": results, "ran": len([r for r in results if r.get("stepped")])}
                self._event("train_step", "train_step", f"performed {len([r for r in results if r.get('stepped')])} connector optimizer step(s)",
                            step=int((self.training or {}).get("step", 0)),
                            loss=(results[-1].get("loss") if results else None))
                return self._state_locked(ws)
            finally:
                self._stepping = False

    def train_run(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"steps"})
        steps = _int_field(body.get("steps"), "steps", default=4, minimum=1, maximum=MAX_RUN_STEPS)
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            self._ensure_training_locked()
            if self._stepping:
                raise _err("busy", "a training step is already in progress", status=409, reason="training_busy")
            if self.paused:
                self._event("train_run_blocked", "paused", "training run requested while paused; no step executed")
                self.status = "paused" if self.training else self.status
                return self._state_locked(ws)
            self._stepping = True
            try:
                ran = 0
                step_results = []
                for _ in range(steps):
                    if self.paused:
                        break
                    r = self._train_step_locked()
                    step_results.append(r)
                    if not r.get("stepped"):
                        break
                    ran += 1
                    if self.training and self.training.get("status") == "completed":
                        break
                if self.training is not None and self.training.get("status") not in ("completed", "invalidated"):
                    self.training["status"] = "paused" if self.paused else "ready"
                self.last_train_result = {"steps": step_results, "ran": ran}
                self._event("train_run", "train_run", f"performed {ran} connector optimizer step(s) before stopping at a step boundary",
                            ran=ran, step=int((self.training or {}).get("step", 0)),
                            paused=bool(self.paused))
                return self._state_locked(ws)
            finally:
                self._stepping = False

    def train_pause(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if body:
            _reject_unknown(body, set())
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            self._ensure_training_locked()
            self.paused = True
            if self.training is not None and self.training.get("status") not in ("completed", "invalidated"):
                self.training["status"] = "paused"
                self.training["paused"] = True
            self.status = "paused" if self.training and self.training.get("status") != "completed" else self.status
            self._event("train_pause", "paused", "training paused; no update is in progress (clean optimizer-step boundary)",
                        step=int((self.training or {}).get("step", 0)))
            return self._state_locked(ws)

    def train_resume(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if body:
            _reject_unknown(body, set())
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            self._ensure_training_locked()
            if self.training and self.training.get("status") == "completed":
                raise _err("completed", "training run reached max_steps; reset or raise max_steps via a new start",
                           status=409, reason="training_completed")
            self.paused = False
            if self.training is not None and self.training.get("status") not in ("invalidated", "completed"):
                self.training["status"] = "ready"
                self.training["paused"] = False
            self.status = "ready"
            self._event("train_resume", "resumed", "training resumed", step=int((self.training or {}).get("step", 0)))
            return self._state_locked(ws)

    # -------------------------------------------------------------- checkpoints
    def _checkpoint_meta_locked(self) -> dict[str, Any]:
        return {
            "step": int((self.training or {}).get("step", self.connector_steps) or self.connector_steps),
            "connector_steps": int(self.connector_steps),
            "connector_revision": int(self.connector_revision),
            "lr": float((self.training or {}).get("lr", 0.05)),
            "max_steps": int((self.training or {}).get("max_steps", DEFAULT_TRAIN_STEPS)),
            "trained": bool(self.connector_trained),
            "vision_digest": self._vision_digest(),
            "decoder_digest": self.decoder_digest,
            "fixture_fingerprint": (self.training or {}).get("fixture_fingerprint"),
            "connector_digest": self._connector_digest(),
            "history": copy.deepcopy((self.training or {}).get("history") or [])[-8:],
            "run": {
                "run_id": (self.training or {}).get("run_id"),
                "completed": (self.training or {}).get("status") == "completed",
            },
            "labels": {
                "training": "connector trained only on bundled synthetic shape captions; vision encoder and decoder remain untrained/random",
                "boundary": "saved between optimizer steps; no partial gradient state is stored",
            },
        }

    def checkpoint_save(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"name"})
        name = body.get("name")
        if name is None:
            name = "connector-checkpoint"
        if not isinstance(name, str):
            raise _err("invalid_request", "name must be a string", reason="invalid_name", field="name")
        if _NAME_CTRL_RE.search(name):
            raise _err("invalid_request", "name contains control characters", reason="invalid_name", field="name")
        name = " ".join(name.replace("\t", " ").split())[:120].strip() or "connector-checkpoint"
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            if self._stepping:
                raise _err("busy", "cannot save while a training step is executing", status=409, reason="training_busy")
            if self.training is None:
                self._ensure_training_locked()
            opt_state = self._optimizer_state_for_save_locked()
            meta = self._checkpoint_meta_locked()
            # ensure all tensors finite before write
            for k, t in self.connector.items():
                if not bool(torch.isfinite(t).all()):
                    raise _err("nonfinite_connector", f"connector tensor {k} is non-finite; refusing to save",
                               status=409, reason="nonfinite_tensor")
            saved = self.store.save(name=name, connector=self.connector,
                                    optimizer_state=opt_state, meta=meta)
            self._event("checkpoint_saved", "checkpoint_saved",
                        f"saved owner-private connector checkpoint {saved['checkpoint_id']}",
                        checkpoint_id=saved["checkpoint_id"], step=meta["step"],
                        connector_revision=meta["connector_revision"])
            out = self._state_locked(ws)
            out["saved_checkpoint"] = copy.deepcopy(saved)
            return out

    def checkpoint_reload(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"checkpoint_id"})
        if "checkpoint_id" not in body:
            raise _err("invalid_request", "checkpoint_id is required", reason="missing_field", field="checkpoint_id")
        cid = self.store.validate_id(body.get("checkpoint_id"))
        with self.lock:
            self.bind(ws)
            self.ensure_decoder()
            if self._stepping:
                raise _err("busy", "cannot reload while a training step is executing", status=409, reason="training_busy")
            tensors, opt_state, man = self.store.load(cid)
            meta = man.get("meta") if isinstance(man.get("meta"), Mapping) else {}
            # compatibility validation before mutating live state
            if meta.get("vision_digest") != self._vision_digest():
                raise _err("incompatible_checkpoint", "checkpoint was saved for a different vision encoder/configuration",
                           status=409, reason="vision_mismatch")
            if meta.get("decoder_digest") != self.decoder_digest:
                raise _err("incompatible_checkpoint", "checkpoint was saved for a different scratch decoder/configuration",
                           status=409, reason="decoder_mismatch")
            assert tensors is not None
            # compute parity against current state if image available and last forward present? We can compute
            # a deterministic probe digest on current image if available, before and after loading.
            before_probe = None
            parity_probe = None
            if self.image is not None and self._check_image_fresh_locked() is None:
                try:
                    probe = self._forward_core_locked(
                        text=DEFAULT_PROMPT, target=None,
                        patch_mask=[True] * NUM_PATCHES, prefix_index=0,
                        target_label_mask=None, selected_patch=0,
                        capture_attention=False, grad=False,
                    )
                    before_probe = probe["logits"]["next_logits_digest"]
                    parity_probe = {"text": DEFAULT_PROMPT, "patch_mask": [True] * NUM_PATCHES,
                                    "prefix_index": 0, "before_connector_digest": self._connector_digest()}
                except Exception:
                    before_probe = None
            self._invalidate_forward_locked("checkpoint_reload")
            self.connector = {k: v.detach().to(torch.float32).clone() for k, v in tensors.items()}
            self.connector_revision += 1
            self.connector_steps = int(meta.get("connector_steps", meta.get("step", 0)) or 0)
            saved_step = int(meta.get("step", self.connector_steps) or self.connector_steps)
            self.connector_trained = bool(meta.get("trained", saved_step > 0))
            lr = float(meta.get("lr", 0.05))
            max_steps = int(meta.get("max_steps", DEFAULT_TRAIN_STEPS))
            self._ensure_training_locked()
            self.training.update({
                "run_id": f"reload-{cid}",
                "lr": lr, "max_steps": max_steps, "step": saved_step,
                "status": "paused", "history": copy.deepcopy(meta.get("history") or []),
                "paused": True,
                "fixture": "bundled-synthetic-shape-captions",
                "fixture_fingerprint": meta.get("fixture_fingerprint"),
            })
            self.train_params = None
            self.train_optimizer = None
            self._make_opt_params_locked()
            self._restore_optimizer_from_ckpt_locked(opt_state, lr)
            self.paused = True
            self.status = "paused"
            self.loaded_checkpoint = {
                "checkpoint_id": cid, "name": str(man.get("name") or cid),
                "step": saved_step, "connector_revision": int(self.connector_revision),
                "connector_digest": self._connector_digest(),
                "optimizer_state_restored": bool(opt_state is not None),
                "saved_meta": {
                    "vision_digest": meta.get("vision_digest"),
                    "decoder_digest": meta.get("decoder_digest"),
                    "trained": self.connector_trained,
                },
            }
            parity = None
            if before_probe is not None and self.image is not None:
                try:
                    after = self._forward_core_locked(
                        text=DEFAULT_PROMPT, target=None,
                        patch_mask=[True] * NUM_PATCHES, prefix_index=0,
                        target_label_mask=None, selected_patch=0,
                        capture_attention=False, grad=False,
                    )
                    after_probe = after["logits"]["next_logits_digest"]
                    parity = {
                        "probe_text": DEFAULT_PROMPT, "probe_patch_mask": [True] * NUM_PATCHES,
                        "before_load_digest": before_probe, "after_load_digest": after_probe,
                        "identical": bool(before_probe == after_probe),
                        "before_note": "probe computed from the connector state active immediately before this reload",
                        "saved_connector_digest": meta.get("connector_digest"),
                        "loaded_connector_digest": self._connector_digest(),
                        "matches_saved_connector_digest": bool(meta.get("connector_digest") == self._connector_digest()),
                    }
                except Exception:
                    parity = None
            if parity is None:
                parity = {
                    "probe": None,
                    "loaded_connector_digest": self._connector_digest(),
                    "saved_connector_digest": meta.get("connector_digest"),
                    "matches_saved_connector_digest": bool(meta.get("connector_digest") == self._connector_digest()),
                    "identical": bool(meta.get("connector_digest") == self._connector_digest()),
                    "note": "no active image; parity compared loaded connector tensor digests with saved manifest",
                }
            self.checkpoint_parity = parity
            self.revision += 1
            self.invalidated = None
            self._event("checkpoint_reloaded", "checkpoint_reloaded",
                        f"validated and reloaded connector checkpoint {cid}",
                        checkpoint_id=cid, step=saved_step, parity_identical=parity.get("identical"))
            out = self._state_locked(ws)
            out["reloaded_checkpoint"] = copy.deepcopy(self.loaded_checkpoint)
            out["reload_parity"] = copy.deepcopy(parity)
            return out

    def checkpoint_delete(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body)
        _reject_unknown(body, {"checkpoint_id"})
        if "checkpoint_id" not in body:
            raise _err("invalid_request", "checkpoint_id is required", reason="missing_field", field="checkpoint_id")
        with self.lock:
            self.bind(ws)
            out = self.store.delete(body.get("checkpoint_id"))
            if self.loaded_checkpoint and self.loaded_checkpoint.get("checkpoint_id") == out["checkpoint_id"]:
                self.loaded_checkpoint = None
            self._event("checkpoint_deleted", "checkpoint_deleted",
                        f"deleted connector checkpoint {out['checkpoint_id']}",
                        checkpoint_id=out["checkpoint_id"])
            st = self._state_locked(ws)
            st["deleted_checkpoint"] = out
            return st

    def reset(self, ws: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if body:
            _reject_unknown(body, set())
        with self.lock:
            self.bind(ws)
            self._invalidate_forward_locked("reset")
            self.image = None
            self.last_forward = None
            self.image_token += 1
            self.training = None
            self.train_params = None
            self.train_optimizer = None
            self.paused = True
            self.status = "untrained"
            self.revision += 1
            self.invalidated = None
            self._event("reset", "reset", "cleared selected image, trace and volatile training run (checkpoints remain)")
            return self._state_locked(ws)

    # -------------------------------------------------------------- state
    def state(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            return self._state_locked(ws)

    def _state_locked(self, ws: Any, *, include_pixels: bool = True) -> dict[str, Any]:
        self.bind(ws)
        try:
            self.ensure_decoder()
        except Exception as exc:
            # state must remain inspectable if decoder creation fails
            decoder_err = f"{type(exc).__name__}: {exc}"
        else:
            decoder_err = None
        try:
            self._check_image_fresh_locked()
        except Exception:
            pass
        image = copy.deepcopy(self.image) if self.image is not None else None
        if image is not None:
            image.pop("norm", None)
            image.pop("prep", None)
            if not include_pixels:
                image.pop("pixels", None)
        try:
            files = []
            rt = getattr(ws, "runtime", None)
            store = getattr(rt, "files", None) if rt is not None else None
            if store is not None:
                for f in store.list_files().get("files") or []:
                    files.append({
                        "file_id": f.get("file_id"), "name": f.get("name"), "size": f.get("size"),
                        "content_type": f.get("content_type"), "sha256": f.get("sha256"),
                        "created_at": f.get("created_at"), "expires_at": f.get("expires_at"),
                    })
        except Exception:
            files = []
        try:
            checkpoints = self.store.list()
        except Exception:
            checkpoints = []
        try:
            fixtures = fixture_list()
        except Exception:
            fixtures = []
        train_pub = None
        if self.training is not None:
            tr = self.training
            hist = list(tr.get("history") or [])
            train_pub = {
                "run_id": tr.get("run_id"), "lr": tr.get("lr"),
                "max_steps": tr.get("max_steps"), "step": int(tr.get("step", 0) or 0),
                "status": tr.get("status"), "paused": bool(self.paused),
                "optimizer": "adamw", "fixture": tr.get("fixture"),
                "fixture_fingerprint": tr.get("fixture_fingerprint"),
                "history": copy.deepcopy(hist[-200:]),
                "history_count": len(hist),
                "last_loss": hist[-1]["loss"] if hist else None,
                "initial_loss": hist[0]["loss"] if hist else None,
                "best_loss": (min(p["loss"] for p in hist) if hist else None),
                "completed": tr.get("status") == "completed",
                "trained_steps": int(self.connector_steps),
                "labels": {
                    "synthetic": "bundled synthetic shape-caption fixture; deterministic 16x16 shapes, synthetic captions",
                    "untrained_decoder": "vision encoder and scratch decoder remain randomly initialized/untrained; only connector parameters train",
                    "optimizer_steps": "history points are recorded after complete AdamW optimizer steps; paused saves occur at boundaries",
                },
            }
        binding = {
            **(self.binding_sig or {}),
            "workspace_id": getattr(ws, "id", None),
            "connector_revision": int(self.connector_revision),
            "connector_digest": self._connector_digest(),
            "connector_steps": int(self.connector_steps),
            "connector_trained": bool(self.connector_trained),
            "vision_digest": self._vision_digest(),
            "decoder_digest": self.decoder_digest,
        }
        return {
            "ok": True,
            "schema": MULTIMODAL_SCHEMA, "version": MULTIMODAL_VERSION,
            "workspace_id": getattr(ws, "id", None),
            "revision": int(self.revision),
            "binding": binding,
            "available": self.decoder_model is not None,
            "decoder_error": decoder_err,
            "decoder": copy.deepcopy(self.decoder_info),
            "image": image,
            "images": [
                {k: v for k, v in f.items()} for f in files
            ],
            "fixtures": fixtures,
            "last_forward": copy.deepcopy(self.last_forward),
            "connector": {
                "revision": int(self.connector_revision),
                "steps": int(self.connector_steps),
                "trained": bool(self.connector_trained),
                "status": "trained_on_synthetic_fixture" if self.connector_trained else "untrained_random_initialization",
                "param_shapes": connector_param_shapes(),
                "param_count": int(sum(v.numel() for v in self.connector.values())),
                "digest": self._connector_digest(),
                "labels": {
                    "state": ("connector has been updated by real optimizer steps on the synthetic fixture; decoder and vision encoder remain untrained"
                              if self.connector_trained else
                              "untrained example: connector, vision encoder and decoder are all random initializations; outputs are not learned image understanding"),
                    "weights": "authoritative connector tensors are kept in Python; digest is derived from exact values",
                },
            },
            "training": train_pub,
            "paused": bool(self.paused),
            "status": self.status,
            "checkpoints": checkpoints,
            "loaded_checkpoint": copy.deepcopy(self.loaded_checkpoint),
            "checkpoint_parity": copy.deepcopy(self.checkpoint_parity),
            "limits": {
                "max_image_bytes": MAX_IMAGE_BYTES, "max_image_side": MAX_IMAGE_SIDE,
                "max_image_pixels": MAX_IMAGE_PIXELS, "image_size": IMAGE_SIZE,
                "patch_size": PATCH_SIZE, "grid": [GRID, GRID], "num_patches": NUM_PATCHES,
                "patch_values": PATCH_VALUES, "vision_dim": VISION_DIM,
                "connector_hidden": CONNECTOR_HIDDEN, "decoder_dim": DECODER_DIM,
                "decoder_context": DECODER_CONTEXT, "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_target_tokens": MAX_TARGET_TOKENS, "max_train_steps": MAX_TRAIN_STEPS,
            },
            "invalidated": copy.deepcopy(self.invalidated),
            "last_discarded": copy.deepcopy(self.last_discarded),
            "events": copy.deepcopy(self.events[-MAX_EVENTS:]),
            "labels": copy.deepcopy(LABELS),
            "formulas": copy.deepcopy(IMAGE_FORMULAS),
            "tie_break": TIE_BREAK,
        }


def definitions_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": MULTIMODAL_SCHEMA,
        "version": MULTIMODAL_VERSION,
        "constants": {
            "image_size": IMAGE_SIZE, "patch_size": PATCH_SIZE, "grid": [GRID, GRID],
            "num_patches": NUM_PATCHES, "patch_values": PATCH_VALUES,
            "normalization_mean": list(NORM_MEAN), "normalization_std": list(NORM_STD),
            "vision_dim": VISION_DIM, "vision_heads": VISION_HEADS,
            "vision_ff": VISION_FF, "connector_hidden": CONNECTOR_HIDDEN,
            "decoder_dim": DECODER_DIM, "decoder_layers": DECODER_LAYERS,
            "decoder_context": DECODER_CONTEXT, "decoder_vocab": DECODER_VOCAB,
            "decoder_seed": DECODER_SEED, "vision_seed": VISION_SEED,
            "connector_seed": CONNECTOR_SEED,
            "max_image_bytes": MAX_IMAGE_BYTES, "max_image_side": MAX_IMAGE_SIDE,
            "max_image_pixels": MAX_IMAGE_PIXELS,
            "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_target_tokens": MAX_TARGET_TOKENS,
        },
        "formulas": copy.deepcopy(IMAGE_FORMULAS),
        "fixtures": [
            {"fixture_id": f"fixture-{k}", "shape": k, "caption": v["caption"],
             "prompt": DEFAULT_PROMPT, "synthetic": True}
            for k, v in SHAPE_FIXTURES.items()
        ],
        "tie_break": TIE_BREAK,
        "labels": copy.deepcopy(LABELS),
        "text_only_note": (
            "without images, ordinary text generation (v1 routes and the scratch decoder's normal embedding path) "
            "is unchanged; image input is optional and additive"
        ),
    }


def get_manager(ws: Any) -> MultimodalManager:
    mgr = getattr(ws, "multimodal_manager", None)
    if mgr is None or not isinstance(mgr, MultimodalManager):
        mgr = MultimodalManager(ws)
        ws.multimodal_manager = mgr
    return mgr
