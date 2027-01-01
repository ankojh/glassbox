"""Fast CPU training from scratch for the "Train your own model" page.

Runs a plain PyTorch loop (AdamW, cosine decay with warm-up, held-out last 5%)
on the three ``llama_2l_byte`` sizes from the model builder, without holding the
workspace's model lock or copying/recording per-step traces like ``lab.fit``.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import math
import secrets
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from safetensors.torch import load_file

from . import builder as BUILDERMOD

SCRATCH_SCHEMA = "glassbox.v2.scratch"
SCRATCH_VERSION = 1

PRESET_ID = "llama_2l_byte"
CONTEXT_LEN = 128
BATCH_SIZE = 16
LR = 3e-3
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50
MIN_LR_FRACTION = 0.1
GRAD_CLIP = 1.0
TRAIN_FRACTION = 0.95
SECONDS_PER_RUN = 60
DEFAULT_SEED = 42

VAL_SEED = 7
SAMPLE_SEED = 3
SAMPLE_PROMPT = "Once upon a time"
SAMPLE_TOKENS = 150
WRITE_TOKENS = 160
SAMPLE_TEMP = 0.7
MAX_WRITE_PROMPT_CHARS = 2000

MIN_OWN_TEXT_CHARS = 2000
MAX_OWN_TEXT_CHARS = 2_000_000
MEASURE_TIME_BUDGET = 0.10

DATA_DIR = Path(__file__).resolve().parent / "data"

_READY_TEXTS: tuple[dict[str, str], ...] = (
    {
        "id": "grimm",
        "title": "Grimms\u2019 fairy tales",
        "filename": "grimm.txt",
        "extract_after": "THE GOLDEN BIRD\n",
    },
    {
        "id": "alice",
        "title": "Alice in Wonderland",
        "filename": "alice.txt",
        "extract_after": "CHAPTER I. Down the Rabbit-Hole\n",
    },
)

# Must match frontend/src/builder/build.ts SIZES on preset llama_2l_byte.
_SIZE_DEFS: tuple[dict[str, Any], ...] = (
    {"id": "small", "label": "Small", "layers": 2, "width": 32, "heads": 4, "kv_heads": 2},
    {"id": "medium", "label": "Medium", "layers": 4, "width": 64, "heads": 4, "kv_heads": 2},
    {"id": "large", "label": "Large", "layers": 6, "width": 128, "heads": 8, "kv_heads": 4},
)

_MARKS_BASE = (0, 1, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60)
_MARKS_LARGE = (0, 2, 5, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60)


class ScratchError(Exception):
    """Structured error for scratch-training routes (never contains own_text)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 400,
        details: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


class _NonFiniteError(Exception):
    pass


class _MeasureAborted(Exception):
    pass


# ------------------------------------------------------------ thread budgeting
_ACTIVE_RUNS_LOCK = threading.Lock()
_ACTIVE_RUNS = 0


def _active_runs_enter() -> int:
    global _ACTIVE_RUNS
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUNS += 1
        return _ACTIVE_RUNS


def _active_runs_leave() -> int:
    global _ACTIVE_RUNS
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUNS = max(0, _ACTIVE_RUNS - 1)
        return _ACTIVE_RUNS


def _target_worker_threads() -> int:
    with _ACTIVE_RUNS_LOCK:
        running = max(1, _ACTIVE_RUNS)
    return min(4, max(1, 12 // running))


@lru_cache(maxsize=1)
def _load_omp_setter() -> Callable[[int], None] | None:
    """Return thread-local ``omp_set_num_threads`` so workers never mutate server defaults.

    Calling ``torch.set_num_threads`` from a worker thread changes the OpenMP
    default inherited by newly spawned server threads; GNU OpenMP's
    ``omp_set_num_threads`` updates only the calling thread's ICV on Linux.
    """
    candidates: list[Any] = [None]
    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
        for line in maps.splitlines():
            if "libgomp" in line:
                parts = line.split()
                if parts and parts[-1].endswith((".so", ".so.1")) or ".so." in (parts[-1] if parts else ""):
                    if parts[-1] not in candidates:
                        candidates.append(parts[-1])
    except Exception:
        pass
    torch_lib = Path(torch.__file__).resolve().parent / "lib" / "libgomp.so.1"
    if torch_lib.is_file() and str(torch_lib) not in candidates:
        candidates.append(str(torch_lib))
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            fn = lib.omp_set_num_threads
            fn.argtypes = [ctypes.c_int]
            fn.restype = None
            return fn
        except Exception:
            continue
    return None


def _apply_worker_threads(target: int, current: int | None) -> int:
    n = max(1, int(target))
    if current == n:
        return n
    setter = _load_omp_setter()
    if setter is not None:
        try:
            setter(n)
        except Exception:
            pass
    return n


# ----------------------------------------------------------- texts and sizes
def _make_extract(text: str, after: str, limit: int = 200) -> str:
    body = text
    if after and body.startswith(after):
        body = body[len(after):]
    body = " ".join(body.split())
    if len(body) <= limit:
        return body
    cut = body[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or body[:limit].rstrip()) + " \u2026"


@lru_cache(maxsize=len(_READY_TEXTS))
def _load_ready_text(text_id: str) -> tuple[str, dict[str, Any]]:
    meta = next((t for t in _READY_TEXTS if t["id"] == text_id), None)
    if meta is None:
        raise ScratchError("invalid_request", "Choose one of the available texts or paste your own.", status=400)
    path = DATA_DIR / meta["filename"]
    if not path.is_file():
        raise ScratchError("not_found", f"The text file for {meta['title']} is missing on the server.", status=500)
    raw = path.read_text(encoding="utf-8")
    info = {
        "id": meta["id"],
        "title": meta["title"],
        "letters": len(raw),
        "extract": _make_extract(raw, meta["extract_after"]),
    }
    return raw, info


def ready_texts_public() -> list[dict[str, Any]]:
    return [copy.deepcopy(_load_ready_text(t["id"])[1]) for t in _READY_TEXTS]


def _size_spec(size_id: str, *, name: str) -> dict[str, Any]:
    sdef = next((s for s in _SIZE_DEFS if s["id"] == size_id), None)
    if sdef is None:
        raise ScratchError("invalid_request", "Choose Small, Medium or Large.", status=400)
    return {
        "preset": PRESET_ID,
        "spec": {
            "name": name,
            "num_hidden_layers": int(sdef["layers"]),
            "hidden_size": int(sdef["width"]),
            "num_attention_heads": int(sdef["heads"]),
            "num_key_value_heads": int(sdef["kv_heads"]),
            "head_dim": int(sdef["width"]) // int(sdef["heads"]),
        },
    }


def _model_name_for(text_title: str, size_label: str) -> str:
    safe_title = text_title.replace("\u2019", "").replace("'", "")
    name = f"{safe_title} - {size_label}"
    if len(name) > 48:
        name = name[:48].rstrip(" ._-")
    if not BUILDERMOD._NAME_RE.match(name):
        name = f"scratch-{size_label.lower()}"
    return name


@lru_cache(maxsize=1)
def _sizes_table() -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    for sdef in _SIZE_DEFS:
        res = BUILDERMOD.validate_request(_size_spec(sdef["id"], name=f"scratch-{sdef['id']}"))
        if not res["valid"] or res["preview"] is None:
            raise ScratchError("internal_error", f"Could not validate size {sdef['label']}.", status=500)
        params = int(res["preview"]["params"]["total"])
        out.append({
            "id": sdef["id"],
            "label": sdef["label"],
            "params": params,
            "layers": int(sdef["layers"]),
            "width": int(sdef["width"]),
            "heads": int(sdef["heads"]),
            "kv_heads": int(sdef["kv_heads"]),
        })
    return tuple(out)


def sizes_public() -> list[dict[str, Any]]:
    return [dict(s) for s in _sizes_table()]


def _get_size_info(size_id: Any) -> dict[str, Any]:
    if not isinstance(size_id, str):
        raise ScratchError("invalid_request", "Choose Small, Medium or Large.", status=400)
    sid = size_id.strip().lower()
    for s in _sizes_table():
        if s["id"] == sid:
            return dict(s)
    raise ScratchError("invalid_request", "Choose Small, Medium or Large.", status=400)


# ----------------------------------------------------------- model definition
def _build_rope_tables(max_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    # Matches lab.model.Model.rope (split-half / rotate_half, non-interleaved).
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = torch.arange(max_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos, sin = ang.cos(), ang.sin()
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, dh]; cos, sin: [T, dh]
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos[None, None, :, :] + rot * sin[None, None, :, :]


class _ScratchBlock(nn.Module):
    def __init__(self, d: int, h: int, kv: int, ff: int, eps: float):
        super().__init__()
        self.h = int(h)
        self.kv = int(kv)
        self.hd = d // h
        self.rep = self.h // self.kv
        self.n1 = nn.RMSNorm(d, eps=eps)
        self.n2 = nn.RMSNorm(d, eps=eps)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, ff, bias=False)
        self.u = nn.Linear(d, ff, bias=False)
        self.dn = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        z = self.n1(x)
        q = _apply_rope(self.q(z).view(b, t, self.h, self.hd).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k(z).view(b, t, self.kv, self.hd).transpose(1, 2), cos, sin)
        v = self.v(z).view(b, t, self.kv, self.hd).transpose(1, 2)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
        z = self.n2(x)
        return x + self.dn(F.silu(self.g(z)) * self.u(z))

    def forward_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_k: torch.Tensor | None,
        past_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        z = self.n1(x)
        q = _apply_rope(self.q(z).view(b, t, self.h, self.hd).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k(z).view(b, t, self.kv, self.hd).transpose(1, 2), cos, sin)
        v = self.v(z).view(b, t, self.kv, self.hd).transpose(1, 2)
        if past_k is not None and past_v is not None:
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        ke = k.repeat_interleave(self.rep, dim=1) if self.rep > 1 else k
        ve = v.repeat_interleave(self.rep, dim=1) if self.rep > 1 else v
        attn = F.scaled_dot_product_attention(q, ke, ve, is_causal=(t > 1 and past_k is None))
        x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
        z = self.n2(x)
        return x + self.dn(F.silu(self.g(z)) * self.u(z)), k, v


class ScratchModel(nn.Module):
    """Compact Llama-style causal LM with shapes, norm, RoPE and tie matching Model."""

    def __init__(self, resolved: Mapping[str, Any]):
        super().__init__()
        self.vocab_size = int(resolved["vocab_size"])
        self.context_len = int(resolved["max_position_embeddings"])
        d = int(resolved["hidden_size"])
        layers = int(resolved["layer_count"])
        heads = int(resolved["num_attention_heads"])
        kv_heads = int(resolved["num_key_value_heads"])
        ff = int(resolved["intermediate_size"])
        eps = float(resolved["norm_eps"])
        theta = float(resolved["rope_theta"])
        self.e = nn.Embedding(self.vocab_size, d)
        self.b = nn.ModuleList(_ScratchBlock(d, heads, kv_heads, ff, eps) for _ in range(layers))
        self.n = nn.RMSNorm(d, eps=eps)
        cos, sin = _build_rope_tables(self.context_len, d // heads, theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        h = self.e(x)
        for blk in self.b:
            h = blk(h, cos, sin)
        return F.linear(self.n(h), self.e.weight)

    def forward_kv(
        self,
        x: torch.Tensor,
        pos_start: int,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        t = x.shape[1]
        cos, sin = self.cos[pos_start:pos_start + t], self.sin[pos_start:pos_start + t]
        h = self.e(x)
        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.b):
            pk, pv = past[i] if past is not None else (None, None)
            h, nk, nv = blk.forward_kv(h, cos, sin, pk, pv)
            new_past.append((nk, nv))
        return F.linear(self.n(h[:, -1:]), self.e.weight)[:, 0], new_past

    def load_builder_tensors(self, tensors: Mapping[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.e.weight.copy_(tensors["model.embed_tokens.weight"])
            self.n.weight.copy_(tensors["model.norm.weight"])
            for i, blk in enumerate(self.b):
                p = f"model.layers.{i}."
                blk.n1.weight.copy_(tensors[p + "input_layernorm.weight"])
                blk.n2.weight.copy_(tensors[p + "post_attention_layernorm.weight"])
                blk.q.weight.copy_(tensors[p + "self_attn.q_proj.weight"])
                blk.k.weight.copy_(tensors[p + "self_attn.k_proj.weight"])
                blk.v.weight.copy_(tensors[p + "self_attn.v_proj.weight"])
                blk.o.weight.copy_(tensors[p + "self_attn.o_proj.weight"])
                blk.g.weight.copy_(tensors[p + "mlp.gate_proj.weight"])
                blk.u.weight.copy_(tensors[p + "mlp.up_proj.weight"])
                blk.dn.weight.copy_(tensors[p + "mlp.down_proj.weight"])

    def export_builder_tensors(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.e.weight.detach().to("cpu", torch.float32).contiguous().clone(),
        }
        for i, blk in enumerate(self.b):
            p = f"model.layers.{i}."
            out[p + "input_layernorm.weight"] = blk.n1.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "post_attention_layernorm.weight"] = blk.n2.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "self_attn.q_proj.weight"] = blk.q.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "self_attn.k_proj.weight"] = blk.k.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "self_attn.v_proj.weight"] = blk.v.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "self_attn.o_proj.weight"] = blk.o.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "mlp.gate_proj.weight"] = blk.g.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "mlp.up_proj.weight"] = blk.u.weight.detach().to("cpu", torch.float32).contiguous().clone()
            out[p + "mlp.down_proj.weight"] = blk.dn.weight.detach().to("cpu", torch.float32).contiguous().clone()
        out["model.norm.weight"] = self.n.weight.detach().to("cpu", torch.float32).contiguous().clone()
        return out


def build_initial_bundle(size_id: str, *, name: str) -> dict[str, Any]:
    """Validate and initialize a ``llama_2l_byte`` model using the builder."""
    req = _size_spec(size_id, name=name)
    res = BUILDERMOD.validate_request(req)
    if not res["valid"] or res["config"] is None or res["tokenizer"] is None:
        raise ScratchError("invalid_config", "Could not set up that model size.", status=400)
    resolved = res["resolved"]
    shapes = BUILDERMOD._tensor_shapes(
        resolved["family"],
        resolved["vocab_size"],
        resolved["max_position_embeddings"],
        resolved["layer_count"],
        resolved["hidden_size"],
        resolved["num_attention_heads"],
        resolved["num_key_value_heads"],
        resolved["head_dim"],
        resolved["intermediate_size"],
        bool(resolved["tie_word_embeddings"]),
        bool(resolved["attention_bias"]),
    )
    tensors = BUILDERMOD.build_tensors(resolved, res["config"], shapes)
    model = ScratchModel(resolved)
    model.load_builder_tensors(tensors)
    return {
        "spec": res["spec"],
        "resolved": resolved,
        "config": res["config"],
        "tokenizer": res["tokenizer"],
        "model": model,
    }


def _decode_safe(token_ids: Sequence[int]) -> str:
    raw = bytes(c for c in token_ids if 0 <= c < 256).decode("utf-8", "replace")
    chars: list[str] = []
    for ch in raw:
        code = ord(ch)
        if ch == "\t":
            chars.append(" ")
        elif ch == "\n" or (code >= 32 and code != 127 and not (128 <= code <= 159)):
            chars.append(ch)
        else:
            chars.append("\ufffd")
    return "".join(chars)


def _sample_tokens(
    model: ScratchModel,
    start_ids: Sequence[int],
    n_tokens: int,
    *,
    temperature: float,
    seed: int,
    abort: Callable[[], bool] | None = None,
) -> list[int]:
    ctx = model.context_len
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & ((1 << 63) - 1))
    seed_seq = list(start_ids) if start_ids else [256]
    x = torch.tensor([seed_seq], dtype=torch.long)
    generated: list[int] = []
    with torch.no_grad():
        past = None
        init_logits = None
        if x.shape[1] <= ctx:
            if abort is not None and abort():
                raise _MeasureAborted()
            init_logits, past = model.forward_kv(x, 0, None)
        for step in range(int(n_tokens)):
            if abort is not None and abort():
                raise _MeasureAborted()
            if step == 0 and init_logits is not None:
                logits = init_logits[0]
            elif x.shape[1] <= ctx and past is not None:
                lg, past = model.forward_kv(x[:, -1:], x.shape[1] - 1, past)
                logits = lg[0]
            else:
                logits = model(x[:, -ctx:])[0, -1]
            if not bool(torch.isfinite(logits).all()):
                raise _NonFiniteError("non-finite logits while writing")
            scaled = logits / float(temperature)
            probs = torch.softmax(scaled, dim=-1)
            if not bool(torch.isfinite(probs).all()):
                raise _NonFiniteError("non-finite probabilities while writing")
            nxt = torch.multinomial(probs, 1, generator=gen)
            tok_id = int(nxt.item())
            generated.append(tok_id)
            x = torch.cat([x, nxt[None]], dim=1)
    return generated


def _sample_batch(
    data: torch.Tensor,
    start: int,
    end: int,
    batch_size: int,
    seq_len: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    span = end - start
    t_len = min(int(seq_len), span - 1)
    if t_len < 1:
        raise ValueError("text slice is too short for a training batch")
    hi = end - t_len - 1
    if hi <= start:
        idx = torch.full((batch_size,), start, dtype=torch.long)
    else:
        idx = torch.randint(start, hi, (batch_size,), generator=gen)
    rows = torch.stack([data[int(j):int(j) + t_len + 1] for j in idx.tolist()]).to(torch.long)
    return rows[:, :-1], rows[:, 1:]


def _marks_for_segment(size_id: str, start_total: int, end_total: int) -> list[int]:
    if start_total == 0:
        base = _MARKS_LARGE if size_id == "large" else _MARKS_BASE
        return [int(m) for m in base if m <= end_total]
    step = 10 if size_id == "large" else 5
    marks = list(range(start_total + step, end_total, step))
    marks.append(end_total)
    return marks


def _validate_and_load_text(body: Mapping[str, Any]) -> tuple[bytes, dict[str, Any]]:
    text_choice = body.get("text")
    if not isinstance(text_choice, str):
        raise ScratchError("invalid_request", "Choose a text to train on.", status=400)
    choice = text_choice.strip().lower()
    if choice in ("grimm", "alice"):
        raw, info = _load_ready_text(choice)
        return raw.encode("utf-8"), {"id": info["id"], "title": info["title"], "letters": info["letters"]}
    if choice == "own":
        own = body.get("own_text")
        if not isinstance(own, str):
            raise ScratchError("invalid_request", "Paste your own text or choose a file first.", status=400)
        cleaned = own.replace("\r\n", "\n").replace("\r", "\n").strip()
        length = len(cleaned)
        if length < MIN_OWN_TEXT_CHARS:
            raise ScratchError(
                "invalid_request",
                f"Your text is too short ({length:,} characters). Use at least {MIN_OWN_TEXT_CHARS:,} characters.",
                status=400,
                details={"reason": "own_text_too_short", "letters": length, "min_chars": MIN_OWN_TEXT_CHARS},
            )
        if length > MAX_OWN_TEXT_CHARS:
            raise ScratchError(
                "invalid_request",
                f"Your text is too long ({length:,} characters). Use at most {MAX_OWN_TEXT_CHARS:,} characters.",
                status=400,
                details={"reason": "own_text_too_long", "letters": length, "max_chars": MAX_OWN_TEXT_CHARS},
            )
        return cleaned.encode("utf-8"), {"id": "own", "title": "Your own text", "letters": length}
    raise ScratchError("invalid_request", "Choose Grimms\u2019 fairy tales, Alice in Wonderland, or your own text.", status=400)


# -------------------------------------------------------------- run and manager
class ScratchRun:
    def __init__(
        self,
        *,
        run_id: str,
        text_info: dict[str, Any],
        size_info: dict[str, Any],
        raw_bytes: bytes,
        store: BUILDERMOD.BuiltModelStore,
        delete_if_unused: Callable[[str], bool],
    ):
        self.run_id = run_id
        self.text_info = dict(text_info)
        self.size_info = dict(size_info)
        self._store = store
        self._delete_if_unused = delete_if_unused

        self._state_lock = threading.Lock()
        self._weights_lock = threading.Lock()
        self._op_lock = threading.Lock()

        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_counted = False

        self.data: torch.Tensor | None = torch.tensor(list(raw_bytes), dtype=torch.uint8)
        self.split_n = int(len(self.data) * TRAIN_FRACTION)
        if len(self.data) - self.split_n < 2:
            self.split_n = max(2, len(self.data) - 2)

        model_name = _model_name_for(text_info["title"], size_info["label"])
        bundle = build_initial_bundle(size_info["id"], name=model_name)
        self._spec: dict[str, Any] = bundle["spec"]
        self._resolved: dict[str, Any] = bundle["resolved"]
        self._config: dict[str, Any] = bundle["config"]
        self._tokenizer: dict[str, Any] = bundle["tokenizer"]
        self._model_name = model_name
        self._model: ScratchModel | None = bundle["model"]
        self._optimizer: torch.optim.AdamW | None = torch.optim.AdamW(
            self._model.parameters(), LR, weight_decay=WEIGHT_DECAY
        )
        self._batch_gen = torch.Generator(device="cpu")
        self._batch_gen.manual_seed(DEFAULT_SEED)

        self.status = "training"
        self.spent = 0.0
        self.seconds_total = SECONDS_PER_RUN
        self.rounds = 0
        self.threads = 1
        self.stopped_early = False
        self.measure_spent = 0.0
        self.marks: list[int] = _marks_for_segment(size_info["id"], 0, SECONDS_PER_RUN)
        self.points: list[dict[str, Any]] = []
        self.model_id: str | None = None
        self.prev_model_id: str | None = None
        self.stale_model_ids: list[str] = []
        self.used_model_id: str | None = None
        self.previous_model: dict[str, str] | None = None
        self.previous_compose: dict[str, Any] | None = None
        self._previous_recorded = False
        self.error: str | None = None
        self._seg_start: float | None = None
        self._seg_base_spent = 0.0
        self._released = False

    def _live_spent_locked(self) -> float:
        if self.status == "training" and self._seg_start is not None:
            return self._seg_base_spent + max(0.0, time.monotonic() - self._seg_start)
        return self.spent

    def _commit_spent_locked(self) -> float:
        if self._seg_start is not None:
            self.spent = self._seg_base_spent + max(0.0, time.monotonic() - self._seg_start)
            self._seg_start = None
            self._seg_base_spent = self.spent
        return self.spent

    def _enter_active_locked(self) -> None:
        if not self._active_counted:
            _active_runs_enter()
            self._active_counted = True

    def _leave_active_locked(self) -> None:
        if self._active_counted:
            _active_runs_leave()
            self._active_counted = False

    def public(self) -> dict[str, Any]:
        with self._state_lock:
            return self.public_locked()

    def start_worker(self) -> None:
        with self._state_lock:
            self._pause_event.clear()
            self._stop_event.clear()
            self.status = "training"
            self.error = None
            self._seg_base_spent = self.spent
            self._seg_start = time.monotonic()
            self._enter_active_locked()
            t = threading.Thread(target=self._worker, name=f"scratch-{self.run_id}", daemon=True)
            self._thread = t
            t.start()

    def _measure_point(
        self,
        model: ScratchModel,
        data: torch.Tensor,
        *,
        abort: Callable[[], bool] | None = None,
    ) -> tuple[float, str]:
        if abort is not None and abort():
            raise _MeasureAborted()
        vg = torch.Generator(device="cpu")
        vg.manual_seed(VAL_SEED)
        xv, yv = _sample_batch(data, self.split_n, len(data), BATCH_SIZE, CONTEXT_LEN, vg)
        with torch.no_grad():
            loss_t = F.cross_entropy(model(xv).flatten(0, 1), yv.flatten())
            loss = float(loss_t.item())
        if not math.isfinite(loss):
            raise _NonFiniteError("non-finite held-out loss")
        prompt_ids = list(SAMPLE_PROMPT.encode("utf-8"))
        gen_ids = _sample_tokens(
            model, prompt_ids, SAMPLE_TOKENS, temperature=SAMPLE_TEMP, seed=SAMPLE_SEED, abort=abort
        )
        text = SAMPLE_PROMPT + _decode_safe(gen_ids)
        return loss, text

    def _record_point(
        self,
        model: ScratchModel,
        data: torch.Tensor,
        *,
        force: bool = False,
        abort: Callable[[], bool] | None = None,
    ) -> None:
        with self._state_lock:
            rounds_now = self.rounds
            if not force and self.points and self.points[-1]["rounds"] == rounds_now:
                return
            if self.status != "training" and not force:
                return
        t0 = time.monotonic()
        try:
            loss, text = self._measure_point(model, data, abort=abort)
        except _MeasureAborted:
            return
        dt = max(0.0, time.monotonic() - t0)
        with self._state_lock:
            if self._cancel_event.is_set() or (abort is not None and abort()):
                return
            self.measure_spent += dt
            spent_pt = min(float(self.seconds_total), round(self._live_spent_locked(), 1))
            pt = {
                "s": spent_pt,
                "rounds": int(rounds_now),
                "loss": round(loss, 3),
                "text": text,
            }
            if self.points and self.points[-1]["rounds"] == rounds_now:
                self.points[-1] = pt
            else:
                self.points.append(pt)

    def _check_finite_weights(self, model: ScratchModel) -> None:
        for p in model.parameters():
            if not bool(torch.isfinite(p).all()):
                raise _NonFiniteError("non-finite model weights")

    def _save_model(self, model: ScratchModel, spent: float, rounds: int, last_loss: float | None) -> str:
        self._check_finite_weights(model)
        tensors = model.export_builder_tensors()
        dist = BUILDERMOD.distribution_report(tensors, self._resolved)
        seconds_rounded = round(float(spent), 1)
        trained_meta = {
            "text_id": self.text_info["id"],
            "text_title": self.text_info["title"],
            "size": self.size_info["id"],
            "size_label": self.size_info["label"],
            "rounds": int(rounds),
            "seconds": seconds_rounded,
            "held_out_loss": round(float(last_loss), 3) if last_loss is not None else None,
        }
        saved = self._store.save_checkpoint(
            name=self._model_name,
            spec=self._spec,
            resolved=self._resolved,
            config=self._config,
            tokenizer=self._tokenizer,
            tensors=tensors,
            distributions=dist,
            preset=PRESET_ID,
            trained=trained_meta,
        )
        return str(saved["model_id"])

    def _finalize_finished(self, *, stopped_early: bool) -> None:
        with self._state_lock:
            if self._cancel_event.is_set() or self._released or self.status == "failed":
                return
            model = self._model
            data = self.data
            if model is None or data is None:
                return
            spent = self._commit_spent_locked()
            rounds = self.rounds
            prev_id = self.prev_model_id
            last_rounds = self.points[-1]["rounds"] if self.points else -1
        try:
            self._check_finite_weights(model)
            if rounds > last_rounds:
                self._record_point(
                    model, data, force=True, abort=lambda: self._cancel_event.is_set()
                )
            with self._state_lock:
                if self._cancel_event.is_set() or self._released:
                    return
                last_loss = self.points[-1]["loss"] if self.points else None
                spent = self.spent
                rounds = self.rounds
            new_model_id = self._save_model(model, spent, rounds, last_loss)
        except _NonFiniteError:
            self._fail("Training stopped because the numbers stopped being valid. Try starting again or using a smaller size.")
            return
        except Exception:
            self._fail("Could not save the finished model. Try starting again.")
            return

        with self._state_lock:
            if self._cancel_event.is_set() or self._released:
                try:
                    self._store.remove_checkpoint(new_model_id)
                except Exception:
                    pass
                return
            self.model_id = new_model_id
            if prev_id and prev_id != new_model_id and prev_id not in self.stale_model_ids:
                self.stale_model_ids.append(prev_id)
            self.prev_model_id = None
            self.stopped_early = bool(stopped_early)
            self.status = "finished"
            self.error = None
            self._leave_active_locked()

        self.cleanup_stale_models(keep_id=new_model_id)

    def cleanup_stale_models(self, *, keep_id: str | None = None) -> None:
        with self._state_lock:
            candidates = list(self.stale_model_ids)
        remaining: list[str] = []
        for mid in candidates:
            if keep_id and mid == keep_id:
                remaining.append(mid)
                continue
            try:
                if not self._delete_if_unused(mid):
                    remaining.append(mid)
            except Exception:
                remaining.append(mid)
        with self._state_lock:
            # Preserve any ids appended concurrently while we were deleting.
            for extra in self.stale_model_ids:
                if extra not in candidates and extra not in remaining:
                    remaining.append(extra)
            self.stale_model_ids = remaining

    def _restore_prev_model(self, prev_id: str) -> bool:
        try:
            sf_path = self._store.path_for(prev_id) / "model.safetensors"
            if not sf_path.is_file():
                return False
            tensors = load_file(str(sf_path), device="cpu")
            restored = ScratchModel(self._resolved)
            restored.load_builder_tensors(tensors)
            restored.eval()
            with self._weights_lock:
                self._model = restored
                self._optimizer = None
            return True
        except Exception:
            return False

    def _fail(self, message: str) -> None:
        with self._state_lock:
            self._commit_spent_locked()
            prev_id = self.prev_model_id
            self.prev_model_id = None
            self.status = "failed"
            self.error = str(message)
            self.model_id = None
            self._leave_active_locked()
        if prev_id and self._restore_prev_model(prev_id):
            with self._state_lock:
                if not self._released:
                    self.model_id = prev_id
        else:
            with self._weights_lock:
                self._model = None
                self._optimizer = None

    def _worker(self) -> None:
        cur_threads: int | None = None
        try:
            # Trigger PyTorch's per-thread OpenMP initialization before setting our cap,
            # otherwise the first torch op resets this worker thread back to the server default.
            _ = torch.get_num_threads()
            while True:
                with self._state_lock:
                    if self._cancel_event.is_set() or self._released:
                        return
                    if self._stop_event.is_set():
                        stop_now = True
                        pause_now = False
                    elif self._pause_event.is_set():
                        stop_now = False
                        pause_now = True
                    else:
                        stop_now = False
                        pause_now = False
                    model = self._model
                    opt = self._optimizer
                    data = self.data
                    spent_now = self._live_spent_locked()
                    total = float(self.seconds_total)
                    rounds_now = self.rounds
                    measure_spent = self.measure_spent
                    next_mark = self.marks[0] if self.marks else None

                if model is None or opt is None or data is None:
                    return
                if stop_now:
                    self._finalize_finished(stopped_early=True)
                    return
                if pause_now:
                    with self._state_lock:
                        self._commit_spent_locked()
                        if not self._cancel_event.is_set() and self.status == "training":
                            self.status = "paused"
                        self._leave_active_locked()
                    return

                target = _target_worker_threads()
                if target != cur_threads:
                    cur_threads = _apply_worker_threads(target, cur_threads)
                    with self._state_lock:
                        self.threads = cur_threads

                if next_mark is not None and spent_now >= float(next_mark):
                    with self._state_lock:
                        if self.marks and self.marks[0] == next_mark:
                            self.marks.pop(0)
                    is_boundary = next_mark == 0 or next_mark >= int(total)
                    within_budget = measure_spent <= MEASURE_TIME_BUDGET * max(spent_now, 1.0)
                    if is_boundary or within_budget:
                        self._record_point(
                            model,
                            data,
                            force=is_boundary,
                            abort=lambda: (
                                self._cancel_event.is_set()
                                if next_mark >= int(total)
                                else (
                                    self._pause_event.is_set()
                                    or self._stop_event.is_set()
                                    or self._cancel_event.is_set()
                                )
                            ),
                        )
                        with self._state_lock:
                            spent_now = self._live_spent_locked()
                    continue

                if spent_now >= total:
                    self._finalize_finished(stopped_early=False)
                    return

                progress = min(1.0, max(0.0, spent_now / max(1.0, total)))
                warmup = min(1.0, (rounds_now + 1) / float(WARMUP_STEPS))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress)) * (1.0 - MIN_LR_FRACTION) + MIN_LR_FRACTION
                lr = LR * warmup * cosine
                for pg in opt.param_groups:
                    pg["lr"] = lr

                x, y = _sample_batch(data, 0, self.split_n, BATCH_SIZE, CONTEXT_LEN, self._batch_gen)
                with self._weights_lock:
                    opt.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                    if not bool(torch.isfinite(loss)):
                        raise _NonFiniteError("non-finite training loss")
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    if not math.isfinite(float(grad_norm)):
                        raise _NonFiniteError("non-finite gradient norm")
                    opt.step()

                with self._state_lock:
                    self.rounds += 1
        except _NonFiniteError:
            self._fail("Training stopped because the numbers stopped being valid. Try starting again or using a smaller size.")
        except Exception:
            self._fail("Training stopped unexpectedly. Try starting again.")
        finally:
            with self._state_lock:
                self._leave_active_locked()
                self._thread = None

    def pause(self) -> tuple[bool, dict[str, Any]]:
        with self._op_lock:
            with self._state_lock:
                if self.status == "paused":
                    return False, self.public_locked()
                if self.status != "training":
                    return False, self.public_locked()
                self._pause_event.set()
                t = self._thread
            if t is not None and t is not threading.current_thread():
                t.join(timeout=10.0)
            with self._state_lock:
                if self._thread is None and self.status == "training":
                    self._commit_spent_locked()
                    self.status = "paused"
                    self._leave_active_locked()
                changed = self.status == "paused"
                return changed, self.public_locked()

    def resume(self) -> tuple[bool, dict[str, Any]]:
        with self._op_lock:
            with self._state_lock:
                if self.status == "training":
                    return False, self.public_locked()
                if self.status != "paused":
                    raise ScratchError("invalid_state", "Only a paused run can continue.", status=409)
                t = self._thread
            if t is not None and t is not threading.current_thread():
                t.join(timeout=10.0)
            self.start_worker()
            return True, self.public()

    def stop(self) -> tuple[bool, dict[str, Any]]:
        with self._op_lock:
            with self._state_lock:
                if self.status == "finished":
                    return False, self.public_locked()
                if self.status == "failed":
                    raise ScratchError("invalid_state", "This run failed and cannot be kept.", status=409)
                if self.status == "paused":
                    t = None
                    was_paused = True
                else:
                    self._stop_event.set()
                    t = self._thread
                    was_paused = False
            if was_paused:
                self._finalize_finished(stopped_early=True)
            elif t is not None and t is not threading.current_thread():
                t.join(timeout=15.0)
            with self._state_lock:
                return self.status == "finished", self.public_locked()

    def more(self) -> dict[str, Any]:
        with self._op_lock:
            with self._state_lock:
                if self.status == "training":
                    raise ScratchError("busy", "This model is already training.", status=409)
                if self.status != "finished":
                    raise ScratchError("invalid_state", "Finish this run before training another minute.", status=409)
                if self._model is None or self._optimizer is None or self.data is None:
                    raise ScratchError("invalid_state", "This run is no longer in memory. Start a new one.", status=409)
                old_total = int(self.seconds_total)
                base_spent = self.spent if self.stopped_early else max(self.spent, float(old_total))
                mark_start = int(math.floor(base_spent)) if self.stopped_early else old_total
                new_total = (mark_start + SECONDS_PER_RUN) if self.stopped_early else (old_total + SECONDS_PER_RUN)
                self.seconds_total = new_total
                self.spent = base_spent
                self.prev_model_id = self.model_id
                self.model_id = None
                self.stopped_early = False
                self.marks = _marks_for_segment(self.size_info["id"], mark_start, new_total)
            self.start_worker()
            return self.public()

    def write(self, start: str, *, seed: int | None = None, tokens: int = WRITE_TOKENS) -> dict[str, Any]:
        if not isinstance(start, str):
            raise ScratchError("invalid_request", "Give some starting text to continue.", status=400)
        if len(start) > MAX_WRITE_PROMPT_CHARS:
            raise ScratchError(
                "invalid_request",
                f"Starting text is too long (at most {MAX_WRITE_PROMPT_CHARS:,} characters).",
                status=400,
            )
        with self._state_lock:
            model = self._model
            status = self.status
            model_id = self.model_id
            resolved = self._resolved
        if model is None or (status == "failed" and not model_id):
            raise ScratchError("invalid_state", "This model is not ready to write.", status=409)
        clone = ScratchModel(resolved)
        with self._weights_lock:
            clone.load_state_dict(model.state_dict(), strict=True)
        clone.eval()
        prompt_ids = list(start.encode("utf-8"))
        use_seed = int(seed) if seed is not None else secrets.randbits(63)
        gen_ids = _sample_tokens(clone, prompt_ids, int(tokens), temperature=SAMPLE_TEMP, seed=use_seed)
        cont = _decode_safe(gen_ids)
        return {
            "ok": True,
            "start": start,
            "continuation": cont,
            "text": start + cont,
            "tokens": len(gen_ids),
        }

    def copy_previous_from(self, other: "ScratchRun") -> None:
        with other._state_lock:
            prev_model = dict(other.previous_model) if other.previous_model else None
            prev_compose = copy.deepcopy(other.previous_compose) if other.previous_compose else None
            recorded = bool(other._previous_recorded)
        if not recorded:
            return
        with self._state_lock:
            if self._previous_recorded:
                return
            self._previous_recorded = True
            self.previous_model = prev_model
            self.previous_compose = prev_compose

    def record_previous(
        self,
        model_info: Mapping[str, Any] | None,
        compose: Mapping[str, Any] | None,
    ) -> None:
        with self._state_lock:
            if self._previous_recorded:
                return
            self._previous_recorded = True
            if isinstance(model_info, Mapping) and model_info.get("id"):
                mid = str(model_info["id"])
                self.previous_model = {"id": mid, "name": str(model_info.get("name") or mid)}
            else:
                self.previous_model = None
            self.previous_compose = copy.deepcopy(dict(compose)) if isinstance(compose, Mapping) else None

    def mark_used(self, model_id: str) -> None:
        with self._state_lock:
            self.used_model_id = str(model_id)

    def public_locked(self) -> dict[str, Any]:
        done = min(float(self.seconds_total), round(self._live_spent_locked(), 1))
        return {
            "run_id": self.run_id,
            "status": self.status,
            "text": dict(self.text_info),
            "size": dict(self.size_info),
            "seconds_done": done,
            "seconds_total": int(self.seconds_total),
            "rounds": int(self.rounds),
            "threads": int(self.threads),
            "stopped_early": bool(self.stopped_early),
            "points": copy.deepcopy(self.points),
            "model_id": self.model_id,
            "model_name": self._model_name if self.model_id else None,
            "used": bool(self.model_id and self.used_model_id == self.model_id),
            "used_model_id": self.used_model_id,
            "previous_model": dict(self.previous_model) if self.previous_model else None,
            "previous_compose": copy.deepcopy(self.previous_compose) if self.previous_compose else None,
            "error": self.error,
        }

    def release(self, *, wait: bool = True) -> None:
        with self._state_lock:
            self._released = True
            self._cancel_event.set()
            self._pause_event.set()
            self._stop_event.set()
            t = self._thread
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout=10.0)
        with self._state_lock:
            self._leave_active_locked()
            self._model = None
            self._optimizer = None
            self.data = None
            self.points = []
            self._thread = None


class ScratchManager:
    def __init__(self, workspace_dir: str | Path, delete_if_unused: Callable[[str], bool]):
        self._store = BUILDERMOD.BuiltModelStore(workspace_dir)
        self._delete_if_unused = delete_if_unused
        self._lock = threading.Lock()
        self.run: ScratchRun | None = None

    def get_run(self) -> ScratchRun | None:
        with self._lock:
            return self.run

    def require_run(self) -> ScratchRun:
        run = self.get_run()
        if run is None:
            raise ScratchError("not_found", "No training run yet. Start one first.", status=404)
        return run

    def overview(self) -> dict[str, Any]:
        run = self.get_run()
        return {
            "ok": True,
            "texts": ready_texts_public(),
            "sizes": sizes_public(),
            "own_text_limits": {
                "min_chars": MIN_OWN_TEXT_CHARS,
                "max_chars": MAX_OWN_TEXT_CHARS,
            },
            "run": run.public() if run is not None else None,
        }

    def start(
        self,
        body: Mapping[str, Any],
        *,
        inherit_previous: bool = False,
        fallback_previous_model: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ScratchError("invalid_request", "Request body must be a JSON object.", status=400)
        raw_bytes, text_info = _validate_and_load_text(body)
        size_info = _get_size_info(body.get("size"))
        with self._lock:
            existing = self.run
            if existing is not None:
                if existing.public()["status"] == "training":
                    raise ScratchError("busy", "A model is already training. Pause or stop it first.", status=409)
            new_run = ScratchRun(
                run_id="scratch-" + uuid.uuid4().hex[:12],
                text_info=text_info,
                size_info=size_info,
                raw_bytes=raw_bytes,
                store=self._store,
                delete_if_unused=self._delete_if_unused,
            )
            if inherit_previous:
                if existing is not None:
                    new_run.copy_previous_from(existing)
                if not new_run._previous_recorded and isinstance(fallback_previous_model, Mapping) and fallback_previous_model.get("id"):
                    new_run.record_previous(fallback_previous_model, None)
            if existing is not None:
                existing.release(wait=True)
            self.run = new_run
            new_run.start_worker()
        return new_run.public()

    def pause(self) -> tuple[bool, dict[str, Any]]:
        return self.require_run().pause()

    def resume(self) -> tuple[bool, dict[str, Any]]:
        return self.require_run().resume()

    def stop(self) -> tuple[bool, dict[str, Any]]:
        return self.require_run().stop()

    def more(self) -> dict[str, Any]:
        return self.require_run().more()

    def write(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ScratchError("invalid_request", "Request body must be a JSON object.", status=400)
        start = body.get("start", SAMPLE_PROMPT)
        seed = body.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ScratchError("invalid_request", "seed must be an integer.", status=400)
        return self.require_run().write(start, seed=seed)

    def release_workspace(self, reason: str = "workspace_closed", *, wait: bool = True) -> None:
        with self._lock:
            run = self.run
            self.run = None
        if run is not None:
            run.release(wait=wait)
            gc.collect()
