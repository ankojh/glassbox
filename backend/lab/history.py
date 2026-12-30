"""Bounded history, checkpoints, deterministic replay and typed predicates.

Everything in this module is control metadata around the authoritative Python
model.  Checkpoints store cloned session state (context, KV cache tensors,
sampler configuration plus RNG state, interventions, vectors and branch
lineage) together with a fingerprint envelope.  Replay runs on an isolated
session clone and verifies every recomputed event against the recorded index
before any live state is replaced.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import torch

from .events import json_safe
from .runner import ForwardStep, GenerationRunner, StageStep
from .sampler import Sampler
from .session import KVCache, Session

DEFAULT_MAX_EVENTS = 2048
DEFAULT_MAX_CHECKPOINTS = 12
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_BOOKMARKS = 64
DEFAULT_MAX_BREAKPOINTS = 64
DEFAULT_MAX_BRANCHES = 8
DEFAULT_MAX_EVENT_DETAILS = 8000

_TIMING_KEYS = {
    "ms_forward", "ms_sample", "forward_ms", "sample_ms", "remaining_ms",
    "elapsed_ms", "ms", "seconds", "created_at", "at",
}


class ReplayError(Exception):
    """Structured replay/seek failure that never mutates the live session."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = copy.deepcopy(details or {})


# ------------------------------------------------------------------ fingerprints
def canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _tensor_fp(t: torch.Tensor) -> str:
    x = t.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode("utf-8"))
    h.update(str(x.dtype).encode("utf-8"))
    try:
        raw = x.reshape(-1).view(torch.uint8).numpy().tobytes()
    except Exception:
        raw = x.float().reshape(-1).numpy().tobytes()
    h.update(raw)
    return h.hexdigest()[:16]


def model_quick_signature(m: Any) -> str:
    """Cheap always-computed signature to notice in-place weight edits."""
    items: list[Any] = []
    W = getattr(m, "W", {})
    for name in list(sorted(W.keys()))[:3] + list(sorted(W.keys()))[-3:]:
        t = W[name]
        if t.numel():
            flat = t.detach().reshape(-1)
            items.append([
                name, list(t.shape), str(t.dtype),
                float(flat[0]), float(flat[-1]),
                float(flat.double().sum()),
            ])
    return canonical_hash(items)


def model_fingerprint(m: Any, *, refresh: bool = False) -> str:
    W = getattr(m, "W", {})
    names = sorted(W.keys())
    quick = model_quick_signature(m)
    cache_key = (
        int(getattr(m, "version", 0)),
        len(names),
        tuple(names),
        tuple(sorted(getattr(m, "modified", set()))),
    )
    cached = getattr(m, "_history_model_fp", None)
    if not refresh and isinstance(cached, dict) and cached.get("key") == cache_key and cached.get("quick") == quick:
        return str(cached["fp"])
    h = hashlib.sha256()
    h.update(json.dumps(getattr(m, "cfg", {}), sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in names:
        t = W[name]
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        try:
            raw = t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        except Exception:
            raw = t.detach().to("cpu").float().reshape(-1).numpy().tobytes()
        h.update(raw)
    fp = "sha256:" + h.hexdigest()[:20]
    try:
        m._history_model_fp = {"key": cache_key, "quick": quick, "fp": fp}
    except Exception:
        pass
    return fp


def model_weight_names(m: Any) -> list[str]:
    return sorted(getattr(m, "W", {}).keys())


def tokenizer_fingerprint(tok: Any) -> str:
    cached = getattr(tok, "_history_tok_fp", None)
    if isinstance(cached, str):
        return cached
    payload: Any
    try:
        src: dict[str, Any] = {"cls": f"{type(tok).__module__}.{type(tok).__name__}"}
        for attr in ("n_merges", "size", "vocab", "merge_rank", "special", "template", "eos_id"):
            if hasattr(tok, attr):
                val = getattr(tok, attr)
                if isinstance(val, dict):
                    try:
                        val = {str(k): val[k] for k in sorted(val.keys(), key=lambda x: str(x))}
                    except Exception:
                        pass
                src[attr] = val
        if not any(hasattr(tok, attr) for attr in ("vocab", "merge_rank")):
            src["samples"] = []
            for text in ("", "a b", "The sky is blue.", "héllo 世界"):
                try:
                    ids = list(tok.encode(text))
                    src["samples"].append([ids, tok.decode(ids)])
                except Exception:
                    pass
        raw = json.dumps(src, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
        payload = "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    except Exception:
        payload = canonical_hash({"cls": type(tok).__name__, "id": id(tok)})
    try:
        tok._history_tok_fp = payload
    except Exception:
        pass
    return payload


def knobs_fingerprint(m: Any) -> str:
    knobs = getattr(m, "knobs", {})
    eps_ov = getattr(m, "norm_eps_overrides", None)
    if eps_ov:
        return canonical_hash(json_safe({"knobs": knobs, "norm_eps_overrides": dict(eps_ov)}))
    return canonical_hash(json_safe(knobs))


def interventions_fingerprint(s: Any) -> str:
    return canonical_hash(json_safe(copy.deepcopy(getattr(s, "interventions", []))))


def context_fingerprint(s: Any) -> str:
    return canonical_hash([
        [int(t["uid"]), int(t["id"]), float(s.eff_pos(i)), bool(t.get("hidden", False)), t.get("src")]
        for i, t in enumerate(s.ctx)
    ])


def sampler_fingerprint(s: Any) -> str:
    gen = s.sampler.gen
    try:
        state = gen.get_state().detach().cpu().contiguous().numpy().tobytes().hex()[:32]
    except Exception:
        state = "unknown"
    return canonical_hash({
        "cfg": json_safe(copy.deepcopy(s.sampler.cfg)),
        "mu": float(s.sampler.mu),
        "rng": state,
    })


def cache_metadata_fingerprint(cache: Any) -> str:
    return canonical_hash({
        "meta": json_safe(copy.deepcopy(cache.meta)),
        "hits": int(cache.hits),
        "misses": int(cache.misses),
        "version": int(cache.version),
        "bytes": int(cache.nbytes()),
    })


def envelope_fingerprints(s: Any, m: Any, tok: Any) -> dict[str, Any]:
    return {
        "model": model_fingerprint(m),
        "tokenizer": tokenizer_fingerprint(tok),
        "knobs": knobs_fingerprint(m),
        "interventions": interventions_fingerprint(s),
        "context": context_fingerprint(s),
        "sampler": sampler_fingerprint(s),
        "cache": cache_metadata_fingerprint(s.cache),
        "branch": s.branch,
        "run_id": s.run_id,
        "sequence": s.sequence_fingerprint(),
        "revision": int(s.revision),
        "compute_revision": int(s.compute_revision),
        "model_revision": int(getattr(s, "model_revision", 0)),
    }


# ------------------------------------------------------------------- snapshots
def _next_uid(s: Any) -> int:
    mx = 0
    for t in s.ctx:
        mx = max(mx, int(t.get("uid", 0)))
    for mt in s.cache.meta:
        mx = max(mx, int(mt.get("uid", 0)))
    for b in getattr(s, "branches", {}).values():
        for t in b.get("tokens", []):
            mx = max(mx, int(t.get("uid", 0)))
    return mx + 1


def session_snapshot(s: Any) -> dict[str, Any]:
    with s.lock:
        cache = s.cache
        return {
            "ctx": [copy.deepcopy(t) for t in s.ctx],
            "interventions": copy.deepcopy(s.interventions),
            "iv_next": max([int(iv.get("id", 0)) for iv in s.interventions] + [0]) + 1,
            "vectors": {
                name: {
                    **{k: copy.deepcopy(v) for k, v in vec.items() if k != "vec"},
                    "vec": vec["vec"].detach().clone(),
                }
                for name, vec in s.vectors.items()
            },
            "policy": s.policy,
            "pos_offset": int(s.pos_offset),
            "cache_window": getattr(s, "cache_window", None),
            "evicted_tokens": copy.deepcopy(getattr(s, "evicted_tokens", {}) or {}),
            "compose": copy.deepcopy(s.compose),
            "cache": {
                "K": [k.detach().clone() for k in cache.K],
                "V": [v.detach().clone() for v in cache.V],
                "meta": copy.deepcopy(cache.meta),
                "hits": int(cache.hits),
                "misses": int(cache.misses),
                "version": int(cache.version),
            },
            "uids_next": _next_uid(s),
            "branches": copy.deepcopy(s.branches),
            "branch_ids_next": max([int(b) for b in getattr(s, "branches", {}).keys()] + [0]) + 1,
            "branch": s.branch,
            "run_id": s.run_id,
            "revision": int(s.revision),
            "compute_revision": int(s.compute_revision),
            "last_step": copy.deepcopy(s.last_step),
            "run_end": copy.deepcopy(s.run_end),
            "gen_log": copy.deepcopy(list(s.gen_log)[-40:]),
            "sampler": {
                "cfg": copy.deepcopy(s.sampler.cfg),
                "gen_state": s.sampler.gen.get_state().detach().clone(),
                "mu": float(s.sampler.mu),
            },
        }


def snapshot_bytes(snap: Mapping[str, Any]) -> int:
    total = 0
    cache = snap.get("cache") or {}
    for k in cache.get("K", []):
        total += int(k.numel() * k.element_size())
    for v in cache.get("V", []):
        total += int(v.numel() * v.element_size())
    for vec in (snap.get("vectors") or {}).values():
        t = vec.get("vec")
        if isinstance(t, torch.Tensor):
            total += int(t.numel() * t.element_size())
    scalars = {k: v for k, v in snap.items() if k not in ("cache", "vectors", "sampler")}
    total += len(json.dumps(json_safe(scalars), separators=(",", ":"), default=str).encode("utf-8"))
    sampler_state = (snap.get("sampler") or {}).get("gen_state")
    if isinstance(sampler_state, torch.Tensor):
        total += int(sampler_state.numel() * sampler_state.element_size())
    return int(total)


def clone_session_from_snapshot(model: Any, tok: Any, snap: Mapping[str, Any]) -> Session:
    s = object.__new__(Session)
    s.m = model
    s.tok = tok
    s.lock = threading.RLock()
    s.uids = itertools.count(max(1, int(snap.get("uids_next", 1))))
    s.ctx = [copy.deepcopy(t) for t in snap.get("ctx", [])]
    s.interventions = copy.deepcopy(snap.get("interventions", []))
    s.iv_ids = itertools.count(max(1, int(snap.get("iv_next", 1))))
    s.vectors = {
        name: {
            **{k: copy.deepcopy(v) for k, v in vec.items() if k != "vec"},
            "vec": vec["vec"].detach().clone(),
        }
        for name, vec in (snap.get("vectors") or {}).items()
    }
    s.policy = str(snap.get("policy", "truncate"))
    s.pos_offset = int(snap.get("pos_offset", 0))
    s.cache_window = snap.get("cache_window")
    s.evicted_tokens = copy.deepcopy(snap.get("evicted_tokens") or {})
    cs = snap.get("cache") or {}
    K = [k.detach().clone() for k in cs.get("K", [])]
    cache = KVCache(len(K), getattr(model, "Hkv", 1), getattr(model, "dh", 1))
    cache.K = K
    cache.V = [v.detach().clone() for v in cs.get("V", [])]
    cache.meta = copy.deepcopy(cs.get("meta", []))
    cache.hits = int(cs.get("hits", 0))
    cache.misses = int(cs.get("misses", 0))
    cache.version = int(cs.get("version", 0))
    s.cache = cache
    s.trace = None
    s.trace_dirty = True
    s.stop_flag = False
    s.compose = copy.deepcopy(snap.get("compose", {}))
    s.branches = copy.deepcopy(snap.get("branches", {}))
    s.branch_ids = itertools.count(max(1, int(snap.get("branch_ids_next", 1))))
    s.branch = snap.get("branch")
    s.last_step = copy.deepcopy(snap.get("last_step"))
    s.run_end = copy.deepcopy(snap.get("run_end"))
    s.gen_log = copy.deepcopy(snap.get("gen_log", []))
    s.run_id = str(snap.get("run_id", "run-branch"))
    s.revision = int(snap.get("revision", 0))
    s.compute_revision = int(snap.get("compute_revision", 0))
    s.pass_count = 0
    s.event_sink = None
    ss = snap.get("sampler") or {}
    s.sampler = Sampler(tok)
    s.sampler.cfg = copy.deepcopy(ss.get("cfg", s.sampler.cfg))
    if "gen_state" in ss:
        s.sampler.gen.set_state(ss["gen_state"].detach().clone())
    s.sampler.mu = float(ss.get("mu", 2 * s.sampler.cfg.get("mirostat_tau", 5.0)))
    return s


def adopt_session(live: Session, clone: Session) -> None:
    """Move an isolated replay session's state into the singleton live Session."""
    with live.lock:
        live.m = clone.m
        live.tok = clone.tok
        live.sampler = clone.sampler
        live.uids = clone.uids
        live.ctx = clone.ctx
        live.interventions = clone.interventions
        live.iv_ids = clone.iv_ids
        live.vectors = clone.vectors
        live.policy = clone.policy
        live.pos_offset = clone.pos_offset
        live.cache_window = clone.cache_window
        live.evicted_tokens = clone.evicted_tokens
        live.cache = clone.cache
        live.trace = None
        live.trace_dirty = True
        live.stop_flag = False
        live.compose = clone.compose
        live.branches = clone.branches
        live.branch_ids = clone.branch_ids
        live.branch = clone.branch
        live.last_step = clone.last_step
        live.run_end = clone.run_end
        live.gen_log = clone.gen_log
        live.run_id = clone.run_id
        live.revision = clone.revision
        live.compute_revision = clone.compute_revision
        live.pass_count = clone.pass_count


def rebind_runner(runner: GenerationRunner, live: Session) -> None:
    runner.s = live
    p = getattr(runner, "_pending", None)
    if p is not None:
        p._session = live
        p._cache = live.cache
    runner._refresh_expected_locked()


# ------------------------------------------------------------------ runner state
def capture_start_runner_state(runner: GenerationRunner, recipe: dict[str, Any], *, step: Any = None) -> dict[str, Any]:
    return {
        "kind": "legacy" if recipe.get("legacy") else "start",
        "recipe": copy.deepcopy(recipe),
        "last_step": copy.deepcopy(step) if step is not None else None,
    }


def capture_cycle_runner_state(runner: GenerationRunner, step: Any) -> dict[str, Any]:
    return {
        "kind": "cycle",
        "loop": bool(runner.loop),
        "prefill": runner.prefill,
        "max_tokens": int(runner.max_tokens),
        "manual_tokens": list(runner._manual_tokens),
        "manual_idx": int(runner._manual_idx),
        "output_ids": list(runner._output_ids),
        "output_tokens": copy.deepcopy(runner._output_tokens),
        "output_text": str(runner._output_text),
        "generated_count": int(runner._generated_count),
        "pass_index": int(runner._pass_index),
        "serial_queue": list(runner._serial_queue),
        "serial_total": int(runner._serial_total),
        "serial_hits_remaining": int(runner._serial_hits_remaining),
        "prefill_done": bool(runner._prefill_done),
        "steps": int(runner.steps),
        "next_stage": str(runner._next_stage),
        "phase": str(runner._phase),
        "last_meta": copy.deepcopy(runner._last_meta),
        "last_pass_meta": copy.deepcopy(runner._last_pass_meta),
        "last_draw": copy.deepcopy(runner._last_draw),
        "last_decode": copy.deepcopy(runner._last_decode),
        "last_append": copy.deepcopy(runner._last_append),
        "stop_details": copy.deepcopy(runner._stop_details),
        "pass_work_ms": float(runner._pass_work_ms),
        "sample_work_ms": float(runner._sample_work_ms),
        "pass_predicting_position": runner._pass_predicting_position,
        "pass_committed_current": bool(runner._pass_committed_current),
        "prompt_provided": bool(getattr(runner, "_prompt_provided", False)),
        "compose_base": copy.deepcopy(getattr(runner, "_compose_base", {}) or {}),
        "spec": copy.deepcopy(getattr(runner, "_spec", None)),
        "rendered": copy.deepcopy(getattr(runner, "_rendered", None)),
        "encoding": copy.deepcopy(getattr(runner, "_encoding", None)),
        "sampler_cfg": copy.deepcopy(getattr(runner, "_sampler_cfg", {}) or {}),
        "last_logits": (
            runner._last_logits.detach().to("cpu").float().clone()
            if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
        ),
        "last_step": copy.deepcopy(step),
    }


def restore_runner_from_checkpoint(clone_s: Session, cp: "Checkpoint", *, value_edit=None) -> GenerationRunner:
    rs = cp.runner_state or {}
    kind = rs.get("kind", "start")
    if kind in ("start", "legacy"):
        recipe = copy.deepcopy(rs.get("recipe") or {})
        if kind == "legacy" or recipe.get("legacy"):
            holder: dict[str, Any] = {}

            def legacy_probe(operation, tensor, info):
                r = holder.get("runner")
                return r._pass_probe(operation, tensor, info) if r is not None else None

            pending = clone_s.start_pending(step_metrics=True, step_probe=legacy_probe, value_edit=value_edit)
            runner = GenerationRunner(clone_s, legacy_pending=pending, collect_metrics=True, value_edit=value_edit)
            holder["runner"] = runner
            return runner
        runner = GenerationRunner(
            clone_s,
            compose_base=copy.deepcopy(recipe.get("compose_base") or {}),
            prompt=recipe.get("prompt"),
            prompt_mode=recipe.get("prompt_mode"),
            compose=copy.deepcopy(recipe.get("compose")),
            template=copy.deepcopy(recipe.get("template")),
            prefill=str(recipe.get("prefill") or "parallel"),
            generate=bool(recipe.get("generate", False)),
            max_tokens=recipe.get("max_tokens"),
            manual_tokens=copy.deepcopy(recipe.get("manual_tokens")),
            collect_metrics=True,
            value_edit=value_edit,
        )
        return runner
    runner = GenerationRunner(
        clone_s,
        compose_base=None,
        prompt=None,
        prompt_mode=None,
        compose=None,
        template=None,
        prefill=str(rs.get("prefill") or "parallel"),
        generate=bool(rs.get("loop", False)),
        max_tokens=int(rs.get("max_tokens", 1)),
        manual_tokens=[],
        collect_metrics=True,
        value_edit=value_edit,
    )
    runner.steps = int(rs.get("steps", 0))
    runner._manual_tokens = list(rs.get("manual_tokens") or [])
    runner._manual_idx = int(rs.get("manual_idx", 0))
    runner._output_ids = list(rs.get("output_ids") or [])
    runner._output_tokens = copy.deepcopy(rs.get("output_tokens") or [])
    runner._output_text = str(rs.get("output_text") or "")
    runner._generated_count = int(rs.get("generated_count", 0))
    runner._pass_index = int(rs.get("pass_index", 0))
    runner._serial_queue = list(rs.get("serial_queue") or [])
    runner._serial_total = int(rs.get("serial_total", 0))
    runner._serial_hits_remaining = int(rs.get("serial_hits_remaining", 0))
    runner._prefill_done = bool(rs.get("prefill_done", False))
    runner._next_stage = str(rs.get("next_stage") or "pending_input")
    runner._phase = str(rs.get("phase") or "pending_input")
    runner._last_meta = copy.deepcopy(rs.get("last_meta") or {})
    runner._last_pass_meta = copy.deepcopy(rs.get("last_pass_meta"))
    runner._last_draw = copy.deepcopy(rs.get("last_draw"))
    runner._last_decode = copy.deepcopy(rs.get("last_decode"))
    runner._last_append = copy.deepcopy(rs.get("last_append"))
    runner._stop_details = copy.deepcopy(rs.get("stop_details"))
    runner._pass_work_ms = float(rs.get("pass_work_ms", 0.0))
    runner._sample_work_ms = float(rs.get("sample_work_ms", 0.0))
    runner._pass_predicting_position = rs.get("pass_predicting_position")
    runner._pass_committed_current = bool(rs.get("pass_committed_current", False))
    runner._compose_base = copy.deepcopy(rs.get("compose_base") or {})
    runner._prompt_provided = bool(rs.get("prompt_provided", False))
    runner._spec = copy.deepcopy(rs.get("spec"))
    runner._rendered = copy.deepcopy(rs.get("rendered"))
    runner._encoding = copy.deepcopy(rs.get("encoding"))
    runner._sampler_cfg = copy.deepcopy(rs.get("sampler_cfg") or runner._sampler_cfg)
    runner.current = copy.deepcopy(rs.get("last_step"))
    runner._pending = None
    last_logits = rs.get("last_logits")
    runner._last_logits = (
        last_logits.detach().to("cpu").float().clone() if isinstance(last_logits, torch.Tensor) else None
    )
    runner._sampler_pass = None
    runner._pending_draw = None
    runner._pending_decode = None
    runner._sample_plan = []
    runner._sample_index = 0
    runner._cached_uids = {
        int(mt["uid"]) for mt in clone_s.cache.meta
        if not mt.get("ghost") and not mt.get("stale")
    }
    runner._processed_uids = {
        int(mt["uid"]) for mt in clone_s.cache.meta
        if not mt.get("ghost")
    }
    runner._refresh_expected_locked()
    return runner


# ------------------------------------------------------------------ event build
def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_timing(v)
            for k, v in obj.items()
            if str(k) not in _TIMING_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_timing(v) for v in obj]
    return obj


def _stage_token_uids(details: Mapping[str, Any], session: Any) -> list[int]:
    out: list[int] = []

    def add(v: Any) -> None:
        if v is None:
            return
        try:
            iv = int(v)
        except Exception:
            return
        if iv not in out:
            out.append(iv)

    if details.get("uid") is not None:
        add(details.get("uid"))
    for key in ("tokens", "processed_tokens"):
        seq = details.get(key)
        if isinstance(seq, (list, tuple)):
            for t in seq:
                if isinstance(t, Mapping) and t.get("uid") is not None:
                    add(t.get("uid"))
    if details.get("token_uid") is not None:
        add(details.get("token_uid"))
    if session is not None:
        for key in ("token_index", "index"):
            if isinstance(details.get(key), int):
                idx = int(details[key])
                if 0 <= idx < len(session.ctx):
                    add(session.ctx[idx].get("uid"))
                    break
        if details.get("pending_indices"):
            for idx in details.get("pending_indices") or []:
                try:
                    i = int(idx)
                except Exception:
                    continue
                if 0 <= i < len(session.ctx):
                    add(session.ctx[i].get("uid"))
    return out


def _stage_metrics(step: StageStep, details: Mapping[str, Any]) -> dict[str, Any] | None:
    op = str(step.operation)
    if op == "draw":
        draw = details.get("draw")
        record = details.get("record") if isinstance(details.get("record"), Mapping) else {}
        rank = None
        if isinstance(draw, Mapping) and isinstance(draw.get("rank"), int):
            rank = int(draw["rank"])
        elif isinstance(record.get("raw_rank"), int):
            rank = int(record["raw_rank"])
        elif isinstance(draw, Mapping) and draw.get("greedy"):
            rank = 0
        chosen_id = details.get("token_id")
        if chosen_id is None and isinstance(record.get("chosen"), Mapping):
            chosen_id = record["chosen"].get("id")
        return {
            "numel": 1,
            "finite": 1,
            "nonfinite": 0,
            "nan": 0,
            "inf": 0,
            "min": float(record.get("chosen_final_p")) if isinstance(record.get("chosen_final_p"), (int, float)) else None,
            "max": float(record.get("chosen_final_p")) if isinstance(record.get("chosen_final_p"), (int, float)) else None,
            "absmax": float(record.get("chosen_final_p")) if isinstance(record.get("chosen_final_p"), (int, float)) else None,
            "mean": float(record.get("chosen_final_p")) if isinstance(record.get("chosen_final_p"), (int, float)) else None,
            "rank": rank,
            "chosen_id": int(chosen_id) if isinstance(chosen_id, int) else None,
        }
    if op in ("append", "stop"):
        record = details.get("record") if isinstance(details.get("record"), Mapping) else details
        rank = record.get("raw_rank") if isinstance(record, Mapping) and isinstance(record.get("raw_rank"), int) else None
        chosen_id = details.get("token_id")
        if chosen_id is None and isinstance(details.get("chosen"), Mapping):
            chosen_id = details["chosen"].get("id")
        return {
            "numel": 1,
            "finite": 1,
            "nonfinite": 0,
            "nan": 0,
            "inf": 0,
            "min": None, "max": None, "absmax": None, "mean": None,
            "rank": rank,
            "chosen_id": int(chosen_id) if isinstance(chosen_id, int) else None,
        }
    return None


def build_event(
    index: int,
    step: Any,
    *,
    runner: GenerationRunner | None,
    session: Any,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(step, ForwardStep):
        m = meta if meta is not None else (runner.boundary_meta() if runner is not None else {})
        phase = m.get("phase") or "forward"
        stage = m.get("stage") or "forward"
        details = m.get("details") if isinstance(m.get("details"), Mapping) else {}
        token_uids = [int(u) for u in step.token_uids]
        metrics = copy.deepcopy(step.metrics) if step.metrics is not None else None
        rank_probes = copy.deepcopy(step.rank_probes) if getattr(step, "rank_probes", None) else None
        core = {
            "operation": str(step.operation),
            "phase": str(phase),
            "stage": str(stage),
            "slot": int(step.slot),
            "source_layer": int(step.source_layer),
            "occurrence": int(step.occurrence),
            "address": step.address,
            "dtype": str(step.dtype),
            "axes": [str(a) for a in step.axes],
            "shape": [int(n) for n in step.shape],
            "input_parents": [str(p) for p in getattr(step, "input_parents", ()) if p],
        }
    elif isinstance(step, StageStep):
        phase = str(step.phase or "stage")
        stage = str(step.stage or step.operation or "stage")
        details = step.details if isinstance(step.details, Mapping) else {}
        token_uids = _stage_token_uids(details, session)
        metrics = _stage_metrics(step, details)
        rank_probes = None
        core = {
            "operation": str(step.operation),
            "phase": phase,
            "stage": stage,
            "slot": int(step.slot),
            "source_layer": int(step.source_layer),
            "occurrence": int(step.occurrence),
            "address": step.address,
            "dtype": str(step.dtype),
            "axes": [str(a) for a in step.axes],
            "shape": [int(n) for n in step.shape],
            "input_parents": [],
        }
    else:
        raise TypeError(f"unsupported step for history event: {type(step).__name__}")
    compact_details = _strip_timing(json_safe(copy.deepcopy(dict(details))))
    if isinstance(step, ForwardStep) and getattr(step, "edit", None):
        compact_details = {**compact_details, "edit": json_safe(copy.deepcopy(step.edit))} if isinstance(compact_details, dict) else {"edit": json_safe(copy.deepcopy(step.edit))}
    metrics = json_safe(metrics) if metrics is not None else None
    if isinstance(metrics, dict):
        # keep None fields cleanly and ensure finite JSON numbers
        metrics = {str(k): v for k, v in metrics.items() if v is None or isinstance(v, (bool, int, str, dict, list)) or (isinstance(v, float) and math.isfinite(v))}
    rank_probes = json_safe(rank_probes) if rank_probes else None
    # Transient on-demand rank probe metadata is deliberately excluded from the
    # deterministic fingerprint: replay does not need the full logits tensor
    # and only verifies the recorded model outputs/metrics summary.
    fp_payload = {**core, "token_uids": token_uids, "metrics": metrics, "details": compact_details}
    rec: dict[str, Any] = {
        "index": int(index),
        "step": int(getattr(runner, "steps", 0) or 0),
        **core,
        "token_uids": token_uids,
        "metrics": metrics,
        "rank_probes": rank_probes,
        "details": compact_details,
        "fingerprint": canonical_hash(fp_payload),
    }
    # bound details JSON size for the index
    raw = json.dumps(rec["details"], sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    if len(raw) > DEFAULT_MAX_EVENT_DETAILS:
        rec["details"] = {"truncated": True, "preview": raw[:DEFAULT_MAX_EVENT_DETAILS - 80]}
    return rec


# --------------------------------------------------------------- typed predicate
def evaluate_predicate(pred: Mapping[str, Any] | None, event: Mapping[str, Any] | None) -> dict[str, Any]:
    """Evaluate a typed predicate dict against one history event (no expressions).

    Returns matched plus explicit rank evaluation details.  Rank predicates on
    a specified token are exact when a live logits probe was captured at the
    execution boundary or when the token is in the stored top-k list (strictly
    greater 0-based competition rank, ties share a rank).  If the recorded
    event has no exact rank for that token, the rank condition is reported as
    unavailable and never matches; vocabulary size is never used as a surrogate.
    """
    out: dict[str, Any] = {"matched": False, "unavailable": [], "rank": None}
    if not pred or event is None:
        return out
    p = dict(pred)
    if not p:
        return out
    for key in ("phase", "stage", "operation"):
        if p.get(key) is not None and str(event.get(key)) != str(p[key]):
            return out
    if p.get("slot") is not None and int(event.get("slot", -999999)) != int(p["slot"]):
        return out
    if p.get("source_layer") is not None and int(event.get("source_layer", -999999)) != int(p["source_layer"]):
        return out
    if p.get("occurrence") is not None and int(event.get("occurrence", -999999)) != int(p["occurrence"]):
        return out
    if p.get("token_uid") is not None:
        uids = [int(u) for u in (event.get("token_uids") or [])]
        if int(p["token_uid"]) not in uids:
            return out
    metrics = event.get("metrics") if isinstance(event.get("metrics"), Mapping) else None
    head = p.get("head")
    stats: Mapping[str, Any] | None = metrics
    if head is not None:
        heads = metrics.get("heads") if isinstance(metrics, Mapping) else None
        if not isinstance(heads, Mapping) or str(int(head)) not in heads:
            return out
        stats = heads[str(int(head))]
    has_metric_cond = any(p.get(k) is not None for k in ("threshold", "rank", "nonfinite"))
    if p.get("nonfinite") is not None:
        if not isinstance(stats, Mapping) or "nonfinite" not in stats:
            return out
        count = int(stats.get("nonfinite") or 0)
        if bool(p["nonfinite"]) != (count > 0):
            return out
    threshold = p.get("threshold")
    if isinstance(threshold, Mapping):
        if not isinstance(stats, Mapping):
            return out
        metric = str(threshold.get("metric") or "")
        value = stats.get(metric)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return out
        try:
            threshold = float(threshold.get("value"))
        except Exception:
            return out
        if not math.isfinite(threshold):
            return out
        op = str(threshold.get("op") or "")
        v = float(value)
        if op == "gt" and not (v > threshold):
            return out
        if op == "gte" and not (v >= threshold):
            return out
        if op == "lt" and not (v < threshold):
            return out
        if op == "lte" and not (v <= threshold):
            return out
        if op == "eq" and not (v == threshold):
            return out
    rank = p.get("rank")
    if isinstance(rank, Mapping):
        matched, rank_info = _rank_eval(rank, event)
        out["rank"] = rank_info
        if not rank_info.get("available"):
            out["unavailable"].append({"field": "rank", **copy.deepcopy(rank_info)})
            return out
        if not matched:
            return out
    if head is not None and not has_metric_cond:
        out["matched"] = True
        return out
    out["matched"] = True
    return out


def predicate_matches(pred: Mapping[str, Any] | None, event: Mapping[str, Any] | None) -> bool:
    """Boolean convenience wrapper over :func:`evaluate_predicate`."""
    return bool(evaluate_predicate(pred, event).get("matched"))


def _compare_int(actual: int, op: str, value: int) -> bool:
    if op == "eq":
        return actual == value
    if op == "ne":
        return actual != value
    if op == "gt":
        return actual > value
    if op == "gte":
        return actual >= value
    if op == "lt":
        return actual < value
    if op == "lte":
        return actual <= value
    return False


def _rank_eval(rank_pred: Mapping[str, Any], event: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    op = str(rank_pred.get("op") or "")
    try:
        value = int(rank_pred.get("value"))
    except Exception:
        return False, {"available": False, "reason": "invalid_rank_predicate"}
    try:
        token_id = int(rank_pred["token_id"]) if rank_pred.get("token_id") is not None else None
    except Exception:
        return False, {"available": False, "reason": "invalid_rank_predicate"}

    # 1. Existing chosen-rank behavior: draw/append/stop metrics carry the
    #    chosen token id and its recorded rank (no token_id or matching chosen).
    metrics = event.get("metrics") if isinstance(event.get("metrics"), Mapping) else None
    if token_id is None:
        actual = metrics.get("rank") if isinstance(metrics, Mapping) else None
        if isinstance(actual, int) and not isinstance(actual, bool):
            return _compare_int(int(actual), op, value), {
                "available": True,
                "rank": int(actual),
                "source": "chosen_rank",
                "semantics": "recorded_chosen_rank",
                "token_id": None,
            }
        return False, {"available": False, "reason": "no_chosen_rank_on_event", "token_id": None, "source": "recorded_event"}

    # 2. Exact live probe captured on demand at the logits boundary.
    probes = event.get("rank_probes")
    if isinstance(probes, Mapping):
        info = probes.get(str(token_id))
        if isinstance(info, Mapping):
            if info.get("available") and isinstance(info.get("rank"), int) and not isinstance(info.get("rank"), bool):
                return _compare_int(int(info["rank"]), op, value), {
                    "available": True,
                    "rank": int(info["rank"]),
                    "source": "live_logits_probe",
                    "semantics": str(info.get("semantics") or "strictly_greater_0_based"),
                    "token_id": token_id,
                    "tied_with": info.get("tied_with"),
                    "vocab_size": info.get("vocab_size"),
                }
            return False, {
                "available": False,
                "reason": str(info.get("reason") or "rank_probe_unavailable"),
                "token_id": token_id,
                "source": "live_logits_probe",
                "vocab_size": info.get("vocab_size"),
            }

    if isinstance(metrics, Mapping):
        chosen = metrics.get("chosen_id")
        if (
            isinstance(chosen, int) and not isinstance(chosen, bool) and int(chosen) == token_id
            and isinstance(metrics.get("rank"), int) and not isinstance(metrics.get("rank"), bool)
        ):
            return _compare_int(int(metrics["rank"]), op, value), {
                "available": True,
                "rank": int(metrics["rank"]),
                "source": "chosen_rank",
                "semantics": "recorded_chosen_rank",
                "token_id": token_id,
            }
        # 3. Exact rank from the stored top-k list when the requested token is
        #    inside it: all logits strictly greater than it are then in top-k.
        top_ids = metrics.get("top_ids")
        if isinstance(top_ids, list) and token_id in top_ids:
            idx = int(top_ids.index(token_id))
            top_logits = metrics.get("top_logits")
            if isinstance(top_logits, list) and idx < len(top_logits):
                if top_logits[idx] is None or any(v is None for v in top_logits):
                    return False, {
                        "available": False, "reason": "nonfinite_logits_present",
                        "token_id": token_id, "source": "top_k_metrics",
                        "top_count": len(top_ids), "vocab_size": metrics.get("vocab_size"),
                    }
                try:
                    target_val = float(top_logits[idx])
                    rank = sum(1 for v in top_logits if v is not None and float(v) > target_val)
                except Exception:
                    return False, {
                        "available": False, "reason": "top_logits_unreadable",
                        "token_id": token_id, "source": "top_k_metrics",
                    }
                return _compare_int(int(rank), op, value), {
                    "available": True,
                    "rank": int(rank),
                    "source": "top_k_metrics",
                    "semantics": "strictly_greater_0_based",
                    "token_id": token_id,
                    "top_count": len(top_ids),
                    "vocab_size": metrics.get("vocab_size"),
                }
            return False, {
                "available": False, "reason": "top_logits_missing",
                "token_id": token_id, "source": "top_k_metrics",
                "top_count": len(top_ids), "vocab_size": metrics.get("vocab_size"),
            }
        if isinstance(top_ids, list):
            return False, {
                "available": False,
                "reason": "recorded_event_outside_top_k",
                "token_id": token_id,
                "source": "recorded_metrics",
                "top_count": len(top_ids),
                "vocab_size": metrics.get("vocab_size"),
            }
        if "chosen_id" in metrics:
            return False, {
                "available": False,
                "reason": "recorded_event_token_not_chosen",
                "token_id": token_id,
                "source": "recorded_metrics",
            }
    return False, {
        "available": False,
        "reason": "recorded_event_rank_unavailable",
        "token_id": token_id,
        "source": "recorded_event",
    }


def describe_predicate(pred: Mapping[str, Any] | None) -> str:
    if not pred:
        return "any"
    p = {k: v for k, v in pred.items() if v is not None}
    parts: list[str] = []
    for key in ("phase", "stage", "operation"):
        if key in p:
            parts.append(f"{key}={p[key]}")
    if p.get("source_layer") is not None:
        parts.append(f"L{p['source_layer']}")
    if p.get("slot") is not None:
        parts.append(f"slot {p['slot']}")
    if p.get("head") is not None:
        parts.append(f"head {p['head']}")
    if p.get("occurrence") is not None:
        parts.append(f"occurrence {p['occurrence']}")
    if p.get("token_uid") is not None:
        parts.append(f"uid {p['token_uid']}")
    if p.get("nonfinite") is True:
        parts.append("nonfinite")
    elif p.get("nonfinite") is False:
        parts.append("all finite")
    th = p.get("threshold")
    if isinstance(th, Mapping):
        parts.append(f"{th.get('metric')} {th.get('op')} {th.get('value')}")
    rk = p.get("rank")
    if isinstance(rk, Mapping):
        rtxt = f"rank {rk.get('op')} {rk.get('value')}"
        if rk.get("token_id") is not None:
            rtxt += f" of token {rk.get('token_id')}"
        parts.append(rtxt)
    return " · ".join(parts) if parts else "any"


# --------------------------------------------------------------- checkpoints/store
@dataclass
class Checkpoint:
    id: str
    event_index: int
    step_index: int
    reason: str
    label: str
    created_at: float
    snapshot: dict[str, Any]
    runner_state: dict[str, Any]
    fingerprints: dict[str, Any]
    bytes: int
    weight_names: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        fps = {
            k: v for k, v in self.fingerprints.items()
            if k in (
                "model", "tokenizer", "knobs", "interventions", "context", "sampler",
                "cache", "branch", "run_id", "sequence", "revision", "compute_revision",
            )
        }
        cache_k = (self.snapshot.get("cache") or {}).get("K", [])
        cache_bytes = sum(int(k.numel() * k.element_size()) for k in cache_k) * 2
        return {
            "id": self.id,
            "event_index": int(self.event_index),
            "step_index": int(self.step_index),
            "reason": self.reason,
            "label": self.label,
            "created_at": self.created_at,
            "bytes": int(self.bytes),
            "state_kind": str((self.runner_state or {}).get("kind")),
            "cache": {
                "slots": len((self.snapshot.get("cache") or {}).get("meta", [])),
                "bytes": int(cache_bytes),
                "hits": int((self.snapshot.get("cache") or {}).get("hits", 0)),
                "misses": int((self.snapshot.get("cache") or {}).get("misses", 0)),
            },
            "fingerprints": fps,
        }


class HistoryStore:
    def __init__(
        self,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
        max_checkpoints: int = DEFAULT_MAX_CHECKPOINTS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_bookmarks: int = DEFAULT_MAX_BOOKMARKS,
        max_breakpoints: int = DEFAULT_MAX_BREAKPOINTS,
    ):
        self.max_events = int(max_events)
        self.max_checkpoints = int(max_checkpoints)
        self.max_bytes = int(max_bytes)
        self.max_bookmarks = int(max_bookmarks)
        self.max_breakpoints = int(max_breakpoints)
        self.events: list[dict[str, Any]] = []
        self.event_floor = 0
        self.next_index = 0
        self.events_bytes = 0
        self.checkpoints: list[Checkpoint] = []
        self.checkpoint_bytes = 0
        self.bookmarks: list[dict[str, Any]] = []
        self.breakpoints: list[dict[str, Any]] = []
        self.bookmark_seq = 0
        self.breakpoint_seq = 0
        self.checkpoint_seq = 0
        self.created_at = time.time()
        self.eviction = {
            "events": 0,
            "checkpoints": 0,
            "bytes": 0,
            "last_reason": None,
            "last_at": None,
        }
        self.last_replay: dict[str, Any] | None = None
        self.last_break_hit: dict[str, Any] | None = None
        self.last_selection_hit: dict[str, Any] | None = None
        self.last_rank_unavailable: dict[str, Any] | None = None
        self.start_fingerprints: dict[str, Any] = {}
        self.lineage: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _event_size(ev: Mapping[str, Any]) -> int:
        return len(json.dumps(ev, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8"))

    def _record_evict(self, reason: str, bytes_freed: int, *, events: int = 0, checkpoints: int = 0) -> None:
        self.eviction["events"] += int(events)
        self.eviction["checkpoints"] += int(checkpoints)
        self.eviction["bytes"] += int(bytes_freed)
        self.eviction["last_reason"] = reason
        self.eviction["last_at"] = time.time()

    # ---------------------------------------------------------------- events
    def add_event(self, event: dict[str, Any]) -> dict[str, Any]:
        ev = copy.deepcopy(event)
        if "index" not in ev:
            ev["index"] = int(self.next_index)
        ev["index"] = int(ev["index"])
        self.next_index = max(self.next_index, ev["index"] + 1)
        self.events.append(ev)
        self.events_bytes += self._event_size(ev)
        while len(self.events) > self.max_events and self.events:
            old = self.events.pop(0)
            sz = self._event_size(old)
            self.events_bytes = max(0, self.events_bytes - sz)
            self.event_floor = int(old["index"]) + 1
            self._record_evict("event_bound", sz, events=1)
        while self.events_bytes > self.max_bytes and len(self.events) > 1:
            old = self.events.pop(0)
            sz = self._event_size(old)
            self.events_bytes = max(0, self.events_bytes - sz)
            self.event_floor = int(old["index"]) + 1
            self._record_evict("event_bytes", sz, events=1)
        return copy.deepcopy(ev)

    def event_at(self, index: int) -> dict[str, Any] | None:
        if not self.events:
            return None
        lo = int(self.events[0]["index"])
        pos = int(index) - lo
        if 0 <= pos < len(self.events) and int(self.events[pos]["index"]) == int(index):
            return self.events[pos]
        return None

    def events_slice(self, start: int | None = None, limit: int = 200) -> dict[str, Any]:
        limit = max(1, min(500, int(limit)))
        first = int(self.events[0]["index"]) if self.events else int(self.next_index)
        last = int(self.events[-1]["index"]) if self.events else int(self.next_index) - 1
        if start is None:
            start = max(first, self.next_index - limit)
        start = max(int(start), first)
        out = []
        for ev in self.events:
            idx = int(ev["index"])
            if idx >= start:
                out.append(copy.deepcopy(ev))
                if len(out) >= limit:
                    break
        return {
            "events": out,
            "event_start": int(start),
            "event_end": int(out[-1]["index"]) if out else int(start) - 1,
            "event_floor": int(first),
            "event_total": int(self.next_index),
        }

    def truncate_after(self, keep_index: int, reason: str = "rewind") -> int:
        """Keep events with index <= keep_index; drop later ones and later checkpoints."""
        keep_index = int(keep_index)
        dropped_events = [ev for ev in self.events if int(ev["index"]) > keep_index]
        freed = 0
        if dropped_events:
            self.events = [ev for ev in self.events if int(ev["index"]) <= keep_index]
            for ev in dropped_events:
                freed += self._event_size(ev)
            self.events_bytes = max(0, self.events_bytes - freed)
            self.next_index = keep_index + 1
            self._record_evict(reason, freed, events=len(dropped_events))
        else:
            self.next_index = min(self.next_index, keep_index + 1)
        # Drop checkpoints whose state is ahead of the retained timeline.
        kept_cps: list[Checkpoint] = []
        dropped_cps = 0
        for cp in self.checkpoints:
            if int(cp.event_index) > keep_index + 1:
                self.checkpoint_bytes = max(0, self.checkpoint_bytes - int(cp.bytes))
                freed += int(cp.bytes)
                dropped_cps += 1
            else:
                kept_cps.append(cp)
        if dropped_cps:
            self.checkpoints = kept_cps
            self._record_evict(reason, freed, events=0, checkpoints=dropped_cps)
        # Keep bookmarks but mark those beyond the retained timeline stale.
        for bm in self.bookmarks:
            if int(bm.get("event_index", -1)) > keep_index:
                bm["stale"] = True
                bm["stale_reason"] = f"event {bm.get('event_index')} was discarded by {reason}"
            else:
                bm["stale"] = False
                bm["stale_reason"] = None
        return len(dropped_events) + dropped_cps

    # ----------------------------------------------------------- checkpoints
    def add_checkpoint(self, cp: Checkpoint) -> Checkpoint:
        self.checkpoint_seq += 1
        cp.id = cp.id or f"cp-{self.checkpoint_seq}"
        cp.bytes = int(cp.bytes or snapshot_bytes(cp.snapshot))
        self.checkpoints.append(cp)
        self.checkpoint_bytes += int(cp.bytes)
        while len(self.checkpoints) > self.max_checkpoints and len(self.checkpoints) > 1:
            old = self.checkpoints.pop(0)
            self.checkpoint_bytes = max(0, self.checkpoint_bytes - int(old.bytes))
            self._record_evict("checkpoint_bound", int(old.bytes), checkpoints=1)
        while self.checkpoint_bytes > self.max_bytes and len(self.checkpoints) > 1:
            old = self.checkpoints.pop(0)
            self.checkpoint_bytes = max(0, self.checkpoint_bytes - int(old.bytes))
            self._record_evict("checkpoint_bytes", int(old.bytes), checkpoints=1)
        return cp

    def replay_floor(self) -> int:
        if not self.checkpoints:
            return int(self.next_index)
        return min(int(cp.event_index) for cp in self.checkpoints)

    def find_checkpoint(self, required_events: int) -> Checkpoint | None:
        """Latest checkpoint at or before the state after ``required_events`` events."""
        best = None
        for cp in self.checkpoints:
            if int(cp.event_index) <= int(required_events):
                if best is None or int(cp.event_index) > int(best.event_index):
                    best = cp
        return best

    # ------------------------------------------------------------ bookmarks
    def add_bookmark(self, event_index: int, label: str | None = None) -> dict[str, Any]:
        event_index = int(event_index)
        if event_index < 0 or event_index >= self.next_index:
            raise ValueError(f"event {event_index} is outside the recorded index 0..{max(-1, self.next_index - 1)}")
        ev = self.event_at(event_index)
        if ev is None and event_index < self.event_floor:
            raise ValueError(f"event {event_index} has been evicted from the bounded index")
        self.bookmark_seq += 1
        bm = {
            "id": f"bm-{self.bookmark_seq}",
            "event_index": event_index,
            "label": (label or "").strip()[:80] or (
                f"#{event_index} {ev['operation'] if ev else 'evicted'}"
            ),
            "operation": ev.get("operation") if ev else None,
            "phase": ev.get("phase") if ev else None,
            "stage": ev.get("stage") if ev else None,
            "created_at": time.time(),
            "stale": bool(ev is None),
        }
        self.bookmarks.append(bm)
        while len(self.bookmarks) > self.max_bookmarks:
            self.bookmarks.pop(0)
        return copy.deepcopy(bm)

    def remove_bookmark(self, bookmark_id: str) -> bool:
        before = len(self.bookmarks)
        self.bookmarks = [b for b in self.bookmarks if b["id"] != bookmark_id]
        return len(self.bookmarks) != before

    def rename_bookmark(self, bookmark_id: str, label: str) -> bool:
        for b in self.bookmarks:
            if b["id"] == bookmark_id:
                b["label"] = label.strip()[:80]
                return True
        return False

    # ----------------------------------------------------------- breakpoints
    def upsert_breakpoint(
        self,
        *,
        breakpoint_id: str | None = None,
        label: str | None = None,
        timing: str = "after",
        predicate: dict[str, Any] | None = None,
        enabled: bool = True,
        skip_current_once: bool = True,
    ) -> dict[str, Any]:
        if not predicate:
            raise ValueError("breakpoint requires a typed predicate")
        rule = None
        if breakpoint_id:
            for r in self.breakpoints:
                if r["id"] == breakpoint_id:
                    rule = r
                    break
        if rule is None:
            self.breakpoint_seq += 1
            rule = {
                "id": breakpoint_id or f"bp-{self.breakpoint_seq}",
                "hits": 0,
                "last_hit": None,
                "skip_once_index": None,
                "created_at": time.time(),
            }
            self.breakpoints.append(rule)
        else:
            changed = rule.get("predicate") != predicate or rule.get("timing") != timing
            if changed:
                rule["hits"] = 0
                rule["last_hit"] = None
                rule["skip_once_index"] = None
        rule.update({
            "label": (label or "").strip()[:80] or describe_predicate(predicate),
            "timing": "before" if timing == "before" else "after",
            "predicate": copy.deepcopy(predicate),
            "enabled": bool(enabled),
            "skip_current_once": bool(skip_current_once),
            "updated_at": time.time(),
        })
        while len(self.breakpoints) > self.max_breakpoints:
            self.breakpoints.pop(0)
        return copy.deepcopy(rule)

    def delete_breakpoint(self, breakpoint_id: str) -> bool:
        before = len(self.breakpoints)
        self.breakpoints = [r for r in self.breakpoints if r["id"] != breakpoint_id]
        return len(self.breakpoints) != before

    def find_breakpoint(self, breakpoint_id: str) -> dict[str, Any] | None:
        for r in self.breakpoints:
            if r["id"] == breakpoint_id:
                return r
        return None

    def match_breakpoint(self, event: Mapping[str, Any] | None) -> dict[str, Any] | None:
        self.last_rank_unavailable = None
        if event is None:
            return None
        idx = int(event.get("index", -1))
        unavailable: list[dict[str, Any]] = []
        for rule in self.breakpoints:
            if not rule.get("enabled", True):
                continue
            skip_idx = rule.get("skip_once_index")
            if skip_idx is not None:
                if int(idx) == int(skip_idx):
                    rule["skip_once_index"] = None
                    continue
                if int(idx) > int(skip_idx):
                    rule["skip_once_index"] = None
            ev = evaluate_predicate(rule.get("predicate"), event)
            if ev.get("unavailable"):
                unavailable.append({
                    "rule_id": str(rule.get("id")),
                    "label": str(rule.get("label") or ""),
                    "unavailable": copy.deepcopy(ev["unavailable"]),
                })
                continue
            if ev.get("matched"):
                self.last_rank_unavailable = None
                return rule
        if unavailable:
            first = unavailable[0]
            reason = first["unavailable"][0].get("reason") if first["unavailable"] else "rank_unavailable"
            self.last_rank_unavailable = {
                "source": "breakpoint",
                "event_index": int(idx),
                "operation": event.get("operation"),
                "phase": event.get("phase"),
                "stage": event.get("stage"),
                "rule_id": first["rule_id"],
                "label": first["label"],
                "unavailable": copy.deepcopy(first["unavailable"]),
                "all_unavailable": copy.deepcopy(unavailable),
                "reason": reason,
                "message": (
                    f"Rank unavailable for recorded event #{idx} ({event.get('operation')}): {reason}. "
                    "No exact rank is stored for that token/event; it was not treated as a match."
                ),
                "at": time.time(),
            }
        return None

    # ---------------------------------------------------------------- summary
    def summary(self, *, branches: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        floor = int(self.events[0]["index"]) if self.events else int(self.next_index)
        ev = dict(self.eviction)
        ev.update({
            "event_floor": floor,
            "replay_floor": self.replay_floor(),
            "last_event": int(self.next_index) - 1,
            "events_retained": len(self.events),
            "checkpoints_retained": len(self.checkpoints),
        })
        return {
            "events_count": int(self.next_index),
            "events_retained": len(self.events),
            "live_event": int(self.next_index) - 1,
            "event_floor": floor,
            "events_bytes": int(self.events_bytes),
            "checkpoints_bytes": int(self.checkpoint_bytes),
            "max_events": int(self.max_events),
            "max_checkpoints": int(self.max_checkpoints),
            "max_bytes": int(self.max_bytes),
            "total_bytes": int(self.events_bytes + self.checkpoint_bytes),
            "checkpoints": [cp.summary() for cp in self.checkpoints],
            "bookmarks": copy.deepcopy(self.bookmarks),
            "breakpoints": copy.deepcopy(self.breakpoints),
            "branches": copy.deepcopy(branches or []),
            "eviction": ev,
            "last_replay": copy.deepcopy(self.last_replay),
            "last_break_hit": copy.deepcopy(self.last_break_hit),
            "last_selection_hit": copy.deepcopy(self.last_selection_hit),
            "last_rank_unavailable": copy.deepcopy(self.last_rank_unavailable),
            "fingerprints": {
                k: v for k, v in (self.start_fingerprints or {}).items()
                if k in ("model", "tokenizer", "knobs")
            },
            "lineage": copy.deepcopy(self.lineage),
        }


# ----------------------------------------------------------------- replay engine
def validate_envelope(
    fps: Mapping[str, Any] | None,
    weight_names: Iterable[str] | None,
    model: Any,
    tok: Any,
) -> None:
    names = list(weight_names or [])
    missing = [n for n in names if n not in getattr(model, "W", {})]
    if missing:
        raise ReplayError(
            "missing_weights",
            f"replay is unavailable: {len(missing)} model weight tensor(s) are missing",
            {"missing": missing[:8], "missing_count": len(missing)},
        )
    fps = fps or {}
    cur_model = model_fingerprint(model)
    if fps.get("model") and cur_model != fps.get("model"):
        raise ReplayError(
            "incompatible_revision",
            "replay invalidated: model weights changed since this checkpoint",
            {
                "reason": "model_fingerprint_changed",
                "checkpoint_model": fps.get("model"),
                "current_model": cur_model,
            },
        )
    cur_tok = tokenizer_fingerprint(tok)
    if fps.get("tokenizer") and cur_tok != fps.get("tokenizer"):
        raise ReplayError(
            "incompatible_revision",
            "replay invalidated: tokenizer changed since this checkpoint",
            {
                "reason": "tokenizer_fingerprint_changed",
                "checkpoint_tokenizer": fps.get("tokenizer"),
                "current_tokenizer": cur_tok,
            },
        )
    cur_knobs = knobs_fingerprint(model)
    if fps.get("knobs") and cur_knobs != fps.get("knobs"):
        raise ReplayError(
            "incompatible_revision",
            "replay invalidated: model knobs changed since this checkpoint",
            {
                "reason": "knobs_changed",
                "checkpoint_knobs": fps.get("knobs"),
                "current_knobs": cur_knobs,
            },
        )


def validate_checkpoint_compat(cp: Checkpoint, model: Any, tok: Any) -> None:
    validate_envelope(cp.fingerprints or {}, cp.weight_names, model, tok)


class ReplayRun:
    """Isolated recomputation from one checkpoint up to a recorded event index."""

    def __init__(
        self,
        cp: Checkpoint,
        model: Any,
        tok: Any,
        recorded: Callable[[int], dict[str, Any] | None],
        target_event_index: int,
        *,
        value_edit: Any = None,
        verify_until: int | None = None,
        allow_complete: bool = False,
    ):
        self.cp = cp
        self.model = model
        self.tok = tok
        self.recorded = recorded
        self.target_event_index = int(target_event_index)
        self.started_at = time.monotonic()
        self.session = clone_session_from_snapshot(model, tok, cp.snapshot)
        self.runner = restore_runner_from_checkpoint(self.session, cp, value_edit=value_edit)
        self.events_done = int(cp.event_index)
        self.replayed_steps = 0
        self.cache_evictions = 0
        self.last_step = copy.deepcopy((cp.runner_state or {}).get("last_step"))
        self.matched = 0
        self.first_index = int(cp.event_index)
        self.verify_until = self.target_event_index if verify_until is None else int(verify_until)
        self.diverged_at: int | None = None
        self.diverged_events = 0
        self.matched_before_edit = 0
        self.allow_complete = bool(allow_complete)
        self.completed = False

    def done(self) -> bool:
        return self.completed or self.events_done >= self.target_event_index + 1

    def step_once(self) -> dict[str, Any] | None:
        if self.done():
            return None
        step = self.runner.step()
        if step is None:
            if self.allow_complete:
                self.completed = True
                return None
            raise ReplayError(
                "replay_mismatch",
                f"replay completed before reaching event {self.target_event_index}",
                {"event_index": self.events_done, "reason": "complete_before_target"},
            )
        idx = int(self.events_done)
        ev = build_event(idx, step, runner=self.runner, session=self.session)
        rec_ev = self.recorded(idx)
        if rec_ev is not None:
            same = rec_ev.get("fingerprint") == ev.get("fingerprint")
            if idx <= self.verify_until:
                if not same:
                    raise ReplayError(
                        "replay_mismatch",
                        f"replay diverged at event {idx} ({ev['operation']})",
                        {
                            "event_index": idx,
                            "expected": {
                                "operation": rec_ev.get("operation"),
                                "phase": rec_ev.get("phase"),
                                "stage": rec_ev.get("stage"),
                                "address": rec_ev.get("address"),
                                "fingerprint": rec_ev.get("fingerprint"),
                            },
                            "actual": {
                                "operation": ev.get("operation"),
                                "phase": ev.get("phase"),
                                "stage": ev.get("stage"),
                                "address": ev.get("address"),
                                "fingerprint": ev.get("fingerprint"),
                            },
                        },
                    )
                self.matched += 1
                self.matched_before_edit += 1
            else:
                if not same:
                    self.diverged_events += 1
                    if self.diverged_at is None:
                        self.diverged_at = idx
        if isinstance(step, StageStep) and step.operation == "pending_input":
            details = step.details or {}
            if details.get("recompute_slot") is not None:
                self.cache_evictions += 1
        self.events_done = idx + 1
        self.replayed_steps += 1
        self.last_step = step
        return ev

    def info(self, mode: str = "recomputation") -> dict[str, Any]:
        elapsed_ms = round((time.monotonic() - self.started_at) * 1000.0, 3)
        cache = self.session.cache
        return {
            "mode": mode,
            "event_index": int(self.target_event_index),
            "from_checkpoint": self.cp.id,
            "from_checkpoint_event": int(self.cp.event_index),
            "replayed_steps": int(self.replayed_steps),
            "matched_events": int(self.matched),
            "cache_evictions": int(self.cache_evictions),
            "elapsed_ms": elapsed_ms,
            "steps_before_checkpoint": int(self.cp.event_index),
            "cache_slots": len(cache.meta),
            "cache_bytes": int(cache.nbytes()),
            "cache_hits": int(cache.hits),
            "cache_misses": int(cache.misses),
            "fingerprints": {
                "model": model_fingerprint(self.model),
                "tokenizer": tokenizer_fingerprint(self.tok),
                "knobs": knobs_fingerprint(self.model),
                "context": context_fingerprint(self.session),
                "sampler": sampler_fingerprint(self.session),
                "cache": cache_metadata_fingerprint(self.session.cache),
                "branch": self.session.branch,
                "sequence": self.session.sequence_fingerprint(),
            },
            "matched_before_edit": int(self.matched_before_edit),
            "diverged_at": self.diverged_at,
            "diverged_events": int(self.diverged_events),
            "completed": bool(self.completed),
        }
