"""Ticket 29 · stepped branch generation, search trees and fork-to-Debug.

The search engine is an isolated, deterministic implementation over the
authoritative Python model.  Each frontier node owns its own KV cache snapshot
(and, for sampled branches, its own cloned sampler RNG state); the live paused
control's context, KV cache, sampler, RNG, weights and cursor are never mutated.
Every edge records the token log probability, cumulative and length-normalized
scores, stopped/frozen state, seed/RNG metadata, pruning reason and shared
prefix identity.  Results are bound to the paused control revision/cursor and
session/model revisions by :class:`SearchJobManager` in ``control.py``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Mapping, Sequence

import torch

from . import history as H
from . import slices as Sl
from .sampler import DEFAULT_SAMPLER, Sampler, rng_state_digest
from .session import Session

SEARCH_SCHEMA = "glassbox.v2.search"
SEARCH_VERSION = 1

MODES = ("greedy", "beam", "sample")
MAX_WIDTH = 64
MAX_DEPTH = 32
MIN_NODES = 8
MAX_NODES = 2000
DEFAULT_MAX_NODES = 400
MAX_STOP_STRINGS = 8
MAX_PROMPT_TOKENS = 4096
MAX_PROMPT_CHARS = 20000

PRUNE_REASONS = ("beam_width", "finished_rank", "node_budget", "width_reconfigured")
PHASE_ORDER = ("expand", "rank", "prune", "commit")
PHASE_ACTIONS = ("next", "expand", "rank", "prune", "commit", "depth")


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> Sl.SliceError:
    d = dict(details)
    if reason:
        d["reason"] = str(reason)
    return Sl.SliceError(code, message, status=status, details=d)


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _jnum(v: Any) -> float | int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return int(v)
    f = _finite(v)
    if f is None:
        return None
    return float(f)


def _int_field(raw: Any, name: str, default: int, *, min_v: int, max_v: int) -> int:
    if raw is None:
        return int(default)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    if isinstance(raw, float) and not raw.is_integer():
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    try:
        v = int(raw)
    except Exception:
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    if v < min_v or v > max_v:
        raise _err("invalid_request", f"{name}={v} outside [{min_v}, {max_v}]", reason="value_out_of_range", field=name, value=v)
    return v


def _float_field(raw: Any, name: str, default: float, *, min_v: float, max_v: float) -> float:
    if raw is None:
        return float(default)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_number", field=name)
    try:
        v = float(raw)
    except Exception:
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_number", field=name)
    if not math.isfinite(v):
        raise _err("invalid_request", f"{name} must be finite", reason="nonfinite_value", field=name)
    if v < min_v or v > max_v:
        raise _err("invalid_request", f"{name}={v} outside [{min_v}, {max_v}]", reason="value_out_of_range", field=name, value=v)
    return float(v)


def _bool_field(raw: Any, name: str, default: bool) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    raise _err("invalid_request", f"{name} must be a boolean", reason="invalid_boolean", field=name)


def _tok_text(tok: Any, tid: int) -> str:
    try:
        return str(tok.text(int(tid)))
    except Exception:
        try:
            return str(tok.piece(int(tid)))
        except Exception:
            return str(int(tid))


def _tok_info(tok: Any, tid: int | None) -> dict[str, Any] | None:
    if tid is None:
        return None
    tid = int(tid)
    out: dict[str, Any] = {"id": tid, "text": _tok_text(tok, tid)}
    try:
        if hasattr(tok, "info"):
            raw = tok.info(tid)
            if isinstance(raw, Mapping):
                for k in ("text", "piece", "special"):
                    if k in raw:
                        out[k] = copy.deepcopy(raw[k])
    except Exception:
        pass
    out.setdefault("special", False)
    return out


def _canon(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _prefix_id(ids: Sequence[int]) -> str:
    raw = json.dumps([int(i) for i in ids], separators=(",", ":"))
    return "pfx-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _decode_ids(tok: Any, ids: Sequence[int]) -> str:
    if not ids:
        return ""
    try:
        return str(tok.decode([int(i) for i in ids]))
    except Exception:
        return "".join(_tok_text(tok, int(i)) for i in ids)


def _max_uid_from_snapshot(session: Any) -> int:
    try:
        return int(H._next_uid(session))
    except Exception:
        mx = 0
        for t in getattr(session, "ctx", []) or []:
            mx = max(mx, int(t.get("uid", 0)))
        for mt in getattr(getattr(session, "cache", None), "meta", []) or []:
            mx = max(mx, int(mt.get("uid", 0)))
        for b in (getattr(session, "branches", {}) or {}).values():
            for t in b.get("tokens", []) or []:
                mx = max(mx, int(t.get("uid", 0)))
        return mx + 1


# ---------------------------------------------------------------- sampler cfg
def _normalize_sampler_cfg(base_cfg: Mapping[str, Any] | None, patch: Any, *, seed: int, mode: str, preserve_sampler_mode: bool) -> dict[str, Any]:
    base = copy.deepcopy(DEFAULT_SAMPLER)
    if isinstance(base_cfg, Mapping):
        for k, v in base_cfg.items():
            base[k] = copy.deepcopy(v)
    if not isinstance(base.get("order"), list) or not base.get("order"):
        base["order"] = list(DEFAULT_SAMPLER["order"])
    base["stop_strings"] = list(base.get("stop_strings") or [])
    patch_map: dict[str, Any] = {}
    if patch is not None:
        if not isinstance(patch, Mapping):
            raise _err("invalid_request", "sampler must be an object of sampler fields", reason="invalid_sampler_patch")
        patch_map = dict(patch)
    if patch_map:
        # Reuse the ticket-19 validator lazily to avoid an import cycle.
        try:
            from . import sampling as SampMod  # type: ignore

            cfg = SampMod._validate_cfg_patch(patch_map, base)
        except Sl.SliceError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", "invalid_request")
            message = getattr(exc, "message", str(exc))
            details = copy.deepcopy(getattr(exc, "details", {}) or {})
            reason = details.get("reason") or "invalid_sampler_patch"
            raise _err("invalid_request", message, reason=str(reason), **{k: v for k, v in details.items() if k != "reason"})
    else:
        cfg = copy.deepcopy(base)
    if mode == "sample" and not preserve_sampler_mode and "mode" not in patch_map:
        cfg["mode"] = "sample"
    cfg["seed"] = int(seed)
    cfg["stop_strings"] = []
    if not isinstance(cfg.get("order"), list) or not cfg.get("order"):
        cfg["order"] = list(DEFAULT_SAMPLER["order"])
    return cfg


def normalize_config(
    tok: Any,
    model: Any,
    raw: Mapping[str, Any] | None,
    *,
    base_sampler_cfg: Mapping[str, Any] | None = None,
    preserve_sampler_mode: bool = False,
    default_mode: str = "beam",
) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _err("invalid_request", "search spec must be an object", reason="invalid_search_spec")
    raw = dict(raw)
    notes: list[str] = []
    mode = str(raw.get("mode", raw.get("algorithm", default_mode)) or default_mode).strip().lower()
    aliases = {"greedy_search": "greedy", "beam_search": "beam", "sampled": "sample", "multisample": "sample", "multi_sample": "sample", "independent": "sample"}
    mode = aliases.get(mode, mode)
    if mode not in MODES:
        raise _err("invalid_request", f"unknown search mode {mode!r}", reason="invalid_search_mode", allowed=list(MODES))
    width_raw = raw.get("width")
    if width_raw is None:
        width_raw = raw.get("beams")
    if width_raw is None and mode == "sample":
        width_raw = raw.get("branches", raw.get("n"))
    default_width = 1 if mode == "greedy" else (3 if mode == "beam" else 4)
    width = _int_field(width_raw, "width", default_width, min_v=1, max_v=MAX_WIDTH)
    requested_width = width
    if mode == "greedy":
        width = 1
        if requested_width != 1:
            notes.append(f"greedy mode uses width 1 (requested {requested_width})")
    depth_raw = raw.get("max_new_tokens", raw.get("depth", raw.get("length", raw.get("max_steps"))))
    max_new_tokens = _int_field(depth_raw, "max_new_tokens", 6, min_v=1, max_v=MAX_DEPTH)
    alpha = _float_field(raw.get("length_penalty", raw.get("alpha")), "length_penalty", 0.0, min_v=-2.0, max_v=3.0)
    diversity = _float_field(raw.get("diversity", raw.get("diversity_penalty")), "diversity", 0.0, min_v=0.0, max_v=5.0)
    seed = _int_field(raw.get("seed"), "seed", 42, min_v=-(2**63), max_v=2**63 - 1)
    max_nodes = _int_field(raw.get("max_nodes"), "max_nodes", DEFAULT_MAX_NODES, min_v=MIN_NODES, max_v=MAX_NODES)
    if "ignore_eos" in raw and "stop_on_eos" not in raw:
        stop_on_eos = not _bool_field(raw.get("ignore_eos"), "ignore_eos", False)
    else:
        stop_on_eos = _bool_field(raw.get("stop_on_eos"), "stop_on_eos", True)
    eos_raw = raw.get("eos_ids", raw.get("stop_ids"))
    V = int(getattr(model, "V", 0) or 0)
    eos_ids: list[int] = []
    if eos_raw is not None:
        if not isinstance(eos_raw, (list, tuple)):
            eos_raw = [eos_raw]
        seen = set()
        for i, item in enumerate(eos_raw):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or (isinstance(item, float) and not item.is_integer()):
                raise _err("invalid_request", "eos_ids must contain integers", reason="invalid_eos_ids", field="eos_ids")
            tid = int(item)
            if tid < 0 or (V and tid >= V):
                raise _err("invalid_request", f"eos_ids entry {tid} outside vocab [0, {V})", reason="token_out_of_vocab", field="eos_ids")
            if tid not in seen:
                seen.add(tid)
                eos_ids.append(tid)
        if not stop_on_eos:
            notes.append("stop_on_eos is false; explicit eos_ids are ignored")
            eos_ids = []
    elif stop_on_eos:
        ids = set()
        eid = getattr(tok, "eos_id", None)
        if isinstance(eid, int) and not isinstance(eid, bool) and 0 <= eid and (not V or eid < V):
            ids.add(int(eid))
        if V == 0 or 0 < V:
            ids.add(0)
        eos_ids = sorted(ids)
    stop_strings_raw = raw.get("stop_strings")
    stop_strings: list[str] = []
    if stop_strings_raw is not None:
        if isinstance(stop_strings_raw, str):
            vals = [x for x in (stop_strings_raw.split("|") if "|" in stop_strings_raw else [stop_strings_raw]) if x]
        elif isinstance(stop_strings_raw, (list, tuple)):
            vals = list(stop_strings_raw)
        else:
            raise _err("invalid_request", "stop_strings must be a string or list of strings", reason="invalid_stop_strings")
        if len(vals) > MAX_STOP_STRINGS:
            raise _err("invalid_request", f"at most {MAX_STOP_STRINGS} stop strings are allowed", reason="too_many_stop_strings")
        for v in vals:
            if not isinstance(v, str) or not v:
                raise _err("invalid_request", "stop_strings entries must be non-empty strings", reason="invalid_stop_strings")
            if len(v) > 128:
                raise _err("invalid_request", "stop_strings entries are too long", reason="invalid_stop_strings")
            if v not in stop_strings:
                stop_strings.append(v)
    sampler_patch = raw.get("sampler", raw.get("sampler_cfg"))
    top_patch = {}
    for k in ("temperature", "top_k", "top_p", "min_p", "typical_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "no_repeat_ngram", "xtc_threshold", "xtc_probability", "mirostat_tau", "mirostat_eta"):
        if k in raw:
            top_patch[k] = raw[k]
    if sampler_patch is None:
        sampler_patch = top_patch if top_patch else None
    elif isinstance(sampler_patch, Mapping):
        merged = dict(sampler_patch)
        for k, v in top_patch.items():
            merged.setdefault(k, v)
        sampler_patch = merged
    else:
        raise _err("invalid_request", "sampler must be an object", reason="invalid_sampler_patch")
    sampler_cfg = _normalize_sampler_cfg(base_sampler_cfg, sampler_patch, seed=seed, mode=mode, preserve_sampler_mode=preserve_sampler_mode)
    config = {
        "mode": mode,
        "width": int(width),
        "max_new_tokens": int(max_new_tokens),
        "length_penalty": float(alpha),
        "diversity": float(diversity),
        "seed": int(seed),
        "max_nodes": int(max_nodes),
        "stop_on_eos": bool(stop_on_eos),
        "eos_ids": [int(x) for x in eos_ids],
        "stop_strings": list(stop_strings),
        "sampler": sampler_cfg,
        "normalization_notes": notes,
    }
    return config


def _sampler_public_summary(cfg: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for k in ("mode", "temperature", "top_k", "top_p", "min_p", "typical_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "no_repeat_ngram", "xtc_threshold", "xtc_probability", "mirostat_tau", "mirostat_eta", "seed", "ignore_eos", "order"):
        if k in cfg:
            out[k] = copy.deepcopy(cfg[k])
    return out


# ---------------------------------------------------------------- live capture
def capture_live_snapshot(session: Any, *, include_prompt: bool = True) -> dict[str, Any]:
    """Capture a read-only snapshot of everything search needs from the live session."""
    s = session
    with s.lock:
        ctx = [copy.deepcopy(t) for t in s.ctx] if include_prompt else []
        positions = [float(s.eff_pos(i)) for i in range(len(s.ctx))] if include_prompt else []
        if hasattr(s, "viewport_scope"):
            scope = copy.deepcopy(s.viewport_scope(s.m))
        else:
            scope = None
        vectors = {}
        for name, vec in (getattr(s, "vectors", {}) or {}).items():
            item = {k: copy.deepcopy(v) for k, v in vec.items() if k != "vec"}
            v = vec.get("vec")
            if isinstance(v, torch.Tensor):
                item["vec"] = v.detach().clone()
            vectors[name] = item
        sampler_cfg = copy.deepcopy(dict(s.sampler.cfg))
        bias = {}
        try:
            bias = {int(k): float(v) for k, v in s.logit_bias().items()}
        except Exception:
            bias = {}
        return {
            "ctx": ctx,
            "positions": positions,
            "interventions": copy.deepcopy(getattr(s, "interventions", [])),
            "vectors": vectors,
            "policy": str(getattr(s, "policy", "truncate")),
            "pos_offset": int(getattr(s, "pos_offset", 0)),
            "compose": copy.deepcopy(getattr(s, "compose", {})),
            "sampler_cfg": sampler_cfg,
            "logit_bias": bias,
            "W": {k: v.detach() for k, v in s.m.W.items()},
            "knobs": copy.deepcopy(dict(s.m.knobs)),
            "norm_eps": copy.deepcopy(getattr(s.m, "norm_eps_overrides", None)),
            "next_uid": _max_uid_from_snapshot(s),
            "session_revision": int(s.revision),
            "compute_revision": int(s.compute_revision),
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "model_version": int(getattr(s.m, "version", 0)),
            "run_id": getattr(s, "run_id", None),
            "branch": int(s.branch) if getattr(s, "branch", None) is not None else 0,
            "sequence": s.sequence_fingerprint() if hasattr(s, "sequence_fingerprint") else None,
            "scope": scope,
        }


# ------------------------------------------------------------------ node model
class SearchNode:
    __slots__ = (
        "seq", "id", "edge_id", "parent_id", "parent", "depth", "token_id", "token_info",
        "continuation_ids", "full_ids", "tokens", "continuation_text",
        "logprob", "cumulative_score", "normalized_score", "rank_score", "diversity_penalty",
        "length_penalty", "stopped", "stop_reason", "seed", "branch_index",
        "pruning_reason", "pruned", "retained", "expanded", "status",
        "prefix_id", "parent_prefix_id", "prefix_length", "shared_prefix", "shared_prefix_with",
        "cache_info", "cache_digest", "cache_bytes", "cache_slots", "next_logits_digest",
        "sampler_info", "rng_cfg", "rng_state", "rng_mu", "rng_digest",
        "step_created", "step_pruned", "candidate_rank", "candidate_group", "final_rank", "table_rank",
        "_kv", "_logits",
    )

    def __init__(self, **kw: Any):
        for key in self.__slots__:
            setattr(self, key, kw.get(key))
        self.shared_prefix = bool(self.shared_prefix)
        self.shared_prefix_with = list(self.shared_prefix_with or [])
        self.pruned = bool(self.pruned)
        self.retained = bool(self.retained)
        self.expanded = bool(self.expanded)
        self.stopped = bool(self.stopped)

    @property
    def active(self) -> bool:
        return bool(self.retained and not self.pruned and not self.stopped and not self.expanded and self.status in ("root", "active"))


class SearchEngine:
    """One isolated, steppable search tree bound to a captured model snapshot."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        snapshot: Mapping[str, Any],
        raw_spec: Mapping[str, Any],
        *,
        binding: Mapping[str, Any] | None = None,
        scope: Mapping[str, Any] | None = None,
        preserve_sampler_mode: bool = False,
        job_id: str | None = None,
    ):
        self.model = model
        self.tok = tok
        self.snapshot = snapshot
        self.job_id = job_id or f"search-{uuid.uuid4().hex[:10]}"
        self.interventions = copy.deepcopy(snapshot.get("interventions") or [])
        self.vectors = copy.deepcopy(snapshot.get("vectors") or {})
        self.policy = str(snapshot.get("policy") or "truncate")
        self.pos_offset = int(snapshot.get("pos_offset") or 0)
        self.compose = copy.deepcopy(snapshot.get("compose") or {})
        self.logit_bias = {int(k): float(v) for k, v in (snapshot.get("logit_bias") or {}).items()}
        self.sampler_cfg = copy.deepcopy(dict(snapshot.get("sampler_cfg") or DEFAULT_SAMPLER))
        self.W = snapshot.get("W") or {}
        self.knobs = copy.deepcopy(dict(snapshot.get("knobs") or getattr(model, "knobs", {})))
        self.norm_eps = copy.deepcopy(snapshot.get("norm_eps"))
        self.session_revision = snapshot.get("session_revision")
        self.compute_revision = snapshot.get("compute_revision")
        self.cache_version = snapshot.get("cache_version")
        self.model_version = snapshot.get("model_version")
        self.run_id = snapshot.get("run_id")
        self.branch = snapshot.get("branch")
        self.sequence = snapshot.get("sequence")
        self.binding = copy.deepcopy(dict(binding or {}))
        self.scope = copy.deepcopy(dict(scope if scope is not None else (snapshot.get("scope") or {})))
        self._lock = threading.RLock()
        self._forward_calls = 0
        self._nodes: dict[str, SearchNode] = {}
        self._order: list[str] = []
        self._seq = 0
        self._next_uid = int(snapshot.get("next_uid") or 1)
        self._root_prefill_ms = 0.0
        self._last_step_ms = 0.0
        self.steps = 0
        self.complete = False
        self.stop_reason: str | None = None
        self._staged: dict[str, Any] | None = None
        self.frontier: list[str] = []
        self.step_history: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.pruning_totals: dict[str, int] = {k: 0 for k in PRUNE_REASONS}
        self.pruning_totals["total"] = 0
        self.stats: dict[str, int] = {
            "forwards": 0,
            "nodes_created": 0,
            "candidates_considered": 0,
            "sampled_draws": 0,
            "restored": 0,
            "replays": 0,
        }
        self.config = normalize_config(
            tok, model, raw_spec,
            base_sampler_cfg=self.sampler_cfg,
            preserve_sampler_mode=preserve_sampler_mode,
        )
        self.sample_cfg = copy.deepcopy(self.config["sampler"])
        self.prompt = self._prepare_prompt(raw_spec)
        self._root: SearchNode | None = None
        self._init_root()

    # ------------------------------------------------------------- prompt setup
    def _prepare_prompt(self, raw_spec: Mapping[str, Any]) -> dict[str, Any]:
        tok, model = self.tok, self.model
        V = int(getattr(model, "V", 0) or 0)
        raw_prompt = raw_spec.get("prompt")
        raw_ids = raw_spec.get("prompt_ids")
        prompt_source = "live_context"
        compose = copy.deepcopy(self.compose)
        prompt_tokens: list[dict[str, Any]] = []
        prompt_text = ""
        if raw_ids is not None:
            if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
                raise _err("invalid_request", "prompt_ids must be a non-empty list of token ids", reason="invalid_prompt_ids")
            if len(raw_ids) > MAX_PROMPT_TOKENS:
                raise _err("oversized", f"prompt has {len(raw_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}", status=413, reason="token_budget_exceeded")
            ids = []
            for i, x in enumerate(raw_ids):
                if isinstance(x, bool) or not isinstance(x, (int, float)) or (isinstance(x, float) and not x.is_integer()):
                    raise _err("invalid_request", f"prompt_ids[{i}] must be an integer", reason="invalid_prompt_ids")
                tid = int(x)
                if tid < 0 or (V and tid >= V):
                    raise _err("invalid_request", f"prompt token id {tid} outside vocabulary [0, {V})", reason="token_out_of_vocab")
                ids.append(tid)
            prompt_source = "prompt_ids"
            for tid in ids:
                prompt_tokens.append({"uid": self._alloc_uid(), "id": int(tid), "pos": None, "hidden": False, "src": "search_prompt"})
            prompt_text = _decode_ids(tok, ids)
            compose = {"mode": "raw", "raw": prompt_text, "messages": [{"role": "user", "content": prompt_text}], "template": self.compose.get("template") if isinstance(self.compose, Mapping) else None}
        elif raw_prompt is not None:
            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                raise _err("invalid_request", "prompt must be a non-empty string", reason="empty_prompt")
            if len(raw_prompt) > MAX_PROMPT_CHARS:
                raise _err("oversized", f"prompt is too long ({len(raw_prompt)} > {MAX_PROMPT_CHARS} chars)", status=413, reason="prompt_too_long")
            try:
                ids = [int(i) for i in tok.encode(raw_prompt)]
            except Exception as exc:
                raise _err("invalid_request", f"prompt could not be tokenized: {type(exc).__name__}: {exc}", reason="tokenizer_failed")
            if not ids:
                raise _err("invalid_request", "prompt tokenized to zero tokens", reason="empty_tokenization")
            if len(ids) > MAX_PROMPT_TOKENS:
                raise _err("oversized", f"prompt tokenizes to {len(ids)} tokens; maximum is {MAX_PROMPT_TOKENS}", status=413, reason="token_budget_exceeded")
            for tid in ids:
                if tid < 0 or (V and tid >= V):
                    raise _err("invalid_request", f"prompt token id {tid} outside vocabulary [0, {V})", reason="token_out_of_vocab")
            prompt_source = "prompt"
            for tid in ids:
                prompt_tokens.append({"uid": self._alloc_uid(), "id": int(tid), "pos": None, "hidden": False, "src": "search_prompt"})
            prompt_text = raw_prompt
            compose = {"mode": "raw", "raw": raw_prompt, "messages": [{"role": "user", "content": raw_prompt}], "template": self.compose.get("template") if isinstance(self.compose, Mapping) else None}
        else:
            ctx = list(self.snapshot.get("ctx") or [])
            if not ctx:
                raise _err("invalid_request", "the paused control context is empty; enter a prompt or start a control with context before searching", reason="empty_prompt")
            if len(ctx) > MAX_PROMPT_TOKENS:
                raise _err("oversized", f"context has {len(ctx)} tokens; maximum is {MAX_PROMPT_TOKENS}", status=413, reason="token_budget_exceeded")
            for i, t in enumerate(ctx):
                tid = int(t["id"])
                if tid < 0 or (V and tid >= V):
                    raise _err("invalid_request", f"context token id {tid} outside vocabulary [0, {V})", reason="token_out_of_vocab")
                prompt_tokens.append({
                    "uid": int(t.get("uid", i + 1)),
                    "id": tid,
                    "pos": t.get("pos"),
                    "hidden": bool(t.get("hidden", False)),
                    "src": t.get("src"),
                })
            prompt_text = _decode_ids(tok, [t["id"] for t in prompt_tokens])
        prompt_ids = [t["id"] for t in prompt_tokens]
        positions = []
        for i, t in enumerate(prompt_tokens):
            p = t.get("pos")
            positions.append(float(p) if p is not None else float(i + self.pos_offset))
        # keep uid allocation above any prompt uid
        max_uid = max([int(t.get("uid", 0)) for t in prompt_tokens] + [self._next_uid - 1])
        self._next_uid = max(self._next_uid, max_uid + 1)
        return {
            "source": prompt_source,
            "text": prompt_text,
            "ids": prompt_ids,
            "tokens": prompt_tokens,
            "positions": positions,
            "hidden": [bool(t.get("hidden", False)) for t in prompt_tokens],
            "count": len(prompt_tokens),
            "prefix_id": _prefix_id(prompt_ids),
            "compose": compose,
        }

    def _alloc_uid(self) -> int:
        uid = int(self._next_uid)
        self._next_uid += 1
        return uid

    def _make_iso(self, tokens: Sequence[Mapping[str, Any]]) -> Session:
        iso = object.__new__(Session)
        iso.m = self.model
        iso.tok = self.tok
        iso.ctx = [dict(t) for t in tokens]
        iso.interventions = self.interventions
        iso.vectors = self.vectors
        iso.policy = self.policy
        iso.pos_offset = self.pos_offset
        iso.revision = 0
        iso.compute_revision = 0
        iso.compose = self.compose
        iso.branches = {}
        iso.branch = None
        iso.stop_flag = False
        return iso

    # --------------------------------------------------------------- forwarding
    def _forward(
        self,
        ids: Sequence[int],
        positions: Sequence[float],
        tokens_ctx: Sequence[Mapping[str, Any]],
        *,
        past_k: list[torch.Tensor] | None,
        past_v: list[torch.Tensor] | None,
        past_visible: torch.Tensor | None,
        key_visible: Sequence[bool] | None,
        query_indices: Sequence[int],
        key_indices: Sequence[int],
    ):
        iso = self._make_iso(tokens_ctx)
        hook = iso.make_hook(list(query_indices), list(key_indices))
        id_t = torch.tensor([list(int(i) for i in ids)], dtype=torch.long)
        pos_t = torch.tensor([float(p) for p in positions], dtype=torch.float32)
        kv_t = torch.tensor([bool(v) for v in key_visible], dtype=torch.bool) if key_visible is not None else None
        with torch.no_grad():
            out = self.model.forward(
                id_t, pos_t,
                past_k=past_k, past_v=past_v, past_visible=past_visible,
                key_visible=kv_t, hook=hook, logits="last",
                weights=self.W, knobs=self.knobs, norm_eps_overrides=self.norm_eps,
            )
        self._forward_calls += 1
        self.stats["forwards"] = int(self._forward_calls)
        return out

    def _prefill_root(self) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        tokens = self.prompt["tokens"]
        ids = [int(t["id"]) for t in tokens]
        positions = [float(p) for p in self.prompt["positions"]]
        hidden = [bool(h) for h in self.prompt["hidden"]]
        out = self._forward(
            ids, positions, tokens,
            past_k=None, past_v=None, past_visible=None,
            key_visible=[not h for h in hidden],
            query_indices=list(range(len(tokens))),
            key_indices=list(range(len(tokens))),
        )
        ks = [k[0].permute(1, 0, 2).detach().clone() for k in out.new_k]
        vs = [v[0].permute(1, 0, 2).detach().clone() for v in out.new_v]
        logits = out.logits[0].detach().float().clone()
        return ks, vs, logits

    def _decode_step(
        self,
        parent_tokens: Sequence[Mapping[str, Any]],
        parent_kv: Mapping[str, list[torch.Tensor]],
        token: Mapping[str, Any],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        tokens = [dict(t) for t in parent_tokens] + [dict(token)]
        ctx_index = len(parent_tokens)
        pos = float(ctx_index + self.pos_offset)
        past_visible = torch.tensor([not bool(t.get("hidden", False)) for t in parent_tokens], dtype=torch.bool)
        out = self._forward(
            [int(token["id"])], [pos], tokens,
            past_k=parent_kv["K"], past_v=parent_kv["V"], past_visible=past_visible,
            key_visible=[True],
            query_indices=[ctx_index],
            key_indices=list(range(len(tokens))),
        )
        new_ks = []
        new_vs = []
        for s in range(len(parent_kv["K"])):
            nk = out.new_k[s][0].permute(1, 0, 2)
            nv = out.new_v[s][0].permute(1, 0, 2)
            new_ks.append(torch.cat([parent_kv["K"][s], nk], dim=1).detach())
            new_vs.append(torch.cat([parent_kv["V"][s], nv], dim=1).detach())
        logits = out.logits[0].detach().float().clone()
        return new_ks, new_vs, logits

    def _token_positions(self, tokens: Sequence[Mapping[str, Any]]) -> list[float]:
        out = []
        for i, t in enumerate(tokens):
            p = t.get("pos")
            out.append(float(p) if p is not None else float(i + self.pos_offset))
        return out

    def _cache_info(self, tokens: Sequence[Mapping[str, Any]], kv: Mapping[str, list[torch.Tensor]]) -> dict[str, Any]:
        h = hashlib.sha256()
        h.update(json.dumps(self._token_positions(tokens), separators=(",", ":")).encode("utf-8"))
        h.update(json.dumps([[int(t.get("uid", 0)), int(t.get("id", 0)), bool(t.get("hidden", False))] for t in tokens], separators=(",", ":")).encode("utf-8"))
        nbytes = 0
        for key in ("K", "V"):
            for tensor in kv.get(key, []):
                nbytes += int(tensor.numel() * tensor.element_size())
                raw = tensor.detach().cpu().contiguous().float().numpy().tobytes()
                h.update(raw)
        return {"digest": "cache-" + h.hexdigest()[:16], "bytes": int(nbytes), "slots": int(len(tokens))}

    def _logits_digest(self, logits: torch.Tensor | None) -> str | None:
        if logits is None:
            return None
        raw = logits.detach().cpu().contiguous().float().numpy().tobytes()
        return "logits-" + hashlib.sha256(raw).hexdigest()[:16]

    def _log_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        lp = torch.log_softmax(logits.detach().float().cpu(), dim=-1)
        if not bool(torch.isfinite(lp).any()):
            raise _err("failed", "model produced non-finite next-token logits", status=500, reason="nonfinite_logits")
        return torch.nan_to_num(lp, nan=-1e30, neginf=-1e30)
    def _top_tokens(self, logits: torch.Tensor, k: int) -> list[tuple[int, float]]:
        lp = self._log_softmax(logits)
        kk = max(1, min(int(k), int(lp.numel())))
        # stable descending argsort keeps smaller token ids first on exact ties
        vals, idx = torch.sort(lp, descending=True, stable=True)
        return [(int(idx[i]), float(vals[i])) for i in range(kk)]

    # ---------------------------------------------------------------- init root
    def _init_root(self) -> None:
        t0 = time.perf_counter()
        ks, vs, logits = self._prefill_root()
        self._root_prefill_ms = (time.perf_counter() - t0) * 1000.0
        kv = {"K": ks, "V": vs}
        tokens = self.prompt["tokens"]
        cinfo = self._cache_info(tokens, kv)
        root = SearchNode(
            seq=0, id="n0", edge_id="root", parent_id=None, parent=None, depth=0,
            token_id=None, token_info=None, continuation_ids=[], full_ids=list(self.prompt["ids"]),
            tokens=[dict(t) for t in tokens], continuation_text="",
            logprob=0.0, cumulative_score=0.0, normalized_score=0.0, rank_score=0.0, diversity_penalty=0.0,
            length_penalty=float(self.config["length_penalty"]), stopped=False, stop_reason=None,
            seed=int(self.config["seed"]), branch_index=None,
            pruning_reason=None, pruned=False, retained=True, expanded=False, status="root",
            prefix_id=self.prompt["prefix_id"], parent_prefix_id=None, prefix_length=len(self.prompt["ids"]),
            shared_prefix=False, shared_prefix_with=[],
            cache_info=cinfo, cache_digest=cinfo["digest"], cache_bytes=cinfo["bytes"], cache_slots=cinfo["slots"],
            next_logits_digest=self._logits_digest(logits),
            sampler_info=None, rng_cfg=None, rng_state=None, rng_mu=None, rng_digest=None,
            step_created=0, step_pruned=None, candidate_rank=None, candidate_group=None, final_rank=None, table_rank=1,
            _kv=kv, _logits=logits,
        )
        self._root = root
        self._nodes[root.id] = root
        self._order.append(root.id)
        self.frontier = [root.id]
        self.stats["nodes_created"] = 1

    # ---------------------------------------------------------------- node add
    def _next_node_ids(self) -> tuple[int, str, str]:
        seq = int(self._seq) + 1
        self._seq = seq
        return seq, f"n{seq}", f"e{seq}"

    def _new_token_dict(self, tid: int, src: str = "search") -> dict[str, Any]:
        return {"uid": self._alloc_uid(), "id": int(tid), "pos": None, "hidden": False, "src": src}

    def _stop_reason_for(self, depth: int, tid: int, cont_ids: Sequence[int], parent_tokens: Sequence[Mapping[str, Any]]) -> tuple[bool, str | None, str | None]:
        cfg = self.config
        if int(tid) in set(int(x) for x in cfg.get("eos_ids") or []):
            return True, "eos", None
        cont_text = _decode_ids(self.tok, cont_ids)
        for s in cfg.get("stop_strings") or []:
            if s and (s in cont_text or any(s in _tok_text(self.tok, x) for x in cont_ids)):
                return True, "stop_string", str(s)
        max_pos = None
        try:
            cfg_model = getattr(self.model, "cfg", {}) or {}
            val = cfg_model.get("max_position_embeddings")
            if val is not None:
                max_pos = int(val)
        except Exception:
            max_pos = None
        token_pos = float(len(parent_tokens) + self.pos_offset)
        if max_pos is not None and token_pos >= max_pos:
            return True, "context_limit", None
        if int(depth) >= int(cfg["max_new_tokens"]):
            return True, "max_new_tokens", None
        return False, None, None

    def _make_candidate(
        self,
        parent: SearchNode,
        token_id: int,
        logprob: float,
        *,
        seq_hint: int,
        seed: int,
        branch_index: int | None = None,
        rng_cfg: Mapping[str, Any] | None = None,
        rng_state: torch.Tensor | None = None,
        rng_mu: float | None = None,
        rng_digest: str | None = None,
        sampler_info: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        depth = int(parent.depth) + 1
        alpha = float(self.config["length_penalty"])
        cumulative = float(parent.cumulative_score) + float(logprob)
        denom = float(depth) ** alpha if alpha != 0 else 1.0
        normalized = cumulative / max(denom, 1e-300)
        cont_ids = list(parent.continuation_ids) + [int(token_id)]
        full_ids = list(parent.full_ids) + [int(token_id)]
        stopped, stop_reason, matched_stop = self._stop_reason_for(depth, int(token_id), cont_ids, parent.tokens)
        return {
            "seq_hint": int(seq_hint),
            "parent": parent,
            "parent_id": parent.id,
            "token_id": int(token_id),
            "token_info": _tok_info(self.tok, int(token_id)),
            "depth": depth,
            "continuation_ids": cont_ids,
            "full_ids": full_ids,
            "continuation_text": _decode_ids(self.tok, cont_ids),
            "logprob": float(logprob),
            "cumulative_score": float(cumulative),
            "normalized_score": float(normalized),
            "rank_score": float(normalized),
            "diversity_penalty": 0.0,
            "stopped": bool(stopped),
            "stop_reason": stop_reason,
            "matched_stop": matched_stop,
            "seed": int(seed),
            "branch_index": branch_index,
            "prefix_id": _prefix_id(full_ids),
            "parent_prefix_id": parent.prefix_id,
            "prefix_length": len(full_ids),
            "rng_cfg": copy.deepcopy(dict(rng_cfg)) if rng_cfg is not None else None,
            "rng_state": rng_state.clone() if isinstance(rng_state, torch.Tensor) else None,
            "rng_mu": float(rng_mu) if rng_mu is not None else None,
            "rng_digest": rng_digest,
            "sampler_info": copy.deepcopy(dict(sampler_info)) if sampler_info else None,
        }

    def _materialize_kv(self, node: SearchNode) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor]:
        if node._kv is not None and node._logits is not None:
            return node._kv, node._logits
        if node is self._root:
            assert self._root is not None and self._root._kv is not None and self._root._logits is not None
            return self._root._kv, self._root._logits
        assert self._root is not None and self._root._kv is not None and self._root._logits is not None
        path: list[SearchNode] = []
        cur = node
        while cur is not None and cur is not self._root:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        tokens = [dict(t) for t in self._root.tokens]
        kv = self._root._kv
        logits = self._root._logits
        for step_node in path:
            tok_dict = step_node.tokens[-1]
            ks, vs, logits = self._decode_step(tokens, kv, tok_dict)
            kv = {"K": ks, "V": vs}
            tokens = [dict(t) for t in step_node.tokens]
        self.stats["replays"] = int(self.stats.get("replays", 0)) + 1
        return kv, logits

    def _add_node(
        self,
        cand: Mapping[str, Any],
        *,
        retained: bool,
        pruning_reason: str | None,
        step_index: int,
        materialize_cache: bool,
        candidate_rank: int | None,
        candidate_group: str | None,
    ) -> SearchNode:
        seq, nid, eid = self._next_node_ids()
        parent: SearchNode = cand["parent"]
        token_dict = self._new_token_dict(int(cand["token_id"]), "search")
        tokens = [dict(t) for t in parent.tokens] + [token_dict]
        # count candidate creation even if materialized pruned
        node = SearchNode(
            seq=seq, id=nid, edge_id=eid, parent_id=parent.id, parent=parent, depth=int(cand["depth"]),
            token_id=int(cand["token_id"]), token_info=copy.deepcopy(cand.get("token_info")),
            continuation_ids=list(cand["continuation_ids"]), full_ids=list(cand["full_ids"]),
            tokens=tokens, continuation_text=str(cand.get("continuation_text") or ""),
            logprob=float(cand["logprob"]), cumulative_score=float(cand["cumulative_score"]),
            normalized_score=float(cand["normalized_score"]), rank_score=float(cand.get("rank_score", cand["normalized_score"])),
            diversity_penalty=float(cand.get("diversity_penalty", 0.0)),
            length_penalty=float(self.config["length_penalty"]),
            stopped=bool(cand.get("stopped")), stop_reason=cand.get("stop_reason"),
            seed=int(cand.get("seed", self.config["seed"])), branch_index=cand.get("branch_index"),
            pruning_reason=pruning_reason, pruned=not retained, retained=bool(retained),
            expanded=False,
            status=("pruned" if not retained else ("stopped" if cand.get("stopped") else "active")),
            prefix_id=cand["prefix_id"], parent_prefix_id=cand.get("parent_prefix_id"),
            prefix_length=int(cand.get("prefix_length", len(cand["full_ids"]))),
            shared_prefix=False, shared_prefix_with=[],
            cache_info=None, cache_digest=None, cache_bytes=None, cache_slots=None, next_logits_digest=None,
            sampler_info=copy.deepcopy(cand.get("sampler_info")),
            rng_cfg=copy.deepcopy(cand.get("rng_cfg")), rng_state=cand.get("rng_state"),
            rng_mu=cand.get("rng_mu"), rng_digest=cand.get("rng_digest"),
            step_created=int(step_index), step_pruned=(int(step_index) if not retained else None),
            candidate_rank=candidate_rank, candidate_group=candidate_group, final_rank=None, table_rank=0,
            _kv=None, _logits=None,
        )
        if retained and materialize_cache:
            parent_kv, _parent_logits = self._materialize_kv(parent)
            ks, vs, logits = self._decode_step(parent.tokens, parent_kv, token_dict)
            kv = {"K": ks, "V": vs}
            cinfo = self._cache_info(tokens, kv)
            node.cache_info = cinfo
            node.cache_digest = cinfo["digest"]
            node.cache_bytes = cinfo["bytes"]
            node.cache_slots = cinfo["slots"]
            node.next_logits_digest = self._logits_digest(logits)
            if not node.stopped:
                node._kv = kv
                node._logits = logits
        self._nodes[nid] = node
        self._order.append(nid)
        self.stats["nodes_created"] = len(self._nodes)
        return node

    # ------------------------------------------------------------- stop / config
    def _recompute_stops(self) -> None:
        """Re-evaluate derived stop/frozen state after a config change."""
        old_frontier = set(self.frontier)
        new_frontier: list[str] = []
        if self._root is None:
            return
        for nid in self._order:
            node = self._nodes[nid]
            if node is self._root or node.pruned or not node.retained:
                continue
            stopped, reason, matched = self._stop_reason_for(node.depth, int(node.token_id), node.continuation_ids, node.parent.tokens if node.parent else node.tokens[:-1])
            # remember matched stop for public details
            node.stopped = bool(stopped)
            node.stop_reason = reason
            if node.status in ("active", "stopped"):
                node.status = "stopped" if stopped else "active"
            if not stopped and not node.expanded and node is not self._root:
                if nid not in new_frontier:
                    new_frontier.append(nid)
        # keep existing frontier active nodes first in previous order, then appended unfrozen
        ordered: list[str] = []
        for nid in self.frontier:
            if nid in new_frontier and nid not in ordered:
                ordered.append(nid)
        for nid in new_frontier:
            if nid not in ordered:
                ordered.append(nid)
        self.frontier = ordered
        self.complete = len(self.frontier) == 0
        if self.complete:
            self.stop_reason = "max_new_tokens" if self.steps >= int(self.config["max_new_tokens"]) else ("all_stopped" if self.steps > 0 else None)
        else:
            self.stop_reason = None

    def configure(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, Mapping):
            raise _err("invalid_request", "configuration patch must be an object", reason="invalid_patch")
        if self._staged is not None:
            raise _err(
                "invalid_transition",
                "cannot change search configuration while a depth is staged; finish or commit the staged depth first",
                status=409, reason="staged_depth_in_progress",
                phase=self._staged.get("phase"), next_phase=self._next_phase_name(),
            )
        if self.complete and any(k in patch for k in ("width", "diversity", "length_penalty")):
            # allow observing/reconfiguring completed search for length penalty / width? still permit length_penalty; others no expansion anyway
            pass
        immutable = {"mode", "algorithm", "seed", "max_nodes", "sampler", "sampler_cfg", "prompt", "prompt_ids"}
        bad = sorted(k for k in patch.keys() if k in immutable)
        if bad:
            raise _err("invalid_request", f"cannot change {', '.join(bad)} on an existing search; start a new search instead", reason="immutable_config_field", fields=bad)
        raw = dict(patch)
        old_width = int(self.config["width"])
        old_max = int(self.config["max_new_tokens"])
        old_alpha = float(self.config["length_penalty"])
        old_diversity = float(self.config["diversity"])
        changed: dict[str, Any] = {}
        if "width" in raw or "beams" in raw or "branches" in raw or "n" in raw:
            w_raw = raw.get("width", raw.get("beams", raw.get("branches", raw.get("n"))))
            new_width = _int_field(w_raw, "width", old_width, min_v=1, max_v=MAX_WIDTH)
            if self.config["mode"] == "greedy":
                new_width = 1
                if w_raw is not None and int(w_raw) != 1:
                    self.config.setdefault("normalization_notes", []).append("greedy mode uses width 1")
            self.config["width"] = int(new_width)
            changed["width"] = new_width
        if "length_penalty" in raw or "alpha" in raw:
            new_alpha = _float_field(raw.get("length_penalty", raw.get("alpha")), "length_penalty", old_alpha, min_v=-2.0, max_v=3.0)
            self.config["length_penalty"] = float(new_alpha)
            changed["length_penalty"] = new_alpha
        if "diversity" in raw or "diversity_penalty" in raw:
            new_div = _float_field(raw.get("diversity", raw.get("diversity_penalty")), "diversity", old_diversity, min_v=0.0, max_v=5.0)
            self.config["diversity"] = float(new_div)
            changed["diversity"] = new_div
        if "max_new_tokens" in raw or "depth" in raw or "length" in raw or "max_steps" in raw:
            new_max = _int_field(raw.get("max_new_tokens", raw.get("depth", raw.get("length", raw.get("max_steps")))), "max_new_tokens", old_max, min_v=1, max_v=MAX_DEPTH)
            self.config["max_new_tokens"] = int(new_max)
            changed["max_new_tokens"] = new_max
        if "stop_on_eos" in raw or "ignore_eos" in raw:
            if "stop_on_eos" in raw:
                val = _bool_field(raw.get("stop_on_eos"), "stop_on_eos", bool(self.config["stop_on_eos"]))
            else:
                val = not _bool_field(raw.get("ignore_eos"), "ignore_eos", False)
            self.config["stop_on_eos"] = bool(val)
            if not val:
                self.config["eos_ids"] = []
            else:
                # restore resolved default ids if previously disabled
                if not self.config.get("eos_ids"):
                    ids = set()
                    eid = getattr(self.tok, "eos_id", None)
                    V = int(getattr(self.model, "V", 0) or 0)
                    if isinstance(eid, int) and not isinstance(eid, bool) and 0 <= eid and (not V or eid < V):
                        ids.add(int(eid))
                    ids.add(0)
                    self.config["eos_ids"] = sorted(ids)
            changed["stop_on_eos"] = bool(val)
        if "eos_ids" in raw or "stop_ids" in raw:
            raw_eos = raw.get("eos_ids", raw.get("stop_ids"))
            if raw_eos is None:
                new_eos = []
            else:
                if not isinstance(raw_eos, (list, tuple)):
                    raw_eos = [raw_eos]
                V = int(getattr(self.model, "V", 0) or 0)
                seen = []
                for item in raw_eos:
                    if isinstance(item, bool) or not isinstance(item, (int, float)) or (isinstance(item, float) and not item.is_integer()):
                        raise _err("invalid_request", "eos_ids must contain integers", reason="invalid_eos_ids")
                    tid = int(item)
                    if tid < 0 or (V and tid >= V):
                        raise _err("invalid_request", f"eos_ids entry {tid} outside vocab [0, {V})", reason="token_out_of_vocab")
                    if tid not in seen:
                        seen.append(tid)
                new_eos = sorted(seen)
            self.config["eos_ids"] = new_eos
            changed["eos_ids"] = new_eos
        if "stop_strings" in raw:
            raw_s = raw.get("stop_strings")
            if raw_s is None:
                vals = []
            elif isinstance(raw_s, str):
                vals = [x for x in (raw_s.split("|") if "|" in raw_s else [raw_s]) if x]
            elif isinstance(raw_s, (list, tuple)):
                vals = list(raw_s)
            else:
                raise _err("invalid_request", "stop_strings must be a string or list of strings", reason="invalid_stop_strings")
            if len(vals) > MAX_STOP_STRINGS:
                raise _err("invalid_request", f"at most {MAX_STOP_STRINGS} stop strings are allowed", reason="too_many_stop_strings")
            out_s = []
            for v in vals:
                if not isinstance(v, str) or not v or len(v) > 128:
                    raise _err("invalid_request", "stop_strings entries must be non-empty strings up to 128 chars", reason="invalid_stop_strings")
                if v not in out_s:
                    out_s.append(v)
            self.config["stop_strings"] = out_s
            changed["stop_strings"] = out_s
        if not changed:
            # allow no-op configure
            return self.public_state()
        # update length normalization on all nodes
        alpha = float(self.config["length_penalty"])
        for n in self._nodes.values():
            n.length_penalty = alpha
            if n.depth == 0:
                n.normalized_score = 0.0
            else:
                denom = float(n.depth) ** alpha if alpha != 0 else 1.0
                n.normalized_score = float(n.cumulative_score) / max(denom, 1e-300)
            n.rank_score = float(n.normalized_score)
            n.diversity_penalty = 0.0
        # stop conditions changed -> recompute stop/frozen state (except pruned nodes)
        self._recompute_stops()
        # width change: shrink frontier for beam/sample; increase sample width spawns branches
        new_width = int(self.config["width"])
        if new_width < old_width:
            if self.frontier:
                actives = [self._nodes[i] for i in self.frontier if i in self._nodes and self._nodes[i].active]
                selected: list[SearchNode] = []
                remaining = list(actives)
                token_counts: dict[int, int] = {}
                diversity = float(self.config["diversity"])
                while remaining and len(selected) < new_width:
                    def keyf(n: SearchNode):
                        pen = diversity * token_counts.get(int(n.token_id), 0)
                        return (-(float(n.normalized_score) - pen), -float(n.normalized_score), -float(n.cumulative_score), int(n.token_id or -1), tuple(n.full_ids), n.seq)
                    remaining.sort(key=keyf)
                    best = remaining.pop(0)
                    best.diversity_penalty = diversity * token_counts.get(int(best.token_id), 0)
                    best.rank_score = float(best.normalized_score) - float(best.diversity_penalty)
                    selected.append(best)
                    token_counts[int(best.token_id)] = token_counts.get(int(best.token_id), 0) + 1
                keep = {n.id for n in selected}
                for n in actives:
                    if n.id in keep:
                        continue
                    n.pruned = True
                    n.retained = False
                    n.status = "pruned"
                    n.pruning_reason = "width_reconfigured"
                    n.step_pruned = max(1, int(self.steps))
                    n._kv = None
                    n._logits = None
                    self.pruning_totals["width_reconfigured"] = int(self.pruning_totals.get("width_reconfigured", 0)) + 1
                    self.pruning_totals["total"] = int(self.pruning_totals.get("total", 0)) + 1
                self.frontier = [n.id for n in selected]
                self.complete = len(self.frontier) == 0
        elif new_width > old_width and self.config["mode"] == "sample":
            # spawn additional independent sampled branches from the shared root
            spawned = self._spawn_sample_branches(old_width, new_width, depth=int(self.steps))
            if spawned:
                self._recompute_stops()
        if self.config["mode"] == "sample" and new_width < old_width:
            self._recompute_stops()
        self.events.append({"action": "configure", "at": time.time(), "steps": int(self.steps), "changed": copy.deepcopy(changed)})
        if len(self.events) > 128:
            self.events = self.events[-128:]
        return self.public_state()

    # ------------------------------------------------------------ sample helper
    def _sample_one(
        self,
        parent: SearchNode,
        *,
        branch_index: int,
        seed: int,
        rng_cfg: Mapping[str, Any] | None,
        rng_state: torch.Tensor | None,
        rng_mu: float | None,
        count_draw: bool = True,
    ) -> dict[str, Any]:
        """Run one authoritative sampler draw from parent logits on a cloned isolated sampler."""
        cfg = copy.deepcopy(dict(rng_cfg or self.sample_cfg))
        cfg["seed"] = int(seed)
        if not isinstance(cfg.get("order"), list) or not cfg.get("order"):
            cfg["order"] = list(DEFAULT_SAMPLER["order"])
        sampler = Sampler(self.tok)
        sampler.cfg = cfg
        if rng_state is not None:
            sampler.gen.set_state(rng_state.clone())
            sampler.mu = float(rng_mu if rng_mu is not None else 2 * float(cfg.get("mirostat_tau", 5.0)))
        else:
            sampler.reseed()
        logits = parent._logits
        if logits is None:
            kv, logits = self._materialize_kv(parent)
            # do not force storage on expanded parent; just use local logits
        digest_before = rng_state_digest(sampler.gen.get_state())
        history = list(parent.full_ids)
        chosen, record = sampler.process(logits.detach(), history, dict(self.logit_bias), draw=True)
        if chosen is None:
            raise _err("failed", "sampler did not choose a token", status=500, reason="sampler_failed")
        state_after = sampler.gen.get_state().clone()
        digest_after = rng_state_digest(state_after)
        lp = self._log_softmax(logits)
        raw_lp = float(lp[int(chosen)].item())
        draw_info = record.get("draw") if isinstance(record, dict) else None
        try:
            final_p = record.get("chosen_final_p")
            final_p = float(final_p) if final_p is not None else None
        except Exception:
            final_p = None
        sampler_info = {
            "mode": record.get("mode") if isinstance(record, dict) else cfg.get("mode"),
            "chosen_final_p": _jnum(final_p),
            "draw": copy.deepcopy(draw_info) if isinstance(draw_info, dict) else None,
            "seed": int(seed),
            "state_digest_before": digest_before,
            "state_digest_after": digest_after,
            "stages": len(record.get("stages", [])) if isinstance(record, dict) else None,
            "order": list(cfg.get("order", [])),
            "greedy": bool((draw_info or {}).get("greedy")) if isinstance(draw_info, dict) else None,
        }
        cand = self._make_candidate(
            parent, int(chosen), raw_lp,
            seq_hint=int(parent.seq) * 1000 + int(branch_index) + 1, seed=int(seed), branch_index=int(branch_index),
            rng_cfg=cfg, rng_state=state_after, rng_mu=float(sampler.mu), rng_digest=digest_after,
            sampler_info=sampler_info,
        )
        if count_draw:
            self.stats["sampled_draws"] = int(self.stats.get("sampled_draws", 0)) + 1
        return cand

    def _spawn_sample_branches(self, old_width: int, new_width: int, *, depth: int) -> int:
        if self._root is None or depth <= 0:
            return 0
        spawned = 0
        max_nodes = int(self.config["max_nodes"])
        step_index = max(1, int(self.steps))
        for branch_index in range(int(old_width), int(new_width)):
            seed = int(self.config["seed"]) + int(branch_index)
            parent = self._root
            rng_cfg = copy.deepcopy(self.sample_cfg)
            rng_cfg["seed"] = seed
            rng_state = None
            rng_mu = None
            branch_ok = True
            for d in range(int(depth)):
                cand = self._sample_one(parent, branch_index=branch_index, seed=seed, rng_cfg=rng_cfg, rng_state=rng_state, rng_mu=rng_mu)
                if len(self._nodes) >= max_nodes:
                    self.pruning_totals["node_budget"] = int(self.pruning_totals.get("node_budget", 0)) + 1
                    self.pruning_totals["total"] = int(self.pruning_totals.get("total", 0)) + 1
                    branch_ok = False
                    break
                node = self._add_node(
                    cand, retained=True, pruning_reason=None, step_index=step_index, materialize_cache=True,
                    candidate_rank=None, candidate_group="sample",
                )
                spawned += 1
                parent = node
                rng_cfg = cand["rng_cfg"]
                rng_state = cand["rng_state"]
                rng_mu = cand["rng_mu"]
                if node.stopped:
                    if node.status == "stopped":
                        pass
                    parent = None
                    break
            if branch_ok and parent is not None and parent.depth == depth and parent.active:
                if parent.id not in self.frontier:
                    self.frontier.append(parent.id)
        return spawned

    # ------------------------------------------------------------ phased depth
    def _next_phase_name(self) -> str | None:
        if self._staged is None:
            return None if self.complete else "expand"
        return {"expanded": "rank", "ranked": "prune", "pruned": "commit"}.get(str(self._staged.get("phase")), None)

    def _config_snapshot_for_stage(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "mode": str(cfg["mode"]),
            "width": int(cfg["width"]),
            "max_new_tokens": int(cfg["max_new_tokens"]),
            "length_penalty": float(cfg["length_penalty"]),
            "diversity": float(cfg["diversity"]),
            "seed": int(cfg["seed"]),
            "max_nodes": int(cfg["max_nodes"]),
            "stop_on_eos": bool(cfg["stop_on_eos"]),
            "eos_ids": list(cfg["eos_ids"]),
            "stop_strings": list(cfg["stop_strings"]),
            "sampler": copy.deepcopy(cfg["sampler"]),
        }

    def _stage_action(self, phase: str, **extra: Any) -> None:
        if self._staged is None:
            return
        self._staged.setdefault("phase_actions", []).append({"phase": phase, "at": time.time(), **extra})
        if len(self._staged["phase_actions"]) > 32:
            self._staged["phase_actions"] = self._staged["phase_actions"][-32:]

    def _expand_phase(self) -> None:
        if self._staged is not None:
            raise _err(
                "invalid_transition", "a depth is already staged; advance or commit it first",
                status=409, reason="staged_depth_in_progress",
                phase=self._staged.get("phase"), next_phase=self._next_phase_name(),
            )
        if self.complete:
            raise _err("invalid_transition", "search is complete; adjust settings or start a new search", status=409, reason="search_complete", step=self.steps)
        cfg = self._config_snapshot_for_stage()
        if cfg["mode"] == "sample":
            self._expand_sample(cfg)
        else:
            self._expand_beamish(cfg)
        self._staged["active_ms"] = 0.0
        self._stage_action("expand", candidates=len(self._staged["candidates"]))

    def _expand_beamish(self, cfg: Mapping[str, Any]) -> None:
        parents = [self._nodes[i] for i in self.frontier if i in self._nodes and self._nodes[i].retained and not self._nodes[i].pruned and not self._nodes[i].stopped and not self._nodes[i].expanded]
        if not parents:
            raise _err("invalid_transition", "search has no active frontier to expand", status=409, reason="search_complete")
        width = int(cfg["width"])
        all_cands: list[dict[str, Any]] = []
        for parent in parents:
            if parent._logits is None or parent._kv is None:
                kv, logits = self._materialize_kv(parent)
                parent._kv = kv
                parent._logits = logits
            k = 1 if cfg["mode"] == "greedy" else width
            top = self._top_tokens(parent._logits, k)
            for ti, (tid, lp) in enumerate(top):
                c = self._make_candidate(
                    parent, int(tid), float(lp), seq_hint=int(parent.seq) * 1000 + ti + 1,
                    seed=int(cfg["seed"]), branch_index=None,
                )
                c["decision"] = None
                c["pruning_reason"] = None
                c["retained"] = None
                c["pruned"] = None
                c["materialized"] = None
                c["omitted"] = False
                all_cands.append(c)
        for idx_c, c in enumerate(all_cands):
            c["candidate_id"] = f"c{idx_c + 1}"
        self._staged = {
            "step_index": int(self.steps) + 1,
            "phase": "expanded",
            "mode": str(cfg["mode"]),
            "config": copy.deepcopy(dict(cfg)),
            "parent_ids": [p.id for p in parents],
            "candidates": all_cands,
            "phase_actions": [],
        }

    def _expand_sample(self, cfg: Mapping[str, Any]) -> None:
        if self._root is None:
            raise _err("failed", "search root missing", status=500, reason="missing_root")
        width = int(cfg["width"])
        candidates: list[dict[str, Any]] = []
        expanded_parent_ids: list[str] = []
        if int(self.steps) == 0 and not self._root.expanded:
            parent = self._root
            if parent._logits is None or parent._kv is None:
                kv, logits = self._materialize_kv(parent)
                parent._kv = kv
                parent._logits = logits
            expanded_parent_ids.append(parent.id)
            for b in range(width):
                seed = int(cfg["seed"]) + b
                branch_cfg = copy.deepcopy(cfg["sampler"])
                branch_cfg["seed"] = seed
                c = self._sample_one(
                    parent, branch_index=b, seed=seed, rng_cfg=branch_cfg,
                    rng_state=None, rng_mu=None, count_draw=False,
                )
                candidates.append(c)
        else:
            parents = [self._nodes[i] for i in self.frontier if i in self._nodes and self._nodes[i].retained and not self._nodes[i].pruned and not self._nodes[i].stopped and not self._nodes[i].expanded]
            if not parents:
                raise _err("invalid_transition", "search has no active frontier to expand", status=409, reason="search_complete")
            for parent in parents:
                if parent._logits is None or parent._kv is None:
                    kv, logits = self._materialize_kv(parent)
                    parent._kv = kv
                    parent._logits = logits
                expanded_parent_ids.append(parent.id)
                c = self._sample_one(
                    parent, branch_index=int(parent.branch_index or 0), seed=int(parent.seed),
                    rng_cfg=parent.rng_cfg, rng_state=parent.rng_state, rng_mu=parent.rng_mu,
                    count_draw=False,
                )
                candidates.append(c)
        for idx_c, c in enumerate(candidates):
            c["candidate_id"] = f"c{idx_c + 1}"
            c["decision"] = None
            c["pruning_reason"] = None
            c["retained"] = None
            c["pruned"] = None
            c["materialized"] = None
            c["omitted"] = False
        self._staged = {
            "step_index": int(self.steps) + 1,
            "phase": "expanded",
            "mode": "sample",
            "config": copy.deepcopy(dict(cfg)),
            "parent_ids": expanded_parent_ids,
            "expanded_parent_ids": expanded_parent_ids,
            "candidates": candidates,
            "phase_actions": [],
        }

    def _rank_phase(self) -> None:
        staged = self._staged
        if staged is None or staged.get("phase") != "expanded":
            raise _err("invalid_transition", "rank phase requires an expanded staged depth", status=409, reason="phase_mismatch", phase=(staged or {}).get("phase", "idle"), expected_phase="rank")
        cfg = staged["config"]
        candidates: list[dict[str, Any]] = staged["candidates"]
        if cfg["mode"] == "sample":
            for idx_c, c in enumerate(candidates):
                c["candidate_rank"] = idx_c + 1
                c["candidate_group"] = "sample"
                c["rank_score"] = float(c["normalized_score"])
                c["diversity_penalty"] = 0.0
            staged["selected_active"] = []
            staged["remaining_active"] = []
            staged["retain_stopped"] = []
            staged["prune_stopped"] = []
            staged["phase"] = "ranked"
            self._stage_action("rank", ranked=len(candidates))
            return
        width = int(cfg["width"])
        diversity = float(cfg["diversity"])
        active_cands = [c for c in candidates if not c.get("stopped")]
        stopped_cands = [c for c in candidates if c.get("stopped")]
        selected_active: list[dict[str, Any]] = []
        remaining_active = list(active_cands)
        token_counts: dict[int, int] = {}
        while remaining_active and len(selected_active) < width:
            def key_for(c: dict[str, Any]):
                pen = diversity * token_counts.get(int(c["token_id"]), 0)
                return (
                    -(float(c["normalized_score"]) - pen), -float(c["normalized_score"]),
                    -float(c["cumulative_score"]), int(c["token_id"]),
                    tuple(int(x) for x in c["full_ids"]), str(c["parent_id"]), int(c["seq_hint"]),
                )
            best_i = min(range(len(remaining_active)), key=lambda i: key_for(remaining_active[i]))
            best = remaining_active.pop(best_i)
            best["diversity_penalty"] = float(diversity * token_counts.get(int(best["token_id"]), 0))
            best["rank_score"] = float(best["normalized_score"]) - float(best["diversity_penalty"])
            selected_active.append(best)
            token_counts[int(best["token_id"])] = token_counts.get(int(best["token_id"]), 0) + 1
        selected_ids_tokens = token_counts
        for c in remaining_active:
            c["diversity_penalty"] = float(diversity * selected_ids_tokens.get(int(c["token_id"]), 0))
            c["rank_score"] = float(c["normalized_score"]) - float(c["diversity_penalty"])
        remaining_active.sort(key=lambda c: (
            -float(c["rank_score"]), -float(c["normalized_score"]), -float(c["cumulative_score"]),
            int(c["token_id"]), tuple(int(x) for x in c["full_ids"]), str(c["parent_id"]), int(c["seq_hint"]),
        ))
        for idx_c, c in enumerate(selected_active):
            c["candidate_rank"] = idx_c + 1
            c["candidate_group"] = "active"
        for idx_c, c in enumerate(remaining_active):
            c["candidate_rank"] = len(selected_active) + idx_c + 1
            c["candidate_group"] = "active"
        stopped_sorted = sorted(stopped_cands, key=lambda c: (
            -float(c["normalized_score"]), -float(c["cumulative_score"]),
            int(c["token_id"]), tuple(int(x) for x in c["full_ids"]), str(c["parent_id"]), int(c["seq_hint"]),
        ))
        for idx_c, c in enumerate(stopped_sorted):
            c["candidate_rank"] = idx_c + 1
            c["candidate_group"] = "stopped"
            c["rank_score"] = float(c["normalized_score"])
        staged["selected_active"] = selected_active
        staged["remaining_active"] = remaining_active
        staged["retain_stopped"] = stopped_sorted[:width]
        staged["prune_stopped"] = stopped_sorted[width:]
        staged["phase"] = "ranked"
        self._stage_action("rank", active=len(active_cands), stopped=len(stopped_cands), selected_active=len(selected_active))

    def _prune_phase(self) -> None:
        staged = self._staged
        if staged is None or staged.get("phase") != "ranked":
            raise _err("invalid_transition", "prune phase requires a ranked staged depth", status=409, reason="phase_mismatch", phase=(staged or {}).get("phase", "idle"), expected_phase="prune")
        cfg = staged["config"]
        mode = str(cfg["mode"])
        max_nodes = int(cfg["max_nodes"])
        available = max(0, max_nodes - len(self._nodes))
        pruning_counts = {k: 0 for k in PRUNE_REASONS}
        pending_frontier: list[str] = []
        pending_stopped: list[str] = []
        pending_materialized_pruned: list[str] = []
        pending_omitted = 0
        used_slots = 0
        candidates: list[dict[str, Any]] = staged["candidates"]

        def _decide(c: dict[str, Any], decision: str, reason: str | None, retained: bool, pruned: bool, materialized: bool, omitted: bool = False) -> None:
            c["decision"] = decision
            c["pruning_reason"] = reason
            c["retained"] = bool(retained)
            c["pruned"] = bool(pruned)
            c["materialized"] = bool(materialized)
            c["omitted"] = bool(omitted)

        if mode == "sample":
            for c in candidates:
                cid = str(c["candidate_id"])
                if used_slots < available:
                    _decide(c, "retained_sample", None, True, False, True)
                    used_slots += 1
                    if c.get("stopped"):
                        pending_stopped.append(cid)
                    else:
                        pending_frontier.append(cid)
                else:
                    _decide(c, "dropped_node_budget", "node_budget", False, True, False)
                    pruning_counts["node_budget"] += 1
        else:
            selected_active: list[dict[str, Any]] = staged.get("selected_active") or []
            remaining_active: list[dict[str, Any]] = staged.get("remaining_active") or []
            retain_stopped: list[dict[str, Any]] = staged.get("retain_stopped") or []
            prune_stopped: list[dict[str, Any]] = staged.get("prune_stopped") or []
            retained_order = selected_active + retain_stopped
            for c in retained_order:
                cid = str(c["candidate_id"])
                if used_slots < available:
                    if c.get("stopped"):
                        _decide(c, "retained_stopped", None, True, False, True)
                        pending_stopped.append(cid)
                    else:
                        _decide(c, "retained_active", None, True, False, True)
                        pending_frontier.append(cid)
                    used_slots += 1
                else:
                    _decide(c, "dropped_node_budget", "node_budget", False, True, False)
                    pruning_counts["node_budget"] += 1
            pruned_order = [(c, "pruned_beam_width", "beam_width") for c in remaining_active] + [(c, "pruned_finished_rank", "finished_rank") for c in prune_stopped]
            for c, decision, reason in pruned_order:
                cid = str(c["candidate_id"])
                pruning_counts[reason] += 1
                if used_slots < available:
                    _decide(c, decision, reason, False, True, True)
                    used_slots += 1
                    pending_materialized_pruned.append(cid)
                else:
                    _decide(c, decision, reason, False, True, False, omitted=True)
                    pending_omitted += 1
        staged["pruning_counts"] = pruning_counts
        staged["pending_frontier"] = pending_frontier
        staged["pending_stopped"] = pending_stopped
        staged["pending_materialized_pruned"] = pending_materialized_pruned
        staged["pending_omitted"] = pending_omitted
        staged["phase"] = "pruned"
        self._stage_action("prune", pruning_counts=copy.deepcopy(pruning_counts), pending_frontier=len(pending_frontier), pending_stopped=len(pending_stopped), pending_omitted=pending_omitted)

    def _commit_phase(self) -> None:
        staged = self._staged
        if staged is None or staged.get("phase") != "pruned":
            raise _err("invalid_transition", "commit phase requires a pruned staged depth", status=409, reason="phase_mismatch", phase=(staged or {}).get("phase", "idle"), expected_phase="commit")
        t0 = time.perf_counter()
        cfg = staged["config"]
        mode = str(cfg["mode"])
        step_index = int(staged["step_index"])
        candidates: list[dict[str, Any]] = staged["candidates"]
        parent_ids = list(staged.get("parent_ids") or [])
        parents = [self._nodes[pid] for pid in parent_ids if pid in self._nodes]
        for parent in parents:
            parent.expanded = True
            if parent is not self._root:
                parent.status = "expanded"
        pruning_counts = {k: int((staged.get("pruning_counts") or {}).get(k, 0)) for k in PRUNE_REASONS}
        new_frontier: list[str] = []
        materialized_active = 0
        materialized_stopped = 0
        if mode == "sample":
            for c in candidates:
                if not c.get("materialized"):
                    continue
                node = self._add_node(
                    c, retained=True, pruning_reason=None, step_index=step_index, materialize_cache=True,
                    candidate_rank=c.get("candidate_rank"), candidate_group=c.get("candidate_group") or "sample",
                )
                if node.stopped:
                    materialized_stopped += 1
                else:
                    materialized_active += 1
                    new_frontier.append(node.id)
            for pid in parent_ids:
                p = self._nodes.get(pid)
                if p is not None and p is not self._root:
                    p._kv = None
                    p._logits = None
            self.stats["candidates_considered"] = int(self.stats.get("candidates_considered", 0)) + len(candidates)
            self.stats["sampled_draws"] = int(self.stats.get("sampled_draws", 0)) + len(candidates)
            self.pruning_totals["node_budget"] = int(self.pruning_totals.get("node_budget", 0)) + pruning_counts["node_budget"]
            self.pruning_totals["total"] = sum(int(self.pruning_totals.get(k, 0)) for k in PRUNE_REASONS)
            self.frontier = new_frontier
            self.complete = len(self.frontier) == 0
            if self.complete:
                self.stop_reason = "max_new_tokens" if step_index >= int(cfg["max_new_tokens"]) else "all_stopped"
            else:
                self.stop_reason = None
            self.steps = step_index
            self.step_history.append({
                "step": step_index,
                "action": "expand_rank_prune_commit",
                "mode": "sample",
                "expanded_parent_ids": parent_ids,
                "candidates": len(candidates),
                "retained_active": materialized_active,
                "retained_stopped": materialized_stopped,
                "pruned": copy.deepcopy(pruning_counts),
                "frontier_after": list(self.frontier),
                "nodes": len(self._nodes),
                "complete": bool(self.complete),
                "stop_reason": self.stop_reason,
                "forwards": int(self._forward_calls),
                "omitted_decisions": int(staged.get("pending_omitted", 0)),
            })
        else:
            selected_active: list[dict[str, Any]] = staged.get("selected_active") or []
            remaining_active: list[dict[str, Any]] = staged.get("remaining_active") or []
            retain_stopped: list[dict[str, Any]] = staged.get("retain_stopped") or []
            prune_stopped: list[dict[str, Any]] = staged.get("prune_stopped") or []
            retained_order = selected_active + retain_stopped
            for c in retained_order:
                if not c.get("materialized"):
                    continue
                node = self._add_node(
                    c, retained=True, pruning_reason=None, step_index=step_index, materialize_cache=True,
                    candidate_rank=c.get("candidate_rank"), candidate_group=c.get("candidate_group"),
                )
                if node.active:
                    new_frontier.append(node.id)
                    materialized_active += 1
                elif node.stopped:
                    materialized_stopped += 1
            for c in remaining_active + prune_stopped:
                if not c.get("materialized"):
                    continue
                self._add_node(
                    c, retained=False, pruning_reason=c.get("pruning_reason"), step_index=step_index,
                    materialize_cache=False, candidate_rank=c.get("candidate_rank"), candidate_group=c.get("candidate_group"),
                )
            for parent in parents:
                if parent is self._root:
                    parent.expanded = True
                    continue
                parent._kv = None
                parent._logits = None
            self.stats["candidates_considered"] = int(self.stats.get("candidates_considered", 0)) + len(candidates)
            for reason in PRUNE_REASONS:
                cnt = int(pruning_counts.get(reason, 0))
                if cnt:
                    self.pruning_totals[reason] = int(self.pruning_totals.get(reason, 0)) + cnt
            self.pruning_totals["total"] = sum(int(self.pruning_totals.get(k, 0)) for k in PRUNE_REASONS)
            self.frontier = new_frontier
            self.complete = len(self.frontier) == 0
            if self.complete:
                self.stop_reason = "max_new_tokens" if step_index >= int(cfg["max_new_tokens"]) else "all_stopped"
            else:
                self.stop_reason = None
            self.steps = step_index
            self.step_history.append({
                "step": step_index,
                "action": "expand_rank_prune_commit",
                "mode": str(cfg["mode"]),
                "expanded_parent_ids": parent_ids,
                "candidates": len(candidates),
                "retained_active": materialized_active,
                "retained_stopped": materialized_stopped,
                "pruned": copy.deepcopy(pruning_counts),
                "frontier_after": list(self.frontier),
                "nodes": len(self._nodes),
                "complete": bool(self.complete),
                "stop_reason": self.stop_reason,
                "forwards": int(self._forward_calls),
                "omitted_decisions": int(staged.get("pending_omitted", 0)),
            })
        if len(self.step_history) > 128:
            self.step_history = self.step_history[-128:]
        self._last_step_ms = (time.perf_counter() - t0) * 1000.0
        if self.step_history:
            self.step_history[-1]["ms"] = round(float(self._last_step_ms), 3)
        self._staged = None
        self._refresh_shared_prefix()

    def step(self) -> dict[str, Any]:
        """Whole-depth convenience: run all remaining phases of one depth to commit."""
        with self._lock:
            if self.complete and self._staged is None:
                raise _err("invalid_transition", "search is complete; adjust settings or start a new search", status=409, reason="search_complete", step=self.steps)
            t0 = time.perf_counter()
            if self._staged is None:
                self._expand_phase()
            if self._staged is not None and self._staged.get("phase") == "expanded":
                self._rank_phase()
            if self._staged is not None and self._staged.get("phase") == "ranked":
                self._prune_phase()
            if self._staged is not None and self._staged.get("phase") == "pruned":
                self._commit_phase()
            self._last_step_ms = (time.perf_counter() - t0) * 1000.0
            if self.step_history:
                self.step_history[-1]["ms"] = round(float(self._last_step_ms), 3)
            return self.public_state()

    def advance_phase(self, action: str = "next") -> dict[str, Any]:
        """Advance exactly one phase (expand -> rank -> prune -> commit), or whole depth."""
        with self._lock:
            act = str(action or "next").strip().lower()
            if act not in PHASE_ACTIONS:
                raise _err("invalid_request", f"unknown phase action {action!r}", reason="invalid_phase_action", allowed=list(PHASE_ACTIONS))
            if act == "depth":
                return self.step()
            expected = self._next_phase_name()
            if expected is None:
                raise _err("invalid_transition", "search is complete; no phases remain", status=409, reason="search_complete", step=self.steps)
            requested = expected if act == "next" else act
            if requested != expected:
                raise _err(
                    "invalid_transition",
                    f"cannot advance phase {requested}; expected next phase is {expected}",
                    status=409, reason="phase_mismatch",
                    phase=(self._staged or {}).get("phase", "idle"),
                    expected_phase=expected, requested_phase=requested,
                )
            if expected == "expand":
                self._expand_phase()
            elif expected == "rank":
                self._rank_phase()
            elif expected == "prune":
                self._prune_phase()
            elif expected == "commit":
                self._commit_phase()
            return self.public_state()

    # -------------------------------------------------------------- restore/fork
    def restore_node(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            if self._staged is not None:
                raise _err(
                    "invalid_transition",
                    "cannot restore a pruned node while a depth is staged; finish or commit the staged depth first",
                    status=409, reason="staged_depth_in_progress",
                    phase=self._staged.get("phase"), next_phase=self._next_phase_name(),
                )
            node = self._nodes.get(str(node_id))
            if node is None:
                raise _err("not_found", f"unknown search node {node_id!r}", status=404, reason="unknown_node")
            if node is self._root:
                raise _err("invalid_request", "the root node is always retained", reason="root_not_prunable")
            if not node.pruned:
                raise _err("invalid_request", "only pruned nodes can be restored", reason="node_not_pruned")
            # validate no ancestor was pruned/removed (ancestors are retained in a tree)
            node.pruned = False
            node.retained = True
            node.pruning_reason = None
            node.step_pruned = None
            if node.stopped:
                node.status = "stopped"
            else:
                node.status = "active"
            if not node.stopped:
                kv, logits = self._materialize_kv(node)
                node._kv = kv
                node._logits = logits
                if node.cache_info is None:
                    cinfo = self._cache_info(node.tokens, kv)
                    node.cache_info = cinfo
                    node.cache_digest = cinfo["digest"]
                    node.cache_bytes = cinfo["bytes"]
                    node.cache_slots = cinfo["slots"]
                if node.next_logits_digest is None:
                    node.next_logits_digest = self._logits_digest(logits)
                if node.id not in self.frontier:
                    self.frontier.append(node.id)
            else:
                kv, logits = self._materialize_kv(node)
                if node.cache_info is None:
                    cinfo = self._cache_info(node.tokens, kv)
                    node.cache_info = cinfo
                    node.cache_digest = cinfo["digest"]
                    node.cache_bytes = cinfo["bytes"]
                    node.cache_slots = cinfo["slots"]
                node.next_logits_digest = self._logits_digest(logits)
            self.stats["restored"] = int(self.stats.get("restored", 0)) + 1
            self.complete = len(self.frontier) == 0
            if not self.complete:
                self.stop_reason = None
            self.events.append({"action": "restore", "at": time.time(), "steps": int(self.steps), "node_id": node.id})
            if len(self.events) > 128:
                self.events = self.events[-128:]
            self._refresh_shared_prefix()
            return self.public_state()

    def _fork_sampler(self, node: SearchNode) -> dict[str, Any]:
        if self.config["mode"] == "sample":
            if node.rng_state is not None:
                cfg = copy.deepcopy(dict(node.rng_cfg or self.sample_cfg))
                cfg["seed"] = int(node.seed)
                return {
                    "cfg": cfg,
                    "gen_state": node.rng_state.detach().clone(),
                    "mu": float(node.rng_mu if node.rng_mu is not None else 2 * float(cfg.get("mirostat_tau", 5.0))),
                    "mode": "branch_rng",
                    "digest": rng_state_digest(node.rng_state),
                }
            cfg = copy.deepcopy(self.sample_cfg)
            cfg["seed"] = int(node.seed if node.seed is not None else self.config["seed"])
            sampler = Sampler(self.tok)
            sampler.cfg = cfg
            sampler.reseed()
            return {
                "cfg": cfg,
                "gen_state": sampler.gen.get_state().detach().clone(),
                "mu": float(sampler.mu),
                "mode": "sample_root_seed",
                "digest": rng_state_digest(sampler.gen.get_state()),
            }
        # greedy or beam: deterministic greedy continuation that matches the best next search step
        cfg = copy.deepcopy(dict(self.sampler_cfg))
        cfg["mode"] = "greedy"
        cfg["seed"] = int(node.seed if node.seed is not None else self.config["seed"])
        cfg["ignore_eos"] = bool(cfg.get("ignore_eos", False))
        sampler = Sampler(self.tok)
        sampler.cfg = cfg
        sampler.reseed()
        return {
            "cfg": cfg,
            "gen_state": sampler.gen.get_state().detach().clone(),
            "mu": float(sampler.mu),
            "mode": "greedy_top1",
            "digest": rng_state_digest(sampler.gen.get_state()),
        }

    def fork_payload(
        self,
        node_id: str,
        live_snapshot: Mapping[str, Any],
        *,
        branch_id: int,
        revision: int,
        branch_name: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            node = self._nodes.get(str(node_id))
            if node is None:
                raise _err("not_found", f"unknown search node {node_id!r}", status=404, reason="unknown_node")
            if node.pruned or not node.retained:
                raise _err("invalid_request", "only retained nodes can be forked into Debug", reason="node_pruned")
            kv, logits = self._materialize_kv(node)
            cinfo = node.cache_info or self._cache_info(node.tokens, kv)
            sampler_state = self._fork_sampler(node)
            new_rev = int(revision)
            tokens = [copy.deepcopy(t) for t in node.tokens]
            positions = self._token_positions(tokens)
            metas = []
            for i, (tokd, pos) in enumerate(zip(tokens, positions)):
                meta = {
                    "uid": int(tokd.get("uid", i + 1)),
                    "id": int(tokd["id"]),
                    "pos": float(pos),
                    "source_uid": int(tokd.get("uid", i + 1)),
                    "origin": "search_fork",
                    "write_revision": new_rev,
                    "write_compute_revision": int(live_snapshot.get("compute_revision", 0)),
                    "write_model_version": int(getattr(self.model, "version", 0)),
                }
                if bool(tokd.get("hidden", False)):
                    meta["hidden"] = True
                metas.append(meta)
            cache = {
                "K": [k.detach().clone() for k in kv["K"]],
                "V": [v.detach().clone() for v in kv["V"]],
                "meta": metas,
                "hits": 0,
                "misses": len(metas),
                "version": 1,
            }
            prompt_ids_meta = [int(x) for x in self.prompt["ids"]]
            prompt_text_meta = _decode_ids(self.tok, prompt_ids_meta)
            # The fork's pinned prompt is the exact shared prefix token sequence, so the
            # token strip, cache slots and generated branch tokens all align by index.
            prompt_spec = {
                "mode": "raw",
                "raw": prompt_text_meta,
                "messages": [{"role": "user", "content": prompt_text_meta}],
                "template": self.compose.get("template") if isinstance(self.compose, Mapping) else None,
            }
            snap = copy.deepcopy(dict(live_snapshot))
            snap["ctx"] = tokens
            snap["cache"] = cache
            snap["sampler"] = {
                "cfg": copy.deepcopy(sampler_state["cfg"]),
                "gen_state": sampler_state["gen_state"].detach().clone(),
                "mu": float(sampler_state["mu"]),
            }
            snap["compose"] = prompt_spec
            snap["revision"] = new_rev
            snap["compute_revision"] = int(live_snapshot.get("compute_revision", 0))
            snap["last_step"] = None
            snap["gen_log"] = []
            branches = copy.deepcopy(dict(live_snapshot.get("branches") or {}))
            parent_branch = live_snapshot.get("branch")
            branches[int(branch_id)] = {
                "id": int(branch_id),
                "name": branch_name or f"search fork · {node.id}",
                "parent": parent_branch,
                "fork_at": len(tokens),
                "tokens": [copy.deepcopy(t) for t in tokens],
                "created": time.time(),
                "search": {"job_id": self.job_id, "node_id": node.id, "edge_id": node.edge_id, "depth": node.depth},
            }
            snap["branches"] = branches
            snap["branch"] = int(branch_id)
            snap["branch_ids_next"] = max([int(k) for k in branches.keys()] + [int(branch_id)]) + 1
            max_uid = max([int(t.get("uid", 0)) for t in tokens] + [int(snap.get("uids_next", 1)) - 1])
            snap["uids_next"] = max_uid + 1
            cont_ids = list(node.continuation_ids)
            meta = {
                "job_id": self.job_id,
                "node_id": node.id,
                "edge_id": node.edge_id,
                "depth": int(node.depth),
                "token_ids": cont_ids,
                "tokens": [_tok_info(self.tok, tid) for tid in cont_ids],
                "text": node.continuation_text,
                "continuation_ids": cont_ids,
                "prompt_token_count": len(self.prompt["ids"]),
                "prompt_ids": prompt_ids_meta,
                "prompt_text": prompt_text_meta,
                "seed": int(node.seed),
                "branch_index": node.branch_index,
                "prefix_id": node.prefix_id,
                "cache_digest": cinfo["digest"],
                "cache_bytes": int(cinfo["bytes"]),
                "cache_slots": int(cinfo["slots"]),
                "rng_digest": sampler_state["digest"],
                "sampler_mode": sampler_state["mode"],
                "sampler_cfg": _sampler_public_summary(sampler_state["cfg"]),
                "stopped": bool(node.stopped),
                "stop_reason": node.stop_reason,
                "isolated": True,
                "parent_untouched": False,
            }
            return {
                "snapshot": snap,
                "last_logits": logits.detach().clone(),
                "prompt_spec": prompt_spec,
                "metadata": meta,
                "node": node,
                "cache_info": cinfo,
                "sampler_state": sampler_state,
            }

    # ---------------------------------------------------------------- snapshot
    def _refresh_shared_prefix(self) -> None:
        groups: dict[str, list[str]] = {}
        for nid in self._order:
            n = self._nodes[nid]
            groups.setdefault(n.prefix_id, []).append(nid)
        for nid in self._order:
            n = self._nodes[nid]
            peers = [x for x in groups.get(n.prefix_id, []) if x != nid]
            n.shared_prefix = bool(peers)
            n.shared_prefix_with = peers[:12]

    def _final_key(self, n: SearchNode):
        return (
            -float(n.normalized_score), -float(n.cumulative_score), -int(n.depth),
            int(n.token_id) if n.token_id is not None else -1, tuple(int(x) for x in n.full_ids), int(n.seq),
        )

    def _is_final_candidate(self, n: SearchNode) -> bool:
        if n.pruned or not n.retained:
            return False
        if n is self._root:
            return self.steps == 0
        return n.status in ("active", "stopped")

    def _ordered_nodes(self) -> tuple[list[SearchNode], list[SearchNode]]:
        finals = [self._nodes[i] for i in self._order if self._is_final_candidate(self._nodes[i])]
        finals.sort(key=self._final_key)
        for idx, n in enumerate(finals):
            n.final_rank = idx + 1
        internals = [self._nodes[i] for i in self._order if self._nodes[i] not in finals and self._nodes[i].retained and not self._nodes[i].pruned]
        internals.sort(key=lambda n: (int(n.depth), int(n.seq)))
        for n in internals:
            n.final_rank = None
        pruned = [self._nodes[i] for i in self._order if self._nodes[i].pruned or not self._nodes[i].retained]
        pruned.sort(key=lambda n: (int(n.step_pruned or 0), int(n.depth), int(n.candidate_rank or 0), int(n.seq)))
        for n in pruned:
            n.final_rank = None
        ranked = finals + internals + pruned
        for idx, n in enumerate(ranked):
            n.table_rank = idx + 1
        return ranked, finals

    def _coords(self, ranked: Sequence[SearchNode]) -> dict[str, list[float]]:
        by_depth: dict[int, list[SearchNode]] = {}
        for n in ranked:
            by_depth.setdefault(int(n.depth), []).append(n)
        coord: dict[str, list[float]] = {}
        for depth, nodes in by_depth.items():
            cnt = len(nodes)
            for i, n in enumerate(nodes):
                y = 0.0 if cnt <= 1 else (float(i) - (float(cnt) - 1) / 2.0) * 0.9
                z = 0.0 if depth == 0 else float(n.normalized_score)
                coord[n.id] = [float(depth), float(y), float(z)]
        return coord

    def _public_node(self, n: SearchNode, coord: Mapping[str, Sequence[float]]) -> dict[str, Any]:
        lp = float(n.logprob) if n.depth > 0 else 0.0
        cum = float(n.cumulative_score)
        norm = float(n.normalized_score)
        alpha = float(self.config["length_penalty"])
        return {
            "id": n.id,
            "edge_id": n.edge_id,
            "parent_id": n.parent_id,
            "depth": int(n.depth),
            "token_id": int(n.token_id) if n.token_id is not None else None,
            "token": copy.deepcopy(n.token_info),
            "token_text": (n.token_info or {}).get("text") if isinstance(n.token_info, Mapping) else None,
            "token_ids": list(n.continuation_ids),
            "continuation_ids": list(n.continuation_ids),
            "prefix_length": int(n.prefix_length if n.prefix_length is not None else len(n.full_ids)),
            "text": str(n.continuation_text or ""),
            "continuation_text": str(n.continuation_text or ""),
            "logprob": _jnum(lp),
            "raw_logprob": _jnum(lp),
            "logprob_source": "model_raw_log_softmax",
            "cumulative_score": _jnum(cum),
            "length_normalization": {
                "method": "cumulative_logprob / depth ** length_penalty",
                "alpha": _jnum(alpha),
                "length": int(n.depth),
                "normalized_score": _jnum(norm),
            },
            "normalized_score": _jnum(norm),
            "rank_score": _jnum(n.rank_score),
            "diversity_penalty": _jnum(n.diversity_penalty),
            "stopped": bool(n.stopped),
            "frozen": bool(n.stopped),
            "stop_reason": n.stop_reason,
            "seed": int(n.seed),
            "branch_index": n.branch_index,
            "rng_digest": n.rng_digest,
            "rng_state_digest": n.rng_digest,
            "pruning_reason": n.pruning_reason,
            "pruned": bool(n.pruned),
            "retained": bool(n.retained),
            "status": n.status,
            "expanded": bool(n.expanded),
            "prefix_id": n.prefix_id,
            "parent_prefix_id": n.parent_prefix_id,
            "shared_prefix": bool(n.shared_prefix),
            "shared_prefix_with": list(n.shared_prefix_with or []),
            "cache": copy.deepcopy(n.cache_info) if n.cache_info else None,
            "cache_digest": n.cache_digest,
            "cache_bytes": n.cache_bytes,
            "cache_slots": n.cache_slots,
            "next_logits_digest": n.next_logits_digest,
            "sampler": copy.deepcopy(n.sampler_info) if n.sampler_info else None,
            "step_created": int(n.step_created or 0),
            "step_pruned": n.step_pruned,
            "candidate_rank": n.candidate_rank,
            "candidate_group": n.candidate_group,
            "final_rank": n.final_rank,
            "table_rank": int(n.table_rank or 0),
            "coord": [_jnum(x) for x in coord.get(n.id, [int(n.depth), 0.0, 0.0])],
            "label": ("" if n.depth == 0 else str((n.token_info or {}).get("text", n.token_id))),
        }

    def _staging_public(self) -> dict[str, Any] | None:
        staged = self._staged
        if staged is None:
            return None
        cfg = staged.get("config") or {}
        phase = str(staged.get("phase"))
        next_phase = {"expanded": "rank", "ranked": "prune", "pruned": "commit"}.get(phase)
        candidates: list[dict[str, Any]] = list(staged.get("candidates") or [])
        alpha = float(cfg.get("length_penalty", self.config["length_penalty"]))
        prefix_counts: dict[str, int] = {}
        for n in self._nodes.values():
            prefix_counts[n.prefix_id] = prefix_counts.get(n.prefix_id, 0) + 1
        for c in candidates:
            pid = str(c.get("prefix_id"))
            prefix_counts[pid] = prefix_counts.get(pid, 0) + 1
        pending_frontier = list(staged.get("pending_frontier") or []) if phase == "pruned" else []
        pending_stopped = list(staged.get("pending_stopped") or []) if phase == "pruned" else []
        pending_materialized_pruned = list(staged.get("pending_materialized_pruned") or []) if phase == "pruned" else []
        pending_frontier_set = set(pending_frontier)
        pending_stopped_set = set(pending_stopped)
        pending_materialized_pruned_set = set(pending_materialized_pruned)

        def _pub_candidate(c: dict[str, Any]) -> dict[str, Any]:
            cid = str(c.get("candidate_id"))
            pid = str(c.get("prefix_id"))
            peers = max(0, int(prefix_counts.get(pid, 1)) - 1)
            depth = int(c.get("depth", 0))
            lp = float(c.get("logprob", 0.0))
            cum = float(c.get("cumulative_score", 0.0))
            norm = float(c.get("normalized_score", 0.0))
            return {
                "candidate_id": cid,
                "parent_id": c.get("parent_id"),
                "depth": depth,
                "token_id": int(c["token_id"]) if c.get("token_id") is not None else None,
                "token_text": (c.get("token_info") or {}).get("text") if isinstance(c.get("token_info"), Mapping) else None,
                "token_ids": list(c.get("continuation_ids") or []),
                "text": str(c.get("continuation_text") or ""),
                "logprob": _jnum(lp),
                "raw_logprob": _jnum(lp),
                "logprob_source": "model_raw_log_softmax",
                "cumulative_score": _jnum(cum),
                "length_normalization": {
                    "method": "cumulative_logprob / depth ** length_penalty",
                    "alpha": _jnum(alpha), "length": depth, "normalized_score": _jnum(norm),
                },
                "normalized_score": _jnum(norm),
                "rank_score": _jnum(c.get("rank_score", norm)),
                "diversity_penalty": _jnum(c.get("diversity_penalty", 0.0)),
                "stopped": bool(c.get("stopped")),
                "frozen": bool(c.get("stopped")),
                "stop_reason": c.get("stop_reason"),
                "seed": int(c.get("seed", self.config["seed"])),
                "branch_index": c.get("branch_index"),
                "rng_digest": c.get("rng_digest"),
                "rng_state_digest": c.get("rng_digest"),
                "prefix_id": pid,
                "parent_prefix_id": c.get("parent_prefix_id"),
                "prefix_length": int(c.get("prefix_length", len(c.get("full_ids") or []))),
                "shared_prefix": bool(peers > 0),
                "shared_prefix_with": [x.get("candidate_id") for x in candidates if x is not c and str(x.get("prefix_id")) == pid][:12],
                "candidate_rank": c.get("candidate_rank"),
                "candidate_group": c.get("candidate_group"),
                "decision": c.get("decision"),
                "pruning_reason": c.get("pruning_reason"),
                "retained": c.get("retained"),
                "pruned": c.get("pruned"),
                "materialized": c.get("materialized"),
                "omitted": bool(c.get("omitted", False)),
                "in_pending_frontier": cid in pending_frontier_set,
                "in_pending_stopped": cid in pending_stopped_set,
                "in_pending_materialized_pruned": cid in pending_materialized_pruned_set,
                "sampler": copy.deepcopy(c.get("sampler_info")),
            }

        candidates_pub = [_pub_candidate(c) for c in candidates]
        decisions = []
        if phase in ("pruned",):
            for c in candidates:
                decisions.append({
                    "candidate_id": c.get("candidate_id"),
                    "parent_id": c.get("parent_id"),
                    "token_id": int(c["token_id"]) if c.get("token_id") is not None else None,
                    "token_text": (c.get("token_info") or {}).get("text") if isinstance(c.get("token_info"), Mapping) else None,
                    "decision": c.get("decision"),
                    "pruning_reason": c.get("pruning_reason"),
                    "retained": c.get("retained"),
                    "pruned": c.get("pruned"),
                    "materialized": c.get("materialized"),
                    "omitted": bool(c.get("omitted", False)),
                    "candidate_rank": c.get("candidate_rank"),
                    "candidate_group": c.get("candidate_group"),
                    "normalized_score": _jnum(c.get("normalized_score")),
                    "rank_score": _jnum(c.get("rank_score", c.get("normalized_score"))),
                })
        pruning_counts = {k: int((staged.get("pruning_counts") or {}).get(k, 0)) for k in PRUNE_REASONS}
        preview = {k: int(self.pruning_totals.get(k, 0)) + pruning_counts.get(k, 0) for k in PRUNE_REASONS}
        preview["total"] = int(sum(preview.values()))
        frozen_cfg = {
            "mode": cfg.get("mode"),
            "width": int(cfg.get("width", self.config["width"])),
            "max_new_tokens": int(cfg.get("max_new_tokens", self.config["max_new_tokens"])),
            "length_penalty": _jnum(cfg.get("length_penalty")),
            "diversity": _jnum(cfg.get("diversity")),
            "seed": int(cfg.get("seed", self.config["seed"])),
            "max_nodes": int(cfg.get("max_nodes", self.config["max_nodes"])),
            "stop_on_eos": bool(cfg.get("stop_on_eos")),
            "eos_ids": list(cfg.get("eos_ids") or []),
            "stop_strings": list(cfg.get("stop_strings") or []),
            "sampler": _sampler_public_summary(cfg.get("sampler") or {}),
        }
        return {
            "active": True,
            "step": int(staged.get("step_index", self.steps + 1)),
            "depth": max([int(c.get("depth", 0)) for c in candidates] or [int(staged.get("step_index", 0))]),
            "phase": phase,
            "next_phase": next_phase,
            "phases_done": [str(a.get("phase")) for a in (staged.get("phase_actions") or [])],
            "phase_actions": copy.deepcopy(staged.get("phase_actions") or []),
            "mode": staged.get("mode"),
            "expanded_parent_ids": list(staged.get("parent_ids") or []),
            "config": frozen_cfg,
            "config_frozen": True,
            "candidates": candidates_pub,
            "candidate_count": len(candidates_pub),
            "decisions": decisions,
            "pruning_counts": pruning_counts,
            "pruning_totals_preview": preview,
            "pending_frontier": pending_frontier,
            "pending_frontier_candidates": [{"candidate_id": cid, "parent_id": next((c.get("parent_id") for c in candidates if c.get("candidate_id") == cid), None), "token_id": next((c.get("token_id") for c in candidates if c.get("candidate_id") == cid), None), "token_text": next(((c.get("token_info") or {}).get("text") for c in candidates if c.get("candidate_id") == cid), None), "depth": next((c.get("depth") for c in candidates if c.get("candidate_id") == cid), None)} for cid in pending_frontier],
            "pending_stopped": pending_stopped,
            "pending_materialized_pruned": pending_materialized_pruned,
            "pending_omitted": int(staged.get("pending_omitted", 0)),
            "committed_state_untouched": True,
            "locks": {
                "configure": True,
                "restore": True,
                "fork_uses": "committed_retained_nodes_only",
                "next_phase_allowed": bool(next_phase),
            },
        }

    def public_state(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_shared_prefix()
            ranked, finals = self._ordered_nodes()
            coord = self._coords(ranked)
            nodes_pub = [self._public_node(n, coord) for n in ranked]
            by_id = {n.id: n for n in ranked}
            edges_pub = []
            for n in ranked:
                if n.parent_id is None:
                    continue
                edges_pub.append({
                    "id": n.edge_id,
                    "edge_id": n.edge_id,
                    "source": n.parent_id,
                    "target": n.id,
                    "token_id": int(n.token_id) if n.token_id is not None else None,
                    "token_text": (n.token_info or {}).get("text") if isinstance(n.token_info, Mapping) else None,
                    "depth": int(n.depth),
                    "logprob": _jnum(n.logprob),
                    "cumulative_score": _jnum(n.cumulative_score),
                    "normalized_score": _jnum(n.normalized_score),
                    "length_normalization": {"alpha": _jnum(self.config["length_penalty"]), "length": int(n.depth), "normalized_score": _jnum(n.normalized_score)},
                    "stopped": bool(n.stopped),
                    "stop_reason": n.stop_reason,
                    "seed": int(n.seed),
                    "pruning_reason": n.pruning_reason,
                    "retained": bool(n.retained),
                    "pruned": bool(n.pruned),
                    "prefix_id": n.prefix_id,
                    "parent_prefix_id": n.parent_prefix_id,
                    "shared_prefix": bool(n.shared_prefix),
                    "branch_index": n.branch_index,
                    "rng_digest": n.rng_digest,
                })
            final_rows = []
            for idx, n in enumerate(finals):
                final_rows.append({
                    "rank": idx + 1,
                    "node_id": n.id,
                    "edge_id": n.edge_id,
                    "depth": int(n.depth),
                    "token_ids": list(n.continuation_ids),
                    "text": str(n.continuation_text or ""),
                    "cumulative_score": _jnum(n.cumulative_score),
                    "normalized_score": _jnum(n.normalized_score),
                    "logprob": _jnum(n.logprob),
                    "stopped": bool(n.stopped),
                    "stop_reason": n.stop_reason,
                    "seed": int(n.seed),
                    "prefix_id": n.prefix_id,
                    "pruning_reason": None,
                })
            totals = {k: int(self.pruning_totals.get(k, 0)) for k in PRUNE_REASONS}
            totals["total"] = int(sum(totals.values()))
            active_nodes = [n for n in self._nodes.values() if n.retained and not n.pruned and not n.stopped and not n.expanded]
            stopped_nodes = [n for n in self._nodes.values() if n.retained and not n.pruned and n.stopped]
            pruned_nodes = [n for n in self._nodes.values() if n.pruned or not n.retained]
            depth_max = max([int(n.depth) for n in self._nodes.values()] or [0])
            labels = {
                "display": "derived",
                "model_scores": "Authoritative Python: edge logprob is the raw model log-softmax for the chosen token from the isolated forward pass; cumulative_score sums edge logprobs; normalized_score = cumulative_score / depth**length_penalty (depth=0 -> 0).",
                "derived": "Rankings, pruning decisions, pruning totals, prefix IDs, shared-prefix flags, final ranks and 3D layout coordinates are derived in Python from those authoritative scores.",
                "sampled": "In sample mode branch tokens are sampled by the cloned authoritative sampler chain on per-branch isolated RNG state (seed = base seed + branch index); seeds and RNG state digests are recorded. The live session RNG is never consumed.",
                "layout": "3D coordinates are derived structural layout only: x = depth, y = sibling lane within the depth, z = length-normalized score.",
                "pruning": "Beam search keeps at most width active candidates (and at most width frozen/stopped candidates) per step; pruned candidates are recorded as nodes when the node budget permits and counted in pruning totals always. Beam width 1 ranking reduces to greedy selection at every step.",
                "stopped": "EOS, stop-string, max_new_tokens and context-limit nodes are frozen: they never expand and remain candidates in the final ranking.",
                "tie_break": "Deterministic ties: normalized score desc, cumulative score desc, token id asc, full token sequence asc, parent id asc, creation order asc; stable token sort keeps smaller token ids first on equal model logits.",
                "isolation": "Search uses a captured read-only model/tokenizer/knob snapshot and per-node isolated KV caches; live control context, KV cache, weights, interventions and RNG are untouched.",
                "quality": "logprob/cumulative scores are model probabilities; sampled tokens are samples, not model preferences.",
                "phasing": "Granular phase stepping: expand computes scored candidates from committed frontier logits; rank assigns candidate ranks/scores; prune assigns retained/pruned decisions, pruning reasons and pending frontier without mutating the committed tree; commit materializes committed nodes/edges, frontier, steps and pruning totals. Configure and restore are locked while a depth is staged; fork always uses committed retained nodes only.",
            }
            assumptions = [
                "length normalization: normalized_score = cumulative_logprob / depth**length_penalty (0 for root); change length_penalty to re-rank without re-running model forwards.",
                "diversity penalty (beam mode): during each step, active candidates whose token id repeats an already selected active candidate are ranked down by diversity * repeat_count; original normalized scores are preserved separately.",
                "beam/greedy expansion considers the top min(width, vocab) next tokens per active parent token under raw model log-softmax; score ties resolve deterministically by documented tie_break.",
                "independent sampled branches use one branch per width value; each branch has its own cloned RNG state and seed = seed + branch_index and samples one token per step until stopped/frozen or max_new_tokens.",
                "pruned candidate decisions are counted in pruning_totals; materialized pruned nodes are bounded by max_nodes and can be restored to the frontier if not stopped.",
                "forking a retained node copies its exact prompt+continuation tokens, isolated KV cache and RNG state (branch RNG for sample mode; greedy top-1 RNG for greedy/beam) into a new live Debug control.",
                "phased stepping freezes configuration at expand and rejects configure/restore until commit; retries with the same command_id replay the stored result without advancing again; whole-depth step runs all remaining phases to commit.",
            ]
            prompt_tokens_pub = [{"index": i, "uid": int(t.get("uid", i + 1)), "id": int(t["id"]), "text": _tok_text(self.tok, int(t["id"])), "pos": _jnum(p), "hidden": bool(t.get("hidden", False))} for i, (t, p) in enumerate(zip(self.prompt["tokens"], self.prompt["positions"]))]
            config_public = {
                "mode": self.config["mode"],
                "width": int(self.config["width"]),
                "max_new_tokens": int(self.config["max_new_tokens"]),
                "length_penalty": _jnum(self.config["length_penalty"]),
                "diversity": _jnum(self.config["diversity"]),
                "seed": int(self.config["seed"]),
                "max_nodes": int(self.config["max_nodes"]),
                "stop_on_eos": bool(self.config["stop_on_eos"]),
                "eos_ids": list(self.config["eos_ids"]),
                "stop_strings": list(self.config["stop_strings"]),
                "sampler": _sampler_public_summary(self.config["sampler"]),
                "normalization_notes": list(self.config.get("normalization_notes") or []),
            }
            result = {
                "schema": SEARCH_SCHEMA,
                "version": SEARCH_VERSION,
                "ok": True,
                "job_id": self.job_id,
                "mode": self.config["mode"],
                "phase": ("idle" if self._staged is None else str(self._staged.get("phase"))),
                "next_phase": self._next_phase_name(),
                "phase_order": list(PHASE_ORDER),
                "phase_actions": list(PHASE_ACTIONS),
                "staging": self._staging_public(),
                "config": config_public,
                "prompt": {
                    "source": self.prompt["source"],
                    "text": self.prompt["text"],
                    "ids": list(self.prompt["ids"]),
                    "tokens": prompt_tokens_pub,
                    "count": len(self.prompt["ids"]),
                    "prefix_id": self.prompt["prefix_id"],
                    "positions": [_jnum(x) for x in self.prompt["positions"]],
                    "hidden_count": int(sum(1 for h in self.prompt["hidden"] if h)),
                    "usage": "initial prompt / shared prefix for all branches",
                },
                "root_id": self._root.id if self._root is not None else None,
                "steps": int(self.steps),
                "current_depth": int(depth_max),
                "complete": bool(self.complete),
                "stop_reason": self.stop_reason,
                "active_frontier": [n.id for n in active_nodes],
                "active_count": len(active_nodes),
                "stopped_count": len(stopped_nodes),
                "pruned_count": len(pruned_nodes),
                "node_count": len(self._nodes),
                "nodes": nodes_pub,
                "edges": edges_pub,
                "final": final_rows,
                "best_node_id": final_rows[0]["node_id"] if final_rows else None,
                "pruning_totals": totals,
                "budget": {
                    "max_nodes": int(self.config["max_nodes"]),
                    "nodes_used": len(self._nodes),
                    "nodes_remaining": max(0, int(self.config["max_nodes"]) - len(self._nodes)),
                    "max_new_tokens": int(self.config["max_new_tokens"]),
                    "width": int(self.config["width"]),
                },
                "stats": {
                    "forwards": int(self._forward_calls),
                    "nodes_created": len(self._nodes),
                    "candidates_considered": int(self.stats.get("candidates_considered", 0)),
                    "sampled_draws": int(self.stats.get("sampled_draws", 0)),
                    "restored": int(self.stats.get("restored", 0)),
                    "replays": int(self.stats.get("replays", 0)),
                    "steps": int(self.steps),
                    "root_prefill_ms": round(float(self._root_prefill_ms), 3),
                    "last_step_ms": round(float(self._last_step_ms), 3),
                },
                "step_history": copy.deepcopy(self.step_history[-32:]),
                "events": copy.deepcopy(self.events[-32:]),
                "labels": labels,
                "assumptions": assumptions,
                "binding": copy.deepcopy(self.binding),
                "scope": copy.deepcopy(self.scope),
                "isolation": {
                    "isolated": True,
                    "live_session_untouched": True,
                    "model_calculations": "python",
                    "per_node_cache": True,
                    "per_branch_rng": True,
                    "control_revision": self.binding.get("revision"),
                    "control_cursor": self.binding.get("cursor"),
                    "session_revision": self.binding.get("session_revision", self.session_revision),
                    "model_version": self.binding.get("model_version", self.model_version),
                },
                "sampler_cfg": _sampler_public_summary(self.config["sampler"]),
            }
            return result


# --------------------------------------------------------------- one-shot v1
def run_search(
    session: Any,
    raw_spec: Mapping[str, Any],
    *,
    preserve_sampler_mode: bool = False,
    binding: Mapping[str, Any] | None = None,
    step_limit: int | None = None,
    job_id: str | None = None,
) -> tuple[SearchEngine, dict[str, Any]]:
    snap = capture_live_snapshot(session, include_prompt=True)
    if binding is None:
        binding = {
            "control_id": None,
            "revision": None,
            "cursor": None,
            "session_revision": snap["session_revision"],
            "model_version": snap["model_version"],
            "cache_version": snap["cache_version"],
            "run_id": snap["run_id"],
            "branch": snap["branch"],
            "sequence": snap["sequence"],
        }
    eng = SearchEngine(
        session.m, session.tok, snap, raw_spec,
        binding=binding, scope=snap.get("scope"), preserve_sampler_mode=preserve_sampler_mode, job_id=job_id,
    )
    max_steps = int(eng.config["max_new_tokens"]) if step_limit is None else min(int(step_limit), int(eng.config["max_new_tokens"]))
    guard = 0
    while not eng.complete and eng.steps < max_steps and guard < MAX_DEPTH + 2:
        eng.step()
        guard += 1
    return eng, eng.public_state()


# --------------------------------------------------------------- job manager
class _SearchJob:
    def __init__(self, job_id: str, engine: SearchEngine, *, binding: dict[str, Any], scope: dict[str, Any], command_id: str | None = None):
        self.id = job_id
        self.engine = engine
        self.control_id = str(binding.get("control_id"))
        self.binding = copy.deepcopy(binding)
        self.scope = copy.deepcopy(scope)
        self.command_id = command_id
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.status = "running"
        self.error: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._commands: "OrderedDict[str, tuple[str, dict[str, Any]]]" = OrderedDict()

    def execute(self, command_id: str | None, fingerprint: str, fn) -> dict[str, Any]:
        """Run one mutating search command idempotently by command_id.

        Replaying the same command id (same request fingerprint) returns the
        stored snapshot marked replayed=true without touching the engine again.
        Reusing a command id for a different request is rejected explicitly.
        """
        with self._lock:
            cid = str(command_id) if command_id else None
            if cid and cid in self._commands:
                old_fp, stored = self._commands[cid]
                if old_fp != fingerprint:
                    raise _err(
                        "invalid_request", "command id was already used for a different search command",
                        status=409, reason="command_id_reused", command_id=cid,
                    )
                body = copy.deepcopy(stored)
                cmd = body.setdefault("command", {})
                cmd["id"] = cid
                cmd["replayed"] = True
                return body
            fn()
            self.updated_at = time.time()
            self.status = "completed" if self.engine.complete and self.engine._staged is None else "running"
            body = self.snapshot()
            body["command"] = {"id": cid, "replayed": False}
            if cid:
                self._commands[cid] = (fingerprint, copy.deepcopy(body))
                while len(self._commands) > 64:
                    self._commands.popitem(last=False)
            return body

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self.engine.public_state()
            st = "completed" if state.get("complete") else ("failed" if self.status == "failed" else "active")
            if self.status == "failed":
                st = "failed"
            elif self.status == "running" and state.get("complete"):
                st = "completed"
            body = {
                "schema": SEARCH_SCHEMA,
                "version": SEARCH_VERSION,
                "ok": self.status != "failed" or self.error is None,
                "job_id": self.id,
                "status": st,
                "control_id": self.control_id,
                "revision": self.binding.get("revision"),
                "cursor": self.binding.get("cursor"),
                "session_revision": self.binding.get("session_revision"),
                "model_version": self.binding.get("model_version"),
                "run_id": self.binding.get("run_id"),
                "branch": self.binding.get("branch"),
                "job": {
                    "id": self.id,
                    "state": st,
                    "command_id": self.command_id,
                    "created_at": self.created_at,
                    "updated_at": self.updated_at,
                    "steps": int(state.get("steps", 0)),
                    "complete": bool(state.get("complete")),
                    "stop_reason": state.get("stop_reason"),
                    "error": copy.deepcopy(self.error),
                    "stats": copy.deepcopy(state.get("stats")),
                    "pruning_totals": copy.deepcopy(state.get("pruning_totals")),
                },
                "result": state,
            }
            return body


class SearchJobManager:
    """Owns isolated stepped search jobs for one ControlManager/session."""

    def __init__(self, session: Any, model: Any, tok: Any, *, max_jobs: int = 24):
        self.s = session
        self.m = model
        self.tok = tok
        self.max_jobs = int(max_jobs)
        self._lock = threading.RLock()
        self._jobs: "dict[str, _SearchJob]" = {}
        self._start_log: dict[tuple[str, str], tuple[str, str]] = {}
        self._seq = 0

    def start_job(
        self,
        raw_spec: Mapping[str, Any],
        *,
        control_id: str,
        binding: dict[str, Any],
        scope: dict[str, Any],
        snapshot: Mapping[str, Any],
        command_id: str | None = None,
        job_id: str | None = None,
    ) -> _SearchJob:
        with self._lock:
            fp = _canon({"spec": raw_spec, "binding": {k: binding.get(k) for k in ("revision", "cursor", "session_revision", "model_version", "run_id", "branch")}})
            if command_id:
                key = (control_id, str(command_id))
                if key in self._start_log:
                    old_fp, old_job_id = self._start_log[key]
                    if old_fp != fp:
                        raise _err("invalid_request", "command id was already used with a different search request", reason="command_id_reused")
                    job = self._jobs.get(old_job_id)
                    if job is not None:
                        return job
            if len(self._jobs) >= self.max_jobs:
                for jid in list(self._jobs.keys()):
                    j = self._jobs[jid]
                    if j.status in ("completed", "failed"):
                        self._jobs.pop(jid, None)
                        if len(self._jobs) < self.max_jobs:
                            break
                # bound memory even if multiple searches are still active: evict oldest jobs
                while len(self._jobs) >= self.max_jobs:
                    old_jid = next(iter(self._jobs.keys()))
                    self._jobs.pop(old_jid, None)
            self._seq += 1
            jid = job_id or f"sj-{self._seq:04d}-{uuid.uuid4().hex[:8]}"
            engine = SearchEngine(
                self.m, self.tok, snapshot, raw_spec,
                binding=binding, scope=scope, preserve_sampler_mode=False, job_id=jid,
            )
            job = _SearchJob(jid, engine, binding=binding, scope=scope, command_id=command_id)
            self._jobs[jid] = job
            if command_id:
                self._start_log[(control_id, str(command_id))] = (fp, jid)
            return job

    def get(self, job_id: str) -> _SearchJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_control(self, control_id: str) -> None:
        with self._lock:
            for jid in list(self._jobs.keys()):
                j = self._jobs[jid]
                if j.control_id == control_id:
                    j.status = "cancelled"
                    self._jobs.pop(jid, None)


def search_public_binding(payload: Mapping[str, Any]) -> dict[str, Any]:
    b = dict(payload.get("binding") or {})
    return {
        "control_id": b.get("control_id"),
        "revision": b.get("revision"),
        "cursor": b.get("cursor"),
        "session_revision": b.get("session_revision", payload.get("isolation", {}).get("session_revision")),
        "model_version": b.get("model_version", payload.get("isolation", {}).get("model_version")),
    }
