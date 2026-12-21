"""Ticket 46 · Controllable CPU training jobs from scratch.

A local, interruptible training worker that connects the existing ticket
35-45 pipeline:

* built models (``model.W`` shadow copies with tied aliases preserved),
* local corpus rows and deterministic ``BatchStore`` sampler/generator state,
* ``lab.loss.compute_loss_bundle`` + a real PyTorch autograd backward pass,
* the real ticket-45 ``OptimizerManager`` / ``OptimizerSession`` update math
  (``sgd_update``, ``adamw_update``, ``clip_global_norm``,
  ``schedule_multiplier``) committed through its normal precommit/commit path.

Everything numerical is authoritative Python/PyTorch.  UI point summaries and
sample continuations are explicitly labelled as derived / sampled.  Pausing,
cancelling and manual stepping preserve exact serialized state (batch plan
cursor, sampler generators, optimizer shadow weights/moments, job counters)
and can be resumed without changing results relative to an uninterrupted run.
"""
from __future__ import annotations

import base64
import copy
import gc
import hashlib
import json
import math
import os
import threading
import time
import uuid
from typing import Any, Mapping, Sequence

import torch

from . import backward as BACKMOD
from . import batch as BATCHMOD
from . import corpus as CORPUSMOD
from . import loss as LOSSMOD
from . import optimizer as OPTMOD
from . import vocab as VOCABMOD

FIT_SCHEMA = "glassbox.v2.fit"
FIT_VERSION = 1
FIT_STATE_SCHEMA = "glassbox.v2.fit.state"
FIT_STATE_VERSION = 1

MAX_JOBS = int(os.environ.get("LAB_FIT_MAX_JOBS", "4"))
MAX_RAW_POINTS = int(os.environ.get("LAB_FIT_MAX_POINTS", "5000"))
MAX_BATCH_LOG = int(os.environ.get("LAB_FIT_MAX_BATCH_LOG", "2000"))
MAX_SAMPLES = int(os.environ.get("LAB_FIT_MAX_SAMPLES", "600"))
MAX_DETAIL_STEPS = int(os.environ.get("LAB_FIT_MAX_DETAIL_STEPS", "64"))
MAX_PINS = int(os.environ.get("LAB_FIT_MAX_PINS", "4"))
MAX_EDIT_LOG = int(os.environ.get("LAB_FIT_MAX_EDIT_LOG", "256"))
MAX_EVENTS = int(os.environ.get("LAB_FIT_MAX_EVENTS", "256"))
MAX_PROMPTS = 8
MAX_PROMPT_CHARS = 2000
MAX_NEW_TOKENS = 128
MAX_STEPS_PER_RUN = 10000
JOB_TTL_SECONDS = float(os.environ.get("LAB_FIT_TTL", "3600"))
NOISY_TOKEN_THRESHOLD = int(os.environ.get("LAB_FIT_NOISY_TOKENS", "32"))
DEFAULT_MEMORY_MB = int(os.environ.get("LAB_FIT_MEMORY_LIMIT_MB", "512"))

DEFAULT_TRAINING_CONFIG: dict[str, Any] = {
    "max_updates": 50,
    "max_batches": 2000,
    "max_tokens": None,
    "max_seconds": None,
    "target_loss": None,
    "target_metric": "auto",
    "early_stop_patience": None,
    "early_stop_min_delta": 0.0,
    "eval_every": 5,
    "eval_split": "validation",
    "eval_max_examples": 8,
    "smoothing": 0.0,
    "dropout_prob": None,
    "detailed_trace": False,
    "sample_prompts": ["Once upon a time,"],
    "sample_max_new_tokens": 8,
    "sample_temperature": 0.0,
    "sample_seed": 42,
    "sample_every": 5,
    "threads": None,
    "memory_limit_bytes": None,
    "seed": 42,
}
TOP_LEVEL_TRAINING_FIELDS = set(DEFAULT_TRAINING_CONFIG)

DEFAULT_BATCH_CONFIG: dict[str, Any] = {
    "sequence_length": 32,
    "microbatch_size": 2,
    "add_eos": True,
    "truncation": True,
    "sampler": "shuffle",
}

START_FIELDS = {
    "dataset_id", "expected_revision", "plan_id", "expected_plan_revision",
    "batch_config", "optimizer_config", "config", "training", "name",
    "sample_prompts", "auto_plan",
} | TOP_LEVEL_TRAINING_FIELDS

EDIT_TRAINING_FIELDS = {
    "target_loss", "target_metric", "early_stop_patience", "early_stop_min_delta",
    "eval_every", "eval_max_examples", "eval_split", "smoothing",
    "dropout_prob", "detailed_trace", "sample_prompts", "sample_max_new_tokens",
    "sample_temperature", "sample_seed", "sample_every", "threads",
    "memory_limit_bytes", "max_updates", "max_batches", "max_tokens", "max_seconds",
}

SOURCE_LABELS = {
    "authoritative": "loss, gradients, clipping, SGD/AdamW updates, schedules, validation loss and fixed-prompt generation are computed in Python/PyTorch",
    "true_execution": "each batch runs a fresh forward/backward autograd graph on shadow clones of the current live weights; each update calls the real ticket-45 OptimizerSession and commits through its normal precommit/commit path",
    "derived": "curves, norms, throughput, perplexity, summaries and noise flags are derived displays of computed raw points",
    "sampled": "fixed-prompt continuations are deterministic Python/PyTorch samples (greedy or seeded local generator); they are not evidence of generalization",
    "isolated_validation": "validation uses CorpusStore.evaluation_rows only; it never advances BatchStore sampler/generator state or training dropout seeds and consumes no global RNG",
    "paused_edits": "paused edits are recorded with before/after provenance; weights and optimizer step counters change only on the next committed update unless an explicit reset choice says otherwise",
    "state_for_checkpoint": "job exposes JSON-safe serializable state plus tensor snapshots for ticket 47 checkpointing",
}

RESET_CHOICES = {
    "moments": "clear optimizer moments only (weights, step counter, scheduler, curves and batch cursor preserved)",
    "optimizer_state": "replace the optimizer session with fresh state at step 0 (weights and curves preserved; clears moments and partial accumulated gradients while retaining optimizer config/group settings)",
    "curves": "clear raw training/validation points, samples, batch log and early-stopping patience (weights, optimizer state and batch cursor preserved)",
    "start": "restore the job's initial weight snapshot, fresh optimizer session at step 0, a fresh identical batch plan, cleared curves/pins and reset budget counters",
}


class FitError(Exception):
    """Structured training-job failure (never contains private raw text)."""

    def __init__(self, code: str, message: str, *, status: int = 400,
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None,
         **details: Any) -> FitError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return FitError(code, message, status=status, details=d)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def _positive_int(v: Any, field: str, *, maximum: int | None = None) -> int:
    if not _is_int(v) or int(v) < 1 or (maximum is not None and int(v) > maximum):
        rng = f"[1, {maximum}]" if maximum is not None else ">= 1"
        raise _err("invalid_request", f"{field} must be an integer in {rng}", reason="invalid_config",
                   field=field, value=v)
    return int(v)


def _safe_float(x: Any) -> float | None:
    if torch.is_tensor(x):
        try:
            x = float(x.detach().to("cpu", torch.float64).item())
        except Exception:
            return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def _tensor_norm(t: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(t.detach().to(torch.float64)).item())


def _now() -> float:
    return time.time()


def _new_job_id() -> str:
    return "fit-" + uuid.uuid4().hex[:12]


def _thread_context(threads: int | None):
    class _Ctx:
        def __enter__(self_inner):
            self_inner.prev = torch.get_num_threads()
            if threads is not None and int(threads) > 0 and int(threads) != int(self_inner.prev):
                try:
                    torch.set_num_threads(int(threads))
                except Exception:
                    pass
            return self_inner

        def __exit__(self_inner, exc_type, exc, tb):
            try:
                if torch.get_num_threads() != int(self_inner.prev):
                    torch.set_num_threads(int(self_inner.prev))
            except Exception:
                pass
            return False

    return _Ctx()


def _cpu_rng_state_hex() -> str:
    try:
        raw = torch.get_rng_state().to(torch.uint8).contiguous().numpy().tobytes()
        return raw.hex()
    except Exception:
        return ""


def _tensor_b64(t: torch.Tensor) -> dict[str, Any]:
    tc = t.detach().to("cpu").contiguous()
    try:
        raw = tc.numpy().tobytes()
    except Exception:
        raw = tc.to(torch.float32).contiguous().numpy().tobytes()
    return {
        "shape": [int(x) for x in tc.shape],
        "dtype": str(tc.dtype),
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def _clone_weight_map(model: Any) -> dict[str, torch.Tensor]:
    """Clone model.W preserving shared-storage aliases (tied weights stay tied)."""
    out: dict[str, torch.Tensor] = {}
    storage: dict[Any, torch.Tensor] = {}
    for name, t in (getattr(model, "W", {}) or {}).items():
        if not isinstance(t, torch.Tensor):
            continue
        key = BACKMOD._storage_key(t)
        clone = storage.get(key)
        if clone is None:
            clone = t.detach().clone()
            storage[key] = clone
        out[str(name)] = clone
    return out


def _shadow_from_weights(model: Any, weights: Mapping[str, torch.Tensor], *, requires_grad: bool = False) -> Any:
    shadow = copy.copy(model)
    shadow.cfg = copy.deepcopy(getattr(model, "cfg", {}) or {})
    shadow.knobs = copy.deepcopy(dict(getattr(model, "knobs", {}) or {}))
    shadow.modified = set(getattr(model, "modified", set()) or set())
    shadow.norm_eps_overrides = dict(getattr(model, "norm_eps_overrides", {}) or {})
    storage: dict[Any, torch.Tensor] = {}
    newW: dict[str, torch.Tensor] = {}
    for name, t in weights.items():
        if not isinstance(t, torch.Tensor):
            continue
        sk = BACKMOD._storage_key(t)
        sh = storage.get(sk)
        if sh is None:
            sh = t.detach().clone()
            if requires_grad and sh.is_floating_point():
                sh.requires_grad_(True)
            storage[sk] = sh
        newW[str(name)] = sh
    shadow.W = newW
    return shadow


def _weights_bytes(weights: Mapping[str, torch.Tensor]) -> int:
    seen: set[int] = set()
    total = 0
    for t in weights.values():
        if not isinstance(t, torch.Tensor) or id(t) in seen:
            continue
        seen.add(id(t))
        total += int(t.numel() * t.element_size())
    return total


def _validate_prompts(raw: Any) -> list[str]:
    if raw is None:
        return copy.deepcopy(DEFAULT_TRAINING_CONFIG["sample_prompts"])
    if not isinstance(raw, (list, tuple)):
        raise _err("invalid_request", "sample_prompts must be a list of strings", reason="invalid_config",
                   field="sample_prompts")
    if len(raw) > MAX_PROMPTS:
        raise _err("invalid_request", f"at most {MAX_PROMPTS} fixed sample prompts are allowed",
                   reason="invalid_config", field="sample_prompts", max_prompts=MAX_PROMPTS)
    out: list[str] = []
    for i, p in enumerate(raw):
        if not isinstance(p, str):
            raise _err("invalid_request", f"sample_prompts[{i}] must be a string", reason="invalid_config")
        if len(p) > MAX_PROMPT_CHARS:
            raise _err("invalid_request", f"sample_prompts[{i}] exceeds {MAX_PROMPT_CHARS} chars",
                       reason="invalid_config")
        out.append(p)
    return out


def _validate_training_config(raw: Any, *, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cur = copy.deepcopy(dict(DEFAULT_TRAINING_CONFIG))
    if base:
        cur.update(copy.deepcopy(dict(base)))
    if raw is None:
        patch: dict[str, Any] = {}
    elif not isinstance(raw, Mapping):
        raise _err("invalid_request", "training config must be an object", reason="invalid_config", field="training")
    else:
        unknown = sorted(str(k) for k in raw.keys() if str(k) not in TOP_LEVEL_TRAINING_FIELDS)
        if unknown:
            raise _err("invalid_request", f"unknown training config field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown, allowed=sorted(TOP_LEVEL_TRAINING_FIELDS))
        patch = dict(raw)
    cur.update(copy.deepcopy(patch))
    out = copy.deepcopy(cur)
    out["max_updates"] = _positive_int(out.get("max_updates"), "max_updates", maximum=100000)
    out["max_batches"] = _positive_int(out.get("max_batches"), "max_batches", maximum=1_000_000)
    for k in ("max_tokens",):
        v = out.get(k)
        if v is not None:
            out[k] = _positive_int(v, k, maximum=10_000_000_000)
    for k in ("max_seconds",):
        v = out.get(k)
        if v is not None:
            fv = _finite_float(v)
            if fv is None or fv <= 0:
                raise _err("invalid_request", f"{k} must be null or a finite positive number",
                           reason="invalid_config", field=k, value=v)
            out[k] = fv
    tl = out.get("target_loss")
    if tl is not None:
        f = _finite_float(tl)
        if f is None or f < 0:
            raise _err("invalid_request", "target_loss must be null or a finite non-negative number",
                       reason="invalid_config", field="target_loss", value=tl)
        out["target_loss"] = float(f)
    if out.get("target_metric") not in ("auto", "validation_loss", "train_loss"):
        raise _err("invalid_request", "target_metric must be auto, validation_loss or train_loss",
                   reason="invalid_config", field="target_metric", value=out.get("target_metric"))
    esp = out.get("early_stop_patience")
    if esp is not None:
        out["early_stop_patience"] = _positive_int(esp, "early_stop_patience", maximum=100000)
    esd = _finite_float(out.get("early_stop_min_delta"))
    if esd is None or esd < 0:
        raise _err("invalid_request", "early_stop_min_delta must be a finite non-negative number",
                   reason="invalid_config", field="early_stop_min_delta")
    out["early_stop_min_delta"] = float(esd)
    out["eval_every"] = _positive_int(out.get("eval_every"), "eval_every", maximum=100000)
    if out.get("eval_split") not in ("validation", "test", "all"):
        raise _err("invalid_request", "eval_split must be validation, test or all", reason="invalid_config",
                   field="eval_split")
    out["eval_max_examples"] = _positive_int(out.get("eval_max_examples"), "eval_max_examples", maximum=32)
    sm = _finite_float(out.get("smoothing"))
    if sm is None or sm < 0.0 or sm >= 1.0:
        raise _err("invalid_request", "smoothing must be a finite number in [0, 1)", reason="invalid_config",
                   field="smoothing")
    out["smoothing"] = float(sm)
    dp = out.get("dropout_prob")
    if dp is not None:
        fdp = _finite_float(dp)
        if fdp is None or fdp < 0.0 or fdp >= 1.0:
            raise _err("invalid_request", "dropout_prob must be null or a finite number in [0, 1)",
                       reason="invalid_config", field="dropout_prob")
        out["dropout_prob"] = float(fdp)
    if not isinstance(out.get("detailed_trace"), bool):
        raise _err("invalid_request", "detailed_trace must be a boolean", reason="invalid_config",
                   field="detailed_trace")
    out["sample_prompts"] = _validate_prompts(out.get("sample_prompts"))
    out["sample_max_new_tokens"] = _positive_int(out.get("sample_max_new_tokens"), "sample_max_new_tokens",
                                                 maximum=MAX_NEW_TOKENS)
    st = _finite_float(out.get("sample_temperature"))
    if st is None or st < 0.0 or st > 5.0:
        raise _err("invalid_request", "sample_temperature must be a finite number in [0, 5]",
                   reason="invalid_config", field="sample_temperature")
    out["sample_temperature"] = float(st)
    seed_sample = out.get("sample_seed")
    if not _is_int(seed_sample) or int(seed_sample) < 0 or int(seed_sample) > 2_147_483_647:
        raise _err("invalid_request", "sample_seed must be an integer in [0, 2147483647]", reason="invalid_config",
                   field="sample_seed")
    out["sample_seed"] = int(seed_sample)
    out["sample_every"] = _positive_int(out.get("sample_every"), "sample_every", maximum=100000)
    th = out.get("threads")
    if th is not None:
        out["threads"] = _positive_int(th, "threads", maximum=max(64, os.cpu_count() or 4))
    mem = out.get("memory_limit_bytes")
    if mem is not None:
        out["memory_limit_bytes"] = _positive_int(mem, "memory_limit_bytes", maximum=64 * 1024 * 1024 * 1024)
    seed = out.get("seed")
    if not _is_int(seed) or int(seed) < 0 or int(seed) > 4_294_967_295:
        raise _err("invalid_request", "seed must be an integer in [0, 4294967295]", reason="invalid_config",
                   field="seed")
    out["seed"] = int(seed)
    return out


def _opt_config_from_body(body: Mapping[str, Any]) -> dict[str, Any]:
    raw = body.get("optimizer_config")
    if raw is None and body.get("config") is not None:
        raw = body.get("config")
    if raw is None:
        raw = {}
    try:
        return OPTMOD.validate_config(raw)
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None


class _FreshGradTrace:
    """Minimal completed-gradient handoff object accepted by OptimizerSession."""

    def __init__(self, *, trace_id: str, binding: Mapping[str, Any], denominator: float,
                 param_grads: Mapping[str, torch.Tensor], present_names: Sequence[str]):
        self.trace_id = trace_id
        self.status = "completed"
        self.binding = copy.deepcopy(dict(binding))
        self.loss_out = {"reduction": {"denominator": float(denominator)}}
        self.param_grads = {str(k): v.detach().clone() for k, v in param_grads.items()}
        self.param_branches = {str(n): [{"kind": "fresh_training_gradient"}] for n in present_names}
        self.frozen_groups: set[str] = set()
        self.edit_stack: list[dict[str, Any]] = []


class FitJob:
    def __init__(self, *, job_id: str, body_named: str | None, model: Any, tok: Any,
                 live_session: Any, model_revision: int, model_id: str | None,
                 model_info: Mapping[str, Any], corpus_store: Any, vocab_store: Any,
                 batch_store: Any, optimizer_manager: Any, runtime: Any,
                 model_lock: Any, plan_id: str, plan_revision: int,
                 plan_config: Mapping[str, Any], plan_binding: Mapping[str, Any],
                 binding_fingerprint: str, dataset_id: str, dataset_revision: int,
                 optimizer_config: Mapping[str, Any], training_config: Mapping[str, Any],
                 initial_weights: Mapping[str, torch.Tensor], initial_untrained: bool):
        self.job_id = str(job_id)
        self.name = body_named
        self.model = model
        self.tok = tok
        self.live_session = live_session
        self.runtime = runtime
        self.model_revision = int(model_revision)
        self.model_id = model_id
        self.model_info = dict(model_info or {})
        self.corpus_store = corpus_store
        self.vocab_store = vocab_store
        self.batch_store = batch_store
        self.opt_manager = optimizer_manager
        self.model_lock = model_lock if model_lock is not None else threading.RLock()

        self.plan_id = str(plan_id)
        self.plan_revision = int(plan_revision)
        self.initial_plan_config = copy.deepcopy(dict(plan_config))
        self.plan_binding = copy.deepcopy(dict(plan_binding))
        self.binding_fingerprint = str(binding_fingerprint)
        self.dataset_id = str(dataset_id)
        self.dataset_revision = int(dataset_revision)
        self.training_config = _validate_training_config(training_config)
        self.optimizer_config = copy.deepcopy(dict(optimizer_config))
        self.initial_untrained = bool(initial_untrained)

        self.model_version = int(getattr(model, "version", 0) or 0)
        self.live_fingerprint = BACKMOD._live_weights_fingerprint(model)
        tok_fp = None
        try:
            tok_fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        except Exception:
            tok_fp = None
        self.tokenizer_fingerprint = tok_fp
        self.active = {
            "tok": tok, "model_id": model_id, "model_revision": int(model_revision),
            "model_vocab_size": int(getattr(model, "V", 0) or 0),
            "model_info": dict(model_info or {}),
        }

        # Explicit model-memory accounting.
        self.weights_bytes = _weights_bytes(model.W)
        self.initial_weights = _clone_weight_map(model)
        self.initial_snapshot_bytes = _weights_bytes(self.initial_weights)
        self.memory_limit_bytes = self._resolve_memory_limit()

        self.status = "paused"
        self.stop_reason: str | None = None
        self.last_run_reason: str | None = None
        self.error: dict[str, Any] | None = None
        self.created_at = _now()
        self.updated_at = self.created_at
        self.started_at = self.created_at
        self.paused_at: float | None = None
        self.completed_at: float | None = None
        self.cancelled_at: float | None = None
        self.failed_at: float | None = None
        self.resources_released = False
        self.revision = 1

        self._state_lock = threading.RLock()
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._cancel_reason: str | None = None
        self._thread: threading.Thread | None = None
        self._goal_updates: int | None = None
        self._busy_op: str | None = None

        # Optimizer session is a real ticket-45 session.
        binding_extra = {
            "job_id": self.job_id,
            "plan_id": self.plan_id,
            "plan_revision": self.plan_revision,
            "binding_fingerprint": self.binding_fingerprint,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "objective": "causal",
        }
        self.opt_session = self.opt_manager.create_training_session(
            model=model, tok=tok, config=self.optimizer_config,
            model_revision=self.model_revision, model_id=self.model_id,
            binding_extra=binding_extra,
        )
        self.opt_session_id = self.opt_session.session_id

        # Progress / curves / raw logs.
        self.updates_completed = 0
        self.scheduler_step = 0
        self.batches_used = 0
        self.tokens_used = 0
        self.seconds_used = 0.0
        self.batch_seq = 0
        self.raw_points: list[dict[str, Any]] = []
        self.batch_log: list[dict[str, Any]] = []
        self.detailed_steps: list[dict[str, Any]] = []
        self.validation_points: list[dict[str, Any]] = []
        self.validation_status: dict[str, Any] = {"available": None, "reason": None}
        self.samples: list[dict[str, Any]] = []
        self._accum_stats: list[dict[str, Any]] = []
        self.best_loss: float | None = None
        self.best_step: int | None = None
        self.best_metric: str | None = None
        self.bad_validations = 0
        self.pins: list[dict[str, Any]] = []
        self.pin_counter = 0
        self.edit_log: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.nonfinite_events: list[dict[str, Any]] = []
        self._record_event("created", {
            "plan_id": self.plan_id, "plan_revision": self.plan_revision,
            "dataset_id": self.dataset_id, "dataset_revision": self.dataset_revision,
            "optimizer": self.optimizer_config.get("optimizer"), "max_updates": self.training_config["max_updates"],
        })

    # ------------------------------------------------------------- basic helpers
    def _resolve_memory_limit(self) -> int:
        raw = self.training_config.get("memory_limit_bytes")
        if raw is not None:
            return int(raw)
        default_bytes = int(DEFAULT_MEMORY_MB) * 1024 * 1024
        return int(max(default_bytes, self.weights_bytes * 4 + 64 * 1024 * 1024))

    def _record_event(self, kind: str, detail: Mapping[str, Any] | None = None) -> None:
        rec = {"at": _now(), "revision": int(self.revision), "kind": str(kind),
               "step": int(getattr(self, "updates_completed", 0)),
               "detail": copy.deepcopy(dict(detail or {}))}
        self.events.append(rec)
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def _touch(self) -> None:
        self.updated_at = _now()

    def _bump_revision(self) -> int:
        self.revision += 1
        self._touch()
        return self.revision

    def _log_edit(self, kind: str, before: Any, after: Any, **extra: Any) -> None:
        rec = {
            "at": _now(), "step": int(self.updates_completed),
            "optimizer_step": int(self.scheduler_step),
            "revision_before": int(self.revision),
            "kind": str(kind), "before": copy.deepcopy(before), "after": copy.deepcopy(after),
            "source": "paused_edit", **copy.deepcopy(extra),
        }
        self.edit_log.append(rec)
        if len(self.edit_log) > MAX_EDIT_LOG:
            self.edit_log = self.edit_log[-MAX_EDIT_LOG:]

    def _named(self) -> str:
        return self.name or self.job_id

    # ------------------------------------------------------------- binding checks
    def _binding_problem(self) -> str | None:
        if self.cancel_event_is_set():
            return "job_cancelled"
        m = self.model
        if m is None or self.tok is None:
            return "model_unloaded"
        rt = self.runtime
        if rt is not None:
            if getattr(rt, "model_state", "loaded") != "loaded" or getattr(rt, "model", None) is not m:
                return "model_unloaded"
            if int(getattr(rt, "model_revision", self.model_revision)) != self.model_revision:
                return "model_revision_changed"
        if int(getattr(m, "version", 0) or 0) != int(self.model_version):
            return "model_weights_changed"
        try:
            fp = BACKMOD._live_weights_fingerprint(m)
        except Exception:
            fp = None
        if fp != self.live_fingerprint:
            return "model_weights_changed"
        try:
            tfp = BATCHMOD._active_tokenizer_fingerprint(self.tok)[0]
        except Exception:
            tfp = None
        if self.tokenizer_fingerprint is not None and str(tfp) != str(self.tokenizer_fingerprint):
            return "tokenizer_changed"
        if not BACKMOD._supports_backward(m)[0]:
            return "unsupported_model"
        return None

    def cancel_event_is_set(self) -> bool:
        return bool(self._cancel_event.is_set())

    def _assert_not_stale(self) -> None:
        problem = self._binding_problem()
        if problem is not None:
            if problem == "job_cancelled":
                raise _err("cancelled", "training job was cancelled or released", status=409,
                           reason="job_cancelled", job_id=self.job_id)
            self._fail_locked("stale", f"training job is stale: {problem}; its job tensors were released",
                              status=409, reason=problem, release=True)
            raise _err("stale", f"training job is stale: {problem}", status=409, reason=problem,
                       job_id=self.job_id)

    # ------------------------------------------------------------- memory/thread
    def _memory_public(self) -> dict[str, Any]:
        sess = self.opt_session
        try:
            opt_bytes = int(sess._state_bytes()) if sess is not None else 0
        except Exception:
            opt_bytes = 0
        meta_bytes = 0
        grad_bytes = 0
        try:
            if sess is not None:
                grad_bytes = int(sum(int(g.get("bytes", 0)) for g in sess.by_canonical.values()))
                meta_bytes = grad_bytes
        except Exception:
            pass
        pins_bytes = int(sum(int(p.get("weights_bytes", 0)) for p in self.pins))
        initial_bytes = int(self.initial_snapshot_bytes if self.initial_weights is not None else 0)
        working_estimate = int(self.weights_bytes + opt_bytes + initial_bytes + pins_bytes + grad_bytes * 2)
        limit = int(self.memory_limit_bytes)
        return {
            "memory_limit_bytes": limit,
            "weights_bytes": int(self.weights_bytes),
            "optimizer_state_bytes": int(opt_bytes),
            "gradient_buffer_bytes": int(grad_bytes),
            "initial_snapshot_bytes": int(initial_bytes),
            "pinned_snapshots_bytes": int(pins_bytes),
            "estimated_working_bytes": int(working_estimate),
            "fits_limit": bool(working_estimate <= limit),
            "note": "estimated_working_bytes = live weights + optimizer state/accum + initial snapshot + pin snapshots + two gradient/shadow working buffers; enforced before each batch/update/pin",
        }

    def _check_memory(self, *, extra_bytes: int = 0) -> None:
        mem = self._memory_public()
        total = int(mem["estimated_working_bytes"]) + int(extra_bytes)
        if total > int(mem["memory_limit_bytes"]):
            raise _err("memory_limit",
                       f"job would need about {total} bytes, above the configured {mem['memory_limit_bytes']} byte limit",
                       status=409, reason="memory_limit", estimate_bytes=total,
                       limit_bytes=int(mem["memory_limit_bytes"]), memory=mem,
                       hint="raise memory_limit_bytes (edit while paused) or start a smaller model/job")

    def _threads_public(self) -> dict[str, Any]:
        requested = self.training_config.get("threads")
        return {
            "requested_threads": requested,
            "effective_threads": int(requested) if requested is not None else int(torch.get_num_threads()),
            "torch_threads_now": int(torch.get_num_threads()),
            "note": "job units temporarily set torch intra-op threads while holding the workspace model lock and restore the previous value afterwards",
        }

    # --------------------------------------------------------- budget / stopping
    def _budget_stop_reason(self) -> str | None:
        cfg = self.training_config
        if self.updates_completed >= int(cfg["max_updates"]):
            return "max_updates"
        if self.batches_used >= int(cfg["max_batches"]):
            return "max_batches"
        if cfg.get("max_tokens") is not None and self.tokens_used >= int(cfg["max_tokens"]):
            return "max_tokens"
        if cfg.get("max_seconds") is not None and self.seconds_used >= float(cfg["max_seconds"]):
            return "max_seconds"
        return None

    def _budget_public(self) -> dict[str, Any]:
        cfg = self.training_config
        remaining_updates = max(0, int(cfg["max_updates"]) - int(self.updates_completed))
        remaining_batches = max(0, int(cfg["max_batches"]) - int(self.batches_used))
        return {
            "max_updates": int(cfg["max_updates"]),
            "max_batches": int(cfg["max_batches"]),
            "max_tokens": cfg.get("max_tokens"),
            "max_seconds": cfg.get("max_seconds"),
            "updates_used": int(self.updates_completed),
            "batches_used": int(self.batches_used),
            "tokens_used": int(self.tokens_used),
            "seconds_used": float(self.seconds_used),
            "remaining_updates": remaining_updates,
            "remaining_batches": remaining_batches,
            "finite": True,
            "exhausted_reason": self._budget_stop_reason(),
        }

    def _mark_fit_provenance(self, *, restored_start: bool = False) -> None:
        updates = 0 if restored_start else max(int(self.updates_completed), 1)
        prov = {
            "source": "local_fit",
            "job_id": self.job_id,
            "updates": int(updates),
            "optimizer_steps": int(self.scheduler_step),
            "last_update_at": _now(),
            "dataset_id": self.dataset_id,
            "plan_id": self.plan_id,
            "note": (
                "locally trained from scratch on a small local corpus; this is not a pretrained general model"
                if updates > 0 else "reset to the job start weights; no local training updates are active"
            ),
        }
        try:
            setattr(self.model, "fit_provenance", copy.deepcopy(prov))
        except Exception:
            pass
        rt = self.runtime
        if rt is not None:
            try:
                if isinstance(getattr(rt, "model_info", None), dict):
                    rt.model_info["local_training"] = copy.deepcopy(prov)
                    if updates > 0:
                        rt.model_info["untrained"] = False
                        rt.model_info["training_status"] = "locally_trained"
                    elif self.initial_untrained:
                        rt.model_info["untrained"] = True
                        rt.model_info["training_status"] = "untrained"
                    else:
                        rt.model_info["training_status"] = "pretrained_or_unknown"
            except Exception:
                pass

    # ------------------------------------------------------------- evaluation
    def _eval_engine(self, model_obj: Any) -> LOSSMOD.LossEngine:
        return LOSSMOD.LossEngine(
            model=model_obj, tok=self.tok, model_revision=self.model_revision,
            model_id=self.model_id, model_info=self.model_info,
            corpus_store=self.corpus_store, vocab_store=self.vocab_store,
            batch_store=self.batch_store, state_revision=0,
        )

    def _run_validation(self, model_obj: Any) -> dict[str, Any] | None:
        """Isolated held-out evaluation; returns None when the split is empty/unavailable."""
        try:
            eng = self._eval_engine(model_obj)
            out = eng.evaluate({
                "dataset_id": self.dataset_id,
                "expected_revision": self.dataset_revision,
                "plan_id": self.plan_id,
                "split": self.training_config.get("eval_split", "validation"),
                "max_examples": int(self.training_config.get("eval_max_examples", 8)),
                "mode": "eval",
                "objective": "auto",
                "smoothing": float(self.training_config.get("smoothing", 0.0)),
            })
        except LOSSMOD.LossError as exc:
            if exc.code == "empty_evaluation_split" or str((exc.details or {}).get("reason")) in (
                "empty_evaluation_split", "empty_split", "split_missing",
            ):
                return {"available": False, "reason": exc.code}
            raise
        except CORPUSMOD.CorpusError as exc:
            if exc.code in ("conflict", "stale") and str((exc.details or {}).get("reason")) in (
                "empty_validation_rows", "empty_split", "split_missing",
            ):
                return {"available": False, "reason": exc.code}
            raise
        red = out.get("reduction") or {}
        total = _safe_float(red.get("total_loss"))
        if total is None:
            return {"available": False, "reason": "nonfinite_or_undefined_loss",
                    "finite": red.get("finite")}
        ev = out.get("evaluation") or {}
        active = int(red.get("active_count") or 0)
        examples = int(ev.get("examples") or 0)
        rows_read = int(ev.get("rows_read") or 0)
        noisy = bool(active < NOISY_TOKEN_THRESHOLD or examples < 2)
        noise_reasons: list[str] = []
        if active < NOISY_TOKEN_THRESHOLD:
            noise_reasons.append(f"only {active} supervised token(s) evaluated (< {NOISY_TOKEN_THRESHOLD})")
        if examples < 2:
            noise_reasons.append(f"only {examples} evaluation window(s)")
        return {
            "available": True,
            "loss": total,
            "main_loss": _safe_float(red.get("main_loss")),
            "perplexity": _safe_float(red.get("perplexity")),
            "active_tokens": active,
            "denominator": _safe_float(red.get("denominator")),
            "examples": examples,
            "rows_read": rows_read,
            "split": ev.get("split"),
            "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
            "limited_subset": bool(rows_read > 0 and examples >= int(self.training_config.get("eval_max_examples", 8))),
            "noisy": noisy,
            "noise_reasons": noise_reasons,
            "finite": copy.deepcopy(red.get("finite")),
        }

    def _evaluate_and_record(self, model_obj: Any, *, step: int, pin_id: str | None = None,
                            record_curve: bool = True) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        res = self._run_validation(model_obj)
        seconds = time.perf_counter() - t0
        if res is None:
            return None
        if not res.get("available"):
            self.validation_status = {"available": False, "reason": res.get("reason")}
            return None
        point = {
            "kind": "validation",
            "split": res.get("split") or self.training_config.get("eval_split"),
            "step": int(step),
            "optimizer_step": int(self.scheduler_step),
            "loss": float(res["loss"]),
            "main_loss": res.get("main_loss"),
            "perplexity": res.get("perplexity"),
            "active_tokens": int(res.get("active_tokens") or 0),
            "examples": int(res.get("examples") or 0),
            "rows_read": int(res.get("rows_read") or 0),
            "limited_subset": bool(res.get("limited_subset")),
            "noisy": bool(res.get("noisy")),
            "noise_reasons": list(res.get("noise_reasons") or []),
            "seconds": round(float(seconds), 6),
            "model_version": int(getattr(model_obj, "version", self.model_version) or 0) if model_obj is self.model else int(self.model_version),
            "model_revision": int(self.model_revision),
            "plan_revision": int(self.plan_revision),
            "evaluation_rows_fingerprint": res.get("evaluation_rows_fingerprint"),
            "source": "heldout_validation_isolated",
            "label": "authoritative held-out evaluation (isolated; no training RNG/sampler/cursor mutation)",
        }
        if pin_id is not None:
            point["pin_id"] = str(pin_id)
        self.validation_status = {"available": True, "reason": None}
        if record_curve:
            self.validation_points.append(point)
            if len(self.validation_points) > MAX_RAW_POINTS:
                self.validation_points = self.validation_points[-MAX_RAW_POINTS:]
        return point

    # ------------------------------------------------------------- samples
    def _generate_continuation(self, model_obj: Any, prompt: str, *, step: int, prompt_index: int) -> dict[str, Any]:
        cfg = self.training_config
        max_new = int(cfg.get("sample_max_new_tokens", 8))
        temperature = float(cfg.get("sample_temperature", 0.0))
        seed = int((int(cfg.get("sample_seed", 42)) + int(step) * 131 + int(prompt_index) * 17) % 2_147_483_647)
        try:
            prompt_ids = [int(x) for x in self.tok.encode(prompt)]
        except Exception as exc:
            raise _err("sample_encoding_error", f"fixed prompt could not be encoded: {type(exc).__name__}",
                       status=409, reason="sample_encoding_error") from None
        if not prompt_ids:
            prompt_ids = [0]
        vocab = int(getattr(model_obj, "V", 0) or 0)
        for tid in prompt_ids:
            if tid < 0 or tid >= vocab:
                raise _err("model_tokenizer_mismatch",
                           f"fixed prompt token id {tid} is outside model vocabulary [0, {vocab})",
                           status=409, reason="token_out_of_vocab")
        limit = getattr(model_obj, "effective_position_limit", None) or getattr(model_obj, "position_context_limit", None)
        hard_limit = int(limit) if isinstance(limit, int) and not isinstance(limit, bool) and limit > 1 else 0
        if hard_limit and len(prompt_ids) >= hard_limit:
            prompt_ids = prompt_ids[-(hard_limit - 1):]
        cont_ids: list[int] = []
        stop_reason = "length"
        gen = torch.Generator().manual_seed(seed)
        eos = getattr(self.tok, "eos_id", None)
        with torch.no_grad():
            for _ in range(max_new):
                ids = prompt_ids + cont_ids
                if hard_limit:
                    budget_left = hard_limit - len(ids)
                    if budget_left <= 0:
                        stop_reason = "context_limit"
                        break
                ids_t = torch.tensor([ids], dtype=torch.long)
                pos_t = torch.arange(len(ids), dtype=torch.float32)
                out = model_obj.forward(ids_t, pos_t, logits="all")
                logits = out.logits[0, -1] if out.logits is not None else None
                if logits is None or not bool(torch.isfinite(logits).all().item()):
                    raise _err("nonfinite_sampling",
                               "fixed-prompt continuation produced non-finite logits; job stopped to protect training state",
                               status=409, reason="nonfinite_sampling", step=int(step), prompt_index=int(prompt_index))
                lv = logits.detach().to(torch.float32)
                if temperature <= 0.0:
                    tid = int(torch.argmax(lv).item())
                    method = "greedy"
                else:
                    probs = torch.softmax(lv / float(temperature), dim=-1)
                    if not bool(torch.isfinite(probs).all().item()):
                        raise _err("nonfinite_sampling", "fixed-prompt sampling probabilities are non-finite",
                                   status=409, reason="nonfinite_sampling")
                    tid = int(torch.multinomial(probs.cpu(), 1, generator=gen).item())
                    method = "temperature_sample"
                cont_ids.append(tid)
                if eos is not None and int(tid) == int(eos):
                    stop_reason = "eos"
                    break
            else:
                stop_reason = "max_new_tokens"
        try:
            cont_text = self.tok.decode(cont_ids)
        except Exception:
            cont_text = ""
        return {
            "kind": "sample_continuation",
            "step": int(step),
            "prompt_index": int(prompt_index),
            "prompt": prompt,
            "prompt_token_ids": prompt_ids,
            "continuation_token_ids": cont_ids,
            "continuation_text": cont_text,
            "seed": int(seed),
            "temperature": float(temperature),
            "greedy": bool(temperature <= 0.0),
            "method": "greedy" if temperature <= 0.0 else "temperature_sample",
            "max_new_tokens": int(max_new),
            "stop_reason": stop_reason,
            "sampled": True,
            "model_version": int(self.model_version),
            "model_revision": int(self.model_revision),
            "source": "python_pytorch_model_forward",
            "label": "sampled continuation from a fixed prompt (local deterministic generator; not evidence of generalization)",
        }

    def _sample_and_record(self, model_obj: Any, *, step: int, record_curve: bool = True,
                          pin_id: str | None = None) -> list[dict[str, Any]]:
        prompts = list(self.training_config.get("sample_prompts") or [])
        out: list[dict[str, Any]] = []
        for i, prompt in enumerate(prompts):
            rec = self._generate_continuation(model_obj, prompt, step=step, prompt_index=i)
            if pin_id is not None:
                rec["pin_id"] = str(pin_id)
            out.append(rec)
            if record_curve:
                self.samples.append(copy.deepcopy(rec))
        if record_curve and len(self.samples) > MAX_SAMPLES:
            self.samples = self.samples[-MAX_SAMPLES:]
        return out

    # ------------------------------------------------------------- config edit validators
    def _validate_edit_training(self, patch: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        unknown = sorted(str(k) for k in patch.keys() if str(k) not in EDIT_TRAINING_FIELDS)
        if unknown:
            raise _err("invalid_request", f"unknown training edit field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown, allowed=sorted(EDIT_TRAINING_FIELDS))
        merged = copy.deepcopy(self.training_config)
        merged.update(copy.deepcopy(dict(patch)))
        # validate a complete candidate but preserve current memory/thread resolution separately
        candidate = _validate_training_config(merged)
        # Budget edits cannot move below already-used progress on the current run.
        if int(candidate["max_updates"]) < int(self.updates_completed):
            raise _err("invalid_request", "max_updates cannot be lowered below completed updates",
                       reason="invalid_config", field="max_updates",
                       completed_updates=int(self.updates_completed))
        if int(candidate["max_batches"]) < int(self.batches_used):
            raise _err("invalid_request", "max_batches cannot be lowered below consumed batches",
                       reason="invalid_config", field="max_batches", batches_used=int(self.batches_used))
        if candidate.get("max_tokens") is not None and int(candidate["max_tokens"]) < int(self.tokens_used):
            raise _err("invalid_request", "max_tokens cannot be lowered below consumed tokens",
                       reason="invalid_config", field="max_tokens", tokens_used=int(self.tokens_used))
        if candidate.get("max_seconds") is not None and float(candidate["max_seconds"]) < float(self.seconds_used):
            raise _err("invalid_request", "max_seconds cannot be lowered below elapsed training seconds",
                       reason="invalid_config", field="max_seconds", seconds_used=float(self.seconds_used))
        return candidate, merged

    # ------------------------------------------------------------- batch/update cores
    def _check_finite_gradient_values(self, grads: Mapping[str, torch.Tensor]) -> None:
        for can, g in grads.items():
            if not bool(torch.isfinite(g).all().item()):
                rec = {"at": _now(), "step": int(self.updates_completed), "kind": "nonfinite_gradient",
                       "param": str(can)}
                self.nonfinite_events.append(rec)
                raise _err("nonfinite_gradient",
                           f"fresh gradient for parameter {can!r} contained non-finite values; no update was applied",
                           status=409, reason="nonfinite_gradient", param=str(can),
                           step=int(self.updates_completed), live_weights_unchanged=True)

    def _do_batch_core(self) -> dict[str, Any]:
        """One batch: advance BatchStore, fresh forward/backward, hand off gradients."""
        self._assert_not_stale()
        self._check_memory()
        t0 = time.perf_counter()
        before_tokens = int(self.tokens_used)
        before_batches = int(self.batches_used)
        with self._state_lock:
            plan_id = self.plan_id
            plan_rev = int(self.plan_revision)
            seq = int(self.batch_seq) + 1
            detailed = bool(self.training_config.get("detailed_trace"))
            dropout_prob = self.training_config.get("dropout_prob")
            smoothing = float(self.training_config.get("smoothing", 0.0))
            seed_base = int(self.training_config.get("seed", 42))
        try:
            res = self.batch_store.step_plan(
                plan_id, {"expected_revision": plan_rev},
                self.corpus_store, self.vocab_store, self.active,
            )
        except BATCHMOD.BatchError as exc:
            reason = str((exc.details or {}).get("reason") or exc.code)
            self._fail_locked("stale" if reason in (
                "plan_stale", "plan_revision_changed", "dataset_revision_changed",
                "dataset_fingerprint_changed", "train_rows_fingerprint_changed", "tokenizer_fingerprint_changed",
            ) else "batch_error", exc.message, status=exc.status, reason=reason,
                details=copy.deepcopy(exc.details), release=True)
            if reason in ("plan_stale", "plan_revision_changed", "dataset_revision_changed",
                          "dataset_fingerprint_changed", "train_rows_fingerprint_changed",
                          "tokenizer_fingerprint_changed"):
                raise _err("stale", f"batch plan is stale: {reason}", status=409, reason=reason,
                           job_id=self.job_id) from None
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        batch = res["batch"]
        new_plan_rev = int((res.get("plan") or {}).get("revision", plan_rev + 1))
        model_obj = self.model
        # Fresh shadow model + freshly differentiated gradients for this batch.
        shadow, group_info = BACKMOD._make_shadow_model(model_obj)
        dropout_seed = int((seed_base * 1315423911 + seq * 2654435761) & ((1 << 63) - 1))
        try:
            loss_out = LOSSMOD.compute_loss_bundle(
                shadow, self.tok, batch, objective="auto", mode="train",
                smoothing=smoothing, dropout_prob=dropout_prob, dropout_seed=dropout_seed,
                model_revision=self.model_revision, model_id=self.model_id, model_info=self.model_info,
                corpus_store=self.corpus_store, vocab_store=self.vocab_store,
                batch_store=self.batch_store, plan_id=plan_id, plan_revision=new_plan_rev,
                binding_fingerprint=self.binding_fingerprint,
            )
        except LOSSMOD.LossError as exc:
            del shadow
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=copy.deepcopy(exc.details), release=True)
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        red = loss_out.get("reduction") or {}
        raw = loss_out.get("_raw") or {}
        denom = _safe_float(red.get("denominator"))
        total_loss_v = _safe_float(red.get("total_loss"))
        main_loss_v = _safe_float(red.get("main_loss"))
        finite_block = red.get("finite") or {}
        empty = bool((loss_out.get("empty_batch") or {}).get("is_empty"))
        loss_t = raw.get("total_loss_tensor")
        if empty or denom is None or denom <= 0.0 or not isinstance(loss_t, torch.Tensor):
            del shadow, loss_out
            gc.collect()
            self._fail_locked("empty_batch",
                              "no included target token with positive weight contributes to the loss; training cannot update",
                              status=409, reason="empty_batch", release=True)
            raise _err("empty_batch", "no included target token contributes to the loss", status=409,
                       reason="empty_batch", job_id=self.job_id)
        if total_loss_v is None or not bool(torch.isfinite(loss_t).all().item()) or not finite_block.get("total_loss_finite", True):
            rec = {"at": _now(), "step": int(self.updates_completed), "batch_seq": seq,
                   "kind": "nonfinite_loss", "loss": red.get("total_loss"), "finite": copy.deepcopy(finite_block)}
            self.nonfinite_events.append(rec)
            del shadow, loss_out, loss_t
            gc.collect()
            self._fail_locked("nonfinite_loss",
                              "training loss is non-finite; job stopped atomically and live weights remain at the last committed update",
                              status=409, reason="nonfinite_loss", finite=finite_block,
                              step=int(self.updates_completed), live_weights_unchanged=True, release=True)
            raise _err("nonfinite_loss", "training loss is non-finite", status=409,
                       reason="nonfinite_loss", job_id=self.job_id)
        groups = list(group_info["groups"])
        leaves = [g["tensor"] for g in groups]
        try:
            grads_tuple = torch.autograd.grad(
                loss_t, leaves, allow_unused=True, create_graph=False, retain_graph=False,
            )
        except Exception as exc:
            del shadow, loss_out, loss_t
            gc.collect()
            self._fail_locked("backward_failed", f"real autograd backward failed: {type(exc).__name__}: {exc}",
                              status=500, reason="backward_failed", release=True)
            raise _err("backward_failed", "real autograd backward failed", status=500,
                       reason="backward_failed") from None
        param_grads: dict[str, torch.Tensor] = {}
        present_names: list[str] = []
        for g, grad in zip(groups, grads_tuple):
            if grad is None:
                continue
            can = str(g["canonical"])
            gg = grad.detach().to("cpu", torch.float32).clone()
            if list(gg.shape) != list(g["shape"]):
                del shadow, loss_out, loss_t
                gc.collect()
                self._fail_locked("shape_mismatch",
                                  f"autograd gradient shape for {can!r} does not match parameter shape",
                                  status=500, reason="shape_mismatch", param=can, release=True)
                raise _err("shape_mismatch", "autograd gradient shape mismatch", status=500,
                           reason="shape_mismatch", param=can)
            param_grads[can] = gg
            present_names.append(can)
        try:
            self._check_finite_gradient_values(param_grads)
        except FitError as exc:
            del shadow, loss_out, loss_t, grads_tuple, param_grads
            gc.collect()
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=exc.details, release=True)
            raise
        grad_global_norm = math.sqrt(sum(_tensor_norm(g) ** 2 for g in param_grads.values()))
        if not math.isfinite(grad_global_norm):
            del shadow, loss_out, loss_t, grads_tuple, param_grads
            gc.collect()
            self._fail_locked("nonfinite_gradient", "global fresh-gradient norm is non-finite",
                              status=409, reason="nonfinite_gradient", release=True)
            raise _err("nonfinite_gradient", "global fresh-gradient norm is non-finite",
                       status=409, reason="nonfinite_gradient", job_id=self.job_id)

        detail_obj: dict[str, Any] | None = None
        if detailed:
            per_group: dict[str, float] = {}
            for g in groups:
                can = str(g["canonical"])
                if can in param_grads:
                    per_group[str(g.get("kind") or "other")] = per_group.get(str(g.get("kind") or "other"), 0.0) + _tensor_norm(param_grads[can]) ** 2
            per_group = {k: math.sqrt(v) for k, v in sorted(per_group.items())}
            top_params = sorted(
                ({ "param": c, "grad_l2": _tensor_norm(g), "numel": int(g.numel()), "shape": [int(x) for x in g.shape] }
                 for c, g in param_grads.items()),
                key=lambda r: r["grad_l2"], reverse=True,
            )[:12]
            detail_obj = {
                "step": int(self.updates_completed),
                "batch_seq": int(seq),
                "plan_revision_after": int(new_plan_rev),
                "batch_index": batch.get("batch_index"),
                "dropout_seed": int(dropout_seed),
                "reduction": copy.deepcopy(red),
                "finite": copy.deepcopy(finite_block),
                "warnings": copy.deepcopy((loss_out.get("finite_warnings") or [])[:12]),
                "gradient_norm": float(grad_global_norm),
                "gradient_norm_by_kind": per_group,
                "top_gradient_params": top_params,
                "selected_token": copy.deepcopy(loss_out.get("selected")),
                "batch": copy.deepcopy(loss_out.get("batch")),
                "objective": copy.deepcopy(loss_out.get("objective")),
                "edits_applied": copy.deepcopy((loss_out.get("edits") or {}).get("applied")),
                "label": "opt-in detailed per-step trace (derived summary of the real loss/backward tensors)",
            }
        trace_obj = _FreshGradTrace(
            trace_id=f"fitgrad-{self.job_id}-{seq}",
            binding={
                "model_revision": int(self.model_revision),
                "tokenizer_fingerprint": self.tokenizer_fingerprint,
                "plan_id": plan_id,
                "plan_revision": int(new_plan_rev),
                "binding_fingerprint": self.binding_fingerprint,
                "objective": "causal",
            },
            denominator=float(denom),
            param_grads=param_grads,
            present_names=present_names,
        )
        try:
            sess = self.opt_manager.get(self.opt_session_id)
            handoff = sess.handoff_trace(trace_obj, microbatch_index=int(seq))
        except OPTMOD.OptimizerError as exc:
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=copy.deepcopy(exc.details), release=True)
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        dt = time.perf_counter() - t0
        self.seconds_used += float(dt)
        self.plan_revision = int(new_plan_rev)
        self.batch_seq = int(seq)
        self.batches_used = int(before_batches) + 1
        self.tokens_used = int(before_tokens) + int(round(float(denom)))
        examples = int((batch.get("shape") or [0])[0] or len(batch.get("input_ids") or []))
        batch_rec = {
            "kind": "batch",
            "batch_seq": int(seq),
            "batch_index": batch.get("batch_index"),
            "epoch": batch.get("epoch"),
            "batch_in_epoch": batch.get("batch_in_epoch"),
            "partial": bool(batch.get("partial")),
            "ends_epoch": bool(batch.get("ends_epoch")),
            "examples": int(examples),
            "sequence_length": int((batch.get("shape") or [0, 0])[1] if len(batch.get("shape") or []) > 1 else 0),
            "supervised_count": int(batch.get("supervised_count") or 0),
            "valid_token_weight": float(denom),
            "loss": float(total_loss_v),
            "main_loss": float(main_loss_v) if main_loss_v is not None else None,
            "perplexity": _safe_float(red.get("perplexity")),
            "gradient_norm": float(grad_global_norm),
            "param_count": len(present_names),
            "dropout_seed": int(dropout_seed),
            "seconds": round(float(dt), 6),
            "tokens_per_second": round(float(denom) / dt, 3) if dt > 0 else None,
            "plan_revision_before": int(plan_rev),
            "plan_revision_after": int(new_plan_rev),
            "model_version": int(self.model_version),
            "model_revision": int(self.model_revision),
            "accumulated_microbatches": int(len(getattr(sess, "microbatches", []) or [])),
            "accumulation_steps": int(sess.config.get("accumulation_steps", 1)),
            "noisy": bool(denom < NOISY_TOKEN_THRESHOLD),
            "noise_reasons": ([f"batch has {int(round(float(denom)))} supervised token(s) (< {NOISY_TOKEN_THRESHOLD})"]
                              if denom < NOISY_TOKEN_THRESHOLD else []),
            "detailed_trace": bool(detailed),
            "source": "fresh_autograd_backward_handoff",
            "label": "authoritative real batch loss and fresh gradient norm; small-batch estimate marked noisy",
        }
        self.batch_log.append(copy.deepcopy(batch_rec))
        if len(self.batch_log) > MAX_BATCH_LOG:
            self.batch_log = self.batch_log[-MAX_BATCH_LOG:]
        if detail_obj is not None:
            self.detailed_steps.append(detail_obj)
            if len(self.detailed_steps) > MAX_DETAIL_STEPS:
                self.detailed_steps = self.detailed_steps[-MAX_DETAIL_STEPS:]
        self._accum_stats.append({
            "batch_seq": int(seq), "loss": float(total_loss_v), "denominator": float(denom),
            "examples": int(examples), "seconds": float(dt),
            "plan_revision_before": int(plan_rev), "plan_revision_after": int(new_plan_rev),
        })
        ready = len(getattr(sess, "microbatches", []) or []) >= int(sess.config.get("accumulation_steps", 1))
        self._bump_revision()
        self._record_event("step_batch", {
            "batch_seq": int(seq), "loss": float(total_loss_v), "valid_tokens": float(denom),
            "accumulated_microbatches": int(len(getattr(sess, "microbatches", []) or [])),
            "ready_for_update": bool(ready),
        })
        del shadow, loss_out, loss_t, grads_tuple, param_grads, trace_obj, groups, leaves
        if detailed:
            del detail_obj
        return {
            "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
            "job_id": self.job_id, "action": "step_batch",
            "batch": copy.deepcopy(batch_rec),
            "handoff": copy.deepcopy(handoff.get("handoff") or {}),
            "accumulation": copy.deepcopy(handoff.get("accumulation") or {}),
            "ready_for_update": bool(ready),
            "state": self.state_payload(),
        }

    def _update_finite_values(self, update: Mapping[str, Any]) -> None:
        checks = [
            ("global_grad_norm", (update.get("clipping") or {}).get("global_grad_norm")),
            ("clip_coefficient", (update.get("clipping") or {}).get("coefficient")),
            ("schedule_factor", (update.get("schedule") or {}).get("factor")),
            ("weight_change_l2", (update.get("summary") or {}).get("weight_change_l2")),
        ]
        for name, val in checks:
            if val is not None and _safe_float(val) is None:
                raise _err("nonfinite_update", f"optimizer update reported non-finite {name}",
                           status=409, reason="nonfinite_update", field=name)
        for p in update.get("params") or []:
            if p.get("updated"):
                for key in ("raw_gradient", "clipped_gradient", "update", "weight_after"):
                    s = p.get(key)
                    if isinstance(s, Mapping) and s.get("finite") is False:
                        raise _err("nonfinite_update",
                                   f"optimizer update for {p.get('param')!r} contains non-finite values",
                                   status=409, reason="nonfinite_update", param=p.get("param"), field=key)

    def _record_nonfinite(self, code: str, message: str, details: Mapping[str, Any] | None = None) -> None:
        self.nonfinite_events.append({
            "at": _now(), "step": int(self.updates_completed), "kind": str(code),
            "message": str(message), "details": copy.deepcopy(dict(details or {})),
        })
        if len(self.nonfinite_events) > MAX_EVENTS:
            self.nonfinite_events = self.nonfinite_events[-MAX_EVENTS:]

    def _do_update_core(self, *, allow_partial: bool = False) -> dict[str, Any]:
        self._assert_not_stale()
        self._check_memory()
        sess = self.opt_manager.get(self.opt_session_id)
        accum_count = len(sess.microbatches)
        target = int(sess.config.get("accumulation_steps", 1))
        if accum_count <= 0:
            raise _err("no_accumulation", "no fresh microbatch gradients have been accumulated; run Step batch first",
                       status=409, reason="no_accumulation", job_id=self.job_id)
        if accum_count < target and not allow_partial:
            raise _err("accumulation_incomplete",
                       f"accumulation has {accum_count} of {target} microbatch(es); run Step batch or pass allow_partial",
                       status=409, reason="accumulation_incomplete", accumulated=accum_count,
                       accumulation_steps=target)
        t0 = time.perf_counter()
        sched_before = OPTMOD.schedule_multiplier(sess.config["schedule"], int(sess.global_step))
        try:
            step_res = self.opt_manager.step({"session_id": self.opt_session_id})
        except OPTMOD.OptimizerError as exc:
            if str(exc.code).startswith("nonfinite"):
                self._record_nonfinite(exc.code, exc.message, exc.details)
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=copy.deepcopy(exc.details), release=True)
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        if step_res.get("skipped"):
            self._fail_locked("no_trainable_gradients",
                              "optimizer skipped the update because no non-frozen parameter had a fresh gradient",
                              status=409, reason="no_trainable_gradients",
                              details=copy.deepcopy(step_res.get("update") or {}), release=True)
            raise _err("no_trainable_gradients", "all parameters are frozen or missing gradients",
                       status=409, reason="no_trainable_gradients", job_id=self.job_id)
        update = copy.deepcopy(step_res.get("update") or {})
        try:
            self._update_finite_values(update)
        except FitError as exc:
            try:
                self.opt_manager.discard({"session_id": self.opt_session_id})
            except Exception:
                pass
            if str(exc.code).startswith("nonfinite"):
                self._record_nonfinite(exc.code, exc.message, exc.details)
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=copy.deepcopy(exc.details), release=True)
            raise
        try:
            commit_res = self.opt_manager.commit({"session_id": self.opt_session_id},
                                                 model=self.model, live_session=self.live_session)
        except OPTMOD.OptimizerError as exc:
            try:
                self.opt_manager.discard({"session_id": self.opt_session_id})
            except Exception:
                pass
            if str(exc.code).startswith("nonfinite"):
                self._record_nonfinite(exc.code, exc.message, exc.details)
            self._fail_locked(exc.code, exc.message, status=exc.status,
                              details=copy.deepcopy(exc.details), release=True)
            raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
        dt = time.perf_counter() - t0
        committed_update = copy.deepcopy(commit_res.get("update") or update)
        self.model_version = int(commit_res.get("model_version", getattr(self.model, "version", 0) or 0))
        self.live_fingerprint = BACKMOD._live_weights_fingerprint(self.model)
        self.scheduler_step = int(sess.global_step)
        self.seconds_used += float(dt)
        self.updates_completed += 1
        consumed = list(self._accum_stats)
        self._accum_stats = []
        total_den = float(sum(s.get("denominator", 0.0) for s in consumed))
        if total_den > 0:
            train_loss = float(sum(float(s["loss"]) * float(s["denominator"]) for s in consumed) / total_den)
        else:
            train_loss = _safe_float((update.get("reduction") or {}).get("main_loss")) or 0.0
        if _safe_float(train_loss) is None:
            raise _err("nonfinite_loss", "accumulated training loss is non-finite", status=409,
                       reason="nonfinite_loss")
        batch_seconds = float(sum(s.get("seconds", 0.0) for s in consumed))
        total_seconds = batch_seconds + float(dt)
        tokens = int(round(total_den))
        params_updated = [p for p in (update.get("params") or []) if p.get("updated")]
        update_norms = []
        for p in params_updated:
            s = p.get("update")
            if isinstance(s, Mapping) and _safe_float(s.get("l2")) is not None:
                update_norms.append(float(s["l2"]))
        update_norm = math.sqrt(sum(v * v for v in update_norms)) if update_norms else None
        first_lr = None
        for p in params_updated:
            if _safe_float(p.get("scheduled_lr")) is not None:
                first_lr = float(p["scheduled_lr"])
                break
        if first_lr is None:
            first_lr = float((update.get("config") or sess.config).get("lr", 0.0)) * float((update.get("schedule") or sched_before).get("factor", 1.0))
        cfg_lr = float((update.get("config") or sess.config).get("lr", 0.0))
        factor = float((update.get("schedule") or sched_before).get("factor", 1.0))
        perplexity = None
        try:
            if train_loss < 700:
                perplexity = math.exp(train_loss)
        except Exception:
            perplexity = None
        noisy = bool(tokens < NOISY_TOKEN_THRESHOLD)
        point = {
            "kind": "update",
            "step": int(self.updates_completed),
            "optimizer_step": int(self.scheduler_step),
            "train_loss": float(train_loss),
            "train_perplexity": perplexity,
            "loss_noisy": noisy,
            "loss_noise_reasons": ([f"update used {tokens} supervised token(s) (< {NOISY_TOKEN_THRESHOLD})"]
                                   if noisy else []),
            "grad_norm": _safe_float((update.get("clipping") or {}).get("global_grad_norm")),
            "clip_coefficient": _safe_float((update.get("clipping") or {}).get("coefficient")),
            "clip_applied": bool((update.get("clipping") or {}).get("applied")),
            "update_norm": _safe_float(update_norm),
            "weight_change_norm": _safe_float((update.get("summary") or {}).get("weight_change_l2")),
            "lr": _safe_float(first_lr),
            "base_lr": cfg_lr,
            "schedule_factor": factor,
            "schedule_type": (update.get("schedule") or sched_before).get("type"),
            "tokens": tokens,
            "examples": int(sum(int(s.get("examples", 0)) for s in consumed)),
            "batches": len(consumed),
            "microbatches": copy.deepcopy((update.get("reduction") or {}).get("microbatches") or []),
            "partial_accumulation": bool(len(consumed) < int((update.get("reduction") or {}).get("accumulation_steps_configured") or target)),
            "seconds": round(float(total_seconds), 6),
            "update_seconds": round(float(dt), 6),
            "tokens_per_second": round(float(tokens) / total_seconds, 3) if total_seconds > 0 else None,
            "updated_params": int((update.get("summary") or {}).get("updated_params") or 0),
            "global_grad_norm_after_clip": _safe_float((update.get("clipping") or {}).get("global_grad_norm")),
            "model_version_before": int(update.get("model_version_after") or self.model_version) - 1 if commit_res.get("model_version") is not None else None,
            "model_version": int(self.model_version),
            "model_revision": int(self.model_revision),
            "plan_revision": int(self.plan_revision),
            "optimizer": (update.get("optimizer") or sess.config.get("optimizer")),
            "source": "optimizer_session_step_commit",
            "label": "authoritative optimizer update point; norms/throughput/perplexity are derived from computed tensors",
        }
        self.raw_points.append(copy.deepcopy(point))
        if len(self.raw_points) > MAX_RAW_POINTS:
            self.raw_points = self.raw_points[-MAX_RAW_POINTS:]
        self._mark_fit_provenance(restored_start=False)
        self._bump_revision()
        self._record_event("step_update", {
            "step": int(self.updates_completed), "optimizer_step": int(self.scheduler_step),
            "train_loss": float(train_loss), "grad_norm": point["grad_norm"],
            "update_norm": point["update_norm"], "lr": point["lr"],
        })

        # Validation and fixed-prompt samples (isolated; no training RNG/cursor mutation).
        need_eval = (
            (int(self.updates_completed) % int(self.training_config["eval_every"]) == 0)
            or self.training_config.get("target_loss") is not None
            or self.training_config.get("early_stop_patience") is not None
        )
        val_point = None
        if need_eval:
            val_point = self._evaluate_and_record(self.model, step=int(self.updates_completed))
            if val_point is not None:
                self._check_early_stop_or_target(val_point=val_point, point=point)
        elif self.training_config.get("target_metric") == "train_loss" and self.training_config.get("target_loss") is not None:
            self._check_early_stop_or_target(val_point=None, point=point)
        need_sample = (
            int(self.updates_completed) % int(self.training_config["sample_every"]) == 0
            and bool(self.training_config.get("sample_prompts"))
        )
        if need_sample:
            self._sample_and_record(self.model, step=int(self.updates_completed))
        # Budget completion.
        if self.status == "running":
            reason = self._budget_stop_reason()
            if reason is not None:
                self.stop_reason = "budget:" + reason
                self.status = "completed"
                self.completed_at = _now()
                self._record_event("completed", {"stop_reason": self.stop_reason, "step": int(self.updates_completed)})
        elif self.status == "paused":
            reason = self._budget_stop_reason()
            if reason is not None and self.updates_completed >= int(self.training_config["max_updates"]):
                self.stop_reason = "budget:" + reason
                self.status = "completed"
                self.completed_at = _now()
                self._record_event("completed", {"stop_reason": self.stop_reason, "step": int(self.updates_completed)})
        self._bump_revision()
        return {
            "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
            "job_id": self.job_id, "action": "step_update",
            "point": copy.deepcopy(point),
            "validation_point": copy.deepcopy(val_point),
            "committed": True,
            "update_summary": copy.deepcopy(update.get("summary") or {}),
            "state": self.state_payload(),
        }

    def _check_early_stop_or_target(self, *, val_point: Mapping[str, Any] | None,
                                    point: Mapping[str, Any] | None) -> None:
        cfg = self.training_config
        target_metric = str(cfg.get("target_metric") or "auto")
        target = cfg.get("target_loss")
        monitor_name: str | None = None
        monitor_val: float | None = None
        if target is not None:
            if target_metric == "validation_loss":
                if val_point is not None:
                    monitor_name, monitor_val = "validation_loss", float(val_point["loss"])
            elif target_metric == "train_loss":
                if point is not None:
                    monitor_name, monitor_val = "train_loss", float(point["train_loss"])
            else:  # auto: validation if available, else train
                if val_point is not None and val_point.get("loss") is not None:
                    monitor_name, monitor_val = "validation_loss", float(val_point["loss"])
                elif point is not None:
                    monitor_name, monitor_val = "train_loss", float(point["train_loss"])
            if monitor_val is not None and monitor_val <= float(target):
                self.stop_reason = "target_loss"
                self.status = "completed"
                self.completed_at = _now()
                self._record_event("completed", {
                    "stop_reason": "target_loss", "metric": monitor_name,
                    "value": monitor_val, "target": float(target),
                    "step": int(self.updates_completed),
                })
                return
        patience = cfg.get("early_stop_patience")
        if patience is not None:
            if val_point is not None:
                mname, mval = "validation_loss", float(val_point["loss"])
            elif point is not None:
                mname, mval = "train_loss", float(point["train_loss"])
            else:
                return
            min_delta = float(cfg.get("early_stop_min_delta", 0.0))
            if self.best_loss is None or mval < self.best_loss - min_delta:
                self.best_loss = mval
                self.best_step = int(self.updates_completed)
                self.best_metric = mname
                self.bad_validations = 0
            else:
                self.bad_validations += 1
                if self.bad_validations >= int(patience):
                    self.stop_reason = "early_stopping"
                    self.status = "completed"
                    self.completed_at = _now()
                    self._record_event("completed", {
                        "stop_reason": "early_stopping", "metric": mname,
                        "best_loss": self.best_loss, "best_step": self.best_step,
                        "bad_validations": int(self.bad_validations),
                        "patience": int(patience), "step": int(self.updates_completed),
                    })

    # ------------------------------------------------------------- failure/cancel finalizers
    def _release_optimizer_session(self, reason: str) -> None:
        sid = getattr(self, "opt_session_id", None)
        if not sid:
            return
        try:
            self.opt_manager.cancel({"session_id": sid, "reason": reason})
        except Exception:
            pass
        try:
            self.opt_session = None
        except Exception:
            pass

    def _release_holdings(self, reason: str = "released") -> None:
        if self.resources_released:
            return
        self._release_optimizer_session(reason)
        self.initial_weights = None
        self.initial_snapshot_bytes = 0
        for p in self.pins:
            p.pop("_weights", None)
        self.resources_released = True

    def _fail_locked(self, code: str, message: str, *, status: int = 409, reason: str | None = None,
                     details: Mapping[str, Any] | None = None, release: bool = False,
                     keep_thread: bool = False) -> None:
        self.error = {
            "code": str(code), "message": str(message), "status": int(status),
            "details": copy.deepcopy(dict(details or {})),
            "reason": str(reason or code),
        }
        if self.status not in ("cancelled", "failed"):
            self.status = "failed"
            self.failed_at = _now()
            self._record_event("failed", self.error)
        if release and not keep_thread:
            try:
                self._release_holdings("job_failed")
            except Exception:
                pass

    def _finalize_cancel(self, reason: str) -> None:
        with self.model_lock:
            with self._state_lock:
                if self.status == "cancelled":
                    self._release_holdings(reason)
                    return
                self._cancel_reason = reason
                self.status = "cancelled"
                self.stop_reason = "cancelled:" + str(reason)
                self.cancelled_at = _now()
                self.error = None
                self._record_event("cancelled", {"reason": str(reason), "step": int(self.updates_completed)})
                self._release_holdings(reason)
                self._bump_revision()

    # ------------------------------------------------------------- public controls
    def step_batch(self) -> dict[str, Any]:
        with self._state_lock:
            if self._busy_op is not None or self.status == "running":
                raise _err("busy", "training job is running or busy; pause/cancel it first",
                           status=409, reason="job_running", job_id=self.job_id, job_status=self.status)
            if self.status != "paused":
                raise _err("invalid_state", f"cannot step batch while job is {self.status}",
                           status=409, reason="invalid_job_state", job_status=self.status, job_id=self.job_id)
            if self._cancel_event.is_set():
                raise _err("cancelled", "training job was cancelled", status=409, reason="job_cancelled")
            self._busy_op = "step_batch"
        try:
            with self.model_lock:
                with _thread_context(self.training_config.get("threads")):
                    with self._state_lock:
                        if self.status != "paused":
                            raise _err("invalid_state", f"job became {self.status}", status=409,
                                       reason="invalid_job_state", job_status=self.status)
                        if self._cancel_event.is_set():
                            raise _err("cancelled", "training job was cancelled", status=409,
                                       reason="job_cancelled")
                    res = self._do_batch_core()
                    with self._state_lock:
                        if self.status == "paused":
                            reason = self._budget_stop_reason()
                            if reason is not None:
                                self.stop_reason = "budget:" + reason
                                self.status = "completed"
                                self.completed_at = _now()
                                self._record_event("completed", {
                                    "stop_reason": self.stop_reason, "step": int(self.updates_completed),
                                })
                        res["state"] = self.state_payload()
            return res
        except FitError:
            raise
        except Exception as exc:
            self._fail_locked("internal_error", f"batch step failed: {type(exc).__name__}: {exc}",
                              status=500, reason="internal_error", release=True)
            raise _err("internal_error", f"batch step failed: {type(exc).__name__}", status=500,
                       reason="internal_error", job_id=self.job_id) from None
        finally:
            with self._state_lock:
                self._busy_op = None

    def step_update(self, *, allow_partial: bool = False) -> dict[str, Any]:
        with self._state_lock:
            if self._busy_op is not None or self.status == "running":
                raise _err("busy", "training job is running or busy; pause/cancel it first",
                           status=409, reason="job_running", job_id=self.job_id, job_status=self.status)
            if self.status != "paused":
                raise _err("invalid_state", f"cannot step update while job is {self.status}",
                           status=409, reason="invalid_job_state", job_status=self.status, job_id=self.job_id)
            if self._cancel_event.is_set():
                raise _err("cancelled", "training job was cancelled", status=409, reason="job_cancelled")
            self._busy_op = "step_update"
        try:
            with self.model_lock:
                with _thread_context(self.training_config.get("threads")):
                    with self._state_lock:
                        if self.status != "paused":
                            raise _err("invalid_state", f"job became {self.status}", status=409,
                                       reason="invalid_job_state", job_status=self.status)
                    res = self._do_update_core(allow_partial=bool(allow_partial))
                    with self._state_lock:
                        res["state"] = self.state_payload()
                    return res
        except FitError:
            raise
        except Exception as exc:
            self._fail_locked("internal_error", f"update step failed: {type(exc).__name__}: {exc}",
                              status=500, reason="internal_error", release=True)
            raise _err("internal_error", f"update failed: {type(exc).__name__}", status=500,
                       reason="internal_error", job_id=self.job_id) from None
        finally:
            with self._state_lock:
                self._busy_op = None

    def _worker(self, goal_updates: int) -> None:
        try:
            while True:
                with self._state_lock:
                    if self.status != "running":
                        break
                    if self._cancel_event.is_set():
                        break
                    if self._pause_event.is_set():
                        self.status = "paused"
                        self.paused_at = _now()
                        self.last_run_reason = "paused"
                        self._record_event("paused", {"step": int(self.updates_completed)})
                        self._bump_revision()
                        break
                    if int(self.updates_completed) >= int(goal_updates):
                        self.status = "paused"
                        self.paused_at = _now()
                        self.last_run_reason = "count_reached"
                        self._goal_updates = None
                        self._bump_revision()
                        break
                    if self._budget_stop_reason() is not None:
                        self.stop_reason = "budget:" + str(self._budget_stop_reason())
                        self.status = "completed"
                        self.completed_at = _now()
                        self._record_event("completed", {"stop_reason": self.stop_reason,
                                                         "step": int(self.updates_completed)})
                        self._bump_revision()
                        break
                    sess = self.opt_session
                    accum_count = len(getattr(sess, "microbatches", []) or []) if sess is not None else 0
                    accum_target = int(getattr(sess, "config", {}).get("accumulation_steps", 1)) if sess is not None else 1
                    action = "batch" if accum_count < accum_target else "update"
                # Outside state lock: acquire workspace model lock per atomic unit.
                if self._cancel_event.is_set():
                    break
                with self.model_lock:
                    with _thread_context(self.training_config.get("threads")):
                        if self._cancel_event.is_set() or self.status != "running":
                            continue
                        if action == "batch":
                            self._do_batch_core()
                        else:
                            self._do_update_core()
                time.sleep(0)
        except FitError as exc:
            with self.model_lock:
                with self._state_lock:
                    if exc.code in ("nonfinite_loss", "nonfinite_gradient", "nonfinite_update", "nonfinite_sampling"):
                        already = any(
                            e.get("code") == exc.code and int(e.get("step", -1)) == int(self.updates_completed)
                            for e in self.nonfinite_events[-4:]
                        )
                        if not already:
                            self._record_nonfinite(exc.code, exc.message, exc.details)
                    self._fail_locked(exc.code, exc.message, status=exc.status,
                                      details=exc.details, release=True)
        except Exception as exc:
            with self.model_lock:
                with self._state_lock:
                    self._fail_locked("internal_error",
                                      f"training worker failed: {type(exc).__name__}: {exc}",
                                      status=500, reason="internal_error", release=True)
        finally:
            with self.model_lock:
                with self._state_lock:
                    if self._cancel_event.is_set() and self.status not in ("cancelled", "completed"):
                        self.status = "cancelled"
                        self.stop_reason = "cancelled:" + str(self._cancel_reason or "cancelled")
                        self.cancelled_at = _now()
                        self._record_event("cancelled", {"reason": str(self._cancel_reason or "cancelled"),
                                                         "step": int(self.updates_completed)})
                        self._release_holdings(str(self._cancel_reason or "cancelled"))
                        self._bump_revision()
                    if self.status == "running":
                        self.status = "paused"
                        self.paused_at = _now()
                        self.last_run_reason = "stopped"
                        self._record_event("paused", {"step": int(self.updates_completed)})
                        self._bump_revision()
                    self._thread = None
                    # clear goal when run ended for any reason other than pause (pause keeps it for Resume)
                    if self.status != "paused":
                        self._goal_updates = None

    def train(self, *, count: int | None = None, resume: bool = False) -> dict[str, Any]:
        with self._state_lock:
            if self._busy_op is not None:
                raise _err("busy", "training job is busy with another operation", status=409, reason="job_busy")
            if self.status == "running" or self._thread is not None:
                raise _err("busy", "training worker is already running", status=409,
                           reason="job_running", job_id=self.job_id, job_status=self.status)
            if self.status in ("cancelled", "failed", "completed"):
                raise _err("invalid_state", f"cannot run training while job is {self.status}",
                           status=409, reason="invalid_job_state", job_status=self.status, job_id=self.job_id)
            if self.status != "paused":
                raise _err("invalid_state", f"cannot run training while job is {self.status}",
                           status=409, reason="invalid_job_state", job_status=self.status)
            if self._cancel_event.is_set():
                raise _err("cancelled", "training job was cancelled", status=409, reason="job_cancelled")
            remaining = max(0, int(self.training_config["max_updates"]) - int(self.updates_completed))
            if remaining <= 0:
                raise _err("budget_exhausted", "no update budget remains; start a new job or increase max_updates while paused",
                           status=409, reason="budget_exhausted", job_id=self.job_id)
            if count is not None:
                if not _is_int(count) or int(count) < 1:
                    raise _err("invalid_request", "count must be a positive integer", reason="invalid_config",
                               field="count", value=count)
                if int(count) > remaining:
                    raise _err("invalid_request", f"count {count} exceeds remaining finite budget {remaining}",
                               reason="budget_exceeded", field="count", count=int(count),
                               remaining_updates=remaining)
                goal = int(self.updates_completed) + int(count)
                self._goal_updates = goal
            elif resume and self._goal_updates is not None and int(self._goal_updates) > int(self.updates_completed):
                goal = int(self._goal_updates)
            else:
                goal = int(self.updates_completed) + remaining
                self._goal_updates = goal
            self._pause_event.clear()
            self.status = "running"
            self.last_run_reason = None
            self._bump_revision()
            self._record_event("resume" if resume else "train", {
                "goal_updates": int(goal), "count": count,
                "step": int(self.updates_completed),
            })
            t = threading.Thread(target=self._worker, args=(int(goal),), name=f"fit-{self.job_id}",
                                 daemon=True)
            self._thread = t
            t.start()
            return {
                "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                "job_id": self.job_id, "action": "resume" if resume else "train",
                "goal_updates": int(goal), "state": self.state_payload(),
            }

    def pause(self) -> dict[str, Any]:
        with self._state_lock:
            t = self._thread
            if self.status == "running" or t is not None:
                self._pause_event.set()
                self._record_event("pause_requested", {"step": int(self.updates_completed)})
            else:
                self._pause_event.clear()
        if t is not None and t is not threading.current_thread():
            t.join(timeout=15.0)
        with self._state_lock:
            if self._thread is not None:
                return {"ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "pause", "pausing": True,
                        "state": self.state_payload()}
            self._pause_event.clear()
            return {"ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                    "job_id": self.job_id, "action": "pause", "pausing": False,
                    "state": self.state_payload()}

    def cancel(self, reason: str = "user_cancel") -> dict[str, Any]:
        with self._state_lock:
            t = self._thread
            self._cancel_reason = str(reason) if isinstance(reason, str) and reason else "user_cancel"
            self._cancel_event.set()
            self._pause_event.set()
            if self.status in ("cancelled",):
                return {"ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "cancel", "state": self.state_payload()}
        if t is not None and t is not threading.current_thread():
            t.join(timeout=15.0)
        with self._state_lock:
            still = self._thread is not None
        if not still:
            self._finalize_cancel(str(self._cancel_reason or "user_cancel"))
        with self._state_lock:
            return {"ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                    "job_id": self.job_id, "action": "cancel", "cancelling": bool(still),
                    "state": self.state_payload()}

    def _request_release(self, reason: str) -> None:
        with self._state_lock:
            if not self._cancel_event.is_set():
                self._cancel_reason = str(reason)
                self._cancel_event.set()
                self._pause_event.set()
                self._record_event("release_requested", {"reason": str(reason)})
            if self._thread is None and self.status not in ("cancelled", "failed", "completed"):
                self.status = "cancelled"
                self.stop_reason = "cancelled:" + str(self._cancel_reason or reason)
                self.cancelled_at = _now()
                try:
                    self._release_holdings(str(self._cancel_reason or reason))
                except Exception:
                    pass
                self._bump_revision()

    # ------------------------------------------------------------- paused edits
    def _require_paused_for_edit(self, *, inner: bool = False) -> None:
        if (not inner and self._busy_op is not None) or self.status == "running" or self._thread is not None:
            raise _err("job_running", "pause the training job before editing config/state",
                       status=409, reason="job_running", job_id=self.job_id, job_status=self.status)
        if self.status != "paused":
            raise _err("invalid_state", f"edits are only allowed while paused; job is {self.status}",
                       status=409, reason="invalid_job_state", job_status=self.status, job_id=self.job_id)
        if self._cancel_event.is_set():
            raise _err("cancelled", "training job was cancelled", status=409, reason="job_cancelled")

    def edit_config(self, body: Mapping[str, Any]) -> dict[str, Any]:
        cfg_patch = body.get("optimizer_config")
        if cfg_patch is None and body.get("config") is not None:
            cfg_patch = body.get("config")
        training_patch = body.get("training")
        if training_patch is None:
            training_patch = {k: v for k, v in body.items()
                              if str(k) in EDIT_TRAINING_FIELDS}
        allowed_extra = {"job_id", "action", "optimizer_config", "config", "training"}
        unknown = sorted(str(k) for k in body.keys()
                         if str(k) not in allowed_extra and str(k) not in EDIT_TRAINING_FIELDS)
        if unknown:
            raise _err("invalid_request", f"unknown edit field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown)
        if cfg_patch is not None and not isinstance(cfg_patch, Mapping):
            raise _err("invalid_request", "optimizer_config must be an object", reason="invalid_config")
        if training_patch is not None and not isinstance(training_patch, Mapping):
            raise _err("invalid_request", "training must be an object", reason="invalid_config")
        with self._state_lock:
            self._require_paused_for_edit()
            self._busy_op = "edit_config"
        try:
            with self.model_lock:
                with self._state_lock:
                    self._require_paused_for_edit(inner=True)
                    self._assert_not_stale()
                    before_cfg = copy.deepcopy(self.opt_session.config)
                    before_train = copy.deepcopy(self.training_config)
                    new_train = None
                    if training_patch:
                        new_train, _ = self._validate_edit_training(training_patch)
                    opt_res = None
                    if cfg_patch:
                        try:
                            opt_res = self.opt_manager.update_config({
                                "session_id": self.opt_session_id, **copy.deepcopy(dict(cfg_patch)),
                            })
                        except OPTMOD.OptimizerError as exc:
                            raise _err(exc.code, exc.message, status=exc.status,
                                       **copy.deepcopy(exc.details)) from None
                        self.optimizer_config = copy.deepcopy(self.opt_session.config)
                    if new_train is not None:
                        self.training_config = new_train
                        if "memory_limit_bytes" in training_patch:
                            self.memory_limit_bytes = self._resolve_memory_limit()
                    after_cfg = copy.deepcopy(self.opt_session.config)
                    after_train = copy.deepcopy(self.training_config)
                    self._log_edit(
                        "config",
                        {"optimizer_config": before_cfg, "training": before_train},
                        {"optimizer_config": after_cfg, "training": after_train},
                        optimizer_config_patch=copy.deepcopy(dict(cfg_patch or {})),
                        training_patch=copy.deepcopy(dict(training_patch or {})),
                        optimizer_update_before_commit=True,
                    )
                    self._bump_revision()
                    self._record_event("edit_config", {"training_fields": sorted((training_patch or {}).keys()),
                                                       "optimizer_fields": sorted((cfg_patch or {}).keys())})
                    out = {
                        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "edit_config",
                        "optimizer_session": copy.deepcopy(opt_res.get("session")) if isinstance(opt_res, Mapping) else None,
                        "state": self.state_payload(),
                    }
                    return out
        finally:
            with self._state_lock:
                self._busy_op = None

    def edit_group(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            self._require_paused_for_edit()
            self._busy_op = "edit_group"
        try:
            with self.model_lock:
                with self._state_lock:
                    self._require_paused_for_edit(inner=True)
                    self._assert_not_stale()
                    before = copy.deepcopy(self.opt_session.groups)
                    try:
                        res = self.opt_manager.update_group({"session_id": self.opt_session_id, **{
                            k: v for k, v in body.items() if k not in ("job_id", "action")
                        }})
                    except OPTMOD.OptimizerError as exc:
                        raise _err(exc.code, exc.message, status=exc.status,
                                   **copy.deepcopy(exc.details)) from None
                    after = copy.deepcopy(self.opt_session.groups)
                    self._log_edit("optimizer_group", before, after,
                                   request={k: copy.deepcopy(v) for k, v in body.items() if k not in ("job_id", "action")})
                    self._bump_revision()
                    self._record_event("edit_group", {"group_id": body.get("group_id")})
                    return {
                        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "edit_group",
                        "optimizer_session": copy.deepcopy(res.get("session")) if isinstance(res, Mapping) else None,
                        "state": self.state_payload(),
                    }
        finally:
            with self._state_lock:
                self._busy_op = None

    def edit_moments(self, body: Mapping[str, Any], *, action: str = "reset_moments") -> dict[str, Any]:
        with self._state_lock:
            self._require_paused_for_edit()
            self._busy_op = action
        try:
            with self.model_lock:
                with self._state_lock:
                    self._require_paused_for_edit(inner=True)
                    self._assert_not_stale()
                    before = self._optimizer_state_summary()
                    payload = {"session_id": self.opt_session_id, **{
                        k: v for k, v in body.items() if k not in ("job_id", "action")
                    }}
                    try:
                        if action == "reset_moments":
                            res = self.opt_manager.reset_moments(payload)
                        else:
                            res = self.opt_manager.edit_moments(payload)
                    except OPTMOD.OptimizerError as exc:
                        raise _err(exc.code, exc.message, status=exc.status,
                                   **copy.deepcopy(exc.details)) from None
                    after = self._optimizer_state_summary()
                    self._log_edit(action, before, after,
                                   request={k: copy.deepcopy(v) for k, v in body.items() if k not in ("job_id", "action")})
                    self._bump_revision()
                    self._record_event(action, {"scope": body.get("scope"), "param": body.get("param")})
                    return {
                        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": action,
                        "optimizer_result": copy.deepcopy({k: v for k, v in res.items() if k not in ("session", "optimizer_result")}),
                        "state": self.state_payload(),
                    }
        finally:
            with self._state_lock:
                self._busy_op = None

    def _optimizer_state_summary(self) -> dict[str, Any]:
        sess = self.opt_session
        if sess is None:
            return {"available": False}
        return {
            "available": True,
            "session_id": sess.session_id,
            "global_step": int(sess.global_step),
            "revision": int(sess.revision),
            "config": copy.deepcopy(sess.config),
            "groups": copy.deepcopy(sess.groups),
            "state_bytes": int(sess._state_bytes()),
            "param_steps_count": len(sess.param_steps),
            "microbatches": len(sess.microbatches),
            "accum_denominator": float(sess.accum_denominator),
        }

    def reset(self, choice: Any, **extra: Any) -> dict[str, Any]:
        if choice not in RESET_CHOICES:
            raise _err("invalid_request", f"reset choice must be one of {sorted(RESET_CHOICES)}",
                       reason="invalid_config", field="choice", value=choice,
                       allowed=sorted(RESET_CHOICES))
        with self._state_lock:
            self._require_paused_for_edit()
            self._busy_op = "reset"
        try:
            with self.model_lock:
                with self._state_lock:
                    self._require_paused_for_edit(inner=True)
                    self._assert_not_stale()
                    before = {
                        "choice": choice,
                        "updates_completed": int(self.updates_completed),
                        "scheduler_step": int(self.scheduler_step),
                        "optimizer": self._optimizer_state_summary(),
                        "points": len(self.raw_points),
                        "validation_points": len(self.validation_points),
                        "pins": [p.get("pin_id") for p in self.pins],
                    }
                    if choice == "moments":
                        payload = {"session_id": self.opt_session_id, **{
                            k: v for k, v in extra.items() if k in ("scope", "param", "param_name", "group_id", "zero", "which")
                        }}
                        try:
                            res = self.opt_manager.reset_moments(payload)
                        except OPTMOD.OptimizerError as exc:
                            raise _err(exc.code, exc.message, status=exc.status,
                                       **copy.deepcopy(exc.details)) from None
                        preserved = {
                            "weights": True, "step_counter": True, "scheduler": True,
                            "curves": True, "batch_cursor": True, "pins": True,
                        }
                        opt_res = copy.deepcopy({k: v for k, v in res.items() if k != "session"})
                    elif choice == "optimizer_state":
                        groups = copy.deepcopy(self.opt_session.groups)
                        old_sid = self.opt_session_id
                        try:
                            self.opt_manager.close({"session_id": old_sid})
                        except Exception:
                            pass
                        new_sess = self.opt_manager.create_training_session(
                            model=self.model, tok=self.tok, config=self.opt_session.config,
                            model_revision=self.model_revision, model_id=self.model_id,
                            binding_extra={
                                "job_id": self.job_id, "plan_id": self.plan_id,
                                "plan_revision": int(self.plan_revision),
                                "binding_fingerprint": self.binding_fingerprint,
                                "dataset_id": self.dataset_id, "dataset_revision": self.dataset_revision,
                                "objective": "causal",
                            }, groups=groups,
                        )
                        self.opt_session = new_sess
                        self.opt_session_id = new_sess.session_id
                        self.scheduler_step = 0
                        self._accum_stats = []
                        preserved = {
                            "weights": True, "curves": True, "batch_cursor": True,
                            "budget_counters": True, "pins": True, "optimizer_config_and_groups": True,
                        }
                        opt_res = {"new_session_id": new_sess.session_id, "reset": "optimizer_state"}
                    elif choice == "curves":
                        self.raw_points = []
                        self.validation_points = []
                        self.samples = []
                        self.batch_log = []
                        self.detailed_steps = []
                        self.best_loss = None
                        self.best_step = None
                        self.best_metric = None
                        self.bad_validations = 0
                        self.validation_status = {"available": None, "reason": None}
                        preserved = {
                            "weights": True, "optimizer_state": True, "step_counter": True,
                            "scheduler": True, "batch_cursor": True, "pins": True,
                            "budget_counters": True,
                        }
                        opt_res = {"cleared": "curves"}
                    else:  # start
                        if self.initial_weights is None:
                            raise _err("resources_released", "initial weight snapshot is no longer held",
                                       status=409, reason="resources_released")
                        # Restore initial weights into live model.W, preserving aliases.
                        liveW = self.model.W
                        backups = {name: t.detach().clone() for name, t in liveW.items() if isinstance(t, torch.Tensor)}
                        try:
                            for name, t in liveW.items():
                                if name in self.initial_weights and isinstance(t, torch.Tensor):
                                    t.copy_(self.initial_weights[name].detach().to(dtype=t.dtype, device=t.device))
                            if self.live_session is not None and hasattr(self.live_session, "weights_changed"):
                                self.live_session.weights_changed()
                            else:
                                self.model.version = int(getattr(self.model, "version", 0) or 0) + 1
                        except Exception:
                            for name, b in backups.items():
                                try:
                                    liveW[name].copy_(b)
                                except Exception:
                                    pass
                            raise
                        # Fresh identical batch plan to reset sampler cursor/generators.
                        try:
                            fresh = self.batch_store.create_plan(
                                self.corpus_store, self.vocab_store,
                                {
                                    "dataset_id": self.dataset_id,
                                    "expected_revision": self.dataset_revision,
                                    "tokenizer": {"source": "active"},
                                    "config": copy.deepcopy(self.initial_plan_config),
                                },
                                self.active,
                            )
                        except BATCHMOD.BatchError as exc:
                            raise _err("batch_error", exc.message, status=exc.status,
                                       **copy.deepcopy(exc.details)) from None
                        self.plan_id = fresh["plan_id"]
                        self.plan_revision = int(fresh.get("revision", 0))
                        self.plan_binding = copy.deepcopy(fresh.get("binding") or {})
                        self.binding_fingerprint = str(fresh.get("binding_fingerprint") or "")
                        old_sid = self.opt_session_id
                        try:
                            self.opt_manager.close({"session_id": old_sid})
                        except Exception:
                            pass
                        new_sess = self.opt_manager.create_training_session(
                            model=self.model, tok=self.tok, config=self.opt_session.config,
                            model_revision=self.model_revision, model_id=self.model_id,
                            binding_extra={
                                "job_id": self.job_id, "plan_id": self.plan_id,
                                "plan_revision": self.plan_revision,
                                "binding_fingerprint": self.binding_fingerprint,
                                "dataset_id": self.dataset_id, "dataset_revision": self.dataset_revision,
                                "objective": "causal",
                            },
                        )
                        self.opt_session = new_sess
                        self.opt_session_id = new_sess.session_id
                        self.model_version = int(getattr(self.model, "version", 0) or 0)
                        self.live_fingerprint = BACKMOD._live_weights_fingerprint(self.model)
                        self.scheduler_step = 0
                        self.updates_completed = 0
                        self.batches_used = 0
                        self.tokens_used = 0
                        self.seconds_used = 0.0
                        self.batch_seq = 0
                        self.raw_points = []
                        self.validation_points = []
                        self.samples = []
                        self.batch_log = []
                        self.detailed_steps = []
                        self._accum_stats = []
                        for p in self.pins:
                            p.pop("_weights", None)
                        self.pins = []
                        self.pin_counter = 0
                        self.best_loss = None
                        self.best_step = None
                        self.best_metric = None
                        self.bad_validations = 0
                        self.validation_status = {"available": None, "reason": None}
                        self.stop_reason = None
                        self.error = None
                        self.completed_at = None
                        self._mark_fit_provenance(restored_start=True)
                        self._bump_revision()
                        # Baseline evaluation/samples for the restored start weights.
                        self._evaluate_and_record(self.model, step=0)
                        if self.training_config.get("sample_prompts"):
                            self._sample_and_record(self.model, step=0)
                        preserved = {"weights_restored": "initial_start_snapshot", "plan_cursor_reset": True,
                                     "optimizer_reset": True, "curves_reset": True, "pins_reset": True}
                        opt_res = {"new_session_id": new_sess.session_id, "new_plan_id": self.plan_id}
                    after = {
                        "choice": choice,
                        "updates_completed": int(self.updates_completed),
                        "optimizer_step": int(self.scheduler_step),
                        "optimizer": self._optimizer_state_summary(),
                    }
                    self._log_edit("reset:" + str(choice), before, after, preserved=copy.deepcopy(preserved))
                    self._bump_revision()
                    self._record_event("reset", {"choice": choice})
                    return {
                        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "reset", "choice": choice,
                        "reset_result": opt_res or {},
                        "preserved": preserved,
                        "state": self.state_payload(),
                    }
        finally:
            with self._state_lock:
                self._busy_op = None

    # ------------------------------------------------------------- pins
    def pin(self, label: Any = None, name: Any = None) -> dict[str, Any]:
        with self._state_lock:
            if self._busy_op is not None or self.status == "running" or self._thread is not None:
                raise _err("busy", "pause the training job before pinning a checkpoint",
                           status=409, reason="job_running", job_status=self.status, job_id=self.job_id)
            if self.status not in ("paused", "completed"):
                raise _err("invalid_state", f"cannot pin checkpoint while job is {self.status}",
                           status=409, reason="invalid_job_state", job_status=self.status)
            if len(self.pins) >= MAX_PINS:
                raise _err("pin_limit", f"at most {MAX_PINS} pinned checkpoints are kept in a job",
                           status=409, reason="pin_limit", max_pins=MAX_PINS,
                           hint="delete a pinned checkpoint first")
            self._busy_op = "pin"
        try:
            with self.model_lock:
                with self._state_lock:
                    self._assert_not_stale()
                    self._check_memory(extra_bytes=self.weights_bytes)
                    self.pin_counter += 1
                    pin_id = f"pin-{self.pin_counter}-{uuid.uuid4().hex[:6]}"
                    weights = _clone_weight_map(self.model)
                    wbytes = _weights_bytes(weights)
                    step = int(self.updates_completed)
                    label_s = (str(label).strip()[:120] if label is not None and str(label).strip()
                               else (str(name).strip()[:120] if name is not None and str(name).strip()
                                     else f"step {step}"))
                    pin_res: dict[str, Any] = {
                        "pin_id": pin_id,
                        "label": label_s,
                        "step": step,
                        "optimizer_step": int(self.scheduler_step),
                        "model_version": int(self.model_version),
                        "model_revision": int(self.model_revision),
                        "plan_revision": int(self.plan_revision),
                        "created_at": _now(),
                        "weights_bytes": int(wbytes),
                        "binding": {
                            "dataset_id": self.dataset_id, "dataset_revision": self.dataset_revision,
                            "plan_id": self.plan_id, "job_id": self.job_id,
                        },
                        "_weights": weights,
                    }
                    # Isolated evaluation / samples on a shadow copy of the pinned weights.
                    shadow = _shadow_from_weights(self.model, weights, requires_grad=False)
                    try:
                        eval_pt = self._evaluate_and_record(shadow, step=step, pin_id=pin_id, record_curve=False)
                        pins_list: list[dict[str, Any]] = []
                        if self.training_config.get("sample_prompts"):
                            # use shadow model version so sample bound to pinned snapshot
                            shadow.version = int(self.model_version)
                            pins_list = self._sample_and_record(shadow, step=step, record_curve=False, pin_id=pin_id)
                        pin_res["evaluation"] = copy.deepcopy(eval_pt)
                        pin_res["samples"] = copy.deepcopy(pins_list)
                    finally:
                        del shadow
                        gc.collect()
                    self.pins.append(pin_res)
                    self._bump_revision()
                    self._record_event("pin", {"pin_id": pin_id, "label": label_s, "step": step})
                    return {
                        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                        "job_id": self.job_id, "action": "pin",
                        "pin": self._pin_public(pin_res),
                        "state": self.state_payload(),
                    }
        finally:
            with self._state_lock:
                self._busy_op = None

    def _pin_public(self, p: Mapping[str, Any]) -> dict[str, Any]:
        out = {k: copy.deepcopy(v) for k, v in p.items() if not str(k).startswith("_")}
        eval_pt = out.get("evaluation")
        if isinstance(eval_pt, Mapping):
            out["validation_loss"] = eval_pt.get("loss")
            out["validation_perplexity"] = eval_pt.get("perplexity")
            out["noisy"] = bool(eval_pt.get("noisy"))
        return out

    def delete_pin(self, pin_id: Any) -> dict[str, Any]:
        with self._state_lock:
            if self._busy_op is not None or self.status == "running":
                raise _err("busy", "pause the training job before deleting a pin", status=409,
                           reason="job_running")
            found = None
            for p in self.pins:
                if p.get("pin_id") == pin_id:
                    found = p
                    break
            if found is None:
                raise _err("not_found", "pinned checkpoint was not found", status=404,
                           reason="pin_not_found", pin_id=pin_id)
            before = self._pin_public(found)
            found.pop("_weights", None)
            self.pins = [p for p in self.pins if p is not found]
            self._log_edit("delete_pin", before, None)
            self._bump_revision()
            self._record_event("delete_pin", {"pin_id": pin_id})
            return {
                "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                "job_id": self.job_id, "action": "delete_pin", "pin_id": pin_id,
                "state": self.state_payload(),
            }

    def compare_pins(self) -> dict[str, Any]:
        with self._state_lock:
            rows = []
            for p in sorted(self.pins, key=lambda x: (int(x.get("step", 0)), str(x.get("pin_id")))):
                pub = self._pin_public(p)
                rows.append({
                    "pin_id": pub.get("pin_id"), "label": pub.get("label"),
                    "step": pub.get("step"), "optimizer_step": pub.get("optimizer_step"),
                    "model_version": pub.get("model_version"),
                    "validation_loss": pub.get("validation_loss"),
                    "validation_perplexity": pub.get("validation_perplexity"),
                    "noisy": bool(pub.get("noisy")),
                    "evaluation": pub.get("evaluation"),
                    "samples": pub.get("samples"),
                    "weights_bytes": pub.get("weights_bytes"),
                })
            return {
                "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                "job_id": self.job_id, "action": "compare_pins",
                "comparison": rows,
                "count": len(rows),
                "labels": {
                    "comparison": "each pinned checkpoint was evaluated on the same isolated held-out validation rows and fixed prompts at pin time; values are bound to the recorded step/model version",
                    "sampled": "continuations are deterministic local samples, not evidence of generalization",
                    "noisy": "small held-out token counts are marked noisy",
                },
            }

    # ------------------------------------------------------------- state payload
    def state_payload(self) -> dict[str, Any]:
        sess = self.opt_session
        try:
            opt_state = self._optimizer_state_summary() if sess is not None else {"available": False}
        except Exception:
            opt_state = {"available": False}
        accum_count = 0
        accum_target = int(self.optimizer_config.get("accumulation_steps", 1))
        scheduler_preview = None
        try:
            if sess is not None:
                accum_count = len(sess.microbatches)
                accum_target = int(sess.config.get("accumulation_steps", 1))
                scheduler_preview = OPTMOD.schedule_multiplier(sess.config["schedule"], int(sess.global_step))
        except Exception:
            pass
        return {
            "ok": True,
            "schema": FIT_SCHEMA,
            "version": FIT_VERSION,
            "job_id": self.job_id,
            "name": self._named(),
            "revision": int(self.revision),
            "status": self.status,
            "stop_reason": self.stop_reason,
            "last_run_reason": self.last_run_reason,
            "error": copy.deepcopy(self.error),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "paused_at": self.paused_at,
            "completed_at": self.completed_at,
            "cancelled_at": self.cancelled_at,
            "failed_at": self.failed_at,
            "resources_released": bool(self.resources_released),
            "binding": {
                "job_id": self.job_id,
                "model_revision": int(self.model_revision),
                "model_version": int(self.model_version),
                "model_id": self.model_id,
                "optimizer_session_id": self.opt_session_id,
                "tokenizer_fingerprint": self.tokenizer_fingerprint,
                "plan_id": self.plan_id,
                "plan_revision": int(self.plan_revision),
                "binding_fingerprint": self.binding_fingerprint,
                "dataset_id": self.dataset_id,
                "dataset_revision": int(self.dataset_revision),
                "live_fingerprint": self.live_fingerprint,
            },
            "optimizer_config": copy.deepcopy(sess.config if sess is not None else self.optimizer_config),
            "training_config": copy.deepcopy(self.training_config),
            "optimizer": opt_state,
            "groups": copy.deepcopy(sess.groups) if sess is not None else [],
            "progress": {
                "updates_completed": int(self.updates_completed),
                "scheduler_step": int(sess.global_step if sess is not None else self.scheduler_step),
                "scheduler_preview": copy.deepcopy(scheduler_preview),
                "batches_used": int(self.batches_used),
                "batch_seq": int(self.batch_seq),
                "tokens_used": int(self.tokens_used),
                "seconds_used": float(self.seconds_used),
                "accumulated_microbatches": int(accum_count),
                "accumulation_steps": int(accum_target),
                "ready_for_update": bool(accum_count >= accum_target and accum_count > 0 and self.status == "paused"),
                "running": bool(self.status == "running" and self._thread is not None),
                "busy_op": self._busy_op if self._thread is not None else None,
                "goal_updates": self._goal_updates,
            },
            "budget": self._budget_public(),
            "early_stopping": {
                "target_loss": self.training_config.get("target_loss"),
                "target_metric": self.training_config.get("target_metric"),
                "early_stop_patience": self.training_config.get("early_stop_patience"),
                "early_stop_min_delta": self.training_config.get("early_stop_min_delta"),
                "best_loss": self.best_loss,
                "best_step": self.best_step,
                "best_metric": self.best_metric,
                "bad_validations": int(self.bad_validations),
            },
            "validation_status": copy.deepcopy(self.validation_status),
            "raw_points": copy.deepcopy(self.raw_points),
            "validation_points": copy.deepcopy(self.validation_points),
            "batch_log": copy.deepcopy(self.batch_log[-200:]),
            "detailed_steps": copy.deepcopy(self.detailed_steps),
            "samples": copy.deepcopy(self.samples),
            "pins": [self._pin_public(p) for p in self.pins],
            "edit_log": copy.deepcopy(self.edit_log),
            "events": copy.deepcopy(self.events),
            "nonfinite_events": copy.deepcopy(self.nonfinite_events),
            "memory": self._memory_public(),
            "threads": self._threads_public(),
            "reset_choices": copy.deepcopy(RESET_CHOICES),
            "labels": {
                "authoritative": SOURCE_LABELS["authoritative"],
                "true_execution": SOURCE_LABELS["true_execution"],
                "derived": SOURCE_LABELS["derived"],
                "sampled": SOURCE_LABELS["sampled"],
                "isolated_validation": SOURCE_LABELS["isolated_validation"],
                "training_status": (
                    "locally trained at least one committed optimizer update; this is small-corpus local training, not a pretrained model"
                    if self.updates_completed > 0 else "no local training updates committed in this job"
                ),
            },
            "source_labels": copy.deepcopy(SOURCE_LABELS),
        }

    def serializable_state(self, *, include_tensor_data: bool = False) -> dict[str, Any]:
        """JSON-safe state for ticket 47 checkpoints (plus optional base64 tensors)."""
        sess = self.opt_session
        plan_state = None
        try:
            plan_state = self.batch_store.state_json(self.plan_id).get("state")
        except Exception:
            plan_state = None
        opt_ns: dict[str, Any] = {"available": sess is not None}
        tensors: dict[str, Any] = {}
        if sess is not None:
            opt_ns.update({
                "session_id": sess.session_id,
                "config": copy.deepcopy(sess.config),
                "groups": copy.deepcopy(sess.groups),
                "global_step": int(sess.global_step),
                "param_steps": copy.deepcopy(sess.param_steps),
                "revision": int(sess.revision),
                "accum_denominator": float(sess.accum_denominator),
                "microbatches": copy.deepcopy(sess.microbatches),
                "state_tensor_names": {
                    kind: sorted(sess.state[kind].keys())
                    for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq")
                },
                "last_update_summary": copy.deepcopy((sess.last_update or {}).get("summary")) if isinstance(sess.last_update, Mapping) else None,
                "state_bytes": int(sess._state_bytes()),
            })
            if include_tensor_data:
                for kind in ("weights", "momentum", "exp_avg", "exp_avg_sq"):
                    for can, t in (sess.state[kind] or {}).items():
                        tensors[f"optimizer.{kind}.{can}"] = _tensor_b64(t)
                for can, rec in (sess.accum or {}).items():
                    if isinstance(rec.get("sum"), torch.Tensor):
                        tensors[f"optimizer.accum.{can}"] = _tensor_b64(rec["sum"])
        if include_tensor_data:
            for name, t in (self.model.W or {}).items():
                if isinstance(t, torch.Tensor):
                    tensors[f"model.{name}"] = _tensor_b64(t)
            if self.initial_weights:
                for name, t in self.initial_weights.items():
                    if isinstance(t, torch.Tensor):
                        tensors[f"initial_weights.{name}"] = _tensor_b64(t)
            for p in self.pins:
                w = p.get("_weights") or {}
                for name, t in w.items():
                    if isinstance(t, torch.Tensor):
                        tensors[f"pin.{p.get('pin_id')}.{name}"] = _tensor_b64(t)
        state = {
            "ok": True,
            "schema": FIT_STATE_SCHEMA,
            "version": FIT_STATE_VERSION,
            "exported_at": _now(),
            "job": self.state_payload(),
            "optimizer": opt_ns,
            "scheduler": {
                "step": int(sess.global_step if sess is not None else self.scheduler_step),
                "schedule": copy.deepcopy(sess.config["schedule"] if sess is not None else None),
                "next_preview": copy.deepcopy(OPTMOD.schedule_multiplier(sess.config["schedule"], int(sess.global_step))
                                              if sess is not None else None),
            },
            "batch_plan_state": copy.deepcopy(plan_state),
            "counters": {
                "updates_completed": int(self.updates_completed),
                "batches_used": int(self.batches_used),
                "tokens_used": int(self.tokens_used),
                "seconds_used": float(self.seconds_used),
                "batch_seq": int(self.batch_seq),
                "dropout_seed_formula": "seed * 1315423911 + batch_seq * 2654435761 (mod 2^63)",
                "dropout_seed_next": int(((int(self.training_config.get("seed", 42)) * 1315423911
                                           + int(self.batch_seq + 1) * 2654435761) & ((1 << 63) - 1))),
            },
            "rng": {
                "cpu_rng_state_hex": _cpu_rng_state_hex(),
                "training_uses_global_rng": False,
                "note": "training uses deterministic local seeds and explicit BatchStore SplitMix64 states; global CPU RNG state is captured for completeness",
            },
            "initial_untrained": bool(self.initial_untrained),
            "memory": self._memory_public(),
            "tensor_data_included": bool(include_tensor_data),
            "labels": {
                "checkpoint_handoff": "contains every serializable ingredient needed by ticket 47: weights, alias-preserving model tensors, optimizer groups/moments/param steps, scheduler step, batch plan cursor/generators, counters and metrics; no Python pickles or arbitrary code",
            },
        }
        if include_tensor_data:
            state["tensors"] = tensors
        return state


class FitManager:
    """Per-workspace training-job registry (isolated jobs; bounded terminal history)."""

    def __init__(self, *, max_jobs: int = MAX_JOBS):
        self.max_jobs = int(max_jobs)
        self.jobs: dict[str, FitJob] = {}
        self._lock = threading.RLock()

    def _prune(self) -> None:
        if len(self.jobs) <= self.max_jobs:
            return
        terminal = [j for j in self.jobs.values() if j.status in ("completed", "cancelled", "failed")]
        terminal.sort(key=lambda j: j.updated_at)
        while len(self.jobs) > self.max_jobs and terminal:
            old = terminal.pop(0)
            self.jobs.pop(old.job_id, None)

    def jobs_public(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for j in self.jobs.values():
                out.append({
                    "job_id": j.job_id, "name": j._named(), "status": j.status,
                    "stop_reason": j.stop_reason, "created_at": j.created_at,
                    "updated_at": j.updated_at,
                    "progress": {
                        "updates_completed": j.updates_completed,
                        "scheduler_step": j.scheduler_step,
                        "batches_used": j.batches_used,
                        "tokens_used": j.tokens_used,
                        "accumulated_microbatches": len(getattr(j.opt_session, "microbatches", []) or []) if j.opt_session is not None else 0,
                    },
                    "binding": {
                        "model_revision": j.model_revision, "model_version": j.model_version,
                        "plan_id": j.plan_id, "plan_revision": j.plan_revision,
                        "dataset_id": j.dataset_id, "dataset_revision": j.dataset_revision,
                    },
                })
            out.sort(key=lambda r: float(r.get("created_at") or 0), reverse=True)
            return out

    def get(self, job_id: Any) -> FitJob:
        if not isinstance(job_id, str) or not job_id:
            raise _err("invalid_request", "job_id must be a non-empty string", reason="missing_field",
                       field="job_id")
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise _err("not_found", f"unknown training job {job_id!r}", status=404,
                           reason="job_not_found", job_id=job_id)
            return job

    def start(self, body: Mapping[str, Any], *, model: Any, tok: Any, live_session: Any = None,
              model_revision: int, model_id: str | None, model_info: Mapping[str, Any] | None,
              corpus_store: Any, vocab_store: Any, batch_store: Any,
              optimizer_manager: Any, runtime: Any = None, model_lock: Any = None) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        unknown = sorted(str(k) for k in body.keys() if str(k) not in START_FIELDS)
        if unknown:
            raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                       reason="unknown_field", fields=unknown, allowed=sorted(START_FIELDS))
        if model is None or tok is None:
            raise _err("model_unloaded", "load a model and tokenizer before starting a training job",
                       status=409, reason="model_unloaded")
        ok, why = BACKMOD._supports_backward(model)
        if not ok or OPTMOD._supports_optimizer(model)[0] is not True:
            raise _err("training_unsupported",
                       f"training jobs require a supported dense causal decoder model (got {type(model).__name__})",
                       status=409, reason=why or "unsupported_model", architecture=type(model).__name__,
                       supported_architectures=["glassbox_decoder"])
        if int(getattr(tok, "size", 0) or 0) > int(getattr(model, "V", 0) or 0):
            raise _err("model_tokenizer_mismatch",
                       f"active tokenizer size {getattr(tok, 'size', 0)} exceeds model vocabulary {getattr(model, 'V', 0)}",
                       status=409, reason="tokenizer_model_mismatch")
        with self._lock:
            active_jobs = [j for j in self.jobs.values() if j.status in ("paused", "running")]
            if active_jobs:
                cur = active_jobs[0]
                raise _err("job_exists",
                           f"training job {cur.job_id} is still {cur.status} in this workspace; cancel it before starting another",
                           status=409, reason="job_exists", active_job_id=cur.job_id,
                           job_status=cur.status, hint="cancel the paused/running job first")
            # Parse configs before touching stores.
            opt_cfg = _opt_config_from_body(body)
            training_raw: dict[str, Any] = {}
            if isinstance(body.get("training"), Mapping):
                training_raw.update(copy.deepcopy(dict(body["training"])))
            elif body.get("training") is not None:
                raise _err("invalid_request", "training must be an object", reason="invalid_config", field="training")
            for k in TOP_LEVEL_TRAINING_FIELDS:
                if k in body and k not in ("sample_prompts",):
                    training_raw[k] = body[k]
            if "sample_prompts" in body:
                training_raw["sample_prompts"] = body["sample_prompts"]
            training_cfg = _validate_training_config(training_raw)
            active = {
                "tok": tok, "model_id": model_id, "model_revision": int(model_revision),
                "model_vocab_size": int(getattr(model, "V", 0) or 0),
                "model_info": dict(model_info or {}),
            }
            plan_id = body.get("plan_id")
            plan = None
            if plan_id is not None:
                if not isinstance(plan_id, str) or not plan_id.strip():
                    raise _err("invalid_request", "plan_id must be a non-empty string", reason="invalid_request",
                               field="plan_id")
                try:
                    plan = batch_store.view_plan(plan_id, corpus_store, vocab_store, active)
                except BATCHMOD.BatchError as exc:
                    raise _err(exc.code, exc.message, status=exc.status,
                               **copy.deepcopy(exc.details)) from None
                exp = body.get("expected_plan_revision")
                if exp is not None:
                    if not _is_int(exp) or int(exp) < 0:
                        raise _err("invalid_request", "expected_plan_revision must be a non-negative integer",
                                   reason="invalid_config", field="expected_plan_revision")
                    if int(plan.get("revision", 0)) != int(exp):
                        raise _err("stale", f"batch plan revision changed: expected {exp}, current {plan.get('revision')}",
                                   status=409, reason="plan_revision_changed",
                                   expected_plan_revision=int(exp), current_plan_revision=int(plan.get("revision", 0)))
                if plan.get("stale") or not plan.get("preview"):
                    raise _err("stale", "batch plan is stale and cannot be used for training", status=409,
                               reason="plan_stale", stale_reasons=copy.deepcopy(plan.get("stale_reasons") or []))
            else:
                dataset_id = body.get("dataset_id")
                if not isinstance(dataset_id, str) or not dataset_id.strip():
                    raise _err("invalid_request", "dataset_id or plan_id is required", reason="missing_field",
                               field="dataset_id")
                # Resolve current dataset revision if omitted.
                ds_rev = body.get("expected_revision")
                if ds_rev is None:
                    try:
                        st = corpus_store.state()
                        found = next((d for d in st.get("datasets") or [] if d.get("id") == dataset_id), None)
                    except CORPUSMOD.CorpusError as exc:
                        raise _err(exc.code, exc.message, status=exc.status,
                                   **copy.deepcopy(exc.details)) from None
                    if found is None:
                        raise _err("not_found", f"unknown corpus dataset {dataset_id!r}", status=404,
                                   reason="dataset_not_found", dataset_id=dataset_id)
                    ds_rev = int(found.get("revision", 0))
                if not _is_int(ds_rev) or int(ds_rev) < 0:
                    raise _err("invalid_request", "expected_revision must be a non-negative integer",
                               reason="invalid_config", field="expected_revision")
                batch_cfg_raw = body.get("batch_config")
                if batch_cfg_raw is not None and not isinstance(batch_cfg_raw, Mapping):
                    raise _err("invalid_request", "batch_config must be an object", reason="invalid_config",
                               field="batch_config")
                batch_cfg = copy.deepcopy(DEFAULT_BATCH_CONFIG)
                batch_cfg["seed"] = int(training_cfg.get("seed", 42))
                if isinstance(batch_cfg_raw, Mapping):
                    batch_cfg.update(copy.deepcopy(dict(batch_cfg_raw)))
                try:
                    plan = batch_store.create_plan(
                        corpus_store, vocab_store,
                        {
                            "dataset_id": dataset_id,
                            "expected_revision": int(ds_rev),
                            "tokenizer": {"source": "active"},
                            "config": batch_cfg,
                        },
                        active,
                    )
                except BATCHMOD.BatchError as exc:
                    raise _err(exc.code, exc.message, status=exc.status,
                               **copy.deepcopy(exc.details)) from None
            # Validate tokenizer/plan binding consistency.
            ds_binding = (plan.get("binding") or {}).get("dataset") or {}
            tok_binding = (plan.get("binding") or {}).get("tokenizer") or {}
            try:
                active_tok_fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
            except Exception:
                active_tok_fp = None
            if tok_binding.get("fingerprint") is not None and str(tok_binding.get("fingerprint")) != str(active_tok_fp):
                raise _err("tokenizer_model_mismatch",
                           "batch plan tokenizer does not match the active model tokenizer; create a new plan against the active tokenizer",
                           status=409, reason="tokenizer_model_mismatch",
                           plan_tokenizer_fingerprint=tok_binding.get("fingerprint"),
                           active_tokenizer_fingerprint=active_tok_fp)
            dataset_id = str(body.get("dataset_id") or ds_binding.get("dataset_id") or "")
            if not dataset_id:
                raise _err("invalid_request", "plan binding is missing dataset_id", reason="invalid_plan_binding")
            dataset_revision = int(ds_binding.get("dataset_revision", body.get("expected_revision") or 0))
            plan_id = str(plan.get("plan_id"))
            plan_revision = int(plan.get("revision", 0))
            plan_config = copy.deepcopy(plan.get("config") or DEFAULT_BATCH_CONFIG)
            plan_binding = copy.deepcopy(plan.get("binding") or {})
            binding_fp = str(plan.get("binding_fingerprint") or "")
            initial_untrained = bool(
                _initial_model_is_untrained(model, model_info)
            )
            job_id = _new_job_id()
            # Capture initial weights and create job (optimizer session created inside).
            job = FitJob(
                job_id=job_id, body_named=body.get("name") if isinstance(body.get("name"), str) else None,
                model=model, tok=tok, live_session=live_session,
                model_revision=int(model_revision), model_id=model_id,
                model_info=dict(model_info or {}),
                corpus_store=corpus_store, vocab_store=vocab_store, batch_store=batch_store,
                optimizer_manager=optimizer_manager, runtime=runtime, model_lock=model_lock,
                plan_id=plan_id, plan_revision=plan_revision,
                plan_config=plan_config, plan_binding=plan_binding,
                binding_fingerprint=binding_fp, dataset_id=dataset_id,
                dataset_revision=dataset_revision, optimizer_config=opt_cfg,
                training_config=training_cfg, initial_weights={}, initial_untrained=initial_untrained,
            )
            # Initial isolated validation + fixed-prompt samples at step 0.
            with job._state_lock:
                with job.model_lock:
                    try:
                        job._evaluate_and_record(model, step=0)
                        if training_cfg.get("sample_prompts"):
                            job._sample_and_record(model, step=0)
                    except Exception as exc:
                        try:
                            job._release_holdings("start_failed")
                        except Exception:
                            pass
                        if isinstance(exc, FitError):
                            raise
                        if isinstance(exc, LOSSMOD.LossError):
                            raise _err(exc.code, exc.message, status=exc.status,
                                       **copy.deepcopy(exc.details)) from None
                        if isinstance(exc, CORPUSMOD.CorpusError):
                            raise _err(exc.code, exc.message, status=exc.status,
                                       **copy.deepcopy(exc.details)) from None
                        raise _err("start_failed", f"could not initialize training job: {type(exc).__name__}: {exc}",
                                   status=500, reason="start_failed") from None
                job._bump_revision()
            self.jobs[job_id] = job
            self._prune()
            return {
                "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
                "job_id": job_id, "created": True,
                "state": job.state_payload(),
            }

    def release_workspace(self, reason: str = "workspace_closed", *, wait: bool = False) -> int:
        with self._lock:
            jobs = list(self.jobs.values())
        count = 0
        for job in jobs:
            if job.status not in ("cancelled", "failed"):
                job._request_release(reason)
                count += 1
            if wait:
                try:
                    job.cancel(reason)
                except Exception:
                    pass
        if wait:
            with self._lock:
                self.jobs.clear()
        return count


def _initial_model_is_untrained(model: Any, model_info: Mapping[str, Any] | None) -> bool:
    prov = getattr(model, "fit_provenance", None)
    if isinstance(prov, Mapping) and int(prov.get("updates") or 0) > 0:
        return False
    info = dict(model_info or {})
    if info.get("untrained"):
        return True
    if isinstance(info.get("builder"), Mapping):
        return True
    return False


def environment_state(*, model: Any, tok: Any, model_revision: int, model_id: str | None,
                      model_info: Mapping[str, Any] | None, corpus_store: Any = None,
                      vocab_store: Any = None, batch_store: Any = None,
                      fit_manager: FitManager | None = None,
                      optimizer_manager: Any = None) -> dict[str, Any]:
    """State/capability endpoint payload for the Training fit workbench."""
    base: dict[str, Any] = {
        "ok": True, "schema": FIT_SCHEMA, "version": FIT_VERSION,
        "limits": {
            "max_jobs": int(MAX_JOBS),
            "max_raw_points": int(MAX_RAW_POINTS),
            "max_batch_log": int(MAX_BATCH_LOG),
            "max_samples": int(MAX_SAMPLES),
            "max_detail_steps": int(MAX_DETAIL_STEPS),
            "max_pins": int(MAX_PINS),
            "max_prompts": MAX_PROMPTS,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_steps_per_run": MAX_STEPS_PER_RUN,
            "job_ttl_seconds": JOB_TTL_SECONDS,
            "noisy_token_threshold": NOISY_TOKEN_THRESHOLD,
            "default_memory_limit_bytes": int(DEFAULT_MEMORY_MB) * 1024 * 1024,
        },
        "default_optimizer_config": copy.deepcopy(OPTMOD.DEFAULT_CONFIG),
        "default_training_config": copy.deepcopy(DEFAULT_TRAINING_CONFIG),
        "default_batch_config": copy.deepcopy(DEFAULT_BATCH_CONFIG),
        "reset_choices": copy.deepcopy(RESET_CHOICES),
        "source_labels": copy.deepcopy(SOURCE_LABELS),
        "labels": {
            "authoritative": SOURCE_LABELS["authoritative"],
            "true_execution": SOURCE_LABELS["true_execution"],
            "derived": SOURCE_LABELS["derived"],
            "sampled": SOURCE_LABELS["sampled"],
            "isolated_validation": SOURCE_LABELS["isolated_validation"],
            "paused_edits": SOURCE_LABELS["paused_edits"],
        },
    }
    if model is None or tok is None:
        base.update({
            "available": False, "reason": "model_unloaded", "model": None, "tokenizer": None,
            "binding": {}, "jobs": fit_manager.jobs_public() if fit_manager is not None else [],
        })
        return base
    ok, why = BACKMOD._supports_backward(model)
    opt_ok, opt_why = OPTMOD._supports_optimizer(model)
    supported = bool(ok and opt_ok)
    base["supported"] = supported
    if not supported:
        base["supported_reason"] = why or opt_why or "unsupported_model"
    try:
        meta = OPTMOD._build_model_meta(model)
        tok_fp = None
        try:
            tok_fp = BATCHMOD._active_tokenizer_fingerprint(tok)[0]
        except Exception:
            tok_fp = None
        prov = getattr(model, "fit_provenance", None)
        base.update({
            "available": supported,
            "reason": None if supported else base.get("supported_reason"),
            "model": {
                "architecture": getattr(model, "adapter_id", type(model).__name__),
                "family": getattr(model, "family", None),
                "d_model": int(getattr(model, "d", 0) or 0),
                "layers": int(getattr(model, "L", 0) or 0),
                "vocab_size": int(getattr(model, "V", 0) or 0),
                "param_groups": len(meta["groups"]),
                "numel": int(sum(g["numel"] for g in meta["groups"])),
                "weights_bytes": _weights_bytes(model.W),
                "tied_embeddings": bool(meta["tied_shared"]),
                "training_status": (
                    "locally_trained" if isinstance(prov, Mapping) and int(prov.get("updates") or 0) > 0
                    else ("untrained" if _initial_model_is_untrained(model, model_info) else "pretrained_or_unknown")
                ),
                "fit_provenance": copy.deepcopy(dict(prov)) if isinstance(prov, Mapping) else None,
            },
            "tokenizer": {"fingerprint": tok_fp, "size": int(getattr(tok, "size", 0) or 0)},
            "binding": {
                "model_revision": int(model_revision), "model_id": model_id,
                "model_version": int(getattr(model, "version", 0) or 0),
                "live_fingerprint": BACKMOD._live_weights_fingerprint(model),
                "tokenizer_fingerprint": tok_fp,
            },
            "groups": [
                {k: copy.deepcopy(g[k]) for k in ("canonical", "aliases", "shape", "numel", "layer", "kind", "shared", "tied_shared", "bytes")}
                for g in meta["groups"]
            ],
            "jobs": fit_manager.jobs_public() if fit_manager is not None else [],
            "labels": {
                **base.get("labels", {}),
                "authoritative": SOURCE_LABELS["authoritative"],
                "true_execution": SOURCE_LABELS["true_execution"],
                "derived": SOURCE_LABELS["derived"],
                "sampled": SOURCE_LABELS["sampled"],
                "isolated_validation": SOURCE_LABELS["isolated_validation"],
                "paused_edits": SOURCE_LABELS["paused_edits"],
                "training_status": (
                    "locally trained locally on a small corpus; not a pretrained general model"
                    if isinstance(prov, Mapping) and int(prov.get("updates") or 0) > 0
                    else "model has no committed local training updates recorded"
                ),
            },
            "datasets": _dataset_summaries(corpus_store),
            "plans": _plan_summaries(batch_store, corpus_store, vocab_store, tok, model_id, model_revision, model_info),
        })
    except Exception as exc:
        base.update({"available": False, "reason": "environment_error",
                     "error": {"code": "environment_error", "message": f"{type(exc).__name__}: {exc}", "details": {}}})
    return base


def _dataset_summaries(corpus_store: Any) -> list[dict[str, Any]]:
    if corpus_store is None:
        return []
    try:
        st = corpus_store.state()
        return [
            {k: copy.deepcopy(d.get(k)) for k in (
                "id", "name", "revision", "included_rows", "split_ready", "split_stale", "split_counts",
                "fingerprint",
            )}
            for d in (st.get("datasets") or [])
        ]
    except Exception:
        return []


def _plan_summaries(batch_store: Any, corpus_store: Any, vocab_store: Any, tok: Any,
                    model_id: str | None, model_revision: int, model_info: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if batch_store is None:
        return []
    try:
        active = {
            "tok": tok, "model_id": model_id, "model_revision": int(model_revision),
            "model_vocab_size": int(getattr(tok, "size", 0) or 0),
            "model_info": dict(model_info or {}),
        }
        st = batch_store.state(active, vocab_store)
        out = []
        for p in st.get("plans") or []:
            out.append({
                "plan_id": p.get("plan_id"), "revision": p.get("revision"),
                "dataset_id": (p.get("binding") or {}).get("dataset", {}).get("dataset_id") if isinstance(p.get("binding"), Mapping) else p.get("dataset_id"),
                "binding_fingerprint": p.get("binding_fingerprint"),
                "stale": bool(p.get("stale")),
                "stale_reasons": copy.deepcopy(p.get("stale_reasons") or []),
                "config": copy.deepcopy(p.get("config") or {}),
                "cursor": copy.deepcopy(p.get("cursor") or {}),
            })
        return out
    except Exception:
        return []


__all__ = [
    "FIT_SCHEMA", "FIT_VERSION", "FIT_STATE_SCHEMA", "FIT_STATE_VERSION",
    "FitError", "FitJob", "FitManager", "environment_state",
    "DEFAULT_TRAINING_CONFIG", "DEFAULT_BATCH_CONFIG", "RESET_CHOICES",
    "SOURCE_LABELS",
]
