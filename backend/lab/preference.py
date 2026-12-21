"""Ticket 50 · Preference learning (DPO), pairwise reward head and bounded on-policy demo.

Authoritative numerical work is performed in Python/PyTorch on the active
workspace model and immutable owner-private snapshots:

* local chosen/rejected preference rows come from ticket 40's workspace
  CorpusStore (train rows for fitting, validation/test rows for held-out
  evaluation only),
* response-only masks are built from explicit prompt/response tokenization
  (prefix/template tokens are never scored; EOS is part of the response),
* a frozen reference policy snapshot is stored as safe float32 safetensors
  below the workspace and verified unchanged after every update together with
  ticket 49's immutable base snapshot,
* DPO with editable beta returns token log-probabilities, sequence sums,
  policy/reference margins, logistic loss and per-branch gradient signs,
* policy updates reuse ticket 49 trainable selection / LoRA bindings, frozen
  base checks and ticket 45 pure SGD/AdamW update math,
* an optional linear pairwise scalar reward head is trained/evaluated
  separately over mean-pooled response hidden states,
* a tiny bounded on-policy demonstration samples completions with a local
  seeded generator, computes built-in deterministic rewards, group-mean
  baseline, advantages, policy log-probabilities, a k3 reference-KL estimate
  and one real optimizer update per step, tracking entropy/reward/held-out
  accuracy and collapse warnings.

No private row/prompt/completion text is written to history, stores or the
final-test ledger.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import adapt as ADAPTMOD
from . import corpus as CORPUSMOD
from . import evaluation as EVALMOD
from . import optimizer as OPTMOD
from . import workspace as WSMOD

PREF_SCHEMA = "glassbox.v2.preference"
PREF_VERSION = 1
REFERENCE_SCHEMA = "glassbox.v2.preference-reference"
REFERENCE_VERSION = 1
HEAD_SCHEMA = "glassbox.v2.preference-reward-head"
HEAD_VERSION = 1

MAX_PAIRS = 8
MAX_EVAL_PAIRS = 32
MAX_TRAIN_STEPS = 8
MAX_ONPOLICY_STEPS = 4
MAX_GROUP_SIZE = 8
MAX_NEW_TOKENS = 32
MAX_PROMPT_CHARS = 2000
MAX_SEQ_TOKENS = 512
MAX_HISTORY = 64
MAX_TIMELINE = 64
MAX_BETA = 10.0
DEFAULT_BETA = 0.1
DEFAULT_MAX_NEW = 8
DEFAULT_GROUP = 4
DEFAULT_TARGET_TOKENS = 6
DEFAULT_KL_COEF = 0.1
DEFAULT_REWARD_FN = "target_length"
REFERENCE_PROMPT_TEMPLATE = "Prompt:\n{prompt}\n\nResponse:\n"
REFERENCE_EMPTY_PROMPT_TEMPLATE = "Response:\n"

REWARD_FUNCTIONS: dict[str, dict[str, Any]] = {
    "target_length": {
        "label": "Target length",
        "formula": "1 / (1 + |generated_content_tokens - target_tokens|) in (0, 1]",
        "params": ["target_tokens"],
        "definition": "Deterministic built-in reward over generated non-EOS token count; prefers a target length.",
    },
    "distinct_tokens": {
        "label": "Distinct tokens",
        "formula": "unique(generated_content_tokens) / len(generated_content_tokens); 0 for empty content",
        "params": [],
        "definition": "Deterministic built-in diversity reward in [0, 1] over generated non-EOS tokens.",
    },
    "no_repeat_trigram": {
        "label": "Distinct trigram ratio",
        "formula": "unique(generated_token_trigrams) / total_trigrams; 1 for fewer than 3 tokens",
        "params": [],
        "definition": "Deterministic built-in repetition penalty in [0, 1] over generated token ids (excluding EOS).",
    },
    "no_prompt_echo": {
        "label": "Avoid prompt echo",
        "formula": "1 - |set(generated_tokens) ∩ set(prompt_tokens)| / len(generated_tokens); 0 for empty content",
        "params": [],
        "definition": "Deterministic built-in reward in [0, 1] penalizing reusing prompt token ids.",
    },
}

LABELS = {
    "authoritative": "token log-probabilities, sequence sums, margins, DPO loss, gradients, optimizer updates, reward-head math, sampled policy log-probs, KL estimates, entropy, held-out metrics and frozen-byte checks are computed in Python/PyTorch",
    "response_only": "response-only mask is authoritative: only continuation tokens (including EOS when present) are scored; prompt/template prefix tokens have mask 0 and no log-probability term",
    "reference": "the frozen reference policy is an immutable owner-private float32 snapshot loaded into a private shadow model; its tensor digest and ticket-49 base snapshot are verified unchanged before/after updates",
    "derived": "margins, margins differences, logistic losses, gradient signs, reward means/baselines/advantages, entropies, warnings and held-out accuracies are derived from authoritative forwards; built-in rewards are deterministic functions of generated token ids",
    "sampled": "on-policy completions are seeded local samples from the current policy (temperature scaling, stop at EOS or max_new_tokens); they are samples, not ground truth or preferences",
    "estimator": "tiny on-policy demo uses a GRPO-style group-mean baseline (including the sample), full-sequence REINFORCE log-probability term and a token-mean k3 reference-KL estimate exp(r)-r-1 with r=log pi_ref - log pi_policy; finite-group/single-sample assumptions are labelled; this is a bounded demonstration, not a production RLHF estimator",
    "heldout": "held-out preference accuracy uses only CorpusStore validation/test rows via ticket 48 evaluation_rows; validation is tuning evidence and an explicit confirmed test is appended to ticket 48's owner-private final-test ledger",
    "privacy": "preview responses show local workspace tokens for inspection; history, persisted meta and final-test ledger entries store numeric/binding provenance only (no private text)",
    "v1": "preference endpoints are additive; v1 /api/train and all earlier workbench routes/state remain untouched when this feature is inactive",
}

_REF_META_FILE = "reference.json"
_REF_DATA_FILE = "reference.safetensors"
_HEAD_META_FILE = "reward_head.json"
_HEAD_DATA_FILE = "reward_head.safetensors"
_NAME_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PreferenceError(Exception):
    """Structured preference-learning error (never contains private row text)."""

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
         **details: Any) -> PreferenceError:
    return PreferenceError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _tensor_map_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().to("cpu", torch.float32).contiguous()
        h.update(str(k).encode("utf-8"))
        h.update(str(tuple(int(x) for x in t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def _canonical_copy_from_model(model: Any) -> dict[str, torch.Tensor]:
    _, groups, _ = ADAPTMOD._canonical_groups(model)
    out: dict[str, torch.Tensor] = {}
    for g in groups:
        can = str(g["canonical"])
        out[can] = model.W[can].detach().to("cpu", torch.float32).contiguous().clone()
    return out


def _check_prob(v: Any, field: str) -> float:
    x = _finite_float(v)
    if x is None or x <= 0 or x > MAX_BETA:
        raise _err("invalid_request", f"{field} must be finite in (0, {MAX_BETA}]",
                   reason="invalid_config", field=field)
    return float(x)


def _check_nonneg(v: Any, field: str, max_v: float = 10.0) -> float:
    x = _finite_float(v)
    if x is None or x < 0 or x > max_v:
        raise _err("invalid_request", f"{field} must be finite in [0, {max_v}]",
                   reason="invalid_config", field=field)
    return float(x)


def _check_positive_int(v: Any, field: str, lo: int, hi: int) -> int:
    if not _is_int(v) or int(v) < lo or int(v) > hi:
        raise _err("invalid_request", f"{field} must be an integer in [{lo}, {hi}]",
                   reason="invalid_config", field=field)
    return int(v)


def _check_choice(v: Any, field: str, allowed: Sequence[str], default: str) -> str:
    if v is None:
        return default
    if not isinstance(v, str) or v not in allowed:
        raise _err("invalid_request", f"{field} must be one of {list(allowed)}",
                   reason="invalid_config", field=field)
    return v


# --------------------------------------------------------------------- storage
class PreferenceStore:
    """Owner-private reference snapshot and reward-head storage."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.root = self.workspace_dir / "preference"
        self._ensure_root()

    def _ensure_root(self, *, create: bool = True) -> None:
        for p in (self.root,):
            if p.is_symlink():
                raise _err("unsafe_path", "preference storage must not be a symlink",
                           status=409, reason="unsafe_path")
            if create:
                try:
                    p.mkdir(parents=True, exist_ok=True)
                    os.chmod(p, 0o700)
                except Exception:
                    raise _err("write_failed", "could not create preference storage", status=500,
                               reason="storage_failed") from None
        try:
            ws_r = self.workspace_dir.resolve()
            root_r = self.root.resolve()
        except Exception:
            raise _err("unsafe_path", "cannot resolve preference storage", status=409,
                       reason="unsafe_path") from None
        if root_r != ws_r and ws_r not in root_r.parents:
            raise _err("unsafe_path", "preference storage escaped workspace", status=409,
                       reason="unsafe_path")

    def _write_meta(self, name: str, obj: Mapping[str, Any]) -> None:
        self._ensure_root()
        p = self.root / name
        if p.is_symlink():
            raise _err("unsafe_path", "preference metadata path is a symlink", status=409,
                       reason="unsafe_path")
        WSMOD._atomic_write(p, json.dumps(dict(obj), ensure_ascii=True, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode("utf-8"),
                           mode=0o600)

    def _read_meta(self, name: str) -> dict[str, Any] | None:
        self._ensure_root(create=False)
        p = self.root / name
        if p.is_symlink() or not p.is_file():
            return None
        try:
            obj = json.loads(p.read_text(encoding="utf-8"),
                             parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception as exc:
            raise _err("corrupt_preference_data", f"preference metadata could not be parsed: {type(exc).__name__}",
                       status=409, reason="invalid_json") from None
        if not isinstance(obj, dict):
            raise _err("corrupt_preference_data", "preference metadata is not an object", status=409,
                       reason="invalid_json")
        return obj

    def save_reference(self, meta: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        self._ensure_root()
        safe = {str(k): v.detach().to("cpu", torch.float32).contiguous() for k, v in sorted(tensors.items())}
        sha = ADAPTMOD._save_safetensors_atomic(self.root / _REF_DATA_FILE, safe)
        out = {**dict(meta), "schema": REFERENCE_SCHEMA, "version": REFERENCE_VERSION,
               "data_file": _REF_DATA_FILE, "data_sha256": sha, "tensor_digest": _tensor_map_digest(safe)}
        self._write_meta(_REF_META_FILE, out)
        return out

    def load_reference(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None:
        meta = self._read_meta(_REF_META_FILE)
        if meta is None:
            return None
        if meta.get("schema") != REFERENCE_SCHEMA or int(meta.get("version", 0) or 0) != REFERENCE_VERSION:
            raise _err("corrupt_preference_data", "reference metadata has an unsupported schema",
                       status=409, reason="invalid_schema")
        path = self.root / _REF_DATA_FILE
        if path.is_symlink() or not path.is_file():
            raise _err("corrupt_preference_data", "reference safetensors file is missing", status=409,
                       reason="missing_reference_file")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta.get("data_sha256"):
            raise _err("corrupt_preference_data", "reference safetensors checksum mismatch", status=409,
                       reason="checksum_mismatch")
        try:
            tensors = ADAPTMOD._load_safetensors_checked(path)
        except ADAPTMOD.AdaptError as exc:
            raise _err("corrupt_preference_data", exc.message, status=409,
                       reason=str(exc.details.get("reason") or exc.code)) from None
        if _tensor_map_digest(tensors) != meta.get("tensor_digest"):
            raise _err("corrupt_preference_data", "reference tensor digest mismatch", status=409,
                       reason="digest_mismatch")
        return meta, tensors

    def save_head(self, meta: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        self._ensure_root()
        safe = {str(k): v.detach().to("cpu", torch.float32).contiguous() for k, v in sorted(tensors.items())}
        sha = ADAPTMOD._save_safetensors_atomic(self.root / _HEAD_DATA_FILE, safe)
        out = {**dict(meta), "schema": HEAD_SCHEMA, "version": HEAD_VERSION,
               "data_file": _HEAD_DATA_FILE, "data_sha256": sha,
               "tensor_digest": _tensor_map_digest(safe)}
        self._write_meta(_HEAD_META_FILE, out)
        return out

    def load_head(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None:
        meta = self._read_meta(_HEAD_META_FILE)
        if meta is None:
            return None
        if meta.get("schema") != HEAD_SCHEMA or int(meta.get("version", 0) or 0) != HEAD_VERSION:
            raise _err("corrupt_preference_data", "reward head metadata has an unsupported schema",
                       status=409, reason="invalid_schema")
        path = self.root / _HEAD_DATA_FILE
        if path.is_symlink() or not path.is_file():
            raise _err("corrupt_preference_data", "reward head safetensors file is missing", status=409,
                       reason="missing_head_file")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta.get("data_sha256"):
            raise _err("corrupt_preference_data", "reward head checksum mismatch", status=409,
                       reason="checksum_mismatch")
        try:
            tensors = ADAPTMOD._load_safetensors_checked(path)
        except ADAPTMOD.AdaptError as exc:
            raise _err("corrupt_preference_data", exc.message, status=409,
                       reason=str(exc.details.get("reason") or exc.code)) from None
        return meta, tensors


# --------------------------------------------------------------------- runtime
class PreferenceManager:
    """Volatile preference state bound to one workspace runtime/base signature."""

    def __init__(self, ws: Any, store: PreferenceStore):
        self.ws = ws
        self.store = store
        self.bind_runtime = None
        self.base_key: str | None = None
        self.signature_digest: str | None = None
        self.config_digest: str | None = None
        self.tokenizer_fingerprint: str | None = None
        self.reference_meta: dict[str, Any] | None = None
        self.reference_tensors: dict[str, torch.Tensor] = {}
        self.reference_shadow: Any = None
        self.reference_digest: str | None = None
        self.head: dict[str, Any] | None = None
        self.head_moments: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self.timeline: list[dict[str, Any]] = []
        self.last_heldout: dict[str, Any] | None = None
        self.latest_warnings: list[dict[str, Any]] = []
        self.revision: int = 0
        self.updates: int = 0
        self.last_preview_fingerprint: str | None = None

    def bump(self) -> int:
        self.revision += 1
        return self.revision


def _store(ws: Any) -> PreferenceStore:
    return PreferenceStore(ws.workspace_dir)


def _zero_head(model: Any) -> dict[str, Any]:
    d = int(getattr(model, "d", 0) or 0)
    if d <= 0:
        raise _err("incompatible_model", "model hidden size is unavailable for reward head", status=409,
                   reason="missing_hidden_size")
    return {
        "enabled": True,
        "feature": "mean_pool_final_hidden_response_tokens",
        "weights": torch.zeros(d, dtype=torch.float32),
        "bias": torch.zeros((), dtype=torch.float32),
        "steps": 0,
        "revision": 0,
        "trained_pairs": 0,
        "last_loss": None,
        "history": [],
    }


def _head_tensors(head: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    return {"weights": head["weights"].detach().to("cpu", torch.float32),
            "bias": head["bias"].detach().to("cpu", torch.float32)}


def _ensure_pref(ws: Any, model: Any, tok: Any) -> tuple[PreferenceManager, Any, dict[str, Any]]:
    adapt_mgr, compat = ADAPTMOD._ensure_bound(ws, model, tok)
    store = _store(ws)
    pm = getattr(ws, "preference_manager", None)
    if pm is None:
        pm = PreferenceManager(ws, store)
        ws.preference_manager = pm
    signature = ADAPTMOD._model_signature(model, tok)
    sig_digest = _sha256_json(signature)
    config_digest = compat.get("config_digest")
    tok_fp = compat.get("tokenizer_fingerprint")
    same = (pm.bind_runtime is getattr(ws, "runtime", None)
            and pm.base_key == adapt_mgr.base_key
            and pm.signature_digest == sig_digest
            and pm.config_digest == config_digest
            and pm.tokenizer_fingerprint == tok_fp
            and bool(pm.reference_tensors))
    if same:
        return pm, adapt_mgr, compat
    # Try to load a persisted reference matching this exact base/model signature.
    loaded = None
    try:
        loaded = store.load_reference()
    except PreferenceError:
        loaded = None
    if loaded is not None:
        meta, tensors = loaded
        compatible = (meta.get("base_key") == adapt_mgr.base_key
                      and meta.get("signature_digest") == sig_digest
                      and meta.get("config_digest") == config_digest
                      and meta.get("tokenizer_fingerprint") == tok_fp)
        if compatible and set(tensors.keys()) == set(_canonical_copy_from_model(model).keys()):
            shape_ok = True
            for g in ADAPTMOD._canonical_groups(model)[1]:
                can = str(g["canonical"])
                if can not in tensors or [int(x) for x in tensors[can].shape] != [int(x) for x in g["shape"]]:
                    shape_ok = False
                    break
            if shape_ok:
                pm.reference_meta = dict(meta)
                if not pm.reference_meta.get("fingerprint"):
                    pm.reference_meta["fingerprint"] = ADAPTMOD._fingerprint_w(tensors)
                pm.reference_tensors = tensors
                pm.reference_shadow = None
                pm.reference_digest = meta.get("tensor_digest") or _tensor_map_digest(tensors)
            else:
                loaded = None
        else:
            loaded = None
    if loaded is None:
        ref = _canonical_copy_from_model(model)
        meta = {
            "base_key": adapt_mgr.base_key,
            "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
            "signature_digest": sig_digest,
            "config_digest": config_digest,
            "tokenizer_fingerprint": tok_fp,
            "frozen_at": time.time(),
            "frozen_from": "current_policy",
            "frozen_at_model_revision": int(getattr(ws.runtime, "model_revision", 0) or 0),
            "frozen_at_model_version": int(getattr(model, "version", 0) or 0),
            "source_live_fingerprint": ADAPTMOD._fingerprint_w(model.W),
            "fingerprint": ADAPTMOD._fingerprint_w(ref),
            "tensor_count": len(ref),
            "parameters": int(sum(int(t.numel()) for t in ref.values())),
        }
        pm.reference_meta = store.save_reference(meta, ref)
        pm.reference_tensors = ref
        pm.reference_shadow = None
        pm.reference_digest = pm.reference_meta.get("tensor_digest")
    # Reward head: optional, persisted only when compatible; default absent.
    pm.head = None
    pm.head_moments = {}
    try:
        hload = store.load_head()
    except PreferenceError:
        hload = None
    if hload is not None:
        hmeta, htensors = hload
        d = int(getattr(model, "d", 0) or 0)
        if (hmeta.get("base_key") == adapt_mgr.base_key
                and hmeta.get("signature_digest") == sig_digest
                and set(htensors.keys()) == {"weights", "bias"}
                and tuple(htensors["weights"].shape) == (d,)
                and tuple(htensors["bias"].shape) == ()
                and bool(torch.isfinite(htensors["weights"]).all().item())
                and bool(torch.isfinite(htensors["bias"]).all().item())):
            pm.head = {
                "enabled": True,
                "feature": "mean_pool_final_hidden_response_tokens",
                "weights": htensors["weights"].detach().to(torch.float32).contiguous().clone(),
                "bias": htensors["bias"].detach().to(torch.float32).contiguous().clone(),
                "steps": int(hmeta.get("steps", 0) or 0),
                "revision": int(hmeta.get("revision", 0) or 0),
                "trained_pairs": int(hmeta.get("trained_pairs", 0) or 0),
                "last_loss": hmeta.get("last_loss"),
                "history": copy.deepcopy(list(hmeta.get("history") or [])),
            }
    pm.bind_runtime = getattr(ws, "runtime", None)
    pm.base_key = adapt_mgr.base_key
    pm.signature_digest = sig_digest
    pm.config_digest = config_digest
    pm.tokenizer_fingerprint = tok_fp
    pm.history = []
    pm.timeline = []
    pm.last_heldout = None
    pm.latest_warnings = []
    pm.revision = 0
    pm.updates = 0
    pm.last_preview_fingerprint = None
    return pm, adapt_mgr, compat


def _ref_shadow(pm: PreferenceManager, model: Any) -> Any:
    if pm.reference_shadow is None:
        _, groups, _ = ADAPTMOD._canonical_groups(model)
        pm.reference_shadow = ADAPTMOD._shadow_from_w(model, pm.reference_tensors, groups)
        pm.reference_shadow.W = {k: v.detach().to(torch.float32) for k, v in pm.reference_shadow.W.items()}
    return pm.reference_shadow


def _save_head(pm: PreferenceManager) -> None:
    if pm.head is None:
        return
    h = pm.head
    meta = {
        "base_key": pm.base_key,
        "signature_digest": pm.signature_digest,
        "config_digest": pm.config_digest,
        "tokenizer_fingerprint": pm.tokenizer_fingerprint,
        "feature": h.get("feature"),
        "steps": int(h.get("steps", 0) or 0),
        "revision": int(h.get("revision", 0) or 0),
        "trained_pairs": int(h.get("trained_pairs", 0) or 0),
        "last_loss": h.get("last_loss"),
        "history": copy.deepcopy((h.get("history") or [])[-16:]),
    }
    pm.head = {**h, **_head_tensors(h)}
    pm.head["meta"] = pm.store.save_head(meta, _head_tensors(h))


# ------------------------------------------------------------------ tokenization
def _token_text(tok: Any, tid: int) -> str:
    try:
        txt = tok.decode([int(tid)])
        if isinstance(txt, str) and txt:
            return txt
    except Exception:
        pass
    try:
        return str(tok.piece(int(tid)))
    except Exception:
        return str(int(tid))


def _encode_pair(tok: Any, fields: Mapping[str, Any], *, max_seq_tokens: int = MAX_SEQ_TOKENS) -> dict[str, Any]:
    prompt = fields.get("prompt")
    chosen = fields.get("chosen")
    rejected = fields.get("rejected")
    if not isinstance(prompt, str) or not isinstance(chosen, str) or not isinstance(rejected, str):
        raise _err("invalid_pair", "preference row requires string prompt/chosen/rejected fields",
                   status=409, reason="invalid_preference_row")
    if not chosen.strip() or not rejected.strip():
        raise _err("invalid_pair", "chosen and rejected completions must be non-empty",
                   status=409, reason="empty_preference_field")
    template = REFERENCE_PROMPT_TEMPLATE.format(prompt=prompt) if prompt else REFERENCE_EMPTY_PROMPT_TEMPLATE
    prefix_ids = [int(x) for x in tok.encode(template)]
    if not prefix_ids:
        raise _err("invalid_pair", "tokenizer produced no prefix tokens for the prompt template",
                   status=409, reason="empty_prefix")
    eos_id = getattr(tok, "eos_id", None)
    def _comp(text: str) -> list[int]:
        ids = [int(x) for x in tok.encode(text)]
        if eos_id is not None:
            ids.append(int(eos_id))
        if not ids:
            raise _err("invalid_pair", "completion encoded to zero tokens", status=409,
                       reason="empty_completion")
        return ids
    c_ids = _comp(chosen)
    r_ids = _comp(rejected)
    max_comp = max(len(c_ids), len(r_ids))
    max_prefix = max(1, int(max_seq_tokens) - max_comp)
    truncated = False
    if len(prefix_ids) > max_prefix:
        prefix_ids = prefix_ids[-max_prefix:]
        truncated = True
    if len(prefix_ids) + max_comp > int(max_seq_tokens):
        raise _err("invalid_request", f"pair exceeds the bounded {int(max_seq_tokens)} token sequence limit",
                   status=413, reason="sequence_too_long", max_tokens=int(max_seq_tokens))
    def _branch(comp: list[int]) -> dict[str, Any]:
        ids = list(prefix_ids) + list(comp)
        mask = [0] * len(prefix_ids) + [1] * len(comp)
        return {"ids": ids, "mask": mask, "response_start": len(prefix_ids), "response_len": len(comp),
                "completion_ids": list(comp)}
    chosen_b = _branch(c_ids)
    rejected_b = _branch(r_ids)
    return {
        "prompt_len_original": len([int(x) for x in tok.encode(template)]),
        "prefix_len": len(prefix_ids),
        "prefix_truncated": truncated,
        "prefix_ids": list(prefix_ids),
        "chosen": chosen_b,
        "rejected": rejected_b,
        "identical_completions": bool(c_ids == r_ids),
        "response_only": True,
        "eos_id": (int(eos_id) if eos_id is not None else None),
        "add_eos": eos_id is not None,
        "max_seq_tokens": int(max_seq_tokens),
    }


def _seq_scores(model: Any, ids: Sequence[int], response_start: int, response_len: int,
                *, need_hidden: bool = False, need_entropy: bool = False,
                need_logits_entropy: bool = False) -> dict[str, Any]:
    if response_len <= 0 or response_start <= 0:
        raise _err("internal_error", "invalid response-only scoring positions", status=500,
                   reason="invalid_mask")
    ids_t = torch.tensor([list(ids)], dtype=torch.long)
    T = int(len(ids))
    pos = torch.arange(T, dtype=torch.float32)
    out = model.forward(ids_t, pos, logits="all")
    logits = out.logits[0]
    if not isinstance(logits, torch.Tensor) or logits.shape[0] != T:
        raise _err("forward_failed", "model forward did not return per-position logits", status=500,
                   reason="invalid_logits")
    log_probs = F.log_softmax(logits[:-1].to(torch.float32), dim=-1)
    targets = ids_t[0, 1:]
    start = int(response_start) - 1
    end = int(response_start) + int(response_len) - 1
    if start < 0 or end > log_probs.shape[0]:
        raise _err("internal_error", "response slice is outside the forward sequence", status=500,
                   reason="invalid_response_slice")
    tok_log_probs = log_probs[start:end].gather(1, targets[start:end, None]).squeeze(1)
    total = tok_log_probs.sum()
    res: dict[str, Any] = {"token_logprobs": tok_log_probs, "sum": total}
    if need_entropy:
        probs = log_probs[start:end].exp()
        ent = -(probs * log_probs[start:end]).sum(dim=-1)
        res["token_entropy"] = ent
        res["mean_entropy"] = ent.mean()
    if need_hidden:
        hf = getattr(out, "hf", None)
        if not isinstance(hf, torch.Tensor):
            raise _err("forward_failed", "model forward did not capture final hidden states for reward head",
                       status=500, reason="missing_hidden_state")
        resp_h = hf[0, int(response_start):int(response_start) + int(response_len)].to(torch.float32)
        res["response_hidden_mean"] = resp_h.mean(dim=0)
        res["hidden_dim"] = int(resp_h.shape[-1])
    return res


# --------------------------------------------------------------- rows & loading
def _fetch_pairs(corpus_store: Any, dataset_id: Any, split: str, *, expected_revision: Any = None,
                 row_ids: Any = None, limit: int = MAX_PAIRS) -> dict[str, Any]:
    if not isinstance(dataset_id, str) or not dataset_id.strip() or len(dataset_id) > 160:
        raise _err("invalid_request", "dataset_id is required", reason="missing_field", field="dataset_id")
    if expected_revision is not None and (not _is_int(expected_revision) or int(expected_revision) < 0):
        raise _err("invalid_request", "expected_revision must be a non-negative integer",
                   reason="invalid_config", field="expected_revision")
    try:
        fetched = EVALMOD._fetch_split_rows(corpus_store, dataset_id=dataset_id,
                                            expected_revision=(int(expected_revision) if expected_revision is not None else None),
                                            split=split)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status,
                   **copy.deepcopy(exc.details)) from None
    all_rows = list(fetched.get("rows") or [])
    pref_rows = [r for r in all_rows if str(r.get("kind")) == "preference"
                 and isinstance(r.get("structured"), Mapping)]
    dataset_meta = {
        "dataset_id": fetched.get("dataset_id") or dataset_id,
        "dataset_revision": int(fetched.get("dataset_revision") or 0),
        "dataset_fingerprint": fetched.get("dataset_fingerprint"),
        "evaluation_rows_fingerprint": fetched.get("evaluation_rows_fingerprint"),
        "split_counts": copy.deepcopy(fetched.get("split_counts")),
        "split": split,
        "source": fetched.get("source"),
        "uses": fetched.get("uses"),
        "note": fetched.get("note"),
    }
    if not bool(fetched.get("available")) or not pref_rows:
        return {"available": False,
                "reason": fetched.get("reason") or "no_preference_rows_in_split",
                "dataset": dataset_meta,
                "rows": [], "all_preference_rows": 0,
                "rows_fingerprint": _sha256_json([]),
                "rows_read": int(fetched.get("rows_read") or 0)}
    if row_ids is not None:
        if not isinstance(row_ids, list) or len(row_ids) > MAX_EVAL_PAIRS or not all(isinstance(x, str) for x in row_ids):
            raise _err("invalid_request", "row_ids must be a bounded list of strings",
                       reason="invalid_row_ids", field="row_ids")
        by_id = {str(r.get("row_id")): r for r in pref_rows}
        chosen_rows = []
        for rid in row_ids:
            if rid not in by_id:
                raise _err("not_found", f"preference row {rid!r} is not in the requested split",
                           status=404, reason="unknown_row_id", row_id=rid)
            chosen_rows.append(by_id[rid])
        selected = chosen_rows[:int(limit)]
    else:
        selected = pref_rows[:int(limit)]
    if not selected:
        return {"available": False, "reason": "no_preference_rows_selected", "dataset": dataset_meta,
                "rows": [], "all_preference_rows": len(pref_rows),
                "rows_fingerprint": _sha256_json([]), "rows_read": int(fetched.get("rows_read") or 0)}
    fp_entries = [{"row_id": r.get("row_id"), "content_hash": r.get("content_hash")}
                  for r in selected]
    return {
        "available": True,
        "reason": None,
        "dataset": dataset_meta,
        "rows": selected,
        "all_preference_rows": len(pref_rows),
        "rows_available_in_split": len(all_rows),
        "rows_selected": len(selected),
        "rows_fingerprint": _sha256_json(fp_entries),
        "rows_read": int(fetched.get("rows_read") or 0),
        "private_text_in_fingerprint": False,
    }


def _row_fields(row: Mapping[str, Any]) -> Mapping[str, Any]:
    st = row.get("structured")
    if not isinstance(st, Mapping):
        raise _err("invalid_pair", "preference row has no structured fields", status=409,
                   reason="invalid_preference_row")
    return st


def _swap_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {"prompt": fields.get("prompt", ""), "chosen": fields.get("rejected", ""),
            "rejected": fields.get("chosen", "")}


# ------------------------------------------------------------ pair calculations
def _evaluate_encoded_pairs(model: Any, ref_model: Any, tok: Any, encoded_pairs: Sequence[Mapping[str, Any]],
                            beta: float, *, policy_grad: bool = False,
                            include_tokens: bool = False, include_hidden: bool = False) -> dict[str, Any]:
    pair_outs: list[dict[str, Any]] = []
    losses: list[torch.Tensor] = []
    for enc in encoded_pairs:
        c = enc["chosen"]; r = enc["rejected"]
        pol_c = _seq_scores(model, c["ids"], c["response_start"], c["response_len"],
                            need_hidden=include_hidden)
        pol_r = _seq_scores(model, r["ids"], r["response_start"], r["response_len"],
                            need_hidden=include_hidden)
        with torch.no_grad():
            ref_c = _seq_scores(ref_model, c["ids"], c["response_start"], c["response_len"])
            ref_r = _seq_scores(ref_model, r["ids"], r["response_start"], r["response_len"])
        pol_margin = pol_c["sum"] - pol_r["sum"]
        ref_margin = ref_c["sum"] - ref_r["sum"]
        margin_diff = pol_margin - ref_margin
        z = beta * margin_diff
        loss = F.softplus(-z)
        if not bool(torch.isfinite(loss).item()):
            raise _err("nonfinite_loss", "DPO loss is non-finite; no update applied", status=409,
                       reason="nonfinite_loss")
        sig_neg = torch.sigmoid(-z)
        d_chosen = -beta * sig_neg
        d_rejected = beta * sig_neg
        losses.append(loss)
        out: dict[str, Any] = {
            "policy_chosen_sum": pol_c["sum"], "policy_rejected_sum": pol_r["sum"],
            "reference_chosen_sum": ref_c["sum"], "reference_rejected_sum": ref_r["sum"],
            "policy_margin": pol_margin, "reference_margin": ref_margin,
            "margin_diff": margin_diff, "z": z, "loss": loss,
            "d_loss_d_policy_margin": d_chosen,
            "d_loss_d_logp_chosen": d_chosen, "d_loss_d_logp_rejected": d_rejected,
            "identical_completions": bool(enc.get("identical_completions")),
            "chosen": c, "rejected": r,
            "policy_chosen": pol_c, "policy_rejected": pol_r,
            "reference_chosen": ref_c, "reference_rejected": ref_r,
        }
        if include_tokens:
            out["chosen_tokens"] = _token_table(tok, enc, "chosen", pol_c, ref_c, d_chosen, "chosen")
            out["rejected_tokens"] = _token_table(tok, enc, "rejected", pol_r, ref_r, d_rejected, "rejected")
        pair_outs.append(out)
    stacked = torch.stack(losses)
    mean_loss = stacked.mean()
    return {"pairs": pair_outs, "loss": mean_loss, "losses": stacked}


def _token_table(tok: Any, enc: Mapping[str, Any], branch: str, pol: Mapping[str, Any],
                 ref: Mapping[str, Any], branch_derivative: torch.Tensor, role: str) -> list[dict[str, Any]]:
    b = enc[branch]
    ids = b["ids"]
    mask = b["mask"]
    start = int(b["response_start"])
    pol_lps = pol["token_logprobs"].detach().to(torch.float64).tolist()
    ref_lps = ref["token_logprobs"].detach().to(torch.float64).tolist()
    dval = float(branch_derivative.detach().item())
    sign_label = "negative (descent increases this branch log-probability)" if dval < 0 else (
        "positive (descent decreases this branch log-probability)" if dval > 0 else "zero")
    rows: list[dict[str, Any]] = []
    for i, tid in enumerate(ids):
        is_resp = i >= start
        row: dict[str, Any] = {
            "position": i, "token_id": int(tid), "text": _token_text(tok, int(tid)),
            "response": bool(is_resp), "mask": int(mask[i]), "scored": bool(is_resp),
            "branch": role,
        }
        if is_resp:
            j = i - start
            row["policy_logprob"] = float(pol_lps[j])
            row["reference_logprob"] = float(ref_lps[j])
            row["logprob_diff"] = float(pol_lps[j] - ref_lps[j])
            row["loss_grad_sign"] = ("negative" if dval < 0 else "positive" if dval > 0 else "zero")
            row["loss_grad_sign_label"] = sign_label
        else:
            row["policy_logprob"] = None
            row["reference_logprob"] = None
            row["logprob_diff"] = None
            row["loss_grad_sign"] = None
            row["loss_grad_sign_label"] = "masked prefix token (no log-prob term)"
        rows.append(row)
    return rows


# ------------------------------------------------------- trainable policy context
@contextlib.contextmanager
def _grad_policy_context(adapt_mgr: Any, model: Any, mode: str, spec: Mapping[str, Any] | None,
                         adapter_rec: Mapping[str, Any] | None, adapter_id: str | None,
                         schedule_step: int):
    _, groups, by_can = ADAPTMOD._canonical_groups(model)
    if mode == "selective":
        targets = [str(x) for x in (spec or {}).get("targets") or []]
        if not targets:
            raise _err("invalid_request", "trainable selection is empty", reason="no_trainable_groups")
        old_requires: dict[str, bool] = {}
        leaves = []
        for can in targets:
            if can not in model.W:
                raise _err("incompatible_model", f"tensor {can!r} is missing from active model",
                           status=409, reason="target_missing", tensor=can)
            w = model.W[can]
            if not w.is_leaf:
                raise _err("internal_error", "selected weight is not a leaf tensor", status=500,
                           reason="non_leaf_weight")
            old_requires[can] = bool(w.requires_grad)
            w.requires_grad_(True)
            leaves.append(w)
        try:
            yield {"mode": "selective", "leaves": leaves, "keys": targets, "targets": targets,
                   "by_can": by_can, "dropout_seeds": {}, "rank": None, "scale": None}
        finally:
            for can in targets:
                try:
                    model.W[can].requires_grad_(old_requires.get(can, False))
                except Exception:
                    pass
    else:
        rec = adapter_rec or {}
        meta = rec.get("meta") or {}
        cfg = meta.get("config") or {}
        factors = rec.get("factors") or {}
        targets = [str(s["tensor"]) for s in cfg.get("target_specs") or []]
        if not targets:
            raise _err("corrupt_preference_data", "adapter has no targets", status=409, reason="invalid_adapter")
        scale = float(cfg.get("scale", 1.0))
        dropout = float(cfg.get("dropout", 0.0) or 0.0)
        seed_base = int(cfg.get("seed", 42) or 42)
        old_refs: dict[str, torch.Tensor] = {}
        leaves: list[torch.Tensor] = []
        keys: list[tuple[str, str, str]] = []
        live_exprs: dict[str, torch.Tensor] = {}
        dropout_seeds: dict[str, int] = {}
        for idx, can in enumerate(targets):
            g = by_can.get(can)
            if g is None:
                raise _err("incompatible_model", f"adapter target {can!r} is missing from active model",
                           status=409, reason="target_missing", tensor=can)
            if can not in factors:
                raise _err("corrupt_preference_data", f"adapter factor for {can!r} is missing",
                           status=409, reason="missing_factor")
            A = factors[can]["A"].detach().clone().requires_grad_(True)
            B = factors[can]["B"].detach().clone().requires_grad_(True)
            base_eff = ADAPTMOD._base_canonical(adapt_mgr, can).detach().to(torch.float32)
            sel = adapt_mgr.selective_delta.get(can)
            if sel is not None:
                base_eff = base_eff + sel.detach().to(torch.float32)
            other = ADAPTMOD._lora_enabled_sum(adapt_mgr, can, exclude=adapter_id)
            if other is not None:
                base_eff = base_eff + other.detach().to(torch.float32)
            if dropout > 0.0:
                dseed = (seed_base + int(schedule_step) * 1000003 + idx * 97) & ((1 << 63) - 1)
                gen = torch.Generator().manual_seed(dseed)
                mask_d = (torch.rand(A.shape, generator=gen, dtype=torch.float32) >= dropout).to(torch.float32)
                A_eff = A * mask_d / (1.0 - dropout)
                dropout_seeds[can] = int(dseed)
            else:
                A_eff = A
            expr = base_eff + scale * (B @ A_eff)
            live_exprs[can] = expr
            leaves.extend([A, B])
            keys.extend([(can, "A", ""), (can, "B", "")])
        for can, expr in live_exprs.items():
            g = by_can[can]
            for alias in g.get("aliases") or [can]:
                alias_s = str(alias)
                if alias_s not in old_refs:
                    old_refs[alias_s] = model.W[alias_s]
                model.W[alias_s] = expr
        try:
            yield {"mode": "lora", "leaves": leaves, "keys": keys, "targets": targets,
                   "by_can": by_can, "dropout_seeds": dropout_seeds,
                   "rank": int(cfg.get("rank", 0) or 0), "scale": scale,
                   "dropout": dropout, "init": cfg.get("init"),
                   "adapter_id": adapter_id, "accessor": lambda can, which, _leaves=leaves, _targets=targets: _leaves[_targets.index(can) * 2 + (0 if which == "A" else 1)]}
        finally:
            for alias_s, ref in old_refs.items():
                model.W[alias_s] = ref


def _autograd_grads(expr: torch.Tensor, ctx: Mapping[str, Any], *, retain_graph: bool) -> dict[str, torch.Tensor]:
    leaves = ctx["leaves"]
    if ctx["mode"] == "selective":
        keys = [str(k) for k in ctx["keys"]]
    else:
        keys = [f"{ctx['adapter_id']}|{which}|{can}" for (can, which, _) in ctx["keys"]]
    try:
        gs = torch.autograd.grad(expr, leaves, allow_unused=True, retain_graph=retain_graph)
    except Exception as exc:
        raise _err("backward_failed", f"autograd failed on preference objective: {type(exc).__name__}",
                   status=500, reason="backward_failed") from None
    out: dict[str, torch.Tensor] = {}
    for key, leaf, g in zip(keys, leaves, gs):
        if g is None:
            out[key] = torch.zeros_like(leaf.detach(), dtype=torch.float32)
        else:
            gf = g.detach().to("cpu", torch.float32).contiguous()
            if not bool(torch.isfinite(gf).all().item()):
                raise _err("nonfinite_gradient", "preference gradient is non-finite; update aborted",
                           status=409, reason="nonfinite_gradient", tensor=key)
            out[key] = gf
    return out


def _grad_stats(grads: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    sq = 0.0
    max_abs = 0.0
    nonzero = 0
    total = 0
    for t in grads.values():
        tf = t.detach().to(torch.float64)
        sq += float((tf * tf).sum().item())
        if t.numel():
            max_abs = max(max_abs, float(tf.abs().max().item()))
        nonzero += int((tf != 0).sum().item())
        total += int(tf.numel())
    return {"l2": math.sqrt(sq), "max_abs": max_abs, "nonzero": nonzero, "numel": total}


def _branch_grad_report(chosen: Mapping[str, torch.Tensor], rejected: Mapping[str, torch.Tensor],
                        total: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    def _dir_stats(part: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        stats = _grad_stats(part)
        dot = 0.0
        denom_p = 0.0
        denom_t = 0.0
        agree = 0
        compared = 0
        for k, g in part.items():
            tg = total.get(k)
            if tg is None:
                continue
            pf = g.detach().to(torch.float64)
            tf = tg.detach().to(torch.float64)
            dot += float((pf * tf).sum().item())
            denom_p += float((pf * pf).sum().item())
            denom_t += float((tf * tf).sum().item())
            mask = (tf != 0) & (pf != 0)
            n = int(mask.sum().item())
            if n:
                compared += n
                agree += int(((pf[mask] > 0) == (tf[mask] > 0)).sum().item())
        cos = dot / max(math.sqrt(denom_p * denom_t), 1e-30) if denom_p > 0 and denom_t > 0 else None
        return {**stats, "dot_with_total_grad": dot, "cosine_with_total_grad": cos,
                "sign_agreement_with_total_grad": (agree / compared if compared else None),
                "sign_compared_entries": compared}
    return {"chosen": _dir_stats(chosen), "rejected": _dir_stats(rejected)}


# ------------------------------------------------------------- update application
def _apply_policy_update(ws: Any, pm: PreferenceManager, adapt_mgr: Any, model: Any, tok: Any,
                         ctx: Mapping[str, Any], grads: Mapping[str, torch.Tensor],
                         opt_cfg: Mapping[str, Any], schedule_step: int,
                         spec: Mapping[str, Any] | None, adapter_rec: Mapping[str, Any] | None,
                         adapter_id: str | None, layer_rates: Mapping[str, Any] | None,
                         *, loss_value: float, objective_label: str,
                         extra_point: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rt = ws.runtime
    _, groups, by_can = ADAPTMOD._canonical_groups(model)
    if ctx["mode"] == "selective":
        targets = list(ctx["targets"])
        detail_by = {str(d["canonical"]): d for d in (spec or {}).get("groups") or []}
        frozen = [str(x) for x in (spec or {}).get("frozen") or []]
    else:
        targets = list(ctx["targets"])
        frozen = [str(g["canonical"]) for g in groups if str(g["canonical"]) not in set(targets)]
        rec_cfg = ((adapter_rec or {}).get("meta") or {}).get("config") or {}
        detail_by = {str(s["tensor"]): {"layer": int(s.get("layer", by_can[str(s["tensor"])].get("layer", -1)))}
                     for s in rec_cfg.get("target_specs") or []}
    reference_before = _tensor_map_digest(pm.reference_tensors)
    if reference_before != pm.reference_digest:
        raise _err("reference_mutation", "frozen reference tensors changed unexpectedly before update",
                   status=409, reason="reference_mutation")
    base_fp_before = ADAPTMOD._fingerprint_w(adapt_mgr.base_tensors)
    frozen_before = ADAPTMOD._frozen_digest(model, frozen)
    base_target_before = ADAPTMOD._tensor_map_digest(
        {can: ADAPTMOD._base_canonical(adapt_mgr, can) for can in targets})
    head_before = None
    if pm.head is not None:
        head_before = {"tensor_digest": _tensor_map_digest(_head_tensors(pm.head)),
                       "steps": int(pm.head.get("steps", 0) or 0)}
    try:
        clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
        sched = OPTMOD.schedule_multiplier(opt_cfg["schedule"], int(schedule_step))
    except OPTMOD.OptimizerError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    clipped_grads = clipped["clipped_grads"]
    if ctx["mode"] == "selective":
        new_effective: dict[str, torch.Tensor] = {}
        new_delta: dict[str, torch.Tensor] = {}
        new_moments: dict[str, dict[str, Any]] = {}
        per_param: list[dict[str, Any]] = []
        total_update_norm_sq = 0.0
        for can in targets:
            detail = detail_by.get(can) or {"layer": int(by_can[can].get("layer", -1)),
                                            "effective_lr_multiplier": 1.0}
            lr_eff = float(opt_cfg["lr"]) * float(sched["factor"]) * float(detail.get("effective_lr_multiplier", 1.0))
            if not math.isfinite(lr_eff) or lr_eff < 0:
                raise _err("nonfinite_update", "scheduled learning rate is invalid", status=409,
                           reason="nonfinite_update")
            staged = ADAPTMOD._stage_optimizer_update(model.W[can], clipped_grads[can], lr_eff, opt_cfg,
                                                      adapt_mgr.selective_moments.get(can))
            new_effective[can] = staged["weight_after"]
            new_moments[can] = staged["state_after"]
            base_w = ADAPTMOD._base_canonical(adapt_mgr, can).detach().to(torch.float32)
            lora_sum = ADAPTMOD._lora_enabled_sum(adapt_mgr, can)
            effective_delta = staged["weight_after"] - base_w - (lora_sum if lora_sum is not None else 0.0)
            if not bool(torch.isfinite(effective_delta).all().item()):
                raise _err("nonfinite_update", "selective delta became non-finite; update aborted atomically",
                           status=409, reason="nonfinite_update", tensor=can)
            new_delta[can] = effective_delta.detach().to(torch.float32).contiguous()
            total_update_norm_sq += float(staged["update_l2"]) ** 2
            per_param.append({
                "canonical": can, "layer": int(detail.get("layer", -1)),
                "scheduled_lr": float(lr_eff),
                "grad_l2": float(staged["grad_l2"]), "grad_max_abs": float(staged["grad_max_abs"]),
                "grad_nonzero": int(staged["grad_nonzero"]),
                "update_l2": float(staged["update_l2"]),
                "weight_change_l2": float(staged["weight_change_l2"]),
                "effective_delta_l2": float(torch.linalg.vector_norm(new_delta[can].to(torch.float64)).item()),
            })
        frozen_after = ADAPTMOD._frozen_digest(model, frozen, overrides=new_effective)
        base_target_after = ADAPTMOD._tensor_map_digest(
            {can: ADAPTMOD._base_canonical(adapt_mgr, can) for can in targets})
        if frozen_before["digest"] != frozen_after["digest"]:
            raise _err("frozen_mutation", "frozen tensor bytes changed unexpectedly; update aborted",
                       status=500, reason="frozen_mutation")
        if base_target_before != base_target_after:
            raise _err("base_mutation", "immutable base snapshot mutated unexpectedly; update aborted",
                       status=500, reason="base_mutation")
        # Commit after all checks. Older selective deltas outside this selection restore to base+LoRA.
        old_selective = set(adapt_mgr.selective_delta.keys())
        obsolete = sorted(old_selective - set(new_effective.keys()))
        for can in obsolete:
            if can in by_can:
                desired = ADAPTMOD._desired_values(adapt_mgr, can)
                ADAPTMOD._assign_group(model, by_can[can], desired)
                ADAPTMOD._sync_modified(model, by_can[can])
        for can, tensor in new_effective.items():
            g = by_can[can]
            ADAPTMOD._assign_group(model, g, tensor)
            ADAPTMOD._sync_modified(model, g)
        adapt_mgr.selective_delta = {**{k: v for k, v in adapt_mgr.selective_delta.items()
                                        if k in new_delta},
                                     **{k: v for k, v in new_delta.items()}}
        adapt_mgr.selective_moments.update(new_moments)
        adapt_mgr.selective_spec = copy.deepcopy(dict(spec or {}))
        adapt_mgr.selective_updates = int(adapt_mgr.selective_updates) + 1
        if getattr(rt, "S", None) is not None and hasattr(rt.S, "weights_changed"):
            rt.S.weights_changed()
        else:
            model.version = int(getattr(model, "version", 0) or 0) + 1
        adapt_mgr.expected_live_fp = ADAPTMOD._fingerprint_w(model.W)
        adapt_mgr.bump()
        frozen_commit = ADAPTMOD._frozen_digest(model, frozen)
        if frozen_commit["digest"] != frozen_before["digest"]:
            raise _err("frozen_mutation", "frozen tensor bytes changed on commit", status=500,
                       reason="frozen_mutation")
        point_update = {
            "mode": "selective", "targets": targets, "restored_selective_tensors": obsolete,
            "per_param": per_param, "update_norm": math.sqrt(total_update_norm_sq),
            "weight_change_norm": math.sqrt(sum(float(p["weight_change_l2"]) ** 2 for p in per_param)),
        }
    else:
        rec = adapter_rec or {}
        meta = rec.get("meta") or {}
        cfg = meta.get("config") or {}
        scale = float(cfg.get("scale", 1.0))
        rank = int(cfg.get("rank", 0) or 0)
        new_factors: dict[str, dict[str, torch.Tensor]] = {}
        new_moments_l: dict[str, dict[str, Any]] = {}
        per_param_l: list[dict[str, Any]] = []
        total_update_norm_sq = 0.0
        for idx, can in enumerate(targets):
            detail = detail_by.get(can) or {"layer": int(by_can[can].get("layer", -1))}
            layer = int(detail.get("layer", by_can[can].get("layer", -1)))
            layer_rate = ADAPTMOD._layer_rate_for(layer_rates or {}, layer)
            lr_eff = float(opt_cfg["lr"]) * float(sched["factor"]) * float(layer_rate)
            if not math.isfinite(lr_eff) or lr_eff < 0:
                raise _err("nonfinite_update", "scheduled LoRA learning rate is invalid", status=409,
                           reason="nonfinite_update")
            pair: dict[str, torch.Tensor] = {}
            for which in ("A", "B"):
                key = f"{adapter_id}|{which}|{can}"
                leaf = ctx["accessor"](can, which)
                staged = ADAPTMOD._stage_optimizer_update(leaf.detach(), clipped_grads[key], lr_eff, opt_cfg,
                                                          adapt_mgr.lora_moments.get(key))
                pair[which] = staged["weight_after"]
                new_moments_l[key] = staged["state_after"]
                total_update_norm_sq += float(staged["update_l2"]) ** 2
                per_param_l.append({
                    "canonical": can, "factor": which, "layer": layer, "layer_rate": float(layer_rate),
                    "scheduled_lr": float(lr_eff), "grad_l2": float(staged["grad_l2"]),
                    "grad_max_abs": float(staged["grad_max_abs"]),
                    "grad_nonzero": int(staged["grad_nonzero"]),
                    "update_l2": float(staged["update_l2"]),
                    "weight_change_l2": float(staged["weight_change_l2"]),
                })
            new_factors[can] = pair
        new_w_overrides: dict[str, torch.Tensor] = {}
        for can in targets:
            base_w = ADAPTMOD._base_canonical(adapt_mgr, can).detach().to(torch.float32)
            sel = adapt_mgr.selective_delta.get(can)
            if sel is not None:
                base_w = base_w + sel.detach().to(torch.float32)
            other = ADAPTMOD._lora_enabled_sum(adapt_mgr, can, exclude=adapter_id)
            if other is not None:
                base_w = base_w + other.detach().to(torch.float32)
            new_w_overrides[can] = (base_w + ADAPTMOD._lora_delta(new_factors, can, scale)).detach().to(torch.float32).contiguous()
        frozen_after = ADAPTMOD._frozen_digest(model, frozen, overrides=new_w_overrides)
        base_target_after = ADAPTMOD._tensor_map_digest(
            {can: ADAPTMOD._base_canonical(adapt_mgr, can) for can in targets})
        if frozen_before["digest"] != frozen_after["digest"]:
            raise _err("frozen_mutation", "frozen tensor bytes changed unexpectedly; LoRA update aborted",
                       status=500, reason="frozen_mutation")
        if base_target_before != base_target_after:
            raise _err("base_mutation", "immutable base snapshot mutated unexpectedly; LoRA update aborted",
                       status=500, reason="base_mutation")
        old_meta = copy.deepcopy(meta)
        new_meta = copy.deepcopy(old_meta)
        new_meta["revision"] = int(old_meta.get("revision", 0)) + 1
        new_meta["step_count"] = int(old_meta.get("step_count", 0)) + 1
        training = copy.deepcopy(old_meta.get("training") or {})
        training["updates"] = int(new_meta["step_count"])
        training["last_loss"] = float(loss_value)
        training["last_grad_norm"] = float(clipped["global_grad_norm"])
        hist = list(training.get("history") or [])
        hist.append({"kind": "preference_lora_update", "adapter_id": adapter_id, "loss": float(loss_value),
                     "grad_norm": float(clipped["global_grad_norm"]),
                     "update_norm": math.sqrt(total_update_norm_sq), "rank": rank, "scale": scale,
                     "objective": objective_label})
        training["history"] = hist[-32:]
        training["label"] = "numeric preference optimization history; no private text"
        new_meta["training"] = training
        rec["factors"] = new_factors
        rec["meta"] = new_meta
        adapt_mgr.enabled.add(str(adapter_id))
        adapt_mgr.lora_moments.update(new_moments_l)
        ADAPTMOD._recompute(adapt_mgr, model, rt.S if hasattr(rt, "S") else None)
        stored_meta = adapt_mgr.store.save_adapter(new_meta, new_factors)
        rec["meta"] = stored_meta
        adapt_mgr.adapters[str(adapter_id)] = rec
        adapt_mgr.expected_live_fp = ADAPTMOD._fingerprint_w(model.W)
        adapt_mgr.bump()
        frozen_commit = ADAPTMOD._frozen_digest(
            model, frozen)
        if frozen_commit["digest"] != frozen_before["digest"]:
            raise _err("frozen_mutation", "frozen tensor bytes changed on LoRA commit", status=500,
                       reason="frozen_mutation")
        point_update = {
            "mode": "lora", "adapter_id": adapter_id, "targets": targets,
            "rank": rank, "scale": scale, "dropout": float(cfg.get("dropout", 0.0) or 0.0),
            "init": cfg.get("init"), "per_factor": per_param_l,
            "update_norm": math.sqrt(total_update_norm_sq),
            "weight_change_norm": math.sqrt(sum(float(p["weight_change_l2"]) ** 2 for p in per_param_l)),
            "adapter_revision": int(stored_meta.get("revision", 0) or 0),
            "adapter_step_count": int(stored_meta.get("step_count", 0) or 0),
        }
    reference_after = _tensor_map_digest(pm.reference_tensors)
    if reference_after != reference_before or reference_after != pm.reference_digest:
        raise _err("reference_mutation", "frozen reference tensors changed during update",
                   status=500, reason="reference_mutation")
    base_fp_after = ADAPTMOD._fingerprint_w(adapt_mgr.base_tensors)
    if base_fp_after != base_fp_before:
        raise _err("base_mutation", "immutable base snapshot changed during update", status=500,
                   reason="base_mutation")
    head_after = None
    if pm.head is not None and head_before is not None:
        head_after = {"tensor_digest": _tensor_map_digest(_head_tensors(pm.head)),
                      "steps": int(pm.head.get("steps", 0) or 0)}
    pm.updates = int(pm.updates) + 1
    pm.bump()
    point: dict[str, Any] = {
        "kind": "preference_policy_update",
        "objective": objective_label,
        "loss": float(loss_value),
        "grad_norm": float(clipped["global_grad_norm"]),
        "clip_applied": bool(clipped["applied"]), "clip_coefficient": float(clipped["coefficient"]),
        "schedule": copy.deepcopy(sched), "base_lr": float(opt_cfg["lr"]),
        "optimizer_config": copy.deepcopy(dict(opt_cfg)),
        "zero_gradient": bool(all(float(t.abs().max().item()) == 0.0 for t in grads.values() if t.numel())),
        "frozen": {
            "before": frozen_before, "after": frozen_commit,
            "unchanged": bool(frozen_before["digest"] == frozen_commit["digest"]),
            "base_snapshot_unchanged": bool(base_target_before == base_target_after),
            "base_snapshot_fingerprint_before": base_fp_before,
            "base_snapshot_fingerprint_after": base_fp_after,
        },
        "reference": {
            "before_digest": reference_before, "after_digest": reference_after,
            "unchanged": bool(reference_before == reference_after == pm.reference_digest),
            "fingerprint": pm.reference_meta.get("fingerprint") if pm.reference_meta else None,
            "tensor_digest": pm.reference_digest,
        },
        "reward_head_untouched": bool(head_before == head_after),
        "model_version_after": int(getattr(model, "version", 0) or 0),
        "state_revision_after": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
        "at": time.time(),
    }
    point.update(point_update)
    if extra_point:
        point.update(copy.deepcopy(dict(extra_point)))
    return point


# ------------------------------------------------------------------- DPO preview
def _bindings(ws: Any, pm: PreferenceManager, adapt_mgr: Any, model: Any, compat: Mapping[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    live_fp = ADAPTMOD._fingerprint_w(model.W)
    ref_digest_now = _tensor_map_digest(pm.reference_tensors)
    return {
        "workspace_id": ws.id,
        "model_id": getattr(rt, "model_id", None),
        "model_revision": int(getattr(rt, "model_revision", 0) or 0),
        "model_version": int(getattr(model, "version", 0) or 0),
        "state_revision": int(rt.S.revision) if getattr(rt, "S", None) is not None else 0,
        "config_digest": compat.get("config_digest"),
        "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
        "base_key": adapt_mgr.base_key,
        "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
        "live_fingerprint": live_fp,
        "reference_fingerprint": (pm.reference_meta or {}).get("fingerprint"),
        "reference_tensor_digest": pm.reference_digest,
        "reference_unchanged": bool(ref_digest_now == pm.reference_digest),
        "preference_revision": int(pm.revision),
        "adapt_state_revision": int(adapt_mgr.revision),
        "enabled_adapter_ids": sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters),
        "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
    }


def preview(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    beta = _check_prob(body.get("beta", DEFAULT_BETA), "beta")
    limit = _check_positive_int(body.get("max_pairs", 4), "max_pairs", 1, MAX_PAIRS)
    split = _check_choice(body.get("split"), "split", ("train", "validation"), "train")
    swap = body.get("swap", False)
    if not isinstance(swap, bool):
        raise _err("invalid_request", "swap must be a boolean", reason="invalid_config", field="swap")
    include_tokens = body.get("include_tokens", True)
    if not isinstance(include_tokens, bool):
        raise _err("invalid_request", "include_tokens must be a boolean", reason="invalid_config",
                   field="include_tokens")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        fetched = _fetch_pairs(corpus_store, body.get("dataset_id"), split,
                               expected_revision=body.get("expected_revision"),
                               row_ids=body.get("row_ids"), limit=limit)
        if not fetched.get("available"):
            raise _err("empty_split", f"no preference rows available in split {split!r} ({fetched.get('reason')})",
                       status=409, reason=str(fetched.get("reason") or "empty_split"),
                       dataset=fetched.get("dataset"))
        rows = fetched["rows"]
        encoded = []
        for row in rows:
            fields = _swap_fields(_row_fields(row)) if swap else _row_fields(row)
            enc = _encode_pair(tok, fields, max_seq_tokens=MAX_SEQ_TOKENS)
            enc["row_id"] = row.get("row_id")
            enc["content_hash"] = row.get("content_hash")
            enc["prompt_text"] = fields.get("prompt", "")
            enc["chosen_text"] = fields.get("chosen", "")
            enc["rejected_text"] = fields.get("rejected", "")
            encoded.append(enc)
        ref_shadow = _ref_shadow(pm, model)
        rng_before = torch.get_rng_state().clone()
        version_before = int(getattr(model, "version", 0) or 0)
        state_rev_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        with torch.no_grad():
            ev = _evaluate_encoded_pairs(model, ref_shadow, tok, encoded, beta, include_tokens=include_tokens)
        rng_after = torch.get_rng_state()
        pairs_out = []
        for enc, po in zip(encoded, ev["pairs"]):
            pair_out = {
                "row_id": enc.get("row_id"), "content_hash": enc.get("content_hash"),
                "prompt_text": enc["prompt_text"],
                "chosen_text": enc["chosen_text"], "rejected_text": enc["rejected_text"],
                "swapped": bool(swap),
                "identical_completions": bool(enc["identical_completions"]),
                "prefix_truncated": bool(enc["prefix_truncated"]),
                "response_only": True,
                "masking": {
                    "prefix_templates": "Prompt:\\n{prompt}\\n\\nResponse:\\n (or Response:\\n for empty prompt)",
                    "prefix_tokens": int(enc["prefix_len"]),
                    "prefix_tokens_masked": int(enc["prefix_len"]),
                    "chosen_response_tokens": int(enc["chosen"]["response_len"]),
                    "rejected_response_tokens": int(enc["rejected"]["response_len"]),
                    "chosen_response_mask": list(enc["chosen"]["mask"]),
                    "rejected_response_mask": list(enc["rejected"]["mask"]),
                    "eos_in_response": bool(enc["add_eos"]),
                    "prefix_truncated": bool(enc["prefix_truncated"]),
                    "response_mask_verified": bool(sum(enc["chosen"]["mask"]) == enc["chosen"]["response_len"]
                                                   and sum(enc["rejected"]["mask"]) == enc["rejected"]["response_len"]),
                },
                "chosen": {
                    "sequence_logprob_policy": float(po["policy_chosen_sum"].item()),
                    "sequence_logprob_reference": float(po["reference_chosen_sum"].item()),
                    "margin_policy": float(po["policy_margin"].item()),
                },
                "rejected": {
                    "sequence_logprob_policy": float(po["policy_rejected_sum"].item()),
                    "sequence_logprob_reference": float(po["reference_rejected_sum"].item()),
                },
                "margins": {
                    "policy_minus_reference_chosen": float(po["policy_chosen_sum"].item() - po["reference_chosen_sum"].item()),
                    "policy_minus_reference_rejected": float(po["policy_rejected_sum"].item() - po["reference_rejected_sum"].item()),
                    "policy_margin": float(po["policy_margin"].item()),
                    "reference_margin": float(po["reference_margin"].item()),
                    "margin_diff": float(po["margin_diff"].item()),
                    "policy_minus_reference_margin": float(po["margin_diff"].item()),
                },
                "dpo": {
                    "beta": float(beta), "z": float(po["z"].item()), "loss": float(po["loss"].item()),
                    "loss_formula": "softplus(-beta * ((logpi_chosen - logpi_rejected) - (logref_chosen - logref_rejected)))",
                    "log2_equal_policy_reference": (abs(float(po["loss"].item()) - math.log(2.0)) < 1e-6),
                },
                "gradient_signs": {
                    "d_loss_d_policy_margin": float(po["d_loss_d_policy_margin"].item()),
                    "d_loss_d_logp_chosen": float(po["d_loss_d_logp_chosen"].item()),
                    "d_loss_d_logp_rejected": float(po["d_loss_d_logp_rejected"].item()),
                    "chosen_sign": "negative" if float(po["d_loss_d_logp_chosen"].item()) < 0 else "nonnegative",
                    "rejected_sign": "positive" if float(po["d_loss_d_logp_rejected"].item()) > 0 else "nonpositive",
                    "chosen_branch_note": "gradient of loss wrt chosen sequence log-probability; descent pushes chosen up",
                    "rejected_branch_note": "gradient of loss wrt rejected sequence log-probability; descent pushes rejected down",
                    "identical_completions_cancel": bool(enc["identical_completions"]),
                },
            }
            if include_tokens:
                pair_out["chosen"]["tokens"] = po["chosen_tokens"]
                pair_out["rejected"]["tokens"] = po["rejected_tokens"]
            pairs_out.append(pair_out)
        mean_loss = float(ev["loss"].detach().item())
        bindings = _bindings(ws, pm, adapt_mgr, model, compat)
        bindings.update({
            "preview_live_weights_unchanged": bool(bindings["live_fingerprint"] == ADAPTMOD._fingerprint_w(model.W)),
            "preview_rng_unchanged": bool(torch.equal(rng_before, rng_after)),
            "preview_model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
            "preview_state_revision_unchanged": bool(
                state_rev_before == (int(rt.S.revision) if getattr(rt, "S", None) is not None else 0)),
        })
        return {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_preview",
            "beta": float(beta), "swapped": bool(swap),
            "dataset": fetched["dataset"],
            "rows_fingerprint": fetched["rows_fingerprint"],
            "rows_selected": fetched["rows_selected"],
            "rows_available_in_split": fetched.get("rows_available_in_split"),
            "pairs": pairs_out,
            "mean_loss": mean_loss,
            "equal_policy_reference_log2": bool(abs(mean_loss - math.log(2.0)) < 1e-6),
            "reference": _reference_summary(pm, adapt_mgr),
            "bindings": bindings,
            "labels": copy.deepcopy(LABELS),
        }


def _reference_summary(pm: PreferenceManager, adapt_mgr: Any) -> dict[str, Any]:
    meta = pm.reference_meta or {}
    digest_now = _tensor_map_digest(pm.reference_tensors)
    return {
        "frozen": bool(pm.reference_tensors),
        "frozen_at": meta.get("frozen_at"),
        "frozen_from": meta.get("frozen_from"),
        "frozen_at_model_revision": meta.get("frozen_at_model_revision"),
        "frozen_at_model_version": meta.get("frozen_at_model_version"),
        "source_live_fingerprint": meta.get("source_live_fingerprint"),
        "fingerprint": meta.get("fingerprint"),
        "tensor_digest": pm.reference_digest,
        "tensor_digest_now": digest_now,
        "unchanged": bool(digest_now == pm.reference_digest),
        "tensor_count": int(meta.get("tensor_count") or len(pm.reference_tensors)),
        "parameters": int(meta.get("parameters") or sum(int(t.numel()) for t in pm.reference_tensors.values())),
        "base_key": meta.get("base_key"),
        "base_fingerprint": meta.get("base_fingerprint"),
        "base_snapshot_unchanged": bool(
            ADAPTMOD._fingerprint_w(adapt_mgr.base_tensors) == (adapt_mgr.base_meta or {}).get("fingerprint")),
        "storage": "owner-private safetensors + json metadata under workspace/preference",
        "label": "immutable frozen reference policy shadow; token digests checked before/after updates",
    }


def freeze_reference(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    action = body.get("action", "freeze_current")
    if action not in ("freeze_current", "reset"):
        raise _err("invalid_request", "reference action must be 'freeze_current'",
                   reason="invalid_config", field="action")
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        previous = copy.deepcopy(pm.reference_meta or {})
        ref = _canonical_copy_from_model(model)
        meta = {
            "base_key": adapt_mgr.base_key,
            "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
            "signature_digest": pm.signature_digest,
            "config_digest": pm.config_digest,
            "tokenizer_fingerprint": pm.tokenizer_fingerprint,
            "frozen_at": time.time(),
            "frozen_from": "current_policy",
            "frozen_at_model_revision": int(getattr(rt, "model_revision", 0) or 0),
            "frozen_at_model_version": int(getattr(model, "version", 0) or 0),
            "source_live_fingerprint": ADAPTMOD._fingerprint_w(model.W),
            "fingerprint": ADAPTMOD._fingerprint_w(ref),
            "tensor_count": len(ref),
            "parameters": int(sum(int(t.numel()) for t in ref.values())),
        }
        pm.reference_meta = pm.store.save_reference(meta, ref)
        pm.reference_tensors = ref
        pm.reference_shadow = None
        pm.reference_digest = pm.reference_meta.get("tensor_digest")
        pm.bump()
        return {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_reference_freeze",
            "frozen": _reference_summary(pm, adapt_mgr),
            "previous_fingerprint": previous.get("fingerprint"),
            "previous_frozen_at": previous.get("frozen_at"),
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }


# ------------------------------------------------------------------- DPO training
def _resolve_policy_mode(model: Any, tok: Any, adapt_mgr: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    mode_raw = body.get("mode", body.get("kind"))
    if mode_raw is None:
        mode = "lora" if body.get("adapter_id") else "selective"
    elif str(mode_raw).lower() in ("selective", "full", "fine_tune", "selective_full"):
        mode = "selective"
    elif str(mode_raw).lower() in ("lora", "lora_adapter", "adapter"):
        mode = "lora"
    else:
        raise _err("invalid_request", "mode must be 'selective' or 'lora'", reason="invalid_config", field="mode")
    if mode == "selective":
        req_sub = body.get("selective") if isinstance(body.get("selective"), Mapping) else {}
        merged_req = {**dict(body), **dict(req_sub)}
        selector_keys = ("groups", "trainable_groups", "trainable", "targets", "exclude",
                         "layer_rates", "layer_lr_multipliers", "lr_multipliers", "layer_lr")
        if any(k in merged_req for k in selector_keys):
            spec = ADAPTMOD.resolve_trainable_spec(model, merged_req)
        elif adapt_mgr.selective_spec:
            spec = copy.deepcopy(adapt_mgr.selective_spec)
        elif body.get("adapter_id"):
            spec = ADAPTMOD.resolve_trainable_spec(model, {"groups": ["layer:0.mlp"]})
        else:
            raise _err("invalid_request", "selective preference update requires trainable_groups/targets",
                       reason="no_trainable_groups")
        return {"mode": "selective", "spec": spec, "adapter_id": None, "adapter_rec": None,
                "layer_rates": spec.get("layer_rates")}
    adapter_id = ADAPTMOD.AdapterStore.validate_adapter_id(body.get("adapter_id"))
    if adapter_id not in adapt_mgr.adapters:
        try:
            adapt_mgr.reload_adapter(adapter_id)
        except ADAPTMOD.AdaptError:
            raise _err("not_found", f"adapter {adapter_id!r} was not found", status=404,
                       reason="unknown_adapter", adapter_id=adapter_id) from None
    rec = adapt_mgr.adapters[adapter_id]
    problem = adapt_mgr.adapter_compat_reason(rec["meta"], model, tok)
    if problem is not None:
        raise _err("incompatible_model", f"adapter {adapter_id!r} is incompatible with the active base ({problem})",
                   status=409, reason=problem, adapter_id=adapter_id)
    raw_rates = body.get("layer_rates", body.get("layer_lr_multipliers", body.get("lr_multipliers", body.get("layer_lr"))))
    layer_rates = ADAPTMOD._parse_layer_rates(raw_rates, int(getattr(model, "L", 0) or 0))
    return {"mode": "lora", "spec": None, "adapter_id": adapter_id, "adapter_rec": rec,
            "layer_rates": layer_rates}


def train_dpo(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    beta = _check_prob(body.get("beta", DEFAULT_BETA), "beta")
    steps = _check_positive_int(body.get("steps", 1), "steps", 1, MAX_TRAIN_STEPS)
    limit = _check_positive_int(body.get("max_pairs", 4), "max_pairs", 1, MAX_PAIRS)
    opt_cfg = ADAPTMOD._parse_optimizer_config(body)
    swap = body.get("swap", False)
    if not isinstance(swap, bool):
        raise _err("invalid_request", "swap must be a boolean", reason="invalid_config", field="swap")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        pol = _resolve_policy_mode(model, tok, adapt_mgr, body)
        fetched = _fetch_pairs(corpus_store, body.get("dataset_id"), "train",
                               expected_revision=body.get("expected_revision"),
                               row_ids=body.get("row_ids"), limit=limit)
        if not fetched.get("available"):
            raise _err("empty_split", f"no preference training rows available ({fetched.get('reason')})",
                       status=409, reason=str(fetched.get("reason") or "empty_split"),
                       dataset=fetched.get("dataset"))
        rows = fetched["rows"]
        encoded = []
        for row in rows:
            fields = _swap_fields(_row_fields(row)) if swap else _row_fields(row)
            enc = _encode_pair(tok, fields, max_seq_tokens=MAX_SEQ_TOKENS)
            enc["row_id"] = row.get("row_id")
            enc["content_hash"] = row.get("content_hash")
            encoded.append(enc)
        ref_shadow = _ref_shadow(pm, model)
        points: list[dict[str, Any]] = []
        for step_i in range(steps):
            sched_step = (int(adapt_mgr.selective_updates) if pol["mode"] == "selective"
                          else int(((pol["adapter_rec"] or {}).get("meta") or {}).get("step_count", 0) or 0))
            enc_clone = copy.deepcopy(encoded)
            with _grad_policy_context(adapt_mgr, model, pol["mode"], pol["spec"],
                                      pol["adapter_rec"], pol["adapter_id"], sched_step) as ctx:
                ev = _evaluate_encoded_pairs(model, ref_shadow, tok, enc_clone, beta,
                                             include_tokens=False, include_hidden=False)
                loss = ev["loss"]
                # Branch gradient expressions at the current point: exact first-order split.
                chosen_expr = None
                rejected_expr = None
                n = len(ev["pairs"])
                for po in ev["pairs"]:
                    coeff_c = (po["d_loss_d_logp_chosen"].detach() / n)
                    coeff_r = (po["d_loss_d_logp_rejected"].detach() / n)
                    term_c = coeff_c * po["policy_chosen_sum"]
                    term_r = coeff_r * po["policy_rejected_sum"]
                    chosen_expr = term_c if chosen_expr is None else chosen_expr + term_c
                    rejected_expr = term_r if rejected_expr is None else rejected_expr + term_r
                grads = _autograd_grads(loss, ctx, retain_graph=True)
                grad_c = _autograd_grads(chosen_expr, ctx, retain_graph=True)
                grad_r = _autograd_grads(rejected_expr, ctx, retain_graph=False)
                branch_report = _branch_grad_report(grad_c, grad_r, grads)
                loss_val = float(loss.detach().item())
            pair_summaries = []
            for enc, po in zip(enc_clone, ev["pairs"]):
                pair_summaries.append({
                    "row_id": enc.get("row_id"), "content_hash": enc.get("content_hash"),
                    "identical_completions": bool(enc["identical_completions"]),
                    "prefix_tokens": int(enc["prefix_len"]),
                    "chosen_response_tokens": int(enc["chosen"]["response_len"]),
                    "rejected_response_tokens": int(enc["rejected"]["response_len"]),
                    "policy_chosen_logprob": float(po["policy_chosen_sum"].detach().item()),
                    "policy_rejected_logprob": float(po["policy_rejected_sum"].detach().item()),
                    "reference_chosen_logprob": float(po["reference_chosen_sum"].detach().item()),
                    "reference_rejected_logprob": float(po["reference_rejected_sum"].detach().item()),
                    "policy_margin": float(po["policy_margin"].detach().item()),
                    "reference_margin": float(po["reference_margin"].detach().item()),
                    "margin_diff": float(po["margin_diff"].detach().item()),
                    "z": float(po["z"].detach().item()),
                    "loss": float(po["loss"].detach().item()),
                    "d_loss_d_logp_chosen": float(po["d_loss_d_logp_chosen"].detach().item()),
                    "d_loss_d_logp_rejected": float(po["d_loss_d_logp_rejected"].detach().item()),
                    "chosen_grad_sign": "negative" if float(po["d_loss_d_logp_chosen"].detach().item()) < 0 else "nonnegative",
                    "rejected_grad_sign": "positive" if float(po["d_loss_d_logp_rejected"].detach().item()) > 0 else "nonpositive",
                })
            point = _apply_policy_update(
                ws, pm, adapt_mgr, model, tok, ctx, grads, opt_cfg, sched_step,
                pol["spec"], pol["adapter_rec"], pol["adapter_id"], pol["layer_rates"],
                loss_value=loss_val, objective_label="dpo",
                extra_point={
                    "beta": float(beta), "swapped": bool(swap),
                    "step": step_i + 1, "steps_requested": steps,
                    "pairs_count": len(pair_summaries), "pairs": pair_summaries,
                    "branch_gradients": branch_report,
                    "grad_stats": _grad_stats(grads),
                    "dataset": fetched["dataset"], "rows_fingerprint": fetched["rows_fingerprint"],
                    "bound_model_version_before": int(getattr(model, "version", 0) or 0),
                    "labels": {
                        "authoritative": "DPO loss, token log-probabilities, margins and gradients computed by Python/PyTorch forwards on the active policy and frozen reference shadow",
                        "masking": "only response tokens (mask=1, including EOS) contribute to sequence log-probability sums",
                        "optimizer": "ticket 45 pure SGD/AdamW update math on the ticket 49 selected tensors or LoRA factors",
                        "reference": "frozen reference tensor digest and ticket 49 immutable base fingerprint checked before/after update",
                        "no_private_text": True,
                    },
                },
            )
            # Binding after commit for the point itself.
            point["bindings"] = _bindings(ws, pm, adapt_mgr, model, compat)
            points.append(point)
            pm.history.append(_sanitize_history_point(point))
            if len(pm.history) > MAX_HISTORY:
                pm.history = pm.history[-MAX_HISTORY:]
        out: dict[str, Any] = {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_dpo_update", "steps_completed": len(points),
            "beta": float(beta), "swapped": bool(swap),
            "points": points,
            "reference": _reference_summary(pm, adapt_mgr),
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }
        return out


# --------------------------------------------------------------- reward head
def reset_reward_head(ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        pm.head = _zero_head(model)
        pm.head_moments = {}
        _save_head(pm)
        pm.bump()
        return {"ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
                "kind": "preference_reward_head_reset",
                "reward_head": _head_summary(pm),
                "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
                "labels": copy.deepcopy(LABELS)}


def _head_summary(pm: PreferenceManager) -> dict[str, Any] | None:
    if pm.head is None:
        return None
    w = pm.head["weights"].detach().to(torch.float32)
    b = float(pm.head["bias"].detach().to(torch.float32).item())
    return {
        "enabled": True,
        "feature": pm.head.get("feature"),
        "hidden_size": int(w.numel()),
        "steps": int(pm.head.get("steps", 0) or 0),
        "revision": int(pm.head.get("revision", 0) or 0),
        "trained_pairs": int(pm.head.get("trained_pairs", 0) or 0),
        "weight_l2": float(torch.linalg.vector_norm(w.to(torch.float64)).item()),
        "weight_max_abs": float(w.abs().max().item()) if w.numel() else 0.0,
        "bias": b,
        "last_loss": pm.head.get("last_loss"),
        "weight_digest": _tensor_map_digest(_head_tensors(pm.head)),
        "history": copy.deepcopy(list(pm.head.get("history") or [])[-8:]),
        "label": "optional linear pairwise scalar reward head r = mean_pool(final_hidden_response_tokens) · w + b; trained/evaluated separately from policy DPO",
    }


def _pair_hidden_features(model: Any, encoded_pairs: Sequence[Mapping[str, Any]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    feats: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for enc in encoded_pairs:
            c = enc["chosen"]; r = enc["rejected"]
            fc = _seq_scores(model, c["ids"], c["response_start"], c["response_len"], need_hidden=True)["response_hidden_mean"]
            fr = _seq_scores(model, r["ids"], r["response_start"], r["response_len"], need_hidden=True)["response_hidden_mean"]
            feats.append((fc.detach().to(torch.float32), fr.detach().to(torch.float32)))
    return feats


def _head_forward(feats: Sequence[tuple[torch.Tensor, torch.Tensor]],
                  w: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    margins = []
    losses = []
    rc_list = []
    rr_list = []
    for fc, fr in feats:
        r_c = torch.dot(fc.to(torch.float32), w.to(torch.float32)) + b
        r_r = torch.dot(fr.to(torch.float32), w.to(torch.float32)) + b
        margin = r_c - r_r
        margins.append(margin)
        losses.append(F.softplus(-margin))
        rc_list.append(r_c)
        rr_list.append(r_r)
    return {"margins": margins, "losses": losses, "r_c": rc_list, "r_r": rr_list,
            "loss": torch.stack(losses).mean() if losses else None}


def train_reward_head(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    steps = _check_positive_int(body.get("steps", 1), "steps", 1, MAX_TRAIN_STEPS)
    limit = _check_positive_int(body.get("max_pairs", 4), "max_pairs", 1, MAX_PAIRS)
    opt_cfg = ADAPTMOD._parse_optimizer_config(body)
    swap = body.get("swap", False)
    if not isinstance(swap, bool):
        raise _err("invalid_request", "swap must be a boolean", reason="invalid_config", field="swap")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        if pm.head is None:
            pm.head = _zero_head(model)
            pm.head_moments = {}
        fetched = _fetch_pairs(corpus_store, body.get("dataset_id"), "train",
                               expected_revision=body.get("expected_revision"),
                               row_ids=body.get("row_ids"), limit=limit)
        if not fetched.get("available"):
            raise _err("empty_split", f"no preference training rows available ({fetched.get('reason')})",
                       status=409, reason=str(fetched.get("reason") or "empty_split"),
                       dataset=fetched.get("dataset"))
        encoded = []
        for row in fetched["rows"]:
            fields = _swap_fields(_row_fields(row)) if swap else _row_fields(row)
            enc = _encode_pair(tok, fields, max_seq_tokens=MAX_SEQ_TOKENS)
            enc["row_id"] = row.get("row_id"); enc["content_hash"] = row.get("content_hash")
            encoded.append(enc)
        version_before = int(getattr(model, "version", 0) or 0)
        live_before = ADAPTMOD._fingerprint_w(model.W)
        state_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        feats = _pair_hidden_features(model, encoded)
        points: list[dict[str, Any]] = []
        for step_i in range(steps):
            w = pm.head["weights"].detach().clone().requires_grad_(True)
            b = pm.head["bias"].detach().clone().requires_grad_(True)
            hfwd = _head_forward(feats, w, b)
            loss = hfwd["loss"]
            if not bool(torch.isfinite(loss).item()):
                raise _err("nonfinite_loss", "reward head loss is non-finite; update aborted", status=409,
                           reason="nonfinite_loss")
            gw, gb = torch.autograd.grad(loss, [w, b], allow_unused=False)
            if not (bool(torch.isfinite(gw).all().item()) and bool(torch.isfinite(gb).all().item())):
                raise _err("nonfinite_gradient", "reward head gradient is non-finite; update aborted",
                           status=409, reason="nonfinite_gradient")
            grads = {"weights": gw.detach().to(torch.float32).contiguous(),
                     "bias": gb.detach().to(torch.float32).contiguous()}
            clipped = OPTMOD.clip_global_norm(grads, opt_cfg.get("clip_norm"))
            sched = OPTMOD.schedule_multiplier(opt_cfg["schedule"], int(pm.head["steps"]))
            lr_eff = float(opt_cfg["lr"]) * float(sched["factor"])
            sw = ADAPTMOD._stage_optimizer_update(pm.head["weights"], clipped["clipped_grads"]["weights"],
                                                  lr_eff, opt_cfg, pm.head_moments.get("weights"))
            sb = ADAPTMOD._stage_optimizer_update(pm.head["bias"].reshape(1),
                                                  clipped["clipped_grads"]["bias"].reshape(1),
                                                  lr_eff, opt_cfg, pm.head_moments.get("bias"))
            pm.head["weights"] = sw["weight_after"].detach().to(torch.float32).contiguous()
            pm.head["bias"] = sb["weight_after"].reshape(()).detach().to(torch.float32).contiguous()
            pm.head_moments["weights"] = sw["state_after"]
            pm.head_moments["bias"] = sb["state_after"]
            pm.head["steps"] = int(pm.head["steps"]) + 1
            pm.head["revision"] = int(pm.head.get("revision", 0)) + 1
            pm.head["trained_pairs"] = len(feats)
            pm.head["last_loss"] = float(loss.detach().item())
            margins = [float(m.detach().item()) for m in hfwd["margins"]]
            acc = (sum(1 for m in margins if m > 0) / len(margins)) if margins else None
            point = {
                "step": step_i + 1,
                "loss": float(loss.detach().item()),
                "pairwise_accuracy": acc,
                "margins": margins,
                "mean_margin": (sum(margins) / len(margins)) if margins else None,
                "grad_norm": float(clipped["global_grad_norm"]),
                "gradients": {"weights_l2": float(torch.linalg.vector_norm(gw.detach().to(torch.float64)).item()),
                              "bias": float(gb.detach().item())},
                "update_l2": float(math.sqrt(float(sw["update_l2"]) ** 2 + float(sb["update_l2"]) ** 2)),
                "weight_change_l2": float(math.sqrt(float(sw["weight_change_l2"]) ** 2 + float(sb["weight_change_l2"]) ** 2)),
                "scheduled_lr": lr_eff,
                "reward_head_revision": int(pm.head["revision"]),
                "weights_digest": _tensor_map_digest(_head_tensors(pm.head)),
                "model_version": int(getattr(model, "version", 0) or 0),
            }
            points.append(point)
            pm.head["history"].append({k: point[k] for k in
                                       ("step", "loss", "pairwise_accuracy", "grad_norm", "update_l2",
                                        "reward_head_revision", "weights_digest")})
            pm.head["history"] = pm.head["history"][-32:]
        _save_head(pm)
        pm.bump()
        live_after = ADAPTMOD._fingerprint_w(model.W)
        state_after = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        return {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_reward_head_train",
            "steps_completed": len(points), "points": points,
            "swapped": bool(swap),
            "dataset": fetched["dataset"], "rows_fingerprint": fetched["rows_fingerprint"],
            "reward_head": _head_summary(pm),
            "policy_untouched": {
                "live_weights_unchanged": bool(live_before == live_after),
                "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
                "state_revision_unchanged": bool(state_before == state_after),
            },
            "reference": _reference_summary(pm, adapt_mgr),
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "labels": {**copy.deepcopy(LABELS),
                       "head": "pairwise Bradley-Terry logistic loss -log sigmoid(r(chosen)-r(rejected)) on mean-pooled response hidden states; backbone weights frozen during head training"},
        }


def _evaluate_head(ws: Any, model: Any, tok: Any, feat_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
                   head: Mapping[str, Any], beta: float | None = None) -> dict[str, Any]:
    w = head["weights"].detach().to(torch.float32)
    b = head["bias"].detach().to(torch.float32)
    with torch.no_grad():
        fwd = _head_forward(feat_pairs, w, b)
        margins = [float(m.detach().item()) for m in fwd["margins"]]
    wins = sum(1 for m in margins if m > 0)
    ties = sum(1 for m in margins if abs(m) < 1e-12)
    n = len(margins)
    return {
        "available": n > 0,
        "pairs_evaluated": n,
        "pairwise_accuracy": (wins / n) if n else None,
        "wins": wins, "ties": ties, "losses": n - wins - ties,
        "mean_reward_margin": (sum(margins) / n) if n else None,
        "mean_pairwise_logistic_loss": float(fwd["loss"].detach().item()) if fwd["loss"] is not None else None,
        "margins": margins,
        "reward_head_steps": int(head.get("steps", 0) or 0),
        "reward_head_revision": int(head.get("revision", 0) or 0),
        "weights_digest": _tensor_map_digest(_head_tensors(head)),
        "label": "separate reward-head pairwise evaluation: fraction of held-out pairs with r(chosen) > r(rejected); headlines not mixed with DPO policy accuracy",
    }


def evaluate_reward_head(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    try:
        split_req = EVALMOD._parse_split_request(body)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    split = split_req["split"]
    if split not in ("validation", "test"):
        raise _err("invalid_request", "reward-head held-out evaluation requires split validation or test",
                   reason="invalid_split", field="split")
    limit = _check_positive_int(body.get("max_pairs", 8), "max_pairs", 1, MAX_EVAL_PAIRS)
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        fetched = _fetch_pairs(corpus_store, split_req.get("dataset_id"), split,
                               expected_revision=split_req.get("expected_revision"), limit=limit)
        dataset_meta = fetched["dataset"]
        split_meta = {
            "name": split, "heldout": True, "explicit_final_test": split == "test",
            "final_test_confirmed": bool(split_req.get("confirm_final_test")),
            "purpose": "explicit final test (requires confirmation and is recorded in the workspace final-test ledger)"
            if split == "test" else "validation held-out split (tuning/selection only)",
        }
        if not fetched.get("available"):
            return {"ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
                    "kind": "preference_reward_head_evaluate", "available": False,
                    "reason": fetched.get("reason"), "dataset": dataset_meta, "split": split_meta,
                    "reward_head": _head_summary(pm), "result": None,
                    "final_test_ledger": {"recorded": False,
                                          "reason": "evaluation_unavailable"},
                    "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
                    "labels": copy.deepcopy(LABELS)}
        if pm.head is None:
            raise _err("invalid_request", "create/train the optional pairwise reward head first",
                       reason="reward_head_missing", field="reward_head")
        encoded = []
        for row in fetched["rows"]:
            enc = _encode_pair(tok, _row_fields(row), max_seq_tokens=MAX_SEQ_TOKENS)
            enc["row_id"] = row.get("row_id"); enc["content_hash"] = row.get("content_hash")
            encoded.append(enc)
        rng_before = torch.get_rng_state().clone()
        live_before = ADAPTMOD._fingerprint_w(model.W)
        version_before = int(getattr(model, "version", 0) or 0)
        state_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        feats = _pair_hidden_features(model, encoded)
        result = _evaluate_head(ws, model, tok, feats, pm.head)
        rng_after = torch.get_rng_state()
        out: dict[str, Any] = {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_reward_head_evaluate", "available": True, "reason": None,
            "dataset": dataset_meta, "split": split_meta,
            "rows_fingerprint": fetched["rows_fingerprint"],
            "pairs_evaluated": result["pairs_evaluated"],
            "result": result,
            "reward_head": _head_summary(pm),
            "live_state_safety": {
                "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
                "live_weights_unchanged": bool(live_before == ADAPTMOD._fingerprint_w(model.W)),
                "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
                "state_revision_unchanged": bool(
                    state_before == (int(rt.S.revision) if getattr(rt, "S", None) is not None else 0)),
                "label": "reward-head evaluation ran forwards under no_grad; live policy/session unchanged",
            },
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }
        if split == "test" and bool(split_req.get("confirm_final_test")):
            live_fp = ADAPTMOD._fingerprint_w(model.W)
            enabled_ids = sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters)
            provenance = {
                "source": "preference_reward_head_evaluate",
                "model_id": rt.model_id, "model_revision": int(rt.model_revision),
                "state_revision": state_before, "model_version": version_before,
                "preference_revision": int(pm.revision), "base_key": adapt_mgr.base_key,
                "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
                "live_fingerprint": live_fp,
                "reward_head_revision": int(pm.head["revision"]),
                "reward_head_steps": int(pm.head["steps"]),
                "reward_head_digest": result["weights_digest"],
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "enabled_adapter_ids": enabled_ids,
            }
            summary = {
                "source": "preference_reward_head_evaluate",
                "pairs_evaluated": result["pairs_evaluated"],
                "pairwise_accuracy": result["pairwise_accuracy"],
                "mean_reward_margin": result["mean_reward_margin"],
                "mean_pairwise_logistic_loss": result["mean_pairwise_logistic_loss"],
                "reward_head_revision": int(pm.head["revision"]),
                "reward_head_steps": int(pm.head["steps"]),
                "model_version": version_before, "model_revision": int(rt.model_revision),
                "preference_revision": int(pm.revision),
                "base_key": adapt_mgr.base_key,
                "live_fingerprint": live_fp,
                "reward_head_digest": result["weights_digest"],
                "provenance": provenance,
            }
            try:
                entry = EVALMOD.EvalStore(ws.workspace_dir).record_final_test(
                    run_id=f"prefrh-{uuid.uuid4().hex[:10]}",
                    checkpoint_ids=[f"base:{adapt_mgr.base_key}", f"policy:{live_fp}",
                                    f"reward_head:{result['weights_digest']}"],
                    dataset=dataset_meta, split="test", summary=summary,
                    record_type="preference_reward_head_evaluate")
            except EVALMOD.EvalError as exc:
                raise _err(exc.code, exc.message, status=exc.status,
                           **copy.deepcopy(exc.details)) from None
            out["final_test_record"] = entry
            out["final_test_ledger"] = {
                "recorded": True,
                "ledger": "ticket-48 owner-private workspace final_tests.json",
                "entry": copy.deepcopy(entry), "run_id": entry.get("run_id"),
                "source": "preference_reward_head_evaluate", "no_private_text": True,
                "label": "confirmed reward-head test evaluation exposure appended to shared final-test ledger",
            }
        else:
            out["final_test_ledger"] = {
                "recorded": False,
                "reason": "not_test_split" if split != "test" else "unconfirmed",
                "label": "only successful confirmed split=test held-out evaluations are appended to the shared ledger",
            }
        return out


# ---------------------------------------------------------- held-out evaluation
def evaluate_preference(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    beta = _check_prob(body.get("beta", DEFAULT_BETA), "beta")
    limit = _check_positive_int(body.get("max_pairs", 16), "max_pairs", 1, MAX_EVAL_PAIRS)
    include_head = body.get("include_reward_head", True)
    if not isinstance(include_head, bool):
        raise _err("invalid_request", "include_reward_head must be a boolean", reason="invalid_config",
                   field="include_reward_head")
    try:
        split_req = EVALMOD._parse_split_request(body)
    except EVALMOD.EvalError as exc:
        raise _err(exc.code, exc.message, status=exc.status, **copy.deepcopy(exc.details)) from None
    split = split_req["split"]
    if split not in ("validation", "test"):
        raise _err("invalid_request", "held-out preference evaluation requires split validation or test",
                   reason="invalid_split", field="split")
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        fetched = _fetch_pairs(corpus_store, split_req.get("dataset_id"), split,
                               expected_revision=split_req.get("expected_revision"), limit=limit)
        dataset_meta = fetched["dataset"]
        split_meta = {
            "name": split, "heldout": True, "explicit_final_test": split == "test",
            "final_test_confirmed": bool(split_req.get("confirm_final_test")),
            "purpose": ("explicit final test (requires confirmation and is recorded in the workspace final-test ledger)"
                        if split == "test" else "validation held-out split (tuning/selection only)"),
            "label": ("confirmed final test is recorded in the ticket-48 workspace final-test ledger"
                      if split == "test" else "validation tuning evidence; not final test"),
        }
        if not fetched.get("available"):
            return {"ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
                    "kind": "preference_evaluate", "available": False,
                    "reason": fetched.get("reason"), "dataset": dataset_meta, "split": split_meta,
                    "beta": float(beta), "policy": None, "reward_head_result": None,
                    "final_test_ledger": {"recorded": False, "reason": "evaluation_unavailable"},
                    "reference": _reference_summary(pm, adapt_mgr),
                    "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
                    "labels": copy.deepcopy(LABELS)}
        encoded = []
        for row in fetched["rows"]:
            enc = _encode_pair(tok, _row_fields(row), max_seq_tokens=MAX_SEQ_TOKENS)
            enc["row_id"] = row.get("row_id"); enc["content_hash"] = row.get("content_hash")
            encoded.append(enc)
        ref_shadow = _ref_shadow(pm, model)
        rng_before = torch.get_rng_state().clone()
        live_before = ADAPTMOD._fingerprint_w(model.W)
        version_before = int(getattr(model, "version", 0) or 0)
        state_before = int(rt.S.revision) if getattr(rt, "S", None) is not None else 0
        with torch.no_grad():
            ev = _evaluate_encoded_pairs(model, ref_shadow, tok, encoded, beta)
        margins = [float(p["policy_margin"].detach().item()) for p in ev["pairs"]]
        ref_margins = [float(p["reference_margin"].detach().item()) for p in ev["pairs"]]
        losses = [float(p["loss"].detach().item()) for p in ev["pairs"]]
        wins = sum(1 for m in margins if m > 1e-12)
        ties = sum(1 for m in margins if abs(m) <= 1e-12)
        ref_wins = sum(1 for m in ref_margins if m > 1e-12)
        n = len(margins)
        policy_metrics = {
            "pairs_evaluated": n,
            "preference_accuracy": wins / n if n else None,
            "reference_preference_accuracy": ref_wins / n if n else None,
            "wins": wins, "ties": ties, "losses": n - wins - ties,
            "mean_policy_margin": (sum(margins) / n) if n else None,
            "mean_reference_margin": (sum(ref_margins) / n) if n else None,
            "mean_dpo_loss": (sum(losses) / n) if n else None,
            "identical_completions": int(sum(1 for e in encoded if e["identical_completions"])),
            "accuracy_definition": "fraction of held-out preference pairs with log pi(chosen|prompt) - log pi(rejected|prompt) > 0; exact ties counted separately",
            "beta": float(beta),
        }
        head_result = None
        if include_head and pm.head is not None:
            feats = _pair_hidden_features(model, encoded)
            head_result = _evaluate_head(ws, model, tok, feats, pm.head, beta=beta)
        rng_after = torch.get_rng_state()
        live_fp = ADAPTMOD._fingerprint_w(model.W)
        bindings = _bindings(ws, pm, adapt_mgr, model, compat)
        out: dict[str, Any] = {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_evaluate", "available": True, "reason": None,
            "dataset": dataset_meta, "split": split_meta, "beta": float(beta),
            "rows_fingerprint": fetched["rows_fingerprint"],
            "pairs_evaluated": n,
            "policy": policy_metrics,
            "reward_head_result": head_result,
            "reward_head": _head_summary(pm),
            "reference": _reference_summary(pm, adapt_mgr),
            "live_state_safety": {
                "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
                "live_weights_unchanged": bool(live_before == live_fp),
                "model_version_unchanged": bool(version_before == int(getattr(model, "version", 0) or 0)),
                "state_revision_unchanged": bool(
                    state_before == (int(rt.S.revision) if getattr(rt, "S", None) is not None else 0)),
                "live_fingerprint_before": live_before, "live_fingerprint_after": live_fp,
                "label": "held-out evaluation forwards run under no_grad on live policy + frozen reference shadow; no live state mutated",
            },
            "bindings": bindings,
            "labels": copy.deepcopy(LABELS),
            "evaluation_definitions_url": "/api/preference/definitions",
        }
        if split == "test" and bool(split_req.get("confirm_final_test")):
            enabled_ids = sorted(aid for aid in adapt_mgr.enabled if aid in adapt_mgr.adapters)
            provenance = {
                "source": "preference_evaluate",
                "model_id": rt.model_id, "model_revision": int(rt.model_revision),
                "state_revision": state_before, "model_version": version_before,
                "preference_revision": int(pm.revision), "base_key": adapt_mgr.base_key,
                "base_fingerprint": (adapt_mgr.base_meta or {}).get("fingerprint"),
                "live_fingerprint": live_before,
                "reference_fingerprint": (pm.reference_meta or {}).get("fingerprint"),
                "reference_tensor_digest": pm.reference_digest,
                "config_digest": compat.get("config_digest"),
                "tokenizer_fingerprint": compat.get("tokenizer_fingerprint"),
                "enabled_adapter_ids": enabled_ids,
                "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
                "beta": float(beta),
            }
            summary = {
                "source": "preference_evaluate",
                "pairs_evaluated": n,
                "preference_accuracy": policy_metrics["preference_accuracy"],
                "reference_preference_accuracy": policy_metrics["reference_preference_accuracy"],
                "mean_policy_margin": policy_metrics["mean_policy_margin"],
                "mean_reference_margin": policy_metrics["mean_reference_margin"],
                "mean_dpo_loss": policy_metrics["mean_dpo_loss"],
                "beta": float(beta),
                "model_revision": int(rt.model_revision),
                "model_version": version_before,
                "preference_revision": int(pm.revision),
                "base_key": adapt_mgr.base_key,
                "live_fingerprint": live_before,
                "reference_fingerprint": (pm.reference_meta or {}).get("fingerprint"),
                "enabled_adapter_ids": enabled_ids,
                "selective_targets": sorted(adapt_mgr.selective_delta.keys()),
                "reward_head_accuracy": (head_result or {}).get("pairwise_accuracy") if head_result else None,
                "provenance": provenance,
            }
            checkpoint_ids = [f"base:{adapt_mgr.base_key}", f"policy:{live_before}",
                              f"reference:{pm.reference_digest}"]
            checkpoint_ids.extend([f"adapter:{aid}" for aid in enabled_ids])
            try:
                entry = EVALMOD.EvalStore(ws.workspace_dir).record_final_test(
                    run_id=f"pref-{uuid.uuid4().hex[:12]}",
                    checkpoint_ids=checkpoint_ids, dataset=dataset_meta, split="test",
                    summary=summary, record_type="preference_evaluate")
            except EVALMOD.EvalError as exc:
                raise _err(exc.code, exc.message, status=exc.status,
                           **copy.deepcopy(exc.details)) from None
            out["final_test_record"] = entry
            out["final_test_ledger"] = {
                "recorded": True,
                "ledger": "ticket-48 owner-private workspace final_tests.json",
                "entry": copy.deepcopy(entry), "run_id": entry.get("run_id"),
                "source": "preference_evaluate", "no_private_text": True,
                "label": "confirmed preference test evaluation exposure appended to shared final-test ledger",
            }
        else:
            out["final_test_ledger"] = {
                "recorded": False,
                "reason": "not_test_split" if split != "test" else "unconfirmed",
                "label": "only successful confirmed split=test held-out evaluations are appended to the shared ledger",
            }
        # Track held-out accuracy with the policy/reference binding (validation and test both recorded as tracking).
        if pm.head is not None and head_result is None and include_head:
            pass
        pm.last_heldout = {
            "split": split, "at": time.time(), "pairs_evaluated": n,
            "preference_accuracy": policy_metrics["preference_accuracy"],
            "reference_preference_accuracy": policy_metrics["reference_preference_accuracy"],
            "mean_policy_margin": policy_metrics["mean_policy_margin"],
            "mean_dpo_loss": policy_metrics["mean_dpo_loss"],
            "reward_head_accuracy": (head_result or {}).get("pairwise_accuracy") if head_result else None,
            "dataset_id": dataset_meta.get("dataset_id"),
            "dataset_revision": dataset_meta.get("dataset_revision"),
            "rows_fingerprint": fetched["rows_fingerprint"],
            "model_version": version_before, "model_revision": int(rt.model_revision),
            "preference_revision": int(pm.revision),
            "live_fingerprint": live_before, "reference_digest": pm.reference_digest,
        }
        pm.timeline.append({
            "kind": "heldout_eval", "split": split, "at": time.time(),
            "model_version": version_before, "model_revision": int(rt.model_revision),
            "preference_revision": int(pm.revision), "live_fingerprint": live_before,
            "preference_accuracy": policy_metrics["preference_accuracy"],
            "reference_preference_accuracy": policy_metrics["reference_preference_accuracy"],
            "mean_dpo_loss": policy_metrics["mean_dpo_loss"],
            "reward_head_accuracy": pm.last_heldout.get("reward_head_accuracy"),
            "rows_fingerprint": fetched["rows_fingerprint"],
            "warnings": [],
            "final_test_recorded": bool(out.get("final_test_ledger", {}).get("recorded")),
        })
        if len(pm.timeline) > MAX_TIMELINE:
            pm.timeline = pm.timeline[-MAX_TIMELINE:]
        pm.bump()
        out["bindings"] = _bindings(ws, pm, adapt_mgr, model, compat)
        out["tracking"] = _tracking_summary(pm)
        return out


# -------------------------------------------------------- on-policy demonstration
def _reward_value(fn: str, gen_ids: Sequence[int], prefix_ids: Sequence[int], *,
                  target_tokens: int, eos_id: int | None) -> float:
    tokens = [int(t) for t in gen_ids if (eos_id is None or int(t) != int(eos_id))]
    if fn == "target_length":
        return 1.0 / (1.0 + abs(len(tokens) - int(target_tokens)))
    if fn == "distinct_tokens":
        return (len(set(tokens)) / len(tokens)) if tokens else 0.0
    if fn == "no_repeat_trigram":
        if len(tokens) < 3:
            return 1.0 if tokens else 0.0
        grams = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
        return len(set(grams)) / len(grams)
    if fn == "no_prompt_echo":
        if not tokens:
            return 0.0
        echo = len(set(tokens) & set(int(x) for x in prefix_ids))
        return max(0.0, 1.0 - echo / len(tokens))
    raise _err("invalid_request", f"unknown reward function {fn!r}", reason="invalid_config", field="reward_fn")


def _sample_group(model: Any, tok: Any, prefix_ids: Sequence[int], *, group_size: int,
                  max_new_tokens: int, temperature: float, seed: int) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(int(seed) & ((1 << 63) - 1))
    prefix = [int(x) for x in prefix_ids]
    eos = getattr(tok, "eos_id", None)
    samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for gi in range(group_size):
            ids = list(prefix)
            gen_ids: list[int] = []
            stopped = False
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    ids_t = torch.tensor([ids], dtype=torch.long)
                    pos = torch.arange(len(ids), dtype=torch.float32)
                    out = model.forward(ids_t, pos, logits="last")
                    logits = out.logits[0].to(torch.float32) / float(temperature)
                    if not bool(torch.isfinite(logits).all().item()):
                        raise _err("nonfinite_sample_logits", "sampling logits are non-finite", status=409,
                                   reason="nonfinite_sample_logits")
                    probs = F.softmax(logits, dim=-1).unsqueeze(0)
                    nid = int(torch.multinomial(probs, num_samples=1, generator=gen).reshape(-1)[0].item())
                    ids.append(nid)
                    gen_ids.append(nid)
                    if eos is not None and nid == int(eos):
                        stopped = True
                        break
            samples.append({
                "sample_index": gi,
                "prefix_ids": list(prefix),
                "generated_ids": gen_ids,
                "full_ids": list(prefix) + gen_ids,
                "response_start": len(prefix),
                "response_len": len(gen_ids),
                "stopped_on_eos": bool(stopped),
                "decoded_text": tok.decode(gen_ids),
                "raw_piece_text": [_token_text(tok, t) for t in gen_ids],
            })
    return samples


def _warnings_for(entropy: float | None, reward_std: float, identical_ratio: float,
                  kl_est: float | None, prior_entropies: Sequence[float]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if entropy is not None and entropy < 0.5:
        out.append({"code": "low_entropy", "severity": "warning",
                    "message": "mean generated-token entropy is below 0.5 nats"})
    if reward_std < 1e-8:
        out.append({"code": "zero_reward_variance", "severity": "info",
                    "message": "all group rewards are equal; advantages are zero"})
    if identical_ratio >= 0.75:
        out.append({"code": "identical_samples", "severity": "warning",
                    "message": "at least 75% of group samples are identical token sequences"})
    if entropy is not None and prior_entropies:
        first = float(prior_entropies[0])
        if first > 0.5 and entropy < 0.5 * first:
            out.append({"code": "entropy_drop", "severity": "warning",
                        "message": "mean token entropy dropped by more than half from the first tracked step"})
    if kl_est is not None and kl_est > 1.0:
        out.append({"code": "high_reference_kl", "severity": "warning",
                    "message": "mean k3 reference-KL estimate exceeds 1 nat/token"})
    return out


def _sanitize_history_point(point: Mapping[str, Any]) -> dict[str, Any]:
    """History keeps numeric/binding provenance only (no sampled or prompt text)."""
    out = copy.deepcopy(dict(point))
    out.pop("prompt_text", None)
    if isinstance(out.get("samples"), list):
        clean_samples = []
        for s in out["samples"]:
            if not isinstance(s, Mapping):
                continue
            clean_samples.append({
                "sample_index": s.get("sample_index"),
                "token_count": len(s.get("generated_token_ids") or []),
                "stopped_on_eos": s.get("stopped_on_eos"),
                "reward": s.get("reward"), "advantage": s.get("advantage"),
                "sequence_logprob_policy": s.get("sequence_logprob_policy"),
                "kl_estimate_mean": s.get("kl_estimate_mean"),
                "mean_token_entropy": s.get("mean_token_entropy"),
            })
        out["samples"] = clean_samples
        out["samples_text_omitted_in_history"] = True
    if isinstance(out.get("pairs"), list):
        for p in out["pairs"]:
            if isinstance(p, dict):
                p.pop("text", None)
    return out


def on_policy_demo(ws: Any, body: Mapping[str, Any], corpus_store: Any) -> dict[str, Any]:
    body = body if isinstance(body, Mapping) else {}
    rt = ws.runtime
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        raise _err("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    reward_fn = _check_choice(body.get("reward_fn"), "reward_fn", tuple(REWARD_FUNCTIONS.keys()), DEFAULT_REWARD_FN)
    target_tokens = _check_positive_int(body.get("target_tokens", DEFAULT_TARGET_TOKENS), "target_tokens", 1, 64)
    group_size = _check_positive_int(body.get("group_size", DEFAULT_GROUP), "group_size", 1, MAX_GROUP_SIZE)
    max_new = _check_positive_int(body.get("max_new_tokens", DEFAULT_MAX_NEW), "max_new_tokens", 1, MAX_NEW_TOKENS)
    steps = _check_positive_int(body.get("steps", 1), "steps", 1, MAX_ONPOLICY_STEPS)
    temperature = _check_prob(body.get("temperature", 0.8), "temperature")
    if temperature > 5.0:
        raise _err("invalid_request", "temperature must be in (0, 5]", reason="invalid_config", field="temperature")
    kl_coef = _check_nonneg(body.get("kl_coef", DEFAULT_KL_COEF), "kl_coef", max_v=10.0)
    seed = body.get("seed", 42)
    if not _is_int(seed) or int(seed) < 0 or int(seed) > 2**63 - 1:
        raise _err("invalid_request", "seed must be a non-negative integer", reason="invalid_config", field="seed")
    seed = int(seed)
    opt_cfg = ADAPTMOD._parse_optimizer_config(body)
    prompt_text = body.get("prompt")
    pair_index = body.get("pair_index", 0)
    if prompt_text is not None:
        if not isinstance(prompt_text, str) or not prompt_text.strip() or len(prompt_text) > MAX_PROMPT_CHARS:
            raise _err("invalid_request", f"prompt must be a non-empty string up to {MAX_PROMPT_CHARS} chars",
                       reason="invalid_prompt", field="prompt")
        prompt_source = {"source": "user_prompt", "dataset_id": None, "row_id": None}
    else:
        if not _is_int(pair_index) or int(pair_index) < 0 or int(pair_index) > 1000:
            raise _err("invalid_request", "pair_index must be a non-negative integer", reason="invalid_config",
                       field="pair_index")
        fetched_prompt = _fetch_pairs(corpus_store, body.get("dataset_id"), "train",
                                      expected_revision=body.get("expected_revision"), limit=MAX_PAIRS)
        if not fetched_prompt.get("available"):
            raise _err("invalid_request", "provide a prompt or choose a preference dataset with train rows",
                       reason="missing_prompt", field="prompt")
        rows = fetched_prompt["rows"]
        row = rows[int(pair_index) % len(rows)]
        prompt_text = str(_row_fields(row).get("prompt") or "")
        if not prompt_text.strip():
            prompt_text = str(_row_fields(row).get("chosen") or "")
        prompt_source = {"source": "preference_train_row_prompt", "dataset_id": body.get("dataset_id"),
                         "row_id": row.get("row_id"),
                         "dataset_revision": fetched_prompt["dataset"].get("dataset_revision")}
    template = REFERENCE_PROMPT_TEMPLATE.format(prompt=prompt_text) if prompt_text else REFERENCE_EMPTY_PROMPT_TEMPLATE
    with ws.model_lock:
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        pol = _resolve_policy_mode(model, tok, adapt_mgr, body)
        prefix_ids = [int(x) for x in tok.encode(template)]
        if not prefix_ids:
            prefix_ids = [int(getattr(tok, "bos_id", 0) or 0)]
        if len(prefix_ids) + max_new > MAX_SEQ_TOKENS:
            raise _err("invalid_request", f"prompt plus {max_new} generated tokens exceeds {MAX_SEQ_TOKENS} tokens",
                       status=413, reason="sequence_too_long")
        ref_shadow = _ref_shadow(pm, model)
        points: list[dict[str, Any]] = []
        for step_i in range(steps):
            seed_step = (seed * 1000003 + step_i * 9176) & ((1 << 63) - 1)
            samples = _sample_group(model, tok, prefix_ids, group_size=group_size,
                                    max_new_tokens=max_new, temperature=float(temperature), seed=seed_step)
            eos_id = getattr(tok, "eos_id", None)
            rewards = [_reward_value(reward_fn, s["generated_ids"], prefix_ids,
                                     target_tokens=target_tokens, eos_id=eos_id) for s in samples]
            baseline = sum(rewards) / len(rewards)
            advantages = [r - baseline for r in rewards]
            zero_adv = all(abs(a) <= 1e-12 for a in advantages)
            reward_mean = baseline
            reward_std = math.sqrt(sum((r - baseline) ** 2 for r in rewards) / len(rewards))
            seqs = [tuple(s["generated_ids"]) for s in samples]
            identical_ratio = (max(seqs.count(s) for s in seqs) / len(seqs)) if seqs else 0.0
            prior_entropies = [float(t["entropy_nats"]) for t in pm.timeline
                               if t.get("kind") == "on_policy" and t.get("entropy_nats") is not None]
            sched_step = (int(adapt_mgr.selective_updates) if pol["mode"] == "selective"
                          else int(((pol["adapter_rec"] or {}).get("meta") or {}).get("step_count", 0) or 0))
            with _grad_policy_context(adapt_mgr, model, pol["mode"], pol["spec"],
                                      pol["adapter_rec"], pol["adapter_id"], sched_step) as ctx:
                sample_evals = []
                token_entropies = []
                kl_terms = []
                seq_lps = []
                for s in samples:
                    sc = _seq_scores(model, s["full_ids"], s["response_start"], s["response_len"],
                                     need_entropy=True)
                    with torch.no_grad():
                        ref_sc = _seq_scores(ref_shadow, s["full_ids"], s["response_start"], s["response_len"])
                    seq_lp = sc["sum"]
                    seq_lps.append(seq_lp)
                    ent = sc["token_entropy"]
                    token_entropies.append(ent)
                    r_diff = ref_sc["token_logprobs"].detach() - sc["token_logprobs"]
                    r_clamped = torch.clamp(r_diff.to(torch.float32), max=20.0)
                    k3_tok = torch.expm1(r_clamped) - r_clamped
                    kl_terms.append(k3_tok)
                    sample_evals.append({"seq_lp": seq_lp, "token_logprobs": sc["token_logprobs"],
                                         "ref_token_logprobs": ref_sc["token_logprobs"],
                                         "kl_tokens": k3_tok, "token_entropy": ent})
                policy_terms = []
                for adv, ev in zip(advantages, sample_evals):
                    policy_terms.append((-float(adv)) * ev["seq_lp"])
                policy_loss = torch.stack(policy_terms).mean()
                kl_means = torch.stack([k.mean() for k in kl_terms]).mean()
                kl_loss = float(kl_coef) * kl_means
                total_loss = policy_loss + kl_loss
                if not bool(torch.isfinite(total_loss).item()):
                    raise _err("nonfinite_loss", "on-policy objective is non-finite; update aborted", status=409,
                               reason="nonfinite_loss")
                grads = _autograd_grads(total_loss, ctx, retain_graph=False)
                loss_val = float(total_loss.detach().item())
                policy_loss_val = float(policy_loss.detach().item())
                kl_loss_val = float(kl_loss.detach().item())
                kl_est = float(kl_means.detach().item())
                all_ent = torch.cat(token_entropies) if token_entropies else torch.zeros(0)
                entropy_mean = float(all_ent.mean().detach().item()) if all_ent.numel() else None
                token_kl_flat = torch.cat(kl_terms) if kl_terms else torch.zeros(0)
            # Build sample table before commit (policy logprobs are from pre-update policy).
            sample_rows = []
            for idx, (s, ev) in enumerate(zip(samples, sample_evals)):
                sample_rows.append({
                    "sample_index": idx,
                    "generated_token_ids": [int(x) for x in s["generated_ids"]],
                    "token_texts": list(s["raw_piece_text"]),
                    "decoded_text": s["decoded_text"],
                    "stopped_on_eos": bool(s["stopped_on_eos"]),
                    "reward": float(rewards[idx]),
                    "advantage": float(advantages[idx]),
                    "sequence_logprob_policy": float(ev["seq_lp"].detach().item()),
                    "token_logprobs_policy": [float(x) for x in ev["token_logprobs"].detach().double().tolist()],
                    "token_logprobs_reference": [float(x) for x in ev["ref_token_logprobs"].detach().double().tolist()],
                    "kl_estimate_tokens": [float(x) for x in ev["kl_tokens"].detach().double().tolist()],
                    "kl_estimate_mean": float(ev["kl_tokens"].mean().detach().item()),
                    "mean_token_entropy": float(ev["token_entropy"].mean().detach().item()),
                    "label": "sampled completion from current policy; reward/baseline/advantage are derived numeric values",
                })
            warnings = _warnings_for(entropy_mean, reward_std, identical_ratio, kl_est, prior_entropies)
            point = _apply_policy_update(
                ws, pm, adapt_mgr, model, tok, ctx, grads, opt_cfg, sched_step,
                pol["spec"], pol["adapter_rec"], pol["adapter_id"], pol["layer_rates"],
                loss_value=loss_val, objective_label="on_policy_group_policy_gradient",
                extra_point={
                    "step": step_i + 1, "steps_requested": steps,
                    "reward_function": reward_fn, "reward_params": {"target_tokens": int(target_tokens)},
                    "rewards": [float(r) for r in rewards],
                    "reward_mean": float(reward_mean), "reward_std": float(reward_std),
                    "baseline": float(baseline), "baseline_estimator": "group_mean_reward_including_sample",
                    "advantages": [float(a) for a in advantages],
                    "advantage_mean": float(sum(advantages) / len(advantages)),
                    "zero_advantage": bool(zero_adv),
                    "policy_loss": policy_loss_val, "kl_loss": kl_loss_val,
                    "kl_estimate_mean_nats_per_token": kl_est,
                    "kl_estimator": "k3 exp(r)-r-1 with r=log pi_ref - log pi_policy, token mean, r clamped at 20 for float safety",
                    "entropy_nats": entropy_mean,
                    "identical_sample_ratio": float(identical_ratio),
                    "group_size": group_size, "max_new_tokens": max_new,
                    "temperature": float(temperature), "seed_used": int(seed_step),
                    "warnings": warnings,
                    "samples": sample_rows,
                    "grad_stats": _grad_stats(grads),
                    "sampling_assumptions": {
                        "policy": "samples generated sequentially from the current live policy (autoregressive, no cache reuse)",
                        "decoding": "temperature scaling then unnormalized multinomial sampling using a local seeded torch.Generator; no top-k/top-p filtering",
                        "stopping": "stop after EOS token is generated or max_new_tokens reached; EOS is scored in log-probability and excluded from reward content tokens",
                        "prompt_template": "Prompt:\\n{prompt}\\n\\nResponse:\\n" if prompt_text else "Response:\\n",
                        "estimator": "GRPO-style group-mean baseline (including the sample), full-sequence REINFORCE policy gradient with detached advantages plus differentiable token-mean k3 reference-KL penalty",
                        "limitations": "bounded demonstration on one prompt/group; small group/single-sample estimates are high variance and not an unbiased production RLHF estimator",
                    },
                    "label": "on-policy sampled values are labeled sampled; objective/KL/gradients/updates are authoritative Python/PyTorch calculations",
                },
            )
            point["bindings"] = _bindings(ws, pm, adapt_mgr, model, compat)
            point["kind"] = "on_policy_update"
            point["prompt_source"] = copy.deepcopy(prompt_source)
            point["prompt_text"] = prompt_text
            points.append(point)
            pm.latest_warnings = copy.deepcopy(warnings)
            timeline_entry = {
                "kind": "on_policy", "step": int(pm.revision),
                "at": time.time(),
                "model_version": int(getattr(model, "version", 0) or 0),
                "model_revision": int(rt.model_revision),
                "preference_revision": int(pm.revision),
                "live_fingerprint": ADAPTMOD._fingerprint_w(model.W),
                "reference_unchanged": bool(point["reference"]["unchanged"]),
                "entropy_nats": entropy_mean,
                "reward_mean": float(reward_mean), "reward_std": float(reward_std),
                "baseline": float(baseline),
                "zero_advantage": bool(zero_adv),
                "kl_estimate_mean_nats_per_token": kl_est,
                "policy_loss": policy_loss_val, "kl_loss": kl_loss_val,
                "loss": loss_val, "grad_norm": point["grad_norm"],
                "update_norm": point["update_norm"],
                "reward_function": reward_fn,
                "warnings": copy.deepcopy(warnings),
                "heldout_accuracy": (pm.last_heldout or {}).get("preference_accuracy"),
                "heldout_split": (pm.last_heldout or {}).get("split"),
            }
            pm.timeline.append(timeline_entry)
            if len(pm.timeline) > MAX_TIMELINE:
                pm.timeline = pm.timeline[-MAX_TIMELINE:]
            history_point = _sanitize_history_point(point)
            pm.history.append(history_point)
            if len(pm.history) > MAX_HISTORY:
                pm.history = pm.history[-MAX_HISTORY:]
        return {
            "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
            "kind": "preference_on_policy_demo", "steps_completed": len(points),
            "points": points,
            "reward_function": reward_fn,
            "reward_definitions": copy.deepcopy(REWARD_FUNCTIONS),
            "latest_warnings": copy.deepcopy(pm.latest_warnings),
            "tracking": _tracking_summary(pm),
            "reference": _reference_summary(pm, adapt_mgr),
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "labels": copy.deepcopy(LABELS),
        }


def _tracking_summary(pm: PreferenceManager) -> dict[str, Any]:
    return {
        "timeline": copy.deepcopy(pm.timeline[-32:]),
        "last_heldout": copy.deepcopy(pm.last_heldout),
        "latest_warnings": copy.deepcopy(pm.latest_warnings),
        "summary": {
            "steps": len(pm.timeline),
            "latest_entropy_nats": (pm.timeline[-1].get("entropy_nats") if pm.timeline else None),
            "latest_reward_mean": (pm.timeline[-1].get("reward_mean") if pm.timeline else None),
            "latest_heldout_accuracy": ((pm.last_heldout or {}).get("preference_accuracy")),
            "warnings_count": len(pm.latest_warnings),
        },
        "label": "tracking history is derived from authoritative on-policy updates and held-out evaluation responses",
    }


# ---------------------------------------------------------------------- state
def state_payload(ws: Any) -> dict[str, Any]:
    rt = ws.runtime
    corpus_store = CORPUSMOD.CorpusStore(ws.workspace_dir)
    datasets: list[dict[str, Any]] = []
    try:
        raw_ds = corpus_store.state().get("datasets") or []
    except Exception:
        raw_ds = []
    for d in raw_ds:
        kind = None
        try:
            det = corpus_store.detail(str(d.get("id")), offset=0, limit=1, include_excluded=True)
            rows_obj = det.get("rows")
            rows = (rows_obj.get("rows") if isinstance(rows_obj, Mapping) else rows_obj) or []
            if rows:
                kind = rows[0].get("kind")
        except Exception:
            kind = None
        datasets.append({
            "id": d.get("id"), "name": d.get("name"), "revision": d.get("revision"),
            "row_count": d.get("row_count"), "split_ready": bool(d.get("split_ready")),
            "split_stale": bool(d.get("split_stale")), "split_counts": copy.deepcopy(d.get("split_counts")),
            "kind": kind, "preference_only": bool(kind == "preference"),
            "fingerprint": d.get("fingerprint"),
        })
    datasets.sort(key=lambda x: (not x["preference_only"], str(x.get("name") or "")))
    bundled_pref = []
    try:
        for b in corpus_store.state().get("bundled_corpora") or []:
            if b.get("kind") == "preference":
                bundled_pref.append(copy.deepcopy(b))
    except Exception:
        pass
    base_out: dict[str, Any] = {
        "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
        "workspace_id": ws.id,
        "model_id": getattr(rt, "model_id", None),
        "datasets": datasets,
        "bundled_preference_corpora": bundled_pref,
        "beta_default": DEFAULT_BETA,
        "limits": {
            "max_pairs": MAX_PAIRS, "max_eval_pairs": MAX_EVAL_PAIRS,
            "max_train_steps": MAX_TRAIN_STEPS, "max_onpolicy_steps": MAX_ONPOLICY_STEPS,
            "max_group_size": MAX_GROUP_SIZE, "max_new_tokens": MAX_NEW_TOKENS,
            "max_prompt_chars": MAX_PROMPT_CHARS, "max_seq_tokens": MAX_SEQ_TOKENS,
            "max_beta": MAX_BETA,
        },
        "reward_functions": copy.deepcopy(REWARD_FUNCTIONS),
        "defaults": {
            "beta": DEFAULT_BETA, "reward_fn": DEFAULT_REWARD_FN, "target_tokens": DEFAULT_TARGET_TOKENS,
            "group_size": DEFAULT_GROUP, "max_new_tokens": DEFAULT_MAX_NEW,
            "kl_coef": DEFAULT_KL_COEF, "temperature": 0.8, "seed": 42,
        },
        "labels": copy.deepcopy(LABELS),
        "definitions_url": "/api/preference/definitions",
    }
    model, tok = getattr(rt, "model", None), getattr(rt, "tok", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or tok is None:
        base_out.update({"available": False, "reason": "model_unloaded",
                         "bindings": None, "reference": None, "reward_head": None,
                         "tracking": _empty_tracking(), "history": [],
                         "compatibility": ADAPTMOD._compat_report(model, tok)})
        return base_out
    with ws.model_lock:
        compat = ADAPTMOD._compat_report(model, tok)
        if not compat.get("supported"):
            base_out.update({"available": False, "reason": compat.get("reason") or "incompatible_model",
                             "compatibility": compat, "bindings": None, "reference": None,
                             "reward_head": None, "tracking": _empty_tracking(), "history": []})
            return base_out
        pm, adapt_mgr, compat = _ensure_pref(ws, model, tok)
        adapters = []
        for aid in sorted(adapt_mgr.adapters.keys()):
            rec = adapt_mgr.adapters.get(aid) or {}
            meta = rec.get("meta") or {}
            adapters.append({
                "adapter_id": aid, "name": meta.get("name"), "enabled": bool(aid in adapt_mgr.enabled),
                "compatible": adapt_mgr.adapter_compat_reason(meta, model, tok) is None,
                "rank": meta.get("config", {}).get("rank"),
                "step_count": int(meta.get("step_count", 0) or 0),
                "revision": int(meta.get("revision", 0) or 0),
            })
        base_out.update({
            "available": True, "reason": None,
            "compatibility": compat,
            "bindings": _bindings(ws, pm, adapt_mgr, model, compat),
            "reference": _reference_summary(pm, adapt_mgr),
            "reward_head": _head_summary(pm),
            "adapters": adapters,
            "selective_spec": copy.deepcopy(adapt_mgr.selective_spec),
            "tracking": _tracking_summary(pm),
            "history": copy.deepcopy(pm.history[-16:]),
            "preference_revision": int(pm.revision),
            "updates_completed": int(pm.updates),
        })
        return base_out


def _empty_tracking() -> dict[str, Any]:
    return {"timeline": [], "last_heldout": None, "latest_warnings": [],
            "summary": {"steps": 0, "latest_entropy_nats": None, "latest_reward_mean": None,
                        "latest_heldout_accuracy": None, "warnings_count": 0}}


def definitions_payload() -> dict[str, Any]:
    try:
        eval_defs = EVALMOD.metric_definitions()
    except Exception:
        eval_defs = {}
    return {
        "ok": True, "schema": PREF_SCHEMA, "version": PREF_VERSION,
        "evaluation_definitions": copy.deepcopy(eval_defs.get("definitions") or {}),
        "definitions": {
            "response_only_mask": {
                "rule": "prefix_ids = tokenizer.encode(prompt template); completion_ids = tokenizer.encode(completion) + [eos] appended separately so BPE never merges across the boundary",
                "mask": "mask = [0]*len(prefix) + [1]*len(completion_including_eos); log-probability sum and token tables only include mask=1 positions",
                "logprob_position": "causal logits at position t-1 predict response token at position t",
            },
            "dpo": {
                "sequence_logprob": "sum of response-token log probabilities under policy or frozen reference shadow",
                "policy_margin": "log pi(chosen|prompt) - log pi(rejected|prompt)",
                "reference_margin": "log pi_ref(chosen|prompt) - log pi_ref(rejected|prompt)",
                "loss": "softplus(-beta * (policy_margin - reference_margin)) = log(1 + exp(-z)), z = beta*(margin_diff)",
                "equal_policy_reference": "z=0 gives loss = ln 2 = 0.6931471805599453 nats",
                "branch_gradients": "dLoss/dlogp_chosen = -beta*sigmoid(-z) negative; dLoss/dlogp_rejected = +beta*sigmoid(-z) positive; descent raises chosen and lowers rejected sequence log-probabilities; branch parameter gradients are reported separately",
                "identical_completions": "identical tokenized chosen/rejected completions give margin 0, z=0 and loss ln 2; their per-branch parameter gradients cancel",
                "swap": "swapping chosen/rejected flips both policy and reference margins, flips z, and changes loss to log(1+exp(z))",
            },
            "reference": {
                "freeze": "current live policy weights are cloned into owner-private safetensors (workspace/preference/reference.safetensors) with canonical tensor digest and metadata; loaded into a private shadow model",
                "frozen_check": "tensor map digest is recomputed before/after each update and must equal the saved digest; reference shadow is never updated by gradients",
                "base_check": "ticket-49 immutable base snapshot fingerprint and per-target base digest are checked before/after updates",
            },
            "updates": {
                "binding": "preference updates reuse ticket 49 trainable selection groups and LoRA factor bindings plus ticket 45 pure SGD/AdamW optimizer math",
                "selective": "real autograd gradients on selected canonical tensors; frozen non-selected tensors are byte-hashed",
                "lora": "real autograd gradients on adapter A/B factors, committed to the owner-private adapter store with frozen base check",
            },
            "reward_head": {
                "form": "r(x) = mean_pool(final_hidden_response_tokens) · w + b",
                "loss": "pairwise Bradley-Terry logistic loss -log sigmoid(r(chosen)-r(rejected))",
                "separation": "head training/evaluation freezes policy weights, stores separate moments/state and reports pairwise accuracy independently of DPO accuracy",
            },
            "on_policy_demo": {
                "sampling": "current policy, temperature scaling, local seeded torch.Generator multinomial samples without top-k/top-p, stop on EOS or max_new_tokens; generated tokens including EOS are scored",
                "rewards": copy.deepcopy(REWARD_FUNCTIONS),
                "baseline": "group mean reward including the sample; advantage_i = reward_i - baseline",
                "policy_term": "policy_loss = -mean_i(advantage_i.detach() * sequence_logprob_i)",
                "kl_estimate": "token-mean k3 estimator exp(r)-r-1 with r=log pi_ref - log pi_policy, differentiated through policy log-probability, coefficient kl_coef",
                "total_objective": "policy_loss + kl_coef * mean_i(k3_mean_i)",
                "entropy": "mean generated-token entropy of the policy distribution in nats",
                "collapse_warnings": "low_entropy (<0.5 nats), zero_reward_variance, identical_samples (>=75% identical), entropy_drop (>50% below first tracked), high_reference_kl (>1 nat/token)",
                "assumptions": "bounded one-prompt group demonstration; group-mean baseline includes sample; single-sample/finite-group estimates are high-variance; not a production RLHF estimator",
            },
            "heldout": {
                "rows": "only CorpusStore.evaluation_rows validation/test rows via ticket 48 _fetch_split_rows; train rows never used for held-out accuracy",
                "policy_metric": "preference_accuracy = fraction of held-out pairs with policy_margin > 0; ties reported separately",
                "reward_head_metric": "separate pairwise accuracy = fraction with r(chosen) > r(rejected)",
                "final_test": "split=test requires confirm_final_test=true; successful confirmed runs append numeric-only provenance to ticket 48 eval/final_tests.json via EvalStore.record_final_test",
            },
        },
        "labels": copy.deepcopy(LABELS),
        "evaluation_definitions_url": "/api/eval/definitions",
    }
