"""Ticket 58 · Inspect learned sparse features and linear probes.

Everything numerical in this module is authoritative Python/PyTorch:

* bounded activation collection at declared model hook sites (or a deterministic
  synthetic separable fixture) with explicit train/validation/test splits;
  collection never mutates the active session, KV cache, sampler, RNG, weights
  or trace state and never writes files;
* a simple binary linear probe (logistic regression on train-split
  standardized features, with preprocessing statistics fitted on train only)
  and a tiny sparse autoencoder (width, sparsity penalty, seed, steps and lr
  editable; encoder/decoder weights, reconstruction error, active fraction,
  dead features and top activating spans);
* linear-probe held-out performance against a seeded shuffled-label control
  and majority baseline; sparse-autoencoder held-out reconstruction error;
* 3D feature view coordinates derived deterministically from the decoder weight
  matrix (canonicalized SVD axes) with encoder/decoder weight inspection;
* ablation and steering of a selected decoded feature component while keeping
  the reconstruction residual explicit: x' = (x - x_hat) + decode(h modified).
  A zero intervention returns x unchanged and is checked bit-for-bit against a
  clean unhooked forward logits pass; target changes are compared against
  seeded random feature and random direction controls;
* user interpretations are stored only as explicitly unverified user
  hypotheses, never as facts;
* basis, checkpoint/model and capture-policy fingerprints bind every result.
  A basis fitted from a different capture or model binding is refused as stale.

Only additive ``/api/features/*`` routes and the Experiments workbench use this
module; v1 inference, training, session, cache, RNG, trace and all earlier
feature routes/state are untouched when it is inactive.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import string
import threading
import time
import unicodedata
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import corpus as CORPUSMOD
from . import runtime as RUNTIMEMOD

FEATURES_SCHEMA = "glassbox.v2.features"
FEATURES_VERSION = 1
FEATURES_EXPORT_SCHEMA = "glassbox.v2.features-export"
FEATURES_EXPORT_VERSION = 1
FEATURES_DEFINITIONS_SCHEMA = "glassbox.v2.features-definitions"
FEATURES_BASIS_SCHEMA = "glassbox.v2.features-basis"

MAX_CAPTURE_SAMPLES = 512
DEFAULT_CAPTURE_SAMPLES = 256
MAX_CAPTURE_BYTES = 32 * 1024 * 1024
MAX_ROWS_PER_SPLIT = 32
DEFAULT_ROWS_PER_SPLIT = 8
MAX_TOKENS_PER_ROW = 64
DEFAULT_TOKENS_PER_ROW = 16
MAX_ROW_CHARS = 20_000
MAX_PROMPT_CHARS = 2_000
MAX_PROMPT_TOKENS = 64
MIN_SAE_WIDTH = 1
DEFAULT_SAE_WIDTH = 8
MAX_SAE_WIDTH = 32
MIN_SPARSITY = 0.0
DEFAULT_SPARSITY = 0.05
MAX_SPARSITY = 10.0
MIN_TRAIN_STEPS = 1
DEFAULT_TRAIN_STEPS = 120
MAX_TRAIN_STEPS = 300
MIN_LR = 1e-4
DEFAULT_LR = 0.01
MAX_LR = 1.0
MIN_PROBE_STEPS = 1
DEFAULT_PROBE_STEPS = 200
MAX_PROBE_STEPS = 500
DEFAULT_PROBE_LR = 0.1
MIN_PROBE_LR = 1e-4
MAX_PROBE_LR = 2.0
DEFAULT_PROBE_L2 = 1e-4
MAX_PROBE_L2 = 1.0
MAX_SEED = 2_147_483_647
MIN_SYNTHETIC_COUNT = 2
MAX_SYNTHETIC_COUNT = 256
DEFAULT_SYNTHETIC_TRAIN = 96
DEFAULT_SYNTHETIC_VALIDATION = 32
DEFAULT_SYNTHETIC_TEST = 32
DEFAULT_SYNTHETIC_DIM = 32
MIN_SYNTHETIC_DIM = 4
MAX_SYNTHETIC_DIM = 128
DEFAULT_SYNTHETIC_STRENGTH = 2.0
MIN_SYNTHETIC_STRENGTH = 0.25
MAX_SYNTHETIC_STRENGTH = 10.0
DEFAULT_SYNTHETIC_NOISE = 1.0
MIN_SYNTHETIC_NOISE = 0.05
MAX_SYNTHETIC_NOISE = 5.0
DEFAULT_SYNTHETIC_SEED = 7
MAX_TOP_SPANS = 5
MAX_HYPOTHESIS_CHARS = 120
MAX_HYPOTHESIS_TOKENS = 1
MAX_RANDOM_CONTROLS = 4
DEFAULT_RANDOM_CONTROLS = 2
MAX_STEER_STRENGTH = 20.0
ACTIVE_THRESHOLD = 1e-6
MAX_EVENTS = 64
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

SPLITS = ("train", "validation", "test")
HELDOUT_SPLITS = ("validation", "test")
LAYER_SITES = ("resid_pre", "attn_out", "resid_mid", "mlp_out", "act", "resid_post")
GLOBAL_SITES = ("embed", "final")
DECLARED_SITES = ("embed", "resid_pre", "attn_out", "resid_mid", "mlp_out", "act", "resid_post", "final")

DECLARED_SITE_SPECS: dict[str, dict[str, Any]] = {
    "embed": {
        "site": "embed", "kind": "global", "layer": -1, "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "token embedding rows entering layer 0 (before any block)",
    },
    "resid_pre": {
        "site": "resid_pre", "kind": "layer", "layer": "0..L-1", "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "residual stream entering a transformer block",
    },
    "attn_out": {
        "site": "attn_out", "kind": "layer", "layer": "0..L-1", "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "attention block output before the residual add",
    },
    "resid_mid": {
        "site": "resid_mid", "kind": "layer", "layer": "0..L-1", "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "residual stream after attention and before the MLP",
    },
    "mlp_out": {
        "site": "mlp_out", "kind": "layer", "layer": "0..L-1", "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "MLP block output before the residual add",
    },
    "act": {
        "site": "act", "kind": "layer", "layer": "0..L-1", "width": "ff",
        "axes": ["batch", "token", "ff"],
        "description": "MLP neuron activations act(g)*u (intermediate width)",
    },
    "resid_post": {
        "site": "resid_post", "kind": "layer", "layer": "0..L-1", "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "residual stream leaving a transformer block",
    },
    "final": {
        "site": "final", "kind": "global", "layer": -1, "width": "d",
        "axes": ["batch", "token", "hidden"],
        "description": "final-normalized residual vectors used for logits (lm head input)",
    },
}

LABEL_RULE_INFO: dict[str, dict[str, str]] = {
    "token_has_digit": {
        "label": "Token contains a digit",
        "description": "1 when the decoded token text contains a Unicode decimal digit, else 0; derived from the tokenizer only.",
    },
    "token_has_space": {
        "label": "Token contains whitespace",
        "description": "1 when the token text contains any whitespace character, else 0; derived from the tokenizer only.",
    },
    "token_has_letter": {
        "label": "Token contains a letter",
        "description": "1 when the token text contains an alphabetic Unicode character, else 0; derived from the tokenizer only.",
    },
    "token_starts_uppercase": {
        "label": "Token starts uppercase",
        "description": "1 when the first alphabetic character in the token text is uppercase, else 0; derived from the tokenizer only.",
    },
    "token_is_punctuation": {
        "label": "Token is punctuation/symbol",
        "description": "1 when the token is non-empty and every character is punctuation or a Unicode P/S category character, else 0.",
    },
    "token_id_even": {
        "label": "Token id is even",
        "description": "1 when the integer token id is even, else 0; a deterministic label rule for controls.",
    },
    "synthetic_label": {
        "label": "Synthetic fixture label",
        "description": "Balanced binary label generated by the deterministic separable synthetic fixture (synthetic source only).",
    },
}
MODEL_LABEL_RULES = tuple(k for k in LABEL_RULE_INFO if k != "synthetic_label")
ALL_LABEL_RULES = tuple(LABEL_RULE_INFO.keys())
DEFAULT_LABEL_RULE = "token_has_space"

FORMULAS = {
    "capture": (
        "for each selected corpus row (sorted by row_id, first max_rows_per_split per split) encode text[:MAX_ROW_CHARS], "
        "keep at most max_tokens_per_row positions within the model context limit, run one isolated no_grad model.forward with "
        "a local capture hook at the declared site/layer, and flatten [1,T,dim] rows to samples; if candidates exceed max_samples "
        "round-robin across requested splits in order train/validation/test then restore canonical order; total samples <= max_samples "
        "and estimated float32 activation bytes = max_samples * dim * 4 <= MAX_CAPTURE_BYTES"
    ),
    "synthetic_fixture": (
        "draw a unit true direction u ~ N(0,I_dim) with a local torch.Generator(seed); for each split draw balanced labels y in {0,1}, "
        "noise z ~ N(0,I_dim) and set x = (2y-1)*strength*u + noise*z; truth is labelled synthetic and is never treated as model evidence"
    ),
    "sae": (
        "h = relu(x @ W_enc + b_enc) [N,width]; x_hat = h @ W_dec.T + b_dec [N,dim]; "
        "loss = mean((x_hat - x)^2) + sparsity * mean(|h|); Adam(lr) full-batch on train split only; "
        "active = h > 1e-6; dead feature = zero active train samples; reconstruction relative residual = sum((x_hat-x)^2) / sum(x^2)"
    ),
    "probe": (
        "fit logistic regression z = ((x - mu_train) / sigma_train) @ w + b on train split only with preprocessing statistics "
        "mu_train/sigma_train from train split only; minimize mean binary_cross_entropy_with_logits + l2*mean(w^2) with Adam(lr) "
        "from w=0,b=0; held-out accuracy/logloss/brier are evaluated on validation/test samples never used in the fit; "
        "shuffled-label control permutes train labels with a seeded local generator and evaluates the refit probe on true held-out labels; "
        "direction in input space is w/sigma_train and bias is b - sum(w*mu_train/sigma_train)"
    ),
    "projection3d": (
        "canonicalized top-3 left singular vectors of W_dec [dim,width] project decoder columns and encoder columns to 3D; "
        "coordinates are derived for inspection only and carry no semantic axis labels"
    ),
    "intervention": (
        "given site activation x, compute h = relu(x @ W_enc + b_enc), x_hat = h @ W_dec.T + b_dec and residual = x - x_hat; "
        "ablate feature f at selected positions sets h_f' = 0 and steer adds strength to h_f' = h_f + strength; "
        "replacement x' = residual + decode(h') at selected positions only, so the reconstruction residual is retained; "
        "steer strength 0 returns x unchanged; zero-intervention identity hook logits are compared with clean unhooked logits"
    ),
    "controls": (
        "random feature controls apply the same mode/strength to seeded other features; random direction controls add seeded random "
        "vectors at selected positions with the same per-position L2 norm as the actual applied tensor delta; "
        "target changes (logit/probability deltas, KL, total variation) are compared only within the same prompt and site"
    ),
    "fingerprints": (
        "capture policy fingerprint hashes the capture policy + dataset/split fingerprints (or synthetic fixture parameters); "
        "sample fingerprint hashes the exact sample manifest; activation fingerprint hashes float32 activation tensor bytes; "
        "capture fingerprint binds workspace/model binding + policy + sample + activation fingerprints; basis fingerprint hashes "
        "capture fingerprint + SAE/probe config + all tensor bytes; checkpoint fingerprint hashes model id/revision/version/"
        "weights fingerprint/tokenizer fingerprints; any mismatch invalidates or refuses the basis as stale"
    ),
    "exports": (
        "canonical JSON export contains capture policy/manifest/fingerprints, full SAE and probe weights, metrics, feature summaries, "
        "user hypotheses and static labels/formulas with no timestamps or volatile state; export_digest is sha256 over the canonical "
        "payload without export_digest, so repeated exports of the same state are byte-identical"
    ),
}

LABELS = {
    "authoritative": (
        "declared-site activation captures, synthetic fixture tensors, SAE encoder/decoder outputs and reconstructions, linear-probe "
        "logits/weights/metrics, model logits under interventions and all parity/difference checks are computed in Python/PyTorch"
    ),
    "derived": (
        "reconstruction MSE/relative residual, active fractions, dead features, top activating spans, probe directions/bias, "
        "accuracy/logloss/brier, shuffled-label control metrics, 3D projection coordinates and control summaries are derived from "
        "authoritative tensors/records"
    ),
    "synthetic": (
        "the synthetic capture source is a deterministic separable fixture with a known label direction; it is a controlled "
        "plumbing/math check, not evidence about the loaded language model"
    ),
    "sampled": (
        "captured spans are bounded deterministic samples (first/split-balanced rows/positions) from the selected dataset split; "
        "random direction controls and shuffled-label control use seeded local torch.Generator streams only"
    ),
    "intervention": (
        "ablation/steering keeps the SAE reconstruction residual and changes only the selected decoded feature component at the "
        "selected prompt positions; zero steer strength is an exact identity and is verified against a clean unhooked forward pass"
    ),
    "hypotheses": (
        "any feature interpretation typed by the user is stored as an explicitly unverified user hypothesis; it is never automatically "
        "named, never treated as a fact and never used to compute metrics"
    ),
    "binding": (
        "capture/basis/intervention results are bound to workspace id, model revision/id/version, weight and tokenizer fingerprints, "
        "capture policy fingerprint and basis fingerprint; a model or weight/tokenizer change invalidates and releases them, and a "
        "request naming a non-current basis is refused as stale_basis"
    ),
    "isolation": (
        "activation collection and intervention forwards use no_grad local hooks on the active model without touching the live "
        "session, KV cache, sampler, RNG, weights, edits or traces; no files or network are touched"
    ),
    "v1": (
        "ticket 58 is additive (/api/features/* and a Features card in Experiments); v1 generation, training, session, cache, RNG, "
        "trace and earlier feature routes/state remain untouched when inactive"
    ),
    "split_policy": (
        "the SAE and probe are fitted on train-split samples only; validation/test samples are held out and excluded from fitting, "
        "standardization and shuffled-label permutation; fit binding records disjoint train/held-out sample keys"
    ),
    "labels_rule": (
        "model-capture probe labels are derived deterministically from the selected token rule and tokenizer text; they are "
        "teaching labels, not human annotations or ground truth about semantics"
    ),
}


class FeatureError(Exception):
    """Structured sparse-feature / probe workbench failure."""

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
         **details: Any) -> FeatureError:
    return FeatureError(code, message, status=status, reason=reason, **details)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _jf(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _clean(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _clean(val) for k, val in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if torch.is_tensor(v):
        return None
    return str(v)


def _canonical_json(obj: Any) -> str:
    return json.dumps(_clean(obj), ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(raw: str) -> str:
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_text(_canonical_json(obj))


def _sha256_bytes(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _fp_prefix(fp: str, n: int = 12) -> str:
    s = str(fp or "")
    if ":" in s:
        s = s.split(":", 1)[1]
    return s[:n]


def _tensor_bytes(t: torch.Tensor) -> bytes:
    x = t.detach().to("cpu", torch.float32).contiguous()
    try:
        return x.numpy().tobytes()
    except Exception:
        return bytes(x.view(torch.uint8).tolist())


def _float_list(t: torch.Tensor) -> list[float]:
    return [float(v) for v in t.detach().to("cpu", torch.float32).reshape(-1).tolist()]


def _vec_norm(t: torch.Tensor) -> float:
    return float(t.detach().to("cpu", torch.float32).double().norm().item())


def _check_body(body: Any, allowed: Sequence[str] = (), required: Sequence[str] = ()) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
    allowed_set = set(allowed)
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed_set)
    if unknown:
        raise _err("invalid_request", f"unknown request field(s): {', '.join(unknown)}",
                   reason="unknown_field", fields=unknown, allowed=sorted(allowed_set))
    missing = sorted(str(k) for k in required if k not in body or body.get(k) is None)
    if missing:
        raise _err("invalid_request", f"missing required field(s): {', '.join(missing)}",
                   reason="missing_field", fields=missing)
    return dict(body)


def _int_field(body: Mapping[str, Any], name: str, default: int, lo: int, hi: int) -> int:
    raw = body.get(name, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _err("invalid_request", f"{name} must be an integer", reason="invalid_integer", field=name)
    v = int(raw)
    if v < lo or v > hi:
        raise _err("invalid_request", f"{name}={v} outside [{lo}, {hi}]", reason="value_out_of_range",
                   field=name, value=v, min=lo, max=hi)
    return v


def _float_field(body: Mapping[str, Any], name: str, default: float, lo: float, hi: float) -> float:
    raw = body.get(name, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _err("invalid_request", f"{name} must be a finite number", reason="invalid_number", field=name)
    v = float(raw)
    if not math.isfinite(v):
        raise _err("invalid_request", f"{name} must be finite", reason="nonfinite_value", field=name)
    if v < lo or v > hi:
        raise _err("invalid_request", f"{name}={v} outside [{lo}, {hi}]", reason="value_out_of_range",
                   field=name, value=v, min=lo, max=hi)
    return v


def _str_field(body: Mapping[str, Any], name: str, default: str | None, *, max_len: int = 200,
               min_len: int = 0, allow_empty: bool | None = None) -> str:
    raw = body.get(name, default) if name in body else default
    if raw is None:
        if default is None and name not in body:
            raise _err("invalid_request", f"missing required field: {name}", reason="missing_field", field=name)
        raw = ""
    if not isinstance(raw, str):
        raise _err("invalid_request", f"{name} must be a string", reason="invalid_string", field=name)
    s = raw.strip() if (allow_empty is None or not allow_empty) else raw
    if allow_empty is False and s == "":
        raise _err("invalid_request", f"{name} must not be empty", reason="empty_field", field=name)
    if len(s) < min_len:
        raise _err("invalid_request", f"{name} is too short", reason="too_short", field=name, min_len=min_len)
    if len(s) > max_len:
        raise _err("invalid_request", f"{name} is too long (max {max_len} characters)", reason="too_long",
                   field=name, max_len=max_len, length=len(s))
    return s


def _list_field(body: Mapping[str, Any], name: str, default: Sequence[Any] | None,
                *, max_len: int = 16) -> list[Any]:
    raw = body.get(name, default)
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise _err("invalid_request", f"{name} must be a list", reason="invalid_type", field=name)
    if len(raw) > max_len:
        raise _err("invalid_request", f"{name} has too many entries (max {max_len})", reason="too_many",
                   field=name, max_len=max_len)
    return list(raw)


# ----------------------------------------------------------------------------
# binding and model helpers
# ----------------------------------------------------------------------------
def _binding(ws: Any) -> dict[str, Any]:
    sig = RUNTIMEMOD._signature(ws)
    b = RUNTIMEMOD._derive_binding(sig)
    b["workspace_id"] = getattr(ws, "id", None)
    return _clean(b)


def _checkpoint_fingerprint(binding: Mapping[str, Any], source: str) -> str:
    return _sha256_json({
        "schema": FEATURES_SCHEMA,
        "source": str(source),
        "workspace_id": binding.get("workspace_id"),
        "model_state": binding.get("model_state"),
        "model_id": binding.get("model_id"),
        "model_revision": binding.get("model_revision"),
        "model_version": binding.get("model_version"),
        "weights_fingerprint": binding.get("weights_fp"),
        "tokenizer_fingerprint": binding.get("tok_fp"),
        "tokenizer_sha": binding.get("tokenizer_sha"),
    })


def _require_loaded_model(ws: Any) -> tuple[Any, Any]:
    rt = getattr(ws, "runtime", None)
    if rt is None or getattr(rt, "model_state", "unloaded") != "loaded" \
            or getattr(rt, "model", None) is None or getattr(rt, "tok", None) is None:
        raise _err("model_unloaded", "load a compatible local model first", status=409, reason="model_unloaded")
    return rt.model, rt.tok


def _model_dims(model: Any) -> tuple[int, int]:
    d = getattr(model, "d", None)
    ff = getattr(model, "ff", None)
    cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
    if not _is_int(d):
        d = cfg.get("hidden_size")
    if not _is_int(ff):
        ff = cfg.get("intermediate_size")
    if not _is_int(d) or int(d) <= 0:
        raise _err("invalid_model", "active model does not expose a valid hidden size", status=409,
                   reason="invalid_model_geometry")
    if not _is_int(ff) or int(ff) <= 0:
        # fall back to the hidden size when a minimal fake model omits ff
        ff = int(d)
    return int(d), int(ff)


def _model_layers(model: Any) -> int:
    L = getattr(model, "L", None)
    if not _is_int(L):
        cfg = getattr(model, "cfg", {}) if isinstance(getattr(model, "cfg", None), Mapping) else {}
        L = cfg.get("num_hidden_layers", 0)
    return int(L) if _is_int(L) else 0


def _resolve_site(site: Any, layer: Any, model: Any | None = None) -> tuple[str, int, str]:
    if not isinstance(site, str) or site not in DECLARED_SITE_SPECS:
        raise _err("unsupported_site", f"activation site must be one of {', '.join(DECLARED_SITES)}",
                   reason="unsupported_site", field="site", site=site, allowed=list(DECLARED_SITES))
    spec = DECLARED_SITE_SPECS[site]
    if spec["kind"] == "global":
        if layer is not None and layer != -1:
            raise _err("invalid_request", f"site {site} is a global site and has layer -1",
                       reason="invalid_site_layer", field="layer", site=site)
        exp_layer = -1
    else:
        if layer is None:
            layer = 0
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise _err("invalid_request", "layer must be an integer", reason="invalid_integer", field="layer")
        if layer < 0:
            raise _err("invalid_request", "layer must be non-negative for a layer site", reason="value_out_of_range",
                       field="layer", value=layer, min=0)
        if model is not None:
            L = _model_layers(model)
            if L and layer >= L:
                raise _err("invalid_request", f"layer {layer} is outside the active model's {L} layers",
                           reason="layer_out_of_range", field="layer", value=layer, layers=L)
        exp_layer = int(layer)
    return site, exp_layer, spec["width"]


def _site_dim(model: Any, width_kind: str) -> int:
    d, ff = _model_dims(model)
    return int(ff if width_kind == "ff" else d)


def _site_id(site: str, layer: int) -> str:
    return site if layer == -1 else f"{site}:{layer}"


def _tok_text(tok: Any, tid: int) -> str:
    try:
        t = tok.text(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    try:
        t = tok.piece(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    try:
        t = tok.decode([int(tid)])
        if isinstance(t, str):
            return t
    except Exception:
        pass
    return str(int(tid))


def _tok_piece(tok: Any, tid: int) -> str:
    try:
        t = tok.piece(int(tid))
        if isinstance(t, str):
            return t
    except Exception:
        pass
    return _tok_text(tok, tid)


def _label_from_rule(rule: str, tok: Any, tid: int) -> int:
    text = _tok_text(tok, int(tid))
    if rule == "token_has_digit":
        return 1 if any(ch.isdigit() for ch in text) else 0
    if rule == "token_has_space":
        return 1 if any(ch.isspace() for ch in text) else 0
    if rule == "token_has_letter":
        return 1 if any(ch.isalpha() for ch in text) else 0
    if rule == "token_starts_uppercase":
        for ch in text:
            if ch.isalpha():
                return 1 if ch.isupper() else 0
        return 0
    if rule == "token_is_punctuation":
        if not text:
            return 0
        ok = True
        for ch in text:
            cat = unicodedata.category(ch)
            if ch not in string.punctuation and not cat.startswith(("P", "S")):
                ok = False
                break
        return 1 if ok else 0
    if rule == "token_id_even":
        return 1 if int(tid) % 2 == 0 else 0
    raise _err("invalid_request", f"unknown label rule {rule!r}", reason="invalid_label_rule",
               field="label_rule", allowed=list(MODEL_LABEL_RULES))


# ----------------------------------------------------------------------------
# capture construction
# ----------------------------------------------------------------------------
def _corpus_rows_for_capture(ws: Any, dataset_id: str, splits: Sequence[str],
                             expected_revision: Any) -> dict[str, Any]:
    store = CORPUSMOD.CorpusStore(ws.workspace_dir)
    req: dict[str, Any] = {}
    if expected_revision is not None:
        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
            raise _err("invalid_request", "expected_dataset_revision must be a non-negative integer",
                       reason="invalid_integer", field="expected_dataset_revision")
        req["expected_revision"] = int(expected_revision)
    try:
        train = store.train_rows(dataset_id, req)
        ev = store.evaluation_rows(dataset_id, req)
    except CORPUSMOD.CorpusError as exc:
        details = copy.deepcopy(dict(exc.details))
        reason = details.pop("reason", None) or exc.code
        raise FeatureError(exc.code, exc.message, status=int(exc.status), reason=str(reason), **details) from None
    except Exception as exc:
        raise _err("corpus_unavailable", f"could not read corpus dataset rows: {type(exc).__name__}: {exc}",
                   status=409, reason="corpus_unavailable") from None
    if train.get("dataset_fingerprint") != ev.get("dataset_fingerprint") \
            or train.get("dataset_revision") != ev.get("dataset_revision"):
        raise _err("stale", "dataset changed between train and held-out split reads", status=409,
                   reason="dataset_changed")
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for r in train.get("rows") or []:
        by_split["train"].append({
            "row_id": str(r.get("row_id") or r.get("id")), "split": "train",
            "text": str(r.get("text") or ""),
            "content_hash": r.get("content_hash"),
        })
    for r in ev.get("rows") or []:
        sp = str(r.get("split") or "")
        if sp not in by_split:
            continue
        by_split[sp].append({
            "row_id": str(r.get("row_id") or r.get("id")), "split": sp,
            "text": str(r.get("text") or ""),
            "content_hash": r.get("content_hash"),
        })
    for sp in by_split:
        by_split[sp].sort(key=lambda r: r["row_id"])
    rows_available = {sp: len(by_split[sp]) for sp in SPLITS}
    for sp in splits:
        if rows_available.get(sp, 0) == 0:
            raise _err("empty_split", f"split {sp!r} has no included rows", status=409, reason="empty_split",
                       split=sp, rows_available=rows_available)
    return {
        "dataset_id": dataset_id,
        "dataset_revision": int(train.get("dataset_revision") or 0),
        "dataset_fingerprint": train.get("dataset_fingerprint"),
        "train_rows_fingerprint": train.get("train_rows_fingerprint"),
        "train_rows_semantic_fingerprint": train.get("rows_fingerprint"),
        "evaluation_rows_fingerprint": ev.get("evaluation_rows_fingerprint"),
        "split_config": copy.deepcopy(train.get("split_config")),
        "by_split": by_split,
        "rows_available": rows_available,
    }


def _split_balanced_select(candidates: Sequence[dict[str, Any]], splits: Sequence[str],
                           max_samples: int) -> tuple[list[dict[str, Any]], int]:
    """Bound sample count while preserving deterministic representation per split."""
    ordered = [s for s in SPLITS if s in splits]
    per_split: dict[str, list[dict[str, Any]]] = {s: [] for s in ordered}
    for c in candidates:
        per_split[c["split"]].append(c)
    total = sum(len(v) for v in per_split.values())
    if total <= max_samples:
        return list(candidates), 0
    nonempty = [s for s in ordered if per_split[s]]
    if max_samples < len(nonempty):
        raise _err("capture_budget_too_small",
                   f"max_samples={max_samples} cannot include at least one sample from each of {len(nonempty)} requested splits",
                   reason="capture_budget_too_small", max_samples=max_samples, splits=nonempty)
    selected: list[dict[str, Any]] = []
    cursor = {s: 0 for s in nonempty}
    while len(selected) < max_samples:
        progressed = False
        for s in nonempty:
            i = cursor[s]
            if i < len(per_split[s]) and len(selected) < max_samples:
                selected.append(per_split[s][i])
                cursor[s] = i + 1
                progressed = True
        if not progressed:
            break
    order_idx = {s: i for i, s in enumerate(SPLITS)}
    selected.sort(key=lambda c: (order_idx[c["split"]], c["row_index"], c["token_index"]))
    return selected, total - len(selected)


def _capture_synthetic(ws: Any, body: Mapping[str, Any], binding: Mapping[str, Any]) -> dict[str, Any]:
    allowed = ("source", "dim", "strength", "noise", "seed", "n_train", "n_validation", "n_test")
    b = _check_body(body, allowed)
    dim = _int_field(b, "dim", DEFAULT_SYNTHETIC_DIM, MIN_SYNTHETIC_DIM, MAX_SYNTHETIC_DIM)
    strength = _float_field(b, "strength", DEFAULT_SYNTHETIC_STRENGTH, MIN_SYNTHETIC_STRENGTH, MAX_SYNTHETIC_STRENGTH)
    noise = _float_field(b, "noise", DEFAULT_SYNTHETIC_NOISE, MIN_SYNTHETIC_NOISE, MAX_SYNTHETIC_NOISE)
    seed = _int_field(b, "seed", DEFAULT_SYNTHETIC_SEED, 0, MAX_SEED)
    counts = {
        "train": _int_field(b, "n_train", DEFAULT_SYNTHETIC_TRAIN, MIN_SYNTHETIC_COUNT, MAX_SYNTHETIC_COUNT),
        "validation": _int_field(b, "n_validation", DEFAULT_SYNTHETIC_VALIDATION, MIN_SYNTHETIC_COUNT, MAX_SYNTHETIC_COUNT),
        "test": _int_field(b, "n_test", DEFAULT_SYNTHETIC_TEST, MIN_SYNTHETIC_COUNT, MAX_SYNTHETIC_COUNT),
    }
    total = sum(counts.values())
    if total > MAX_CAPTURE_SAMPLES:
        raise _err("capture_bounds_exceeded",
                   f"synthetic sample count {total} exceeds max_samples {MAX_CAPTURE_SAMPLES}",
                   status=413, reason="capture_bounds_exceeded", total=total, max_samples=MAX_CAPTURE_SAMPLES)
    if total * dim * 4 > MAX_CAPTURE_BYTES:
        raise _err("capture_bounds_exceeded",
                   f"estimated activation bytes {total * dim * 4} exceed {MAX_CAPTURE_BYTES}",
                   status=413, reason="capture_bounds_exceeded", estimated_bytes=total * dim * 4,
                   max_bytes=MAX_CAPTURE_BYTES)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.randn(dim, generator=g, dtype=torch.float32)
    u = u / u.norm().clamp_min(1e-12)
    xs: list[torch.Tensor] = []
    samples: list[dict[str, Any]] = []
    idx = 0
    for split in SPLITS:
        n = counts[split]
        if n <= 0:
            continue
        labels = (torch.arange(n, dtype=torch.long) % 2)
        labels = labels[torch.randperm(n, generator=g)]
        z = torch.randn(n, dim, generator=g, dtype=torch.float32)
        x = (2.0 * labels.to(torch.float32) - 1.0).unsqueeze(1) * (strength * u.unsqueeze(0)) + noise * z
        xs.append(x)
        for i in range(n):
            samples.append({
                "index": idx, "split": split, "row_id": f"synthetic-{split}", "token_index": i,
                "token_id": int(labels[i].item()), "piece": f"syn-{split[0]}#{i:03d}",
                "text": f"syn-{split[0]}#{i:03d}", "label": int(labels[i].item()),
                "content_hash": None,
            })
            idx += 1
    X = torch.cat(xs, dim=0).to(torch.float32).contiguous()
    policy = {
        "source": "synthetic", "dim": dim, "strength": strength, "noise": noise, "seed": seed,
        "counts": counts, "label_rule": "synthetic_label",
        "selection": "deterministic local torch.Generator fixture",
    }
    policy_fp = _sha256_json(policy)
    manifest = [{k: s[k] for k in ("index", "split", "row_id", "token_index", "token_id", "label", "piece")} for s in samples]
    sample_fp = _sha256_json({"manifest": manifest, "dim": dim})
    activation_fp = _sha256_json({"tensor_bytes": _tensor_bytes(X), "shape": [int(X.shape[0]), int(X.shape[1])],
                                  "dtype": "float32"})
    cap_fp = _sha256_json({
        "schema": FEATURES_SCHEMA, "version": FEATURES_VERSION, "source": "synthetic",
        "binding": binding, "policy_fingerprint": policy_fp,
        "sample_fingerprint": sample_fp, "activation_fingerprint": activation_fp,
        "dim": dim, "site": "synthetic", "layer": -1,
    })
    truth = {
        "label_kind": "synthetic_known_direction",
        "true_direction": _float_list(u),
        "strength": strength, "noise": noise, "seed": seed,
        "note": "Synthetic separable fixture truth; used only to check probe recovery, never as evidence about a model.",
    }
    cap = {
        "id": "cap-" + _fp_prefix(cap_fp), "source": "synthetic",
        "site": "synthetic", "site_id": "synthetic", "layer": -1, "dim": dim,
        "label_rule": "synthetic_label", "policy": policy,
        "policy_fingerprint": policy_fp, "sample_fingerprint": sample_fp,
        "activation_fingerprint": activation_fp, "fingerprint": cap_fp,
        "checkpoint_fingerprint": _checkpoint_fingerprint(binding, "synthetic"),
        "builder": "deterministic synthetic fixture",
        "binding": binding, "samples": samples, "split_counts": counts,
        "diagnostics": {"total_samples": total, "bounded_max_samples": MAX_CAPTURE_SAMPLES},
        "synthetic_truth": truth, "activated_bytes": int(X.numel() * 4),
        "_x": X,
    }
    return cap


def _hook_capture_model_cap(*, ws: Any, body: Mapping[str, Any], binding: Mapping[str, Any]) -> dict[str, Any]:
    allowed = ("source", "dataset_id", "site", "layer", "label_rule", "splits",
               "max_rows_per_split", "max_tokens_per_row", "max_samples",
               "expected_dataset_revision", "expected_revision")
    b = _check_body(body, allowed, required=("dataset_id",))
    model, tok = _require_loaded_model(ws)
    dataset_id = _str_field(b, "dataset_id", None, max_len=64, min_len=1)
    site_raw = b.get("site", "resid_post")
    layer_raw = b.get("layer")
    site, layer, width_kind = _resolve_site(site_raw, layer_raw, model)
    label_rule = _str_field(b, "label_rule", DEFAULT_LABEL_RULE, max_len=48, min_len=1)
    if label_rule not in MODEL_LABEL_RULES:
        raise _err("invalid_request", f"unknown label_rule {label_rule!r}", reason="invalid_label_rule",
                   field="label_rule", allowed=list(MODEL_LABEL_RULES))
    splits_raw = _list_field(b, "splits", list(SPLITS), max_len=3)
    splits: list[str] = []
    for s in splits_raw:
        if not isinstance(s, str) or s not in SPLITS:
            raise _err("invalid_request", "splits must contain only train, validation and test",
                       reason="invalid_split", field="splits", allowed=list(SPLITS))
        if s not in splits:
            splits.append(s)
    if not splits:
        raise _err("invalid_request", "splits must not be empty", reason="invalid_split", field="splits")
    splits = [s for s in SPLITS if s in splits]
    max_rows = _int_field(b, "max_rows_per_split", DEFAULT_ROWS_PER_SPLIT, 1, MAX_ROWS_PER_SPLIT)
    max_tokens_row = _int_field(b, "max_tokens_per_row", DEFAULT_TOKENS_PER_ROW, 1, MAX_TOKENS_PER_ROW)
    max_samples = _int_field(b, "max_samples", DEFAULT_CAPTURE_SAMPLES, 1, MAX_CAPTURE_SAMPLES)
    dim = _site_dim(model, width_kind)
    if max_samples * dim * 4 > MAX_CAPTURE_BYTES:
        raise _err("capture_bounds_exceeded",
                   f"estimated activation bytes {max_samples * dim * 4} exceed {MAX_CAPTURE_BYTES}",
                   status=413, reason="capture_bounds_exceeded",
                   estimated_bytes=max_samples * dim * 4, max_bytes=MAX_CAPTURE_BYTES)
    expected_rev = b.get("expected_dataset_revision")
    if expected_rev is None:
        expected_rev = b.get("expected_revision")
    corpus = _corpus_rows_for_capture(ws, dataset_id, splits, expected_rev)
    ctx_limit = RUNTIMEMOD._model_context_limit(model)
    tokens_row_limit = int(max_tokens_row)
    if ctx_limit is not None and ctx_limit > 0:
        tokens_row_limit = min(tokens_row_limit, int(ctx_limit))
    if tokens_row_limit <= 0:
        raise _err("invalid_context", "active model has no usable token positions", status=409,
                   reason="invalid_context")
    V = int(getattr(model, "V", 0) or 0)

    candidates: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "rows_available": corpus["rows_available"],
        "rows_selected": {}, "rows_omitted": {},
        "skipped_empty_rows": 0, "skipped_invalid_token_rows": 0,
        "text_prefix_truncated_rows": 0, "token_length_truncated_rows": 0,
        "budget_trimmed_samples": 0, "max_rows_per_split": max_rows,
        "max_tokens_per_row": max_tokens_row, "effective_tokens_per_row_limit": tokens_row_limit,
        "model_context_limit": ctx_limit,
    }
    for split in splits:
        rows = corpus["by_split"].get(split, [])
        selected_rows = rows[:max_rows]
        diagnostics["rows_selected"][split] = len(selected_rows)
        diagnostics["rows_omitted"][split] = max(0, len(rows) - len(selected_rows))
        for row_idx, row in enumerate(selected_rows):
            text = row["text"]
            if len(text) > MAX_ROW_CHARS:
                diagnostics["text_prefix_truncated_rows"] += 1
                text = text[:MAX_ROW_CHARS]
            try:
                ids = [int(i) for i in tok.encode(text)] if text.strip() else []
            except Exception:
                ids = []
            if not ids:
                diagnostics["skipped_empty_rows"] += 1
                continue
            if V and any(i < 0 or i >= V for i in ids[:tokens_row_limit]):
                diagnostics["skipped_invalid_token_rows"] += 1
                continue
            if len(ids) > tokens_row_limit:
                diagnostics["token_length_truncated_rows"] += 1
            limit = min(len(ids), tokens_row_limit)
            for pos_idx in range(limit):
                tid = int(ids[pos_idx])
                candidates.append({
                    "split": split, "row_index": row_idx, "row_id": row["row_id"],
                    "content_hash": row.get("content_hash"), "token_index": pos_idx,
                    "token_id": tid, "piece": _tok_piece(tok, tid), "text": _tok_text(tok, tid),
                    "label": _label_from_rule(label_rule, tok, tid),
                    "ids": ids[:limit], "row_text_token_count": len(ids),
                })
    if not candidates:
        raise _err("empty_capture", "no token samples could be collected from the selected rows/splits",
                   status=409, reason="empty_capture")
    selected, trimmed = _split_balanced_select(candidates, splits, max_samples)
    diagnostics["budget_trimmed_samples"] = trimmed
    if not selected:
        raise _err("empty_capture", "bounded selection produced no samples", status=409, reason="empty_capture")
    # group by split+row to run one isolated forward per row prefix
    ordered_keys: list[tuple[str, int]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for c in selected:
        key = (c["split"], int(c["row_index"]))
        if key not in grouped:
            grouped[key] = []
            ordered_keys.append(key)
        grouped[key].append(c)
    x_rows: list[torch.Tensor] = []
    samples: list[dict[str, Any]] = []
    sample_idx = 0
    ambiguous_multi = 0
    for key in ordered_keys:
        entries = grouped[key]
        entries.sort(key=lambda c: int(c["token_index"]))
        row_src = entries[0]
        ids_full = row_src["ids"]
        max_pos = max(int(c["token_index"]) for c in entries)
        ids = ids_full[:max_pos + 1]
        ids_t = torch.tensor([ids], dtype=torch.long)
        pos_t = torch.arange(len(ids), dtype=torch.float32)
        box: dict[str, Any] = {"tensor": None, "matches": 0}

        def _cap_hook(name, layer_h, x, slot, *, _box=box, _site=site, _layer=layer):
            if name == _site and int(layer_h) == int(_layer):
                _box["matches"] += 1
                if _box["tensor"] is None:
                    _box["tensor"] = x.detach().to("cpu", torch.float32).clone()
            return x

        with torch.no_grad():
            try:
                model.forward(ids_t, pos_t, logits="last", hook=_cap_hook)
            except Exception as exc:
                raise _err("capture_forward_failed", f"model forward failed during capture: {type(exc).__name__}: {exc}",
                           status=500, reason="capture_forward_failed") from None
        t = box["tensor"]
        if t is None:
            raise _err("site_not_reached", f"declared site {site} at layer {layer} was not reached during forward",
                       status=409, reason="site_not_reached", site=site, layer=layer)
        if box["matches"] > 1:
            ambiguous_multi += 1
        if t.dim() != 3 or int(t.shape[0]) != 1 or int(t.shape[2]) != dim:
            raise _err("site_shape_mismatch", f"captured tensor shape {list(t.shape)} does not match expected [1, T, {dim}]",
                       status=500, reason="site_shape_mismatch", shape=[int(x) for x in t.shape], expected_dim=dim)
        if int(t.shape[1]) <= max_pos:
            raise _err("site_shape_mismatch", "captured tensor is shorter than selected token positions",
                       status=500, reason="site_shape_mismatch", captured_tokens=int(t.shape[1]),
                       needed_tokens=max_pos + 1)
        for c in entries:
            pos_idx = int(c["token_index"])
            x_rows.append(t[0, pos_idx, :].clone())
            samples.append({
                "index": sample_idx, "split": c["split"], "row_id": c["row_id"],
                "token_index": pos_idx, "token_id": int(c["token_id"]),
                "piece": c["piece"], "text": c["text"], "label": int(c["label"]),
                "content_hash": c.get("content_hash"),
            })
            sample_idx += 1
    if len(samples) > max_samples:
        raise _err("capture_bounds_exceeded", "capture exceeded max_samples bound", status=413,
                   reason="capture_bounds_exceeded", sample_count=len(samples), max_samples=max_samples)
    X = torch.stack(x_rows, dim=0).to(torch.float32).contiguous()
    if X.shape[0] != len(samples) or X.shape[1] != dim:
        raise _err("capture_shape_error", "captured activation matrix shape mismatch", status=500,
                   reason="capture_shape_error", shape=[int(x) for x in X.shape], samples=len(samples), dim=dim)
    if X.numel() * 4 > MAX_CAPTURE_BYTES:
        raise _err("capture_bounds_exceeded", "captured activation bytes exceed bound", status=413,
                   reason="capture_bounds_exceeded", bytes=int(X.numel() * 4), max_bytes=MAX_CAPTURE_BYTES)
    if not bool(torch.isfinite(X).all().item()):
        raise _err("nonfinite_activations", "captured activations contain non-finite values", status=409,
                   reason="nonfinite_activations")
    diagnostics["ambiguous_multi_occurrence_rows"] = ambiguous_multi
    diagnostics["collected_samples"] = len(samples)
    policy = {
        "source": "model", "dataset_id": dataset_id,
        "dataset_revision": corpus["dataset_revision"],
        "dataset_fingerprint": corpus["dataset_fingerprint"],
        "train_rows_fingerprint": corpus["train_rows_fingerprint"],
        "train_rows_semantic_fingerprint": corpus["train_rows_semantic_fingerprint"],
        "evaluation_rows_fingerprint": corpus["evaluation_rows_fingerprint"],
        "split_config": corpus["split_config"],
        "splits": list(splits), "site": site, "layer": layer, "site_id": _site_id(site, layer),
        "label_rule": label_rule, "dim": dim,
        "max_rows_per_split": max_rows, "max_tokens_per_row": max_tokens_row,
        "effective_tokens_per_row_limit": tokens_row_limit, "max_samples": max_samples,
        "selection": "first rows by row_id per split, first token positions, split round-robin truncation if over budget",
        "row_text_char_limit": MAX_ROW_CHARS,
    }
    policy_fp = _sha256_json(policy)
    manifest = [{k: s[k] for k in ("index", "split", "row_id", "token_index", "token_id", "label", "content_hash")} for s in samples]
    sample_fp = _sha256_json({"manifest": manifest, "dim": dim, "label_rule": label_rule,
                              "site": site, "layer": layer})
    activation_fp = _sha256_json({"tensor_bytes": _tensor_bytes(X), "shape": [int(X.shape[0]), int(X.shape[1])],
                                  "dtype": "float32"})
    cap_fp = _sha256_json({
        "schema": FEATURES_SCHEMA, "version": FEATURES_VERSION, "source": "model",
        "binding": binding, "policy_fingerprint": policy_fp,
        "sample_fingerprint": sample_fp, "activation_fingerprint": activation_fp,
        "dim": dim, "site": site, "layer": layer, "label_rule": label_rule,
    })
    split_counts = {sp: sum(1 for s in samples if s["split"] == sp) for sp in SPLITS}
    return {
        "id": "cap-" + _fp_prefix(cap_fp), "source": "model",
        "site": site, "site_id": _site_id(site, layer), "layer": layer, "dim": dim,
        "label_rule": label_rule, "policy": policy,
        "policy_fingerprint": policy_fp, "sample_fingerprint": sample_fp,
        "activation_fingerprint": activation_fp, "fingerprint": cap_fp,
        "checkpoint_fingerprint": _checkpoint_fingerprint(binding, "model"),
        "builder": "isolated no_grad local forward hook (no session/cache/RNG mutation)",
        "binding": binding, "samples": samples, "split_counts": split_counts,
        "diagnostics": diagnostics, "synthetic_truth": None,
        "activated_bytes": int(X.numel() * 4), "_x": X,
    }


# ----------------------------------------------------------------------------
# public capture view
# ----------------------------------------------------------------------------
def _summary_counts(samples: Sequence[Mapping[str, Any]]) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, int]]]:
    split_counts = {sp: 0 for sp in SPLITS}
    label_counts = {"0": 0, "1": 0}
    split_label_counts: dict[str, dict[str, int]] = {sp: {"0": 0, "1": 0} for sp in SPLITS}
    for s in samples:
        sp = str(s.get("split"))
        lb = str(int(s.get("label", 0)))
        if sp in split_counts:
            split_counts[sp] += 1
            split_label_counts[sp][lb] = split_label_counts[sp].get(lb, 0) + 1
        label_counts[lb] = label_counts.get(lb, 0) + 1
    return split_counts, label_counts, split_label_counts


def _public_capture(cap: dict[str, Any] | None) -> dict[str, Any] | None:
    if cap is None:
        return None
    split_counts, label_counts, split_label_counts = _summary_counts(cap.get("samples") or [])
    preview = []
    for s in (cap.get("samples") or [])[:8]:
        preview.append({k: s.get(k) for k in ("index", "split", "row_id", "token_index", "token_id",
                                              "piece", "text", "label")})
    out = {
        "id": cap["id"], "source": cap["source"],
        "site": cap["site"], "site_id": cap["site_id"], "layer": int(cap["layer"]),
        "dim": int(cap["dim"]), "label_rule": cap["label_rule"],
        "label_rule_info": copy.deepcopy(LABEL_RULE_INFO.get(cap["label_rule"])),
        "policy": copy.deepcopy(cap["policy"]),
        "policy_fingerprint": cap["policy_fingerprint"],
        "sample_fingerprint": cap["sample_fingerprint"],
        "activation_fingerprint": cap["activation_fingerprint"],
        "fingerprint": cap["fingerprint"],
        "checkpoint_fingerprint": cap["checkpoint_fingerprint"],
        "builder": cap["builder"],
        "binding": copy.deepcopy(cap["binding"]),
        "sample_count": len(cap.get("samples") or []),
        "split_counts": split_counts,
        "label_counts": label_counts,
        "split_label_counts": split_label_counts,
        "samples_preview": preview,
        "diagnostics": copy.deepcopy(cap.get("diagnostics") or {}),
        "activated_bytes": int(cap.get("activated_bytes") or 0),
        "synthetic_truth": copy.deepcopy(cap.get("synthetic_truth")),
        "labels": {
            "capture": "bounded deterministic activation sample; values are real model hook tensors or labelled synthetic tensors",
            "span_text": "token pieces/text are derived from the tokenizer for display; dataset rows remain workspace-private",
            "fingerprints": "policy, sample manifest and float32 activation tensor bytes are hashed and bound to the model/workspace binding",
        },
    }
    return _clean(out)


# ----------------------------------------------------------------------------
# fitting helpers
# ----------------------------------------------------------------------------
def _split_indices(samples: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {sp: [] for sp in SPLITS}
    for i, s in enumerate(samples):
        sp = str(s.get("split"))
        if sp in out:
            out[sp].append(i)
    return out


def _sae_forward(x: torch.Tensor, p: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    h = torch.relu(x @ p["W_enc"] + p["b_enc"])
    x_hat = h @ p["W_dec"].T + p["b_dec"]
    return h, x_hat


def _sae_metrics(x: torch.Tensor, p: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    h, x_hat = _sae_forward(x, p)
    diff = x_hat - x
    mse = float((diff * diff).mean().item()) if x.numel() else 0.0
    x_ss = float((x * x).sum().item())
    resid_ss = float((diff * diff).sum().item())
    rel = float(resid_ss / x_ss) if x_ss > 1e-20 else None
    active = h > ACTIVE_THRESHOLD
    act_frac = float(active.to(torch.float32).mean().item()) if active.numel() else 0.0
    return {
        "sample_count": int(x.shape[0]), "dim": int(x.shape[1]),
        "reconstruction_mse": mse,
        "reconstruction_rmse": float(math.sqrt(max(0.0, mse))),
        "relative_residual": rel,
        "sum_squared_residual": resid_ss,
        "mean_abs_latent": float(h.abs().mean().item()) if h.numel() else 0.0,
        "mean_latent": float(h.mean().item()) if h.numel() else 0.0,
        "active_fraction": act_frac,
        "active_threshold": ACTIVE_THRESHOLD,
        "active_feature_count": int((active.any(dim=0)).sum().item()) if active.numel() else 0,
        "dead_feature_count": int((~active.any(dim=0)).sum().item()) if active.numel() else 0,
        "_h": h,
    }


def _fit_sae(x_train: torch.Tensor, spl_x: Mapping[str, torch.Tensor], cfg: Mapping[str, Any],
             *, all_samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    d = int(x_train.shape[1])
    width = int(cfg["width"])
    g = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))
    W_enc = ((torch.rand(d, width, generator=g, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(max(1, d))).requires_grad_(True)
    W_dec = torch.randn(d, width, generator=g, dtype=torch.float32)
    W_dec = W_dec / W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)
    W_dec = W_dec.requires_grad_(True)
    b_enc = torch.zeros(width, dtype=torch.float32, requires_grad=True)
    b_dec = x_train.mean(dim=0).clone().detach().requires_grad_(True)
    params = {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}
    opt = torch.optim.Adam([W_enc, W_dec, b_enc, b_dec], lr=float(cfg["lr"]))
    sparsity = float(cfg["sparsity"])
    steps = int(cfg["steps"])
    h0, xh0 = _sae_forward(x_train, params)
    initial_loss = float((((xh0 - x_train) ** 2).mean() + sparsity * h0.abs().mean()).item())
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        h, x_hat = _sae_forward(x_train, params)
        loss = ((x_hat - x_train) ** 2).mean() + sparsity * h.abs().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hf, xhf = _sae_forward(x_train, params)
        final_loss = float((((xhf - x_train) ** 2).mean() + sparsity * hf.abs().mean()).item())
    # detach private tensors
    p_det = {k: v.detach().to(torch.float32).contiguous() for k, v in params.items()}
    train_m = _sae_metrics(x_train, p_det)
    h_train = train_m.pop("_h")
    val_m = _sae_metrics(spl_x["validation"], p_det) if spl_x["validation"].numel() else None
    test_m = _sae_metrics(spl_x["test"], p_det) if spl_x["test"].numel() else None
    held_parts = [t for t in (spl_x["validation"], spl_x["test"]) if t.numel()]
    held_x = torch.cat(held_parts, dim=0) if held_parts else None
    held_m = _sae_metrics(held_x, p_det) if held_x is not None else None
    held_m = ({k: v for k, v in held_m.items() if not k.startswith("_")} if held_m else None)
    if val_m is not None:
        val_m = {k: v for k, v in val_m.items() if not k.startswith("_")}
    if test_m is not None:
        test_m = {k: v for k, v in test_m.items() if not k.startswith("_")}
    # 3D projection from canonicalized top-3 left singular vectors of W_dec
    Wd = p_det["W_dec"].detach().to(torch.float64)
    try:
        U, S, _Vh = torch.linalg.svd(Wd, full_matrices=False)
    except Exception:
        U = torch.zeros(d, 3, dtype=torch.float64)
        S = torch.zeros(min(d, width), dtype=torch.float64)
    axes = torch.zeros(d, 3, dtype=torch.float64)
    k = min(3, int(U.shape[1]))
    for j in range(k):
        col = U[:, j].clone()
        if col.numel():
            idx = int(col.abs().argmax().item())
            if col[idx].item() < 0:
                col = -col
        axes[:, j] = col
    dec_coords = (p_det["W_dec"].detach().to(torch.float64).T @ axes)
    enc_coords = (p_det["W_enc"].detach().to(torch.float64).T @ axes)
    # per-feature summaries and top activating spans (train only)
    train_idx = [i for i, s in enumerate(all_samples) if s.get("split") == "train"]
    active_train = (h_train > ACTIVE_THRESHOLD)
    feats: list[dict[str, Any]] = []
    for f in range(width):
        col_active = active_train[:, f]
        act_frac_f = float(col_active.to(torch.float32).mean().item()) if col_active.numel() else 0.0
        hf = h_train[:, f]
        max_act = float(hf.max().item()) if hf.numel() else 0.0
        mean_act = float(hf.mean().item()) if hf.numel() else 0.0
        # deterministic top spans by activation descending, index ascending
        order = sorted(range(len(train_idx)), key=lambda j: (-float(hf[j].item()), j))
        spans: list[dict[str, Any]] = []
        for j in order:
            a = float(hf[j].item())
            if a <= ACTIVE_THRESHOLD:
                break
            global_i = train_idx[j]
            s = all_samples[global_i]
            spans.append({
                "sample_index": int(global_i), "row_id": s.get("row_id"),
                "split": s.get("split"), "token_index": int(s.get("token_index", 0)),
                "token_id": int(s.get("token_id", 0)), "piece": s.get("piece"),
                "text": s.get("text"), "activation": a, "label": int(s.get("label", 0)),
            })
            if len(spans) >= MAX_TOP_SPANS:
                break
        feats.append({
            "feature_id": f,
            "active_fraction_train": act_frac_f,
            "active_sample_count_train": int(col_active.sum().item()) if col_active.numel() else 0,
            "mean_activation_train": mean_act,
            "max_activation_train": max_act,
            "dead": bool(act_frac_f == 0.0),
            "encoder_norm": _vec_norm(p_det["W_enc"][:, f]),
            "decoder_norm": _vec_norm(p_det["W_dec"][:, f]),
            "encoder_bias": float(p_det["b_enc"][f].item()),
            "decoder_coords3d": [float(v) for v in dec_coords[f].tolist()],
            "encoder_coords3d": [float(v) for v in enc_coords[f].tolist()],
            "top_spans": spans,
            "top_spans_scope": "train split only",
            "top_spans_kind": "derived top activation spans in the fitted train split",
        })
    weight_fp = _sha256_json({
        "W_enc": _tensor_bytes(p_det["W_enc"]), "b_enc": _tensor_bytes(p_det["b_enc"]),
        "W_dec": _tensor_bytes(p_det["W_dec"]), "b_dec": _tensor_bytes(p_det["b_dec"]),
    })
    return {
        "params": p_det,
        "weights_fingerprint": weight_fp,
        "train_metrics": train_m,
        "validation_metrics": val_m,
        "test_metrics": test_m,
        "heldout_metrics": held_m,
        "dead_feature_count": train_m["dead_feature_count"],
        "active_fraction": train_m["active_fraction"],
        "active_feature_count": train_m["active_feature_count"],
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "final_objective": final_loss,
        "loss_history_kind": "objective measured before step 1 and after the final step",
        "features": feats,
        "projection": {
            "method": "canonicalized top-3 left singular vectors of decoder weight matrix W_dec [dim,width]",
            "axes_count": 3,
            "singular_values": [float(v) for v in S[:3].tolist()],
            "axis_labels": ["axis0", "axis1", "axis2"],
            "note": "3D coordinates are derived from encoder/decoder weights for inspection; axes have no semantic labels.",
        },
        "splits_used_for_fit": ["train"],
        "train_sample_count": int(x_train.shape[0]),
        "heldout_sample_count": int(sum(int(spl_x[sp].shape[0]) for sp in HELDOUT_SPLITS)),
    }


def _probe_forward_std(z: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return z @ w + b


def _probe_metrics(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    n = int(y.numel())
    if n == 0:
        return {"available": False, "reason": "no_samples", "sample_count": 0}
    with torch.no_grad():
        logits = _probe_forward_std(z, w, b).to(torch.float64)
        yf = y.to(torch.float64)
        probs = torch.sigmoid(logits)
        pred = (logits >= 0.0).to(torch.long)
        correct = (pred == y).to(torch.float64)
        acc = float(correct.mean().item())
        n_pos = int((y == 1).sum().item())
        n_neg = int((y == 0).sum().item())
        rec_pos = float(correct[y == 1].mean().item()) if n_pos else 0.0
        rec_neg = float(correct[y == 0].mean().item()) if n_neg else 0.0
        present = []
        if n_pos:
            present.append(rec_pos)
        if n_neg:
            present.append(rec_neg)
        balanced = float(sum(present) / len(present)) if present else 0.0
        eps = 1e-7
        p_clamped = probs.clamp(eps, 1.0 - eps)
        logloss = float(-(yf * torch.log(p_clamped) + (1.0 - yf) * torch.log(1.0 - p_clamped)).mean().item())
        brier = float(((probs - yf) ** 2).mean().item())
    return {
        "available": True, "sample_count": n, "class_counts": {"0": n_neg, "1": n_pos},
        "accuracy": acc, "balanced_accuracy": balanced,
        "recall_positive": rec_pos if n_pos else None,
        "recall_negative": rec_neg if n_neg else None,
        "log_loss": logloss, "brier": brier,
        "majority_baseline_accuracy": float(max(n_pos, n_neg) / n),
    }


def _fit_probe(x_train: torch.Tensor, y_train: torch.Tensor,
               spl_x: Mapping[str, torch.Tensor], spl_y: Mapping[str, torch.Tensor],
               cfg: Mapping[str, Any], *, seed: int, synthetic_truth_dir: torch.Tensor | None) -> dict[str, Any]:
    d = int(x_train.shape[1])
    if d <= 0:
        raise _err("invalid_capture", "capture has zero activation dimension", status=409, reason="invalid_capture")
    classes = sorted(set(int(v) for v in y_train.tolist()))
    base = {
        "kind": "binary_linear_probe_logistic_regression",
        "fit_split": "train",
        "preprocessing_fit_split": "train",
        "train_sample_count": int(x_train.shape[0]),
        "heldout_sample_count": int(sum(int(spl_x[sp].shape[0]) for sp in HELDOUT_SPLITS)),
        "steps": int(cfg["probe_steps"]),
        "lr": float(cfg["probe_lr"]),
        "l2": float(cfg["probe_l2"]),
        "seed": int(seed),
    }
    if len(classes) < 2:
        out = {
            **base, "available": False, "reason": "single_class_train",
            "train_classes": classes,
            "train_metrics": None, "heldout_metrics": None,
            "validation_metrics": None, "test_metrics": None,
            "shuffled_label_control": None,
            "synthetic_control_comparison": None,
            "_w": None, "_b": None, "_mu": None, "_sigma": None,
            "_w_orig": None, "_b_orig": None,
        }
        return out
    # standardization statistics from train split only
    mu = x_train.mean(dim=0)
    var = ((x_train - mu) ** 2).mean(dim=0)
    sigma = torch.where(var > 1e-12, torch.sqrt(var), torch.ones_like(var))

    def _standardize(x: torch.Tensor) -> torch.Tensor:
        return (x - mu) / sigma

    z_tr = _standardize(x_train)
    y_tr = y_train.to(torch.float32)
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=float(cfg["probe_lr"]))
    l2 = float(cfg["probe_l2"])
    for _step in range(int(cfg["probe_steps"])):
        opt.zero_grad(set_to_none=True)
        logits = _probe_forward_std(z_tr, w, b)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr) + l2 * (w * w).mean()
        loss.backward()
        opt.step()
    w_det = w.detach().to(torch.float32).clone()
    b_det = b.detach().to(torch.float32).clone()
    mu_det = mu.detach().to(torch.float32).clone()
    sigma_det = sigma.detach().to(torch.float32).clone()
    w_orig = (w_det / sigma_det).to(torch.float32)
    b_orig = (b_det - (w_det * mu_det / sigma_det).sum()).to(torch.float32)

    def _eval_split(sp: str) -> dict[str, Any] | None:
        if spl_x[sp].numel() == 0:
            return None
        return _probe_metrics(_standardize(spl_x[sp]), spl_y[sp], w_det, b_det)

    train_metrics = _probe_metrics(z_tr, y_train, w_det, b_det)
    val_metrics = _eval_split("validation")
    test_metrics = _eval_split("test")
    held_parts_x = [spl_x[sp] for sp in HELDOUT_SPLITS if spl_x[sp].numel()]
    held_parts_y = [spl_y[sp] for sp in HELDOUT_SPLITS if spl_y[sp].numel()]
    if held_parts_x:
        held_z = _standardize(torch.cat(held_parts_x, dim=0))
        held_y = torch.cat(held_parts_y, dim=0)
        held_metrics = _probe_metrics(held_z, held_y, w_det, b_det)
    else:
        held_metrics = {"available": False, "reason": "no_heldout_samples", "sample_count": 0}

    # seeded shuffled-label control: permute train labels only, evaluate on true held-out labels
    g = torch.Generator(device="cpu").manual_seed(int((seed + 1_000_003) & ((1 << 63) - 1)))
    perm = torch.randperm(int(y_train.numel()), generator=g)
    y_shuf = y_train[perm]
    w2 = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b2 = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt2 = torch.optim.Adam([w2, b2], lr=float(cfg["probe_lr"]))
    y2 = y_shuf.to(torch.float32)
    for _step in range(int(cfg["probe_steps"])):
        opt2.zero_grad(set_to_none=True)
        logits = _probe_forward_std(z_tr, w2, b2)
        loss = F.binary_cross_entropy_with_logits(logits, y2) + l2 * (w2 * w2).mean()
        loss.backward()
        opt2.step()
    w2_d = w2.detach().to(torch.float32).clone()
    b2_d = b2.detach().to(torch.float32).clone()
    shuf_train = _probe_metrics(z_tr, y_shuf, w2_d, b2_d)
    shuf_held = _probe_metrics(held_z, held_y, w2_d, b2_d) if held_parts_x else {"available": False, "reason": "no_heldout_samples", "sample_count": 0}
    shuf_val = _probe_metrics(_standardize(spl_x["validation"]), spl_y["validation"], w2_d, b2_d) if spl_x["validation"].numel() else None
    shuf_test = _probe_metrics(_standardize(spl_x["test"]), spl_y["test"], w2_d, b2_d) if spl_x["test"].numel() else None
    shuffled = {
        "kind": "seeded_shuffled_train_label_control",
        "shuffle_seed": int((seed + 1_000_003) & ((1 << 63) - 1)),
        "fit_split": "train",
        "note": "train labels were permuted with a local seeded generator; the control probe was evaluated on the true held-out labels",
        "train_metrics": shuf_train, "heldout_metrics": shuf_held,
        "validation_metrics": shuf_val, "test_metrics": shuf_test,
    }
    comp = None
    if synthetic_truth_dir is not None and held_metrics.get("available"):
        wn = w_orig.double()
        un = synthetic_truth_dir.detach().to(torch.float64)
        denom = float(wn.norm().item() * un.norm().item())
        cosine = float((wn @ un).item() / denom) if denom > 1e-20 else 0.0
        held_acc = float(held_metrics.get("accuracy") or 0.0)
        shuf_acc = shuf_held.get("accuracy") if isinstance(shuf_held, Mapping) and shuf_held.get("available") else None
        margin = (held_acc - float(shuf_acc)) if shuf_acc is not None else None
        comp = {
            "label_kind": "synthetic_fixture_truth",
            "cosine_to_true_direction": cosine,
            "absolute_cosine": abs(cosine),
            "heldout_accuracy": held_acc,
            "shuffled_heldout_accuracy": shuf_acc,
            "accuracy_margin_vs_shuffled": margin,
            "better_than_shuffled": bool(margin is not None and margin > 0.1),
            "direction_recovered": bool(abs(cosine) >= 0.6 and held_acc >= 0.75),
            "note": "synthetic fixture check only; any real-model probe has no ground-truth direction",
        }
    probe_fp = _sha256_json({
        "w": _tensor_bytes(w_det), "b": _tensor_bytes(b_det), "mu": _tensor_bytes(mu_det),
        "sigma": _tensor_bytes(sigma_det), "cfg": {k: cfg[k] for k in ("probe_steps", "probe_lr", "probe_l2")},
        "seed": int(seed),
    })
    return {
        **base, "available": True, "reason": None,
        "train_classes": classes,
        "direction_norm": _vec_norm(w_orig),
        "direction_cosine_to_synthetic_truth": (comp or {}).get("cosine_to_true_direction") if comp else None,
        "train_metrics": train_metrics, "heldout_metrics": held_metrics,
        "validation_metrics": val_metrics, "test_metrics": test_metrics,
        "shuffled_label_control": shuffled,
        "synthetic_control_comparison": comp,
        "probe_weights_fingerprint": probe_fp,
        "_w": w_det, "_b": b_det, "_mu": mu_det, "_sigma": sigma_det,
        "_w_orig": w_orig, "_b_orig": b_orig,
    }


def _probe_public(probe: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if probe is None:
        return None
    out = {k: copy.deepcopy(v) for k, v in probe.items() if not str(k).startswith("_")}
    return _clean(out)


# ----------------------------------------------------------------------------
# basis construction
# ----------------------------------------------------------------------------
def _tensor_digest(mapping: Mapping[str, torch.Tensor]) -> str:
    return _sha256_json({k: {"bytes": _tensor_bytes(v), "shape": [int(x) for x in v.shape],
                             "dtype": "float32"} for k, v in sorted(mapping.items())})


def _fit_basis(cap: dict[str, Any], binding: Mapping[str, Any], body: Mapping[str, Any]) -> dict[str, Any]:
    b = _check_body(body, ("capture_id", "width", "sparsity", "seed", "steps", "lr",
                          "probe_steps", "probe_lr", "probe_l2"))
    if "capture_id" in b and b.get("capture_id") is not None:
        cid = _str_field(b, "capture_id", None, max_len=64, min_len=1)
        if cid != cap["id"]:
            raise _err("stale_capture", "capture_id does not match the current capture", status=409,
                       reason="stale_capture", requested_capture_id=cid, current_capture_id=cap["id"])
    cfg = {
        "width": _int_field(b, "width", DEFAULT_SAE_WIDTH, MIN_SAE_WIDTH, MAX_SAE_WIDTH),
        "sparsity": _float_field(b, "sparsity", DEFAULT_SPARSITY, MIN_SPARSITY, MAX_SPARSITY),
        "seed": _int_field(b, "seed", 0, 0, MAX_SEED),
        "steps": _int_field(b, "steps", DEFAULT_TRAIN_STEPS, MIN_TRAIN_STEPS, MAX_TRAIN_STEPS),
        "lr": _float_field(b, "lr", DEFAULT_LR, MIN_LR, MAX_LR),
        "probe_steps": _int_field(b, "probe_steps", DEFAULT_PROBE_STEPS, MIN_PROBE_STEPS, MAX_PROBE_STEPS),
        "probe_lr": _float_field(b, "probe_lr", DEFAULT_PROBE_LR, MIN_PROBE_LR, MAX_PROBE_LR),
        "probe_l2": _float_field(b, "probe_l2", DEFAULT_PROBE_L2, 0.0, MAX_PROBE_L2),
    }
    X = cap["_x"].detach().to("cpu", torch.float32)
    if X.dim() != 2 or int(X.shape[0]) == 0:
        raise _err("invalid_capture", "capture activation matrix is empty or malformed", status=409,
                   reason="invalid_capture")
    if not bool(torch.isfinite(X).all().item()):
        raise _err("nonfinite_activations", "capture activations contain non-finite values", status=409,
                   reason="nonfinite_activations")
    samples = cap["samples"]
    idxs = _split_indices(samples)
    if not idxs["train"]:
        raise _err("empty_train_split", "capture has no train-split samples; fitting is refused",
                   status=409, reason="empty_train_split")
    train_keys = {(samples[i]["split"], samples[i]["row_id"], int(samples[i]["token_index"]), int(samples[i]["token_id"]), i)
                  for i in idxs["train"]}
    held_keys = {(samples[i]["split"], samples[i]["row_id"], int(samples[i]["token_index"]), int(samples[i]["token_id"]), i)
                 for sp in HELDOUT_SPLITS for i in idxs[sp]}
    disjoint = len(train_keys & held_keys) == 0
    if not disjoint:
        raise _err("split_leakage", "train and held-out capture sample keys overlap", status=409,
                   reason="split_leakage")
    train_t = torch.tensor(idxs["train"], dtype=torch.long)
    spl_x = {sp: X[torch.tensor(idxs[sp], dtype=torch.long)] if idxs[sp] else X[:0] for sp in SPLITS}
    spl_y = {sp: torch.tensor([int(samples[i]["label"]) for i in idxs[sp]], dtype=torch.long)
             if idxs[sp] else torch.zeros(0, dtype=torch.long) for sp in SPLITS}
    x_train = X[train_t]
    y_train = spl_y["train"]
    if int(y_train.numel()) != int(x_train.shape[0]):
        raise _err("invalid_capture", "label count mismatch", status=500, reason="invalid_capture")
    if not bool(((y_train == 0) | (y_train == 1)).all().item()):
        raise _err("invalid_capture", "probe labels must be binary 0/1", status=409, reason="invalid_capture")
    sae = _fit_sae(x_train, spl_x, cfg, all_samples=samples)
    truth_dir = None
    if cap.get("synthetic_truth") and isinstance(cap["synthetic_truth"].get("true_direction"), list):
        truth_dir = torch.tensor(cap["synthetic_truth"]["true_direction"], dtype=torch.float32)
    probe = _fit_probe(x_train, y_train, spl_x, spl_y, cfg, seed=int(cfg["seed"]),
                       synthetic_truth_dir=truth_dir)
    weight_fp = _sha256_json({
        "sae": sae["weights_fingerprint"],
        "probe": probe.get("probe_weights_fingerprint"),
    })
    basis_fp = _sha256_json({
        "schema": FEATURES_BASIS_SCHEMA, "version": 1,
        "capture_fingerprint": cap["fingerprint"],
        "checkpoint_fingerprint": cap["checkpoint_fingerprint"],
        "label_rule": cap["label_rule"],
        "config": cfg,
        "weight_fingerprint": weight_fp,
    })
    basis_id = "bas-" + _fp_prefix(basis_fp)
    fit_keys_fp = _sha256_json([
        {"split": samples[i]["split"], "row_id": samples[i]["row_id"],
         "token_index": int(samples[i]["token_index"]), "token_id": int(samples[i]["token_id"]),
         "label": int(samples[i]["label"])} for i in idxs["train"]
    ])
    held_keys_fp = _sha256_json([
        {"split": samples[i]["split"], "row_id": samples[i]["row_id"],
         "token_index": int(samples[i]["token_index"]), "token_id": int(samples[i]["token_id"]),
         "label": int(samples[i]["label"])} for sp in HELDOUT_SPLITS for i in idxs[sp]
    ])
    labels_info = {
        "source": cap["source"],
        "label_rule": cap["label_rule"],
        "label_rule_info": copy.deepcopy(LABEL_RULE_INFO.get(cap["label_rule"])),
        "probe_label_kind": "derived_token_rule" if cap["source"] == "model" else "synthetic_fixture_label",
        "note": "derived teaching labels, not human annotations; hypotheses about feature meaning remain user-supplied and unverified",
    }
    metrics = {
        "probe": _probe_public(probe),
        "sae": {
            "train": copy.deepcopy(sae["train_metrics"]),
            "validation": copy.deepcopy(sae["validation_metrics"]),
            "test": copy.deepcopy(sae["test_metrics"]),
            "heldout": copy.deepcopy(sae["heldout_metrics"]),
            "active_fraction": sae["active_fraction"],
            "dead_feature_count": sae["dead_feature_count"],
            "active_feature_count": sae["active_feature_count"],
            "initial_loss": sae["initial_loss"],
            "final_loss": sae["final_loss"],
            "loss_history_kind": sae["loss_history_kind"],
        },
        "synthetic_evidence": copy.deepcopy(probe.get("synthetic_control_comparison")),
    }
    checks = {
        "fit_split": "train",
        "splits_used_for_sae_fit": ["train"],
        "splits_used_for_probe_fit": ["train"],
        "heldout_splits": list(HELDOUT_SPLITS),
        "train_sample_count": len(idxs["train"]),
        "heldout_sample_count": len(idxs["validation"]) + len(idxs["test"]),
        "validation_sample_count": len(idxs["validation"]),
        "test_sample_count": len(idxs["test"]),
        "train_heldout_keys_disjoint": True,
        "fit_sample_fingerprint": fit_keys_fp,
        "heldout_sample_fingerprint": held_keys_fp,
        "heldout_excluded_from_fit": True,
        "preprocessing_fit_split": "train",
        "shuffled_control_fit_split": "train",
    }
    basis = {
        "id": basis_id,
        "fingerprint": basis_fp,
        "basis_fingerprint": basis_fp,
        "capture_id": cap["id"],
        "capture_fingerprint": cap["fingerprint"],
        "policy_fingerprint": cap["policy_fingerprint"],
        "checkpoint_fingerprint": cap["checkpoint_fingerprint"],
        "weights_fingerprint": weight_fp,
        "config": cfg,
        "label_rule": cap["label_rule"],
        "label_info": labels_info,
        "metrics": metrics,
        "checks": checks,
        "features": sae["features"],
        "feature_count": int(cfg["width"]),
        "dead_feature_count": int(sae["dead_feature_count"]),
        "active_fraction": float(sae["active_fraction"]),
        "projection": copy.deepcopy(sae["projection"]),
        "splits": {sp: len(idxs[sp]) for sp in SPLITS},
        "hypotheses": {},
        "binding": copy.deepcopy(binding),
        "synthetic_truth_kind": "synthetic_known_direction" if cap["source"] == "synthetic" else None,
        "_sae_params": sae["params"],
        "_probe_w": probe.get("_w"), "_probe_b": probe.get("_b"),
        "_probe_mu": probe.get("_mu"), "_probe_sigma": probe.get("_sigma"),
        "_probe_w_orig": probe.get("_w_orig"), "_probe_b_orig": probe.get("_b_orig"),
    }
    return _clean_basis_private_safe(basis)


def _clean_basis_private_safe(basis: dict[str, Any]) -> dict[str, Any]:
    # keep private tensors in memory; public serializers strip keys starting with "_"
    return basis


def _public_basis(basis: dict[str, Any] | None) -> dict[str, Any] | None:
    if basis is None:
        return None
    out = {k: copy.deepcopy(v) for k, v in basis.items() if not str(k).startswith("_") and k != "hypotheses"}
    hyps = basis.get("hypotheses") or {}
    feats = []
    for f in basis.get("features") or []:
        ff = copy.deepcopy(f)
        h = hyps.get(str(f.get("feature_id")))
        ff["hypothesis"] = copy.deepcopy(h) if h else None
        feats.append(ff)
    out["features"] = feats
    out["hypotheses_count"] = len(hyps)
    return _clean(out)


def _feature_detail(basis: dict[str, Any], feature_id: int) -> dict[str, Any]:
    width = int(basis["config"]["width"])
    if feature_id < 0 or feature_id >= width:
        raise _err("invalid_feature", f"feature_id={feature_id} outside [0, {width - 1}]",
                   reason="feature_out_of_range", field="feature_id", value=feature_id, width=width)
    p = basis["_sae_params"]
    W_enc = p["W_enc"][:, feature_id].detach().to(torch.float32).cpu()
    W_dec = p["W_dec"][:, feature_id].detach().to(torch.float32).cpu()
    hyp = (basis.get("hypotheses") or {}).get(str(feature_id))
    feat = next((copy.deepcopy(f) for f in basis.get("features") or [] if int(f.get("feature_id", -1)) == feature_id), None)
    if feat is None:
        raise _err("invalid_feature", f"feature {feature_id} is missing from the fitted basis", status=500,
                   reason="invalid_feature")
    feat["hypothesis"] = copy.deepcopy(hyp) if hyp else None

    def top_components(vec: torch.Tensor, k: int = 8) -> list[dict[str, Any]]:
        order = sorted(range(int(vec.numel())), key=lambda i: (-abs(float(vec[i].item())), i))[:k]
        return [{"dim": int(i), "weight": float(vec[i].item())} for i in order]

    return _clean({
        "basis_id": basis["id"],
        "basis_fingerprint": basis["fingerprint"],
        "capture_id": basis["capture_id"],
        "feature_id": int(feature_id),
        "encoder_vector": _float_list(W_enc),
        "decoder_vector": _float_list(W_dec),
        "encoder_norm": _vec_norm(W_enc),
        "decoder_norm": _vec_norm(W_dec),
        "encoder_bias": float(p["b_enc"][feature_id].item()),
        "encoder_top_components": top_components(W_enc),
        "decoder_top_components": top_components(W_dec),
        "axis_note": "encoder_vector is column f of W_enc (input dim -> feature f); decoder_vector is column f of W_dec (feature f -> input dim reconstruction direction)",
        "feature": feat,
        "hypothesis": copy.deepcopy(hyp) if hyp else None,
        "kind": "derived weight inspection; coordinates and weights are authoritative Python/PyTorch values",
    })


# ----------------------------------------------------------------------------
# steering / ablation with residual retention and controls
# ----------------------------------------------------------------------------
def _model_logits_last(model: Any, ids_t: torch.Tensor, pos_t: torch.Tensor, *, hook=None) -> torch.Tensor:
    with torch.no_grad():
        out = model.forward(ids_t, pos_t, logits="last", **({"hook": hook} if hook is not None else {}))
    logits = out.logits
    if logits is None:
        raise _err("unexpected_logits", "model returned no logits", status=500, reason="unexpected_logits")
    logits = logits.detach().to("cpu", torch.float32)
    if logits.dim() == 2:
        logits = logits[0]
    elif logits.dim() == 3:
        logits = logits[0, -1, :]
    if logits.dim() != 1:
        raise _err("unexpected_logits", f"unexpected logits shape {list(logits.shape)}", status=500,
                   reason="unexpected_logits", shape=[int(x) for x in logits.shape])
    return logits.contiguous()


def _compare_logits(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    diff = (a.to(torch.float64) - b.to(torch.float64))
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    denom = float(b.to(torch.float64).abs().max().item()) if b.numel() else 0.0
    return {
        "max_abs_diff": max_abs,
        "max_rel_diff": float(max_abs / max(denom, 1e-12)),
        "bit_exact": bool(torch.equal(a, b)),
        "all_finite": bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item()),
        "max_abs_diff_kind": "measured float32 logits difference on CPU",
    }


def _probs_stats(logits_base: torch.Tensor, logits_new: torch.Tensor) -> dict[str, Any]:
    a = logits_base.to(torch.float64)
    b = logits_new.to(torch.float64)
    logp = torch.log_softmax(a, dim=-1)
    logq = torch.log_softmax(b, dim=-1)
    p = torch.exp(logp)
    q = torch.exp(logq)
    kl = float((p * (logp - logq)).sum().item())
    tv = float(0.5 * (p - q).abs().sum().item())
    diff = b - a
    return {
        "kl_divergence": kl,
        "total_variation": tv,
        "max_abs_logit_diff": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "logit_l2": float(diff.norm().item()) if diff.numel() else 0.0,
    }


def _top_tokens(logits: torch.Tensor, tok: Any, k: int = 5) -> list[dict[str, Any]]:
    a = logits.to(torch.float64)
    lp = torch.log_softmax(a, dim=-1)
    probs = torch.exp(lp)
    kk = min(k, int(logits.numel()))
    vals, idxs = torch.topk(a, kk) if kk > 0 else (torch.zeros(0), torch.zeros(0, dtype=torch.long))
    out = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        out.append({"token_id": int(i), "text": _tok_text(tok, int(i)),
                    "logit": float(v), "prob": float(probs[int(i)].item())})
    return out


def _steer_prompt(ws: Any, cap: dict[str, Any], basis: dict[str, Any], body: Mapping[str, Any]) -> dict[str, Any]:
    b = _check_body(body, ("basis_id", "feature_id", "mode", "strength", "prompt", "position_scope",
                          "target_token_text", "target_token_id", "random_controls", "control_seed"),
                    required=("basis_id", "feature_id", "prompt"))
    model, tok = _require_loaded_model(ws)
    if cap.get("source") != "model":
        raise _err("steering_unavailable", "steering requires a capture collected from the loaded model (not the synthetic fixture)",
                   status=409, reason="steering_requires_model_capture", source=cap.get("source"))
    feature_id = _int_field(b, "feature_id", 0, 0, int(basis["config"]["width"]) - 1)
    mode = _str_field(b, "mode", "steer", max_len=16, min_len=1)
    if mode not in ("ablate", "steer"):
        raise _err("invalid_request", "mode must be ablate or steer", reason="invalid_mode", field="mode",
                   allowed=["ablate", "steer"])
    strength_raw = b.get("strength", 1.0 if mode == "steer" else 0.0)
    strength = _float_field({"strength": strength_raw}, "strength", 1.0 if mode == "steer" else 0.0,
                            -MAX_STEER_STRENGTH, MAX_STEER_STRENGTH)
    if mode == "ablate":
        strength = 0.0
    prompt = _str_field(b, "prompt", None, max_len=MAX_PROMPT_CHARS, min_len=1)
    if not prompt.strip():
        raise _err("invalid_request", "prompt must not be blank", reason="empty_field", field="prompt")
    try:
        prompt_ids = [int(x) for x in tok.encode(prompt)]
    except Exception as exc:
        raise _err("tokenization_failed", f"prompt tokenization failed: {type(exc).__name__}: {exc}",
                   status=500, reason="tokenization_failed") from None
    if not prompt_ids:
        raise _err("empty_prompt", "prompt tokenized to zero tokens", status=409, reason="empty_prompt")
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise _err("invalid_request", f"prompt encodes to {len(prompt_ids)} tokens; maximum is {MAX_PROMPT_TOKENS}",
                   reason="prompt_too_many_tokens", field="prompt", token_count=len(prompt_ids),
                   max_tokens=MAX_PROMPT_TOKENS)
    ctx_limit = RUNTIMEMOD._model_context_limit(model)
    if ctx_limit is not None and ctx_limit > 0 and len(prompt_ids) > int(ctx_limit):
        raise _err("context_limit_exceeded",
                   f"prompt needs {len(prompt_ids)} tokens but model context limit is {ctx_limit}",
                   status=409, reason="context_limit_exceeded", prompt_tokens=len(prompt_ids),
                   max_positions=int(ctx_limit))
    V = int(getattr(model, "V", 0) or 0)
    if V and any(i < 0 or i >= V for i in prompt_ids):
        raise _err("invalid_token_id", "prompt contains a token id outside the model vocabulary", status=409,
                   reason="invalid_token_id")
    position_scope = _str_field(b, "position_scope", "last", max_len=16, min_len=1)
    if position_scope not in ("last", "all"):
        raise _err("invalid_request", "position_scope must be last or all", reason="invalid_position_scope",
                   field="position_scope", allowed=["last", "all"])
    controls = _int_field(b, "random_controls", DEFAULT_RANDOM_CONTROLS, 0, MAX_RANDOM_CONTROLS)
    control_seed = _int_field(b, "control_seed", 0, 0, MAX_SEED)
    site, layer = str(cap["site"]), int(cap["layer"])
    site_name = site
    exp_layer = int(layer)
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)
    T = len(prompt_ids)
    pos_t = torch.arange(T, dtype=torch.float32)
    # clean unhooked baseline logits
    clean_logits = _model_logits_last(model, ids_t, pos_t)
    # identity capture pass (hook returns x unchanged) records the site tensor and checks parity
    capture_box: dict[str, Any] = {"x": None, "matches": 0}

    def _identity_hook(name, layer_h, x, slot):
        if name == site_name and int(layer_h) == exp_layer:
            capture_box["matches"] += 1
            if capture_box["x"] is None:
                capture_box["x"] = x.detach().to("cpu", torch.float32).clone()
        return x

    identity_logits = _model_logits_last(model, ids_t, pos_t, hook=_identity_hook)
    zero_parity = _compare_logits(identity_logits, clean_logits)
    x_raw = capture_box["x"]
    if x_raw is None:
        raise _err("site_not_reached", f"declared site {site_name} at layer {exp_layer} was not reached during the forward pass",
                   status=409, reason="site_not_reached", site=site_name, layer=exp_layer)
    if x_raw.dim() != 3 or int(x_raw.shape[0]) != 1 or int(x_raw.shape[1]) != T or int(x_raw.shape[2]) != int(basis["config"].get("dim", cap["dim"])):
        # basis dim comes from capture; use capture dim for a clear check
        if x_raw.dim() != 3 or int(x_raw.shape[0]) != 1 or int(x_raw.shape[1]) != T or int(x_raw.shape[2]) != int(cap["dim"]):
            raise _err("site_shape_mismatch",
                       f"captured steering activation shape {list(x_raw.shape)} does not match [1, {T}, {int(cap['dim'])}]",
                       status=409, reason="site_shape_mismatch", shape=[int(v) for v in x_raw.shape],
                       expected=[1, T, int(cap["dim"])])
    x = x_raw.to(torch.float32)
    # sanity: capture feature dimension matches SAE input dimension
    p = basis["_sae_params"]
    if int(p["W_enc"].shape[0]) != int(x.shape[2]):
        raise _err("basis_dimension_mismatch", "basis input dimension does not match capture/site dimension",
                   status=409, reason="basis_dimension_mismatch",
                   basis_dim=int(p["W_enc"].shape[0]), capture_dim=int(x.shape[2]))
    h = torch.relu(x @ p["W_enc"] + p["b_enc"])
    x_hat = h @ p["W_dec"].T + p["b_dec"]
    residual = x - x_hat
    d_f = p["W_dec"][:, feature_id].to(torch.float32)
    h_f = h[0, :, feature_id]  # [T]
    sel_idx = torch.tensor([T - 1] if position_scope == "last" else list(range(T)), dtype=torch.long)
    sel_mask = torch.zeros(T, dtype=torch.bool)
    sel_mask[sel_idx] = True
    # residual stats on selected positions
    res_sel = residual[0, sel_mask, :].to(torch.float64)
    x_sel = x[0, sel_mask, :].to(torch.float64)
    res_norm = float(res_sel.norm().item())
    x_norm = float(x_sel.norm().item())
    rel_res = float((res_norm * res_norm) / max(x_norm * x_norm, 1e-20))
    feature_acts = h[0, sel_mask, feature_id]

    def _replacement_logits(x_mod: torch.Tensor) -> torch.Tensor:
        def hook_mod(name, layer_h, tensor, slot):
            if name == site_name and int(layer_h) == exp_layer:
                return x_mod
            return tensor
        return _model_logits_last(model, ids_t, pos_t, hook=hook_mod)

    # zero-strength steer is an exact identity: keep x unchanged (no residual round-trip)
    x_base = x.clone()
    if mode == "steer" and strength == 0.0:
        x_mod = x_base
    else:
        x_mod = x_base.clone()
        for t in sel_idx.tolist():
            if mode == "ablate":
                # residual + decode with feature contribution removed
                xhat_mod_t = x_hat[0, t, :] - h_f[t] * d_f
                x_mod[0, t, :] = residual[0, t, :] + xhat_mod_t
            else:
                # residual + decode with feature activation shifted by strength
                xhat_mod_t = x_hat[0, t, :] + strength * d_f
                x_mod[0, t, :] = residual[0, t, :] + xhat_mod_t
    steered_logits = _replacement_logits(x_mod)
    applied_delta = (x_mod - x_base)
    applied_l2 = float(applied_delta.to(torch.float64).norm().item())
    per_pos_norm = applied_delta[0, sel_mask, :].to(torch.float64).norm(dim=-1)
    change = _probs_stats(clean_logits, steered_logits)
    change["max_abs_logit_diff_steered_vs_clean"] = change.get("max_abs_logit_diff")
    # target selection
    if b.get("target_token_id") is not None:
        tid_raw = b.get("target_token_id")
        if isinstance(tid_raw, bool) or not isinstance(tid_raw, int):
            raise _err("invalid_request", "target_token_id must be an integer", reason="invalid_integer",
                       field="target_token_id")
        if tid_raw < 0 or (V and tid_raw >= V):
            raise _err("invalid_request", f"target_token_id={tid_raw} is outside [0, {V - 1}]",
                       reason="value_out_of_range", field="target_token_id", value=tid_raw, min=0,
                       max=V - 1 if V else None)
        target_id = int(tid_raw)
        target_source = "requested_token_id"
    elif b.get("target_token_text") is not None:
        ttext = b.get("target_token_text")
        if not isinstance(ttext, str) or not ttext.strip():
            raise _err("invalid_request", "target_token_text must be a non-empty string", reason="empty_field",
                       field="target_token_text")
        if len(ttext) > 200:
            raise _err("invalid_request", "target_token_text is too long", reason="too_long",
                       field="target_token_text", max_len=200)
        try:
            tids = [int(v) for v in tok.encode(ttext)]
        except Exception:
            tids = []
        if len(tids) != 1:
            raise _err("invalid_target", f"target_token_text must encode to exactly one token (got {len(tids)})",
                       reason="target_not_single_token", field="target_token_text", token_count=len(tids))
        target_id = int(tids[0])
        target_source = "requested_token_text"
    else:
        target_id = int(torch.argmax(clean_logits).item())
        target_source = "baseline_argmax"
    base_f64 = clean_logits.to(torch.float64)
    steer_f64 = steered_logits.to(torch.float64)
    logp_base = torch.log_softmax(base_f64, dim=-1)
    logp_steer = torch.log_softmax(steer_f64, dim=-1)
    p_base = float(torch.exp(logp_base[target_id]).item())
    p_steer = float(torch.exp(logp_steer[target_id]).item())
    target_logit_base = float(base_f64[target_id].item())
    target_logit_steer = float(steer_f64[target_id].item())
    target_delta = target_logit_steer - target_logit_base
    # top movers
    diff_all = (steer_f64 - base_f64)
    k_mov = min(8, int(diff_all.numel()))
    mov_vals, mov_idx = torch.topk(diff_all.abs(), k_mov) if k_mov > 0 else (torch.zeros(0), torch.zeros(0, dtype=torch.long))
    movers = []
    for _, idx_t in zip(mov_vals.tolist(), mov_idx.tolist()):
        i = int(idx_t)
        movers.append({
            "token_id": i, "text": _tok_text(tok, i),
            "delta_logit": float(diff_all[i].item()),
            "baseline_logit": float(base_f64[i].item()), "steered_logit": float(steer_f64[i].item()),
            "baseline_prob": float(torch.exp(logp_base[i]).item()),
            "steered_prob": float(torch.exp(logp_steer[i]).item()),
        })
    # random controls
    g = torch.Generator(device="cpu").manual_seed(int((control_seed + 918_273) & ((1 << 63) - 1)))
    width = int(basis["config"]["width"])
    random_features: list[dict[str, Any]] = []
    random_directions: list[dict[str, Any]] = []
    feature_pool = [f for f in range(width) if f != feature_id]
    if controls > 0 and feature_pool:
        perm = torch.randperm(len(feature_pool), generator=g).tolist()
        chosen = [feature_pool[p] for p in perm[:min(controls, len(feature_pool))]]
    else:
        chosen = []
    for cf in chosen:
        d_c = p["W_dec"][:, int(cf)].to(torch.float32)
        cf_h = h[0, :, int(cf)]
        xm_c = x_base.clone()
        for t in sel_idx.tolist():
            if mode == "ablate":
                x_hat_c = x_hat[0, t, :] - cf_h[t] * d_c
            else:
                x_hat_c = x_hat[0, t, :] + strength * d_c
            xm_c[0, t, :] = residual[0, t, :] + x_hat_c
        logits_c = _replacement_logits(xm_c)
        cstats = _probs_stats(clean_logits, logits_c)
        cf_delta = float(logits_c.to(torch.float64)[target_id].item() - target_logit_base)
        random_features.append({
            "feature_id": int(cf), "target_logit_delta": cf_delta,
            "target_logit_abs_delta": abs(cf_delta),
            "kl_divergence": cstats["kl_divergence"],
            "max_abs_logit_diff": cstats["max_abs_logit_diff"],
            "kind": "seeded_random_feature_control",
        })
    # random direction controls: same per-position L2 norms as applied delta
    for ci in range(controls):
        rr = torch.randn((int(sel_mask.sum().item()), int(x.shape[2])), generator=g, dtype=torch.float64)
        norms = rr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # if delta norm is zero, keep zero (no-op control)
        target_norms = per_pos_norm.to(torch.float64).unsqueeze(-1)
        rr = rr / norms * target_norms
        xm_r = x_base.clone()
        for j, t in enumerate(sel_idx.tolist()):
            xm_r[0, t, :] = xm_r[0, t, :] + rr[j].to(torch.float32)
        logits_r = _replacement_logits(xm_r)
        rstats = _probs_stats(clean_logits, logits_r)
        r_delta = float(logits_r.to(torch.float64)[target_id].item() - target_logit_base)
        random_directions.append({
            "control_index": ci, "target_logit_delta": r_delta,
            "target_logit_abs_delta": abs(r_delta),
            "kl_divergence": rstats["kl_divergence"],
            "max_abs_logit_diff": rstats["max_abs_logit_diff"],
            "kind": "seeded_random_direction_same_norm_control",
        })

    def _summary(vals: Sequence[float]) -> dict[str, Any] | None:
        if not vals:
            return None
        return {"count": len(vals), "mean": float(sum(vals) / len(vals)),
                "mean_abs": float(sum(abs(v) for v in vals) / len(vals)),
                "max_abs": float(max(abs(v) for v in vals))}

    rf_summary = _summary([v["target_logit_delta"] for v in random_features])
    rd_summary = _summary([v["target_logit_delta"] for v in random_directions])
    selected_abs = abs(target_delta)
    comparison = {
        "seed": int(control_seed),
        "random_feature_controls": random_features,
        "random_direction_controls": random_directions,
        "summary": {
            "random_feature": rf_summary,
            "random_direction": rd_summary,
            "selected_target_logit_delta": target_delta,
            "selected_target_logit_abs_delta": selected_abs,
            "selected_exceeds_random_feature_mean_abs": (bool(selected_abs > rf_summary["mean_abs"]) if rf_summary else None),
            "selected_exceeds_random_direction_mean_abs": (bool(selected_abs > rd_summary["mean_abs"]) if rd_summary else None),
            "kind": "derived comparison within the same prompt/site/basis; not a statistical test",
        },
    }
    hyp = (basis.get("hypotheses") or {}).get(str(feature_id))
    return _clean({
        "basis_id": basis["id"],
        "basis_fingerprint": basis["fingerprint"],
        "capture_id": cap["id"],
        "feature_id": int(feature_id),
        "mode": mode,
        "strength": float(strength),
        "position_scope": position_scope,
        "selected_positions": int(sel_mask.sum().item()),
        "prompt_tokens": int(T),
        "site": site_name,
        "layer": exp_layer,
        "target": {
            "token_id": int(target_id), "text": _tok_text(tok, int(target_id)),
            "source": target_source,
        },
        "formula": FORMULAS["intervention"],
        "zero_intervention": {
            "identity_matches_clean_logits": zero_parity,
            "verified": bool(zero_parity["max_abs_diff"] <= 1e-6),
            "steered_zero_strength_exact_identity": bool(mode == "steer" and strength == 0.0),
            "note": "identity hook logits are compared against a clean unhooked forward pass; steer strength 0 returns x unchanged",
        },
        "change": {
            "target_logit_baseline": target_logit_base,
            "target_logit_steered": target_logit_steer,
            "target_logit_delta": target_delta,
            "target_prob_baseline": p_base,
            "target_prob_steered": p_steer,
            "target_prob_delta": p_steer - p_base,
            "target_logprob_baseline": float(logp_base[target_id].item()),
            "target_logprob_steered": float(logp_steer[target_id].item()),
            "kl_divergence": change["kl_divergence"],
            "total_variation": change["total_variation"],
            "max_abs_logit_diff": change["max_abs_logit_diff"],
            "logit_l2": change["logit_l2"],
        },
        "baseline_top": _top_tokens(clean_logits, tok, 5),
        "steered_top": _top_tokens(steered_logits, tok, 5),
        "top_movers": movers,
        "residual": {
            "positions": int(sel_mask.sum().item()),
            "reconstruction_mse": float(((x_hat[0, sel_mask, :] - x[0, sel_mask, :]) ** 2).mean().item()),
            "residual_norm": res_norm,
            "activation_norm": x_norm,
            "relative_residual": rel_res,
            "reconstruction_ratio": float(max(0.0, 1.0 - rel_res)),
            "feature_activation_mean": float(feature_acts.mean().item()) if feature_acts.numel() else 0.0,
            "feature_activation_max": float(feature_acts.max().item()) if feature_acts.numel() else 0.0,
            "formula": "residual = x - x_hat; replacement = residual + decode(feature component modified); residual is retained exactly at modified positions",
        },
        "applied_delta": {
            "l2_norm": applied_l2,
            "per_position_l2_norm": [float(v) for v in per_pos_norm.tolist()],
            "kind": "derived norm of the actual replacement minus the activation at selected positions",
        },
        "controls": comparison,
        "hypothesis": copy.deepcopy(hyp) if hyp else None,
        "hypothesis_note": "user-supplied interpretation only; unverified and never used as a fact",
        "binding": copy.deepcopy(basis.get("binding")),
    })


# ----------------------------------------------------------------------------
# manager and exports
# ----------------------------------------------------------------------------
def _limits_payload() -> dict[str, Any]:
    return {
        "max_capture_samples": MAX_CAPTURE_SAMPLES,
        "default_capture_samples": DEFAULT_CAPTURE_SAMPLES,
        "max_capture_bytes": MAX_CAPTURE_BYTES,
        "max_rows_per_split": MAX_ROWS_PER_SPLIT,
        "default_rows_per_split": DEFAULT_ROWS_PER_SPLIT,
        "max_tokens_per_row": MAX_TOKENS_PER_ROW,
        "default_tokens_per_row": DEFAULT_TOKENS_PER_ROW,
        "max_row_chars": MAX_ROW_CHARS,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "min_sae_width": MIN_SAE_WIDTH,
        "default_sae_width": DEFAULT_SAE_WIDTH,
        "max_sae_width": MAX_SAE_WIDTH,
        "min_sparsity": MIN_SPARSITY,
        "default_sparsity": DEFAULT_SPARSITY,
        "max_sparsity": MAX_SPARSITY,
        "default_train_steps": DEFAULT_TRAIN_STEPS,
        "max_train_steps": MAX_TRAIN_STEPS,
        "min_lr": MIN_LR,
        "default_lr": DEFAULT_LR,
        "max_lr": MAX_LR,
        "default_probe_steps": DEFAULT_PROBE_STEPS,
        "max_probe_steps": MAX_PROBE_STEPS,
        "default_probe_lr": DEFAULT_PROBE_LR,
        "min_probe_lr": MIN_PROBE_LR,
        "max_probe_lr": MAX_PROBE_LR,
        "default_probe_l2": DEFAULT_PROBE_L2,
        "max_probe_l2": MAX_PROBE_L2,
        "max_seed": MAX_SEED,
        "default_synthetic_train": DEFAULT_SYNTHETIC_TRAIN,
        "default_synthetic_validation": DEFAULT_SYNTHETIC_VALIDATION,
        "default_synthetic_test": DEFAULT_SYNTHETIC_TEST,
        "min_synthetic_count": MIN_SYNTHETIC_COUNT,
        "max_synthetic_count": MAX_SYNTHETIC_COUNT,
        "default_synthetic_dim": DEFAULT_SYNTHETIC_DIM,
        "min_synthetic_dim": MIN_SYNTHETIC_DIM,
        "max_synthetic_dim": MAX_SYNTHETIC_DIM,
        "default_synthetic_strength": DEFAULT_SYNTHETIC_STRENGTH,
        "default_synthetic_noise": DEFAULT_SYNTHETIC_NOISE,
        "default_synthetic_seed": DEFAULT_SYNTHETIC_SEED,
        "max_top_spans": MAX_TOP_SPANS,
        "max_hypothesis_chars": MAX_HYPOTHESIS_CHARS,
        "max_random_controls": MAX_RANDOM_CONTROLS,
        "default_random_controls": DEFAULT_RANDOM_CONTROLS,
        "max_steer_strength": MAX_STEER_STRENGTH,
        "active_threshold": ACTIVE_THRESHOLD,
    }


def definitions_payload() -> dict[str, Any]:
    return _clean({
        "ok": True,
        "schema": FEATURES_DEFINITIONS_SCHEMA,
        "version": FEATURES_VERSION,
        "limits": _limits_payload(),
        "sites": [copy.deepcopy(DECLARED_SITE_SPECS[k]) for k in DECLARED_SITES],
        "label_rules": {k: copy.deepcopy(v) for k, v in LABEL_RULE_INFO.items()},
        "model_label_rules": list(MODEL_LABEL_RULES),
        "splits": list(SPLITS),
        "heldout_splits": list(HELDOUT_SPLITS),
        "defaults": {
            "capture": {"source": "model", "site": "resid_post", "layer": 0,
                        "label_rule": DEFAULT_LABEL_RULE, "splits": list(SPLITS),
                        "max_rows_per_split": DEFAULT_ROWS_PER_SPLIT, "max_tokens_per_row": DEFAULT_TOKENS_PER_ROW,
                        "max_samples": DEFAULT_CAPTURE_SAMPLES},
            "synthetic": {"dim": DEFAULT_SYNTHETIC_DIM, "strength": DEFAULT_SYNTHETIC_STRENGTH,
                          "noise": DEFAULT_SYNTHETIC_NOISE, "seed": DEFAULT_SYNTHETIC_SEED,
                          "n_train": DEFAULT_SYNTHETIC_TRAIN, "n_validation": DEFAULT_SYNTHETIC_VALIDATION,
                          "n_test": DEFAULT_SYNTHETIC_TEST},
            "fit": {"width": DEFAULT_SAE_WIDTH, "sparsity": DEFAULT_SPARSITY, "seed": 0,
                    "steps": DEFAULT_TRAIN_STEPS, "lr": DEFAULT_LR,
                    "probe_steps": DEFAULT_PROBE_STEPS, "probe_lr": DEFAULT_PROBE_LR,
                    "probe_l2": DEFAULT_PROBE_L2},
            "steer": {"mode": "steer", "strength": 1.0, "position_scope": "last",
                      "random_controls": DEFAULT_RANDOM_CONTROLS, "control_seed": 0},
        },
        "formulas": copy.deepcopy(FORMULAS),
        "labels": copy.deepcopy(LABELS),
        "export": {
            "schema": FEATURES_EXPORT_SCHEMA, "version": FEATURES_EXPORT_VERSION,
            "reproducible": "canonical JSON; no timestamps or volatile state; deterministic export_digest",
        },
    })


class FeaturesManager:
    def __init__(self, ws: Any):
        self.ws = ws
        self.lock = threading.RLock()
        self.binding: dict[str, Any] | None = None
        self.capture: dict[str, Any] | None = None
        self.basis: dict[str, Any] | None = None
        self.selected_feature_id: int | None = None
        self.intervention: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.invalidated: dict[str, Any] | None = None
        self.last_discarded: dict[str, Any] | None = None

    def _event(self, kind: str, code: str, message: str, **details: Any) -> None:
        self.events.append({
            "at": time.time(), "kind": str(kind), "code": str(code), "message": str(message),
            **copy.deepcopy(details),
        })
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def _state_brief_locked(self) -> dict[str, Any]:
        return {
            "had_capture": self.capture is not None,
            "capture_id": (self.capture or {}).get("id"),
            "had_basis": self.basis is not None,
            "basis_id": (self.basis or {}).get("id"),
            "had_intervention": self.intervention is not None,
        }

    def _invalidate_locked(self, reason: str, **details: Any) -> None:
        brief = self._state_brief_locked()
        had = bool(brief["had_capture"] or brief["had_basis"] or brief["had_intervention"])
        self.capture = None
        self.basis = None
        self.selected_feature_id = None
        self.intervention = None
        if had:
            inv = {
                "reason": str(reason), "at": time.time(), "previous": brief,
                "workspace_id": getattr(self.ws, "id", None),
                **copy.deepcopy(details),
                "note": "feature capture, fitted basis, hypotheses and intervention results were invalidated and released",
            }
            self.invalidated = inv
            self.last_discarded = copy.deepcopy(inv)
            self._event("invalidation", str(reason), "feature workbench state invalidated", **details)

    def bind(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            b = _binding(ws)
            if self.binding is not None and b != self.binding:
                self._invalidate_locked(
                    "model_or_workspace_changed",
                    previous_model_revision=(self.binding or {}).get("model_revision"),
                    current_model_revision=b.get("model_revision"),
                    current_model_id=b.get("model_id"),
                    current_model_state=b.get("model_state"),
                )
            self.binding = b
            return copy.deepcopy(b)

    def release_workspace(self, reason: str = "workspace_closed") -> None:
        with self.lock:
            had = any(v for k, v in self._state_brief_locked().items() if k.startswith("had_"))
            if had:
                self._invalidate_locked(str(reason), release=True)
            self.capture = None
            self.basis = None
            self.selected_feature_id = None
            self.intervention = None
            self.binding = None
            if had:
                self.last_discarded = {
                    "reason": str(reason), "at": time.time(), "released": True,
                    "note": "workspace feature workbench state released",
                }
            self._event("release", "workspace_released", "feature workbench state released", reason=str(reason))

    def _require_basis(self, ws: Any, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], int]:
        basis_id = _str_field(body, "basis_id", None, max_len=64, min_len=1)
        if self.capture is None or self.basis is None:
            raise _err("stale_basis", "no fitted basis is current; capture and fit again", status=409,
                       reason="stale_basis", requested_basis_id=basis_id, current_basis_id=None)
        if basis_id != self.basis.get("id"):
            raise _err("stale_basis", "basis_id does not match the current fitted basis; refit from the current capture",
                       status=409, reason="stale_basis", requested_basis_id=basis_id,
                       current_basis_id=self.basis.get("id"))
        cur_bind = self.binding or _binding(ws)
        if self.basis.get("capture_fingerprint") != self.capture.get("fingerprint"):
            raise _err("stale_basis", "fitted basis does not match the current capture fingerprint", status=409,
                       reason="stale_capture", requested_basis_id=basis_id, current_basis_id=self.basis.get("id"))
        if self.basis.get("binding") != cur_bind:
            raise _err("stale_basis", "fitted basis is bound to a different model/workspace binding; refit",
                       status=409, reason="stale_basis_binding",
                       requested_basis_id=basis_id, current_basis_id=self.basis.get("id"))
        feature_id = 0
        if "feature_id" in body and body.get("feature_id") is not None:
            feature_id = _int_field(body, "feature_id", 0, 0, int(self.basis["config"]["width"]) - 1)
        return self.capture, self.basis, feature_id

    def capture_activation(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        b = dict(body)
        source = _str_field(b, "source", "model", max_len=16, min_len=1)
        with self.lock:
            self.bind(ws)
            if source == "synthetic":
                cap = _capture_synthetic(ws, b, self.binding or _binding(ws))
            elif source == "model":
                cap = _hook_capture_model_cap(ws=ws, body=b, binding=self.binding or _binding(ws))
            else:
                raise _err("invalid_request", "capture source must be model or synthetic", reason="invalid_source",
                           field="source", allowed=["model", "synthetic"])
            self.capture = cap
            self.basis = None
            self.selected_feature_id = None
            self.intervention = None
            self._event("capture", "computed", "bounded activation capture collected",
                        capture_id=cap["id"], source=cap["source"], sample_count=len(cap["samples"]),
                        site=cap["site_id"], dim=cap["dim"], split_counts=cap["split_counts"])
            return self._state_locked(ws)

    def fit(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        b = dict(body)
        with self.lock:
            self.bind(ws)
            if self.capture is None:
                raise _err("no_capture", "collect an activation capture before fitting", status=409,
                           reason="no_capture")
            basis = _fit_basis(self.capture, self.binding or _binding(ws), b)
            self.basis = basis
            self.selected_feature_id = 0
            self.intervention = None
            self._event("fit", "computed", "linear probe and sparse autoencoder fitted on train split only",
                        basis_id=basis["id"], capture_id=basis["capture_id"],
                        width=basis["config"]["width"], steps=basis["config"]["steps"],
                        seed=basis["config"]["seed"],
                        fit_split="train", train_samples=basis["checks"]["train_sample_count"],
                        heldout_samples=basis["checks"]["heldout_sample_count"])
            return self._state_locked(ws)

    def select(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _check_body(body or {}, ("basis_id", "feature_id"), required=("basis_id", "feature_id"))
        with self.lock:
            self.bind(ws)
            _cap, basis, fid = self._require_basis(ws, b)
            self.selected_feature_id = int(fid)
            self._event("select", "selected", "feature selected for inspection", basis_id=basis["id"],
                        feature_id=int(fid))
            return self._state_locked(ws)

    def set_hypothesis(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _check_body(body or {}, ("basis_id", "feature_id", "hypothesis", "text"),
                        required=("basis_id", "feature_id"))
        with self.lock:
            self.bind(ws)
            _cap, basis, fid = self._require_basis(ws, b)
            raw = b.get("hypothesis", b.get("text", ""))
            if raw is None:
                raw = ""
            if not isinstance(raw, str):
                raise _err("invalid_request", "hypothesis must be a string", reason="invalid_string",
                           field="hypothesis")
            if len(raw) > MAX_HYPOTHESIS_CHARS:
                raise _err("invalid_request", f"hypothesis is too long (max {MAX_HYPOTHESIS_CHARS} characters)",
                           reason="too_long", field="hypothesis", max_len=MAX_HYPOTHESIS_CHARS)
            s = raw.strip()
            if CONTROL_CHARS_RE.search(s):
                raise _err("invalid_request", "hypothesis contains control characters", reason="invalid_string",
                           field="hypothesis")
            hypotheses = basis.setdefault("hypotheses", {})
            if s:
                hypotheses[str(int(fid))] = {
                    "text": s, "label_kind": "user_hypothesis", "verified": False,
                    "disclaimer": "User-supplied interpretation; unverified and not treated as a fact.",
                }
                self._event("hypothesis", "updated", "user hypothesis stored (unverified)",
                            basis_id=basis["id"], feature_id=int(fid))
            else:
                hypotheses.pop(str(int(fid)), None)
                self._event("hypothesis", "cleared", "user hypothesis cleared",
                            basis_id=basis["id"], feature_id=int(fid))
            return self._state_locked(ws)

    def steer(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise _err("invalid_request", "request body must be a JSON object", reason="invalid_request")
        b = dict(body)
        with self.lock:
            self.bind(ws)
            cap, basis, fid = self._require_basis(ws, b)
            result = _steer_prompt(ws, cap, basis, b)
            self.intervention = result
            self.selected_feature_id = int(fid)
            self._event("steer", "computed", "feature intervention evaluated with residual retention and controls",
                        basis_id=basis["id"], feature_id=int(fid), mode=result["mode"],
                        strength=result["strength"],
                        zero_verified=bool(result["zero_intervention"]["verified"]))
            return self._state_locked(ws)

    def reset(self, ws: Any, body: Mapping[str, Any]) -> dict[str, Any]:
        b = _check_body(body or {}, ())
        with self.lock:
            self.bind(ws)
            self._invalidate_locked("reset", reset=True)
            self._event("reset", "reset", "feature workbench state reset")
            return self._state_locked(ws)

    def export_payload(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            if self.capture is None and self.basis is None:
                raise _err("nothing_to_export", "no capture or fitted basis is available to export", status=409,
                           reason="nothing_to_export")
            cap = self.capture
            basis = self.basis
            cap_public = _public_capture(cap)
            basis_export = None
            if basis is not None:
                p = basis["_sae_params"]
                probe = basis["metrics"].get("probe") or {}
                basis_public = _public_basis(basis)
                basis_export = {
                    **basis_public,
                    "weights": {
                        "encoder": _float_list(p["W_enc"].detach().cpu()),
                        "encoder_shape": [int(v) for v in p["W_enc"].shape],
                        "encoder_layout": "row-major [dim, width]: encoder[input_dim][feature]",
                        "encoder_bias": _float_list(p["b_enc"]),
                        "decoder": _float_list(p["W_dec"].detach().cpu()),
                        "decoder_shape": [int(v) for v in p["W_dec"].shape],
                        "decoder_layout": "row-major [dim, width]: decoder[input_dim][feature]",
                        "decoder_bias": _float_list(p["b_dec"]),
                        "weights_fingerprint": basis["weights_fingerprint"],
                    },
                    "probe": {
                        "summary": copy.deepcopy(probe),
                        "available": bool(probe.get("available")),
                        "direction": _float_list(basis["_probe_w_orig"]) if basis.get("_probe_w_orig") is not None else None,
                        "bias": float(basis["_probe_b_orig"].item()) if basis.get("_probe_b_orig") is not None else None,
                        "standardized_weights": _float_list(basis["_probe_w"]) if basis.get("_probe_w") is not None else None,
                        "standardized_bias": float(basis["_probe_b"].item()) if basis.get("_probe_b") is not None else None,
                        "standardization_mean": _float_list(basis["_probe_mu"]) if basis.get("_probe_mu") is not None else None,
                        "standardization_sigma": _float_list(basis["_probe_sigma"]) if basis.get("_probe_sigma") is not None else None,
                        "preprocessing_fit_split": "train",
                    },
                    "hypotheses": copy.deepcopy(basis.get("hypotheses") or {}),
                }
            payload: dict[str, Any] = {
                "ok": True,
                "schema": FEATURES_EXPORT_SCHEMA,
                "version": FEATURES_EXPORT_VERSION,
                "capture": cap_public,
                "basis": basis_export,
                "hypotheses": copy.deepcopy((basis or {}).get("hypotheses") or {}),
                "labels": copy.deepcopy(LABELS),
                "formulas": copy.deepcopy(FORMULAS),
                "reproduction": {
                    "source": (cap or {}).get("source"),
                    "capture_policy": copy.deepcopy((cap or {}).get("policy")),
                    "capture_fingerprints": {
                        "policy": (cap or {}).get("policy_fingerprint"),
                        "sample_manifest": (cap or {}).get("sample_fingerprint"),
                        "activations": (cap or {}).get("activation_fingerprint"),
                        "capture": (cap or {}).get("fingerprint"),
                    },
                    "checkpoint_fingerprint": cap.get("checkpoint_fingerprint") if cap else None,
                    "basis_config": copy.deepcopy((basis or {}).get("config")),
                    "basis_seed": (basis or {}).get("config", {}).get("seed") if basis else None,
                    "model_binding": copy.deepcopy((cap or {}).get("binding")),
                    "note": "canonical deterministic export; same capture + config + seed reproduces the same basis fingerprint and weights",
                },
            }
            payload["export_digest"] = _sha256_json(payload)
            payload["export_id"] = "fexp-" + _fp_prefix(payload["export_digest"])
            return _clean(payload)

    def _state_locked(self, ws: Any) -> dict[str, Any]:
        model = None
        try:
            rt = getattr(ws, "runtime", None)
            if rt is not None and getattr(rt, "model_state", "unloaded") == "loaded" and getattr(rt, "model", None) is not None:
                m = rt.model
                d, ff = _model_dims(m)
                model = {
                    "loaded": True, "model_id": getattr(rt, "model_id", None),
                    "model_revision": int(getattr(rt, "model_revision", 0) or 0),
                    "model_version": int(getattr(m, "version", 0) or 0),
                    "layers": _model_layers(m), "hidden_size": int(d), "intermediate_size": int(ff),
                    "vocab_size": int(getattr(m, "V", 0) or 0),
                }
            else:
                model = {"loaded": False, "model_id": getattr(rt, "model_id", None) if rt is not None else None,
                         "model_revision": int(getattr(rt, "model_revision", 0) or 0) if rt is not None else 0}
        except Exception:
            model = {"loaded": False}
        binding = self.binding or (_binding(ws) if getattr(ws, "runtime", None) is not None else None)
        selected = None
        if self.basis is not None and self.selected_feature_id is not None:
            selected = _feature_detail(self.basis, int(self.selected_feature_id))
        basis_public = _public_basis(self.basis)
        if basis_public is not None and selected is not None:
            # reflect current hypothesis on selected detail
            pass
        return _clean({
            "ok": True,
            "schema": FEATURES_SCHEMA,
            "version": FEATURES_VERSION,
            "workspace_id": getattr(ws, "id", None),
            "model_revision": int(getattr(getattr(ws, "runtime", None), "model_revision", 0) or 0),
            "model_id": getattr(getattr(ws, "runtime", None), "model_id", None),
            "binding": copy.deepcopy(binding),
            "model": model,
            "capture": _public_capture(self.capture),
            "basis": basis_public,
            "selected_feature": selected,
            "intervention": copy.deepcopy(self.intervention),
            "events": copy.deepcopy(self.events[-MAX_EVENTS:]),
            "invalidated": copy.deepcopy(self.invalidated),
            "last_discarded": copy.deepcopy(self.last_discarded),
            "limits": _limits_payload(),
            "definitions": {
                "sites": [copy.deepcopy(DECLARED_SITE_SPECS[k]) for k in DECLARED_SITES],
                "label_rules": copy.deepcopy(LABEL_RULE_INFO),
                "model_label_rules": list(MODEL_LABEL_RULES),
                "splits": list(SPLITS),
            },
            "labels": copy.deepcopy(LABELS),
            "formulas": copy.deepcopy(FORMULAS),
            "computed_at": time.time(),
        })

    def state(self, ws: Any) -> dict[str, Any]:
        with self.lock:
            self.bind(ws)
            return self._state_locked(ws)


def get_manager(ws: Any) -> FeaturesManager:
    mgr = getattr(ws, "features_manager", None)
    if mgr is None or not isinstance(mgr, FeaturesManager):
        mgr = FeaturesManager(ws)
        ws.features_manager = mgr
    return mgr
