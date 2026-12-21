"""Ticket 15 · interactive attention score / mask / softmax workbench.

Authoritative attention math runs in Python over a fresh full forward capture of
the real model (reusing :func:`lab.norms.capture_forward` with isolated knobs,
extra interventions, key visibility overrides and selected-slot capture).  The
browser only renders backend-derived stages; it never computes model math.

Stages exposed for one query row / head and the selected cell:

    dot terms (Q·K per d_head dim) → scale (attn_scale / sqrt(d_head)) →
    optional bias (absent in this model) → temperature / score edits →
    user / intervention blocks at the scores hook → model masks
    (causal future, hidden/padding key visibility, self exception) →
    row maximum → shifted exponentials → denominator → softmax →
    post-hook pattern mass (forced patterns / explicit non-normalized edits).

Every candidate capture recomputes the full forward fresh; live session state,
weights, interventions and cache are never mutated.  V1 behaviour is unchanged
unless the new scores endpoints/workspaces are used.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import norms as Norm
from . import qkv as Qkv

SCORES_SCHEMA = "glassbox.v2.scores"
SCORES_VERSION = 1
SCORES_CAPTURE_OPS = set(Qkv.CAPTURE_OPS) | {"mask_setup", "mask_apply", "softmax", "pattern"}
SCORE_HOOK_TYPES = ("attn_temp", "score_temp", "score_edit", "attn_block")
PATTERN_HOOK_TYPES = ("attn_force", "pattern_edit")

# Comparison tolerances: candidate stages are derived in float64 from captured
# float32 Q/K and validated against the captured boundary tensors.
_TOL = 5e-4
_RTOL = 2e-4
_MASK_TOL = 1e-3

STAGE_ORDER = (
    "dot", "scaled", "biased", "temperature", "logits",
    "blocked", "masked", "shifted_exp", "softmax", "pattern",
)

STAGE_META = {
    "dot": {
        "label": "1 · Dot terms (Q·K)",
        "formula": "dot(key) = Σ_d Q[row, head, d] · K[key, kv_head, d]",
        "description": "Raw dot product between the selected query token's query vector and each key token's key vector, before any scale or mask.",
    },
    "scaled": {
        "label": "2 · Scale",
        "formula": "scaled = dot × attn_scale / √d_head",
        "description": "Divides by √d_head and multiplies by the model's attn_scale knob (the usual attention temperature built into the architecture).",
    },
    "biased": {
        "label": "3 · Optional bias",
        "formula": "biased = scaled + score_bias",
        "description": "Adds an attention score bias if the model computes one. This model carries no attention score bias term (0), so values equal the scaled stage.",
    },
    "temperature": {
        "label": "4 · Temperature",
        "formula": "temperature_logit = biased ÷ temperature",
        "description": "Applies live score-temperature interventions and isolated candidate temperature rules for this head/row before masking.",
    },
    "logits": {
        "label": "5 · Allowed logits",
        "formula": "logit = temperature_logit (after set/add score edits)",
        "description": "Isolated score/logit edits applied at the scores stage before masks. Only allowed (unmasked) cells can be edited.",
    },
    "blocked": {
        "label": "6 · Block rules (scores hook)",
        "formula": "blocked = logit or −inf when a block rule matches",
        "description": "User block rules and live attention block interventions act at the scores hook before model masks, setting blocked cells to −inf.",
    },
    "masked": {
        "label": "7 · Model masks",
        "formula": "masked = blocked.masked_fill(~allow, −inf)",
        "description": "Applies causal-future, hidden/padding visibility and the self exception exactly as the authoritative forward pass does. Masked cells are explicit −inf (not missing data).",
    },
    "shifted_exp": {
        "label": "8 · Row max → shifted exp",
        "formula": "shifted_i = exp(masked_i − row_max); masked entries → 0",
        "description": "Subtracts the row maximum over finite allowed keys for numerical stability, then exponentiates. A row with no allowed keys has shifted values 0.",
    },
    "softmax": {
        "label": "9 · Denominator → softmax",
        "formula": "softmax_i = shifted_i ÷ Σ_j shifted_j",
        "description": "Normalizes by the denominator. Zero-row policy: when every key is masked the denominator is 0 and softmax yields all zeros (nan_to_num), never uniform and never NaN.",
    },
    "pattern": {
        "label": "10 · Post-hook mass",
        "formula": "pattern = post-hook(softmax) (force / explicit pattern edits)",
        "description": "Final attention mass after pattern-hook interventions (forced one-hot patterns or explicit set/add/scale edits). This mass feeds z directly and is not renormalized; an explicit edit can make the row total differ from 1.",
    },
}


class ScoresError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status = int(status)
        self.details = copy.deepcopy(dict(details or {}))


def _err(code: str, message: str, *, status: int = 400, reason: str | None = None, **details: Any) -> ScoresError:
    d = dict(details)
    if reason is not None:
        d["reason"] = str(reason)
    return ScoresError(code, message, status=status, details=d)


def _canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _jnum(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return None
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f


def _float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, str):
        if v == "-inf":
            return float("-inf")
        if v == "inf":
            return float("inf")
        if v == "nan":
            return None
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return None
    return f


def _exact(v: Any) -> str | None:
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return repr(f)


def _close(a: float, b: float, *, atol: float = _TOL, rtol: float = _RTOL) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def _finite_float(raw: Any, field_name: str, *, default: float | None = None) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return float(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    try:
        val = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except Exception:
        raise _err("invalid_request", f"{field_name} must be a finite number", reason="invalid_number", field=field_name)
    if not math.isfinite(val):
        raise _err("invalid_request", f"{field_name} must be finite", reason="nonfinite_value", field=field_name)
    return val


def _int_value(raw: Any, field_name: str, *, default: int | None = None, min_v: int | None = None, max_v: int | None = None) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return int(default)
        raise _err("invalid_request", f"{field_name} is required", reason="missing_parameter", field=field_name)
    if isinstance(raw, bool):
        raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
    if isinstance(raw, float):
        if not raw.is_integer():
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(raw)
    elif isinstance(raw, int):
        val = int(raw)
    else:
        s = str(raw).strip()
        if not __import__("re").fullmatch(r"[+-]?\d+", s):
            raise _err("invalid_request", f"{field_name} must be an integer", reason="invalid_integer", field=field_name)
        val = int(s)
    if min_v is not None and val < min_v:
        raise _err(
            "invalid_request", f"{field_name} {val} is below minimum {min_v}",
            reason="out_of_range", field=field_name, min=min_v, value=val,
        )
    if max_v is not None and val > max_v:
        raise _err(
            "invalid_request", f"{field_name} {val} is above maximum {max_v}",
            reason="out_of_range", field=field_name, max=max_v, value=val,
        )
    return val


def _bool_value(raw: Any, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes", "on", "enabled", "show", "allow"):
            return True
        if s in ("false", "0", "no", "off", "disabled", "hide", "block"):
            return False
    raise _err("invalid_request", f"{field_name} must be a boolean", reason="invalid_boolean", field=field_name)


def _mask_target(r: int, c: int) -> str:
    return f"{int(r)}:{int(c)}"


# ------------------------------------------------------------------ state
@dataclass
class ScoresState:
    """Isolated virtual attention-score edits (never mutate live state)."""

    causal: bool | None = None
    visibility: dict[int, bool] = field(default_factory=dict)  # token uid -> key visible override
    temperatures: list[dict[str, Any]] = field(default_factory=list)
    score_edits: list[dict[str, Any]] = field(default_factory=list)
    block_rules: list[dict[str, Any]] = field(default_factory=list)
    force_rules: list[dict[str, Any]] = field(default_factory=list)
    pattern_edits: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "ScoresState":
        return ScoresState(
            causal=None if self.causal is None else bool(self.causal),
            visibility={int(k): bool(v) for k, v in self.visibility.items()},
            temperatures=[copy.deepcopy(dict(x)) for x in self.temperatures],
            score_edits=[copy.deepcopy(dict(x)) for x in self.score_edits],
            block_rules=[copy.deepcopy(dict(x)) for x in self.block_rules],
            force_rules=[copy.deepcopy(dict(x)) for x in self.force_rules],
            pattern_edits=[copy.deepcopy(dict(x)) for x in self.pattern_edits],
        )

    def is_empty(self) -> bool:
        return (
            self.causal is None
            and not self.visibility
            and not self.temperatures
            and not self.score_edits
            and not self.block_rules
            and not self.force_rules
            and not self.pattern_edits
        )

    def summary(self) -> dict[str, Any]:
        vis = {str(int(k)): bool(v) for k, v in sorted(self.visibility.items())}
        temps = [{k: v for k, v in sorted(dict(r).items())} for r in self.temperatures]
        edits = [{k: v for k, v in sorted(dict(r).items())} for r in self.score_edits]
        blocks = [{k: v for k, v in sorted(dict(r).items())} for r in self.block_rules]
        forces = [{k: v for k, v in sorted(dict(r).items())} for r in self.force_rules]
        pats = [{k: v for k, v in sorted(dict(r).items())} for r in self.pattern_edits]
        return {
            "causal": self.causal,
            "visibility": vis,
            "temperatures": temps,
            "score_edits": edits,
            "block_rules": blocks,
            "force_rules": forces,
            "pattern_edits": pats,
            "rule_count": (
                len(self.visibility)
                + len(self.temperatures)
                + len(self.score_edits)
                + len(self.block_rules)
                + len(self.force_rules)
                + len(self.pattern_edits)
                + (1 if self.causal is not None else 0)
            ),
            "override_count": (
                len(self.visibility)
                + len(self.temperatures)
                + len(self.score_edits)
                + len(self.block_rules)
                + len(self.force_rules)
                + len(self.pattern_edits)
                + (1 if self.causal is not None else 0)
            ),
        }


def _split_edit_selection(params: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    p = dict(params or {})
    edit_raw = p.get("edit")
    if isinstance(edit_raw, Mapping):
        edit = dict(edit_raw)
    else:
        edit = {k: v for k, v in p.items() if k not in ("inspect",)}
    inspect = dict(p.get("inspect") or {}) if isinstance(p.get("inspect"), Mapping) else {}
    if not inspect:
        zero_keys = (
            "slot", "layer", "slot_index", "head", "query_head", "token", "query", "row",
            "key", "key_index", "column", "col", "heat_rows", "heat_start", "heat_cols",
            "heat_col_start", "top_k",
        )
        inspect = {k: v for k, v in p.items() if k in zero_keys}
    return edit, inspect


def _iv_heads(iv: Mapping[str, Any], H: int) -> list[int]:
    h = iv.get("heads")
    if h is None or h == "all":
        return list(range(int(H)))
    if isinstance(h, (list, tuple, set)):
        return [int(x) for x in h]
    if isinstance(h, int):
        return [int(h)]
    if isinstance(h, str) and h.strip().lstrip("-").isdigit():
        return [int(h)]
    return []


def _iv_matches_head(iv: Mapping[str, Any], head: int, H: int) -> bool:
    return int(head) in _iv_heads(iv, H)


def _iv_matches_slot_layer(iv: Mapping[str, Any], slot: int, layer: int) -> bool:
    if "slot" in iv and iv.get("slot") is not None:
        try:
            if int(iv.get("slot")) != int(slot):
                return False
        except Exception:
            return False
    elif iv.get("slots") is not None:
        try:
            if int(slot) not in {int(s) for s in (iv.get("slots") or [])}:
                return False
        except Exception:
            return False
    L = iv.get("layer", "all")
    if L in (None, "all"):
        return True
    if isinstance(L, (list, tuple, set)):
        try:
            return int(layer) in {int(x) for x in L}
        except Exception:
            return False
    try:
        return int(L) == int(layer)
    except Exception:
        return False


def _iv_rows_mask(iv: Mapping[str, Any], uids: Sequence[int], T: int) -> torch.Tensor:
    if iv.get("uids") is not None:
        wanted = set()
        for u in iv.get("uids") or []:
            try:
                wanted.add(int(u))
            except Exception:
                continue
        return torch.tensor([0 <= i < len(uids) and int(uids[i]) in wanted for i in range(T)], dtype=torch.bool)
    p = iv.get("positions", "all")
    if p in (None, "all"):
        return torch.ones(T, dtype=torch.bool)
    if p == "last":
        out = torch.zeros(T, dtype=torch.bool)
        if T:
            out[T - 1] = True
        return out
    try:
        wanted = {int(x) for x in p}
    except Exception:
        return torch.zeros(T, dtype=torch.bool)
    return torch.tensor([i in wanted for i in range(T)], dtype=torch.bool)


def _iv_keys_set(iv: Mapping[str, Any], *, single_key: bool = False) -> set[int]:
    if single_key:
        if iv.get("key") is None:
            return set()
        try:
            return {int(iv.get("key"))}
        except Exception:
            return set()
    if iv.get("keys") is not None:
        try:
            return {int(x) for x in (iv.get("keys") or [])}
        except Exception:
            return set()
    if iv.get("key") is not None:
        try:
            return {int(iv.get("key"))}
        except Exception:
            return set()
    return set()


# ------------------------------------------------------------------ engine
class ScoresEngine:
    """Authoritative attention score / mask / softmax inspector + editor."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok

    # ------------------------------------------------------------- binding
    def slots(self) -> list[dict[str, Any]]:
        return Qkv._slot_table(self.m, dict(getattr(self.m, "knobs", {}) or {}))

    def bind(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        s, m = self.s, self.m
        try:
            seq = str(s.sequence_fingerprint())
        except Exception:
            seq = ""
        H, Hkv = int(m.H), int(m.Hkv)
        kind = "ordinary_multi_head" if Hkv == H else ("multi_query" if Hkv == 1 else "grouped_query")
        out = {
            "session_revision": int(getattr(s, "revision", 0)),
            "compute_revision": int(getattr(s, "compute_revision", 0)),
            "sequence": seq,
            "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
            "branch": getattr(s, "branch", None),
            "run_id": getattr(s, "run_id", None),
            "model_version": int(getattr(m, "version", 0)),
            "norm_kind": Norm._norm_kind(m),
            "heads": H,
            "kv_heads": Hkv,
            "d_head": int(getattr(m, "dh", 0) or 0),
            "head_mapping_kind": kind,
        }
        if extra:
            out.update(copy.deepcopy(dict(extra)))
        return out

    def _token_rows(self, state: ScoresState) -> tuple[list[dict[str, Any]], list[bool], list[str]]:
        s = self.s
        tokens: list[dict[str, Any]] = []
        vis: list[bool] = []
        vis_src: list[str] = []
        for i, t in enumerate(list(getattr(s, "ctx", []) or [])):
            uid = int(t.get("uid", -1))
            try:
                info = self.tok.info(int(t["id"])) if hasattr(self.tok, "info") else {}
            except Exception:
                info = {}
            if not isinstance(info, dict):
                info = {}
            hidden = bool(t.get("hidden"))
            if uid in state.visibility:
                visible = bool(state.visibility[uid])
                source = "workspace_visibility_override"
            else:
                visible = not hidden
                source = "token_hidden" if hidden else "default_visible"
            try:
                pos = float(s.eff_pos(i))
            except Exception:
                pos = float(i)
            tokens.append({
                "index": i,
                "uid": uid,
                "token_id": int(t.get("id", -1)),
                "text": info.get("text") if info.get("text") is not None else info.get("piece"),
                "piece": info.get("piece"),
                "hidden": hidden,
                "key_visible": bool(visible),
                "key_visible_source": source,
                "position": pos,
            })
            vis.append(bool(visible))
            vis_src.append(source)
        return tokens, vis, vis_src

    # ----------------------------------------------------------- candidate
    def _candidate_extra_ivs(
        self,
        state: ScoresState,
        tokens: Sequence[Mapping[str, Any]],
        slots: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        uid_to_idx = {int(t["uid"]): int(t["index"]) for t in tokens}
        T = len(tokens)
        extra: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        warnings: list[str] = []

        def resolve(rule: Mapping[str, Any], what: str) -> tuple[int, int] | None:
            slot = int(rule.get("slot", 0))
            if slot < 0 or slot >= len(slots):
                warnings.append(f"Candidate {what} rule for slot {slot} is inactive: slot is outside current layer order.")
                return None
            row_uid = int(rule.get("row_uid", -1))
            if row_uid not in uid_to_idx:
                warnings.append(f"Candidate {what} rule is inactive: row token uid {row_uid} is no longer in context.")
                return None
            return slot, int(slots[slot]["layer"])

        def resolve_pair(rule: Mapping[str, Any], what: str) -> tuple[int, int, int, int] | None:
            base = resolve(rule, what)
            if base is None:
                return None
            slot, layer = base
            key_uid = int(rule.get("key_uid", -1))
            if key_uid not in uid_to_idx:
                warnings.append(f"Candidate {what} rule is inactive: key token uid {key_uid} is no longer in context.")
                return None
            return slot, layer, int(uid_to_idx[int(rule["row_uid"])]), int(uid_to_idx[key_uid])

        for rule in state.temperatures:
            res = resolve(rule, "temperature")
            if res is None:
                continue
            slot, _layer = res
            row_idx = int(uid_to_idx[int(rule["row_uid"])])
            head = int(rule.get("head", 0))
            val = float(rule.get("value", 1.0))
            iv = {"type": "score_temp", "temp": val, "heads": [head], "positions": [row_idx], "slot": slot}
            extra.append(iv)
            meta.append({
                "kind": "temperature", "source": "workspace", "slot": slot, "head": head,
                "row_uid": int(rule["row_uid"]), "row_index": row_idx, "value": val,
                "stage": "scores hook (before masks)", "active": True,
                "label": f"temperature / {val:g} for token #{row_idx} head {head}",
            })
        for rule in state.score_edits:
            res = resolve_pair(rule, "logit")
            if res is None:
                continue
            slot, _layer, row_idx, key_idx = res
            head = int(rule.get("head", 0))
            iv = {
                "type": "score_edit", "mode": str(rule.get("mode", "set")), "value": float(rule.get("value", 0.0)),
                "keys": [key_idx], "positions": [row_idx], "heads": [head], "slot": slot,
            }
            extra.append(iv)
            meta.append({
                "kind": "logit", "source": "workspace", "slot": slot, "head": head,
                "row_uid": int(rule["row_uid"]), "key_uid": int(rule["key_uid"]),
                "row_index": row_idx, "key_index": key_idx,
                "mode": str(rule.get("mode", "set")), "value": float(rule.get("value", 0.0)),
                "stage": "scores hook (before masks, after temperature)", "active": True,
                "label": f"logit {rule.get('mode', 'set')} {float(rule.get('value', 0.0)):g} token #{row_idx}→key #{key_idx} head {head}",
            })
        for rule in state.block_rules:
            res = resolve_pair(rule, "block")
            if res is None:
                continue
            slot, _layer, row_idx, key_idx = res
            head = int(rule.get("head", 0))
            iv = {"type": "attn_block", "keys": [key_idx], "positions": [row_idx], "heads": [head], "slot": slot}
            extra.append(iv)
            meta.append({
                "kind": "block", "source": "workspace", "slot": slot, "head": head,
                "row_uid": int(rule["row_uid"]), "key_uid": int(rule["key_uid"]),
                "row_index": row_idx, "key_index": key_idx,
                "stage": "scores hook (sets logit −inf before model masks)", "active": True,
                "label": f"block token #{row_idx}→key #{key_idx} head {head} (user mask)",
            })
        for rule in state.force_rules:
            res = resolve_pair(rule, "force")
            if res is None:
                continue
            slot, _layer, row_idx, key_idx = res
            head = int(rule.get("head", 0))
            iv = {"type": "attn_force", "key": key_idx, "positions": [row_idx], "heads": [head], "slot": slot}
            extra.append(iv)
            back = key_idx <= row_idx
            meta.append({
                "kind": "force", "source": "workspace", "slot": slot, "head": head,
                "row_uid": int(rule["row_uid"]), "key_uid": int(rule["key_uid"]),
                "row_index": row_idx, "key_index": key_idx,
                "stage": "pattern hook (post-softmax one-hot)", "active": bool(back),
                "backward_attention": bool(back),
                "label": f"force pattern token #{row_idx}→key #{key_idx} head {head} (post-softmax one-hot)",
            })
            if not back:
                warnings.append(
                    f"Candidate force rule for token #{row_idx}→key #{key_idx} is ignored: attn_force only attends backwards (key index ≤ query row)."
                )
        for rule in state.pattern_edits:
            res = resolve_pair(rule, "pattern")
            if res is None:
                continue
            slot, _layer, row_idx, key_idx = res
            head = int(rule.get("head", 0))
            iv = {
                "type": "pattern_edit", "mode": str(rule.get("mode", "set")), "value": float(rule.get("value", 0.0)),
                "keys": [key_idx], "positions": [row_idx], "heads": [head], "slot": slot,
            }
            extra.append(iv)
            meta.append({
                "kind": "pattern", "source": "workspace", "slot": slot, "head": head,
                "row_uid": int(rule["row_uid"]), "key_uid": int(rule["key_uid"]),
                "row_index": row_idx, "key_index": key_idx,
                "mode": str(rule.get("mode", "set")), "value": float(rule.get("value", 0.0)),
                "stage": "pattern hook (post-softmax mass, not renormalized)", "active": True,
                "label": f"pattern {rule.get('mode', 'set')} {float(rule.get('value', 0.0)):g} token #{row_idx}→key #{key_idx} head {head} (explicit non-normalized post-hook edit)",
            })
        return extra, meta, warnings

    def _capture(
        self,
        state: ScoresState,
        *,
        slot: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        s, m = self.s, self.m
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting attention scores", reason="empty_context")
        tokens, key_vis, vis_src = self._token_rows(state)
        slots = self.slots()
        extra, rule_meta, warnings = self._candidate_extra_ivs(state, tokens, slots)
        knobs = dict(m.knobs)
        if state.causal is not None:
            if "causal" not in knobs and "causal" not in getattr(m, "default_knobs", {}):
                raise _err("unsupported_model_policy", "model does not expose a causal mask knob", reason="unsupported_model_policy", knob="causal")
            knobs["causal"] = bool(state.causal)
        try:
            cap = Norm.capture_forward(
                s, m,
                knobs_override=knobs,
                extra_ivs=extra,
                capture_ops=SCORES_CAPTURE_OPS,
                key_visible_override=key_vis,
                capture_slots={int(slot), -1},
            )
        except Norm.NormError as exc:
            raise ScoresError(exc.code, exc.message, status=exc.status, details=exc.details) from exc
        meta = {
            "knobs": dict(cap.get("knobs") or knobs),
            "key_visible": list(key_vis),
            "visibility_sources": list(vis_src),
            "extra_ivs": copy.deepcopy(extra),
            "rule_meta": copy.deepcopy(rule_meta),
            "warnings": list(warnings),
            "tokens": tokens,
            "live_ivs": [copy.deepcopy(dict(iv)) for iv in list(getattr(s, "interventions", []) or [])],
        }
        return cap, meta

    # ----------------------------------------------------------- selection
    def _parse_selection(self, params: Mapping[str, Any], T: int, slots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        p = dict(params or {})
        if T <= 0:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting attention scores", reason="empty_context")
        raw_slot = p.get("slot", p.get("slot_index"))
        if raw_slot is None or (isinstance(raw_slot, str) and not raw_slot.strip()):
            raw_layer = p.get("layer")
            if raw_layer is not None and str(raw_layer).strip() != "":
                layer_req = _int_value(raw_layer, "layer", min_v=0)
                match = next((i for i, sl in enumerate(slots) if int(sl["layer"]) == int(layer_req)), None)
                if match is None:
                    raise _err("invalid_request", f"layer {layer_req} is outside the current layer order", reason="layer_out_of_range", layer=layer_req)
                slot = int(match)
            else:
                slot = 0
        else:
            slot = _int_value(raw_slot, "slot", min_v=0)
        if slot >= len(slots):
            raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
        sl = slots[slot]
        H = int(self.m.H)
        head = _int_value(p.get("head", p.get("query_head")), "head", default=0, min_v=0, max_v=H - 1)
        token = _int_value(p.get("token", p.get("query", p.get("row"))), "token", default=T - 1, min_v=0, max_v=T - 1)
        key = _int_value(p.get("key", p.get("key_index", p.get("column", p.get("col")))), "key", default=0, min_v=0, max_v=T - 1)
        heat_rows = _int_value(p.get("heat_rows"), "heat_rows", default=min(T, 48), min_v=1, max_v=256)
        heat_start_raw = _int_value(p.get("heat_start"), "heat_start", default=0, min_v=0)
        heat_start = min(heat_start_raw, max(0, T - 1))
        row_count = min(heat_rows, T - heat_start)
        heat_cols = _int_value(p.get("heat_cols"), "heat_cols", default=min(T, 64), min_v=1, max_v=256)
        heat_col_start_raw = _int_value(p.get("heat_col_start"), "heat_col_start", default=0, min_v=0)
        heat_col_start = min(heat_col_start_raw, max(0, T - 1))
        col_count = min(heat_cols, T - heat_col_start)
        top_k = _int_value(p.get("top_k"), "top_k", default=8, min_v=1, max_v=64)
        rep = int(self.m.H) // int(self.m.Hkv)
        kv_head = head // rep
        return {
            "slot": slot,
            "layer": int(sl["layer"]),
            "occurrence": int(sl.get("occurrence", 0)),
            "head": head,
            "kv_head": kv_head,
            "group_query_heads": list(range(kv_head * rep, min(int(self.m.H), (kv_head + 1) * rep))),
            "token": token,
            "key": key,
            "heat_rows": heat_rows,
            "heat_start": heat_start,
            "row_count": row_count,
            "heat_cols": heat_cols,
            "heat_col_start": heat_col_start,
            "col_count": col_count,
            "top_k": top_k,
        }

    # ------------------------------------------------------------ helpers
    def _matrix2d(self, tensor: torch.Tensor, T: int, name: str) -> torch.Tensor:
        t = tensor.detach().to("cpu")
        if t.dim() == 3 and t.shape[0] == 1:
            t = t[0]
        elif t.dim() == 4 and t.shape[0] == 1 and t.shape[1] == 1:
            t = t[0, 0]
        elif t.dim() == 4 and t.shape[0] == 1:
            t = t[0]
        if t.dim() != 2 or int(t.shape[0]) != T or int(t.shape[1]) != T:
            raise _err(
                "failed", f"captured {name} has unexpected shape {list(t.shape)} for context length {T}",
                status=500, reason="capture_shape_mismatch", tensor=name, shape=list(t.shape),
            )
        return t

    def _head_matrix(self, cap: Mapping[str, Any], op: str, slot: int, head: int, T: int) -> torch.Tensor:
        raw = (cap.get("tensors") or {}).get((op, int(slot)))
        if raw is None:
            raise _err("failed", f"capture missing tensor {op!r} for slot {slot}", status=500, reason="capture_missing_tensors", operation=op, slot=slot)
        t = raw.detach().to("cpu").double()
        if t.dim() == 3 and int(t.shape[0]) == 1 and int(t.shape[1]) == int(self.m.H):
            t = t[0]
        elif t.dim() == 4 and int(t.shape[0]) == 1:
            t = t[0]
        if t.dim() != 3 or int(t.shape[0]) != int(self.m.H) or int(t.shape[1]) != T or int(t.shape[2]) != T:
            raise _err(
                "failed", f"captured {op} has unexpected shape {list(t.shape)} for head selection",
                status=500, reason="capture_shape_mismatch", tensor=op, shape=list(t.shape),
            )
        return t[int(head)]

    def _compare_matrix(self, derived: torch.Tensor, captured: torch.Tensor) -> dict[str, Any]:
        if tuple(derived.shape) != tuple(captured.shape):
            return {"match": False, "max_abs_error": None, "mask_mismatches": None, "finite_cells": 0, "note": "shape mismatch"}
        d = derived.detach().cpu().double()
        c = captured.detach().cpu().double()
        d_nan = torch.isnan(d)
        c_nan = torch.isnan(c)
        d_inf = torch.isinf(d)
        c_inf = torch.isinf(c)
        mask_mismatch = int(((d_inf != c_inf) | d_nan != c_nan).sum().item())
        # mismatched +/- infinity signs
        same_inf = d_inf & c_inf
        if same_inf.any():
            mask_mismatch += int(((d[same_inf] > 0) != (c[same_inf] > 0)).sum().item())
        finite = torch.isfinite(d) & torch.isfinite(c)
        finite_cells = int(finite.sum().item())
        if finite.any():
            diff = (d[finite] - c[finite]).abs()
            max_err = float(diff.max().item())
            ok = bool(torch.all(diff <= _TOL + _RTOL * torch.maximum(d.abs()[finite], c.abs()[finite])).item())
        else:
            max_err = 0.0
            ok = True
        return {
            "match": bool(ok and mask_mismatch == 0),
            "max_abs_error": max_err,
            "mask_mismatches": mask_mismatch,
            "finite_cells": finite_cells,
        }

    def _entropy(self, values: torch.Tensor) -> dict[str, Any]:
        v = values.detach().double()
        total = float(v.sum().item())
        positive = v > 0
        count = int(positive.sum().item())
        if total > 0:
            q = v / total
            nz = q > 0
            nats = float((-(q[nz] * torch.log(q[nz]))).sum().item())
            return {
                "defined": True,
                "total_mass": total,
                "normalized_by_total": bool(abs(total - 1.0) > 1e-9),
                "effective_keys": count,
                "nats": nats,
                "bits": nats / math.log(2.0),
            }
        return {
            "defined": False,
            "total_mass": 0.0,
            "normalized_by_total": False,
            "effective_keys": 0,
            "nats": 0.0,
            "bits": 0.0,
        }

    def _tokens_text(self, tokens: Sequence[Mapping[str, Any]], idx: int) -> Any:
        if 0 <= idx < len(tokens):
            t = tokens[idx]
            return t.get("text") if t.get("text") is not None else t.get("piece")
        return None

    def _event_desc(self, iv: Mapping[str, Any], source: str) -> dict[str, Any]:
        t = str(iv.get("type", ""))
        out: dict[str, Any] = {
            "type": t,
            "source": "live_session" if source == "live" else "workspace_rule",
            "enabled": bool(iv.get("enabled", True)),
            "id": iv.get("id"),
            "layer": iv.get("layer"),
            "slot": iv.get("slot"),
            "heads": iv.get("heads"),
            "positions": iv.get("positions"),
            "keys": iv.get("keys"),
            "key": iv.get("key"),
            "mode": iv.get("mode"),
            "temp": iv.get("temp"),
            "value": iv.get("value"),
        }
        return {k: v for k, v in out.items() if v is not None}

    # ---------------------------------------------------------------- inspect
    def inspect(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: ScoresState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        action: str = "inspect",
    ) -> dict[str, Any]:
        p = dict(params or {})
        st = state or ScoresState()
        ctx = list(getattr(self.s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before inspecting attention scores", reason="empty_context")
        slots = self.slots()
        sel = self._parse_selection(p, len(ctx), slots)
        cap, meta = self._capture(st, slot=int(sel["slot"]))
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        return self._inspect_body(
            cap, sel, st, meta, p,
            workspace_summary=workspace_summary, control=control,
            action=action, workspace_revision=ws_rev, include_heatmap=True,
        )

    def _inspect_body(
        self,
        cap: Mapping[str, Any],
        sel: Mapping[str, Any],
        state: ScoresState,
        meta: Mapping[str, Any],
        params: Mapping[str, Any],
        *,
        workspace_summary: Mapping[str, Any] | None,
        control: Mapping[str, Any] | None,
        action: str = "inspect",
        workspace_revision: int | None = None,
        include_heatmap: bool = True,
    ) -> dict[str, Any]:
        s, m = self.s, self.m
        p = dict(params or {})
        slot, layer, occ = int(sel["slot"]), int(sel["layer"]), int(sel["occurrence"])
        head, kv_head = int(sel["head"]), int(sel["kv_head"])
        row, key = int(sel["token"]), int(sel["key"])
        H, Hkv, dh = int(m.H), int(m.Hkv), int(m.dh)
        rep = H // Hkv
        T = len(list(getattr(s, "ctx", []) or []))
        tokens = meta["tokens"]
        key_vis = [bool(x) for x in meta["key_visible"]]
        vis_src = list(meta["visibility_sources"])
        knobs = dict(meta["knobs"])
        causal = bool(knobs.get("causal", True))
        warnings: list[str] = list(meta.get("warnings") or [])
        live_ivs = list(meta.get("live_ivs") or [])
        extra_ivs = list(meta.get("extra_ivs") or [])
        combined: list[tuple[dict[str, Any], str]] = [(dict(iv), "live") for iv in live_ivs if iv.get("enabled", True) and iv.get("type") != "logit_bias"]
        combined += [(dict(iv), "workspace") for iv in extra_ivs]

        # Captured tensors for the selected slot & head.
        raw_q = (cap.get("tensors") or {}).get(("q", slot))
        raw_k = (cap.get("tensors") or {}).get(("k", slot))
        if raw_q is None or raw_k is None:
            raise _err("failed", f"capture missing q/k tensors for slot {slot}", status=500, reason="capture_missing_tensors")
        q_all = raw_q.detach().to("cpu").double()
        k_all = raw_k.detach().to("cpu").double()
        if q_all.dim() == 4 and q_all.shape[0] == 1:
            q_all = q_all[0]
        if k_all.dim() == 4 and k_all.shape[0] == 1:
            k_all = k_all[0]
        if q_all.dim() != 3 or int(q_all.shape[0]) != T or int(q_all.shape[1]) != H or int(q_all.shape[2]) != dh:
            raise _err("failed", f"captured q has unexpected shape {list(q_all.shape)}", status=500, reason="capture_shape_mismatch", tensor="q", shape=list(q_all.shape))
        if k_all.dim() != 3 or int(k_all.shape[0]) != T or int(k_all.shape[1]) != Hkv or int(k_all.shape[2]) != dh:
            raise _err("failed", f"captured k has unexpected shape {list(k_all.shape)}", status=500, reason="capture_shape_mismatch", tensor="k", shape=list(k_all.shape))

        neg_raw = (cap.get("tensors") or {}).get(("mask_setup", -1))
        if neg_raw is None:
            neg_raw = (cap.get("tensors") or {}).get(("mask_setup", slot))
        cap_scores = self._head_matrix(cap, "scores", slot, head, T)
        cap_mask_apply = self._head_matrix(cap, "mask_apply", slot, head, T)
        cap_softmax = self._head_matrix(cap, "softmax", slot, head, T)
        cap_pattern = self._head_matrix(cap, "pattern", slot, head, T)
        if neg_raw is not None:
            neg = self._matrix2d(neg_raw, T, "mask_setup")
            cap_allow = ~(neg.to(torch.bool))
        else:
            cap_allow = None

        q_h = q_all[:, head, :]  # [T, dh]
        k_h = k_all[:, kv_head, :]  # [T, dh]
        raw_dot = q_h @ k_h.T  # [Tq, Tk]

        attn_scale = float(knobs.get("attn_scale", 1.0))
        denom_scale = math.sqrt(float(dh))
        score_scale = attn_scale / denom_scale
        scaled = raw_dot * score_scale

        cfg = dict(getattr(m, "cfg", {}) or {})
        attention_bias_cfg = bool(cfg.get("attention_bias", False))
        # Model.forward has no attention score bias term; report absence honestly.
        score_bias_present = False
        score_bias_value = 0.0
        biased = scaled + score_bias_value

        # Classify matching interventions (live session first, then candidate extra ivs).
        temp_events: list[tuple[dict[str, Any], str]] = []
        score_edit_events: list[tuple[dict[str, Any], str]] = []
        block_events: list[tuple[dict[str, Any], str]] = []
        pattern_events: list[tuple[dict[str, Any], str]] = []
        live_matching: list[dict[str, Any]] = []
        for iv, source in combined:
            t = str(iv.get("type", ""))
            if not _iv_matches_slot_layer(iv, slot, layer) or not _iv_matches_head(iv, head, H):
                continue
            if t in SCORE_HOOK_TYPES or t in PATTERN_HOOK_TYPES:
                live_matching.append(self._event_desc(iv, source))
            if t in ("attn_temp", "score_temp"):
                temp_events.append((iv, source))
            elif t == "score_edit":
                score_edit_events.append((iv, source))
            elif t == "attn_block":
                block_events.append((iv, source))
            elif t in ("attn_force", "pattern_edit"):
                pattern_events.append((iv, source))

        uids = [int(t["uid"]) for t in tokens]

        # Temperature stage: live attn_temp applies to all rows of matching heads (legacy semantics);
        # candidate score_temp honors positions rows.
        temp_factor = torch.ones(T, dtype=torch.float64)
        temp_effect_log: list[dict[str, Any]] = []
        for iv, source in temp_events:
            t = str(iv.get("type"))
            if t == "attn_temp":
                tv = max(float(iv.get("temp", 1.0)), 1e-4)
                rows_mask = torch.ones(T, dtype=torch.bool)
            else:
                tv = max(float(iv.get("temp", iv.get("value", 1.0))), 1e-12)
                rows_mask = _iv_rows_mask(iv, uids, T)
            if rows_mask.any():
                temp_factor[rows_mask] = temp_factor[rows_mask] / tv
            temp_effect_log.append({
                "type": t, "source": "live_session" if source == "live" else "workspace_rule",
                "temp": tv, "rows": [int(i) for i in rows_mask.nonzero().flatten().tolist()],
            })
        temperature_mat = biased * temp_factor[:, None]

        # Score edits stage.
        logits_mat = temperature_mat.clone()
        for iv, source in score_edit_events:
            rows_mask = _iv_rows_mask(iv, uids, T)
            kset = _iv_keys_set(iv)
            cols_mask = torch.tensor([j in kset for j in range(T)], dtype=torch.bool)
            if not rows_mask.any() or not cols_mask.any():
                continue
            mask2 = rows_mask[:, None] & cols_mask[None, :]
            mode = str(iv.get("mode", "set")).strip().lower()
            val = float(iv.get("value", 0.0))
            if mode == "set":
                logits_mat[mask2] = val
            elif mode in ("add", "delta"):
                logits_mat[mask2] += val
            elif mode == "scale":
                logits_mat[mask2] *= val

        # Blocks stage (scores hook).
        block_mask = torch.zeros((T, T), dtype=torch.bool)
        block_src = torch.zeros((T, T), dtype=torch.int8)
        for iv, source in block_events:
            rows_mask = _iv_rows_mask(iv, uids, T)
            kset = _iv_keys_set(iv)
            cols_mask = torch.tensor([j in kset for j in range(T)], dtype=torch.bool)
            if not rows_mask.any() or not cols_mask.any():
                continue
            mask2 = rows_mask[:, None] & cols_mask[None, :]
            block_mask |= mask2
            block_src |= torch.where(mask2, torch.tensor(1 if source == "live" else 2, dtype=torch.int8), torch.zeros((), dtype=torch.int8))
        blocked_mat = logits_mat.masked_fill(block_mask, float("-inf"))

        # Model masks: causal future, hidden/padding key visibility, self exception.
        rows_idx = torch.arange(T, dtype=torch.long)[:, None]
        cols_idx = torch.arange(T, dtype=torch.long)[None, :]
        key_vis_t = torch.tensor(key_vis, dtype=torch.bool)
        causal_block = (cols_idx > rows_idx) & bool(causal)
        hidden_block = (~key_vis_t[None, :]) & (cols_idx != rows_idx)
        self_exc_mat = (~key_vis_t[None, :]) & (cols_idx == rows_idx)
        allow = ~(causal_block | hidden_block)

        masked_mat = blocked_mat.masked_fill(~allow, float("-inf"))
        finite_row = torch.isfinite(masked_mat)
        any_finite = finite_row.any(dim=1)
        row_max_t = torch.where(any_finite, masked_mat.masked_fill(~finite_row, float("-inf")).max(dim=1).values, torch.zeros(T, dtype=torch.float64))
        safe_max = torch.where(any_finite, row_max_t, torch.zeros_like(row_max_t))
        allowed_finite = allow & (~block_mask)
        shifted = torch.where(allowed_finite, torch.exp(masked_mat - safe_max[:, None]), torch.zeros_like(masked_mat))
        denominator = shifted.sum(dim=1)
        softmax_mat = torch.where(denominator[:, None] > 0, shifted / denominator[:, None], torch.zeros_like(shifted))

        # Pattern hook stage.
        pattern_mat = softmax_mat.clone()
        pattern_ops: list[dict[str, Any]] = []
        for iv, source in pattern_events:
            t = str(iv.get("type"))
            rows_mask = _iv_rows_mask(iv, uids, T)
            if t == "attn_force":
                target = int(iv.get("key", 0))
                applied_rows: list[int] = []
                if 0 <= target < T:
                    for r in rows_mask.nonzero().flatten().tolist():
                        if target <= int(r):
                            pattern_mat[int(r), :] = 0.0
                            pattern_mat[int(r), target] = 1.0
                            applied_rows.append(int(r))
                pattern_ops.append({
                    "type": "attn_force", "source": "live_session" if source == "live" else "workspace_rule",
                    "key": target, "rows_requested": [int(i) for i in rows_mask.nonzero().flatten().tolist()],
                    "rows_applied": applied_rows, "backward_only_policy": True,
                })
            elif t == "pattern_edit":
                kset = _iv_keys_set(iv)
                cols_mask = torch.tensor([j in kset for j in range(T)], dtype=torch.bool)
                mask2 = rows_mask[:, None] & cols_mask[None, :]
                mode = str(iv.get("mode", "set")).strip().lower()
                val = float(iv.get("value", 0.0))
                if mask2.any():
                    if mode == "set":
                        pattern_mat[mask2] = val
                    elif mode in ("add", "delta"):
                        pattern_mat[mask2] += val
                    elif mode == "scale":
                        pattern_mat[mask2] *= val
                pattern_ops.append({
                    "type": "pattern_edit", "source": "live_session" if source == "live" else "workspace_rule",
                    "mode": mode, "value": val, "keys": sorted(kset),
                    "rows": [int(i) for i in rows_mask.nonzero().flatten().tolist()],
                    "non_normalized_intervention": True,
                })

        # Validation against captured boundaries.
        val_checks = {
            "scores_hook": self._compare_matrix(blocked_mat, cap_scores),
            "model_mask": self._compare_matrix(masked_mat, cap_mask_apply),
            "softmax": self._compare_matrix(softmax_mat, cap_softmax),
            "pattern_hook": self._compare_matrix(pattern_mat, cap_pattern),
        }
        if cap_allow is not None:
            allow_mismatch = int((allow != cap_allow).sum().item())
            val_checks["mask_setup"] = {"match": allow_mismatch == 0, "mask_mismatches": allow_mismatch}
        else:
            val_checks["mask_setup"] = {"match": False, "mask_mismatches": None, "note": "mask_setup tensor unavailable"}
        validation_matches = all(bool(v.get("match")) for v in val_checks.values())
        if not validation_matches:
            warnings.append(
                "Derived stages did not all match the captured boundary tensors; inspect validation details before trusting edited predictions."
            )

        # Mask reasons helper (exact codes).
        def mask_reasons(r: int, c: int) -> tuple[list[dict[str, Any]], bool, bool]:
            reasons: list[dict[str, Any]] = []
            if bool(causal) and c > r:
                reasons.append({
                    "code": "causal_future", "stage": "mask_apply", "blocking": True,
                    "source": "model_policy", "label": "future key masked by the causal mask",
                })
            if not key_vis[c] and c != r:
                reasons.append({
                    "code": "key_hidden", "stage": "mask_apply", "blocking": True,
                    "source": vis_src[c],
                    "label": "hidden/padding key excluded because key visibility is false",
                })
            if bool(self_exc_mat[r, c].item()):
                reasons.append({
                    "code": "self_exception", "stage": "mask_apply", "blocking": False,
                    "source": "model_policy",
                    "label": "self exception: a token always stays visible to itself even when its key visibility is false",
                })
            bsrc = int(block_src[r, c].item())
            if bsrc:
                src_live = bool(bsrc & 1)
                src_ws = bool(bsrc & 2)
                if src_ws:
                    reasons.append({
                        "code": "user_block", "stage": "scores_hook", "blocking": True,
                        "source": "workspace_block_rule" if not src_live else "workspace_block_rule+live_attn_block",
                        "label": "blocked by isolated user block rule (sets logit to −inf before masks)",
                    })
                else:
                    reasons.append({
                        "code": "intervention_block", "stage": "scores_hook", "blocking": True,
                        "source": "live_attn_block",
                        "label": "blocked by a live attention block intervention at the scores hook",
                    })
            allowed = bool(allow[r, c].item()) and not bool(block_mask[r, c].item())
            blocked = not allowed
            return reasons, allowed, blocked

        def enc(v: Any) -> Any:
            return _jnum(v)

        def stage_from_row(
            stage_id: str,
            values_row: torch.Tensor,
            *,
            masked_flags: list[bool],
            encode: bool = False,
        ) -> dict[str, Any]:
            vals = values_row.detach().to("cpu").tolist()
            out_vals = [(enc(x) if encode else _jnum(x)) for x in vals]
            return {
                "id": stage_id,
                "label": STAGE_META[stage_id]["label"],
                "formula": STAGE_META[stage_id]["formula"],
                "description": STAGE_META[stage_id]["description"],
                "values": out_vals,
                "masked": [bool(x) for x in masked_flags],
                "missing": [False] * len(out_vals),
            }

        final_masked_row = (~allow[row, :] | block_mask[row, :]).tolist()
        block_mask_row = block_mask[row, :].tolist()
        stage_list = [
            stage_from_row("dot", raw_dot[row, :], masked_flags=[False] * T),
            stage_from_row("scaled", scaled[row, :], masked_flags=[False] * T),
            stage_from_row("biased", biased[row, :], masked_flags=[False] * T),
            stage_from_row("temperature", temperature_mat[row, :], masked_flags=[False] * T),
            stage_from_row("logits", logits_mat[row, :], masked_flags=[False] * T),
            stage_from_row("blocked", blocked_mat[row, :], masked_flags=block_mask_row, encode=True),
            stage_from_row("masked", masked_mat[row, :], masked_flags=final_masked_row, encode=True),
            stage_from_row("shifted_exp", shifted[row, :], masked_flags=final_masked_row),
            stage_from_row("softmax", softmax_mat[row, :], masked_flags=final_masked_row),
            stage_from_row("pattern", pattern_mat[row, :], masked_flags=final_masked_row),
        ]

        # Selected row cells with per-key reasons & values.
        cells: list[dict[str, Any]] = []
        for j in range(T):
            reasons_j, allowed_j, blocked_j = mask_reasons(row, j)
            cells.append({
                "key": j,
                "token": tokens[j],
                "token_text": tokens[j].get("text"),
                "dot": enc(raw_dot[row, j].item()),
                "scaled": enc(scaled[row, j].item()),
                "biased": enc(biased[row, j].item()),
                "temperature": enc(temperature_mat[row, j].item()),
                "logit": enc(logits_mat[row, j].item()),
                "blocked": bool(blocked_j),
                "blocked_value": enc(blocked_mat[row, j].item()),
                "masked": bool(blocked_j),
                "masked_value": enc(masked_mat[row, j].item()),
                "allowed": bool(allowed_j),
                "row_max": enc(row_max_t[row].item()) if bool(any_finite[row].item()) else None,
                "shifted_exp": enc(shifted[row, j].item()),
                "softmax": enc(softmax_mat[row, j].item()),
                "post_hook_mass": enc(pattern_mat[row, j].item()),
                "status": "ok" if allowed_j else "masked",
                "mask_reasons": reasons_j,
                "self_exception": (row == j and bool(self_exc_mat[row, j].item())),
                "missing": False,
            })

        # Row-level values.
        row_max_val = enc(row_max_t[row].item()) if bool(any_finite[row].item()) else None
        if bool(any_finite[row].item()):
            max_candidates = torch.where(allowed_finite[row], masked_mat[row, :], torch.tensor(float("-inf"), dtype=torch.float64))
            row_max_key = int(torch.argmax(max_candidates).item())
        else:
            row_max_key = None
        denom_val = float(denominator[row].item())
        zero_row = not bool(any_finite[row].item())
        softmax_total = float(softmax_mat[row, :].sum().item())
        post_total = float(pattern_mat[row, :].sum().item())
        mass_normalized = bool(abs(post_total - 1.0) <= 1e-6)
        entropy_softmax = self._entropy(softmax_mat[row, :])
        entropy_pattern = self._entropy(pattern_mat[row, :])

        # Competing keys ranking (post-hook mass then softmax then key index).
        pattern_row_list = pattern_mat[row, :].detach().cpu().tolist()
        softmax_row_list = softmax_mat[row, :].detach().cpu().tolist()
        allowed_final_row = allow[row, :] & (~block_mask[row, :])
        order = sorted(range(T), key=lambda j: (-float(pattern_row_list[j]), -float(softmax_row_list[j]), j))
        rank_of = {j: i + 1 for i, j in enumerate(order)}
        top_k = int(sel.get("top_k", 8))
        chosen = list(order[:top_k])
        if key not in chosen:
            chosen.append(key)
        competing = []
        for j in chosen:
            mass = float(pattern_row_list[j])
            sm = float(softmax_row_list[j])
            competing.append({
                "key": j,
                "token_text": self._tokens_text(tokens, j),
                "rank": int(rank_of[j]),
                "post_hook_mass": enc(mass),
                "softmax": enc(sm),
                "share_of_total": enc(mass / post_total) if post_total > 0 else 0.0,
                "masked": not bool(allowed_final_row[j].item()),
                "logit": enc(logits_mat[row, j].item()),
            })

        # Selected column view.
        col_vals = pattern_mat[:, key]
        col_total = float(col_vals.sum().item())
        col_top_rows = sorted(range(T), key=lambda r: (-float(col_vals[r].item()), r))[:top_k]
        column = {
            "key": key,
            "token": tokens[key],
            "head": head,
            "kv_head": kv_head,
            "values": [enc(x) for x in col_vals.detach().cpu().tolist()],
            "total_mass": enc(col_total),
            "max": enc(float(col_vals.max().item())) if T else 0.0,
            "mean": enc(col_total / T) if T else 0.0,
            "masked_rows": int((~allow[:, key] | block_mask[:, key]).sum().item()),
            "top_queries": [
                {
                    "token": r,
                    "token_text": self._tokens_text(tokens, r),
                    "mass": enc(float(col_vals[r].item())),
                    "share": enc(float(col_vals[r].item()) / col_total) if col_total > 0 else 0.0,
                }
                for r in col_top_rows
            ],
        }

        # Selected cell dot terms & mask reasons.
        cell_reasons, cell_allowed, cell_blocked = mask_reasons(row, key)
        q_vec = q_h[row, :].detach().cpu().tolist()
        k_vec = k_h[key, :].detach().cpu().tolist()
        products = [float(q_vec[d]) * float(k_vec[d]) for d in range(dh)]
        dot_sum = float(sum(products))
        dot_terms = {
            "dims": list(range(dh)),
            "q": [enc(x) for x in q_vec],
            "k": [enc(x) for x in k_vec],
            "products": [enc(x) for x in products],
            "sum": enc(dot_sum),
            "sum_matches_captured_dot": bool(_close(dot_sum, float(raw_dot[row, key].item()), atol=1e-3, rtol=1e-4)),
            "scale": enc(score_scale),
            "attn_scale": enc(attn_scale),
            "sqrt_d_head": enc(denom_scale),
            "scaled": enc(float(dot_sum) * score_scale),
            "bias_present": False,
            "bias": 0.0,
            "formula": "dot = Σ_d q[d]·k[d]; scaled = dot × attn_scale / √d_head; score bias absent (0)",
        }
        cell_status = "ok" if cell_allowed else "masked"
        cell = {
            "row": row,
            "key": key,
            "token_text": self._tokens_text(tokens, row),
            "key_text": self._tokens_text(tokens, key),
            "status": cell_status,
            "missing": False,
            "values": {
                "dot": enc(raw_dot[row, key].item()),
                "scaled": enc(scaled[row, key].item()),
                "biased": enc(biased[row, key].item()),
                "temperature": enc(temperature_mat[row, key].item()),
                "temperature_factor": enc(float(temp_factor[row].item())),
                "effective_temperature": enc(1.0 / float(temp_factor[row].item())) if float(temp_factor[row].item()) != 0 else None,
                "logit": enc(logits_mat[row, key].item()),
                "blocked": bool(cell_blocked),
                "blocked_value": enc(blocked_mat[row, key].item()),
                "masked": bool(cell_blocked),
                "masked_value": enc(masked_mat[row, key].item()),
                "row_max": row_max_val,
                "shifted_exp": enc(shifted[row, key].item()),
                "denominator": enc(denom_val),
                "softmax": enc(softmax_mat[row, key].item()),
                "post_hook_mass": enc(pattern_mat[row, key].item()),
            },
            "mask": {
                "allowed": bool(cell_allowed),
                "masked": bool(cell_blocked),
                "blocking_reasons": [r["code"] for r in cell_reasons if r.get("blocking")],
                "reasons": cell_reasons,
                "self_exception": bool(self_exc_mat[row, key].item()),
                "model_allow": bool(allow[row, key].item()),
                "blocked_at_scores_hook": bool(block_mask[row, key].item()),
                "captured_neg_mask": bool((~cap_allow[row, key]).item()) if cap_allow is not None else None,
                "missing": False,
            },
            "dot_terms": dot_terms,
        }

        # Zero-row policy and non-normalized intervention notes.
        zero_rows_total = int((denominator <= 0).sum().item())
        selected_self_exc = bool(self_exc_mat[row, :].any().item())
        zero_row_policy = {
            "policy": "torch.nan_to_num(torch.softmax(masked_scores, -1), nan=0.0)",
            "zero_denominator_rows": zero_rows_total,
            "selected_row_zero": bool(zero_row),
            "selected_row_softmax_total": enc(softmax_total),
            "selected_row_post_hook_total": enc(post_total),
            "forced_on_zero_row": bool(zero_row and abs(post_total) > 0),
            "explanation": (
                "If every key in a row is masked, all masked scores are −inf: max over no finite key has no row maximum, "
                "the denominator is 0, and softmax is NaN which nan_to_num replaces with 0.0. The row therefore carries "
                "zero probability mass (not a uniform distribution). A post-softmax force/pattern edit can still set mass."
            ),
        }

        # Interventions / model policy metadata.
        q_bias_present = f"model.layers.{layer}.self_attn.q_proj.bias" in getattr(m, "W", {})
        k_bias_present = f"model.layers.{layer}.self_attn.k_proj.bias" in getattr(m, "W", {})
        model_policy = {
            "causal": bool(causal),
            "live_causal": bool(getattr(m, "knobs", {}).get("causal", True)),
            "causal_overridden": state.causal is not None,
            "attention_bias_config": attention_bias_cfg,
            "score_bias": {
                "present": False,
                "value": 0.0,
                "config_declares_attention_bias": attention_bias_cfg,
                "note": (
                    "Model.forward adds no attention score bias term; optional bias is exposed as absent (0)."
                    + (" Config declares attention_bias=true, which Model.forward ignores." if attention_bias_cfg else "")
                ),
            },
            "projection_bias_present": {"q_proj": q_bias_present, "k_proj": k_bias_present},
            "attn_scale": enc(attn_scale),
            "scale_denominator_sqrt_d_head": enc(denom_scale),
            "head_mapping": {
                "kind": "ordinary_multi_head" if Hkv == H else ("multi_query" if Hkv == 1 else "grouped_query"),
                "query_head": head,
                "kv_head": kv_head,
                "group_size": rep,
                "group_query_heads": list(sel["group_query_heads"]),
                "note": "query keys/values share the KV head computed for the grouped-query layout",
            },
            "supported": True,
        }
        if attention_bias_cfg:
            warnings.append("Config declares attention_bias=true, but Model.forward implements no score bias; the bias stage is reported as absent (0).")

        pattern_hook_active = [op for op in pattern_ops if op.get("rows_applied") or op.get("type") == "pattern_edit"]
        forced_on_row = None
        for op in pattern_ops:
            if op.get("type") == "attn_force" and row in (op.get("rows_applied") or []):
                forced_on_row = copy.deepcopy(op)
        interventions = {
            "live_matching": live_matching,
            "workspace_rules": copy.deepcopy(meta.get("rule_meta") or []),
            "workspace_rule_count": len(meta.get("rule_meta") or []),
            "temperature_effects": temp_effect_log,
            "pattern_operations": pattern_ops,
            "pattern_hook_active": pattern_hook_active,
            "forced_row": forced_on_row,
            "labels": {
                "live": "live session interventions matching this slot/head, applied before isolated workspace rules",
                "workspace": "isolated candidate rules passed as extra interventions to the authoritative forward pass; live parent untouched",
            },
        }

        # Warnings for selected state.
        if zero_row:
            if abs(post_total) > 0:
                warnings.append(
                    f"Selected row has no allowed keys (denominator 0 → softmax 0) but a post-hook pattern intervention gives it mass {post_total:.6g}; this mass is explicit and not produced by softmax."
                )
            else:
                warnings.append(
                    "Selected row has no allowed keys: zero-row policy gives probability total 0 (nan_to_num softmax), not uniform and not NaN."
                )
        if not mass_normalized:
            warnings.append(
                f"Explicit non-normalized post-hook intervention: pattern row total mass is {post_total:.6g} (expected 1). The model feeds this mass directly to z without renormalization."
            )

        # Heatmap window for the selected head across stages.
        heatmap = None
        if include_heatmap:
            rstart, rcount = int(sel["heat_start"]), int(sel["row_count"])
            cstart, ccount = int(sel["heat_col_start"]), int(sel["col_count"])
            stage_mats = {
                "dot": raw_dot, "scaled": scaled, "biased": biased, "temperature": temperature_mat,
                "logits": logits_mat, "blocked": blocked_mat, "masked": masked_mat,
                "shifted_exp": shifted, "softmax": softmax_mat, "pattern": pattern_mat,
            }
            heat_stages: dict[str, list[list[Any]]] = {}
            for sid, mat in stage_mats.items():
                sub = mat[rstart:rstart + rcount, cstart:cstart + ccount].detach().cpu().tolist()
                heat_stages[sid] = [[_jnum(x) for x in row_vals] for row_vals in sub]
            masked_grid: list[list[bool]] = []
            codes_grid: list[list[str | None]] = []
            for r in range(rstart, rstart + rcount):
                mrow: list[bool] = []
                crow: list[str | None] = []
                for c in range(cstart, cstart + ccount):
                    rs, allowed_c, _ = mask_reasons(r, c)
                    mrow.append(not allowed_c)
                    blocking = [x["code"] for x in rs if x.get("blocking")]
                    if blocking:
                        crow.append("+".join(blocking))
                    elif any(x["code"] == "self_exception" for x in rs):
                        crow.append("self_exception")
                    else:
                        crow.append("ok")
                masked_grid.append(mrow)
                codes_grid.append(crow)
            heatmap = {
                "head": head,
                "kv_head": kv_head,
                "rows": T,
                "cols": T,
                "row_start": rstart,
                "row_count": rcount,
                "col_start": cstart,
                "col_count": ccount,
                "row_indices": list(range(rstart, rstart + rcount)),
                "col_indices": list(range(cstart, cstart + ccount)),
                "stages": heat_stages,
                "masked": masked_grid,
                "mask_codes": codes_grid,
                "selected_row_in_window": bool(rstart <= row < rstart + rcount),
                "selected_col_in_window": bool(cstart <= key < cstart + ccount),
                "labels": {
                    "grid": "derived from captured Q/K and Python stage arithmetic for the selected head; validated against captured boundary tensors",
                    "masked": "masked=true marks −inf (model mask or block rule) at the masked stage; numeric 0 in shifted/softmax is exp(−inf) under the zero-row policy",
                    "missing": "null cells (if any) mean missing data, which is distinct from explicit masked −inf strings",
                },
            }

        # Delta / renormalization check for heatmap matrices missing values.
        if not validation_matches:
            warnings.append("Capture validation mismatch: see validation.stages for per-boundary max errors.")

        bind = self.bind({
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else int((workspace_summary or {}).get("revision", 0)),
            "candidate_digest": _canonical({
                "knobs": {k: knobs.get(k) for k in ("attn_scale", "causal", "rms_eps", "rope_scale", "rope_theta", "use_rope")},
                "state": state.summary(),
                "key_visible": key_vis,
            }),
        })

        selection_out = {
            "slot": slot,
            "layer": layer,
            "occurrence": occ,
            "head": head,
            "kv_head": kv_head,
            "group_query_heads": list(sel["group_query_heads"]),
            "token": row,
            "key": key,
            "token_meta": copy.deepcopy(tokens[row]),
            "key_meta": copy.deepcopy(tokens[key]),
            "token_text": self._tokens_text(tokens, row),
            "key_text": self._tokens_text(tokens, key),
            "source": "isolated_candidate_full_recompute",
            "selection_policy": "full fresh forward capture; never reads or mixes live cache values",
        }

        out: dict[str, Any] = {
            "schema": SCORES_SCHEMA,
            "version": SCORES_VERSION,
            "ok": True,
            "action": action,
            "bind": bind,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": int(workspace_revision) if workspace_revision is not None else (int(workspace_summary.get("revision", 0)) if workspace_summary else None),
            "selection": selection_out,
            "architecture": {
                "n_heads": H,
                "n_kv_heads": Hkv,
                "d_head": dh,
                "hidden_size": int(m.d),
                "context_length": T,
                "slot_count": len(self.slots()),
                "layer_order": [int(sl["layer"]) for sl in (cap.get("slots") or [])],
                "mapping_kind": model_policy["head_mapping"]["kind"],
            },
            "tokens": tokens,
            "stage_order": list(STAGE_ORDER),
            "stages": stage_list,
            "row": {
                "token_index": row,
                "token_meta": copy.deepcopy(tokens[row]),
                "head": head,
                "kv_head": kv_head,
                "temperature_effective": enc(1.0 / float(temp_factor[row].item())) if float(temp_factor[row].item()) != 0 else None,
                "temperature_factor": enc(float(temp_factor[row].item())),
                "row_max": row_max_val,
                "row_max_key": row_max_key,
                "denominator": enc(denom_val),
                "zero_row": bool(zero_row),
                "softmax_total": enc(softmax_total),
                "post_hook_total_mass": enc(post_total),
                "mass_is_normalized": bool(mass_normalized),
                "entropy": {
                    "softmax": entropy_softmax,
                    "post_hook": entropy_pattern,
                    "bits": enc(entropy_pattern["bits"]),
                    "nats": enc(entropy_pattern["nats"]),
                    "pre_hook_bits": enc(entropy_softmax["bits"]),
                    "post_hook_bits": enc(entropy_pattern["bits"]),
                    "post_hook_total_mass": enc(post_total),
                    "post_hook_normalized_for_entropy": bool(entropy_pattern["normalized_by_total"]),
                    "effective_keys": int(entropy_pattern["effective_keys"]),
                    "defined": bool(entropy_pattern["defined"]),
                },
                "cells": cells,
                "competing_keys": competing,
                "forced_by": copy.deepcopy(forced_on_row),
            },
            "cell": cell,
            "column": column,
            "mask_rows": {
                "selected_row": [
                    {
                        "key": j,
                        "allowed": bool(allow[row, j].item()) and not bool(block_mask[row, j].item()),
                        "blocking_reasons": [x["code"] for x in mask_reasons(row, j)[0] if x.get("blocking")],
                        "self_exception": bool(self_exc_mat[row, j].item()),
                    }
                    for j in range(T)
                ]
            },
            "zero_row_policy": zero_row_policy,
            "interventions": interventions,
            "model_policy": model_policy,
            "validation": {
                "matches": bool(validation_matches),
                "stages": val_checks,
                "tolerance": {"atol": _TOL, "rtol": _RTOL},
                "labels": {
                    "authoritative": "captured boundary tensors come from the real isolated forward pass; derived stages are validated against them in Python",
                    "semantics": "scores_hook compares post-score-intervention logits, model_mask compares mask_apply, softmax compares the nan_to_num softmax op, pattern_hook compares the post-hook pattern, mask_setup compares the model neg_mask",
                },
            },
            "heatmap": heatmap,
            "labels": {
                "authoritative": "dot terms, scales, masks, row max, shifted exponentials, denominator, softmax, entropy, staged matrices and candidate expectations all run in Python inside the authoritative isolated forward capture",
                "derived": "stage arithmetic is derived in Python float64 from captured Q/K and validated against captured boundary tensors; mapped entries are labelled explicitly",
                "masked_vs_missing": "masked cells carry explicit value '-inf' and status masked with exact reason codes; missing data carries value null/status missing and is never conflated with −inf",
                "revision_binding": "response binds session/compute/model/cache revisions, sequence digest, control revision/cursor and workspace revision; refresh after any state change",
                "cache": "candidate captures always recompute the full forward fresh; live cache values are never mixed into candidate stage math",
            },
            "warnings": warnings,
        }
        return out

    # ------------------------------------------------------------- editing
    def _resolve_slot(self, edit_in: Mapping[str, Any], slots: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
        raw_slot = edit_in.get("slot")
        if raw_slot is None or (isinstance(raw_slot, str) and not raw_slot.strip()):
            raw_layer = edit_in.get("layer")
            if raw_layer is not None and str(raw_layer).strip() != "":
                layer_req = _int_value(raw_layer, "layer", min_v=0)
                match = next((i for i, sl in enumerate(slots) if int(sl["layer"]) == int(layer_req)), None)
                if match is None:
                    raise _err("invalid_request", f"layer {layer_req} is outside the current layer order", reason="layer_out_of_range", layer=layer_req)
                slot = int(match)
            else:
                slot = 0
        else:
            slot = _int_value(raw_slot, "slot", min_v=0)
        if slot >= len(slots):
            raise _err("invalid_request", f"slot {slot} is outside [0, {len(slots)})", reason="slot_out_of_range", slot=slot, slots=len(slots))
        return slot, int(slots[slot]["layer"])

    def _param(self, edit_in: Mapping[str, Any], names: Sequence[str]) -> Any:
        for n in names:
            if n in edit_in and edit_in.get(n) is not None and not (isinstance(edit_in.get(n), str) and not edit_in.get(n).strip()):
                return edit_in.get(n)
        return None

    def _remove_rule(self, rules: list[dict[str, Any]], pred) -> dict[str, Any] | None:
        for i, r in enumerate(rules):
            if pred(r):
                removed = rules.pop(i)
                return removed
        return None

    def _cell_mask_reasons_before(
        self,
        state: ScoresState,
        slot: int,
        layer: int,
        head: int,
        row: int,
        key: int,
        tokens: Sequence[Mapping[str, Any]],
        key_vis: Sequence[bool],
        vis_src: Sequence[str],
    ) -> list[dict[str, Any]]:
        knobs = dict(self.m.knobs)
        if state.causal is not None:
            knobs["causal"] = bool(state.causal)
        causal = bool(knobs.get("causal", True))
        H = int(self.m.H)
        uids = [int(t["uid"]) for t in tokens]
        T = len(tokens)
        reasons: list[dict[str, Any]] = []
        if causal and key > row:
            reasons.append({"code": "causal_future", "blocking": True, "source": "model_policy"})
        if not key_vis[key] and key != row:
            reasons.append({"code": "key_hidden", "blocking": True, "source": vis_src[key]})
        # live blocks
        for iv in list(getattr(self.s, "interventions", []) or []):
            if not iv.get("enabled", True) or iv.get("type") != "attn_block":
                continue
            if not _iv_matches_slot_layer(iv, slot, layer) or not _iv_matches_head(iv, head, H):
                continue
            rows_mask = _iv_rows_mask(iv, uids, T)
            kset = _iv_keys_set(iv)
            if bool(rows_mask[row].item()) and key in kset:
                reasons.append({"code": "intervention_block", "blocking": True, "source": "live_attn_block"})
                break
        # candidate blocks resolved by uid
        uid_to_idx = {int(t["uid"]): int(t["index"]) for t in tokens}
        row_uid = uids[row]
        key_uid = uids[key]
        for rule in state.block_rules:
            if int(rule.get("slot", 0)) != slot or int(rule.get("head", 0)) != head:
                continue
            if int(rule.get("row_uid", -1)) == row_uid and int(rule.get("key_uid", -1)) == key_uid:
                reasons.append({"code": "user_block", "blocking": True, "source": "workspace_block_rule"})
        return reasons

    def _plan_edit(self, state: ScoresState, params: Mapping[str, Any] | None) -> dict[str, Any]:
        s = self.s
        ctx = list(getattr(s, "ctx", []) or [])
        if not ctx:
            raise _err("invalid_request", "context is empty; apply a prompt before editing attention scores", reason="empty_context")
        edit_in, insp_in = _split_edit_selection(params)
        kind_raw = edit_in.get("kind", edit_in.get("action", edit_in.get("type", "")))
        if not isinstance(kind_raw, str) or not kind_raw.strip():
            raise _err(
                "invalid_request",
                "edit requires kind (logit, temperature, visibility, causal, block, force, pattern)",
                reason="missing_edit_kind",
            )
        kind_key = kind_raw.strip().lower().replace("-", "_").replace(" ", "_")
        kind = {
            "logit": "logit", "score": "logit", "score_edit": "logit", "allowed_logit": "logit", "logits": "logit",
            "temperature": "temperature", "temp": "temperature", "score_temp": "temperature",
            "visibility": "visibility", "visible": "visibility", "key_visibility": "visibility", "hide": "visibility",
            "causal": "causal", "causal_mask": "causal", "noncausal": "causal",
            "block": "block", "attn_block": "block", "user_block": "block", "mask_block": "block",
            "force": "force", "attn_force": "force", "force_pattern": "force", "force_key": "force",
            "pattern": "pattern", "pattern_edit": "pattern", "post_hook_mass": "pattern", "mass": "pattern", "pattern_mass": "pattern",
        }.get(kind_key)
        if kind is None:
            raise _err(
                "invalid_request", f"unknown score edit kind {kind_raw!r}", reason="unknown_edit_kind", allowed=[
                    "logit", "temperature", "visibility", "causal", "block", "force", "pattern",
                ],
            )
        slots = self.slots()
        T = len(ctx)
        uids = [int(t.get("uid", -1)) for t in ctx]
        tokens, key_vis, vis_src = self._token_rows(state)
        base = state.clone()
        after = state.clone()
        clear = bool(
            edit_in.get("clear") is True
            or str(edit_in.get("action", "")).strip().lower() in ("remove", "delete", "clear")
            or str(edit_in.get("op", "")).strip().lower() in ("remove", "clear")
        )
        edit_meta: dict[str, Any] = {"kind": kind, "clear": clear}
        H = int(self.m.H)

        def token_token(names: Sequence[str], field_name: str) -> int:
            raw = self._param(edit_in, names)
            return _int_value(raw, field_name, min_v=0, max_v=T - 1)

        def head_value() -> int:
            raw = self._param(edit_in, ["head", "query_head", "head_index"])
            return _int_value(raw, "head", default=0, min_v=0, max_v=H - 1)

        if kind == "causal":
            if "causal" not in getattr(self.m, "knobs", {}) and "causal" not in getattr(self.m, "default_knobs", {}):
                raise _err("unsupported_model_policy", "model does not expose a causal mask knob", reason="unsupported_model_policy", knob="causal")
            if clear:
                prev = base.causal
                after.causal = None
                edit_meta.update({
                    "field": "causal", "before": prev, "after": None,
                    "live_value": bool(self.m.knobs.get("causal", True)),
                    "label": "clear isolated causal-mask override (fall back to live session knob)",
                    "description": "removes the isolated causal mask override; the live model causal knob applies again",
                })
            else:
                raw = self._param(edit_in, ["value", "visible", "enabled", "causal"])
                if raw is None:
                    raise _err("invalid_request", "causal edit requires a boolean value", reason="missing_parameter", field="value")
                val = _bool_value(raw, "causal")
                prev = base.causal
                after.causal = val
                edit_meta.update({
                    "field": "causal", "before": prev, "after": val,
                    "live_value": bool(self.m.knobs.get("causal", True)),
                    "value": val,
                    "label": f"isolated causal mask = {str(val).lower()} ({'future keys allowed' if not val else 'future keys masked'})",
                    "description": "sets the isolated candidate causal mask knob; masked_fill at mask_apply lets future keys stay visible when noncausal",
                })
        elif kind == "visibility":
            token = token_token(["token", "token_index", "key_token", "index"], "token")
            uid = uids[token]
            if clear:
                prev = base.visibility.get(uid)
                after.visibility.pop(uid, None)
                edit_meta.update({
                    "field": "visibility", "token": token, "uid": uid,
                    "before": prev, "after": None, "clear": True,
                    "label": f"clear key visibility override for token #{token} (uid {uid})",
                    "description": "removes the isolated key-visibility override; token hidden flag applies again",
                })
            else:
                raw = self._param(edit_in, ["value", "visible", "enabled"])
                if raw is None:
                    raise _err("invalid_request", "visibility edit requires a boolean visible/value", reason="missing_parameter", field="value")
                val = _bool_value(raw, "visible")
                prev = base.visibility.get(uid)
                after.visibility[uid] = bool(val)
                live_visible = not bool(ctx[token].get("hidden"))
                edit_meta.update({
                    "field": "visibility", "token": token, "uid": uid,
                    "before": prev, "after": bool(val),
                    "live_visible": live_visible, "value": bool(val),
                    "label": f"key visibility token #{token} = {str(bool(val)).lower()} ({'visible' if val else 'hidden/padding'}; live {'visible' if live_visible else 'hidden'})",
                    "description": (
                        "sets key visibility for this token in the isolated capture (model mask key_visible). Self exception keeps the "
                        "diagonal visible when visibility is false; other queries see key_hidden. Use a block rule to mask the diagonal too."
                    ),
                })
        elif kind == "temperature":
            slot, layer = self._resolve_slot(edit_in, slots)
            head = head_value()
            token = token_token(["token", "token_index", "row", "query"], "token")
            uid = uids[token]
            if clear:
                prev = next(
                    (r for r in base.temperatures if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == uid),
                    None,
                )
                after.temperatures = [
                    copy.deepcopy(r) for r in base.temperatures
                    if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == uid)
                ]
                edit_meta.update({
                    "field": "temperature", "slot": slot, "layer": layer, "head": head,
                    "token": token, "uid": uid, "row_index": token,
                    "before": copy.deepcopy(prev), "after": None, "clear": True,
                    "label": f"clear temperature rule token #{token} head {head} slot {slot}",
                    "description": "removes the isolated temperature rule for this row/head",
                })
            else:
                raw = self._param(edit_in, ["value", "temp", "temperature"])
                val = _finite_float(raw, "temperature")
                if val <= 0:
                    raise _err("invalid_request", "temperature must be > 0", reason="invalid_temperature", value=val)
                prev = next(
                    (r for r in base.temperatures if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == uid),
                    None,
                )
                after.temperatures = [
                    copy.deepcopy(r) for r in base.temperatures
                    if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == uid)
                ]
                rule = {"slot": int(slot), "head": int(head), "row_uid": int(uid), "value": float(val)}
                after.temperatures.append(rule)
                edit_meta.update({
                    "field": "temperature", "slot": slot, "layer": layer, "head": head,
                    "token": token, "uid": uid, "row_index": token,
                    "before": copy.deepcopy(prev), "after": copy.deepcopy(rule), "value": float(val),
                    "label": f"temperature ÷ {val:g} for token #{token} head {head} (scores hook, before masks; live {self.m.knobs.get('attn_scale', 1.0)}× scale)",
                    "description": "divides every key logit in this row/head by temperature at the scores stage (before model masks and softmax)",
                })
        else:
            slot, layer = self._resolve_slot(edit_in, slots)
            head = head_value()
            token = token_token(["token", "token_index", "row", "query"], "token")
            row_uid = uids[token]
            key = None
            key_uid = None
            if kind != "force" or not clear:
                key = token_token(["key", "key_index", "column", "col", "key_token"], "key")
                key_uid = uids[key]
            if kind == "logit":
                if clear:
                    removed = self._remove_rule(
                        base.score_edits,
                        lambda r: int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid,
                    )
                    after.score_edits = [
                        copy.deepcopy(r) for r in base.score_edits
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    edit_meta.update({
                        "field": "logit", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "before": copy.deepcopy(removed), "after": None,
                        "label": f"clear logit edit token #{token}→key #{key} head {head}",
                        "description": "removes the isolated score/logit edit for this cell",
                    })
                else:
                    mode = str(self._param(edit_in, ["mode", "op"]) or "set").strip().lower()
                    mode = {"set": "set", "add": "add", "delta": "add", "scale": "scale"}.get(mode)
                    if mode is None:
                        raise _err("invalid_request", "logit edit mode must be set, add or scale", reason="invalid_mode", mode=edit_in.get("mode"))
                    val = _finite_float(self._param(edit_in, ["value", "logit", "score"]), "value")
                    blocking = self._cell_mask_reasons_before(base, slot, layer, head, token, key, tokens, key_vis, vis_src)
                    if blocking:
                        raise _err(
                            "invalid_request",
                            f"selected logit cell token #{token}→key #{key} is masked ({', '.join(x['code'] for x in blocking)}) and cannot be edited; logits are edited before masks only for allowed cells",
                            reason="masked_cell", token=token, key=key, blocking_reasons=[x["code"] for x in blocking],
                        )
                    prev = next(
                        (r for r in base.score_edits if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid),
                        None,
                    )
                    after.score_edits = [
                        copy.deepcopy(r) for r in base.score_edits
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    rule = {
                        "slot": int(slot), "head": int(head), "row_uid": int(row_uid), "key_uid": int(key_uid),
                        "mode": mode, "value": float(val),
                    }
                    after.score_edits.append(rule)
                    edit_meta.update({
                        "field": "logit", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "mode": mode, "before": copy.deepcopy(prev), "after": copy.deepcopy(rule), "value": float(val),
                        "label": f"logit {mode} {val:g} token #{token}→key #{key} head {head} (allowed logits, before masks)",
                        "description": "edits the allowed score logit at the scores stage before masks; masked cells are rejected until visibility/block rules change",
                    })
            elif kind == "block":
                if clear:
                    removed = self._remove_rule(
                        base.block_rules,
                        lambda r: int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid,
                    )
                    after.block_rules = [
                        copy.deepcopy(r) for r in base.block_rules
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    edit_meta.update({
                        "field": "block", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "before": copy.deepcopy(removed), "after": None, "clear": True,
                        "label": f"clear block rule token #{token}→key #{key} head {head}",
                        "description": "removes the isolated user block rule",
                    })
                else:
                    prev = next(
                        (r for r in base.block_rules if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid),
                        None,
                    )
                    after.block_rules = [
                        copy.deepcopy(r) for r in base.block_rules
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    rule = {"slot": int(slot), "head": int(head), "row_uid": int(row_uid), "key_uid": int(key_uid)}
                    after.block_rules.append(rule)
                    edit_meta.update({
                        "field": "block", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "before": copy.deepcopy(prev), "after": copy.deepcopy(rule),
                        "label": f"block token #{token}→key #{key} head {head} (user block at scores hook → −inf before model masks)",
                        "description": "adds a user block rule at the scores mask stage; it maps the logit to −inf before softmax and can mask any cell including the diagonal",
                    })
            elif kind == "force":
                if clear:
                    removed = self._remove_rule(
                        base.force_rules,
                        lambda r: int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid,
                    )
                    after.force_rules = [
                        copy.deepcopy(r) for r in base.force_rules
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid)
                    ]
                    edit_meta.update({
                        "field": "force", "slot": slot, "layer": layer, "head": head,
                        "token": token, "row_index": token, "row_uid": row_uid,
                        "before": copy.deepcopy(removed), "after": None, "clear": True,
                        "label": f"clear forced pattern rule for row token #{token} head {head}",
                        "description": "removes the isolated forced-pattern rule for this row/head",
                    })
                else:
                    if key > token:
                        raise _err(
                            "invalid_request",
                            f"force rule only attends backwards in attn_force: key #{key} must be ≤ query row #{token}",
                            reason="force_requires_backward_key", token=token, key=key,
                        )
                    prev = next(
                        (r for r in base.force_rules if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid),
                        None,
                    )
                    after.force_rules = [
                        copy.deepcopy(r) for r in base.force_rules
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid)
                    ]
                    rule = {"slot": int(slot), "head": int(head), "row_uid": int(row_uid), "key_uid": int(key_uid)}
                    after.force_rules.append(rule)
                    edit_meta.update({
                        "field": "force", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "before": copy.deepcopy(prev), "after": copy.deepcopy(rule),
                        "label": f"force pattern token #{token}→key #{key} head {head} (pattern hook, post-softmax one-hot)",
                        "description": "replaces the softmax row with a one-hot pattern at the pattern hook after mask/softmax; it overrides the softmax distribution at that stage (backward keys only, matching attn_force)",
                    })
            elif kind == "pattern":
                if clear and self._param(edit_in, ["value", "mode"]) is None:
                    removed = self._remove_rule(
                        base.pattern_edits,
                        lambda r: int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid,
                    )
                    after.pattern_edits = [
                        copy.deepcopy(r) for r in base.pattern_edits
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    edit_meta.update({
                        "field": "pattern", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "before": copy.deepcopy(removed), "after": None, "clear": True,
                        "label": f"clear post-hook pattern edit token #{token}→key #{key} head {head}",
                        "description": "removes the isolated explicit post-hook pattern edit",
                    })
                else:
                    mode = str(self._param(edit_in, ["mode", "op"]) or "set").strip().lower()
                    mode = {"set": "set", "add": "add", "delta": "add", "scale": "scale"}.get(mode)
                    if mode is None:
                        raise _err("invalid_request", "pattern edit mode must be set, add or scale", reason="invalid_mode", mode=edit_in.get("mode"))
                    val = _finite_float(self._param(edit_in, ["value", "mass"]), "value")
                    prev = next(
                        (r for r in base.pattern_edits if int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid),
                        None,
                    )
                    after.pattern_edits = [
                        copy.deepcopy(r) for r in base.pattern_edits
                        if not (int(r.get("slot", 0)) == slot and int(r.get("head", 0)) == head and int(r.get("row_uid", -1)) == row_uid and int(r.get("key_uid", -1)) == key_uid)
                    ]
                    rule = {
                        "slot": int(slot), "head": int(head), "row_uid": int(row_uid), "key_uid": int(key_uid),
                        "mode": mode, "value": float(val),
                    }
                    after.pattern_edits.append(rule)
                    edit_meta.update({
                        "field": "pattern", "slot": slot, "layer": layer, "head": head,
                        "token": token, "key": key, "row_index": token, "key_index": key,
                        "row_uid": row_uid, "key_uid": key_uid,
                        "mode": mode, "before": copy.deepcopy(prev), "after": copy.deepcopy(rule), "value": float(val),
                        "non_normalized_intervention": True,
                        "label": f"post-hook pattern {mode} {val:g} token #{token}→key #{key} head {head} (explicit non-normalized intervention)",
                        "description": "edits post-softmax pattern mass directly at the pattern hook; the row total may differ from 1 and z uses this mass without renormalization",
                    })
            else:
                raise _err("invalid_request", f"unsupported score edit kind {kind!r}", reason="unknown_edit_kind")

        edit_meta["id"] = None
        edit_meta["stage"] = {
            "logit": "scores hook before masks",
            "temperature": "scores hook before masks",
            "visibility": "model mask key_visible (mask_setup)",
            "causal": "model mask causal policy",
            "block": "scores hook before masks (sets −inf)",
            "force": "pattern hook after softmax",
            "pattern": "pattern hook after softmax (not renormalized)",
        }[kind]
        edit_meta["undo"] = {"kind": kind, "field": edit_meta.get("field")}
        return {
            "edit": edit_meta,
            "insp": insp_in,
            "before_state": base,
            "after_state": after,
        }

    def _summary_body(self, body: Mapping[str, Any]) -> dict[str, Any]:
        sel = body.get("selection") or {}
        cell = body.get("cell") or {}
        vals = cell.get("values") or {}
        mask = cell.get("mask") or {}
        row = body.get("row") or {}
        ent = row.get("entropy") or {}
        vald = body.get("validation") or {}
        out = {
            "selection": {
                "slot": sel.get("slot"), "layer": sel.get("layer"), "head": sel.get("head"),
                "token": sel.get("token"), "key": sel.get("key"),
            },
            "cell": {
                "dot": vals.get("dot"), "scaled": vals.get("scaled"), "biased": vals.get("biased"),
                "temperature": vals.get("temperature"), "temperature_factor": vals.get("temperature_factor"),
                "effective_temperature": vals.get("effective_temperature"),
                "logit": vals.get("logit"), "blocked_value": vals.get("blocked_value"),
                "masked_value": vals.get("masked_value"), "shifted_exp": vals.get("shifted_exp"),
                "denominator": vals.get("denominator"), "softmax": vals.get("softmax"),
                "post_hook_mass": vals.get("post_hook_mass"),
                "allowed": mask.get("allowed"), "masked": mask.get("masked"),
                "blocking_reasons": mask.get("blocking_reasons"),
                "self_exception": mask.get("self_exception"),
                "status": cell.get("status"),
            },
            "row": {
                "temperature_effective": row.get("temperature_effective"),
                "row_max": row.get("row_max"),
                "row_max_key": row.get("row_max_key"),
                "denominator": row.get("denominator"),
                "zero_row": row.get("zero_row"),
                "softmax_total": row.get("softmax_total"),
                "post_hook_total_mass": row.get("post_hook_total_mass"),
                "mass_is_normalized": row.get("mass_is_normalized"),
                "entropy_bits": ent.get("bits"),
                "entropy_defined": ent.get("defined"),
                "forced_by": row.get("forced_by"),
            },
            "validation": {"matches": vald.get("matches")},
        }
        return out

    def preview_edit(
        self,
        params: Mapping[str, Any] | None,
        *,
        state: ScoresState | None = None,
        workspace_summary: Mapping[str, Any] | None = None,
        control: Mapping[str, Any] | None = None,
        mode_label: str = "preview",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p = dict(params or {})
        base = state or ScoresState()
        plan = self._plan_edit(base, p)
        after = plan["after_state"]
        edit = plan["edit"]
        ctx = list(getattr(self.s, "ctx", []) or [])
        slots = self.slots()
        T = len(ctx)
        insp_in = dict(plan.get("insp") or {})
        # Default inspect selection to the edit's target when not supplied.
        if edit.get("row_index") is not None and insp_in.get("token") is None:
            insp_in["token"] = int(edit["row_index"])
        if edit.get("key_index") is not None and insp_in.get("key") is None:
            insp_in["key"] = int(edit["key_index"])
        if edit.get("head") is not None and insp_in.get("head") is None:
            insp_in["head"] = int(edit["head"])
        if edit.get("slot") is not None and insp_in.get("slot") is None:
            insp_in["slot"] = int(edit["slot"])
        sel = self._parse_selection(insp_in, T, slots)
        ws_rev = int((workspace_summary or {}).get("revision", 0))
        base_cap, base_meta = self._capture(base, slot=int(sel["slot"]))
        before_body = self._inspect_body(
            base_cap, sel, base, base_meta, p,
            workspace_summary=workspace_summary, control=control,
            action="before_preview", workspace_revision=ws_rev, include_heatmap=False,
        )
        if after.summary() == base.summary():
            after_cap, after_meta = base_cap, base_meta
        else:
            after_cap, after_meta = self._capture(after, slot=int(sel["slot"]))
        after_body = self._inspect_body(
            after_cap, sel, after, after_meta, p,
            workspace_summary=workspace_summary, control=control,
            action="preview_edit", workspace_revision=ws_rev, include_heatmap=True,
        )
        before_summary = self._summary_body(before_body)
        after_summary = self._summary_body(after_body)
        cb, ca = before_summary["cell"], after_summary["cell"]
        rb, ra = before_summary["row"], after_summary["row"]

        def delta_field(b: Any, a: Any) -> dict[str, Any]:
            n_b = _float_or_none(b)
            n_a = _float_or_none(a)
            delta = None
            if n_b is not None and n_a is not None and math.isfinite(n_b) and math.isfinite(n_a):
                delta = n_a - n_b
            return {"before": b, "after": a, "delta": delta}

        diff = {
            "selection": after_summary["selection"],
            "dot": delta_field(cb.get("dot"), ca.get("dot")),
            "scaled": delta_field(cb.get("scaled"), ca.get("scaled")),
            "temperature": delta_field(cb.get("temperature"), ca.get("temperature")),
            "effective_temperature": delta_field(cb.get("effective_temperature"), ca.get("effective_temperature")),
            "logit": delta_field(cb.get("logit"), ca.get("logit")),
            "masked_value": {"before": cb.get("masked_value"), "after": ca.get("masked_value")},
            "allowed": {"before": cb.get("allowed"), "after": ca.get("allowed")},
            "masking": {"before": cb.get("blocking_reasons"), "after": ca.get("blocking_reasons")},
            "shifted_exp": delta_field(cb.get("shifted_exp"), ca.get("shifted_exp")),
            "denominator": delta_field(cb.get("denominator"), ca.get("denominator")),
            "softmax": delta_field(cb.get("softmax"), ca.get("softmax")),
            "post_hook_mass": delta_field(cb.get("post_hook_mass"), ca.get("post_hook_mass")),
            "row_max": delta_field(rb.get("row_max"), ra.get("row_max")),
            "softmax_total": delta_field(rb.get("softmax_total"), ra.get("softmax_total")),
            "post_hook_total": delta_field(rb.get("post_hook_total_mass"), ra.get("post_hook_total_mass")),
            "entropy_bits": delta_field(rb.get("entropy_bits"), ra.get("entropy_bits")),
            "zero_row": {"before": rb.get("zero_row"), "after": ra.get("zero_row")},
            "mass_is_normalized": {"before": rb.get("mass_is_normalized"), "after": ra.get("mass_is_normalized")},
            "validation_matches_after": bool(after_summary["validation"].get("matches")),
        }
        out = dict(after_body)
        out.update({
            "action": "apply_edit" if mode_label in ("control_apply_isolated", "v1_apply_isolated") else "preview_edit",
            "edit": copy.deepcopy(edit),
            "change": {
                "kind": edit["kind"], "field": edit.get("field"),
                "before": edit.get("before"), "after": edit.get("after"),
                "live_value": edit.get("live_value"),
                "label": edit.get("label"),
                "description": edit.get("description"),
                "stage": edit.get("stage"),
                "clear": bool(edit.get("clear")),
            },
            "before": copy.deepcopy(before_summary),
            "after": copy.deepcopy(after_summary),
            "diff": diff,
            "focus": {
                "edit": copy.deepcopy(edit),
                "selection": copy.deepcopy(after_summary["selection"]),
            },
            "workspace": copy.deepcopy(dict(workspace_summary)) if workspace_summary is not None else None,
            "workspace_revision": ws_rev,
            "read_only_preview": True,
            "explicit_commit_required": True,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
        })
        plan["selection"] = copy.deepcopy(after_summary["selection"])
        return out, plan


# --------------------------------------------------------------- workspaces
class ScoresWorkspaceIsolated:
    """Isolated virtual attention-score workspace (never mutates the live parent)."""

    def __init__(
        self,
        *,
        workspace_id: str | None = None,
        control_id: str,
        session: Any,
        model: Any,
        tok: Any,
        branch_key: str,
    ):
        self.control_id = str(control_id)
        self.s = session
        self.m = model
        self.tok = tok
        self.branch_key = str(branch_key)
        self.workspace_id = workspace_id or f"scoresws-{self.control_id}"
        self.state = ScoresState()
        self.revision = 0
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        self.undo_stack: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self.last_action: str | None = None

    @property
    def engine(self) -> ScoresEngine:
        return ScoresEngine(self.s, self.m, self.tok)

    @property
    def is_control(self) -> bool:
        return not self.control_id.startswith("v1")

    def summary(self) -> dict[str, Any]:
        s, m = self.s, self.m
        return {
            "schema": SCORES_SCHEMA,
            "version": SCORES_VERSION,
            "workspace_id": self.workspace_id,
            "mode": "control_isolated_virtual" if self.is_control else "v1_isolated_virtual",
            "branch_key": self.branch_key,
            "revision": int(self.revision),
            "seq": int(self.seq),
            "active": bool(self.entries),
            "entries": copy.deepcopy(self.entries),
            "undo_count": len(self.undo_stack),
            "virtual_edits": self.state.summary(),
            "parent": {
                "kind": "control" if self.is_control else "v1_session",
                "control_id": self.control_id if self.is_control else None,
                "run_id": getattr(s, "run_id", None),
                "branch": getattr(s, "branch", None),
                "session_revision": int(getattr(s, "revision", 0)),
                "compute_revision": int(getattr(s, "compute_revision", 0)),
                "model_version": int(getattr(m, "version", 0)),
                "cache_version": int(getattr(getattr(s, "cache", None), "version", 0)),
                "parent_untouched": True,
            },
            "updated_at": self.updated_at,
            "last_action": self.last_action,
            "labels": {
                "isolation": "isolated virtual attention-score workspace: temperature, visibility, causal mask, logit edits, block/force rules and pattern edits affect only authoritative candidate captures; live control/session/model/cache/interventions are never mutated",
                "stale": "candidate captures recompute the full forward fresh with past_k=None; live cache values are never mixed into displayed scores or patterns",
                "revision": "workspace revision increments on isolated apply/undo/reset; bound to control revision/cursor and session/cache revisions",
                "stages": "edits are applied at their authoritative stage: logits/temperature/blocks at the scores hook before masks, visibility/causal in model masks, force/pattern edits at the post-softmax pattern hook",
            },
        }

    def inspect(self, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = self.engine.inspect(
            params or {}, state=self.state, workspace_summary=self.summary(), control=control, action="inspect",
        )
        out["workspace_revision"] = int(self.revision)
        if "bind" in out:
            out["bind"]["workspace_revision"] = int(self.revision)
        return out

    def preview(self, op: str, params: Mapping[str, Any] | None, *, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        opn = str(op or "").strip().lower()
        if opn == "inspect":
            out = self.inspect(params, control=control)
            if control is not None:
                out["control"] = copy.deepcopy(dict(control))
            return out
        if opn in ("preview", "preview_edit", "edit"):
            body, _plan = self.engine.preview_edit(
                params, state=self.state, workspace_summary=self.summary(), control=control,
                mode_label="control_preview" if control is not None else "v1_preview",
            )
            body["workspace"] = self.summary()
            body["workspace_revision"] = int(self.revision)
            body["read_only_preview"] = True
            body["explicit_commit_required"] = True
            body["parent_untouched"] = True
            return body
        if opn in ("undo", "reset"):
            raise _err("invalid_request", f"op {op!r} is a workspace command, not a read-only preview", reason="unsupported_op")
        raise _err("invalid_request", f"unsupported scores preview op {op!r}", reason="unsupported_op")

    def apply_edit(self, params: Mapping[str, Any] | None, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        preview, plan = self.engine.preview_edit(
            params, state=self.state, workspace_summary=self.summary(), control=control,
            mode_label="control_apply_isolated" if control is not None else "v1_apply_isolated",
        )
        edit = copy.deepcopy(plan["edit"])
        prev_state = plan["before_state"].clone()
        self.seq += 1
        entry_id = f"scores-edit-{self.seq}"
        edit["id"] = entry_id
        self.state = plan["after_state"].clone()
        entry = {
            "id": entry_id,
            "kind": edit["kind"],
            "label": edit["label"],
            "stage": edit.get("stage"),
            "edit": copy.deepcopy(edit),
            "virtual_override": True,
            "field": edit.get("field"),
        }
        self.entries.append(entry)
        self.undo_stack.append({
            "entry_id": entry_id, "kind": edit["kind"], "field": edit.get("field"),
            "prev_state": prev_state, "edit": copy.deepcopy(edit),
        })
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "apply_edit"
        out = copy.deepcopy(preview)
        out.update({
            "action": "apply_edit",
            "accepted": True,
            "committed": {
                "scope": "isolated_virtual",
                "field": edit.get("field"),
                "edit_id": entry_id,
                "edit": copy.deepcopy(edit),
                "parent_untouched": True,
                "virtual_override": True,
                "live_branch_mutated": False,
                "live_cache_mutated": False,
            },
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "parent_untouched": True,
            "isolated": True,
            "command": {"id": command_id},
        })
        return out

    def undo(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self.undo_stack:
            raise _err("invalid_transition", "nothing to undo in isolated scores workspace", status=409, reason="undo_empty")
        rec = self.undo_stack.pop()
        eid = rec.get("entry_id")
        self.state = rec["prev_state"].clone()
        self.entries = [e for e in self.entries if e.get("id") != eid]
        self.revision += 1
        self.updated_at = time.time()
        self.last_action = "undo"
        return {
            "schema": SCORES_SCHEMA,
            "version": SCORES_VERSION,
            "ok": True,
            "action": "undo",
            "accepted": True,
            "reverted": {
                "kind": rec.get("kind"),
                "field": rec.get("field"),
                "edit_id": eid,
                "restored": True,
            },
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }

    def reset(self, *, command_id: str, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        changed = bool(self.entries or self.undo_stack or not self.state.is_empty())
        self.state = ScoresState()
        self.entries.clear()
        self.undo_stack.clear()
        if changed:
            self.revision += 1
        self.updated_at = time.time()
        self.last_action = "reset"
        return {
            "schema": SCORES_SCHEMA,
            "version": SCORES_VERSION,
            "ok": True,
            "action": "reset",
            "accepted": True,
            "changed": changed,
            "parent_untouched": True,
            "isolated": True,
            "control": copy.deepcopy(dict(control)) if control is not None else None,
            "workspace": self.summary(),
            "workspace_revision": int(self.revision),
            "bind": self.engine.bind({"workspace_isolated": True, "workspace_revision": int(self.revision)}),
            "command": {"id": command_id},
        }


# --------------------------------------------------------------- v1 manager
class ScoresManager:
    """v1 branch-scoped isolated attention-score workspace + idempotent commands."""

    def __init__(self, session: Any, model: Any, tok: Any):
        self.s = session
        self.m = model
        self.tok = tok
        self._workspaces: "OrderedDict[str, ScoresWorkspaceIsolated]" = OrderedDict()
        self._commands: dict[str, "OrderedDict[str, tuple[str, dict[str, Any]]]"] = {}

    def _branch_key(self) -> str:
        with self.s.lock:
            return f"v1:branch:{getattr(self.s, 'branch', None)}"

    def workspace(self, workspace_id: str | None = None) -> ScoresWorkspaceIsolated:
        key = self._branch_key()
        ws = None
        if workspace_id:
            for cand in self._workspaces.values():
                if cand.workspace_id == workspace_id:
                    ws = cand
                    break
            if ws is None:
                raise _err("not_found", f"unknown scores workspace {workspace_id}", status=404, reason="unknown_workspace")
        else:
            ws = self._workspaces.get(key)
        if ws is None:
            ws = ScoresWorkspaceIsolated(
                workspace_id=f"scoresws-v1-{key}", control_id=f"v1:{key}",
                session=self.s, model=self.m, tok=self.tok, branch_key=key,
            )
            self._workspaces[key] = ws
            self._commands[ws.workspace_id] = OrderedDict()
            while len(self._workspaces) > 32:
                old_key, old = self._workspaces.popitem(last=False)
                self._commands.pop(old.workspace_id, None)
        return ws

    def state(self, workspace_id: str | None = None) -> dict[str, Any]:
        with self.s.lock:
            ws = self.workspace(workspace_id)
            eng = ScoresEngine(self.s, self.m, self.tok)
            return {
                "schema": SCORES_SCHEMA,
                "version": SCORES_VERSION,
                "ok": True,
                "workspace": ws.summary(),
                "bind": eng.bind({"workspace_revision": int(ws.revision)}),
                "session_revision": int(self.s.revision),
                "session_run_id": self.s.run_id,
                "session_branch": self.s.branch,
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "labels": {
                    "state": "read-only v1 branch scores workspace state bound to returned session/cache revisions; edits are isolated and never mutate live v1 state",
                },
            }

    def inspect(self, params: Mapping[str, Any]) -> dict[str, Any]:
        ws = self.workspace(params.get("workspace_id") if isinstance(params, Mapping) else None)
        with self.s.lock:
            out = ws.inspect(params)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            return out

    def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        op = str(body.get("op") or "preview")
        ws = self.workspace(body.get("workspace_id"))
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("op", "params", "workspace_id", "expected_revision", "expected_session_revision", "command_id")
        }
        with self.s.lock:
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
            out = ws.preview(op, params)
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["explicit_commit_required"] = True
            return out

    def command(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(body or {})
        command_id = str(body.get("command_id") or "").strip()
        if not command_id or len(command_id) > 128:
            raise _err("invalid_request", "command_id is required (1..128 chars) for scores workspace commands", reason="missing_command_id")
        op = str(body.get("op") or "").strip().lower()
        params = body.get("params") if isinstance(body.get("params"), Mapping) else {
            k: v for k, v in body.items() if k not in ("command_id", "op", "params", "workspace_id", "expected_revision", "expected_session_revision")
        }
        with self.s.lock:
            ws = self.workspace(body.get("workspace_id"))
            fp_payload = {
                "op": op, "params": copy.deepcopy(dict(params)),
                "workspace_id": ws.workspace_id,
                "expected_revision": body.get("expected_revision"),
                "expected_session_revision": body.get("expected_session_revision"),
            }
            fp = _canonical(fp_payload)
            log = self._commands.setdefault(ws.workspace_id, OrderedDict())
            if command_id in log:
                old_fp, stored = log[command_id]
                if old_fp != fp:
                    raise _err("command_conflict", "command_id was already used with a different scores workspace request", status=409, reason="command_id_reused", command_id=command_id)
                out = copy.deepcopy(stored)
                out["command"] = {"id": command_id, "replayed": True}
                return out
            expected = body.get("expected_revision")
            if expected is not None and int(expected) != int(ws.revision):
                raise _err(
                    "stale", f"expected workspace revision {expected} does not match current workspace revision {ws.revision}",
                    status=409, reason="workspace_revision_mismatch", workspace_revision=int(ws.revision), expected_revision=expected,
                )
            expected_s = body.get("expected_session_revision")
            if expected_s is not None and int(expected_s) != int(self.s.revision):
                raise _err(
                    "stale", f"expected session revision {expected_s} does not match live session revision {self.s.revision}",
                    status=409, reason="session_revision_mismatch", session_revision=int(self.s.revision), expected_revision=expected_s,
                )
            if op in ("edit", "apply_edit"):
                out = ws.apply_edit(params, command_id=command_id)
            elif op == "undo":
                out = ws.undo(command_id=command_id)
            elif op == "reset":
                out = ws.reset(command_id=command_id)
            else:
                raise _err("invalid_request", f"unknown scores workspace command op {op!r}", reason="unknown_op")
            out["schema"] = SCORES_SCHEMA
            out["version"] = SCORES_VERSION
            out["ok"] = True
            out["workspace_revision"] = int(ws.revision)
            out["session_revision"] = int(self.s.revision)
            out["session_sequence"] = self.s.sequence_fingerprint()
            out["cache_version"] = int(self.s.cache.version)
            out["command"] = {"id": command_id, "replayed": False}
            log[command_id] = (fp, copy.deepcopy(out))
            while len(log) > 256:
                log.popitem(last=False)
            return out
