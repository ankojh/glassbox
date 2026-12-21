"""Versioned, opt-in execution trace metadata for Glassbox v2.

Nothing in this module is enabled by default.  A caller opts in by passing an
event sink to ``Model.forward`` / ``Session.process_pending`` / ``Session.ensure_trace``
(or by setting ``Session.event_sink``).  Events contain *metadata only*: shapes,
named axes, stable addresses, token row descriptors, a digest of the tensor
bytes and before/after intervention provenance.  Tensors and autograd graphs are
never retained.

Schema version 1
----------------
Every event carries ``schema = "glassbox.v2.event"`` and ``version = 1``.

``address``
    A stable, deterministic address for this batched operation instance.  The
    per-row addresses in ``rows`` are the semantic identity of one token's
    operation: they exclude transient execution fields (run, pass, batch size,
    phase) and instead use branch, compute revision (weights/knobs/intervention
    state), token UID, absolute position, execution slot, source layer,
    operation and occurrence.  Full prompt processing, cached decoding and
    replay of the same token/operation therefore produce the same row address.
    For a one-row event ``address`` equals that row's address; for a multi-row
    event it is a stable digest over the row addresses.

``rows``
    Descriptors for the batched token rows in this pass.  Each descriptor has
    its token UID, absolute position, batch index, token index and stable
    per-row address.  Repeated token text still has distinct UIDs.

``intervention``
    ``before`` / ``after`` describe the tensor immediately before and after the
    hook boundary (or the computed output for non-hook operations).  Each side
    stores stage, dtype, shape and a derived SHA-256 fingerprint of the tensor
    bytes, copied at emit time, so later mutation of model outputs cannot change
    recorded metadata.  ``applied`` lists the enabled interventions attempted
    at that hook/layer and ``changed`` says whether the fingerprint changed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Callable, Iterable, Mapping

import torch

EVENT_SCHEMA = "glassbox.v2.event"
EVENT_SCHEMA_VERSION = 1

DEFAULT_MAX_EVENTS = 4096
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_EVENT_BYTES = 512 * 1024
FINGERPRINT_HEX = 16  # derived digest prefix stored in metadata


def dtype_name(t: torch.Tensor) -> str:
    """Torch dtype without the ``torch.`` prefix (for example ``float32``)."""
    return str(t.dtype).replace("torch.", "")


def tensor_fingerprint(t: torch.Tensor | None) -> str | None:
    """Derived SHA-256 digest of a tensor's dtype, shape and raw bytes.

    The digest is computed immediately and returned as a plain string; no
    tensor reference survives.  Callers should treat this as a derived value,
    not as model data.
    """
    if t is None:
        return None
    x = t.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(dtype_name(x).encode("utf-8"))
    h.update(b":")
    h.update(json.dumps(list(x.shape), separators=(",", ":")).encode("utf-8"))
    h.update(b":")
    if x.numel():
        try:
            raw = x.reshape(-1).view(torch.uint8).numpy().tobytes()
        except Exception:
            raw = x.float().reshape(-1).numpy().tobytes()
        h.update(raw)
    return "sha256:" + h.hexdigest()[:FINGERPRINT_HEX]


def tensor_info(t: torch.Tensor, stage: str) -> dict[str, Any]:
    """Plain, copy-safe metadata snapshot for one tensor."""
    return {
        "stage": stage,
        "fingerprint": tensor_fingerprint(t),
        "dtype": dtype_name(t),
        "shape": [int(n) for n in t.shape],
    }


def json_safe(value: Any, *, max_items: int = 16) -> Any:
    """Best-effort conversion to small JSON-serialisable values for metadata."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else str(value)
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist(), max_items=max_items)
    if isinstance(value, Mapping):
        return {str(k): json_safe(v, max_items=max_items) for k, v in list(value.items())[:max_items]}
    if isinstance(value, (list, tuple)):
        return [json_safe(v, max_items=max_items) for v in list(value)[:max_items]]
    return str(value)


def logits_rank_queries(t: torch.Tensor, token_ids: Iterable[int]) -> dict[str, Any]:
    """Exact 0-based ranks for queried tokens on the live logits boundary row.

    Rank is the number of vocabulary entries whose logit is strictly greater
    than the target token's logit (competition rank; ties share a rank).  Only
    the queried token ids are returned, so no full logits vector is retained.
    Non-finite targets or out-of-vocabulary ids are reported unavailable.
    """
    x = t.detach().cpu()
    if x.ndim < 1 or x.shape[-1] <= 0:
        return {}
    row = x.reshape(-1, x.shape[-1])[-1].float()
    vocab = int(row.numel())
    out: dict[str, Any] = {}
    for raw in sorted({int(i) for i in token_ids}):
        if raw < 0 or raw >= vocab:
            out[str(raw)] = {
                "token_id": raw, "available": False, "reason": "token_id_out_of_vocab", "vocab_size": vocab,
            }
            continue
        val = row[raw]
        if not bool(torch.isfinite(val)):
            out[str(raw)] = {
                "token_id": raw, "available": False, "reason": "nonfinite_target_logit", "vocab_size": vocab,
            }
            continue
        rank = int(torch.sum(row > val).item())
        tied = max(0, int(torch.sum(row == val).item()) - 1)
        out[str(raw)] = {
            "token_id": raw,
            "available": True,
            "rank": rank,
            "tied_with": tied,
            "vocab_size": vocab,
            "semantics": "strictly_greater_0_based",
        }
    return out


def _finite_stats(x: torch.Tensor) -> dict[str, Any]:
    """Compact numeric summary over finite entries only; counts stay exact."""
    numel = int(x.numel())
    finite_mask = torch.isfinite(x)
    finite = int(finite_mask.sum())
    nan = int(torch.isnan(x).sum()) if numel else 0
    inf = int(torch.isinf(x).sum()) if numel else 0
    out: dict[str, Any] = {
        "numel": numel,
        "finite": finite,
        "nonfinite": numel - finite,
        "nan": nan,
        "inf": inf,
    }
    if finite:
        fv = x[finite_mask].float()
        out.update({
            "min": float(fv.min()),
            "max": float(fv.max()),
            "absmax": float(fv.abs().max()),
            "mean": float(fv.mean()),
        })
    else:
        out.update({"min": None, "max": None, "absmax": None, "mean": None})
    return out


def tensor_metrics(
    t: torch.Tensor,
    axes: Iterable[str] = (),
    *,
    max_heads: int = 32,
    top_k: int = 32,
) -> dict[str, Any]:
    """Small JSON-safe numeric summary of one tensor for breakpoints/history.

    Only finite values feed min/max/absmax/mean (counts of NaN/Inf stay exact).
    Head slices use the named ``head``/``kv_head`` axis when present.  For a
    ``vocab`` axis the last row gets a bounded top-k id/logit list for rank
    predicates.  No tensor reference is retained.
    """
    x = t.detach().cpu()
    axes_list = [str(a) for a in axes]
    out = _finite_stats(x)
    head_axis = None
    for name in ("head", "kv_head"):
        if name in axes_list:
            idx = axes_list.index(name)
            if idx < x.ndim:
                head_axis = (idx, name)
                break
    if head_axis is not None:
        idx, name = head_axis
        n_heads = int(x.shape[idx])
        heads: dict[str, Any] = {}
        for h in range(min(n_heads, max(1, int(max_heads)))):
            heads[str(h)] = _finite_stats(x.select(idx, h))
        out["head_axis"] = name
        out["head_count"] = n_heads
        out["heads"] = heads
    if "vocab" in axes_list and x.ndim >= 1 and x.shape[-1] > 0:
        row = x.reshape(-1, x.shape[-1])[-1]
        vocab = int(row.numel())
        k = min(max(1, int(top_k)), vocab)
        safe_row = torch.nan_to_num(row.float(), nan=float("-inf"), posinf=float("inf"), neginf=float("-inf"))
        vals, idx = torch.topk(safe_row, k)
        out["vocab_size"] = vocab
        out["top_ids"] = [int(i) for i in idx.tolist()]
        out["top_logits"] = [float(v) if math.isfinite(float(v)) else None for v in vals.tolist()]
        out["top_count"] = k
    return out


def _digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


class EventCollector:
    """Bounded metadata collector and event sink.

    ``emit`` validates schema/version, deep-copies the event, and enforces event,
    byte and per-event bounds.  Once a bound is reached the collector stays
    usable: it records ``truncated = True``, increments ``dropped`` and returns
    ``False`` without raising or storing more metadata.
    """

    schema = EVENT_SCHEMA
    version = EVENT_SCHEMA_VERSION

    def __init__(
        self,
        max_events: int = DEFAULT_MAX_EVENTS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
    ):
        self.max_events = int(max_events)
        self.max_bytes = int(max_bytes)
        self.max_event_bytes = int(max_event_bytes)
        self.events: list[dict[str, Any]] = []
        self.bytes_used = 0
        self.dropped = 0
        self.truncated = False

    def emit(self, event: dict[str, Any]) -> bool:
        if event.get("schema") != EVENT_SCHEMA or event.get("version") != EVENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported event schema {event.get('schema')!r} version {event.get('version')!r}"
            )
        if self.truncated or len(self.events) >= self.max_events:
            self.dropped += 1
            self.truncated = True
            return False
        encoded = json.dumps(event, separators=(",", ":"), ensure_ascii=True, sort_keys=True)
        size = len(encoded.encode("utf-8"))
        if size > self.max_event_bytes or self.bytes_used + size > self.max_bytes:
            self.dropped += 1
            self.truncated = True
            return False
        self.events.append(copy.deepcopy(event))
        self.bytes_used += size
        return True

    def reset(self) -> None:
        self.events.clear()
        self.bytes_used = 0
        self.dropped = 0
        self.truncated = False

    def snapshot(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.events)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "events": len(self.events),
            "bytes_used": self.bytes_used,
            "dropped": self.dropped,
            "truncated": self.truncated,
            "max_events": self.max_events,
            "max_bytes": self.max_bytes,
            "max_event_bytes": self.max_event_bytes,
        }


class EventEmitter:
    """Builds metadata-only events for one forward pass and forwards them to a sink."""

    def __init__(
        self,
        model: Any,
        ids: torch.Tensor,
        pos: torch.Tensor,
        sink: Any = None,
        ctx: Mapping[str, Any] | None = None,
    ):
        emit = None
        if sink is not None:
            emit = getattr(sink, "emit", None)
            if not callable(emit) and callable(sink):
                emit = sink
            if not callable(emit):
                raise TypeError("event sink must be callable or expose an emit(event) method")
        self._emit = emit
        ctx = dict(ctx or {})
        self.B, self.T = int(ids.shape[0]), int(ids.shape[1])
        model_version = int(getattr(model, "version", 0))
        self.run = str(ctx.get("run", "run-direct"))
        self.branch = int(ctx.get("branch", 0) or 0)
        self.revision = int(ctx.get("revision", model_version))
        self.compute_revision = int(ctx.get("compute_revision", model_version))
        self.sequence = str(ctx.get("sequence", f"seq-static-{self.T}"))
        self.phase = str(ctx.get("phase", "full"))
        self.pass_id = int(ctx.get("pass", 1))
        self.batch = int(ctx.get("batch", 0))
        self.batch_size = self.B
        pos_list = [float(p) for p in pos.detach().cpu().tolist()]
        if len(pos_list) != self.T:
            raise ValueError("event emitter expects one position per token in the pass")
        self.positions = pos_list
        self.uids = self._normalise_uids(ctx.get("token_uids"))

    @property
    def active(self) -> bool:
        """True when an event sink is attached; address-only queries stay silent."""
        return self._emit is not None

    def _normalise_uids(self, raw: Any) -> list[list[int]]:
        if raw is None:
            return [[b * self.T + t for t in range(self.T)] for b in range(self.B)]
        if isinstance(raw, torch.Tensor):
            raw = raw.detach().cpu().tolist()
        # [B, T]
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == self.B
            and all(isinstance(row, (list, tuple)) for row in raw)
        ):
            rows = [[int(u) for u in row] for row in raw]
            if all(len(row) == self.T for row in rows):
                return rows
        flat = [int(u) for u in raw]
        if len(flat) == self.B * self.T:
            return [flat[b * self.T : (b + 1) * self.T] for b in range(self.B)]
        if len(flat) == self.T:
            return [list(flat) for _ in range(self.B)]
        raise ValueError(f"token_uids must have T={self.T} or B*T={self.B * self.T} entries")

    def info(self, t: torch.Tensor, stage: str) -> dict[str, Any]:
        return tensor_info(t, stage)

    @staticmethod
    def _dtype(t: torch.Tensor) -> str:
        return dtype_name(t)

    def _row_address(
        self,
        operation: str,
        *,
        slot: int,
        source_layer: int,
        occurrence: int,
        b: int,
        token_uid: int,
        position: float,
    ) -> str:
        key = {
            "v": 2,
            "branch": self.branch,
            "compute_revision": self.compute_revision,
            "batch": b,
            "token_uid": int(token_uid),
            "position": float(position),
            "slot": int(slot),
            "source_layer": int(source_layer),
            "operation": operation,
            "occurrence": int(occurrence),
        }
        digest = _digest(key)
        return (
            f"v2:{self.branch}:{operation}:s{int(slot)}:l{int(source_layer)}"
            f":o{int(occurrence)}:b{int(b)}:u{int(token_uid)}:p{float(position):g}:{digest}"
        )

    def _event_address(self, operation: str, slot: int, source_layer: int, occurrence: int, rows: list[dict[str, Any]]) -> str:
        if len(rows) == 1:
            return rows[0]["address"]
        if not rows:
            return "v2e:" + _digest({"operation": operation, "slot": slot, "source_layer": source_layer, "occurrence": occurrence})
        key = {
            "v": 2,
            "branch": self.branch,
            "compute_revision": self.compute_revision,
            "operation": operation,
            "slot": int(slot),
            "source_layer": int(source_layer),
            "occurrence": int(occurrence),
            "rows": [r["address"] for r in rows],
        }
        return "v2b:" + _digest(key)

    def _address_parts(
        self,
        operation: str,
        tensor: torch.Tensor,
        axes: Iterable[str],
        *,
        slot: int = -1,
        source_layer: int = -1,
        occurrence: int = 0,
        row_tokens: Iterable[int] | None = None,
    ):
        axes_list = [str(a) for a in axes]
        shape = [int(n) for n in tensor.shape]
        if len(axes_list) != len(shape):
            raise ValueError(
                f"operation {operation!r}: {len(axes_list)} named axes {axes_list} for shape {shape}"
            )
        token_indices = list(range(self.T)) if row_tokens is None else [int(t) for t in row_tokens]
        for t in token_indices:
            if t < 0 or t >= self.T:
                raise ValueError(f"row token index {t} outside 0..{self.T - 1}")
        rows: list[dict[str, Any]] = []
        for b in range(self.B):
            for t in token_indices:
                uid = int(self.uids[b][t])
                position = float(self.positions[t])
                rows.append(
                    {
                        "row": len(rows),
                        "batch": b,
                        "token_index": t,
                        "token_uid": uid,
                        "position": position,
                        "address": self._row_address(
                            operation,
                            slot=slot,
                            source_layer=source_layer,
                            occurrence=occurrence,
                            b=b,
                            token_uid=uid,
                            position=position,
                        ),
                    }
                )
        address = self._event_address(operation, slot, source_layer, occurrence, rows)
        return address, rows, shape, axes_list

    def address(
        self,
        operation: str,
        tensor: torch.Tensor,
        axes: Iterable[str],
        *,
        slot: int = -1,
        source_layer: int = -1,
        occurrence: int = 0,
        row_tokens: Iterable[int] | None = None,
    ) -> str:
        """Stable address only; builds no event and retains nothing."""
        address, _, _, _ = self._address_parts(
            operation, tensor, axes,
            slot=slot, source_layer=source_layer, occurrence=occurrence, row_tokens=row_tokens,
        )
        return address

    def emit(
        self,
        operation: str,
        tensor: torch.Tensor,
        axes: Iterable[str],
        *,
        slot: int = -1,
        source_layer: int = -1,
        occurrence: int = 0,
        input_parents: Iterable[str | None] = (),
        row_tokens: Iterable[int] | None = None,
        intervention: Mapping[str, Any] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> str:
        address, rows, shape, axes_list = self._address_parts(
            operation, tensor, axes,
            slot=slot, source_layer=source_layer, occurrence=occurrence, row_tokens=row_tokens,
        )
        if self._emit is None:
            return address
        fp = None
        if intervention is None:
            fp = tensor_fingerprint(tensor)
            info_before = {
                "stage": "computed",
                "fingerprint": fp,
                "dtype": self._dtype(tensor),
                "shape": list(shape),
            }
            info_after = {
                "stage": "recorded",
                "fingerprint": fp,
                "dtype": self._dtype(tensor),
                "shape": list(shape),
            }
            prov = {
                "before": info_before,
                "after": info_after,
                "changed": False,
                "applied": [],
                "hook": None,
            }
        else:
            prov = {
                "before": dict(intervention["before"]),
                "after": dict(intervention["after"]),
                "changed": bool(intervention.get("changed", False)),
                "applied": copy.deepcopy(list(intervention.get("applied", []))),
                "hook": intervention.get("hook"),
            }
            fp = prov["after"].get("fingerprint")
        token_uids = [r["token_uid"] for r in rows]
        positions = [r["position"] for r in rows]
        event: dict[str, Any] = {
            "schema": EVENT_SCHEMA,
            "version": EVENT_SCHEMA_VERSION,
            "address": address,
            "run": self.run,
            "branch": self.branch,
            "revision": self.revision,
            "compute_revision": self.compute_revision,
            "sequence": self.sequence,
            "phase": self.phase,
            "pass": self.pass_id,
            "batch": self.batch,
            "batch_size": self.batch_size,
            "token_uids": token_uids,
            "token_uid_range": [min(token_uids), max(token_uids)] if token_uids else [],
            "positions": positions,
            "slot": int(slot),
            "source_layer": int(source_layer),
            "operation": str(operation),
            "occurrence": int(occurrence),
            "input_parents": [p for p in input_parents if p],
            "dtype": self._dtype(tensor),
            "axes": axes_list,
            "shape": shape,
            "rows": rows,
            "intervention": prov,
            "fingerprint": prov["after"].get("fingerprint", fp),
            "details": json_safe(dict(details)) if details else {},
        }
        self._emit(event)
        return address


def example_event() -> dict[str, Any]:
    """Schema example (version 1) mirrored by frontend/src/flow/events.ts."""
    row0 = {
        "row": 0,
        "batch": 0,
        "token_index": 0,
        "token_uid": 11,
        "position": 0.0,
        "address": "v2:1:scores:s0:l1:o0:b0:u11:p0:7f3a9c2d1e4b5a60",
    }
    row1 = {
        "row": 1,
        "batch": 0,
        "token_index": 1,
        "token_uid": 14,
        "position": 1.0,
        "address": "v2:1:scores:s0:l1:o0:b0:u14:p1:2b8e6f0a4c9d1375",
    }
    return {
        "schema": EVENT_SCHEMA,
        "version": EVENT_SCHEMA_VERSION,
        "address": "v2b:5c1e0a9d7b3f2468c0de",
        "run": "run-1",
        "branch": 1,
        "revision": 4,
        "compute_revision": 2,
        "sequence": "seq-9f8e7d6c5b4a",
        "phase": "prefill",
        "pass": 3,
        "batch": 0,
        "batch_size": 1,
        "token_uids": [11, 14],
        "token_uid_range": [11, 14],
        "positions": [0.0, 1.0],
        "slot": 0,
        "source_layer": 1,
        "operation": "scores",
        "occurrence": 0,
        "input_parents": [
            "v2:1:q:s0:l1:o0:b0:u14:p1:0a1b2c3d4e5f6071",
            "v2:1:kv_expand_k:s0:l1:o0:b0:u14:p1:8e7d6c5b4a392817",
        ],
        "dtype": "float32",
        "axes": ["batch", "head", "query", "key"],
        "shape": [1, 4, 2, 2],
        "rows": [row0, row1],
        "intervention": {
            "before": {
                "stage": "pre_intervention",
                "fingerprint": "sha256:0123456789abcdef",
                "dtype": "float32",
                "shape": [1, 4, 2, 2],
            },
            "after": {
                "stage": "post_intervention",
                "fingerprint": "sha256:0123456789abcdef",
                "dtype": "float32",
                "shape": [1, 4, 2, 2],
            },
            "changed": False,
            "applied": [],
            "hook": "scores",
        },
        "fingerprint": "sha256:0123456789abcdef",
        "details": {"scale": 0.5},
    }
