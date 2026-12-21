"""Live-run control for the Glassbox v2 execution debugger.

One control session at a time owns mutation of the singleton ``Session``.  It
drives a staged :class:`lab.runner.PendingPass` one real operation at a time via
``PendingPass.step()`` (which takes the session RLock for one operation only),
never through ``PendingPass.run()`` (which holds the RLock for the whole drain).

The control plane adds:

* owner capabilities (issued once by ``start``),
* optimistic concurrency via ``expected_revision`` and an acknowledged ``cursor``,
* idempotent commands via ``command_id`` (a retry returns the stored result and
  never advances the pass twice),
* a serialized state machine: ready -> running -> paused -> complete, with
  pause_requested, cancelled, failed and expired branches,
* staged-pass cleanup on cancel/close/error/disconnect/lease expiry, and
* mutation exclusion for old v1 routes while a live run is owned.

Authoritative model math stays in Python; everything here is control metadata.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import history as H
from . import slices as Sl
from . import edits as E
from . import embeddings as Emb
from . import norms as Norm
from . import position as Pos
from . import qkv as Qkv
from . import scores as Sc
from . import mix as Mx
from . import mlp as Mlp
from . import readout as Readout
from . import sampling as Samp
from . import cache as CacheMod
from . import weights as WtMod
from . import surgery as SurgMod
from . import text as T
from . import volume as Vo
from . import attention3d as At
from . import geometry3d as Geom
from . import memory3d as Mem
from . import circuits as Cir
from . import search as Srch
from .history import Checkpoint, HistoryStore, ReplayError, ReplayRun
from .runner import ForwardStep, GenerationRunner, PendingPass, StageStep, StaleContinuationError

CONTROL_SCHEMA = "glassbox.v2.control"
CONTROL_VERSION = 1

READY = "ready"
RUNNING = "running"
PAUSE_REQUESTED = "pause_requested"
PAUSED = "paused"
COMPLETE = "complete"
CANCELLED = "cancelled"
FAILED = "failed"
EXPIRED = "expired"

ACTIVE_STATES = frozenset({READY, RUNNING, PAUSE_REQUESTED, PAUSED})
TERMINAL_STATES = frozenset({COMPLETE, CANCELLED, FAILED, EXPIRED})

STATE_VALUES = (READY, RUNNING, PAUSE_REQUESTED, PAUSED, COMPLETE, CANCELLED, FAILED, EXPIRED)

DEFAULT_LEASE_SECONDS = 30.0
DEFAULT_MAX_STEPS = 2048
MAX_MAX_STEPS = 16384


# --------------------------------------------------------------------- requests
class ControlModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ThresholdPredicate(ControlModel):
    metric: Literal["min", "max", "absmax", "mean"]
    op: Literal["gt", "gte", "lt", "lte", "eq"]
    value: float

    @field_validator("value")
    @classmethod
    def _finite_threshold(cls, v: float) -> float:
        if not math.isfinite(float(v)):
            raise ValueError("threshold value must be finite")
        return float(v)


class RankPredicate(ControlModel):
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte"]
    value: int = Field(ge=0, le=10_000_000)
    token_id: int | None = Field(default=None, ge=0, le=10_000_000)


class BreakpointPredicate(ControlModel):
    """Typed predicate over recorded event metadata; never an expression string."""

    phase: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=64)
    operation: str | None = Field(default=None, max_length=128)
    token_uid: int | None = Field(default=None, ge=0, le=10_000_000_000)
    source_layer: int | None = Field(default=None, ge=-1, le=100_000)
    slot: int | None = Field(default=None, ge=-1, le=100_000)
    head: int | None = Field(default=None, ge=0, le=100_000)
    occurrence: int | None = Field(default=None, ge=0, le=100_000)
    nonfinite: bool | None = None
    threshold: ThresholdPredicate | None = None
    rank: RankPredicate | None = None

    @field_validator("phase", "stage", "operation")
    @classmethod
    def _trim_strings(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    @model_validator(mode="after")
    def _nonempty(self):
        fields = (
            self.phase, self.stage, self.operation, self.token_uid, self.source_layer,
            self.slot, self.head, self.occurrence, self.nonfinite, self.threshold, self.rank,
        )
        if all(v is None for v in fields):
            raise ValueError("predicate requires at least one typed condition")
        return self

    def payload(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class StartRequest(ControlModel):
    command_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=0)
    lease_seconds: float | None = Field(default=None, gt=0, le=3600)
    prompt: str | None = Field(default=None, max_length=200000)
    prompt_mode: Literal["raw", "chat"] | None = None
    compose: dict[str, Any] | None = None
    template: dict[str, Any] | None = None
    generate: bool | None = None
    prefill: Literal["parallel", "serial"] = "parallel"
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    manual_tokens: list[int] | None = Field(default=None, max_length=4096)


class StatusRequest(ControlModel):
    control_id: str = Field(min_length=1, max_length=128)
    owner_capability: str = Field(min_length=1, max_length=256)
    expected_revision: int | None = None
    cursor: str | None = Field(default=None, max_length=256)
    command_id: str | None = Field(default=None, max_length=128)


class ControlRequest(ControlModel):
    control_id: str = Field(min_length=1, max_length=128)
    owner_capability: str = Field(min_length=1, max_length=256)
    command_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=0)
    cursor: str = Field(min_length=1, max_length=256)


class StepRequest(ControlRequest):
    pass


class SpanRef(ControlModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    source: str = Field(default="rendered", max_length=128)

    @model_validator(mode="after")
    def _check_span(self):
        if self.end < self.start:
            raise ValueError("span end must be >= start")
        return self


class RunUntilTarget(ControlModel):
    kind: Literal["complete", "operation", "word", "predicate"]
    operation: str | None = Field(default=None, max_length=128)
    slot: int | None = None
    source_layer: int | None = None
    occurrence: int | None = None
    phase: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=64)
    span: SpanRef | None = None
    predicate: BreakpointPredicate | None = None
    skip_current_once: bool = False

    @model_validator(mode="after")
    def _check_target(self):
        if self.kind == "operation":
            if not self.operation:
                raise ValueError("operation target requires a non-empty operation")
            if self.span is not None:
                raise ValueError("operation target takes no span")
            if self.predicate is not None:
                raise ValueError("operation target takes no predicate")
            if self.skip_current_once:
                raise ValueError("skip_current_once applies only to predicate targets")
        elif self.kind == "word":
            if self.span is None:
                raise ValueError("word target requires a span")
            if any(v is not None for v in (self.operation, self.slot, self.source_layer, self.occurrence, self.predicate)):
                raise ValueError("word target takes only span/phase/stage")
            if self.skip_current_once:
                raise ValueError("skip_current_once applies only to predicate targets")
        elif self.kind == "predicate":
            if self.predicate is None:
                raise ValueError("predicate target requires a predicate")
            if any(v is not None for v in (
                self.operation, self.slot, self.source_layer, self.occurrence,
                self.phase, self.stage, self.span,
            )):
                raise ValueError("predicate target takes no operation fields outside the predicate")
        else:
            if any(v is not None for v in (
                self.operation, self.slot, self.source_layer, self.occurrence,
                self.phase, self.stage, self.span, self.predicate,
            )):
                raise ValueError("complete target takes no operation fields")
            if self.skip_current_once:
                raise ValueError("skip_current_once applies only to predicate targets")
        return self


class RunUntilRequest(ControlRequest):
    until: RunUntilTarget
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_MAX_STEPS)


class PauseRequest(ControlRequest):
    pass


class CancelRequest(ControlRequest):
    pass


class CloseRequest(ControlRequest):
    pass


# ---------------------------------------------------------- history requests
class HistoryRequest(ControlModel):
    control_id: str = Field(min_length=1, max_length=128)
    owner_capability: str = Field(min_length=1, max_length=256)
    event_start: int | None = Field(default=None, ge=0)
    event_limit: int = Field(default=200, ge=1, le=500)


class SeekRequest(ControlRequest):
    event_index: int = Field(ge=0)


class BookmarkRequest(ControlRequest):
    op: Literal["add", "remove", "rename"]
    bookmark_id: str | None = Field(default=None, max_length=64)
    event_index: int | None = Field(default=None, ge=0)
    label: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def _check_bookmark(self):
        if self.op == "add" and self.event_index is None:
            raise ValueError("bookmark add requires event_index")
        if self.op in ("remove", "rename") and not self.bookmark_id:
            raise ValueError(f"bookmark {self.op} requires bookmark_id")
        if self.op == "rename" and self.label is None:
            raise ValueError("bookmark rename requires label")
        return self


class BreakpointRequest(ControlRequest):
    op: Literal["upsert", "delete", "toggle", "clear_hits", "skip_current"]
    breakpoint_id: str | None = Field(default=None, max_length=64)
    label: str | None = Field(default=None, max_length=80)
    timing: Literal["before", "after"] = "after"
    predicate: BreakpointPredicate | None = None
    enabled: bool = True
    skip_current_once: bool = True

    @model_validator(mode="after")
    def _check_breakpoint(self):
        if self.op == "upsert" and self.predicate is None:
            raise ValueError("breakpoint upsert requires a typed predicate")
        if self.op != "upsert" and not self.breakpoint_id:
            raise ValueError(f"breakpoint {self.op} requires breakpoint_id")
        return self


class BranchRequest(ControlRequest):
    event_index: int = Field(ge=0)
    name: str | None = Field(default=None, max_length=80)


class BranchResumeRequest(ControlModel):
    branch_id: str = Field(min_length=1, max_length=128)
    command_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=0)


# ---------------------------------------------------------- tensor slices (07)
class TensorAccessRequest(ControlModel):
    control_id: str = Field(min_length=1, max_length=128)
    owner_capability: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=0)
    cursor: str = Field(min_length=1, max_length=256)
    event_index: int = Field(ge=0, le=10_000_000)


class AxisSelectorRequest(ControlModel):
    axis: str = Field(min_length=1, max_length=64)
    index: int | None = Field(default=None, ge=-1_000_000_000, le=1_000_000_000)
    start: int | None = Field(default=None, ge=0, le=1_000_000_000)
    stop: int | None = Field(default=None, ge=0, le=1_000_000_000)
    stride: int = Field(default=1, ge=1, le=1_000_000_000)


class ReductionRequest(ControlModel):
    op: Literal["sum", "mean", "min", "max", "norm", "var", "std"]
    axes: list[str] | None = Field(default=None, max_length=64)


class TensorSelectionRequest(ControlModel):
    axes: list[AxisSelectorRequest] = Field(default_factory=list, max_length=64)
    transpose: list[str] | None = Field(default=None, max_length=64)
    reductions: list[ReductionRequest] = Field(default_factory=list, max_length=16)


class TensorSearchRequest(ControlModel):
    query: str = Field(min_length=1, max_length=256)
    mode: Literal["auto", "coordinate", "value"] = "auto"
    limit: int = Field(default=20, ge=1, le=200)
    tolerance: float | None = Field(default=None, ge=0, le=1_000_000_000)

    @field_validator("tolerance")
    @classmethod
    def _finite_tolerance(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(float(v)):
            raise ValueError("search tolerance must be finite")
        return None if v is None else float(v)


class TensorDescribeRequest(TensorAccessRequest):
    pass


class TensorSliceRequest(TensorAccessRequest):
    selection: TensorSelectionRequest | None = None
    offset: int = Field(default=0, ge=0, le=1_000_000_000_000)
    limit: int = Field(default=64, ge=1, le=1_000_000)
    search: TensorSearchRequest | None = None


class TensorChartDrillRequest(ControlModel):
    bin_index: int | None = Field(default=None, ge=0, le=1_000_000)
    group: Literal["nonfinite", "masked"] | None = None
    offset: int = Field(default=0, ge=0, le=1_000_000_000_000)
    limit: int = Field(default=64, ge=1, le=1_000_000)


class TensorChartTraceRequest(ControlModel):
    mode: Literal["axis"] = "axis"
    axis: str = Field(min_length=1, max_length=64)
    fixed: dict[str, int] = Field(default_factory=dict)


class TensorChartRequest(TensorAccessRequest):
    selection: TensorSelectionRequest | None = None
    kind: Literal["heatmap", "signed_bars", "histogram", "scatter", "line"] = "histogram"
    bins: int = Field(default=32, ge=1, le=128)
    bin_range: list[float] | None = Field(default=None, min_length=2, max_length=2)
    scale: Literal["linear", "log", "symlog"] = "linear"
    top_n: int = Field(default=0, ge=0, le=100_000)
    order: Literal["index", "abs_desc", "value_desc", "value_asc"] = "index"
    offset: int = Field(default=0, ge=0, le=1_000_000_000_000)
    limit: int | None = Field(default=None, ge=1, le=1_000_000)
    drill: TensorChartDrillRequest | None = None
    trace: TensorChartTraceRequest | None = None

    @field_validator("bin_range")
    @classmethod
    def _validate_bin_range(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 2:
            raise ValueError("bin_range must be [lo, hi]")
        lo, hi = float(v[0]), float(v[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or not (lo < hi):
            raise ValueError("bin_range must satisfy finite lo < hi")
        return [lo, hi]


# ------------------------------------------------ activation volume (24)
class VolumeAccessRequest(ControlModel):
    control_id: str = Field(min_length=1, max_length=128)
    owner_capability: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=0)
    cursor: str = Field(min_length=1, max_length=256)


class VolumeSpec(ControlModel):
    operation: str = Field(default="resid_post", min_length=1, max_length=128)
    slot: int | None = Field(default=None, ge=-1, le=100_000)
    feature_mode: Literal["exact", "statistic", "binned"] = "statistic"
    feature: int = Field(default=0, ge=0, le=10_000_000)
    bins: int = Field(default=8, ge=1, le=64)
    statistic: Literal["mean", "absmax", "min", "max", "rms", "l2"] = "mean"
    view: Literal["parent", "child", "delta"] = "parent"

    @field_validator("operation")
    @classmethod
    def _nonempty_operation(cls, v: str) -> str:
        v = str(v).strip()
        if not v:
            raise ValueError("operation must be non-empty")
        return v


class VolumeRequest(VolumeAccessRequest, VolumeSpec):
    pass


class VolumeGraphRequest(VolumeAccessRequest):
    slot: int | None = Field(default=None, ge=-1, le=100_000)
    operation: str | None = Field(default=None, max_length=128)


class VolumeScalarRequest(VolumeRequest):
    event_index: int | None = Field(default=None, ge=0, le=10_000_000)
    token_uid: int | None = Field(default=None, ge=0, le=1_000_000_000)
    token_index: int | None = Field(default=None, ge=0, le=1_000_000)
    bin_index: int = Field(default=0, ge=0, le=63)
    coord: list[int] | None = Field(default=None, max_length=16)


class VolumeCompareRequest(VolumeAccessRequest):
    a: VolumeSpec
    b: VolumeSpec


# ------------------------------------------------ attention 3D graph (25)
class Attention3DRequest(VolumeAccessRequest):
    slot: int | None = Field(default=None, ge=0, le=100_000)
    stack: Literal["heads", "slots"] = "heads"
    head: int = Field(default=0, ge=0, le=100_000)
    kv_group: int | None = Field(default=None, ge=0, le=100_000)
    surface: Literal["score", "mask", "probability", "contribution"] = "probability"
    dim: int = Field(default=0, ge=0, le=100_000)
    query: int | None = Field(default=None, ge=0, le=1_000_000)
    key: int | None = Field(default=None, ge=0, le=1_000_000)
    axis_mode: Literal["position", "uid"] = "position"
    top_n: int = Field(default=8, ge=0, le=64)
    compare_slot: int | None = Field(default=None, ge=0, le=100_000)
    query_start: int | None = Field(default=None, ge=0, le=1_000_000)
    query_count: int | None = Field(default=None, ge=1, le=1_000_000)
    key_start: int | None = Field(default=None, ge=0, le=1_000_000)
    key_count: int | None = Field(default=None, ge=1, le=1_000_000)


# -------------------------------------------- embedding geometry / residual paths (26)
class GeometrySpec(ControlModel):
    projection: Literal["raw", "pca", "random"] = "pca"
    raw_dims: list[int] | None = Field(default=None, max_length=3)
    seed: int = Field(default=0, ge=0, le=2_147_483_647)
    vocab_start: int = Field(default=0, ge=0, le=10_000_000)
    vocab_count: int = Field(default=320, ge=1, le=2000)
    vocab_ids: list[int] | None = Field(default=None, max_length=128)
    include_vocab: bool = True
    include_context: bool = True
    fit_sample: Literal["displayed", "vocab", "context"] = "displayed"
    basis_id: str | None = Field(default=None, max_length=128)
    lasso_ids: list[str] | None = Field(default=None, max_length=512)
    token_start: int | None = Field(default=None, ge=0, le=1_000_000)
    token_count: int | None = Field(default=None, ge=1, le=1_000_000)


class Geometry3DRequest(VolumeAccessRequest, GeometrySpec):
    pass


class Geometry3DBasisRequest(VolumeAccessRequest, GeometrySpec):
    action: Literal["fit", "reset"] = "fit"


class GeometryPointRef(ControlModel):
    kind: Literal["vocab", "embed", "resid_post", "embedding_row", "resid"] = "vocab"
    token_id: int | None = Field(default=None, ge=0, le=10_000_000)
    uid: int | None = Field(default=None, ge=0, le=1_000_000_000)
    slot: int | None = Field(default=None, ge=-1, le=100_000)


class Geometry3DNeighborsRequest(VolumeAccessRequest):
    point: GeometryPointRef
    k: int = Field(default=8, ge=1, le=64)
    space: Literal["vocab", "context"] = "vocab"


class Geometry3DDistanceRequest(VolumeAccessRequest):
    a: GeometryPointRef
    b: GeometryPointRef
    basis_id: str | None = Field(default=None, max_length=128)


class Geometry3DSearchRequest(VolumeAccessRequest):
    query: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=24, ge=1, le=64)


class Geometry3DEditPreviewRequest(VolumeAccessRequest):
    target: GeometryPointRef
    delta_projected: list[float] = Field(min_length=3, max_length=3)
    basis_id: str | None = Field(default=None, max_length=128)


class Geometry3DEditApplyRequest(ControlRequest):
    op: Literal["apply_edit", "undo", "reset"]
    params: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------ 3D cache/parameter storage (27)
class Memory3DRequest(VolumeAccessRequest):
    cache_layout: Literal["slot", "head", "position"] = "slot"
    address_mode: Literal["physical", "virtual"] = "physical"
    param_layout: Literal["tensor", "row", "column"] = "tensor"
    param_tiles: int = Field(default=8, ge=1, le=64)
    max_param_blocks: int = Field(default=1600, ge=1, le=20000)
    include_cache: bool = True
    include_params: bool = True


# ------------------------------------------- explicit patching/attribution experiments (28)
class CircuitJobStartRequest(VolumeAccessRequest):
    command_id: str | None = Field(default=None, max_length=128)
    experiment: dict[str, Any]
    max_runs: int | None = Field(default=None, ge=1, le=Cir.MAX_RUNS)


class CircuitJobRequest(VolumeAccessRequest):
    job_id: str = Field(min_length=1, max_length=128)


class CircuitJobResumeRequest(CircuitJobRequest):
    command_id: str | None = Field(default=None, max_length=128)


# ------------------------------------------------ stepped branch generation (29)
class SearchJobStartRequest(VolumeAccessRequest):
    command_id: str | None = Field(default=None, max_length=128)
    search: dict[str, Any] = Field(default_factory=dict)


class SearchJobRequest(VolumeAccessRequest):
    job_id: str = Field(min_length=1, max_length=128)


class SearchStepRequest(SearchJobRequest):
    command_id: str | None = Field(default=None, max_length=128)


class SearchPhaseRequest(SearchJobRequest):
    command_id: str | None = Field(default=None, max_length=128)
    action: Literal["next", "expand", "rank", "prune", "commit", "depth"] = "next"


class SearchConfigureRequest(SearchJobRequest):
    config: dict[str, Any] = Field(default_factory=dict)
    command_id: str | None = Field(default=None, max_length=128)


class SearchRestoreRequest(SearchJobRequest):
    node_id: str = Field(min_length=1, max_length=128)
    command_id: str | None = Field(default=None, max_length=128)


class SearchForkRequest(SearchJobRequest):
    node_id: str = Field(min_length=1, max_length=128)
    command_id: str | None = Field(default=None, max_length=128)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    lease_seconds: float | None = Field(default=None, gt=0, le=3600)


# ------------------------------------------------------- counterfactual edits (09)
class EditTargetFields(ControlModel):
    event_index: int = Field(ge=0, le=10_000_000)
    operation: str | None = Field(default=None, max_length=128)
    event_fingerprint: str = Field(min_length=1, max_length=256)
    phase: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=64)
    slot: int | None = Field(default=None, ge=-1, le=100_000)
    source_layer: int | None = Field(default=None, ge=-1, le=100_000)
    occurrence: int | None = Field(default=None, ge=0, le=100_000)
    address: str | None = Field(default=None, max_length=512)
    shape: list[int] | None = Field(default=None, max_length=16)
    axes: list[str] | None = Field(default=None, max_length=16)


class EditRequestBase(ControlRequest):
    event_index: int = Field(ge=0, le=10_000_000)
    operation: str | None = Field(default=None, max_length=128)
    event_fingerprint: str = Field(min_length=1, max_length=256)
    phase: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=64)
    slot: int | None = Field(default=None, ge=-1, le=100_000)
    source_layer: int | None = Field(default=None, ge=-1, le=100_000)
    occurrence: int | None = Field(default=None, ge=0, le=100_000)
    address: str | None = Field(default=None, max_length=512)
    shape: list[int] | None = Field(default=None, max_length=16)
    axes: list[str] | None = Field(default=None, max_length=16)
    selection: TensorSelectionRequest | None = None
    action: Literal["scalar", "slice", "multiply", "clamp", "zero", "noise", "paste", "restore"]
    params: dict[str, Any] = Field(default_factory=dict)
    timing: Literal["after", "before"] = "after"
    scope: Literal["one_shot", "persistent"] = "one_shot"


class EditPreviewRequest(EditRequestBase):
    pass


class EditApplyRequest(EditRequestBase):
    auto_run: bool = True


class EditUndoRequest(ControlRequest):
    pass


class EditRedoRequest(ControlRequest):
    pass


class EditResetRequest(ControlRequest):
    pass


class EditStepRequest(ControlRequest):
    pass


class EditRunRequest(ControlRequest):
    max_steps: int = Field(default=512, ge=1, le=16384)


# --------------------------------------------------------- text sandbox (10)
class TextPreviewRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class TextApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------ embedding workspace (11)
class EmbeddingPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class EmbeddingApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------- norm workspace (12)
class NormPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class NormApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class QkvPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class QkvApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class PositionPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class PositionApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class ScoresPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class ScoresApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class MixPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class MixApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class MlpPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class MlpApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class ReadoutPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class ReadoutApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class SamplingPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class SamplingApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class SamplingApplyNextRequest(ControlRequest):
    op: Literal["apply_next"] = "apply_next"
    params: dict[str, Any] = Field(default_factory=dict)


class SamplingRestoreLiveRequest(ControlRequest):
    op: Literal["restore_live"] = "restore_live"
    params: dict[str, Any] = Field(default_factory=dict)


class CachePreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class CacheApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class WeightsPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class WeightsApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class SurgeryPreviewRequest(ControlRequest):
    op: str = Field(default="inspect", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class SurgeryApplyRequest(ControlRequest):
    op: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------- helpers
@dataclass
class ControlResult:
    status: int
    body: dict[str, Any]


class ControlError(Exception):
    """Structured error raised by the v1 mutation guard (or endpoints)."""

    def __init__(self, status_code: int, code: str, message: str, recovery: dict | None = None):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.recovery = recovery or {}

    def body(self) -> dict[str, Any]:
        return error_body(self.status_code, self.code, self.message, self.recovery)


def error_body(status: int, code: str, message: str, recovery: dict[str, Any], *, command_id: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": CONTROL_SCHEMA,
        "version": CONTROL_VERSION,
        "ok": False,
        "detail": message,
        "error": {
            "code": code,
            "message": message,
            "status": int(status),
            "recovery": recovery,
        },
    }
    if command_id is not None:
        body["command"] = {"id": command_id, "replayed": False}
    return body


def canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def valid_actions_for(state: str, closed: bool = False) -> list[str]:
    if closed:
        return []
    if state in (READY, PAUSED):
        return ["step", "run_until", "cancel", "close"]
    if state == RUNNING:
        return ["pause", "cancel", "close"]
    if state == PAUSE_REQUESTED:
        return ["cancel", "close"]
    if state in TERMINAL_STATES:
        return ["close"]
    return []


def _default_recovery(rec: "ControlRecord") -> tuple[str, str | None, bool, str]:
    if rec.closed:
        return ("start_new", "closed", False, "Control is closed; start a new debug control for another run.")
    if rec.state == READY:
        return ("step_or_run_until", None, False, "Control is ready; step one operation or run until a target boundary.")
    if rec.state == PAUSED:
        if rec.stop_reason == "step_limit":
            return ("continue", "step_limit", True, "Bounded run paused at its step limit; continue with the acknowledged cursor.")
        return ("step_or_run_until", None, False, "Control is paused at the acknowledged boundary; step or run until a target.")
    if rec.state == RUNNING:
        return ("wait", "running", True, "A run-until command is executing; wait for it to pause or issue pause/cancel.")
    if rec.state == PAUSE_REQUESTED:
        return ("wait", "pause_requested", True, "Pause was requested; waiting for the next operation boundary.")
    if rec.state == COMPLETE:
        return ("start_new_or_close", "complete", False, "Pass completed and committed; close this control or start a new one.")
    if rec.state == CANCELLED:
        return ("start_new_or_close", rec.stop_reason or "cancelled", False, "Run was cancelled and staged effects were discarded; close or start a new control.")
    if rec.state == FAILED:
        reason = (rec.failure or {}).get("reason") or rec.stop_reason
        return ("start_new_or_close", reason, False, "Run failed and staged effects were discarded; close or start a new control.")
    if rec.state == EXPIRED:
        return ("start_new_or_close", "lease_expired", False, "Lease expired and the staged pass was discarded; start a new control or reuse v1.")
    return ("refresh", None, False, "")


@dataclass
class ControlRecord:
    id: str
    capability: str
    created_at: float
    lease_seconds: float
    lease_deadline: float
    revision: int
    compute_revision: int
    run_id: str = ""
    branch: int = 0
    sequence: str = ""
    pending: PendingPass | None = None
    run: GenerationRunner | None = None
    cursor_seq: int = 0
    state: str = READY
    boundary: dict[str, Any] | None = None
    step_count: int = 0
    n_pending: int = 0
    committed: bool = False
    pass_status: str = "paused"
    stop_reason: str | None = None
    failure: dict[str, Any] | None = None
    closed: bool = False
    running_command_id: str | None = None
    pause_command_id: str | None = None
    pause_fingerprint: str | None = None
    lease_timer: threading.Timer | None = None
    commands: "OrderedDict[str, tuple[str, ControlResult]]" = field(default_factory=OrderedDict)
    history: HistoryStore | None = None
    edit_workspace: "E.EditWorkspace | None" = None
    text_workspace: "T.TextWorkspace | None" = None
    embedding_workspace: "Emb.EmbeddingWorkspaceIsolated | None" = None
    norm_workspace: "Norm.NormWorkspaceIsolated | None" = None
    qkv_workspace: "Qkv.QkvWorkspaceIsolated | None" = None
    position_workspace: "Pos.PositionWorkspaceIsolated | None" = None
    scores_workspace: "Sc.ScoresWorkspaceIsolated | None" = None
    mix_workspace: "Mx.MixWorkspaceIsolated | None" = None
    mlp_workspace: "Mlp.MlpWorkspaceIsolated | None" = None
    readout_workspace: "Readout.ReadoutWorkspaceIsolated | None" = None
    sampling_workspace: "Samp.SamplingWorkspaceIsolated | None" = None
    sampling_live_original: dict[str, Any] | None = None
    sampling_live_meta: dict[str, Any] | None = None
    geometry_basis: dict[str, Any] | None = None
    geometry_workspace: "Geom.GeometryWorkspaceIsolated | None" = None
    weights_undo: list[dict[str, Any]] = field(default_factory=list)
    weights_redo: list[dict[str, Any]] = field(default_factory=list)
    weights_log: list[dict[str, Any]] = field(default_factory=list)
    weights_revision: int = 0
    weights_seq: int = 0
    surgery_undo: list[dict[str, Any]] = field(default_factory=list)
    surgery_redo: list[dict[str, Any]] = field(default_factory=list)
    surgery_log: list[dict[str, Any]] = field(default_factory=list)
    surgery_revision: int = 0
    surgery_seq: int = 0

    @property
    def cursor(self) -> str:
        return f"v1:c{self.cursor_seq}:r{self.revision}"


def _boundary_from_step(
    step: ForwardStep | Any | None,
    rec: ControlRecord,
    *,
    committed: bool,
    state: str,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if step is None:
        return None
    meta = meta or {}
    details = getattr(step, "details", None)
    if details is None and meta.get("details") is not None:
        details = meta.get("details")
    phase = meta.get("phase") or getattr(step, "phase", None)
    stage = meta.get("stage") or getattr(step, "stage", None)
    if stage is None and isinstance(details, dict):
        stage = details.get("stage")
    boundary = {
        "index": int(step.index),
        "operation": str(step.operation),
        "slot": int(step.slot),
        "source_layer": int(step.source_layer),
        "occurrence": int(step.occurrence),
        "address": step.address,
        "dtype": str(step.dtype),
        "axes": [str(a) for a in step.axes],
        "shape": [int(n) for n in step.shape],
        "steps": int(rec.step_count),
        "pending_tokens": int(rec.n_pending),
        "committed": bool(committed),
        "pass_status": rec.pass_status,
        "state": state,
    }
    if phase is not None:
        boundary["phase"] = str(phase)
    if stage is not None:
        boundary["stage"] = str(stage)
    if details is not None:
        boundary["details"] = copy.deepcopy(details)
    if "run_step" in meta:
        boundary["run_step"] = int(meta["run_step"])
    if rec.run is not None:
        boundary["next_stage"] = rec.run.next_stage
    if isinstance(meta.get("pass"), dict):
        boundary["pass"] = copy.deepcopy(meta["pass"])
    return boundary


def _matches_target(boundary: dict[str, Any] | None, target: RunUntilTarget) -> bool:
    if boundary is None or target.kind != "operation":
        return False
    if target.operation is not None and boundary.get("operation") != target.operation:
        return False
    if target.slot is not None and boundary.get("slot") != target.slot:
        return False
    if target.source_layer is not None and boundary.get("source_layer") != target.source_layer:
        return False
    if target.occurrence is not None and boundary.get("occurrence") != target.occurrence:
        return False
    if target.phase is not None and boundary.get("phase") != target.phase:
        return False
    if target.stage is not None:
        stage = boundary.get("stage")
        if stage is None and isinstance(boundary.get("details"), dict):
            stage = boundary["details"].get("stage")
        if stage != target.stage:
            return False
    return True


class ControlManager:
    """Coordinates one live debug control over a singleton Session."""

    def __init__(
        self,
        session: Any,
        *,
        default_lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_controls: int = 128,
        max_commands: int = 512,
        max_history_events: int = H.DEFAULT_MAX_EVENTS,
        max_checkpoints: int = H.DEFAULT_MAX_CHECKPOINTS,
        max_history_bytes: int = H.DEFAULT_MAX_BYTES,
        max_bookmarks: int = H.DEFAULT_MAX_BOOKMARKS,
        max_breakpoints: int = H.DEFAULT_MAX_BREAKPOINTS,
        max_branches: int = H.DEFAULT_MAX_BRANCHES,
        slice_budgets: Sl.SliceBudgets | None = None,
    ):
        self.s = session
        self.engine_budgets = slice_budgets or Sl.SliceBudgets()
        self._slice_engine = Sl.SliceEngine(self.engine_budgets)
        self.default_lease_seconds = float(default_lease_seconds)
        self.max_controls = int(max_controls)
        self.max_commands = int(max_commands)
        self.max_history_events = int(max_history_events)
        self.max_checkpoints = int(max_checkpoints)
        self.max_history_bytes = int(max_history_bytes)
        self.max_bookmarks = int(max_bookmarks)
        self.max_breakpoints = int(max_breakpoints)
        self.max_branches = int(max_branches)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._controls: "OrderedDict[str, ControlRecord]" = OrderedDict()
        self._active_id: str | None = None
        self._start_log: "OrderedDict[str, tuple[str, ControlResult]]" = OrderedDict()
        self._v1_seq = 0
        self._v1_active: set[int] = set()
        self._branches: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._branch_seq = 0
        self._branch_resume_log: "OrderedDict[str, tuple[str, ControlResult]]" = OrderedDict()
        self._circuit_jobs = Cir.CircuitJobManager(session, session.m, session.tok)
        self._search_jobs = Srch.SearchJobManager(session, session.m, session.tok)

    # ----------------------------------------------------------------- snapshots
    def _recovery_for(
        self,
        rec: ControlRecord | None,
        *,
        action: str,
        reason: str | None,
        retryable: bool,
        message: str,
        state: str | None = None,
        revision: int | None = None,
        session_revision: int | None = None,
        cursor: str | None = None,
        boundary: dict | None = None,
        valid_actions: list[str] | None = None,
    ) -> dict[str, Any]:
        if rec is not None:
            if state is None:
                state = rec.state
            if revision is None:
                revision = rec.revision
            if cursor is None:
                cursor = rec.cursor
            if boundary is None:
                boundary = rec.boundary
            if valid_actions is None:
                valid_actions = valid_actions_for(rec.state, rec.closed)
        if session_revision is None:
            session_revision = self.s.revision
        return {
            "action": action,
            "reason": reason,
            "retryable": bool(retryable),
            "message": message,
            "state": state,
            "revision": revision,
            "session_revision": session_revision,
            "model_revision": int(getattr(self.s, "model_revision", 0)),
            "cursor": cursor,
            "boundary": copy.deepcopy(boundary),
            "valid_actions": list(valid_actions or []),
            "closed": bool(rec.closed) if rec is not None else False,
        }

    def _snapshot_locked(
        self,
        rec: ControlRecord,
        *,
        command_id: str | None = None,
        replayed: bool = False,
        recovery_override: dict[str, Any] | None = None,
        include_capability: bool = False,
    ) -> dict[str, Any]:
        actions = valid_actions_for(rec.state, rec.closed)
        if recovery_override is not None:
            recovery = recovery_override
        else:
            action, reason, retryable, message = _default_recovery(rec)
            recovery = self._recovery_for(
                rec,
                action=action,
                reason=reason,
                retryable=retryable,
                message=message,
            )
        remaining_ms = 0
        if rec.state in ACTIVE_STATES and not rec.closed:
            remaining_ms = max(0, int((rec.lease_deadline - time.monotonic()) * 1000))
        body: dict[str, Any] = {
            "schema": CONTROL_SCHEMA,
            "version": CONTROL_VERSION,
            "ok": True,
            "control_id": rec.id,
            "state": rec.state,
            "revision": rec.revision,
            "session_revision": self.s.revision,
            "model_revision": int(getattr(self.s, "model_revision", 0)),
            "compute_revision": rec.compute_revision,
            "run_id": rec.run_id,
            "branch": rec.branch,
            "sequence": rec.sequence,
            "cursor": rec.cursor,
            "boundary": copy.deepcopy(rec.boundary),
            "valid_actions": list(actions),
            "pass": {
                "pending_tokens": int(rec.n_pending),
                "steps": int(rec.step_count),
                "committed": bool(rec.committed),
                "done": rec.state in TERMINAL_STATES,
                "status": rec.pass_status,
            },
            "run": rec.run.snapshot() if rec.run is not None else None,
            "closed": bool(rec.closed),
            "stop_reason": rec.stop_reason,
            "failure": copy.deepcopy(rec.failure),
            "lease": {
                "seconds": float(rec.lease_seconds),
                "remaining_ms": remaining_ms,
            },
            "recovery": recovery,
            "command": {"id": command_id, "replayed": bool(replayed)},
        }
        if include_capability:
            body["owner_capability"] = rec.capability
        history = rec.history
        if history is None:
            history = self._new_history_locked()
            rec.history = history
        body["history"] = history.summary(branches=self._branch_summaries_locked())
        body["edit"] = self._edit_summary_locked(rec)
        body["text"] = self._text_summary_locked(rec)
        body["embedding"] = self._embedding_summary_locked(rec)
        body["norm"] = self._norm_summary_locked(rec)
        body["qkv"] = self._qkv_summary_locked(rec)
        body["position"] = self._position_summary_locked(rec)
        body["scores"] = self._scores_summary_locked(rec)
        body["mix"] = self._mix_summary_locked(rec)
        body["mlp"] = self._mlp_summary_locked(rec)
        body["readout"] = self._readout_summary_locked(rec)
        body["sampling"] = self._sampling_summary_locked(rec)
        body["sampling_live"] = self._sampling_live_summary_locked(rec)
        body["cache"] = self._cache_summary_locked(rec)
        body["weights"] = self._weights_summary_locked(rec)
        body["surgery"] = self._surgery_summary_locked(rec)
        return body

    # ------------------------------------------------ embedding workspace (11)
    def _embedding_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control",
            "control_id": rec.id,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision),
            "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_embedding_workspace_locked(self, rec: ControlRecord) -> Emb.EmbeddingWorkspaceIsolated:
        compose = None
        if rec.run is not None:
            try:
                snap = rec.run.snapshot()
                prompt = (snap.get("prompt") or {}) if isinstance(snap, dict) else {}
                if isinstance(prompt.get("compose"), dict):
                    compose = copy.deepcopy(prompt["compose"])
            except Exception:
                compose = None
        if compose is None:
            with self.s.lock:
                compose = copy.deepcopy(self.s.compose)
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Emb.EmbeddingWorkspaceIsolated(
            control_id=rec.id, session=self.s, model=self.s.m, tok=self.s.tok,
            compose=compose, branch_key=branch_key,
        )

    def _embedding_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.embedding_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Emb.EMBEDDING_SCHEMA,
            "version": Emb.EMBEDDING_VERSION,
            "workspace_id": f"embedws-{rec.id}",
            "mode": "control_isolated_virtual",
            "active": False,
            "revision": 0,
            "seq": 0,
            "entries": [],
            "undo_count": 0,
            "virtual_rows": {},
            "virtual_occurrences": [],
            "parent": {**self._embedding_parent_locked(rec), "parent_untouched": True},
            "updated_at": None,
            "last_action": None,
            "labels": {
                "isolation": "no embedding workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control or session",
            },
        }

    def _embedding_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Emb.EmbeddingError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Emb.EMBEDDING_SCHEMA
        body["version"] = Emb.EMBEDDING_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _embedding_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Emb.EMBEDDING_SCHEMA
                err.body["version"] = Emb.EMBEDDING_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Emb.EMBEDDING_SCHEMA
                err.body["version"] = Emb.EMBEDDING_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._embedding_error_result_locked(
                rec, req, Emb._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            return rec, self._expired_error_locked(rec, req), fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._embedding_error_result_locked(
                rec, req, Emb._err("busy", "control is executing; pause before inspecting or previewing embeddings", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._embedding_error_result_locked(
                rec, req,
                Emb._err("invalid_transition", f"cannot inspect embeddings for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._embedding_error_result_locked(
                rec, req,
                Emb._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._embedding_error_result_locked(
                rec, req,
                Emb._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def embedding_preview(self, req: EmbeddingPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._embedding_auth_context_locked(req, "embedding_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.embedding_workspace
            if ws is None:
                ws = self._new_embedding_workspace_locked(rec)
                rec.embedding_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}))
            except Emb.EmbeddingError as exc:
                return self._embedding_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._embedding_error_result_locked(
                    rec, req,
                    Emb._err("failed", f"embedding preview failed: {type(exc).__name__}: {exc}", status=500, reason="embedding_preview_failed"),
                )
            body.update({
                "schema": Emb.EMBEDDING_SCHEMA,
                "version": Emb.EMBEDDING_VERSION,
                "ok": True,
                "control_id": rec.id,
                "revision": int(rec.revision),
                "cursor": rec.cursor,
                "run_id": rec.run_id,
                "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(),
                "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True,
                "explicit_commit_required": True,
                "isolated_workspace": True,
                "parent_untouched": True,
                "profile": self.s.tok.profile() if hasattr(self.s.tok, "profile") else {},
            })
            return ControlResult(200, body)

    def embedding_apply(self, req: EmbeddingApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "embedding_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "embedding_apply", fp_payload)
            if err is not None:
                err.body["schema"] = Emb.EMBEDDING_SCHEMA
                err.body["version"] = Emb.EMBEDDING_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._expired_error_locked(rec, req))
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("busy", "control is executing; pause before applying embedding workspace edits", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("invalid_transition", f"cannot edit embeddings for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            ws = rec.embedding_workspace
            if ws is None:
                ws = self._new_embedding_workspace_locked(rec)
                rec.embedding_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id)
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id)
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id)
                    else:
                        raise Emb._err("invalid_request", f"unknown control embedding apply op {op!r}", reason="unknown_op")
            except Emb.EmbeddingError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._embedding_error_result_locked(rec, req, Emb._err("failed", f"embedding apply failed: {type(exc).__name__}: {exc}", status=500, reason="embedding_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["embedding"] = ws.summary()
            body["embedding_result"] = {
                "schema": Emb.EMBEDDING_SCHEMA,
                "version": Emb.EMBEDDING_VERSION,
                "action": "embedding_apply",
                "accepted": True,
                "op": op,
                "parent_untouched": True,
                "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ---------------------------------------------------- norm workspace (12)
    def _norm_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _norm_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control",
            "control_id": rec.id,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision),
            "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_norm_workspace_locked(self, rec: ControlRecord) -> Norm.NormWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Norm.NormWorkspaceIsolated(
            control_id=rec.id, session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _norm_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.norm_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Norm.NORM_SCHEMA,
            "version": Norm.NORM_VERSION,
            "workspace_id": f"normws-{rec.id}",
            "mode": "control_isolated_virtual",
            "active": False,
            "revision": 0,
            "seq": 0,
            "entries": [],
            "undo_count": 0,
            "virtual_edits": {"gain_weights": {}, "eps_overrides": {}, "knobs": {}, "branches": {}},
            "parent": {**self._norm_parent_locked(rec), "parent_untouched": True},
            "updated_at": None,
            "last_action": None,
            "labels": {
                "isolation": "no norm workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control or session",
            },
        }

    def _norm_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Norm.NormError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Norm.NORM_SCHEMA
        body["version"] = Norm.NORM_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _norm_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Norm.NORM_SCHEMA
                err.body["version"] = Norm.NORM_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Norm.NORM_SCHEMA
                err.body["version"] = Norm.NORM_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._norm_error_result_locked(
                rec, req, Norm._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Norm.NORM_SCHEMA
            out.body["version"] = Norm.NORM_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._norm_error_result_locked(
                rec, req, Norm._err("busy", "control is executing; pause before inspecting or previewing norms", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._norm_error_result_locked(
                rec, req,
                Norm._err("invalid_transition", f"cannot inspect norms for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._norm_error_result_locked(
                rec, req,
                Norm._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._norm_error_result_locked(
                rec, req,
                Norm._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def norm_preview(self, req: NormPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._norm_auth_context_locked(req, "norm_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.norm_workspace
            if ws is None:
                ws = self._new_norm_workspace_locked(rec)
                rec.norm_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), history=rec.history, control=self._norm_control_context_locked(rec))
            except Norm.NormError as exc:
                return self._norm_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._norm_error_result_locked(
                    rec, req,
                    Norm._err("failed", f"norm preview failed: {type(exc).__name__}: {exc}", status=500, reason="norm_preview_failed"),
                )
            body.update({
                "schema": Norm.NORM_SCHEMA,
                "version": Norm.NORM_VERSION,
                "ok": True,
                "control_id": rec.id,
                "revision": int(rec.revision),
                "cursor": rec.cursor,
                "run_id": rec.run_id,
                "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(),
                "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True,
                "explicit_commit_required": True,
                "isolated_workspace": True,
                "parent_untouched": True,
                "control": self._norm_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def norm_apply(self, req: NormApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "norm_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._norm_auth_context_locked(req, "norm_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.norm_workspace
            if ws is None:
                ws = self._new_norm_workspace_locked(rec)
                rec.norm_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, history=rec.history, control=self._norm_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._norm_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._norm_control_context_locked(rec))
                    else:
                        raise Norm._err("invalid_request", f"unknown control norm apply op {op!r}", reason="unknown_op")
            except Norm.NormError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._norm_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._norm_error_result_locked(rec, req, Norm._err("failed", f"norm apply failed: {type(exc).__name__}: {exc}", status=500, reason="norm_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["norm"] = ws.summary()
            body["norm_result"] = {
                "schema": Norm.NORM_SCHEMA,
                "version": Norm.NORM_VERSION,
                "action": op,
                "accepted": True,
                "op": op,
                "parent_untouched": True,
                "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ---------------------------------------------------- qkv workspace (13)
    def _qkv_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _qkv_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_qkv_workspace_locked(self, rec: ControlRecord) -> Qkv.QkvWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Qkv.QkvWorkspaceIsolated(
            workspace_id=f"qkvws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _qkv_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.qkv_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Qkv.QKV_SCHEMA, "version": Qkv.QKV_VERSION,
            "workspace_id": f"qkvws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {"edits": [], "edit_count": 0},
            "parent": {**self._qkv_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no QKV workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control or session",
            },
        }

    def _qkv_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Qkv.QkvError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Qkv.QKV_SCHEMA
        body["version"] = Qkv.QKV_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _qkv_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Qkv.QKV_SCHEMA
                err.body["version"] = Qkv.QKV_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Qkv.QKV_SCHEMA
                err.body["version"] = Qkv.QKV_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._qkv_error_result_locked(
                rec, req, Qkv._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Qkv.QKV_SCHEMA
            out.body["version"] = Qkv.QKV_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._qkv_error_result_locked(
                rec, req, Qkv._err("busy", "control is executing; pause before inspecting or editing QKV projections", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._qkv_error_result_locked(
                rec, req,
                Qkv._err("invalid_transition", f"cannot inspect QKV projections for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._qkv_error_result_locked(
                rec, req,
                Qkv._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._qkv_error_result_locked(
                rec, req,
                Qkv._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def qkv_preview(self, req: QkvPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._qkv_auth_context_locked(req, "qkv_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.qkv_workspace
            if ws is None:
                ws = self._new_qkv_workspace_locked(rec)
                rec.qkv_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), history=rec.history, control=self._qkv_control_context_locked(rec))
            except Qkv.QkvError as exc:
                return self._qkv_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._qkv_error_result_locked(
                    rec, req,
                    Qkv._err("failed", f"qkv preview failed: {type(exc).__name__}: {exc}", status=500, reason="qkv_preview_failed"),
                )
            body.update({
                "schema": Qkv.QKV_SCHEMA, "version": Qkv.QKV_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._qkv_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def qkv_apply(self, req: QkvApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "qkv_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._qkv_auth_context_locked(req, "qkv_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.qkv_workspace
            if ws is None:
                ws = self._new_qkv_workspace_locked(rec)
                rec.qkv_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, history=rec.history, control=self._qkv_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, history=rec.history, control=self._qkv_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, history=rec.history, control=self._qkv_control_context_locked(rec))
                    else:
                        raise Qkv._err("invalid_request", f"unknown control qkv apply op {op!r}", reason="unknown_op")
            except Qkv.QkvError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._qkv_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._qkv_error_result_locked(rec, req, Qkv._err("failed", f"qkv apply failed: {type(exc).__name__}: {exc}", status=500, reason="qkv_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["qkv"] = ws.summary()
            body["qkv_result"] = {
                "schema": Qkv.QKV_SCHEMA, "version": Qkv.QKV_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # --------------------------------------------------- position workspace (14)
    def _position_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _position_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_position_workspace_locked(self, rec: ControlRecord) -> Pos.PositionWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Pos.PositionWorkspaceIsolated(
            workspace_id=f"posws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _position_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.position_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Pos.POSITION_SCHEMA, "version": Pos.POSITION_VERSION,
            "workspace_id": f"posws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {
                "pos_offset": None, "positions": {}, "rope_scale": None,
                "rope_theta": None, "use_rope": None, "override_count": 0,
            },
            "parent": {**self._position_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no position/RoPE workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control or session",
            },
        }

    def _position_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Pos.PositionError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Pos.POSITION_SCHEMA
        body["version"] = Pos.POSITION_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _position_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Pos.POSITION_SCHEMA
                err.body["version"] = Pos.POSITION_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Pos.POSITION_SCHEMA
                err.body["version"] = Pos.POSITION_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._position_error_result_locked(
                rec, req, Pos._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Pos.POSITION_SCHEMA
            out.body["version"] = Pos.POSITION_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._position_error_result_locked(
                rec, req,
                Pos._err("busy", "control is executing; pause before inspecting or editing positions/RoPE", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._position_error_result_locked(
                rec, req,
                Pos._err("invalid_transition", f"cannot inspect positions/RoPE for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._position_error_result_locked(
                rec, req,
                Pos._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._position_error_result_locked(
                rec, req,
                Pos._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def position_preview(self, req: PositionPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._position_auth_context_locked(req, "position_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.position_workspace
            if ws is None:
                ws = self._new_position_workspace_locked(rec)
                rec.position_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), control=self._position_control_context_locked(rec))
            except Pos.PositionError as exc:
                return self._position_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._position_error_result_locked(
                    rec, req,
                    Pos._err("failed", f"position preview failed: {type(exc).__name__}: {exc}", status=500, reason="position_preview_failed"),
                )
            body.update({
                "schema": Pos.POSITION_SCHEMA, "version": Pos.POSITION_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._position_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def position_apply(self, req: PositionApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "position_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._position_auth_context_locked(req, "position_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.position_workspace
            if ws is None:
                ws = self._new_position_workspace_locked(rec)
                rec.position_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=self._position_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._position_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._position_control_context_locked(rec))
                    else:
                        raise Pos._err("invalid_request", f"unknown control position apply op {op!r}", reason="unknown_op")
            except Pos.PositionError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._position_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._position_error_result_locked(rec, req, Pos._err("failed", f"position apply failed: {type(exc).__name__}: {exc}", status=500, reason="position_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["position_result"] = {
                "schema": Pos.POSITION_SCHEMA, "version": Pos.POSITION_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ---------------------------------------------------- scores workspace (15)
    def _scores_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _scores_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_scores_workspace_locked(self, rec: ControlRecord) -> Sc.ScoresWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Sc.ScoresWorkspaceIsolated(
            workspace_id=f"scoresws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _scores_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.scores_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Sc.SCORES_SCHEMA, "version": Sc.SCORES_VERSION,
            "workspace_id": f"scoresws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {
                "causal": None, "visibility": {}, "temperatures": [],
                "score_edits": [], "block_rules": [], "force_rules": [],
                "pattern_edits": [], "rule_count": 0, "override_count": 0,
            },
            "parent": {**self._scores_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no scores workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control, session or cache",
            },
        }

    def _scores_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Sc.ScoresError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Sc.SCORES_SCHEMA
        body["version"] = Sc.SCORES_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _scores_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Sc.SCORES_SCHEMA
                err.body["version"] = Sc.SCORES_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Sc.SCORES_SCHEMA
                err.body["version"] = Sc.SCORES_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._scores_error_result_locked(
                rec, req, Sc._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Sc.SCORES_SCHEMA
            out.body["version"] = Sc.SCORES_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._scores_error_result_locked(
                rec, req,
                Sc._err("busy", "control is executing; pause before inspecting or editing attention scores", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._scores_error_result_locked(
                rec, req,
                Sc._err("invalid_transition", f"cannot inspect attention scores for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._scores_error_result_locked(
                rec, req,
                Sc._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._scores_error_result_locked(
                rec, req,
                Sc._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def scores_preview(self, req: ScoresPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._scores_auth_context_locked(req, "scores_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.scores_workspace
            if ws is None:
                ws = self._new_scores_workspace_locked(rec)
                rec.scores_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), control=self._scores_control_context_locked(rec))
            except Sc.ScoresError as exc:
                return self._scores_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._scores_error_result_locked(
                    rec, req,
                    Sc._err("failed", f"scores preview failed: {type(exc).__name__}: {exc}", status=500, reason="scores_preview_failed"),
                )
            body.update({
                "schema": Sc.SCORES_SCHEMA, "version": Sc.SCORES_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._scores_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def scores_apply(self, req: ScoresApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "scores_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._scores_auth_context_locked(req, "scores_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.scores_workspace
            if ws is None:
                ws = self._new_scores_workspace_locked(rec)
                rec.scores_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=self._scores_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._scores_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._scores_control_context_locked(rec))
                    else:
                        raise Sc._err("invalid_request", f"unknown control scores apply op {op!r}", reason="unknown_op")
            except Sc.ScoresError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._scores_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._scores_error_result_locked(rec, req, Sc._err("failed", f"scores apply failed: {type(exc).__name__}: {exc}", status=500, reason="scores_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["scores_result"] = {
                "schema": Sc.SCORES_SCHEMA, "version": Sc.SCORES_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ mix workspace (16)
    def _mix_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _mix_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_mix_workspace_locked(self, rec: ControlRecord) -> Mx.MixWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Mx.MixWorkspaceIsolated(
            workspace_id=f"mixws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _mix_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.mix_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Mx.MIX_SCHEMA, "version": Mx.MIX_VERSION,
            "workspace_id": f"mixws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {"rules": [], "rule_count": 0, "kind_counts": {}, "anchors": []},
            "parent": {**self._mix_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no mix workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control, session or cache",
            },
        }

    def _mix_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Mx.MixError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Mx.MIX_SCHEMA
        body["version"] = Mx.MIX_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _mix_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Mx.MIX_SCHEMA
                err.body["version"] = Mx.MIX_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Mx.MIX_SCHEMA
                err.body["version"] = Mx.MIX_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._mix_error_result_locked(
                rec, req, Mx._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Mx.MIX_SCHEMA
            out.body["version"] = Mx.MIX_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._mix_error_result_locked(
                rec, req,
                Mx._err("busy", "control is executing; pause before inspecting or editing value transport", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._mix_error_result_locked(
                rec, req,
                Mx._err("invalid_transition", f"cannot inspect value transport for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._mix_error_result_locked(
                rec, req,
                Mx._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._mix_error_result_locked(
                rec, req,
                Mx._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def mix_preview(self, req: MixPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._mix_auth_context_locked(req, "mix_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.mix_workspace
            if ws is None:
                ws = self._new_mix_workspace_locked(rec)
                rec.mix_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), control=self._mix_control_context_locked(rec))
            except Mx.MixError as exc:
                return self._mix_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._mix_error_result_locked(
                    rec, req,
                    Mx._err("failed", f"mix preview failed: {type(exc).__name__}: {exc}", status=500, reason="mix_preview_failed"),
                )
            body.update({
                "schema": Mx.MIX_SCHEMA, "version": Mx.MIX_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._mix_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def mix_apply(self, req: MixApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "mix_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._mix_auth_context_locked(req, "mix_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.mix_workspace
            if ws is None:
                ws = self._new_mix_workspace_locked(rec)
                rec.mix_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=self._mix_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._mix_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._mix_control_context_locked(rec))
                    else:
                        raise Mx._err("invalid_request", f"unknown control mix apply op {op!r}", reason="unknown_op")
            except Mx.MixError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._mix_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._mix_error_result_locked(rec, req, Mx._err("failed", f"mix apply failed: {type(exc).__name__}: {exc}", status=500, reason="mix_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["mix_result"] = {
                "schema": Mx.MIX_SCHEMA, "version": Mx.MIX_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ mlp workspace (17)
    def _mlp_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _mlp_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_mlp_workspace_locked(self, rec: ControlRecord) -> Mlp.MlpWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Mlp.MlpWorkspaceIsolated(
            workspace_id=f"mlpws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _mlp_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.mlp_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Mlp.MLP_SCHEMA, "version": Mlp.MLP_VERSION,
            "workspace_id": f"mlpws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {"rules": [], "rule_count": 0, "channel_rule_count": 0, "knob_rule_count": 0, "kind_counts": {}, "anchors": []},
            "parent": {**self._mlp_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no MLP workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control, session or cache",
            },
        }

    def _mlp_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Mlp.MlpError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Mlp.MLP_SCHEMA
        body["version"] = Mlp.MLP_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _mlp_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Mlp.MLP_SCHEMA
                err.body["version"] = Mlp.MLP_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Mlp.MLP_SCHEMA
                err.body["version"] = Mlp.MLP_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._mlp_error_result_locked(
                rec, req, Mlp._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Mlp.MLP_SCHEMA
            out.body["version"] = Mlp.MLP_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._mlp_error_result_locked(
                rec, req,
                Mlp._err("busy", "control is executing; pause before inspecting or editing MLP neurons", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._mlp_error_result_locked(
                rec, req,
                Mlp._err("invalid_transition", f"cannot inspect MLP neurons for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._mlp_error_result_locked(
                rec, req,
                Mlp._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._mlp_error_result_locked(
                rec, req,
                Mlp._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def mlp_preview(self, req: MlpPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._mlp_auth_context_locked(req, "mlp_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.mlp_workspace
            if ws is None:
                ws = self._new_mlp_workspace_locked(rec)
                rec.mlp_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), control=self._mlp_control_context_locked(rec))
            except Mlp.MlpError as exc:
                return self._mlp_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._mlp_error_result_locked(
                    rec, req,
                    Mlp._err("failed", f"mlp preview failed: {type(exc).__name__}: {exc}", status=500, reason="mlp_preview_failed"),
                )
            body.update({
                "schema": Mlp.MLP_SCHEMA, "version": Mlp.MLP_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._mlp_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def mlp_apply(self, req: MlpApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "mlp_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._mlp_auth_context_locked(req, "mlp_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.mlp_workspace
            if ws is None:
                ws = self._new_mlp_workspace_locked(rec)
                rec.mlp_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=self._mlp_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._mlp_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._mlp_control_context_locked(rec))
                    else:
                        raise Mlp._err("invalid_request", f"unknown control mlp apply op {op!r}", reason="unknown_op")
            except Mlp.MlpError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._mlp_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._mlp_error_result_locked(rec, req, Mlp._err("failed", f"mlp apply failed: {type(exc).__name__}: {exc}", status=500, reason="mlp_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["mlp_result"] = {
                "schema": Mlp.MLP_SCHEMA, "version": Mlp.MLP_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ readout workspace (18)
    def _readout_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _readout_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_readout_workspace_locked(self, rec: ControlRecord) -> Readout.ReadoutWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return Readout.ReadoutWorkspaceIsolated(
            workspace_id=f"readoutws-{rec.id}", control_id=rec.id,
            session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
        )

    def _readout_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.readout_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Readout.READOUT_SCHEMA, "version": Readout.READOUT_VERSION,
            "workspace_id": f"readoutws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_edits": {
                "rules": [], "rule_count": 0, "kind_counts": {}, "hidden_rule_count": 0,
                "output_coeff_rule_count": 0, "logit_bias_rule_count": 0, "stages": [],
            },
            "parent": {**self._readout_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no readout workspace yet; first preview/apply creates an isolated virtual workspace that never mutates the live control, session, model or cache",
            },
        }

    def _readout_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Readout.ReadoutError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Readout.READOUT_SCHEMA
        body["version"] = Readout.READOUT_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _readout_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Readout.READOUT_SCHEMA
                err.body["version"] = Readout.READOUT_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Readout.READOUT_SCHEMA
                err.body["version"] = Readout.READOUT_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._readout_error_result_locked(
                rec, req, Readout._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Readout.READOUT_SCHEMA
            out.body["version"] = Readout.READOUT_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._readout_error_result_locked(
                rec, req,
                Readout._err("busy", "control is executing; pause before inspecting or editing the readout", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._readout_error_result_locked(
                rec, req,
                Readout._err("invalid_transition", f"cannot inspect the readout for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._readout_error_result_locked(
                rec, req,
                Readout._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._readout_error_result_locked(
                rec, req,
                Readout._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def readout_preview(self, req: ReadoutPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._readout_auth_context_locked(req, "readout_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.readout_workspace
            if ws is None:
                ws = self._new_readout_workspace_locked(rec)
                rec.readout_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(str(req.op), dict(req.params or {}), control=self._readout_control_context_locked(rec))
            except Readout.ReadoutError as exc:
                return self._readout_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._readout_error_result_locked(
                    rec, req,
                    Readout._err("failed", f"readout preview failed: {type(exc).__name__}: {exc}", status=500, reason="readout_preview_failed"),
                )
            body.update({
                "schema": Readout.READOUT_SCHEMA, "version": Readout.READOUT_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": self._readout_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def readout_apply(self, req: ReadoutApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "readout_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._readout_auth_context_locked(req, "readout_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.readout_workspace
            if ws is None:
                ws = self._new_readout_workspace_locked(rec)
                rec.readout_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=self._readout_control_context_locked(rec))
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=self._readout_control_context_locked(rec))
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=self._readout_control_context_locked(rec))
                    else:
                        raise Readout._err("invalid_request", f"unknown control readout apply op {op!r}", reason="unknown_op")
            except Readout.ReadoutError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._readout_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._readout_error_result_locked(rec, req, Readout._err("failed", f"readout apply failed: {type(exc).__name__}: {exc}", status=500, reason="readout_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["readout_result"] = {
                "schema": Readout.READOUT_SCHEMA, "version": Readout.READOUT_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ sampling workspace (19)
    def _sampling_control_context_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
        }

    def _sampling_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control", "control_id": rec.id, "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision), "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_sampling_workspace_locked(self, rec: ControlRecord) -> Samp.SamplingWorkspaceIsolated:
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        with self.s.lock:
            return Samp.SamplingWorkspaceIsolated(
                workspace_id=f"samplingws-{rec.id}", control_id=rec.id,
                session=self.s, model=self.s.m, tok=self.s.tok, branch_key=branch_key,
            )

    def _sampling_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.sampling_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": Samp.SAMPLING_SCHEMA, "version": Samp.SAMPLING_VERSION,
            "workspace_id": f"samplingws-{rec.id}", "mode": "control_isolated_virtual",
            "active": False, "revision": 0, "seq": 0, "entries": [], "undo_count": 0,
            "virtual_chain": None,
            "parent": {**self._sampling_parent_locked(rec), "parent_untouched": True},
            "updated_at": None, "last_action": None,
            "labels": {
                "isolation": "no sampling workspace yet; first preview/apply creates an isolated virtual sampling chain workspace that never mutates the live control, session, sampler, RNG, weights or cache",
            },
        }

    def _sampling_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: Samp.SamplingError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Samp.SAMPLING_SCHEMA
        body["version"] = Samp.SAMPLING_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _sampling_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Samp.SAMPLING_SCHEMA
                err.body["version"] = Samp.SAMPLING_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = Samp.SAMPLING_SCHEMA
                err.body["version"] = Samp.SAMPLING_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._sampling_error_result_locked(
                rec, req, Samp._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Samp.SAMPLING_SCHEMA
            out.body["version"] = Samp.SAMPLING_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._sampling_error_result_locked(
                rec, req,
                Samp._err("busy", "control is executing; pause before inspecting or editing sampling", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._sampling_error_result_locked(
                rec, req,
                Samp._err("invalid_transition", f"cannot inspect sampling for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._sampling_error_result_locked(
                rec, req,
                Samp._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._sampling_error_result_locked(
                rec, req,
                Samp._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def sampling_preview(self, req: SamplingPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._sampling_auth_context_locked(req, "sampling_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.sampling_workspace
            if ws is None:
                ws = self._new_sampling_workspace_locked(rec)
                rec.sampling_workspace = ws
            try:
                with self.s.lock:
                    body = ws.preview(
                        str(req.op), dict(req.params or {}),
                        control=self._sampling_control_context_locked(rec),
                        runtime={"runner": rec.run},
                    )
            except Samp.SamplingError as exc:
                return self._sampling_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._sampling_error_result_locked(
                    rec, req,
                    Samp._err("failed", f"sampling preview failed: {type(exc).__name__}: {exc}", status=500, reason="sampling_preview_failed"),
                )
            body.update({
                "schema": Samp.SAMPLING_SCHEMA, "version": Samp.SAMPLING_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(), "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "sampling_live": self._sampling_live_summary_locked(rec),
                "control": self._sampling_control_context_locked(rec),
            })
            return ControlResult(200, body)

    def sampling_apply(self, req: SamplingApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "sampling_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._sampling_auth_context_locked(req, "sampling_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            ws = rec.sampling_workspace
            if ws is None:
                ws = self._new_sampling_workspace_locked(rec)
                rec.sampling_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {})
            try:
                with self.s.lock:
                    runtime = {"runner": rec.run}
                    control = self._sampling_control_context_locked(rec)
                    if op in ("edit", "apply_edit"):
                        result = ws.apply_edit(dict(params), command_id=req.command_id, control=control, runtime=runtime)
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id, control=control, runtime=runtime)
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id, control=control, runtime=runtime)
                    else:
                        raise Samp._err("invalid_request", f"unknown control sampling apply op {op!r}", reason="unknown_op")
            except Samp.SamplingError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("failed", f"sampling apply failed: {type(exc).__name__}: {exc}", status=500, reason="sampling_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["sampling_result"] = {
                "schema": Samp.SAMPLING_SCHEMA, "version": Samp.SAMPLING_VERSION,
                "action": op, "accepted": True, "op": op,
                "parent_untouched": True, "isolated": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))


    # ------------------------------------------- live paused sampling guard (19)
    @staticmethod
    def _sampling_live_cfg_summary(cfg: Any) -> dict[str, Any]:
        c = dict(cfg or {})
        keys = (
            "mode", "temperature", "top_k", "top_p", "min_p", "typical_p",
            "repetition_penalty", "frequency_penalty", "presence_penalty", "penalty_window",
            "no_repeat_ngram", "xtc_probability", "xtc_threshold", "mirostat_tau", "mirostat_eta",
            "order", "seed", "ignore_eos",
        )
        out = {k: copy.deepcopy(c.get(k)) for k in keys if k in c}
        stops = c.get("stop_strings") or []
        out["stop_strings"] = copy.deepcopy(list(stops)[:8])
        out["stop_string_count"] = len(stops)
        return out

    def _sampling_live_boundary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        runner = rec.run
        state = str(rec.state)
        nxt = str(getattr(runner, "next_stage", "") or "") if runner is not None else ""
        pending_manual = None
        remaining_manual = 0
        sampler_pass = getattr(runner, "_sampler_pass", None) if runner is not None else None
        if runner is not None and not getattr(runner, "_legacy", False):
            mt = getattr(runner, "_manual_tokens", []) or []
            mi = int(getattr(runner, "_manual_idx", 0) or 0)
            remaining_manual = max(0, len(mt) - mi)
            if 0 <= mi < len(mt):
                try:
                    pending_manual = int(mt[mi])
                except Exception:
                    pending_manual = None
        base: dict[str, Any] = {
            "state": state,
            "next_stage": nxt,
            "stage": nxt,
            "effective_manual_next_id": pending_manual,
            "manual_tokens_remaining": int(remaining_manual),
            "sampler_pass_active": bool(sampler_pass is not None),
            "sample_stages_completed": int(getattr(sampler_pass, "stages_done", 0)) if sampler_pass is not None else 0,
            "history_event_index": int(rec.history.next_index) - 1 if rec.history is not None else None,
            "safe": False,
            "reason": None,
            "boundary_kind": "unavailable",
            "chain_restart": False,
            "restart_needed": True,
            "guidance": "start_new_or_restart",
            "message": "",
        }

        def out(**kw: Any) -> dict[str, Any]:
            d = dict(base)
            d.update(kw)
            return d

        if rec.closed:
            return out(reason="closed", message="Control is closed; start a new control to apply an edited sampling chain.", guidance="start_new")
        if state == EXPIRED:
            return out(reason="lease_expired", message="Control lease expired and staged work was discarded; start a new control.", guidance="start_new")
        if state in (CANCELLED, FAILED):
            return out(reason=f"state_{state}", message=f"Control is {state}; start a new control to use an edited sampling chain.", guidance="start_new")
        if state in (RUNNING, PAUSE_REQUESTED):
            return out(reason="control_running", message="Control is executing; wait until it pauses, then apply the edited chain for the next uncommitted decision.", guidance="wait_for_paused")
        if state == COMPLETE or (runner is not None and getattr(runner, "done", False)):
            return out(reason="control_complete", message="Control is complete and has no next uncommitted decision; start a new control or restart.", guidance="start_new_or_restart")
        if runner is None or getattr(runner, "_legacy", False):
            return out(reason="legacy_control_unsupported", message="This legacy pending-pass control has no generation loop to edit. Start a new control with a prompt and generation enabled.", guidance="start_new")
        if not bool(getattr(runner, "loop", False)):
            return out(reason="generation_not_enabled", message="This control was started without generation (prompt-only), so there is no next sampling decision. Start a new control with generation enabled.", guidance="start_new_or_restart")
        pending_pass = getattr(runner, "_pending", None)
        pending_draw = getattr(runner, "_pending_draw", None)
        pending_decode = getattr(runner, "_pending_decode", None)
        last_logits = getattr(runner, "_last_logits", None)
        if pending_pass is not None or nxt == "model":
            return out(
                reason="forward_pass_in_progress",
                message="A forward pass is currently staged at stage model. Finish stepping the forward pass to the pre-sampling boundary (or start a new control/restart); applying now would leave a staged forward pass that cannot be replayed truthfully.",
                guidance="step_to_pre_sampling_or_restart",
            )
        if pending_draw is not None or pending_decode is not None or nxt in ("decode", "append"):
            return out(
                reason="token_already_drawn",
                message="A token has already been drawn and is waiting for decode/append. Finish the current token, rewind to before the draw, or start a new control/restart before editing the next decision.",
                guidance="finish_current_token_or_rewind_or_restart",
            )
        if nxt == "stop":
            return out(
                reason="stop_check_pending",
                message="The appended token's stop check is still pending at stage stop. Step the stop check to the next pending_input boundary (then apply for the following decision), or rewind/start a new control.",
                guidance="step_stop_then_apply_or_restart",
            )
        if nxt in ("compose", "template", "encode", "pending_input"):
            return out(
                safe=True, reason=None, boundary_kind="pre_sampling", chain_restart=False, restart_needed=False,
                guidance="step_or_run",
                message=f"Safe pre-sampling boundary at stage {nxt}: the next forward pass and sampler chain have not started. Applying only installs the edited sampler chain and optional one-shot manual next ID; no RNG is consumed and no token is appended.",
            )
        if nxt == "sample":
            if last_logits is None:
                return out(
                    reason="logits_unavailable",
                    message="The sample stage has no retained logits for the uncommitted decision. Restart or start a new control to recreate the pre-sampling boundary.",
                    guidance="start_new_or_restart",
                )
            if sampler_pass is not None:
                return out(
                    safe=True, reason=None, boundary_kind="pre_sampling_chain_restart", chain_restart=True, restart_needed=False,
                    guidance="step_or_run",
                    message="Paused inside uncommitted cloned-RNG sampler stages before draw. Applying resets those uncommitted stages so the next Step/Run evaluates the edited chain from raw logits; no live RNG was consumed and no token was appended. Earlier stage events remain recorded before the sampling-edit event.",
                )
            return out(
                safe=True, reason=None, boundary_kind="pre_sampling", chain_restart=False, restart_needed=False,
                guidance="step_or_run",
                message="Safe pre-sampling boundary after the forward pass and before the first sampler stage. Applying installs the edited chain for the next Step/Run; no RNG is consumed and no token is appended.",
            )
        if nxt == "draw":
            if pending_draw is not None:
                return out(
                    reason="token_already_drawn",
                    message="A token has already been drawn and is waiting for decode/append. Finish the current token, rewind to before the draw, or start a new control/restart before editing the next decision.",
                    guidance="finish_current_token_or_rewind_or_restart",
                )
            if last_logits is None:
                return out(
                    reason="logits_unavailable",
                    message="The draw boundary has no retained logits for the uncommitted decision. Restart or start a new control to recreate the pre-sampling boundary.",
                    guidance="start_new_or_restart",
                )
            return out(
                safe=True, reason=None, boundary_kind="pre_draw_chain_restart", chain_restart=True, restart_needed=False,
                guidance="step_or_run",
                message="All sampler stages were evaluated on a cloned RNG state and the draw has not executed yet. Applying resets those uncommitted cloned-RNG stages so the next Step/Run evaluates the edited chain from raw logits before draw; no live RNG was consumed and no token was appended.",
            )
        return out(
            reason="unsupported_stage",
            message=f"Stage {nxt or 'unknown'} is not a safe pre-sampling boundary. Finish or rewind to compose/encode/pending_input or the pre-draw forward boundary, or start a new control/restart.",
            guidance="step_finish_or_restart",
        )

    def _sampling_live_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        boundary = self._sampling_live_boundary_locked(rec)
        meta = copy.deepcopy(rec.sampling_live_meta) if rec.sampling_live_meta is not None else None
        if meta is not None:
            meta["restorable"] = rec.sampling_live_original is not None
        return {
            "schema": Samp.SAMPLING_SCHEMA,
            "version": Samp.SAMPLING_VERSION,
            "boundary": boundary,
            "safe_pre_sampling_boundary": bool(boundary.get("safe")),
            "applied": meta is not None,
            "restorable": rec.sampling_live_original is not None,
            "last_applied": meta,
            "labels": {
                "live_action": "separate from isolated workspace previews/trials; apply_next mutates only the paused control's next uncommitted sampler decision on cloned preview evidence and installs the edited chain without consuming RNG or appending a token",
                "boundary": "supported safe boundaries are pre-sampling/compose/template/encode/pending_input or an uncommitted cloned-RNG sample chain before draw; if a token is already drawn, a forward pass is in flight, or stop check is pending, finish/step/rewind or start a new control as explained",
                "replay": "apply_next and restore_live record explicit sampling history events and post-event checkpoints containing the edited sampler state and runner state, so replay after the edit starts from the truthful edited checkpoint while earlier events keep their original state",
                "restore": "restore_live is available only until the control advances (step/run/seek/terminal); it restores the pre-edit sampler config/RNG/mu and manual queue and records a truthful restore event/checkpoint; an active uncommitted sample chain is normalized to rerun from its pre-sampling start",
            },
        }

    def _sampling_live_sampler_state_locked(self) -> dict[str, Any]:
        s = self.s
        return {
            "cfg": copy.deepcopy(s.sampler.cfg),
            "gen_state": s.sampler.gen.get_state().detach().clone(),
            "mu": float(s.sampler.mu),
        }

    @staticmethod
    def _sampling_live_clone_sampler_state(state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "cfg": copy.deepcopy(state.get("cfg")),
            "gen_state": state["gen_state"].detach().clone(),
            "mu": float(state.get("mu", 0.0)),
        }

    def _sampling_live_apply_sampler_state_locked(self, state: Mapping[str, Any]) -> None:
        s = self.s
        s.sampler.cfg = copy.deepcopy(state.get("cfg"))
        s.sampler.gen.set_state(state["gen_state"].detach().clone())
        s.sampler.mu = float(state.get("mu", 0.0))

    def _sampling_live_runner_state_locked(self, runner: GenerationRunner) -> dict[str, Any]:
        return {
            "manual_tokens": [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])],
            "manual_idx": int(getattr(runner, "_manual_idx", 0) or 0),
            "sampler_cfg": copy.deepcopy(getattr(runner, "_sampler_cfg", {}) or {}),
            "next_stage": str(getattr(runner, "_next_stage", "") or ""),
            "phase": str(getattr(runner, "_phase", "") or ""),
            "sample_plan": list(getattr(runner, "_sample_plan", []) or []),
            "sample_index": int(getattr(runner, "_sample_index", 0) or 0),
            "sampler_pass_active": bool(getattr(runner, "_sampler_pass", None) is not None),
        }

    def _sampling_live_restore_runner_state_locked(self, runner: GenerationRunner, state: Mapping[str, Any]) -> None:
        runner._manual_tokens = [int(x) for x in list(state.get("manual_tokens") or [])]
        runner._manual_idx = int(state.get("manual_idx", 0) or 0)
        runner._sampler_cfg = copy.deepcopy(state.get("sampler_cfg") or {})
        runner._next_stage = str(state.get("next_stage") or "pending_input")
        runner._phase = str(state.get("phase") or runner._next_stage)
        runner._sample_plan = list(state.get("sample_plan") or [])
        runner._sample_index = int(state.get("sample_index", 0) or 0)

    def _sampling_live_capture_original_locked(self, rec: ControlRecord, command_id: str, pre_sampler: Mapping[str, Any], pre_runner: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "sampler": self._sampling_live_clone_sampler_state(pre_sampler),
            "runner": copy.deepcopy(dict(pre_runner)),
            "cursor": rec.cursor,
            "history_event_index_before": int(rec.history.next_index) if rec.history is not None else 0,
            "command_id": str(command_id),
        }

    def _sampling_live_live_summary_locked(self, *, cfg: Mapping[str, Any], gen_digest: str | None, mu: float, manual_tokens: list[int], manual_idx: int, next_stage: str) -> dict[str, Any]:
        pending = None
        if 0 <= int(manual_idx) < len(manual_tokens):
            pending = int(manual_tokens[int(manual_idx)])
        return {
            "sampler_cfg": self._sampling_live_cfg_summary(cfg),
            "rng_state_digest": gen_digest,
            "mu": float(mu),
            "manual_tokens": [int(x) for x in manual_tokens],
            "manual_idx": int(manual_idx),
            "manual_tokens_remaining": max(0, len(manual_tokens) - int(manual_idx)),
            "effective_manual_next_id": pending,
            "next_stage": str(next_stage),
        }

    def _sampling_live_record_event_and_checkpoint_locked(
        self, rec: ControlRecord, operation: str, details: dict[str, Any],
    ) -> tuple[StageStep, dict[str, Any], Any, int]:
        history = rec.history
        if history is None:
            history = self._new_history_locked()
            rec.history = history
        runner = rec.run
        assert runner is not None
        step_obj = StageStep(
            index=int(getattr(runner, "steps", 0) or 0),
            operation=operation,
            phase="sample",
            stage=operation,
            details=copy.deepcopy(details),
        )
        event_index = int(history.next_index)
        ev = H.build_event(event_index, step_obj, runner=runner, session=self.s)
        added = history.add_event(ev)
        label = (
            f"Live sampling edit · event {added['index']} · next decision"
            if operation == "sampling_edit" else f"Live sampling restore · event {added['index']}"
        )
        cp = self._save_checkpoint_locked(
            rec,
            reason=operation,
            label=label,
            runner_state=H.capture_cycle_runner_state(runner, step_obj),
            event_index=int(history.next_index),
        )
        rec.boundary = _boundary_from_step(
            step_obj, rec, committed=bool(rec.committed), state=rec.state, meta=runner.boundary_meta(),
        )
        return step_obj, added, cp, event_index

    def sampling_apply_next(self, req: SamplingApplyNextRequest) -> ControlResult:
        fp_payload = {
            "action": "sampling_apply_next", "op": "apply_next",
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "sampling_apply_next", fp_payload)
            if err is not None:
                err.body["schema"] = Samp.SAMPLING_SCHEMA
                err.body["version"] = Samp.SAMPLING_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                out = self._expired_error_locked(rec, req)
                out.body["schema"] = Samp.SAMPLING_SCHEMA
                out.body["version"] = Samp.SAMPLING_VERSION
                return self._finish_result_locked(rec, req, canonical(fp_payload), out)
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("busy", "control is executing; pause before applying a sampling chain to the next decision", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("invalid_transition", f"cannot apply sampling for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            boundary = self._sampling_live_boundary_locked(rec)
            if not boundary.get("safe"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(
                    rec, req,
                    Samp._err("invalid_transition", str(boundary.get("message") or "sampling boundary unavailable"), status=409, reason=str(boundary.get("reason") or "boundary_unavailable"), boundary=copy.deepcopy(boundary), guidance=boundary.get("guidance"), restart_needed=bool(boundary.get("restart_needed"))),
                ))
            ws = rec.sampling_workspace
            if ws is None:
                ws = self._new_sampling_workspace_locked(rec)
                rec.sampling_workspace = ws
            try:
                with self.s.lock:
                    resolved = ws.resolve_live_candidate(
                        dict(req.params or {}),
                        control=self._sampling_control_context_locked(rec),
                        runtime={"runner": rec.run},
                    )
                    candidate = resolved["state"]
                    runner = rec.run
                    assert runner is not None
                    pre_sampler = self._sampling_live_sampler_state_locked()
                    pre_runner = self._sampling_live_runner_state_locked(runner)
                    pre_pass = getattr(runner, "_sampler_pass", None)
                    original_existing = rec.sampling_live_original
                    original = (
                        original_existing if original_existing is not None
                        else self._sampling_live_capture_original_locked(rec, req.command_id, pre_sampler, pre_runner)
                    )
                    before_live = self._sampling_live_live_summary_locked(
                        cfg=pre_sampler["cfg"], gen_digest=Samp.rng_digest(self.s.sampler.gen),
                        mu=pre_sampler["mu"], manual_tokens=pre_runner["manual_tokens"],
                        manual_idx=pre_runner["manual_idx"], next_stage=pre_runner["next_stage"],
                    )
                    session_rev_before = int(self.s.revision)
                    cache_version_before = int(self.s.cache.version)
                    ctx_ids_before = [int(t["id"]) for t in self.s.ctx]
                    ctx_len_before = len(self.s.ctx)
                    output_ids_before = list(runner._output_ids)
                    output_text_before = str(runner._output_text)
                    output_tokens_before = copy.deepcopy(runner._output_tokens)
                    generated_before = int(runner._generated_count)
                    history = rec.history
                    if history is None:
                        history = self._new_history_locked()
                        rec.history = history
                    hist_next_before = int(history.next_index)
                    added_event = None
                    chain_restarted_applied = False
                    pending_manual_after = None
                    cp = None
                    event_index = None
                    try:
                        # Install the edited chain on the live session sampler. A live-basis
                        # edit keeps the current generator state and adaptive mu untouched;
                        # a seed/reset edit installs a fresh deterministic seeded generator.
                        self.s.sampler.cfg = copy.deepcopy(candidate.cfg)
                        if candidate.rng_basis == "seed":
                            seed_val = candidate.cfg.get("seed")
                            if seed_val is None:
                                raise Samp._err("invalid_request", "seed is null; set an integer seed before applying a seeded chain", reason="seed_required", field="seed")
                            self.s.sampler.gen.manual_seed(int(seed_val))
                            self.s.sampler.mu = 2.0 * float(candidate.cfg.get("mirostat_tau", 5.0))
                        runner._sampler_cfg = copy.deepcopy(candidate.cfg)
                        # Reset only uncommitted cloned-RNG sampler stages; no RNG was consumed
                        # and no token has been appended at these safe boundaries.
                        if boundary.get("chain_restart"):
                            chain_restarted_applied = bool(pre_pass is not None or pre_runner.get("next_stage") == "draw")
                            runner._sampler_pass = None
                            runner._sample_plan = []
                            runner._sample_index = 0
                            if runner._next_stage == "draw":
                                runner._next_stage = "sample"
                                runner._phase = "sample"
                        # Manual next ID for the next uncommitted decision: one-shot, inserted at
                        # the current manual cursor. Superseding an unstepped prior live edit
                        # rebuilds the queue from the original pre-edit snapshot so manual picks
                        # do not stack.
                        if original_existing is not None:
                            base_tokens = list(original["runner"]["manual_tokens"])
                            base_idx = int(original["runner"]["manual_idx"])
                        else:
                            base_tokens = list(pre_runner["manual_tokens"])
                            base_idx = int(pre_runner["manual_idx"])
                        if candidate.next_id is not None:
                            base_tokens.insert(min(base_idx, len(base_tokens)), int(candidate.next_id))
                        runner._manual_tokens = base_tokens
                        runner._manual_idx = base_idx
                        if 0 <= runner._manual_idx < len(runner._manual_tokens):
                            pending_manual_after = int(runner._manual_tokens[runner._manual_idx])
                        live_digest_after = Samp.rng_digest(self.s.sampler.gen)
                        preview_obj = resolved.get("preview")
                        expected_basis = None
                        if isinstance(preview_obj, Mapping):
                            lt = preview_obj.get("live_target")
                            if isinstance(lt, Mapping):
                                expected_basis = lt.get("candidate_basis_state_digest")
                        basis_matches = None if expected_basis is None else bool(str(expected_basis) == str(live_digest_after))
                        if basis_matches is False:
                            raise RuntimeError(f"live RNG basis digest {live_digest_after} does not match isolated preview basis {expected_basis}")
                        if (
                            [int(t["id"]) for t in self.s.ctx] != ctx_ids_before
                            or int(self.s.revision) != session_rev_before
                            or int(self.s.cache.version) != cache_version_before
                            or list(runner._output_ids) != output_ids_before
                            or str(runner._output_text) != output_text_before
                            or copy.deepcopy(runner._output_tokens) != output_tokens_before
                            or int(runner._generated_count) != generated_before
                        ):
                            raise RuntimeError("live sampling edit unexpectedly changed context, cache, revision or output state")
                        after_live = self._sampling_live_live_summary_locked(
                            cfg=self.s.sampler.cfg, gen_digest=live_digest_after,
                            mu=self.s.sampler.mu, manual_tokens=list(runner._manual_tokens),
                            manual_idx=int(runner._manual_idx), next_stage=str(runner._next_stage),
                        )
                        edit_summary = copy.deepcopy(resolved.get("edit") or {})
                        event_details = {
                            "kind": "live_sampling_edit_for_next_decision",
                            "boundary_before": copy.deepcopy(boundary),
                            "edit": edit_summary,
                            "workspace_chain_next_id": candidate.next_id,
                            "workspace_rng_basis": candidate.rng_basis,
                            "workspace_revision_unchanged": int(ws.revision),
                            "live_before": copy.deepcopy(before_live),
                            "live_after": copy.deepcopy(after_live),
                            "sample_chain_restarted": bool(chain_restarted_applied),
                            "uncommitted_sampler_stages_reset": bool(boundary.get("chain_restart") and pre_pass is not None),
                            "live_rng_consumed": False,
                            "appended": False,
                            "context_unchanged": True,
                            "cache_unchanged": True,
                            "output_unchanged": True,
                            "session_revision_unchanged": True,
                            "command_id": req.command_id,
                        }
                        _, added_event, cp, event_index = self._sampling_live_record_event_and_checkpoint_locked(
                            rec, "sampling_edit", event_details,
                        )
                    except Exception:
                        try:
                            self._sampling_live_apply_sampler_state_locked(pre_sampler)
                        except Exception:
                            pass
                        try:
                            self._sampling_live_restore_runner_state_locked(runner, pre_runner)
                            runner._sampler_pass = pre_pass
                        except Exception:
                            pass
                        if added_event is not None:
                            try:
                                history.truncate_after(hist_next_before - 1, reason="sampling_apply_failed")
                            except Exception:
                                pass
                        raise
                    live_meta = {
                        "action": "apply_next",
                        "command_id": req.command_id,
                        "event_index": int(event_index),
                        "history_event_index": int(added_event["index"]),
                        "checkpoint_id": cp.id,
                        "checkpoint_event_index": int(cp.event_index),
                        "boundary_before": copy.deepcopy(boundary),
                        "boundary_kind": boundary.get("boundary_kind"),
                        "boundary_stage_before": pre_runner.get("next_stage"),
                        "next_stage_after": str(runner._next_stage),
                        "live_before": before_live,
                        "live_after": after_live,
                        "isolated_edit": edit_summary,
                        "workspace_chain_next_id": candidate.next_id,
                        "workspace_rng_basis": candidate.rng_basis,
                        "workspace_isolated_revision_unchanged": int(ws.revision),
                        "effective_manual_next_id": pending_manual_after,
                        "sample_chain_restarted": bool(chain_restarted_applied),
                        "uncommitted_sampler_stages_reset": bool(boundary.get("chain_restart") and pre_pass is not None),
                        "live_rng_consumed": False,
                        "appended": False,
                        "context_unchanged": True,
                        "cache_unchanged": True,
                        "output_unchanged": True,
                        "session_revision_unchanged": True,
                        "basis_matches_isolated_preview": basis_matches,
                        "preview_available": bool(resolved.get("preview") is not None),
                        "preview_unavailable": copy.deepcopy(resolved.get("preview_unavailable")),
                        "restored": False,
                    }
                    rec.sampling_live_original = original if original_existing is None else original_existing
                    rec.sampling_live_meta = live_meta
                    if rec.state in (READY, PAUSED):
                        rec.stop_reason = "sampling_edit"
                    self._renew_lease_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
                    body["sampling_apply_next"] = {
                        "schema": Samp.SAMPLING_SCHEMA,
                        "version": Samp.SAMPLING_VERSION,
                        "action": "apply_next",
                        "accepted": True,
                        "op": "apply_next",
                        "live_apply": copy.deepcopy(live_meta),
                        "preview": copy.deepcopy(resolved.get("preview")),
                        "preview_unavailable": copy.deepcopy(resolved.get("preview_unavailable")),
                        "edit": copy.deepcopy(resolved.get("edit")),
                        "isolated_preview": True,
                        "workspace_isolated": True,
                        "workspace_revision_unchanged": int(ws.revision),
                        "event_index": int(event_index),
                        "checkpoint_id": cp.id,
                        "restorable": True,
                        "replay": {
                            "truthful": True,
                            "checkpoint_id": cp.id,
                            "checkpoint_event_index": int(cp.event_index),
                            "edit_event_index": int(added_event["index"]),
                            "note": "an explicit sampling_edit event and post-event checkpoint capture the edited sampler config/RNG/mu and runner state; replay after this edit starts from this checkpoint while earlier events retain their original pre-edit state",
                        },
                        "guard": {
                            "owner_bound": True,
                            "expected_revision": int(req.expected_revision),
                            "expected_cursor": str(req.cursor),
                            "commit_cursor_after": rec.cursor,
                            "revision_unchanged": int(rec.revision),
                            "session_revision_unchanged": True,
                            "cache_version_unchanged": True,
                            "live_rng_consumed": False,
                            "mu_consumed": False,
                            "appended": False,
                            "context_unchanged": True,
                            "output_unchanged": True,
                            "boundary": copy.deepcopy(boundary),
                        },
                    }
                    body["control_id"] = rec.id
                    body["revision"] = rec.revision
                    body["cursor"] = rec.cursor
                    body["session_revision"] = self.s.revision
                    body["run_id"] = rec.run_id
                    body["branch"] = int(rec.branch if rec.branch is not None else 0)
                    body["session_sequence"] = self.s.sequence_fingerprint()
                    body["cache_version"] = int(self.s.cache.version)
                    return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))
            except Samp.SamplingError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("failed", f"live sampling apply failed atomically and rolled back: {type(exc).__name__}: {exc}", status=500, reason="sampling_apply_next_failed")))

    def sampling_restore_live(self, req: SamplingRestoreLiveRequest) -> ControlResult:
        fp_payload = {
            "action": "sampling_restore_live", "op": "restore_live",
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "sampling_restore_live", fp_payload)
            if err is not None:
                err.body["schema"] = Samp.SAMPLING_SCHEMA
                err.body["version"] = Samp.SAMPLING_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                out = self._expired_error_locked(rec, req)
                out.body["schema"] = Samp.SAMPLING_SCHEMA
                out.body["version"] = Samp.SAMPLING_VERSION
                return self._finish_result_locked(rec, req, canonical(fp_payload), out)
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("busy", "control is executing; pause before restoring the pre-edit live chain", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("invalid_transition", f"cannot restore sampling for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            original = rec.sampling_live_original
            if original is None or rec.run is None:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(
                    rec, req,
                    Samp._err(
                        "invalid_transition",
                        "No pre-edit live sampling chain remains restorable here; stepping/running/seeking or a terminal state clears the restore guard. Use seek/branch or start a new control/restart instead.",
                        status=409, reason="restore_unavailable", restorable=False,
                    ),
                ))
            runner = rec.run
            try:
                with self.s.lock:
                    pre_sampler = self._sampling_live_sampler_state_locked()
                    pre_runner = self._sampling_live_runner_state_locked(runner)
                    pre_pass = getattr(runner, "_sampler_pass", None)
                    before_live = self._sampling_live_live_summary_locked(
                        cfg=pre_sampler["cfg"], gen_digest=Samp.rng_digest(self.s.sampler.gen),
                        mu=pre_sampler["mu"], manual_tokens=pre_runner["manual_tokens"],
                        manual_idx=pre_runner["manual_idx"], next_stage=pre_runner["next_stage"],
                    )
                    session_rev_before = int(self.s.revision)
                    cache_version_before = int(self.s.cache.version)
                    ctx_ids_before = [int(t["id"]) for t in self.s.ctx]
                    output_ids_before = list(runner._output_ids)
                    output_text_before = str(runner._output_text)
                    output_tokens_before = copy.deepcopy(runner._output_tokens)
                    generated_before = int(runner._generated_count)
                    history = rec.history
                    if history is None:
                        history = self._new_history_locked()
                        rec.history = history
                    hist_next_before = int(history.next_index)
                    added_event = None
                    cp = None
                    event_index = None
                    chain_progress_reset = False
                    try:
                        self._sampling_live_apply_sampler_state_locked(original["sampler"])
                        runner._sampler_cfg = copy.deepcopy(original["runner"].get("sampler_cfg") or self.s.sampler.cfg)
                        runner._manual_tokens = [int(x) for x in list(original["runner"].get("manual_tokens") or [])]
                        runner._manual_idx = int(original["runner"].get("manual_idx", 0) or 0)
                        orig_next = str(original["runner"].get("next_stage") or "")
                        if orig_next in ("sample", "draw"):
                            chain_progress_reset = bool(original["runner"].get("sampler_pass_active") or orig_next == "draw")
                            runner._next_stage = "sample"
                            runner._phase = "sample"
                            runner._sampler_pass = None
                            runner._sample_plan = []
                            runner._sample_index = 0
                        else:
                            runner._next_stage = orig_next
                            runner._phase = str(original["runner"].get("phase") or orig_next)
                        if (
                            [int(t["id"]) for t in self.s.ctx] != ctx_ids_before
                            or int(self.s.revision) != session_rev_before
                            or int(self.s.cache.version) != cache_version_before
                            or list(runner._output_ids) != output_ids_before
                            or str(runner._output_text) != output_text_before
                            or copy.deepcopy(runner._output_tokens) != output_tokens_before
                            or int(runner._generated_count) != generated_before
                        ):
                            raise RuntimeError("live sampling restore unexpectedly changed context, cache, revision or output state")
                        after_live = self._sampling_live_live_summary_locked(
                            cfg=self.s.sampler.cfg, gen_digest=Samp.rng_digest(self.s.sampler.gen),
                            mu=self.s.sampler.mu, manual_tokens=list(runner._manual_tokens),
                            manual_idx=int(runner._manual_idx), next_stage=str(runner._next_stage),
                        )
                        event_details = {
                            "kind": "live_sampling_restore",
                            "live_before": copy.deepcopy(before_live),
                            "live_after": copy.deepcopy(after_live),
                            "restored_to_cursor": original.get("cursor"),
                            "restored_command_id": original.get("command_id"),
                            "sample_chain_progress_reset": bool(chain_progress_reset),
                            "live_rng_consumed": False,
                            "appended": False,
                            "context_unchanged": True,
                            "cache_unchanged": True,
                            "output_unchanged": True,
                            "session_revision_unchanged": True,
                            "command_id": req.command_id,
                        }
                        _, added_event, cp, event_index = self._sampling_live_record_event_and_checkpoint_locked(
                            rec, "sampling_restore", event_details,
                        )
                    except Exception:
                        try:
                            self._sampling_live_apply_sampler_state_locked(pre_sampler)
                        except Exception:
                            pass
                        try:
                            self._sampling_live_restore_runner_state_locked(runner, pre_runner)
                            runner._sampler_pass = pre_pass
                        except Exception:
                            pass
                        if added_event is not None:
                            try:
                                history.truncate_after(hist_next_before - 1, reason="sampling_restore_failed")
                            except Exception:
                                pass
                        raise
                    rec.sampling_live_original = None
                    rec.sampling_live_meta = None
                    if rec.state in (READY, PAUSED):
                        rec.stop_reason = "sampling_restore"
                    self._renew_lease_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
                    body["sampling_restore_live"] = {
                        "schema": Samp.SAMPLING_SCHEMA,
                        "version": Samp.SAMPLING_VERSION,
                        "action": "restore_live",
                        "accepted": True,
                        "op": "restore_live",
                        "reverted": {
                            "restored": True,
                            "sample_chain_progress_reset": bool(chain_progress_reset),
                            "restored_command_id": original.get("command_id"),
                            "restored_from_cursor": original.get("cursor"),
                            "restored_event_index": int(event_index),
                            "restored_checkpoint_id": cp.id,
                        },
                        "live_after": copy.deepcopy(after_live),
                        "live_before": copy.deepcopy(before_live),
                        "live_rng_consumed": False,
                        "appended": False,
                        "context_unchanged": True,
                        "cache_unchanged": True,
                        "output_unchanged": True,
                        "replay": {
                            "truthful": True,
                            "checkpoint_id": cp.id,
                            "checkpoint_event_index": int(cp.event_index),
                            "restore_event_index": int(added_event["index"]),
                            "note": "an explicit sampling_restore event and post-event checkpoint capture the restored sampler state and runner state; replay after restore starts from this checkpoint",
                        },
                    }
                    body["control_id"] = rec.id
                    body["revision"] = rec.revision
                    body["cursor"] = rec.cursor
                    body["session_revision"] = self.s.revision
                    body["run_id"] = rec.run_id
                    body["branch"] = int(rec.branch if rec.branch is not None else 0)
                    body["session_sequence"] = self.s.sequence_fingerprint()
                    body["cache_version"] = int(self.s.cache.version)
                    return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))
            except Samp.SamplingError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._sampling_error_result_locked(rec, req, Samp._err("failed", f"live sampling restore failed atomically and rolled back: {type(exc).__name__}: {exc}", status=500, reason="sampling_restore_live_failed")))

    # -------------------------------------------------- text sandbox summary (10)
    def _text_parent_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return {
            "kind": "control",
            "control_id": rec.id,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_revision": int(rec.revision),
            "session_sequence": rec.sequence,
            "current_session_revision": int(self.s.revision),
            "stale_parent_revision": bool(int(rec.revision) != int(self.s.revision)),
        }

    def _new_text_workspace_locked(self, rec: ControlRecord) -> T.TextWorkspace:
        compose = None
        if rec.run is not None:
            try:
                snap = rec.run.snapshot()
                prompt = (snap.get("prompt") or {}) if isinstance(snap, dict) else {}
                if isinstance(prompt.get("compose"), dict):
                    compose = copy.deepcopy(prompt["compose"])
            except Exception:
                compose = None
        if compose is None:
            with self.s.lock:
                compose = copy.deepcopy(self.s.compose)
        branch_key = f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}"
        return T.TextWorkspace(
            workspace_id=f"textws-{rec.id}",
            compose=compose,
            tok=self.s.tok,
            model_vocab_size=int(getattr(self.s.m, "V", getattr(self.s.tok, "size", 0))),
            parent=self._text_parent_locked(rec),
            branch_key=branch_key,
        )

    def _text_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        ws = rec.text_workspace
        if ws is not None:
            summary = ws.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(self.s.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(self.s.revision))
            return summary
        return {
            "schema": T.TEXT_SCHEMA,
            "version": T.TEXT_VERSION,
            "workspace_id": f"textws-{rec.id}",
            "initialized": False,
            "active": False,
            "revision": 0,
            "seq": 0,
            "branch_key": f"control:{rec.id}:branch:{int(rec.branch if rec.branch is not None else 0)}",
            "parent": self._text_parent_locked(rec),
            "compose": None,
            "special_policy": "installed",
            "merge_overrides": [],
            "token_overrides": [],
            "undo_count": 0,
            "redo_count": 0,
            "updated_at": None,
            "last_action": None,
            "labels": {
                "sandbox": "no text sandbox workspace initialized yet; create lazily on first preview/apply",
                "branch": "workspace will be bound to this control/branch; edits are isolated from the parent control run",
            },
        }

    def _text_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: T.TextError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 404:
            action, retryable = "start_new", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = T.TEXT_SCHEMA
        body["version"] = T.TEXT_VERSION
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _text_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = T.TEXT_SCHEMA
                err.body["version"] = T.TEXT_VERSION
                return None, err, ""
            replay = None
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = T.TEXT_SCHEMA
                err.body["version"] = T.TEXT_VERSION
                return None, err, ""
            fp = canonical(payload)
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._text_error_result_locked(
                rec, req, T._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            return rec, self._expired_error_locked(rec, req), fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._text_error_result_locked(
                rec, req, T._err("busy", "control is executing; pause before previewing or applying text sandbox changes", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._text_error_result_locked(
                rec, req,
                T._err("invalid_transition", f"cannot use text sandbox on a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._text_error_result_locked(
                rec, req,
                T._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._text_error_result_locked(
                rec, req,
                T._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        return rec, None, fp

    def _text_session_matches_locked(self, rec: ControlRecord, inspection: Mapping[str, Any]) -> bool:
        if rec.branch != self.s.branch:
            return False
        with self.s.lock:
            ids = [int(t["id"]) for t in self.s.ctx]
            return ids == [int(x) for x in inspection.get("ids", [])]

    def text_preview(self, req: TextPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._text_auth_context_locked(req, "text_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            ws = rec.text_workspace
            if ws is None:
                ws = self._new_text_workspace_locked(rec)
                rec.text_workspace = ws
            try:
                current = ws.inspection()
                matches = self._text_session_matches_locked(rec, current)
                pv = ws.preview(self.s.tok, str(req.op), dict(req.params or {}), session=self.s, session_matches_baseline=matches)
            except T.TextError as exc:
                return self._text_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._text_error_result_locked(
                    rec, req,
                    T._err("failed", f"text preview failed: {type(exc).__name__}: {exc}", status=500, reason="text_preview_failed"),
                )
            pv.update({
                "schema": T.TEXT_SCHEMA,
                "version": T.TEXT_VERSION,
                "ok": True,
                "control_id": rec.id,
                "revision": int(rec.revision),
                "cursor": rec.cursor,
                "run_id": rec.run_id,
                "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": ws.summary(),
                "workspace_id": ws.workspace_id,
                "workspace_revision": int(ws.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True,
                "explicit_commit_required": True,
                "profile": self.s.tok.profile() if hasattr(self.s.tok, "profile") else {},
            })
            return ControlResult(200, pv)

    def text_apply(self, req: TextApplyRequest) -> ControlResult:
        fp_payload = self._text_payload("text_apply", req)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "text_apply", fp_payload)
            if err is not None:
                err.body["schema"] = T.TEXT_SCHEMA
                err.body["version"] = T.TEXT_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._expired_error_locked(rec, req))
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("busy", "control is executing; pause before applying text sandbox changes", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("invalid_transition", f"cannot use text sandbox on a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            ws = rec.text_workspace
            if ws is None:
                ws = self._new_text_workspace_locked(rec)
                rec.text_workspace = ws
            op = str(req.op or "").strip().lower()
            if op == "apply_to_context":
                return self._finish_result_locked(
                    rec, req, canonical(fp_payload),
                    self._text_error_result_locked(
                        rec, req,
                        T._err(
                            "invalid_request",
                            "control text sandbox edits stay isolated from the control run; use apply to context only on a v1 branch",
                            reason="control_workspace_isolated",
                        ),
                    ),
                )
            try:
                current = ws.inspection()
                matches = self._text_session_matches_locked(rec, current)
                result = ws.apply(self.s.tok, op, dict(req.params or {}), session=self.s, session_matches_baseline=matches)
            except T.TextError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, exc))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._text_error_result_locked(rec, req, T._err("failed", f"text sandbox apply failed: {type(exc).__name__}: {exc}", status=500, reason="text_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["text"] = ws.summary()
            body["text_result"] = {
                "schema": T.TEXT_SCHEMA,
                "version": T.TEXT_VERSION,
                "action": "text_apply",
                "accepted": True,
                "op": op,
                "parent_untouched": True,
                "workspace": ws.summary(),
                **{k: v for k, v in result.items() if k not in ("schema", "version", "ok", "workspace")},
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    def _text_payload(self, action: str, req: Any) -> dict[str, Any]:
        return {
            "action": action,
            "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
        }

    def _edit_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        if rec.edit_workspace is not None:
            summary = rec.edit_workspace.summary()
            parent = summary.setdefault("parent", {})
            parent["current_session_revision"] = int(rec.revision)
            parent["stale_parent_revision"] = bool(int(parent.get("session_revision", rec.revision)) != int(rec.revision))
            return summary
        return {
            "schema": E.EDIT_SCHEMA,
            "version": E.EDIT_VERSION,
            "workspace_id": f"editws-{rec.id}",
            "active": False,
            "parent": {
                "control_id": rec.id,
                "run_id": rec.run_id,
                "branch": rec.branch,
                "session_revision": rec.revision,
                "current_session_revision": rec.revision,
                "stale_parent_revision": False,
                "untouched": True,
            },
            "edits": [],
            "undo_count": 0,
            "redo_count": 0,
            "next_order": 1,
            "child": None,
            "comparison": None,
            "updated_at": None,
            "last_action": None,
        }

    def _release_edit_workspace_locked(self, rec: ControlRecord) -> None:
        ws = rec.edit_workspace
        rec.edit_workspace = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        nws = rec.norm_workspace
        rec.norm_workspace = None
        if nws is not None:
            try:
                nws.state = Norm.NormState()
                nws.entries.clear()
                nws.undo_stack.clear()
            except Exception:
                pass
        qws = rec.qkv_workspace
        rec.qkv_workspace = None
        if qws is not None:
            try:
                qws.state = Qkv.QkvState()
                qws.entries.clear()
                qws.undo_stack.clear()
            except Exception:
                pass
        pws = rec.position_workspace
        rec.position_workspace = None
        if pws is not None:
            try:
                pws.state = Pos.PositionState()
                pws.entries.clear()
                pws.undo_stack.clear()
            except Exception:
                pass
        sws = rec.scores_workspace
        rec.scores_workspace = None
        if sws is not None:
            try:
                sws.state = Sc.ScoresState()
                sws.entries.clear()
                sws.undo_stack.clear()
            except Exception:
                pass
        mws = rec.mix_workspace
        rec.mix_workspace = None
        if mws is not None:
            try:
                mws.state = Mx.MixState()
                mws.entries.clear()
                mws.undo_stack.clear()
            except Exception:
                pass
        mlws = rec.mlp_workspace
        rec.mlp_workspace = None
        if mlws is not None:
            try:
                mlws.state = Mlp.MlpState()
                mlws.entries.clear()
                mlws.undo_stack.clear()
            except Exception:
                pass
        rws = rec.readout_workspace
        rec.readout_workspace = None
        if rws is not None:
            try:
                rws.state = Readout.ReadoutState()
                rws.entries.clear()
                rws.undo_stack.clear()
            except Exception:
                pass
        sws = rec.sampling_workspace
        rec.sampling_workspace = None
        if sws is not None:
            try:
                sws.state = Samp.SamplingState.from_live(self.s)
                sws.entries.clear()
                sws.undo_stack.clear()
            except Exception:
                pass
        rec.sampling_live_original = None
        rec.sampling_live_meta = None

    # ---------------------------------------------------------- history helpers
    def _new_history_locked(self) -> HistoryStore:
        return HistoryStore(
            max_events=self.max_history_events,
            max_checkpoints=self.max_checkpoints,
            max_bytes=self.max_history_bytes,
            max_bookmarks=self.max_bookmarks,
            max_breakpoints=self.max_breakpoints,
        )

    def _branch_summaries_locked(self) -> list[dict[str, Any]]:
        out = []
        for br in self._branches.values():
            out.append({
                "id": br["id"],
                "name": br["name"],
                "parent_control_id": br.get("parent_control_id"),
                "parent_branch_id": br.get("parent_branch_id"),
                "parent_event_index": br.get("parent_event_index"),
                "event_index": br.get("event_index"),
                "created_at": br.get("created_at"),
                "bytes": br.get("bytes", 0),
                "lineage": copy.deepcopy(br.get("lineage", [])),
                "fingerprints": copy.deepcopy(br.get("fingerprints", {})),
                "resumed_control_id": br.get("resumed_control_id"),
            })
        return out

    def _trim_branches_locked(self) -> None:
        while len(self._branches) > self.max_branches:
            self._branches.popitem(last=False)

    def _record_event_locked(self, rec: ControlRecord, step_obj: Any) -> dict[str, Any] | None:
        if step_obj is None or rec.run is None:
            return None
        history = rec.history
        if history is None:
            history = self._new_history_locked()
            rec.history = history
        meta = rec.run.boundary_meta() if rec.run is not None else {}
        ev = H.build_event(int(history.next_index), step_obj, runner=rec.run, session=self.s, meta=meta)
        return history.add_event(ev)

    def _save_checkpoint_locked(
        self,
        rec: ControlRecord,
        *,
        reason: str,
        label: str,
        runner_state: dict[str, Any],
        event_index: int | None = None,
    ) -> Checkpoint:
        history = rec.history
        assert history is not None
        snap = H.session_snapshot(self.s)
        fps = H.envelope_fingerprints(self.s, self.s.m, self.s.tok)
        cp = Checkpoint(
            id="",
            event_index=int(history.next_index if event_index is None else event_index),
            step_index=int(rec.run.steps) if rec.run is not None else 0,
            reason=reason,
            label=label,
            created_at=time.time(),
            snapshot=snap,
            runner_state=copy.deepcopy(runner_state),
            fingerprints=fps,
            bytes=H.snapshot_bytes(snap),
            weight_names=H.model_weight_names(self.s.m),
        )
        history.add_checkpoint(cp)
        return cp

    def _maybe_cycle_checkpoint_locked(self, rec: ControlRecord, step_obj: Any) -> Checkpoint | None:
        runner = rec.run
        history = rec.history
        if runner is None or history is None or step_obj is None:
            return None
        if getattr(runner, "_legacy", False):
            return None
        if runner.status != "paused" or runner.done:
            return None
        if runner.next_stage != "pending_input":
            return None
        if any(int(cp.event_index) == int(history.next_index) for cp in history.checkpoints):
            return None
        state = H.capture_cycle_runner_state(runner, step_obj)
        return self._save_checkpoint_locked(
            rec,
            reason="cycle",
            label=f"Cycle after {getattr(step_obj, 'operation', '?')} · event {int(history.next_index) - 1}",
            runner_state=state,
            event_index=int(history.next_index),
        )

    def _rank_query_token_ids_locked(self, rec: ControlRecord, target_pred: Mapping[str, Any] | None = None) -> list[int]:
        ids: set[int] = set()
        history = rec.history
        if history is not None:
            for rule in history.breakpoints:
                if not rule.get("enabled", True):
                    continue
                pred = rule.get("predicate")
                rk = pred.get("rank") if isinstance(pred, Mapping) else None
                if isinstance(rk, Mapping) and rk.get("token_id") is not None:
                    try:
                        ids.add(int(rk["token_id"]))
                    except Exception:
                        pass
        if isinstance(target_pred, Mapping):
            rk = target_pred.get("rank")
            if isinstance(rk, Mapping) and rk.get("token_id") is not None:
                try:
                    ids.add(int(rk["token_id"]))
                except Exception:
                    pass
        return sorted(ids)

    def _make_step_probe_locked(self, rec: ControlRecord, target_pred: Mapping[str, Any] | None = None):
        """Evaluate exact requested-token ranks at the live logits boundary only.

        The probe reads the predicate token ids at boundary time and returns
        only per-token rank metadata; tensors are never retained in history.
        """
        from .events import logits_rank_queries

        def probe(operation: str, tensor: Any, info: Mapping[str, Any] | None = None):
            if str(operation) != "logits":
                return None
            axes = tuple(info.get("axes") or ()) if isinstance(info, Mapping) else ()
            if axes and "vocab" not in axes:
                return None
            token_ids = self._rank_query_token_ids_locked(rec, target_pred)
            if not token_ids:
                return None
            try:
                probes = logits_rank_queries(tensor, token_ids)
            except Exception:
                return None
            return probes or None

        return probe

    def _record_selection_rank_unavailable_locked(
        self, rec: ControlRecord, event: Mapping[str, Any] | None, ev: Mapping[str, Any]
    ) -> None:
        if rec.history is None:
            return
        unavail = copy.deepcopy(list(ev.get("unavailable") or []))
        if not unavail:
            return
        reason = str(unavail[0].get("reason") or "rank_unavailable")
        rec.history.last_rank_unavailable = {
            "source": "selection",
            "event_index": int(event.get("index", -1)) if event is not None else -1,
            "operation": event.get("operation") if event is not None else None,
            "phase": event.get("phase") if event is not None else None,
            "stage": event.get("stage") if event is not None else None,
            "unavailable": unavail,
            "reason": reason,
            "message": (
                f"Rank unavailable for recorded event #{int(event.get('index', -1)) if event is not None else -1} "
                f"({event.get('operation') if event is not None else '?'}): {reason}. "
                "No exact rank is stored for that token/event; it was not treated as a match."
            ),
            "at": time.time(),
        }

    def _sync_boundary_after_step_locked(
        self,
        rec: ControlRecord,
        step_obj: Any,
        *,
        state: str,
        committed: bool | None = None,
    ) -> dict[str, Any] | None:
        meta = rec.run.boundary_meta() if rec.run is not None else {}
        return _boundary_from_step(
            step_obj,
            rec,
            committed=bool(rec.committed if committed is None else committed),
            state=state,
            meta=meta,
        )

    def _record_error_locked(
        self,
        rec: ControlRecord,
        status: int,
        code: str,
        message: str,
        *,
        action: str = "refresh_and_retry",
        reason: str | None = None,
        retryable: bool = False,
        command_id: str | None = None,
        recovery_message: str | None = None,
    ) -> ControlResult:
        recovery = self._recovery_for(
            rec,
            action=action,
            reason=reason,
            retryable=retryable,
            message=recovery_message or message,
        )
        body = error_body(status, code, message, recovery, command_id=command_id)
        return ControlResult(int(status), body)

    def _generic_error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        action: str,
        reason: str | None,
        retryable: bool,
        recovery_message: str | None = None,
        command_id: str | None = None,
        state: str | None = None,
        revision: int | None = None,
        cursor: str | None = None,
        valid_actions: list[str] | None = None,
    ) -> ControlResult:
        recovery = self._recovery_for(
            None,
            action=action,
            reason=reason,
            retryable=retryable,
            message=recovery_message or message,
            state=state,
            revision=revision,
            cursor=cursor,
            valid_actions=valid_actions if valid_actions is not None else [],
        )
        return ControlResult(int(status), error_body(status, code, message, recovery, command_id=command_id))

    # ----------------------------------------------------- weights workspace (21)
    def _weights_stale_logits_guard_locked(self, rec: ControlRecord) -> dict[str, Any] | None:
        """Reject live weights edits when retained pre-edit logits would be sampled as current."""
        runner = rec.run
        if runner is None or getattr(runner, "_legacy", False):
            return None
        nxt = str(getattr(runner, "next_stage", "") or "")
        last_logits = getattr(runner, "_last_logits", None)
        sampler_pass = getattr(runner, "_sampler_pass", None)
        pending_draw = getattr(runner, "_pending_draw", None)
        retained = bool(isinstance(last_logits, torch.Tensor) and last_logits.numel() > 0)
        unsafe = (
            nxt in ("sample", "draw")
            or sampler_pass is not None
            or pending_draw is not None
            or (retained and nxt not in ("pending_input", "compose", "template", "encode", ""))
        )
        if not unsafe:
            return None
        message = (
            f"Cannot apply a live weights edit at stage {nxt!r}: the forward pass retained logits computed with the pre-edit weights"
            + (" and a sampler continuation is already in progress" if sampler_pass is not None else "")
            + ". Sampling or drawing now would silently use stale pre-edit logits as if they came from the edited weights. "
            "Step through draw/append to the next forward boundary (pending_input), or cancel/restart, so logits are recomputed from the correct context under the edited weights."
        )
        return {
            "stage": nxt,
            "reason": "stale_pre_edit_logits",
            "retained_logits_present": retained,
            "sampler_in_progress": bool(sampler_pass is not None),
            "pending_draw": bool(pending_draw is not None),
            "message": message,
            "guidance": "step_to_pending_input_or_restart",
            "recompute_required": True,
            "recommended_action": "step_or_run to the next pending_input/forward boundary, or cancel and restart",
        }

    def _weights_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        branch = int(rec.branch if rec.branch is not None else 0)
        guard = self._weights_stale_logits_guard_locked(rec)
        return {
            "schema": WtMod.WEIGHTS_SCHEMA,
            "version": WtMod.WEIGHTS_VERSION,
            "workspace_id": f"weights-control-{rec.id}-branch-{branch}",
            "mode": "control_live_weights",
            "branch_key": f"control:{rec.id}:branch:{branch}",
            "active": True,
            "revision": int(rec.weights_revision),
            "seq": int(rec.weights_seq),
            "entries": copy.deepcopy(rec.weights_log[-32:]),
            "undo_count": len(rec.weights_undo),
            "redo_count": len(rec.weights_redo),
            "last_action": rec.weights_log[-1]["action"] if rec.weights_log else None,
            "session_revision": int(self.s.revision),
            "compute_revision": int(self.s.compute_revision),
            "model_version": int(getattr(self.s.m, "version", 0)),
            "cache_version": int(self.s.cache.version),
            "cache_bytes": int(self.s.cache.nbytes()),
            "cache_slots": len(self.s.cache.meta),
            "modified_count": len(self.s.m.modified),
            "boundary": self._cache_live_boundary_locked(rec),
            "edit_safety": {
                "stage": str(getattr(rec.run, "next_stage", "") or "") if rec.run is not None else None,
                "stale_pre_edit_logits": bool(guard is not None),
                "recompute_required": bool(guard is not None),
                "guidance": guard.get("guidance") if guard else None,
                "message": guard.get("message") if guard else None,
                "safe_to_apply_weights": bool(guard is None and self._cache_live_boundary_locked(rec).get("safe")),
            },
            "labels": {
                "isolation": "weights inspect/preview is computed on isolated lightweight clones and never mutates live control, session, model, cache or RNG; apply is explicit and atomic",
                "undo": "up to 16 reversible patches per control branch are tracked with exact tensor snapshots; undo/redo re-invalidates KVCache and records a weights_edit event + checkpoint",
                "replay": "weights_edit checkpoints capture post-edit model fingerprints; older checkpoints become stale-replay-invalidated after any weight change",
                "pre_draw_safety": "live weights edits are rejected at pre-draw/sample stages where retained logits were computed with pre-edit weights; finish draw or restart so logits are recomputed instead of silently sampling stale logits",
            },
        }

    def _weights_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: WtMod.WeightsError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = WtMod.WEIGHTS_SCHEMA
        body["version"] = WtMod.WEIGHTS_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _weights_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action, "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = WtMod.WEIGHTS_SCHEMA
                err.body["version"] = WtMod.WEIGHTS_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = WtMod.WEIGHTS_SCHEMA
                err.body["version"] = WtMod.WEIGHTS_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._weights_error_result_locked(rec, req, WtMod._err("invalid_transition", "control is closed", status=409, reason="closed")), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = WtMod.WEIGHTS_SCHEMA
            out.body["version"] = WtMod.WEIGHTS_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._weights_error_result_locked(rec, req, WtMod._err("busy", "control is executing; pause before inspecting or editing weights", status=409, reason="control_running")), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._weights_error_result_locked(rec, req, WtMod._err("invalid_transition", f"cannot inspect weights for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._weights_error_result_locked(rec, req, WtMod._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._weights_error_result_locked(rec, req, WtMod._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        return rec, None, fp

    def weights_preview(self, req: WeightsPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._weights_auth_context_locked(req, "weights_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            op = str(req.op or "inspect").strip().lower()
            params = copy.deepcopy(dict(req.params or {}))
            try:
                with self.s.lock:
                    if op in ("inspect", "state"):
                        body = WtMod.inspect_weights(self.s, self.s.m, self.s.tok, params)
                    else:
                        inner, inner_params = op, params
                        if op in ("preview", "apply", "patch", "edit"):
                            inner = str(params.get("op") or params.get("kind") or "").strip().lower()
                            inner_params = {k: v for k, v in params.items() if k not in ("op", "kind")}
                        if not inner:
                            raise WtMod._err("invalid_request", "weights preview requires params.op for a patch operation", reason="missing_patch_op")
                        if inner not in WtMod.PATCH_OPS and WtMod.OP_ALIASES.get(inner) not in WtMod.PATCH_OPS:
                            if op in ("inspect", "state"):
                                raise WtMod._err("invalid_request", f"unknown weights op {inner!r}", reason="unknown_op")
                            raise WtMod._err("invalid_request", f"operation {inner!r} is not previewable as a weights patch", reason="preview_only_op")
                        probe_text = inner_params.get("probe_text")
                        include_model = inner_params.get("include_model", True)
                        body = WtMod.preview_patch(
                            self.s, self.s.m, self.s.tok, inner, inner_params,
                            probe_text=probe_text, measure=bool(include_model),
                        )
            except WtMod.WeightsError as exc:
                return self._weights_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._weights_error_result_locked(rec, req, WtMod._err("failed", f"weights preview failed: {type(exc).__name__}: {exc}", status=500, reason="weights_preview_failed"))
            body.update({
                "schema": WtMod.WEIGHTS_SCHEMA, "version": WtMod.WEIGHTS_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": self._weights_summary_locked(rec),
                "workspace_revision": int(rec.weights_revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "model_version": int(getattr(self.s.m, "version", 0)),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "weights_live": self._weights_summary_locked(rec),
                "control": {
                    "control_id": rec.id, "run_id": rec.run_id,
                    "branch": int(rec.branch if rec.branch is not None else 0),
                    "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
                },
            })
            return ControlResult(200, body)

    def weights_apply(self, req: WeightsApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "weights_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._weights_auth_context_locked(req, "weights_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            guard = self._weights_stale_logits_guard_locked(rec)
            if guard is not None:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._weights_error_result_locked(
                    rec, req,
                    WtMod._err(
                        "invalid_transition", str(guard.get("message") or "pre-edit logits are stale at this boundary"),
                        status=409, reason="stale_pre_edit_logits",
                        stage=guard.get("stage"), guidance=guard.get("guidance"),
                        recompute_required=True, retained_logits_present=bool(guard.get("retained_logits_present")),
                        sampler_in_progress=bool(guard.get("sampler_in_progress")),
                        recommended_action=guard.get("recommended_action"),
                    ),
                ))
            boundary = self._cache_live_boundary_locked(rec)
            if not boundary.get("safe"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._weights_error_result_locked(
                    rec, req,
                    WtMod._err("invalid_transition", str(boundary.get("message") or "weights boundary unavailable"), status=409, reason=str(boundary.get("reason") or "boundary_unavailable"), boundary=copy.deepcopy(boundary), guidance=boundary.get("guidance")),
                ))
            op = str(req.op or "").strip().lower()
            params = copy.deepcopy(dict(req.params or {}))
            if op in ("undo", "redo"):
                stack = rec.weights_undo if op == "undo" else rec.weights_redo
                if not stack:
                    return self._finish_result_locked(rec, req, canonical(fp_payload), self._weights_error_result_locked(
                        rec, req,
                        WtMod._err("invalid_transition", f"nothing to {op} in weights workspace", status=409, reason=f"{op}_empty"),
                    ))
            runner = rec.run
            assert runner is not None
            history = rec.history
            if history is None:
                history = self._new_history_locked()
                rec.history = history
            hist_next_before = int(history.next_index)
            added_event = None
            cp = None
            with self.s.lock:
                ctx_before = [copy.deepcopy(t) for t in self.s.ctx]
                last_logits_before = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                manual_before = [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])]
                manual_idx_before = int(getattr(runner, "_manual_idx", 0) or 0)
                next_stage_before = str(getattr(runner, "_next_stage", "") or "")
                model_version_before = int(getattr(self.s.m, "version", 0))
                compute_before = int(self.s.compute_revision)
                session_rev_before = int(self.s.revision)
                cache_version_before = int(self.s.cache.version)
                snap = None
                try:
                    measure = bool(params.get("include_model", True))
                    probe_text = params.get("probe_text")
                    if op in ("apply", "patch", "edit") or op in WtMod.PATCH_OPS or WtMod.OP_ALIASES.get(op) in WtMod.PATCH_OPS:
                        inner = op
                        inner_params = params
                        if op in ("apply", "patch", "edit"):
                            inner = str(params.get("op") or params.get("kind") or "").strip().lower()
                            inner_params = {k: v for k, v in params.items() if k not in ("op", "kind")}
                        if not inner:
                            raise WtMod._err("invalid_request", "weights apply requires params.op naming a patch operation", reason="missing_patch_op")
                        inner_norm = WtMod.OP_ALIASES.get(inner, inner)
                        if inner_norm not in WtMod.PATCH_OPS:
                            raise WtMod._err("invalid_request", f"unknown weights patch operation {inner!r}", reason="unknown_op", op=inner)
                        names = WtMod.expanded_target_names(self.s.m, inner_norm, inner_params)
                        snap = WtMod.edit_snapshot(self.s, names)
                        result, entry = WtMod.apply_patch_live(
                            self.s, self.s.m, self.s.tok, inner_norm, inner_params,
                            measure=measure, probe_text=probe_text, command_id=req.command_id,
                        )
                        rec.weights_undo.append(entry)
                        if len(rec.weights_undo) > 16:
                            rec.weights_undo = rec.weights_undo[-16:]
                        rec.weights_redo.clear()
                        event_op = inner_norm
                        action_label = "apply"
                    elif op == "undo":
                        entry = rec.weights_undo[-1]
                        snap = WtMod.edit_snapshot(self.s, entry["names"])
                        result = WtMod.restore_entry_live(
                            self.s, self.s.m, self.s.tok, entry, use_after=False,
                            measure=measure, probe_text=probe_text, command_id=req.command_id,
                        )
                        rec.weights_undo.pop()
                        rec.weights_redo.append(entry)
                        event_op = entry["op"]
                        action_label = "undo"
                    elif op == "redo":
                        entry = rec.weights_redo[-1]
                        snap = WtMod.edit_snapshot(self.s, entry["names"])
                        result = WtMod.restore_entry_live(
                            self.s, self.s.m, self.s.tok, entry, use_after=True,
                            measure=measure, probe_text=probe_text, command_id=req.command_id,
                        )
                        rec.weights_redo.pop()
                        rec.weights_undo.append(entry)
                        event_op = entry["op"]
                        action_label = "redo"
                    else:
                        raise WtMod._err("invalid_request", f"unknown control weights apply op {op!r}", reason="unknown_op")
                    if [dict(t) for t in self.s.ctx] != ctx_before:
                        raise RuntimeError("live weights apply unexpectedly changed context")
                    self._refresh_runner_after_cache_op_locked(rec)
                    last_logits_after = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                    if (last_logits_before is None) != (last_logits_after is None) or (
                        last_logits_before is not None and last_logits_after is not None and not torch.equal(last_logits_before, last_logits_after)
                    ):
                        raise RuntimeError("live weights apply unexpectedly changed retained logits")
                    if [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])] != manual_before or int(getattr(runner, "_manual_idx", 0) or 0) != manual_idx_before:
                        raise RuntimeError("live weights apply unexpectedly changed manual queue")
                    if str(getattr(runner, "_next_stage", "") or "") != next_stage_before:
                        raise RuntimeError("live weights apply unexpectedly changed runner stage")
                    rec.weights_revision += 1
                    rec.weights_seq += 1
                    patch_brief = WtMod._patch_brief(result["patch"]) if isinstance(result.get("patch"), dict) else None
                    log_entry = {
                        "seq": int(rec.weights_seq),
                        "action": action_label,
                        "op": event_op,
                        "params": copy.deepcopy(params),
                        "targets": list((patch_brief or {}).get("targets") or result.get("restored", {}).get("names") or []),
                        "changed": bool(result.get("changed")),
                        "reconstruction_error": copy.deepcopy((patch_brief or {}).get("reconstruction_error")),
                        "memory": copy.deepcopy((patch_brief or {}).get("memory")),
                        "effect": copy.deepcopy((result.get("effect") or {}).get("comparison")),
                        "restore": copy.deepcopy((result.get("effect") or {}).get("restore")),
                        "restored_exact_to_baseline": bool((result.get("restored") or {}).get("restored_exact_to_baseline_logits")) if action_label == "undo" else None,
                        "model_version_before": model_version_before,
                        "model_version_after": int(getattr(self.s.m, "version", 0)),
                        "session_revision_after": int(self.s.revision),
                        "cache_version_after": int(self.s.cache.version),
                        "cache_event_seq": (result.get("cache_invalidation") or {}).get("event", {}).get("seq"),
                        "at": time.time(),
                    }
                    rec.weights_log.append(log_entry)
                    if len(rec.weights_log) > 64:
                        rec.weights_log = rec.weights_log[-64:]
                    event_details = {
                        "kind": "live_weights_edit",
                        "action": action_label,
                        "op": op,
                        "patch_op": event_op,
                        "params": copy.deepcopy(params),
                        "patch": patch_brief,
                        "restored": copy.deepcopy(result.get("restored")) if isinstance(result.get("restored"), dict) else None,
                        "effect": copy.deepcopy(result.get("effect")),
                        "cache_invalidation": copy.deepcopy(result.get("cache_invalidation")),
                        "bind": copy.deepcopy(result.get("bind")),
                        "boundary_before": copy.deepcopy(boundary),
                        "model_version_before": model_version_before,
                        "model_version_after": int(getattr(self.s.m, "version", 0)),
                        "compute_revision_before": compute_before,
                        "compute_revision_after": int(self.s.compute_revision),
                        "session_revision_before": session_rev_before,
                        "session_revision_after": int(self.s.revision),
                        "cache_version_before": cache_version_before,
                        "cache_version_after": int(self.s.cache.version),
                        "context_unchanged": True,
                        "logits_preserved": True,
                        "manual_queue_preserved": True,
                        "next_stage_preserved": next_stage_before,
                        "command_id": req.command_id,
                        "weights_revision": int(rec.weights_revision),
                    }
                    step_obj = StageStep(
                        index=int(getattr(runner, "steps", 0) or 0),
                        operation="weights_edit", phase="weights", stage=str(event_op),
                        details=copy.deepcopy(event_details),
                    )
                    event_index = int(history.next_index)
                    ev = H.build_event(event_index, step_obj, runner=runner, session=self.s)
                    added_event = history.add_event(ev)
                    cp = self._save_checkpoint_locked(
                        rec,
                        reason="weights_edit",
                        label=f"Live weights {action_label} {event_op} · event {added_event['index']}",
                        runner_state=H.capture_cycle_runner_state(runner, step_obj),
                        event_index=int(history.next_index),
                    )
                    rec.boundary = _boundary_from_step(step_obj, rec, committed=bool(rec.committed), state=rec.state, meta=runner.boundary_meta())
                    self._adopt_own_session_state_locked(rec)
                    if rec.state in (READY, PAUSED):
                        rec.stop_reason = "weights_edit"
                except Exception as exc:
                    if snap is not None:
                        try:
                            WtMod.edit_restore(self.s, snap)
                        except Exception:
                            pass
                        try:
                            self._refresh_runner_after_cache_op_locked(rec)
                        except Exception:
                            pass
                    if added_event is not None:
                        try:
                            history.truncate_after(hist_next_before - 1, reason="weights_apply_failed")
                        except Exception:
                            pass
                    if isinstance(exc, WtMod.WeightsError):
                        return self._finish_result_locked(rec, req, canonical(fp_payload), self._weights_error_result_locked(rec, req, exc))
                    return self._finish_result_locked(rec, req, canonical(fp_payload), self._weights_error_result_locked(
                        rec, req, WtMod._err("failed", f"live weights apply failed atomically and rolled back: {type(exc).__name__}: {exc}", status=500, reason="weights_apply_failed"),
                    ))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["weights_result"] = {
                **copy.deepcopy(result),
                "action": action_label,
                "event_index": int(added_event["index"]),
                "checkpoint_id": cp.id,
                "checkpoint_event_index": int(cp.event_index),
                "replay": {
                    "truthful": True,
                    "checkpoint_id": cp.id,
                    "checkpoint_event_index": int(cp.event_index),
                    "edit_event_index": int(added_event["index"]),
                    "note": (
                        "an explicit weights_edit event and post-edit checkpoint capture the edited float32 model weights and runner state "
                        "(retained logits/manual queue) with the post-edit model fingerprint; earlier checkpoints keep the old model "
                        "fingerprint and are stale-replay-invalidated when replayed after this weight change"
                    ),
                },
                "guard": {
                    "owner_bound": True,
                    "expected_revision": int(req.expected_revision),
                    "expected_cursor": str(req.cursor),
                    "commit_cursor_after": rec.cursor,
                    "revision_after": int(rec.revision),
                    "session_revision_after": int(self.s.revision),
                    "cache_version_after": int(self.s.cache.version),
                    "model_version_after": int(getattr(self.s.m, "version", 0)),
                    "boundary": copy.deepcopy(boundary),
                },
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            body["model_version"] = int(getattr(self.s.m, "version", 0))
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ surgery workspace (22)
    def _surgery_stale_logits_guard_locked(self, rec: ControlRecord) -> dict[str, Any] | None:
        guard = self._weights_stale_logits_guard_locked(rec)
        if guard is None:
            return None
        out = copy.deepcopy(guard)
        nxt = out.get("stage", "")
        retained = bool(out.get("retained_logits_present"))
        message = (
            f"Cannot apply a live graph surgery edit at stage {nxt!r}: the forward pass retained logits computed under the previous graph"
            + (" and a sampler continuation is already in progress" if out.get("sampler_in_progress") else "")
            + ". Sampling or drawing now would silently use stale pre-edit logits as if they came from the edited graph. "
            "Step through draw/append to the next forward boundary (pending_input), or cancel/restart, so logits are recomputed from the correct context under the edited graph."
        )
        out.update({
            "reason": "stale_pre_edit_logits",
            "message": message,
            "guidance": "step_to_pending_input_or_restart",
            "recompute_required": True,
            "recommended_action": "step_or_run to the next pending_input/forward boundary, or cancel and restart",
            "labels": {
                "pre_draw_safety": "live graph edits are rejected at pre-draw/sample stages where retained logits were computed under the previous graph; finish draw or restart so logits are recomputed instead of silently sampling stale logits",
            },
        })
        return out

    def _surgery_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        branch = int(rec.branch if rec.branch is not None else 0)
        guard = self._surgery_stale_logits_guard_locked(rec)
        boundary = self._cache_live_boundary_locked(rec)
        return SurgMod.summary_for_control(
            self.s, self.s.m,
            branch=branch,
            revision=int(rec.surgery_revision),
            seq=int(rec.surgery_seq),
            undo_stack=rec.surgery_undo,
            redo_stack=rec.surgery_redo,
            log=rec.surgery_log,
            last_action=rec.surgery_log[-1]["action"] if rec.surgery_log else None,
            stale_guard=guard,
            boundary_safe=bool(boundary.get("safe")),
            boundary=boundary,
        )

    def _surgery_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: SurgMod.SurgeryError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if exc.code == "requires_builder":
            action, retryable = "route_to_builder", False
        elif status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = SurgMod.SURGERY_SCHEMA
        body["version"] = SurgMod.SURGERY_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _surgery_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action, "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = SurgMod.SURGERY_SCHEMA
                err.body["version"] = SurgMod.SURGERY_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = SurgMod.SURGERY_SCHEMA
                err.body["version"] = SurgMod.SURGERY_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._surgery_error_result_locked(rec, req, SurgMod._err("invalid_transition", "control is closed", status=409, reason="closed")), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = SurgMod.SURGERY_SCHEMA
            out.body["version"] = SurgMod.SURGERY_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._surgery_error_result_locked(rec, req, SurgMod._err("busy", "control is executing; pause before inspecting or editing graph surgery", status=409, reason="control_running")), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._surgery_error_result_locked(rec, req, SurgMod._err("invalid_transition", f"cannot inspect graph surgery for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._surgery_error_result_locked(rec, req, SurgMod._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._surgery_error_result_locked(rec, req, SurgMod._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        return rec, None, fp

    def surgery_preview(self, req: SurgeryPreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._surgery_auth_context_locked(req, "surgery_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            op = str(req.op or "inspect").strip().lower()
            params = copy.deepcopy(dict(req.params or {}))
            try:
                with self.s.lock:
                    boundary = self._cache_live_boundary_locked(rec)
                    body = SurgMod.preview_graph_change(
                        self.s, self.s.m, self.s.tok, op, params,
                        undo_stack=rec.surgery_undo, redo_stack=rec.surgery_redo,
                        history=rec.history, edit_workspace=rec.edit_workspace,
                        control_boundary=boundary,
                    )
            except SurgMod.SurgeryError as exc:
                return self._surgery_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._surgery_error_result_locked(rec, req, SurgMod._err("failed", f"graph surgery preview failed: {type(exc).__name__}: {exc}", status=500, reason="surgery_preview_failed"))
            summary = self._surgery_summary_locked(rec)
            body.update({
                "schema": SurgMod.SURGERY_SCHEMA, "version": SurgMod.SURGERY_VERSION,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": summary,
                "workspace_revision": int(rec.surgery_revision),
                "surgery_live": summary,
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "model_version": int(getattr(self.s.m, "version", 0)),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "control": {
                    "control_id": rec.id, "run_id": rec.run_id,
                    "branch": int(rec.branch if rec.branch is not None else 0),
                    "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
                },
            })
            return ControlResult(200, body)

    def surgery_apply(self, req: SurgeryApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "surgery_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._surgery_auth_context_locked(req, "surgery_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            guard = self._surgery_stale_logits_guard_locked(rec)
            if guard is not None:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._surgery_error_result_locked(
                    rec, req,
                    SurgMod._err(
                        "invalid_transition", str(guard.get("message") or "pre-edit logits are stale at this boundary"),
                        status=409, reason="stale_pre_edit_logits",
                        stage=guard.get("stage"), guidance=guard.get("guidance"),
                        recompute_required=True, retained_logits_present=bool(guard.get("retained_logits_present")),
                        sampler_in_progress=bool(guard.get("sampler_in_progress")),
                        recommended_action=guard.get("recommended_action"),
                    ),
                ))
            boundary = self._cache_live_boundary_locked(rec)
            if not boundary.get("safe"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._surgery_error_result_locked(
                    rec, req,
                    SurgMod._err("invalid_transition", str(boundary.get("message") or "graph surgery boundary unavailable"), status=409, reason=str(boundary.get("reason") or "boundary_unavailable"), boundary=copy.deepcopy(boundary), guidance=boundary.get("guidance")),
                ))
            op = str(req.op or "").strip().lower()
            params = copy.deepcopy(dict(req.params or {}))
            try:
                action = SurgMod.resolve_action(
                    self.s.m, self.s, op, params,
                    undo_stack=rec.surgery_undo, redo_stack=rec.surgery_redo,
                )
            except SurgMod.SurgeryError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._surgery_error_result_locked(rec, req, exc))
            runner = rec.run
            assert runner is not None
            history = rec.history
            if history is None:
                history = self._new_history_locked()
                rec.history = history
            hist_next_before = int(history.next_index)
            added_event = None
            cp = None
            with self.s.lock:
                boundary = self._cache_live_boundary_locked(rec)
                ctx_before = [copy.deepcopy(t) for t in self.s.ctx]
                last_logits_before = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                manual_before = [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])]
                manual_idx_before = int(getattr(runner, "_manual_idx", 0) or 0)
                next_stage_before = str(getattr(runner, "_next_stage", "") or "")
                model_version_before = int(getattr(self.s.m, "version", 0))
                compute_before = int(self.s.compute_revision)
                session_rev_before = int(self.s.revision)
                cache_version_before = int(self.s.cache.version)
                control_snap = {
                    "surgery_undo": copy.deepcopy(rec.surgery_undo),
                    "surgery_redo": copy.deepcopy(rec.surgery_redo),
                    "surgery_log": copy.deepcopy(rec.surgery_log),
                    "surgery_revision": int(rec.surgery_revision),
                    "surgery_seq": int(rec.surgery_seq),
                    "boundary": copy.deepcopy(rec.boundary),
                    "stop_reason": rec.stop_reason,
                }
                tx_snap = SurgMod.snapshot_transaction(self.s, history=history, edit_workspace=rec.edit_workspace)
                try:
                    result = SurgMod.apply_graph_transaction(
                        self.s, self.s.m, self.s.tok, action,
                        command_id=req.command_id, history=history,
                        edit_workspace=rec.edit_workspace,
                        control_boundary=boundary,
                        probe_text=params.get("probe_text") if isinstance(params, dict) else None,
                    )
                    if [dict(t) for t in self.s.ctx] != ctx_before:
                        raise RuntimeError("live graph surgery unexpectedly changed context")
                    self._refresh_runner_after_cache_op_locked(rec)
                    last_logits_after = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                    if (last_logits_before is None) != (last_logits_after is None) or (
                        last_logits_before is not None and last_logits_after is not None and not torch.equal(last_logits_before, last_logits_after)
                    ):
                        raise RuntimeError("live graph surgery unexpectedly changed retained logits")
                    if [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])] != manual_before or int(getattr(runner, "_manual_idx", 0) or 0) != manual_idx_before:
                        raise RuntimeError("live graph surgery unexpectedly changed manual queue")
                    if str(getattr(runner, "_next_stage", "") or "") != next_stage_before:
                        raise RuntimeError("live graph surgery unexpectedly changed runner stage")
                    kind = str(action.get("kind") or "")
                    action_label = str(action.get("action_label") or result.get("action") or "apply")
                    if kind == "graph_apply":
                        if action_label == "undo":
                            entry = copy.deepcopy(action.get("undo_entry") or {})
                            if rec.surgery_undo:
                                rec.surgery_undo.pop()
                            if entry:
                                entry["params"] = copy.deepcopy(entry.get("params") or params)
                                rec.surgery_redo.append(entry)
                        elif action_label == "redo":
                            entry = copy.deepcopy(action.get("redo_entry") or {})
                            if rec.surgery_redo:
                                rec.surgery_redo.pop()
                            if entry:
                                entry["params"] = copy.deepcopy(entry.get("params") or params)
                                rec.surgery_undo.append(entry)
                                if len(rec.surgery_undo) > SurgMod.MAX_UNDO:
                                    rec.surgery_undo = rec.surgery_undo[-SurgMod.MAX_UNDO:]
                        else:
                            entry = {
                                "action": action_label,
                                "params": copy.deepcopy(action.get("params") or params),
                                "before": copy.deepcopy(result.get("previous_graph")),
                                "after": copy.deepcopy(result.get("graph")),
                                "at": time.time(),
                            }
                            rec.surgery_undo.append(entry)
                            if len(rec.surgery_undo) > SurgMod.MAX_UNDO:
                                rec.surgery_undo = rec.surgery_undo[-SurgMod.MAX_UNDO:]
                            rec.surgery_redo.clear()
                    rec.surgery_revision += 1
                    rec.surgery_seq += 1
                    log_entry = {
                        "seq": int(rec.surgery_seq),
                        "action": action_label,
                        "kind": kind,
                        "op": op,
                        "params": copy.deepcopy(params),
                        "changed": bool(result.get("changed")),
                        "semantic_changed": bool(result.get("semantic_changed")),
                        "previous_graph": copy.deepcopy(result.get("previous_graph")),
                        "graph": copy.deepcopy(result.get("graph")),
                        "remap_summary": copy.deepcopy((result.get("remap") or {}).get("summary")),
                        "invalidated_breakpoints": len(result.get("invalidated_breakpoints") or []),
                        "remapped_breakpoints": len(result.get("remapped_breakpoints") or []),
                        "remapped_interventions": len(result.get("remapped_interventions") or []),
                        "orphaned_interventions": len(result.get("orphaned_interventions") or []),
                        "orphaned_edits": len(result.get("orphaned_edits") or []),
                        "cache_event_seq": ((result.get("cache_invalidation") or {}).get("event") or {}).get("seq"),
                        "model_version_before": model_version_before,
                        "model_version_after": int(getattr(self.s.m, "version", 0)),
                        "session_revision_after": int(self.s.revision),
                        "cache_version_after": int(self.s.cache.version),
                        "at": time.time(),
                    }
                    rec.surgery_log.append(log_entry)
                    if len(rec.surgery_log) > SurgMod.MAX_LOG:
                        rec.surgery_log = rec.surgery_log[-SurgMod.MAX_LOG:]
                    event_details = {
                        "kind": "live_surgery_edit",
                        "action": action_label,
                        "op": op,
                        "params": copy.deepcopy(params),
                        "graph_result": copy.deepcopy(result),
                        "previous_graph": copy.deepcopy(result.get("previous_graph")),
                        "graph": copy.deepcopy(result.get("graph")),
                        "semantic_changed": bool(result.get("semantic_changed")),
                        "remap": copy.deepcopy(result.get("remap")),
                        "invalidated_breakpoints": copy.deepcopy(result.get("invalidated_breakpoints")),
                        "orphaned_edits": copy.deepcopy(result.get("orphaned_edits")),
                        "cache_invalidation": copy.deepcopy(result.get("cache_invalidation")),
                        "boundary_before": copy.deepcopy(boundary),
                        "model_version_before": model_version_before,
                        "model_version_after": int(getattr(self.s.m, "version", 0)),
                        "compute_revision_before": compute_before,
                        "compute_revision_after": int(self.s.compute_revision),
                        "session_revision_before": session_rev_before,
                        "session_revision_after": int(self.s.revision),
                        "cache_version_before": cache_version_before,
                        "cache_version_after": int(self.s.cache.version),
                        "context_unchanged": True,
                        "logits_preserved": True,
                        "manual_queue_preserved": True,
                        "next_stage_preserved": next_stage_before,
                        "command_id": req.command_id,
                        "surgery_revision": int(rec.surgery_revision),
                    }
                    step_obj = StageStep(
                        index=int(getattr(runner, "steps", 0) or 0),
                        operation="surgery_edit", phase="surgery", stage=str(action_label),
                        details=copy.deepcopy(event_details),
                    )
                    event_index = int(history.next_index)
                    ev = H.build_event(event_index, step_obj, runner=runner, session=self.s)
                    added_event = history.add_event(ev)
                    cp = self._save_checkpoint_locked(
                        rec,
                        reason="surgery_edit",
                        label=f"Live surgery {action_label} · event {added_event['index']}",
                        runner_state=H.capture_cycle_runner_state(runner, step_obj),
                        event_index=int(history.next_index),
                    )
                    rec.boundary = _boundary_from_step(step_obj, rec, committed=bool(rec.committed), state=rec.state, meta=runner.boundary_meta())
                    self._adopt_own_session_state_locked(rec)
                    if rec.state in (READY, PAUSED):
                        rec.stop_reason = "surgery_edit"
                except Exception as exc:
                    try:
                        SurgMod.restore_transaction(self.s, tx_snap, history=history, edit_workspace=rec.edit_workspace)
                    except Exception:
                        pass
                    try:
                        rec.surgery_undo = control_snap["surgery_undo"]
                        rec.surgery_redo = control_snap["surgery_redo"]
                        rec.surgery_log = control_snap["surgery_log"]
                        rec.surgery_revision = control_snap["surgery_revision"]
                        rec.surgery_seq = control_snap["surgery_seq"]
                        rec.boundary = control_snap["boundary"]
                        rec.stop_reason = control_snap["stop_reason"]
                    except Exception:
                        pass
                    try:
                        self._refresh_runner_after_cache_op_locked(rec)
                    except Exception:
                        pass
                    if added_event is not None:
                        try:
                            history.truncate_after(hist_next_before - 1, reason="surgery_apply_failed")
                        except Exception:
                            pass
                    if isinstance(exc, SurgMod.SurgeryError):
                        return self._finish_result_locked(rec, req, canonical(fp_payload), self._surgery_error_result_locked(rec, req, exc))
                    return self._finish_result_locked(rec, req, canonical(fp_payload), self._surgery_error_result_locked(
                        rec, req, SurgMod._err("failed", f"live graph surgery apply failed atomically and rolled back: {type(exc).__name__}: {exc}", status=500, reason="surgery_apply_failed"),
                    ))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["surgery_result"] = {
                **copy.deepcopy(result),
                "action": action_label,
                "event_index": int(added_event["index"]),
                "checkpoint_id": cp.id,
                "checkpoint_event_index": int(cp.event_index),
                "replay": {
                    "truthful": True,
                    "checkpoint_id": cp.id,
                    "checkpoint_event_index": int(cp.event_index),
                    "edit_event_index": int(added_event["index"]),
                    "note": (
                        "an explicit surgery_edit event and post-edit checkpoint capture the edited graph with post-edit knobs "
                        "fingerprints and runner state (retained logits/manual queue); earlier checkpoints keep the previous graph "
                        "fingerprint and are stale-replay-invalidated after this graph change"
                    ),
                },
                "guard": {
                    "owner_bound": True,
                    "expected_revision": int(req.expected_revision),
                    "expected_cursor": str(req.cursor),
                    "commit_cursor_after": rec.cursor,
                    "revision_after": int(rec.revision),
                    "session_revision_after": int(self.s.revision),
                    "cache_version_after": int(self.s.cache.version),
                    "model_version_after": int(getattr(self.s.m, "version", 0)),
                    "boundary": copy.deepcopy(boundary),
                },
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            body["model_version"] = int(getattr(self.s.m, "version", 0))
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------ cache workspace (20)
    def _cache_live_boundary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        boundary = {
            "state": rec.state, "safe": False, "reason": None,
            "next_stage": str(getattr(rec.run, "next_stage", "") or "") if rec.run is not None else "",
            "guidance": "start_new_or_restart", "message": "",
        }
        runner = rec.run
        nxt = str(getattr(runner, "next_stage", "") or "") if runner is not None else ""
        boundary["next_stage"] = nxt
        if rec.closed:
            boundary.update(reason="closed", message="Control is closed; start a new control to edit its KV cache.", guidance="start_new")
            return boundary
        if rec.state == EXPIRED:
            boundary.update(reason="lease_expired", message="Control lease expired and staged work was discarded; start a new control.", guidance="start_new")
            return boundary
        if rec.state in (CANCELLED, FAILED):
            boundary.update(reason=f"state_{rec.state}", message=f"Control is {rec.state}; start a new control to edit its KV cache.", guidance="start_new")
            return boundary
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            boundary.update(reason="control_running", message="Control is executing; wait until it pauses before editing the KV cache.", guidance="wait_for_paused")
            return boundary
        if rec.state == COMPLETE or (runner is not None and getattr(runner, "done", False)):
            boundary.update(reason="control_complete", message="Control is complete; start a new control to inspect or edit another cache.", guidance="start_new_or_restart")
            return boundary
        if runner is None or getattr(runner, "_legacy", False):
            boundary.update(reason="legacy_control_unsupported", message="This legacy pending-pass control has no generation-loop cache boundary; start a new control with a prompt.", guidance="start_new")
            return boundary
        pending_pass = getattr(runner, "_pending", None)
        if pending_pass is not None and getattr(pending_pass, "status", "") == "paused":
            boundary.update(
                reason="forward_pass_in_progress",
                message="A forward pass is suspended mid-operation. Finish stepping the pass (or cancel/restart) before mutating the live cache so staged cache writes are never mixed with an edit.",
                guidance="finish_or_restart",
            )
            return boundary
        if nxt in ("model", "decode", "append", "stop"):
            boundary.update(
                reason="unsafe_stage", message=f"Stage {nxt!r} holds staged output/append state; step to pending_input or sample before editing the KV cache.",
                guidance="step_finish_or_restart",
            )
            return boundary
        if nxt not in ("compose", "template", "encode", "pending_input", "sample"):
            boundary.update(reason="unsupported_stage", message=f"Stage {nxt or 'unknown'} is not a safe cache-edit boundary.", guidance="start_new_or_restart")
            return boundary
        boundary.update(
            safe=True, reason=None, guidance="step_or_run",
            message=(
                f"Safe paused cache boundary at stage {nxt}: no forward pass is suspended. Applying a cache edit updates the live cache atomically, records a cache_edit event and post-edit checkpoint (retaining logits/manual queue), and leaves staged forward writes untouched. Step or Run to continue with the edited cache."
            ),
        )
        return boundary

    def _cache_summary_locked(self, rec: ControlRecord) -> dict[str, Any]:
        s = self.s
        stale = CacheMod._stale_summary(s)
        return {
            "schema": CacheMod.CACHE_SCHEMA,
            "version": CacheMod.CACHE_VERSION,
            "boundary": self._cache_live_boundary_locked(rec),
            "safe_cache_boundary": bool(self._cache_live_boundary_locked(rec).get("safe")),
            "session_revision": int(s.revision),
            "cache_version": int(s.cache.version),
            "slots": len(s.cache.meta),
            "bytes": int(s.cache.nbytes()),
            "hits": int(s.cache.hits),
            "misses": int(s.cache.misses),
            "policy": str(s.policy),
            "stale_mode": stale,
            "labels": {
                "boundary": "live cache apply is a separate explicit action guarded by owner capability + expected revision + cursor + idempotent command id; read-only inspect/preview never mutates the control, session or cache",
                "replay": "cache_edit records an explicit cache history event and post-edit checkpoint containing the edited KV cache tensors/metadata and runner state (retaining logits and manual queue), so later replay starts from the truthful edited checkpoint",
            },
        }

    def _cache_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: CacheMod.CacheError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = CacheMod.CACHE_SCHEMA
        body["version"] = CacheMod.CACHE_VERSION
        body["ok"] = False
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _cache_auth_context_locked(self, req: Any, action: str, *, preview: bool = False):
        payload = {
            "action": action, "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = CacheMod.CACHE_SCHEMA
                err.body["version"] = CacheMod.CACHE_VERSION
                return None, err, ""
            fp = canonical(payload)
        else:
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = CacheMod.CACHE_SCHEMA
                err.body["version"] = CacheMod.CACHE_VERSION
                return None, err, ""
            fp = canonical(payload)
            if replay is not None:
                return rec, replay, fp
        assert rec is not None
        self._expire_due_locked()
        if rec.closed:
            return rec, self._cache_error_result_locked(rec, req, CacheMod._err("invalid_transition", "control is closed", status=409, reason="closed")), fp
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = CacheMod.CACHE_SCHEMA
            out.body["version"] = CacheMod.CACHE_VERSION
            return rec, out, fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._cache_error_result_locked(rec, req, CacheMod._err("busy", "control is executing; pause before inspecting or editing the KV cache", status=409, reason="control_running")), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._cache_error_result_locked(rec, req, CacheMod._err("invalid_transition", f"cannot inspect cache for a control in state {rec.state}", status=409, reason=f"state_{rec.state}")), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._cache_error_result_locked(rec, req, CacheMod._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._cache_error_result_locked(rec, req, CacheMod._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)), fp
        return rec, None, fp

    def cache_preview(self, req: CachePreviewRequest) -> ControlResult:
        with self._lock:
            rec, err, _fp = self._cache_auth_context_locked(req, "cache_preview", preview=True)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    pending_pass = None
                    if rec.run is not None and not getattr(rec.run, "_legacy", False):
                        pp = getattr(rec.run, "_pending", None)
                        if pp is not None and getattr(pp, "status", "") == "paused":
                            pending_pass = pp
                    body = CacheMod.preview(self.s, str(req.op), dict(req.params or {}), pending_pass=pending_pass)
            except CacheMod.CacheError as exc:
                return self._cache_error_result_locked(rec, req, exc)
            except Exception as exc:
                return self._cache_error_result_locked(rec, req, CacheMod._err("failed", f"cache preview failed: {type(exc).__name__}: {exc}", status=500, reason="cache_preview_failed"))
            body.update({
                "schema": CacheMod.CACHE_SCHEMA, "version": CacheMod.CACHE_VERSION, "ok": True,
                "control_id": rec.id, "revision": int(rec.revision), "cursor": rec.cursor,
                "run_id": rec.run_id, "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace_revision": int(rec.revision),
                "session_revision": int(self.s.revision),
                "session_sequence": self.s.sequence_fingerprint(),
                "cache_version": int(self.s.cache.version),
                "read_only_preview": True, "explicit_commit_required": True,
                "isolated_workspace": True, "parent_untouched": True,
                "cache_live": self._cache_summary_locked(rec),
                "control": {
                    "control_id": rec.id, "run_id": rec.run_id,
                    "branch": int(rec.branch if rec.branch is not None else 0),
                    "revision": int(rec.revision), "cursor": rec.cursor, "state": rec.state,
                },
            })
            return ControlResult(200, body)

    def _cache_live_snapshot_locked(self) -> dict[str, Any]:
        c = self.s.cache
        return {
            "cache_obj": c,
            "K": [k.detach().clone() for k in c.K],
            "V": [v.detach().clone() for v in c.V],
            "meta": copy.deepcopy(c.meta),
            "hits": int(c.hits), "misses": int(c.misses), "version": int(c.version),
            "log": copy.deepcopy(getattr(c, "log", []) or []),
            "log_seq": int(getattr(c, "log_seq", 0) or 0),
            "policy": str(self.s.policy), "revision": int(self.s.revision),
        }

    def _cache_live_restore_snapshot_locked(self, snap: Mapping[str, Any]) -> None:
        s = self.s
        c = snap["cache_obj"]
        for l in range(len(c.K)):
            if l < len(snap["K"]):
                c.K[l] = snap["K"][l].detach().clone()
                c.V[l] = snap["V"][l].detach().clone()
        c.meta = copy.deepcopy(snap["meta"])
        c.hits = int(snap["hits"]); c.misses = int(snap["misses"]); c.version = int(snap["version"])
        c.log = copy.deepcopy(snap["log"]); c.log_seq = int(snap["log_seq"])
        s.cache = c
        s.policy = str(snap["policy"])
        s.revision = int(snap["revision"])
        s.trace_dirty = True

    def _refresh_runner_after_cache_op_locked(self, rec: ControlRecord) -> None:
        runner = rec.run
        if runner is None:
            return
        H.rebind_runner(runner, self.s)
        try:
            runner._cached_uids = {
                int(mt["uid"]) for mt in self.s.cache.meta
                if not mt.get("ghost") and not mt.get("stale")
            }
            runner._processed_uids = {
                int(mt["uid"]) for mt in self.s.cache.meta
                if not mt.get("ghost")
            }
        except Exception:
            pass

    def cache_apply(self, req: CacheApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "cache_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay_or_error, _fp = self._cache_auth_context_locked(req, "cache_apply", preview=False)
            if replay_or_error is not None:
                return replay_or_error
            assert rec is not None
            boundary = self._cache_live_boundary_locked(rec)
            if not boundary.get("safe"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._cache_error_result_locked(
                    rec, req,
                    CacheMod._err("invalid_transition", str(boundary.get("message") or "cache boundary unavailable"), status=409, reason=str(boundary.get("reason") or "boundary_unavailable"), boundary=copy.deepcopy(boundary), guidance=boundary.get("guidance")),
                ))
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else dict(req.params or {})
            if op in ("append", "process_pending"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._cache_error_result_locked(
                    rec, req,
                    CacheMod._err("invalid_request", "use the control Step/Run operations to append pending tokens; live cache apply only edits/rebuilds storage", status=400, reason="use_control_steps"),
                ))
            if op in ("inspect", "context_edit", "middle_edit", "edit_context", "state"):
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._cache_error_result_locked(
                    rec, req,
                    CacheMod._err("invalid_request", f"operation {op!r} is read-only or preview-only; use /api/control/cache/preview", status=400, reason="preview_only_op"),
                ))
            runner = rec.run
            assert runner is not None
            history = rec.history
            if history is None:
                history = self._new_history_locked()
                rec.history = history
            hist_next_before = int(history.next_index)
            added_event = None
            cp = None
            with self.s.lock:
                snap = self._cache_live_snapshot_locked()
                session_rev_before = int(self.s.revision)
                cache_version_before = int(self.s.cache.version)
                ctx_before = [copy.deepcopy(t) for t in self.s.ctx]
                last_logits_before = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                manual_before = [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])]
                manual_idx_before = int(getattr(runner, "_manual_idx", 0) or 0)
                next_stage_before = str(getattr(runner, "_next_stage", "") or "")
                try:
                    result = CacheMod.apply_live(self.s, op, params, command_id=req.command_id)
                    if [dict(t) for t in self.s.ctx] != ctx_before:
                        raise RuntimeError("live cache apply unexpectedly changed context")
                    self._refresh_runner_after_cache_op_locked(rec)
                    last_logits_after = runner._last_logits.detach().clone() if isinstance(getattr(runner, "_last_logits", None), torch.Tensor) else None
                    if (last_logits_before is None) != (last_logits_after is None) or (
                        last_logits_before is not None and last_logits_after is not None and not torch.equal(last_logits_before, last_logits_after)
                    ):
                        raise RuntimeError("live cache apply unexpectedly changed retained logits")
                    if [int(x) for x in list(getattr(runner, "_manual_tokens", []) or [])] != manual_before or int(getattr(runner, "_manual_idx", 0) or 0) != manual_idx_before:
                        raise RuntimeError("live cache apply unexpectedly changed manual queue")
                    if str(getattr(runner, "_next_stage", "") or "") != next_stage_before:
                        raise RuntimeError("live cache apply unexpectedly changed runner stage")
                    event_details = {
                        "kind": "live_cache_edit",
                        "op": op,
                        "params": copy.deepcopy(params),
                        "mutation": copy.deepcopy(result.get("mutation")),
                        "cost": copy.deepcopy(result.get("cost")),
                        "effect": copy.deepcopy(result.get("effect")),
                        "warnings": copy.deepcopy(result.get("warnings")),
                        "boundary_before": copy.deepcopy(boundary),
                        "session_revision_before": session_rev_before,
                        "cache_version_before": cache_version_before,
                        "session_revision_after": int(self.s.revision),
                        "cache_version_after": int(self.s.cache.version),
                        "context_unchanged": True,
                        "logits_preserved": True,
                        "manual_queue_preserved": True,
                        "next_stage_preserved": next_stage_before,
                        "command_id": req.command_id,
                    }
                    step_obj = StageStep(
                        index=int(getattr(runner, "steps", 0) or 0),
                        operation="cache_edit", phase="cache", stage=op,
                        details=copy.deepcopy(event_details),
                    )
                    event_index = int(history.next_index)
                    ev = H.build_event(event_index, step_obj, runner=runner, session=self.s)
                    added_event = history.add_event(ev)
                    cp = self._save_checkpoint_locked(
                        rec,
                        reason="cache_edit",
                        label=f"Live cache {op} · event {added_event['index']}",
                        runner_state=H.capture_cycle_runner_state(runner, step_obj),
                        event_index=int(history.next_index),
                    )
                    rec.boundary = _boundary_from_step(step_obj, rec, committed=bool(rec.committed), state=rec.state, meta=runner.boundary_meta())
                    self._adopt_own_session_state_locked(rec)
                    if rec.state in (READY, PAUSED):
                        rec.stop_reason = "cache_edit"
                except Exception as exc:
                    try:
                        self._cache_live_restore_snapshot_locked(snap)
                    except Exception:
                        pass
                    try:
                        self._refresh_runner_after_cache_op_locked(rec)
                    except Exception:
                        pass
                    if added_event is not None:
                        try:
                            history.truncate_after(hist_next_before - 1, reason="cache_apply_failed")
                        except Exception:
                            pass
                    if isinstance(exc, CacheMod.CacheError):
                        return self._finish_result_locked(rec, req, canonical(fp_payload), self._cache_error_result_locked(rec, req, exc))
                    return self._finish_result_locked(rec, req, canonical(fp_payload), self._cache_error_result_locked(
                        rec, req, CacheMod._err("failed", f"live cache apply failed atomically and rolled back: {type(exc).__name__}: {exc}", status=500, reason="cache_apply_failed"),
                    ))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["cache_result"] = {
                **copy.deepcopy(result),
                "event_index": int(added_event["index"]),
                "checkpoint_id": cp.id,
                "checkpoint_event_index": int(cp.event_index),
                "replay": {
                    "truthful": True,
                    "checkpoint_id": cp.id,
                    "checkpoint_event_index": int(cp.event_index),
                    "edit_event_index": int(added_event["index"]),
                    "note": "an explicit cache_edit event and post-edit checkpoint capture the edited KV cache tensors/metadata and runner state (retained logits and manual queue); later replay starts from this checkpoint while earlier events retain original pre-edit state",
                },
                "guard": {
                    "owner_bound": True,
                    "expected_revision": int(req.expected_revision),
                    "expected_cursor": str(req.cursor),
                    "commit_cursor_after": rec.cursor,
                    "revision_after": int(rec.revision),
                    "session_revision_after": int(self.s.revision),
                    "cache_version_after": int(self.s.cache.version),
                    "boundary": copy.deepcopy(boundary),
                },
            }
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # ------------------------------------------------------------- command cache
    def _remember_command_locked(self, rec: ControlRecord, command_id: str, fingerprint: str, result: ControlResult) -> None:
        if command_id in rec.commands:
            return
        rec.commands[command_id] = (fingerprint, ControlResult(result.status, copy.deepcopy(result.body)))
        while len(rec.commands) > self.max_commands:
            rec.commands.popitem(last=False)

    def _stored_result_locked(self, rec: ControlRecord, command_id: str, *, replayed: bool) -> ControlResult:
        fingerprint, stored = rec.commands[command_id]
        body = copy.deepcopy(stored.body)
        if isinstance(body.get("command"), dict):
            body["command"]["replayed"] = bool(replayed)
        else:
            body["command"] = {"id": command_id, "replayed": bool(replayed)}
        return ControlResult(stored.status, body)

    def _finish_result_locked(self, rec: ControlRecord, req: Any, fingerprint: str, result: ControlResult) -> ControlResult:
        code = None
        if isinstance(result.body, dict):
            err = result.body.get("error")
            if isinstance(err, dict):
                code = err.get("code")
        if result.status not in (403, 404, 423) and code != "command_conflict":
            self._remember_command_locked(rec, req.command_id, fingerprint, result)
        return result

    # -------------------------------------------------------------- auth/replay
    def _lookup_auth_locked(self, control_id: str, capability: str) -> tuple[ControlRecord | None, ControlResult | None]:
        rec = self._controls.get(control_id)
        if rec is None:
            err = self._generic_error(
                404,
                "not_found",
                "unknown control id",
                action="start_new",
                reason="unknown_control",
                retryable=False,
                recovery_message="No control with this id exists; start a new debug control.",
            )
            return None, err
        if not isinstance(capability, str) or not hmac.compare_digest(rec.capability, capability):
            err = self._generic_error(
                403,
                "unauthorized",
                "invalid owner capability",
                action="provide_owner_capability",
                reason="unauthorized",
                retryable=False,
                recovery_message="Only the owner capability issued by start may inspect or control this run.",
            )
            return None, err
        return rec, None

    def _auth_and_replay_locked(self, req: Any, action: str, fingerprint_payload: dict[str, Any]) -> tuple[ControlRecord | None, ControlResult | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            return None, None, err
        fp = canonical(fingerprint_payload)
        if req.command_id in rec.commands:
            old_fp, _stored = rec.commands[req.command_id]
            if old_fp != fp:
                err = self._record_error_locked(
                    rec,
                    409,
                    "command_conflict",
                    "command id was already used with a different request",
                    action="use_new_command_id",
                    reason="command_id_reused",
                    command_id=req.command_id,
                )
                return rec, None, err
            return rec, self._stored_result_locked(rec, req.command_id, replayed=True), None
        return rec, None, None

    @staticmethod
    def _command_payload(action: str, req: ControlRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": action,
            "expected_revision": req.expected_revision,
            "cursor": req.cursor,
        }
        if isinstance(req, RunUntilRequest):
            payload["until"] = req.until.model_dump(exclude_none=True)
            payload["max_steps"] = req.max_steps
        elif isinstance(req, SeekRequest):
            payload["event_index"] = req.event_index
        elif isinstance(req, BookmarkRequest):
            payload.update({
                "op": req.op,
                "bookmark_id": req.bookmark_id,
                "event_index": req.event_index,
                "label": req.label,
            })
        elif isinstance(req, BreakpointRequest):
            payload.update({
                "op": req.op,
                "breakpoint_id": req.breakpoint_id,
                "label": req.label,
                "timing": req.timing,
                "predicate": req.predicate.payload() if req.predicate is not None else None,
                "enabled": req.enabled,
                "skip_current_once": req.skip_current_once,
            })
        elif isinstance(req, BranchRequest):
            payload.update({
                "event_index": req.event_index,
                "name": req.name,
            })
        return payload

    # ------------------------------------------------------------------ cleanup
    def _abort_pending_locked(self, rec: ControlRecord, reason: str) -> None:
        run = rec.run
        pending = rec.pending
        rec.pending = None
        if run is None:
            run = pending
        if run is None:
            return
        try:
            info = run.pass_info()
            prev_status = str(info.get("status", "paused"))
            committed = bool(info.get("committed", False))
        except Exception:
            prev_status = "paused"
            committed = False
        try:
            if isinstance(run, GenerationRunner):
                run.abort()
            elif hasattr(run, "abort"):
                run.abort()
        except Exception:
            try:
                pending_obj = getattr(run, "_pending", None)
                if pending_obj is not None:
                    pending_obj.abort()
            except Exception:
                pass
        if committed:
            rec.committed = True
        if prev_status == "paused":
            rec.pass_status = "aborted"
        else:
            rec.pass_status = prev_status
        if isinstance(run, GenerationRunner):
            try:
                info2 = run.pass_info()
                rec.step_count = int(info2.get("steps", rec.step_count))
                rec.n_pending = int(info2.get("pending_tokens", rec.n_pending))
                rec.committed = bool(info2.get("committed", rec.committed))
            except Exception:
                pass

    def _sync_run_fields_locked(self, rec: ControlRecord) -> None:
        run = rec.run
        if run is None:
            return
        try:
            info = run.pass_info()
        except Exception:
            return
        rec.step_count = int(info.get("steps", rec.step_count))
        rec.n_pending = int(info.get("pending_tokens", rec.n_pending))
        rec.committed = bool(info.get("committed", rec.committed))
        rec.pass_status = str(info.get("status", rec.pass_status))

    def _adopt_own_session_state_locked(self, rec: ControlRecord) -> None:
        # Only called immediately after this control executed a real step.
        rec.revision = int(self.s.revision)
        rec.compute_revision = int(self.s.compute_revision)
        rec.sequence = self.s.sequence_fingerprint()
        rec.run_id = self.s.run_id
        rec.branch = self.s.branch if self.s.branch is not None else 0

    def _sync_boundary_locked(self, rec: ControlRecord) -> None:
        """Keep acknowledged boundary metadata bound to the current control state."""
        if rec.boundary is None:
            return
        boundary = dict(rec.boundary)
        boundary["steps"] = int(rec.step_count)
        boundary["pending_tokens"] = int(rec.n_pending)
        boundary["committed"] = bool(rec.committed)
        boundary["pass_status"] = rec.pass_status
        boundary["state"] = rec.state
        if rec.run is not None:
            boundary["next_stage"] = rec.run.next_stage
        rec.boundary = boundary

    def _release_active_locked(self, rec: ControlRecord) -> None:
        rec.sampling_live_original = None
        self._cancel_lease_timer_locked(rec)
        if self._active_id == rec.id:
            self._active_id = None

    def _cancel_lease_timer_locked(self, rec: ControlRecord) -> None:
        timer, rec.lease_timer = rec.lease_timer, None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _schedule_lease_timer_locked(self, rec: ControlRecord) -> None:
        delay = max(0.0, rec.lease_deadline - time.monotonic())
        timer = threading.Timer(delay, self._lease_timer_fired, args=(rec.id,))
        timer.daemon = True
        rec.lease_timer = timer
        timer.start()

    def _lease_timer_fired(self, control_id: str) -> None:
        with self._lock:
            if self._active_id != control_id:
                return
            rec = self._controls.get(control_id)
            if rec is None or rec.closed or rec.state not in ACTIVE_STATES:
                return
            if time.monotonic() < rec.lease_deadline:
                self._schedule_lease_timer_locked(rec)
                return
            self._expire_locked(rec)

    def _bump_cursor_locked(self, rec: ControlRecord) -> None:
        rec.cursor_seq += 1

    def _clear_runtime_refs_locked(self, rec: ControlRecord) -> None:
        rec.running_command_id = None
        rec.pause_command_id = None
        rec.pause_fingerprint = None

    def _fail_locked(self, rec: ControlRecord, reason: str, message: str) -> None:
        self._abort_pending_locked(rec, reason)
        self._release_edit_workspace_locked(rec)
        rec.state = FAILED
        rec.stop_reason = reason
        rec.failure = {"reason": reason, "message": message}
        self._sync_boundary_locked(rec)
        self._clear_runtime_refs_locked(rec)
        self._release_active_locked(rec)
        self._bump_cursor_locked(rec)
        self._cond.notify_all()

    def _expire_locked(self, rec: ControlRecord) -> None:
        self._abort_pending_locked(rec, "lease_expired")
        self._release_edit_workspace_locked(rec)
        rec.state = EXPIRED
        rec.stop_reason = "lease_expired"
        rec.failure = {"reason": "lease_expired", "message": "control lease expired; staged pass discarded"}
        self._sync_boundary_locked(rec)
        self._clear_runtime_refs_locked(rec)
        self._release_active_locked(rec)
        self._bump_cursor_locked(rec)
        self._cond.notify_all()

    def _expire_due_locked(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._active_id is None:
            return
        rec = self._controls.get(self._active_id)
        if rec is None:
            self._active_id = None
            return
        if rec.closed or rec.state not in ACTIVE_STATES:
            self._release_active_locked(rec)
            return
        if now >= rec.lease_deadline:
            self._expire_locked(rec)

    def _active_record_locked(self) -> ControlRecord | None:
        if self._active_id is None:
            return None
        rec = self._controls.get(self._active_id)
        if rec is None or rec.closed or rec.state not in ACTIVE_STATES:
            self._active_id = None
            return None
        return rec

    def _trim_controls_locked(self) -> None:
        if len(self._controls) <= self.max_controls:
            return
        for cid in list(self._controls.keys()):
            if len(self._controls) <= self.max_controls:
                break
            if cid == self._active_id:
                continue
            rec = self._controls[cid]
            if rec.state in TERMINAL_STATES or rec.closed:
                self._release_edit_workspace_locked(rec)
                self._slice_engine.purge_control(cid)
                self._controls.pop(cid, None)

    def _check_integrity_locked(self, rec: ControlRecord) -> bool:
        """Fail the control if the session changed under a suspended pass."""
        with self.s.lock:
            if rec.state in (RUNNING, PAUSE_REQUESTED) and rec.run is not None:
                # A run-until may have applied its own prompt/tokens at internal
                # boundaries before the next client acknowledgement; the runner
                # tracks that expected session state directly.
                try:
                    ok = bool(rec.run.is_valid_locked())
                except Exception:
                    ok = False
            else:
                ok = self.s.revision == rec.revision and self.s.compute_revision == rec.compute_revision
                if ok and rec.run is not None:
                    try:
                        ok = bool(rec.run.is_valid_locked())
                    except Exception:
                        ok = False
                elif ok and rec.pending is not None:
                    try:
                        ok = rec.pending._is_valid_locked()
                    except Exception:
                        ok = False
        if not ok:
            self._fail_locked(rec, "session_changed", "session revision or cache changed while the control owned the live run")
            return False
        return True

    def _integrity_error_locked(self, rec: ControlRecord, req: Any) -> ControlResult:
        result = self._record_error_locked(
            rec,
            409,
            "stale",
            "session changed while the control owned the live run; staged pass was discarded",
            action="start_new_or_close",
            reason=(rec.failure or {}).get("reason", "session_changed"),
            retryable=False,
            command_id=req.command_id,
            recovery_message="The suspended pass is stale and was discarded. Start a new debug control.",
        )
        return result

    def _expired_error_locked(self, rec: ControlRecord, req: Any) -> ControlResult:
        return self._record_error_locked(
            rec,
            410,
            "expired",
            "control lease expired; staged pass was discarded",
            action="start_new_or_close",
            reason="lease_expired",
            retryable=False,
            command_id=req.command_id,
            recovery_message="Lease expired and staged effects were discarded. Start a new control or reuse v1.",
        )

    # ----------------------------------------------------------- expectations
    def _validate_common_locked(
        self,
        rec: ControlRecord,
        req: ControlRequest,
        action: str,
        *,
        require_integrity: bool = True,
    ) -> ControlResult | None:
        """Validate active state, expected revision, cursor and session integrity.

        Returns an error result (already recorded) or None when the command may run.
        """
        if rec.closed:
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._record_error_locked(
                    rec, 409, "invalid_transition", "control is closed",
                    action="start_new", reason="closed", retryable=False, command_id=req.command_id,
                ),
            )
        if rec.state == EXPIRED:
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._expired_error_locked(rec, req),
            )
        if rec.state not in ACTIVE_STATES:
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._record_error_locked(
                    rec, 409, "invalid_transition", f"cannot {action} a control in state {rec.state}",
                    action="start_new_or_close", reason=rec.stop_reason or rec.state, retryable=False,
                    command_id=req.command_id,
                ),
            )
        # Requests from the future / stale clients are rejected without mutating.
        if req.expected_revision != rec.revision:
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._record_error_locked(
                    rec, 409, "stale",
                    f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                    action="refresh_and_retry", reason="revision_mismatch", retryable=True,
                    command_id=req.command_id,
                    recovery_message="Refresh the control snapshot and retry with its revision and cursor.",
                ),
            )
        if req.cursor != rec.cursor:
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._record_error_locked(
                    rec, 409, "stale",
                    f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                    action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
                    command_id=req.command_id,
                    recovery_message="Refresh the control snapshot and retry with its revision and cursor.",
                ),
            )
        if require_integrity and not self._check_integrity_locked(rec):
            return self._finish_result_locked(
                rec, req, canonical(self._command_payload(action, req)),
                self._integrity_error_locked(rec, req),
            )
        return None

    def _state_transition_error_locked(self, rec: ControlRecord, req: ControlRequest, action: str, allowed: set[str]) -> ControlResult | None:
        if rec.state in allowed:
            return None
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            action_hint, retryable = "wait", True
        elif rec.state in TERMINAL_STATES:
            action_hint, retryable = "start_new_or_close", False
        else:
            action_hint, retryable = "refresh", False
        return self._finish_result_locked(
            rec, req, canonical(self._command_payload(action, req)),
            self._record_error_locked(
                rec, 409, "invalid_transition", f"cannot {action} a control in state {rec.state}",
                action=action_hint, reason=f"state_{rec.state}", retryable=retryable,
                command_id=req.command_id,
            ),
        )

    def _renew_lease_locked(self, rec: ControlRecord) -> None:
        if not rec.closed and rec.state in ACTIVE_STATES:
            rec.lease_deadline = time.monotonic() + rec.lease_seconds

    def _new_control_id_locked(self) -> str:
        while True:
            cid = f"ctl-{secrets.token_hex(8)}"
            if cid not in self._controls:
                return cid

    # ---------------------------------------------------------------- start API
    def start(self, req: StartRequest) -> ControlResult:
        lease_seconds = float(req.lease_seconds if req.lease_seconds is not None else self.default_lease_seconds)
        fp_payload = {
            "action": "start",
            "expected_revision": req.expected_revision,
            "lease_seconds": round(lease_seconds, 6),
            "prompt": req.prompt,
            "prompt_mode": req.prompt_mode,
            "compose": req.compose,
            "template": req.template,
            "generate": req.generate,
            "prefill": req.prefill,
            "max_tokens": req.max_tokens,
            "manual_tokens": req.manual_tokens,
        }
        fp = canonical(fp_payload)
        with self._lock:
            # Idempotent start retry before busy/revision checks.
            if req.command_id in self._start_log:
                old_fp, stored = self._start_log[req.command_id]
                if old_fp != fp:
                    return self._generic_error(
                        409, "command_conflict", "command id was already used for a different start request",
                        action="use_new_command_id", reason="command_id_reused", retryable=False,
                        command_id=req.command_id,
                    )
                body = copy.deepcopy(stored.body)
                if isinstance(body.get("command"), dict):
                    body["command"]["replayed"] = True
                return ControlResult(stored.status, body)
            self._expire_due_locked()
            active = self._active_record_locked()
            if active is not None:
                recovery = self._recovery_for(
                    None,
                    action="wait",
                    reason="control_active",
                    retryable=True,
                    message="A debug control already owns the live session; wait, close it, or let its lease expire.",
                    state=active.state,
                    revision=active.revision,
                    session_revision=self.s.revision,
                    cursor=None,
                    valid_actions=[],
                )
                return ControlResult(423, error_body(423, "busy", "a debug control already owns the live session", recovery, command_id=req.command_id))
            if self._v1_active:
                recovery = self._recovery_for(
                    None,
                    action="retry",
                    reason="v1_generation_active",
                    retryable=True,
                    message="A v1 generation stream is running; retry start after it finishes or disconnects.",
                    state=None,
                    revision=self.s.revision,
                    session_revision=self.s.revision,
                    valid_actions=[],
                )
                return ControlResult(423, error_body(423, "busy", "v1 generation is in progress", recovery, command_id=req.command_id))
            session_revision = self.s.revision
            if req.expected_revision != session_revision:
                recovery = self._recovery_for(
                    None,
                    action="refresh_and_retry",
                    reason="revision_mismatch",
                    retryable=True,
                    message="Session revision changed; fetch /api/state and retry start with the current revision.",
                    state=None,
                    revision=session_revision,
                    session_revision=session_revision,
                    valid_actions=["start"],
                )
                return ControlResult(
                    409,
                    error_body(
                        409, "stale",
                        f"expected revision {req.expected_revision} does not match session revision {session_revision}",
                        recovery, command_id=req.command_id,
                    ),
                )
            try:
                has_prompt = req.prompt is not None or req.compose is not None
                generate_flag = (
                    bool(req.generate) if req.generate is not None
                    else bool(has_prompt or req.max_tokens is not None or req.manual_tokens is not None)
                )
                new_mode = bool(has_prompt or generate_flag or req.prefill == "serial")
                recipe = {
                    "legacy": not new_mode,
                    "compose_base": copy.deepcopy(self.s.compose),
                    "prompt": req.prompt,
                    "prompt_mode": req.prompt_mode,
                    "compose": copy.deepcopy(req.compose),
                    "template": copy.deepcopy(req.template),
                    "prefill": req.prefill,
                    "generate": bool(generate_flag),
                    "max_tokens": req.max_tokens,
                    "manual_tokens": copy.deepcopy(req.manual_tokens),
                }
                with self.s.lock:
                    if new_mode:
                        try:
                            runner = GenerationRunner(
                                self.s,
                                compose_base=self.s.compose,
                                prompt=req.prompt,
                                prompt_mode=req.prompt_mode,
                                compose=req.compose,
                                template=req.template,
                                prefill=req.prefill,
                                generate=generate_flag,
                                max_tokens=req.max_tokens,
                                manual_tokens=req.manual_tokens,
                                collect_metrics=True,
                            )
                        except ValueError as exc:
                            recovery = self._recovery_for(
                                None,
                                action="edit_prompt",
                                reason="invalid_prompt",
                                retryable=False,
                                message="Fix the prompt/compose/template or manual token request and start again.",
                                state=None,
                                revision=session_revision,
                                session_revision=session_revision,
                                valid_actions=["start"],
                            )
                            return ControlResult(400, error_body(400, "invalid_request", str(exc), recovery, command_id=req.command_id))
                        now = time.monotonic()
                        info = runner.pass_info()
                        rec = ControlRecord(
                            id=self._new_control_id_locked(),
                            capability=secrets.token_urlsafe(24),
                            created_at=now,
                            lease_seconds=lease_seconds,
                            lease_deadline=now + lease_seconds,
                            revision=self.s.revision,
                            compute_revision=self.s.compute_revision,
                            run_id=self.s.run_id,
                            branch=self.s.branch if self.s.branch is not None else 0,
                            sequence=self.s.sequence_fingerprint(),
                            pending=None,
                            run=runner,
                            n_pending=int(info["pending_tokens"]),
                            step_count=int(info["steps"]),
                            committed=bool(info["committed"]),
                            pass_status=str(info["status"]),
                            history=self._new_history_locked(),
                        )
                        start_step = None
                    else:
                        try:
                            legacy_holder: dict[str, Any] = {}

                            def legacy_probe(operation, tensor, info, _holder=legacy_holder):
                                r = _holder.get("runner")
                                return r._pass_probe(operation, tensor, info) if r is not None else None

                            pending = self.s.start_pending(step_metrics=True, step_probe=legacy_probe)
                        except ValueError as exc:
                            recovery = self._recovery_for(
                                None,
                                action="edit_context",
                                reason="cannot_start",
                                retryable=False,
                                message="Add or change context before starting a live debug run.",
                                state=None,
                                revision=session_revision,
                                session_revision=session_revision,
                                valid_actions=["start"],
                            )
                            return ControlResult(409, error_body(409, "invalid_transition", str(exc), recovery, command_id=req.command_id))
                        if pending.n_pending == 0:
                            pending.abort()
                            recovery = self._recovery_for(
                                None,
                                action="edit_context",
                                reason="nothing_pending",
                                retryable=False,
                                message="Every context token is already cached; edit the context or clear the cache before starting.",
                                state=None,
                                revision=session_revision,
                                session_revision=session_revision,
                                valid_actions=["start"],
                            )
                            return ControlResult(
                                409,
                                error_body(409, "invalid_transition", "nothing pending to debug (all context tokens are cached)", recovery, command_id=req.command_id),
                            )
                        runner = GenerationRunner(self.s, legacy_pending=pending, collect_metrics=True)
                        legacy_holder["runner"] = runner
                        now = time.monotonic()
                        rec = ControlRecord(
                            id=self._new_control_id_locked(),
                            capability=secrets.token_urlsafe(24),
                            created_at=now,
                            lease_seconds=lease_seconds,
                            lease_deadline=now + lease_seconds,
                            revision=self.s.revision,
                            compute_revision=self.s.compute_revision,
                            run_id=self.s.run_id,
                            branch=self.s.branch if self.s.branch is not None else 0,
                            sequence=self.s.sequence_fingerprint(),
                            pending=pending,
                            run=runner,
                            n_pending=int(pending.n_pending),
                            pass_status=pending.status,
                            history=self._new_history_locked(),
                        )
                        start_step = None
                    history = rec.history
                    assert history is not None
                    history.lineage = [{
                        "control_id": rec.id,
                        "branch": rec.branch,
                        "run_id": rec.run_id,
                        "event_index": 0,
                        "reason": "start",
                    }]
                    start_fps = H.envelope_fingerprints(self.s, self.s.m, self.s.tok)
                    history.start_fingerprints = copy.deepcopy(start_fps)
                    start_snap = H.session_snapshot(self.s)
                    cp = Checkpoint(
                        id="",
                        event_index=0,
                        step_index=0,
                        reason="start",
                        label="Control start",
                        created_at=time.time(),
                        snapshot=start_snap,
                        runner_state=H.capture_start_runner_state(runner, recipe, step=start_step),
                        fingerprints=start_fps,
                        bytes=H.snapshot_bytes(start_snap),
                        weight_names=H.model_weight_names(self.s.m),
                    )
                    history.add_checkpoint(cp)
                    self._controls[rec.id] = rec
                    self._active_id = rec.id
                    self._schedule_lease_timer_locked(rec)
                    self._trim_controls_locked()
                    body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False, include_capability=True)
                    result = ControlResult(200, body)
                    self._start_log[req.command_id] = (fp, ControlResult(200, copy.deepcopy(body)))
                    while len(self._start_log) > 256:
                        self._start_log.popitem(last=False)
                    return result
            except ControlError:
                raise
            except Exception as exc:
                recovery = self._recovery_for(
                    None,
                    action="retry",
                    reason="start_failed",
                    retryable=True,
                    message="Could not prepare a live pass; state was not changed.",
                    state=None,
                    revision=session_revision,
                    session_revision=self.s.revision,
                    valid_actions=["start"],
                )
                return ControlResult(500, error_body(500, "failed", f"failed to start control: {type(exc).__name__}: {exc}", recovery, command_id=req.command_id))

    # --------------------------------------------------------------- status API
    def status(self, req: StatusRequest) -> ControlResult:
        with self._lock:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                return err
            assert rec is not None
            self._expire_due_locked()
            if rec.state in ACTIVE_STATES and not rec.closed:
                self._renew_lease_locked(rec)
                if rec.state in (READY, PAUSED):
                    self._check_integrity_locked(rec)
            override = None
            stale = False
            if req.expected_revision is not None and req.expected_revision != rec.revision:
                stale = True
            if req.cursor is not None and req.cursor != rec.cursor:
                stale = True
            if stale:
                override = self._recovery_for(
                    rec,
                    action="refresh_and_retry",
                    reason="client_state_stale",
                    retryable=True,
                    message="Client revision or cursor is behind the control's acknowledged state.",
                )
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False, recovery_override=override)
            if stale:
                body["stale"] = True
            body["session_stale"] = rec.revision != self.s.revision
            return ControlResult(200, body)

    # ----------------------------------------------------- replay/history core
    def _replay_error_result_locked(
        self,
        rec: ControlRecord,
        req: Any,
        exc: ReplayError,
        *,
        status: int = 409,
        action: str = "refresh_and_retry",
        retryable: bool = False,
    ) -> ControlResult:
        recovery = self._recovery_for(
            rec,
            action=action,
            reason=exc.code,
            retryable=retryable,
            message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = copy.deepcopy(exc.details)
        if rec.history is not None:
            body["eviction"] = copy.deepcopy(rec.history.eviction)
        return ControlResult(int(status), body)

    def _prepare_replay_locked(self, rec: ControlRecord, target_event_index: int) -> ReplayRun:
        history = rec.history
        if history is None:
            raise ReplayError("event_not_recorded", "this control has no recorded history yet")
        target = int(target_event_index)
        if target >= history.next_index:
            raise ReplayError(
                "event_not_recorded",
                f"event {target} has not been recorded (recorded through {history.next_index - 1})",
                {"event_index": target, "event_total": int(history.next_index)},
            )
        if target >= 0 and target < history.event_floor:
            raise ReplayError(
                "evicted",
                f"event {target} was evicted from the bounded index (floor {history.event_floor})",
                {
                    "reason": "event_evicted",
                    "event_index": target,
                    "event_floor": int(history.event_floor),
                    "replay_floor": int(history.replay_floor()),
                    "eviction": copy.deepcopy(history.eviction),
                },
            )
        required_events = target + 1
        cp = history.find_checkpoint(required_events)
        if cp is None:
            raise ReplayError(
                "evicted",
                f"no checkpoint at or before event {target}; earliest replayable event is {history.replay_floor()}",
                {
                    "reason": "checkpoint_evicted",
                    "event_index": target,
                    "event_floor": int(history.event_floor),
                    "replay_floor": int(history.replay_floor()),
                    "eviction": copy.deepcopy(history.eviction),
                },
            )
        H.validate_checkpoint_compat(cp, self.s.m, self.s.tok)
        return ReplayRun(cp, self.s.m, self.s.tok, history.event_at, target)

    def _adopt_replay_run_locked(
        self,
        rec: ControlRecord,
        run: ReplayRun,
        target_event_index: int,
        *,
        stop_reason: str,
        reason: str,
        truncate: bool,
    ) -> dict[str, Any]:
        history = rec.history
        assert history is not None
        old_next = int(history.next_index)
        H.adopt_session(self.s, run.session)
        H.rebind_runner(run.runner, self.s)
        rec.run = run.runner
        rec.pending = getattr(run.runner, "_pending", None) if getattr(run.runner, "_legacy", False) else None
        self._sync_run_fields_locked(rec)
        rec.state = PAUSED
        rec.stop_reason = stop_reason
        step_obj = run.last_step if target_event_index >= 0 else None
        if step_obj is not None:
            rec.boundary = _boundary_from_step(
                step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
            )
        else:
            rec.boundary = None
        self._adopt_own_session_state_locked(rec)
        discarded = max(0, old_next - (int(target_event_index) + 1))
        if truncate and int(target_event_index) < old_next - 1:
            history.truncate_after(int(target_event_index), reason)
        info = run.info("recomputation")
        info.update({
            "reason": reason,
            "stop_reason": stop_reason,
            "discarded_events": int(discarded),
            "eviction": copy.deepcopy(history.eviction),
            "control_revision": int(rec.revision),
            "session_revision": int(self.s.revision),
        })
        history.last_replay = info
        return info

    def _finish_breakpoint_locked(
        self,
        rec: ControlRecord,
        rule: dict[str, Any],
        step_obj: Any,
        event: dict[str, Any],
    ) -> dict[str, Any]:
        history = rec.history
        assert history is not None
        history_rule = history.find_breakpoint(rule["id"]) or rule
        hits = int(history_rule.get("hits", 0)) + 1
        history_rule["hits"] = hits
        hit: dict[str, Any] = {
            "rule_id": str(history_rule["id"]),
            "label": str(history_rule.get("label") or ""),
            "timing": str(history_rule.get("timing") or "after"),
            "event_index": int(event["index"]),
            "operation": event.get("operation"),
            "phase": event.get("phase"),
            "stage": event.get("stage"),
            "source_layer": event.get("source_layer"),
            "slot": event.get("slot"),
            "occurrence": event.get("occurrence"),
            "address": event.get("address"),
            "hits": hits,
            "at": time.time(),
            "skipped_current_once": bool(history_rule.get("skip_current_once")),
        }
        history_rule["last_hit"] = copy.deepcopy(hit)
        if history_rule.get("skip_current_once") or str(history_rule.get("timing") or "after") == "before":
            history_rule["skip_once_index"] = int(event["index"])
        hit["skipped_current_once"] = bool(history_rule.get("skip_current_once") or str(history_rule.get("timing") or "after") == "before")
        self._sync_run_fields_locked(rec)
        if str(history_rule.get("timing") or "after") == "after":
            rec.state = PAUSED
            rec.stop_reason = "breakpoint"
            rec.boundary = _boundary_from_step(
                step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
            )
            self._adopt_own_session_state_locked(rec)
            history.last_break_hit = copy.deepcopy(hit)
            return hit
        # "before": execute nothing permanently; recompute exact inputs before
        # the matched event on an isolated clone, then adopt that paused state.
        target = int(event["index"]) - 1
        hit["stopped_event_index"] = target
        try:
            run = self._prepare_replay_locked(rec, target)
            while not run.done():
                run.step_once()
            info = self._adopt_replay_run_locked(
                rec, run, target, stop_reason="breakpoint_before", reason="breakpoint_before", truncate=True,
            )
            hit["replayed_steps"] = int(info["replayed_steps"])
            hit["from_checkpoint_event"] = int(info["from_checkpoint_event"])
            hit["replay_elapsed_ms"] = info["elapsed_ms"]
        except ReplayError as exc:
            hit["rewind_error"] = {"code": exc.code, "message": exc.message, "details": copy.deepcopy(exc.details)}
            rec.state = PAUSED
            rec.stop_reason = "breakpoint"
            rec.boundary = _boundary_from_step(
                step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
            )
            self._adopt_own_session_state_locked(rec)
        history.last_break_hit = copy.deepcopy(hit)
        return hit

    def _check_breakpoint_locked(self, rec: ControlRecord, step_obj: Any, event: dict[str, Any] | None) -> dict[str, Any] | None:
        if event is None or step_obj is None or rec.history is None or rec.run is None:
            return None
        rule = rec.history.match_breakpoint(event)
        if rule is None:
            return None
        return self._finish_breakpoint_locked(rec, rule, step_obj, event)

    def _validate_history_mutation_locked(
        self, rec: ControlRecord, req: Any, action: str, fp_payload: dict[str, Any]
    ) -> tuple[ControlResult | None, ControlResult | None]:
        """Shared auth/replay/state validation for history mutation endpoints.

        Returns (replay_result, error_result); both None means proceed.
        """
        fp = canonical(fp_payload)
        rec2, replay, err = self._auth_and_replay_locked(req, action, fp_payload)
        if err is not None:
            return None, err
        if replay is not None:
            return replay, None
        assert rec2 is not None
        # Caller passed rec by identity from lookup; keep using provided rec object.
        return None, None

    # ------------------------------------------------------------ history API
    def history(self, req: HistoryRequest) -> ControlResult:
        with self._lock:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                return err
            assert rec is not None
            self._expire_due_locked()
            history = rec.history
            if history is None:
                history = self._new_history_locked()
                rec.history = history
            sliced = history.events_slice(req.event_start, req.event_limit)
            body: dict[str, Any] = {
                "schema": CONTROL_SCHEMA,
                "version": CONTROL_VERSION,
                "ok": True,
                "control_id": rec.id,
                "state": rec.state,
                "revision": rec.revision,
                "session_revision": self.s.revision,
                "cursor": rec.cursor,
                "closed": bool(rec.closed),
                "history": history.summary(branches=self._branch_summaries_locked()),
                **sliced,
            }
            return ControlResult(200, body)

    # ------------------------------------------------------ read-only tensor slices
    def _slice_binding(self, rec: ControlRecord, session: Any) -> dict[str, Any]:
        return {
            "control_id": rec.id,
            "revision": int(rec.revision),
            "session_revision": int(session.revision),
            "compute_revision": int(rec.compute_revision),
            "cursor": rec.cursor,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "sequence": rec.sequence,
            "closed": bool(rec.closed),
        }

    def _slice_error_result(
        self,
        rec: ControlRecord | None,
        status: int,
        code: str,
        message: str,
        *,
        action: str = "refresh_and_retry",
        reason: str | None = None,
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
        session_revision: int | None = None,
    ) -> ControlResult:
        recovery = self._recovery_for(
            rec,
            action=action,
            reason=reason or code,
            retryable=retryable,
            message=message,
            session_revision=session_revision,
        )
        body = error_body(int(status), code, message, recovery)
        body["schema"] = Sl.SLICE_SCHEMA
        body["version"] = Sl.SLICE_VERSION
        if details is not None:
            body["error"]["details"] = copy.deepcopy(dict(details))
            if isinstance(details, Mapping) and "eviction" in details:
                body["eviction"] = copy.deepcopy(details["eviction"])
        return ControlResult(int(status), body)

    def _slice_error_result_from_exc(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        detail_map = copy.deepcopy(exc.details)
        status = exc.status
        if status == 413 or exc.code == "oversized":
            action, reason, retryable = "reduce_request", "budget_exceeded", False
        elif exc.code == "invalid_request":
            action, reason, retryable = "fix_request", str(detail_map.get("reason") or "invalid_request"), False
        elif exc.code == "not_a_tensor":
            action, reason, retryable = "choose_another_event", "not_a_tensor", False
        elif exc.code in ("evicted", "event_not_recorded"):
            action, reason, retryable = "choose_another_event", str(detail_map.get("reason") or exc.code), False
        elif exc.code == "cancelled":
            action, reason, retryable = "retry", "cancelled", True
        elif exc.code == "timeout":
            action, reason, retryable = "retry", "time_budget_exceeded", True
        elif exc.code == "replay_failed":
            action, reason, retryable = "retry", "replay_failed", True
        else:
            action = "refresh_and_retry"
            reason = str(detail_map.get("reason") or exc.code)
            retryable = False
        return self._slice_error_result(
            rec, status, exc.code, exc.message,
            action=action, reason=reason, retryable=retryable, details=detail_map,
        )

    def slice_cache_summary(self, control_id: str | None = None) -> dict[str, Any]:
        return self._slice_engine.cache_summary(control_id)

    def _inspect_tensor(
        self,
        req: TensorDescribeRequest | TensorSliceRequest | TensorChartRequest,
        *,
        want_page: bool,
        want_chart: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> ControlResult:
        """Read-only descriptor/slice/chart inspection without mutating live state."""
        with self._lock:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = Sl.SLICE_SCHEMA
                err.body["version"] = Sl.SLICE_VERSION
                return err
            assert rec is not None
            if int(req.expected_revision) != int(rec.revision):
                return self._slice_error_result(
                    rec, 409, "stale",
                    f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                    action="refresh_and_retry", reason="revision_mismatch", retryable=True,
                )
            if str(req.cursor) != rec.cursor:
                return self._slice_error_result(
                    rec, 409, "stale",
                    f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                    action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
                )
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._slice_error_result(
                    rec, 409, "busy",
                    "control is executing; pause before inspecting a tensor",
                    action="wait", reason="control_running", retryable=True,
                )
            history = rec.history
            if history is None:
                return self._slice_error_result(
                    rec, 409, "event_not_recorded", "this control has no recorded history yet",
                    action="choose_another_event", reason="no_history", retryable=False,
                )
            target = int(req.event_index)
            if target >= int(history.next_index):
                return self._slice_error_result(
                    rec, 409, "event_not_recorded",
                    f"event {target} has not been recorded (recorded through {int(history.next_index) - 1})",
                    action="choose_another_event", reason="event_not_recorded", retryable=False,
                    details={"event_index": target, "event_total": int(history.next_index)},
                )
            event = history.event_at(target)
            if event is None:
                return self._slice_error_result(
                    rec, 409, "evicted",
                    f"event {target} was evicted from the bounded index (floor {int(history.event_floor)})",
                    action="choose_another_event", reason="event_evicted", retryable=False,
                    details={
                        "reason": "event_evicted",
                        "event_index": target,
                        "event_floor": int(history.event_floor),
                        "replay_floor": int(history.replay_floor()),
                        "eviction": copy.deepcopy(history.eviction),
                    },
                )
            binding = self._slice_binding(rec, self.s)
            if not Sl.event_is_tensor(event):
                if not want_page and not want_chart:
                    descriptor = self._slice_engine.metadata_descriptor(event=event, binding=binding)
                    return ControlResult(200, {
                        "schema": Sl.SLICE_SCHEMA,
                        "version": Sl.SLICE_VERSION,
                        "ok": True,
                        **copy.deepcopy(binding),
                        "descriptor": descriptor,
                    })
                return self._slice_error_result(
                    rec, 409, "not_a_tensor",
                    f"event {target} ({event.get('operation')}) is execution metadata, not a tensor",
                    action="choose_another_event", reason="not_a_tensor", retryable=False,
                    details={"event_index": target, "operation": event.get("operation"), "dtype": event.get("dtype")},
                )

            # Validate the selection, page and search budgets before any recapture.
            offset = 0
            limit = 64 if want_page else 1
            search: dict[str, Any] | None = None
            try:
                if want_chart:
                    sel_dict = (
                        req.selection.model_dump(exclude_none=True)
                        if isinstance(req, TensorChartRequest) and req.selection is not None else {}
                    )
                    plan = Sl.plan_selection(event.get("shape") or [], event.get("axes") or [], sel_dict)
                    self._slice_engine.validate_chart(req.model_dump(exclude_none=True), plan)
                elif want_page:
                    sel_dict = (
                        req.selection.model_dump(exclude_none=True)
                        if isinstance(req, TensorSliceRequest) and req.selection is not None else {}
                    )
                    plan = Sl.plan_selection(event.get("shape") or [], event.get("axes") or [], sel_dict)
                    offset = int(req.offset) if isinstance(req, TensorSliceRequest) else 0
                    limit = int(req.limit) if isinstance(req, TensorSliceRequest) else 64
                    if isinstance(req, TensorSliceRequest) and req.search is not None:
                        search = req.search.model_dump(exclude_none=True)
                        Sl.validate_search_request(search, self._slice_engine.budgets)
                    self._slice_engine.validate_page_request(plan, offset=offset, limit=limit, search=search)
                else:
                    plan = Sl.plan_selection(event.get("shape") or [], event.get("axes") or [], {})
                Sl.validate_event_budget(event, self._slice_engine.budgets)
            except Sl.SliceError as exc:
                return self._slice_error_result_from_exc(rec, exc)

            cp = history.find_checkpoint(target)
            if cp is None:
                return self._slice_error_result(
                    rec, 409, "evicted",
                    f"no checkpoint at or before event {target}; earliest replayable event is {int(history.replay_floor())}",
                    action="choose_another_event", reason="checkpoint_evicted", retryable=False,
                    details={
                        "reason": "checkpoint_evicted",
                        "event_index": target,
                        "event_floor": int(history.event_floor),
                        "replay_floor": int(history.replay_floor()),
                        "eviction": copy.deepcopy(history.eviction),
                    },
                )
            try:
                H.validate_checkpoint_compat(cp, self.s.m, self.s.tok)
            except ReplayError as exc:
                return self._slice_error_result(
                    rec, 409, exc.code, exc.message,
                    action="refresh_and_retry", reason=str(exc.code), retryable=False, details=exc.details,
                )
            try:
                self._slice_engine.validate_capture_cost(event=event, cp=cp)
            except Sl.SliceError as exc:
                return self._slice_error_result_from_exc(rec, exc)

            key = Sl._snapshot_id(rec.id, cp, event, cp.fingerprints or {})
            entry = self._slice_engine.cache.get(key)
            cache_hit = entry is not None
            if entry is not None and entry.event_fingerprint != str(event.get("fingerprint") or ""):
                entry = None
                cache_hit = False
            control_id = rec.id
            model_ref = self.s.m
            tok_ref = self.s.tok
            start_session_revision = int(self.s.revision)
            recorded = {
                int(ev["index"]): ev
                for ev in history.events
                if int(cp.event_index) <= int(ev["index"]) <= target
            }

        if entry is None:
            try:
                entry = self._slice_engine.recapture(
                    control_id=control_id,
                    cp=cp,
                    model=model_ref,
                    tok=tok_ref,
                    event=event,
                    recorded=recorded,
                    cancel_event=cancel_event,
                )
            except Sl.SliceError as exc:
                with self._lock:
                    rec_now, err_now = self._lookup_auth_locked(control_id, req.owner_capability)
                    if err_now is not None:
                        err_now.body["schema"] = Sl.SLICE_SCHEMA
                        err_now.body["version"] = Sl.SLICE_VERSION
                        return err_now
                    assert rec_now is not None
                    return self._slice_error_result_from_exc(rec_now, exc)

        try:
            if want_chart:
                body = self._slice_engine.chart_response(
                    entry=entry,
                    req=req.model_dump(exclude_none=True),
                    plan=plan,
                    event=event,
                    binding=binding,
                    cache_hit=cache_hit,
                )
            elif want_page:
                body = self._slice_engine.slice_response(
                    entry=entry,
                    req={"offset": offset, "limit": limit, "search": search},
                    plan=plan,
                    event=event,
                    binding=binding,
                    cache_hit=cache_hit,
                )
            else:
                body = {
                    "schema": Sl.SLICE_SCHEMA,
                    "version": Sl.SLICE_VERSION,
                    "ok": True,
                    **copy.deepcopy(binding),
                    "descriptor": self._slice_engine.tensor_descriptor(
                        entry, event=event, binding=binding, cache_hit=cache_hit,
                    ),
                }
        except Sl.SliceError as exc:
            with self._lock:
                rec_now, err_now = self._lookup_auth_locked(control_id, req.owner_capability)
                if err_now is not None:
                    err_now.body["schema"] = Sl.SLICE_SCHEMA
                    err_now.body["version"] = Sl.SLICE_VERSION
                    return err_now
                assert rec_now is not None
                return self._slice_error_result_from_exc(rec_now, exc)

        with self._lock:
            rec_now, err_now = self._lookup_auth_locked(control_id, req.owner_capability)
            if err_now is not None:
                err_now.body["schema"] = Sl.SLICE_SCHEMA
                err_now.body["version"] = Sl.SLICE_VERSION
                return err_now
            assert rec_now is not None
            if int(rec_now.revision) != int(req.expected_revision) or rec_now.cursor != str(req.cursor):
                return self._slice_error_result(
                    rec_now, 409, "stale",
                    "control state changed while the tensor was being inspected; refresh and retry",
                    action="refresh_and_retry", reason="revision_mismatch", retryable=True,
                )
            if int(self.s.revision) != int(start_session_revision):
                return self._slice_error_result(
                    rec_now, 409, "stale",
                    "session revision changed while the tensor was being inspected; refresh and retry",
                    action="refresh_and_retry", reason="session_revision_mismatch", retryable=True,
                )
            ev_now = rec_now.history.event_at(target) if rec_now.history is not None else None
            if ev_now is None or ev_now.get("fingerprint") != event.get("fingerprint"):
                return self._slice_error_result(
                    rec_now, 409, "stale",
                    "recorded event changed while the tensor was being inspected; refresh and retry",
                    action="refresh_and_retry", reason="event_changed", retryable=True,
                )
        return ControlResult(200, body)

    def tensor_describe(self, req: TensorDescribeRequest) -> ControlResult:
        return self._inspect_tensor(req, want_page=False)

    def tensor_slice(
        self,
        req: TensorSliceRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ControlResult:
        return self._inspect_tensor(req, want_page=True, cancel_event=cancel_event)

    def tensor_chart(
        self,
        req: TensorChartRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ControlResult:
        return self._inspect_tensor(req, want_page=False, want_chart=True, cancel_event=cancel_event)

    # ------------------------------------------- activation volume (ticket 24)
    def _volume_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = Vo.VOLUME_SCHEMA
            err.body["version"] = Vo.VOLUME_VERSION
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = Vo.VOLUME_SCHEMA
            res.body["version"] = Vo.VOLUME_VERSION
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = Vo.VOLUME_SCHEMA
            res.body["version"] = Vo.VOLUME_VERSION
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before inspecting the activation volume",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = Vo.VOLUME_SCHEMA
            res.body["version"] = Vo.VOLUME_VERSION
            return rec, res
        if rec.history is None:
            res = self._slice_error_result(
                rec, 409, "event_not_recorded", "this control has no recorded history yet",
                action="choose_another_event", reason="no_history", retryable=False,
            )
            res.body["schema"] = Vo.VOLUME_SCHEMA
            res.body["version"] = Vo.VOLUME_VERSION
            return rec, res
        return rec, None

    def _volume_error_result(self, rec: ControlRecord, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = Vo.VOLUME_SCHEMA
        res.body["version"] = Vo.VOLUME_VERSION
        return res

    def _run_volume(self, req: Any, builder) -> ControlResult:
        with self._lock:
            rec, err = self._volume_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                body = builder(rec, rec.history)
            except Sl.SliceError as exc:
                return self._volume_error_result(rec, exc)
            except H.ReplayError as exc:
                return self._volume_error_result(rec, Sl.SliceError(exc.code, exc.message, status=409, details=exc.details))
            except Exception as exc:
                return self._volume_error_result(rec, Sl.SliceError(
                    "failed", f"volume calculation failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "volume_failed"},
                ))
            return ControlResult(200, body)

    def volume(self, req: VolumeRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_volume(req, lambda rec, history: Vo.build_volume(
            control_id=rec.id, rec=rec, history=history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
        ))

    def volume_graph(self, req: VolumeGraphRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_volume(req, lambda rec, history: Vo.build_graph(
            rec=rec, history=history, session=self.s, raw_req=raw,
        ))

    def volume_scalar(self, req: VolumeScalarRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_volume(req, lambda rec, history: Vo.build_scalar(
            control_id=rec.id, rec=rec, history=history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
        ))

    def volume_compare(self, req: VolumeCompareRequest) -> ControlResult:
        a = req.a.model_dump(exclude_none=True)
        b = req.b.model_dump(exclude_none=True)
        return self._run_volume(req, lambda rec, history: Vo.build_compare(
            control_id=rec.id, rec=rec, history=history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets,
            a_request=a, b_request=b,
        ))

    # ------------------------------------------- attention 3D graph (ticket 25)
    def _attention3d_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = At.ATTENTION3D_SCHEMA
            err.body["version"] = At.ATTENTION3D_VERSION
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = At.ATTENTION3D_SCHEMA
            res.body["version"] = At.ATTENTION3D_VERSION
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = At.ATTENTION3D_SCHEMA
            res.body["version"] = At.ATTENTION3D_VERSION
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before inspecting the attention graph",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = At.ATTENTION3D_SCHEMA
            res.body["version"] = At.ATTENTION3D_VERSION
            return rec, res
        if rec.history is None:
            res = self._slice_error_result(
                rec, 409, "event_not_recorded", "this control has no recorded history yet",
                action="choose_another_event", reason="no_history", retryable=False,
            )
            res.body["schema"] = At.ATTENTION3D_SCHEMA
            res.body["version"] = At.ATTENTION3D_VERSION
            return rec, res
        return rec, None

    def _attention3d_error_result(self, rec: ControlRecord, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = At.ATTENTION3D_SCHEMA
        res.body["version"] = At.ATTENTION3D_VERSION
        return res

    def attention3d(self, req: Attention3DRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        with self._lock:
            rec, err = self._attention3d_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    body = At.build_attention3d(
                        control_id=rec.id, rec=rec, history=rec.history, session=self.s,
                        model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
                    )
            except Sl.SliceError as exc:
                return self._attention3d_error_result(rec, exc)
            except H.ReplayError as exc:
                return self._attention3d_error_result(rec, Sl.SliceError(exc.code, exc.message, status=409, details=exc.details))
            except Exception as exc:
                return self._attention3d_error_result(rec, Sl.SliceError(
                    "failed", f"attention graph calculation failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "attention3d_failed"},
                ))
            return ControlResult(200, body)

    # ------------------------------------- 3D cache / parameter storage (27)
    def _memory3d_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = Mem.MEMORY3D_SCHEMA
            err.body["version"] = Mem.MEMORY3D_VERSION
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = Mem.MEMORY3D_SCHEMA
            res.body["version"] = Mem.MEMORY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "revision_mismatch"
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = Mem.MEMORY3D_SCHEMA
            res.body["version"] = Mem.MEMORY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "cursor_mismatch"
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before inspecting cache and parameter storage",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = Mem.MEMORY3D_SCHEMA
            res.body["version"] = Mem.MEMORY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "control_running"
            return rec, res
        if rec.state == EXPIRED:
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Mem.MEMORY3D_SCHEMA
            out.body["version"] = Mem.MEMORY3D_VERSION
            return rec, out
        return rec, None

    def _memory3d_error_result(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = Mem.MEMORY3D_SCHEMA
        res.body["version"] = Mem.MEMORY3D_VERSION
        res.body["ok"] = False
        return res

    def memory3d(self, req: Memory3DRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        with self._lock:
            rec, err = self._memory3d_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    body = Mem.build_memory3d(
                        control_id=rec.id, rec=rec, history=rec.history, session=self.s,
                        model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
                    )
            except Sl.SliceError as exc:
                return self._memory3d_error_result(rec, exc)
            except Exception as exc:
                return self._memory3d_error_result(rec, Sl.SliceError(
                    "failed", f"memory storage calculation failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "memory3d_failed"},
                ))
            body.setdefault("schema", Mem.MEMORY3D_SCHEMA)
            body.setdefault("version", Mem.MEMORY3D_VERSION)
            body.setdefault("ok", True)
            return ControlResult(200, body)

    # ------------------------- explicit patching / attribution experiments (28)
    def _circuits_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = Cir.CIRCUITS_SCHEMA
            err.body["version"] = Cir.CIRCUITS_VERSION
            err.body["ok"] = False
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = Cir.CIRCUITS_SCHEMA
            res.body["version"] = Cir.CIRCUITS_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "revision_mismatch"
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = Cir.CIRCUITS_SCHEMA
            res.body["version"] = Cir.CIRCUITS_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "cursor_mismatch"
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before running isolated experiments",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = Cir.CIRCUITS_SCHEMA
            res.body["version"] = Cir.CIRCUITS_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "control_running"
            return rec, res
        if rec.state == EXPIRED:
            self._circuit_jobs.cancel_control(rec.id)
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Cir.CIRCUITS_SCHEMA
            out.body["version"] = Cir.CIRCUITS_VERSION
            out.body["ok"] = False
            return rec, out
        if rec.closed or rec.state in (CANCELLED, FAILED):
            self._circuit_jobs.cancel_control(rec.id)
            res = self._slice_error_result(
                rec, 409, "invalid_transition",
                "explicit experiments require a live paused/ready control; this control is closed or stopped",
                action="start_new", reason="control_not_paused", retryable=False,
            )
            res.body["schema"] = Cir.CIRCUITS_SCHEMA
            res.body["version"] = Cir.CIRCUITS_VERSION
            res.body["ok"] = False
            return rec, res
        return rec, None

    def _circuits_error_result(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = Cir.CIRCUITS_SCHEMA
        res.body["version"] = Cir.CIRCUITS_VERSION
        res.body["ok"] = False
        return res

    def _circuit_binding_locked(self, rec: ControlRecord) -> dict[str, Any]:
        history = rec.history
        return {
            "control_id": rec.id,
            "revision": int(rec.revision),
            "session_revision": int(self.s.revision),
            "compute_revision": int(rec.compute_revision),
            "model_version": int(getattr(self.s.m, "version", 0)),
            "cache_version": int(getattr(getattr(self.s, "cache", None), "version", 0)),
            "cursor": rec.cursor,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_branch": getattr(self.s, "branch", None),
            "sequence": rec.sequence or (self.s.sequence_fingerprint() if hasattr(self.s, "sequence_fingerprint") else None),
            "state": rec.state,
            "paused": bool(rec.state in (READY, PAUSED, COMPLETE) and not rec.closed),
            "closed": bool(rec.closed),
            "recorded_through_event": int(history.next_index) - 1 if history is not None else None,
            "event_total": int(history.next_index) if history is not None else None,
            "model_space": Cir.model_space_snapshot(self.s.m, self.s.tok),
        }

    def _circuit_job_error_locked(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        return self._circuits_error_result(rec, exc)

    def _circuit_job_lookup_locked(self, rec: ControlRecord, req: Any, *, require_binding: bool = True):
        job = self._circuit_jobs.get(req.job_id)
        if job is None or job.control_id != rec.id:
            raise Sl.SliceError("not_found", "unknown experiment job id", status=404, details={"reason": "unknown_job"})
        if require_binding:
            checks = [
                (int(job.binding.get("revision", -1)), int(rec.revision), "control_revision"),
                (str(job.binding.get("cursor", "")), str(rec.cursor), "control_cursor"),
                (int(job.binding.get("session_revision", -1)), int(self.s.revision), "session_revision"),
                (int(job.binding.get("model_version", -1)), int(getattr(self.s.m, "version", 0)), "model_version"),
            ]
            mismatches = [name for a, b, name in checks if a != b]
            if mismatches:
                try:
                    self._circuit_jobs.cancel(req.job_id, control_id=rec.id, wait_timeout=0.5)
                except Exception:
                    pass
                raise Sl.SliceError(
                    "stale",
                    "experiment job is bound to a different control/session/model revision; start a new experiment",
                    status=409,
                    details={
                        "reason": "binding_changed", "mismatches": mismatches,
                        "bound_revision": job.binding.get("revision"), "current_revision": rec.revision,
                        "bound_cursor": job.binding.get("cursor"), "current_cursor": rec.cursor,
                        "bound_session_revision": job.binding.get("session_revision"), "current_session_revision": self.s.revision,
                        "bound_model_version": job.binding.get("model_version"), "current_model_version": int(getattr(self.s.m, "version", 0)),
                    },
                )
        return job

    def circuits_start(self, req: CircuitJobStartRequest, *, on_unit=None) -> ControlResult:
        with self._lock:
            rec, err = self._circuits_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    plan = Cir.prepare_experiment(
                        self.s.m, self.s.tok, req.experiment,
                        max_runs=req.max_runs,
                    )
                    binding = self._circuit_binding_locked(rec)
                    scope = copy.deepcopy(self.s.viewport_scope(self.s.m, plan=getattr(rec, "plan", None)))
                    # Detached snapshot references bound to model_version; model.forward reads only the snapshot.
                    W = {k: v.detach() for k, v in self.s.m.W.items()}
                    knobs = copy.deepcopy(self.s.m.knobs)
                    norm_eps = copy.deepcopy(getattr(self.s.m, "norm_eps_overrides", None))
                    job = self._circuit_jobs.start_job(
                        plan, control_id=rec.id, binding=binding, scope=scope,
                        W=W, knobs=knobs, norm_eps=norm_eps,
                        command_id=req.command_id, on_unit=on_unit,
                    )
                return ControlResult(200, job.snapshot())
            except Sl.SliceError as exc:
                return self._circuits_error_result(rec, exc)
            except Exception as exc:
                return self._circuits_error_result(rec, Sl.SliceError(
                    "failed", f"experiment start failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "circuits_start_failed"},
                ))

    def circuits_status(self, req: CircuitJobRequest) -> ControlResult:
        with self._lock:
            rec, err = self._circuits_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._circuit_job_lookup_locked(rec, req, require_binding=True)
            except Sl.SliceError as exc:
                return self._circuit_job_error_locked(rec, exc)
            body = job.snapshot()
            return ControlResult(200, body)

    def circuits_cancel(self, req: CircuitJobRequest) -> ControlResult:
        with self._lock:
            rec, err = self._circuits_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._circuit_job_lookup_locked(rec, req, require_binding=False)
            except Sl.SliceError as exc:
                return self._circuit_job_error_locked(rec, exc)
            job_id = job.id
        try:
            job = self._circuit_jobs.cancel(job_id, control_id=rec.id, wait_timeout=5.0)
        except Sl.SliceError as exc:
            return self._circuit_job_error_locked(rec, exc)
        return ControlResult(200, job.snapshot())

    def circuits_resume(self, req: CircuitJobResumeRequest) -> ControlResult:
        with self._lock:
            rec, err = self._circuits_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._circuit_job_lookup_locked(rec, req, require_binding=True)
                job = self._circuit_jobs.resume(job.id, control_id=rec.id)
            except Sl.SliceError as exc:
                return self._circuit_job_error_locked(rec, exc)
            return ControlResult(200, job.snapshot())

    # ------------------------------------ stepped branch generation / search (29)
    def _search_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = Srch.SEARCH_SCHEMA
            err.body["version"] = Srch.SEARCH_VERSION
            err.body["ok"] = False
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = Srch.SEARCH_SCHEMA
            res.body["version"] = Srch.SEARCH_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "revision_mismatch"
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = Srch.SEARCH_SCHEMA
            res.body["version"] = Srch.SEARCH_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "cursor_mismatch"
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before stepping isolated branch search",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = Srch.SEARCH_SCHEMA
            res.body["version"] = Srch.SEARCH_VERSION
            res.body["ok"] = False
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "control_running"
            return rec, res
        if rec.state == EXPIRED:
            self._search_jobs.cancel_control(rec.id)
            out = self._expired_error_locked(rec, req)
            out.body["schema"] = Srch.SEARCH_SCHEMA
            out.body["version"] = Srch.SEARCH_VERSION
            out.body["ok"] = False
            return rec, out
        if rec.closed or rec.state in (CANCELLED, FAILED):
            self._search_jobs.cancel_control(rec.id)
            res = self._slice_error_result(
                rec, 409, "invalid_transition",
                "branch search requires a live paused/ready control; this control is closed or stopped",
                action="start_new", reason="control_not_paused", retryable=False,
            )
            res.body["schema"] = Srch.SEARCH_SCHEMA
            res.body["version"] = Srch.SEARCH_VERSION
            res.body["ok"] = False
            return rec, res
        return rec, None

    def _search_error_result(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = Srch.SEARCH_SCHEMA
        res.body["version"] = Srch.SEARCH_VERSION
        res.body["ok"] = False
        return res

    def _search_binding_locked(self, rec: ControlRecord) -> dict[str, Any]:
        history = rec.history
        return {
            "control_id": rec.id,
            "revision": int(rec.revision),
            "session_revision": int(self.s.revision),
            "compute_revision": int(rec.compute_revision),
            "model_version": int(getattr(self.s.m, "version", 0)),
            "cache_version": int(getattr(getattr(self.s, "cache", None), "version", 0)),
            "cursor": rec.cursor,
            "run_id": rec.run_id,
            "branch": int(rec.branch if rec.branch is not None else 0),
            "session_branch": getattr(self.s, "branch", None),
            "sequence": rec.sequence or (self.s.sequence_fingerprint() if hasattr(self.s, "sequence_fingerprint") else None),
            "state": rec.state,
            "paused": bool(rec.state in (READY, PAUSED, COMPLETE) and not rec.closed),
            "closed": bool(rec.closed),
            "recorded_through_event": int(history.next_index) - 1 if history is not None else None,
            "event_total": int(history.next_index) if history is not None else None,
        }

    def _search_job_lookup_locked(self, rec: ControlRecord, req: Any, *, require_binding: bool = True):
        job = self._search_jobs.get(req.job_id)
        if job is None or job.control_id != rec.id:
            raise Sl.SliceError("not_found", "unknown search job id", status=404, details={"reason": "unknown_job"})
        if require_binding:
            checks = [
                (int(job.binding.get("revision", -1)), int(rec.revision), "control_revision"),
                (str(job.binding.get("cursor", "")), str(rec.cursor), "control_cursor"),
                (int(job.binding.get("session_revision", -1)), int(self.s.revision), "session_revision"),
                (int(job.binding.get("model_version", -1)), int(getattr(self.s.m, "version", 0)), "model_version"),
            ]
            mismatches = [name for a, b, name in checks if a != b]
            if mismatches:
                self._search_jobs.cancel_control(rec.id)
                raise Sl.SliceError(
                    "stale",
                    "search job is bound to a different control/session/model revision; start a new search",
                    status=409,
                    details={
                        "reason": "binding_changed", "mismatches": mismatches,
                        "bound_revision": job.binding.get("revision"), "current_revision": rec.revision,
                        "bound_cursor": job.binding.get("cursor"), "current_cursor": rec.cursor,
                        "bound_session_revision": job.binding.get("session_revision"), "current_session_revision": self.s.revision,
                        "bound_model_version": job.binding.get("model_version"), "current_model_version": int(getattr(self.s.m, "version", 0)),
                    },
                )
        return job

    def search_start(self, req: SearchJobStartRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    binding = self._search_binding_locked(rec)
                    scope = copy.deepcopy(self.s.viewport_scope(self.s.m, plan=getattr(rec, "plan", None)))
                    snapshot = Srch.capture_live_snapshot(self.s, include_prompt=True)
                    job = self._search_jobs.start_job(
                        req.search, control_id=rec.id, binding=binding, scope=scope, snapshot=snapshot,
                        command_id=req.command_id,
                    )
                return ControlResult(200, job.snapshot())
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search start failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_start_failed"},
                ))

    def search_status(self, req: SearchJobRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            return ControlResult(200, job.snapshot())

    def _search_command_fingerprint(self, action: str, req: Any, payload: Any = None) -> str:
        return Srch._canon({
            "action": str(action),
            "control_id": str(req.control_id),
            "job_id": str(req.job_id),
            "expected_revision": int(req.expected_revision),
            "cursor": str(req.cursor),
            "payload": copy.deepcopy(payload if payload is not None else {}),
        })

    def search_step(self, req: SearchStepRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
                fp = self._search_command_fingerprint("step_depth", req, {})
                cid = getattr(req, "command_id", None)
                body = job.execute(cid, fp, job.engine.step)
                return ControlResult(200, body)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search step failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_step_failed"},
                ))

    def search_phase(self, req: SearchPhaseRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
                action = str(req.action or "next")
                fp = self._search_command_fingerprint(f"phase:{action}", req, {"phase_action": action})
                cid = getattr(req, "command_id", None)
                body = job.execute(cid, fp, lambda: job.engine.advance_phase(action))
                return ControlResult(200, body)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search phase failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_phase_failed"},
                ))

    def search_configure(self, req: SearchConfigureRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
                fp = self._search_command_fingerprint("configure", req, req.config)
                cid = getattr(req, "command_id", None)
                body = job.execute(cid, fp, lambda: job.engine.configure(req.config))
                return ControlResult(200, body)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search configure failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_configure_failed"},
                ))

    def search_restore(self, req: SearchRestoreRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
                fp = self._search_command_fingerprint("restore", req, {"node_id": req.node_id})
                cid = getattr(req, "command_id", None)
                body = job.execute(cid, fp, lambda: job.engine.restore_node(req.node_id))
                return ControlResult(200, body)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search restore failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_restore_failed"},
                ))

    def search_fork(self, req: SearchForkRequest) -> ControlResult:
        with self._lock:
            rec, err = self._search_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            old_id = rec.id
            try:
                job = self._search_job_lookup_locked(rec, req, require_binding=True)
                with self.s.lock:
                    live_snapshot = H.session_snapshot(self.s)
                    branch_id = max([int(k) for k in (live_snapshot.get("branches") or {}).keys()] + [0]) + 1
                    new_revision = int(self.s.revision) + 1
                with job._lock:
                    payload = job.engine.fork_payload(
                        req.node_id, live_snapshot,
                        branch_id=int(branch_id), revision=int(new_revision),
                        branch_name=f"search fork · {req.node_id}",
                    )
                meta = copy.deepcopy(payload["metadata"])
                cloned_session = H.clone_session_from_snapshot(self.s.m, self.s.tok, payload["snapshot"])
                prompt_spec = copy.deepcopy(payload["prompt_spec"])
                prompt_ids_meta = [int(x) for x in (meta.get("prompt_ids") or [])]
                prompt_text_meta = str(meta.get("prompt_text") if meta.get("prompt_text") is not None else (prompt_spec.get("raw") or ""))
                # Build the pinned prompt view from the exact shared-prefix tokens so token strip
                # indices, cache slots and continuation output tokens align without a gap.
                segments = [{
                    "kind": "content", "source": "raw", "message_index": None, "role": "raw",
                    "start": 0, "end": len(prompt_text_meta), "text": prompt_text_meta, "template": False,
                }] if prompt_text_meta else []
                rendered = {
                    "mode": "raw", "rendered_text": prompt_text_meta, "segments": segments,
                    "template": None, "used_template": None, "default_system_applied": False,
                    "template_spans": [], "mapping_approximate": False,
                }
                tok_obj = self.s.tok
                enc_tokens = []
                cursor = 0
                special_map = dict(getattr(tok_obj, "special", {}) or {})
                special_ids = set(special_map.values())
                for idx_t, tid_t in enumerate(prompt_ids_meta):
                    info_t: dict[str, Any] = {}
                    try:
                        if hasattr(tok_obj, "info"):
                            raw_info = tok_obj.info(int(tid_t))
                            if isinstance(raw_info, Mapping):
                                info_t = dict(raw_info)
                    except Exception:
                        info_t = {}
                    if info_t.get("text") is not None:
                        txt_t = str(info_t["text"])
                    else:
                        try:
                            txt_t = str(tok_obj.text(int(tid_t)))
                        except Exception:
                            txt_t = str(int(tid_t))
                    if info_t.get("piece") is not None:
                        piece_t = str(info_t["piece"])
                    else:
                        try:
                            piece_t = str(tok_obj.piece(int(tid_t)))
                        except Exception:
                            piece_t = txt_t
                    start_t = cursor
                    end_t = min(len(prompt_text_meta), cursor + len(txt_t or piece_t))
                    cursor = end_t
                    is_special_t = bool(info_t.get("special", False)) or int(tid_t) in special_ids or piece_t in special_map or txt_t in special_map
                    enc_tokens.append({
                        "index": idx_t, "id": int(tid_t), "piece": piece_t, "text": txt_t,
                        "offsets": [start_t, end_t], "rendered_span": [start_t, end_t],
                        "source": "raw", "source_text": "raw", "message_index": None,
                        "source_span": [0, len(txt_t)], "segments": [{"kind": "content", "start": 0, "end": len(prompt_text_meta), "source": "raw", "template": False}] if segments else [],
                        "template": False, "special": bool(is_special_t),
                        "special_kind": ("raw" if is_special_t else None), "special_source": ("raw" if is_special_t else None),
                        "ambiguous": False, "ambiguous_template": False, "ambiguous_bytes": False, "ambiguous_reasons": [],
                    })
                encoding = {
                    "ids": list(prompt_ids_meta), "tokens": enc_tokens, "offsets": [t["offsets"] for t in enc_tokens],
                    "source_segments": segments, "rendered_text": prompt_text_meta, "mode": "raw",
                    "encoder": "search_fork_prefix_tokens", "special_tokens": {"raw": [], "chat": []},
                    "ambiguous_tokens": [], "ambiguous_byte_tokens": [], "ambiguous_template_tokens": [],
                    "source_units": [],
                }
                cont_ids = [int(x) for x in (payload["metadata"].get("continuation_ids") or [])]
                cont_tokens = list(payload["metadata"].get("tokens") or [])
                prompt_count = int(payload["metadata"].get("prompt_token_count") or 0)
                output_tokens = []
                for i, tid in enumerate(cont_ids):
                    info = cont_tokens[i] if i < len(cont_tokens) and isinstance(cont_tokens[i], Mapping) else {}
                    ctx_index = prompt_count + i
                    tok_ctx = cloned_session.ctx[ctx_index] if 0 <= ctx_index < len(cloned_session.ctx) else {}
                    output_tokens.append({
                        "index": int(ctx_index),
                        "uid": int(tok_ctx.get("uid", i + 1)),
                        "id": int(tid),
                        "text": info.get("text"),
                        "piece": str(info.get("piece", info.get("text"))),
                        "special": bool(info.get("special", False)),
                        "position": float(cloned_session.eff_pos(ctx_index)) if hasattr(cloned_session, "eff_pos") else float(ctx_index),
                        "predicting_position": float(cloned_session.eff_pos(ctx_index)) if hasattr(cloned_session, "eff_pos") else float(ctx_index),
                        "consuming_position": float(cloned_session.eff_pos(ctx_index)) if hasattr(cloned_session, "eff_pos") else float(ctx_index),
                        "manual": False,
                        "ambiguous_bytes": False,
                    })
                max_tokens = int(req.max_tokens) if req.max_tokens is not None else min(4096, len(cont_ids) + 8)
                phase = "decode" if cont_ids else "prefill"
                fork_details = {
                    "search_job_id": job.id,
                    "node_id": req.node_id,
                    "edge_id": payload["metadata"].get("edge_id"),
                    "depth": payload["metadata"].get("depth"),
                    "prompt_token_count": prompt_count,
                    "continuation_ids": cont_ids,
                    "cache": copy.deepcopy(payload["metadata"].get("cache_digest")),
                    "rng_digest": payload["metadata"].get("rng_digest"),
                    "sampler_mode": payload["metadata"].get("sampler_mode"),
                    "value_kind": "derived",
                }
                step_obj = StageStep(
                    index=0, operation="forward", slot=-1, source_layer=-1, occurrence=0,
                    address=None, dtype="metadata", axes=(), shape=(), phase=phase, stage="forward",
                    details=fork_details,
                )
                runner = GenerationRunner.from_forked_context(
                    cloned_session,
                    prompt_spec=prompt_spec,
                    rendered=rendered,
                    encoding=encoding,
                    output_ids=cont_ids,
                    output_tokens=output_tokens,
                    output_text=str(payload["metadata"].get("text") or ""),
                    last_logits=payload["last_logits"],
                    phase=phase,
                    max_tokens=max_tokens,
                    step_obj=step_obj,
                    details=fork_details,
                )
                # All artifacts built successfully; atomically close old control, adopt forked session and start new live control.
                self._search_jobs.cancel_control(old_id)
                self._abort_pending_locked(rec, "forked_to_search")
                rec.state = CANCELLED
                rec.stop_reason = "forked_to_search"
                rec.pass_status = "aborted"
                rec.closed = True
                rec.failure = None
                self._release_active_locked(rec)
                self._clear_runtime_refs_locked(rec)
                self._bump_cursor_locked(rec)
                self._cond.notify_all()
                with self.s.lock:
                    H.adopt_session(self.s, cloned_session)
                    H.rebind_runner(runner, self.s)
                now = time.monotonic()
                lease_seconds = float(req.lease_seconds if req.lease_seconds is not None else self.default_lease_seconds)
                history = self._new_history_locked()
                lineage = copy.deepcopy(rec.history.lineage if rec.history is not None else [])
                lineage.append({
                    "control_id": rec.id,
                    "branch": rec.branch,
                    "run_id": rec.run_id,
                    "event_index": payload["metadata"].get("depth"),
                    "reason": "search_fork",
                    "search_job_id": job.id,
                    "search_node_id": req.node_id,
                    "search_edge_id": payload["metadata"].get("edge_id"),
                })
                history.lineage = lineage
                start_fps = H.envelope_fingerprints(self.s, self.s.m, self.s.tok)
                history.start_fingerprints = copy.deepcopy(start_fps)
                start_snap = H.session_snapshot(self.s)
                cp = Checkpoint(
                    id="", event_index=0, step_index=0,
                    reason="search_fork",
                    label=f"Search fork · node {req.node_id}",
                    created_at=time.time(),
                    snapshot=start_snap,
                    runner_state=H.capture_cycle_runner_state(runner, step_obj),
                    fingerprints=start_fps,
                    bytes=H.snapshot_bytes(start_snap),
                    weight_names=H.model_weight_names(self.s.m),
                )
                history.add_checkpoint(cp)
                new_rec = ControlRecord(
                    id=self._new_control_id_locked(),
                    capability=secrets.token_urlsafe(24),
                    created_at=now,
                    lease_seconds=lease_seconds,
                    lease_deadline=now + lease_seconds,
                    revision=int(self.s.revision),
                    compute_revision=int(self.s.compute_revision),
                    run_id=self.s.run_id,
                    branch=int(self.s.branch if self.s.branch is not None else 0),
                    sequence=self.s.sequence_fingerprint() if hasattr(self.s, "sequence_fingerprint") else "",
                    pending=None,
                    run=runner,
                    n_pending=0,
                    state=PAUSED,
                    stop_reason="search_fork",
                    pass_status="paused",
                    committed=True,
                    step_count=0,
                    history=history,
                )
                new_rec.boundary = _boundary_from_step(
                    step_obj, new_rec, committed=True, state=PAUSED, meta=runner.boundary_meta(),
                )
                self._controls[new_rec.id] = new_rec
                self._active_id = new_rec.id
                self._schedule_lease_timer_locked(new_rec)
                self._trim_controls_locked()
                body = self._snapshot_locked(new_rec, command_id=req.command_id, replayed=False, include_capability=True)
                meta.update({
                    "parent_control_id": old_id,
                    "control_id": new_rec.id,
                    "branch_id": int(new_rec.branch),
                    "session_revision": int(self.s.revision),
                    "model_version": int(getattr(self.s.m, "version", 0)),
                    "max_tokens": max_tokens,
                    "forked_at": time.time(),
                    "isolated": True,
                    "parent_closed": True,
                })
                body["search_fork"] = meta
                return ControlResult(200, body)
            except Sl.SliceError as exc:
                return self._search_error_result(rec, exc)
            except Exception as exc:
                return self._search_error_result(rec, Sl.SliceError(
                    "failed", f"search fork failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": "search_fork_failed"},
                ))

    # ------------------------------------- embedding geometry / residual paths (26)
    def _geometry_auth_locked(self, req: Any) -> tuple[ControlRecord | None, ControlResult | None]:
        rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
        if err is not None:
            err.body["schema"] = Geom.GEOMETRY3D_SCHEMA
            err.body["version"] = Geom.GEOMETRY3D_VERSION
            return None, err
        assert rec is not None
        if int(req.expected_revision) != int(rec.revision):
            res = self._slice_error_result(
                rec, 409, "stale",
                f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                action="refresh_and_retry", reason="revision_mismatch", retryable=True,
            )
            res.body["schema"] = Geom.GEOMETRY3D_SCHEMA
            res.body["version"] = Geom.GEOMETRY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "revision_mismatch"
            return rec, res
        if str(req.cursor) != rec.cursor:
            res = self._slice_error_result(
                rec, 409, "stale",
                f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
            )
            res.body["schema"] = Geom.GEOMETRY3D_SCHEMA
            res.body["version"] = Geom.GEOMETRY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "cursor_mismatch"
            return rec, res
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            res = self._slice_error_result(
                rec, 409, "busy",
                "control is executing; pause before inspecting embedding geometry",
                action="wait", reason="control_running", retryable=True,
            )
            res.body["schema"] = Geom.GEOMETRY3D_SCHEMA
            res.body["version"] = Geom.GEOMETRY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "control_running"
            return rec, res
        if rec.history is None:
            res = self._slice_error_result(
                rec, 409, "event_not_recorded", "this control has no recorded history yet",
                action="choose_another_event", reason="no_history", retryable=False,
            )
            res.body["schema"] = Geom.GEOMETRY3D_SCHEMA
            res.body["version"] = Geom.GEOMETRY3D_VERSION
            res.body.setdefault("error", {}).setdefault("details", {})["reason"] = "no_history"
            return rec, res
        return rec, None

    def _geometry_error_result(self, rec: ControlRecord | None, exc: Sl.SliceError) -> ControlResult:
        res = self._slice_error_result_from_exc(rec, exc)
        res.body["schema"] = Geom.GEOMETRY3D_SCHEMA
        res.body["version"] = Geom.GEOMETRY3D_VERSION
        res.body["ok"] = False
        return res

    def _geometry_apply_error_locked(self, rec: ControlRecord, req: Any, exc: Sl.SliceError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif status == 404:
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = Geom.GEOMETRY3D_SCHEMA
        body["version"] = Geom.GEOMETRY3D_VERSION
        body["ok"] = False
        body["control_id"] = rec.id
        body["revision"] = rec.revision
        body["session_revision"] = self.s.revision
        body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _geometry_workspace_active(self, rec: ControlRecord) -> bool:
        ws = getattr(rec, "geometry_workspace", None)
        return bool(ws is not None and getattr(ws, "entries", None))

    def _run_geometry_read(self, req: Any, builder, *, label: str = "geometry") -> ControlResult:
        with self._lock:
            rec, err = self._geometry_auth_locked(req)
            if err is not None:
                return err
            assert rec is not None
            try:
                with self.s.lock:
                    body = builder(rec)
            except Sl.SliceError as exc:
                return self._geometry_error_result(rec, exc)
            except H.ReplayError as exc:
                return self._geometry_error_result(rec, Sl.SliceError(exc.code, exc.message, status=409, details=exc.details))
            except Exception as exc:
                return self._geometry_error_result(rec, Sl.SliceError(
                    "failed", f"{label} calculation failed: {type(exc).__name__}: {exc}", status=500,
                    details={"reason": f"{label}_failed"},
                ))
            body.setdefault("schema", Geom.GEOMETRY3D_SCHEMA)
            body.setdefault("version", Geom.GEOMETRY3D_VERSION)
            body.setdefault("ok", True)
            return ControlResult(200, body)

    def geometry3d(self, req: Geometry3DRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_geometry_read(req, lambda rec: Geom.build_geometry3d(
            control_id=rec.id, rec=rec, history=rec.history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
        ), label="geometry")

    def geometry3d_basis(self, req: Geometry3DBasisRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        action = str(req.action or "fit").strip().lower()

        def go(rec: ControlRecord):
            if action == "reset":
                if self._geometry_workspace_active(rec):
                    raise Geom._err(
                        "invalid_transition",
                        "isolated geometry workspace edits are active; reset the geometry workspace before resetting the frozen basis",
                        status=409, reason="workspace_edits_active",
                        hint="Call /api/control/geometry3d/edit/apply with op=reset first.",
                    )
                cleared = rec.geometry_basis is not None
                rec.geometry_basis = None
                scope = Vo._scope_copy(self.s)
                binding = Vo._binding(rec, self.s, rec.history, "geometry_basis_reset")
                binding["scope"] = scope
                return {
                    "schema": Geom.GEOMETRY3D_SCHEMA, "version": Geom.GEOMETRY3D_VERSION, "ok": True,
                    "action": "reset", "frozen": False, "cleared": bool(cleared),
                    "basis": None, "basis_id": None,
                    "space": Geom._current_space(self.s.m, self.s.tok),
                    **binding,
                    "parent_untouched": True,
                    "labels": {
                        "reset": "explicitly cleared the frozen basis on this control record; the next geometry view auto-fits an ephemeral basis for display unless a new basis is explicitly fitted and frozen",
                    },
                }
            if action != "fit":
                raise Geom._err("invalid_request", f"unknown geometry basis action {action!r}", reason="invalid_basis_action", allowed=["fit", "reset"])
            if self._geometry_workspace_active(rec):
                raise Geom._err(
                    "invalid_transition",
                    "isolated geometry workspace edits are active; reset the geometry workspace before fitting a new frozen basis",
                    status=409, reason="workspace_edits_active",
                    hint="Call /api/control/geometry3d/edit/apply with op=reset first.",
                )
            return Geom.build_geometry_basis(
                control_id=rec.id, rec=rec, history=rec.history, session=self.s,
                model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
            )

        return self._run_geometry_read(req, go, label="geometry_basis")

    def geometry3d_neighbors(self, req: Geometry3DNeighborsRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_geometry_read(req, lambda rec: Geom.build_geometry_neighbors(
            control_id=rec.id, rec=rec, history=rec.history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
        ), label="geometry_neighbors")

    def geometry3d_distance(self, req: Geometry3DDistanceRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        return self._run_geometry_read(req, lambda rec: Geom.build_geometry_distance(
            control_id=rec.id, rec=rec, history=rec.history, session=self.s,
            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, raw_req=raw,
        ), label="geometry_distance")

    def geometry3d_search(self, req: Geometry3DSearchRequest) -> ControlResult:
        def go(rec: ControlRecord):
            res = Geom.search_vocab(self.s.m, self.s.tok, req.query, req.limit)
            binding = Vo._binding(rec, self.s, rec.history, "geometry_vocab_search")
            binding["scope"] = Vo._scope_copy(self.s)
            return {
                "schema": Geom.GEOMETRY3D_SCHEMA, "version": Geom.GEOMETRY3D_VERSION, "ok": True,
                **res, **binding,
                "warnings": [],
                "labels": {
                    **res["labels"],
                    "revision": "search results are bound to the control revision, cursor and Session.viewport_scope() of this response",
                },
            }
        return self._run_geometry_read(req, go, label="geometry_search")

    def geometry3d_edit_preview(self, req: Geometry3DEditPreviewRequest) -> ControlResult:
        raw = req.model_dump(exclude_none=True)
        def go(rec: ControlRecord):
            body, _plan = Geom.preview_inverse_projection_edit(
                control_id=rec.id, rec=rec, history=rec.history, session=self.s,
                model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, params=raw,
            )
            body["workspace_id"] = (body.get("workspace") or {}).get("workspace_id")
            body["action"] = "preview_edit"
            body["read_only_preview"] = True
            body["explicit_commit_required"] = True
            body["accepted"] = False
            body["ok"] = True
            return body
        return self._run_geometry_read(req, go, label="geometry_edit_preview")

    def geometry3d_edit_apply(self, req: Geometry3DEditApplyRequest) -> ControlResult:
        fp_payload = {
            "action": "geometry_apply", "op": str(req.op),
            "params": copy.deepcopy(dict(req.params or {})),
            "expected_revision": int(req.expected_revision), "cursor": str(req.cursor),
        }
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "geometry_apply", fp_payload)
            if err is not None:
                err.body.setdefault("schema", Geom.GEOMETRY3D_SCHEMA)
                err.body.setdefault("version", Geom.GEOMETRY3D_VERSION)
                return err
            assert rec is not None
            self._expire_due_locked()
            if replay is not None:
                return replay
            if rec.closed:
                return self._geometry_apply_error_locked(rec, req, Geom._err("invalid_transition", "control is closed", status=409, reason="closed"))
            if rec.state == EXPIRED:
                out = self._expired_error_locked(rec, req)
                out.body["schema"] = Geom.GEOMETRY3D_SCHEMA
                out.body["version"] = Geom.GEOMETRY3D_VERSION
                return out
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._geometry_apply_error_locked(rec, req, Geom._err("busy", "control is executing; pause before applying geometry edits", status=409, reason="control_running"))
            if rec.state in (CANCELLED, FAILED):
                return self._geometry_apply_error_locked(rec, req, Geom._err("invalid_transition", f"cannot edit geometry for a control in state {rec.state}", status=409, reason=f"state_{rec.state}"))
            if int(req.expected_revision) != int(rec.revision):
                return self._geometry_apply_error_locked(rec, req, Geom._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor))
            if str(req.cursor) != rec.cursor:
                return self._geometry_apply_error_locked(rec, req, Geom._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor))
            if rec.history is None:
                return self._geometry_apply_error_locked(rec, req, Geom._err("event_not_recorded", "this control has no recorded history yet", status=409, reason="no_history"))
            ws = rec.geometry_workspace
            if ws is None:
                ws = Geom.GeometryWorkspaceIsolated(control_id=rec.id, session=self.s, model=self.s.m)
                rec.geometry_workspace = ws
            op = str(req.op or "").strip().lower()
            params = req.params if isinstance(req.params, dict) else (req.params.model_dump() if hasattr(req.params, "model_dump") else dict(req.params or {}))
            try:
                with self.s.lock:
                    if op == "apply_edit":
                        preview_body, plan_out = Geom.preview_inverse_projection_edit(
                            control_id=rec.id, rec=rec, history=rec.history, session=self.s,
                            model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets, params=params,
                        )
                        apply_res = ws.apply_rule(plan_out["rule"], command_id=req.command_id)
                        result = {
                            **apply_res,
                            "preview": {
                                k: copy.deepcopy(v) for k, v in preview_body.items()
                                if k in ("edit", "approximation", "target", "basis", "replay", "warnings", "revision", "cursor", "scope")
                            },
                        }
                    elif op == "undo":
                        result = ws.undo(command_id=req.command_id)
                    elif op == "reset":
                        result = ws.reset(command_id=req.command_id)
                    else:
                        raise Geom._err("invalid_request", f"unknown geometry apply op {op!r}", reason="unknown_op")
            except Sl.SliceError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._geometry_apply_error_locked(rec, req, exc))
            except H.ReplayError as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._geometry_apply_error_locked(rec, req, Sl.SliceError(exc.code, exc.message, status=409, details=exc.details)))
            except Exception as exc:
                return self._finish_result_locked(rec, req, canonical(fp_payload), self._geometry_apply_error_locked(rec, req, Geom._err("failed", f"geometry edit apply failed: {type(exc).__name__}: {exc}", status=500, reason="geometry_apply_failed")))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["geometry_result"] = result
            body["geometry"] = ws.summary()
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["cursor"] = rec.cursor
            body["session_revision"] = self.s.revision
            body["run_id"] = rec.run_id
            body["branch"] = int(rec.branch if rec.branch is not None else 0)
            body["session_sequence"] = self.s.sequence_fingerprint()
            body["cache_version"] = int(self.s.cache.version)
            return self._finish_result_locked(rec, req, canonical(fp_payload), ControlResult(200, body))

    # --------------------------------------------------- counterfactual edits (09)
    def _edit_payload(self, action: str, req: Any) -> dict[str, Any]:
        if isinstance(req, EditRequestBase):
            payload = req.model_dump(exclude={"control_id", "owner_capability", "command_id"})
        elif isinstance(req, EditRunRequest):
            payload = {"max_steps": int(req.max_steps)}
        else:
            payload = {}
        payload["action"] = action
        payload["expected_revision"] = int(req.expected_revision)
        payload["cursor"] = str(req.cursor)
        return payload

    def _edit_error_result_locked(self, rec: ControlRecord | None, req: Any, exc: E.EditError) -> ControlResult:
        details = copy.deepcopy(exc.details)
        status = int(exc.status)
        if status == 409 and exc.code == "stale":
            action, retryable = "refresh_and_retry", True
        elif exc.code == "evicted":
            action, retryable = "choose_another_event", False
        elif exc.code == "not_found":
            action, retryable = "choose_another_event", False
        elif exc.code == "oversized":
            action, retryable = "reduce_request", False
        elif exc.code == "invalid_transition":
            action, retryable = "refresh_and_retry", False
        elif status == 400:
            action, retryable = "fix_request", False
        elif status == 500:
            action, retryable = "retry", True
        else:
            action, retryable = "refresh_and_retry", False
        recovery = self._recovery_for(
            rec, action=action, reason=str(details.get("reason") or exc.code),
            retryable=retryable, message=exc.message,
        )
        body = error_body(status, exc.code, exc.message, recovery, command_id=getattr(req, "command_id", None))
        body["error"]["details"] = details
        body["schema"] = E.EDIT_SCHEMA
        body["version"] = E.EDIT_VERSION
        if rec is not None:
            body["control_id"] = rec.id
            body["revision"] = rec.revision
            body["session_revision"] = self.s.revision
            body["cursor"] = rec.cursor
        return ControlResult(status, body)

    def _edit_auth_context_locked(
        self,
        req: Any,
        action: str,
        fp_payload: dict[str, Any] | None,
        *,
        preview: bool = False,
    ) -> tuple[ControlRecord | None, ControlResult | None, str]:
        if preview:
            rec, err = self._lookup_auth_locked(req.control_id, req.owner_capability)
            if err is not None:
                err.body["schema"] = E.EDIT_SCHEMA
                err.body["version"] = E.EDIT_VERSION
                return None, err, ""
            replay = None
            fp = canonical(fp_payload or self._edit_payload(action, req))
        else:
            payload = fp_payload if fp_payload is not None else self._edit_payload(action, req)
            fp = canonical(payload)
            rec, replay, err = self._auth_and_replay_locked(req, action, payload)
            if err is not None:
                err.body["schema"] = E.EDIT_SCHEMA
                err.body["version"] = E.EDIT_VERSION
                return None, err, fp
        assert rec is not None
        self._expire_due_locked()
        if replay is not None:
            return rec, replay, fp
        if rec.closed:
            return rec, self._edit_error_result_locked(
                rec, req, E._err("invalid_transition", "control is closed", status=409, reason="closed"),
            ), fp
        if rec.state == EXPIRED:
            return rec, self._expired_error_locked(rec, req), fp
        if rec.state in (RUNNING, PAUSE_REQUESTED):
            return rec, self._edit_error_result_locked(
                rec, req,
                E._err("busy", "control is executing; pause before previewing or applying edits", status=409, reason="control_running"),
            ), fp
        if rec.state in (CANCELLED, FAILED):
            return rec, self._edit_error_result_locked(
                rec, req,
                E._err("invalid_transition", f"cannot edit a control in state {rec.state}", status=409, reason=f"state_{rec.state}"),
            ), fp
        if int(req.expected_revision) != int(rec.revision):
            return rec, self._edit_error_result_locked(
                rec, req,
                E._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if str(req.cursor) != rec.cursor:
            return rec, self._edit_error_result_locked(
                rec, req,
                E._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor),
            ), fp
        if rec.history is None:
            return rec, self._edit_error_result_locked(
                rec, req, E._err("not_found", "this control has no recorded history yet", status=409, reason="no_history"),
            ), fp
        return rec, None, fp

    def _edit_request_dict(self, req: EditRequestBase) -> dict[str, Any]:
        return req.model_dump(exclude_none=True)

    def _new_edit_workspace_locked(self, rec: ControlRecord) -> E.EditWorkspace:
        return E.EditWorkspace(
            control_id=rec.id,
            parent_run_id=rec.run_id,
            parent_branch=int(rec.branch if rec.branch is not None else 0),
            parent_session_revision=int(rec.revision),
        )

    def _edit_snapshot_body_locked(
        self,
        rec: ControlRecord,
        req: Any,
        *,
        action: str,
        accepted: bool,
        extra: dict[str, Any] | None = None,
        base_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = copy.deepcopy(base_body) if base_body is not None else self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
        ws = rec.edit_workspace
        summary = ws.summary() if ws is not None else self._edit_summary_locked(rec)
        body["control_id"] = rec.id
        body["revision"] = rec.revision
        body["cursor"] = rec.cursor
        body["session_revision"] = self.s.revision
        body["edit"] = summary
        body["edit_result"] = {
            "schema": E.EDIT_SCHEMA,
            "version": E.EDIT_VERSION,
            "action": action,
            "accepted": bool(accepted),
            "parent_untouched": True,
            "parent_session_revision": int(rec.revision),
            "workspace": summary,
            **(extra or {}),
        }
        return body

    def edit_preview(self, req: EditPreviewRequest) -> ControlResult:
        with self._lock:
            fp_payload = self._edit_payload("edit_preview", req)
            rec, err, _fp = self._edit_auth_context_locked(req, "edit_preview", fp_payload, preview=True)
            if err is not None:
                return err
            assert rec is not None
            history = rec.history
            assert history is not None
            ws = rec.edit_workspace
            existing = ws.edits if ws is not None else []
            try:
                event, validated = (
                    ws.validate(history=history, request=self._edit_request_dict(req))
                    if ws is not None
                    else self._validate_edit_without_workspace(history, req)
                )
                Sl.validate_event_budget(event, self.engine_budgets)
                cp = history.find_checkpoint(int(event["index"]))
                if cp is None:
                    raise E._err("evicted", f"no checkpoint at or before event {event['index']}", status=409, reason="checkpoint_evicted")
                H.validate_checkpoint_compat(cp, self.s.m, self.s.tok)
                capture_ws = ws if ws is not None else self._new_edit_workspace_locked(rec)
                caps = capture_ws._capture_parent(
                    history, cp, self.s.m, self.s.tok,
                    [int(event["index"])], int(event["index"]), self.engine_budgets,
                )
                tensor = caps.get(int(event["index"]))
                if tensor is None:
                    raise E._err("failed", "parent boundary tensor capture failed", status=500, reason="capture_failed")
                preview = E.preview_edit(
                    history=history,
                    event=event,
                    validated=validated,
                    existing_edits=existing,
                    parent_tensor=tensor,
                    order=len(existing) + 1,
                )
            except E.EditError as exc:
                return self._edit_error_result_locked(rec, req, exc)
            except Sl.SliceError as exc:
                return self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=exc.status, details=exc.details))
            except ReplayError as exc:
                return self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=409, details=exc.details))
            preview.update({
                "control_id": rec.id,
                "revision": int(rec.revision),
                "session_revision": int(self.s.revision),
                "cursor": rec.cursor,
                "run_id": rec.run_id,
                "branch": int(rec.branch if rec.branch is not None else 0),
                "workspace": capture_ws.summary() if ws is not None else self._edit_summary_locked(rec),
                "explicit_commit_required": True,
                "read_only_preview": True,
            })
            return ControlResult(200, preview)

    def _validate_edit_without_workspace(self, history: HistoryStore, req: EditApplyRequest | EditPreviewRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        request = self._edit_request_dict(req)
        event = E.validate_event_binding(history, request)
        validated = E.validate_edit_spec(
            event,
            action=str(request.get("action") or ""),
            params=request.get("params") or {},
            selection=request.get("selection"),
            timing=str(request.get("timing") or "after"),
            scope=str(request.get("scope") or "one_shot"),
        )
        return event, validated

    def edit_apply(self, req: EditApplyRequest) -> ControlResult:
        fp_payload = self._edit_payload("edit_apply", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "edit_apply", fp_payload)
            if err is not None:
                err.body["schema"] = E.EDIT_SCHEMA
                err.body["version"] = E.EDIT_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("busy", "control is executing; pause before applying an edit", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", f"cannot edit a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            history = rec.history
            if history is None:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("not_found", "this control has no recorded history yet", status=409, reason="no_history")))
            ws = rec.edit_workspace
            is_new = ws is None
            if ws is None:
                ws = self._new_edit_workspace_locked(rec)
            try:
                event, validated = ws.validate(history=history, request=self._edit_request_dict(req))
                all_targets = [int(e["target"]["event_index"]) for e in ws.edits] + [int(event["index"])]
                cp = history.find_checkpoint(min(all_targets))
                if cp is None:
                    raise E._err("evicted", f"no checkpoint at or before event {min(all_targets)}", status=409, reason="checkpoint_evicted")
                spec, dedup = ws.apply(
                    history=history, cp=cp, model=self.s.m, tok=self.s.tok,
                    budgets=self.engine_budgets, validated=validated,
                    auto_run=bool(getattr(req, "auto_run", True)),
                )
            except E.EditError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, exc))
            except ReplayError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=409, details=exc.details)))
            except Sl.SliceError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=exc.status, details=exc.details)))
            except Exception as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("failed", f"counterfactual apply failed: {type(exc).__name__}: {exc}", status=500, reason="edit_failed")))
            rec.edit_workspace = ws
            if not is_new:
                pass
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            # Build snapshot body after cursor bump; command id attached.
            body = self._edit_snapshot_body_locked(
                rec, req, action="apply", accepted=True,
                extra={
                    "edit": copy.deepcopy(spec),
                    "deduplicated": bool(dedup),
                    "compounded": False if dedup else True,
                    "workspace": ws.summary(),
                },
            )
            return self._finish_result_locked(rec, req, fp, ControlResult(200, body))

    def edit_undo(self, req: EditUndoRequest) -> ControlResult:
        return self._edit_history_mutation(req, "undo", EditUndoRequest)

    def edit_redo(self, req: EditRedoRequest) -> ControlResult:
        return self._edit_history_mutation(req, "redo", EditRedoRequest)

    def edit_reset(self, req: EditResetRequest) -> ControlResult:
        return self._edit_history_mutation(req, "reset", EditResetRequest)

    def _edit_history_mutation(self, req: Any, action: str, _cls: Any) -> ControlResult:
        fp_payload = {"action": f"edit_{action}", "expected_revision": int(req.expected_revision), "cursor": str(req.cursor)}
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, f"edit_{action}", fp_payload)
            if err is not None:
                err.body["schema"] = E.EDIT_SCHEMA
                err.body["version"] = E.EDIT_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("busy", f"control is executing; pause before edit {action}", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", f"cannot edit a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            history = rec.history
            if history is None:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("not_found", "this control has no recorded history yet", status=409, reason="no_history")))
            ws = rec.edit_workspace
            if ws is None:
                if action == "reset":
                    ws = self._new_edit_workspace_locked(rec)
                    rec.edit_workspace = ws
                else:
                    return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", f"nothing to {action}", status=409, reason=f"{action}_empty")))
            try:
                if action == "undo":
                    changed = ws.undo(
                        history=history, cp_builder=history.find_checkpoint,
                        model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets,
                    )
                elif action == "redo":
                    changed = ws.redo(
                        history=history, cp_builder=history.find_checkpoint,
                        model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets,
                    )
                else:
                    changed = ws.reset()
            except E.EditError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, exc))
            except ReplayError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=409, details=exc.details)))
            except Sl.SliceError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=exc.status, details=exc.details)))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._edit_snapshot_body_locked(
                rec, req, action=action, accepted=True,
                extra={"changed": bool(changed), "workspace": ws.summary()},
            )
            return self._finish_result_locked(rec, req, fp, ControlResult(200, body))

    def edit_step(self, req: EditStepRequest) -> ControlResult:
        return self._edit_child_advance(req, "step")

    def edit_run(self, req: EditRunRequest) -> ControlResult:
        return self._edit_child_advance(req, "run")

    def _edit_child_advance(self, req: Any, mode: str) -> ControlResult:
        max_steps = int(getattr(req, "max_steps", 1) or 1)
        fp_payload = {"action": f"edit_{mode}", "expected_revision": int(req.expected_revision), "cursor": str(req.cursor)}
        if mode == "run":
            fp_payload["max_steps"] = max_steps
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, f"edit_{mode}", fp_payload)
            if err is not None:
                err.body["schema"] = E.EDIT_SCHEMA
                err.body["version"] = E.EDIT_VERSION
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", "control is closed", status=409, reason="closed")))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            if rec.state in (RUNNING, PAUSE_REQUESTED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("busy", f"control is executing; pause before edit {mode}", status=409, reason="control_running")))
            if rec.state in (CANCELLED, FAILED):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", f"cannot edit a control in state {rec.state}", status=409, reason=f"state_{rec.state}")))
            if int(req.expected_revision) != int(rec.revision):
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"expected revision {req.expected_revision} does not match control revision {rec.revision}", status=409, reason="revision_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            if str(req.cursor) != rec.cursor:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("stale", f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}", status=409, reason="cursor_mismatch", current_revision=rec.revision, current_cursor=rec.cursor)))
            ws = rec.edit_workspace
            if ws is None or not ws.edits:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("invalid_transition", "no active edit child to advance", status=409, reason="no_active_child")))
            history = rec.history
            if history is None:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E._err("not_found", "this control has no recorded history yet", status=409, reason="no_history")))
            try:
                if ws.child is None:
                    earliest = min(int(e["target"]["event_index"]) for e in ws.edits)
                    cp = history.find_checkpoint(earliest)
                    ws.rebuild(history=history, cp=cp, model=self.s.m, tok=self.s.tok, budgets=self.engine_budgets)
                comparison = ws.step_child(
                    history=history, model=self.s.m, tok=self.s.tok,
                    budgets=self.engine_budgets, mode=mode, max_steps=max_steps,
                )
            except E.EditError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, exc))
            except ReplayError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=409, details=exc.details)))
            except Sl.SliceError as exc:
                return self._finish_result_locked(rec, req, fp, self._edit_error_result_locked(rec, req, E.EditError(exc.code, exc.message, status=exc.status, details=exc.details)))
            self._renew_lease_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._edit_snapshot_body_locked(
                rec, req, action=mode, accepted=True,
                extra={
                    "mode": mode,
                    "comparison": comparison,
                    "workspace": ws.summary(),
                    "child_recomputed": True,
                },
            )
            return self._finish_result_locked(rec, req, fp, ControlResult(200, body))

    def seek(self, req: SeekRequest) -> ControlResult:
        fp_payload = self._command_payload("seek", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "seek", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "seek", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "seek")
            if common is not None:
                return common
            history = rec.history
            assert history is not None
            target = int(req.event_index)
            if target == history.next_index - 1 and rec.state == PAUSED and rec.run is not None and not rec.run.done:
                rec.stop_reason = "already_at_event"
                self._bump_cursor_locked(rec)
                self._cond.notify_all()
                result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                return self._finish_result_locked(rec, req, fp, result)
            prev_state = rec.state
            prev_stop = rec.stop_reason
            prev_boundary = copy.deepcopy(rec.boundary)
            try:
                run = self._prepare_replay_locked(rec, target)
            except ReplayError as exc:
                result = self._replay_error_result_locked(rec, req, exc)
                return self._finish_result_locked(rec, req, fp, result)
            rec.state = RUNNING
            rec.running_command_id = req.command_id
            rec.stop_reason = "seek"
        # Recompute on the isolated clone, releasing the manager lock between
        # operations so cancel/status can interleave at real boundaries.
        try:
            while True:
                with self._lock:
                    self._expire_due_locked()
                    if rec.state == EXPIRED:
                        try:
                            run.runner.abort()
                        except Exception:
                            pass
                        result = self._expired_error_locked(rec, req)
                        return self._finish_result_locked(rec, req, fp, result)
                    if rec.state == PAUSE_REQUESTED:
                        try:
                            run.runner.abort()
                        except Exception:
                            pass
                        pause_cmd = rec.pause_command_id
                        pause_fp = rec.pause_fingerprint
                        rec.state = prev_state
                        rec.stop_reason = prev_stop
                        rec.boundary = copy.deepcopy(prev_boundary)
                        self._sync_boundary_locked(rec)
                        self._clear_runtime_refs_locked(rec)
                        self._bump_cursor_locked(rec)
                        if pause_cmd is not None and pause_fp is not None and pause_cmd not in rec.commands:
                            pause_body = self._snapshot_locked(rec, command_id=pause_cmd, replayed=False)
                            self._remember_command_locked(rec, pause_cmd, pause_fp, ControlResult(200, pause_body))
                        self._cond.notify_all()
                        result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                        return self._finish_result_locked(rec, req, fp, result)
                    if rec.state == CANCELLED:
                        try:
                            run.runner.abort()
                        except Exception:
                            pass
                        self._sync_boundary_locked(rec)
                        self._clear_runtime_refs_locked(rec)
                        self._cond.notify_all()
                        result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                        return self._finish_result_locked(rec, req, fp, result)
                    if rec.state != RUNNING or rec.running_command_id != req.command_id or rec.closed:
                        try:
                            run.runner.abort()
                        except Exception:
                            pass
                        rec.state = prev_state
                        rec.stop_reason = prev_stop
                        rec.boundary = copy.deepcopy(prev_boundary)
                        self._sync_boundary_locked(rec)
                        self._clear_runtime_refs_locked(rec)
                        self._cond.notify_all()
                        result = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
                        return self._finish_result_locked(rec, req, fp, ControlResult(200, result))
                    if run.done():
                        break
                run.step_once()
                time.sleep(0)
            with self._lock:
                if rec.state != RUNNING or rec.running_command_id != req.command_id or rec.closed:
                    try:
                        run.runner.abort()
                    except Exception:
                        pass
                    self._clear_runtime_refs_locked(rec)
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                self._adopt_replay_run_locked(
                    rec, run, target, stop_reason="seek", reason="seek", truncate=True,
                )
                rec.sampling_live_original = None
                self._clear_runtime_refs_locked(rec)
                self._bump_cursor_locked(rec)
                self._cond.notify_all()
                result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                return self._finish_result_locked(rec, req, fp, result)
        except ReplayError as exc:
            with self._lock:
                try:
                    run.runner.abort()
                except Exception:
                    pass
                if rec.state == RUNNING and rec.running_command_id == req.command_id and not rec.closed:
                    rec.state = prev_state
                    rec.stop_reason = prev_stop
                    rec.boundary = copy.deepcopy(prev_boundary)
                    self._sync_boundary_locked(rec)
                self._clear_runtime_refs_locked(rec)
                self._cond.notify_all()
                result = self._replay_error_result_locked(rec, req, exc)
                return self._finish_result_locked(rec, req, fp, result)
        except BaseException as exc:
            with self._lock:
                try:
                    run.runner.abort()
                except Exception:
                    pass
                if rec.state == RUNNING and rec.running_command_id == req.command_id and not rec.closed:
                    rec.state = prev_state
                    rec.stop_reason = prev_stop
                    rec.boundary = copy.deepcopy(prev_boundary)
                    self._sync_boundary_locked(rec)
                self._clear_runtime_refs_locked(rec)
                self._cond.notify_all()
                err = ReplayError("replay_failed", f"replay failed: {type(exc).__name__}: {exc}")
                result = self._replay_error_result_locked(rec, req, err, status=500, action="retry", retryable=True)
                return self._finish_result_locked(rec, req, fp, result)

    # --------------------------------------------------------- bookmark API
    def bookmark(self, req: BookmarkRequest) -> ControlResult:
        fp_payload = self._command_payload("bookmark", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "bookmark", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "bookmark", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "bookmark")
            if common is not None:
                return common
            history = rec.history
            assert history is not None
            try:
                if req.op == "add":
                    bm = history.add_bookmark(int(req.event_index), req.label)
                elif req.op == "remove":
                    if not history.remove_bookmark(str(req.bookmark_id)):
                        raise ValueError("bookmark not found")
                    bm = {"id": req.bookmark_id, "removed": True}
                else:
                    if not history.rename_bookmark(str(req.bookmark_id), req.label or ""):
                        raise ValueError("bookmark not found")
                    bm = {"id": req.bookmark_id, "renamed": True}
            except ValueError as exc:
                result = self._record_error_locked(
                    rec, 409, "invalid_transition", str(exc),
                    action="refresh_and_retry", reason="invalid_bookmark", retryable=False,
                    command_id=req.command_id,
                )
                result.body["error"]["details"] = {"eviction": copy.deepcopy(history.eviction)}
                return self._finish_result_locked(rec, req, fp, result)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
            return self._finish_result_locked(rec, req, fp, result)

    # -------------------------------------------------------- breakpoint API
    def breakpoint(self, req: BreakpointRequest) -> ControlResult:
        fp_payload = self._command_payload("breakpoint", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "breakpoint", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "breakpoint", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "breakpoint")
            if common is not None:
                return common
            history = rec.history
            assert history is not None
            try:
                if req.op == "upsert":
                    pred = req.predicate.payload() if req.predicate is not None else None
                    rule = history.upsert_breakpoint(
                        breakpoint_id=req.breakpoint_id,
                        label=req.label,
                        timing=req.timing,
                        predicate=pred,
                        enabled=req.enabled,
                        skip_current_once=req.skip_current_once,
                    )
                else:
                    rule = history.find_breakpoint(str(req.breakpoint_id))
                    if rule is None:
                        raise ValueError("breakpoint not found")
                    if req.op == "delete":
                        history.delete_breakpoint(rule["id"])
                        rule = {"id": req.breakpoint_id, "deleted": True}
                    elif req.op == "toggle":
                        rule["enabled"] = not bool(rule.get("enabled", True))
                        rule["updated_at"] = time.time()
                    elif req.op == "clear_hits":
                        rule["hits"] = 0
                        rule["last_hit"] = None
                        rule["skip_once_index"] = None
                        rule["updated_at"] = time.time()
                    elif req.op == "skip_current":
                        live = int(history.next_index) - 1
                        rule["skip_once_index"] = max(0, live)
                        rule["updated_at"] = time.time()
            except ValueError as exc:
                result = self._record_error_locked(
                    rec, 409, "invalid_transition", str(exc),
                    action="refresh_and_retry", reason="invalid_breakpoint", retryable=False,
                    command_id=req.command_id,
                )
                return self._finish_result_locked(rec, req, fp, result)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
            return self._finish_result_locked(rec, req, fp, result)

    # ------------------------------------------------------------ branch API
    def _branch_history_copy_locked(self, rec: ControlRecord, target_event_index: int) -> HistoryStore:
        """Independent bounded history for a child branch (no shared mutable lists)."""
        parent = rec.history
        assert parent is not None
        hist = HistoryStore(
            max_events=self.max_history_events,
            max_checkpoints=self.max_checkpoints,
            max_bytes=self.max_history_bytes,
            max_bookmarks=self.max_bookmarks,
            max_breakpoints=self.max_breakpoints,
        )
        hist.events = [copy.deepcopy(ev) for ev in parent.events if int(ev["index"]) <= target_event_index]
        hist.event_floor = int(parent.event_floor)
        hist.next_index = int(target_event_index) + 1
        hist.events_bytes = sum(hist._event_size(ev) for ev in hist.events)
        kept: list[Checkpoint] = []
        for cp in parent.checkpoints:
            if int(cp.event_index) <= target_event_index + 1:
                kept.append(Checkpoint(
                    id=cp.id,
                    event_index=int(cp.event_index),
                    step_index=int(cp.step_index),
                    reason=str(cp.reason),
                    label=str(cp.label),
                    created_at=cp.created_at,
                    snapshot=cp.snapshot,
                    runner_state=copy.deepcopy(cp.runner_state),
                    fingerprints=copy.deepcopy(cp.fingerprints),
                    bytes=int(cp.bytes),
                    weight_names=list(cp.weight_names),
                ))
        hist.checkpoints = kept
        hist.checkpoint_bytes = sum(int(cp.bytes) for cp in kept)
        hist.checkpoint_seq = int(parent.checkpoint_seq)
        hist.bookmark_seq = int(parent.bookmark_seq)
        hist.breakpoint_seq = int(parent.breakpoint_seq)
        hist.created_at = time.time()
        hist.eviction = copy.deepcopy(parent.eviction)
        hist.start_fingerprints = copy.deepcopy(parent.start_fingerprints)
        return hist

    def branch(self, req: BranchRequest) -> ControlResult:
        fp_payload = self._command_payload("branch", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "branch", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "branch", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "branch")
            if common is not None:
                return common
            target = int(req.event_index)
            try:
                run = self._prepare_replay_locked(rec, target)
                while not run.done():
                    run.step_once()
            except ReplayError as exc:
                result = self._replay_error_result_locked(rec, req, exc)
                return self._finish_result_locked(rec, req, fp, result)
            self._branch_seq += 1
            bid = f"br-{self._branch_seq}-{secrets.token_hex(4)}"
            name = (req.name or "").strip()[:80] or f"branch {self._branch_seq} @ event {target}"
            history = self._branch_history_copy_locked(rec, target)
            lineage = copy.deepcopy(rec.history.lineage if rec.history is not None else [])
            entry = {
                "control_id": rec.id,
                "branch": rec.branch,
                "run_id": rec.run_id,
                "event_index": target,
                "reason": "branch_from_history",
            }
            lineage.append(entry)
            history.lineage = copy.deepcopy(lineage)
            fps = {
                "model": H.model_fingerprint(self.s.m),
                "tokenizer": H.tokenizer_fingerprint(self.s.tok),
                "knobs": H.knobs_fingerprint(self.s.m),
                "context": H.context_fingerprint(run.session),
                "sampler": H.sampler_fingerprint(run.session),
                "cache": H.cache_metadata_fingerprint(run.session.cache),
                "branch": run.session.branch,
                "sequence": run.session.sequence_fingerprint(),
            }
            branch_last_step = copy.deepcopy(run.last_step)
            branch_snap_bytes = H.snapshot_bytes(H.session_snapshot(run.session))
            br = {
                "id": bid,
                "name": name,
                "parent_control_id": rec.id,
                "parent_branch_id": rec.branch,
                "parent_event_index": target,
                "event_index": target,
                "created_at": time.time(),
                "bytes": int(branch_snap_bytes),
                "lineage": copy.deepcopy(lineage),
                "fingerprints": fps,
                "session": run.session,
                "runner": run.runner,
                "history": history,
                "last_step": branch_last_step,
                "weight_names": H.model_weight_names(self.s.m),
                "resumed_control_id": None,
            }
            self._branches[bid] = br
            self._trim_branches_locked()
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False)
            body["branch_created"] = {
                "id": bid,
                "name": name,
                "parent_control_id": rec.id,
                "parent_branch_id": rec.branch,
                "parent_event_index": target,
                "event_index": target,
                "created_at": br["created_at"],
                "bytes": int(br["bytes"]),
                "lineage": copy.deepcopy(lineage),
                "fingerprints": copy.deepcopy(fps),
                "resumed_control_id": None,
            }
            result = ControlResult(200, body)
            return self._finish_result_locked(rec, req, fp, result)

    def resume_branch(self, req: BranchResumeRequest) -> ControlResult:
        fp_payload = {
            "action": "branch_resume",
            "branch_id": req.branch_id,
            "expected_revision": int(req.expected_revision),
        }
        fp = canonical(fp_payload)
        with self._lock:
            if req.command_id in self._branch_resume_log:
                old_fp, stored = self._branch_resume_log[req.command_id]
                if old_fp != fp:
                    return self._generic_error(
                        409, "command_conflict", "command id was already used for a different branch resume",
                        action="use_new_command_id", reason="command_id_reused", retryable=False,
                        command_id=req.command_id,
                    )
                body = copy.deepcopy(stored.body)
                body.setdefault("command", {})["replayed"] = True
                return ControlResult(stored.status, body)
            self._expire_due_locked()
            active = self._active_record_locked()
            if active is not None:
                recovery = self._recovery_for(
                    None, action="wait", reason="control_active", retryable=True,
                    message="Close or let the active control expire before resuming a history branch.",
                    state=active.state, revision=active.revision, session_revision=self.s.revision,
                    cursor=None, valid_actions=[],
                )
                return ControlResult(423, error_body(423, "busy", "a debug control already owns the live session", recovery, command_id=req.command_id))
            if self._v1_active:
                recovery = self._recovery_for(
                    None, action="retry", reason="v1_generation_active", retryable=True,
                    message="A v1 generation stream is running; retry after it finishes.",
                    state=None, revision=self.s.revision, session_revision=self.s.revision, valid_actions=[],
                )
                return ControlResult(423, error_body(423, "busy", "v1 generation is in progress", recovery, command_id=req.command_id))
            br = self._branches.get(req.branch_id)
            if br is None:
                recovery = self._recovery_for(
                    None, action="refresh_and_retry", reason="unknown_branch", retryable=False,
                    message="No stored history branch with this id; create a branch again.",
                    state=None, revision=self.s.revision, session_revision=self.s.revision, valid_actions=[],
                )
                return ControlResult(404, error_body(404, "not_found", "unknown history branch", recovery, command_id=req.command_id))
            if br.get("resumed_control_id") or br.get("session") is None:
                recovery = self._recovery_for(
                    None, action="refresh_and_retry", reason="branch_already_resumed", retryable=False,
                    message="This branch was already resumed; create a new branch from history to fork again.",
                    state=None, revision=self.s.revision, session_revision=self.s.revision, valid_actions=[],
                )
                return ControlResult(409, error_body(409, "invalid_transition", "history branch was already resumed", recovery, command_id=req.command_id))
            if int(req.expected_revision) != int(self.s.revision):
                recovery = self._recovery_for(
                    None, action="refresh_and_retry", reason="revision_mismatch", retryable=True,
                    message="Session revision changed; refresh /api/state and retry branch resume.",
                    state=None, revision=int(self.s.revision), session_revision=int(self.s.revision), valid_actions=[],
                )
                return ControlResult(409, error_body(409, "stale", f"expected revision {req.expected_revision} does not match session revision {self.s.revision}", recovery, command_id=req.command_id))
            try:
                H.validate_envelope(br.get("fingerprints") or {}, br.get("weight_names"), self.s.m, self.s.tok)
            except ReplayError as exc:
                recovery = self._recovery_for(
                    None, action="refresh_and_retry", reason=exc.code, retryable=False,
                    message=exc.message, state=None, revision=int(self.s.revision),
                    session_revision=int(self.s.revision), valid_actions=[],
                )
                body = error_body(409, exc.code, exc.message, recovery, command_id=req.command_id)
                body["error"]["details"] = copy.deepcopy(exc.details)
                return ControlResult(409, body)
            # Consume branch state into the live singleton session.
            branch_session = br["session"]
            branch_runner = br["runner"]
            history = br["history"]
            H.adopt_session(self.s, branch_session)
            H.rebind_runner(branch_runner, self.s)
            with self.s.lock:
                new_bid = next(self.s.branch_ids)
                self.s.branches[new_bid] = {
                    "id": new_bid,
                    "name": br["name"],
                    "parent": br.get("parent_branch_id"),
                    "fork_at": len(self.s.ctx),
                    "tokens": [dict(t) for t in self.s.ctx],
                    "created": time.time(),
                    "history_branch_id": br["id"],
                }
                self.s.branch = new_bid
                self._sync_session_branch_locked(new_bid)
            history.start_fingerprints = {
                "model": H.model_fingerprint(self.s.m),
                "tokenizer": H.tokenizer_fingerprint(self.s.tok),
                "knobs": H.knobs_fingerprint(self.s.m),
            }
            now = time.monotonic()
            lease_seconds = float(self.default_lease_seconds)
            rec = ControlRecord(
                id=self._new_control_id_locked(),
                capability=secrets.token_urlsafe(24),
                created_at=now,
                lease_seconds=lease_seconds,
                lease_deadline=now + lease_seconds,
                revision=int(self.s.revision),
                compute_revision=int(self.s.compute_revision),
                run_id=self.s.run_id,
                branch=int(new_bid),
                sequence=self.s.sequence_fingerprint(),
                pending=getattr(branch_runner, "_pending", None) if getattr(branch_runner, "_legacy", False) else None,
                run=branch_runner,
                n_pending=int(len(self.s.ctx)),
                state=PAUSED,
                stop_reason="branch_resumed",
                history=history,
            )
            self._sync_run_fields_locked(rec)
            rec.state = PAUSED
            rec.stop_reason = "branch_resumed"
            last_step = br.get("last_step")
            if last_step is not None:
                rec.boundary = _boundary_from_step(
                    last_step, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
                )
            else:
                rec.boundary = None
            self._adopt_own_session_state_locked(rec)
            self._release_active_locked(rec)
            self._controls[rec.id] = rec
            self._active_id = rec.id
            self._schedule_lease_timer_locked(rec)
            self._trim_controls_locked()
            br["resumed_control_id"] = rec.id
            br["session"] = None
            br["runner"] = None
            br["history"] = None
            body = self._snapshot_locked(rec, command_id=req.command_id, replayed=False, include_capability=True)
            result = ControlResult(200, body)
            self._branch_resume_log[req.command_id] = (fp, ControlResult(200, copy.deepcopy(body)))
            while len(self._branch_resume_log) > 128:
                self._branch_resume_log.popitem(last=False)
            return result

    def _sync_session_branch_locked(self, bid: int) -> None:
        if bid in self.s.branches:
            self.s.branches[bid]["tokens"] = [dict(t) for t in self.s.ctx]

    # ----------------------------------------------------------------- step API
    def step(self, req: StepRequest) -> ControlResult:
        fp = canonical(self._command_payload("step", req))
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "step", self._command_payload("step", req))
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "step", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "step")
            if common is not None:
                return common
            # Run exactly one stage/operation under one short lock scope.
            rec.state = RUNNING
            rec.running_command_id = req.command_id
            rec.stop_reason = None
            assert rec.run is not None
            rec.run._step_probe = self._make_step_probe_locked(rec)
            if rec.history is not None:
                rec.history.last_rank_unavailable = None
            try:
                step_obj = rec.run.step()  # runner takes Session RLock for one real op only
            except StaleContinuationError as exc:
                self._fail_locked(rec, "stale_continuation", str(exc))
                result = self._integrity_error_locked(rec, req)
                return self._finish_result_locked(rec, req, fp, result)
            except BaseException as exc:
                self._fail_locked(rec, "operation_failed", f"{type(exc).__name__}: {exc}")
                result = self._record_error_locked(
                    rec, 500, "failed", f"operation failed: {type(exc).__name__}: {exc}",
                    action="start_new_or_close", reason="operation_failed", retryable=False,
                    command_id=req.command_id,
                    recovery_message="The pass failed and staged effects were discarded. Start a new control.",
                )
                return self._finish_result_locked(rec, req, fp, result)
            self._adopt_own_session_state_locked(rec)
            self._sync_run_fields_locked(rec)
            if rec.sampling_live_original is not None:
                rec.sampling_live_original = None
            event = self._record_event_locked(rec, step_obj) if step_obj is not None else None
            hit = None
            if step_obj is None:
                info = rec.run.pass_info()
                rec.committed = bool(info["committed"])
                rec.pass_status = str(info["status"])
                rec.state = COMPLETE
                rec.stop_reason = rec.run.stop_reason or "complete"
                rec.boundary = _boundary_from_step(
                    rec.run.current, rec, committed=rec.committed, state=rec.state, meta=rec.run.boundary_meta(),
                )
                rec.pending = None  # release continuation/result tensors after commit
            elif rec.run.done:
                info = rec.run.pass_info()
                rec.committed = bool(info["committed"])
                rec.pass_status = str(info["status"])
                rec.state = COMPLETE
                rec.stop_reason = rec.run.stop_reason or "complete"
                rec.boundary = _boundary_from_step(
                    step_obj, rec, committed=rec.committed, state=rec.state, meta=rec.run.boundary_meta(),
                )
                rec.pending = None
            else:
                rec.pass_status = str(rec.run.pass_info()["status"])
                rec.state = PAUSED
                rec.stop_reason = "step"
                rec.boundary = _boundary_from_step(
                    step_obj, rec, committed=bool(rec.committed), state=rec.state, meta=rec.run.boundary_meta(),
                )
                hit = self._check_breakpoint_locked(rec, step_obj, event)
                if not (hit and hit.get("timing") == "before"):
                    self._maybe_cycle_checkpoint_locked(rec, step_obj)
            self._clear_runtime_refs_locked(rec)
            if rec.state == COMPLETE:
                self._release_active_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
            return self._finish_result_locked(rec, req, fp, result)

    # ------------------------------------------------------------- run-until API
    def run_until(self, req: RunUntilRequest) -> ControlResult:
        fp_payload = self._command_payload("run_until", req)
        fp = canonical(fp_payload)
        start_snapshot: ControlResult | None = None
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "run_until", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "run_until", {READY, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "run_until")
            if common is not None:
                return common
            # Already at the requested operation boundary: acknowledge without running.
            if req.until.kind == "operation" and _matches_target(rec.boundary, req.until):
                rec.state = PAUSED
                rec.stop_reason = "already_at_target"
                self._bump_cursor_locked(rec)
                self._cond.notify_all()
                result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                return self._finish_result_locked(rec, req, fp, result)
            if req.until.kind == "word" and rec.run is not None:
                word_status = rec.run.word_target_status(req.until.span.model_dump())
                if word_status == "covered":
                    rec.state = PAUSED
                    rec.stop_reason = "already_at_target"
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                if word_status == "invalid":
                    result = self._record_error_locked(
                        rec, 409, "invalid_transition",
                        "word target span did not map to any encoded prompt token",
                        action="refresh_and_retry", reason="target_invalid", retryable=True,
                        command_id=req.command_id,
                    )
                    return self._finish_result_locked(rec, req, fp, result)
            if req.until.kind == "predicate" and req.until.predicate is not None and rec.history is not None:
                cur_ev = rec.history.event_at(int(rec.history.next_index) - 1)
                if rec.history is not None:
                    rec.history.last_rank_unavailable = None
                if cur_ev is not None:
                    cur_pred = req.until.predicate.payload()
                    cur_eval = H.evaluate_predicate(cur_pred, cur_ev)
                    if cur_eval.get("unavailable"):
                        self._record_selection_rank_unavailable_locked(rec, cur_ev, cur_eval)
                    if cur_eval.get("matched") and not req.until.skip_current_once:
                        rec.state = PAUSED
                        rec.stop_reason = "already_at_target"
                        rec.history.last_selection_hit = {
                            "event_index": int(cur_ev["index"]),
                            "operation": cur_ev.get("operation"),
                            "phase": cur_ev.get("phase"),
                            "stage": cur_ev.get("stage"),
                            "predicate": cur_pred,
                            "description": H.describe_predicate(cur_pred),
                            "already_at_target": True,
                            "skipped_current_once": False,
                            "at": time.time(),
                        }
                        self._bump_cursor_locked(rec)
                        self._cond.notify_all()
                        result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                        return self._finish_result_locked(rec, req, fp, result)
            rec.state = RUNNING
            rec.running_command_id = req.command_id
            rec.stop_reason = None
            if rec.run is not None:
                target_pred = (
                    req.until.predicate.payload()
                    if req.until.kind == "predicate" and req.until.predicate is not None
                    else None
                )
                rec.run._step_probe = self._make_step_probe_locked(rec, target_pred)
        # Loop outside the manager lock between operations so pause/cancel/status
        # and lease checks can interleave at real operation boundaries.
        executed = 0
        while True:
            with self._lock:
                self._expire_due_locked()
                if rec.state == EXPIRED:
                    result = self._expired_error_locked(rec, req)
                    return self._finish_result_locked(rec, req, fp, result)
                if rec.state == PAUSE_REQUESTED:
                    # Acknowledge pause at this boundary before executing the next op.
                    pause_cmd = rec.pause_command_id
                    pause_fp = rec.pause_fingerprint
                    rec.state = PAUSED
                    rec.stop_reason = "pause_requested"
                    if rec.run is not None:
                        self._sync_run_fields_locked(rec)
                    elif rec.pending is not None:
                        rec.pass_status = rec.pending.status
                    self._adopt_own_session_state_locked(rec)
                    self._sync_boundary_locked(rec)
                    self._clear_runtime_refs_locked(rec)
                    self._bump_cursor_locked(rec)
                    if pause_cmd is not None and pause_fp is not None and pause_cmd not in rec.commands:
                        pause_body = self._snapshot_locked(rec, command_id=pause_cmd, replayed=False)
                        self._remember_command_locked(rec, pause_cmd, pause_fp, ControlResult(200, pause_body))
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                if rec.state in (CANCELLED, FAILED) or rec.closed:
                    self._clear_runtime_refs_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                if rec.state == COMPLETE:
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                if rec.state != RUNNING:
                    # Unexpected external state change; return current snapshot.
                    self._clear_runtime_refs_locked(rec)
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                assert rec.run is not None
                try:
                    step_obj = rec.run.step()  # one stage/operation under Session RLock
                except StaleContinuationError as exc:
                    self._fail_locked(rec, "stale_continuation", str(exc))
                    result = self._integrity_error_locked(rec, req)
                    return self._finish_result_locked(rec, req, fp, result)
                except BaseException as exc:
                    self._fail_locked(rec, "operation_failed", f"{type(exc).__name__}: {exc}")
                    result = self._record_error_locked(
                        rec, 500, "failed", f"operation failed: {type(exc).__name__}: {exc}",
                        action="start_new_or_close", reason="operation_failed", retryable=False,
                        command_id=req.command_id,
                        recovery_message="The pass failed and staged effects were discarded. Start a new control.",
                    )
                    return self._finish_result_locked(rec, req, fp, result)
                self._sync_run_fields_locked(rec)
                if rec.sampling_live_original is not None:
                    rec.sampling_live_original = None
                event = self._record_event_locked(rec, step_obj) if step_obj is not None else None
                if step_obj is None or rec.run.done:
                    info = rec.run.pass_info()
                    rec.committed = bool(info["committed"])
                    rec.pass_status = str(info["status"])
                    rec.state = COMPLETE
                    rec.stop_reason = rec.run.stop_reason or "complete"
                    rec.boundary = _boundary_from_step(
                        rec.run.current if step_obj is None else step_obj,
                        rec, committed=rec.committed, state=rec.state, meta=rec.run.boundary_meta(),
                    )
                    rec.pending = None
                    self._adopt_own_session_state_locked(rec)
                    self._clear_runtime_refs_locked(rec)
                    self._release_active_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                # One stage or operation boundary acknowledged internally.
                rec.pass_status = str(rec.run.pass_info()["status"])
                rec.boundary = _boundary_from_step(
                    step_obj, rec, committed=bool(rec.committed), state=RUNNING, meta=rec.run.boundary_meta(),
                )
                executed += 1
                # Breakpoints intercept running before the explicit target.
                rule = rec.history.match_breakpoint(event) if (rec.history is not None and event is not None) else None
                if rule is not None:
                    self._finish_breakpoint_locked(rec, rule, step_obj, event)
                    self._clear_runtime_refs_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                target_hit = False
                if req.until.kind == "operation":
                    target_hit = _matches_target(rec.boundary, req.until)
                elif req.until.kind == "predicate" and req.until.predicate is not None and event is not None:
                    sel_eval = H.evaluate_predicate(req.until.predicate.payload(), event)
                    if sel_eval.get("unavailable"):
                        self._record_selection_rank_unavailable_locked(rec, event, sel_eval)
                    target_hit = bool(sel_eval.get("matched"))
                if not target_hit and req.until.kind == "word":
                    word_status = rec.run.word_target_status(req.until.span.model_dump())
                    if word_status == "invalid":
                        rec.state = PAUSED
                        rec.stop_reason = "target_invalid"
                        rec.boundary = _boundary_from_step(
                            step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
                        )
                        self._adopt_own_session_state_locked(rec)
                        self._maybe_cycle_checkpoint_locked(rec, step_obj)
                        self._clear_runtime_refs_locked(rec)
                        self._bump_cursor_locked(rec)
                        self._cond.notify_all()
                        result = self._record_error_locked(
                            rec, 409, "invalid_transition",
                            "word target span did not map to any encoded prompt token",
                            action="refresh_and_retry", reason="target_invalid", retryable=True,
                            command_id=req.command_id,
                        )
                        return self._finish_result_locked(rec, req, fp, result)
                    target_hit = word_status == "covered"
                if target_hit:
                    rec.state = PAUSED
                    rec.stop_reason = "target_reached"
                    rec.boundary = _boundary_from_step(
                        step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
                    )
                    if req.until.kind == "predicate" and req.until.predicate is not None and event is not None:
                        rec.history.last_selection_hit = {
                            "event_index": int(event["index"]),
                            "operation": event.get("operation"),
                            "phase": event.get("phase"),
                            "stage": event.get("stage"),
                            "predicate": req.until.predicate.payload(),
                            "description": H.describe_predicate(req.until.predicate.payload()),
                            "already_at_target": False,
                            "skipped_current_once": bool(req.until.skip_current_once),
                            "hit_count": 1,
                            "at": time.time(),
                        }
                    self._adopt_own_session_state_locked(rec)
                    self._maybe_cycle_checkpoint_locked(rec, step_obj)
                    self._clear_runtime_refs_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                if executed >= req.max_steps:
                    rec.state = PAUSED
                    rec.stop_reason = "step_limit"
                    rec.boundary = _boundary_from_step(
                        step_obj, rec, committed=bool(rec.committed), state=PAUSED, meta=rec.run.boundary_meta(),
                    )
                    self._adopt_own_session_state_locked(rec)
                    self._maybe_cycle_checkpoint_locked(rec, step_obj)
                    self._clear_runtime_refs_locked(rec)
                    self._bump_cursor_locked(rec)
                    self._cond.notify_all()
                    result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
                    return self._finish_result_locked(rec, req, fp, result)
                self._maybe_cycle_checkpoint_locked(rec, step_obj)
            # Yield between operations so waiting pause/cancel/status requests can run
            # at the acknowledged boundary; never hold a lock across multiple ops.
            time.sleep(0)

    # ---------------------------------------------------------------- pause API
    def pause(self, req: PauseRequest) -> ControlResult:
        fp_payload = self._command_payload("pause", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "pause", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "pause", {RUNNING})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "pause", require_integrity=False)
            if common is not None:
                return common
            if not self._check_integrity_locked(rec):
                return self._finish_result_locked(rec, req, fp, self._integrity_error_locked(rec, req))
            rec.state = PAUSE_REQUESTED
            rec.pause_command_id = req.command_id
            rec.pause_fingerprint = fp
            # Wait for the run loop to acknowledge at the next real boundary.
            while True:
                self._expire_due_locked()
                if req.command_id in rec.commands:
                    return self._stored_result_locked(rec, req.command_id, replayed=False)
                if rec.state == EXPIRED:
                    result = self._expired_error_locked(rec, req)
                    return self._finish_result_locked(rec, req, fp, result)
                if rec.closed or rec.state in TERMINAL_STATES:
                    result = self._record_error_locked(
                        rec, 409, "invalid_transition",
                        f"control left running before pause was acknowledged (state {rec.state})",
                        action="start_new_or_close", reason=rec.stop_reason or rec.state, retryable=False,
                        command_id=req.command_id,
                    )
                    return self._finish_result_locked(rec, req, fp, result)
                timeout = max(0.005, min(0.25, rec.lease_deadline - time.monotonic()))
                self._cond.wait(timeout=timeout)

    # --------------------------------------------------------------- cancel API
    def cancel(self, req: CancelRequest) -> ControlResult:
        fp_payload = self._command_payload("cancel", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "cancel", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            if rec.state == EXPIRED:
                return self._finish_result_locked(rec, req, fp, self._expired_error_locked(rec, req))
            trans = self._state_transition_error_locked(rec, req, "cancel", {READY, RUNNING, PAUSE_REQUESTED, PAUSED})
            if trans is not None:
                return trans
            self._renew_lease_locked(rec)
            common = self._validate_common_locked(rec, req, "cancel", require_integrity=False)
            if common is not None:
                return common
            self._abort_pending_locked(rec, "cancelled")
            rec.state = CANCELLED
            rec.stop_reason = "cancelled"
            rec.pass_status = "aborted"
            try:
                rec.committed = bool(rec.run.pass_info()["committed"]) if rec.run is not None else False
            except Exception:
                rec.committed = False
            self._adopt_own_session_state_locked(rec)
            self._sync_boundary_locked(rec)
            self._clear_runtime_refs_locked(rec)
            self._release_active_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
            return self._finish_result_locked(rec, req, fp, result)

    # ---------------------------------------------------------------- close API
    def close(self, req: CloseRequest) -> ControlResult:
        fp_payload = self._command_payload("close", req)
        fp = canonical(fp_payload)
        with self._lock:
            rec, replay, err = self._auth_and_replay_locked(req, "close", fp_payload)
            if err is not None:
                return err
            if replay is not None:
                return replay
            assert rec is not None
            self._expire_due_locked()
            if rec.closed:
                return self._finish_result_locked(rec, req, fp, self._record_error_locked(rec, 409, "invalid_transition", "control is closed", action="start_new", reason="closed", command_id=req.command_id))
            # Validate expectations for active, terminal and expired open controls alike.
            if req.expected_revision != rec.revision:
                return self._finish_result_locked(
                    rec, req, fp,
                    self._record_error_locked(
                        rec, 409, "stale",
                        f"expected revision {req.expected_revision} does not match control revision {rec.revision}",
                        action="refresh_and_retry", reason="revision_mismatch", retryable=True,
                        command_id=req.command_id,
                    ),
                )
            if req.cursor != rec.cursor:
                return self._finish_result_locked(
                    rec, req, fp,
                    self._record_error_locked(
                        rec, 409, "stale",
                        f"cursor {req.cursor!r} does not match acknowledged cursor {rec.cursor!r}",
                        action="refresh_and_retry", reason="cursor_mismatch", retryable=True,
                        command_id=req.command_id,
                    ),
                )
            if rec.state in ACTIVE_STATES:
                self._abort_pending_locked(rec, "closed")
                rec.state = CANCELLED
                rec.stop_reason = "closed"
                rec.pass_status = "aborted"
                try:
                    rec.committed = bool(rec.run.pass_info()["committed"]) if rec.run is not None else False
                except Exception:
                    rec.committed = False
                self._release_active_locked(rec)
            self._adopt_own_session_state_locked(rec)
            rec.closed = True
            self._sync_boundary_locked(rec)
            self._clear_runtime_refs_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            result = ControlResult(200, self._snapshot_locked(rec, command_id=req.command_id, replayed=False))
            # Inspection snapshots are unreachable after close; also drop any
            # staged/last tensor references retained by the runner so no graph
            # or activation cache survives the control.
            self._slice_engine.purge_control(rec.id)
            self._release_edit_workspace_locked(rec)
            if rec.run is not None:
                try:
                    if not getattr(rec.run, "_legacy", False):
                        rec.run._pending = None
                    rec.run._last_logits = None
                    rec.run._sampler_pass = None
                    rec.run._pending_draw = None
                    rec.run._pending_decode = None
                    rec.run.current = None
                except Exception:
                    pass
            return self._finish_result_locked(rec, req, fp, result)

    # ------------------------------------------------------------ disconnect
    def disconnect_command(self, control_id: str, owner_capability: str, command_id: str) -> bool:
        """Cancel and clean up an owned run when a run-until client disconnects."""
        with self._lock:
            rec = self._controls.get(control_id)
            if rec is None or not isinstance(owner_capability, str) or not hmac.compare_digest(rec.capability, owner_capability):
                return False
            if rec.closed or rec.state in TERMINAL_STATES:
                return False
            self._expire_due_locked()
            if rec.closed or rec.state in TERMINAL_STATES:
                return False
            self._abort_pending_locked(rec, "client_disconnected")
            rec.state = CANCELLED
            rec.stop_reason = "client_disconnected"
            rec.failure = {"reason": "client_disconnected", "message": "run-until client disconnected; staged pass discarded"}
            rec.pass_status = "aborted"
            try:
                rec.committed = bool(rec.run.pass_info()["committed"]) if rec.run is not None else False
            except Exception:
                rec.committed = False
            self._adopt_own_session_state_locked(rec)
            self._sync_boundary_locked(rec)
            self._clear_runtime_refs_locked(rec)
            self._release_active_locked(rec)
            self._bump_cursor_locked(rec)
            self._cond.notify_all()
            return True

    # --------------------------------------------------------------- v1 guard
    def _busy_recovery_locked(self, rec: ControlRecord) -> dict[str, Any]:
        return self._recovery_for(
            None,
            action="wait",
            reason="control_active",
            retryable=True,
            message="A debug control owns the live session; v1 mutations are temporarily blocked while read-only state stays available.",
            state=rec.state,
            revision=rec.revision,
            session_revision=self.s.revision,
            cursor=None,
            valid_actions=[],
        )

    def run_v1_mutation(self, fn):
        """Serialize one old v1 mutation, rejecting it while a live control owns the session."""
        with self._lock:
            self._expire_due_locked()
            active = self._active_record_locked()
            if active is not None:
                raise ControlError(423, "busy", "debug control owns the live session; mutation rejected", self._busy_recovery_locked(active))
            with self.s.lock:
                return fn()

    def read_route(self, fn):
        """Run a v1 read route with live-ownership information under the mutation lock order.

        ``fn(has_live_control)`` may choose a side-effect-free path when a
        control owns the suspended session (for example Flow's preview).
        """
        with self._lock:
            self._expire_due_locked()
            active = self._active_record_locked()
            with self.s.lock:
                return fn(active is not None)

    def begin_v1_generation(self):
        """Mark a v1 streaming generation active so start cannot race it."""
        with self._lock:
            self._expire_due_locked()
            active = self._active_record_locked()
            if active is not None:
                raise ControlError(423, "busy", "debug control owns the live session; mutation rejected", self._busy_recovery_locked(active))
            self._v1_seq += 1
            token = self._v1_seq
            self._v1_active.add(token)
            return token

    def end_v1_generation(self, token: int) -> None:
        with self._lock:
            self._v1_active.discard(token)
            self._cond.notify_all()

    def shutdown(self) -> None:
        """Cancel active controls and background jobs when their workspace expires/deletes.

        Idempotent and bounded: no new work is started, staged passes are aborted,
        timers/threads are joined briefly, and per-control tensor caches are dropped.
        """
        with self._lock:
            control_ids = list(self._controls.keys())
            for rec in list(self._controls.values()):
                try:
                    if rec.state in ACTIVE_STATES and not rec.closed:
                        self._abort_pending_locked(rec, "workspace_expired")
                        rec.state = CANCELLED
                        rec.stop_reason = "workspace_expired"
                        rec.failure = {"reason": "workspace_expired", "message": "workspace expired or was deleted"}
                        rec.pass_status = "aborted"
                        try:
                            rec.committed = bool(rec.run.pass_info()["committed"]) if rec.run is not None else False
                        except Exception:
                            rec.committed = False
                        self._release_active_locked(rec)
                    rec.closed = True
                    self._cancel_lease_timer_locked(rec)
                    self._release_edit_workspace_locked(rec)
                    self._slice_engine.purge_control(rec.id)
                    if rec.run is not None:
                        try:
                            rec.run._pending = None
                            rec.run._last_logits = None
                            rec.run._sampler_pass = None
                            rec.run._pending_draw = None
                            rec.run._pending_decode = None
                            rec.run.current = None
                        except Exception:
                            pass
                except Exception:
                    pass
            self._active_id = None
            self._controls.clear()
            self._v1_active.clear()
            for cid in control_ids:
                try:
                    self._circuit_jobs.cancel_control(cid)
                except Exception:
                    pass
                try:
                    self._search_jobs.cancel_control(cid)
                except Exception:
                    pass
            self._cond.notify_all()

    @property
    def active_control_id(self) -> str | None:
        with self._lock:
            self._expire_due_locked()
            active = self._active_record_locked()
            return active.id if active is not None else None

    def notebook_context(self) -> dict[str, Any]:
        """Read-only lineage/bookmark metadata for local experiment records (ticket 30).

        Returns no prompt/token text or tensor values.  The notebook manager uses
        this to attach active control lineage and bookmarks without reaching into
        private control state.
        """
        with self._lock:
            self._expire_due_locked()
            active = self._active_record_locked()
            if active is None:
                return {
                    "active": False, "state": None, "control_id": None,
                    "bookmarks": [], "lineage": [], "history": None, "ordered_events": [],
                }
            hist = active.history
            bookmarks = copy.deepcopy(hist.bookmarks) if hist is not None else []
            lineage = copy.deepcopy(hist.lineage) if hist is not None else []
            events: list[dict[str, Any]] = []
            if hist is not None:
                for ev in hist.events[-64:]:
                    metrics = ev.get("metrics") if isinstance(ev.get("metrics"), Mapping) else {}
                    events.append({
                        "index": ev.get("index"),
                        "operation": ev.get("operation"),
                        "phase": ev.get("phase"),
                        "timing": ev.get("timing"),
                        "stage": ev.get("stage"),
                        "reason": metrics.get("reason") or metrics.get("stop_reason"),
                    })
            summary = None
            if hist is not None:
                summary = {
                    "events_count": int(hist.next_index),
                    "events_retained": len(hist.events),
                    "event_floor": int(hist.events[0]["index"]) if hist.events else 0,
                    "checkpoints_retained": len(hist.checkpoints),
                }
            return {
                "active": True,
                "control_id": active.id,
                "state": active.state,
                "revision": int(active.revision),
                "cursor": active.cursor,
                "run_id": active.run_id,
                "branch": int(active.branch if active.branch is not None else 0),
                "closed": bool(active.closed),
                "sequence_available": bool(active.sequence),
                "bookmarks": bookmarks,
                "lineage": lineage,
                "history": summary,
                "ordered_events": events,
            }
